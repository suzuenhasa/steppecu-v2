#include "relatives_gpu.cuh"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace steppe {

namespace {

// Classify relatedness using BOTH KING-robust (when both samples are diploid) and READv2 P0_norm
// (when either sample is pseudo-haploid or low-coverage ancient DNA).
static std::string classify_degree(const RelativeHit& h, double median_p0) {
    const bool both_diploid = (h.n_het_a >= 500 && h.n_het_b >= 500);
    if (both_diploid) {
        if (h.king >= 0.354) return "Identical/Twin";
        if (h.king >= 0.177) {
            double ibs0_rate = static_cast<double>(h.n_ibs0) / std::max(1, h.n_snps);
            return (ibs0_rate < 0.005) ? "1st-degree (PO)" : "1st-degree (FS)";
        }
        if (h.king >= 0.0884) return "2nd-degree";
        if (h.king >= 0.0442) return "3rd-degree";
    }
    if (median_p0 > 0.0) {
        double r = h.p0 / median_p0;
        if (r <= 0.625)    return "Identical/Twin";
        if (r <= 0.8125)   return "1st-degree";
        if (r <= 0.90625)  return "2nd-degree";
        if (r <= 0.953125) return "3rd-degree";
    }
    return "Unrelated";
}

// ============================================================================================
// Bitplane Packing Kernel: 2-bit individual-major packed genotypes -> 3 x uint32 bitplanes
//   hom0 (code 0), het1 (code 1), hom2 (code 2); missing (code 3) or non-autosome -> all 0.
//   Word layout: [g * W + w], W = ceil(M / 32). 100% coalesced along word axis `w`!
// ============================================================================================

__global__ void build_bitplanes_kernel(const uint8_t* __restrict__ packed,
                                       size_t bpr, int N, int M, int W,
                                       const uint8_t* __restrict__ snp_auto,
                                       uint32_t* __restrict__ bp0,
                                       uint32_t* __restrict__ bp1,
                                       uint32_t* __restrict__ bp2) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (w >= W || g >= N) return;

    const int s0 = w * 32;
    const uint8_t* rec = packed + static_cast<size_t>(g) * bpr;

    uint32_t m0 = 0u, m1 = 0u, m2 = 0u;
    const int lim = min(32, M - s0);
    // Process 4 SNPs per byte (8 bytes per 32-SNP word -> super fast!)
    for (int b_idx = 0; b_idx < 8; ++b_idx) {
        const int base = b_idx * 4;
        if (base >= lim) break;
        const uint8_t byte = rec[(s0 + base) >> 2];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int bit_pos = base + k;
            if (bit_pos >= lim) break;
            if (snp_auto[s0 + bit_pos] == 0) continue;
            const uint8_t code = (byte >> ((3 - k) * 2)) & 3u;
            const uint32_t bit = 1u << bit_pos;
            if (code == 0u)      m0 |= bit;
            else if (code == 1u) m1 |= bit;
            else if (code == 2u) m2 |= bit;
        }
    }
    const size_t off = static_cast<size_t>(g) * W + w;
    bp0[off] = m0;
    bp1[off] = m1;
    bp2[off] = m2;
}

// ============================================================================================
// Mode A Kernel: 1-vs-Chunk Bitplane __popc + Optional Outgroup-f3!
// 1 CUDA block (256 threads) per target individual `g` in the chunk.
// Threads stride over all W words (18,255 words for 584K SNPs -> ~71 words/thread!),
// computing exact nsnp, ibs0, hethet, het_q, het_g, any_het AND optional f3_sum/f3_cnt!
// ============================================================================================

__device__ __forceinline__ int warp_sum_i_rel(int v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ double warp_sum_d_rel(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__global__ void scan_1_vs_chunk_kernel(const uint32_t* __restrict__ q_bp0,
                                       const uint32_t* __restrict__ q_bp1,
                                       const uint32_t* __restrict__ q_bp2,
                                       const uint32_t* __restrict__ bp0,
                                       const uint32_t* __restrict__ bp1,
                                       const uint32_t* __restrict__ bp2,
                                       int n_chunk, int W, int M,
                                       const float* __restrict__ d_out_Q,   // optional [M], null if no f3
                                       const uint8_t* __restrict__ d_out_V, // optional [M]
                                       const float* __restrict__ d_out_H,   // optional [M] het bias p_O(1-p_O)/(n_O-1)
                                       int32_t* __restrict__ out_stats,     // [n_chunk * 6]
                                       double* __restrict__ out_f3_sum,     // optional [n_chunk]
                                       int32_t* __restrict__ out_f3_cnt) {  // optional [n_chunk]
    const int g = blockIdx.x;
    if (g >= n_chunk) return;

    const uint32_t* g0 = bp0 + static_cast<size_t>(g) * W;
    const uint32_t* g1 = bp1 + static_cast<size_t>(g) * W;
    const uint32_t* g2 = bp2 + static_cast<size_t>(g) * W;

    int l_nsnp = 0, l_ibs0 = 0, l_hh = 0, l_ha = 0, l_hb = 0, l_anyh = 0;
    double l_f3s = 0.0;
    int l_f3c = 0;
    const bool do_f3 = (d_out_Q != nullptr);

    for (int w = threadIdx.x; w < W; w += blockDim.x) {
        const uint32_t a0 = q_bp0[w], a1 = q_bp1[w], a2 = q_bp2[w];
        const uint32_t b0 = g0[w],    b1 = g1[w],    b2 = g2[w];
        const uint32_t nma = a0 | a1 | a2;
        const uint32_t nmb = b0 | b1 | b2;
        const uint32_t both = nma & nmb;
        if (both == 0u) continue;

        l_nsnp += __popc(both);
        l_ibs0 += __popc((a0 & b2) | (a2 & b0));
        l_hh   += __popc(a1 & b1);
        l_ha   += __popc(a1 & nmb);
        l_hb   += __popc(b1 & nma);
        l_anyh += __popc((a1 & nmb) | (b1 & nma));

        if (do_f3) {
            // Compute exact unbiased outgroup-f3(O; q, g) on the active bits of this 32-SNP word!
            // Note: p_q in {0, 0.5, 1}, p_g in {0, 0.5, 1}.
            uint32_t rem = both;
            const int s0 = w * 32;
            while (rem) {
                const int bit = __ffs(rem) - 1;
                rem &= (rem - 1u);
                const int s = s0 + bit;
                if (s < M && d_out_V[s]) {
                    const uint32_t m = 1u << bit;
                    const double pq = (a2 & m) ? 1.0 : ((a1 & m) ? 0.5 : 0.0);
                    const double pg = (b2 & m) ? 1.0 : ((b1 & m) ? 0.5 : 0.0);
                    const double po = static_cast<double>(d_out_Q[s]);
                    l_f3s += (po - pq) * (po - pg) - static_cast<double>(d_out_H[s]);
                    l_f3c += 1;
                }
            }
        }
    }

    __shared__ int smem_i[8 * 6];
    __shared__ double smem_d[8];
    __shared__ int smem_fc[8];

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    l_nsnp = warp_sum_i_rel(l_nsnp);
    l_ibs0 = warp_sum_i_rel(l_ibs0);
    l_hh   = warp_sum_i_rel(l_hh);
    l_ha   = warp_sum_i_rel(l_ha);
    l_hb   = warp_sum_i_rel(l_hb);
    l_anyh = warp_sum_i_rel(l_anyh);
    if (do_f3) {
        l_f3s = warp_sum_d_rel(l_f3s);
        l_f3c = warp_sum_i_rel(l_f3c);
    }

    if (lane == 0) {
        smem_i[wid * 6 + 0] = l_nsnp;
        smem_i[wid * 6 + 1] = l_ibs0;
        smem_i[wid * 6 + 2] = l_hh;
        smem_i[wid * 6 + 3] = l_ha;
        smem_i[wid * 6 + 4] = l_hb;
        smem_i[wid * 6 + 5] = l_anyh;
        if (do_f3) { smem_d[wid] = l_f3s; smem_fc[wid] = l_f3c; }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int tot[6] = {};
        double tf3s = 0.0;
        int tf3c = 0;
        for (int w = 0; w < 8; ++w) {
            for (int k = 0; k < 6; ++k) tot[k] += smem_i[w * 6 + k];
            if (do_f3) { tf3s += smem_d[w]; tf3c += smem_fc[w]; }
        }
        for (int k = 0; k < 6; ++k) out_stats[static_cast<size_t>(g) * 6 + k] = tot[k];
        if (do_f3) { out_f3_sum[g] = tf3s; out_f3_cnt[g] = tf3c; }
    }
}

// ============================================================================================
// Mode B Kernel: Tiled 32x32 Shared-Memory All-Pairs Bitplane __popc (KING + READv2!)
// Each block processes one upper-triangular 32x32 sample tile pair (tileA <= tileB),
// staging 32 words (1,024 SNPs) at a time into shared memory -> 32x memory reuse!
// ============================================================================================

constexpr int kRelTile = 32;
constexpr int kRelWords = 32;

__global__ void allpairs_bitplane_tiled_kernel(const uint32_t* __restrict__ bp0,
                                               const uint32_t* __restrict__ bp1,
                                               const uint32_t* __restrict__ bp2,
                                               int N, int W, int n_tiles,
                                               int32_t* __restrict__ out_stats) { // [n_pairs * 6]
    // Decode upper-triangular tile pair (tileA <= tileB)
    int tileA = 0, rem = blockIdx.x, row = n_tiles;
    while (rem >= row) { rem -= row; ++tileA; --row; }
    const int tileB = tileA + rem;

    const int a = threadIdx.y; // 0..31
    const int b = threadIdx.x; // 0..31
    const int I = tileA * kRelTile + a;
    const int J = tileB * kRelTile + b;
    const bool active = (I < N && J < N && I < J);

    __shared__ uint32_t sA0[kRelTile][kRelWords + 1];
    __shared__ uint32_t sA1[kRelTile][kRelWords + 1];
    __shared__ uint32_t sA2[kRelTile][kRelWords + 1];
    __shared__ uint32_t sB0[kRelTile][kRelWords + 1];
    __shared__ uint32_t sB1[kRelTile][kRelWords + 1];
    __shared__ uint32_t sB2[kRelTile][kRelWords + 1];

    const int tid = a * kRelTile + b; // 0..1023
    int nsnp = 0, ibs0 = 0, hh = 0, ha = 0, hb = 0, anyh = 0;

    for (int w0 = 0; w0 < W; w0 += kRelWords) {
        const int cw = min(kRelWords, W - w0);
        // 1024 threads = 32 rows * 32 words -> 1 thread per (row, word), 100% coalesced!
        const int lr = tid >> 5;
        const int lw = tid & 31;
        const int gA = tileA * kRelTile + lr;
        const int gB = tileB * kRelTile + lr;
        if (lw < cw && gA < N) {
            const size_t off = static_cast<size_t>(gA) * W + (w0 + lw);
            sA0[lr][lw] = bp0[off];
            sA1[lr][lw] = bp1[off];
            sA2[lr][lw] = bp2[off];
        } else {
            sA0[lr][lw] = 0u; sA1[lr][lw] = 0u; sA2[lr][lw] = 0u;
        }
        if (lw < cw && gB < N) {
            const size_t off = static_cast<size_t>(gB) * W + (w0 + lw);
            sB0[lr][lw] = bp0[off];
            sB1[lr][lw] = bp1[off];
            sB2[lr][lw] = bp2[off];
        } else {
            sB0[lr][lw] = 0u; sB1[lr][lw] = 0u; sB2[lr][lw] = 0u;
        }
        __syncthreads();

        if (active) {
            #pragma unroll 4
            for (int k = 0; k < cw; ++k) {
                const uint32_t a0 = sA0[a][k], a1 = sA1[a][k], a2 = sA2[a][k];
                const uint32_t b0 = sB0[b][k], b1 = sB1[b][k], b2 = sB2[b][k];
                const uint32_t nma = a0 | a1 | a2;
                const uint32_t nmb = b0 | b1 | b2;
                nsnp += __popc(nma & nmb);
                ibs0 += __popc((a0 & b2) | (a2 & b0));
                hh   += __popc(a1 & b1);
                ha   += __popc(a1 & nmb);
                hb   += __popc(b1 & nma);
                anyh += __popc((a1 & nmb) | (b1 & nma));
            }
        }
        __syncthreads();
    }

    if (active) {
        const long long rank = static_cast<long long>(J) * (J - 1) / 2 + I;
        int32_t* dst = out_stats + rank * 6;
        dst[0] = nsnp;
        dst[1] = ibs0;
        dst[2] = hh;
        dst[3] = ha;
        dst[4] = hb;
        dst[5] = anyh;
    }
}

} // namespace

std::vector<RelativeHit> scan_relatives_1_vs_all_gpu(const DatasetIndex& ds,
                                                     int query_ind_idx,
                                                     const uint8_t* custom_query_packed,
                                                     const std::string& query_id,
                                                     const std::string& query_pop,
                                                     const std::string& outgroup_pop,
                                                     int min_snps,
                                                     double* out_median_p0) {
    const int N = ds.n_ind;
    const int M = ds.n_snp;
    const int W = (M + 31) / 32;
    const size_t bpr = static_cast<size_t>((M + 3) / 4);

    // Build autosome mask (chrom 1..22)
    std::vector<uint8_t> h_auto(M, 0);
    for (int s = 0; s < M; ++s) {
        if (ds.snps[s].chrom >= 1 && ds.snps[s].chrom <= 22) h_auto[s] = 1;
    }

    // Optional outgroup frequency + unbiased het bias correction for outgroup-f3
    float *d_out_Q = nullptr, *d_out_H = nullptr;
    uint8_t* d_out_V = nullptr;
    if (!outgroup_pop.empty()) {
        auto og_cohort = load_cohort(ds, {outgroup_pop}, 0.05, 0);
        std::vector<float> h_og_Q(M, 0.0f), h_og_H(M, 0.0f);
        std::vector<uint8_t> h_og_V(M, 0);
        for (int s = 0; s < M; ++s) {
            if (!h_auto[s]) continue;
            const size_t boff = static_cast<size_t>(s >> 2);
            const int shift = (3 - (s & 3)) * 2;
            int ac = 0, nn = 0;
            for (int g = 0; g < og_cohort.n_ind; ++g) {
                uint8_t code = (og_cohort.packed[static_cast<size_t>(g) * bpr + boff] >> shift) & 3u;
                if (code != 3u) {
                    if (og_cohort.ind_ploidy[g] == 1) { ac += (code >> 1); nn += 1; }
                    else { ac += static_cast<int>(code); nn += 2; }
                }
            }
            if (nn >= 2) {
                double q = static_cast<double>(ac) / static_cast<double>(nn);
                h_og_Q[s] = static_cast<float>(q);
                h_og_H[s] = static_cast<float>(q * (1.0 - q) / static_cast<double>(nn - 1));
                h_og_V[s] = 1;
            }
        }
        CUDA_CHECK(cudaMalloc(&d_out_Q, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_H, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_V, M * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(d_out_Q, h_og_Q.data(), M * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out_H, h_og_H.data(), M * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out_V, h_og_V.data(), M * sizeof(uint8_t), cudaMemcpyHostToDevice));
    }

    // mmap the genotype file
    int fd = ::open(ds.geno_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open " + ds.geno_path);
    struct stat st {};
    ::fstat(fd, &st);
    const size_t fsize = static_cast<size_t>(st.st_size);
    const uint8_t* mapped = static_cast<const uint8_t*>(
        ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0));
    ::close(fd);
    if (mapped == MAP_FAILED) throw std::runtime_error("mmap failed for " + ds.geno_path);
    ::madvise(const_cast<uint8_t*>(mapped), fsize, MADV_SEQUENTIAL);

    // Prepare query 2-bit row
    std::vector<uint8_t> h_query(bpr, 0xFF);
    if (custom_query_packed != nullptr) {
        std::memcpy(h_query.data(), custom_query_packed, bpr);
    } else if (query_ind_idx >= 0 && query_ind_idx < N) {
        if (ds.format == GenoFormat::EigenstratTgeno) {
            std::memcpy(h_query.data(),
                        mapped + ds.header_bytes + static_cast<size_t>(query_ind_idx) * ds.record_bytes,
                        bpr);
        } else {
            throw std::runtime_error("1-vs-all currently requires TGENO individual-major format (like AADR)");
        }
    } else {
        ::munmap(const_cast<uint8_t*>(mapped), fsize);
        throw std::runtime_error("No query individual provided");
    }

    // Build query bitplanes on GPU once
    uint8_t *d_auto = nullptr, *d_q_packed = nullptr;
    uint32_t *d_q0 = nullptr, *d_q1 = nullptr, *d_q2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_auto, M));
    CUDA_CHECK(cudaMalloc(&d_q_packed, bpr));
    CUDA_CHECK(cudaMalloc(&d_q0, W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_q1, W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_q2, W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_auto, h_auto.data(), M, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_packed, h_query.data(), bpr, cudaMemcpyHostToDevice));

    build_bitplanes_kernel<<<dim3((W + 255) / 256, 1), 256>>>(
        d_q_packed, bpr, 1, M, W, d_auto, d_q0, d_q1, d_q2);
    CUDA_CHECK(cudaGetLastError());

    // Stream all N individuals in VRAM-safe chunks (4,096 individuals = ~600 MB packed + ~900 MB bitplanes)
    constexpr int kChunk = 4096;
    const int cmax = std::min(kChunk, N);
    uint8_t* d_chunk = nullptr;
    uint32_t *d_bp0 = nullptr, *d_bp1 = nullptr, *d_bp2 = nullptr;
    int32_t* d_stats = nullptr;
    double* d_f3s = nullptr;
    int32_t* d_f3c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_chunk, static_cast<size_t>(cmax) * bpr));
    CUDA_CHECK(cudaMalloc(&d_bp0, static_cast<size_t>(cmax) * W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_bp1, static_cast<size_t>(cmax) * W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_bp2, static_cast<size_t>(cmax) * W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_stats, static_cast<size_t>(cmax) * 6 * sizeof(int32_t)));
    if (d_out_Q) {
        CUDA_CHECK(cudaMalloc(&d_f3s, cmax * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_f3c, cmax * sizeof(int32_t)));
    }

    std::vector<int32_t> all_stats(static_cast<size_t>(N) * 6, 0);
    std::vector<double> all_f3s(d_out_Q ? N : 0, 0.0);
    std::vector<int32_t> all_f3c(d_out_Q ? N : 0, 0);

    for (int i0 = 0; i0 < N; i0 += cmax) {
        const int cnt = std::min(cmax, N - i0);
        const uint8_t* src_ptr = mapped + ds.header_bytes + static_cast<size_t>(i0) * ds.record_bytes;
        CUDA_CHECK(cudaMemcpy(d_chunk, src_ptr, static_cast<size_t>(cnt) * bpr, cudaMemcpyHostToDevice));

        build_bitplanes_kernel<<<dim3((W + 255) / 256, cnt), 256>>>(
            d_chunk, bpr, cnt, M, W, d_auto, d_bp0, d_bp1, d_bp2);
        CUDA_CHECK(cudaGetLastError());

        scan_1_vs_chunk_kernel<<<cnt, 256>>>(
            d_q0, d_q1, d_q2, d_bp0, d_bp1, d_bp2, cnt, W, M,
            d_out_Q, d_out_V, d_out_H, d_stats, d_f3s, d_f3c);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(&all_stats[static_cast<size_t>(i0) * 6], d_stats,
                              static_cast<size_t>(cnt) * 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (d_out_Q) {
            CUDA_CHECK(cudaMemcpy(&all_f3s[i0], d_f3s, cnt * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&all_f3c[i0], d_f3c, cnt * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
    }

    ::munmap(const_cast<uint8_t*>(mapped), fsize);
    cudaFree(d_auto); cudaFree(d_q_packed);
    cudaFree(d_q0); cudaFree(d_q1); cudaFree(d_q2);
    cudaFree(d_chunk); cudaFree(d_bp0); cudaFree(d_bp1); cudaFree(d_bp2);
    cudaFree(d_stats);
    if (d_out_Q) { cudaFree(d_out_Q); cudaFree(d_out_H); cudaFree(d_out_V); cudaFree(d_f3s); cudaFree(d_f3c); }

    // Collect valid hits + compute cohort median P0 for READv2 normalization
    std::vector<double> p0_vals;
    p0_vals.reserve(N);
    std::vector<RelativeHit> hits;
    hits.reserve(N);

    for (int j = 0; j < N; ++j) {
        if (custom_query_packed == nullptr && j == query_ind_idx) continue;
        const int32_t* stv = &all_stats[static_cast<size_t>(j) * 6];
        const int32_t nsnp = stv[0];
        if (nsnp < min_snps) continue;

        RelativeHit h;
        h.idx_a = query_ind_idx;
        h.idx_b = j;
        h.id_a = query_id;
        h.pop_a = query_pop;
        h.id_b = ds.inds[j].id;
        h.pop_b = ds.inds[j].pop;
        h.n_snps = nsnp;
        h.n_ibs0 = stv[1];
        h.n_hethet = stv[2];
        h.n_het_a = stv[3];
        h.n_het_b = stv[4];
        h.n_any_het = stv[5];

        h.p0 = (static_cast<double>(h.n_ibs0) + 0.5 * static_cast<double>(h.n_any_het)) /
               static_cast<double>(nsnp);
        h.ibs = 1.0 - h.p0;
        const double denom_k = static_cast<double>(h.n_het_a + h.n_het_b);
        h.king = (denom_k > 0.0)
            ? (static_cast<double>(h.n_hethet - 2 * h.n_ibs0) / denom_k)
            : 0.0;
        if (!all_f3s.empty() && all_f3c[j] > 0) {
            h.out_f3 = all_f3s[j] / static_cast<double>(all_f3c[j]);
            h.has_f3 = true;
        }
        p0_vals.push_back(h.p0);
        hits.push_back(std::move(h));
    }

    double med_p0 = 0.25;
    if (!p0_vals.empty()) {
        std::nth_element(p0_vals.begin(), p0_vals.begin() + p0_vals.size() / 2, p0_vals.end());
        med_p0 = p0_vals[p0_vals.size() / 2];
    }
    if (out_median_p0) *out_median_p0 = med_p0;

    for (auto& h : hits) {
        h.p0_norm = (med_p0 > 0.0) ? (h.p0 / med_p0) : 1.0;
        h.degree = classify_degree(h, med_p0);
    }
    return hits;
}

std::vector<RelativeHit> scan_relatives_allpairs_gpu(const PackedCohort& cohort,
                                                     const std::vector<std::string>& ind_ids,
                                                     const std::vector<std::string>& ind_pops,
                                                     int min_snps,
                                                     double max_p0_norm,
                                                     double min_king,
                                                     double* out_median_p0) {
    const int N = cohort.n_ind;
    const int M = cohort.n_snp;
    if (N < 2) return {};
    const int W = (M + 31) / 32;
    const long long n_pairs = static_cast<long long>(N) * (N - 1) / 2;

    uint8_t *d_packed = nullptr, *d_auto = nullptr;
    uint32_t *d_bp0 = nullptr, *d_bp1 = nullptr, *d_bp2 = nullptr;
    int32_t* d_stats = nullptr;

    CUDA_CHECK(cudaMalloc(&d_packed, cohort.packed.size()));
    CUDA_CHECK(cudaMalloc(&d_auto, M));
    CUDA_CHECK(cudaMalloc(&d_bp0, static_cast<size_t>(N) * W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_bp1, static_cast<size_t>(N) * W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_bp2, static_cast<size_t>(N) * W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_stats, static_cast<size_t>(n_pairs) * 6 * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_packed, cohort.packed.data(), cohort.packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_auto, cohort.snp_autosome.data(), M, cudaMemcpyHostToDevice));

    build_bitplanes_kernel<<<dim3((W + 255) / 256, N), 256>>>(
        d_packed, cohort.bytes_per_ind, N, M, W, d_auto, d_bp0, d_bp1, d_bp2);
    CUDA_CHECK(cudaGetLastError());

    const int n_tiles = (N + kRelTile - 1) / kRelTile;
    const int n_tile_pairs = n_tiles * (n_tiles + 1) / 2;
    allpairs_bitplane_tiled_kernel<<<n_tile_pairs, dim3(kRelTile, kRelTile)>>>(
        d_bp0, d_bp1, d_bp2, N, W, n_tiles, d_stats);
    CUDA_CHECK(cudaGetLastError());

    std::vector<int32_t> h_stats(static_cast<size_t>(n_pairs) * 6);
    CUDA_CHECK(cudaMemcpy(h_stats.data(), d_stats, h_stats.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    cudaFree(d_packed); cudaFree(d_auto);
    cudaFree(d_bp0); cudaFree(d_bp1); cudaFree(d_bp2); cudaFree(d_stats);

    // Compute median P0 across all valid pairs
    std::vector<double> p0_vals;
    p0_vals.reserve(static_cast<size_t>(n_pairs));
    for (long long r = 0; r < n_pairs; ++r) {
        const int32_t* stv = &h_stats[static_cast<size_t>(r) * 6];
        if (stv[0] >= min_snps) {
            p0_vals.push_back((static_cast<double>(stv[1]) + 0.5 * static_cast<double>(stv[5])) /
                              static_cast<double>(stv[0]));
        }
    }
    double med_p0 = 0.25;
    if (!p0_vals.empty()) {
        std::nth_element(p0_vals.begin(), p0_vals.begin() + p0_vals.size() / 2, p0_vals.end());
        med_p0 = p0_vals[p0_vals.size() / 2];
    }
    if (out_median_p0) *out_median_p0 = med_p0;

    std::vector<RelativeHit> hits;
    for (int j = 1; j < N; ++j) {
        for (int i = 0; i < j; ++i) {
            const long long r = static_cast<long long>(j) * (j - 1) / 2 + i;
            const int32_t* stv = &h_stats[static_cast<size_t>(r) * 6];
            if (stv[0] < min_snps) continue;

            const double p0 = (static_cast<double>(stv[1]) + 0.5 * static_cast<double>(stv[5])) /
                              static_cast<double>(stv[0]);
            const double p0n = (med_p0 > 0.0) ? (p0 / med_p0) : 1.0;
            const double dk = static_cast<double>(stv[3] + stv[4]);
            const double king = (dk > 0.0) ? (static_cast<double>(stv[2] - 2 * stv[1]) / dk) : 0.0;

            if (p0n <= max_p0_norm || king >= min_king) {
                RelativeHit h;
                h.idx_a = i; h.idx_b = j;
                h.id_a = ind_ids[i]; h.pop_a = ind_pops[i];
                h.id_b = ind_ids[j]; h.pop_b = ind_pops[j];
                h.n_snps = stv[0]; h.n_ibs0 = stv[1]; h.n_hethet = stv[2];
                h.n_het_a = stv[3]; h.n_het_b = stv[4]; h.n_any_het = stv[5];
                h.p0 = p0; h.p0_norm = p0n; h.ibs = 1.0 - p0; h.king = king;
                h.degree = classify_degree(h, med_p0);
                hits.push_back(std::move(h));
            }
        }
    }
    std::sort(hits.begin(), hits.end(), [](const RelativeHit& a, const RelativeHit& b) {
        return a.p0_norm < b.p0_norm;
    });
    return hits;
}

// ============================================================================================
// Mode C: Database-Wide Date-Windowed Ancient Kinship & Cross-Site Migrant Hunter
// ============================================================================================

namespace {

constexpr int kHistBins = 320;       // P0 in [0.040, 0.360), bin width = 0.001
constexpr float kHistMin = 0.040f;
constexpr float kHistStep = 0.001f;
constexpr int kMaxJackBlocks = 1024;

struct AncientCandDev {
    int32_t i, j;
    int32_t nsnp, ibs0, hethet, ha, hb, anyh;
    float p0, p0_exp, p0_norm, king;
    float se_jack, z_jack;
};

// Pass 1: Strided (1/stride SNPs) regional P0 background histogram kernel
__global__ void ancient_p0_bg_hist_kernel(const uint32_t* __restrict__ bp0,
                                          const uint32_t* __restrict__ bp1,
                                          const uint32_t* __restrict__ bp2,
                                          const int2* __restrict__ active_tiles,
                                          int n_active_tiles,
                                          int N, int W, int stride,
                                          const float* __restrict__ d_date,
                                          const float* __restrict__ d_ux,
                                          const float* __restrict__ d_uy,
                                          const float* __restrict__ d_uz,
                                          const uint8_t* __restrict__ d_has_coord,
                                          float date_window,
                                          float min_bg_chord2,
                                          float max_bg_chord2,
                                          int min_snps_sub,
                                          uint32_t* __restrict__ d_hist_reg,
                                          uint32_t* __restrict__ d_hist_all) {
    const int2 tp = active_tiles[blockIdx.x];
    const int tileA = tp.x;
    const int tileB = tp.y;

    const int a = threadIdx.y;
    const int b = threadIdx.x;
    const int I = tileA * kRelTile + a;
    const int J = tileB * kRelTile + b;
    bool active = (I < N && J < N && I < J);
    if (active && date_window > 0.0f) {
        if (fabsf(d_date[J] - d_date[I]) > date_window) active = false;
    }

    __shared__ uint32_t sA0[kRelTile][kRelWords + 1];
    __shared__ uint32_t sA1[kRelTile][kRelWords + 1];
    __shared__ uint32_t sA2[kRelTile][kRelWords + 1];
    __shared__ uint32_t sB0[kRelTile][kRelWords + 1];
    __shared__ uint32_t sB1[kRelTile][kRelWords + 1];
    __shared__ uint32_t sB2[kRelTile][kRelWords + 1];

    const int tid = a * kRelTile + b;
    const int lr = tid >> 5;
    const int lw = tid & 31;
    const int gA = tileA * kRelTile + lr;
    const int gB = tileB * kRelTile + lr;

    const int W_sub = (W + stride - 1) / stride;
    int nsnp = 0, ibs0 = 0, anyh = 0;

    for (int ws0 = 0; ws0 < W_sub; ws0 += kRelWords) {
        const int cw = min(kRelWords, W_sub - ws0);
        const int w = (ws0 + lw) * stride;
        if (lw < cw && w < W && gA < N) {
            const size_t off = static_cast<size_t>(gA) * W + w;
            sA0[lr][lw] = bp0[off];
            sA1[lr][lw] = bp1[off];
            sA2[lr][lw] = bp2[off];
        } else {
            sA0[lr][lw] = 0u; sA1[lr][lw] = 0u; sA2[lr][lw] = 0u;
        }
        if (lw < cw && w < W && gB < N) {
            const size_t off = static_cast<size_t>(gB) * W + w;
            sB0[lr][lw] = bp0[off];
            sB1[lr][lw] = bp1[off];
            sB2[lr][lw] = bp2[off];
        } else {
            sB0[lr][lw] = 0u; sB1[lr][lw] = 0u; sB2[lr][lw] = 0u;
        }
        __syncthreads();

        if (active) {
            #pragma unroll 4
            for (int k = 0; k < cw; ++k) {
                const uint32_t a0 = sA0[a][k], a1 = sA1[a][k], a2 = sA2[a][k];
                const uint32_t b0 = sB0[b][k], b1 = sB1[b][k], b2 = sB2[b][k];
                const uint32_t nma = a0 | a1 | a2;
                const uint32_t nmb = b0 | b1 | b2;
                nsnp += __popc(nma & nmb);
                ibs0 += __popc((a0 & b2) | (a2 & b0));
                anyh += __popc((a1 & nmb) | (b1 & nma));
            }
        }
        __syncthreads();
    }

    if (active && nsnp >= min_snps_sub) {
        const float p0 = (static_cast<float>(ibs0) + 0.5f * static_cast<float>(anyh)) /
                         static_cast<float>(nsnp);
        int bin = static_cast<int>((p0 - kHistMin) / kHistStep);
        if (bin < 0) bin = 0;
        if (bin >= kHistBins) bin = kHistBins - 1;
        atomicAdd(&d_hist_all[static_cast<size_t>(I) * kHistBins + bin], 1u);
        atomicAdd(&d_hist_all[static_cast<size_t>(J) * kHistBins + bin], 1u);

        if (d_has_coord[I] && d_has_coord[J]) {
            const float dx = d_ux[I] - d_ux[J];
            const float dy = d_uy[I] - d_uy[J];
            const float dz = d_uz[I] - d_uz[J];
            // Record regional cross-site peers in [25 km, bg_radius_km] for unbiased local median P0_bg
            const float c2 = dx * dx + dy * dy + dz * dz;
            if (c2 >= min_bg_chord2 && c2 <= max_bg_chord2) {
                atomicAdd(&d_hist_reg[static_cast<size_t>(I) * kHistBins + bin], 1u);
                atomicAdd(&d_hist_reg[static_cast<size_t>(J) * kHistBins + bin], 1u);
            }
        }
    }
}

// Pass 2: Full-genome 32x32 tiled bitplane __popc scan over all active date-window tiles
__global__ void ancient_kin_full_kernel(const uint32_t* __restrict__ bp0,
                                        const uint32_t* __restrict__ bp1,
                                        const uint32_t* __restrict__ bp2,
                                        const int2* __restrict__ active_tiles,
                                        int n_active_tiles,
                                        int N, int W,
                                        const float* __restrict__ d_date,
                                        const float* __restrict__ d_p0_bg,
                                        float date_window,
                                        int min_snps,
                                        float max_p0_norm,
                                        AncientCandDev* __restrict__ d_cands,
                                        int max_cands,
                                        int* __restrict__ d_n_cands,
                                        unsigned long long* __restrict__ d_pairs_eval) {
    const int2 tp = active_tiles[blockIdx.x];
    const int tileA = tp.x;
    const int tileB = tp.y;

    const int a = threadIdx.y;
    const int b = threadIdx.x;
    const int I = tileA * kRelTile + a;
    const int J = tileB * kRelTile + b;
    bool active = (I < N && J < N && I < J);
    if (active && date_window > 0.0f) {
        if (fabsf(d_date[J] - d_date[I]) > date_window) active = false;
    }

    __shared__ uint32_t sA0[kRelTile][kRelWords + 1];
    __shared__ uint32_t sA1[kRelTile][kRelWords + 1];
    __shared__ uint32_t sA2[kRelTile][kRelWords + 1];
    __shared__ uint32_t sB0[kRelTile][kRelWords + 1];
    __shared__ uint32_t sB1[kRelTile][kRelWords + 1];
    __shared__ uint32_t sB2[kRelTile][kRelWords + 1];

    const int tid = a * kRelTile + b;
    const int lr = tid >> 5;
    const int lw = tid & 31;
    const int gA = tileA * kRelTile + lr;
    const int gB = tileB * kRelTile + lr;

    int nsnp = 0, ibs0 = 0, hh = 0, ha = 0, hb = 0, anyh = 0;

    for (int w0 = 0; w0 < W; w0 += kRelWords) {
        const int cw = min(kRelWords, W - w0);
        if (lw < cw && gA < N) {
            const size_t off = static_cast<size_t>(gA) * W + (w0 + lw);
            sA0[lr][lw] = bp0[off];
            sA1[lr][lw] = bp1[off];
            sA2[lr][lw] = bp2[off];
        } else {
            sA0[lr][lw] = 0u; sA1[lr][lw] = 0u; sA2[lr][lw] = 0u;
        }
        if (lw < cw && gB < N) {
            const size_t off = static_cast<size_t>(gB) * W + (w0 + lw);
            sB0[lr][lw] = bp0[off];
            sB1[lr][lw] = bp1[off];
            sB2[lr][lw] = bp2[off];
        } else {
            sB0[lr][lw] = 0u; sB1[lr][lw] = 0u; sB2[lr][lw] = 0u;
        }
        __syncthreads();

        if (active) {
            #pragma unroll 4
            for (int k = 0; k < cw; ++k) {
                const uint32_t a0 = sA0[a][k], a1 = sA1[a][k], a2 = sA2[a][k];
                const uint32_t b0 = sB0[b][k], b1 = sB1[b][k], b2 = sB2[b][k];
                const uint32_t nma = a0 | a1 | a2;
                const uint32_t nmb = b0 | b1 | b2;
                nsnp += __popc(nma & nmb);
                ibs0 += __popc((a0 & b2) | (a2 & b0));
                hh   += __popc(a1 & b1);
                ha   += __popc(a1 & nmb);
                hb   += __popc(b1 & nma);
                anyh += __popc((a1 & nmb) | (b1 & nma));
            }
        }
        __syncthreads();
    }

    // Count evaluated pairs once per warp to avoid atomic contention
    unsigned int eval_mask = __ballot_sync(0xffffffffu, active && nsnp >= min_snps);
    if ((tid & 31) == 0 && eval_mask) {
        atomicAdd(d_pairs_eval, static_cast<unsigned long long>(__popc(eval_mask)));
    }

    if (active && nsnp >= min_snps) {
        const float p0 = (static_cast<float>(ibs0) + 0.5f * static_cast<float>(anyh)) /
                         static_cast<float>(nsnp);
        const float p0_exp = fminf(d_p0_bg[I], d_p0_bg[J]);
        const float p0_norm = (p0_exp > 0.0f) ? (p0 / p0_exp) : 1.0f;
        if (p0_norm <= max_p0_norm) {
            const int slot = atomicAdd(d_n_cands, 1);
            if (slot < max_cands) {
                const float dk = static_cast<float>(ha + hb);
                const float king = (dk > 0.0f) ? (static_cast<float>(hh - 2 * ibs0) / dk) : 0.0f;
                AncientCandDev rec;
                rec.i = I; rec.j = J;
                rec.nsnp = nsnp; rec.ibs0 = ibs0; rec.hethet = hh;
                rec.ha = ha; rec.hb = hb; rec.anyh = anyh;
                rec.p0 = p0; rec.p0_exp = p0_exp; rec.p0_norm = p0_norm; rec.king = king;
                rec.se_jack = 0.0f; rec.z_jack = 0.0f;
                d_cands[slot] = rec;
            }
        }
    }
}

// Pass 3: Exact 5-cM weighted block-jackknife SE & Z-score for every candidate pair on GPU
__global__ void verify_ancient_kin_jackknife_kernel(const uint32_t* __restrict__ bp0,
                                                    const uint32_t* __restrict__ bp1,
                                                    const uint32_t* __restrict__ bp2,
                                                    const int16_t* __restrict__ d_word_block,
                                                    int W, int n_blocks,
                                                    AncientCandDev* __restrict__ d_cands,
                                                    int n_cands) {
    const int c = blockIdx.x;
    if (c >= n_cands) return;

    __shared__ float s_num[kMaxJackBlocks];
    __shared__ float s_den[kMaxJackBlocks];

    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        s_num[b] = 0.0f;
        s_den[b] = 0.0f;
    }
    __syncthreads();

    const int I = d_cands[c].i;
    const int J = d_cands[c].j;
    const uint32_t* rA0 = bp0 + static_cast<size_t>(I) * W;
    const uint32_t* rA1 = bp1 + static_cast<size_t>(I) * W;
    const uint32_t* rA2 = bp2 + static_cast<size_t>(I) * W;
    const uint32_t* rB0 = bp0 + static_cast<size_t>(J) * W;
    const uint32_t* rB1 = bp1 + static_cast<size_t>(J) * W;
    const uint32_t* rB2 = bp2 + static_cast<size_t>(J) * W;

    for (int w = threadIdx.x; w < W; w += blockDim.x) {
        const int b = static_cast<int>(d_word_block[w]);
        if (b < 0 || b >= n_blocks) continue;
        const uint32_t a0 = rA0[w], a1 = rA1[w], a2 = rA2[w];
        const uint32_t b0 = rB0[w], b1 = rB1[w], b2 = rB2[w];
        const uint32_t nma = a0 | a1 | a2;
        const uint32_t nmb = b0 | b1 | b2;
        const uint32_t both = nma & nmb;
        if (!both) continue;
        const int ns = __popc(both);
        const int i0 = __popc((a0 & b2) | (a2 & b0));
        const int ah = __popc((a1 & nmb) | (b1 & nma));
        atomicAdd(&s_den[b], static_cast<float>(ns));
        atomicAdd(&s_num[b], static_cast<float>(i0) + 0.5f * static_cast<float>(ah));
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        double N_tot = 0.0, Y_tot = 0.0;
        int g = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (s_den[b] > 0.0f) {
                N_tot += static_cast<double>(s_den[b]);
                Y_tot += static_cast<double>(s_num[b]);
                ++g;
            }
        }
        if (g >= 10 && N_tot > 0.0) {
            const double theta = Y_tot / N_tot;
            double sum_w = 0.0;
            for (int b = 0; b < n_blocks; ++b) {
                const double mb = static_cast<double>(s_den[b]);
                if (mb <= 0.0 || mb >= N_tot) continue;
                const double th_j = (Y_tot - static_cast<double>(s_num[b])) / (N_tot - mb);
                sum_w += (1.0 - mb / N_tot) * th_j;
            }
            const double theta_J = static_cast<double>(g) * theta - sum_w;
            double var = 0.0;
            for (int b = 0; b < n_blocks; ++b) {
                const double mb = static_cast<double>(s_den[b]);
                if (mb <= 0.0 || mb >= N_tot) continue;
                const double hb = N_tot / mb;
                const double th_j = (Y_tot - static_cast<double>(s_num[b])) / (N_tot - mb);
                const double ps = hb * theta - (hb - 1.0) * th_j;
                const double diff = ps - theta_J;
                var += (diff * diff) / (hb - 1.0);
            }
            const double se = sqrt(var / static_cast<double>(g));
            const double p0_exp = static_cast<double>(d_cands[c].p0_exp);
            d_cands[c].se_jack = static_cast<float>(se);
            d_cands[c].z_jack = (se > 1e-9) ? static_cast<float>((p0_exp - theta) / se) : 0.0f;
        }
    }
}

static double haversine_km(double lat1, double lon1, double lat2, double lon2) {
    constexpr double kDeg = 3.14159265358979323846 / 180.0;
    const double dlat = (lat2 - lat1) * kDeg;
    const double dlon = (lon2 - lon1) * kDeg;
    const double a = std::sin(dlat * 0.5) * std::sin(dlat * 0.5) +
                     std::cos(lat1 * kDeg) * std::cos(lat2 * kDeg) *
                     std::sin(dlon * 0.5) * std::sin(dlon * 0.5);
    return 6371.0088 * 2.0 * std::atan2(std::sqrt(a), std::sqrt(std::max(0.0, 1.0 - a)));
}

static double hist_rank_p0(const uint32_t* h, uint64_t target_rank, uint64_t* out_cnt) {
    uint64_t tot = 0;
    for (int b = 0; b < kHistBins; ++b) tot += h[b];
    if (out_cnt) *out_cnt = tot;
    if (tot == 0) return 0.25;
    const uint64_t rk = std::min(target_rank, tot / 2);
    uint64_t acc = 0;
    for (int b = 0; b < kHistBins; ++b) {
        acc += h[b];
        if (acc > rk) {
            return static_cast<double>(kHistMin) + (static_cast<double>(b) + 0.5) * static_cast<double>(kHistStep);
        }
    }
    return 0.25;
}

static std::string classify_ancient_degree(double p0_norm, int32_t n_snps, int32_t n_ibs0,
                                           int32_t n_het_a, int32_t n_het_b) {
    if (p0_norm < 0.625) return "Identical/Twin";
    if (p0_norm < 0.8125) {
        if (n_het_a > 2000 && n_het_b > 2000) {
            const double ibs0_r = static_cast<double>(n_ibs0) / std::max(1, n_snps);
            return (ibs0_r < 0.005) ? "1st-degree (PO)" : "1st-degree (FS)";
        }
        return "1st-degree";
    }
    if (p0_norm < 0.90625) return "2nd-degree";
    if (p0_norm <= 0.945)  return "3rd-degree";
    return "Unrelated";
}

} // namespace

std::vector<AncientKinHit> scan_ancient_kin_gpu(const DatasetIndex& ds,
                                                const std::vector<AncientSampleMeta>& samples,
                                                const AncientKinConfig& cfg,
                                                AncientKinStats* out_stats) {
    const int N = static_cast<int>(samples.size());
    const int M = ds.n_snp;
    if (N < 2) return {};
    const int W = (M + 31) / 32;
    const size_t bpr = static_cast<size_t>((M + 3) / 4);

    AncientKinStats stats;

    // 1. Load packed 2-bit rows for the N selected ancient skeletons
    Timer t_io;
    std::vector<int> ind_indices(N);
    for (int i = 0; i < N; ++i) ind_indices[i] = samples[i].ds_ind_idx;
    std::vector<uint8_t> h_packed;
    load_individuals_packed(ds, ind_indices, h_packed);

    std::vector<uint8_t> h_auto;
    auto blocks = build_jackknife_blocks(ds.snps, 0.05, true, &h_auto);
    const int n_blocks = std::min(blocks.n_blocks, kMaxJackBlocks);
    std::vector<int16_t> h_word_block(W, -1);
    for (int w = 0; w < W; ++w) {
        int s = w * 32;
        if (s < M) {
            int b = blocks.snp_to_block[s];
            if (b >= 0 && b < n_blocks) h_word_block[w] = static_cast<int16_t>(b);
        }
    }
    stats.ms_io = t_io.ms();

    // 2. Build bitplanes directly on GPU in 2048-individual streaming chunks (peak VRAM ~3.6 GB!)
    uint8_t* d_auto = nullptr;
    uint32_t *d_bp0 = nullptr, *d_bp1 = nullptr, *d_bp2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_auto, M));
    CUDA_CHECK(cudaMemcpy(d_auto, h_auto.data(), M, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_bp0, static_cast<size_t>(N) * W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_bp1, static_cast<size_t>(N) * W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_bp2, static_cast<size_t>(N) * W * sizeof(uint32_t)));

    constexpr int kChunk = 2048;
    uint8_t* d_chunk = nullptr;
    CUDA_CHECK(cudaMalloc(&d_chunk, static_cast<size_t>(kChunk) * bpr));
    for (int off = 0; off < N; off += kChunk) {
        const int cn = std::min(kChunk, N - off);
        CUDA_CHECK(cudaMemcpy(d_chunk, h_packed.data() + static_cast<size_t>(off) * bpr,
                              static_cast<size_t>(cn) * bpr, cudaMemcpyHostToDevice));
        build_bitplanes_kernel<<<dim3((W + 255) / 256, cn), 256>>>(
            d_chunk, bpr, cn, M, W, d_auto,
            d_bp0 + static_cast<size_t>(off) * W,
            d_bp1 + static_cast<size_t>(off) * W,
            d_bp2 + static_cast<size_t>(off) * W);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_chunk);
    cudaFree(d_auto);
    // Free 2.1 GB host packed buffer now that bitplanes live in VRAM
    h_packed.clear();
    h_packed.shrink_to_fit();

    // 3. Prepare dates, 3D unit-sphere coordinates, and active tile list
    std::vector<float> h_date(N), h_ux(N, 0.0f), h_uy(N, 0.0f), h_uz(N, 0.0f);
    std::vector<uint8_t> h_has_coord(N, 0);
    constexpr double kDeg = 3.14159265358979323846 / 180.0;
    for (int i = 0; i < N; ++i) {
        h_date[i] = static_cast<float>(samples[i].date_bp);
        if (samples[i].has_coords) {
            const double la = samples[i].lat * kDeg;
            const double lo = samples[i].lon * kDeg;
            h_ux[i] = static_cast<float>(std::cos(la) * std::cos(lo));
            h_uy[i] = static_cast<float>(std::cos(la) * std::sin(lo));
            h_uz[i] = static_cast<float>(std::sin(la));
            h_has_coord[i] = 1;
        }
    }

    const int n_tiles = (N + kRelTile - 1) / kRelTile;
    std::vector<int2> h_active_tiles;
    for (int ta = 0; ta < n_tiles; ++ta) {
        const int a0 = ta * kRelTile;
        const int a1 = std::min(N - 1, a0 + kRelTile - 1);
        float minA = h_date[a0], maxA = h_date[a0];
        for (int k = a0 + 1; k <= a1; ++k) {
            minA = std::min(minA, h_date[k]);
            maxA = std::max(maxA, h_date[k]);
        }
        for (int tb = ta; tb < n_tiles; ++tb) {
            const int b0 = tb * kRelTile;
            const int b1 = std::min(N - 1, b0 + kRelTile - 1);
            if (cfg.date_window_yr > 0.0) {
                float minB = h_date[b0], maxB = h_date[b0];
                for (int k = b0 + 1; k <= b1; ++k) {
                    minB = std::min(minB, h_date[k]);
                    maxB = std::max(maxB, h_date[k]);
                }
                if (minB - maxA > static_cast<float>(cfg.date_window_yr) ||
                    minA - maxB > static_cast<float>(cfg.date_window_yr)) {
                    continue;
                }
            }
            h_active_tiles.push_back(make_int2(ta, tb));
        }
    }
    stats.total_tiles = static_cast<long long>(n_tiles) * (n_tiles + 1) / 2;
    stats.active_tiles = static_cast<long long>(h_active_tiles.size());

    int2* d_tiles = nullptr;
    float *d_date = nullptr, *d_ux = nullptr, *d_uy = nullptr, *d_uz = nullptr, *d_p0_bg = nullptr;
    uint8_t* d_has_coord = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tiles, h_active_tiles.size() * sizeof(int2)));
    CUDA_CHECK(cudaMalloc(&d_date, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ux, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_uy, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_uz, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_has_coord, N * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_p0_bg, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_tiles, h_active_tiles.data(), h_active_tiles.size() * sizeof(int2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_date, h_date.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ux, h_ux.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uy, h_uy.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uz, h_uz.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_has_coord, h_has_coord.data(), N * sizeof(uint8_t), cudaMemcpyHostToDevice));

    // 4. Pass 1: Strided regional P0_bg calibration
    Timer t_p1;
    const size_t hist_elems = static_cast<size_t>(N) * kHistBins;
    uint32_t *d_hist_reg = nullptr, *d_hist_all = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hist_reg, hist_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_hist_all, hist_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_hist_reg, 0, hist_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_hist_all, 0, hist_elems * sizeof(uint32_t)));

    const int bg_stride = 8;
    const int min_snps_sub = std::max(2000, cfg.min_snps / (bg_stride + 2));
    // Regional cross-site peer window [25 km, bg_radius_km] (default 1000 km for unbiased regional median!)
    const double min_bg_rad = 25.0 / 6371.0088;
    const double max_bg_rad = std::min(cfg.bg_radius_km / 6371.0088, 3.14159265358979323846);
    const float min_bg_chord2 = static_cast<float>(4.0 * std::sin(min_bg_rad * 0.5) * std::sin(min_bg_rad * 0.5));
    const float max_bg_chord2 = static_cast<float>(4.0 * std::sin(max_bg_rad * 0.5) * std::sin(max_bg_rad * 0.5));

    if (!h_active_tiles.empty()) {
        ancient_p0_bg_hist_kernel<<<static_cast<int>(h_active_tiles.size()), dim3(kRelTile, kRelTile)>>>(
            d_bp0, d_bp1, d_bp2, d_tiles, static_cast<int>(h_active_tiles.size()),
            N, W, bg_stride, d_date, d_ux, d_uy, d_uz, d_has_coord,
            static_cast<float>(cfg.date_window_yr), min_bg_chord2, max_bg_chord2, min_snps_sub,
            d_hist_reg, d_hist_all);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    std::vector<uint32_t> h_hist_reg(hist_elems), h_hist_all(hist_elems);
    CUDA_CHECK(cudaMemcpy(h_hist_reg.data(), d_hist_reg, hist_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_hist_all.data(), d_hist_all, hist_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_hist_reg);
    cudaFree(d_hist_all);

    std::vector<float> h_p0_bg(N, 0.25f);
    stats.p0_bg.resize(N, 0.25);
    for (int i = 0; i < N; ++i) {
        uint64_t cnt_reg = 0, cnt_all = 0;
        // Exact median P0 among regional cross-site peers [25 km, bg_radius_km] (unbiased for dense
        // Europe/Anatolia/Levant!), capped by the 60th-lowest global peer (for isolates/low-diversity
        // cohorts) so neither Europe gets tail-shrunk nor isolates get inflated!
        double m_reg = hist_rank_p0(&h_hist_reg[static_cast<size_t>(i) * kHistBins], UINT64_MAX / 2, &cnt_reg);
        double m_k60 = hist_rank_p0(&h_hist_all[static_cast<size_t>(i) * kHistBins], 60, &cnt_all);
        double bg = 0.245;
        if (cnt_reg >= 25 && cnt_all >= 80) bg = std::min(m_reg, m_k60);
        else if (cnt_reg >= 15) bg = m_reg;
        else if (cnt_all >= 10) bg = m_k60;
        bg = std::max(0.05, std::min(0.35, bg));
        h_p0_bg[i] = static_cast<float>(bg);
        stats.p0_bg[i] = bg;
    }
    CUDA_CHECK(cudaMemcpy(d_p0_bg, h_p0_bg.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    stats.ms_pass1_bg = t_p1.ms();

    // 5. Pass 2: Full-genome 584K-SNP date-windowed bitplane scan
    Timer t_p2;
    AncientCandDev* d_cands = nullptr;
    int* d_n_cands = nullptr;
    unsigned long long* d_pairs_eval = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cands, static_cast<size_t>(cfg.max_cands) * sizeof(AncientCandDev)));
    CUDA_CHECK(cudaMalloc(&d_n_cands, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pairs_eval, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_n_cands, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_pairs_eval, 0, sizeof(unsigned long long)));

    if (!h_active_tiles.empty()) {
        ancient_kin_full_kernel<<<static_cast<int>(h_active_tiles.size()), dim3(kRelTile, kRelTile)>>>(
            d_bp0, d_bp1, d_bp2, d_tiles, static_cast<int>(h_active_tiles.size()),
            N, W, d_date, d_p0_bg,
            static_cast<float>(cfg.date_window_yr), cfg.min_snps,
            static_cast<float>(cfg.max_p0_norm),
            d_cands, cfg.max_cands, d_n_cands, d_pairs_eval);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    int raw_cands = 0;
    unsigned long long pairs_eval = 0;
    CUDA_CHECK(cudaMemcpy(&raw_cands, d_n_cands, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&pairs_eval, d_pairs_eval, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    stats.pairs_evaluated = static_cast<long long>(pairs_eval);
    stats.raw_candidates = raw_cands;
    stats.overflowed = (raw_cands > cfg.max_cands);
    const int n_cands = std::min(raw_cands, cfg.max_cands);
    stats.ms_pass2_scan = t_p2.ms();

    // 6. Pass 3: Exact GPU 5-cM weighted block-jackknife SE & Z-score for ALL candidates!
    Timer t_p3;
    std::vector<AncientCandDev> h_cands(n_cands);
    if (n_cands > 0) {
        int16_t* d_wb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_wb, W * sizeof(int16_t)));
        CUDA_CHECK(cudaMemcpy(d_wb, h_word_block.data(), W * sizeof(int16_t), cudaMemcpyHostToDevice));
        verify_ancient_kin_jackknife_kernel<<<n_cands, 256>>>(
            d_bp0, d_bp1, d_bp2, d_wb, W, n_blocks, d_cands, n_cands);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_cands.data(), d_cands,
                              static_cast<size_t>(n_cands) * sizeof(AncientCandDev),
                              cudaMemcpyDeviceToHost));
        cudaFree(d_wb);
    }
    stats.ms_pass3_jack = t_p3.ms();

    cudaFree(d_bp0); cudaFree(d_bp1); cudaFree(d_bp2);
    cudaFree(d_tiles); cudaFree(d_date); cudaFree(d_ux); cudaFree(d_uy); cudaFree(d_uz);
    cudaFree(d_has_coord); cudaFree(d_p0_bg);
    cudaFree(d_cands); cudaFree(d_n_cands); cudaFree(d_pairs_eval);

    // 7. Assemble verified hits
    std::vector<AncientKinHit> hits;
    hits.reserve(n_cands);
    for (int c = 0; c < n_cands; ++c) {
        const auto& r = h_cands[c];
        if (static_cast<double>(r.z_jack) < cfg.min_z_jack) continue;
        AncientKinHit h;
        h.idx_a = r.i;
        h.idx_b = r.j;
        h.n_snps = r.nsnp;
        h.n_ibs0 = r.ibs0;
        h.n_hethet = r.hethet;
        h.n_het_a = r.ha;
        h.n_het_b = r.hb;
        h.n_any_het = r.anyh;
        h.p0 = static_cast<double>(r.p0);
        h.p0_bg_a = stats.p0_bg[r.i];
        h.p0_bg_b = stats.p0_bg[r.j];
        h.p0_exp = static_cast<double>(r.p0_exp);
        h.p0_norm = static_cast<double>(r.p0_norm);
        const double mean_bg = 0.5 * (h.p0_bg_a + h.p0_bg_b);
        h.p0_norm_mean = (mean_bg > 0.0) ? (h.p0 / mean_bg) : 1.0;
        h.se_jack = static_cast<double>(r.se_jack);
        h.z_jack = static_cast<double>(r.z_jack);
        h.king = static_cast<double>(r.king);
        if (samples[r.i].has_coords && samples[r.j].has_coords) {
            h.dist_km = haversine_km(samples[r.i].lat, samples[r.i].lon,
                                     samples[r.j].lat, samples[r.j].lon);
        }
        h.date_diff_yr = std::fabs(samples[r.i].date_bp - samples[r.j].date_bp);
        h.degree = classify_ancient_degree(h.p0_norm, h.n_snps, h.n_ibs0, h.n_het_a, h.n_het_b);
        hits.push_back(std::move(h));
    }

    std::sort(hits.begin(), hits.end(), [](const AncientKinHit& a, const AncientKinHit& b) {
        if (std::fabs(a.p0_norm - b.p0_norm) > 1e-6) return a.p0_norm < b.p0_norm;
        return a.z_jack > b.z_jack;
    });

    if (out_stats) *out_stats = std::move(stats);
    return hits;
}

} // namespace steppe
