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

} // namespace steppe
