#include "fstats_gpu.cuh"
#include "common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>

namespace steppe {

namespace {

// Warp-level FP64 sum reduction using shuffle intrinsics (zero shared memory needed)
__device__ __forceinline__ double warp_reduce_sum_d(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_i(int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Block-level reduction for 256 threads (8 warps)
__device__ __forceinline__ double block_reduce_sum_d(double val, double* smem_warp) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum_d(val);
    if (lane == 0) smem_warp[wid] = val;
    __syncthreads();
    double res = (threadIdx.x < (blockDim.x >> 5)) ? smem_warp[lane] : 0.0;
    if (wid == 0) res = warp_reduce_sum_d(res);
    return res;
}

__device__ __forceinline__ int block_reduce_sum_i(int val, int* smem_warp) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum_i(val);
    if (lane == 0) smem_warp[wid] = val;
    __syncthreads();
    int res = (threadIdx.x < (blockDim.x >> 5)) ? smem_warp[lane] : 0;
    if (wid == 0) res = warp_reduce_sum_i(res);
    return res;
}

// Coalesced GPU decode from 2-bit individual-major packed genotypes -> pop-major (Q[p,s], N[p,s]).
// Grid: x = ceil(M / 256), y = P. Adjacent threads read consecutive SNPs (same/adjacent bytes -> 100% coalesced!).
__global__ void decode_pop_af_kernel(const uint8_t* __restrict__ packed,
                                     size_t bytes_per_ind,
                                     const int* __restrict__ pop_offsets,
                                     const int* __restrict__ ind_ploidy,
                                     const uint8_t* __restrict__ snp_autosome,
                                     int P, int M,
                                     float* __restrict__ Q,
                                     uint16_t* __restrict__ N) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (s >= M || p >= P) return;

    const size_t out_idx = static_cast<size_t>(p) * static_cast<size_t>(M) + static_cast<size_t>(s);
    if (snp_autosome[s] == 0) {
        Q[out_idx] = 0.0f;
        N[out_idx] = 0;
        return;
    }

    const int g_begin = pop_offsets[p];
    const int g_end   = pop_offsets[p + 1];
    const size_t byte_off = static_cast<size_t>(s >> 2);
    const int shift = (3 - (s & 3)) * 2;

    int ac_twice = 0; // sum in units of 1 allele (exact integer!)
    int n_alleles = 0;

    for (int g = g_begin; g < g_end; ++g) {
        const uint8_t byte = packed[static_cast<size_t>(g) * bytes_per_ind + byte_off];
        const uint8_t code = (byte >> shift) & 3u;
        if (code != 3u) {
            const int pl = ind_ploidy[g];
            if (pl == 1) {
                // Pseudo-haploid: code 0 -> 0/1, code 2 -> 1/1 (code 1 -> 0.5 handled safely via code>>1)
                ac_twice += (code >> 1);
                n_alleles += 1;
            } else {
                // Diploid: code 0,1,2 out of 2 alleles
                ac_twice += static_cast<int>(code);
                n_alleles += 2;
            }
        }
    }

    if (n_alleles > 0) {
        Q[out_idx] = static_cast<float>(static_cast<double>(ac_twice) / static_cast<double>(n_alleles));
        N[out_idx] = static_cast<uint16_t>(n_alleles > 65535 ? 65535 : n_alleles);
    } else {
        Q[out_idx] = 0.0f;
        N[out_idx] = 0;
    }
}

// Exact unbiased f2(p1, p2) per (query, block): 1 CUDA block (256 threads) per (q, blk)
__global__ void f2_block_kernel(const float* __restrict__ Q,
                                const uint16_t* __restrict__ N,
                                int M,
                                const int2* __restrict__ pairs, int n_pairs,
                                const int* __restrict__ blk_begin,
                                const int* __restrict__ blk_size, int n_blk,
                                bool inbreed_ok,
                                double* __restrict__ out_sum,
                                int32_t* __restrict__ out_cnt) {
    const int b = blockIdx.x;
    const int q = blockIdx.y;
    if (b >= n_blk || q >= n_pairs) return;

    const int p1 = pairs[q].x;
    const int p2 = pairs[q].y;
    const int s0 = blk_begin[b];
    const int sz = blk_size[b];

    const float* Q1 = Q + static_cast<size_t>(p1) * M;
    const float* Q2 = Q + static_cast<size_t>(p2) * M;
    const uint16_t* N1 = N + static_cast<size_t>(p1) * M;
    const uint16_t* N2 = N + static_cast<size_t>(p2) * M;

    double lsum = 0.0;
    int lcnt = 0;

    for (int i = threadIdx.x; i < sz; i += blockDim.x) {
        const int s = s0 + i;
        const int n1 = static_cast<int>(N1[s]);
        const int n2 = static_cast<int>(N2[s]);
        if (n1 == 0 || n2 == 0) continue;
        if (!inbreed_ok && (n1 < 2 || n2 < 2)) continue;

        const double a = static_cast<double>(Q1[s]);
        const double bb = static_cast<double>(Q2[s]);
        const double d = a - bb;
        const double h1 = (n1 >= 2) ? (a * (1.0 - a) / static_cast<double>(n1 - 1)) : 0.0;
        const double h2 = (n2 >= 2) ? (bb * (1.0 - bb) / static_cast<double>(n2 - 1)) : 0.0;
        lsum += d * d - h1 - h2;
        lcnt += 1;
    }

    __shared__ double smem_d[8];
    __shared__ int smem_i[8];
    double tsum = block_reduce_sum_d(lsum, smem_d);
    int tcnt = block_reduce_sum_i(lcnt, smem_i);

    if (threadIdx.x == 0) {
        out_sum[static_cast<size_t>(q) * n_blk + b] = tsum;
        out_cnt[static_cast<size_t>(q) * n_blk + b] = tcnt;
    }
}

// Exact unbiased Patterson (2012) f3(C; A, B) per (query, block)
__global__ void f3_block_kernel(const float* __restrict__ Q,
                                const uint16_t* __restrict__ N,
                                int M,
                                const int3* __restrict__ triples, int n_triples,
                                const int* __restrict__ blk_begin,
                                const int* __restrict__ blk_size, int n_blk,
                                bool inbreed_ok,
                                double* __restrict__ out_sum,
                                int32_t* __restrict__ out_cnt) {
    const int b = blockIdx.x;
    const int q = blockIdx.y;
    if (b >= n_blk || q >= n_triples) return;

    const int pC = triples[q].x;
    const int pA = triples[q].y;
    const int pB = triples[q].z;
    const int s0 = blk_begin[b];
    const int sz = blk_size[b];

    const float* QC = Q + static_cast<size_t>(pC) * M;
    const float* QA = Q + static_cast<size_t>(pA) * M;
    const float* QB = Q + static_cast<size_t>(pB) * M;
    const uint16_t* NC = N + static_cast<size_t>(pC) * M;
    const uint16_t* NA = N + static_cast<size_t>(pA) * M;
    const uint16_t* NB = N + static_cast<size_t>(pB) * M;

    double lsum = 0.0;
    int lcnt = 0;

    for (int i = threadIdx.x; i < sz; i += blockDim.x) {
        const int s = s0 + i;
        const int nc = static_cast<int>(NC[s]);
        const int na = static_cast<int>(NA[s]);
        const int nb = static_cast<int>(NB[s]);
        if (nc == 0 || na == 0 || nb == 0) continue;
        if (!inbreed_ok && nc < 2) continue;

        const double c = static_cast<double>(QC[s]);
        const double a = static_cast<double>(QA[s]);
        const double bb = static_cast<double>(QB[s]);
        const double hc = (nc >= 2) ? (c * (1.0 - c) / static_cast<double>(nc - 1)) : 0.0;
        lsum += (c - a) * (c - bb) - hc;
        lcnt += 1;
    }

    __shared__ double smem_d[8];
    __shared__ int smem_i[8];
    double tsum = block_reduce_sum_d(lsum, smem_d);
    int tcnt = block_reduce_sum_i(lcnt, smem_i);

    if (threadIdx.x == 0) {
        out_sum[static_cast<size_t>(q) * n_blk + b] = tsum;
        out_cnt[static_cast<size_t>(q) * n_blk + b] = tcnt;
    }
}

// Direct exact f4(A, B; C, D) and D(A, B; C, D) numerator + denominator per (query, block)
__global__ void f4_dstat_block_kernel(const float* __restrict__ Q,
                                      const uint16_t* __restrict__ N,
                                      int M,
                                      const int4* __restrict__ quads, int n_quads,
                                      const int* __restrict__ blk_begin,
                                      const int* __restrict__ blk_size, int n_blk,
                                      double* __restrict__ out_num,
                                      double* __restrict__ out_den,
                                      int32_t* __restrict__ out_cnt) {
    const int b = blockIdx.x;
    const int q = blockIdx.y;
    if (b >= n_blk || q >= n_quads) return;

    const int p1 = quads[q].x;
    const int p2 = quads[q].y;
    const int p3 = quads[q].z;
    const int p4 = quads[q].w;
    const int s0 = blk_begin[b];
    const int sz = blk_size[b];

    const float* Q1 = Q + static_cast<size_t>(p1) * M;
    const float* Q2 = Q + static_cast<size_t>(p2) * M;
    const float* Q3 = Q + static_cast<size_t>(p3) * M;
    const float* Q4 = Q + static_cast<size_t>(p4) * M;
    const uint16_t* N1 = N + static_cast<size_t>(p1) * M;
    const uint16_t* N2 = N + static_cast<size_t>(p2) * M;
    const uint16_t* N3 = N + static_cast<size_t>(p3) * M;
    const uint16_t* N4 = N + static_cast<size_t>(p4) * M;

    double lnum = 0.0;
    double lden = 0.0;
    int lcnt = 0;

    for (int i = threadIdx.x; i < sz; i += blockDim.x) {
        const int s = s0 + i;
        if (N1[s] == 0 || N2[s] == 0 || N3[s] == 0 || N4[s] == 0) continue;
        const double a = static_cast<double>(Q1[s]);
        const double bb = static_cast<double>(Q2[s]);
        const double c = static_cast<double>(Q3[s]);
        const double d = static_cast<double>(Q4[s]);
        lnum += (a - bb) * (c - d);
        lden += (a + bb - 2.0 * a * bb) * (c + d - 2.0 * c * d);
        lcnt += 1;
    }

    __shared__ double smem_d[8];
    __shared__ int smem_i[8];
    double tnum = block_reduce_sum_d(lnum, smem_d);
    __syncthreads();
    double tden = block_reduce_sum_d(lden, smem_d);
    int tcnt = block_reduce_sum_i(lcnt, smem_i);

    if (threadIdx.x == 0) {
        const size_t idx = static_cast<size_t>(q) * n_blk + b;
        out_num[idx] = tnum;
        out_den[idx] = tden;
        out_cnt[idx] = tcnt;
    }
}

// ============================================================================================
// Fused Direct-from-Genotypes F4 Block Tensor Kernel (ZERO f2 split!)
//
// Computes EXACT 4-pop overlap (allsnps: YES) OR exact joint overlap (allsnps: NO):
//   sum[blk, a, b] = sum_{s in blk: valid} (Q[T, s] - Q[L[a], s]) * (Q[O, s] - Q[R[b], s])
//   cnt[blk, a, b] = sum_{s in blk: valid} 1
//
// Tiling: 16x16 threads per block, each thread computes one (a, b) entry of a 16x16 output tile
// for one jackknife block `blk`, staging K_TILE=32 SNPs of (U, V_L) and (W, V_R) into shared
// memory with coalesced loads, accumulating sums in FP64 (`double`) and counts via `__popc`!
// ============================================================================================
constexpr int kTileAB = 16;
constexpr int kTileS  = 32;

__global__ void f4_tensor_tiled_kernel(const float* __restrict__ Q,
                                       const uint16_t* __restrict__ N,
                                       int M,
                                       int anchor_T,
                                       const int* __restrict__ L_pops, int nL,
                                       int anchor_O,
                                       const int* __restrict__ R_pops, int nR,
                                       const int* __restrict__ blk_begin,
                                       const int* __restrict__ blk_size, int n_blk,
                                       const int* __restrict__ joint_pops, int n_joint,
                                       double* __restrict__ out_sum,
                                       int32_t* __restrict__ out_cnt) {
    const int blk = blockIdx.x;
    const int tileA = blockIdx.y * kTileAB;
    const int tileB = blockIdx.z * kTileAB;

    const int ta = threadIdx.y; // 0..15
    const int tb = threadIdx.x; // 0..15
    const int tid = ta * kTileAB + tb; // 0..255

    const int a = tileA + ta;
    const int b = tileB + tb;
    const int s0 = blk_begin[blk];
    const int sz = blk_size[blk];

    __shared__ float sU[kTileAB][kTileS];
    __shared__ float sW[kTileAB][kTileS];
    __shared__ uint32_t sVL[kTileAB]; // 32-bit bitmask of validity across the 32 staged SNPs!
    __shared__ uint32_t sVR[kTileAB];
    __shared__ float sQT[kTileS];
    __shared__ float sQO[kTileS];
    __shared__ uint32_t sBaseValid; // bit k = 1 iff anchor T, anchor O, and all joint_pops valid at SNP k

    const float* QT_ptr = Q + static_cast<size_t>(anchor_T) * M;
    const float* QO_ptr = Q + static_cast<size_t>(anchor_O) * M;
    const uint16_t* NT_ptr = N + static_cast<size_t>(anchor_T) * M;
    const uint16_t* NO_ptr = N + static_cast<size_t>(anchor_O) * M;

    double acc_sum = 0.0;
    int32_t acc_cnt = 0;

    for (int off = 0; off < sz; off += kTileS) {
        const int chunk = min(kTileS, sz - off);

        // 1) First warp (tid 0..31) loads anchors T, O and optional joint-intersection mask
        if (tid < kTileS) {
            bool ok = false;
            float qt = 0.0f, qo = 0.0f;
            if (tid < chunk) {
                const int s = s0 + off + tid;
                if (NT_ptr[s] > 0 && NO_ptr[s] > 0) {
                    ok = true;
                    for (int jp = 0; jp < n_joint; ++jp) {
                        if (N[static_cast<size_t>(joint_pops[jp]) * M + s] == 0) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        qt = QT_ptr[s];
                        qo = QO_ptr[s];
                    }
                }
            }
            sQT[tid] = qt;
            sQO[tid] = qo;
            uint32_t bmask = __ballot_sync(0xffffffffu, ok);
            if (tid == 0) sBaseValid = bmask;
        }
        __syncthreads();

        const uint32_t base_valid = sBaseValid;
        if (base_valid == 0u) {
            __syncthreads();
            continue;
        }

        // 2) Stage 16 rows of U (left diffs) using 8 warps? Even cleaner: 256 threads = 8 warps:
        //    Each row r in 0..15 has 32 SNPs -> 16*32 = 512 elements.
        //    Let each of the 8 warps handle 2 rows of U and 2 rows of W!
        //    Warp w (0..7) handles rows r = w and r = w + 8, lane = 0..31 = SNP k!
        //    That gives 100% COALESCED loads along SNP k AND single-instruction __ballot_sync!
        const int wid = tid >> 5;   // 0..7
        const int lane = tid & 31;  // 0..31 = SNP within chunk

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = wid + pass * 8; // 0..15
            const int ga = tileA + r;
            bool v_ok = false;
            float uval = 0.0f;
            if (ga < nL && lane < chunk && ((base_valid >> lane) & 1u)) {
                const int pL = L_pops[ga];
                const int s = s0 + off + lane;
                if (N[static_cast<size_t>(pL) * M + s] > 0) {
                    v_ok = true;
                    uval = sQT[lane] - Q[static_cast<size_t>(pL) * M + s];
                }
            }
            sU[r][lane] = uval;
            uint32_t vmask = __ballot_sync(0xffffffffu, v_ok);
            if (lane == 0) sVL[r] = vmask;

            const int gb = tileB + r;
            bool vr_ok = false;
            float wval = 0.0f;
            if (gb < nR && lane < chunk && ((base_valid >> lane) & 1u)) {
                const int pR = R_pops[gb];
                const int s = s0 + off + lane;
                if (N[static_cast<size_t>(pR) * M + s] > 0) {
                    vr_ok = true;
                    wval = sQO[lane] - Q[static_cast<size_t>(pR) * M + s];
                }
            }
            sW[r][lane] = wval;
            uint32_t wmask = __ballot_sync(0xffffffffu, vr_ok);
            if (lane == 0) sVR[r] = wmask;
        }
        __syncthreads();

        // 3) Compute dot product in FP64 + exact valid count in 1 __popc instruction!
        if (a < nL && b < nR) {
            const uint32_t both = sVL[ta] & sVR[tb];
            if (both != 0u) {
                acc_cnt += __popc(both);
                #pragma unroll
                for (int k = 0; k < kTileS; ++k) {
                    acc_sum += static_cast<double>(sU[ta][k]) * static_cast<double>(sW[tb][k]);
                }
            }
        }
        __syncthreads();
    }

    if (a < nL && b < nR) {
        const size_t idx = (static_cast<size_t>(blk) * nL + a) * nR + b;
        out_sum[idx] = acc_sum;
        out_cnt[idx] = acc_cnt;
    }
}

} // namespace

GpuCohort::~GpuCohort() { release(); }

void GpuCohort::release() {
    if (d_Q_) { cudaFree(d_Q_); d_Q_ = nullptr; }
    if (d_N_) { cudaFree(d_N_); d_N_ = nullptr; }
    if (d_block_begin_) { cudaFree(d_block_begin_); d_block_begin_ = nullptr; }
    if (d_block_size_) { cudaFree(d_block_size_); d_block_size_ = nullptr; }
    n_pop_ = n_snp_ = n_blocks_ = 0;
}

void GpuCohort::upload_and_decode(const PackedCohort& cohort) {
    release();
    n_pop_ = cohort.n_pop;
    n_snp_ = cohort.n_snp;
    n_blocks_ = cohort.blocks.n_blocks;
    h_block_begin_ = cohort.blocks.block_begin;
    h_block_size_ = cohort.blocks.block_size;

    const size_t pm = static_cast<size_t>(n_pop_) * static_cast<size_t>(n_snp_);
    CUDA_CHECK(cudaMalloc(&d_Q_, pm * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_N_, pm * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_block_begin_, n_blocks_ * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_block_size_, n_blocks_ * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_block_begin_, h_block_begin_.data(), n_blocks_ * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_block_size_, h_block_size_.data(), n_blocks_ * sizeof(int), cudaMemcpyHostToDevice));

    // Transient upload of 2-bit packed genotypes + metadata, decode on GPU, free transient buffers
    uint8_t* d_packed = nullptr;
    int* d_offsets = nullptr;
    int* d_ploidy = nullptr;
    uint8_t* d_auto = nullptr;

    CUDA_CHECK(cudaMalloc(&d_packed, cohort.packed.size()));
    CUDA_CHECK(cudaMalloc(&d_offsets, cohort.pop_offsets.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ploidy, cohort.ind_ploidy.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_auto, cohort.snp_autosome.size()));

    CUDA_CHECK(cudaMemcpy(d_packed, cohort.packed.data(), cohort.packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offsets, cohort.pop_offsets.data(), cohort.pop_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ploidy, cohort.ind_ploidy.data(), cohort.ind_ploidy.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_auto, cohort.snp_autosome.data(), cohort.snp_autosome.size(), cudaMemcpyHostToDevice));

    dim3 block(256, 1);
    dim3 grid((n_snp_ + 255) / 256, n_pop_);
    decode_pop_af_kernel<<<grid, block>>>(d_packed, cohort.bytes_per_ind, d_offsets, d_ploidy,
                                          d_auto, n_pop_, n_snp_, d_Q_, d_N_);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_packed);
    cudaFree(d_offsets);
    cudaFree(d_ploidy);
    cudaFree(d_auto);
}

// Exact Busing et al. (1999) / ADMIXTOOLS weighted block jackknife
FStatResult weighted_jackknife_ratio(const double* blk_num,
                                     const double* blk_den,
                                     const int32_t* blk_cnt,
                                     int n_blocks,
                                     bool is_ratio) {
    FStatResult r;
    double tot_num = 0.0;
    double tot_den = 0.0;
    long long tot_cnt = 0;
    int B = 0;
    for (int b = 0; b < n_blocks; ++b) {
        if (blk_cnt[b] <= 0) continue;
        tot_num += blk_num[b];
        if (is_ratio) tot_den += blk_den[b];
        tot_cnt += blk_cnt[b];
        ++B;
    }
    r.num = tot_num;
    r.den = is_ratio ? tot_den : static_cast<double>(tot_cnt);
    r.n_snps = tot_cnt;
    r.n_blocks = B;

    if (tot_cnt <= 0 || B < 2) return r;
    if (is_ratio && std::fabs(tot_den) < 1e-30) return r;

    const double theta = is_ratio ? (tot_num / tot_den) : (tot_num / static_cast<double>(tot_cnt));
    r.est = theta;

    const double N = static_cast<double>(tot_cnt);
    // Weighted jackknife mean (Busing 1999 Eq. 5)
    double sum_loo = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        if (blk_cnt[b] <= 0) continue;
        const double wb = static_cast<double>(blk_cnt[b]);
        if (wb >= N) continue;
        double th_b = is_ratio
            ? ((tot_num - blk_num[b]) / (tot_den - blk_den[b]))
            : ((tot_num - blk_num[b]) / (N - wb));
        sum_loo += (1.0 - wb / N) * th_b;
    }
    const double theta_j = static_cast<double>(B) * theta - sum_loo;

    // Weighted jackknife variance (Busing 1999 Eq. 6)
    double var_sum = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        if (blk_cnt[b] <= 0) continue;
        const double wb = static_cast<double>(blk_cnt[b]);
        if (wb >= N) continue;
        const double hb = N / wb;
        double th_b = is_ratio
            ? ((tot_num - blk_num[b]) / (tot_den - blk_den[b]))
            : ((tot_num - blk_num[b]) / (N - wb));
        double pseudo = hb * theta - (hb - 1.0) * th_b;
        double diff = pseudo - theta_j;
        var_sum += (diff * diff) / (hb - 1.0);
    }
    const double var = var_sum / static_cast<double>(B);
    r.se = (var > 0.0) ? std::sqrt(var) : 0.0;
    r.z = (r.se > 0.0) ? (r.est / r.se) : 0.0;
    return r;
}

std::vector<FStatResult> GpuCohort::compute_f2(const std::vector<std::pair<int, int>>& pairs,
                                               bool inbreed_ok) const {
    const int nq = static_cast<int>(pairs.size());
    std::vector<FStatResult> res(nq);
    if (nq == 0 || n_blocks_ == 0) return res;

    std::vector<int2> h_pairs(nq);
    for (int i = 0; i < nq; ++i) h_pairs[i] = make_int2(pairs[i].first, pairs[i].second);

    int2* d_pairs = nullptr;
    double* d_sum = nullptr;
    int32_t* d_cnt = nullptr;
    const size_t total = static_cast<size_t>(nq) * n_blocks_;
    CUDA_CHECK(cudaMalloc(&d_pairs, nq * sizeof(int2)));
    CUDA_CHECK(cudaMalloc(&d_sum, total * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cnt, total * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_pairs, h_pairs.data(), nq * sizeof(int2), cudaMemcpyHostToDevice));

    dim3 grid(n_blocks_, nq);
    f2_block_kernel<<<grid, 256>>>(d_Q_, d_N_, n_snp_, d_pairs, nq, d_block_begin_, d_block_size_,
                                   n_blocks_, inbreed_ok, d_sum, d_cnt);
    CUDA_CHECK(cudaGetLastError());

    std::vector<double> h_sum(total);
    std::vector<int32_t> h_cnt(total);
    CUDA_CHECK(cudaMemcpy(h_sum.data(), d_sum, total * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt, total * sizeof(int32_t), cudaMemcpyDeviceToHost));

    cudaFree(d_pairs);
    cudaFree(d_sum);
    cudaFree(d_cnt);

    for (int i = 0; i < nq; ++i) {
        res[i] = weighted_jackknife_ratio(h_sum.data() + static_cast<size_t>(i) * n_blocks_,
                                          nullptr,
                                          h_cnt.data() + static_cast<size_t>(i) * n_blocks_,
                                          n_blocks_, false);
        res[i].p1 = pairs[i].first;
        res[i].p2 = pairs[i].second;
    }
    return res;
}

std::vector<FStatResult> GpuCohort::compute_f3(const std::vector<std::array<int, 3>>& triples,
                                               bool inbreed_ok) const {
    const int nq = static_cast<int>(triples.size());
    std::vector<FStatResult> res(nq);
    if (nq == 0 || n_blocks_ == 0) return res;

    std::vector<int3> h_triples(nq);
    for (int i = 0; i < nq; ++i) h_triples[i] = make_int3(triples[i][0], triples[i][1], triples[i][2]);

    int3* d_triples = nullptr;
    double* d_sum = nullptr;
    int32_t* d_cnt = nullptr;
    const size_t total = static_cast<size_t>(nq) * n_blocks_;
    CUDA_CHECK(cudaMalloc(&d_triples, nq * sizeof(int3)));
    CUDA_CHECK(cudaMalloc(&d_sum, total * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cnt, total * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_triples, h_triples.data(), nq * sizeof(int3), cudaMemcpyHostToDevice));

    dim3 grid(n_blocks_, nq);
    f3_block_kernel<<<grid, 256>>>(d_Q_, d_N_, n_snp_, d_triples, nq, d_block_begin_, d_block_size_,
                                   n_blocks_, inbreed_ok, d_sum, d_cnt);
    CUDA_CHECK(cudaGetLastError());

    std::vector<double> h_sum(total);
    std::vector<int32_t> h_cnt(total);
    CUDA_CHECK(cudaMemcpy(h_sum.data(), d_sum, total * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt, total * sizeof(int32_t), cudaMemcpyDeviceToHost));

    cudaFree(d_triples);
    cudaFree(d_sum);
    cudaFree(d_cnt);

    for (int i = 0; i < nq; ++i) {
        res[i] = weighted_jackknife_ratio(h_sum.data() + static_cast<size_t>(i) * n_blocks_,
                                          nullptr,
                                          h_cnt.data() + static_cast<size_t>(i) * n_blocks_,
                                          n_blocks_, false);
        res[i].p1 = triples[i][0];
        res[i].p2 = triples[i][1];
        res[i].p3 = triples[i][2];
    }
    return res;
}

void GpuCohort::compute_f4_dstat(const std::vector<std::array<int, 4>>& quads,
                                 std::vector<FStatResult>& out_f4,
                                 std::vector<FStatResult>& out_d) const {
    const int nq = static_cast<int>(quads.size());
    out_f4.assign(nq, {});
    out_d.assign(nq, {});
    if (nq == 0 || n_blocks_ == 0) return;

    std::vector<int4> h_quads(nq);
    for (int i = 0; i < nq; ++i) {
        h_quads[i] = make_int4(quads[i][0], quads[i][1], quads[i][2], quads[i][3]);
    }

    int4* d_quads = nullptr;
    double *d_num = nullptr, *d_den = nullptr;
    int32_t* d_cnt = nullptr;
    const size_t total = static_cast<size_t>(nq) * n_blocks_;
    CUDA_CHECK(cudaMalloc(&d_quads, nq * sizeof(int4)));
    CUDA_CHECK(cudaMalloc(&d_num, total * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_den, total * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cnt, total * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_quads, h_quads.data(), nq * sizeof(int4), cudaMemcpyHostToDevice));

    dim3 grid(n_blocks_, nq);
    f4_dstat_block_kernel<<<grid, 256>>>(d_Q_, d_N_, n_snp_, d_quads, nq, d_block_begin_,
                                         d_block_size_, n_blocks_, d_num, d_den, d_cnt);
    CUDA_CHECK(cudaGetLastError());

    std::vector<double> h_num(total), h_den(total);
    std::vector<int32_t> h_cnt(total);
    CUDA_CHECK(cudaMemcpy(h_num.data(), d_num, total * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_den.data(), d_den, total * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt, total * sizeof(int32_t), cudaMemcpyDeviceToHost));

    cudaFree(d_quads);
    cudaFree(d_num);
    cudaFree(d_den);
    cudaFree(d_cnt);

    for (int i = 0; i < nq; ++i) {
        const size_t off = static_cast<size_t>(i) * n_blocks_;
        out_f4[i] = weighted_jackknife_ratio(h_num.data() + off, nullptr, h_cnt.data() + off, n_blocks_, false);
        out_d[i]  = weighted_jackknife_ratio(h_num.data() + off, h_den.data() + off, h_cnt.data() + off, n_blocks_, true);
        out_f4[i].p1 = out_d[i].p1 = quads[i][0];
        out_f4[i].p2 = out_d[i].p2 = quads[i][1];
        out_f4[i].p3 = out_d[i].p3 = quads[i][2];
        out_f4[i].p4 = out_d[i].p4 = quads[i][3];
    }
}

void GpuCohort::compute_f4_tensor_device(int anchor_T,
                                         const std::vector<int>& L_pops,
                                         int anchor_O,
                                         const std::vector<int>& R_pops,
                                         bool allsnps,
                                         const std::vector<int>& joint_mask_pops,
                                         double** d_out_sum,
                                         int32_t** d_out_cnt) const {
    const int nL = static_cast<int>(L_pops.size());
    const int nR = static_cast<int>(R_pops.size());
    const size_t total = static_cast<size_t>(n_blocks_) * nL * nR;

    int* d_L = nullptr;
    int* d_R = nullptr;
    int* d_joint = nullptr;
    int n_joint = allsnps ? 0 : static_cast<int>(joint_mask_pops.size());

    CUDA_CHECK(cudaMalloc(&d_L, nL * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_R, nR * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_L, L_pops.data(), nL * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_R, R_pops.data(), nR * sizeof(int), cudaMemcpyHostToDevice));

    if (n_joint > 0) {
        CUDA_CHECK(cudaMalloc(&d_joint, n_joint * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_joint, joint_mask_pops.data(), n_joint * sizeof(int), cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaMalloc(d_out_sum, total * sizeof(double)));
    CUDA_CHECK(cudaMalloc(d_out_cnt, total * sizeof(int32_t)));

    dim3 block(kTileAB, kTileAB); // 16x16 = 256 threads
    dim3 grid(n_blocks_, (nL + kTileAB - 1) / kTileAB, (nR + kTileAB - 1) / kTileAB);

    f4_tensor_tiled_kernel<<<grid, block>>>(d_Q_, d_N_, n_snp_, anchor_T, d_L, nL, anchor_O,
                                            d_R, nR, d_block_begin_, d_block_size_, n_blocks_,
                                            d_joint, n_joint, *d_out_sum, *d_out_cnt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_L);
    cudaFree(d_R);
    if (d_joint) cudaFree(d_joint);
}

F4BlockTensor GpuCohort::compute_f4_tensor(int anchor_T,
                                           const std::vector<int>& L_pops,
                                           int anchor_O,
                                           const std::vector<int>& R_pops,
                                           bool allsnps,
                                           const std::vector<int>& joint_mask_pops) const {
    F4BlockTensor t;
    t.nL = static_cast<int>(L_pops.size());
    t.nR = static_cast<int>(R_pops.size());
    t.n_blocks = n_blocks_;
    const size_t total = static_cast<size_t>(n_blocks_) * t.nL * t.nR;
    t.sum.resize(total);
    t.cnt.resize(total);
    if (total == 0) return t;

    double* d_sum = nullptr;
    int32_t* d_cnt = nullptr;
    compute_f4_tensor_device(anchor_T, L_pops, anchor_O, R_pops, allsnps, joint_mask_pops, &d_sum, &d_cnt);
    CUDA_CHECK(cudaMemcpy(t.sum.data(), d_sum, total * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(t.cnt.data(), d_cnt, total * sizeof(int32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_sum);
    cudaFree(d_cnt);
    return t;
}

} // namespace steppe
