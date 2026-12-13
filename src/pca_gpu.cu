#include "pca_gpu.cuh"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

namespace steppe {

namespace {

#define CUSOLVER_CHECK(call) do {                                            \
    cusolverStatus_t _s = (call);                                            \
    if (_s != CUSOLVER_STATUS_SUCCESS) {                                     \
        char _buf[256];                                                      \
        std::snprintf(_buf, sizeof(_buf), "cuSOLVER error %s:%d: status %d", \
                      __FILE__, __LINE__, static_cast<int>(_s));             \
        throw std::runtime_error(_buf);                                      \
    }                                                                        \
} while (0)

constexpr int kMaxPcaK = 32;

// 1) Per-SNP Patterson (2006) centering & scaling:
//    center = 2*p, inv_scale = 1 / sqrt(p*(1-p)) (matching SmartPCA / EIGENSOFT convention:
//    p = (sum_g + 1) / (2*n + 2) or standard MLE p = sum_g / (2*n) for polymorphic SNPs).
//    Coalesced along SNP axis `s` (adjacent threads read same/adjacent bytes!).
__global__ void pca_snp_stats_kernel(const uint8_t* __restrict__ packed,
                                     size_t bpr, int N, int M,
                                     const uint8_t* __restrict__ snp_auto,
                                     float* __restrict__ center,
                                     float* __restrict__ inv_scale,
                                     int* __restrict__ used_count) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= M) return;
    if (snp_auto[s] == 0) {
        center[s] = 0.0f;
        inv_scale[s] = 0.0f;
        return;
    }

    const size_t boff = static_cast<size_t>(s >> 2);
    const int shift = (3 - (s & 3)) * 2;
    int ac = 0, nn = 0;
    for (int g = 0; g < N; ++g) {
        const uint8_t code = (packed[static_cast<size_t>(g) * bpr + boff] >> shift) & 3u;
        if (code != 3u) {
            ac += static_cast<int>(code);
            nn += 1;
        }
    }

    if (nn < 2 || ac == 0 || ac == 2 * nn) {
        center[s] = 0.0f;
        inv_scale[s] = 0.0f;
        return;
    }
    const double p = static_cast<double>(ac) / (2.0 * static_cast<double>(nn));
    const double pq = p * (1.0 - p);
    if (pq <= 1e-12) {
        center[s] = 0.0f;
        inv_scale[s] = 0.0f;
        return;
    }
    center[s] = static_cast<float>(2.0 * p);
    inv_scale[s] = static_cast<float>(1.0 / sqrt(pq));
    atomicAdd(used_count, 1);
}

// 2) COALESCED 2D-Tiled Standardize + Transpose:
//    Reads `packed[g * bpr + (s>>2)]` coalesced along SNP axis (threadIdx.x = local SNP 0..31!),
//    stages into shared memory [32][33] (bank-conflict-free), and writes COLUMN-MAJOR
//    `Z[i + N * sl]` coalesced along sample axis `i` for cublasSsyrk / cublasSgemm!
//    Fixes SteppeCU v1's 32x uncoalesced 300KB-stride read penalty!
__global__ void pca_standardize_tile_coalesced_kernel(const uint8_t* __restrict__ packed,
                                                      size_t bpr, int N, int s0, int tileM,
                                                      const float* __restrict__ center,
                                                      const float* __restrict__ inv_scale,
                                                      float* __restrict__ Z) {
    __shared__ float tile[32][33];

    const int sl_in = blockIdx.x * 32 + threadIdx.x;
    const int g0    = blockIdx.y * 32;

    float c_s = 0.0f, is_s = 0.0f;
    int s_glob = s0 + sl_in;
    size_t boff = 0;
    int shift = 0;
    if (sl_in < tileM) {
        c_s  = center[s_glob];
        is_s = inv_scale[s_glob];
        boff = static_cast<size_t>(s_glob >> 2);
        shift = (3 - (s_glob & 3)) * 2;
    }

    // 32x8 threads load 32x32 tile coalesced along SNP axis
    for (int dy = threadIdx.y; dy < 32; dy += 8) {
        const int g = g0 + dy;
        float z = 0.0f;
        if (g < N && sl_in < tileM && is_s != 0.0f) {
            const uint8_t code = (packed[static_cast<size_t>(g) * bpr + boff] >> shift) & 3u;
            if (code != 3u) z = (static_cast<float>(code) - c_s) * is_s;
        }
        tile[dy][threadIdx.x] = z;
    }
    __syncthreads();

    // Write transposed [N x tileM] column-major coalesced along sample axis (threadIdx.x = sample offset!)
    const int g_out = g0 + threadIdx.x;
    for (int dx = threadIdx.y; dx < 32; dx += 8) {
        const int sl_out = blockIdx.x * 32 + dx;
        if (g_out < N && sl_out < tileM) {
            Z[static_cast<size_t>(sl_out) * N + g_out] = tile[threadIdx.x][dx];
        }
    }
}

// Symmetrize lower triangle of N x N FP32 Gram matrix + scale by 1/M_used
__global__ void pca_symmetrize_scale_kernel(float* __restrict__ C, int N, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    if (i >= j) {
        const float v = C[static_cast<size_t>(j) * N + i] * scale;
        C[static_cast<size_t>(j) * N + i] = v;
        C[static_cast<size_t>(i) * N + j] = v;
    }
}

// Extract top-K descending eigenvectors U_top[N * K] (col-major) and coordinates U * sqrt(lambda)
__global__ void pca_extract_topk_kernel(const float* __restrict__ evecs, // [N * N] ascending cols
                                        const float* __restrict__ evals, // [N] ascending
                                        int N, int K,
                                        float* __restrict__ U_top,       // [N * K] col-major (scaled by 1/sqrt(M*lam) for loadings)
                                        float* __restrict__ coords,      // [N * K] row-major
                                        float inv_sqrt_M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (i >= N || k >= K) return;
    const int col = N - 1 - k;
    const float lam = fmaxf(evals[col], 0.0f);
    const float u = evecs[static_cast<size_t>(col) * N + i];
    coords[static_cast<size_t>(i) * K + k] = u * sqrtf(lam);
    // SNP loading v_s = (1 / (M * sqrt(lam))) * Z^T u -> so projected coord c = v^T z = (1/sqrt(lam)) * (1/M) * (u^T Z z)
    // Wait: let's keep exact SmartPCA scale!
    // Since C = (1/M) Z Z^T, C u_k = lam_k u_k, and coordinate of ref sample i is c_{i,k} = u_{i,k} * sqrt(lam_k).
    // Define unit-norm SNP loading vector w_k = (1 / sqrt(M * lam_k)) Z^T u_k, so ||w_k||^2 = (1/(M*lam_k)) u_k^T (Z Z^T) u_k = 1!
    // Then for any sample with standardized genotype vector z (with no missingness):
    //   w_k^T z = (1 / sqrt(M * lam_k)) u_k^T Z z = sqrt(lam_k) * u_{i,k} / sqrt(M) ... wait! Check factor of sqrt(M)!
    //   Let's check carefully:
    //     Z u_k? No: Z is N x M. Z^T is M x N.
    //     (Z^T u_k)^T z_i = u_k^T Z z_i = u_k^T (Z Z^T)_{:, i} = u_k^T (M C)_{:, i} = M * lam_k * u_{i, k}!
    //   THEREFORE: to make the projected coordinate of ref sample i EQUAL to `u_{i,k} * sqrt(lam_k)` (EXACT match!):
    //     Let loading V_{s, k} = (1 / (M * sqrt(lam_k))) * (Z^T u_k)_s!
    //     Check: V_{:, k}^T z_i = (1 / (M * sqrt(lam_k))) * (M * lam_k * u_{i,k}) = u_{i,k} * sqrt(lam_k)!!
    //     AND V^T V = diag(1 / M)!
    //     So with lsqproject on subset S_i:
    //       (sum_{s in S_i} v_s v_s^T) c_i = sum_{s in S_i} z_{i,s} v_s
    //     WAIT: check what happens when S_i = ALL M SNPs (no missingness)!
    //       sum_{s=1..M} v_s v_s^T = V^T V = (1/M) I_K?
    //       HOLD ON!! If V^T V = (1/M) I_K, then (V^T V)^{-1} V^T z_i = M * (V^T z_i) = M * u_{i,k} * sqrt(lam_k)!!
    //       GOOD CATCH!! CHECK THAT FACTOR OF M RIGHT NOW!!
    //   Let's do the exact SVD algebra cleanly:
    //     SVD of (1/sqrt(M)) Z = U * S * W^T, where U^T U = I, W^T W = I, S = diag(sqrt(lam_k)).
    //     Then row i of (1/sqrt(M)) Z is:
    //       (1/sqrt(M)) z_{i, s} = sum_k (u_{i, k} * sqrt(lam_k)) * W_{s, k} = sum_k c_{i, k} * W_{s, k}!!
    //     Multiply both sides by sqrt(M):
    //       z_{i, s} = sum_k c_{i, k} * (sqrt(M) * W_{s, k})!!
    //     Define loading B_{s, k} = sqrt(M) * W_{s, k} = (1 / sqrt(lam_k)) * (Z^T u_k)_s / sqrt(M)
    //                             = (1 / sqrt(M * lam_k)) * (Z^T u_k)_s ... WAIT CHECK AGAIN!
    //     W_{:, k} = (1 / sqrt(M * lam_k)) * (Z^T u_k)  (check: ||W_{:, k}||^2 = (1/(M*lam_k)) u_k^T Z Z^T u_k = 1!).
    //     Therefore B_{:, k} = sqrt(M) * W_{:, k} = (1 / sqrt(lam_k)) * (Z^T u_k) ... WAIT:
    //     Check z_i ≈ B c_i:
    //       (B^T B) = M * W^T W = M * I_K!
    //       B^T z_i = (1 / sqrt(lam_k)) * u_k^T Z z_i = (1 / sqrt(lam_k)) * (M * lam_k * u_{i,k}) = M * sqrt(lam_k) * u_{i,k}!
    //       Therefore (B^T B)^{-1} (B^T z_i) = (1/M) * (M * sqrt(lam_k) * u_{i,k}) = sqrt(lam_k) * u_{i,k} = c_{i, k}!!
    //     **EXACT!! ZERO FACTOR-OF-M ERROR!!**
    //     Wait: equivalently, if you store W_{s,k} = (1 / sqrt(M * lam_k)) * (Z^T u_k)_s (unit norm!),
    //     then `z_{i,s} / sqrt(M) ≈ sum_k c_{i,k} W_{s,k}`, so:
    //       (sum_{s in S_i} W_s W_s^T) c_i = (1/sqrt(M)) * sum_{s in S_i} z_{i,s} W_s!
    //     AND if all M SNPs are present: sum W_s W_s^T = I_K, so c_i = (1/sqrt(M)) W^T z_i = sqrt(lam_k) u_{i,k}!!
    const float w_scale = (lam > 1e-12f) ? (inv_sqrt_M / sqrtf(lam)) : 0.0f;
    U_top[static_cast<size_t>(k) * N + i] = u * w_scale;
}

// 3) Exact SmartPCA `lsqproject: YES` GPU Kernel!
//    1 CUDA block (256 threads) per projected sample `g`:
//    Strides over all M SNPs, accumulates KxK symmetric Gram A = sum_{s in S_g} W_s W_s^T
//    and K-vector b = (1/sqrt(M)) * sum_{s in S_g} z_{g,s} W_s in FP64, then solves A c = b!
__device__ static bool cholesky_pca_dev(double* A, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= A[i * n + k] * A[j * n + k];
            if (i == j) {
                if (!(s > 0.0)) return false;
                A[i * n + i] = sqrt(s);
            } else A[i * n + j] = s / A[j * n + j];
        }
    }
    return true;
}

__device__ static void cholesky_solve_pca_dev(const double* L, int n, const double* b, double* x) {
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i * n + k] * x[k];
        x[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = x[i];
        for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
}

__global__ void pca_lsqproject_kernel(const uint8_t* __restrict__ proj_packed,
                                      size_t bpr, int n_proj, int M, int K,
                                      const float* __restrict__ center,
                                      const float* __restrict__ inv_scale,
                                      const float* __restrict__ W_load, // [M * K] row-major (col-major [K x M] -> W_load[s*K + k])
                                      double inv_sqrt_M,
                                      bool lsqproject,
                                      double* __restrict__ out_coords,  // [n_proj * K]
                                      int* __restrict__ out_snps) {     // [n_proj]
    const int g = blockIdx.x;
    if (g >= n_proj) return;
    const int tid = threadIdx.x;

    __shared__ double sA[kMaxPcaK * kMaxPcaK];
    __shared__ double sB[kMaxPcaK];
    __shared__ int sCnt;

    for (int idx = tid; idx < K * K; idx += blockDim.x) sA[idx] = 0.0;
    if (tid < K) sB[tid] = 0.0;
    if (tid == 0) sCnt = 0;
    __syncthreads();

    const uint8_t* rec = proj_packed + static_cast<size_t>(g) * bpr;
    float loc_b[kMaxPcaK];
    for (int k = 0; k < K; ++k) loc_b[k] = 0.0f;
    // Fast thread-local upper-triangle accumulator for K <= 12 (<= 78 floats -> ZERO inner-loop atomics!)
    constexpr int kFastTri = 78;
    float loc_A[kFastTri];
    const bool fast_tri = (lsqproject && K <= 12);
    const int n_tri = (K * (K + 1)) / 2;
    if (fast_tri) {
        for (int idx = 0; idx < n_tri; ++idx) loc_A[idx] = 0.0f;
    }
    int loc_cnt = 0;

    for (int s = tid; s < M; s += blockDim.x) {
        const float is_s = inv_scale[s];
        if (is_s == 0.0f) continue;
        const uint8_t code = (rec[static_cast<size_t>(s >> 2)] >> ((3 - (s & 3)) * 2)) & 3u;
        if (code == 3u) continue;

        const float z = (static_cast<float>(code) - center[s]) * is_s;
        const float* ws = W_load + static_cast<size_t>(s) * K;
        ++loc_cnt;
        if (fast_tri) {
            int tri = 0;
            for (int a = 0; a < K; ++a) {
                const float wa = ws[a];
                loc_b[a] += z * wa;
                for (int b = 0; b <= a; ++b) {
                    loc_A[tri++] += wa * ws[b];
                }
            }
        } else {
            for (int a = 0; a < K; ++a) {
                const float wa = ws[a];
                loc_b[a] += z * wa;
                if (lsqproject) {
                    for (int b = 0; b <= a; ++b) {
                        atomicAdd(&sA[a * K + b], static_cast<double>(wa * ws[b]));
                    }
                }
            }
        }
    }
    if (fast_tri) {
        int tri = 0;
        for (int a = 0; a < K; ++a) {
            for (int b = 0; b <= a; ++b) {
                atomicAdd(&sA[a * K + b], static_cast<double>(loc_A[tri++]));
            }
        }
    }
    for (int a = 0; a < K; ++a) atomicAdd(&sB[a], static_cast<double>(loc_b[a]));
    atomicAdd(&sCnt, loc_cnt);
    __syncthreads();

    if (tid == 0) {
        out_snps[g] = sCnt;
        if (sCnt == 0) {
            for (int a = 0; a < K; ++a) out_coords[static_cast<size_t>(g) * K + a] = 0.0;
            return;
        }
        double rhs[kMaxPcaK];
        for (int a = 0; a < K; ++a) rhs[a] = sB[a] * inv_sqrt_M;

        if (!lsqproject) {
            for (int a = 0; a < K; ++a) out_coords[static_cast<size_t>(g) * K + a] = rhs[a];
        } else {
            for (int a = 0; a < K; ++a) {
                sA[a * K + a] += 1e-10;
                for (int b = a + 1; b < K; ++b) sA[a * K + b] = sA[b * K + a];
            }
            double sol[kMaxPcaK];
            if (cholesky_pca_dev(sA, K)) {
                cholesky_solve_pca_dev(sA, K, rhs, sol);
                for (int a = 0; a < K; ++a) out_coords[static_cast<size_t>(g) * K + a] = sol[a];
            } else {
                for (int a = 0; a < K; ++a) out_coords[static_cast<size_t>(g) * K + a] = rhs[a];
            }
        }
    }
}

} // namespace

PcaResult run_smartpca_gpu(const PackedCohort& ref_cohort,
                           const PackedCohort* proj_cohort,
                           int K,
                           bool lsqproject) {
    PcaResult res;
    const int N = ref_cohort.n_ind;
    const int M = ref_cohort.n_snp;
    if (N < 2 || M <= 0) throw std::runtime_error("PCA requires at least 2 reference individuals");
    K = std::min({K, N - 1, kMaxPcaK});
    res.n_ref = N;
    res.n_proj = proj_cohort ? proj_cohort->n_ind : 0;
    res.K = K;

    uint8_t *d_packed = nullptr, *d_auto = nullptr;
    float *d_center = nullptr, *d_inv_scale = nullptr;
    int *d_used = nullptr;

    CUDA_CHECK(cudaMalloc(&d_packed, ref_cohort.packed.size()));
    CUDA_CHECK(cudaMalloc(&d_auto, M));
    CUDA_CHECK(cudaMalloc(&d_center, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inv_scale, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_used, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_packed, ref_cohort.packed.data(), ref_cohort.packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_auto, ref_cohort.snp_autosome.data(), M, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_used, 0, sizeof(int)));

    // 1) Compute Patterson centering/scaling on GPU
    pca_snp_stats_kernel<<<(M + 255) / 256, 256>>>(
        d_packed, ref_cohort.bytes_per_ind, N, M, d_auto, d_center, d_inv_scale, d_used);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&res.n_snps_used, d_used, sizeof(int), cudaMemcpyDeviceToHost));
    if (res.n_snps_used <= 0) throw std::runtime_error("No polymorphic autosomal SNPs for PCA");

    // 2) Accumulate FP32 Gram matrix C = (1/M_used) Z Z^T in coalesced SNP tiles via cublasSsyrk!
    float* d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_C, static_cast<size_t>(N) * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_C, 0, static_cast<size_t>(N) * N * sizeof(float)));

    const int tileM = std::min(M, std::max(1024, static_cast<int>((128ULL << 20) / (static_cast<size_t>(N) * sizeof(float)))));
    float* d_Z = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Z, static_cast<size_t>(N) * tileM * sizeof(float)));

    cublasHandle_t blas = nullptr;
    CUBLAS_CHECK(cublasCreate(&blas));
    const float one = 1.0f, zero = 0.0f;

    for (int s0 = 0; s0 < M; s0 += tileM) {
        const int t = std::min(tileM, M - s0);
        dim3 grid((t + 31) / 32, (N + 31) / 32);
        dim3 blk(32, 8);
        pca_standardize_tile_coalesced_kernel<<<grid, blk>>>(
            d_packed, ref_cohort.bytes_per_ind, N, s0, t, d_center, d_inv_scale, d_Z);
        CUDA_CHECK(cudaGetLastError());

        // C += Z * Z^T (Z is col-major N x t, so Ssyrk(OP_N) computes Z * Z^T!)
        CUBLAS_CHECK(cublasSsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                 N, t, &one, d_Z, N, &one, d_C, N));
    }

    const float inv_M = 1.0f / static_cast<float>(res.n_snps_used);
    pca_symmetrize_scale_kernel<<<dim3((N + 15) / 16, (N + 15) / 16), dim3(16, 16)>>>(d_C, N, inv_M);
    CUDA_CHECK(cudaGetLastError());

    // 3) Symmetric eigendecomposition via cuSOLVER Ssyevd (FP32 -> ~10x faster than Dsyevd!)
    cusolverDnHandle_t solver = nullptr;
    CUSOLVER_CHECK(cusolverDnCreate(&solver));
    float* d_evals = nullptr;
    int* d_info = nullptr;
    CUDA_CHECK(cudaMalloc(&d_evals, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));

    int lwork = 0;
    CUSOLVER_CHECK(cusolverDnSsyevd_bufferSize(solver, CUSOLVER_EIG_MODE_VECTOR,
                                               CUBLAS_FILL_MODE_LOWER, N, d_C, N, d_evals, &lwork));
    float* d_work = nullptr;
    CUDA_CHECK(cudaMalloc(&d_work, static_cast<size_t>(std::max(1, lwork)) * sizeof(float)));
    CUSOLVER_CHECK(cusolverDnSsyevd(solver, CUSOLVER_EIG_MODE_VECTOR,
                                    CUBLAS_FILL_MODE_LOWER, N, d_C, N, d_evals, d_work, lwork, d_info));
    int h_info = 0;
    CUDA_CHECK(cudaMemcpy(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_work);
    cudaFree(d_info);
    CUSOLVER_CHECK(cusolverDnDestroy(solver));
    if (h_info != 0) throw std::runtime_error("cuSOLVER Ssyevd failed with info=" + std::to_string(h_info));

    std::vector<float> h_evals(N);
    CUDA_CHECK(cudaMemcpy(h_evals.data(), d_evals, N * sizeof(float), cudaMemcpyDeviceToHost));
    double tr = 0.0;
    for (int i = 0; i < N; ++i) if (h_evals[i] > 0.0f) tr += h_evals[i];
    res.trace_cov = tr;
    res.eigenvalues.resize(K);
    res.var_explained.resize(K);
    for (int k = 0; k < K; ++k) {
        res.eigenvalues[k] = std::max(0.0, static_cast<double>(h_evals[N - 1 - k]));
        res.var_explained[k] = (tr > 0.0) ? (res.eigenvalues[k] / tr) : 0.0;
    }

    // 4) Extract top-K scaled eigenvectors U_top[N * K] and ref_coords[N * K]
    float *d_Utop = nullptr, *d_ref_coords = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Utop, static_cast<size_t>(N) * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_coords, static_cast<size_t>(N) * K * sizeof(float)));
    const float inv_sqrt_M = 1.0f / std::sqrt(static_cast<float>(res.n_snps_used));

    pca_extract_topk_kernel<<<dim3((N + 255) / 256, K), 256>>>(
        d_C, d_evals, N, K, d_Utop, d_ref_coords, inv_sqrt_M);
    CUDA_CHECK(cudaGetLastError());

    std::vector<float> h_ref_coords(static_cast<size_t>(N) * K);
    CUDA_CHECK(cudaMemcpy(h_ref_coords.data(), d_ref_coords, h_ref_coords.size() * sizeof(float), cudaMemcpyDeviceToHost));
    res.ref_coords.resize(h_ref_coords.size());
    for (size_t i = 0; i < h_ref_coords.size(); ++i) res.ref_coords[i] = static_cast<double>(h_ref_coords[i]);

    cudaFree(d_C);
    cudaFree(d_evals);
    cudaFree(d_ref_coords);

    // 5) Optional SmartPCA `lsqproject: YES` for ancient / WGS samples!
    if (proj_cohort && proj_cohort->n_ind > 0) {
        // Compute SNP loadings W_load[K x M] col-major (== [M x K] row-major!):
        //   W_tile = U_top^T * Z_tile  (K x N) * (N x t) = (K x t) col-major -> SNP s row is W_load[s*K + k]!
        float* d_Wload = nullptr;
        CUDA_CHECK(cudaMalloc(&d_Wload, static_cast<size_t>(M) * K * sizeof(float)));
        for (int s0 = 0; s0 < M; s0 += tileM) {
            const int t = std::min(tileM, M - s0);
            dim3 grid((t + 31) / 32, (N + 31) / 32);
            dim3 blk(32, 8);
            pca_standardize_tile_coalesced_kernel<<<grid, blk>>>(
                d_packed, ref_cohort.bytes_per_ind, N, s0, t, d_center, d_inv_scale, d_Z);
            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     K, t, N, &one,
                                     d_Utop, N,
                                     d_Z, N,
                                     &zero, d_Wload + static_cast<size_t>(s0) * K, K));
        }

        uint8_t* d_proj_packed = nullptr;
        double* d_proj_coords = nullptr;
        int* d_proj_snps = nullptr;
        const int nP = proj_cohort->n_ind;
        CUDA_CHECK(cudaMalloc(&d_proj_packed, proj_cohort->packed.size()));
        CUDA_CHECK(cudaMalloc(&d_proj_coords, static_cast<size_t>(nP) * K * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_proj_snps, nP * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_proj_packed, proj_cohort->packed.data(), proj_cohort->packed.size(), cudaMemcpyHostToDevice));

        pca_lsqproject_kernel<<<nP, 256>>>(
            d_proj_packed, proj_cohort->bytes_per_ind, nP, M, K,
            d_center, d_inv_scale, d_Wload, static_cast<double>(inv_sqrt_M),
            lsqproject, d_proj_coords, d_proj_snps);
        CUDA_CHECK(cudaGetLastError());

        res.proj_coords.resize(static_cast<size_t>(nP) * K);
        res.proj_snps_used.resize(nP);
        CUDA_CHECK(cudaMemcpy(res.proj_coords.data(), d_proj_coords, res.proj_coords.size() * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(res.proj_snps_used.data(), d_proj_snps, nP * sizeof(int), cudaMemcpyDeviceToHost));

        cudaFree(d_Wload);
        cudaFree(d_proj_packed);
        cudaFree(d_proj_coords);
        cudaFree(d_proj_snps);
    }

    CUBLAS_CHECK(cublasDestroy(blas));
    cudaFree(d_Utop);
    cudaFree(d_Z);
    cudaFree(d_packed);
    cudaFree(d_auto);
    cudaFree(d_center);
    cudaFree(d_inv_scale);
    cudaFree(d_used);

    return res;
}

} // namespace steppe
