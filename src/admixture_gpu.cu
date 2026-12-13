#include "admixture_gpu.cuh"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <limits>
#include <vector>

namespace steppe {

namespace {

constexpr float kAdmixEps = 1e-5f;

static inline uint64_t admix_rng(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double admix_u01(uint64_t& state) {
    return (static_cast<double>(admix_rng(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

// Per-SNP mean allele frequency directly from 2-bit packed genotypes (for F initialization)
__global__ void admix_phat_kernel(const uint8_t* __restrict__ packed,
                                  size_t bpr, int N, int M,
                                  const uint8_t* __restrict__ snp_auto,
                                  float* __restrict__ phat) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= M) return;
    if (!snp_auto[s]) { phat[s] = 0.5f; return; }
    const size_t boff = static_cast<size_t>(s >> 2);
    const int shift = (3 - (s & 3)) * 2;
    int ac = 0, nn = 0;
    for (int i = 0; i < N; ++i) {
        const uint8_t code = (packed[static_cast<size_t>(i) * bpr + boff] >> shift) & 3u;
        if (code != 3u) { ac += static_cast<int>(code); nn += 2; }
    }
    float p = (nn > 0) ? (static_cast<float>(ac) / static_cast<float>(nn)) : 0.5f;
    phat[s] = fminf(fmaxf(p, kAdmixEps), 1.0f - kAdmixEps);
}

// FUSED 2-bit Responsibility Kernel: reads 2-bit `packed` directly + FP32 `A` (col-major [tileM x N], i.e. idx = i*tileM + j!)
// ALL reads and writes are 100% COALESCED along threadIdx.x = SNP `j`!
__global__ void admix_fused_resp_kernel(const uint8_t* __restrict__ packed,
                                        size_t bpr, int N, int s0, int tileM,
                                        const uint8_t* __restrict__ snp_auto,
                                        const float* __restrict__ A,
                                        float* __restrict__ R2,
                                        float* __restrict__ R1) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= tileM || i >= N) return;

    const int s = s0 + j;
    const size_t idx = static_cast<size_t>(i) * tileM + j; // 100% coalesced along j!
    if (!snp_auto[s]) {
        R2[idx] = 0.0f;
        R1[idx] = 0.0f;
        return;
    }

    const uint8_t code = (packed[static_cast<size_t>(i) * bpr + static_cast<size_t>(s >> 2)] >> ((3 - (s & 3)) * 2)) & 3u;
    if (code == 3u) {
        R2[idx] = 0.0f;
        R1[idx] = 0.0f;
        return;
    }

    float a = A[idx];
    a = fminf(fmaxf(a, kAdmixEps), 1.0f - kAdmixEps);
    const float g = static_cast<float>(code);
    R2[idx] = g / a;
    R1[idx] = (2.0f - g) / (1.0f - a);
}

// FUSED 2-bit Log-Likelihood Kernel: reads 2-bit `packed` + coalesced FP32 `A[i*tileM + j]`, reduces into FP64 `*ll`!
__global__ void admix_fused_loglik_kernel(const uint8_t* __restrict__ packed,
                                          size_t bpr, int N, int s0, int tileM,
                                          const uint8_t* __restrict__ snp_auto,
                                          const float* __restrict__ A,
                                          double* __restrict__ ll) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;

    double val = 0.0;
    if (j < tileM && i < N) {
        const int s = s0 + j;
        if (snp_auto[s]) {
            const uint8_t code = (packed[static_cast<size_t>(i) * bpr + static_cast<size_t>(s >> 2)] >> ((3 - (s & 3)) * 2)) & 3u;
            if (code != 3u) {
                double a = static_cast<double>(A[static_cast<size_t>(i) * tileM + j]);
                if (a < 1e-5) a = 1e-5;
                if (a > 1.0 - 1e-5) a = 1.0 - 1e-5;
                const double g = static_cast<double>(code);
                val = g * log(a) + (2.0 - g) * log(1.0 - a);
            }
        }
    }

    __shared__ double smem[256];
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(ll, smem[0]);
}

// Update F (col-major [M x K]) from S2, S1 (SAME col-major [M x K] -> 100% coalesced!) + write Fc = 1 - F!
__global__ void admix_update_f_kernel(float* __restrict__ F,
                                      float* __restrict__ Fc,
                                      const float* __restrict__ S2,
                                      const float* __restrict__ S1,
                                      int M, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K) return;
    const float f = F[idx];
    const float num = f * S2[idx];
    const float den = num + (1.0f - f) * S1[idx];
    float fn = (den > 0.0f) ? (num / den) : f;
    fn = fminf(fmaxf(fn, kAdmixEps), 1.0f - kAdmixEps);
    F[idx] = fn;
    Fc[idx] = 1.0f - fn;
}

__global__ void admix_complement_kernel(const float* __restrict__ F, float* __restrict__ Fc, int MK) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < MK) Fc[idx] = 1.0f - F[idx];
}

// Update Q (col-major [N x K]) and project each row onto simplex
__global__ void admix_update_q_kernel(float* __restrict__ Q,
                                      const float* __restrict__ T2,
                                      const float* __restrict__ T1,
                                      int N, int K) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double rowsum = 0.0;
    for (int k = 0; k < K; ++k) {
        const size_t off = static_cast<size_t>(k) * N + i;
        double qn = static_cast<double>(Q[off]) * static_cast<double>(T2[off] + T1[off]);
        if (qn < 1e-7) qn = 1e-7;
        Q[off] = static_cast<float>(qn);
        rowsum += qn;
    }
    const double inv = (rowsum > 0.0) ? (1.0 / rowsum) : (1.0 / static_cast<double>(K));
    for (int k = 0; k < K; ++k) {
        const size_t off = static_cast<size_t>(k) * N + i;
        Q[off] = static_cast<float>(static_cast<double>(Q[off]) * inv);
    }
}

// SQUAREM vector norms: sum(r^2) and sum(v^2) where r = x1 - x0, v = (x2 - x1) - r
__global__ void squarem_norms_kernel(const float* __restrict__ x0,
                                     const float* __restrict__ x1,
                                     const float* __restrict__ x2,
                                     int n, double* __restrict__ out_rr_vv) {
    double lrr = 0.0, lvv = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const double r = static_cast<double>(x1[i]) - static_cast<double>(x0[i]);
        const double v = (static_cast<double>(x2[i]) - static_cast<double>(x1[i])) - r;
        lrr += r * r;
        lvv += v * v;
    }
    __shared__ double srr[256], svv[256];
    srr[threadIdx.x] = lrr;
    svv[threadIdx.x] = lvv;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) { srr[threadIdx.x] += srr[threadIdx.x + off]; svv[threadIdx.x] += svv[threadIdx.x + off]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&out_rr_vv[0], srr[0]);
        atomicAdd(&out_rr_vv[1], svv[0]);
    }
}

// SQUAREM combine + clamp F: x_out = clamp(x0 - 2*a*r + a^2*v, eps, 1-eps)
__global__ void squarem_combine_f_kernel(const float* __restrict__ x0,
                                         const float* __restrict__ x1,
                                         const float* __restrict__ x2,
                                         int n, float alpha,
                                         float* __restrict__ out,
                                         float* __restrict__ out_c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float r = x1[i] - x0[i];
    const float v = (x2[i] - x1[i]) - r;
    float y = x0[i] - 2.0f * alpha * r + alpha * alpha * v;
    y = fminf(fmaxf(y, kAdmixEps), 1.0f - kAdmixEps);
    out[i] = y;
    out_c[i] = 1.0f - y;
}

// SQUAREM combine + simplex project Q (col-major [N x K])
__global__ void squarem_combine_q_kernel(const float* __restrict__ x0,
                                         const float* __restrict__ x1,
                                         const float* __restrict__ x2,
                                         int N, int K, float alpha,
                                         float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double rs = 0.0;
    for (int k = 0; k < K; ++k) {
        const size_t o = static_cast<size_t>(k) * N + i;
        const float r = x1[o] - x0[o];
        const float v = (x2[o] - x1[o]) - r;
        float y = x0[o] - 2.0f * alpha * r + alpha * alpha * v;
        if (y < 1e-6f) y = 1e-6f;
        if (y > 1.0f)  y = 1.0f;
        out[o] = y;
        rs += static_cast<double>(y);
    }
    const double inv = (rs > 0.0) ? (1.0 / rs) : (1.0 / static_cast<double>(K));
    for (int k = 0; k < K; ++k) {
        const size_t o = static_cast<size_t>(k) * N + i;
        out[o] = static_cast<float>(static_cast<double>(out[o]) * inv);
    }
}

} // namespace

AdmixtureResult run_admixture_gpu(const PackedCohort& cohort,
                                  int K, int max_iter, double tol,
                                  uint64_t seed, bool use_squarem) {
    AdmixtureResult res;
    const int N = cohort.n_ind;
    const int M = cohort.n_snp;
    if (N < 2 || M <= 0 || K < 2 || K > N) {
        throw std::runtime_error("ADMIXTURE requires 2 <= K <= N and M > 0");
    }
    res.N = N; res.M = M; res.K = K;

    uint8_t *d_packed = nullptr, *d_auto = nullptr;
    float *d_phat = nullptr;
    CUDA_CHECK(cudaMalloc(&d_packed, cohort.packed.size()));
    CUDA_CHECK(cudaMalloc(&d_auto, M));
    CUDA_CHECK(cudaMalloc(&d_phat, M * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_packed, cohort.packed.data(), cohort.packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_auto, cohort.snp_autosome.data(), M, cudaMemcpyHostToDevice));

    admix_phat_kernel<<<(M + 255) / 256, 256>>>(d_packed, cohort.bytes_per_ind, N, M, d_auto, d_phat);
    CUDA_CHECK(cudaGetLastError());

    std::vector<float> h_phat(M);
    CUDA_CHECK(cudaMemcpy(h_phat.data(), d_phat, M * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_phat);

    // Deterministic random init of Q (col-major [N x K]) and F (col-major [M x K])
    const size_t NK = static_cast<size_t>(N) * K;
    const size_t MK = static_cast<size_t>(M) * K;
    std::vector<float> hQ(NK), hF(MK);
    uint64_t rng = seed ? seed : 123456789ULL;
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int k = 0; k < K; ++k) {
            double v = -std::log(std::max(1e-9, admix_u01(rng))); // Dirichlet(1,...,1)
            hQ[static_cast<size_t>(k) * N + i] = static_cast<float>(v);
            s += v;
        }
        for (int k = 0; k < K; ++k) hQ[static_cast<size_t>(k) * N + i] = static_cast<float>(hQ[static_cast<size_t>(k) * N + i] / s);
    }
    for (int s = 0; s < M; ++s) {
        const float p0 = h_phat[s];
        for (int k = 0; k < K; ++k) {
            float noise = static_cast<float>((admix_u01(rng) - 0.5) * 0.2);
            float f = std::min(1.0f - kAdmixEps, std::max(kAdmixEps, p0 + noise));
            hF[static_cast<size_t>(k) * M + s] = f;
        }
    }

    // Tile width for A, R2, R1 (3 FP32 buffers = 12 B/entry -> fit in ~256 MB!)
    const int tileM = std::min(M, std::max(1024, static_cast<int>((256ULL << 20) / (3ULL * static_cast<size_t>(N) * sizeof(float)))));

    float *dQ = nullptr, *dF = nullptr, *dFc = nullptr;
    float *dQ1 = nullptr, *dF1 = nullptr, *dQ2 = nullptr, *dF2 = nullptr, *dQtry = nullptr, *dFtry = nullptr;
    float *dA = nullptr, *dR2 = nullptr, *dR1 = nullptr;
    float *dS2 = nullptr, *dS1 = nullptr, *dT2 = nullptr, *dT1 = nullptr;
    double *dLL = nullptr, *dNorms = nullptr;

    CUDA_CHECK(cudaMalloc(&dQ, NK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dF, MK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dFc, MK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(N) * tileM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dR2, static_cast<size_t>(N) * tileM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dR1, static_cast<size_t>(N) * tileM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dS2, MK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dS1, MK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dT2, NK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dT1, NK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dLL, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dNorms, 2 * sizeof(double)));

    if (use_squarem) {
        CUDA_CHECK(cudaMalloc(&dQ1, NK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dF1, MK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dQ2, NK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dF2, MK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dQtry, NK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dFtry, MK * sizeof(float)));
    }

    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), NK * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dF, hF.data(), MK * sizeof(float), cudaMemcpyHostToDevice));
    admix_complement_kernel<<<(static_cast<int>(MK) + 255) / 256, 256>>>(dF, dFc, static_cast<int>(MK));

    cublasHandle_t blas = nullptr;
    CUBLAS_CHECK(cublasCreate(&blas));
    const float one = 1.0f, zero = 0.0f;

    // One complete block-EM step (F-update then Q-update) in place on (q_ptr, f_ptr)
    // A, R2, R1 are col-major [t x N] (SNP j fastest -> 100% coalesced everywhere!)
    auto em_step = [&](float* q_ptr, float* f_ptr) {
        // F-update
        for (int s0 = 0; s0 < M; s0 += tileM) {
            const int t = std::min(tileM, M - s0);
            CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, t, N, K,
                                     &one, f_ptr + s0, M, q_ptr, N, &zero, dA, t));
            dim3 blk(32, 8);
            dim3 grd((t + 31) / 32, (N + 7) / 8);
            admix_fused_resp_kernel<<<grd, blk>>>(d_packed, cohort.bytes_per_ind, N, s0, t, d_auto, dA, dR2, dR1);
            CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, t, K, N,
                                     &one, dR2, t, q_ptr, N, &zero, dS2 + s0, M));
            CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, t, K, N,
                                     &one, dR1, t, q_ptr, N, &zero, dS1 + s0, M));
        }
        admix_update_f_kernel<<<(static_cast<int>(MK) + 255) / 256, 256>>>(f_ptr, dFc, dS2, dS1, M, K);

        // Q-update
        bool first = true;
        for (int s0 = 0; s0 < M; s0 += tileM) {
            const int t = std::min(tileM, M - s0);
            CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, t, N, K,
                                     &one, f_ptr + s0, M, q_ptr, N, &zero, dA, t));
            dim3 blk(32, 8);
            dim3 grd((t + 31) / 32, (N + 7) / 8);
            admix_fused_resp_kernel<<<grd, blk>>>(d_packed, cohort.bytes_per_ind, N, s0, t, d_auto, dA, dR2, dR1);
            const float beta = first ? 0.0f : 1.0f;
            CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, K, t,
                                     &one, dR2, t, f_ptr + s0, M, &beta, dT2, N));
            CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, K, t,
                                     &one, dR1, t, dFc + s0, M, &beta, dT1, N));
            first = false;
        }
        admix_update_q_kernel<<<(N + 255) / 256, 256>>>(q_ptr, dT2, dT1, N, K);
    };

    auto eval_ll = [&](const float* q_ptr, const float* f_ptr) -> double {
        CUDA_CHECK(cudaMemset(dLL, 0, sizeof(double)));
        for (int s0 = 0; s0 < M; s0 += tileM) {
            const int t = std::min(tileM, M - s0);
            CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, t, N, K,
                                     &one, f_ptr + s0, M, q_ptr, N, &zero, dA, t));
            dim3 blk(32, 8);
            dim3 grd((t + 31) / 32, (N + 7) / 8);
            admix_fused_loglik_kernel<<<grd, blk>>>(d_packed, cohort.bytes_per_ind, N, s0, t, d_auto, dA, dLL);
        }
        double ll = 0.0;
        CUDA_CHECK(cudaMemcpy(&ll, dLL, sizeof(double), cudaMemcpyDeviceToHost));
        return ll;
    };

    // 3 warm-up plain EM steps before SQUAREM
    for (int w = 0; w < 3; ++w) em_step(dQ, dF);
    double L_prev = eval_ll(dQ, dF);

    for (int it = 1; it <= max_iter; ++it) {
        res.iters = it;
        if (!use_squarem) {
            em_step(dQ, dF);
            double L_cur = eval_ll(dQ, dF);
            double dL = L_cur - L_prev;
            L_prev = L_cur;
            if (dL >= 0.0 && dL < tol) { res.converged = true; break; }
        } else {
            // SqS3 SQUAREM step: (Q1,F1) = EM(Q0,F0), (Q2,F2) = EM(Q1,F1)
            CUDA_CHECK(cudaMemcpy(dQ1, dQ, NK * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dF1, dF, MK * sizeof(float), cudaMemcpyDeviceToDevice));
            em_step(dQ1, dF1);
            CUDA_CHECK(cudaMemcpy(dQ2, dQ1, NK * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dF2, dF1, MK * sizeof(float), cudaMemcpyDeviceToDevice));
            em_step(dQ2, dF2);

            CUDA_CHECK(cudaMemset(dNorms, 0, 2 * sizeof(double)));
            squarem_norms_kernel<<<128, 256>>>(dQ, dQ1, dQ2, static_cast<int>(NK), dNorms);
            squarem_norms_kernel<<<256, 256>>>(dF, dF1, dF2, static_cast<int>(MK), dNorms);
            double norms[2] = {};
            CUDA_CHECK(cudaMemcpy(norms, dNorms, 2 * sizeof(double), cudaMemcpyDeviceToHost));

            double alpha = (norms[1] > 1e-24) ? -std::sqrt(norms[0] / norms[1]) : -1.0;
            if (alpha > -1.0) alpha = -1.0;
            if (alpha < -50.0) alpha = -50.0;

            bool accepted = false;
            double L_new = L_prev;
            if (alpha < -1.001) {
                for (int bt = 0; bt < 4; ++bt) {
                    squarem_combine_f_kernel<<<(static_cast<int>(MK) + 255) / 256, 256>>>(
                        dF, dF1, dF2, static_cast<int>(MK), static_cast<float>(alpha), dFtry, dFc);
                    squarem_combine_q_kernel<<<(N + 255) / 256, 256>>>(
                        dQ, dQ1, dQ2, N, K, static_cast<float>(alpha), dQtry);
                    em_step(dQtry, dFtry); // stabilization EM step
                    double L_try = eval_ll(dQtry, dFtry);
                    if (L_try >= L_prev - 1e-3) {
                        CUDA_CHECK(cudaMemcpy(dQ, dQtry, NK * sizeof(float), cudaMemcpyDeviceToDevice));
                        CUDA_CHECK(cudaMemcpy(dF, dFtry, MK * sizeof(float), cudaMemcpyDeviceToDevice));
                        L_new = L_try;
                        accepted = true;
                        break;
                    }
                    alpha = 0.5 * (alpha - 1.0);
                    if (alpha > -1.05) break;
                }
            }
            if (!accepted) {
                CUDA_CHECK(cudaMemcpy(dQ, dQ2, NK * sizeof(float), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(dF, dF2, MK * sizeof(float), cudaMemcpyDeviceToDevice));
                L_new = eval_ll(dQ, dF);
            }
            double dL = L_new - L_prev;
            double rel_tol = std::max(tol, 1e-7 * std::fabs(L_prev));
            L_prev = L_new;
            if (std::fabs(dL) < rel_tol) { res.converged = true; break; }
        }
    }

    res.loglik = L_prev;
    CUDA_CHECK(cudaMemcpy(hQ.data(), dQ, NK * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hF.data(), dF, MK * sizeof(float), cudaMemcpyDeviceToHost));

    // Convert col-major -> row-major for user output
    res.Q.resize(NK);
    res.F.resize(MK);
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < K; ++k)
            res.Q[static_cast<size_t>(i) * K + k] = hQ[static_cast<size_t>(k) * N + i];
    for (int s = 0; s < M; ++s)
        for (int k = 0; k < K; ++k)
            res.F[static_cast<size_t>(s) * K + k] = hF[static_cast<size_t>(k) * M + s];

    CUBLAS_CHECK(cublasDestroy(blas));
    cudaFree(d_packed); cudaFree(d_auto);
    cudaFree(dQ); cudaFree(dF); cudaFree(dFc);
    cudaFree(dA); cudaFree(dR2); cudaFree(dR1);
    cudaFree(dS2); cudaFree(dS1); cudaFree(dT2); cudaFree(dT1);
    cudaFree(dLL); cudaFree(dNorms);
    if (use_squarem) {
        cudaFree(dQ1); cudaFree(dF1); cudaFree(dQ2); cudaFree(dF2);
        cudaFree(dQtry); cudaFree(dFtry);
    }
    return res;
}

} // namespace steppe
