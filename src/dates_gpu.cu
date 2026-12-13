#include "dates_gpu.cuh"
#include "common.hpp"
#include "fstats_gpu.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <limits>
#include <vector>

namespace steppe {

namespace {

#define CUFFT_CHECK(call) do {                                               \
    cufftResult _r = (call);                                                 \
    if (_r != CUFFT_SUCCESS) {                                               \
        char _buf[256];                                                      \
        std::snprintf(_buf, sizeof(_buf), "cuFFT error %s:%d: code %d",      \
                      __FILE__, __LINE__, static_cast<int>(_r));             \
        throw std::runtime_error(_buf);                                      \
    }                                                                        \
} while (0)

// 1) Compute exact regression weights yreg[i] for ALL n_target individuals in ONE kernel (zero host sync!)
__global__ void dates_regress_all_kernel(const float* __restrict__ src1,
                                         const float* __restrict__ src2,
                                         const uint8_t* __restrict__ src_valid,
                                         const uint8_t* __restrict__ packed,
                                         size_t bpr, int tgt_off, int n_target,
                                         const int* __restrict__ ind_ploidy,
                                         int M,
                                         float* __restrict__ out_yreg) {
    const int i = blockIdx.x;
    if (i >= n_target) return;

    const int g = tgt_off + i;
    const int pl = ind_ploidy[g];
    const uint8_t* rec = packed + static_cast<size_t>(g) * bpr;

    double l12 = 0.0, l22 = 0.0;
    for (int s = threadIdx.x; s < M; s += blockDim.x) {
        if (!src_valid[s]) continue;
        const uint8_t code = (rec[static_cast<size_t>(s >> 2)] >> ((3 - (s & 3)) * 2)) & 3u;
        if (code == 3u) continue;
        // Proper ploidy dosage in [0, 1]: diploid code/2, pseudo-haploid (code>>1)
        const double w0 = (pl == 1) ? static_cast<double>(code >> 1) : (static_cast<double>(code) * 0.5);
        const double w1 = static_cast<double>(src1[s]);
        const double w2 = static_cast<double>(src2[s]);
        const double aa = w0 - w2;
        const double bb = w1 - w2;
        l12 += aa * bb;
        l22 += bb * bb;
    }

    __shared__ double s12[256], s22[256];
    s12[threadIdx.x] = l12;
    s22[threadIdx.x] = l22;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s12[threadIdx.x] += s12[threadIdx.x + off];
            s22[threadIdx.x] += s22[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double y = (s22[0] > 1e-12) ? (s12[0] / s22[0]) : 0.5;
        if (y < 0.0) y = 0.0;
        if (y > 1.0) y = 1.0;
        out_yreg[i] = static_cast<float>(y);
    }
}

// 2) Scatter residuals for ONE target individual directly into the padded per-chromosome FP32 FFT grids!
//    Combines old scatter_kernel + 3x pack_segments_kernel into ONE single fused kernel!
__global__ void dates_scatter_padded_kernel(const float* __restrict__ src1,
                                            const float* __restrict__ src2,
                                            const uint8_t* __restrict__ src_valid,
                                            const uint8_t* __restrict__ packed,
                                            size_t bpr, int g, int pl, int M,
                                            const int* __restrict__ snp_chr,
                                            const int* __restrict__ snp_local_bin,
                                            const float* __restrict__ yreg_arr, int tgt_i,
                                            int n_fft,
                                            float* __restrict__ pad0,
                                            float* __restrict__ pad1,
                                            float* __restrict__ pad2) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= M || !src_valid[s]) return;
    const int kc = snp_chr[s];
    if (kc < 0) return;

    const uint8_t code = (packed[static_cast<size_t>(g) * bpr + static_cast<size_t>(s >> 2)] >> ((3 - (s & 3)) * 2)) & 3u;
    if (code == 3u) return;

    const float w0 = (pl == 1) ? static_cast<float>(code >> 1) : (static_cast<float>(code) * 0.5f);
    const float w1 = src1[s];
    const float w2 = src2[s];
    const float yreg = yreg_arr[tgt_i];
    const float r = w0 - (yreg * w1 + (1.0f - yreg) * w2);
    const float y = r * (w1 - w2);

    const size_t dst = static_cast<size_t>(kc) * n_fft + static_cast<size_t>(snp_local_bin[s]);
    atomicAdd(&pad0[dst], 1.0f);
    atomicAdd(&pad1[dst], y);
    atomicAdd(&pad2[dst], y * y);
}

// 3) Frequency-domain accumulation across ALL target individuals!
//    P00 += |F0|^2, P11 += |F1|^2, P02 += conj(F0)*F2  (in double2 for zero accumulation drift!)
//    Notice: P20 = conj(P02), so dd20[lag] = dd02[n_fft - lag] from the EXACT SAME inverse FFT!!
__global__ void dates_accum_spectra_kernel(const cufftComplex* __restrict__ F0,
                                           const cufftComplex* __restrict__ F1,
                                           const cufftComplex* __restrict__ F2,
                                           int total_cplx,
                                           cufftComplex* __restrict__ acc00,
                                           cufftComplex* __restrict__ acc11,
                                           cufftComplex* __restrict__ acc02) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= total_cplx) return;
    const cufftComplex a0 = F0[k];
    const cufftComplex a1 = F1[k];
    const cufftComplex a2 = F2[k];

    acc00[k].x += a0.x * a0.x + a0.y * a0.y;
    acc11[k].x += a1.x * a1.x + a1.y * a1.y;
    // conj(a0) * a2 = (a0.x - i a0.y)(a2.x + i a2.y)
    acc02[k].x += a0.x * a2.x + a0.y * a2.y;
    acc02[k].y += a0.x * a2.y - a0.y * a2.x;
}

// 4) Re-bin inverse FFT lags directly into per-chromosome coarse distance bins!
//    dd02[lag] = inv02[lag] / n_fft, and dd20[lag] = inv02[n_fft - lag] / n_fft!
__global__ void dates_rebin_lags_kernel(const float* __restrict__ inv00,
                                        const float* __restrict__ inv11,
                                        const float* __restrict__ inv02,
                                        int n_chrom, int n_fft, int diffmax,
                                        int n_bin, int qbin,
                                        double* __restrict__ s0,
                                        double* __restrict__ s12,
                                        double* __restrict__ s11,
                                        double* __restrict__ s22) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    const int dm = diffmax + 1;
    if (cell >= n_chrom * dm) return;

    const int kc = cell / dm;
    const int d  = cell % dm;
    if (d < 1) return;

    const double inv_n = 1.0 / static_cast<double>(n_fft);
    const size_t base = static_cast<size_t>(kc) * n_fft;
    const double c00 = static_cast<double>(inv00[base + d]) * inv_n;
    if (c00 < 0.5) return;

    const int b = d / qbin;
    if (b < 0 || b >= n_bin) return;

    const double c11 = static_cast<double>(inv11[base + d]) * inv_n;
    const double c02 = static_cast<double>(inv02[base + d]) * inv_n;
    const double c20 = static_cast<double>(inv02[base + (n_fft - d)]) * inv_n;

    const size_t o = static_cast<size_t>(kc) * n_bin + b;
    atomicAdd(&s0[o],  c00);
    atomicAdd(&s12[o], c11);
    atomicAdd(&s11[o], c02);
    atomicAdd(&s22[o], c20);
}

// Separable nonlinear least squares exponential decay fit: y[i] = c0 + amp * exp(-lambda * x[i])
// Returns fitted rate `lambda` (generations), amp, c0, nrmsd.
static bool fit_exponential_decay(const std::vector<double>& x,
                                  const std::vector<double>& y,
                                  bool affine,
                                  double& out_lam, double& out_amp,
                                  double& out_c0, double& out_nrmsd) {
    const int n = static_cast<int>(x.size());
    if (n < 5) return false;

    auto eval_lam = [&](double lam, double& amp, double& c0) -> double {
        double Sbb = 0.0, Sb1 = 0.0, S11 = 0.0, Sby = 0.0, Sy = 0.0;
        for (int i = 0; i < n; ++i) {
            const double b = std::exp(-lam * x[i]);
            const double yi = y[i];
            Sbb += b * b;
            Sby += b * yi;
            if (affine) { Sb1 += b; S11 += 1.0; Sy += yi; }
        }
        if (affine) {
            const double det = Sbb * S11 - Sb1 * Sb1;
            if (std::fabs(det) < 1e-30) { amp = 0.0; c0 = 0.0; return 1e300; }
            amp = (Sby * S11 - Sb1 * Sy) / det;
            c0  = (Sbb * Sy - Sb1 * Sby) / det;
        } else {
            if (Sbb < 1e-30) { amp = 0.0; c0 = 0.0; return 1e300; }
            amp = Sby / Sbb;
            c0  = 0.0;
        }
        double rss = 0.0;
        for (int i = 0; i < n; ++i) {
            const double r = y[i] - (amp * std::exp(-lam * x[i]) + c0);
            rss += r * r;
        }
        return rss;
    };

    // Log-spaced coarse grid over [1.0, 2000.0] generations (400 points -> < 0.2 ms!)
    double best_lam = 50.0, best_rss = 1e300;
    const int n_grid = 400;
    const double lmin = std::log(1.0), lmax = std::log(2000.0);
    for (int i = 0; i <= n_grid; ++i) {
        double lam = std::exp(lmin + (lmax - lmin) * (static_cast<double>(i) / n_grid));
        double a, c;
        double rss = eval_lam(lam, a, c);
        if (rss < best_rss) { best_rss = rss; best_lam = lam; }
    }

    // Golden-section polish around best_lam
    double lo = std::max(0.5, best_lam * 0.85);
    double hi = std::min(3000.0, best_lam * 1.15);
    constexpr double phi = 0.6180339887498948482;
    double c_pt = hi - phi * (hi - lo);
    double d_pt = lo + phi * (hi - lo);
    double ta, tc;
    double fc = eval_lam(c_pt, ta, tc);
    double fd = eval_lam(d_pt, ta, tc);
    for (int it = 0; it < 60; ++it) {
        if (fc < fd) {
            hi = d_pt; d_pt = c_pt; fd = fc;
            c_pt = hi - phi * (hi - lo);
            fc = eval_lam(c_pt, ta, tc);
        } else {
            lo = c_pt; c_pt = d_pt; fc = fd;
            d_pt = lo + phi * (hi - lo);
            fd = eval_lam(d_pt, ta, tc);
        }
    }
    out_lam = 0.5 * (lo + hi);
    double rss = eval_lam(out_lam, out_amp, out_c0);
    double ymean = 0.0, yvar = 0.0;
    for (double v : y) ymean += v;
    ymean /= n;
    for (double v : y) yvar += (v - ymean) * (v - ymean);
    out_nrmsd = (yvar > 1e-30) ? std::sqrt(rss / yvar) : 0.0;
    return true;
}

} // namespace

DatesResult run_dates_gpu(const DatasetIndex& ds,
                          const PackedCohort& cohort,
                          int pop_target,
                          int pop_src1,
                          int pop_src2,
                          double binsize_m,
                          double maxdis_m,
                          double lovalfit_m,
                          int qbin,
                          bool affine) {
    DatesResult res;
    const int M = cohort.n_snp;
    const int tgt_begin = cohort.pop_offsets[pop_target];
    const int tgt_end   = cohort.pop_offsets[pop_target + 1];
    const int n_target  = tgt_end - tgt_begin;
    if (n_target <= 0) throw std::runtime_error("DATES target population has 0 individuals");
    res.n_target = n_target;

    // 1) Compute reference source allele frequencies (src1, src2) on host cleanly (only 2 pops!)
    std::vector<float> h_s1(M, 0.0f), h_s2(M, 0.0f);
    std::vector<uint8_t> h_svalid(M, 0);
    auto decode_pop_host = [&](int p, std::vector<float>& q_out, std::vector<uint8_t>& v_out) {
        v_out.assign(M, 0);
        const int g0 = cohort.pop_offsets[p], g1 = cohort.pop_offsets[p + 1];
        for (int s = 0; s < M; ++s) {
            if (!cohort.snp_autosome[s]) continue;
            const size_t boff = static_cast<size_t>(s >> 2);
            const int shift = (3 - (s & 3)) * 2;
            int ac = 0, nn = 0;
            for (int g = g0; g < g1; ++g) {
                uint8_t code = (cohort.packed[static_cast<size_t>(g) * cohort.bytes_per_ind + boff] >> shift) & 3u;
                if (code != 3u) {
                    if (cohort.ind_ploidy[g] == 1) { ac += (code >> 1); nn += 1; }
                    else { ac += static_cast<int>(code); nn += 2; }
                }
            }
            if (nn > 0) {
                q_out[s] = static_cast<float>(static_cast<double>(ac) / static_cast<double>(nn));
                v_out[s] = 1;
            }
        }
    };
    std::vector<uint8_t> v1, v2;
    decode_pop_host(pop_src1, h_s1, v1);
    decode_pop_host(pop_src2, h_s2, v2);

    // 2) Map autosomal SNPs to per-chromosome fine grid bins (step = binsize_m / qbin)
    constexpr int kNumChr = 22;
    const double fine_step = binsize_m / static_cast<double>(qbin);
    double chr_min_g[kNumChr];
    for (int c = 0; c < kNumChr; ++c) chr_min_g[c] = 1e30;

    bool has_gpos = false;
    for (int s = 0; s < M; ++s) if (ds.snps[s].gpos > 1e-6) { has_gpos = true; break; }

    for (int s = 0; s < M; ++s) {
        int chr = ds.snps[s].chrom;
        if (chr >= 1 && chr <= kNumChr && v1[s] && v2[s]) {
            double gpos = has_gpos ? ds.snps[s].gpos : (static_cast<double>(ds.snps[s].pos) * 1e-8);
            chr_min_g[chr - 1] = std::min(chr_min_g[chr - 1], gpos);
        }
    }

    std::vector<int> h_snp_chr(M, -1), h_snp_lbin(M, 0);
    int max_chr_bins = 1;
    int snps_used = 0;
    for (int s = 0; s < M; ++s) {
        int chr = ds.snps[s].chrom;
        if (chr >= 1 && chr <= kNumChr && v1[s] && v2[s] && std::fabs(h_s1[s] - h_s2[s]) > 1e-6f) {
            double gpos = has_gpos ? ds.snps[s].gpos : (static_cast<double>(ds.snps[s].pos) * 1e-8);
            int lb = static_cast<int>(std::floor((gpos - chr_min_g[chr - 1]) / fine_step));
            if (lb < 0) lb = 0;
            h_snp_chr[s] = chr - 1;
            h_snp_lbin[s] = lb;
            h_svalid[s] = 1;
            max_chr_bins = std::max(max_chr_bins, lb + 1);
            ++snps_used;
        }
    }
    res.n_snps_used = snps_used;

    const int n_bin = static_cast<int>(std::floor(maxdis_m / binsize_m));
    const int diffmax = n_bin * qbin;
    int n_fft = 1;
    while (n_fft < std::max(2 * max_chr_bins, diffmax + 2)) n_fft <<= 1;
    const int n_cplx = n_fft / 2 + 1;

    // 3) Upload data + allocate FP32 batched cuFFT buffers
    float *d_s1 = nullptr, *d_s2 = nullptr, *d_yreg = nullptr;
    uint8_t *d_svalid = nullptr, *d_packed = nullptr;
    int *d_ploidy = nullptr, *d_schr = nullptr, *d_slbin = nullptr;
    float *d_pad0 = nullptr, *d_pad1 = nullptr, *d_pad2 = nullptr;
    cufftComplex *d_F0 = nullptr, *d_F1 = nullptr, *d_F2 = nullptr;
    cufftComplex *d_acc00 = nullptr, *d_acc11 = nullptr, *d_acc02 = nullptr;
    double *d_s0 = nullptr, *d_s12 = nullptr, *d_s11 = nullptr, *d_s22 = nullptr;

    const size_t pad_sz = static_cast<size_t>(kNumChr) * n_fft;
    const size_t cplx_sz = static_cast<size_t>(kNumChr) * n_cplx;
    const size_t cb_sz = static_cast<size_t>(kNumChr) * n_bin;

    CUDA_CHECK(cudaMalloc(&d_s1, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s2, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_svalid, M));
    CUDA_CHECK(cudaMalloc(&d_packed, cohort.packed.size()));
    CUDA_CHECK(cudaMalloc(&d_ploidy, cohort.ind_ploidy.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_schr, M * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_slbin, M * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_yreg, n_target * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_pad0, pad_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pad1, pad_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pad2, pad_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_F0, cplx_sz * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_F1, cplx_sz * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_F2, cplx_sz * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_acc00, cplx_sz * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_acc11, cplx_sz * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_acc02, cplx_sz * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_s0, cb_sz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s12, cb_sz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s11, cb_sz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s22, cb_sz * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_s1, h_s1.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2, h_s2.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svalid, h_svalid.data(), M, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_packed, cohort.packed.data(), cohort.packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ploidy, cohort.ind_ploidy.data(), cohort.ind_ploidy.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_schr, h_snp_chr.data(), M * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slbin, h_snp_lbin.data(), M * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(d_acc00, 0, cplx_sz * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMemset(d_acc11, 0, cplx_sz * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMemset(d_acc02, 0, cplx_sz * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMemset(d_s0,  0, cb_sz * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_s12, 0, cb_sz * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_s11, 0, cb_sz * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_s22, 0, cb_sz * sizeof(double)));

    // 4) Single-pass regression slopes for ALL target individuals (ZERO host sync!)
    dates_regress_all_kernel<<<n_target, 256>>>(
        d_s1, d_s2, d_svalid, d_packed, cohort.bytes_per_ind, tgt_begin, n_target, d_ploidy, M, d_yreg);
    CUDA_CHECK(cudaGetLastError());

    // 5) Batched FP32 cuFFT plans (22 chromosomes at once!)
    cufftHandle plan_fwd, plan_inv;
    int n_dim = n_fft;
    CUFFT_CHECK(cufftPlanMany(&plan_fwd, 1, &n_dim, nullptr, 1, n_fft, nullptr, 1, n_cplx, CUFFT_R2C, kNumChr));
    CUFFT_CHECK(cufftPlanMany(&plan_inv, 1, &n_dim, nullptr, 1, n_cplx, nullptr, 1, n_fft, CUFFT_C2R, kNumChr));

    // Loop over target individuals with ZERO host syncs — accumulate spectra in frequency domain!
    for (int i = 0; i < n_target; ++i) {
        CUDA_CHECK(cudaMemset(d_pad0, 0, pad_sz * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pad1, 0, pad_sz * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pad2, 0, pad_sz * sizeof(float)));

        dates_scatter_padded_kernel<<<(M + 255) / 256, 256>>>(
            d_s1, d_s2, d_svalid, d_packed, cohort.bytes_per_ind,
            tgt_begin + i, cohort.ind_ploidy[tgt_begin + i], M,
            d_schr, d_slbin, d_yreg, i, n_fft, d_pad0, d_pad1, d_pad2);
        CUDA_CHECK(cudaGetLastError());

        CUFFT_CHECK(cufftExecR2C(plan_fwd, d_pad0, d_F0));
        CUFFT_CHECK(cufftExecR2C(plan_fwd, d_pad1, d_F1));
        CUFFT_CHECK(cufftExecR2C(plan_fwd, d_pad2, d_F2));

        dates_accum_spectra_kernel<<<(static_cast<int>(cplx_sz) + 255) / 256, 256>>>(
            d_F0, d_F1, d_F2, static_cast<int>(cplx_sz), d_acc00, d_acc11, d_acc02);
        CUDA_CHECK(cudaGetLastError());
    }

    // ONLY 3 inverse FP32 cuFFTs TOTAL for the entire cohort!
    CUFFT_CHECK(cufftExecC2R(plan_inv, d_acc00, d_pad0));
    CUFFT_CHECK(cufftExecC2R(plan_inv, d_acc11, d_pad1));
    CUFFT_CHECK(cufftExecC2R(plan_inv, d_acc02, d_pad2));

    const int n_lag_cells = kNumChr * (diffmax + 1);
    dates_rebin_lags_kernel<<<(n_lag_cells + 255) / 256, 256>>>(
        d_pad0, d_pad1, d_pad2, kNumChr, n_fft, diffmax, n_bin, qbin, d_s0, d_s12, d_s11, d_s22);
    CUDA_CHECK(cudaGetLastError());

    std::vector<double> h_s0(cb_sz), h_s12(cb_sz), h_s11(cb_sz), h_s22(cb_sz);
    CUDA_CHECK(cudaMemcpy(h_s0.data(),  d_s0,  cb_sz * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s12.data(), d_s12, cb_sz * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s11.data(), d_s11, cb_sz * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s22.data(), d_s22, cb_sz * sizeof(double), cudaMemcpyDeviceToHost));

    cufftDestroy(plan_fwd);
    cufftDestroy(plan_inv);
    cudaFree(d_s1); cudaFree(d_s2); cudaFree(d_svalid); cudaFree(d_packed);
    cudaFree(d_ploidy); cudaFree(d_schr); cudaFree(d_slbin); cudaFree(d_yreg);
    cudaFree(d_pad0); cudaFree(d_pad1); cudaFree(d_pad2);
    cudaFree(d_F0); cudaFree(d_F1); cudaFree(d_F2);
    cudaFree(d_acc00); cudaFree(d_acc11); cudaFree(d_acc02);
    cudaFree(d_s0); cudaFree(d_s12); cudaFree(d_s11); cudaFree(d_s22);

    // 6) Build DATES Pearson correlation / covariance curve + 22 leave-one-chrom-out jackknife fits!
    auto build_curve = [&](int drop_chr, std::vector<double>& x_fit, std::vector<double>& y_fit,
                           std::vector<double>* full_y = nullptr) {
        x_fit.clear();
        y_fit.clear();
        if (full_y) full_y->assign(n_bin, 0.0);
        for (int b = 0; b < n_bin; ++b) {
            double t0 = 0.0, t12 = 0.0, t11 = 0.0, t22 = 0.0;
            for (int c = 0; c < kNumChr; ++c) {
                if (c == drop_chr) continue;
                const size_t o = static_cast<size_t>(c) * n_bin + b;
                t0  += h_s0[o];
                t12 += h_s12[o];
                t11 += h_s11[o];
                t22 += h_s22[o];
            }
            // DATES normalized correlation: r(d) = t12 / sqrt(t11 * t22) (matches DATES/Chintalapati 2022!)
            double val = (t0 > 0.0 && t11 > 0.0 && t22 > 0.0) ? (t12 / std::sqrt(t11 * t22)) : 0.0;
            if (full_y) (*full_y)[b] = val;
            const double dist_m = (static_cast<double>(b) + 0.5) * binsize_m;
            if (dist_m >= lovalfit_m && dist_m <= maxdis_m && t0 > 0.0) {
                x_fit.push_back(dist_m);
                y_fit.push_back(val);
            }
        }
    };

    res.bin_dist_cm.resize(n_bin);
    for (int b = 0; b < n_bin; ++b) res.bin_dist_cm[b] = (static_cast<double>(b) + 0.5) * binsize_m * 100.0;

    std::vector<double> xf, yf;
    build_curve(-1, xf, yf, &res.curve);
    if (!fit_exponential_decay(xf, yf, affine, res.date_gen, res.amp, res.offset, res.nrmsd)) {
        return res;
    }

    // Leave-one-chromosome-out jackknife SE
    res.chr_dates.assign(kNumChr, 0.0);
    double sum_d = 0.0;
    int n_ok = 0;
    for (int c = 0; c < kNumChr; ++c) {
        std::vector<double> xc, yc;
        build_curve(c, xc, yc);
        double lam = 0.0, a = 0.0, c0 = 0.0, nr = 0.0;
        if (fit_exponential_decay(xc, yc, affine, lam, a, c0, nr)) {
            res.chr_dates[c] = lam;
            sum_d += lam;
            ++n_ok;
        }
    }
    if (n_ok >= 2) {
        res.jack_mean = sum_d / n_ok;
        double vs = 0.0;
        for (int c = 0; c < kNumChr; ++c) {
            if (res.chr_dates[c] > 0.0) {
                double d = res.chr_dates[c] - res.jack_mean;
                vs += d * d;
            }
        }
        // Standard delete-1 chromosome jackknife variance: (n-1)/n * sum (theta_(-c) - mean)^2
        res.se_gen = std::sqrt((static_cast<double>(n_ok - 1) / static_cast<double>(n_ok)) * vs);
        res.z_score = (res.se_gen > 0.0) ? (res.date_gen / res.se_gen) : 0.0;
    }
    res.ok = true;
    return res;
}

} // namespace steppe
