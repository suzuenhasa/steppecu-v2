#include "prs_time_gpu.cuh"
#include "common.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>

namespace steppe {

namespace {

// GPU Kernel 1: Genome-wide 10,000-year allele-frequency trajectory & linear time-slope Z-score!
// 1 thread per SNP (584,131 threads) streaming across N dated ancient + modern samples in 2-bit packed form.
// Wait: packed is individual-major [N * bpr]! For 100% coalesced GPU access across all N samples,
// we process 1024-individual chunks, transpose each chunk's 2-bit genotypes into SNP-major [M * chunk_bytes]
// on GPU, OR have 1 warp process 32 SNPs x N samples! Even faster: transpose 2048-ind chunks to SNP-major
// uint8_t [M * 512] in 15 ms, then 1 thread/SNP reads contiguous bytes at 300 GB/s!
__global__ void transpose_chunk_to_snp_major_kernel(const uint8_t* __restrict__ ind_packed,
                                                    size_t bpr,
                                                    int n_chunk, int M,
                                                    uint8_t* __restrict__ snp_major) { // [M * n_chunk] (1 byte/geno: 0/1/2/3)
    // 1 block handles 32 inds x 32 SNPs (coalesced 32-bit loads on ind_packed!)
    const int s_base = blockIdx.x * 32;
    const int i_base = blockIdx.y * 32;
    const int s = s_base + threadIdx.x;
    const int g = i_base + threadIdx.y;
    if (s >= M || g >= n_chunk) return;
    const uint8_t b = ind_packed[static_cast<size_t>(g) * bpr + (s >> 2)];
    const uint8_t code = (b >> ((3 - (s & 3)) * 2)) & 3u;
    snp_major[static_cast<size_t>(s) * n_chunk + g] = code;
}

__global__ void accumulate_time_stats_kernel(const uint8_t* __restrict__ snp_major, // [M * n_chunk]
                                             const float* __restrict__ d_t,         // [n_chunk], time in 10kyr toward present (-bp/10000)
                                             const int16_t* __restrict__ d_bin,     // [n_chunk], 0..n_bins-1
                                             const uint8_t* __restrict__ d_auto,    // [M]
                                             int M, int n_chunk, int n_bins,
                                             float* __restrict__ acc_n,             // [M]
                                             float* __restrict__ acc_t,             // [M]
                                             float* __restrict__ acc_tt,            // [M]
                                             float* __restrict__ acc_y,             // [M]
                                             float* __restrict__ acc_ty,            // [M]
                                             float* __restrict__ acc_yy,            // [M]
                                             float* __restrict__ acc_bin_y,         // [M * n_bins]
                                             int32_t* __restrict__ acc_bin_n) {     // [M * n_bins]
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= M || !d_auto[s]) return;

    const uint8_t* row = snp_major + static_cast<size_t>(s) * n_chunk;
    float sn = 0.0f, st = 0.0f, stt = 0.0f, sy = 0.0f, sty = 0.0f, syy = 0.0f;

    float by[16];
    int bn[16];
    const int nb = min(n_bins, 16);
    for (int b = 0; b < nb; ++b) { by[b] = 0.0f; bn[b] = 0; }

    for (int g = 0; g < n_chunk; ++g) {
        const uint8_t c = row[g];
        if (c > 2u) continue;
        const float y = 0.5f * static_cast<float>(c); // allele-1 dosage in {0, 0.5, 1}
        const float t = d_t[g];
        sn  += 1.0f;
        st  += t;
        stt += t * t;
        sy  += y;
        sty += t * y;
        syy += y * y;
        const int bi = static_cast<int>(d_bin[g]);
        if (bi >= 0 && bi < nb) {
            by[bi] += y;
            bn[bi] += 1;
        }
    }

    acc_n[s]  += sn;
    acc_t[s]  += st;
    acc_tt[s] += stt;
    acc_y[s]  += sy;
    acc_ty[s] += sty;
    acc_yy[s] += syy;
    for (int b = 0; b < nb; ++b) {
        if (bn[b] > 0) {
            acc_bin_y[static_cast<size_t>(s) * n_bins + b] += by[b];
            acc_bin_n[static_cast<size_t>(s) * n_bins + b] += bn[b];
        }
    }
}

// GPU Kernel 2: Multi-SNP Polygenic Score (PRS) across all N dated samples simultaneously!
__global__ void score_prs_kernel(const uint8_t* __restrict__ ind_packed,
                                 size_t bpr, int N,
                                 const int* __restrict__ w_snp,
                                 const int* __restrict__ w_trait,
                                 const float* __restrict__ w_val,
                                 const uint8_t* __restrict__ w_flip,
                                 int n_weights, int n_traits,
                                 float* __restrict__ out_num,  // [N * n_traits]
                                 float* __restrict__ out_den) {// [N * n_traits]
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= N) return;
    const uint8_t* row = ind_packed + static_cast<size_t>(g) * bpr;
    for (int k = 0; k < n_weights; ++k) {
        const int s = w_snp[k];
        const uint8_t c = (row[s >> 2] >> ((3 - (s & 3)) * 2)) & 3u;
        if (c > 2u) continue;
        const float dos = w_flip[k] ? (2.0f - static_cast<float>(c)) : static_cast<float>(c);
        const float w = w_val[k];
        const int t = w_trait[k];
        out_num[static_cast<size_t>(g) * n_traits + t] += w * dos;
        out_den[static_cast<size_t>(g) * n_traits + t] += fabsf(w) * 2.0f;
    }
}

} // namespace

PrsTimeResult run_prs_time_gpu(const DatasetIndex& ds,
                               const std::vector<DatedSample>& samples,
                               const std::vector<PrsWeightEntry>& weights,
                               bool scan_all_snps,
                               double max_bp,
                               double bin_width_yr,
                               int min_obs,
                               double min_abs_z) {
    PrsTimeResult res;
    const int N = static_cast<int>(samples.size());
    const int M = ds.n_snp;
    if (N == 0) return res;
    const size_t bpr = static_cast<size_t>((M + 3) / 4);

    const int n_bins = std::min(16, std::max(2, static_cast<int>(std::ceil(max_bp / bin_width_yr)) + 1));
    res.n_samples = N;
    res.n_bins = n_bins;
    res.bin_start_bp = max_bp;
    res.bin_width_yr = bin_width_yr;

    Timer t_io;
    std::vector<int> ind_indices(N);
    std::vector<float> h_t(N);
    std::vector<int16_t> h_bin(N);
    for (int i = 0; i < N; ++i) {
        ind_indices[i] = samples[i].ds_ind_idx;
        // Time variable t in units of 10,000 years increasing toward present: -date_bp / 10000
        h_t[i] = static_cast<float>(-samples[i].date_bp / 10000.0);
        // Bin 0 = oldest [max_bp - bin_w, max_bp], ..., bin n_bins-2 = [0, bin_w), bin n_bins-1 = modern (bp==0)
        int bi = 0;
        if (samples[i].date_bp <= 0.0) {
            bi = n_bins - 1;
        } else {
            bi = static_cast<int>(std::floor((max_bp - samples[i].date_bp) / bin_width_yr));
            if (bi < 0) bi = 0;
            if (bi >= n_bins - 1) bi = n_bins - 2;
        }
        h_bin[i] = static_cast<int16_t>(bi);
    }

    std::vector<uint8_t> h_packed;
    load_individuals_packed(ds, ind_indices, h_packed);
    std::vector<uint8_t> h_auto(M, 0);
    for (int s = 0; s < M; ++s) {
        if (ds.snps[s].chrom >= 1 && ds.snps[s].chrom <= 22) h_auto[s] = 1;
    }
    res.ms_io = t_io.ms();

    Timer t_gpu;

    // 1. Optional Genome-Wide 10,000-Year Selection Sweep Scan across all 584,131 SNPs!
    if (scan_all_snps) {
        constexpr int kChunk = 1024; // 1024 * 584K = 598 MB scratch VRAM (tiny!)
        uint8_t *d_ind = nullptr, *d_smat = nullptr, *d_auto = nullptr;
        float *d_t = nullptr;
        int16_t *d_bin = nullptr;
        float *d_n = nullptr, *d_st = nullptr, *d_stt = nullptr, *d_sy = nullptr, *d_sty = nullptr, *d_syy = nullptr;
        float *d_by = nullptr;
        int32_t *d_bn = nullptr;

        CUDA_CHECK(cudaMalloc(&d_ind, static_cast<size_t>(kChunk) * bpr));
        CUDA_CHECK(cudaMalloc(&d_smat, static_cast<size_t>(M) * kChunk));
        CUDA_CHECK(cudaMalloc(&d_auto, M));
        CUDA_CHECK(cudaMalloc(&d_t, kChunk * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bin, kChunk * sizeof(int16_t)));
        CUDA_CHECK(cudaMalloc(&d_n, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_st, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_stt, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sy, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sty, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_syy, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_by, static_cast<size_t>(M) * n_bins * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bn, static_cast<size_t>(M) * n_bins * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_auto, h_auto.data(), M, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_n, 0, M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_st, 0, M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_stt, 0, M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_sy, 0, M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_sty, 0, M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_syy, 0, M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_by, 0, static_cast<size_t>(M) * n_bins * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_bn, 0, static_cast<size_t>(M) * n_bins * sizeof(int32_t)));

        for (int off = 0; off < N; off += kChunk) {
            const int cn = std::min(kChunk, N - off);
            CUDA_CHECK(cudaMemcpy(d_ind, h_packed.data() + static_cast<size_t>(off) * bpr,
                                  static_cast<size_t>(cn) * bpr, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_t, h_t.data() + off, cn * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bin, h_bin.data() + off, cn * sizeof(int16_t), cudaMemcpyHostToDevice));

            transpose_chunk_to_snp_major_kernel<<<dim3((M + 31) / 32, (cn + 31) / 32), dim3(32, 32)>>>(
                d_ind, bpr, cn, M, d_smat);
            accumulate_time_stats_kernel<<<(M + 255) / 256, 256>>>(
                d_smat, d_t, d_bin, d_auto, M, cn, n_bins,
                d_n, d_st, d_stt, d_sy, d_sty, d_syy, d_by, d_bn);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hn(M), hst(M), hstt(M), hsy(M), hsty(M), hsyy(M);
        std::vector<float> hby(static_cast<size_t>(M) * n_bins);
        std::vector<int32_t> hbn(static_cast<size_t>(M) * n_bins);
        CUDA_CHECK(cudaMemcpy(hn.data(), d_n, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hst.data(), d_st, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hstt.data(), d_stt, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsy.data(), d_sy, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsty.data(), d_sty, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsyy.data(), d_syy, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hby.data(), d_by, hby.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hbn.data(), d_bn, hbn.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        cudaFree(d_ind); cudaFree(d_smat); cudaFree(d_auto); cudaFree(d_t); cudaFree(d_bin);
        cudaFree(d_n); cudaFree(d_st); cudaFree(d_stt); cudaFree(d_sy); cudaFree(d_sty); cudaFree(d_syy);
        cudaFree(d_by); cudaFree(d_bn);

        for (int s = 0; s < M; ++s) {
            if (!h_auto[s]) continue;
            const double n = static_cast<double>(hn[s]);
            if (n < min_obs) continue;
            const double mt = hst[s] / n;
            const double my = hsy[s] / n;
            const double sxx = hstt[s] - n * mt * mt;
            const double sxy = hsty[s] - n * mt * my;
            const double syy = hsyy[s] - n * my * my;
            if (sxx <= 1e-6 || syy <= 1e-6) continue;
            ++res.n_snps_tested;
            const double slope = sxy / sxx;
            const double rss = std::max(1e-9, syy - slope * sxy);
            const double se = std::sqrt((rss / (n - 2.0)) / sxx);
            const double z = (se > 1e-12) ? (slope / se) : 0.0;
            if (std::fabs(z) >= min_abs_z) {
                TimeSelectionHit h;
                h.snp_idx = s;
                h.chrom = ds.snps[s].chrom;
                h.pos = ds.snps[s].pos;
                h.a1 = ds.snps[s].a1;
                h.a2 = ds.snps[s].a2;
                h.n_obs = static_cast<int>(n);
                h.slope_10k = slope;
                h.z_sel = z;
                h.p_sel = pchisq_upper(z * z, 1);
                h.bin_af.resize(n_bins, -1.0);
                h.bin_n.resize(n_bins, 0);
                double early_y = 0.0, late_y = 0.0;
                int early_n = 0, late_n = 0;
                for (int b = 0; b < n_bins; ++b) {
                    int cnt = hbn[static_cast<size_t>(s) * n_bins + b];
                    h.bin_n[b] = cnt;
                    if (cnt > 0) h.bin_af[b] = hby[static_cast<size_t>(s) * n_bins + b] / static_cast<double>(cnt);
                    if (b < 3) { early_y += hby[static_cast<size_t>(s) * n_bins + b]; early_n += cnt; }
                    if (b >= n_bins - 2) { late_y += hby[static_cast<size_t>(s) * n_bins + b]; late_n += cnt; }
                }
                h.af_early = (early_n > 0) ? (early_y / early_n) : 0.0;
                h.af_late  = (late_n > 0)  ? (late_y / late_n)   : 0.0;
                h.delta_af = h.af_late - h.af_early;
                res.sweep_hits.push_back(std::move(h));
            }
        }
        std::sort(res.sweep_hits.begin(), res.sweep_hits.end(), [](const TimeSelectionHit& a, const TimeSelectionHit& b) {
            return std::fabs(a.z_sel) > std::fabs(b.z_sel);
        });
    }

    // 2. Optional Multi-SNP Polygenic Score (PRS) Trajectories
    if (!weights.empty()) {
        std::unordered_map<std::string, int> tmap;
        std::vector<int> w_snp, w_trait;
        std::vector<float> w_val;
        std::vector<uint8_t> w_flip;
        for (const auto& w : weights) {
            if (w.snp_idx < 0 || w.snp_idx >= M) continue;
            auto it = tmap.find(w.trait);
            int tid = 0;
            if (it == tmap.end()) {
                tid = static_cast<int>(res.trait_names.size());
                tmap[w.trait] = tid;
                res.trait_names.push_back(w.trait);
                res.trait_n_snps.push_back(0);
            } else {
                tid = it->second;
            }
            ++res.trait_n_snps[tid];
            w_snp.push_back(w.snp_idx);
            w_trait.push_back(tid);
            w_val.push_back(static_cast<float>(w.weight));
            w_flip.push_back(w.flip_sign ? 1u : 0u);
        }
        const int n_traits = static_cast<int>(res.trait_names.size());
        const int n_w = static_cast<int>(w_snp.size());
        if (n_traits > 0 && n_w > 0) {
            uint8_t *d_ind = nullptr, *d_flip = nullptr;
            int *d_wsnp = nullptr, *d_wtr = nullptr;
            float *d_wval = nullptr, *d_num = nullptr, *d_den = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ind, h_packed.size()));
            CUDA_CHECK(cudaMalloc(&d_wsnp, n_w * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_wtr, n_w * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_wval, n_w * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_flip, n_w));
            CUDA_CHECK(cudaMalloc(&d_num, static_cast<size_t>(N) * n_traits * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_den, static_cast<size_t>(N) * n_traits * sizeof(float)));

            CUDA_CHECK(cudaMemcpy(d_ind, h_packed.data(), h_packed.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wsnp, w_snp.data(), n_w * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wtr, w_trait.data(), n_w * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wval, w_val.data(), n_w * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_flip, w_flip.data(), n_w, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_num, 0, static_cast<size_t>(N) * n_traits * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_den, 0, static_cast<size_t>(N) * n_traits * sizeof(float)));

            score_prs_kernel<<<(N + 255) / 256, 256>>>(
                d_ind, bpr, N, d_wsnp, d_wtr, d_wval, d_flip, n_w, n_traits, d_num, d_den);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> h_num(static_cast<size_t>(N) * n_traits), h_den(static_cast<size_t>(N) * n_traits);
            CUDA_CHECK(cudaMemcpy(h_num.data(), d_num, h_num.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_den.data(), d_den, h_den.size() * sizeof(float), cudaMemcpyDeviceToHost));
            cudaFree(d_ind); cudaFree(d_wsnp); cudaFree(d_wtr); cudaFree(d_wval); cudaFree(d_flip);
            cudaFree(d_num); cudaFree(d_den);

            res.trait_slope_10k.assign(n_traits, 0.0);
            res.trait_z_sel.assign(n_traits, 0.0);
            res.trait_bin_mean.assign(n_traits, std::vector<double>(n_bins, 0.0));
            res.trait_bin_se.assign(n_traits, std::vector<double>(n_bins, 0.0));
            res.trait_bin_n.assign(n_traits, std::vector<int>(n_bins, 0));

            for (int t = 0; t < n_traits; ++t) {
                double sn = 0, st = 0, stt = 0, sy = 0, sty = 0, syy = 0;
                std::vector<double> bs(n_bins, 0.0), bs2(n_bins, 0.0);
                for (int i = 0; i < N; ++i) {
                    const float den = h_den[static_cast<size_t>(i) * n_traits + t];
                    if (den <= 1e-6f) continue;
                    const double y = static_cast<double>(h_num[static_cast<size_t>(i) * n_traits + t]) / den;
                    const double tv = h_t[i];
                    sn += 1.0; st += tv; stt += tv * tv; sy += y; sty += tv * y; syy += y * y;
                    const int bi = h_bin[i];
                    bs[bi] += y; bs2[bi] += y * y; res.trait_bin_n[t][bi] += 1;
                }
                if (sn >= 20.0) {
                    double mt = st / sn, my = sy / sn;
                    double sxx = stt - sn * mt * mt, sxy = sty - sn * mt * my, vsy = syy - sn * my * my;
                    if (sxx > 1e-6 && vsy > 1e-9) {
                        double sl = sxy / sxx;
                        double rss = std::max(1e-12, vsy - sl * sxy);
                        double se = std::sqrt((rss / (sn - 2.0)) / sxx);
                        res.trait_slope_10k[t] = sl;
                        res.trait_z_sel[t] = (se > 1e-12) ? (sl / se) : 0.0;
                    }
                }
                for (int b = 0; b < n_bins; ++b) {
                    int cnt = res.trait_bin_n[t][b];
                    if (cnt > 0) {
                        double m = bs[b] / cnt;
                        double v = std::max(0.0, bs2[b] / cnt - m * m);
                        res.trait_bin_mean[t][b] = m;
                        res.trait_bin_se[t][b] = std::sqrt(v / cnt);
                    }
                }
            }
        }
    }

    res.ms_gpu = t_gpu.ms();
    return res;
}

} // namespace steppe
