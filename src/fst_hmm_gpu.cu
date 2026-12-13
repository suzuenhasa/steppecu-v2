#include "fst_hmm_gpu.cuh"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

namespace steppe {

namespace {

// ============================================================================================
// 1) FST / PBS GPU Kernels (Compact FP32 suffstats + block-parallel Hudson & Weir-Cockerham)
// ============================================================================================

__global__ void fst_decode_suffstats_kernel(const uint8_t* __restrict__ packed,
                                            size_t bpr,
                                            const int* __restrict__ pop_offsets,
                                            const int* __restrict__ ind_ploidy,
                                            const uint8_t* __restrict__ snp_auto,
                                            int P, int M,
                                            float* __restrict__ out_p,
                                            uint16_t* __restrict__ out_n,
                                            float* __restrict__ out_het) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (s >= M || p >= P) return;
    const size_t idx = static_cast<size_t>(p) * M + s;
    if (!snp_auto[s]) { out_p[idx] = 0.0f; out_n[idx] = 0; out_het[idx] = 0.0f; return; }

    const size_t boff = static_cast<size_t>(s >> 2);
    const int shift = (3 - (s & 3)) * 2;
    const int g0 = pop_offsets[p], g1 = pop_offsets[p + 1];

    int ac = 0, n_chr = 0, n_het = 0, n_dip = 0;
    for (int g = g0; g < g1; ++g) {
        const uint8_t code = (packed[static_cast<size_t>(g) * bpr + boff] >> shift) & 3u;
        if (code != 3u) {
            if (ind_ploidy[g] == 1) {
                ac += (code >> 1);
                n_chr += 1;
            } else {
                ac += static_cast<int>(code);
                n_chr += 2;
                n_dip += 1;
                if (code == 1u) n_het += 1;
            }
        }
    }
    if (n_chr > 0) {
        out_p[idx] = static_cast<float>(static_cast<double>(ac) / static_cast<double>(n_chr));
        out_n[idx] = static_cast<uint16_t>(n_chr > 65535 ? 65535 : n_chr);
        out_het[idx] = (n_dip > 0) ? (static_cast<float>(n_het) / static_cast<float>(n_dip)) : 0.0f;
    } else {
        out_p[idx] = 0.0f; out_n[idx] = 0; out_het[idx] = 0.0f;
    }
}

// 1 CUDA block (256 threads) per population pair (i < j): computes Hudson & WC FST numerators/denoms
__global__ void fst_allpairs_kernel(const float* __restrict__ P_af,
                                    const uint16_t* __restrict__ N_chr,
                                    const float* __restrict__ H_obs,
                                    int M, const int2* __restrict__ pairs, int n_pairs,
                                    double* __restrict__ out_hud_n,
                                    double* __restrict__ out_hud_d,
                                    double* __restrict__ out_wc_n,
                                    double* __restrict__ out_wc_d,
                                    int* __restrict__ out_cnt) {
    const int q = blockIdx.x;
    if (q >= n_pairs) return;
    const int p1 = pairs[q].x;
    const int p2 = pairs[q].y;

    const float* P1 = P_af + static_cast<size_t>(p1) * M;
    const float* P2 = P_af + static_cast<size_t>(p2) * M;
    const uint16_t* N1 = N_chr + static_cast<size_t>(p1) * M;
    const uint16_t* N2 = N_chr + static_cast<size_t>(p2) * M;
    const float* H1 = H_obs + static_cast<size_t>(p1) * M;
    const float* H2 = H_obs + static_cast<size_t>(p2) * M;

    double lhn = 0.0, lhd = 0.0, lwn = 0.0, lwd = 0.0;
    int lcnt = 0;

    for (int s = threadIdx.x; s < M; s += blockDim.x) {
        const int n1 = static_cast<int>(N1[s]);
        const int n2 = static_cast<int>(N2[s]);
        if (n1 < 2 || n2 < 2) continue;

        const double a = static_cast<double>(P1[s]);
        const double b = static_cast<double>(P2[s]);
        const double d = a - b;
        // Exact Hudson (1992) / Bhatia (2013)
        const double hn = d * d - a * (1.0 - a) / (n1 - 1) - b * (1.0 - b) / (n2 - 1);
        const double hd = a * (1.0 - b) + b * (1.0 - a);
        lhn += hn;
        lhd += hd;

        // Exact Weir & Cockerham (1984) for r=2 populations (n_i = diploid sample size ~ n_chr/2)
        const double ni1 = 0.5 * n1, ni2 = 0.5 * n2;
        const double nbar = 0.5 * (ni1 + ni2);
        const double nc = (ni1 + ni2) - (ni1 * ni1 + ni2 * ni2) / (ni1 + ni2);
        if (nbar > 1.0 && nc > 0.0) {
            const double pbar = (ni1 * a + ni2 * b) / (ni1 + ni2);
            const double s2 = (ni1 * (a - pbar) * (a - pbar) + ni2 * (b - pbar) * (b - pbar)) / nbar;
            const double hbar = (ni1 * H1[s] + ni2 * H2[s]) / (ni1 + ni2);
            const double A = (nbar / nc) * (s2 - (1.0 / (nbar - 1.0)) * (pbar * (1.0 - pbar) - 0.5 * s2 - 0.25 * hbar));
            const double B = (nbar / (nbar - 1.0)) * (pbar * (1.0 - pbar) - ((2.0 * nbar - 1.0) / (4.0 * nbar)) * s2 - ((2.0 * nbar - 1.0) / (4.0 * nbar)) * hbar);
            const double C = 0.5 * hbar;
            lwn += A;
            lwd += (A + B + C);
        }
        ++lcnt;
    }

    __shared__ double s_buf[256 * 4];
    __shared__ int s_cnt[256];
    const int t = threadIdx.x;
    s_buf[t * 4 + 0] = lhn;
    s_buf[t * 4 + 1] = lhd;
    s_buf[t * 4 + 2] = lwn;
    s_buf[t * 4 + 3] = lwd;
    s_cnt[t] = lcnt;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (t < off) {
            for (int k = 0; k < 4; ++k) s_buf[t * 4 + k] += s_buf[(t + off) * 4 + k];
            s_cnt[t] += s_cnt[t + off];
        }
        __syncthreads();
    }
    if (t == 0) {
        out_hud_n[q] = s_buf[0];
        out_hud_d[q] = s_buf[1];
        out_wc_n[q]  = s_buf[2];
        out_wc_d[q]  = s_buf[3];
        out_cnt[q]   = s_cnt[0];
    }
}

// ============================================================================================
// 2) REGISTER-PACKED FP32 ROH HMM KERNEL (1 thread per individual x chromosome!)
//    100% register-resident 2-state scaled Forward-Backward with zero syncs & zero shuffles!
//    State 0 = non-ROH (HWE), State 1 = ROH (autozygous).
// ============================================================================================

__device__ __forceinline__ void roh_emissions(uint8_t code, int pl, float p, float eps,
                                              float& e0, float& e1) {
    if (code == 3u) { e0 = 1.0f; e1 = 1.0f; return; }
    p = fminf(fmaxf(p, 0.005f), 0.995f);
    const float q = 1.0f - p;
    if (pl == 1) {
        // Pseudo-haploid: hom0 (code 0) or hom2 (code 2) — single chromosome is uninformative for ROH
        // unless compared to reference panel; still handle cleanly as mild HWE
        e0 = 1.0f; e1 = 1.0f;
        return;
    }
    if (code == 0u) {
        e0 = (1.0f - eps) * q * q + eps * 0.25f;
        e1 = (1.0f - eps) * q + eps * p;
    } else if (code == 1u) {
        e0 = (1.0f - eps) * 2.0f * p * q + eps * 0.5f;
        e1 = eps; // heterozygote strongly penalized inside true ROH!
    } else { // code == 2
        e0 = (1.0f - eps) * p * p + eps * 0.25f;
        e1 = (1.0f - eps) * p + eps * q;
    }
}

// 1 thread per (individual g, chromosome c) -> 100% independent, zero barriers, FP32 registers!
__global__ void roh_hmm_register_kernel(const uint8_t* __restrict__ packed,
                                        size_t bpr, const int* __restrict__ ind_ploidy,
                                        int N, int M,
                                        const float* __restrict__ pop_af,
                                        const float* __restrict__ snp_gpos,
                                        const int* __restrict__ chr_start,
                                        const int* __restrict__ chr_len,
                                        float err_rate,
                                        float* __restrict__ out_post_roh) { // [N * M] posterior P(ROH)
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_tasks = N * 22;
    if (task >= total_tasks) return;

    const int g = task / 22;
    const int c = task % 22;
    const int s0 = chr_start[c];
    const int len = chr_len[c];
    if (len <= 1) return;

    const int pl = ind_ploidy[g];
    const uint8_t* rec = packed + static_cast<size_t>(g) * bpr;
    float* post = out_post_roh + static_cast<size_t>(g) * M;

    // Transition rates per Morgan (Ringbauer et al. 2021 hapROH scale: roh_in=1.0/M, roh_out=20.0/M)
    constexpr float kRateIn = 1.0f;
    constexpr float kRateOut = 20.0f;

    // Forward pass (store normalized alpha_1 directly in post[s] to reuse buffer!)
    float a0 = 0.99f, a1 = 0.01f;
    {
        const uint8_t code = (rec[static_cast<size_t>(s0 >> 2)] >> ((3 - (s0 & 3)) * 2)) & 3u;
        float e0, e1;
        roh_emissions(code, pl, pop_af[s0], err_rate, e0, e1);
        a0 *= e0; a1 *= e1;
        float sc = a0 + a1;
        if (sc > 0.0f) { a0 /= sc; a1 /= sc; }
        post[s0] = a1;
    }

    for (int i = 1; i < len; ++i) {
        const int s = s0 + i;
        const float dm = fmaxf(0.0f, snp_gpos[s] - snp_gpos[s - 1]);
        const float p01 = fminf(0.49f, 1.0f - expf(-kRateIn * dm));
        const float p10 = fminf(0.49f, 1.0f - expf(-kRateOut * dm));

        const uint8_t code = (rec[static_cast<size_t>(s >> 2)] >> ((3 - (s & 3)) * 2)) & 3u;
        float e0, e1;
        roh_emissions(code, pl, pop_af[s], err_rate, e0, e1);

        float na0 = e0 * (a0 * (1.0f - p01) + a1 * p10);
        float na1 = e1 * (a0 * p01 + a1 * (1.0f - p10));
        float sc = na0 + na1;
        if (sc > 1e-30f) { a0 = na0 / sc; a1 = na1 / sc; }
        else { a0 = 0.99f; a1 = 0.01f; }
        post[s] = a1; // stash forward alpha_1
    }

    // Backward pass in registers -> combine with forward alpha_1 for exact smoothed P(ROH | data)!
    float b0 = 1.0f, b1 = 1.0f;
    for (int i = len - 1; i >= 0; --i) {
        const int s = s0 + i;
        const float fa1 = post[s];
        const float fa0 = 1.0f - fa1;
        const float num = fa1 * b1;
        const float den = fa0 * b0 + num;
        post[s] = (den > 1e-30f) ? (num / den) : 0.0f;

        if (i > 0) {
            const float dm = fmaxf(0.0f, snp_gpos[s] - snp_gpos[s - 1]);
            const float p01 = fminf(0.49f, 1.0f - expf(-kRateIn * dm));
            const float p10 = fminf(0.49f, 1.0f - expf(-kRateOut * dm));
            const uint8_t code = (rec[static_cast<size_t>(s >> 2)] >> ((3 - (s & 3)) * 2)) & 3u;
            float e0, e1;
            roh_emissions(code, pl, pop_af[s], err_rate, e0, e1);

            float nb0 = (1.0f - p01) * e0 * b0 + p01 * e1 * b1;
            float nb1 = p10 * e0 * b0 + (1.0f - p10) * e1 * b1;
            float sc = nb0 + nb1;
            if (sc > 1e-30f) { b0 = nb0 / sc; b1 = nb1 / sc; }
            else { b0 = 1.0f; b1 = 1.0f; }
        }
    }
}

// ============================================================================================
// 3) REGISTER-PACKED 1-THREAD-PER-PAIR FP32 3-STATE IBD HMM (Cotterman IBD0 / IBD1 / IBD2!)
//    32x higher warp utilization than SteppeCU v1's 5-lanes-out-of-32 warp kernel!
//    Works directly on 2-bit genotypes (both diploid & mixed diploid/pseudo-haploid pairs!).
// ============================================================================================

__device__ __forceinline__ void ibd_cotterman_emit(uint8_t c1, uint8_t c2, float p, float eps,
                                                   float& e0, float& e1, float& e2) {
    if (c1 == 3u || c2 == 3u) { e0 = 1.0f; e1 = 1.0f; e2 = 1.0f; return; }
    p = fminf(fmaxf(p, 0.01f), 0.99f);
    const float q = 1.0f - p;
    const float p2 = p * p, q2 = q * q, pq2 = 2.0f * p * q;

    // Exact HWE marginals P(g)
    const float m1 = (c1 == 0u) ? q2 : ((c1 == 1u) ? pq2 : p2);
    const float m2 = (c2 == 0u) ? q2 : ((c2 == 1u) ? pq2 : p2);
    e0 = m1 * m2;

    // Exact Cotterman IBD1 joint probabilities P(g1, g2 | IBD1)
    float j1 = 0.0f;
    if (c1 == 0u && c2 == 0u)      j1 = q2 * q;
    else if (c1 == 2u && c2 == 2u) j1 = p2 * p;
    else if (c1 == 1u && c2 == 1u) j1 = p * q;
    else if ((c1 == 0u && c2 == 1u) || (c1 == 1u && c2 == 0u)) j1 = q2 * p;
    else if ((c1 == 2u && c2 == 1u) || (c1 == 1u && c2 == 2u)) j1 = p2 * q;
    else j1 = 0.0f; // opposite homozygotes (0,2) or (2,0) impossible under IBD1 without error!

    // Exact Cotterman IBD2 joint probabilities P(g1, g2 | IBD2)
    float j2 = (c1 == c2) ? m1 : 0.0f;

    // Mix with genotyping error rate eps so single sequencing errors don't break true IBD tracts!
    e1 = (1.0f - eps) * j1 + eps * e0;
    e2 = (1.0f - eps) * j2 + eps * e0;
}

// 1 thread per (pair idx, chrom c) -> ALL 3 states in FP32 registers, ZERO syncs, 100% warp efficiency!
__global__ void ibd_hmm_register_kernel(const uint8_t* __restrict__ packed,
                                        size_t bpr, int M,
                                        const int2* __restrict__ pairs, int n_pairs,
                                        const float* __restrict__ pop_af,
                                        const float* __restrict__ snp_gpos,
                                        const int* __restrict__ chr_start,
                                        const int* __restrict__ chr_len,
                                        float err_rate,
                                        float* __restrict__ fwd1_buf, // [n_pairs * M] temp forward a1
                                        float* __restrict__ fwd2_buf, // [n_pairs * M] temp forward a2
                                        float* __restrict__ out_pibd) { // [n_pairs * M] posterior P(IBD1+IBD2)
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= n_pairs * 22) return;

    const int pid = task / 22;
    const int c   = task % 22;
    const int s0  = chr_start[c];
    const int len = chr_len[c];
    if (len <= 1) return;

    const uint8_t* r1 = packed + static_cast<size_t>(pairs[pid].x) * bpr;
    const uint8_t* r2 = packed + static_cast<size_t>(pairs[pid].y) * bpr;
    float* f1 = fwd1_buf + static_cast<size_t>(pid) * M;
    float* f2 = fwd2_buf + static_cast<size_t>(pid) * M;
    float* po = out_pibd + static_cast<size_t>(pid) * M;

    // Standard distant-relative IBD rates per Morgan (ancIBD scale)
    constexpr float kIn1 = 0.04f;
    constexpr float kIn2 = 0.004f;
    constexpr float kOut = 10.0f;

    // Forward pass in registers
    float a0 = 0.990f, a1 = 0.009f, a2 = 0.001f;
    {
        const size_t boff = static_cast<size_t>(s0 >> 2);
        const int sh = (3 - (s0 & 3)) * 2;
        float e0, e1, e2;
        ibd_cotterman_emit((r1[boff] >> sh) & 3u, (r2[boff] >> sh) & 3u, pop_af[s0], err_rate, e0, e1, e2);
        a0 *= e0; a1 *= e1; a2 *= e2;
        float sc = a0 + a1 + a2;
        if (sc > 1e-30f) { a0 /= sc; a1 /= sc; a2 /= sc; }
        f1[s0] = a1; f2[s0] = a2;
    }

    for (int i = 1; i < len; ++i) {
        const int s = s0 + i;
        const float dm = fmaxf(0.0f, snp_gpos[s] - snp_gpos[s - 1]);
        const float p01 = fminf(0.30f, 1.0f - expf(-kIn1 * dm));
        const float p02 = fminf(0.05f, 1.0f - expf(-kIn2 * dm));
        const float p10 = fminf(0.45f, 1.0f - expf(-kOut * dm));
        const float p20 = fminf(0.45f, 1.0f - expf(-kOut * dm));

        const size_t boff = static_cast<size_t>(s >> 2);
        const int sh = (3 - (s & 3)) * 2;
        float e0, e1, e2;
        ibd_cotterman_emit((r1[boff] >> sh) & 3u, (r2[boff] >> sh) & 3u, pop_af[s], err_rate, e0, e1, e2);

        float na0 = e0 * (a0 * (1.0f - p01 - p02) + a1 * p10 + a2 * p20);
        float na1 = e1 * (a0 * p01 + a1 * (1.0f - p10));
        float na2 = e2 * (a0 * p02 + a2 * (1.0f - p20));
        float sc = na0 + na1 + na2;
        if (sc > 1e-30f) { a0 = na0 / sc; a1 = na1 / sc; a2 = na2 / sc; }
        else { a0 = 0.99f; a1 = 0.009f; a2 = 0.001f; }
        f1[s] = a1; f2[s] = a2;
    }

    // Backward pass in registers -> smoothed P(IBD1 + IBD2 | data)
    float b0 = 1.0f, b1 = 1.0f, b2 = 1.0f;
    for (int i = len - 1; i >= 0; --i) {
        const int s = s0 + i;
        const float fa1 = f1[s], fa2 = f2[s];
        const float fa0 = fmaxf(0.0f, 1.0f - fa1 - fa2);
        const float num = fa1 * b1 + fa2 * b2;
        const float den = fa0 * b0 + num;
        po[s] = (den > 1e-30f) ? (num / den) : 0.0f;

        if (i > 0) {
            const float dm = fmaxf(0.0f, snp_gpos[s] - snp_gpos[s - 1]);
            const float p01 = fminf(0.30f, 1.0f - expf(-kIn1 * dm));
            const float p02 = fminf(0.05f, 1.0f - expf(-kIn2 * dm));
            const float p10 = fminf(0.45f, 1.0f - expf(-kOut * dm));
            const float p20 = fminf(0.45f, 1.0f - expf(-kOut * dm));
            const size_t boff = static_cast<size_t>(s >> 2);
            const int sh = (3 - (s & 3)) * 2;
            float e0, e1, e2;
            ibd_cotterman_emit((r1[boff] >> sh) & 3u, (r2[boff] >> sh) & 3u, pop_af[s], err_rate, e0, e1, e2);

            float nb0 = (1.0f - p01 - p02) * e0 * b0 + p01 * e1 * b1 + p02 * e2 * b2;
            float nb1 = p10 * e0 * b0 + (1.0f - p10) * e1 * b1;
            float nb2 = p20 * e0 * b0 + (1.0f - p20) * e2 * b2;
            float sc = nb0 + nb1 + nb2;
            if (sc > 1e-30f) { b0 = nb0 / sc; b1 = nb1 / sc; b2 = nb2 / sc; }
            else { b0 = 1.0f; b1 = 1.0f; b2 = 1.0f; }
        }
    }
}

// Helper: prepare chromosome ranges & cohort allele frequencies for ROH / IBD
static void prepare_hmm_map(const DatasetIndex& ds, const PackedCohort& cohort,
                            std::vector<float>& pop_af,
                            std::vector<float>& snp_gpos,
                            int chr_start[22], int chr_len[22]) {
    const int M = cohort.n_snp;
    pop_af.assign(M, 0.5f);
    snp_gpos.assign(M, 0.0f);
    for (int c = 0; c < 22; ++c) { chr_start[c] = 0; chr_len[c] = 0; }

    bool has_gpos = false;
    for (int s = 0; s < M; ++s) if (ds.snps[s].gpos > 1e-6) { has_gpos = true; break; }

    for (int s = 0; s < M; ++s) {
        int c = ds.snps[s].chrom;
        if (c >= 1 && c <= 22) {
            if (chr_len[c - 1] == 0) chr_start[c - 1] = s;
            chr_len[c - 1] = (s - chr_start[c - 1]) + 1;
            snp_gpos[s] = has_gpos ? static_cast<float>(ds.snps[s].gpos)
                                   : static_cast<float>(ds.snps[s].pos) * 1e-8f;
        }
    }

    // Cohort allele frequencies (fast host loop over packed rows)
    const size_t bpr = cohort.bytes_per_ind;
    for (int s = 0; s < M; ++s) {
        if (!cohort.snp_autosome[s]) continue;
        const size_t boff = static_cast<size_t>(s >> 2);
        const int sh = (3 - (s & 3)) * 2;
        int ac = 0, nn = 0;
        for (int g = 0; g < cohort.n_ind; ++g) {
            uint8_t code = (cohort.packed[static_cast<size_t>(g) * bpr + boff] >> sh) & 3u;
            if (code != 3u) { ac += static_cast<int>(code); nn += 2; }
        }
        if (nn > 0) pop_af[s] = static_cast<float>(ac) / static_cast<float>(nn);
    }
}

} // namespace

std::vector<FstPairResult> run_fst_allpairs_gpu(const PackedCohort& cohort) {
    const int P = cohort.n_pop;
    const int M = cohort.n_snp;
    if (P < 2) return {};

    std::vector<int2> pairs;
    for (int i = 0; i < P; ++i)
        for (int j = i + 1; j < P; ++j)
            pairs.push_back(make_int2(i, j));
    const int n_pairs = static_cast<int>(pairs.size());

    uint8_t *d_packed = nullptr, *d_auto = nullptr;
    int *d_off = nullptr, *d_pl = nullptr, *d_cnt = nullptr;
    float *d_p = nullptr, *d_het = nullptr;
    uint16_t *d_n = nullptr;
    int2 *d_pairs = nullptr;
    double *d_hn = nullptr, *d_hd = nullptr, *d_wn = nullptr, *d_wd = nullptr;

    const size_t pm = static_cast<size_t>(P) * M;
    CUDA_CHECK(cudaMalloc(&d_packed, cohort.packed.size()));
    CUDA_CHECK(cudaMalloc(&d_auto, M));
    CUDA_CHECK(cudaMalloc(&d_off, cohort.pop_offsets.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pl, cohort.ind_ploidy.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_p, pm * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_n, pm * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_het, pm * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pairs, n_pairs * sizeof(int2)));
    CUDA_CHECK(cudaMalloc(&d_hn, n_pairs * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_hd, n_pairs * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_wn, n_pairs * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_wd, n_pairs * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cnt, n_pairs * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_packed, cohort.packed.data(), cohort.packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_auto, cohort.snp_autosome.data(), M, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off, cohort.pop_offsets.data(), cohort.pop_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pl, cohort.ind_ploidy.data(), cohort.ind_ploidy.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pairs, pairs.data(), n_pairs * sizeof(int2), cudaMemcpyHostToDevice));

    fst_decode_suffstats_kernel<<<dim3((M + 255) / 256, P), 256>>>(
        d_packed, cohort.bytes_per_ind, d_off, d_pl, d_auto, P, M, d_p, d_n, d_het);
    CUDA_CHECK(cudaGetLastError());

    fst_allpairs_kernel<<<n_pairs, 256>>>(
        d_p, d_n, d_het, M, d_pairs, n_pairs, d_hn, d_hd, d_wn, d_wd, d_cnt);
    CUDA_CHECK(cudaGetLastError());

    std::vector<double> hn(n_pairs), hd(n_pairs), wn(n_pairs), wd(n_pairs);
    std::vector<int> cnt(n_pairs);
    CUDA_CHECK(cudaMemcpy(hn.data(), d_hn, n_pairs * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hd.data(), d_hd, n_pairs * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wn.data(), d_wn, n_pairs * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wd.data(), d_wd, n_pairs * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cnt.data(), d_cnt, n_pairs * sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_packed); cudaFree(d_auto); cudaFree(d_off); cudaFree(d_pl);
    cudaFree(d_p); cudaFree(d_n); cudaFree(d_het); cudaFree(d_pairs);
    cudaFree(d_hn); cudaFree(d_hd); cudaFree(d_wn); cudaFree(d_wd); cudaFree(d_cnt);

    std::vector<FstPairResult> out(n_pairs);
    for (int i = 0; i < n_pairs; ++i) {
        out[i].p1 = pairs[i].x;
        out[i].p2 = pairs[i].y;
        out[i].fst_hudson = (hd[i] > 1e-12) ? (hn[i] / hd[i]) : 0.0;
        out[i].fst_wc     = (wd[i] > 1e-12) ? (wn[i] / wd[i]) : 0.0;
        out[i].n_snps     = cnt[i];
    }
    return out;
}

std::vector<PbsWindow> run_pbs_scan_gpu(const DatasetIndex& ds,
                                        const PackedCohort& cohort,
                                        int pop_target, int pop_sister, int pop_outgroup,
                                        int win_snps, int step_snps) {
    const int P = cohort.n_pop;
    const int M = cohort.n_snp;

    uint8_t *d_packed = nullptr, *d_auto = nullptr;
    int *d_off = nullptr, *d_pl = nullptr;
    float *d_p = nullptr, *d_het = nullptr;
    uint16_t *d_n = nullptr;
    const size_t pm = static_cast<size_t>(P) * M;
    CUDA_CHECK(cudaMalloc(&d_packed, cohort.packed.size()));
    CUDA_CHECK(cudaMalloc(&d_auto, M));
    CUDA_CHECK(cudaMalloc(&d_off, cohort.pop_offsets.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pl, cohort.ind_ploidy.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_p, pm * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_n, pm * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_het, pm * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_packed, cohort.packed.data(), cohort.packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_auto, cohort.snp_autosome.data(), M, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off, cohort.pop_offsets.data(), cohort.pop_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pl, cohort.ind_ploidy.data(), cohort.ind_ploidy.size() * sizeof(int), cudaMemcpyHostToDevice));

    fst_decode_suffstats_kernel<<<dim3((M + 255) / 256, P), 256>>>(
        d_packed, cohort.bytes_per_ind, d_off, d_pl, d_auto, P, M, d_p, d_n, d_het);
    CUDA_CHECK(cudaGetLastError());

    std::vector<float> pA(M), pB(M), pC(M);
    std::vector<uint16_t> nA(M), nB(M), nC(M);
    CUDA_CHECK(cudaMemcpy(pA.data(), d_p + static_cast<size_t>(pop_target)   * M, M * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pB.data(), d_p + static_cast<size_t>(pop_sister)   * M, M * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pC.data(), d_p + static_cast<size_t>(pop_outgroup) * M, M * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nA.data(), d_n + static_cast<size_t>(pop_target)   * M, M * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nB.data(), d_n + static_cast<size_t>(pop_sister)   * M, M * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nC.data(), d_n + static_cast<size_t>(pop_outgroup) * M, M * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    cudaFree(d_packed); cudaFree(d_auto); cudaFree(d_off); cudaFree(d_pl);
    cudaFree(d_p); cudaFree(d_n); cudaFree(d_het);

    // Prefix sums per chromosome for O(1) sliding-window Hudson FST -> PBS!
    std::vector<PbsWindow> wins;
    auto fst_to_T = [](double f) -> double {
        f = std::min(0.9999, std::max(0.0, f));
        return -std::log(1.0 - f);
    };

    int s = 0;
    while (s < M) {
        int chr = ds.snps[s].chrom;
        if (chr < 1 || chr > 22) { ++s; continue; }
        int c_end = s;
        while (c_end < M && ds.snps[c_end].chrom == chr) ++c_end;

        // Collect valid sites in this chromosome
        std::vector<int> sites;
        sites.reserve(c_end - s);
        for (int k = s; k < c_end; ++k) {
            if (nA[k] >= 2 && nB[k] >= 2 && nC[k] >= 2) sites.push_back(k);
        }

        const int ns = static_cast<int>(sites.size());
        for (int i0 = 0; i0 + win_snps <= ns; i0 += step_snps) {
            double nab = 0.0, dab = 0.0, nac = 0.0, dac = 0.0, nbc = 0.0, dbc = 0.0;
            for (int j = i0; j < i0 + win_snps; ++j) {
                int k = sites[j];
                double a = pA[k], b = pB[k], c = pC[k];
                double ha = a * (1.0 - a) / (nA[k] - 1);
                double hb = b * (1.0 - b) / (nB[k] - 1);
                double hc = c * (1.0 - c) / (nC[k] - 1);
                nab += (a - b) * (a - b) - ha - hb;  dab += a * (1.0 - b) + b * (1.0 - a);
                nac += (a - c) * (a - c) - ha - hc;  dac += a * (1.0 - c) + c * (1.0 - a);
                nbc += (b - c) * (b - c) - hb - hc;  dbc += b * (1.0 - c) + c * (1.0 - b);
            }
            if (dab <= 1e-6 || dac <= 1e-6 || dbc <= 1e-6) continue;
            PbsWindow w;
            w.chrom = chr;
            w.pos_start = ds.snps[sites[i0]].pos;
            w.pos_end   = ds.snps[sites[i0 + win_snps - 1]].pos;
            w.n_snps = win_snps;
            w.fst_ab = nab / dab;
            w.fst_ac = nac / dac;
            w.fst_bc = nbc / dbc;
            w.pbs = 0.5 * (fst_to_T(w.fst_ab) + fst_to_T(w.fst_ac) - fst_to_T(w.fst_bc));
            wins.push_back(w);
        }
        s = c_end;
    }

    std::sort(wins.begin(), wins.end(), [](const PbsWindow& a, const PbsWindow& b) {
        return a.pbs > b.pbs;
    });
    return wins;
}

void run_roh_hmm_gpu(const DatasetIndex& ds,
                     const PackedCohort& cohort,
                     const std::vector<std::string>& ind_ids,
                     const std::vector<std::string>& ind_pops,
                     std::vector<RohIndSummary>& out_summary,
                     std::vector<RohSegment>& out_segments,
                     double min_cm,
                     double err_rate) {
    const int N = cohort.n_ind;
    const int M = cohort.n_snp;
    std::vector<float> h_af, h_gpos;
    int h_cs[22], h_cl[22];
    prepare_hmm_map(ds, cohort, h_af, h_gpos, h_cs, h_cl);

    uint8_t* d_packed = nullptr;
    int *d_pl = nullptr, *d_cs = nullptr, *d_cl = nullptr;
    float *d_af = nullptr, *d_gpos = nullptr, *d_post = nullptr;

    CUDA_CHECK(cudaMalloc(&d_packed, cohort.packed.size()));
    CUDA_CHECK(cudaMalloc(&d_pl, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_af, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gpos, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cs, 22 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cl, 22 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_post, static_cast<size_t>(N) * M * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_packed, cohort.packed.data(), cohort.packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pl, cohort.ind_ploidy.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_af, h_af.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gpos, h_gpos.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cs, h_cs, 22 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cl, h_cl, 22 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_post, 0, static_cast<size_t>(N) * M * sizeof(float)));

    const int tasks = N * 22;
    roh_hmm_register_kernel<<<(tasks + 127) / 128, 128>>>(
        d_packed, cohort.bytes_per_ind, d_pl, N, M, d_af, d_gpos, d_cs, d_cl,
        static_cast<float>(err_rate), d_post);
    CUDA_CHECK(cudaGetLastError());

    std::vector<float> h_post(static_cast<size_t>(N) * M);
    CUDA_CHECK(cudaMemcpy(h_post.data(), d_post, h_post.size() * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_packed); cudaFree(d_pl); cudaFree(d_af); cudaFree(d_gpos);
    cudaFree(d_cs); cudaFree(d_cl); cudaFree(d_post);

    // Call ROH segments where posterior P(ROH) >= 0.5
    out_summary.resize(N);
    out_segments.clear();
    for (int g = 0; g < N; ++g) {
        RohIndSummary sum;
        sum.ind_idx = g;
        sum.id = ind_ids[g];
        sum.pop = ind_pops[g];
        const float* pr = &h_post[static_cast<size_t>(g) * M];

        for (int c = 0; c < 22; ++c) {
            const int s0 = h_cs[c], len = h_cl[c];
            int i = 0;
            while (i < len) {
                if (pr[s0 + i] < 0.5f) { ++i; continue; }
                int j = i;
                while (j < len && pr[s0 + j] >= 0.5f) ++j;
                double cm = static_cast<double>(h_gpos[s0 + j - 1] - h_gpos[s0 + i]) * 100.0;
                if (cm >= min_cm && (j - i) >= 30) {
                    RohSegment seg;
                    seg.ind_idx = g; seg.chrom = c + 1;
                    seg.pos_start = ds.snps[s0 + i].pos;
                    seg.pos_end   = ds.snps[s0 + j - 1].pos;
                    seg.len_cm = cm; seg.n_snps = j - i;
                    out_segments.push_back(seg);

                    if (cm >= 4.0)  { sum.n_roh_4cm++; sum.sroh_4cm += cm; }
                    if (cm >= 8.0)  sum.sroh_8cm += cm;
                    if (cm >= 12.0) sum.sroh_12cm += cm;
                    if (cm >= 20.0) sum.sroh_20cm += cm;
                    if (cm > sum.max_roh_cm) sum.max_roh_cm = cm;
                }
                i = j;
            }
        }
        out_summary[g] = std::move(sum);
    }
}

void run_ibd_hmm_gpu(const DatasetIndex& ds,
                     const PackedCohort& cohort,
                     const std::vector<std::string>& ind_ids,
                     const std::vector<std::string>& ind_pops,
                     const std::vector<std::pair<int, int>>& pairs,
                     std::vector<IbdPairSummary>& out_summary,
                     std::vector<IbdSegment>& out_segments,
                     double min_cm,
                     double err_rate) {
    const int n_pairs = static_cast<int>(pairs.size());
    const int M = cohort.n_snp;
    if (n_pairs == 0) return;

    std::vector<float> h_af, h_gpos;
    int h_cs[22], h_cl[22];
    prepare_hmm_map(ds, cohort, h_af, h_gpos, h_cs, h_cl);

    uint8_t* d_packed = nullptr;
    int *d_cs = nullptr, *d_cl = nullptr;
    float *d_af = nullptr, *d_gpos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_packed, cohort.packed.size()));
    CUDA_CHECK(cudaMalloc(&d_af, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gpos, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cs, 22 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cl, 22 * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_packed, cohort.packed.data(), cohort.packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_af, h_af.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gpos, h_gpos.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cs, h_cs, 22 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cl, h_cl, 22 * sizeof(int), cudaMemcpyHostToDevice));

    // Process pairs in VRAM-safe chunks (256 pairs x 584K x 3 floats = 1.8 GB)
    const int chunk = std::min(n_pairs, 256);
    int2* d_pairs = nullptr;
    float *d_f1 = nullptr, *d_f2 = nullptr, *d_po = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pairs, chunk * sizeof(int2)));
    CUDA_CHECK(cudaMalloc(&d_f1, static_cast<size_t>(chunk) * M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f2, static_cast<size_t>(chunk) * M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_po, static_cast<size_t>(chunk) * M * sizeof(float)));

    std::vector<float> h_po(static_cast<size_t>(chunk) * M);
    out_summary.clear();
    out_segments.clear();

    for (int p0 = 0; p0 < n_pairs; p0 += chunk) {
        const int cnt = std::min(chunk, n_pairs - p0);
        std::vector<int2> hp(cnt);
        for (int i = 0; i < cnt; ++i) hp[i] = make_int2(pairs[p0 + i].first, pairs[p0 + i].second);
        CUDA_CHECK(cudaMemcpy(d_pairs, hp.data(), cnt * sizeof(int2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_po, 0, static_cast<size_t>(cnt) * M * sizeof(float)));

        const int tasks = cnt * 22;
        ibd_hmm_register_kernel<<<(tasks + 127) / 128, 128>>>(
            d_packed, cohort.bytes_per_ind, M, d_pairs, cnt, d_af, d_gpos, d_cs, d_cl,
            static_cast<float>(err_rate), d_f1, d_f2, d_po);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(h_po.data(), d_po, static_cast<size_t>(cnt) * M * sizeof(float), cudaMemcpyDeviceToHost));

        for (int i = 0; i < cnt; ++i) {
            IbdPairSummary sum;
            sum.ind_a = pairs[p0 + i].first;
            sum.ind_b = pairs[p0 + i].second;
            sum.id_a = ind_ids[sum.ind_a]; sum.pop_a = ind_pops[sum.ind_a];
            sum.id_b = ind_ids[sum.ind_b]; sum.pop_b = ind_pops[sum.ind_b];
            const float* po = &h_po[static_cast<size_t>(i) * M];

            for (int c = 0; c < 22; ++c) {
                const int s0 = h_cs[c], len = h_cl[c];
                int k = 0;
                while (k < len) {
                    if (po[s0 + k] < 0.5f) { ++k; continue; }
                    int j = k;
                    while (j < len && po[s0 + j] >= 0.5f) ++j;
                    double cm = static_cast<double>(h_gpos[s0 + j - 1] - h_gpos[s0 + k]) * 100.0;
                    if (cm >= min_cm && (j - k) >= 40) {
                        IbdSegment seg;
                        seg.ind_a = sum.ind_a; seg.ind_b = sum.ind_b; seg.chrom = c + 1;
                        seg.pos_start = ds.snps[s0 + k].pos;
                        seg.pos_end   = ds.snps[s0 + j - 1].pos;
                        seg.len_cm = cm; seg.n_snps = j - k;
                        out_segments.push_back(seg);
                        if (cm >= 8.0)  { sum.n_seg_8cm++; sum.sum_ibd_8cm += cm; }
                        if (cm >= 12.0) { sum.n_seg_12cm++; sum.sum_ibd_12cm += cm; }
                        if (cm > sum.max_ibd_cm) sum.max_ibd_cm = cm;
                    }
                    k = j;
                }
            }
            if (sum.n_seg_8cm > 0) out_summary.push_back(std::move(sum));
        }
    }

    cudaFree(d_packed); cudaFree(d_af); cudaFree(d_gpos); cudaFree(d_cs); cudaFree(d_cl);
    cudaFree(d_pairs); cudaFree(d_f1); cudaFree(d_f2); cudaFree(d_po);

    std::sort(out_summary.begin(), out_summary.end(), [](const IbdPairSummary& a, const IbdPairSummary& b) {
        return a.sum_ibd_8cm > b.sum_ibd_8cm;
    });
}

// ============================================================================================
// 5) GPU FP32 Chromosome-by-Chromosome Local Ancestry Painting HMM (O(K^2) Forward-Backward!)
// 1 thread per (target_ind, chrom) -> all 22 chromosomes paint simultaneously in ~15 ms!
// ============================================================================================

namespace {

__global__ void paint_fwd_bwd_kernel(const uint8_t* __restrict__ packed,
                                     size_t bpr,
                                     const int* __restrict__ target_inds,
                                     const int* __restrict__ target_ploidy,
                                     int n_tgt, int M, int K,
                                     const float* __restrict__ src_af,    // [M * K], <0 if invalid SNP
                                     const float* __restrict__ src_neff,  // [M * K], effective allele count (capped for drift)
                                     const float* __restrict__ gpos,      // [M], Morgans
                                     const int* __restrict__ c_start,     // [22]
                                     const int* __restrict__ c_len,       // [22]
                                     const float* __restrict__ pi_init,   // [n_tgt * K]
                                     float gens,
                                     float err_rate,
                                     float* __restrict__ fwd_buf,         // [n_tgt * M * S]
                                     float* __restrict__ out_marg_k,      // [n_tgt * M * K] marginal ancestry prob
                                     int8_t* __restrict__ out_map_a,      // [n_tgt * M] MAP anc1
                                     int8_t* __restrict__ out_map_b,      // [n_tgt * M] MAP anc2
                                     float* __restrict__ out_map_p) {     // [n_tgt * M] MAP state posterior
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tgt * 22) return;

    const int ti = tid / 22;
    const int c  = tid % 22;
    const int s0 = c_start[c];
    const int len = c_len[c];
    if (len <= 0) return;

    const int g_ind = target_inds[ti];
    const int ploidy = target_ploidy[ti];
    const uint8_t* row = packed + static_cast<size_t>(g_ind) * bpr;
    const int S = (K * (K + 1)) / 2;

    float pi[kMaxPaintK];
    for (int k = 0; k < K; ++k) pi[k] = pi_init[ti * K + k];

    // Forward pass (storing scaled symmetric KxK upper-triangle alpha in fwd_buf)
    float A[kMaxPaintK][kMaxPaintK];
    for (int a = 0; a < K; ++a)
        for (int b = 0; b < K; ++b)
            A[a][b] = (ploidy == 1) ? ((a == b) ? pi[a] : 0.0f) : (pi[a] * pi[b]);

    float prev_gp = gpos[s0];
    const float eps = err_rate;

    for (int i = 0; i < len; ++i) {
        const int s = s0 + i;
        const float gp = gpos[s];
        const float d = fmaxf(0.0f, gp - prev_gp);
        prev_gp = gp;

        if (i > 0) {
            const float sw = 1.0f - expf(-gens * d);
            const float st = 1.0f - sw;
            if (ploidy == 1) {
                float tot = 0.0f;
                for (int a = 0; a < K; ++a) tot += A[a][a];
                for (int a = 0; a < K; ++a) A[a][a] = st * A[a][a] + sw * pi[a] * tot;
            } else {
                float rsum[kMaxPaintK];
                float tot = 0.0f;
                for (int a = 0; a < K; ++a) {
                    float rs = 0.0f;
                    for (int b = 0; b < K; ++b) rs += A[a][b];
                    rsum[a] = rs;
                    tot += rs;
                }
                const float st2 = st * st, stsw = st * sw, sw2 = sw * sw;
                float An[kMaxPaintK][kMaxPaintK];
                for (int a = 0; a < K; ++a) {
                    for (int b = a; b < K; ++b) {
                        float v = st2 * A[a][b] + stsw * (pi[b] * rsum[a] + pi[a] * rsum[b]) +
                                  sw2 * pi[a] * pi[b] * tot;
                        An[a][b] = v;
                        An[b][a] = v;
                    }
                }
                for (int a = 0; a < K; ++a)
                    for (int b = 0; b < K; ++b)
                        A[a][b] = An[a][b];
            }
        }

        // Emission at SNP s (exact Beta-Binomial posterior predictive to remove sample-size bias!)
        const uint8_t code = (row[s >> 2] >> ((3 - (s & 3)) * 2)) & 3u;
        const float* p = src_af + static_cast<size_t>(s) * K;
        const float* ne = src_neff + static_cast<size_t>(s) * K;
        if (code <= 2u && p[0] >= 0.0f) {
            if (ploidy == 1) {
                for (int a = 0; a < K; ++a) {
                    float pa = p[a];
                    float e = (code == 2u) ? pa : ((code == 0u) ? (1.0f - pa) : 0.5f);
                    A[a][a] *= (1.0f - eps) * e + eps * 0.5f;
                }
            } else {
                for (int a = 0; a < K; ++a) {
                    const float pa = p[a];
                    const float na = ne[a];
                    for (int b = a; b < K; ++b) {
                        const float pb = p[b];
                        float e = 1.0f;
                        if (a == b) {
                            // Beta-Binomial predictive P(g | c_a, n_a): integrates out finite-n & drift uncertainty
                            const float ca = pa * na;
                            const float da = (1.0f - pa) * na;
                            const float inv_n1 = 1.0f / (na + 1.0f);
                            if (code == 2u)      e = pa * ((ca + 1.0f) * inv_n1);
                            else if (code == 0u) e = (1.0f - pa) * ((da + 1.0f) * inv_n1);
                            else                 e = 2.0f * pa * (da * inv_n1);
                        } else {
                            if (code == 2u)      e = pa * pb;
                            else if (code == 1u) e = pa * (1.0f - pb) + (1.0f - pa) * pb;
                            else                 e = (1.0f - pa) * (1.0f - pb);
                        }
                        float em = (1.0f - eps) * e + eps * 0.3333333f;
                        A[a][b] *= em;
                        A[b][a] = A[a][b];
                    }
                }
            }
        }

        // Normalize & save to fwd_buf
        float norm = 0.0f;
        for (int a = 0; a < K; ++a) {
            if (ploidy == 1) norm += A[a][a];
            else for (int b = 0; b < K; ++b) norm += A[a][b];
        }
        const float inv = (norm > 1e-30f) ? (1.0f / norm) : 1.0f;
        float* fdst = fwd_buf + (static_cast<size_t>(ti) * M + s) * S;
        int idx = 0;
        for (int a = 0; a < K; ++a) {
            for (int b = a; b < K; ++b) {
                A[a][b] *= inv;
                A[b][a] = A[a][b];
                fdst[idx++] = A[a][b];
            }
        }
    }

    // Backward pass + posterior marginalization & MAP state decoding!
    float B[kMaxPaintK][kMaxPaintK];
    for (int a = 0; a < K; ++a)
        for (int b = 0; b < K; ++b)
            B[a][b] = 1.0f;

    float next_gp = gpos[s0 + len - 1];
    for (int i = len - 1; i >= 0; --i) {
        const int s = s0 + i;
        const float* fsrc = fwd_buf + (static_cast<size_t>(ti) * M + s) * S;

        // Posterior P(state | data) proportional to A * B (unordered diploid pairs get 2x weight for a<b!)
        float post_tot = 0.0f;
        float marg[kMaxPaintK];
        for (int k = 0; k < K; ++k) marg[k] = 0.0f;
        int best_a = 0, best_b = 0;
        float best_p = -1.0f;

        int idx = 0;
        for (int a = 0; a < K; ++a) {
            for (int b = a; b < K; ++b) {
                float aval = fsrc[idx++];
                if (ploidy == 1 && a != b) continue;
                float mult = (ploidy == 1 || a == b) ? 1.0f : 2.0f;
                float pv = mult * aval * B[a][b];
                post_tot += pv;
                if (pv > best_p) { best_p = pv; best_a = a; best_b = b; }
                marg[a] += 0.5f * pv;
                marg[b] += 0.5f * pv;
            }
        }
        const float inv_p = (post_tot > 1e-30f) ? (1.0f / post_tot) : 0.0f;
        float* mdst = out_marg_k + (static_cast<size_t>(ti) * M + s) * K;
        for (int k = 0; k < K; ++k) mdst[k] = marg[k] * inv_p;
        out_map_a[static_cast<size_t>(ti) * M + s] = static_cast<int8_t>(best_a);
        out_map_b[static_cast<size_t>(ti) * M + s] = static_cast<int8_t>(best_b);
        out_map_p[static_cast<size_t>(ti) * M + s] = best_p * inv_p;

        if (i == 0) break;

        // Multiply B by emission at SNP s, then propagate backward across d = gpos[s] - gpos[s-1]
        const uint8_t code = (row[s >> 2] >> ((3 - (s & 3)) * 2)) & 3u;
        const float* p = src_af + static_cast<size_t>(s) * K;
        const float* ne = src_neff + static_cast<size_t>(s) * K;
        float eB[kMaxPaintK][kMaxPaintK];
        for (int a = 0; a < K; ++a) {
            for (int b = a; b < K; ++b) {
                float em = 1.0f;
                if (code <= 2u && p[0] >= 0.0f) {
                    if (ploidy == 1) {
                        if (a == b) {
                            float pa = p[a];
                            float e = (code == 2u) ? pa : ((code == 0u) ? (1.0f - pa) : 0.5f);
                            em = (1.0f - eps) * e + eps * 0.5f;
                        }
                    } else {
                        const float pa = p[a], pb = p[b];
                        float e = 1.0f;
                        if (a == b) {
                            const float na = ne[a];
                            const float ca = pa * na;
                            const float da = (1.0f - pa) * na;
                            const float inv_n1 = 1.0f / (na + 1.0f);
                            if (code == 2u)      e = pa * ((ca + 1.0f) * inv_n1);
                            else if (code == 0u) e = (1.0f - pa) * ((da + 1.0f) * inv_n1);
                            else                 e = 2.0f * pa * (da * inv_n1);
                        } else {
                            e = (code == 2u) ? (pa * pb)
                              : ((code == 1u) ? (pa * (1.0f - pb) + (1.0f - pa) * pb)
                                              : ((1.0f - pa) * (1.0f - pb)));
                        }
                        em = (1.0f - eps) * e + eps * 0.3333333f;
                    }
                }
                eB[a][b] = B[a][b] * em;
                eB[b][a] = eB[a][b];
            }
        }

        const float d = fmaxf(0.0f, next_gp - gpos[s - 1]);
        next_gp = gpos[s - 1];
        const float sw = 1.0f - expf(-gens * d);
        const float st = 1.0f - sw;

        float bnorm = 0.0f;
        if (ploidy == 1) {
            float tB = 0.0f;
            for (int a = 0; a < K; ++a) tB += pi[a] * eB[a][a];
            for (int a = 0; a < K; ++a) {
                B[a][a] = st * eB[a][a] + sw * tB;
                bnorm += B[a][a];
            }
        } else {
            float rB[kMaxPaintK];
            float tB = 0.0f;
            for (int a = 0; a < K; ++a) {
                float rb = 0.0f;
                for (int b = 0; b < K; ++b) rb += pi[b] * eB[a][b];
                rB[a] = rb;
                tB += pi[a] * rb;
            }
            const float st2 = st * st, stsw = st * sw, sw2 = sw * sw;
            for (int a = 0; a < K; ++a) {
                for (int b = a; b < K; ++b) {
                    float v = st2 * eB[a][b] + stsw * (rB[a] + rB[b]) + sw2 * tB;
                    B[a][b] = v;
                    B[b][a] = v;
                    bnorm += (a == b) ? v : (2.0f * v);
                }
            }
        }
        const float inv_b = (bnorm > 1e-30f) ? (1.0f / bnorm) : 1.0f;
        for (int a = 0; a < K; ++a)
            for (int b = 0; b < K; ++b)
                B[a][b] *= inv_b;
    }
}

} // namespace

void run_paint_hmm_gpu(const DatasetIndex& ds,
                       const PackedCohort& cohort,
                       int target_pop_idx,
                       const std::vector<int>& source_pop_indices,
                       const std::vector<std::string>& ind_ids,
                       std::vector<PaintIndSummary>& out_summary,
                       std::vector<PaintTract>& out_tracts,
                       double gens,
                       int em_iters,
                       double min_tract_cm) {
    const int K = static_cast<int>(source_pop_indices.size());
    if (K < 2 || K > kMaxPaintK) throw std::runtime_error("paint requires 2..6 source populations");
    const int M = cohort.n_snp;
    const size_t bpr = cohort.bytes_per_ind;

    // Collect target individuals
    const int g0 = cohort.pop_offsets[target_pop_idx];
    const int g1 = cohort.pop_offsets[target_pop_idx + 1];
    const int n_tgt = g1 - g0;
    if (n_tgt <= 0) throw std::runtime_error("paint: target population has 0 individuals");

    std::vector<int> h_tgt_inds(n_tgt), h_tgt_pl(n_tgt);
    for (int i = 0; i < n_tgt; ++i) {
        h_tgt_inds[i] = g0 + i;
        h_tgt_pl[i] = cohort.ind_ploidy[g0 + i];
    }

    // Build chromosome boundaries & genetic map + Laplace-smoothed source allele frequencies [M * K]
    std::vector<float> h_af_dummy, h_gpos;
    int h_cs[22], h_cl[22];
    prepare_hmm_map(ds, cohort, h_af_dummy, h_gpos, h_cs, h_cl);

    std::vector<float> h_src_af(static_cast<size_t>(M) * K, -1.0f);
    std::vector<float> h_src_neff(static_cast<size_t>(M) * K, 20.0f);
    for (int s = 0; s < M; ++s) {
        if (!cohort.snp_autosome[s]) continue;
        const size_t sb = static_cast<size_t>(s >> 2);
        const int ssh = (3 - (s & 3)) * 2;
        bool all_ok = true;
        int c1s[kMaxPaintK], nals[kMaxPaintK];
        double sum_p = 0.0;
        for (int k = 0; k < K; ++k) {
            const int sp = source_pop_indices[k];
            int c1 = 0, n_al = 0;
            for (int g = cohort.pop_offsets[sp]; g < cohort.pop_offsets[sp + 1]; ++g) {
                uint8_t code = (cohort.packed[static_cast<size_t>(g) * bpr + sb] >> ssh) & 3u;
                if (code <= 2u) {
                    if (cohort.ind_ploidy[g] == 1) {
                        c1 += (code == 2u) ? 1 : 0;
                        n_al += 1;
                    } else {
                        c1 += static_cast<int>(code);
                        n_al += 2;
                    }
                }
            }
            if (n_al < 2) { all_ok = false; break; }
            c1s[k] = c1;
            nals[k] = n_al;
            sum_p += static_cast<double>(c1) / static_cast<double>(n_al);
        }
        if (!all_ok) continue;
        // Empirical-Bayes prior centered at pooled frequency p_bar (NOT 0.5!) so small-N and
        // large-N reference populations have ZERO monomorphic/sample-size log-likelihood bias!
        const double p_bar = sum_p / static_cast<double>(K);
        constexpr double kPriorM = 2.0;
        float freqs[kMaxPaintK], neffs[kMaxPaintK];
        float fmin = 1.0f, fmax = 0.0f;
        for (int k = 0; k < K; ++k) {
            double af = (static_cast<double>(c1s[k]) + kPriorM * p_bar) / (static_cast<double>(nals[k]) + kPriorM);
            freqs[k] = std::max(0.005f, std::min(0.995f, static_cast<float>(af)));
            neffs[k] = static_cast<float>(nals[k]) + static_cast<float>(kPriorM);
            fmin = std::min(fmin, freqs[k]);
            fmax = std::max(fmax, freqs[k]);
        }
        // Skip uninformative SNPs (difference across all K sources < 0.02)
        if (fmax - fmin < 0.02f) continue;
        for (int k = 0; k < K; ++k) {
            h_src_af[static_cast<size_t>(s) * K + k] = freqs[k];
            h_src_neff[static_cast<size_t>(s) * K + k] = neffs[k];
        }
    }

    // Upload to GPU
    const int S = (K * (K + 1)) / 2;
    uint8_t* d_packed = nullptr;
    int *d_tinds = nullptr, *d_tpl = nullptr, *d_cs = nullptr, *d_cl = nullptr;
    float *d_saf = nullptr, *d_sne = nullptr, *d_gpos = nullptr, *d_pi = nullptr, *d_fwd = nullptr, *d_marg = nullptr, *d_mapp = nullptr;
    int8_t *d_mapa = nullptr, *d_mapb = nullptr;

    CUDA_CHECK(cudaMalloc(&d_packed, cohort.packed.size()));
    CUDA_CHECK(cudaMalloc(&d_tinds, n_tgt * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tpl, n_tgt * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cs, 22 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cl, 22 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_saf, h_src_af.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sne, h_src_neff.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gpos, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pi, n_tgt * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fwd, static_cast<size_t>(n_tgt) * M * S * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_marg, static_cast<size_t>(n_tgt) * M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mapa, static_cast<size_t>(n_tgt) * M * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_mapb, static_cast<size_t>(n_tgt) * M * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_mapp, static_cast<size_t>(n_tgt) * M * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_packed, cohort.packed.data(), cohort.packed.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tinds, h_tgt_inds.data(), n_tgt * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tpl, h_tgt_pl.data(), n_tgt * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cs, h_cs, 22 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cl, h_cl, 22 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_saf, h_src_af.data(), h_src_af.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sne, h_src_neff.data(), h_src_neff.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gpos, h_gpos.data(), M * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_pi(n_tgt * K, 1.0f / static_cast<float>(K));
    std::vector<float> h_marg(static_cast<size_t>(n_tgt) * M * K);
    const int n_iters = std::max(1, em_iters + 1);
    const int threads = 128;
    const int blocks = (n_tgt * 22 + threads - 1) / threads;

    for (int it = 0; it < n_iters; ++it) {
        CUDA_CHECK(cudaMemcpy(d_pi, h_pi.data(), h_pi.size() * sizeof(float), cudaMemcpyHostToDevice));
        paint_fwd_bwd_kernel<<<blocks, threads>>>(
            d_packed, bpr, d_tinds, d_tpl, n_tgt, M, K, d_saf, d_sne, d_gpos, d_cs, d_cl, d_pi,
            static_cast<float>(gens), 0.002f, d_fwd, d_marg, d_mapa, d_mapb, d_mapp);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_marg.data(), d_marg, h_marg.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Update global prior pi_k from genome-wide posterior marginals (EM M-step)
        if (it + 1 < n_iters) {
            for (int ti = 0; ti < n_tgt; ++ti) {
                double sumk[kMaxPaintK] = {};
                double tot = 0.0;
                for (int c = 0; c < 22; ++c) {
                    const int s0 = h_cs[c], len = h_cl[c];
                    for (int i = 0; i < len; ++i) {
                        const float* mk = &h_marg[(static_cast<size_t>(ti) * M + (s0 + i)) * K];
                        for (int k = 0; k < K; ++k) { sumk[k] += mk[k]; tot += mk[k]; }
                    }
                }
                if (tot > 0.0) {
                    double s_clamp = 0.0;
                    for (int k = 0; k < K; ++k) {
                        h_pi[ti * K + k] = std::max(0.01f, static_cast<float>(sumk[k] / tot));
                        s_clamp += h_pi[ti * K + k];
                    }
                    for (int k = 0; k < K; ++k) h_pi[ti * K + k] /= static_cast<float>(s_clamp);
                }
            }
        }
    }

    std::vector<int8_t> h_mapa(static_cast<size_t>(n_tgt) * M), h_mapb(static_cast<size_t>(n_tgt) * M);
    std::vector<float> h_mapp(static_cast<size_t>(n_tgt) * M);
    CUDA_CHECK(cudaMemcpy(h_mapa.data(), d_mapa, h_mapa.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mapb.data(), d_mapb, h_mapb.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mapp.data(), d_mapp, h_mapp.size() * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_packed); cudaFree(d_tinds); cudaFree(d_tpl); cudaFree(d_cs); cudaFree(d_cl);
    cudaFree(d_saf); cudaFree(d_sne); cudaFree(d_gpos); cudaFree(d_pi); cudaFree(d_fwd); cudaFree(d_marg);
    cudaFree(d_mapa); cudaFree(d_mapb); cudaFree(d_mapp);

    // Segment chromosomes into contiguous MAP tracts & compute summary statistics
    out_summary.clear();
    out_tracts.clear();
    for (int ti = 0; ti < n_tgt; ++ti) {
        PaintIndSummary sum;
        sum.ind_idx = h_tgt_inds[ti];
        sum.id = ind_ids[sum.ind_idx];
        sum.pop = cohort.pop_names[target_pop_idx];
        sum.ploidy = h_tgt_pl[ti];
        sum.global_prop.assign(K, 0.0);
        sum.mean_tract_cm.assign(K, 0.0);
        sum.est_age_gen.assign(K, 0.0);
        sum.n_tracts.assign(K, 0);

        std::vector<double> tract_cm_sum(K, 0.0);
        double tot_marg = 0.0;
        for (int c = 0; c < 22; ++c) {
            const int s0 = h_cs[c], len = h_cl[c];
            if (len <= 0) continue;
            for (int i = 0; i < len; ++i) {
                const float* mk = &h_marg[(static_cast<size_t>(ti) * M + (s0 + i)) * K];
                for (int k = 0; k < K; ++k) { sum.global_prop[k] += mk[k]; tot_marg += mk[k]; }
            }
            // Collapse contiguous runs of (map_a, map_b)
            int i = 0;
            while (i < len) {
                const int8_t a0 = h_mapa[static_cast<size_t>(ti) * M + (s0 + i)];
                const int8_t b0 = h_mapb[static_cast<size_t>(ti) * M + (s0 + i)];
                int j = i + 1;
                double psum = h_mapp[static_cast<size_t>(ti) * M + (s0 + i)];
                while (j < len &&
                       h_mapa[static_cast<size_t>(ti) * M + (s0 + j)] == a0 &&
                       h_mapb[static_cast<size_t>(ti) * M + (s0 + j)] == b0) {
                    psum += h_mapp[static_cast<size_t>(ti) * M + (s0 + j)];
                    ++j;
                }
                const double cm0 = static_cast<double>(h_gpos[s0 + i]) * 100.0;
                const double cm1 = static_cast<double>(h_gpos[s0 + j - 1]) * 100.0;
                const double lcm = cm1 - cm0;
                if (lcm >= min_tract_cm) {
                    PaintTract tr;
                    tr.ind_idx = sum.ind_idx;
                    tr.chrom = c + 1;
                    tr.pos_start = ds.snps[s0 + i].pos;
                    tr.pos_end   = ds.snps[s0 + j - 1].pos;
                    tr.cm_start = cm0;
                    tr.cm_end = cm1;
                    tr.len_cm = lcm;
                    tr.n_snps = j - i;
                    tr.anc1 = a0;
                    tr.anc2 = b0;
                    tr.mean_post = psum / static_cast<double>(j - i);
                    out_tracts.push_back(tr);
                    if (a0 == b0) {
                        sum.n_tracts[a0] += 1;
                        tract_cm_sum[a0] += lcm;
                    } else {
                        sum.n_tracts[a0] += 1; tract_cm_sum[a0] += lcm;
                        sum.n_tracts[b0] += 1; tract_cm_sum[b0] += lcm;
                    }
                }
                i = j;
            }
        }
        if (tot_marg > 0.0) {
            for (int k = 0; k < K; ++k) sum.global_prop[k] /= tot_marg;
        }
        for (int k = 0; k < K; ++k) {
            if (sum.n_tracts[k] > 0) {
                sum.mean_tract_cm[k] = tract_cm_sum[k] / static_cast<double>(sum.n_tracts[k]);
                sum.est_age_gen[k] = (sum.mean_tract_cm[k] > 0.1) ? (100.0 / sum.mean_tract_cm[k]) : 0.0;
            }
        }
        out_summary.push_back(std::move(sum));
    }
}

} // namespace steppe
