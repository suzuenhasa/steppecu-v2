#pragma once

#include "geno_io.hpp"

#include <cstdint>
#include <vector>

namespace steppe {

// Result of a single f2 / f3 / f4 / D-statistic with exact Busing (1999) weighted block jackknife
struct FStatResult {
    int p1 = 0, p2 = 0, p3 = 0, p4 = 0;
    double est = 0.0;      // Genome-wide estimate (f2, f3, f4, or D)
    double se = 0.0;       // Weighted block jackknife SE
    double z = 0.0;        // est / se
    double num = 0.0;      // For D-stat: sum(ABBA-BABA); for f4: sum f4
    double den = 0.0;      // For D-stat: sum(ABBA+BABA)
    long long n_snps = 0;  // Total overlapping SNPs used
    int n_blocks = 0;      // Number of non-empty jackknife blocks used
};

// Exact per-block f4 tensor for qpWave / qpAdm / rotating sweeps:
// For left indices L[0..nL-1] (paired against anchor T) and right indices R[0..nR-1] (paired against anchor O):
//   entry (a, b, blk) stores exact sum_{s in blk: valid} (p_T - p_{L[a]}) * (p_O - p_{R[b]})
//   and exact count of valid SNPs in block `blk`.
// Layout: [a * nR * n_blk + b * n_blk + blk] (or block-outer [blk * nL * nR + a * nR + b])
struct F4BlockTensor {
    int nL = 0;
    int nR = 0;
    int n_blocks = 0;
    std::vector<double> sum;   // [n_blocks * nL * nR], layout blk*(nL*nR) + a*nR + b
    std::vector<int32_t> cnt;  // [n_blocks * nL * nR]
};

// GPU-resident decoded population allele frequencies (compact FP32 Q + uint16 N + 1-bit valid mask)
class GpuCohort {
public:
    GpuCohort() = default;
    ~GpuCohort();

    GpuCohort(const GpuCohort&) = delete;
    GpuCohort& operator=(const GpuCohort&) = delete;

    // Upload 2-bit packed cohort and decode directly on GPU into compact pop-major arrays
    void upload_and_decode(const PackedCohort& cohort);
    void release();

    int n_pop() const { return n_pop_; }
    int n_snp() const { return n_snp_; }
    int n_blocks() const { return n_blocks_; }
    const std::vector<int>& block_begin() const { return h_block_begin_; }
    const std::vector<int>& block_size() const { return h_block_size_; }

    // Direct-from-genotypes exact f2(p1, p2) (Patterson 2012 unbiased)
    std::vector<FStatResult> compute_f2(const std::vector<std::pair<int, int>>& pairs,
                                        bool inbreed_ok = true) const;

    // Direct-from-genotypes exact f3(C; A, B) (Patterson 2012 unbiased)
    // Tuple: {C, A, B}
    std::vector<FStatResult> compute_f3(const std::vector<std::array<int, 3>>& triples,
                                        bool inbreed_ok = true) const;

    // Direct-from-genotypes exact f4(A, B; C, D) and normalized D(A, B; C, D)
    // Tuple: {A, B, C, D}
    void compute_f4_dstat(const std::vector<std::array<int, 4>>& quads,
                          std::vector<FStatResult>& out_f4,
                          std::vector<FStatResult>& out_d) const;

    // Direct-from-genotypes exact f4 block tensor for qpWave / qpAdm / rotating sweeps:
    //   allsnps = true  -> exact 4-pop overlap per (T, L[a], O, R[b]) (ADMIXTOOLS 1 allsnps: YES)
    //   allsnps = false -> exact joint overlap across all pops in `joint_mask_pops` (allsnps: NO)
    F4BlockTensor compute_f4_tensor(int anchor_T,
                                    const std::vector<int>& L_pops,
                                    int anchor_O,
                                    const std::vector<int>& R_pops,
                                    bool allsnps,
                                    const std::vector<int>& joint_mask_pops = {}) const;

    // Device-resident tensor version (keeps sum/cnt on GPU for zero-copy GPU batched qpAdm!)
    void compute_f4_tensor_device(int anchor_T,
                                  const std::vector<int>& L_pops,
                                  int anchor_O,
                                  const std::vector<int>& R_pops,
                                  bool allsnps,
                                  const std::vector<int>& joint_mask_pops,
                                  double** d_out_sum,
                                  int32_t** d_out_cnt) const;

private:
    int n_pop_ = 0;
    int n_snp_ = 0;
    int n_blocks_ = 0;

    float* d_Q_ = nullptr;         // [n_pop * n_snp] allele freq in [0,1] (0 if missing)
    uint16_t* d_N_ = nullptr;      // [n_pop * n_snp] allele count (0 if missing or non-autosome)
    int* d_block_begin_ = nullptr; // [n_blocks]
    int* d_block_size_ = nullptr;  // [n_blocks]

    std::vector<int> h_block_begin_;
    std::vector<int> h_block_size_;
};

// Exact Busing et al. (1999) / ADMIXTOOLS weighted block jackknife for scalar linear or ratio stats
FStatResult weighted_jackknife_ratio(const double* blk_num,
                                     const double* blk_den,
                                     const int32_t* blk_cnt,
                                     int n_blocks,
                                     bool is_ratio);

} // namespace steppe
