#pragma once

#include "fstats_gpu.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace steppe {

inline constexpr int kMaxQpAdmK = 12;   // Supports up to 12-way admixture models!
inline constexpr int kMaxQpAdmR = 32;   // Supports up to 33 right outgroups (R = nR - 1 <= 32)

struct RankTestRow {
    int f4rank = 0;
    int dof = 0;
    double chisq = 0.0;
    double p = 1.0;
    int dof_diff = 0;
    double chisq_diff = 0.0;
    double p_nested = 1.0;
};

struct PopDropRow {
    std::string pattern;          // e.g. "000", "001", ... ('0' = included, '1' = dropped, ADMIXTOOLS convention)
    int n_sources = 0;
    int dof = 0;
    double chisq = 0.0;
    double p = 1.0;
    double p_nested = 1.0;        // nested chi-sq diff vs full model
    std::vector<double> weights;  // length K (0.0 for dropped sources)
    bool feasible = false;
};

struct QpAdmFitResult {
    int K = 0;                    // number of sources
    int nR = 0;                   // number of right differences (n_right_pops - 1)
    int dof = 0;                  // nR - K + 1
    double chisq = 0.0;
    double p = 0.0;
    bool feasible = false;        // all weights in [0, 1]
    bool ok = false;

    std::vector<double> weights;  // [K], sum = 1
    std::vector<double> se;       // [K], exact leave-one-block-out jackknife SE
    std::vector<double> z;        // [K], weights / se
    std::vector<double> f4_mat;   // [K * nR] observed f4 matrix
    std::vector<double> resid;    // [nR] weighted f4 residual r = X^T w
    long long min_snps = 0;
    long long max_snps = 0;
    int n_blocks_used = 0;

    std::vector<RankTestRow> rank_tests; // qpWave rank sweep (f4rank = 0 .. min(K, nR))
    std::vector<PopDropRow> popdrop;     // nested subset models (if requested)
};

// Lightweight result for high-throughput GPU rotating sweeps (10,000+ 5-way/6-way models)
struct RotateModelSpec {
    int nL = 0;
    int nR = 0;
    int L_idx[kMaxQpAdmK]; // indices into F4BlockTensor L-axis
    int R_idx[kMaxQpAdmR]; // indices into F4BlockTensor R-axis
};

struct RotateModelResult {
    int model_id = 0;
    int K = 0;
    int dof = 0;
    double chisq = 0.0;
    double p = 0.0;
    double weights[kMaxQpAdmK];
    double se[kMaxQpAdmK];
    double min_weight = 0.0;
    bool feasible = false;
    bool has_se = false;
    bool ok = false;
};

// Full single-model qpAdm + qpWave rank sweep + exact LOO jackknife SE + optional popdrop
QpAdmFitResult fit_qpadm_full(const F4BlockTensor& tensor,
                              const std::vector<int>& src_idx,
                              const std::vector<int>& rgt_idx,
                              double fudge = 1e-4,
                              bool run_rank_sweep = true,
                              bool run_popdrop = true,
                              bool compute_se = true);

// Standalone qpWave rank sweep (r = 0 .. min(nL, nR))
std::vector<RankTestRow> fit_qpwave_ranks(const F4BlockTensor& tensor,
                                          const std::vector<int>& left_idx,
                                          const std::vector<int>& right_idx,
                                          double fudge = 1e-4);

// High-throughput GPU batched qpAdm solver for rotating / combinatorial sweeps (2-way..12-way!)
// Takes device-resident exact F4BlockTensor [n_blocks * poolL * poolR] (ZERO f2 split!)
// Optionally computes exact LOO jackknife SE on GPU for all models passing (feasible && p >= p_se_min).
std::vector<RotateModelResult> fit_qpadm_batch_gpu(const double* d_tensor_sum,
                                                   const int32_t* d_tensor_cnt,
                                                   int poolL, int poolR, int n_blocks,
                                                   const std::vector<RotateModelSpec>& models,
                                                   double fudge = 1e-4,
                                                   bool compute_se_feasible = true,
                                                   double p_se_min = 0.01);

} // namespace steppe
