#pragma once

#include "geno_io.hpp"

#include <string>
#include <vector>

namespace steppe {

struct GwasHit {
    int snp_idx = 0;
    int chrom = 0;
    int64_t pos = 0;
    char a1 = 'N';
    char a2 = 'N';
    int n_obs = 0;
    double maf = 0.0;
    double beta = 0.0;
    double se = 0.0;
    double stat = 0.0; // t-stat (linear) or Wald Z (logistic)
    double p = 1.0;
};

struct GwasResult {
    int n_samples = 0;
    int n_snps_tested = 0;
    int n_covs = 0;
    bool is_logistic = false;
    double lambda_gc = 1.0; // Genomic inflation factor (median chi2 / 0.454936)
    std::vector<GwasHit> hits;
};

// Fast GPU Genome-Wide Association Scan directly on 2-bit packed genotypes!
//   - Quantitative trait (is_logistic=false): Exact FWL-residualized OLS linear regression
//     with arbitrary covariates [1, PCA_1..C, user_covs] across all M SNPs in 1 GPU kernel!
//   - Binary 0/1 trait (is_logistic=true): Exact GPU Newton-Raphson IRLS logistic regression
//     with covariates (exact Wald beta, SE, OR, Z, p-value)!
GwasResult run_gwas_gpu(const DatasetIndex& ds,
                        const PackedCohort& cohort,
                        const std::vector<double>& pheno,      // [N]
                        const std::vector<double>& cov_matrix, // [N * n_cov] row-major (optional)
                        int n_cov,
                        bool is_logistic,
                        double min_maf = 0.01,
                        double max_miss = 0.10,
                        double p_report = 1e-3);

} // namespace steppe
