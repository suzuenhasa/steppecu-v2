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

// Exhaustive Pairwise SNP x SNP Epistasis GWAS on GPU!
// Computes exact 3-predictor OLS interaction (y ~ covs + G_i + G_j + G_i*G_j) via 2x2 Schur complement
// inside a 32x32 shared-memory tiled FP32 kernel -> hundreds of millions of SNP pairs/sec!
struct EpistasisHit {
    int snp_i = 0, snp_j = 0;
    int chrom_i = 0, chrom_j = 0;
    int64_t pos_i = 0, pos_j = 0;
    double beta_int = 0.0;
    double se_int = 0.0;
    double t_stat = 0.0;
    double p = 1.0;
};

struct EpistasisResult {
    int n_samples = 0;
    int n_snps_tested = 0;
    long long n_pairs_tested = 0;
    double ms_gpu = 0.0;
    std::vector<EpistasisHit> hits;
};

EpistasisResult run_epistasis_gpu(const DatasetIndex& ds,
                                  const PackedCohort& cohort,
                                  const std::vector<double>& pheno,
                                  const std::vector<double>& cov_matrix,
                                  int n_cov,
                                  int chrom_filter = 0,      // 0 = all autosomes
                                  int max_snps = 10000,      // cap SNPs (10K -> 50M pairs)
                                  double min_maf = 0.05,
                                  double max_miss = 0.05,
                                  double min_abs_t = 4.5);

} // namespace steppe
