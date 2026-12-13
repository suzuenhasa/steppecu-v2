#pragma once

#include "geno_io.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace steppe {

struct DatedSample {
    int ds_ind_idx = -1;
    std::string id;
    std::string pop;
    std::string country;
    double date_bp = 0.0; // 0 = modern
    double lat = 0.0;
    double lon = 0.0;
    bool has_coords = false;
};

struct PrsWeightEntry {
    std::string trait;
    int chrom = 0;
    int64_t pos = 0;
    char eff_allele = 'N';
    double weight = 1.0;
    int snp_idx = -1;      // resolved against DatasetIndex
    bool flip_sign = false; // true if eff_allele == a2 (so dosage = 2 - code)
};

// Genome-wide 10,000-year selection sweep hit (from --scan-all 1)
struct TimeSelectionHit {
    int snp_idx = 0;
    int chrom = 0;
    int64_t pos = 0;
    char a1 = 'N';
    char a2 = 'N';
    int n_obs = 0;
    double af_early = 0.0;  // mean AF in oldest era
    double af_late = 0.0;   // mean AF in most recent era
    double delta_af = 0.0;  // af_late - af_early
    double slope_10k = 0.0; // linear AF change per 10,000 years (toward present)
    double z_sel = 0.0;     // Wald Z-score of time slope
    double p_sel = 1.0;
    std::vector<double> bin_af; // [n_bins] binned AF trajectory
    std::vector<int> bin_n;     // [n_bins] binned observation counts
};

struct PrsTimeResult {
    int n_samples = 0;
    int n_snps_tested = 0;
    int n_bins = 0;
    double bin_start_bp = 10000.0;
    double bin_width_yr = 1000.0;
    double ms_io = 0.0;
    double ms_gpu = 0.0;
    std::vector<TimeSelectionHit> sweep_hits;

    // Multi-SNP PRS trajectories (if weights supplied)
    std::vector<std::string> trait_names;
    std::vector<int> trait_n_snps;
    std::vector<double> trait_slope_10k;
    std::vector<double> trait_z_sel;
    std::vector<std::vector<double>> trait_bin_mean; // [n_traits][n_bins]
    std::vector<std::vector<double>> trait_bin_se;   // [n_traits][n_bins]
    std::vector<std::vector<int>> trait_bin_n;       // [n_traits][n_bins]
};

// Run 10,000-year genome-wide selection scan (--scan-all) AND/OR multi-SNP polygenic trajectory
// scoring (--weights) across ALL dated AADR skeletons on GPU!
PrsTimeResult run_prs_time_gpu(const DatasetIndex& ds,
                               const std::vector<DatedSample>& samples,
                               const std::vector<PrsWeightEntry>& weights,
                               bool scan_all_snps,
                               double max_bp = 10000.0,
                               double bin_width_yr = 1000.0,
                               int min_obs = 200,
                               double min_abs_z = 6.0);

} // namespace steppe
