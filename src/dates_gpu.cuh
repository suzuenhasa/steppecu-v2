#pragma once

#include "geno_io.hpp"

#include <vector>

namespace steppe {

struct DatesResult {
    double date_gen = 0.0;      // Estimated admixture time in generations
    double jack_mean = 0.0;     // Leave-one-chromosome-out jackknife mean
    double se_gen = 0.0;        // Jackknife SE in generations
    double z_score = 0.0;       // date_gen / se_gen
    double amp = 0.0;           // Fitted amplitude c1
    double offset = 0.0;        // Fitted baseline c0
    double nrmsd = 0.0;         // Normalized RMSD goodness-of-fit
    int n_target = 0;
    int n_snps_used = 0;
    bool ok = false;

    std::vector<double> bin_dist_cm; // [n_bin] distance in cM
    std::vector<double> curve;       // [n_bin] genome-wide ancestry covariance A(d)
    std::vector<double> chr_dates;   // [22] leave-one-chrom-out dates
};

// Turbo FP32 cuFFT DATES (Narasimhan et al. 2019; Chintalapati et al. 2022)
// Accumulates power/cross spectra in frequency domain across all target individuals ->
// ONLY 3 inverse FP32 cuFFTs total instead of 4 * n_target FP64 cuFFTs!
DatesResult run_dates_gpu(const DatasetIndex& ds,
                          const PackedCohort& cohort,
                          int pop_target,
                          int pop_src1,
                          int pop_src2,
                          double binsize_m = 0.001,   // 0.1 cM bin width
                          double maxdis_m = 1.0,      // 100 cM max lag
                          double lovalfit_m = 0.0045, // 0.45 cM start of exponential fit
                          int qbin = 10,              // 10 fine sub-bins per output bin (0.01 cM resolution)
                          bool affine = true);

} // namespace steppe
