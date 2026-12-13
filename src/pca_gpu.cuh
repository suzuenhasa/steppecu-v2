#pragma once

#include "geno_io.hpp"

#include <string>
#include <vector>

namespace steppe {

struct PcaResult {
    int n_ref = 0;
    int n_proj = 0;
    int K = 0;
    int n_snps_used = 0;
    double trace_cov = 0.0;

    std::vector<double> eigenvalues;   // [K] descending
    std::vector<double> var_explained; // [K] fraction of trace
    std::vector<double> ref_coords;    // [n_ref * K] row-major
    std::vector<double> proj_coords;   // [n_proj * K] row-major (exact SmartPCA lsqproject!)
    std::vector<int> proj_snps_used;   // [n_proj]
};

// Coalesced 2-bit -> FP32 Patterson (2006) SmartPCA on GPU + exact lsqproject for ancient/WGS samples!
//   ref_cohort:  reference panel individuals defining the PC axes (e.g. present-day West Eurasians)
//   proj_cohort: optional ancient / WGS individuals projected via exact SmartPCA lsqproject:YES
PcaResult run_smartpca_gpu(const PackedCohort& ref_cohort,
                           const PackedCohort* proj_cohort,
                           int K = 10,
                           bool lsqproject = true);

} // namespace steppe
