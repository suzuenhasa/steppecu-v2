#pragma once

#include "geno_io.hpp"

#include <vector>

namespace steppe {

struct AdmixtureResult {
    int N = 0;
    int M = 0;
    int K = 0;
    int iters = 0;
    bool converged = false;
    double loglik = 0.0;

    std::vector<float> Q; // [N * K] row-major ancestry proportions (each row sums to 1)
    std::vector<float> F; // [M * K] row-major ancestral allele frequencies in [eps, 1-eps]
};

// Turbo Fused-2bit FP32 SQUAREM ADMIXTURE (Alexander et al. 2009 + Varadhan & Roland 2008 SqS3)
// Eliminates v1's separate FP64 dG/dV decode buffers by reading 2-bit genotypes directly in the
// responsibility & log-likelihood kernels and using FP32 cuBLAS SGEMM!
AdmixtureResult run_admixture_gpu(const PackedCohort& cohort,
                                  int K,
                                  int max_iter = 200,
                                  double tol = 1e-4,
                                  uint64_t seed = 42,
                                  bool use_squarem = true);

} // namespace steppe
