#pragma once

#include "geno_io.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace steppe {

struct RelativeHit {
    int idx_a = 0;         // query individual index (in dataset or 0 for merged WGS)
    int idx_b = 0;         // target individual index in dataset
    std::string id_a, pop_a;
    std::string id_b, pop_b;

    int32_t n_snps = 0;
    int32_t n_ibs0 = 0;
    int32_t n_hethet = 0;
    int32_t n_het_a = 0;
    int32_t n_het_b = 0;
    int32_t n_any_het = 0;

    double p0 = 0.0;       // READv2 exact expected pseudo-haploid mismatch rate
    double p0_norm = 1.0;  // P0 / median(P0)
    double ibs = 0.0;      // 1 - P0 (allele sharing)
    double king = 0.0;     // KING-robust kinship coefficient phi
    double out_f3 = 0.0;   // Optional outgroup-f3(Outgroup; A, B)
    bool has_f3 = false;
    std::string degree;    // "Identical/Twin", "1st-degree (PO)", "1st-degree (FS)", "2nd-degree", "3rd-degree", "Unrelated"
};

// Mode A: Scan 1 query individual (either existing dataset index `query_ind_idx >= 0` OR raw packed
// 2-bit query genotype row `custom_query_packed` from --merge-vcf!) against ALL N individuals in `ds`
// (e.g., all 27,594 AADR individuals!) using streamed bitplane __popc on GPU.
// Optionally computes individual-level outgroup-f3(outgroup_pop; query, j) for every individual j!
std::vector<RelativeHit> scan_relatives_1_vs_all_gpu(const DatasetIndex& ds,
                                                     int query_ind_idx,
                                                     const uint8_t* custom_query_packed,
                                                     const std::string& query_id,
                                                     const std::string& query_pop,
                                                     const std::string& outgroup_pop = "",
                                                     int min_snps = 5000,
                                                     double* out_median_p0 = nullptr);

// Mode B: All-pairs KING-robust + READv2 relatedness across all individuals in a PackedCohort
// using tiled 32x32 shared-memory bitplane __popc on GPU!
std::vector<RelativeHit> scan_relatives_allpairs_gpu(const PackedCohort& cohort,
                                                     const std::vector<std::string>& ind_ids,
                                                     const std::vector<std::string>& ind_pops,
                                                     int min_snps = 5000,
                                                     double max_p0_norm = 0.96,
                                                     double min_king = 0.0442,
                                                     double* out_median_p0 = nullptr);

} // namespace steppe
