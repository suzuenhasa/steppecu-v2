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

// Mode C: Database-wide date-windowed ancient kinship & cross-site migrant hunter!
// 1. Pass 1 (strided GPU): computes per-individual regional background P0_bg[i] within bg_radius_km
//    (eliminating low-diversity population false positives like WHG, Native Americans, Papuans).
// 2. Pass 2 (full 584K-SNP tiled 32x32 bitplane __popc GPU): evaluates all pairs within +/-date_window.
// 3. Pass 3 (GPU 5-cM block-jackknife): computes exact weighted jackknife SE_P0 & Z-score for every hit!
struct AncientSampleMeta {
    int ds_ind_idx = -1;       // index into DatasetIndex::inds
    std::string genetic_id;
    std::string ind_id;        // Master / Individual ID (for deduplication)
    std::string skel_code;
    std::string pub;
    std::string pop;
    std::string locality;
    std::string country;
    std::string family_note;
    double date_bp = 0.0;
    double lat = 0.0;
    double lon = 0.0;
    bool has_coords = false;
    int ho_snps = 0;
};

struct AncientKinConfig {
    double date_window_yr = 500.0;   // <= 0 disables date filter (all pairs)
    double bg_radius_km = 2500.0;    // regional radius for per-individual P0_bg calibration
    int min_snps = 30000;            // minimum overlapping autosomal SNPs per pair
    double max_p0_norm = 0.945;      // P0 / min(P0_bg_a, P0_bg_b) threshold (<= 3rd degree)
    double min_z_jack = 4.0;         // minimum 5-cM block-jackknife Z-score
    int max_cands = 2000000;         // GPU candidate buffer capacity
};

struct AncientKinHit {
    int idx_a = 0;             // index into the sorted samples vector
    int idx_b = 0;
    int32_t n_snps = 0;
    int32_t n_ibs0 = 0;
    int32_t n_hethet = 0;
    int32_t n_het_a = 0;
    int32_t n_het_b = 0;
    int32_t n_any_het = 0;
    double p0 = 0.0;
    double p0_bg_a = 0.0;
    double p0_bg_b = 0.0;
    double p0_exp = 0.0;       // min(p0_bg_a, p0_bg_b)
    double p0_norm = 1.0;      // p0 / p0_exp
    double p0_norm_mean = 1.0; // p0 / (0.5 * (p0_bg_a + p0_bg_b))
    double se_jack = 0.0;
    double z_jack = 0.0;
    double king = 0.0;
    double dist_km = -1.0;     // -1 if either sample lacks coordinates
    double date_diff_yr = 0.0;
    std::string degree;
};

struct AncientKinStats {
    long long pairs_evaluated = 0;
    long long active_tiles = 0;
    long long total_tiles = 0;
    int raw_candidates = 0;
    bool overflowed = false;
    double ms_io = 0.0;
    double ms_pass1_bg = 0.0;
    double ms_pass2_scan = 0.0;
    double ms_pass3_jack = 0.0;
    std::vector<double> p0_bg; // [samples.size()]
};

std::vector<AncientKinHit> scan_ancient_kin_gpu(const DatasetIndex& ds,
                                                const std::vector<AncientSampleMeta>& samples,
                                                const AncientKinConfig& cfg,
                                                AncientKinStats* out_stats = nullptr);

} // namespace steppe
