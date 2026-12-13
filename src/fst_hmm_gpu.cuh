#pragma once

#include "geno_io.hpp"

#include <string>
#include <vector>

namespace steppe {

// 1) All-pairs Hudson + Weir-Cockerham FST matrix
struct FstPairResult {
    int p1 = 0, p2 = 0;
    double fst_hudson = 0.0;
    double fst_wc = 0.0;
    long long n_snps = 0;
};

// 2) Windowed PBS (Population Branch Statistic, Yi et al. 2010) selection scan
struct PbsWindow {
    int chrom = 0;
    int64_t pos_start = 0;
    int64_t pos_end = 0;
    int n_snps = 0;
    double fst_ab = 0.0; // Target vs Sister
    double fst_ac = 0.0; // Target vs Outgroup
    double fst_bc = 0.0; // Sister vs Outgroup
    double pbs = 0.0;    // (T_ab + T_ac - T_bc) / 2, where T = -log(1 - Fst)
};

// 3) Runs of Homozygosity (ROH) segment & individual summary (Register-packed FP32 HMM)
struct RohSegment {
    int ind_idx = 0;
    int chrom = 0;
    int64_t pos_start = 0;
    int64_t pos_end = 0;
    double len_cm = 0.0;
    int n_snps = 0;
};

struct RohIndSummary {
    int ind_idx = 0;
    std::string id, pop;
    int n_roh_4cm = 0;
    double sroh_4cm = 0.0;  // total cM in ROH >= 4 cM
    double sroh_8cm = 0.0;  // total cM in ROH >= 8 cM
    double sroh_12cm = 0.0; // total cM in ROH >= 12 cM
    double sroh_20cm = 0.0; // total cM in ROH >= 20 cM
    double max_roh_cm = 0.0;
};

// 4) Pairwise IBD segment detection (Register-packed 1-thread-per-pair FP32 3-state Cotterman HMM!)
struct IbdSegment {
    int ind_a = 0, ind_b = 0;
    int chrom = 0;
    int64_t pos_start = 0;
    int64_t pos_end = 0;
    double len_cm = 0.0;
    int n_snps = 0;
    bool is_ibd2 = false;
};

struct IbdPairSummary {
    int ind_a = 0, ind_b = 0;
    std::string id_a, pop_a, id_b, pop_b;
    int n_seg_8cm = 0;
    int n_seg_12cm = 0;
    double sum_ibd_8cm = 0.0;
    double sum_ibd_12cm = 0.0;
    double max_ibd_cm = 0.0;
};

// Compute all-pairs Hudson & Weir-Cockerham FST across all populations in `cohort`
std::vector<FstPairResult> run_fst_allpairs_gpu(const PackedCohort& cohort);

// Compute sliding-window PBS selection scan for (pop_target, pop_sister, pop_outgroup)
std::vector<PbsWindow> run_pbs_scan_gpu(const DatasetIndex& ds,
                                        const PackedCohort& cohort,
                                        int pop_target, int pop_sister, int pop_outgroup,
                                        int win_snps = 50, int step_snps = 25);

// Register-packed FP32 ROH HMM across all individuals in `cohort` (1 thread per ind x chrom!)
void run_roh_hmm_gpu(const DatasetIndex& ds,
                     const PackedCohort& cohort,
                     const std::vector<std::string>& ind_ids,
                     const std::vector<std::string>& ind_pops,
                     std::vector<RohIndSummary>& out_summary,
                     std::vector<RohSegment>& out_segments,
                     double min_cm = 4.0,
                     double err_rate = 0.005);

// Register-packed 1-thread-per-pair FP32 3-state IBD HMM across pairs in `cohort`!
// (100% warp occupancy — 32 pairs per warp vs 1 pair per warp in v1!)
void run_ibd_hmm_gpu(const DatasetIndex& ds,
                     const PackedCohort& cohort,
                     const std::vector<std::string>& ind_ids,
                     const std::vector<std::string>& ind_pops,
                     const std::vector<std::pair<int, int>>& pairs,
                     std::vector<IbdPairSummary>& out_summary,
                     std::vector<IbdSegment>& out_segments,
                     double min_cm = 8.0,
                     double err_rate = 0.005);

// 5) Chromosome-by-Chromosome Local Ancestry Painting (GPU FP32 Exact Diploid/Haploid HMM!)
// Paints every autosome (chr1..chr22) against K reference populations (2 <= K <= 6) using exact
// O(K^2) symmetric Forward-Backward in FP32 with continuous-time recombination transitions!
inline constexpr int kMaxPaintK = 6;

struct PaintTract {
    int ind_idx = 0;
    int chrom = 0;
    int64_t pos_start = 0;
    int64_t pos_end = 0;
    double cm_start = 0.0;
    double cm_end = 0.0;
    double len_cm = 0.0;
    int n_snps = 0;
    int anc1 = 0;         // dominant haplotype 1 ancestry (0..K-1)
    int anc2 = 0;         // dominant haplotype 2 ancestry (0..K-1; == anc1 for hom/haploid)
    double mean_post = 0.0;
};

struct PaintIndSummary {
    int ind_idx = 0;
    std::string id, pop;
    int ploidy = 2;
    std::vector<double> global_prop;       // [K] genome-wide painted ancestry fraction
    std::vector<double> mean_tract_cm;     // [K] mean homozygous/dominant tract length (cM)
    std::vector<double> est_age_gen;       // [K] ~100 / mean_tract_cm (rough tract-age estimate)
    std::vector<int> n_tracts;             // [K]
};

void run_paint_hmm_gpu(const DatasetIndex& ds,
                       const PackedCohort& cohort,
                       int target_pop_idx,
                       const std::vector<int>& source_pop_indices, // K populations (2..6)
                       const std::vector<std::string>& ind_ids,
                       std::vector<PaintIndSummary>& out_summary,
                       std::vector<PaintTract>& out_tracts,
                       double gens = 40.0,
                       int em_iters = 2,
                       double min_tract_cm = 0.5);

} // namespace steppe
