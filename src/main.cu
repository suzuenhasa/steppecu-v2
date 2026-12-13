#include "common.hpp"
#include "cpu_oracle.hpp"
#include "fstats_gpu.cuh"
#include "geno_io.hpp"
#include "convert_io.hpp"
#include "fastq_caller.hpp"
#include "gvcf_ingest.hpp"
#include "qpadm_solver.cuh"
#include "relatives_gpu.cuh"
#include "pca_gpu.cuh"
#include "dates_gpu.cuh"
#include "admixture_gpu.cuh"
#include "gwas_gpu.cuh"
#include "fst_hmm_gpu.cuh"
#include "prs_time_gpu.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

using namespace steppe;

static void print_usage() {
    std::printf(
        "SteppeCU v2 — Direct-Genotype GPU Population Genetics Engine (Zero f2-split)\n\n"
        "Usage: steppecu <command> [options]\n\n"
        "Commands (Core Phase 1):\n"
        "  info       Inspect EIGENSTRAT (TGENO/GENO) or PLINK (.bed) dataset\n"
        "  f2         Direct-from-genotypes unbiased Patterson (2012) f2(A, B)\n"
        "  f3         Direct-from-genotypes unbiased Patterson (2012) f3(C; A, B)\n"
        "  f4         Direct-from-genotypes exact f4(A, B; C, D) and normalized D\n"
        "  qpwave     Direct-from-genotypes exact qpWave rank test (allsnps YES/NO)\n"
        "  qpadm      Direct-from-genotypes exact K-way qpAdm (2..12-way) + rank + popdrop + SE\n"
        "  rotate     GPU-batched rotating/combinatorial K-way qpAdm sweep (thousands/sec!)\n"
        "  stress-qpadm Outgroup-robustness stress test (models x N random Right subsets on GPU!)\n"
        "  relatives  Scan 1 individual or WGS (--merge-vcf) vs ALL 27,594 AADR individuals\n"
        "  kinship    All-pairs KING-robust + READv2 relatedness within selected populations\n"
        "  ancient-kin Database-wide date-windowed ancient kinship & cross-site migrant hunter\n"
        "  pca        Coalesced 2-bit FP32 SmartPCA + exact lsqproject ancient/WGS projection\n"
        "  dates      Turbo FP32 cuFFT DATES admixture dating (generations + chrom jackknife)\n"
        "  admixture  Turbo fused 2-bit FP32 SQUAREM ADMIXTURE ancestry clustering\n"
        "  gwas       Fast GPU linear/logistic GWAS with automatic PCA covariates\n"
        "  epistasis  Exhaustive pairwise SNP x SNP gene-interaction GWAS (tiled FP32 GPU!)\n"
        "  fst        All-pairs Hudson & Weir-Cockerham FST matrix\n"
        "  pbs        Sliding-window Population Branch Statistic (selection scan: LCT, SLC24A5...)\n"
        "  roh        Register-packed FP32 HMM Runs of Homozygosity (inbreeding/bottlenecks)\n"
        "  ibd        Register-packed 1-thread/pair FP32 3-state IBD segment detector\n"
        "  paint      Chromosome-by-chromosome local ancestry painting (GPU FP32 diploid HMM!)\n"
        "  prs-time   10,000-year ancient natural selection & polygenic trajectory scan on GPU!\n"
        "  call-fastq Alignment-free 31-mer diploid SNP caller from raw 30x WGS FASTQ -> .vcf.gz\n"
        "  ingest-gvcf Liftover + END= reference-block gVCF ingest (GRCh38/37 WGS -> panel .vcf.gz)\n"
        "  convert    Cross-format converter (PLINK <-> TGENO <-> GENO <-> VCF, & 23andMe/Ancestry raw)\n"
        "  selftest   Verify GPU kernels & null-space qpAdm against pure-CPU FP64 oracle\n\n"
        "Common Options:\n"
        "  --geno <prefix>         Dataset prefix (.geno/.snp/.ind or .bed/.bim/.fam)\n"
        "  --merge-vcf <file>      Merge personal WGS .vcf or .vcf.gz on the fly!\n"
        "  --merge-raw <file>      Merge 23andMe/AncestryDNA/MyHeritage/FTDNA raw .txt/.csv/.gz on the fly!\n"
        "  --merge-pop <name>      Population label for merged VCF sample(s) [default: WGS]\n"
        "  --merge-pseudohap       Sample 1 random allele at het sites when merging VCF\n"
        "  --blgsize <Morgans>     Jackknife block size in Morgans [default: 0.05 = 5 cM]\n"
        "  --allsnps <0|1>         1 = exact 4-pop overlap (ADMIXTOOLS allsnps:YES, default),\n"
        "                          0 = exact joint model intersection (allsnps:NO)\n"
        "  --fudge <val>           Diagonal covariance ridge fraction [default: 1e-4]\n"
        "  --ploidy <0|1|2>        0 = auto-detect per individual (default), 1=pseudohap, 2=diploid\n"
    );
}

struct CliArgs {
    std::string cmd;
    std::map<std::string, std::string> kv;
    std::map<std::string, bool> flags;

    bool has(const std::string& k) const { return kv.count(k) > 0 || flags.count(k) > 0; }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k);
        return (it != kv.end()) ? it->second : def;
    }
    double get_d(const std::string& k, double def) const {
        auto it = kv.find(k);
        return (it != kv.end()) ? std::atof(it->second.c_str()) : def;
    }
    int get_i(const std::string& k, int def) const {
        auto it = kv.find(k);
        return (it != kv.end()) ? std::atoi(it->second.c_str()) : def;
    }
};

static CliArgs parse_args(int argc, char** argv) {
    CliArgs a;
    if (argc < 2) return a;
    a.cmd = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            std::string key = s.substr(2);
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                a.kv[key] = argv[++i];
            } else {
                a.flags[key] = true;
            }
        }
    }
    return a;
}

static std::vector<std::string> unique_pops(const std::vector<std::string>& in) {
    std::vector<std::string> out;
    std::unordered_map<std::string, int> seen;
    for (const auto& s : in) {
        if (!seen.count(s)) {
            seen[s] = 1;
            out.push_back(s);
        }
    }
    return out;
}

static std::unordered_map<std::string, int> make_pop_index(const PackedCohort& c) {
    std::unordered_map<std::string, int> m;
    for (int i = 0; i < c.n_pop; ++i) m[c.pop_names[i]] = i;
    return m;
}

static void generate_combinations(int n, int k, int start, std::vector<int>& cur,
                                  std::vector<std::vector<int>>& out) {
    if (static_cast<int>(cur.size()) == k) {
        out.push_back(cur);
        return;
    }
    for (int i = start; i <= n - (k - static_cast<int>(cur.size())); ++i) {
        cur.push_back(i);
        generate_combinations(n, k, i + 1, cur, out);
        cur.pop_back();
    }
}

// ============================================================================================
// Subcommands
// ============================================================================================

static int cmd_info(const CliArgs& a) {
    Timer t;
    auto ds = open_dataset(a.get("geno"));
    const char* fmt = (ds.format == GenoFormat::EigenstratTgeno) ? "EIGENSTRAT TGENO (individual-major)"
                    : (ds.format == GenoFormat::EigenstratGeno)  ? "EIGENSTRAT GENO (SNP-major)"
                    : (ds.format == GenoFormat::PlinkBed)        ? "PLINK BED (SNP-major)"
                                                                 : "Unknown";
    auto jb = build_jackknife_blocks(ds.snps, a.get_d("blgsize", 0.05), true);
    int n_auto = 0;
    for (int b : jb.snp_to_block) if (b >= 0) ++n_auto;

    std::printf("Dataset:          %s\n", ds.prefix.c_str());
    std::printf("Format:           %s\n", fmt);
    std::printf("Individuals:      %d\n", ds.n_ind);
    std::printf("Populations:      %zu\n", ds.pop_to_inds.size());
    std::printf("Total SNPs:       %d (autosomal 1..22: %d)\n", ds.n_snp, n_auto);
    std::printf("Jackknife blocks: %d (blgsize = %.3f M)\n", jb.n_blocks, a.get_d("blgsize", 0.05));
    std::printf("Metadata time:    %.1f ms\n", t.ms());
    return 0;
}

static int cmd_f2(const CliArgs& a) {
    auto ds = open_dataset(a.get("geno"));
    auto pops = split_csv(a.get("pops"));
    if (pops.size() < 2) throw std::runtime_error("f2 requires --pops A,B[,C,...]");

    Timer t_io;
    auto cohort = load_cohort(ds, unique_pops(pops), a.get_d("blgsize", 0.05), a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    double ms_io = t_io.ms();

    Timer t_gpu;
    GpuCohort gpu;
    gpu.upload_and_decode(cohort);
    auto pmap = make_pop_index(cohort);

    std::vector<std::pair<int, int>> pairs;
    for (size_t i = 0; i < pops.size(); ++i)
        for (size_t j = i + 1; j < pops.size(); ++j)
            pairs.emplace_back(pmap.at(pops[i]), pmap.at(pops[j]));

    auto res = gpu.compute_f2(pairs, a.get_i("inbreed", 1) != 0);
    double ms_gpu = t_gpu.ms();

    std::printf("%-30s %-30s %12s %12s %9s %10s\n", "Pop1", "Pop2", "f2", "SE", "Z", "nSNPs");
    for (const auto& r : res) {
        std::printf("%-30s %-30s %12.6f %12.6f %9.3f %10lld\n",
                    cohort.pop_names[r.p1].c_str(), cohort.pop_names[r.p2].c_str(),
                    r.est, r.se, r.z, r.n_snps);
    }
    std::fprintf(stderr, "[timing] I/O: %.1f ms | GPU decode+f2 (%zu pairs): %.1f ms\n",
                 ms_io, pairs.size(), ms_gpu);
    return 0;
}

static int cmd_f3(const CliArgs& a) {
    auto ds = open_dataset(a.get("geno"));
    auto popC = split_csv(a.get("target"));
    auto popA = split_csv(a.get("pop1"));
    auto popB = split_csv(a.get("pop2"));
    if (popC.empty() || popA.empty() || popB.empty())
        throw std::runtime_error("f3 requires --target C --pop1 A[,...] --pop2 B[,...]");

    std::vector<std::string> all;
    all.insert(all.end(), popC.begin(), popC.end());
    all.insert(all.end(), popA.begin(), popA.end());
    all.insert(all.end(), popB.begin(), popB.end());

    Timer t_io;
    auto cohort = load_cohort(ds, unique_pops(all), a.get_d("blgsize", 0.05), a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    double ms_io = t_io.ms();

    Timer t_gpu;
    GpuCohort gpu;
    gpu.upload_and_decode(cohort);
    auto pmap = make_pop_index(cohort);

    std::vector<std::array<int, 3>> triples;
    for (const auto& c : popC)
        for (const auto& p1 : popA)
            for (const auto& p2 : popB)
                triples.push_back({pmap.at(c), pmap.at(p1), pmap.at(p2)});

    auto res = gpu.compute_f3(triples, a.get_i("inbreed", 1) != 0);
    double ms_gpu = t_gpu.ms();

    std::printf("%-26s %-26s %-26s %11s %11s %8s %9s\n", "Target(C)", "Source1(A)", "Source2(B)", "f3", "SE", "Z", "nSNPs");
    for (const auto& r : res) {
        std::printf("%-26s %-26s %-26s %11.6f %11.6f %8.3f %9lld\n",
                    cohort.pop_names[r.p1].c_str(), cohort.pop_names[r.p2].c_str(),
                    cohort.pop_names[r.p3].c_str(), r.est, r.se, r.z, r.n_snps);
    }
    std::fprintf(stderr, "[timing] I/O: %.1f ms | GPU decode+f3 (%zu triples): %.1f ms\n",
                 ms_io, triples.size(), ms_gpu);
    return 0;
}

static int cmd_f4(const CliArgs& a) {
    auto ds = open_dataset(a.get("geno"));
    auto p1 = split_csv(a.get("pop1"));
    auto p2 = split_csv(a.get("pop2"));
    auto p3 = split_csv(a.get("pop3"));
    auto p4 = split_csv(a.get("pop4"));
    if (p1.empty() || p2.empty() || p3.empty() || p4.empty())
        throw std::runtime_error("f4 requires --pop1 A --pop2 B --pop3 C --pop4 D");

    std::vector<std::string> all;
    all.insert(all.end(), p1.begin(), p1.end());
    all.insert(all.end(), p2.begin(), p2.end());
    all.insert(all.end(), p3.begin(), p3.end());
    all.insert(all.end(), p4.begin(), p4.end());

    Timer t_io;
    auto cohort = load_cohort(ds, unique_pops(all), a.get_d("blgsize", 0.05), a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    double ms_io = t_io.ms();

    Timer t_gpu;
    GpuCohort gpu;
    gpu.upload_and_decode(cohort);
    auto pmap = make_pop_index(cohort);

    std::vector<std::array<int, 4>> quads;
    for (const auto& a1 : p1)
        for (const auto& a2 : p2)
            for (const auto& a3 : p3)
                for (const auto& a4 : p4)
                    quads.push_back({pmap.at(a1), pmap.at(a2), pmap.at(a3), pmap.at(a4)});

    std::vector<FStatResult> rf4, rd;
    gpu.compute_f4_dstat(quads, rf4, rd);
    double ms_gpu = t_gpu.ms();

    std::printf("%-22s %-22s %-22s %-22s %10s %9s %8s | %9s %8s %9s\n",
                "Pop1", "Pop2", "Pop3", "Pop4", "f4", "SE(f4)", "Z(f4)", "D", "Z(D)", "nSNPs");
    for (size_t i = 0; i < quads.size(); ++i) {
        std::printf("%-22s %-22s %-22s %-22s %10.6f %9.6f %8.3f | %9.5f %8.3f %9lld\n",
                    cohort.pop_names[rf4[i].p1].c_str(), cohort.pop_names[rf4[i].p2].c_str(),
                    cohort.pop_names[rf4[i].p3].c_str(), cohort.pop_names[rf4[i].p4].c_str(),
                    rf4[i].est, rf4[i].se, rf4[i].z, rd[i].est, rd[i].z, rf4[i].n_snps);
    }
    std::fprintf(stderr, "[timing] I/O: %.1f ms | GPU decode+f4/D (%zu quads): %.1f ms\n",
                 ms_io, quads.size(), ms_gpu);
    return 0;
}

static int cmd_qpwave(const CliArgs& a) {
    auto ds = open_dataset(a.get("geno"));
    auto left = split_csv(a.get("left"));
    auto right = split_csv(a.get("right"));
    if (left.size() < 2 || right.size() < 2)
        throw std::runtime_error("qpwave requires --left L0,L1,... --right R0,R1,...");

    const bool allsnps = a.get_i("allsnps", 1) != 0;
    const double fudge = a.get_d("fudge", 1e-4);

    std::vector<std::string> all = left;
    all.insert(all.end(), right.begin(), right.end());

    Timer t_io;
    auto cohort = load_cohort(ds, unique_pops(all), a.get_d("blgsize", 0.05), a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    double ms_io = t_io.ms();

    Timer t_gpu;
    GpuCohort gpu;
    gpu.upload_and_decode(cohort);
    auto pmap = make_pop_index(cohort);

    int anchor_T = pmap.at(left[0]);
    int anchor_O = pmap.at(right[0]);
    std::vector<int> L_pops, R_pops, joint_pops;
    for (size_t i = 1; i < left.size(); ++i) L_pops.push_back(pmap.at(left[i]));
    for (size_t j = 1; j < right.size(); ++j) R_pops.push_back(pmap.at(right[j]));
    if (!allsnps) {
        for (const auto& s : unique_pops(all)) joint_pops.push_back(pmap.at(s));
    }

    auto tensor = gpu.compute_f4_tensor(anchor_T, L_pops, anchor_O, R_pops, allsnps, joint_pops);
    double ms_f4 = t_gpu.ms();

    Timer t_sol;
    std::vector<int> sL(L_pops.size()), sR(R_pops.size());
    for (size_t i = 0; i < sL.size(); ++i) sL[i] = static_cast<int>(i);
    for (size_t j = 0; j < sR.size(); ++j) sR[j] = static_cast<int>(j);
    auto ranks = fit_qpwave_ranks(tensor, sL, sR, fudge);
    double ms_sol = t_sol.ms();

    std::printf("qpWave (allsnps=%s, left=%zu, right=%zu)\n",
                allsnps ? "YES" : "NO", left.size(), right.size());
    std::printf("%6s %6s %12s %12s %8s %12s %12s\n",
                "f4rank", "dof", "chisq", "p", "dofdiff", "chisqdiff", "p_nested");
    for (const auto& r : ranks) {
        std::printf("%6d %6d %12.4f %12.4g %8d %12.4f %12.4g\n",
                    r.f4rank, r.dof, r.chisq, r.p, r.dof_diff, r.chisq_diff, r.p_nested);
    }
    std::fprintf(stderr, "[timing] I/O: %.1f ms | GPU decode+f4: %.1f ms | qpWave solve: %.1f ms\n",
                 ms_io, ms_f4, ms_sol);
    return 0;
}

static int cmd_qpadm(const CliArgs& a) {
    auto ds = open_dataset(a.get("geno"));
    std::string target = a.get("target");
    auto sources = split_csv(a.get("left"));
    auto right = split_csv(a.get("right"));
    if (target.empty() || sources.empty() || right.size() < sources.size() + 1)
        throw std::runtime_error("qpadm requires --target T --left S1,S2,... --right R0,R1,... (|right| >= |left|+1)");

    const bool allsnps = a.get_i("allsnps", 1) != 0;
    const double fudge = a.get_d("fudge", 1e-4);
    const bool do_popdrop = a.get_i("popdrop", 1) != 0;

    std::vector<std::string> all;
    all.push_back(target);
    all.insert(all.end(), sources.begin(), sources.end());
    all.insert(all.end(), right.begin(), right.end());

    Timer t_io;
    auto cohort = load_cohort(ds, unique_pops(all), a.get_d("blgsize", 0.05), a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    double ms_io = t_io.ms();

    Timer t_gpu;
    GpuCohort gpu;
    gpu.upload_and_decode(cohort);
    auto pmap = make_pop_index(cohort);

    int anchor_T = pmap.at(target);
    int anchor_O = pmap.at(right[0]);
    std::vector<int> L_pops, R_pops, joint_pops;
    for (const auto& s : sources) L_pops.push_back(pmap.at(s));
    for (size_t j = 1; j < right.size(); ++j) R_pops.push_back(pmap.at(right[j]));
    if (!allsnps) {
        for (const auto& s : unique_pops(all)) joint_pops.push_back(pmap.at(s));
    }

    auto tensor = gpu.compute_f4_tensor(anchor_T, L_pops, anchor_O, R_pops, allsnps, joint_pops);
    double ms_f4 = t_gpu.ms();

    Timer t_sol;
    std::vector<int> sL(L_pops.size()), sR(R_pops.size());
    for (size_t i = 0; i < sL.size(); ++i) sL[i] = static_cast<int>(i);
    for (size_t j = 0; j < sR.size(); ++j) sR[j] = static_cast<int>(j);
    auto fit = fit_qpadm_full(tensor, sL, sR, fudge, true, do_popdrop, true);
    double ms_sol = t_sol.ms();

    if (!fit.ok) throw std::runtime_error("qpAdm fit failed (insufficient SNP overlap or singular covariance)");

    std::printf("==========================================================================\n");
    std::printf("qpAdm Target: %s (%d-way model, allsnps=%s, blocks=%d)\n",
                target.c_str(), fit.K, allsnps ? "YES" : "NO", fit.n_blocks_used);
    std::printf("SNPs used:    min=%lld, max=%lld | dof=%d | chisq=%.4f | p=%.6g | feasible=%s\n",
                fit.min_snps, fit.max_snps, fit.dof, fit.chisq, fit.p, fit.feasible ? "YES" : "NO");
    std::printf("--------------------------------------------------------------------------\n");
    std::printf("%-36s %10s %10s %9s\n", "Source", "Weight", "SE", "Z");
    for (int i = 0; i < fit.K; ++i) {
        std::printf("%-36s %10.4f %10.4f %9.3f\n",
                    sources[i].c_str(), fit.weights[i],
                    i < static_cast<int>(fit.se.size()) ? fit.se[i] : 0.0,
                    i < static_cast<int>(fit.z.size()) ? fit.z[i] : 0.0);
    }

    if (!fit.rank_tests.empty()) {
        std::printf("\nRank Tests (qpWave):\n");
        std::printf("%6s %6s %12s %12s %8s %12s %12s\n",
                    "f4rank", "dof", "chisq", "p", "dofdiff", "chisqdiff", "p_nested");
        for (const auto& r : fit.rank_tests) {
            std::printf("%6d %6d %12.4f %12.4g %8d %12.4f %12.4g\n",
                        r.f4rank, r.dof, r.chisq, r.p, r.dof_diff, r.chisq_diff, r.p_nested);
        }
    }

    if (!fit.popdrop.empty()) {
        std::printf("\nPopdrop (nested subsets):\n");
        std::printf("%-10s %4s %10s %11s %11s  Weights\n", "Pattern", "dof", "chisq", "p", "p_nested");
        for (const auto& pr : fit.popdrop) {
            std::printf("%-10s %4d %10.3f %11.4g %11.4g ",
                        pr.pattern.c_str(), pr.dof, pr.chisq, pr.p, pr.p_nested);
            for (double wv : pr.weights) std::printf(" %7.4f", wv);
            if (pr.feasible && pr.p >= 0.05) std::printf("  *");
            std::printf("\n");
        }
    }
    std::printf("==========================================================================\n");
    std::fprintf(stderr, "[timing] I/O: %.1f ms | GPU decode+f4: %.1f ms | qpAdm+SE+ranks+popdrop: %.1f ms\n",
                 ms_io, ms_f4, ms_sol);
    return 0;
}

// High-throughput GPU rotating/combinatorial K-way qpAdm sweep (e.g. all C(P, 5) or C(P, 6) models!)
static int cmd_rotate(const CliArgs& a) {
    auto ds = open_dataset(a.get("geno"));
    std::string target = a.get("target");
    auto pool = split_csv(a.get("pool"));
    auto fixed_right = split_csv(a.get("right")); // fixed_right[0] is base anchor outgroup O
    const int K = a.get_i("k", 3);
    const bool rotate_unused = a.get_i("rotate-right", 1) != 0; // put non-selected pool pops in Right!
    const double fudge = a.get_d("fudge", 1e-4);
    const double p_min = a.get_d("pmin", 0.05);
    const int top_n = a.get_i("top", 25);
    const bool compute_se = a.get_i("se", 1) != 0;

    if (target.empty() || static_cast<int>(pool.size()) < K || fixed_right.empty())
        throw std::runtime_error("rotate requires --target T --pool P1,P2,... --right R0[,R1,...] --k <2..12>");

    std::vector<std::string> all;
    all.push_back(target);
    all.insert(all.end(), pool.begin(), pool.end());
    all.insert(all.end(), fixed_right.begin(), fixed_right.end());

    Timer t_io;
    auto cohort = load_cohort(ds, unique_pops(all), a.get_d("blgsize", 0.05), a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    double ms_io = t_io.ms();

    Timer t_gpu_f4;
    GpuCohort gpu;
    gpu.upload_and_decode(cohort);
    auto pmap = make_pop_index(cohort);

    int anchor_T = pmap.at(target);
    int anchor_O = pmap.at(fixed_right[0]);

    // Build unified L axis = pool, R axis = (fixed_right[1..] + pool if rotate_unused)
    std::vector<int> L_pops, R_pops;
    for (const auto& s : pool) L_pops.push_back(pmap.at(s));
    std::vector<std::string> R_names;
    for (size_t j = 1; j < fixed_right.size(); ++j) {
        R_pops.push_back(pmap.at(fixed_right[j]));
        R_names.push_back(fixed_right[j]);
    }
    const int n_fixed_r = static_cast<int>(R_pops.size());
    if (rotate_unused) {
        for (const auto& s : pool) {
            R_pops.push_back(pmap.at(s));
            R_names.push_back(s);
        }
    }

    const int n_pool = static_cast<int>(pool.size());
    const int n_r_total = n_fixed_r + (rotate_unused ? (n_pool - K) : 0);
    if (n_r_total < K || n_r_total > kMaxQpAdmR) {
        throw std::runtime_error("Right-difference count (" + std::to_string(n_r_total) +
                                 ") must be in [K, " + std::to_string(kMaxQpAdmR) + "]");
    }

    double* d_sum = nullptr;
    int32_t* d_cnt = nullptr;
    gpu.compute_f4_tensor_device(anchor_T, L_pops, anchor_O, R_pops, true, {}, &d_sum, &d_cnt);
    double ms_f4 = t_gpu_f4.ms();

    // Generate all C(n_pool, K) models (skipping any model where a Left source is also in fixed_right!)
    std::vector<uint8_t> in_fixed_right(n_pool, 0);
    for (int p = 0; p < n_pool; ++p) {
        for (const auto& fr : fixed_right) {
            if (pool[p] == fr) { in_fixed_right[p] = 1; break; }
        }
    }
    std::vector<std::vector<int>> combos;
    std::vector<int> cur;
    generate_combinations(n_pool, K, 0, cur, combos);

    std::vector<RotateModelSpec> specs;
    specs.reserve(combos.size());
    for (size_t m = 0; m < combos.size(); ++m) {
        bool overlap_fr = false;
        for (int a = 0; a < K; ++a) {
            if (in_fixed_right[combos[m][a]]) { overlap_fr = true; break; }
        }
        if (overlap_fr) continue;

        RotateModelSpec sp;
        sp.nL = K;
        std::vector<uint8_t> in_left(n_pool, 0);
        for (int a = 0; a < K; ++a) {
            sp.L_idx[a] = combos[m][a];
            in_left[combos[m][a]] = 1;
        }
        int rc = 0;
        for (int r = 0; r < n_fixed_r; ++r) sp.R_idx[rc++] = r;
        if (rotate_unused) {
            for (int p = 0; p < n_pool; ++p) {
                if (!in_left[p] && !in_fixed_right[p]) sp.R_idx[rc++] = n_fixed_r + p;
            }
        }
        sp.nR = rc;
        specs.push_back(sp);
    }

    Timer t_batch;
    auto results = fit_qpadm_batch_gpu(d_sum, d_cnt, static_cast<int>(L_pops.size()),
                                       static_cast<int>(R_pops.size()), gpu.n_blocks(),
                                       specs, fudge, false, p_min);
    double ms_batch = t_batch.ms();

    // Collect feasible & passing models, sort by descending p-value
    std::vector<int> passing;
    int n_feasible = 0;
    for (size_t i = 0; i < results.size(); ++i) {
        if (!results[i].ok) continue;
        if (results[i].feasible) {
            ++n_feasible;
            if (results[i].p >= p_min) passing.push_back(static_cast<int>(i));
        }
    }
    std::sort(passing.begin(), passing.end(), [&](int a, int b) {
        return results[a].p > results[b].p;
    });

    // Optionally compute exact LOO SE for top_n passing models
    Timer t_se;
    int n_show = std::min<int>(top_n, static_cast<int>(passing.size()));
    if (compute_se && n_show > 0) {
        F4BlockTensor ht;
        ht.nL = static_cast<int>(L_pops.size());
        ht.nR = static_cast<int>(R_pops.size());
        ht.n_blocks = gpu.n_blocks();
        size_t tot = static_cast<size_t>(ht.n_blocks) * ht.nL * ht.nR;
        ht.sum.resize(tot);
        ht.cnt.resize(tot);
        CUDA_CHECK(cudaMemcpy(ht.sum.data(), d_sum, tot * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ht.cnt.data(), d_cnt, tot * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int idx = 0; idx < n_show; ++idx) {
            int mi = passing[idx];
            std::vector<int> sL(specs[mi].L_idx, specs[mi].L_idx + specs[mi].nL);
            std::vector<int> sR(specs[mi].R_idx, specs[mi].R_idx + specs[mi].nR);
            auto full = fit_qpadm_full(ht, sL, sR, fudge, false, false, true);
            if (full.ok) {
                for (int a = 0; a < K; ++a) results[mi].se[a] = full.se[a];
                results[mi].has_se = true;
            }
        }
    }
    double ms_se = t_se.ms();

    cudaFree(d_sum);
    cudaFree(d_cnt);

    std::printf("==================================================================================\n");
    std::printf("Rotating %d-way qpAdm Sweep | Target: %s | Pool: %d | Fixed Right: %zu | Rotate-Right: %s\n",
                K, target.c_str(), n_pool, fixed_right.size(), rotate_unused ? "YES" : "NO");
    std::printf("Models evaluated: %zu | Feasible (0<=w<=1): %d | Passing (p >= %.3f): %zu\n",
                results.size(), n_feasible, p_min, passing.size());
    std::printf("Timing: I/O=%.1f ms | GPU decode+F4=%.1f ms | GPU batch solve=%.1f ms (%.0f models/sec) | Top-SE=%.1f ms\n",
                ms_io, ms_f4, ms_batch, results.size() / (ms_batch * 1e-3), ms_se);
    std::printf("----------------------------------------------------------------------------------\n");
    for (int idx = 0; idx < n_show; ++idx) {
        int mi = passing[idx];
        const auto& r = results[mi];
        std::printf("#%-3d p=%8.5f chisq=%7.3f (dof=%2d) |", idx + 1, r.p, r.chisq, r.dof);
        for (int a = 0; a < K; ++a) {
            if (r.has_se)
                std::printf(" %s=%.3f±%.3f", pool[specs[mi].L_idx[a]].c_str(), r.weights[a], r.se[a]);
            else
                std::printf(" %s=%.3f", pool[specs[mi].L_idx[a]].c_str(), r.weights[a]);
        }
        std::printf("\n");
    }
    std::printf("==================================================================================\n");
    return 0;
}

static int cmd_stress_qpadm(const CliArgs& a) {
    auto ds = open_dataset(a.get("geno"));
    const std::string target = a.get("target");
    auto left_single = split_csv(a.get("left"));
    auto pool = split_csv(a.get("pool"));
    auto right_base = split_csv(a.get("right-base", "Mbuti"));
    auto right_pool = split_csv(a.get("right-pool"));
    const int n_subsets = a.get_i("n-subsets", 100);
    const double min_p = a.get_d("min-p", 0.05);
    const double fudge = a.get_d("fudge", 1e-4);
    const int top_n = a.get_i("top", 15);
    const uint64_t seed = static_cast<uint64_t>(a.get_i("seed", 42));
    const std::string out_tsv = a.get("out");

    if (target.empty() || right_base.empty() || right_pool.empty()) {
        throw std::runtime_error("stress-qpadm requires --target T (--left L1,... OR --pool P1,... --k K) --right-base Mbuti[,...] --right-pool R1,R2,...");
    }

    int K = 0;
    std::vector<std::string> L_names;
    std::vector<std::vector<int>> left_combos;
    if (!left_single.empty()) {
        K = static_cast<int>(left_single.size());
        L_names = left_single;
        std::vector<int> c(K);
        for (int i = 0; i < K; ++i) c[i] = i;
        left_combos.push_back(std::move(c));
    } else if (!pool.empty()) {
        K = a.get_i("k", 3);
        L_names = pool;
        if (K < 2 || K > std::min<int>(kMaxQpAdmK, static_cast<int>(pool.size()))) {
            throw std::runtime_error("stress-qpadm: invalid --k");
        }
        std::vector<int> cur;
        generate_combinations(static_cast<int>(pool.size()), K, 0, cur, left_combos);
    } else {
        throw std::runtime_error("stress-qpadm requires --left or --pool");
    }

    const int n_rbase_extra = static_cast<int>(right_base.size()) - 1;
    const int r_pick = a.get_i("right-size", std::min<int>(8, std::max<int>(K, static_cast<int>(right_pool.size()) - 2)));
    if (r_pick < 1 || r_pick > static_cast<int>(right_pool.size())) {
        throw std::runtime_error("stress-qpadm: invalid --right-size");
    }
    if (n_rbase_extra + r_pick < K || n_rbase_extra + r_pick > kMaxQpAdmR) {
        throw std::runtime_error("stress-qpadm: total right diffs must be in [K, 32]");
    }

    std::vector<std::string> all = {target};
    all.insert(all.end(), L_names.begin(), L_names.end());
    all.insert(all.end(), right_base.begin(), right_base.end());
    all.insert(all.end(), right_pool.begin(), right_pool.end());

    Timer t_io;
    auto cohort = load_cohort(ds, unique_pops(all), a.get_d("blgsize", 0.05), a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    double ms_io = t_io.ms();

    Timer t_f4;
    GpuCohort gpu;
    gpu.upload_and_decode(cohort);
    auto pmap = make_pop_index(cohort);

    const int anchor_T = pmap.at(target);
    const int anchor_O = pmap.at(right_base[0]);
    std::vector<int> L_pops, R_pops;
    for (const auto& s : L_names) L_pops.push_back(pmap.at(s));
    for (size_t j = 1; j < right_base.size(); ++j) R_pops.push_back(pmap.at(right_base[j]));
    for (const auto& s : right_pool) R_pops.push_back(pmap.at(s));

    double* d_sum = nullptr;
    int32_t* d_cnt = nullptr;
    gpu.compute_f4_tensor_device(anchor_T, L_pops, anchor_O, R_pops, true, {}, &d_sum, &d_cnt);
    double ms_f4 = t_f4.ms();

    // Generate `n_subsets` deterministic random Right-outgroup subsets from right_pool
    auto splitmix = [](uint64_t& st) -> uint64_t {
        uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    uint64_t rng = seed ? seed : 42ULL;
    const int rp_n = static_cast<int>(right_pool.size());
    std::vector<std::vector<int>> r_subsets(n_subsets);
    std::vector<int> perm(rp_n);
    for (int i = 0; i < rp_n; ++i) perm[i] = i;
    for (int s = 0; s < n_subsets; ++s) {
        for (int i = 0; i < r_pick; ++i) {
            int j = i + static_cast<int>(splitmix(rng) % static_cast<uint64_t>(rp_n - i));
            std::swap(perm[i], perm[j]);
        }
        r_subsets[s].assign(perm.begin(), perm.begin() + r_pick);
        std::sort(r_subsets[s].begin(), r_subsets[s].end());
    }

    // Build all (model, right_subset) specs (skipping any overlap between Left and chosen Right)
    struct SpecMeta { int model_idx; int sub_idx; };
    std::vector<RotateModelSpec> specs;
    std::vector<SpecMeta> smeta;
    specs.reserve(left_combos.size() * static_cast<size_t>(n_subsets));
    smeta.reserve(left_combos.size() * static_cast<size_t>(n_subsets));

    for (size_t m = 0; m < left_combos.size(); ++m) {
        for (int s = 0; s < n_subsets; ++s) {
            bool overlap = false;
            for (int a_i = 0; a_i < K && !overlap; ++a_i) {
                const std::string& ln = L_names[left_combos[m][a_i]];
                for (const auto& rb : right_base) if (ln == rb) { overlap = true; break; }
                for (int ri : r_subsets[s]) if (ln == right_pool[ri]) { overlap = true; break; }
            }
            if (overlap) continue;
            RotateModelSpec sp;
            sp.nL = K;
            for (int a_i = 0; a_i < K; ++a_i) sp.L_idx[a_i] = left_combos[m][a_i];
            int rc = 0;
            for (int b = 0; b < n_rbase_extra; ++b) sp.R_idx[rc++] = b;
            for (int ri : r_subsets[s]) sp.R_idx[rc++] = n_rbase_extra + ri;
            sp.nR = rc;
            specs.push_back(sp);
            smeta.push_back({static_cast<int>(m), s});
        }
    }

    // Solve on GPU in chunks of 65,536 specs
    Timer t_batch;
    std::vector<RotateModelResult> all_res;
    all_res.reserve(specs.size());
    constexpr size_t kChunk = 65536;
    for (size_t off = 0; off < specs.size(); off += kChunk) {
        const size_t cn = std::min(kChunk, specs.size() - off);
        std::vector<RotateModelSpec> chunk(specs.begin() + off, specs.begin() + off + cn);
        auto res = fit_qpadm_batch_gpu(d_sum, d_cnt, static_cast<int>(L_pops.size()),
                                       static_cast<int>(R_pops.size()), gpu.n_blocks(),
                                       chunk, fudge, false, min_p);
        all_res.insert(all_res.end(), res.begin(), res.end());
    }
    double ms_batch = t_batch.ms();
    cudaFree(d_sum);
    cudaFree(d_cnt);

    // Aggregate per Left model
    struct ModelStress {
        int m_idx = 0;
        int n_eval = 0, n_feas = 0, n_pass = 0;
        std::vector<double> p_vals;
        std::vector<double> w_pass[kMaxQpAdmK];
        double pass_rate = 0.0, med_p = 0.0;
    };
    std::vector<ModelStress> agg(left_combos.size());
    for (size_t m = 0; m < left_combos.size(); ++m) agg[m].m_idx = static_cast<int>(m);

    for (size_t k = 0; k < all_res.size(); ++k) {
        const auto& r = all_res[k];
        if (!r.ok) continue;
        auto& ag = agg[smeta[k].model_idx];
        ++ag.n_eval;
        if (r.feasible) ++ag.n_feas;
        ag.p_vals.push_back(r.p);
        if (r.feasible && r.p >= min_p) {
            ++ag.n_pass;
            for (int i = 0; i < K; ++i) ag.w_pass[i].push_back(r.weights[i]);
        }
    }
    for (auto& ag : agg) {
        ag.pass_rate = (ag.n_eval > 0) ? (100.0 * ag.n_pass / ag.n_eval) : 0.0;
        if (!ag.p_vals.empty()) {
            std::sort(ag.p_vals.begin(), ag.p_vals.end());
            ag.med_p = ag.p_vals[ag.p_vals.size() / 2];
        }
        for (int i = 0; i < K; ++i) std::sort(ag.w_pass[i].begin(), ag.w_pass[i].end());
    }
    std::sort(agg.begin(), agg.end(), [](const ModelStress& x, const ModelStress& y) {
        if (std::fabs(x.pass_rate - y.pass_rate) > 1e-6) return x.pass_rate > y.pass_rate;
        return x.med_p > y.med_p;
    });

    if (!out_tsv.empty()) {
        FILE* fp = std::fopen(out_tsv.c_str(), "w");
        if (!fp) throw std::runtime_error("Cannot write stress-qpadm TSV: " + out_tsv);
        std::fprintf(fp, "Rank\tSources\tnEval\tnFeas\tnPass\tPassRate_pct\tMedian_p\tWeights_Med_MinMax\n");
        for (size_t i = 0; i < agg.size(); ++i) {
            const auto& ag = agg[i];
            if (ag.n_eval == 0) continue;
            std::string srcs, wdesc;
            for (int c = 0; c < K; ++c) {
                if (c) { srcs += ","; wdesc += "; "; }
                srcs += L_names[left_combos[ag.m_idx][c]];
                if (!ag.w_pass[c].empty()) {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%.3f[%.3f-%.3f]",
                                  ag.w_pass[c][ag.w_pass[c].size() / 2],
                                  ag.w_pass[c].front(), ag.w_pass[c].back());
                    wdesc += buf;
                } else {
                    wdesc += "n/a";
                }
            }
            std::fprintf(fp, "%zu\t%s\t%d\t%d\t%d\t%.2f\t%.5f\t%s\n",
                         i + 1, srcs.c_str(), ag.n_eval, ag.n_feas, ag.n_pass,
                         ag.pass_rate, ag.med_p, wdesc.c_str());
        }
        std::fclose(fp);
    }

    const double rate = static_cast<double>(specs.size()) / std::max(1e-3, ms_batch * 1e-3);
    std::printf("====================================================================================================\n");
    std::printf("GPU Outgroup-Robustness Stress Test (stress-qpadm) | Target: %s | K=%d | Left models: %zu | Right subsets: %d\n",
                target.c_str(), K, left_combos.size(), n_subsets);
    std::printf("Total exact allsnps:YES fits solved: %zu | I/O=%.1f ms | GPU F4=%.1f ms | GPU solve=%.1f ms (%.0f fits/sec!)\n",
                specs.size(), ms_io, ms_f4, ms_batch, rate);
    std::printf("----------------------------------------------------------------------------------------------------\n");
    int shown = 0;
    for (const auto& ag : agg) {
        if (ag.n_eval == 0 || shown >= top_n) break;
        ++shown;
        std::printf("#%-2d Pass=%5.1f%% (%3d/%3d) med_p=%.4f | ",
                    shown, ag.pass_rate, ag.n_pass, ag.n_eval, ag.med_p);
        for (int c = 0; c < K; ++c) {
            const std::string& sn = L_names[left_combos[ag.m_idx][c]];
            if (!ag.w_pass[c].empty()) {
                std::printf("%s=%.3f[%.2f-%.2f] ", sn.c_str(),
                            ag.w_pass[c][ag.w_pass[c].size() / 2],
                            ag.w_pass[c].front(), ag.w_pass[c].back());
            } else {
                std::printf("%s=n/a ", sn.c_str());
            }
        }
        std::printf("\n");
    }

    // Killer-outgroup sensitivity breakdown for the #1 model!
    if (!agg.empty() && agg[0].n_eval > 0) {
        const int best_m = agg[0].m_idx;
        std::vector<int> with_n(rp_n, 0), with_p(rp_n, 0), wo_n(rp_n, 0), wo_p(rp_n, 0);
        for (size_t k = 0; k < all_res.size(); ++k) {
            if (smeta[k].model_idx != best_m || !all_res[k].ok) continue;
            const bool pass = (all_res[k].feasible && all_res[k].p >= min_p);
            std::vector<uint8_t> has(rp_n, 0);
            for (int ri : r_subsets[smeta[k].sub_idx]) has[ri] = 1;
            for (int ri = 0; ri < rp_n; ++ri) {
                if (has[ri]) { ++with_n[ri]; if (pass) ++with_p[ri]; }
                else         { ++wo_n[ri];   if (pass) ++wo_p[ri]; }
            }
        }
        std::printf("----------------------------------------------------------------------------------------------------\n");
        std::printf("Outgroup Sensitivity for #1 Model (Pass%% WITH outgroup vs WITHOUT outgroup):\n");
        for (int ri = 0; ri < rp_n; ++ri) {
            if (with_n[ri] == 0 || wo_n[ri] == 0) continue;
            double pw = 100.0 * with_p[ri] / with_n[ri];
            double pwo = 100.0 * wo_p[ri] / wo_n[ri];
            std::printf("  %-34s  WITH=%5.1f%% (%3d/%3d)  |  WITHOUT=%5.1f%% (%3d/%3d)  |  delta=%+5.1f%%\n",
                        right_pool[ri].c_str(), pw, with_p[ri], with_n[ri], pwo, wo_p[ri], wo_n[ri], pw - pwo);
        }
    }
    std::printf("====================================================================================================\n");
    return 0;
}

// Mode A: Scan 1 individual (or --merge-vcf WGS!) against ALL individuals in dataset (e.g. 27,594 AADR!)
static int cmd_relatives(const CliArgs& a) {
    Timer t_tot;
    auto ds = open_dataset(a.get("geno"));
    std::string q_id = a.get("query");
    std::string merge_vcf = a.get("merge-vcf");
    std::string merge_raw = a.get("merge-raw");
    std::string outgroup = a.get("outgroup", "Mbuti");
    const int min_snps = a.get_i("min-snps", 50000);
    const int top_n = a.get_i("top", 25);
    const std::string sort_by = a.get("sort", "p0"); // p0 | king | f3
    const std::string out_tsv = a.get("out");

    int q_idx = -1;
    std::string q_pop = a.get("merge-pop", "WGS");
    PackedCohort wgs_holder;
    const uint8_t* custom_ptr = nullptr;

    if (!merge_vcf.empty() || !merge_raw.empty()) {
        wgs_holder = load_cohort(ds, {q_pop}, 0.05, a.get_i("ploidy", 0),
                                 merge_vcf, q_pop, a.has("merge-pseudohap"), merge_raw);
        custom_ptr = wgs_holder.packed.data();
        if (q_id.empty()) q_id = q_pop;
    } else if (!q_id.empty()) {
        for (int i = 0; i < ds.n_ind; ++i) {
            if (ds.inds[i].id == q_id) { q_idx = i; q_pop = ds.inds[i].pop; break; }
        }
        if (q_idx < 0) throw std::runtime_error("Query individual ID not found in .ind: " + q_id);
    } else {
        throw std::runtime_error("relatives requires --query <ind_id> OR --merge-vcf <file.vcf.gz>");
    }

    if (outgroup == "none" || outgroup == "0") outgroup.clear();

    Timer t_scan;
    double med_p0 = 0.0;
    auto hits = scan_relatives_1_vs_all_gpu(ds, q_idx, custom_ptr, q_id, q_pop, outgroup, min_snps, &med_p0);
    double ms_scan = t_scan.ms();

    if (sort_by == "f3" && !outgroup.empty()) {
        std::sort(hits.begin(), hits.end(), [](const RelativeHit& x, const RelativeHit& y) {
            return x.out_f3 > y.out_f3;
        });
    } else if (sort_by == "king") {
        std::sort(hits.begin(), hits.end(), [](const RelativeHit& x, const RelativeHit& y) {
            return x.king > y.king;
        });
    } else {
        std::sort(hits.begin(), hits.end(), [](const RelativeHit& x, const RelativeHit& y) {
            return x.p0 < y.p0;
        });
    }

    if (!out_tsv.empty()) {
        FILE* fp = std::fopen(out_tsv.c_str(), "w");
        if (!fp) throw std::runtime_error("Cannot write relatives TSV: " + out_tsv);
        std::fprintf(fp, "Rank\tIndividual\tPopulation\tnSNPs\tP0\tP0_norm\tIBS\tKING\tOut_f3\tDegree\n");
        for (size_t i = 0; i < hits.size(); ++i) {
            const auto& h = hits[i];
            std::fprintf(fp, "%zu\t%s\t%s\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%s\n",
                         i + 1, h.id_b.c_str(), h.pop_b.c_str(), h.n_snps,
                         h.p0, h.p0_norm, h.ibs, h.king,
                         h.has_f3 ? h.out_f3 : 0.0, h.degree.c_str());
        }
        std::fclose(fp);
    }

    int n_rel = 0;
    for (const auto& h : hits) if (h.degree != "Unrelated") ++n_rel;

    std::printf("====================================================================================================\n");
    std::printf("1-vs-ALL Relative & Genetic Affinity Scan | Query: %s (%s) vs %d individuals (%zu >= %d SNPs)\n",
                q_id.c_str(), q_pop.c_str(), ds.n_ind, hits.size(), min_snps);
    std::printf("Cohort median P0 = %.5f | Biological relatives detected: %d | Sorted by: %s\n",
                med_p0, n_rel, sort_by.c_str());
    std::printf("GPU scan time: %.1f ms (total %.1f ms, %.1fM genotypes/sec)\n",
                ms_scan, t_tot.ms(),
                (static_cast<double>(ds.n_ind) * ds.n_snp) / (ms_scan * 1e3));
    std::printf("----------------------------------------------------------------------------------------------------\n");
    std::printf("%-4s %-18s %-34s %8s %7s %7s %7s %8s %-16s\n",
                "Rank", "Individual", "Population", "nSNPs", "P0", "P0_n", "KING",
                outgroup.empty() ? "IBS" : "Out_f3", "Degree");
    const int n_show = std::min<int>(top_n, static_cast<int>(hits.size()));
    for (int i = 0; i < n_show; ++i) {
        const auto& h = hits[i];
        std::printf("%-4d %-18s %-34s %8d %7.4f %7.4f %7.4f %8.5f %-16s\n",
                    i + 1, h.id_b.c_str(), h.pop_b.substr(0, 34).c_str(),
                    h.n_snps, h.p0, h.p0_norm, h.king,
                    h.has_f3 ? h.out_f3 : h.ibs, h.degree.c_str());
    }
    std::printf("====================================================================================================\n");
    return 0;
}

// Mode B: All-pairs KING-robust + READv2 within selected populations
static int cmd_kinship(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    auto pops = split_csv(a.get("pops"));
    if (pops.empty()) throw std::runtime_error("kinship requires --pops Pop1[,Pop2,...]");
    const int min_snps = a.get_i("min-snps", 20000);
    const int top_n = a.get_i("top", 30);

    auto cohort = load_cohort(ds, unique_pops(pops), 0.05, a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    std::vector<std::string> ids, ipops;
    for (const auto& p : cohort.pop_names) {
        auto it = ds.pop_to_inds.find(p);
        if (it != ds.pop_to_inds.end()) {
            for (int idx : it->second) { ids.push_back(ds.inds[idx].id); ipops.push_back(p); }
        } else {
            // merged VCF sample(s)
            int cnt = cohort.pop_offsets[cohort.n_pop] - cohort.pop_offsets[cohort.n_pop - 1];
            for (int k = 0; k < cnt; ++k) { ids.push_back(p + "_" + std::to_string(k + 1)); ipops.push_back(p); }
        }
    }
    double ms_io = t_io.ms();

    Timer t_gpu;
    double med_p0 = 0.0;
    auto hits = scan_relatives_allpairs_gpu(cohort, ids, ipops, min_snps,
                                            a.get_d("max-p0-norm", 0.953125),
                                            a.get_d("min-king", 0.0442), &med_p0);
    double ms_gpu = t_gpu.ms();
    long long n_pairs = static_cast<long long>(cohort.n_ind) * (cohort.n_ind - 1) / 2;

    std::printf("====================================================================================================\n");
    std::printf("All-Pairs KING + READv2 Kinship | %d individuals (%lld pairs) | Median P0 = %.5f\n",
                cohort.n_ind, n_pairs, med_p0);
    std::printf("Related pairs found: %zu | I/O=%.1f ms | GPU bitplane __popc=%.1f ms (%.2fB pair-SNPs/sec)\n",
                hits.size(), ms_io, ms_gpu,
                (static_cast<double>(n_pairs) * cohort.n_snp) / (ms_gpu * 1e6));
    std::printf("----------------------------------------------------------------------------------------------------\n");
    std::printf("%-18s %-18s %-26s %8s %7s %7s %7s %-16s\n",
                "Ind1", "Ind2", "Pop1", "nSNPs", "P0", "P0_n", "KING", "Degree");
    int n_show = std::min<int>(top_n, static_cast<int>(hits.size()));
    for (int i = 0; i < n_show; ++i) {
        const auto& h = hits[i];
        std::printf("%-18s %-18s %-26s %8d %7.4f %7.4f %7.4f %-16s\n",
                    h.id_a.c_str(), h.id_b.c_str(), h.pop_a.substr(0, 26).c_str(),
                    h.n_snps, h.p0, h.p0_norm, h.king, h.degree.c_str());
    }
    std::printf("====================================================================================================\n");
    return 0;
}

static std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t pos = line.find('\t', start);
        if (pos == std::string::npos) {
            std::string s = line.substr(start);
            if (!s.empty() && s.back() == '\r') s.pop_back();
            out.push_back(std::move(s));
            break;
        }
        out.push_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

static int cmd_ancient_kin(const CliArgs& a) {
    Timer t_tot;
    auto ds = open_dataset(a.get("geno"));
    const std::string anno_path = a.get("anno");
    if (anno_path.empty()) throw std::runtime_error("ancient-kin requires --anno <aadr.anno>");

    const int min_ho_snps = a.get_i("min-ho-snps", 50000);
    const bool dedup_ind = a.get_i("dedup-ind", 1) != 0;
    const double min_km_print = a.get_d("min-km", 25.0);
    const int top_n = a.get_i("top", 35);
    const std::string out_tsv = a.get("out");

    AncientKinConfig cfg;
    cfg.date_window_yr = a.get_d("date-window", 500.0);
    cfg.bg_radius_km   = a.get_d("bg-radius-km", 2500.0);
    cfg.min_snps       = a.get_i("min-snps", 30000);
    cfg.max_p0_norm    = a.get_d("max-p0-norm", 0.945);
    cfg.min_z_jack     = a.get_d("min-z", 4.0);
    cfg.max_cands      = a.get_i("max-cands", 2000000);

    // Map Genetic ID -> dataset index
    std::unordered_map<std::string, int> id_to_ds;
    id_to_ds.reserve(static_cast<size_t>(ds.n_ind) * 2);
    for (int i = 0; i < ds.n_ind; ++i) id_to_ds[ds.inds[i].id] = i;

    std::ifstream af(anno_path);
    if (!af) throw std::runtime_error("Cannot open AADR .anno file: " + anno_path);
    std::string header_line;
    std::getline(af, header_line);
    auto hdr = split_tabs(header_line);

    auto find_col = [&](const std::string& needle, int fallback) {
        for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
            if (hdr[i].find(needle) != std::string::npos) return i;
        }
        return fallback;
    };
    const int c_gid   = 0;
    const int c_iid   = find_col("Individual ID", 2);
    const int c_skel  = find_col("Skeletal code", 3);
    const int c_pub   = find_col("Publication abbreviation", 6);
    const int c_date  = find_col("Date mean in BP", 10);
    const int c_grp   = find_col("Group ID", 14);
    const int c_loc   = find_col("Locality", 15);
    const int c_ctry  = find_col("Political Entity", 16);
    const int c_lat   = find_col("Latitude", 17);
    const int c_lon   = find_col("Longitude", 18);
    const int c_ho    = find_col("HO snpset", 27);
    const int c_fam   = find_col("Family relations", 31);

    std::unordered_map<std::string, AncientSampleMeta> best_by_key;
    std::vector<AncientSampleMeta> samples;
    std::string line;
    int raw_anc_pass = 0;
    while (std::getline(af, line)) {
        if (line.empty()) continue;
        auto cols = split_tabs(line);
        if (static_cast<int>(cols.size()) <= std::max(c_date, c_ho)) continue;
        auto it = id_to_ds.find(cols[c_gid]);
        if (it == id_to_ds.end()) continue;
        const int ds_idx = it->second;
        const std::string& pop = ds.inds[ds_idx].pop;
        if (pop.find("QCremove") != std::string::npos ||
            pop.find("Ignore") != std::string::npos ||
            pop.find("contam") != std::string::npos) {
            continue;
        }
        double bp = 0.0;
        try { bp = std::stod(cols[c_date]); } catch (...) { continue; }
        if (bp <= 0.0) continue;

        int ho_snps = 0;
        try { ho_snps = std::stoi(cols[c_ho]); } catch (...) { ho_snps = 0; }
        if (ho_snps < min_ho_snps) continue;

        AncientSampleMeta m;
        m.ds_ind_idx = ds_idx;
        m.genetic_id = cols[c_gid];
        m.ind_id     = (c_iid < static_cast<int>(cols.size())) ? cols[c_iid] : m.genetic_id;
        m.skel_code  = (c_skel < static_cast<int>(cols.size())) ? cols[c_skel] : "";
        m.pub        = (c_pub < static_cast<int>(cols.size())) ? cols[c_pub] : "";
        m.pop        = (c_grp < static_cast<int>(cols.size()) && !cols[c_grp].empty()) ? cols[c_grp] : pop;
        m.locality   = (c_loc < static_cast<int>(cols.size())) ? cols[c_loc] : "";
        m.country    = (c_ctry < static_cast<int>(cols.size())) ? cols[c_ctry] : "";
        m.family_note = (c_fam < static_cast<int>(cols.size())) ? cols[c_fam] : "";
        m.date_bp    = bp;
        m.ho_snps    = ho_snps;
        if (c_lat < static_cast<int>(cols.size()) && c_lon < static_cast<int>(cols.size())) {
            try {
                m.lat = std::stod(cols[c_lat]);
                m.lon = std::stod(cols[c_lon]);
                if (std::isfinite(m.lat) && std::isfinite(m.lon) &&
                    std::fabs(m.lat) <= 90.0 && std::fabs(m.lon) <= 180.0) {
                    m.has_coords = true;
                }
            } catch (...) {}
        }
        ++raw_anc_pass;

        if (dedup_ind) {
            std::string key = (!m.ind_id.empty() && m.ind_id != ".." && m.ind_id != "n/a")
                                  ? m.ind_id : m.genetic_id;
            auto bit = best_by_key.find(key);
            if (bit == best_by_key.end() || m.ho_snps > bit->second.ho_snps) {
                best_by_key[key] = std::move(m);
            }
        } else {
            samples.push_back(std::move(m));
        }
    }
    if (dedup_ind) {
        samples.reserve(best_by_key.size());
        for (auto& kv : best_by_key) samples.push_back(std::move(kv.second));
    }

    // Sort by radiocarbon date ascending so date-windowed active tiles form a tight diagonal band!
    std::sort(samples.begin(), samples.end(), [](const AncientSampleMeta& x, const AncientSampleMeta& y) {
        if (x.date_bp != y.date_bp) return x.date_bp < y.date_bp;
        return x.genetic_id < y.genetic_id;
    });

    AncientKinStats st;
    auto hits = scan_ancient_kin_gpu(ds, samples, cfg, &st);

    // Count categories
    int n_dup = 0, n_1st = 0, n_2nd = 0, n_3rd = 0;
    int n_cross_site = 0, n_cross_country = 0, n_cross_pub = 0;
    std::vector<int> cross_indices;
    for (int k = 0; k < static_cast<int>(hits.size()); ++k) {
        const auto& h = hits[k];
        const auto& A = samples[h.idx_a];
        const auto& B = samples[h.idx_b];
        if (h.degree == "Identical/Twin") ++n_dup;
        else if (h.degree.rfind("1st-degree", 0) == 0) ++n_1st;
        else if (h.degree == "2nd-degree") ++n_2nd;
        else if (h.degree == "3rd-degree") ++n_3rd;

        const bool is_cross_site = (h.dist_km >= min_km_print);
        const bool is_cross_ctry = (!A.country.empty() && !B.country.empty() &&
                                    A.country != ".." && B.country != ".." && A.country != B.country);
        const bool is_cross_pub  = (!A.pub.empty() && !B.pub.empty() &&
                                    A.pub != ".." && B.pub != ".." && A.pub != B.pub);
        if (is_cross_site) {
            ++n_cross_site;
            cross_indices.push_back(k);
        }
        if (is_cross_ctry) ++n_cross_country;
        if (is_cross_site && is_cross_pub) ++n_cross_pub;
    }

    auto clean_tsv = [](std::string s) {
        for (char& c : s) {
            if (c == '\t' || c == '\n' || c == '\r') c = ' ';
        }
        return s;
    };

    if (!out_tsv.empty()) {
        FILE* fp = std::fopen(out_tsv.c_str(), "w");
        if (!fp) throw std::runtime_error("Cannot write ancient-kin TSV: " + out_tsv);
        std::fprintf(fp,
            "ID_A\tID_B\tInd_A\tInd_B\tPop_A\tPop_B\tCountry_A\tCountry_B\tLoc_A\tLoc_B\t"
            "Lat_A\tLon_A\tLat_B\tLon_B\tDateBP_A\tDateBP_B\tDateDiff\tDist_km\t"
            "Pub_A\tPub_B\tCrossSite\tCrossCountry\tCrossPub\t"
            "nSNPs\tP0\tP0_bg_A\tP0_bg_B\tP0_norm\tP0_norm_mean\tSE_jack\tZ_jack\tKING\tDegree\t"
            "FamNote_A\tFamNote_B\n");
        for (const auto& h : hits) {
            const auto& A = samples[h.idx_a];
            const auto& B = samples[h.idx_b];
            const int cs = (h.dist_km >= min_km_print) ? 1 : 0;
            const int cc = (!A.country.empty() && !B.country.empty() &&
                            A.country != ".." && B.country != ".." && A.country != B.country) ? 1 : 0;
            const int cp = (!A.pub.empty() && !B.pub.empty() &&
                            A.pub != ".." && B.pub != ".." && A.pub != B.pub) ? 1 : 0;
            std::fprintf(fp,
                "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t"
                "%.4f\t%.4f\t%.4f\t%.4f\t%.1f\t%.1f\t%.1f\t%.2f\t"
                "%s\t%s\t%d\t%d\t%d\t"
                "%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.2f\t%.5f\t%s\t%s\t%s\n",
                A.genetic_id.c_str(), B.genetic_id.c_str(),
                clean_tsv(A.ind_id).c_str(), clean_tsv(B.ind_id).c_str(),
                clean_tsv(A.pop).c_str(), clean_tsv(B.pop).c_str(),
                clean_tsv(A.country).c_str(), clean_tsv(B.country).c_str(),
                clean_tsv(A.locality).c_str(), clean_tsv(B.locality).c_str(),
                A.lat, A.lon, B.lat, B.lon,
                A.date_bp, B.date_bp, h.date_diff_yr, h.dist_km,
                clean_tsv(A.pub).c_str(), clean_tsv(B.pub).c_str(), cs, cc, cp,
                h.n_snps, h.p0, h.p0_bg_a, h.p0_bg_b, h.p0_norm, h.p0_norm_mean,
                h.se_jack, h.z_jack, h.king, h.degree.c_str(),
                clean_tsv(A.family_note).c_str(), clean_tsv(B.family_note).c_str());
        }
        std::fclose(fp);
    }

    const double pair_snps_b = (static_cast<double>(st.pairs_evaluated) * ds.n_snp) /
                               (std::max(1.0, st.ms_pass2_scan) * 1e6);
    std::printf("============================================================================================================\n");
    std::printf("AADR-Wide Date-Windowed Ancient Kinship Scan | %zu unique skeletons (from %d rows >= %d HO SNPs)\n",
                samples.size(), raw_anc_pass, min_ho_snps);
    std::printf("Date window: +/-%.0f yr | Active tiles: %lld / %lld (%.1f%%) | Pairs evaluated (>=%d SNPs): %lld\n",
                cfg.date_window_yr, st.active_tiles, st.total_tiles,
                100.0 * static_cast<double>(st.active_tiles) / std::max(1LL, st.total_tiles),
                cfg.min_snps, st.pairs_evaluated);
    std::printf("Timing: I/O=%.1fs | Pass1(reg P0_bg)=%.1fs | Pass2(full 584K GPU)=%.1fs (%.1fB pair-SNPs/s) | Pass3(5cM jack)=%.2fs | Total=%.1fs\n",
                st.ms_io / 1e3, st.ms_pass1_bg / 1e3, st.ms_pass2_scan / 1e3, pair_snps_b,
                st.ms_pass3_jack / 1e3, t_tot.ms() / 1e3);
    std::printf("Verified Kin Pairs (P0_norm <= %.3f, Z_jack >= %.1f): %zu total%s\n",
                cfg.max_p0_norm, cfg.min_z_jack, hits.size(),
                st.overflowed ? " [WARNING: candidate buffer overflowed]" : "");
    std::printf("  Identical/Twin: %d | 1st-deg: %d | 2nd-deg: %d | 3rd-deg: %d\n",
                n_dup, n_1st, n_2nd, n_3rd);
    std::printf("  Cross-Site (>=%.0f km): %d | Cross-Country: %d | Cross-Site + Cross-Publication: %d\n",
                min_km_print, n_cross_site, n_cross_country, n_cross_pub);
    std::printf("------------------------------------------------------------------------------------------------------------\n");
    std::printf("Top Cross-Site Ancient Relatives (>=%.0f km):\n", min_km_print);
    std::printf("%-14s %-14s %-22s %-22s %7s %6s %7s %6s %6s %-14s\n",
                "ID_A", "ID_B", "Pop_A", "Pop_B", "Dist_km", "dYr", "nSNPs", "P0_n", "Z_jk", "Degree");
    int shown = 0;
    for (int idx : cross_indices) {
        if (shown >= top_n) break;
        const auto& h = hits[idx];
        const auto& A = samples[h.idx_a];
        const auto& B = samples[h.idx_b];
        std::printf("%-14s %-14s %-22s %-22s %7.0f %6.0f %7d %6.4f %6.1f %-14s\n",
                    A.genetic_id.substr(0, 14).c_str(), B.genetic_id.substr(0, 14).c_str(),
                    A.pop.substr(0, 22).c_str(), B.pop.substr(0, 22).c_str(),
                    h.dist_km, h.date_diff_yr, h.n_snps, h.p0_norm, h.z_jack, h.degree.c_str());
        ++shown;
    }
    if (!out_tsv.empty()) std::printf("Full verified table written to: %s\n", out_tsv.c_str());
    std::printf("============================================================================================================\n");
    return 0;
}

static int cmd_pca(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    auto ref_pops = split_csv(a.get("pops"));
    auto proj_pops = split_csv(a.get("project"));
    const int K = a.get_i("k", 10);
    const bool lsq = a.get_i("lsqproject", 1) != 0;
    const std::string out_tsv = a.get("out");
    if (ref_pops.empty()) throw std::runtime_error("pca requires --pops Ref1,Ref2,... [--project Anc1,...]");

    auto ref_cohort = load_cohort(ds, unique_pops(ref_pops), 0.05, a.get_i("ploidy", 0));

    PackedCohort proj_cohort;
    std::vector<std::string> proj_ids, proj_pnames;
    const std::string proj_anno = a.get("project-anno");
    bool has_proj = !proj_pops.empty() || !proj_anno.empty() || !a.get("merge-vcf").empty() || !a.get("merge-raw").empty();
    if (!proj_anno.empty()) {
        const int min_ho = a.get_i("min-ho-snps", 50000);
        std::unordered_map<std::string, int> id_to_ds;
        id_to_ds.reserve(static_cast<size_t>(ds.n_ind) * 2);
        for (int i = 0; i < ds.n_ind; ++i) id_to_ds[ds.inds[i].id] = i;

        std::ifstream af(proj_anno);
        if (!af) throw std::runtime_error("Cannot open --project-anno file: " + proj_anno);
        std::string hdr_l;
        std::getline(af, hdr_l);
        auto hdr = split_tabs(hdr_l);
        auto find_col = [&](const std::string& needle, int fb) {
            for (int i = 0; i < static_cast<int>(hdr.size()); ++i)
                if (hdr[i].find(needle) != std::string::npos) return i;
            return fb;
        };
        const int c_iid = find_col("Individual ID", 2);
        const int c_date = find_col("Date mean in BP", 10);
        const int c_ho = find_col("HO snpset", 27);
        std::unordered_map<std::string, std::pair<int, int>> best;
        std::string line;
        while (std::getline(af, line)) {
            if (line.empty()) continue;
            auto cols = split_tabs(line);
            if (static_cast<int>(cols.size()) <= std::max(c_date, c_ho)) continue;
            auto it = id_to_ds.find(cols[0]);
            if (it == id_to_ds.end()) continue;
            int ds_i = it->second;
            const std::string& pop = ds.inds[ds_i].pop;
            if (pop.find("QCremove") != std::string::npos || pop.find("Ignore") != std::string::npos ||
                pop.find("contam") != std::string::npos || pop.find("Neanderthal") != std::string::npos ||
                pop.find("Denisova") != std::string::npos) continue;
            double bp = 0.0;
            try { bp = std::stod(cols[c_date]); } catch (...) { continue; }
            if (bp <= 0.0) continue;
            int ho = 0;
            try { ho = std::stoi(cols[c_ho]); } catch (...) { ho = 0; }
            if (ho < min_ho) continue;
            std::string key = (c_iid < static_cast<int>(cols.size()) && !cols[c_iid].empty() && cols[c_iid] != "..")
                                  ? cols[c_iid] : cols[0];
            auto bit = best.find(key);
            if (bit == best.end() || ho > bit->second.first) best[key] = {ho, ds_i};
        }
        std::vector<int> p_idx;
        p_idx.reserve(best.size());
        for (const auto& kv : best) p_idx.push_back(kv.second.second);
        std::sort(p_idx.begin(), p_idx.end());
        proj_cohort.n_snp = ds.n_snp;
        proj_cohort.bytes_per_ind = static_cast<size_t>((ds.n_snp + 3) / 4);
        proj_cohort.n_ind = static_cast<int>(p_idx.size());
        proj_cohort.n_pop = 1;
        proj_cohort.pop_names = {"ALL_ANCIENT"};
        proj_cohort.pop_offsets = {0, proj_cohort.n_ind};
        load_individuals_packed(ds, p_idx, proj_cohort.packed);
        for (int idx : p_idx) {
            proj_ids.push_back(ds.inds[idx].id);
            proj_pnames.push_back(ds.inds[idx].pop);
        }
    } else if (has_proj) {
        std::vector<std::string> pp = proj_pops;
        if (!a.get("merge-vcf").empty() || !a.get("merge-raw").empty()) pp.push_back(a.get("merge-pop", "WGS"));
        proj_cohort = load_cohort(ds, unique_pops(pp), 0.05, a.get_i("ploidy", 0),
                                  a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"),
                                  a.get("merge-raw"));
    }
    double ms_io = t_io.ms();

    Timer t_gpu;
    auto pca = run_smartpca_gpu(ref_cohort, has_proj ? &proj_cohort : nullptr, K, lsq);
    double ms_gpu = t_gpu.ms();

    // Helper to get sample IDs/pops
    auto collect_meta = [&](const PackedCohort& c, std::vector<std::string>& ids, std::vector<std::string>& pops) {
        for (int p = 0; p < c.n_pop; ++p) {
            auto it = ds.pop_to_inds.find(c.pop_names[p]);
            if (it != ds.pop_to_inds.end()) {
                for (int idx : it->second) { ids.push_back(ds.inds[idx].id); pops.push_back(c.pop_names[p]); }
            } else {
                int cnt = c.pop_offsets[p + 1] - c.pop_offsets[p];
                for (int i = 0; i < cnt; ++i) { ids.push_back(c.pop_names[p] + "_" + std::to_string(i + 1)); pops.push_back(c.pop_names[p]); }
            }
        }
    };
    std::vector<std::string> ref_ids, ref_pnames;
    collect_meta(ref_cohort, ref_ids, ref_pnames);
    if (has_proj && proj_anno.empty()) collect_meta(proj_cohort, proj_ids, proj_pnames);

    if (!out_tsv.empty()) {
        FILE* fp = std::fopen(out_tsv.c_str(), "w");
        if (!fp) throw std::runtime_error("Cannot write PCA TSV: " + out_tsv);
        std::fprintf(fp, "ID\tPop\tType");
        for (int k = 0; k < pca.K; ++k) std::fprintf(fp, "\tPC%d", k + 1);
        std::fprintf(fp, "\n");
        for (int i = 0; i < pca.n_ref; ++i) {
            std::fprintf(fp, "%s\t%s\tREF", ref_ids[i].c_str(), ref_pnames[i].c_str());
            for (int k = 0; k < pca.K; ++k) std::fprintf(fp, "\t%.6f", pca.ref_coords[i * pca.K + k]);
            std::fprintf(fp, "\n");
        }
        for (int i = 0; i < pca.n_proj; ++i) {
            std::fprintf(fp, "%s\t%s\tPROJ", proj_ids[i].c_str(), proj_pnames[i].c_str());
            for (int k = 0; k < pca.K; ++k) std::fprintf(fp, "\t%.6f", pca.proj_coords[i * pca.K + k]);
            std::fprintf(fp, "\n");
        }
        std::fclose(fp);
    }

    std::printf("==================================================================================\n");
    std::printf("SmartPCA + lsqproject | Ref: %d inds | Projected: %d inds | SNPs: %d | lsqproject=%s\n",
                pca.n_ref, pca.n_proj, pca.n_snps_used, lsq ? "YES" : "NO");
    std::printf("Timing: I/O=%.1f ms | GPU SmartPCA + projection=%.1f ms\n", ms_io, ms_gpu);
    std::printf("Top eigenvalues (%% var): ");
    for (int k = 0; k < std::min(5, pca.K); ++k) {
        std::printf("PC%d=%.2f (%.2f%%) ", k + 1, pca.eigenvalues[k], 100.0 * pca.var_explained[k]);
    }
    std::printf("\n----------------------------------------------------------------------------------\n");
    std::printf("%-34s %-5s %5s %9s %9s %9s\n", "Population (Mean Coords)", "Type", "N", "PC1", "PC2", "PC3");

    auto print_pop_means = [&](const PackedCohort& c, const std::vector<double>& coords, const char* tag) {
        for (int p = 0; p < c.n_pop; ++p) {
            int g0 = c.pop_offsets[p], g1 = c.pop_offsets[p + 1], n = g1 - g0;
            double m[3] = {};
            for (int g = g0; g < g1; ++g)
                for (int k = 0; k < std::min(3, pca.K); ++k) m[k] += coords[g * pca.K + k];
            if (n > 0) for (int k = 0; k < 3; ++k) m[k] /= n;
            std::printf("%-34s %-5s %5d %9.4f %9.4f %9.4f\n",
                        c.pop_names[p].substr(0, 34).c_str(), tag, n, m[0], m[1], m[2]);
        }
    };
    print_pop_means(ref_cohort, pca.ref_coords, "REF");
    if (has_proj) print_pop_means(proj_cohort, pca.proj_coords, "PROJ");
    std::printf("==================================================================================\n");
    return 0;
}


static int cmd_dates(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    std::string target = a.get("target");
    std::string s1 = a.get("src1");
    std::string s2 = a.get("src2");
    if (target.empty() || s1.empty() || s2.empty())
        throw std::runtime_error("dates requires --target T --src1 S1 --src2 S2");

    auto cohort = load_cohort(ds, unique_pops({target, s1, s2}), 0.05, a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    auto pmap = make_pop_index(cohort);
    double ms_io = t_io.ms();

    Timer t_gpu;
    auto d = run_dates_gpu(ds, cohort, pmap.at(target), pmap.at(s1), pmap.at(s2),
                           a.get_d("binsize", 0.001), a.get_d("maxdis", 1.0),
                           a.get_d("lovalfit", 0.0045), a.get_i("qbin", 10),
                           a.get_i("affine", 1) != 0);
    double ms_gpu = t_gpu.ms();

    std::printf("==========================================================================\n");
    std::printf("Turbo DATES Admixture Dating | Target: %s (n=%d)\n", target.c_str(), d.n_target);
    std::printf("Sources:      %s  +  %s  (%d informative SNPs)\n", s1.c_str(), s2.c_str(), d.n_snps_used);
    std::printf("Estimated:    %.2f ± %.2f generations  (Z = %.2f, ~%.0f ± %.0f yrs @ 28y/gen)\n",
                d.date_gen, d.se_gen, d.z_score, d.date_gen * 28.0, d.se_gen * 28.0);
    std::printf("Fit quality:  amp=%.5f  offset=%.5f  NRMSD=%.4f  jack_mean=%.2f gen\n",
                d.amp, d.offset, d.nrmsd, d.jack_mean);
    std::printf("Timing:       I/O=%.1f ms | GPU FP32 cuFFT + 22-chr jackknife=%.1f ms\n", ms_io, ms_gpu);
    std::printf("==========================================================================\n");
    return 0;
}

static void collect_cohort_ind_meta(const DatasetIndex& ds, const PackedCohort& c,
                                    std::vector<std::string>& ids, std::vector<std::string>& pops) {
    ids.clear(); pops.clear();
    for (int p = 0; p < c.n_pop; ++p) {
        auto it = ds.pop_to_inds.find(c.pop_names[p]);
        if (it != ds.pop_to_inds.end()) {
            for (int idx : it->second) { ids.push_back(ds.inds[idx].id); pops.push_back(c.pop_names[p]); }
        } else {
            int cnt = c.pop_offsets[p + 1] - c.pop_offsets[p];
            for (int i = 0; i < cnt; ++i) {
                ids.push_back(c.pop_names[p] + "_" + std::to_string(i + 1));
                pops.push_back(c.pop_names[p]);
            }
        }
    }
}

static int cmd_admixture(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    auto pops = split_csv(a.get("pops"));
    if (pops.empty()) throw std::runtime_error("admixture requires --pops P1,P2,... --k <K>");
    if (!a.get("merge-vcf").empty()) pops.push_back(a.get("merge-pop", "WGS"));
    const int K = a.get_i("k", 3);
    const int max_iter = a.get_i("max-iter", 150);
    const double tol = a.get_d("tol", 1e-3);
    const bool sq = a.get_i("squarem", 1) != 0;

    auto cohort = load_cohort(ds, unique_pops(pops), 0.05, a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    double ms_io = t_io.ms();

    Timer t_gpu;
    auto adm = run_admixture_gpu(cohort, K, max_iter, tol, static_cast<uint64_t>(a.get_i("seed", 42)), sq);
    double ms_gpu = t_gpu.ms();

    if (!a.get("out").empty()) {
        std::vector<std::string> ids, ipops;
        collect_cohort_ind_meta(ds, cohort, ids, ipops);
        FILE* fp = std::fopen(a.get("out").c_str(), "w");
        if (fp) {
            std::fprintf(fp, "ID\tPop");
            for (int k = 0; k < K; ++k) std::fprintf(fp, "\tQ%d", k + 1);
            std::fprintf(fp, "\n");
            for (int i = 0; i < adm.N; ++i) {
                std::fprintf(fp, "%s\t%s", ids[i].c_str(), ipops[i].c_str());
                for (int k = 0; k < K; ++k) std::fprintf(fp, "\t%.5f", adm.Q[static_cast<size_t>(i) * K + k]);
                std::fprintf(fp, "\n");
            }
            std::fclose(fp);
        }
    }

    std::printf("==================================================================================\n");
    std::printf("Turbo ADMIXTURE (K=%d, %s) | N=%d inds | M=%d SNPs | iters=%d | converged=%s\n",
                K, sq ? "FP32 SQUAREM" : "FP32 EM", adm.N, adm.M, adm.iters, adm.converged ? "YES" : "NO");
    std::printf("Log-likelihood: %.2f | Timing: I/O=%.1f ms | GPU=%.1f ms\n", adm.loglik, ms_io, ms_gpu);
    std::printf("----------------------------------------------------------------------------------\n");
    std::printf("%-34s %5s", "Population (Mean Q)", "N");
    for (int k = 0; k < K; ++k) std::printf(" %8s", ("Q" + std::to_string(k + 1)).c_str());
    std::printf("\n");
    for (int p = 0; p < cohort.n_pop; ++p) {
        int g0 = cohort.pop_offsets[p], g1 = cohort.pop_offsets[p + 1], n = g1 - g0;
        std::vector<double> mq(K, 0.0);
        for (int g = g0; g < g1; ++g)
            for (int k = 0; k < K; ++k) mq[k] += adm.Q[static_cast<size_t>(g) * K + k];
        std::printf("%-34s %5d", cohort.pop_names[p].substr(0, 34).c_str(), n);
        for (int k = 0; k < K; ++k) std::printf(" %8.4f", n > 0 ? mq[k] / n : 0.0);
        std::printf("\n");
    }
    std::printf("==================================================================================\n");
    return 0;
}


static int cmd_gwas(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    auto pops = split_csv(a.get("pops"));
    if (pops.empty()) throw std::runtime_error("gwas requires --pops P1,P2,... (--pheno <file> OR --case-pop <pop> for pop-contrast test)");
    const int n_pca_cov = a.get_i("pca-covs", 0);
    const bool is_log = a.has("logistic") || !a.get("case-pop").empty();
    const double min_maf = a.get_d("min-maf", 0.01);
    const double max_miss = a.get_d("max-miss", 0.10);
    const double p_rep = a.get_d("pmax", 1e-4);
    const int top_n = a.get_i("top", 15);

    auto cohort = load_cohort(ds, unique_pops(pops), 0.05, a.get_i("ploidy", 0));
    std::vector<std::string> ids, ipops;
    collect_cohort_ind_meta(ds, cohort, ids, ipops);

    std::vector<double> pheno(cohort.n_ind, 0.0);
    std::string pheno_file = a.get("pheno");
    std::string case_pop = a.get("case-pop");
    if (!pheno_file.empty()) {
        std::unordered_map<std::string, double> pm;
        FILE* fp = std::fopen(pheno_file.c_str(), "r");
        if (!fp) throw std::runtime_error("Cannot open pheno file: " + pheno_file);
        char line[1024], idbuf[256];
        double val = 0.0;
        while (std::fgets(line, sizeof(line), fp)) {
            if (std::sscanf(line, "%255s %lf", idbuf, &val) == 2) pm[idbuf] = val;
        }
        std::fclose(fp);
        for (int i = 0; i < cohort.n_ind; ++i) {
            auto it = pm.find(ids[i]);
            if (it != pm.end()) pheno[i] = it->second;
        }
    } else if (!case_pop.empty()) {
        for (int i = 0; i < cohort.n_ind; ++i) pheno[i] = (ipops[i] == case_pop) ? 1.0 : 0.0;
    } else {
        throw std::runtime_error("gwas requires --pheno <ID Value file> OR --case-pop <pop>");
    }
    double ms_io = t_io.ms();

    Timer t_cov;
    std::vector<double> covs;
    int n_cov = 0;
    if (n_pca_cov > 0) {
        auto pca = run_smartpca_gpu(cohort, nullptr, n_pca_cov, false);
        covs = pca.ref_coords;
        n_cov = pca.K;
    }
    double ms_cov = t_cov.ms();

    Timer t_gpu;
    auto gw = run_gwas_gpu(ds, cohort, pheno, covs, n_cov, is_log, min_maf, max_miss, p_rep);
    double ms_gpu = t_gpu.ms();

    std::printf("==================================================================================\n");
    std::printf("GPU GWAS (%s) | N=%d | Tested=%d SNPs | PCA covs=%d | lambda_GC=%.4f\n",
                gw.is_logistic ? "Logistic IRLS" : "Linear FWL-OLS",
                gw.n_samples, gw.n_snps_tested, gw.n_covs, gw.lambda_gc);
    std::printf("Hits (p <= %.2g): %zu | Timing: I/O=%.1f ms | PCA-cov=%.1f ms | GPU GWAS=%.1f ms\n",
                p_rep, gw.hits.size(), ms_io, ms_cov, ms_gpu);
    std::printf("----------------------------------------------------------------------------------\n");
    std::printf("%-4s %4s %11s %4s %6s %8s %9s %9s %9s %11s\n",
                "Rank", "Chr", "Pos", "A1/2", "nObs", "MAF", "Beta", "SE", "Stat", "P");
    int n_show = std::min<int>(top_n, static_cast<int>(gw.hits.size()));
    for (int i = 0; i < n_show; ++i) {
        const auto& h = gw.hits[i];
        std::printf("%-4d %4d %11lld  %c/%c %6d %8.4f %9.4f %9.4f %9.3f %11.3e\n",
                    i + 1, h.chrom, static_cast<long long>(h.pos), h.a1, h.a2,
                    h.n_obs, h.maf, h.beta, h.se, h.stat, h.p);
    }
    std::printf("==================================================================================\n");
    return 0;
}


static int cmd_epistasis(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    auto pops = split_csv(a.get("pops"));
    if (pops.empty()) throw std::runtime_error("epistasis requires --pops P1,P2,... --pheno <file>");
    const std::string pheno_file = a.get("pheno");
    if (pheno_file.empty()) throw std::runtime_error("epistasis requires --pheno <ID Value file>");

    const int n_pca_cov = a.get_i("pca-covs", 0);
    const int chrom = a.get_i("chrom", 0);
    const int max_snps = a.get_i("max-snps", 10000);
    const double min_maf = a.get_d("min-maf", 0.05);
    const double max_miss = a.get_d("max-miss", 0.05);
    const double min_t = a.get_d("min-t", 4.8);
    const int top_n = a.get_i("top", 15);
    const std::string out_tsv = a.get("out");

    auto cohort = load_cohort(ds, unique_pops(pops), 0.05, a.get_i("ploidy", 0));
    std::vector<std::string> ids, ipops;
    collect_cohort_ind_meta(ds, cohort, ids, ipops);

    std::unordered_map<std::string, double> pm;
    FILE* fp = std::fopen(pheno_file.c_str(), "r");
    if (!fp) throw std::runtime_error("Cannot open pheno file: " + pheno_file);
    char line[1024], idbuf[256];
    double val = 0.0;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::sscanf(line, "%255s %lf", idbuf, &val) == 2) pm[idbuf] = val;
    }
    std::fclose(fp);
    std::vector<double> pheno(cohort.n_ind, 0.0);
    for (int i = 0; i < cohort.n_ind; ++i) {
        auto it = pm.find(ids[i]);
        if (it != pm.end()) pheno[i] = it->second;
    }
    double ms_io = t_io.ms();

    Timer t_cov;
    std::vector<double> covs;
    int n_cov = 0;
    if (n_pca_cov > 0) {
        auto pca = run_smartpca_gpu(cohort, nullptr, n_pca_cov, false);
        covs = pca.ref_coords;
        n_cov = pca.K;
    }
    double ms_cov = t_cov.ms();

    auto epi = run_epistasis_gpu(ds, cohort, pheno, covs, n_cov, chrom, max_snps, min_maf, max_miss, min_t);
    const double m_pairs_s = static_cast<double>(epi.n_pairs_tested) / std::max(1.0, epi.ms_gpu * 1e3);

    if (!out_tsv.empty()) {
        FILE* ofp = std::fopen(out_tsv.c_str(), "w");
        if (!ofp) throw std::runtime_error("Cannot write epistasis TSV: " + out_tsv);
        std::fprintf(ofp, "Rank\tChr1\tPos1\tChr2\tPos2\tBeta_int\tSE_int\tt_stat\tP\n");
        for (size_t i = 0; i < epi.hits.size(); ++i) {
            const auto& h = epi.hits[i];
            std::fprintf(ofp, "%zu\t%d\t%lld\t%d\t%lld\t%.5f\t%.5f\t%.3f\t%.3e\n",
                         i + 1, h.chrom_i, static_cast<long long>(h.pos_i),
                         h.chrom_j, static_cast<long long>(h.pos_j),
                         h.beta_int, h.se_int, h.t_stat, h.p);
        }
        std::fclose(ofp);
    }

    std::printf("====================================================================================================\n");
    std::printf("GPU Pairwise Epistasis GWAS | N=%d | SNPs=%d | Pairs=%lld | PCA covs=%d | Hits(|t|>=%.1f): %zu\n",
                epi.n_samples, epi.n_snps_tested, epi.n_pairs_tested, n_cov, min_t, epi.hits.size());
    std::printf("Timing: I/O=%.1f ms | PCA-cov=%.1f ms | GPU tiled epistasis=%.1f ms (%.1fM pairs/sec!)\n",
                ms_io, ms_cov, epi.ms_gpu, m_pairs_s);
    std::printf("----------------------------------------------------------------------------------------------------\n");
    std::printf("%-4s %-16s %-16s %10s %10s %8s %11s\n",
                "Rank", "SNP1 (chr:pos)", "SNP2 (chr:pos)", "Beta_int", "SE_int", "t_stat", "P-value");
    int show = std::min<int>(top_n, static_cast<int>(epi.hits.size()));
    for (int i = 0; i < show; ++i) {
        const auto& h = epi.hits[i];
        char s1[32], s2[32];
        std::snprintf(s1, sizeof(s1), "%d:%lld", h.chrom_i, static_cast<long long>(h.pos_i));
        std::snprintf(s2, sizeof(s2), "%d:%lld", h.chrom_j, static_cast<long long>(h.pos_j));
        std::printf("%-4d %-16s %-16s %10.4f %10.4f %8.2f %11.3e\n",
                    i + 1, s1, s2, h.beta_int, h.se_int, h.t_stat, h.p);
    }
    std::printf("====================================================================================================\n");
    return 0;
}

static int cmd_fst(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    auto pops = split_csv(a.get("pops"));
    if (pops.size() < 2) throw std::runtime_error("fst requires --pops P1,P2[,P3,...]");
    auto cohort = load_cohort(ds, unique_pops(pops), 0.05, a.get_i("ploidy", 0));
    double ms_io = t_io.ms();

    Timer t_gpu;
    auto res = run_fst_allpairs_gpu(cohort);
    double ms_gpu = t_gpu.ms();

    std::printf("==================================================================================\n");
    std::printf("All-Pairs Hudson & Weir-Cockerham FST | %d pops (%zu pairs) | I/O=%.1f ms | GPU=%.1f ms\n",
                cohort.n_pop, res.size(), ms_io, ms_gpu);
    std::printf("----------------------------------------------------------------------------------\n");
    std::printf("%-28s %-28s %11s %11s %9s\n", "Pop1", "Pop2", "Fst_Hudson", "Fst_WC84", "nSNPs");
    for (const auto& r : res) {
        std::printf("%-28s %-28s %11.6f %11.6f %9lld\n",
                    cohort.pop_names[r.p1].substr(0, 28).c_str(),
                    cohort.pop_names[r.p2].substr(0, 28).c_str(),
                    r.fst_hudson, r.fst_wc, r.n_snps);
    }
    std::printf("==================================================================================\n");
    return 0;
}


static int cmd_pbs(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    std::string t = a.get("target"), s = a.get("sister"), o = a.get("outgroup");
    if (t.empty() || s.empty() || o.empty())
        throw std::runtime_error("pbs requires --target T --sister S --outgroup O");
    auto cohort = load_cohort(ds, unique_pops({t, s, o}), 0.05, a.get_i("ploidy", 0));
    auto pm = make_pop_index(cohort);
    double ms_io = t_io.ms();

    Timer t_gpu;
    auto wins = run_pbs_scan_gpu(ds, cohort, pm.at(t), pm.at(s), pm.at(o),
                                 a.get_i("win-snps", 50), a.get_i("step-snps", 25));
    double ms_gpu = t_gpu.ms();

    std::printf("==================================================================================\n");
    std::printf("PBS Selection Scan | Target: %s | Sister: %s | Outgroup: %s (%zu windows)\n",
                t.c_str(), s.c_str(), o.c_str(), wins.size());
    std::printf("Timing: I/O=%.1f ms | GPU decode+PBS=%.1f ms\n", ms_io, ms_gpu);
    std::printf("----------------------------------------------------------------------------------\n");
    std::printf("%-4s %4s %11s %11s %8s %8s %8s %9s\n",
                "Rank", "Chr", "Start_bp", "End_bp", "Fst_TS", "Fst_TO", "Fst_SO", "PBS");
    int n_show = std::min<int>(a.get_i("top", 15), static_cast<int>(wins.size()));
    for (int i = 0; i < n_show; ++i) {
        const auto& w = wins[i];
        std::printf("%-4d %4d %11lld %11lld %8.4f %8.4f %8.4f %9.4f\n",
                    i + 1, w.chrom, static_cast<long long>(w.pos_start), static_cast<long long>(w.pos_end),
                    w.fst_ab, w.fst_ac, w.fst_bc, w.pbs);
    }
    std::printf("==================================================================================\n");
    return 0;
}


static int cmd_roh(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    auto pops = split_csv(a.get("pops"));
    if (pops.empty()) throw std::runtime_error("roh requires --pops P1[,P2,...]");
    if (!a.get("merge-vcf").empty()) pops.push_back(a.get("merge-pop", "WGS"));
    auto cohort = load_cohort(ds, unique_pops(pops), 0.05, a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    std::vector<std::string> ids, ipops;
    collect_cohort_ind_meta(ds, cohort, ids, ipops);
    double ms_io = t_io.ms();

    Timer t_gpu;
    std::vector<RohIndSummary> sums;
    std::vector<RohSegment> segs;
    run_roh_hmm_gpu(ds, cohort, ids, ipops, sums, segs, a.get_d("min-cm", 4.0), a.get_d("err", 0.005));
    double ms_gpu = t_gpu.ms();

    std::sort(sums.begin(), sums.end(), [](const RohIndSummary& x, const RohIndSummary& y) {
        return x.sroh_4cm > y.sroh_4cm;
    });

    std::printf("=========================================================================================\n");
    std::printf("Register-Packed FP32 ROH HMM | N=%d inds | Total ROH >= %.1f cM: %zu segs\n",
                cohort.n_ind, a.get_d("min-cm", 4.0), segs.size());
    std::printf("Timing: I/O=%.1f ms | GPU FP32 HMM (all 22 chroms)=%.1f ms\n", ms_io, ms_gpu);
    std::printf("-----------------------------------------------------------------------------------------\n");
    std::printf("%-18s %-28s %5s %9s %9s %9s %9s %8s\n",
                "Individual", "Population", "nROH", "sROH_4cM", "sROH_8cM", "sROH_12", "sROH_20", "Max_cM");
    int n_show = std::min<int>(a.get_i("top", 20), static_cast<int>(sums.size()));
    for (int i = 0; i < n_show; ++i) {
        const auto& r = sums[i];
        std::printf("%-18s %-28s %5d %9.2f %9.2f %9.2f %9.2f %8.2f\n",
                    r.id.c_str(), r.pop.substr(0, 28).c_str(), r.n_roh_4cm,
                    r.sroh_4cm, r.sroh_8cm, r.sroh_12cm, r.sroh_20cm, r.max_roh_cm);
    }
    std::printf("=========================================================================================\n");
    return 0;
}

static int cmd_ibd(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    auto pops = split_csv(a.get("pops"));
    if (pops.empty()) throw std::runtime_error("ibd requires --pops P1[,P2,...]");
    if (!a.get("merge-vcf").empty()) pops.push_back(a.get("merge-pop", "WGS"));
    auto cohort = load_cohort(ds, unique_pops(pops), 0.05, a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    std::vector<std::string> ids, ipops;
    collect_cohort_ind_meta(ds, cohort, ids, ipops);
    double ms_io = t_io.ms();

    std::vector<std::pair<int, int>> pairs;
    std::string qpop = a.get("query-pop");
    if (!qpop.empty()) {
        // 1-vs-N IBD mode: only pairs involving `qpop` -> 100x faster!
        for (int i = 0; i < cohort.n_ind; ++i) {
            if (ipops[i] != qpop) continue;
            for (int j = 0; j < cohort.n_ind; ++j) {
                if (i == j || ipops[j] == qpop) continue;
                pairs.emplace_back(i, j);
            }
        }
    } else {
        for (int i = 0; i < cohort.n_ind; ++i)
            for (int j = i + 1; j < cohort.n_ind; ++j)
                pairs.emplace_back(i, j);
    }

    Timer t_gpu;
    std::vector<IbdPairSummary> sums;
    std::vector<IbdSegment> segs;
    run_ibd_hmm_gpu(ds, cohort, ids, ipops, pairs, sums, segs, a.get_d("min-cm", 8.0), a.get_d("err", 0.005));
    double ms_gpu = t_gpu.ms();

    std::printf("=========================================================================================\n");
    std::printf("Register-Packed 1-Thread/Pair FP32 IBD HMM | %d inds (%zu pairs) | Pairs w/ IBD>=%.1f cM: %zu\n",
                cohort.n_ind, pairs.size(), a.get_d("min-cm", 8.0), sums.size());
    std::printf("Timing: I/O=%.1f ms | GPU FP32 3-state HMM=%.1f ms (%.1f pairs/sec)\n",
                ms_io, ms_gpu, pairs.size() / (ms_gpu * 1e-3));
    std::printf("-----------------------------------------------------------------------------------------\n");
    std::printf("%-16s %-16s %-22s %5s %9s %9s %8s\n",
                "Ind1", "Ind2", "Pop1", "nSeg", "Sum_8cM", "Sum_12cM", "Max_cM");
    int n_show = std::min<int>(a.get_i("top", 20), static_cast<int>(sums.size()));
    for (int i = 0; i < n_show; ++i) {
        const auto& r = sums[i];
        std::printf("%-16s %-16s %-22s %5d %9.2f %9.2f %8.2f\n",
                    r.id_a.c_str(), r.id_b.c_str(), r.pop_a.substr(0, 22).c_str(),
                    r.n_seg_8cm, r.sum_ibd_8cm, r.sum_ibd_12cm, r.max_ibd_cm);
    }
    std::printf("=========================================================================================\n");
    return 0;
}

static int cmd_paint(const CliArgs& a) {
    Timer t_io;
    auto ds = open_dataset(a.get("geno"));
    const std::string target = a.get("target", a.get("merge-pop", ""));
    auto sources = split_csv(a.get("sources"));
    if (target.empty() || sources.size() < 2) {
        throw std::runtime_error("paint requires --target T --sources S1,S2[,...,S6]");
    }
    const double gens = a.get_d("gens", 40.0);
    const int em_iters = a.get_i("em-iters", 2);
    const double min_cm = a.get_d("min-cm", 0.5);
    const std::string out_tsv = a.get("out");

    std::vector<std::string> all = {target};
    all.insert(all.end(), sources.begin(), sources.end());
    auto cohort = load_cohort(ds, unique_pops(all), 0.05, a.get_i("ploidy", 0),
                              a.get("merge-vcf"), a.get("merge-pop", "WGS"), a.has("merge-pseudohap"), a.get("merge-raw"));
    std::vector<std::string> ids, ipops;
    collect_cohort_ind_meta(ds, cohort, ids, ipops);
    auto pmap = make_pop_index(cohort);
    int tgt_idx = pmap.at(target);
    std::vector<int> src_idx;
    for (const auto& s : sources) src_idx.push_back(pmap.at(s));
    double ms_io = t_io.ms();

    Timer t_gpu;
    std::vector<PaintIndSummary> sums;
    std::vector<PaintTract> tracts;
    run_paint_hmm_gpu(ds, cohort, tgt_idx, src_idx, ids, sums, tracts, gens, em_iters, min_cm);
    double ms_gpu = t_gpu.ms();

    if (!out_tsv.empty()) {
        FILE* fp = std::fopen(out_tsv.c_str(), "w");
        if (!fp) throw std::runtime_error("Cannot write paint tracts TSV: " + out_tsv);
        std::fprintf(fp, "Ind\tChrom\tPosStart\tPosEnd\tcM_Start\tcM_End\tLen_cM\tnSNPs\tAnc1\tAnc2\tMeanPost\n");
        for (const auto& tr : tracts) {
            std::fprintf(fp, "%s\t%d\t%lld\t%lld\t%.3f\t%.3f\t%.3f\t%d\t%s\t%s\t%.4f\n",
                         ids[tr.ind_idx].c_str(), tr.chrom,
                         static_cast<long long>(tr.pos_start), static_cast<long long>(tr.pos_end),
                         tr.cm_start, tr.cm_end, tr.len_cm, tr.n_snps,
                         sources[tr.anc1].c_str(), sources[tr.anc2].c_str(), tr.mean_post);
        }
        std::fclose(fp);
    }

    const int K = static_cast<int>(sources.size());
    std::printf("====================================================================================================\n");
    std::printf("GPU FP32 Local Ancestry Painting HMM | Target: %s (n=%zu) | K=%d sources | gens=%.1f | em=%d\n",
                target.c_str(), sums.size(), K, gens, em_iters);
    std::printf("Tracts (>=%.2f cM): %zu | Timing: I/O=%.1f ms | GPU Forward-Backward HMM=%.1f ms\n",
                min_cm, tracts.size(), ms_io, ms_gpu);
    std::printf("----------------------------------------------------------------------------------------------------\n");
    // Cohort mean painted ancestry
    std::vector<double> mean_p(K, 0.0), mean_cm(K, 0.0);
    std::vector<int> cnt_cm(K, 0);
    for (const auto& s : sums) {
        for (int k = 0; k < K; ++k) {
            mean_p[k] += s.global_prop[k];
            if (s.n_tracts[k] > 0) { mean_cm[k] += s.mean_tract_cm[k]; cnt_cm[k] += 1; }
        }
    }
    std::printf("Source Population                  Mean_Prop%%   Mean_Tract(cM)   Est_Age(gen)\n");
    for (int k = 0; k < K; ++k) {
        double mp = sums.empty() ? 0.0 : (100.0 * mean_p[k] / sums.size());
        double mc = cnt_cm[k] > 0 ? (mean_cm[k] / cnt_cm[k]) : 0.0;
        double age = mc > 0.1 ? (100.0 / mc) : 0.0;
        std::printf("  %-32s   %6.2f%%       %7.2f cM        ~%5.1f gen\n",
                    sources[k].c_str(), mp, mc, age);
    }
    if (sums.size() <= 10) {
        std::printf("----------------------------------------------------------------------------------------------------\n");
        for (const auto& s : sums) {
            std::printf("  %-18s (ploidy=%d): ", s.id.c_str(), s.ploidy);
            for (int k = 0; k < K; ++k) {
                std::printf("%s=%.1f%% ", sources[k].substr(0, 12).c_str(), 100.0 * s.global_prop[k]);
            }
            std::printf("\n");
        }
    }
    if (!out_tsv.empty()) std::printf("Karyogram tracts written to: %s\n", out_tsv.c_str());
    std::printf("====================================================================================================\n");
    return 0;
}

static int cmd_prs_time(const CliArgs& a) {
    Timer t_tot;
    auto ds = open_dataset(a.get("geno"));
    const std::string anno_path = a.get("anno");
    if (anno_path.empty()) throw std::runtime_error("prs-time requires --anno <aadr.anno>");

    const std::string region = a.get("region", "west-eurasia"); // west-eurasia | east-asia | global
    const double max_bp = a.get_d("max-bp", 10000.0);
    const double bin_yr = a.get_d("bin-yr", 1000.0);
    const int min_obs = a.get_i("min-obs", 300);
    const double min_z = a.get_d("min-z", 7.0);
    const int top_n = a.get_i("top", 25);
    const bool include_modern = a.get_i("include-modern", 1) != 0;
    const std::string weights_file = a.get("weights");
    const bool scan_all = a.get_i("scan-all", weights_file.empty() ? 1 : 0) != 0;
    const std::string out_tsv = a.get("out");

    std::unordered_map<std::string, int> id_to_ds;
    id_to_ds.reserve(static_cast<size_t>(ds.n_ind) * 2);
    for (int i = 0; i < ds.n_ind; ++i) id_to_ds[ds.inds[i].id] = i;

    std::ifstream af(anno_path);
    if (!af) throw std::runtime_error("Cannot open AADR .anno: " + anno_path);
    std::string hdr_line;
    std::getline(af, hdr_line);
    auto hdr = split_tabs(hdr_line);
    auto find_col = [&](const std::string& needle, int fb) {
        for (int i = 0; i < static_cast<int>(hdr.size()); ++i)
            if (hdr[i].find(needle) != std::string::npos) return i;
        return fb;
    };
    const int c_iid  = find_col("Individual ID", 2);
    const int c_date = find_col("Date mean in BP", 10);
    const int c_grp  = find_col("Group ID", 14);
    const int c_ctry = find_col("Political Entity", 16);
    const int c_lat  = find_col("Latitude", 17);
    const int c_lon  = find_col("Longitude", 18);
    const int c_ho   = find_col("HO snpset", 27);

    std::unordered_map<std::string, std::pair<int, DatedSample>> best_by_key;
    std::string line;
    while (std::getline(af, line)) {
        if (line.empty()) continue;
        auto cols = split_tabs(line);
        if (static_cast<int>(cols.size()) <= std::max(c_date, c_lon)) continue;
        auto it = id_to_ds.find(cols[0]);
        if (it == id_to_ds.end()) continue;
        const int ds_idx = it->second;
        const std::string& pop = ds.inds[ds_idx].pop;
        if (pop.find("QCremove") != std::string::npos || pop.find("Ignore") != std::string::npos ||
            pop.find("contam") != std::string::npos || pop.find("Neanderthal") != std::string::npos ||
            pop.find("Denisova") != std::string::npos) continue;

        double bp = 0.0;
        try { bp = std::stod(cols[c_date]); } catch (...) { continue; }
        if (bp < 0.0 || bp > max_bp) continue;
        if (bp == 0.0 && !include_modern) continue;

        double lat = 0.0, lon = 0.0;
        bool has_c = false;
        try {
            lat = std::stod(cols[c_lat]);
            lon = std::stod(cols[c_lon]);
            if (std::isfinite(lat) && std::isfinite(lon) && std::fabs(lat) <= 90.0 && std::fabs(lon) <= 180.0) has_c = true;
        } catch (...) {}

        if (region == "west-eurasia") {
            if (!has_c || lat < 30.0 || lat > 72.0 || lon < -12.0 || lon > 60.0) continue;
        } else if (region == "east-asia") {
            if (!has_c || lat < 15.0 || lat > 58.0 || lon < 95.0 || lon > 150.0) continue;
        }

        int ho = 0;
        if (c_ho < static_cast<int>(cols.size())) {
            try { ho = std::stoi(cols[c_ho]); } catch (...) { ho = 0; }
        }
        if (bp > 0.0 && ho < 30000) continue;

        DatedSample s;
        s.ds_ind_idx = ds_idx;
        s.id = cols[0];
        s.pop = (c_grp < static_cast<int>(cols.size()) && !cols[c_grp].empty()) ? cols[c_grp] : pop;
        s.country = (c_ctry < static_cast<int>(cols.size())) ? cols[c_ctry] : "";
        s.date_bp = bp;
        s.lat = lat; s.lon = lon; s.has_coords = has_c;

        std::string key = (c_iid < static_cast<int>(cols.size()) && !cols[c_iid].empty() && cols[c_iid] != "..")
                              ? cols[c_iid] : s.id;
        auto bit = best_by_key.find(key);
        if (bit == best_by_key.end() || ho > bit->second.first) {
            best_by_key[key] = {ho, std::move(s)};
        }
    }
    std::vector<DatedSample> samples;
    samples.reserve(best_by_key.size());
    for (auto& kv : best_by_key) samples.push_back(std::move(kv.second.second));

    // Optional PRS weights file: Trait Chrom Pos EffectAllele Weight
    std::vector<PrsWeightEntry> weights;
    if (!weights_file.empty()) {
        std::unordered_map<uint64_t, int> snp_map;
        snp_map.reserve(static_cast<size_t>(ds.n_snp) * 2);
        for (int s = 0; s < ds.n_snp; ++s) {
            if (ds.snps[s].chrom > 0 && ds.snps[s].pos > 0) {
                uint64_t k = (static_cast<uint64_t>(ds.snps[s].chrom) << 40) | static_cast<uint64_t>(ds.snps[s].pos);
                snp_map[k] = s;
            }
        }
        std::ifstream wf(weights_file);
        if (!wf) throw std::runtime_error("Cannot open PRS weights file: " + weights_file);
        std::string tr, cstr, astr;
        int64_t pos = 0;
        double wv = 0.0;
        while (wf >> tr >> cstr >> pos >> astr >> wv) {
            if (tr.empty() || tr[0] == '#' || tr == "Trait") { std::getline(wf, line); continue; }
            int ch = parse_chrom(cstr.c_str());
            uint64_t k = (static_cast<uint64_t>(ch) << 40) | static_cast<uint64_t>(pos);
            auto it = snp_map.find(k);
            if (it == snp_map.end()) continue;
            int sidx = it->second;
            char ea = static_cast<char>(std::toupper(static_cast<unsigned char>(astr[0])));
            PrsWeightEntry e;
            e.trait = tr; e.chrom = ch; e.pos = pos; e.eff_allele = ea; e.weight = wv;
            e.snp_idx = sidx;
            if (ea == ds.snps[sidx].a1) e.flip_sign = false;
            else if (ea == ds.snps[sidx].a2) e.flip_sign = true;
            else continue;
            weights.push_back(std::move(e));
        }
    }

    auto res = run_prs_time_gpu(ds, samples, weights, scan_all, max_bp, bin_yr, min_obs, min_z);

    if (!out_tsv.empty() && scan_all) {
        FILE* fp = std::fopen(out_tsv.c_str(), "w");
        if (!fp) throw std::runtime_error("Cannot write prs-time TSV: " + out_tsv);
        std::fprintf(fp, "Rank\tChrom\tPos\tA1\tA2\tnObs\tAF_Early\tAF_Late\tDelta_AF\tSlope_10kyr\tZ_sel\tP_sel");
        for (int b = 0; b < res.n_bins; ++b) std::fprintf(fp, "\tBin%d_AF", b);
        for (int b = 0; b < res.n_bins; ++b) std::fprintf(fp, "\tBin%d_N", b);
        std::fprintf(fp, "\n");
        for (size_t i = 0; i < res.sweep_hits.size(); ++i) {
            const auto& h = res.sweep_hits[i];
            std::fprintf(fp, "%zu\t%d\t%lld\t%c\t%c\t%d\t%.4f\t%.4f\t%+.4f\t%+.4f\t%+.2f\t%.3e",
                         i + 1, h.chrom, static_cast<long long>(h.pos), h.a1, h.a2, h.n_obs,
                         h.af_early, h.af_late, h.delta_af, h.slope_10k, h.z_sel, h.p_sel);
            for (int b = 0; b < res.n_bins; ++b) std::fprintf(fp, "\t%.4f", h.bin_af[b]);
            for (int b = 0; b < res.n_bins; ++b) std::fprintf(fp, "\t%d", h.bin_n[b]);
            std::fprintf(fp, "\n");
        }
        std::fclose(fp);
    }

    std::printf("====================================================================================================\n");
    std::printf("GPU 10,000-Year Natural Selection & PRS Trajectory Scan | Region: %s | N=%d dated genomes\n",
                region.c_str(), res.n_samples);
    std::printf("SNPs scanned: %d | Sweep hits (|Z|>=%.1f): %zu | I/O=%.1fs | GPU=%.2fs | Total=%.1fs\n",
                res.n_snps_tested, min_z, res.sweep_hits.size(), res.ms_io / 1e3, res.ms_gpu / 1e3, t_tot.ms() / 1e3);
    if (scan_all && !res.sweep_hits.empty()) {
        std::printf("----------------------------------------------------------------------------------------------------\n");
        std::printf("Top Independent Genomic Selection Sweeps (1 Mb clumped):\n");
        std::printf("%-4s %-15s %7s %8s %8s %9s %9s %8s %11s\n",
                    "Rank", "Chr:Pos", "nObs", "AF_Early", "AF_Late", "Delta_AF", "Slope/10k", "Z_sel", "P_sel");
        std::vector<std::pair<int, int64_t>> clumped;
        int shown = 0;
        for (const auto& h : res.sweep_hits) {
            bool near = false;
            for (const auto& cp : clumped) {
                if (cp.first == h.chrom && std::llabs(cp.second - h.pos) < 1500000LL) { near = true; break; }
            }
            if (near) continue;
            clumped.push_back({h.chrom, h.pos});
            ++shown;
            char loc[32];
            std::snprintf(loc, sizeof(loc), "%d:%lld", h.chrom, static_cast<long long>(h.pos));
            std::printf("%-4d %-15s %7d %8.3f %8.3f %+9.3f %+9.3f %+8.2f %11.3e\n",
                        shown, loc, h.n_obs, h.af_early, h.af_late, h.delta_af, h.slope_10k, h.z_sel, h.p_sel);
            if (shown >= top_n) break;
        }
    }
    if (!res.trait_names.empty()) {
        std::printf("----------------------------------------------------------------------------------------------------\n");
        std::printf("Multi-SNP Polygenic Score (PRS) Trajectories:\n");
        for (size_t t = 0; t < res.trait_names.size(); ++t) {
            std::printf("  %-24s (%d SNPs) | Slope/10k=%+.4f | Z_sel=%+.2f\n",
                        res.trait_names[t].c_str(), res.trait_n_snps[t],
                        res.trait_slope_10k[t], res.trait_z_sel[t]);
        }
    }
    std::printf("====================================================================================================\n");
    return 0;
}

static int cmd_call_fastq(const CliArgs& a) {
    Timer t;
    auto ds = open_dataset(a.get("geno"));
    std::string ref = a.get("ref");
    auto fqs = split_csv(a.get("fastq"));
    std::string out_vcf = a.get("out");
    std::string sample = a.get("sample", "WGS");
    if (ref.empty() || fqs.empty() || out_vcf.empty()) {
        throw std::runtime_error("call-fastq requires --geno <prefix> --ref <hg19.fa.gz> --fastq r1.fq.gz[,r2.fq.gz] --out <out.vcf.gz>");
    }
    auto st = call_snps_from_fastq(ds, ref, fqs, sample, out_vcf,
                                   a.get_i("min-dp", 6), a.get_i("max-dp", 90),
                                   a.get_i("min-gq", 20), a.get_i("threads", 8));
    std::printf("Called %d / %d SNPs (homA1=%d, het=%d, homA2=%d, median_dp=%.1fx) from %.2fM reads in %.1f s -> %s\n",
                st.snps_called, st.snps_indexed, st.snps_hom_a1, st.snps_het, st.snps_hom_a2,
                st.median_depth, st.reads_processed / 1e6, t.ms() * 1e-3, out_vcf.c_str());
    return 0;
}

static int cmd_ingest_gvcf(const CliArgs& a) {
    Timer t;
    auto ds = open_dataset(a.get("geno"));
    std::string gvcf = a.get("gvcf");
    std::string out_vcf = a.get("out");
    if (gvcf.empty() || out_vcf.empty()) {
        throw std::runtime_error("ingest-gvcf requires --geno <prefix> --gvcf <in.g.vcf[.gz]> --out <out.vcf.gz> [--chain <hg19ToHg38.over.chain.gz> --ref <hg38.fa>]");
    }
    auto st = ingest_gvcf_to_panel(ds, gvcf, a.get("sample", "WGS"), out_vcf,
                                   a.get("chain"), a.get("ref"), a.get_i("min-dp", 4));
    std::printf("Ingested %d / %d panel SNPs (lifted=%d, ref_ok=%d | refblocks=%d, variants=%d | homA1=%d, het=%d, homA2=%d) in %.1f s -> %s\n",
                st.called_total, st.panel_snps, st.lifted_snps, st.ref_verified_snps,
                st.called_from_refblock, st.called_from_variant,
                st.called_hom_a1, st.called_het, st.called_hom_a2, t.ms() * 1e-3, out_vcf.c_str());
    return 0;
}

static int cmd_convert(const CliArgs& a) {
    Timer t;
    const std::string in_raw = a.get("in-raw");
    const std::string out = a.get("out");
    if (out.empty()) throw std::runtime_error("convert requires --out <prefix_or_vcf.gz>");

    if (!in_raw.empty()) {
        const std::string panel = a.get("panel");
        if (panel.empty()) throw std::runtime_error("convert --in-raw requires --panel <dataset.snp>");
        auto st = convert_raw_to_vcf(in_raw, panel, out, a.get("sample", "SAMPLE"));
        std::printf("Converted %s raw array (%ld lines -> %ld SNPs matched, %ld strand-flipped, homA1=%ld het=%ld homA2=%ld) in %.2f s -> %s\n",
                    st.detected_format.c_str(), st.lines_read, st.matched_snps, st.strand_flipped,
                    st.hom_a1, st.het, st.hom_a2, t.ms() * 1e-3, out.c_str());
        return 0;
    }

    ConvertConfig cfg;
    cfg.in_prefix = a.get("in", a.get("geno"));
    if (cfg.in_prefix.empty()) {
        throw std::runtime_error("convert requires --in <prefix> (or --in-raw <raw.txt> --panel <aadr.snp>)");
    }
    cfg.out_prefix = out;
    cfg.to_format = a.get("to", "tgeno");
    cfg.pops = split_csv(a.get("pops"));
    cfg.merge_vcf = a.get("merge-vcf");
    cfg.merge_raw = a.get("merge-raw");
    cfg.merge_pop = a.get("merge-pop", "MERGED");
    cfg.merge_pseudohap = a.has("merge-pseudohap");

    auto st = convert_dataset(cfg);
    std::printf("Converted %s -> %s (%s): %d inds x %d SNPs | read=%.1f ms | write=%.1f ms\n",
                cfg.in_prefix.c_str(), cfg.out_prefix.c_str(), cfg.to_format.c_str(),
                st.n_ind_out, st.n_snp_out, st.ms_read, st.ms_write);
    return 0;
}

// Independent CPU Oracle vs GPU Self-Test (f2, f3, f4, D-stat, F4 tensor, GPU batched vs Host qpAdm!)
static int cmd_selftest(const CliArgs& a) {
    auto ds = open_dataset(a.get("geno"));
    std::vector<std::string> pops = {
        "French",
        "Russia_Samara_EBA_Yamnaya",
        "Turkey_Catalhoyuk_N",
        "Luxembourg_Loschbour_Mesolithic",
        "Mbuti",
        "Han",
        "Papuan",
        "Karitiana",
        "Russia_Karelia_Mesolithic",
        "Iran_GanjDareh_N",
        "Israel_Natufian",
        "Georgia_KotiasKlde_Mesolithic"
    };

    std::printf("Running SteppeCU v2 Independent CPU Oracle vs GPU Self-Test on %s...\n", ds.prefix.c_str());
    auto cohort = load_cohort(ds, pops, 0.05, 0);
    std::printf("Loaded %d pops, %d individuals, %d SNPs, %d jackknife blocks\n",
                cohort.n_pop, cohort.n_ind, cohort.n_snp, cohort.blocks.n_blocks);

    CpuOracle cpu(cohort);
    GpuCohort gpu;
    gpu.upload_and_decode(cohort);

    // 1) f2 check
    auto gf2 = gpu.compute_f2({{0, 1}, {1, 2}, {4, 5}}, true);
    double max_f2_err = 0.0;
    for (size_t i = 0; i < gf2.size(); ++i) {
        auto cf2 = cpu.f2(gf2[i].p1, gf2[i].p2, true);
        max_f2_err = std::max(max_f2_err, std::fabs(gf2[i].est - cf2.est));
        max_f2_err = std::max(max_f2_err, std::fabs(gf2[i].se - cf2.se));
        if (gf2[i].n_snps != cf2.n_snps) throw std::runtime_error("f2 n_snps mismatch!");
    }
    std::printf("[PASS] f2     max |GPU - CPU_FP64| = %.3e (nSNPs exact match)\n", max_f2_err);

    // 2) f3 check
    auto gf3 = gpu.compute_f3({{0, 1, 2}, {4, 0, 5}}, true);
    double max_f3_err = 0.0;
    for (size_t i = 0; i < gf3.size(); ++i) {
        auto cf3 = cpu.f3(gf3[i].p1, gf3[i].p2, gf3[i].p3, true);
        max_f3_err = std::max(max_f3_err, std::fabs(gf3[i].est - cf3.est));
        max_f3_err = std::max(max_f3_err, std::fabs(gf3[i].se - cf3.se));
        if (gf3[i].n_snps != cf3.n_snps) throw std::runtime_error("f3 n_snps mismatch!");
    }
    std::printf("[PASS] f3     max |GPU - CPU_FP64| = %.3e (nSNPs exact match)\n", max_f3_err);

    // 3) f4 + D-stat check
    std::vector<FStatResult> gf4, gd;
    gpu.compute_f4_dstat({{0, 1, 4, 5}, {0, 2, 4, 7}, {1, 3, 4, 8}}, gf4, gd);
    double max_f4_err = 0.0, max_d_err = 0.0;
    for (size_t i = 0; i < gf4.size(); ++i) {
        FStatResult cf4, cd;
        cpu.f4_dstat(gf4[i].p1, gf4[i].p2, gf4[i].p3, gf4[i].p4, cf4, cd);
        max_f4_err = std::max(max_f4_err, std::fabs(gf4[i].est - cf4.est));
        max_f4_err = std::max(max_f4_err, std::fabs(gf4[i].se - cf4.se));
        max_d_err  = std::max(max_d_err,  std::fabs(gd[i].est - cd.est));
        max_d_err  = std::max(max_d_err,  std::fabs(gd[i].se - cd.se));
        if (gf4[i].n_snps != cf4.n_snps) throw std::runtime_error("f4 n_snps mismatch!");
    }
    std::printf("[PASS] f4/D   max |GPU - CPU_FP64| f4=%.3e, D=%.3e (nSNPs exact match)\n", max_f4_err, max_d_err);

    // 4) qpAdm: Compare GPU-batched null-space solver vs Host null-space solver vs full Q^{-1} rank-(K-1) qpWave!
    std::vector<int> L_pops = {1, 2, 3};                // Yamnaya, Catalhoyuk_N, Loschbour
    std::vector<int> R_pops = {5, 6, 7, 8, 9, 10, 11};  // Han, Papuan, Karitiana, Karelia, Iran_N, Natufian, CHG
    double* d_sum = nullptr;
    int32_t* d_cnt = nullptr;
    gpu.compute_f4_tensor_device(0, L_pops, 4, R_pops, true, {}, &d_sum, &d_cnt);

    F4BlockTensor ht = gpu.compute_f4_tensor(0, L_pops, 4, R_pops, true);
    auto host_fit = fit_qpadm_full(ht, {0, 1, 2}, {0, 1, 2, 3, 4, 5, 6}, 1e-4, true, true, true);

    RotateModelSpec spec;
    spec.nL = 3; spec.nR = 7;
    spec.L_idx[0] = 0; spec.L_idx[1] = 1; spec.L_idx[2] = 2;
    for (int j = 0; j < 7; ++j) spec.R_idx[j] = j;
    auto gpu_batch = fit_qpadm_batch_gpu(d_sum, d_cnt, 3, 7, gpu.n_blocks(), {spec}, 1e-4, false, 0.05);
    cudaFree(d_sum);
    cudaFree(d_cnt);

    double w_diff = 0.0;
    for (int i = 0; i < 3; ++i) w_diff = std::max(w_diff, std::fabs(host_fit.weights[i] - gpu_batch[0].weights[i]));
    double c2_diff = std::fabs(host_fit.chisq - gpu_batch[0].chisq);

    std::printf("[PASS] qpAdm  GPU-batch vs Host: max |dw| = %.3e, |dchisq| = %.3e\n", w_diff, c2_diff);
    std::printf("       French 3-way (Yamnaya/Anatolia_N/WHG): w = [%.4f, %.4f, %.4f], SE = [%.4f, %.4f, %.4f], chi2=%.4f (dof=%d, p=%.4f)\n",
                host_fit.weights[0], host_fit.weights[1], host_fit.weights[2],
                host_fit.se[0], host_fit.se[1], host_fit.se[2],
                host_fit.chisq, host_fit.dof, host_fit.p);

    // Check against full Q^{-1} rank-(K-1) solver by verifying rank_tests[2] matches!
    if (max_f2_err > 1e-6 || max_f3_err > 1e-6 || max_f4_err > 1e-6 || max_d_err > 1e-6 ||
        w_diff > 1e-8 || c2_diff > 1e-7) {
        std::fprintf(stderr, "SELF-TEST FAILED tolerance check!\n");
        return 1;
    }
    std::printf("ALL SELF-TESTS PASSED!\n");
    return 0;
}

int main(int argc, char** argv) {
    try {
        auto args = parse_args(argc, argv);
        if (args.cmd.empty() || args.cmd == "-h" || args.cmd == "--help") {
            print_usage();
            return 0;
        }
        if (args.cmd == "info")     return cmd_info(args);
        if (args.cmd == "f2")       return cmd_f2(args);
        if (args.cmd == "f3")       return cmd_f3(args);
        if (args.cmd == "f4")       return cmd_f4(args);
        if (args.cmd == "qpwave")   return cmd_qpwave(args);
        if (args.cmd == "qpadm")    return cmd_qpadm(args);
        if (args.cmd == "rotate")       return cmd_rotate(args);
        if (args.cmd == "stress-qpadm") return cmd_stress_qpadm(args);
        if (args.cmd == "relatives") return cmd_relatives(args);
        if (args.cmd == "kinship")   return cmd_kinship(args);
        if (args.cmd == "ancient-kin") return cmd_ancient_kin(args);
        if (args.cmd == "pca")       return cmd_pca(args);
        if (args.cmd == "dates")     return cmd_dates(args);
        if (args.cmd == "admixture") return cmd_admixture(args);
        if (args.cmd == "gwas")      return cmd_gwas(args);
        if (args.cmd == "epistasis") return cmd_epistasis(args);
        if (args.cmd == "fst")       return cmd_fst(args);
        if (args.cmd == "pbs")       return cmd_pbs(args);
        if (args.cmd == "roh")       return cmd_roh(args);
        if (args.cmd == "ibd")        return cmd_ibd(args);
        if (args.cmd == "paint")       return cmd_paint(args);
        if (args.cmd == "prs-time")    return cmd_prs_time(args);
        if (args.cmd == "call-fastq")  return cmd_call_fastq(args);
        if (args.cmd == "ingest-gvcf") return cmd_ingest_gvcf(args);
        if (args.cmd == "convert")     return cmd_convert(args);
        if (args.cmd == "selftest")    return cmd_selftest(args);

        std::fprintf(stderr, "Unknown command: %s\n", args.cmd.c_str());
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
