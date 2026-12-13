#pragma once

#include "geno_io.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace steppe {

// Parse a consumer raw DNA array file (23andMe, AncestryDNA, MyHeritage, FTDNA — .txt/.csv/.gz)
// directly onto `ds.snps`, returning canonical EIGENSTRAT 2-bit individual row [bytes_per_ind].
// Auto-detects format/delimiter, handles 2-char genotypes or split allele1/allele2 columns,
// and performs unambiguous strand-flip rescue (A<->T, C<->G only for non-palindromic SNPs).
struct RawIngestStats {
    std::string detected_format;
    long lines_read = 0;
    long matched_snps = 0;
    long strand_flipped = 0;
    long skipped_ambig = 0;
    long hom_a1 = 0, het = 0, hom_a2 = 0;
};

RawIngestStats parse_raw_array_to_row(const DatasetIndex& ds,
                                      const std::string& raw_path,
                                      std::vector<uint8_t>& out_row,
                                      bool pseudohaploid = false);

// Convert a consumer raw DNA file directly to a panel-aligned .vcf.gz
RawIngestStats convert_raw_to_vcf(const std::string& raw_path,
                                  const std::string& panel_snp_path,
                                  const std::string& out_vcf_gz,
                                  const std::string& sample_id = "SAMPLE");

// Cross-format dataset converter:
// Supports EIGENSTRAT (TGENO or GENO) / PLINK (.bed/.bim/.fam) -> tgeno | geno | plink | vcf
// Optional population filter (`pops`, empty = all individuals) and live --merge-vcf / --merge-raw!
struct ConvertConfig {
    std::string in_prefix;
    std::string out_prefix;
    std::string to_format = "tgeno"; // tgeno | geno | plink | vcf
    std::vector<std::string> pops;   // empty = convert all individuals
    std::string merge_vcf;
    std::string merge_raw;
    std::string merge_pop = "MERGED";
    bool merge_pseudohap = false;
};

struct ConvertStats {
    int n_ind_out = 0;
    int n_snp_out = 0;
    double ms_read = 0.0;
    double ms_write = 0.0;
};

ConvertStats convert_dataset(const ConvertConfig& cfg);

} // namespace steppe
