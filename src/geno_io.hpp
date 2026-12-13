#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace steppe {

enum class GenoFormat {
    Unknown,
    EigenstratTgeno,  // Individual-major packed 2-bit (AADR v66 TGENO)
    EigenstratGeno,   // SNP-major packed 2-bit (classic PACKEDANCESTRYMAP GENO)
    PlinkBed,         // SNP-major packed 2-bit (.bed/.bim/.fam)
    Vcf               // Standalone VCF / VCF.gz
};

struct SnpInfo {
    int chrom = 0;       // 1..22 autosomes, 23=X, 24=Y, 25=MT, 0=other
    double gpos = 0.0;   // genetic position in Morgans
    int64_t pos = 0;     // physical position (bp)
    char a1 = 'N';       // ref / allele 1 (counted by genotype code 0/1/2)
    char a2 = 'N';       // alt / allele 2
};

struct IndInfo {
    std::string id;
    char sex = 'U';
    std::string pop;
};

struct JackknifeBlocks {
    int n_blocks = 0;
    std::vector<int> block_begin; // [n_blocks] inclusive SNP index (in filtered/kept SNP space)
    std::vector<int> block_size;  // [n_blocks] number of SNPs in block
    std::vector<int> snp_to_block;// [n_snps] block id or -1 if excluded (non-autosome)
};

// Lightweight dataset index (metadata only; does NOT load genotypes into RAM!)
struct DatasetIndex {
    GenoFormat format = GenoFormat::Unknown;
    std::string prefix;
    std::string geno_path;
    std::string snp_path;
    std::string ind_path;

    int n_ind = 0;
    int n_snp = 0;
    size_t header_bytes = 0;
    size_t record_bytes = 0;

    std::vector<IndInfo> inds;
    std::vector<SnpInfo> snps;
    std::unordered_map<std::string, std::vector<int>> pop_to_inds;
};

// Loaded subset of individuals packed in canonical individual-major 2-bit format
// grouped contiguously by requested population:
//   packed[g * bytes_per_ind + (s >> 2)], MSB-first 2-bit code (0/1/2, 3=missing).
struct PackedCohort {
    int n_pop = 0;
    int n_ind = 0;
    int n_snp = 0;
    size_t bytes_per_ind = 0;

    std::vector<std::string> pop_names;
    std::vector<int> pop_offsets;        // [n_pop + 1], individual range [off[p], off[p+1])
    std::vector<int> ind_ploidy;         // [n_ind], 1 = pseudo-haploid, 2 = diploid (auto-detected)
    std::vector<uint8_t> packed;         // [n_ind * bytes_per_ind]
    std::vector<uint8_t> snp_autosome;   // [n_snp], 1 if autosome 1..22 (and kept), 0 otherwise
    JackknifeBlocks blocks;
};

// Inspect dataset metadata (.ind/.snp or .fam/.bim + .geno/.bed header) in milliseconds
DatasetIndex open_dataset(const std::string& prefix);

// Build standard ADMIXTOOLS 5 cM genetic-distance jackknife blocks (autosomes 1..22)
// Falls back to physical 5 Mb blocks if genetic positions are unavailable.
JackknifeBlocks build_jackknife_blocks(const std::vector<SnpInfo>& snps,
                                       double block_morgans = 0.05,
                                       bool autosomes_only = true,
                                       std::vector<uint8_t>* out_autosome_mask = nullptr);

// Load ONLY the individuals belonging to `requested_pops` directly into canonical 2-bit
// individual-major PackedCohort. If `merge_vcf_path` is non-empty, streams the WGS VCF/VCF.gz
// and merges its sample(s) as population `merge_pop_name` directly on the fly!
PackedCohort load_cohort(const DatasetIndex& ds,
                         const std::vector<std::string>& requested_pops,
                         double block_morgans = 0.05,
                         int force_ploidy = 0, // 0 = auto-detect per sample, 1 = pseudohap, 2 = diploid
                         const std::string& merge_vcf_path = "",
                         const std::string& merge_pop_name = "",
                         bool merge_pseudohaploid = false,
                         const std::string& merge_raw_path = "");

// Load specific dataset individual indices (in exact requested order) into canonical
// individual-major 2-bit packed bytes [ind_indices.size() * bytes_per_ind].
void load_individuals_packed(const DatasetIndex& ds,
                             const std::vector<int>& ind_indices,
                             std::vector<uint8_t>& out_packed);

// Parse chromosome string ("1".."22", "chr1", "X", "Y", "MT") -> int (1..25, 0=unknown)
int parse_chrom(const char* s);

} // namespace steppe
