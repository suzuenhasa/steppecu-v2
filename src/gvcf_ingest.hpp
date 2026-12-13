#pragma once

#include "geno_io.hpp"

#include <string>

namespace steppe {

struct GvcfIngestStats {
    int panel_snps = 0;
    int lifted_snps = 0;
    int ref_verified_snps = 0;
    int called_total = 0;
    int called_from_refblock = 0;
    int called_from_variant = 0;
    int called_het = 0;
    int called_hom_a1 = 0;
    int called_hom_a2 = 0;
};

// Ingest a full-genome VCF or gVCF (with END= reference blocks, e.g. Sequencing.com / GATK / DRAGEN),
// optionally lifting panel sites via a UCSC chain file (e.g. hg19ToHg38.over.chain.gz) and verifying
// reference bases against the target FASTA (e.g. hg38.fa), outputting a clean ~5 MB panel-matched
// diploid .vcf.gz directly ready for `steppecu --merge-vcf`!
GvcfIngestStats ingest_gvcf_to_panel(const DatasetIndex& ds,
                                     const std::string& gvcf_path,
                                     const std::string& sample_name,
                                     const std::string& out_vcf_gz,
                                     const std::string& chain_path = "",
                                     const std::string& target_fasta_path = "",
                                     int min_dp = 4);

} // namespace steppe
