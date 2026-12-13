#pragma once

#include "geno_io.hpp"

#include <string>
#include <vector>

namespace steppe {

struct FastqCallStats {
    long long reads_processed = 0;
    long long bases_processed = 0;
    int snps_in_panel = 0;
    int snps_indexed = 0;
    int snps_called = 0;
    int snps_het = 0;
    int snps_hom_a1 = 0;
    int snps_hom_a2 = 0;
    double mean_depth = 0.0;
    double median_depth = 0.0;
};

// Direct 31-mer Bloom-filtered diploid SNP caller from raw paired/single FASTQ streams (`.fq.gz`,
// `.fq`, or `-` for stdin / multiple pipes) onto an EIGENSTRAT/PLINK SNP panel using a reference
// FASTA (e.g., hg19.fa.gz for AADR GRCh37!).
// Writes a clean bgzip/gzipped diploid VCF (`out_vcf_gz`) directly usable by `--merge-vcf`!
FastqCallStats call_snps_from_fastq(const DatasetIndex& ds,
                                    const std::string& ref_fasta_path,
                                    const std::vector<std::string>& fastq_paths,
                                    const std::string& sample_name,
                                    const std::string& out_vcf_gz,
                                    int min_dp = 6,
                                    int max_dp = 85,
                                    int min_gq = 20,
                                    int n_threads = 8);

} // namespace steppe
