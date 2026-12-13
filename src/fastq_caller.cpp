#include "fastq_caller.hpp"
#include "common.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>
#include <zlib.h>

namespace steppe {

namespace {

constexpr int kKmerLen = 31;
constexpr uint64_t kKmerMask = (1ULL << (2 * kKmerLen)) - 1ULL; // 62-bit mask

// Base -> 2-bit encoding: A=0, C=1, G=2, T=3, invalid=255
static inline uint8_t base_to_2bit(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return 255;
    }
}

static inline uint64_t revcomp_kmer(uint64_t k) {
    uint64_t rc = 0;
    for (int i = 0; i < kKmerLen; ++i) {
        rc = (rc << 2) | ((k & 3ULL) ^ 3ULL);
        k >>= 2;
    }
    return rc;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Flat open-addressed hash table + dynamically sized Bloom filter for 31-mer -> (snp_idx, allele)
// Scales smoothly from 584K AADR SNPs (4 MB L3-resident) up to 10M+ sites (ClinVar + GWAS + AADR 2M)!
struct KmerIndex {
    size_t bloom_bits = 1ULL << 25;
    size_t bloom_mask = (1ULL << 25) - 1;
    std::vector<uint64_t> bloom;

    size_t cap = 0;
    size_t mask = 0;
    std::vector<uint64_t> keys; // ~0ULL = empty
    std::vector<uint32_t> vals; // (snp_idx << 1) | allele_bit (0=a1, 1=a2); 0xFFFFFFFF = collision/disabled

    void init(size_t expected_entries) {
        bloom_bits = 1ULL << 25; // 4 MB min (L3-resident for 584K AADR)
        while (bloom_bits < expected_entries * 16ULL) bloom_bits <<= 1;
        bloom_mask = bloom_bits - 1;
        bloom.assign(bloom_bits >> 6, 0ULL);
        cap = 1;
        while (cap < expected_entries * 3) cap <<= 1;
        mask = cap - 1;
        keys.assign(cap, ~0ULL);
        vals.assign(cap, 0xFFFFFFFFu);
    }

    inline void bloom_add(uint64_t h1, uint64_t h2) {
        size_t b1 = h1 & bloom_mask;
        size_t b2 = h2 & bloom_mask;
        bloom[b1 >> 6] |= (1ULL << (b1 & 63));
        bloom[b2 >> 6] |= (1ULL << (b2 & 63));
    }

    inline bool bloom_test(uint64_t h1, uint64_t h2) const {
        size_t b1 = h1 & bloom_mask;
        size_t b2 = h2 & bloom_mask;
        return ((bloom[b1 >> 6] >> (b1 & 63)) & 1ULL) &&
               ((bloom[b2 >> 6] >> (b2 & 63)) & 1ULL);
    }

    // Insert canonical k-mer; if already present, mark as colliding (disabled!)
    bool insert(uint64_t canon_kmer, uint32_t val) {
        uint64_t h1 = mix64(canon_kmer);
        uint64_t h2 = mix64(canon_kmer ^ 0x9e3779b97f4a7c15ULL);
        size_t slot = h1 & mask;
        while (keys[slot] != ~0ULL) {
            if (keys[slot] == canon_kmer) {
                vals[slot] = 0xFFFFFFFFu; // collision -> disable this k-mer
                return false;
            }
            slot = (slot + 1) & mask;
        }
        keys[slot] = canon_kmer;
        vals[slot] = val;
        bloom_add(h1, h2);
        return true;
    }

    inline uint32_t lookup(uint64_t canon_kmer) const {
        uint64_t h1 = mix64(canon_kmer);
        uint64_t h2 = mix64(canon_kmer ^ 0x9e3779b97f4a7c15ULL);
        if (!bloom_test(h1, h2)) return 0xFFFFFFFFu;
        size_t slot = h1 & mask;
        while (keys[slot] != ~0ULL) {
            if (keys[slot] == canon_kmer) return vals[slot];
            slot = (slot + 1) & mask;
        }
        return 0xFFFFFFFFu;
    }
};

// Stream reference FASTA (.fa or .fa.gz), extract 31-mer probes for all SNPs on chroms 1..25!
static int build_aadr_kmer_index(const DatasetIndex& ds,
                                 const std::string& ref_fasta_path,
                                 KmerIndex& idx,
                                 std::vector<uint8_t>& snp_indexed_flag) {
    const int M = ds.n_snp;
    snp_indexed_flag.assign(M, 0);

    // Group SNPs by chrom (1..25)
    std::vector<std::vector<int>> chr_snps(26);
    for (int s = 0; s < M; ++s) {
        int c = ds.snps[s].chrom;
        if (c >= 1 && c <= 25 && ds.snps[s].pos > 16) chr_snps[c].push_back(s);
    }

    idx.init(static_cast<size_t>(M) * 2);

    gzFile gz = gzopen(ref_fasta_path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open reference FASTA: " + ref_fasta_path);
    gzbuffer(gz, 4 << 20);

    std::vector<char> line(1 << 16);
    std::string seq;
    seq.reserve(260000000); // chr1 ~ 250 Mb
    int cur_chr = 0;
    int indexed_snps = 0;
    int ref_matched = 0;

    auto process_chrom = [&]() {
        if (cur_chr < 1 || cur_chr > 25 || seq.empty() || chr_snps[cur_chr].empty()) return;
        const int64_t clen = static_cast<int64_t>(seq.size());
        constexpr int half = kKmerLen / 2; // 15

        for (int s : chr_snps[cur_chr]) {
            const int64_t pos0 = ds.snps[s].pos - 1; // 0-based
            if (pos0 < half || pos0 + half >= clen) continue;

            const char ref_b = static_cast<char>(std::toupper(static_cast<unsigned char>(seq[pos0])));
            const char a1 = ds.snps[s].a1;
            const char a2 = ds.snps[s].a2;
            const uint8_t b1 = base_to_2bit(a1);
            const uint8_t b2 = base_to_2bit(a2);
            if (b1 == 255 || b2 == 255 || b1 == b2) continue;

            // Verify reference base matches a1 or a2 (ensures GRCh37 coordinate alignment!)
            if (ref_b != a1 && ref_b != a2) continue;
            ++ref_matched;

            // Encode 15 bp left flank and 15 bp right flank
            uint64_t k_base = 0;
            bool ok = true;
            for (int off = -half; off <= half; ++off) {
                uint8_t b = (off == 0) ? 0u : base_to_2bit(seq[pos0 + off]);
                if (b == 255) { ok = false; break; }
                k_base = (k_base << 2) | static_cast<uint64_t>(b);
            }
            if (!ok) continue;

            // Insert center allele at bit position 2*half = 30
            const uint64_t k1 = k_base | (static_cast<uint64_t>(b1) << (2 * half));
            const uint64_t k2 = k_base | (static_cast<uint64_t>(b2) << (2 * half));
            const uint64_t c1 = std::min(k1, revcomp_kmer(k1));
            const uint64_t c2 = std::min(k2, revcomp_kmer(k2));
            if (c1 == c2) continue; // palindromic collision

            bool ok1 = idx.insert(c1, (static_cast<uint32_t>(s) << 1) | 0u);
            bool ok2 = idx.insert(c2, (static_cast<uint32_t>(s) << 1) | 1u);
            if (ok1 && ok2) {
                snp_indexed_flag[s] = 1;
                ++indexed_snps;
            }
        }
    };

    while (gzgets(gz, line.data(), static_cast<int>(line.size()))) {
        if (line[0] == '>') {
            process_chrom();
            seq.clear();
            // Parse contig name up to first whitespace (ignore alt/random/unplaced contigs like chr1_gl000191)
            char name[256] = {};
            std::sscanf(line.data() + 1, "%255s", name);
            // Reject contigs with '_' or '.' (alt/unplaced scaffolds)
            if (std::strchr(name, '_') || std::strchr(name, '.')) {
                cur_chr = 0;
            } else {
                cur_chr = parse_chrom(name);
            }
        } else if (cur_chr >= 1 && cur_chr <= 25) {
            size_t len = std::strlen(line.data());
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) --len;
            seq.append(line.data(), len);
        }
    }
    process_chrom();
    gzclose(gz);

    std::fprintf(stderr, "[call-fastq] Indexed %d / %d SNPs from %s (ref-base matched: %d)\n",
                 indexed_snps, M, ref_fasta_path.c_str(), ref_matched);
    return indexed_snps;
}

// Scan one read sequence (and quality string) with rolling 62-bit forward & revcomp 31-mers!
// Requires base Phred quality >= 20 ('5' in Phred+33) at the center SNP base for clean calls!
static inline void scan_read_31mers(const char* seq, const char* qual, int len,
                                    const KmerIndex& idx,
                                    std::atomic<uint32_t>* counts) {
    if (len < kKmerLen) return;
    constexpr int half = kKmerLen / 2;
    uint64_t fwd = 0, rev = 0;
    int valid_run = 0;

    for (int i = 0; i < len; ++i) {
        const uint8_t b = base_to_2bit(seq[i]);
        if (b == 255) {
            valid_run = 0;
            fwd = 0;
            rev = 0;
            continue;
        }
        fwd = ((fwd << 2) | static_cast<uint64_t>(b)) & kKmerMask;
        rev = (rev >> 2) | (static_cast<uint64_t>(b ^ 3u) << (2 * (kKmerLen - 1)));
        ++valid_run;
        if (valid_run >= kKmerLen) {
            const uint64_t canon = (fwd < rev) ? fwd : rev;
            const uint32_t hit = idx.lookup(canon);
            if (hit != 0xFFFFFFFFu) {
                // Check center base Phred quality >= 20 (ASCII 53)
                const int center = i - half;
                if (!qual || qual[center] >= '5') {
                    counts[hit].fetch_add(1u, std::memory_order_relaxed);
                }
            }
        }
    }
}

// Stream a FASTQ file (plain, gzipped, or FIFO pipe!) with a dedicated reader + N worker threads
static void process_fastq_stream(const std::string& path,
                                 const KmerIndex& idx,
                                 std::atomic<uint32_t>* counts,
                                 std::atomic<long long>& total_reads,
                                 std::atomic<long long>& total_bases,
                                 int n_workers) {
    // Use popen("pigz -dc ...") for .gz files for 4x faster parallel decompression, or fopen for plain/FIFO!
    FILE* fp = nullptr;
    bool is_pipe = false;
    auto ends_with = [](const std::string& s, const std::string& suf) {
        return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };
    if (path == "-") {
        fp = stdin;
    } else if (ends_with(path, ".gz")) {
        std::string cmd = "pigz -dc '" + path + "'";
        fp = ::popen(cmd.c_str(), "r");
        is_pipe = true;
    } else {
        fp = std::fopen(path.c_str(), "rb");
    }
    if (!fp) throw std::runtime_error("Cannot open FASTQ stream: " + path);

    std::vector<char> io_buf(4 << 20);
    std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

    // Bounded batch queue of FASTQ read chunks (each chunk = 16,384 reads)
    struct ReadBatch {
        std::vector<std::string> seqs;
        std::vector<std::string> quals;
    };

    std::mutex q_mtx;
    std::vector<ReadBatch*> queue;
    bool done_reading = false;

    auto worker_fn = [&]() {
        while (true) {
            ReadBatch* batch = nullptr;
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                if (!queue.empty()) {
                    batch = queue.back();
                    queue.pop_back();
                } else if (done_reading) {
                    return;
                }
            }
            if (!batch) {
                std::this_thread::yield();
                continue;
            }
            long long lb = 0;
            const size_t nr = batch->seqs.size();
            for (size_t i = 0; i < nr; ++i) {
                const int len = static_cast<int>(batch->seqs[i].size());
                lb += len;
                const char* qptr = (batch->quals[i].size() == batch->seqs[i].size())
                                       ? batch->quals[i].c_str()
                                       : nullptr;
                scan_read_31mers(batch->seqs[i].c_str(), qptr, len, idx, counts);
            }
            total_reads.fetch_add(static_cast<long long>(nr), std::memory_order_relaxed);
            total_bases.fetch_add(lb, std::memory_order_relaxed);
            delete batch;
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (int t = 0; t < n_workers; ++t) workers.emplace_back(worker_fn);

    char l_hdr[1024], l_seq[4096], l_plus[1024], l_qual[4096];
    constexpr size_t kBatchReads = 16384;
    ReadBatch* cur = new ReadBatch();
    cur->seqs.reserve(kBatchReads);
    cur->quals.reserve(kBatchReads);

    Timer t_prog;
    long long local_reads = 0;
    while (std::fgets(l_hdr, sizeof(l_hdr), fp)) {
        if (!std::fgets(l_seq, sizeof(l_seq), fp)) break;
        if (!std::fgets(l_plus, sizeof(l_plus), fp)) break;
        if (!std::fgets(l_qual, sizeof(l_qual), fp)) break;

        size_t sl = std::strlen(l_seq);
        while (sl > 0 && (l_seq[sl - 1] == '\n' || l_seq[sl - 1] == '\r')) --sl;
        size_t ql = std::strlen(l_qual);
        while (ql > 0 && (l_qual[ql - 1] == '\n' || l_qual[ql - 1] == '\r')) --ql;

        cur->seqs.emplace_back(l_seq, sl);
        cur->quals.emplace_back(l_qual, ql);
        ++local_reads;

        if (cur->seqs.size() >= kBatchReads) {
            while (true) {
                std::lock_guard<std::mutex> lk(q_mtx);
                if (queue.size() < static_cast<size_t>(n_workers * 3)) {
                    queue.push_back(cur);
                    break;
                }
            }
            cur = new ReadBatch();
            cur->seqs.reserve(kBatchReads);
            cur->quals.reserve(kBatchReads);

            if (local_reads % 20000000 == 0) {
                double sec = t_prog.ms() * 1e-3;
                long long rb = total_bases.load(std::memory_order_relaxed);
                std::fprintf(stderr, "[call-fastq] %s: %.1fM reads (%.1f Gb, %.2fx raw cov) in %.1fs\n",
                             path.c_str(), local_reads / 1e6, rb / 1e9, rb / 3.0e9, sec);
            }
        }
    }
    if (!cur->seqs.empty()) {
        std::lock_guard<std::mutex> lk(q_mtx);
        queue.push_back(cur);
    } else {
        delete cur;
    }

    {
        std::lock_guard<std::mutex> lk(q_mtx);
        done_reading = true;
    }
    for (auto& th : workers) th.join();

    if (is_pipe) ::pclose(fp);
    else if (fp != stdin) std::fclose(fp);
}

} // namespace

FastqCallStats call_snps_from_fastq(const DatasetIndex& ds,
                                    const std::string& ref_fasta_path,
                                    const std::vector<std::string>& fastq_paths,
                                    const std::string& sample_name,
                                    const std::string& out_vcf_gz,
                                    int min_dp,
                                    int max_dp,
                                    int min_gq,
                                    int n_threads) {
    FastqCallStats st;
    st.snps_in_panel = ds.n_snp;

    KmerIndex idx;
    std::vector<uint8_t> indexed_flag;
    st.snps_indexed = build_aadr_kmer_index(ds, ref_fasta_path, idx, indexed_flag);

    std::vector<std::atomic<uint32_t>> counts(static_cast<size_t>(ds.n_snp) * 2);
    for (auto& c : counts) c.store(0u, std::memory_order_relaxed);

    std::atomic<long long> total_reads{0}, total_bases{0};

    // Launch each FASTQ stream concurrently (e.g., R1 and R2 streams in parallel!)
    const int n_files = static_cast<int>(fastq_paths.size());
    const int workers_per_file = std::max(1, n_threads / std::max(1, n_files));
    std::vector<std::thread> file_threads;
    for (const auto& fpath : fastq_paths) {
        file_threads.emplace_back([&, fpath]() {
            process_fastq_stream(fpath, idx, counts.data(), total_reads, total_bases, workers_per_file);
        });
    }
    for (auto& t : file_threads) t.join();

    st.reads_processed = total_reads.load();
    st.bases_processed = total_bases.load();

    // Compute depth distribution across indexed autosomal SNPs to auto-guard against repeats!
    std::vector<int> depths;
    depths.reserve(st.snps_indexed);
    double sum_dp = 0.0;
    for (int s = 0; s < ds.n_snp; ++s) {
        if (!indexed_flag[s]) continue;
        int dp = static_cast<int>(counts[s * 2].load() + counts[s * 2 + 1].load());
        if (dp > 0) { depths.push_back(dp); sum_dp += dp; }
    }
    if (!depths.empty()) {
        std::nth_element(depths.begin(), depths.begin() + depths.size() / 2, depths.end());
        st.median_depth = static_cast<double>(depths[depths.size() / 2]);
        st.mean_depth = sum_dp / static_cast<double>(depths.size());
    }
    // Dynamic repeat-cap: min(max_dp, max(30, 3 * median_depth))
    const int eff_max_dp = (st.median_depth > 3.0)
        ? std::min(max_dp, std::max(30, static_cast<int>(std::round(3.0 * st.median_depth))))
        : max_dp;

    // Bayesian diploid genotype caller -> write clean .vcf.gz!
    // In VCF: REF = a1, ALT = a2 -> 0/0 = hom a1, 0/1 = het, 1/1 = hom a2!
    gzFile out = gzopen(out_vcf_gz.c_str(), "wb6");
    if (!out) throw std::runtime_error("Cannot write output VCF.gz: " + out_vcf_gz);
    gzbuffer(out, 1 << 20);

    gzprintf(out, "##fileformat=VCFv4.2\n");
    gzprintf(out, "##source=SteppeCU-v2_call-fastq_31mer\n");
    gzprintf(out, "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
    gzprintf(out, "##FORMAT=<ID=AD,Number=R,Type=Integer,Description=\"Allelic depths (a1,a2)\">\n");
    gzprintf(out, "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Total depth\">\n");
    gzprintf(out, "##FORMAT=<ID=GQ,Number=1,Type=Integer,Description=\"Genotype Quality\">\n");
    gzprintf(out, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t%s\n", sample_name.c_str());

    constexpr double eps = 0.01;
    const double log_ok = std::log10(1.0 - eps);
    const double log_err = std::log10(eps / 3.0);
    const double log_half = std::log10(0.5);

    for (int s = 0; s < ds.n_snp; ++s) {
        if (!indexed_flag[s]) continue;
        const int c1 = static_cast<int>(counts[s * 2 + 0].load()); // count of a1 (REF)
        const int c2 = static_cast<int>(counts[s * 2 + 1].load()); // count of a2 (ALT)
        const int dp = c1 + c2;
        if (dp < min_dp || dp > eff_max_dp) continue;

        // Log10 likelihoods of the 3 diploid genotypes: 0/0 (hom a1), 0/1 (het), 1/1 (hom a2)
        const double ll00 = c1 * log_ok + c2 * log_err;
        const double ll01 = dp * log_half;
        const double ll11 = c1 * log_err + c2 * log_ok;

        double lls[3] = {ll00, ll01, ll11};
        int best = 0;
        if (lls[1] > lls[best]) best = 1;
        if (lls[2] > lls[best]) best = 2;

        // Second-best likelihood -> Phred GQ = 10 * (best - second_best)
        double second = -1e300;
        for (int g = 0; g < 3; ++g) if (g != best && lls[g] > second) second = lls[g];
        int gq = static_cast<int>(std::round(10.0 * (lls[best] - second)));
        if (gq > 99) gq = 99;
        if (gq < min_gq) continue;

        const char* gt = (best == 0) ? "0/0" : ((best == 1) ? "0/1" : "1/1");
        if (best == 0) ++st.snps_hom_a1;
        else if (best == 1) ++st.snps_het;
        else ++st.snps_hom_a2;
        ++st.snps_called;

        const int chr = ds.snps[s].chrom;
        char cbuf[16];
        if (chr <= 22) std::snprintf(cbuf, sizeof(cbuf), "%d", chr);
        else if (chr == 23) std::strcpy(cbuf, "X");
        else if (chr == 24) std::strcpy(cbuf, "Y");
        else std::strcpy(cbuf, "MT");

        gzprintf(out, "%s\t%lld\t.\t%c\t%c\t%d\tPASS\t.\tGT:AD:DP:GQ\t%s:%d,%d:%d:%d\n",
                 cbuf, static_cast<long long>(ds.snps[s].pos),
                 ds.snps[s].a1, ds.snps[s].a2, gq, gt, c1, c2, dp, gq);
    }
    gzclose(out);

    std::fprintf(stderr,
                 "[call-fastq] DONE: %.2fM reads (%.2f Gb) | median 31-mer depth=%.1fx (repeat cap=%d)\n"
                 "[call-fastq] Called %d / %d indexed SNPs (hom_a1=%d, het=%d, hom_a2=%d) -> %s\n",
                 st.reads_processed / 1e6, st.bases_processed / 1e9, st.median_depth, eff_max_dp,
                 st.snps_called, st.snps_indexed, st.snps_hom_a1, st.snps_het, st.snps_hom_a2,
                 out_vcf_gz.c_str());
    return st;
}

} // namespace steppe
