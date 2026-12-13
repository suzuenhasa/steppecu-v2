#include "gvcf_ingest.hpp"
#include "common.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <zlib.h>

namespace steppe {

namespace {

static inline char upper_acgt(char c) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return (c == 'A' || c == 'C' || c == 'G' || c == 'T') ? c : 'N';
}

static inline char comp_acgt(char c) {
    switch (c) {
        case 'A': return 'T';
        case 'T': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        default: return 'N';
    }
}

struct ChainBlock {
    int64_t t_start = 0; // 0-based inclusive on source (hg19)
    int64_t t_end = 0;   // 0-based exclusive
    int64_t q_start = 0; // 0-based on target (hg38) along q_strand
    int64_t q_size = 0;
    int q_chr = 0;
    int64_t score = 0;
    bool q_neg = false;
};

struct ChainLifter {
    // Per source chromosome (1..25): blocks sorted by t_start, plus max_t_end prefix for fast search
    std::vector<std::vector<ChainBlock>> chr_blocks;

    void load(const std::string& chain_gz_path) {
        chr_blocks.assign(26, {});
        gzFile gz = gzopen(chain_gz_path.c_str(), "rb");
        if (!gz) throw std::runtime_error("Cannot open chain file: " + chain_gz_path);
        gzbuffer(gz, 1 << 20);

        char line[4096];
        bool active = false;
        int t_chr = 0, q_chr = 0;
        int64_t score = 0, t_pos = 0, q_pos = 0, q_size = 0;
        bool q_neg = false;

        while (gzgets(gz, line, sizeof(line))) {
            if (line[0] == '\n' || line[0] == '\r' || line[0] == '#') continue;
            if (std::strncmp(line, "chain ", 6) == 0) {
                char tname[128], qname[128], tstr[8], qstr[8];
                long long sc, tsz, tst, ten, qsz, qst, qen, cid;
                int n = std::sscanf(line + 6, "%lld %127s %lld %7s %lld %lld %127s %lld %7s %lld %lld %lld",
                                    &sc, tname, &tsz, tstr, &tst, &ten, qname, &qsz, qstr, &qst, &qen, &cid);
                active = false;
                if (n >= 11 && !std::strchr(tname, '_') && !std::strchr(qname, '_')) {
                    t_chr = parse_chrom(tname);
                    q_chr = parse_chrom(qname);
                    if (t_chr >= 1 && t_chr <= 25 && q_chr >= 1 && q_chr <= 25 && tstr[0] == '+') {
                        active = true;
                        score = sc;
                        t_pos = tst;
                        q_pos = qst;
                        q_size = qsz;
                        q_neg = (qstr[0] == '-');
                    }
                }
            } else if (active) {
                long long sz = 0, dt = 0, dq = 0;
                int n = std::sscanf(line, "%lld %lld %lld", &sz, &dt, &dq);
                if (n >= 1 && sz > 0) {
                    ChainBlock cb;
                    cb.t_start = t_pos;
                    cb.t_end   = t_pos + sz;
                    cb.q_start = q_pos;
                    cb.q_size  = q_size;
                    cb.q_chr   = q_chr;
                    cb.score   = score;
                    cb.q_neg   = q_neg;
                    chr_blocks[t_chr].push_back(cb);
                    if (n == 3) {
                        t_pos += sz + dt;
                        q_pos += sz + dq;
                    } else {
                        active = false;
                    }
                }
            }
        }
        gzclose(gz);

        for (int c = 1; c <= 25; ++c) {
            // Sort by (t_start asc, score desc)
            std::sort(chr_blocks[c].begin(), chr_blocks[c].end(),
                      [](const ChainBlock& a, const ChainBlock& b) {
                          return (a.t_start != b.t_start) ? (a.t_start < b.t_start) : (a.score > b.score);
                      });
        }
    }

    // Lift 1-based (t_chr, t_pos1) -> 1-based (q_chr, q_pos1, q_neg) choosing highest-scoring covering block
    bool lift(int t_chr, int64_t t_pos1, int& out_q_chr, int64_t& out_q_pos1, bool& out_neg) const {
        if (t_chr < 1 || t_chr > 25) return false;
        const auto& blks = chr_blocks[t_chr];
        if (blks.empty()) return false;
        const int64_t p0 = t_pos1 - 1;

        // Upper bound on t_start > p0, then scan backwards over overlapping candidates
        auto it = std::upper_bound(blks.begin(), blks.end(), p0,
                                   [](int64_t val, const ChainBlock& b) { return val < b.t_start; });
        int64_t best_score = -1;
        const ChainBlock* best = nullptr;
        // Scan backwards up to 64 blocks (chains rarely overlap deeply; also stop once t_start is > 20 Mb behind)
        int steps = 0;
        while (it != blks.begin() && steps < 256) {
            --it;
            ++steps;
            if (it->t_start <= p0 && p0 < it->t_end) {
                if (it->score > best_score) {
                    best_score = it->score;
                    best = &(*it);
                }
            }
            if (p0 - it->t_start > 50000000LL) break;
        }
        if (!best) return false;

        const int64_t off = p0 - best->t_start;
        const int64_t q0_strand = best->q_start + off;
        const int64_t q0_plus = best->q_neg ? (best->q_size - 1 - q0_strand) : q0_strand;
        out_q_chr = best->q_chr;
        out_q_pos1 = q0_plus + 1;
        out_neg = best->q_neg;
        return true;
    }
};

struct LiftedSite {
    int snp_idx = -1;
    int q_chr = 0;
    int64_t q_pos = 0; // 1-based position in gVCF build (GRCh38)
    char a1_q = 'N';   // AADR a1 oriented to gVCF plus strand
    char a2_q = 'N';   // AADR a2 oriented to gVCF plus strand
    char ref_q = 'N';  // Actual reference base in target FASTA at (q_chr, q_pos)
    bool flipped = false;
};

// Verify target reference base for every lifted site using target FASTA (e.g. hg38.fa)
static int verify_target_ref_bases(const std::string& fasta_path,
                                   std::vector<std::vector<LiftedSite>>& chr_sites) {
    gzFile gz = gzopen(fasta_path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open target reference FASTA: " + fasta_path);
    gzbuffer(gz, 4 << 20);

    std::vector<char> line(1 << 16);
    std::string seq;
    seq.reserve(260000000);
    int cur_chr = 0;
    int verified = 0;

    auto finish_chr = [&]() {
        if (cur_chr < 1 || cur_chr > 25 || seq.empty() || chr_sites[cur_chr].empty()) return;
        const int64_t clen = static_cast<int64_t>(seq.size());
        std::vector<LiftedSite> kept;
        kept.reserve(chr_sites[cur_chr].size());
        for (auto& st : chr_sites[cur_chr]) {
            const int64_t p0 = st.q_pos - 1;
            if (p0 < 0 || p0 >= clen) continue;
            char rb = upper_acgt(seq[p0]);
            if (rb == st.a1_q || rb == st.a2_q) {
                st.ref_q = rb;
                kept.push_back(st);
                ++verified;
            }
        }
        chr_sites[cur_chr] = std::move(kept);
    };

    while (gzgets(gz, line.data(), static_cast<int>(line.size()))) {
        if (line[0] == '>') {
            finish_chr();
            seq.clear();
            char name[256] = {};
            std::sscanf(line.data() + 1, "%255s", name);
            if (std::strchr(name, '_') || std::strchr(name, '.')) cur_chr = 0;
            else cur_chr = parse_chrom(name);
        } else if (cur_chr >= 1 && cur_chr <= 25) {
            size_t len = std::strlen(line.data());
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) --len;
            seq.append(line.data(), len);
        }
    }
    finish_chr();
    gzclose(gz);
    return verified;
}

} // namespace

GvcfIngestStats ingest_gvcf_to_panel(const DatasetIndex& ds,
                                     const std::string& gvcf_path,
                                     const std::string& sample_name,
                                     const std::string& out_vcf_gz,
                                     const std::string& chain_path,
                                     const std::string& target_fasta_path,
                                     int min_dp) {
    GvcfIngestStats st;
    st.panel_snps = ds.n_snp;

    ChainLifter lifter;
    const bool do_lift = !chain_path.empty();
    if (do_lift) {
        lifter.load(chain_path);
    }

    std::vector<std::vector<LiftedSite>> chr_sites(26);
    for (int s = 0; s < ds.n_snp; ++s) {
        const int c37 = ds.snps[s].chrom;
        if (c37 < 1 || c37 > 25) continue;
        const char a1 = upper_acgt(ds.snps[s].a1);
        const char a2 = upper_acgt(ds.snps[s].a2);
        if (a1 == 'N' || a2 == 'N' || a1 == a2) continue;

        LiftedSite ls;
        ls.snp_idx = s;
        if (do_lift) {
            if (!lifter.lift(c37, ds.snps[s].pos, ls.q_chr, ls.q_pos, ls.flipped)) continue;
            ls.a1_q = ls.flipped ? comp_acgt(a1) : a1;
            ls.a2_q = ls.flipped ? comp_acgt(a2) : a2;
        } else {
            ls.q_chr = c37;
            ls.q_pos = ds.snps[s].pos;
            ls.flipped = false;
            ls.a1_q = a1;
            ls.a2_q = a2;
        }
        chr_sites[ls.q_chr].push_back(ls);
        ++st.lifted_snps;
    }

    if (!target_fasta_path.empty()) {
        st.ref_verified_snps = verify_target_ref_bases(target_fasta_path, chr_sites);
    } else {
        st.ref_verified_snps = st.lifted_snps;
    }

    for (int c = 1; c <= 25; ++c) {
        std::sort(chr_sites[c].begin(), chr_sites[c].end(),
                  [](const LiftedSite& a, const LiftedSite& b) { return a.q_pos < b.q_pos; });
    }

    std::fprintf(stderr, "[ingest-gvcf] Lifted %d / %d SNPs (ref-verified: %d)\n",
                 st.lifted_snps, st.panel_snps, st.ref_verified_snps);

    // Per-SNP genotype call array: 0 = hom_a1 (0/0), 1 = het (0/1), 2 = hom_a2 (1/1), 255 = missing
    // Plus source tag: 0 = none, 1 = refblock, 2 = exact variant/site line (overrides refblock!)
    std::vector<uint8_t> call_gt(ds.n_snp, 255);
    std::vector<uint8_t> call_src(ds.n_snp, 0);

    // Stream gVCF (supports both plain .vcf and .vcf.gz via gzopen!)
    gzFile gz = gzopen(gvcf_path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open gVCF: " + gvcf_path);
    gzbuffer(gz, 4 << 20);

    std::vector<char> line_buf(1 << 20);
    std::vector<size_t> chr_cursor(26, 0);
    long long n_lines = 0;

    while (gzgets(gz, line_buf.data(), static_cast<int>(line_buf.size()))) {
        char* p = line_buf.data();
        if (p[0] == '#') continue;
        ++n_lines;

        // Parse columns 0..9: CHROM POS ID REF ALT QUAL FILTER INFO FORMAT SAMPLE
        char* f[10];
        int nf = 0;
        char* cur = p;
        f[nf++] = cur;
        while (*cur && nf < 10) {
            if (*cur == '\t') {
                *cur = '\0';
                f[nf++] = cur + 1;
            }
            ++cur;
        }
        if (nf < 10) continue;

        // Trim newline from sample field
        char* samp = f[9];
        for (char* q = samp; *q; ++q) {
            if (*q == '\t' || *q == '\n' || *q == '\r') { *q = '\0'; break; }
        }

        const int chr = parse_chrom(f[0]);
        if (chr < 1 || chr > 25) continue;
        const auto& sites = chr_sites[chr];
        if (sites.empty()) continue;

        // Reject LowQUAL calls (keep PASS, '.', and LowDP only if DP >= min_dp)
        const char* flt = f[6];
        if (std::strstr(flt, "LowQUAL") != nullptr || std::strstr(flt, "FAIL") != nullptr) continue;

        const int64_t pos = std::strtoll(f[1], nullptr, 10);

        // Parse GT (first subfield of SAMPLE)
        char g0 = samp[0], sep = samp[1], g1 = samp[2];
        int a0 = -1, a1 = -1;
        if ((g0 == '0' || g0 == '1') && (sep == '/' || sep == '|') && (g1 == '0' || g1 == '1')) {
            a0 = g0 - '0';
            a1 = g1 - '0';
        } else {
            continue;
        }

        // Parse DP / MinDP from FORMAT:SAMPLE or INFO to enforce min_dp
        int dp_val = min_dp; // default pass if DP field absent
        if (const char* dp_key = std::strstr(f[7], "MinDP=")) {
            dp_val = std::atoi(dp_key + 6);
        } else if (const char* dp_key2 = std::strstr(f[7], "DP=")) {
            dp_val = std::atoi(dp_key2 + 3);
        } else {
            // Check FORMAT for DP position
            const char* fmt = f[8];
            int dp_idx = -1, idx_f = 0;
            const char* fp = fmt;
            while (*fp) {
                if ((fp[0] == 'D' && fp[1] == 'P') && (fp[2] == ':' || fp[2] == '\0')) { dp_idx = idx_f; break; }
                while (*fp && *fp != ':') ++fp;
                if (*fp == ':') { ++fp; ++idx_f; }
            }
            if (dp_idx > 0) {
                const char* sp = samp;
                int k = 0;
                while (*sp && k < dp_idx) { if (*sp == ':') ++k; ++sp; }
                if (k == dp_idx && *sp >= '0' && *sp <= '9') dp_val = std::atoi(sp);
            }
        }
        if (dp_val < min_dp) continue;

        // Check INFO for END= (gVCF reference block!)
        int64_t end_pos = pos;
        const char* end_p = std::strstr(f[7], "END=");
        if (end_p && (end_p == f[7] || *(end_p - 1) == ';')) {
            end_pos = std::strtoll(end_p + 4, nullptr, 10);
        }

        const char* ref_s = f[3];
        const char* alt_s = f[4];
        const bool is_ref_only = (alt_s[0] == '.' && alt_s[1] == '\0') ||
                                 (std::strcmp(alt_s, "<NON_REF>") == 0);

        if (is_ref_only && a0 == 0 && a1 == 0 && end_pos >= pos) {
            // Advance chromosome cursor (reset if unsorted, usually strictly sorted!)
            size_t& ci = chr_cursor[chr];
            if (ci > 0 && sites[ci - 1].q_pos >= pos) {
                ci = static_cast<size_t>(std::lower_bound(sites.begin(), sites.end(), pos,
                    [](const LiftedSite& s, int64_t v) { return s.q_pos < v; }) - sites.begin());
            }
            while (ci < sites.size() && sites[ci].q_pos < pos) ++ci;
            size_t j = ci;
            while (j < sites.size() && sites[j].q_pos <= end_pos) {
                const auto& ls = sites[j];
                if (call_src[ls.snp_idx] < 2) {
                    // Homozygous GRCh38-REF at ls.q_pos!
                    char rb = ls.ref_q;
                    if (rb == 'N' && ls.q_pos == pos && ref_s[0] != '\0' && ref_s[1] == '\0') {
                        rb = upper_acgt(ref_s[0]);
                    }
                    if (rb == ls.a1_q) {
                        call_gt[ls.snp_idx] = 0; // 0/0 (hom a1)
                        call_src[ls.snp_idx] = 1;
                    } else if (rb == ls.a2_q) {
                        call_gt[ls.snp_idx] = 2; // 1/1 (hom a2)
                        call_src[ls.snp_idx] = 1;
                    }
                }
                ++j;
            }
            ci = j;
        } else if (ref_s[0] != '\0' && ref_s[1] == '\0') {
            // Single-base site (SNP or single-base ref line) -> exact position lookup!
            auto it = std::lower_bound(sites.begin(), sites.end(), pos,
                [](const LiftedSite& s, int64_t v) { return s.q_pos < v; });
            if (it != sites.end() && it->q_pos == pos) {
                const auto& ls = *it;
                char vref = upper_acgt(ref_s[0]);
                // First ALT allele (handles e.g. "C" or "C,<NON_REF>")
                char valt = 'N';
                if (alt_s[0] != '\0' && (alt_s[1] == '\0' || alt_s[1] == ',')) {
                    valt = upper_acgt(alt_s[0]);
                }

                // Map allele 0 (vref) and allele 1 (valt) to {0 = a1_q, 1 = a2_q}
                int m0 = (vref == ls.a1_q) ? 0 : ((vref == ls.a2_q) ? 1 : -1);
                int m1 = (valt == ls.a1_q) ? 0 : ((valt == ls.a2_q) ? 1 : -1);

                int c0 = (a0 == 0) ? m0 : m1;
                int c1 = (a1 == 0) ? m0 : m1;
                if (c0 >= 0 && c1 >= 0) {
                    call_gt[ls.snp_idx] = static_cast<uint8_t>(c0 + c1); // 0=hom_a1, 1=het, 2=hom_a2
                    call_src[ls.snp_idx] = 2;
                }
            }
        }
    }
    gzclose(gz);

    // Write clean GRCh37 AADR-aligned diploid .vcf.gz!
    gzFile out = gzopen(out_vcf_gz.c_str(), "wb6");
    if (!out) throw std::runtime_error("Cannot write output VCF.gz: " + out_vcf_gz);
    gzbuffer(out, 1 << 20);
    gzprintf(out, "##fileformat=VCFv4.2\n");
    gzprintf(out, "##source=SteppeCU-v2_ingest-gvcf\n");
    gzprintf(out, "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
    gzprintf(out, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t%s\n", sample_name.c_str());

    for (int s = 0; s < ds.n_snp; ++s) {
        uint8_t g = call_gt[s];
        if (g > 2) continue;
        ++st.called_total;
        if (call_src[s] == 1) ++st.called_from_refblock;
        else ++st.called_from_variant;
        if (g == 0) ++st.called_hom_a1;
        else if (g == 1) ++st.called_het;
        else ++st.called_hom_a2;

        const int chr = ds.snps[s].chrom;
        char cbuf[16];
        if (chr <= 22) std::snprintf(cbuf, sizeof(cbuf), "%d", chr);
        else if (chr == 23) std::strcpy(cbuf, "X");
        else if (chr == 24) std::strcpy(cbuf, "Y");
        else std::strcpy(cbuf, "MT");

        const char* gt_str = (g == 0) ? "0/0" : ((g == 1) ? "0/1" : "1/1");
        gzprintf(out, "%s\t%lld\t.\t%c\t%c\t.\tPASS\t.\tGT\t%s\n",
                 cbuf, static_cast<long long>(ds.snps[s].pos),
                 ds.snps[s].a1, ds.snps[s].a2, gt_str);
    }
    gzclose(out);

    std::fprintf(stderr,
                 "[ingest-gvcf] Scanned %.2fM gVCF lines -> Called %d / %d SNPs "
                 "(refblocks=%d, variants=%d | homA1=%d, het=%d, homA2=%d) -> %s\n",
                 n_lines / 1e6, st.called_total, st.ref_verified_snps,
                 st.called_from_refblock, st.called_from_variant,
                 st.called_hom_a1, st.called_het, st.called_hom_a2, out_vcf_gz.c_str());
    return st;
}

} // namespace steppe
