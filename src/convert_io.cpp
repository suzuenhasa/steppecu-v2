#include "convert_io.hpp"
#include "common.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <zlib.h>

namespace steppe {

namespace {

inline uint64_t hash64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline char comp_base(char b) {
    switch (b) {
        case 'A': return 'T';
        case 'T': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        default:  return 'N';
    }
}

inline bool is_palindromic(char a1, char a2) {
    return (a1 == 'A' && a2 == 'T') || (a1 == 'T' && a2 == 'A') ||
           (a1 == 'C' && a2 == 'G') || (a1 == 'G' && a2 == 'C');
}

inline char up_base(char c) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (c == 'A' || c == 'C' || c == 'G' || c == 'T') return c;
    return 'N';
}

static std::string strip_quotes(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == '"' || s[a] == ' ' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == '"' || s[b - 1] == ' ' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static std::vector<std::string> split_delim(const std::string& line, char delim) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t pos = line.find(delim, start);
        if (pos == std::string::npos) {
            out.push_back(strip_quotes(line.substr(start)));
            break;
        }
        out.push_back(strip_quotes(line.substr(start, pos - start)));
        start = pos + 1;
    }
    return out;
}

struct PanelIndex {
    std::vector<uint64_t> keys;
    std::vector<int> vals;
    size_t mask = 0;

    void build(const std::vector<SnpInfo>& snps) {
        const size_t M = snps.size();
        size_t cap = 1;
        while (cap < M * 2) cap <<= 1;
        keys.assign(cap, ~0ULL);
        vals.assign(cap, -1);
        mask = cap - 1;
        for (size_t s = 0; s < M; ++s) {
            if (snps[s].chrom <= 0 || snps[s].pos <= 0) continue;
            uint64_t k = (static_cast<uint64_t>(snps[s].chrom) << 40) | static_cast<uint64_t>(snps[s].pos);
            size_t slot = hash64(k) & mask;
            while (keys[slot] != ~0ULL && keys[slot] != k) slot = (slot + 1) & mask;
            if (keys[slot] == ~0ULL) {
                keys[slot] = k;
                vals[slot] = static_cast<int>(s);
            }
        }
    }

    int find(int chr, int64_t pos) const {
        if (chr <= 0 || pos <= 0) return -1;
        uint64_t k = (static_cast<uint64_t>(chr) << 40) | static_cast<uint64_t>(pos);
        size_t slot = hash64(k) & mask;
        while (keys[slot] != ~0ULL) {
            if (keys[slot] == k) return vals[slot];
            slot = (slot + 1) & mask;
        }
        return -1;
    }
};

// Map two observed bases (b1, b2) against panel (a1, a2) -> EIGENSTRAT count of a1 in {0,1,2} or 3 (missing)
static uint8_t match_alleles(char b1, char b2, char a1, char a2,
                             bool pseudohaploid, uint64_t seed,
                             bool* did_flip, bool* was_ambig) {
    *did_flip = false;
    *was_ambig = false;
    if (b1 == 'N' || b2 == 'N' || a1 == 'N' || a2 == 'N') return 3u;

    auto score = [&](char x1, char x2) -> int {
        if ((x1 == a1 || x1 == a2) && (x2 == a1 || x2 == a2)) {
            return (x1 == a1 ? 1 : 0) + (x2 == a1 ? 1 : 0);
        }
        return -1;
    };

    int cnt = score(b1, b2);
    if (cnt < 0) {
        if (is_palindromic(a1, a2)) {
            *was_ambig = true;
            return 3u;
        }
        cnt = score(comp_base(b1), comp_base(b2));
        if (cnt >= 0) *did_flip = true;
    }
    if (cnt < 0) return 3u;

    if (pseudohaploid && cnt == 1) {
        return (hash64(seed) & 1ULL) ? 2u : 0u;
    }
    return static_cast<uint8_t>(cnt);
}

static void write_eigenstrat_snp_ind(const DatasetIndex& ds,
                                     const std::vector<IndInfo>& out_inds,
                                     const std::string& out_prefix) {
    // Write .snp
    {
        FILE* fp = std::fopen((out_prefix + ".snp").c_str(), "w");
        if (!fp) throw std::runtime_error("Cannot write .snp: " + out_prefix + ".snp");
        for (int s = 0; s < ds.n_snp; ++s) {
            const auto& si = ds.snps[s];
            std::fprintf(fp, "snp_%d\t%d\t%.6f\t%lld\t%c\t%c\n",
                         s + 1, si.chrom, si.gpos, static_cast<long long>(si.pos), si.a1, si.a2);
        }
        std::fclose(fp);
    }
    // Write .ind
    {
        FILE* fp = std::fopen((out_prefix + ".ind").c_str(), "w");
        if (!fp) throw std::runtime_error("Cannot write .ind: " + out_prefix + ".ind");
        for (const auto& ind : out_inds) {
            std::fprintf(fp, "%s\t%c\t%s\n", ind.id.c_str(), ind.sex, ind.pop.c_str());
        }
        std::fclose(fp);
    }
}

} // namespace

RawIngestStats parse_raw_array_to_row(const DatasetIndex& ds,
                                      const std::string& raw_path,
                                      std::vector<uint8_t>& out_row,
                                      bool pseudohaploid) {
    PanelIndex pidx;
    pidx.build(ds.snps);

    const size_t bpr = static_cast<size_t>((ds.n_snp + 3) / 4);
    out_row.assign(bpr, 0xFF);

    gzFile gz = gzopen(raw_path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open raw DNA file: " + raw_path);
    gzbuffer(gz, 1 << 20);

    RawIngestStats st;
    char delim = '\t';
    bool format_locked = false;
    bool two_allele_cols = false; // AncestryDNA has 5 cols: rsid, chr, pos, a1, a2

    std::vector<char> buf(65536);
    while (gzgets(gz, buf.data(), static_cast<int>(buf.size()))) {
        const char* p = buf.data();
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0' || *p == '\n' || *p == '\r' || *p == '#') {
            if (std::strstr(p, "23andMe")) st.detected_format = "23andMe";
            else if (std::strstr(p, "AncestryDNA")) st.detected_format = "AncestryDNA";
            else if (std::strstr(p, "MyHeritage")) st.detected_format = "MyHeritage";
            continue;
        }
        std::string line(p);
        // Header line detection
        if (!format_locked) {
            bool has_tab = (line.find('\t') != std::string::npos);
            bool has_comma = (line.find(',') != std::string::npos);
            delim = has_tab ? '\t' : (has_comma ? ',' : '\t');
            auto cols = split_delim(line, delim);
            std::string c0 = cols.empty() ? "" : cols[0];
            for (char& ch : c0) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (c0 == "rsid" || c0 == "name" || c0 == "snp") {
                if (cols.size() >= 5) {
                    two_allele_cols = true;
                    if (st.detected_format.empty()) st.detected_format = "AncestryDNA";
                } else if (delim == ',') {
                    if (st.detected_format.empty()) st.detected_format = "MyHeritage/FTDNA";
                } else {
                    if (st.detected_format.empty()) st.detected_format = "23andMe";
                }
                format_locked = true;
                continue;
            }
            // No header line; infer from first data row
            if (cols.size() >= 5 && cols[3].size() == 1 && cols[4].size() == 1) {
                two_allele_cols = true;
                if (st.detected_format.empty()) st.detected_format = "AncestryDNA";
            } else {
                if (st.detected_format.empty()) st.detected_format = (delim == ',') ? "MyHeritage/FTDNA" : "23andMe";
            }
            format_locked = true;
        }

        auto cols = split_delim(line, delim);
        if (cols.size() < 4) continue;
        ++st.lines_read;

        int chr = parse_chrom(cols[1].c_str());
        if (chr <= 0) continue;
        int64_t pos = std::strtoll(cols[2].c_str(), nullptr, 10);
        int s = pidx.find(chr, pos);
        if (s < 0) continue;

        char b1 = 'N', b2 = 'N';
        if (two_allele_cols && cols.size() >= 5) {
            if (!cols[3].empty() && !cols[4].empty()) {
                b1 = up_base(cols[3][0]);
                b2 = up_base(cols[4][0]);
            }
        } else {
            const std::string& gt = cols[3];
            if (gt.size() >= 2) {
                b1 = up_base(gt[0]);
                b2 = up_base(gt[1]);
            } else if (gt.size() == 1) {
                b1 = up_base(gt[0]);
                b2 = b1;
            }
        }

        bool flipped = false, ambig = false;
        uint8_t code = match_alleles(b1, b2, ds.snps[s].a1, ds.snps[s].a2,
                                     pseudohaploid, static_cast<uint64_t>(s) * 2654435761ULL,
                                     &flipped, &ambig);
        if (ambig) { ++st.skipped_ambig; continue; }
        if (code == 3u) continue;
        if (flipped) ++st.strand_flipped;

        size_t byte_i = static_cast<size_t>(s >> 2);
        int shift = (3 - (s & 3)) * 2;
        out_row[byte_i] = static_cast<uint8_t>((out_row[byte_i] & ~(3u << shift)) | (code << shift));
        ++st.matched_snps;
        if (code == 2u) ++st.hom_a1;
        else if (code == 1u) ++st.het;
        else ++st.hom_a2;
    }
    gzclose(gz);
    return st;
}

RawIngestStats convert_raw_to_vcf(const std::string& raw_path,
                                  const std::string& panel_snp_path,
                                  const std::string& out_vcf_gz,
                                  const std::string& sample_id) {
    // Load .snp file into a minimal DatasetIndex
    DatasetIndex ds;
    std::ifstream sf(panel_snp_path);
    if (!sf) throw std::runtime_error("Cannot open panel .snp file: " + panel_snp_path);
    std::vector<std::string> rsids;
    std::string id, cstr;
    double gpos;
    int64_t pos;
    char a1, a2;
    while (sf >> id >> cstr >> gpos >> pos >> a1 >> a2) {
        SnpInfo si;
        si.chrom = parse_chrom(cstr.c_str());
        si.gpos = gpos;
        si.pos = pos;
        si.a1 = static_cast<char>(std::toupper(static_cast<unsigned char>(a1)));
        si.a2 = static_cast<char>(std::toupper(static_cast<unsigned char>(a2)));
        ds.snps.push_back(si);
        rsids.push_back(id);
    }
    ds.n_snp = static_cast<int>(ds.snps.size());

    std::vector<uint8_t> row;
    auto st = parse_raw_array_to_row(ds, raw_path, row, false);

    gzFile out = gzopen(out_vcf_gz.c_str(), "wb");
    if (!out) throw std::runtime_error("Cannot write VCF.gz: " + out_vcf_gz);
    gzbuffer(out, 1 << 20);
    gzprintf(out, "##fileformat=VCFv4.2\n");
    gzprintf(out, "##source=SteppeCU-v2-convert (%s)\n", st.detected_format.c_str());
    gzprintf(out, "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
    gzprintf(out, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t%s\n", sample_id.c_str());

    for (int s = 0; s < ds.n_snp; ++s) {
        uint8_t code = (row[s >> 2] >> ((3 - (s & 3)) * 2)) & 3u;
        if (code == 3u) continue;
        // REF = a1, ALT = a2: code 2 -> 0/0, code 1 -> 0/1, code 0 -> 1/1
        const char* gt = (code == 2u) ? "0/0" : ((code == 1u) ? "0/1" : "1/1");
        gzprintf(out, "%d\t%lld\t%s\t%c\t%c\t.\tPASS\t.\tGT\t%s\n",
                 ds.snps[s].chrom, static_cast<long long>(ds.snps[s].pos),
                 rsids[s].c_str(), ds.snps[s].a1, ds.snps[s].a2, gt);
    }
    gzclose(out);
    return st;
}

ConvertStats convert_dataset(const ConvertConfig& cfg) {
    ConvertStats cst;
    Timer t_read;
    auto ds = open_dataset(cfg.in_prefix);

    std::vector<int> sel_indices;
    std::vector<IndInfo> out_inds;
    if (cfg.pops.empty()) {
        sel_indices.resize(ds.n_ind);
        out_inds = ds.inds;
        for (int i = 0; i < ds.n_ind; ++i) sel_indices[i] = i;
    } else {
        for (const auto& p : cfg.pops) {
            auto it = ds.pop_to_inds.find(p);
            if (it == ds.pop_to_inds.end()) {
                throw std::runtime_error("convert: population not found: " + p);
            }
            for (int idx : it->second) {
                sel_indices.push_back(idx);
                out_inds.push_back(ds.inds[idx]);
            }
        }
    }

    const int M = ds.n_snp;
    const size_t bpr = static_cast<size_t>((M + 3) / 4);
    std::vector<uint8_t> packed;
    load_individuals_packed(ds, sel_indices, packed);

    // Optional live raw-array merge
    if (!cfg.merge_raw.empty()) {
        std::vector<uint8_t> raw_row;
        auto rst = parse_raw_array_to_row(ds, cfg.merge_raw, raw_row, cfg.merge_pseudohap);
        packed.insert(packed.end(), raw_row.begin(), raw_row.end());
        IndInfo ii;
        ii.id = cfg.merge_pop + "_1";
        ii.sex = 'U';
        ii.pop = cfg.merge_pop;
        out_inds.push_back(ii);
        std::printf("[convert] Merged raw %s (%ld/%d SNPs, %ld flipped) as %s\n",
                    rst.detected_format.c_str(), rst.matched_snps, M, rst.strand_flipped, ii.id.c_str());
    }
    // Optional live VCF merge via load_cohort
    if (!cfg.merge_vcf.empty()) {
        auto vc = load_cohort(ds, {cfg.merge_pop}, 0.05, 0, cfg.merge_vcf, cfg.merge_pop, cfg.merge_pseudohap);
        packed.insert(packed.end(), vc.packed.begin(), vc.packed.end());
        for (int k = 0; k < vc.n_ind; ++k) {
            IndInfo ii;
            ii.id = cfg.merge_pop + "_" + std::to_string(k + 1);
            ii.sex = 'U';
            ii.pop = cfg.merge_pop;
            out_inds.push_back(ii);
        }
    }

    const int N = static_cast<int>(out_inds.size());
    cst.n_ind_out = N;
    cst.n_snp_out = M;
    cst.ms_read = t_read.ms();

    Timer t_write;
    if (cfg.to_format == "tgeno") {
        write_eigenstrat_snp_ind(ds, out_inds, cfg.out_prefix);
        const size_t rec_bytes = std::max<size_t>(48, bpr);
        FILE* fp = std::fopen((cfg.out_prefix + ".geno").c_str(), "wb");
        if (!fp) throw std::runtime_error("Cannot write TGENO: " + cfg.out_prefix + ".geno");
        std::vector<char> hdr(rec_bytes, '\0');
        std::snprintf(hdr.data(), hdr.size(), "TGENO %7d %7d %8x %8x", N, M, 0u, 0u);
        std::fwrite(hdr.data(), 1, rec_bytes, fp);
        std::vector<uint8_t> pad(rec_bytes, 0xFF);
        for (int g = 0; g < N; ++g) {
            std::memcpy(pad.data(), packed.data() + static_cast<size_t>(g) * bpr, bpr);
            std::fwrite(pad.data(), 1, rec_bytes, fp);
        }
        std::fclose(fp);
    } else if (cfg.to_format == "geno") {
        write_eigenstrat_snp_ind(ds, out_inds, cfg.out_prefix);
        const size_t rec_bytes = std::max<size_t>(48, static_cast<size_t>((N + 3) / 4));
        FILE* fp = std::fopen((cfg.out_prefix + ".geno").c_str(), "wb");
        if (!fp) throw std::runtime_error("Cannot write GENO: " + cfg.out_prefix + ".geno");
        std::vector<char> hdr(rec_bytes, '\0');
        std::snprintf(hdr.data(), hdr.size(), "GENO %7d %7d %8x %8x", N, M, 0u, 0u);
        std::fwrite(hdr.data(), 1, rec_bytes, fp);
        std::vector<uint8_t> row(rec_bytes, 0xFF);
        for (int s = 0; s < M; ++s) {
            std::fill(row.begin(), row.end(), 0xFF);
            const size_t sb = static_cast<size_t>(s >> 2);
            const int ssh = (3 - (s & 3)) * 2;
            for (int g = 0; g < N; ++g) {
                uint8_t code = (packed[static_cast<size_t>(g) * bpr + sb] >> ssh) & 3u;
                size_t ob = static_cast<size_t>(g >> 2);
                int osh = (3 - (g & 3)) * 2;
                row[ob] = static_cast<uint8_t>((row[ob] & ~(3u << osh)) | (code << osh));
            }
            std::fwrite(row.data(), 1, rec_bytes, fp);
        }
        std::fclose(fp);
    } else if (cfg.to_format == "plink") {
        // .bim
        {
            FILE* fp = std::fopen((cfg.out_prefix + ".bim").c_str(), "w");
            if (!fp) throw std::runtime_error("Cannot write .bim");
            for (int s = 0; s < M; ++s) {
                const auto& si = ds.snps[s];
                std::fprintf(fp, "%d\tsnp_%d\t%.6f\t%lld\t%c\t%c\n",
                             si.chrom, s + 1, si.gpos, static_cast<long long>(si.pos), si.a1, si.a2);
            }
            std::fclose(fp);
        }
        // .fam
        {
            FILE* fp = std::fopen((cfg.out_prefix + ".fam").c_str(), "w");
            if (!fp) throw std::runtime_error("Cannot write .fam");
            for (const auto& ind : out_inds) {
                int sc = (ind.sex == 'M') ? 1 : ((ind.sex == 'F') ? 2 : 0);
                std::fprintf(fp, "%s\t%s\t0\t0\t%d\t-9\n", ind.pop.c_str(), ind.id.c_str(), sc);
            }
            std::fclose(fp);
        }
        // .bed (SNP-major, LSB-first: EIGEN 2->00, 1->10, 0->11, 3->01)
        static constexpr uint8_t kEigToPlink[4] = {3u, 2u, 0u, 1u};
        const size_t rec_bytes = static_cast<size_t>((N + 3) / 4);
        FILE* fp = std::fopen((cfg.out_prefix + ".bed").c_str(), "wb");
        if (!fp) throw std::runtime_error("Cannot write .bed");
        const uint8_t magic[3] = {0x6Cu, 0x1Bu, 0x01u};
        std::fwrite(magic, 1, 3, fp);
        std::vector<uint8_t> row(rec_bytes, 0x00);
        for (int s = 0; s < M; ++s) {
            std::fill(row.begin(), row.end(), 0x00);
            const size_t sb = static_cast<size_t>(s >> 2);
            const int ssh = (3 - (s & 3)) * 2;
            for (int g = 0; g < N; ++g) {
                uint8_t code = (packed[static_cast<size_t>(g) * bpr + sb] >> ssh) & 3u;
                uint8_t pc = kEigToPlink[code];
                row[g >> 2] |= static_cast<uint8_t>(pc << ((g & 3) * 2));
            }
            std::fwrite(row.data(), 1, rec_bytes, fp);
        }
        std::fclose(fp);
    } else if (cfg.to_format == "vcf") {
        std::string vpath = cfg.out_prefix;
        if (vpath.size() < 7 || vpath.substr(vpath.size() - 7) != ".vcf.gz") vpath += ".vcf.gz";
        gzFile out = gzopen(vpath.c_str(), "wb");
        if (!out) throw std::runtime_error("Cannot write VCF.gz: " + vpath);
        gzbuffer(out, 1 << 20);
        gzprintf(out, "##fileformat=VCFv4.2\n##source=SteppeCU-v2-convert\n");
        gzprintf(out, "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
        gzprintf(out, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        for (const auto& ind : out_inds) gzprintf(out, "\t%s", ind.id.c_str());
        gzprintf(out, "\n");
        static const char* kGtStr[4] = {"1/1", "0/1", "0/0", "./."};
        std::string line;
        line.reserve(static_cast<size_t>(N) * 4 + 64);
        for (int s = 0; s < M; ++s) {
            const auto& si = ds.snps[s];
            line.clear();
            char hdr_buf[128];
            std::snprintf(hdr_buf, sizeof(hdr_buf), "%d\t%lld\tsnp_%d\t%c\t%c\t.\tPASS\t.\tGT",
                          si.chrom, static_cast<long long>(si.pos), s + 1, si.a1, si.a2);
            line += hdr_buf;
            const size_t sb = static_cast<size_t>(s >> 2);
            const int ssh = (3 - (s & 3)) * 2;
            for (int g = 0; g < N; ++g) {
                uint8_t code = (packed[static_cast<size_t>(g) * bpr + sb] >> ssh) & 3u;
                line.push_back('\t');
                line += kGtStr[code];
            }
            line.push_back('\n');
            gzwrite(out, line.data(), static_cast<unsigned>(line.size()));
        }
        gzclose(out);
    } else {
        throw std::runtime_error("Unknown --to format (expected tgeno|geno|plink|vcf): " + cfg.to_format);
    }

    cst.ms_write = t_write.ms();
    return cst;
}

} // namespace steppe
