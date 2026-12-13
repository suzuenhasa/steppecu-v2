#include "geno_io.hpp"
#include "convert_io.hpp"
#include "common.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

namespace steppe {

int parse_chrom(const char* s) {
    if (!s || !*s) return 0;
    if ((s[0] == 'c' || s[0] == 'C') && (s[1] == 'h' || s[1] == 'H') && (s[2] == 'r' || s[2] == 'R')) {
        s += 3;
    }
    if (s[0] == 'X' || s[0] == 'x') return 23;
    if (s[0] == 'Y' || s[0] == 'y') return 24;
    if (s[0] == 'M' || s[0] == 'm') return 25;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || v <= 0 || v > 99) return 0;
    return static_cast<int>(v);
}

static bool file_exists(const std::string& p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static char upper_base(char c) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return (c == 'A' || c == 'C' || c == 'G' || c == 'T') ? c : 'N';
}

static char comp_base(char c) {
    switch (c) {
        case 'A': return 'T';
        case 'T': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        default: return 'N';
    }
}

static bool is_ambiguous_pair(char a, char b) {
    return (a == 'A' && b == 'T') || (a == 'T' && b == 'A') ||
           (a == 'C' && b == 'G') || (a == 'G' && b == 'C');
}

// Fast buffered file line reader
static void read_eigenstrat_ind(const std::string& path, DatasetIndex& ds) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open .ind file: " + path);
    std::vector<char> buf(1 << 20);
    std::setvbuf(fp, buf.data(), _IOFBF, buf.size());

    char line[4096];
    ds.inds.clear();
    ds.pop_to_inds.clear();
    while (std::fgets(line, sizeof(line), fp)) {
        char id[512], sex_s[32], pop[512];
        if (std::sscanf(line, "%511s %31s %511s", id, sex_s, pop) == 3) {
            int idx = static_cast<int>(ds.inds.size());
            IndInfo info;
            info.id = id;
            info.sex = sex_s[0];
            info.pop = pop;
            ds.inds.push_back(std::move(info));
            ds.pop_to_inds[pop].push_back(idx);
        }
    }
    std::fclose(fp);
}

static void read_eigenstrat_snp(const std::string& path, DatasetIndex& ds) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open .snp file: " + path);
    std::vector<char> buf(1 << 20);
    std::setvbuf(fp, buf.data(), _IOFBF, buf.size());

    char line[4096];
    ds.snps.clear();
    ds.snps.reserve(600000);
    while (std::fgets(line, sizeof(line), fp)) {
        char id[256], chr_s[64], a1_s[16], a2_s[16];
        double gpos = 0.0;
        long long pos = 0;
        int n = std::sscanf(line, "%255s %63s %lf %lld %15s %15s", id, chr_s, &gpos, &pos, a1_s, a2_s);
        if (n >= 4) {
            SnpInfo s;
            s.chrom = parse_chrom(chr_s);
            s.gpos = gpos;
            s.pos = static_cast<int64_t>(pos);
            s.a1 = (n >= 5) ? upper_base(a1_s[0]) : 'N';
            s.a2 = (n >= 6) ? upper_base(a2_s[0]) : 'N';
            ds.snps.push_back(s);
        }
    }
    std::fclose(fp);
}

static void read_plink_fam(const std::string& path, DatasetIndex& ds) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open .fam file: " + path);
    char line[4096];
    ds.inds.clear();
    ds.pop_to_inds.clear();
    while (std::fgets(line, sizeof(line), fp)) {
        char fid[512], iid[512], pat[256], mat[256], sex_s[32];
        if (std::sscanf(line, "%511s %511s %255s %255s %31s", fid, iid, pat, mat, sex_s) >= 2) {
            int idx = static_cast<int>(ds.inds.size());
            IndInfo info;
            info.id = iid;
            info.pop = fid;
            info.sex = (sex_s[0] == '1') ? 'M' : (sex_s[0] == '2' ? 'F' : 'U');
            ds.inds.push_back(std::move(info));
            ds.pop_to_inds[fid].push_back(idx);
        }
    }
    std::fclose(fp);
}

static void read_plink_bim(const std::string& path, DatasetIndex& ds) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open .bim file: " + path);
    std::vector<char> buf(1 << 20);
    std::setvbuf(fp, buf.data(), _IOFBF, buf.size());
    char line[4096];
    ds.snps.clear();
    ds.snps.reserve(600000);
    while (std::fgets(line, sizeof(line), fp)) {
        char chr_s[64], id[256], a1_s[32], a2_s[32];
        double gpos = 0.0;
        long long pos = 0;
        int n = std::sscanf(line, "%63s %255s %lf %lld %31s %31s", chr_s, id, &gpos, &pos, a1_s, a2_s);
        if (n >= 4) {
            SnpInfo s;
            s.chrom = parse_chrom(chr_s);
            // PLINK .bim genetic distance is sometimes in cM (>5); normalize heuristically if > 5.0
            s.gpos = gpos;
            s.pos = static_cast<int64_t>(pos);
            s.a1 = (n >= 5 && a1_s[1] == '\0') ? upper_base(a1_s[0]) : 'N';
            s.a2 = (n >= 6 && a2_s[1] == '\0') ? upper_base(a2_s[0]) : 'N';
            ds.snps.push_back(s);
        }
    }
    std::fclose(fp);
    // If max gpos > 10.0, it is in centiMorgans rather than Morgans
    double max_g = 0.0;
    for (const auto& s : ds.snps) max_g = std::max(max_g, s.gpos);
    if (max_g > 10.0) {
        for (auto& s : ds.snps) s.gpos *= 0.01;
    }
}

DatasetIndex open_dataset(const std::string& raw_prefix) {
    DatasetIndex ds;
    std::string prefix = raw_prefix;
    // Strip known extensions if user passed e.g. foo.geno or foo.bed
    auto strip_ext = [&](const std::string& ext) {
        if (prefix.size() > ext.size() &&
            prefix.compare(prefix.size() - ext.size(), ext.size(), ext) == 0) {
            prefix.resize(prefix.size() - ext.size());
            return true;
        }
        return false;
    };
    strip_ext(".geno") || strip_ext(".snp") || strip_ext(".ind") ||
    strip_ext(".bed") || strip_ext(".bim") || strip_ext(".fam");
    ds.prefix = prefix;

    if (file_exists(prefix + ".geno") && file_exists(prefix + ".snp") && file_exists(prefix + ".ind")) {
        ds.geno_path = prefix + ".geno";
        ds.snp_path = prefix + ".snp";
        ds.ind_path = prefix + ".ind";

        FILE* fp = std::fopen(ds.geno_path.c_str(), "rb");
        if (!fp) throw std::runtime_error("Cannot open " + ds.geno_path);
        char hdr[64] = {};
        if (std::fread(hdr, 1, 48, fp) < 16) {
            std::fclose(fp);
            throw std::runtime_error("Short header in " + ds.geno_path);
        }
        std::fclose(fp);

        struct stat st {};
        ::stat(ds.geno_path.c_str(), &st);
        const size_t fsize = static_cast<size_t>(st.st_size);

        char tag[16] = {};
        int h_ind = 0, h_snp = 0;
        if (std::sscanf(hdr, "%15s %d %d", tag, &h_ind, &h_snp) == 3) {
            if (std::strcmp(tag, "TGENO") == 0) {
                ds.format = GenoFormat::EigenstratTgeno;
                ds.n_ind = h_ind;
                ds.n_snp = h_snp;
                ds.record_bytes = static_cast<size_t>((h_snp + 3) / 4);
                size_t data_bytes = static_cast<size_t>(h_ind) * ds.record_bytes;
                if (fsize == data_bytes + 48) {
                    ds.header_bytes = 48;
                } else if (fsize == data_bytes + std::max<size_t>(48, ds.record_bytes)) {
                    ds.header_bytes = std::max<size_t>(48, ds.record_bytes);
                } else {
                    ds.header_bytes = 48;
                }
            } else if (std::strcmp(tag, "GENO") == 0) {
                ds.format = GenoFormat::EigenstratGeno;
                ds.n_ind = h_ind;
                ds.n_snp = h_snp;
                ds.record_bytes = std::max<size_t>(48, static_cast<size_t>((h_ind + 3) / 4));
                ds.header_bytes = ds.record_bytes;
            } else {
                throw std::runtime_error("Unsupported .geno magic tag: " + std::string(tag));
            }
        } else {
            throw std::runtime_error("Unrecognized EIGENSTRAT binary header in " + ds.geno_path);
        }

        read_eigenstrat_ind(ds.ind_path, ds);
        read_eigenstrat_snp(ds.snp_path, ds);
        if (static_cast<int>(ds.inds.size()) != ds.n_ind || static_cast<int>(ds.snps.size()) != ds.n_snp) {
            throw std::runtime_error("Header dimensions do not match .ind/.snp line counts");
        }
        return ds;
    }

    if (file_exists(prefix + ".bed") && file_exists(prefix + ".bim") && file_exists(prefix + ".fam")) {
        ds.format = GenoFormat::PlinkBed;
        ds.geno_path = prefix + ".bed";
        ds.snp_path = prefix + ".bim";
        ds.ind_path = prefix + ".fam";

        FILE* fp = std::fopen(ds.geno_path.c_str(), "rb");
        if (!fp) throw std::runtime_error("Cannot open " + ds.geno_path);
        uint8_t magic[3] = {};
        if (std::fread(magic, 1, 3, fp) != 3 || magic[0] != 0x6c || magic[1] != 0x1b || magic[2] != 0x01) {
            std::fclose(fp);
            throw std::runtime_error("Invalid PLINK SNP-major .bed magic in " + ds.geno_path);
        }
        std::fclose(fp);

        read_plink_fam(ds.ind_path, ds);
        read_plink_bim(ds.snp_path, ds);
        ds.n_ind = static_cast<int>(ds.inds.size());
        ds.n_snp = static_cast<int>(ds.snps.size());
        ds.header_bytes = 3;
        ds.record_bytes = static_cast<size_t>((ds.n_ind + 3) / 4);
        return ds;
    }

    throw std::runtime_error("Could not find EIGENSTRAT (.geno/.snp/.ind) or PLINK (.bed/.bim/.fam) at prefix: " + raw_prefix);
}

JackknifeBlocks build_jackknife_blocks(const std::vector<SnpInfo>& snps,
                                       double block_morgans,
                                       bool autosomes_only,
                                       std::vector<uint8_t>* out_autosome_mask) {
    JackknifeBlocks jb;
    const int M = static_cast<int>(snps.size());
    jb.snp_to_block.assign(M, -1);
    if (out_autosome_mask) out_autosome_mask->assign(M, 0);

    // Check whether genetic positions are actually populated
    bool has_gpos = false;
    for (int s = 0; s < M; ++s) {
        if (snps[s].gpos > 1e-6) { has_gpos = true; break; }
    }
    const double phys_step = block_morgans * 1e8; // 0.05 M ~ 5 Mb fallback

    int cur_chr = -1;
    int cur_blk = -1;
    double blk_start = 0.0;

    for (int s = 0; s < M; ++s) {
        const int chr = snps[s].chrom;
        const bool keep = autosomes_only ? (chr >= 1 && chr <= 22) : (chr >= 1);
        if (!keep) continue;
        if (out_autosome_mask) (*out_autosome_mask)[s] = 1;

        const double coord = has_gpos ? snps[s].gpos : static_cast<double>(snps[s].pos);
        const double step = has_gpos ? block_morgans : phys_step;

        if (chr != cur_chr || cur_blk < 0 || (coord - blk_start) >= step) {
            cur_chr = chr;
            blk_start = coord;
            cur_blk = jb.n_blocks++;
            jb.block_begin.push_back(s);
            jb.block_size.push_back(1);
        } else {
            // Note: SNPs in a chromosome are contiguous in standard .snp/.bim
            jb.block_size.back() = (s - jb.block_begin.back()) + 1;
        }
        jb.snp_to_block[s] = cur_blk;
    }
    return jb;
}

// Fast bit-parallel scan to detect whether an individual has any heterozygous (code == 1) calls
static int detect_ind_ploidy(const uint8_t* rec, int n_snp) {
    const size_t full_bytes = static_cast<size_t>(n_snp / 4);
    size_t i = 0;
    // Check 8 bytes (32 SNPs) at a time for any 2-bit code == 01 (het)
    for (; i + 8 <= full_bytes; i += 8) {
        uint64_t w;
        std::memcpy(&w, rec + i, 8);
        // 2-bit pair == 01 iff (lo bit == 1 && hi bit == 0)
        uint64_t het = (~(w >> 1) & w) & 0x5555555555555555ULL;
        if (het != 0) return 2;
    }
    for (; i < full_bytes; ++i) {
        uint8_t b = rec[i];
        if (((~(b >> 1) & b) & 0x55u) != 0) return 2;
    }
    const int rem = n_snp & 3;
    if (rem > 0) {
        uint8_t b = rec[full_bytes];
        for (int k = 0; k < rem; ++k) {
            uint8_t code = (b >> ((3 - k) * 2)) & 3u;
            if (code == 1u) return 2;
        }
    }
    return 1; // zero heterozygotes across genome -> pseudo-haploid
}

// Deterministic hash for optional pseudo-haploid allele sampling when merging WGS VCF
static inline uint64_t splitmix64_hash(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Stream a VCF or VCF.gz (including full 30x WGS!) and append its sample(s) to `cohort`
static void merge_vcf_into_cohort(const DatasetIndex& ds,
                                  const std::string& vcf_path,
                                  const std::string& pop_name,
                                  bool pseudohaploid,
                                  int force_ploidy,
                                  PackedCohort& cohort) {
    // Build fast open-addressed hash table: key = (chrom << 40) | pos -> snp_idx
    const int M = ds.n_snp;
    size_t cap = 1;
    while (cap < static_cast<size_t>(M) * 2) cap <<= 1;
    std::vector<uint64_t> keys(cap, ~0ULL);
    std::vector<int> vals(cap, -1);
    const size_t mask = cap - 1;

    for (int s = 0; s < M; ++s) {
        if (ds.snps[s].chrom <= 0 || ds.snps[s].pos <= 0) continue;
        uint64_t k = (static_cast<uint64_t>(ds.snps[s].chrom) << 40) | static_cast<uint64_t>(ds.snps[s].pos);
        size_t slot = (splitmix64_hash(k)) & mask;
        while (keys[slot] != ~0ULL && keys[slot] != k) slot = (slot + 1) & mask;
        if (keys[slot] == ~0ULL) {
            keys[slot] = k;
            vals[slot] = s;
        }
    }

    gzFile gz = gzopen(vcf_path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open VCF/VCF.gz: " + vcf_path);
    gzbuffer(gz, 1 << 20);

    std::vector<char> line_buf(1 << 20); // 1 MB max line length
    int n_vcf_samples = 0;
    size_t base_ind = static_cast<size_t>(cohort.n_ind);
    size_t bpr = cohort.bytes_per_ind;
    long matched_snps = 0;

    while (gzgets(gz, line_buf.data(), static_cast<int>(line_buf.size()))) {
        char* p = line_buf.data();
        if (p[0] == '#') {
            if (std::strncmp(p, "#CHROM", 6) == 0) {
                // Count tab-separated columns beyond column 9 (FORMAT)
                int col = 0;
                for (char* q = p; *q && *q != '\n' && *q != '\r'; ++q) {
                    if (*q == '\t') ++col;
                }
                n_vcf_samples = std::max(0, col - 8);
                if (n_vcf_samples == 0) {
                    gzclose(gz);
                    throw std::runtime_error("VCF has no sample columns: " + vcf_path);
                }
                // Allocate new rows initialized to all-missing (0xFF = 11 11 11 11)
                cohort.packed.resize((base_ind + static_cast<size_t>(n_vcf_samples)) * bpr, 0xFF);
            }
            continue;
        }
        if (n_vcf_samples == 0) continue;

        // Parse columns 0..8: CHROM POS ID REF ALT QUAL FILTER INFO FORMAT
        char* fields[9];
        int f = 0;
        char* cur = p;
        fields[f++] = cur;
        while (*cur && f < 9) {
            if (*cur == '\t') {
                *cur = '\0';
                fields[f++] = cur + 1;
            }
            ++cur;
        }
        if (f < 9) continue;

        int chr = parse_chrom(fields[0]);
        if (chr <= 0) continue;
        int64_t pos = std::strtoll(fields[1], nullptr, 10);
        uint64_t key = (static_cast<uint64_t>(chr) << 40) | static_cast<uint64_t>(pos);

        size_t slot = splitmix64_hash(key) & mask;
        int snp_idx = -1;
        while (keys[slot] != ~0ULL) {
            if (keys[slot] == key) { snp_idx = vals[slot]; break; }
            slot = (slot + 1) & mask;
        }
        if (snp_idx < 0) continue;

        // Require biallelic single-base REF (and single-base ALT or '.')
        const char* ref_s = fields[3];
        const char* alt_s = fields[4];
        if (ref_s[0] == '\0' || ref_s[1] != '\0') continue;
        char vref = upper_base(ref_s[0]);
        char valt = (alt_s[0] != '\0' && alt_s[1] == '\0') ? upper_base(alt_s[0]) : 'N';
        bool is_ref_only = (alt_s[0] == '.' && alt_s[1] == '\0');
        if (vref == 'N' || (!is_ref_only && valt == 'N')) continue;

        const char a1 = ds.snps[snp_idx].a1;
        const char a2 = ds.snps[snp_idx].a2;

        // Determine mapping from VCF alleles (0=vref, 1=valt) to EIGENSTRAT A1 count (0/1/2)
        // EIGENSTRAT code = number of copies of a1!
        int map_0 = -1, map_1 = -1; // how many copies of a1 does allele 0 / allele 1 represent?
        if (is_ref_only) {
            if (vref == a1) { map_0 = 1; map_1 = 0; }
            else if (vref == a2) { map_0 = 0; map_1 = 1; }
            else continue;
        } else if (vref == a1 && valt == a2) {
            map_0 = 1; map_1 = 0;
        } else if (vref == a2 && valt == a1) {
            map_0 = 0; map_1 = 1;
        } else if (!is_ambiguous_pair(a1, a2)) {
            char cr = comp_base(vref), ca = comp_base(valt);
            if (cr == a1 && ca == a2) { map_0 = 1; map_1 = 0; }
            else if (cr == a2 && ca == a1) { map_0 = 0; map_1 = 1; }
            else continue;
        } else {
            continue;
        }

        // Advance cur to start of first sample column (after FORMAT)
        while (*cur && *cur != '\t' && *cur != '\n' && *cur != '\r') ++cur;
        if (*cur != '\t') continue;
        ++cur;

        const size_t byte_off = static_cast<size_t>(snp_idx >> 2);
        const int shift = (3 - (snp_idx & 3)) * 2;
        const uint8_t clear_mask = static_cast<uint8_t>(~(3u << shift));

        bool any_called = false;
        for (int si = 0; si < n_vcf_samples && *cur && *cur != '\n' && *cur != '\r'; ++si) {
            char* sample_start = cur;
            while (*cur && *cur != '\t' && *cur != '\n' && *cur != '\r') ++cur;
            if (*cur == '\t') ++cur;

            // Parse GT at beginning of sample field (e.g. "0/1:...", "1|1:...", "./.:...", "0:...")
            char c0 = sample_start[0];
            if (c0 != '0' && c0 != '1') continue;
            int a_first = (c0 == '0') ? map_0 : map_1;
            uint8_t code = kGenoMissing;

            char sep = sample_start[1];
            if (sep == '/' || sep == '|') {
                char c1 = sample_start[2];
                if (c1 == '0' || c1 == '1') {
                    int a_second = (c1 == '0') ? map_0 : map_1;
                    int sum = a_first + a_second; // 0, 1, or 2
                    if (pseudohaploid && sum == 1) {
                        uint64_t h = splitmix64_hash(key ^ static_cast<uint64_t>(si + 1));
                        code = (h & 1ULL) ? 2u : 0u;
                    } else {
                        code = static_cast<uint8_t>(sum);
                    }
                }
            } else {
                // Haploid call (e.g. "0" or "1") -> encode as 0 or 2
                code = static_cast<uint8_t>(a_first * 2);
            }

            if (code != kGenoMissing) {
                uint8_t& dst = cohort.packed[(base_ind + static_cast<size_t>(si)) * bpr + byte_off];
                dst = static_cast<uint8_t>((dst & clear_mask) | (code << shift));
                any_called = true;
            }
        }
        if (any_called) ++matched_snps;
    }

    gzclose(gz);

    cohort.pop_names.push_back(pop_name);
    for (int si = 0; si < n_vcf_samples; ++si) {
        const uint8_t* rec = cohort.packed.data() + (base_ind + static_cast<size_t>(si)) * bpr;
        int pl = force_ploidy;
        if (pl == 0) pl = pseudohaploid ? 1 : detect_ind_ploidy(rec, M);
        cohort.ind_ploidy.push_back(pl);
    }
    cohort.n_ind += n_vcf_samples;
    cohort.n_pop += 1;
    cohort.pop_offsets.push_back(cohort.n_ind);

    std::fprintf(stderr, "[merge-vcf] Merged %d sample(s) as pop '%s': %ld/%d SNPs matched\n",
                 n_vcf_samples, pop_name.c_str(), matched_snps, M);
}

PackedCohort load_cohort(const DatasetIndex& ds,
                         const std::vector<std::string>& requested_pops,
                         double block_morgans,
                         int force_ploidy,
                         const std::string& merge_vcf_path,
                         const std::string& merge_pop_name,
                         bool merge_pseudohaploid,
                         const std::string& merge_raw_path) {
    PackedCohort cohort;
    cohort.n_snp = ds.n_snp;
    cohort.bytes_per_ind = static_cast<size_t>((ds.n_snp + 3) / 4);
    cohort.blocks = build_jackknife_blocks(ds.snps, block_morgans, true, &cohort.snp_autosome);

    // Deduplicate requested populations while preserving order, excluding merge_pop_name from base lookup
    std::vector<int> sel_ind_ids;
    cohort.pop_offsets.push_back(0);
    const bool want_merge_vcf = !merge_vcf_path.empty();
    const bool want_merge_raw = !merge_raw_path.empty();
    const bool want_merge = want_merge_vcf || want_merge_raw;

    for (const auto& pname : requested_pops) {
        if (want_merge && pname == merge_pop_name) continue; // appended via merge_vcf below
        auto it = ds.pop_to_inds.find(pname);
        if (it == ds.pop_to_inds.end() || it->second.empty()) {
            throw std::runtime_error("Population not found in dataset: " + pname);
        }
        cohort.pop_names.push_back(pname);
        for (int ind_id : it->second) sel_ind_ids.push_back(ind_id);
        cohort.pop_offsets.push_back(static_cast<int>(sel_ind_ids.size()));
    }

    cohort.n_pop = static_cast<int>(cohort.pop_names.size());
    cohort.n_ind = static_cast<int>(sel_ind_ids.size());
    cohort.packed.assign(static_cast<size_t>(cohort.n_ind) * cohort.bytes_per_ind, 0xFF);
    cohort.ind_ploidy.resize(cohort.n_ind, 2);

    if (cohort.n_ind > 0) {
        int fd = ::open(ds.geno_path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open genotype file: " + ds.geno_path);
        struct stat st {};
        ::fstat(fd, &st);
        const size_t fsize = static_cast<size_t>(st.st_size);
        const uint8_t* mapped = static_cast<const uint8_t*>(
            ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0));
        ::close(fd);
        if (mapped == MAP_FAILED) throw std::runtime_error("mmap failed for " + ds.geno_path);

        if (ds.format == GenoFormat::EigenstratTgeno) {
            // Individual-major: ZERO waste! Copy ONLY the selected individuals' contiguous rows!
            for (int g = 0; g < cohort.n_ind; ++g) {
                const int src_ind = sel_ind_ids[g];
                const uint8_t* src = mapped + ds.header_bytes +
                                     static_cast<size_t>(src_ind) * ds.record_bytes;
                uint8_t* dst = cohort.packed.data() + static_cast<size_t>(g) * cohort.bytes_per_ind;
                std::memcpy(dst, src, cohort.bytes_per_ind);
                cohort.ind_ploidy[g] = (force_ploidy != 0) ? force_ploidy : detect_ind_ploidy(dst, ds.n_snp);
            }
        } else if (ds.format == GenoFormat::EigenstratGeno || ds.format == GenoFormat::PlinkBed) {
            const bool is_plink = (ds.format == GenoFormat::PlinkBed);
            // PLINK LSB-first 2-bit -> canonical EIGENSTRAT count of A1:
            //   00 -> 2 (hom A1), 01 -> 3 (missing), 10 -> 1 (het), 11 -> 0 (hom A2)
            static constexpr uint8_t kPlinkMap[4] = {2u, 3u, 1u, 0u};

            // Precompute byte offset + shift for each selected individual
            std::vector<size_t> src_byte(cohort.n_ind);
            std::vector<int> src_shift(cohort.n_ind);
            for (int g = 0; g < cohort.n_ind; ++g) {
                int id = sel_ind_ids[g];
                src_byte[g] = static_cast<size_t>(id >> 2);
                src_shift[g] = is_plink ? ((id & 3) * 2) : ((3 - (id & 3)) * 2);
            }

            // Process 4 SNPs at a time to write full bytes cleanly to each individual
            const int n_snp_bytes = static_cast<int>(cohort.bytes_per_ind);
            for (int sb = 0; sb < n_snp_bytes; ++sb) {
                const int s0 = sb * 4;
                const int rem = std::min(4, ds.n_snp - s0);
                const uint8_t* rows[4];
                for (int k = 0; k < rem; ++k) {
                    rows[k] = mapped + ds.header_bytes +
                              static_cast<size_t>(s0 + k) * ds.record_bytes;
                }
                for (int g = 0; g < cohort.n_ind; ++g) {
                    uint8_t out_byte = 0xFF;
                    const size_t ib = src_byte[g];
                    const int ish = src_shift[g];
                    for (int k = 0; k < rem; ++k) {
                        uint8_t raw = (rows[k][ib] >> ish) & 3u;
                        uint8_t code = is_plink ? kPlinkMap[raw] : raw;
                        int osh = (3 - k) * 2;
                        out_byte = static_cast<uint8_t>((out_byte & ~(3u << osh)) | (code << osh));
                    }
                    cohort.packed[static_cast<size_t>(g) * cohort.bytes_per_ind + sb] = out_byte;
                }
            }
            for (int g = 0; g < cohort.n_ind; ++g) {
                const uint8_t* dst = cohort.packed.data() + static_cast<size_t>(g) * cohort.bytes_per_ind;
                cohort.ind_ploidy[g] = (force_ploidy != 0) ? force_ploidy : detect_ind_ploidy(dst, ds.n_snp);
            }
        }

        ::munmap(const_cast<uint8_t*>(mapped), fsize);
    }

    if (want_merge_vcf) {
        std::string mpop = merge_pop_name.empty() ? "WGS" : merge_pop_name;
        merge_vcf_into_cohort(ds, merge_vcf_path, mpop, merge_pseudohaploid, force_ploidy, cohort);
    }
    if (want_merge_raw) {
        std::string mpop = merge_pop_name.empty() ? "RAW" : merge_pop_name;
        std::vector<uint8_t> row;
        auto rst = parse_raw_array_to_row(ds, merge_raw_path, row, merge_pseudohaploid);
        cohort.packed.insert(cohort.packed.end(), row.begin(), row.end());
        cohort.ind_ploidy.push_back(
            (force_ploidy != 0) ? force_ploidy : (merge_pseudohaploid ? 1 : detect_ind_ploidy(row.data(), ds.n_snp)));
        cohort.pop_names.push_back(mpop);
        cohort.n_ind += 1;
        cohort.pop_offsets.push_back(cohort.n_ind);
        cohort.n_pop = static_cast<int>(cohort.pop_names.size());
        std::fprintf(stderr, "[merge-raw] Merged %s as pop '%s': %ld/%d SNPs matched (%ld strand-flipped)\n",
                     rst.detected_format.c_str(), mpop.c_str(), rst.matched_snps, ds.n_snp, rst.strand_flipped);
    }

    return cohort;
}

void load_individuals_packed(const DatasetIndex& ds,
                             const std::vector<int>& ind_indices,
                             std::vector<uint8_t>& out_packed) {
    const int N = static_cast<int>(ind_indices.size());
    const size_t bpr = static_cast<size_t>((ds.n_snp + 3) / 4);
    out_packed.assign(static_cast<size_t>(N) * bpr, 0xFF);
    if (N == 0) return;

    int fd = ::open(ds.geno_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open genotype file: " + ds.geno_path);
    struct stat st {};
    ::fstat(fd, &st);
    const size_t fsize = static_cast<size_t>(st.st_size);
    const uint8_t* mapped = static_cast<const uint8_t*>(
        ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0));
    ::close(fd);
    if (mapped == MAP_FAILED) throw std::runtime_error("mmap failed for " + ds.geno_path);

    if (ds.format == GenoFormat::EigenstratTgeno) {
        for (int g = 0; g < N; ++g) {
            const int src_ind = ind_indices[g];
            const uint8_t* src = mapped + ds.header_bytes +
                                 static_cast<size_t>(src_ind) * ds.record_bytes;
            uint8_t* dst = out_packed.data() + static_cast<size_t>(g) * bpr;
            std::memcpy(dst, src, bpr);
        }
    } else if (ds.format == GenoFormat::EigenstratGeno || ds.format == GenoFormat::PlinkBed) {
        const bool is_plink = (ds.format == GenoFormat::PlinkBed);
        static constexpr uint8_t kPlinkMap[4] = {2u, 3u, 1u, 0u};
        std::vector<size_t> src_byte(N);
        std::vector<int> src_shift(N);
        for (int g = 0; g < N; ++g) {
            int id = ind_indices[g];
            src_byte[g] = static_cast<size_t>(id >> 2);
            src_shift[g] = is_plink ? ((id & 3) * 2) : ((3 - (id & 3)) * 2);
        }
        const int n_snp_bytes = static_cast<int>(bpr);
        for (int sb = 0; sb < n_snp_bytes; ++sb) {
            const int s0 = sb * 4;
            const int rem = std::min(4, ds.n_snp - s0);
            const uint8_t* rows[4];
            for (int k = 0; k < rem; ++k) {
                rows[k] = mapped + ds.header_bytes +
                          static_cast<size_t>(s0 + k) * ds.record_bytes;
            }
            for (int g = 0; g < N; ++g) {
                uint8_t out_byte = 0xFF;
                const size_t ib = src_byte[g];
                const int ish = src_shift[g];
                for (int k = 0; k < rem; ++k) {
                    uint8_t raw = (rows[k][ib] >> ish) & 3u;
                    uint8_t code = is_plink ? kPlinkMap[raw] : raw;
                    int osh = (3 - k) * 2;
                    out_byte = static_cast<uint8_t>((out_byte & ~(3u << osh)) | (code << osh));
                }
                out_packed[static_cast<size_t>(g) * bpr + sb] = out_byte;
            }
        }
    } else {
        ::munmap(const_cast<uint8_t*>(mapped), fsize);
        throw std::runtime_error("load_individuals_packed: unsupported genotype format");
    }

    ::munmap(const_cast<uint8_t*>(mapped), fsize);
}

} // namespace steppe
