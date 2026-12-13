#pragma once

#include "geno_io.hpp"
#include "fstats_gpu.cuh"

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace steppe {

// Completely independent pure-CPU FP64 reference oracle directly from raw 2-bit packed genotypes.
// Used strictly by `steppecu selftest` to verify GPU decode, f2, f3, f4, D-stat, F4BlockTensor,
// and null-space qpAdm against an independent textbook implementation!
struct CpuOracle {
    int n_pop = 0;
    int n_snp = 0;
    std::vector<double> Q;    // [n_pop * n_snp] FP64
    std::vector<int> N;       // [n_pop * n_snp]
    JackknifeBlocks blocks;

    explicit CpuOracle(const PackedCohort& c)
        : n_pop(c.n_pop), n_snp(c.n_snp),
          Q(static_cast<size_t>(c.n_pop) * c.n_snp, 0.0),
          N(static_cast<size_t>(c.n_pop) * c.n_snp, 0),
          blocks(c.blocks) {
        for (int p = 0; p < n_pop; ++p) {
            const int g0 = c.pop_offsets[p];
            const int g1 = c.pop_offsets[p + 1];
            for (int s = 0; s < n_snp; ++s) {
                if (!c.snp_autosome[s]) continue;
                const size_t boff = static_cast<size_t>(s >> 2);
                const int shift = (3 - (s & 3)) * 2;
                int ac = 0, nn = 0;
                for (int g = g0; g < g1; ++g) {
                    uint8_t code = (c.packed[static_cast<size_t>(g) * c.bytes_per_ind + boff] >> shift) & 3u;
                    if (code != 3u) {
                        if (c.ind_ploidy[g] == 1) {
                            ac += (code >> 1);
                            nn += 1;
                        } else {
                            ac += static_cast<int>(code);
                            nn += 2;
                        }
                    }
                }
                if (nn > 0) {
                    Q[static_cast<size_t>(p) * n_snp + s] = static_cast<double>(ac) / static_cast<double>(nn);
                    N[static_cast<size_t>(p) * n_snp + s] = nn;
                }
            }
        }
    }

    FStatResult f2(int p1, int p2, bool inbreed_ok = true) const {
        const int B = blocks.n_blocks;
        std::vector<double> bsum(B, 0.0);
        std::vector<int32_t> bcnt(B, 0);
        for (int b = 0; b < B; ++b) {
            int s0 = blocks.block_begin[b], sz = blocks.block_size[b];
            for (int i = 0; i < sz; ++i) {
                int s = s0 + i;
                int n1 = N[static_cast<size_t>(p1) * n_snp + s];
                int n2 = N[static_cast<size_t>(p2) * n_snp + s];
                if (n1 == 0 || n2 == 0) continue;
                if (!inbreed_ok && (n1 < 2 || n2 < 2)) continue;
                double a = Q[static_cast<size_t>(p1) * n_snp + s];
                double bb = Q[static_cast<size_t>(p2) * n_snp + s];
                double h1 = (n1 >= 2) ? (a * (1.0 - a) / (n1 - 1)) : 0.0;
                double h2 = (n2 >= 2) ? (bb * (1.0 - bb) / (n2 - 1)) : 0.0;
                bsum[b] += (a - bb) * (a - bb) - h1 - h2;
                bcnt[b] += 1;
            }
        }
        return weighted_jackknife_ratio(bsum.data(), nullptr, bcnt.data(), B, false);
    }

    FStatResult f3(int pC, int pA, int pB, bool inbreed_ok = true) const {
        const int B = blocks.n_blocks;
        std::vector<double> bsum(B, 0.0);
        std::vector<int32_t> bcnt(B, 0);
        for (int b = 0; b < B; ++b) {
            int s0 = blocks.block_begin[b], sz = blocks.block_size[b];
            for (int i = 0; i < sz; ++i) {
                int s = s0 + i;
                int nc = N[static_cast<size_t>(pC) * n_snp + s];
                int na = N[static_cast<size_t>(pA) * n_snp + s];
                int nb = N[static_cast<size_t>(pB) * n_snp + s];
                if (nc == 0 || na == 0 || nb == 0) continue;
                if (!inbreed_ok && nc < 2) continue;
                double c = Q[static_cast<size_t>(pC) * n_snp + s];
                double a = Q[static_cast<size_t>(pA) * n_snp + s];
                double bb = Q[static_cast<size_t>(pB) * n_snp + s];
                double hc = (nc >= 2) ? (c * (1.0 - c) / (nc - 1)) : 0.0;
                bsum[b] += (c - a) * (c - bb) - hc;
                bcnt[b] += 1;
            }
        }
        return weighted_jackknife_ratio(bsum.data(), nullptr, bcnt.data(), B, false);
    }

    void f4_dstat(int p1, int p2, int p3, int p4, FStatResult& out_f4, FStatResult& out_d) const {
        const int B = blocks.n_blocks;
        std::vector<double> bnum(B, 0.0), bden(B, 0.0);
        std::vector<int32_t> bcnt(B, 0);
        for (int b = 0; b < B; ++b) {
            int s0 = blocks.block_begin[b], sz = blocks.block_size[b];
            for (int i = 0; i < sz; ++i) {
                int s = s0 + i;
                if (N[static_cast<size_t>(p1) * n_snp + s] == 0 ||
                    N[static_cast<size_t>(p2) * n_snp + s] == 0 ||
                    N[static_cast<size_t>(p3) * n_snp + s] == 0 ||
                    N[static_cast<size_t>(p4) * n_snp + s] == 0) continue;
                double a = Q[static_cast<size_t>(p1) * n_snp + s];
                double bb = Q[static_cast<size_t>(p2) * n_snp + s];
                double c = Q[static_cast<size_t>(p3) * n_snp + s];
                double d = Q[static_cast<size_t>(p4) * n_snp + s];
                bnum[b] += (a - bb) * (c - d);
                bden[b] += (a + bb - 2.0 * a * bb) * (c + d - 2.0 * c * d);
                bcnt[b] += 1;
            }
        }
        out_f4 = weighted_jackknife_ratio(bnum.data(), nullptr, bcnt.data(), B, false);
        out_d  = weighted_jackknife_ratio(bnum.data(), bden.data(), bcnt.data(), B, true);
    }
};

} // namespace steppe
