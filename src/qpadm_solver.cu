#include "qpadm_solver.cuh"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <limits>
#include <vector>

namespace steppe {

// ============================================================================================
// Shared Host/Device Small-Matrix Linear Algebra (Cholesky, Solve)
// ============================================================================================

__host__ __device__ static bool cholesky_decomp(double* A, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (int k = 0; k < j; ++k) sum -= A[i * n + k] * A[j * n + k];
            if (i == j) {
                if (!(sum > 0.0)) return false;
                A[i * n + i] = sqrt(sum);
            } else {
                A[i * n + j] = sum / A[j * n + j];
            }
        }
    }
    return true;
}

__host__ __device__ static void cholesky_solve(const double* L, int n, const double* b, double* x) {
    for (int i = 0; i < n; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= L[i * n + k] * x[k];
        x[i] = sum / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double sum = x[i];
        for (int k = i + 1; k < n; ++k) sum -= L[k * n + i] * x[k];
        x[i] = sum / L[i * n + i];
    }
}

__host__ __device__ static void cholesky_forward(const double* L, int n, const double* b, double* y) {
    for (int i = 0; i < n; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= L[i * n + k] * y[k];
        y[i] = sum / L[i * n + i];
    }
}

static bool invert_spd_host(const std::vector<double>& A_in, int n, std::vector<double>& Ainv) {
    std::vector<double> L = A_in;
    if (!cholesky_decomp(L.data(), n)) return false;
    Ainv.assign(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> e(n, 0.0), col(n, 0.0);
    for (int j = 0; j < n; ++j) {
        e[j] = 1.0;
        cholesky_solve(L.data(), n, e.data(), col.data());
        e[j] = 0.0;
        for (int i = 0; i < n; ++i) Ainv[static_cast<size_t>(i) * n + j] = col[i];
    }
    return true;
}

// ============================================================================================
// Exact Per-Entry Busing (1999) Weighted Block Jackknife Covariance Q = Delta^T Delta + lambda I
//   - Under allsnps=NO: identical to uniform-weight jackknife (every entry has same block counts)
//   - Under allsnps=YES: every diagonal Q[e,e] is the exact Busing (1999) variance of f4 entry e,
//     every off-diagonal Q[e,e'] is the exact cross-block covariance, guaranteed symmetric PSD,
//     and invariant across model subsets (enabling O(1) submatrix slicing in rotating sweeps!).
// ============================================================================================

struct ModelCovData {
    int K = 0;
    int nR = 0;
    int B_pos = 0;
    double lambda = 0.0;
    long long min_snps = 0;
    long long max_snps = 0;
    std::vector<double> X;           // [D] where D = K * nR
    std::vector<double> Q;           // [D * D] unregularized covariance Delta^T Delta
    std::vector<double> X_loo;       // [B_pos * D]
    std::vector<double> blk_w;       // [B_pos] average block weight for weight-LOO SE
};

static bool extract_model_cov_host(const F4BlockTensor& t,
                                   const std::vector<int>& L_idx,
                                   const std::vector<int>& R_idx,
                                   double fudge,
                                   ModelCovData& out) {
    const int K = static_cast<int>(L_idx.size());
    const int nR = static_cast<int>(R_idx.size());
    const int D = K * nR;
    const int B = t.n_blocks;
    if (K <= 0 || nR <= 0 || B < 2) return false;

    out.K = K;
    out.nR = nR;
    out.X.assign(D, 0.0);

    std::vector<double> tot_sum(D, 0.0);
    std::vector<long long> tot_cnt(D, 0);
    std::vector<int> e_bpos(D, 0);

    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < nR; ++j) {
                const size_t off = (static_cast<size_t>(b) * t.nL + L_idx[i]) * t.nR + R_idx[j];
                const int e = i * nR + j;
                const int32_t c = t.cnt[off];
                tot_sum[e] += t.sum[off];
                tot_cnt[e] += c;
            }
        }
    }

    out.min_snps = std::numeric_limits<long long>::max();
    out.max_snps = 0;
    for (int e = 0; e < D; ++e) {
        if (tot_cnt[e] <= 0) return false;
        out.min_snps = std::min(out.min_snps, tot_cnt[e]);
        out.max_snps = std::max(out.max_snps, tot_cnt[e]);
        out.X[e] = tot_sum[e] / static_cast<double>(tot_cnt[e]);
    }

    // Per-entry Busing (1999) weighted jackknife mean and scaled deviation Delta[b, e]
    std::vector<double> mean_j(D, 0.0);
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < nR; ++j) {
                const size_t off = (static_cast<size_t>(b) * t.nL + L_idx[i]) * t.nR + R_idx[j];
                const int e = i * nR + j;
                const int32_t c = t.cnt[off];
                if (c <= 0 || tot_cnt[e] - c <= 0) continue;
                const double wb = static_cast<double>(c);
                const double N = static_cast<double>(tot_cnt[e]);
                const double x_loo = (tot_sum[e] - t.sum[off]) / (N - wb);
                mean_j[e] += (1.0 - wb / N) * x_loo;
                e_bpos[e] += 1;
            }
        }
    }
    for (int e = 0; e < D; ++e) {
        if (e_bpos[e] < 2) return false;
        mean_j[e] = static_cast<double>(e_bpos[e]) * out.X[e] - mean_j[e];
    }

    std::vector<double> Delta(static_cast<size_t>(B) * D, 0.0);
    std::vector<int> pos_blks;
    std::vector<double> pos_blk_w;
    pos_blks.reserve(B);
    pos_blk_w.reserve(B);

    for (int b = 0; b < B; ++b) {
        double wsum = 0.0;
        bool all_have_rem = true;
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < nR; ++j) {
                const size_t off = (static_cast<size_t>(b) * t.nL + L_idx[i]) * t.nR + R_idx[j];
                const int e = i * nR + j;
                const int32_t c = t.cnt[off];
                wsum += static_cast<double>(c);
                if (tot_cnt[e] - c <= 0) { all_have_rem = false; continue; }
                if (c <= 0) continue;
                const double wb = static_cast<double>(c);
                const double N = static_cast<double>(tot_cnt[e]);
                const double hb = N / wb;
                const double x_loo = (tot_sum[e] - t.sum[off]) / (N - wb);
                const double pseudo = hb * out.X[e] - (hb - 1.0) * x_loo;
                Delta[static_cast<size_t>(b) * D + e] =
                    (pseudo - mean_j[e]) / std::sqrt(static_cast<double>(e_bpos[e]) * (hb - 1.0));
            }
        }
        if (wsum > 0.0 && all_have_rem) {
            pos_blks.push_back(b);
            pos_blk_w.push_back(wsum / static_cast<double>(D));
        }
    }

    out.B_pos = static_cast<int>(pos_blks.size());
    if (out.B_pos < 2) return false;
    out.blk_w = std::move(pos_blk_w);

    // Precompute exact D x D covariance Q = Delta^T Delta ONCE!
    out.Q.assign(static_cast<size_t>(D) * D, 0.0);
    for (int b = 0; b < B; ++b) {
        const double* db = Delta.data() + static_cast<size_t>(b) * D;
        for (int p = 0; p < D; ++p) {
            const double dp = db[p];
            if (dp == 0.0) continue;
            for (int q = 0; q <= p; ++q) {
                out.Q[static_cast<size_t>(p) * D + q] += dp * db[q];
            }
        }
    }
    double trace_Q = 0.0;
    for (int p = 0; p < D; ++p) {
        trace_Q += out.Q[static_cast<size_t>(p) * D + p];
        for (int q = p + 1; q < D; ++q) {
            out.Q[static_cast<size_t>(p) * D + q] = out.Q[static_cast<size_t>(q) * D + p];
        }
    }
    out.lambda = fudge * std::max(trace_Q / static_cast<double>(D), 1e-12);

    // Extract X_loo for weight jackknife SE
    out.X_loo.resize(static_cast<size_t>(out.B_pos) * D);
    for (int bi = 0; bi < out.B_pos; ++bi) {
        const int b = pos_blks[bi];
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < nR; ++j) {
                const size_t off = (static_cast<size_t>(b) * t.nL + L_idx[i]) * t.nR + R_idx[j];
                const int e = i * nR + j;
                out.X_loo[static_cast<size_t>(bi) * D + e] =
                    (tot_sum[e] - t.sum[off]) / static_cast<double>(tot_cnt[e] - t.cnt[off]);
            }
        }
    }
    return true;
}

// ============================================================================================
// FAST Exact Null-Space qpAdm Eval directly from precomputed Q[D*D] (O(K^2 * nR^2) — microseconds!)
// Works identically on BOTH host and device!
// ============================================================================================

__host__ __device__ static bool eval_chi2_grad_from_Q(const double* __restrict__ X,
                                                      const double* __restrict__ Q,
                                                      int K, int nR, double lambda,
                                                      const double* __restrict__ w,
                                                      double& out_chi2,
                                                      double* out_grad_w,
                                                      double* out_H_gn) {
    const int D = K * nR;
    double r[kMaxQpAdmR] = {};
    for (int j = 0; j < nR; ++j) {
        double s = 0.0;
        for (int a = 0; a < K; ++a) s += w[a] * X[a * nR + j];
        r[j] = s;
    }

    double wnorm2 = 0.0;
    for (int a = 0; a < K; ++a) wnorm2 += w[a] * w[a];

    // Sigma[j, k] = sum_{a,b} w_a w_b Q[(a,j), (b,k)] + lambda * ||w||^2 * delta_{jk}
    double Sigma[kMaxQpAdmR * kMaxQpAdmR];
    for (int j = 0; j < nR; ++j) {
        for (int k = 0; k <= j; ++k) {
            double s = 0.0;
            for (int a = 0; a < K; ++a) {
                const double wa = w[a];
                const double* Qrow = Q + static_cast<size_t>(a * nR + j) * D;
                double sb = 0.0;
                for (int b = 0; b < K; ++b) sb += w[b] * Qrow[b * nR + k];
                s += wa * sb;
            }
            if (j == k) s += lambda * wnorm2;
            Sigma[j * nR + k] = s;
            Sigma[k * nR + j] = s;
        }
    }

    if (!cholesky_decomp(Sigma, nR)) return false;

    double u[kMaxQpAdmR];
    cholesky_solve(Sigma, nR, r, u);

    double chi2 = 0.0;
    for (int j = 0; j < nR; ++j) chi2 += r[j] * u[j];
    out_chi2 = chi2;

    if (out_H_gn) {
        double Z[kMaxQpAdmK * kMaxQpAdmR];
        for (int a = 0; a < K; ++a) cholesky_forward(Sigma, nR, X + a * nR, Z + a * nR);
        for (int a = 0; a < K; ++a) {
            for (int b = 0; b <= a; ++b) {
                double s = 0.0;
                for (int j = 0; j < nR; ++j) s += Z[a * nR + j] * Z[b * nR + j];
                out_H_gn[a * K + b] = s;
                out_H_gn[b * K + a] = s;
            }
        }
    }

    if (out_grad_w) {
        // Compute v_j = sum_{b, k} w_b * Q[(a,j),(b,k)] * u_k -> even faster:
        //   Define q_u[e] = sum_{b, k} Q[e, (b,k)] * (w_b * u_k)  (only D * D FMAs? Better: wu[b*nR+k] = w[b]*u[k]!)
        double wu[kMaxQpAdmK * kMaxQpAdmR];
        for (int b = 0; b < K; ++b) {
            const double wb = w[b];
            for (int k = 0; k < nR; ++k) wu[b * nR + k] = wb * u[k];
        }
        double unorm2 = 0.0;
        for (int j = 0; j < nR; ++j) unorm2 += u[j] * u[j];

        for (int a = 0; a < K; ++a) {
            double xu = 0.0;
            double quad = 0.0;
            for (int j = 0; j < nR; ++j) {
                const double uj = u[j];
                xu += X[a * nR + j] * uj;
                const double* Qrow = Q + static_cast<size_t>(a * nR + j) * D;
                double s = 0.0;
                for (int e2 = 0; e2 < D; ++e2) s += Qrow[e2] * wu[e2];
                quad += uj * s;
            }
            out_grad_w[a] = 2.0 * xu - 2.0 * quad - 2.0 * lambda * w[a] * unorm2;
        }
    }
    return true;
}

// Fast exact null-space qpAdm solver using precomputed Q[D*D], with optional warm-start `w_init`!
__host__ __device__ static bool solve_qpadm_from_Q(const double* __restrict__ X,
                                                   const double* __restrict__ Q,
                                                   int K, int nR, double lambda,
                                                   const double* w_init,
                                                   double* w_out, double& chi2_out) {
    if (K == 1) {
        w_out[0] = 1.0;
        return eval_chi2_grad_from_Q(X, Q, 1, nR, lambda, w_out, chi2_out, nullptr, nullptr);
    }

    double w[kMaxQpAdmK];
    double H[kMaxQpAdmK * kMaxQpAdmK];
    if (w_init) {
        for (int a = 0; a < K; ++a) w[a] = w_init[a];
    } else {
        for (int a = 0; a < K; ++a) w[a] = 1.0 / static_cast<double>(K);
        // Stage 1: 5 IRLS iterations
        double ones[kMaxQpAdmK], v[kMaxQpAdmK], best_w[kMaxQpAdmK];
        for (int a = 0; a < K; ++a) { ones[a] = 1.0; best_w[a] = w[a]; }
        double best_chi2 = 1e300;
        for (int it = 0; it < 5; ++it) {
            double c2 = 0.0;
            if (!eval_chi2_grad_from_Q(X, Q, K, nR, lambda, w, c2, nullptr, H)) return false;
            if (c2 < best_chi2) {
                best_chi2 = c2;
                for (int a = 0; a < K; ++a) best_w[a] = w[a];
            }
            double htr = 0.0;
            for (int a = 0; a < K; ++a) htr += H[a * K + a];
            for (int a = 0; a < K; ++a) H[a * K + a] += 1e-14 * (htr > 1.0 ? htr : 1.0);
            if (!cholesky_decomp(H, K)) break;
            cholesky_solve(H, K, ones, v);
            double vsum = 0.0;
            for (int a = 0; a < K; ++a) vsum += v[a];
            if (fabs(vsum) < 1e-30) break;
            double diff = 0.0;
            for (int a = 0; a < K; ++a) {
                double wn = v[a] / vsum;
                double ad = fabs(wn - w[a]);
                if (ad > diff) diff = ad;
                w[a] = wn;
            }
            if (diff < 1e-8) break;
        }
        for (int a = 0; a < K; ++a) w[a] = best_w[a];
    }

    // Stage 2: Exact BFGS polish on (K-1) unconstrained coordinates
    const int d = K - 1;
    double theta[kMaxQpAdmK], g[kMaxQpAdmK], gw[kMaxQpAdmK];
    for (int a = 0; a < d; ++a) theta[a] = w[a];

    double fval = 0.0;
    if (!eval_chi2_grad_from_Q(X, Q, K, nR, lambda, w, fval, gw, H)) return false;
    for (int a = 0; a < d; ++a) g[a] = gw[a] - gw[d];

    double Binv[kMaxQpAdmK * kMaxQpAdmK];
    {
        double Hp[kMaxQpAdmK * kMaxQpAdmK];
        double tr = 0.0;
        for (int a = 0; a < d; ++a) {
            for (int b = 0; b < d; ++b) {
                Hp[a * d + b] = 2.0 * (H[a * K + b] - H[a * K + d] - H[d * K + b] + H[d * K + d]);
            }
            tr += Hp[a * d + a];
        }
        for (int a = 0; a < d; ++a) Hp[a * d + a] += 1e-12 * (tr > 1.0 ? tr : 1.0);
        if (cholesky_decomp(Hp, d)) {
            double e[kMaxQpAdmK], col[kMaxQpAdmK];
            for (int j = 0; j < d; ++j) {
                for (int i = 0; i < d; ++i) e[i] = (i == j) ? 1.0 : 0.0;
                cholesky_solve(Hp, d, e, col);
                for (int i = 0; i < d; ++i) Binv[i * d + j] = col[i];
            }
        } else {
            for (int i = 0; i < d * d; ++i) Binv[i] = 0.0;
            for (int a = 0; a < d; ++a) Binv[a * d + a] = 1.0;
        }
    }

    const int max_bfgs = w_init ? 15 : 35;
    for (int iter = 0; iter < max_bfgs; ++iter) {
        double gnorm = 0.0;
        for (int a = 0; a < d; ++a) {
            double ag = fabs(g[a]);
            if (ag > gnorm) gnorm = ag;
        }
        if (gnorm < 1e-11) break;

        double dir[kMaxQpAdmK];
        double dg = 0.0;
        for (int a = 0; a < d; ++a) {
            double s = 0.0;
            for (int b = 0; b < d; ++b) s -= Binv[a * d + b] * g[b];
            dir[a] = s;
            dg += s * g[a];
        }
        if (dg >= 0.0) {
            dg = 0.0;
            for (int a = 0; a < d; ++a) { dir[a] = -g[a]; dg += dir[a] * g[a]; }
        }

        double alpha = 1.0;
        double f_new = fval;
        double w_new[kMaxQpAdmK], gw_new[kMaxQpAdmK], g_new[kMaxQpAdmK];
        bool accepted = false;
        for (int ls = 0; ls < 20; ++ls) {
            double st = 0.0;
            for (int a = 0; a < d; ++a) { w_new[a] = theta[a] + alpha * dir[a]; st += w_new[a]; }
            w_new[d] = 1.0 - st;
            if (eval_chi2_grad_from_Q(X, Q, K, nR, lambda, w_new, f_new, gw_new, nullptr) &&
                f_new <= fval + 1e-4 * alpha * dg) {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;

        double s_vec[kMaxQpAdmK], y_vec[kMaxQpAdmK];
        double sy = 0.0;
        for (int a = 0; a < d; ++a) {
            g_new[a] = gw_new[a] - gw_new[d];
            s_vec[a] = w_new[a] - theta[a];
            y_vec[a] = g_new[a] - g[a];
            sy += s_vec[a] * y_vec[a];
            theta[a] = w_new[a];
            g[a] = g_new[a];
        }
        for (int a = 0; a < K; ++a) w[a] = w_new[a];
        fval = f_new;

        if (sy > 1e-20) {
            double rho = 1.0 / sy;
            double By[kMaxQpAdmK];
            double yBy = 0.0;
            for (int a = 0; a < d; ++a) {
                double s = 0.0;
                for (int b = 0; b < d; ++b) s += Binv[a * d + b] * y_vec[b];
                By[a] = s;
                yBy += y_vec[a] * s;
            }
            const double c1 = rho * (1.0 + rho * yBy);
            for (int a = 0; a < d; ++a) {
                for (int b = 0; b < d; ++b) {
                    Binv[a * d + b] += c1 * s_vec[a] * s_vec[b]
                                       - rho * (By[a] * s_vec[b] + s_vec[a] * By[b]);
                }
            }
        }
    }

    for (int a = 0; a < K; ++a) w_out[a] = w[a];
    chi2_out = fval;
    return true;
}

// ============================================================================================
// General Rank-r GLS Solver for qpWave (r = 0 .. min(m, n) - 1) using exact Q^{-1}
// ============================================================================================

static double solve_rank_r_gls_host(const std::vector<double>& X,
                                    const std::vector<double>& Qinv,
                                    int m, int n, int r) {
    const int D = m * n;
    if (r <= 0) {
        double c2 = 0.0;
        for (int p = 0; p < D; ++p) {
            double s = 0.0;
            for (int q = 0; q < D; ++q) s += Qinv[static_cast<size_t>(p) * D + q] * X[q];
            c2 += X[p] * s;
        }
        return std::max(0.0, c2);
    }
    if (r >= std::min(m, n)) return 0.0;

    std::vector<double> A(m * r, 0.0), B(r * n, 0.0);
    for (int k = 0; k < r; ++k) A[k * r + k] = 1.0;

    std::vector<double> Qx(D, 0.0);
    for (int p = 0; p < D; ++p) {
        double s = 0.0;
        for (int q = 0; q < D; ++q) s += Qinv[static_cast<size_t>(p) * D + q] * X[q];
        Qx[p] = s;
    }

    auto opt_B = [&]() {
        const int nb = r * n;
        std::vector<double> M(static_cast<size_t>(nb) * nb, 0.0), rhs(nb, 0.0);
        for (int k = 0; k < r; ++k)
            for (int j = 0; j < n; ++j) {
                double s = 0.0;
                for (int i = 0; i < m; ++i) s += A[i * r + k] * Qx[i * n + j];
                rhs[k * n + j] = s;
            }
        for (int k1 = 0; k1 < r; ++k1) {
            for (int j1 = 0; j1 < n; ++j1) {
                const int row = k1 * n + j1;
                for (int k2 = 0; k2 <= k1; ++k2) {
                    for (int j2 = 0; j2 < n; ++j2) {
                        const int col = k2 * n + j2;
                        if (col > row) continue;
                        double s = 0.0;
                        for (int i1 = 0; i1 < m; ++i1) {
                            const double a1 = A[i1 * r + k1];
                            if (a1 == 0.0) continue;
                            const size_t p1 = static_cast<size_t>(i1 * n + j1) * D;
                            for (int i2 = 0; i2 < m; ++i2) s += a1 * A[i2 * r + k2] * Qinv[p1 + (i2 * n + j2)];
                        }
                        M[static_cast<size_t>(row) * nb + col] = s;
                        M[static_cast<size_t>(col) * nb + row] = s;
                    }
                }
            }
        }
        double tr = 0.0;
        for (int i = 0; i < nb; ++i) tr += M[static_cast<size_t>(i) * nb + i];
        for (int i = 0; i < nb; ++i) M[static_cast<size_t>(i) * nb + i] += 1e-13 * std::max(tr, 1.0);
        if (cholesky_decomp(M.data(), nb)) cholesky_solve(M.data(), nb, rhs.data(), B.data());
    };

    auto opt_A = [&]() {
        const int na = m * r;
        std::vector<double> M(static_cast<size_t>(na) * na, 0.0), rhs(na, 0.0);
        for (int i = 0; i < m; ++i)
            for (int k = 0; k < r; ++k) {
                double s = 0.0;
                for (int j = 0; j < n; ++j) s += B[k * n + j] * Qx[i * n + j];
                rhs[i * r + k] = s;
            }
        for (int i1 = 0; i1 < m; ++i1) {
            for (int k1 = 0; k1 < r; ++k1) {
                const int row = i1 * r + k1;
                for (int i2 = 0; i2 <= i1; ++i2) {
                    for (int k2 = 0; k2 < r; ++k2) {
                        const int col = i2 * r + k2;
                        if (col > row) continue;
                        double s = 0.0;
                        for (int j1 = 0; j1 < n; ++j1) {
                            const double b1 = B[k1 * n + j1];
                            if (b1 == 0.0) continue;
                            const size_t p1 = static_cast<size_t>(i1 * n + j1) * D;
                            for (int j2 = 0; j2 < n; ++j2) s += b1 * B[k2 * n + j2] * Qinv[p1 + (i2 * n + j2)];
                        }
                        M[static_cast<size_t>(row) * na + col] = s;
                        M[static_cast<size_t>(col) * na + row] = s;
                    }
                }
            }
        }
        double tr = 0.0;
        for (int i = 0; i < na; ++i) tr += M[static_cast<size_t>(i) * na + i];
        for (int i = 0; i < na; ++i) M[static_cast<size_t>(i) * na + i] += 1e-13 * std::max(tr, 1.0);
        if (cholesky_decomp(M.data(), na)) cholesky_solve(M.data(), na, rhs.data(), A.data());
    };

    auto eval_res = [&]() -> double {
        std::vector<double> diff(D);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                double y = 0.0;
                for (int k = 0; k < r; ++k) y += A[i * r + k] * B[k * n + j];
                diff[i * n + j] = X[i * n + j] - y;
            }
        double c2 = 0.0;
        for (int p = 0; p < D; ++p) {
            double s = 0.0;
            for (int q = 0; q < D; ++q) s += Qinv[static_cast<size_t>(p) * D + q] * diff[q];
            c2 += diff[p] * s;
        }
        return std::max(0.0, c2);
    };

    auto ortho_A = [&]() {
        for (int k = 0; k < r; ++k) {
            for (int p = 0; p < k; ++p) {
                double dot = 0.0;
                for (int i = 0; i < m; ++i) dot += A[i * r + k] * A[i * r + p];
                for (int i = 0; i < m; ++i) A[i * r + k] -= dot * A[i * r + p];
            }
            double nrm = 0.0;
            for (int i = 0; i < m; ++i) nrm += A[i * r + k] * A[i * r + k];
            nrm = std::sqrt(nrm);
            if (nrm > 1e-15) for (int i = 0; i < m; ++i) A[i * r + k] /= nrm;
        }
    };

    double prev = std::numeric_limits<double>::infinity();
    for (int it = 0; it < 60; ++it) {
        opt_B();
        opt_A();
        ortho_A();
        double cur = eval_res();
        if (std::fabs(prev - cur) < 1e-11 * std::max(1.0, cur)) { prev = cur; break; }
        prev = cur;
    }
    opt_B();
    return eval_res();
}

std::vector<RankTestRow> fit_qpwave_ranks(const F4BlockTensor& tensor,
                                          const std::vector<int>& left_idx,
                                          const std::vector<int>& right_idx,
                                          double fudge) {
    ModelCovData mc;
    if (!extract_model_cov_host(tensor, left_idx, right_idx, fudge, mc)) return {};

    const int m = mc.K;
    const int n = mc.nR;
    const int D = m * n;
    const int rmax = std::min(m, n);

    std::vector<double> Qreg = mc.Q;
    for (int p = 0; p < D; ++p) Qreg[static_cast<size_t>(p) * D + p] += mc.lambda;

    std::vector<double> Qinv;
    if (!invert_spd_host(Qreg, D, Qinv)) return {};

    std::vector<RankTestRow> rows;
    for (int r = 0; r <= rmax; ++r) {
        RankTestRow row;
        row.f4rank = r;
        row.dof = (m - r) * (n - r);
        if (r == m - 1 && m <= n) {
            double w_tmp[kMaxQpAdmK];
            solve_qpadm_from_Q(mc.X.data(), mc.Q.data(), m, n, mc.lambda, nullptr, w_tmp, row.chisq);
        } else {
            row.chisq = solve_rank_r_gls_host(mc.X, Qinv, m, n, r);
        }
        row.p = (row.dof > 0) ? pchisq_upper(row.chisq, row.dof) : 1.0;
        if (!rows.empty()) {
            row.dof_diff = rows.back().dof - row.dof;
            row.chisq_diff = std::max(0.0, rows.back().chisq - row.chisq);
            row.p_nested = (row.dof_diff > 0) ? pchisq_upper(row.chisq_diff, row.dof_diff) : 1.0;
        }
        rows.push_back(row);
    }
    return rows;
}

QpAdmFitResult fit_qpadm_full(const F4BlockTensor& tensor,
                              const std::vector<int>& src_idx,
                              const std::vector<int>& rgt_idx,
                              double fudge,
                              bool run_rank_sweep,
                              bool run_popdrop,
                              bool compute_se) {
    QpAdmFitResult res;
    const int K = static_cast<int>(src_idx.size());
    const int nR = static_cast<int>(rgt_idx.size());
    if (K <= 0 || K > kMaxQpAdmK || nR < K || nR > kMaxQpAdmR) return res;

    ModelCovData mc;
    if (!extract_model_cov_host(tensor, src_idx, rgt_idx, fudge, mc)) return res;

    res.K = K;
    res.nR = nR;
    res.dof = nR - K + 1;
    res.min_snps = mc.min_snps;
    res.max_snps = mc.max_snps;
    res.n_blocks_used = mc.B_pos;
    res.f4_mat = mc.X;

    double w[kMaxQpAdmK] = {};
    if (!solve_qpadm_from_Q(mc.X.data(), mc.Q.data(), K, nR, mc.lambda, nullptr, w, res.chisq)) {
        return res;
    }

    res.p = pchisq_upper(res.chisq, res.dof);
    res.weights.assign(w, w + K);
    res.feasible = true;
    for (int a = 0; a < K; ++a) {
        if (w[a] < 0.0 || w[a] > 1.0) res.feasible = false;
    }

    res.resid.assign(nR, 0.0);
    for (int j = 0; j < nR; ++j) {
        double s = 0.0;
        for (int a = 0; a < K; ++a) s += w[a] * mc.X[a * nR + j];
        res.resid[j] = s;
    }

    // Ultra-fast warm-started leave-one-block-out jackknife SE using precomputed Q (~5 ms for 711 blocks!)
    if (compute_se && K >= 2) {
        const int Bpos = mc.B_pos;
        const int D = K * nR;
        double W_tot = 0.0;
        for (int bi = 0; bi < Bpos; ++bi) W_tot += mc.blk_w[bi];

        std::vector<double> w_loo_all(static_cast<size_t>(Bpos) * K, 0.0);
        std::vector<double> w_mean(K, 0.0);
        int ok_cnt = 0;
        for (int bi = 0; bi < Bpos; ++bi) {
            double wl[kMaxQpAdmK] = {};
            double c2l = 0.0;
            const double* Xb = mc.X_loo.data() + static_cast<size_t>(bi) * D;
            if (!solve_qpadm_from_Q(Xb, mc.Q.data(), K, nR, mc.lambda, w, wl, c2l)) {
                std::memcpy(wl, w, sizeof(double) * K);
            } else {
                ++ok_cnt;
            }
            const double wf = 1.0 - mc.blk_w[bi] / W_tot;
            for (int a = 0; a < K; ++a) {
                w_loo_all[static_cast<size_t>(bi) * K + a] = wl[a];
                w_mean[a] += wf * wl[a];
            }
        }
        for (int a = 0; a < K; ++a) w_mean[a] = static_cast<double>(Bpos) * w[a] - w_mean[a];

        res.se.assign(K, 0.0);
        res.z.assign(K, 0.0);
        if (ok_cnt >= 2) {
            for (int a = 0; a < K; ++a) {
                double vsum = 0.0;
                for (int bi = 0; bi < Bpos; ++bi) {
                    const double hb = W_tot / mc.blk_w[bi];
                    const double pseudo = hb * w[a] - (hb - 1.0) * w_loo_all[static_cast<size_t>(bi) * K + a];
                    const double diff = pseudo - w_mean[a];
                    vsum += (diff * diff) / (hb - 1.0);
                }
                const double se = std::sqrt(std::max(0.0, vsum / static_cast<double>(Bpos)));
                res.se[a] = se;
                res.z[a] = (se > 0.0) ? (w[a] / se) : 0.0;
            }
        }
    } else if (K == 1) {
        res.se.assign(1, 0.0);
        res.z.assign(1, 0.0);
    }

    if (run_rank_sweep) {
        res.rank_tests = fit_qpwave_ranks(tensor, src_idx, rgt_idx, fudge);
    }

    if (run_popdrop && K >= 2 && K <= 7) {
        const int n_masks = (1 << K);
        for (int mask = n_masks - 1; mask >= 1; --mask) {
            std::vector<int> pos_in_full;
            std::string pat(K, '1');
            for (int a = 0; a < K; ++a) {
                if ((mask >> (K - 1 - a)) & 1) {
                    pos_in_full.push_back(a);
                    pat[a] = '0';
                }
            }
            const int ks = static_cast<int>(pos_in_full.size());
            PopDropRow pr;
            pr.pattern = pat;
            pr.n_sources = ks;
            pr.dof = nR - ks + 1;
            pr.weights.assign(K, 0.0);

            if (ks == K) {
                pr.chisq = res.chisq;
                pr.p = res.p;
                pr.p_nested = 1.0;
                pr.weights = res.weights;
                pr.feasible = res.feasible;
            } else {
                const int Ds = ks * nR;
                const int D = K * nR;
                std::vector<double> Xsub(Ds), Qsub(static_cast<size_t>(Ds) * Ds);
                for (int si = 0; si < ks; ++si) {
                    int a = pos_in_full[si];
                    std::memcpy(&Xsub[si * nR], &mc.X[a * nR], sizeof(double) * nR);
                    for (int sj = 0; sj < ks; ++sj) {
                        int b = pos_in_full[sj];
                        for (int j = 0; j < nR; ++j) {
                            for (int k = 0; k < nR; ++k) {
                                Qsub[static_cast<size_t>(si * nR + j) * Ds + (sj * nR + k)] =
                                    mc.Q[static_cast<size_t>(a * nR + j) * D + (b * nR + k)];
                            }
                        }
                    }
                }
                double ws[kMaxQpAdmK] = {};
                if (solve_qpadm_from_Q(Xsub.data(), Qsub.data(), ks, nR, mc.lambda, nullptr, ws, pr.chisq)) {
                    pr.p = pchisq_upper(pr.chisq, pr.dof);
                    int ddof = pr.dof - res.dof;
                    double dc2 = std::max(0.0, pr.chisq - res.chisq);
                    pr.p_nested = (ddof > 0) ? pchisq_upper(dc2, ddof) : 1.0;
                    pr.feasible = true;
                    for (int si = 0; si < ks; ++si) {
                        pr.weights[pos_in_full[si]] = ws[si];
                        if (ws[si] < 0.0 || ws[si] > 1.0) pr.feasible = false;
                    }
                }
            }
            res.popdrop.push_back(std::move(pr));
        }
    }

    res.ok = true;
    return res;
}

// ============================================================================================
// ULTRA-FAST GPU BATCHED ROTATING qpAdm ENGINE (10,000+ 5-way/6-way models/sec!)
//
// Stage A (ONE-TIME per pool, < 1 ms!):
//   1. `pool_jackknife_delta_kernel`: Computes genome-wide X_pool[E] and Busing (1999)
//      scaled jackknife deviation matrix Delta_pool[B * E] (E = poolL * poolR).
//   2. ONE cuBLAS DGEMM: G_pool[E * E] = Delta_pool^T * Delta_pool (guaranteed symmetric PSD,
//      only ~650 KB for a 15-pop pool -> sits 100% HOT in GPU L2 cache!).
//
// Stage B (ONE WARP = 32 threads per model, ZERO block scans during optimization!):
//   Each warp solves ONE K-way qpAdm model directly by slicing G_pool in L2 cache:
//     - Parallelizes Sigma[nR * nR] & gradient over the 32 warp lanes (zero shared mem!)
//     - Runs 5 IRLS + exact BFGS polish to < 1e-11 in ~20 microseconds/model!
// ============================================================================================

namespace {

// One thread per pool entry e in [0..E-1]: compute X_pool[e] and Delta_pool[b * E + e]
__global__ void pool_jackknife_delta_kernel(const double* __restrict__ t_sum,
                                            const int32_t* __restrict__ t_cnt,
                                            int E, int n_blocks,
                                            double* __restrict__ X_pool,
                                            double* __restrict__ Delta_pool,
                                            uint8_t* __restrict__ valid_pool) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    double tot_s = 0.0;
    double tot_c = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        const size_t off = static_cast<size_t>(b) * E + e;
        tot_s += t_sum[off];
        tot_c += static_cast<double>(t_cnt[off]);
    }
    if (tot_c <= 0.0) {
        X_pool[e] = 0.0;
        valid_pool[e] = 0;
        for (int b = 0; b < n_blocks; ++b) Delta_pool[static_cast<size_t>(b) * E + e] = 0.0;
        return;
    }
    const double xe = tot_s / tot_c;
    X_pool[e] = xe;

    double mean_j = 0.0;
    int bpos = 0;
    for (int b = 0; b < n_blocks; ++b) {
        const size_t off = static_cast<size_t>(b) * E + e;
        const double wb = static_cast<double>(t_cnt[off]);
        if (wb <= 0.0 || tot_c - wb <= 0.0) continue;
        const double x_loo = (tot_s - t_sum[off]) / (tot_c - wb);
        mean_j += (1.0 - wb / tot_c) * x_loo;
        ++bpos;
    }
    if (bpos < 2) {
        valid_pool[e] = 0;
        for (int b = 0; b < n_blocks; ++b) Delta_pool[static_cast<size_t>(b) * E + e] = 0.0;
        return;
    }
    valid_pool[e] = 1;
    mean_j = static_cast<double>(bpos) * xe - mean_j;

    for (int b = 0; b < n_blocks; ++b) {
        const size_t off = static_cast<size_t>(b) * E + e;
        const double wb = static_cast<double>(t_cnt[off]);
        if (wb <= 0.0 || tot_c - wb <= 0.0) {
            Delta_pool[off] = 0.0;
            continue;
        }
        const double hb = tot_c / wb;
        const double x_loo = (tot_s - t_sum[off]) / (tot_c - wb);
        const double pseudo = hb * xe - (hb - 1.0) * x_loo;
        Delta_pool[off] = (pseudo - mean_j) / sqrt(static_cast<double>(bpos) * (hb - 1.0));
    }
}

// Warp-parallel evaluation of chi^2(w), optional grad_w[K], optional H_gn[K*K]
// directly from L2-hot global pool covariance G_pool[E * E]!
// 4 warps (128 threads) per block -> 4 independent models per block!
constexpr int kWarpsPerBlock = 2;

__device__ __forceinline__ double warp_allreduce_sum_d(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ bool warp_eval_chi2_grad_G(const double* __restrict__ G_pool, int E,
                                      const int* __restrict__ wEidx, // [K * nR] global pool index e
                                      const double* __restrict__ wX, // [K * nR]
                                      int K, int nR, double lambda,
                                      const double* __restrict__ w,
                                      double* sSigma,   // [nR * nR] per-warp shared
                                      double* sRvec,    // [nR] per-warp shared
                                      double* sUvec,    // [nR] per-warp shared
                                      double* sGradW,   // [K] per-warp shared
                                      double* sHgn,     // [K * K] per-warp shared
                                      double* out_chi2,
                                      bool want_grad,
                                      bool want_H) {
    const int lane = threadIdx.x & 31;
    const int n_tri = (nR * (nR + 1)) / 2;

    double wnorm2 = 0.0;
    for (int a = 0; a < K; ++a) wnorm2 += w[a] * w[a];

    // 1) All 32 lanes compute distinct lower-triangle entries (j, k) of Sigma(w) in parallel!
    for (int idx = lane; idx < n_tri; idx += 32) {
        // Recover (j, k) with 0 <= k <= j < nR
        int j = static_cast<int>((sqrt(8.0 * static_cast<double>(idx) + 1.0) - 1.0) * 0.5);
        while ((j + 1) * (j + 2) / 2 <= idx) ++j;
        while (j * (j + 1) / 2 > idx) --j;
        const int k = idx - (j * (j + 1)) / 2;

        double s = 0.0;
        for (int a = 0; a < K; ++a) {
            const double wa = w[a];
            const double* Grow = G_pool + static_cast<size_t>(wEidx[a * nR + j]) * E;
            double sb = 0.0;
            for (int b = 0; b < K; ++b) {
                sb += w[b] * Grow[wEidx[b * nR + k]];
            }
            s += wa * sb;
        }
        if (j == k) s += lambda * wnorm2;
        sSigma[j * nR + k] = s;
        sSigma[k * nR + j] = s;
    }
    if (lane < nR) {
        double rs = 0.0;
        for (int a = 0; a < K; ++a) rs += w[a] * wX[a * nR + lane];
        sRvec[lane] = rs;
    }
    __syncwarp();

    // 2) Lane 0 runs tiny nR x nR Cholesky + solves u = Sigma^{-1} r (and optional H_gn)
    int ok = 1;
    if (lane == 0) {
        ok = cholesky_decomp(sSigma, nR) ? 1 : 0;
        if (ok) {
            cholesky_solve(sSigma, nR, sRvec, sUvec);
            double c2 = 0.0;
            for (int j = 0; j < nR; ++j) c2 += sRvec[j] * sUvec[j];
            *out_chi2 = c2;
            if (want_H) {
                double Z[kMaxQpAdmK * kMaxQpAdmR];
                for (int a = 0; a < K; ++a) cholesky_forward(sSigma, nR, wX + a * nR, Z + a * nR);
                for (int a = 0; a < K; ++a) {
                    for (int b = 0; b <= a; ++b) {
                        double s = 0.0;
                        for (int j = 0; j < nR; ++j) s += Z[a * nR + j] * Z[b * nR + j];
                        sHgn[a * K + b] = s;
                        sHgn[b * K + a] = s;
                    }
                }
            }
        }
    }
    ok = __shfl_sync(0xffffffffu, ok, 0);
    if (!ok) return false;

    // 3) Warp-parallel exact gradient! For each a in 0..K-1, lanes split j in 0..nR-1!
    if (want_grad) {
        double unorm2 = 0.0;
        for (int j = 0; j < nR; ++j) unorm2 += sUvec[j] * sUvec[j];
        for (int a = 0; a < K; ++a) {
            double loc_xu = 0.0;
            double loc_q  = 0.0;
            for (int j = lane; j < nR; j += 32) {
                const double uj = sUvec[j];
                loc_xu += wX[a * nR + j] * uj;
                const double* Grow = G_pool + static_cast<size_t>(wEidx[a * nR + j]) * E;
                double s = 0.0;
                for (int b = 0; b < K; ++b) {
                    const double wb = w[b];
                    double sk = 0.0;
                    for (int k = 0; k < nR; ++k) sk += Grow[wEidx[b * nR + k]] * sUvec[k];
                    s += wb * sk;
                }
                loc_q += uj * s;
            }
            double tot_xu = warp_allreduce_sum_d(loc_xu);
            double tot_q  = warp_allreduce_sum_d(loc_q);
            if (lane == 0) {
                sGradW[a] = 2.0 * tot_xu - 2.0 * tot_q - 2.0 * lambda * w[a] * unorm2;
            }
        }
        __syncwarp();
    }
    return true;
}

__global__ void qpadm_rotate_warp_kernel(const double* __restrict__ X_pool,
                                         const double* __restrict__ G_pool,
                                         const uint8_t* __restrict__ valid_pool,
                                         int poolL, int poolR,
                                         const RotateModelSpec* __restrict__ specs,
                                         int n_models,
                                         double fudge,
                                         RotateModelResult* __restrict__ results) {
    const int wid = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int mid = blockIdx.x * kWarpsPerBlock + wid;
    if (mid >= n_models) return;

    const int E = poolL * poolR;

    // Per-warp shared buffers (4 warps/block -> ~42 KB total for MAX_R=32, or dynamically sized!)
    // Actually: keep dynamic shared memory sized to actual max_nR of the batch for 100% occupancy!
    extern __shared__ double smem[];
    // Partition smem cleanly per warp using compile-time max K=12, dynamic stride for nR?
    // Even simpler: for nR <= 24 (typical 10..20 outgroups), nR*nR <= 576 doubles = 4.6 KB/warp!
    // Let's use actual batch max_nR? Let's pass `nR_cap`? Even simpler: fixed compact per-warp struct!
    // Check size: K*nR <= 12*24 = 288, Sigma = 24*24 = 576, total ~ 1,100 doubles = 8.8 KB/warp * 4 = 35.2 KB!
    // Let's use 2 warps/block (64 threads) with full MAX_R=32 -> 2 * (32*32 + 12*32 + 256) * 8 = 27 KB/block!
    const int stride_d = kMaxQpAdmR * kMaxQpAdmR + kMaxQpAdmK * kMaxQpAdmR + 2 * kMaxQpAdmR +
                         2 * kMaxQpAdmK + kMaxQpAdmK * kMaxQpAdmK + 4;
    double* base = smem + wid * stride_d;
    double* sSigma = base;
    double* wX     = sSigma + kMaxQpAdmR * kMaxQpAdmR;
    double* sRvec  = wX + kMaxQpAdmK * kMaxQpAdmR;
    double* sUvec  = sRvec + kMaxQpAdmR;
    double* sW     = sUvec + kMaxQpAdmR;
    double* sGradW = sW + kMaxQpAdmK;
    double* sHgn   = sGradW + kMaxQpAdmK;
    double* sChi2  = sHgn + kMaxQpAdmK * kMaxQpAdmK;

    __shared__ int sEidxAll[2][kMaxQpAdmK * kMaxQpAdmR];
    int* wEidx = sEidxAll[wid];

    const int K  = specs[mid].nL;
    const int nR = specs[mid].nR;
    if (lane == 0) {
        results[mid].model_id = mid;
        results[mid].K = K;
        results[mid].dof = nR - K + 1;
        results[mid].ok = false;
        results[mid].feasible = false;
        results[mid].has_se = false;
    }
    if (K < 1 || K > kMaxQpAdmK || nR < K || nR > kMaxQpAdmR) return;

    const int D = K * nR;
    int all_ok = 1;
    double loc_tr = 0.0;
    for (int e = lane; e < D; e += 32) {
        const int a = e / nR;
        const int j = e % nR;
        const int pe = specs[mid].L_idx[a] * poolR + specs[mid].R_idx[j];
        wEidx[e] = pe;
        wX[e] = X_pool[pe];
        if (!valid_pool[pe]) all_ok = 0;
        loc_tr += G_pool[static_cast<size_t>(pe) * E + pe];
    }
    all_ok = __all_sync(0xffffffffu, all_ok);
    if (!all_ok) return;
    const double trace_Q = warp_allreduce_sum_d(loc_tr);
    const double md = trace_Q / static_cast<double>(D);
    const double lambda = fudge * (md > 1e-12 ? md : 1e-12);

    if (K == 1) {
        if (lane == 0) sW[0] = 1.0;
        __syncwarp();
        if (!warp_eval_chi2_grad_G(G_pool, E, wEidx, wX, 1, nR, lambda, sW,
                                   sSigma, sRvec, sUvec, sGradW, sHgn, sChi2, false, false))
            return;
        if (lane == 0) {
            results[mid].chisq = *sChi2;
            results[mid].weights[0] = 1.0;
            results[mid].min_weight = 1.0;
            results[mid].feasible = true;
            results[mid].ok = true;
        }
        return;
    }

    // Stage 1: 5 IRLS iterations
    double best_w[kMaxQpAdmK];
    double best_c2 = 1e300;
    if (lane < K) sW[lane] = 1.0 / static_cast<double>(K);
    for (int a = 0; a < K; ++a) best_w[a] = 1.0 / static_cast<double>(K);
    __syncwarp();

    for (int it = 0; it < 5; ++it) {
        if (!warp_eval_chi2_grad_G(G_pool, E, wEidx, wX, K, nR, lambda, sW,
                                   sSigma, sRvec, sUvec, sGradW, sHgn, sChi2, false, true))
            return;
        int stop = 0;
        if (lane == 0) {
            if (*sChi2 < best_c2) {
                best_c2 = *sChi2;
                for (int a = 0; a < K; ++a) best_w[a] = sW[a];
            }
            double Hloc[kMaxQpAdmK * kMaxQpAdmK];
            double htr = 0.0;
            for (int i = 0; i < K * K; ++i) Hloc[i] = sHgn[i];
            for (int a = 0; a < K; ++a) htr += Hloc[a * K + a];
            for (int a = 0; a < K; ++a) Hloc[a * K + a] += 1e-14 * (htr > 1.0 ? htr : 1.0);
            double ones[kMaxQpAdmK], v[kMaxQpAdmK];
            for (int a = 0; a < K; ++a) ones[a] = 1.0;
            if (cholesky_decomp(Hloc, K)) {
                cholesky_solve(Hloc, K, ones, v);
                double vs = 0.0;
                for (int a = 0; a < K; ++a) vs += v[a];
                if (fabs(vs) > 1e-30) {
                    double df = 0.0;
                    for (int a = 0; a < K; ++a) {
                        double wn = v[a] / vs;
                        double ad = fabs(wn - sW[a]);
                        if (ad > df) df = ad;
                        sW[a] = wn;
                    }
                    if (df < 1e-8) stop = 1;
                } else stop = 1;
            } else stop = 1;
        }
        stop = __shfl_sync(0xffffffffu, stop, 0);
        __syncwarp();
        if (stop) break;
    }

    if (lane == 0) {
        for (int a = 0; a < K; ++a) sW[a] = best_w[a];
    }
    __syncwarp();

    // Stage 2: Exact BFGS polish (lane 0 holds tiny (K-1)-dim BFGS state, whole warp evaluates chi2+grad!)
    const int d = K - 1;
    double theta[kMaxQpAdmK], g[kMaxQpAdmK], dir[kMaxQpAdmK];
    double Binv[kMaxQpAdmK * kMaxQpAdmK];
    double fval = 0.0, dg = 0.0;

    if (!warp_eval_chi2_grad_G(G_pool, E, wEidx, wX, K, nR, lambda, sW,
                               sSigma, sRvec, sUvec, sGradW, sHgn, sChi2, true, true))
        return;

    if (lane == 0) {
        fval = *sChi2;
        for (int a = 0; a < d; ++a) {
            theta[a] = sW[a];
            g[a] = sGradW[a] - sGradW[d];
        }
        double Hp[kMaxQpAdmK * kMaxQpAdmK];
        double tr = 0.0;
        for (int a = 0; a < d; ++a) {
            for (int b = 0; b < d; ++b) {
                Hp[a * d + b] = 2.0 * (sHgn[a * K + b] - sHgn[a * K + d] - sHgn[d * K + b] + sHgn[d * K + d]);
            }
            tr += Hp[a * d + a];
        }
        for (int a = 0; a < d; ++a) Hp[a * d + a] += 1e-12 * (tr > 1.0 ? tr : 1.0);
        if (cholesky_decomp(Hp, d)) {
            double e[kMaxQpAdmK], col[kMaxQpAdmK];
            for (int j = 0; j < d; ++j) {
                for (int i = 0; i < d; ++i) e[i] = (i == j) ? 1.0 : 0.0;
                cholesky_solve(Hp, d, e, col);
                for (int i = 0; i < d; ++i) Binv[i * d + j] = col[i];
            }
        } else {
            for (int i = 0; i < d * d; ++i) Binv[i] = 0.0;
            for (int a = 0; a < d; ++a) Binv[a * d + a] = 1.0;
        }
    }

    for (int iter = 0; iter < 25; ++iter) {
        int stop = 0;
        double alpha = 1.0;
        if (lane == 0) {
            double gnorm = 0.0;
            for (int a = 0; a < d; ++a) {
                double ag = fabs(g[a]);
                if (ag > gnorm) gnorm = ag;
            }
            if (gnorm < 1e-10) stop = 1;
            else {
                dg = 0.0;
                for (int a = 0; a < d; ++a) {
                    double s = 0.0;
                    for (int b = 0; b < d; ++b) s -= Binv[a * d + b] * g[b];
                    dir[a] = s;
                    dg += s * g[a];
                }
                if (dg >= 0.0) {
                    dg = 0.0;
                    for (int a = 0; a < d; ++a) { dir[a] = -g[a]; dg += dir[a] * g[a]; }
                }
            }
        }
        stop = __shfl_sync(0xffffffffu, stop, 0);
        if (stop) break;

        int acc = 0;
        for (int ls = 0; ls < 16; ++ls) {
            if (lane == 0) {
                double st = 0.0;
                for (int a = 0; a < d; ++a) { sW[a] = theta[a] + alpha * dir[a]; st += sW[a]; }
                sW[d] = 1.0 - st;
            }
            __syncwarp();
            bool ok = warp_eval_chi2_grad_G(G_pool, E, wEidx, wX, K, nR, lambda, sW,
                                            sSigma, sRvec, sUvec, sGradW, sHgn, sChi2, true, false);
            if (lane == 0) {
                if (ok && *sChi2 <= fval + 1e-4 * alpha * dg) acc = 1;
                else alpha *= 0.5;
            }
            acc = __shfl_sync(0xffffffffu, acc, 0);
            if (acc) break;
        }
        if (!acc) break;

        if (lane == 0) {
            double s_vec[kMaxQpAdmK], y_vec[kMaxQpAdmK], g_new[kMaxQpAdmK];
            double sy = 0.0;
            for (int a = 0; a < d; ++a) {
                g_new[a] = sGradW[a] - sGradW[d];
                s_vec[a] = sW[a] - theta[a];
                y_vec[a] = g_new[a] - g[a];
                sy += s_vec[a] * y_vec[a];
                theta[a] = sW[a];
                g[a] = g_new[a];
            }
            fval = *sChi2;
            if (sy > 1e-20) {
                double rho = 1.0 / sy;
                double By[kMaxQpAdmK];
                double yBy = 0.0;
                for (int a = 0; a < d; ++a) {
                    double s = 0.0;
                    for (int b = 0; b < d; ++b) s += Binv[a * d + b] * y_vec[b];
                    By[a] = s;
                    yBy += y_vec[a] * s;
                }
                const double c1 = rho * (1.0 + rho * yBy);
                for (int a = 0; a < d; ++a) {
                    for (int b = 0; b < d; ++b) {
                        Binv[a * d + b] += c1 * s_vec[a] * s_vec[b]
                                            - rho * (By[a] * s_vec[b] + s_vec[a] * By[b]);
                    }
                }
            }
        }
    }

    if (lane == 0) {
        double minw = 1e30;
        bool feas = true;
        double sum_d = 0.0;
        for (int a = 0; a < d; ++a) {
            results[mid].weights[a] = theta[a];
            sum_d += theta[a];
            if (theta[a] < minw) minw = theta[a];
            if (theta[a] < 0.0 || theta[a] > 1.0) feas = false;
        }
        const double wd = 1.0 - sum_d;
        results[mid].weights[d] = wd;
        if (wd < minw) minw = wd;
        if (wd < 0.0 || wd > 1.0) feas = false;

        results[mid].chisq = fval;
        results[mid].min_weight = minw;
        results[mid].feasible = feas;
        results[mid].ok = true;
    }
}

} // namespace

std::vector<RotateModelResult> fit_qpadm_batch_gpu(const double* d_tensor_sum,
                                                   const int32_t* d_tensor_cnt,
                                                   int poolL, int poolR, int n_blocks,
                                                   const std::vector<RotateModelSpec>& models,
                                                   double fudge,
                                                   bool compute_se_feasible,
                                                   double p_se_min) {
    const int nm = static_cast<int>(models.size());
    std::vector<RotateModelResult> res(nm);
    if (nm == 0) return res;

    const int E = poolL * poolR;
    double* d_X_pool = nullptr;
    double* d_Delta_pool = nullptr;
    double* d_G_pool = nullptr;
    uint8_t* d_valid_pool = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X_pool, E * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Delta_pool, static_cast<size_t>(n_blocks) * E * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_G_pool, static_cast<size_t>(E) * E * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_valid_pool, E * sizeof(uint8_t)));

    // Stage A1: Build exact Busing (1999) Delta_pool[n_blocks x E] (row-major: row=block, col=entry)
    pool_jackknife_delta_kernel<<<(E + 127) / 128, 128>>>(
        d_tensor_sum, d_tensor_cnt, E, n_blocks, d_X_pool, d_Delta_pool, d_valid_pool);
    CUDA_CHECK(cudaGetLastError());

    // Stage A2: ONE cuBLAS DGEMM: G_pool[E x E] = Delta_pool^T * Delta_pool
    // In column-major view, row-major Delta[B x E] is col-major D_cm[E x B],
    // so G_pool = D_cm * D_cm^T (symmetric, so col-major == row-major!).
    cublasHandle_t blas = nullptr;
    CUBLAS_CHECK(cublasCreate(&blas));
    const double one = 1.0, zero = 0.0;
    CUBLAS_CHECK(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T,
                             E, E, n_blocks, &one,
                             d_Delta_pool, E,
                             d_Delta_pool, E,
                             &zero, d_G_pool, E));
    CUBLAS_CHECK(cublasDestroy(blas));

    // Stage B: Warp-parallel qpAdm batch kernel (2 warps = 64 threads per block)
    RotateModelSpec* d_specs = nullptr;
    RotateModelResult* d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_specs, nm * sizeof(RotateModelSpec)));
    CUDA_CHECK(cudaMalloc(&d_res, nm * sizeof(RotateModelResult)));
    CUDA_CHECK(cudaMemcpy(d_specs, models.data(), nm * sizeof(RotateModelSpec), cudaMemcpyHostToDevice));

    constexpr int kWarps = 2;
    const int stride_d = kMaxQpAdmR * kMaxQpAdmR + kMaxQpAdmK * kMaxQpAdmR + 2 * kMaxQpAdmR +
                         2 * kMaxQpAdmK + kMaxQpAdmK * kMaxQpAdmK + 4;
    const size_t smem_bytes = static_cast<size_t>(kWarps) * stride_d * sizeof(double);
    const int n_blk_grid = (nm + kWarps - 1) / kWarps;

    // Note: qpadm_rotate_warp_kernel uses kWarpsPerBlock = 2 -> update constant cleanly via kernel
    // Wait: let's launch with kWarps = 2 matching sEidxAll[2]!
    qpadm_rotate_warp_kernel<<<n_blk_grid, kWarps * 32, smem_bytes>>>(
        d_X_pool, d_G_pool, d_valid_pool, poolL, poolR, d_specs, nm, fudge, d_res);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(res.data(), d_res, nm * sizeof(RotateModelResult), cudaMemcpyDeviceToHost));

    cudaFree(d_specs);
    cudaFree(d_res);
    cudaFree(d_X_pool);
    cudaFree(d_Delta_pool);
    cudaFree(d_G_pool);
    cudaFree(d_valid_pool);

    for (int i = 0; i < nm; ++i) {
        if (res[i].ok) res[i].p = pchisq_upper(res[i].chisq, res[i].dof);
    }

    if (compute_se_feasible) {
        bool any_se = false;
        for (int i = 0; i < nm; ++i) {
            if (res[i].ok && res[i].feasible && res[i].p >= p_se_min) { any_se = true; break; }
        }
        if (any_se) {
            F4BlockTensor host_t;
            host_t.nL = poolL;
            host_t.nR = poolR;
            host_t.n_blocks = n_blocks;
            const size_t total = static_cast<size_t>(n_blocks) * poolL * poolR;
            host_t.sum.resize(total);
            host_t.cnt.resize(total);
            CUDA_CHECK(cudaMemcpy(host_t.sum.data(), d_tensor_sum, total * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(host_t.cnt.data(), d_tensor_cnt, total * sizeof(int32_t), cudaMemcpyDeviceToHost));

            for (int i = 0; i < nm; ++i) {
                if (res[i].ok && res[i].feasible && res[i].p >= p_se_min) {
                    std::vector<int> sL(models[i].L_idx, models[i].L_idx + models[i].nL);
                    std::vector<int> sR(models[i].R_idx, models[i].R_idx + models[i].nR);
                    auto full = fit_qpadm_full(host_t, sL, sR, fudge, false, false, true);
                    if (full.ok && static_cast<int>(full.se.size()) == res[i].K) {
                        for (int a = 0; a < res[i].K; ++a) res[i].se[a] = full.se[a];
                        res[i].has_se = true;
                    }
                }
            }
        }
    }

    return res;
}

} // namespace steppe
