#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        char _buf[512];                                                      \
        std::snprintf(_buf, sizeof(_buf), "CUDA error %s:%d: %s",            \
                      __FILE__, __LINE__, cudaGetErrorString(_e));           \
        throw std::runtime_error(_buf);                                      \
    }                                                                        \
} while (0)

#define CUBLAS_CHECK(call) do {                                              \
    cublasStatus_t _s = (call);                                              \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                       \
        char _buf[512];                                                      \
        std::snprintf(_buf, sizeof(_buf), "cuBLAS error %s:%d: status %d",   \
                      __FILE__, __LINE__, static_cast<int>(_s));             \
        throw std::runtime_error(_buf);                                      \
    }                                                                        \
} while (0)
#endif

namespace steppe {

// High-resolution wall-clock timer
struct Timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double ms() const {
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    void reset() { t0 = std::chrono::steady_clock::now(); }
};

// Upper-tail chi-square p-value: Q(dof/2, x/2) using Lentz continued fraction / series
// Accurate to ~1e-15 across all practical (x, dof).
inline double pchisq_upper(double x, int dof) {
    if (dof <= 0) return 1.0;
    if (x <= 0.0 || !std::isfinite(x)) return (x <= 0.0) ? 1.0 : 0.0;
    const double a = 0.5 * static_cast<double>(dof);
    const double z = 0.5 * x;
    const double gln = std::lgamma(a);
    if (z < a + 1.0) {
        // Series representation for P(a, z), return 1 - P
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 400; ++n) {
            ap += 1.0;
            del *= z / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
        }
        double P = sum * std::exp(-z + a * std::log(z) - gln);
        double Q = 1.0 - P;
        return (Q < 0.0) ? 0.0 : (Q > 1.0 ? 1.0 : Q);
    } else {
        // Continued fraction (Lentz) directly for Q(a, z)
        constexpr double FPMIN = 1e-300;
        double b = z + 1.0 - a;
        double c = 1.0 / FPMIN;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 400; ++i) {
            double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
            b += 2.0;
            d = an * d + b;
            if (std::fabs(d) < FPMIN) d = FPMIN;
            c = b + an / c;
            if (std::fabs(c) < FPMIN) c = FPMIN;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (std::fabs(del - 1.0) < 1e-15) break;
        }
        double Q = std::exp(-z + a * std::log(z) - gln) * h;
        return (Q < 0.0) ? 0.0 : (Q > 1.0 ? 1.0 : Q);
    }
}

// Split comma-separated string into non-empty trimmed tokens
inline std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        size_t a = i, b = j;
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        if (b > a) out.push_back(s.substr(a, b - a));
        i = (j == s.size()) ? j : j + 1;
    }
    return out;
}

// 2-bit MSB-first canonical genotype coding (identical to PACKEDANCESTRYMAP / EIGENSTRAT):
//   0 = hom alt (0 copies of ref/A1)
//   1 = het     (1 copy  of ref/A1)
//   2 = hom ref (2 copies of ref/A1)
//   3 = missing
inline constexpr uint8_t kGenoMissing = 3;

} // namespace steppe
