#pragma once
// Self-contained C++20/OpenMP kernels for finite 21-bp strand-symmetric Tn5 chemistry
// and conditional matched-mate molecular footprinting with exact compensated-Poisson tails.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace intaglio_fp {

static inline int base_code(unsigned char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return 4;
    }
}

static inline int omp_threads_max() {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

static inline int omp_tid() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

// =========================================================================
// 1. Finite 21-bp adjacent cut-comparison edge extraction
// =========================================================================
static inline int64_t extract_edges(
    const uint8_t* seq, int64_t length,
    const int32_t* positions, const int32_t* counts, int64_t n,
    int32_t* pairs, uint8_t* codes, int64_t* audit
) {
    constexpr int W = 21;
    int64_t z = 0;
    auto add = [&](int64_t x, int l, int r) {
        const int64_t m = int64_t(l) + int64_t(r);
        if (x < 10 || x + 11 >= length) { audit[0] += m; return; }
        int a = base_code(seq[x - 10]);
        if (a >= 4) { audit[1] += m; return; }
        for (int j = 0; j < W; ++j) {
            const int b = base_code(seq[x + j - 9]);
            if (b >= 4) { audit[1] += m; return; }
            codes[W * z + j] = uint8_t(4 * a + b);
            a = b;
        }
        pairs[2 * z] = l;
        pairs[2 * z + 1] = r;
        ++z;
        audit[2] += m;
    };
    for (int64_t i = 0; i < n; ++i) {
        const int64_t x = positions[i];
        if (i == 0 || int64_t(positions[i - 1]) + 1 != x) {
            add(x - 1, 0, counts[i]);
        }
        const int r = (i + 1 < n && int64_t(positions[i + 1]) == x + 1) ? counts[i + 1] : 0;
        add(x, counts[i], r);
    }
    return z;
}

// =========================================================================
// 2. Order-1 sign-weighted conditional logistic gradient & loss
// =========================================================================
static inline void sign_weighted_order1(
    const uint8_t* code, const double* labels, int64_t n,
    const double* coef, double* gradient, double* loss
) {
    constexpr int terms = 21;
    constexpr int size = terms * 16;
    const int nt = omp_threads_max();
    std::vector<double> acc(size_t(nt) * size, 0.0);
    std::vector<double> costs(size_t(nt), 0.0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if (nt > 1 && n >= 1024)
#endif
    {
        const int tid = omp_tid();
        double* g = acc.data() + size_t(tid) * size;
        double total = 0.0, correction = 0.0;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t i = 0; i < n; ++i) {
            const uint8_t* u = code + i * 21;
            double z = 0.0;
            uint16_t idx[terms];
            for (int j = 0; j < 21; ++j) {
                const int p = j * 16 + int(u[j] & 15);
                idx[j] = uint16_t(p);
                z += coef[p];
            }
            const double l = labels[2 * i], r = labels[2 * i + 1], c = l + r;
            const double t = std::exp(-std::abs(z));
            const double val = (z > 0.0 ? r * z : -l * z) + c * (std::log1p(t) - std::log(2.0));
            const double partial = val - correction;
            const double sum = total + partial;
            correction = (sum - total) - partial;
            total = sum;
            const double v = z > 0.0 ? r - c * t / (1.0 + t) : c * t / (1.0 + t) - l;
            for (int j = 0; j < terms; ++j) g[idx[j]] += v;
        }
        costs[size_t(tid)] = total;
    }
    for (int t = 0; t < nt; ++t) {
        *loss += costs[size_t(t)];
        const double* g = acc.data() + size_t(t) * size;
        for (int j = 0; j < size; ++j) gradient[j] += g[j];
    }
}

// =========================================================================
// 3. Packed order-20 conditional logistic gradient & loss (55 x 256 tables)
// =========================================================================
namespace packed_field {
constexpr int pairs = 11, blocks = pairs * (pairs - 1) / 2, cells = blocks * 256;
using Field = std::array<double, cells>;
struct alignas(64) Range {
    double loss = 0.0;
    Field grad{};
};

template <bool backward>
static inline void basis(const double* source, double* dest) {
    int starts[22] = {};
    for (int d = 2; d <= 20; ++d) starts[d] = starts[d - 1] + 22 - (d - 1);
    int g = 0;
    for (int a = 0; a < pairs; ++a) {
        for (int b = a + 1; b < pairs; ++b, ++g) {
            for (int x = 0; x < 256; ++x) {
                const int u = 256 * g + x;
                auto add = [&](int i, int j, int ij) {
                    const int l = j - i;
                    if (l == 21) return;
                    const int v = 16 * (starts[l] + i) + ij;
                    if constexpr (backward) dest[v] += source[u];
                    else dest[u] += source[v];
                };
                add(2 * a, 2 * b, ((x >> 4) & 12) + ((x >> 2) & 3));
                add(2 * a, 2 * b + 1, ((x >> 4) & 12) + (x & 3));
                add(2 * a + 1, 2 * b, ((x >> 2) & 12) + ((x >> 2) & 3));
                add(2 * a + 1, 2 * b + 1, ((x >> 2) & 12) + (x & 3));
                if (b == a + 1) {
                    add(2 * a, 2 * a + 1, x >> 4);
                    if (b == pairs - 1) add(2 * b, 2 * b + 1, x & 15);
                }
            }
        }
    }
}

static inline void indices(const uint8_t* record, uint16_t* index) {
    int g = 0;
    for (int a = 0; a < pairs - 1; ++a) {
        const int k = 16 * int(record[2 * a] & 15);
        for (int b = a + 1; b < pairs; ++b) {
            index[g] = uint16_t(g * 256 + k + int(record[2 * b] & 15));
            ++g;
        }
    }
}

static inline void process(
    const uint8_t* code, const double* labels, const Field& table,
    Range& tile, int64_t first, int64_t last
) {
    double total = 0.0, correction = 0.0;
    auto& gradient = tile.grad;
    gradient.fill(0.0);
    for (int64_t i = first; i < last; ++i) {
        alignas(64) uint16_t idx[blocks];
        indices(code + 21 * i, idx);
        double x = 0.0, y = 0.0, z = 0.0, w = 0.0;
        constexpr int n4 = (blocks / 4) * 4;
        for (int j = 0; j < n4; j += 4) {
            x += table[idx[j]];
            y += table[idx[j + 1]];
            z += table[idx[j + 2]];
            w += table[idx[j + 3]];
        }
        double f = (x + y) + (z + w);
        for (int j = n4; j < blocks; ++j) f += table[idx[j]];
        const double l = labels[2 * i], r = labels[2 * i + 1], c = l + r;
        const double t = std::exp(-std::abs(f));
        const double val = (f > 0.0 ? r * f : -l * f) + c * (std::log1p(t) - std::log(2.0));
        const double partial = val - correction;
        const double sum = total + partial;
        correction = (sum - total) - partial;
        total = sum;
        const double v = f > 0.0 ? r - c * t / (1.0 + t) : c * t / (1.0 + t) - l;
        for (int j = 0; j < blocks; ++j) gradient[idx[j]] += v;
    }
    tile.loss = total;
}

static inline void pack_fit(
    const uint8_t* code, const double* labels, int64_t rows,
    const double* theta, double* gradient, double* value
) {
    Field x{}, g{};
    basis<false>(theta, x.data());
    const int64_t parts = (rows + cells - 1) / cells;
    if (parts == 0) return;
    const int nt = int(std::min<int64_t>(parts, omp_threads_max()));
    std::vector<Range> data(static_cast<size_t>(nt));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
    {
        for (int64_t start = 0; start < parts; start += nt) {
            const int p = int(std::min<int64_t>(parts - start, int64_t(nt)));
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int j = 0; j < p; ++j) {
                const int64_t begin = (start + j) * cells;
                process(code, labels, x, data[size_t(j)], begin, std::min(begin + cells, rows));
            }
#ifdef _OPENMP
            #pragma omp single
#endif
            for (int j = 0; j < p; ++j) {
                *value += data[size_t(j)].loss;
                for (int k = 0; k < cells; ++k) g[size_t(k)] += data[size_t(j)].grad[size_t(k)];
            }
        }
    }
    basis<true>(g.data(), gradient);
}
}  // namespace packed_field

// =========================================================================
// 4. Palindromic RKHS sandwich contrast across unique molecule endpoints
// =========================================================================
namespace signature {
constexpr int W = 21, N_COL = 3, D = W * 4 + (W * (W - 1) / 2) * 16;
using Moments = std::array<double, N_COL>;

struct Word {
    int base[W];
    Moments score{}, weight{};
    bool read(const unsigned char* dna, const double* one, const double* two) {
        score = {};
        weight = {};
        for (int i = 0; i < W; ++i) {
            base[i] = base_code(dna[i]);
            if (base[i] >= 4) return false;
        }
        for (int i = 0; i < W - 1; ++i) {
            const int j = 16 * i + 4 * base[i] + base[i + 1];
            score[1] += one[j];
            score[2] += two[j];
        }
        return true;
    }
    void offer(const Word& b, double t, Moments& a) const {
        for (int j = 0; j < N_COL; ++j) {
            const double z = score[j] - b.score[j], x = std::exp(-std::abs(z));
            const double v = z >= 0.0 ? x / (1.0 + x) : 1.0 / (1.0 + x);
            a[j] += t * v;
        }
    }
    void emit(Moments* table) const {
        auto add = [&](int x, int width) {
            for (int k = 0; k < N_COL; ++k) table[x][k] += weight[k];
            table += width;
        };
        for (int i = 0; i < W; ++i) add(base[i], 4);
        for (int d = 1; d < W; ++d) {
            for (int i = 0; i < W - d; ++i) add(4 * base[i] + base[i + d], 16);
        }
    }
};

static inline std::array<int, 2> rkhs_kernel(const Word& a, const Word& b) {
    int all = 0, tail = 0;
    for (int rev = 0; rev <= 1; ++rev) {
        int s = 0, t = 0, q = 0, o = 0;
        for (int i = 0; i < W; ++i) {
            const int c = rev ? 3 - b.base[W - 1 - i] : b.base[i];
            const int h = 4 * int(a.base[i] == c) - 1;
            s += h;
            t += h * h;
            q += h * o;
            o = h;
        }
        all += s + q;
        tail += (s * s - t) / 2 - q;
    }
    return {all, tail};
}

struct Acc {
    Moments field[D] = {};
    double diag[2][N_COL] = {};
    int64_t audit[5] = {};
    void add(
        const unsigned char* seq, int64_t len, int64_t a, int64_t b,
        const double* T, const double* U, double mass
    ) {
        Word w[6];
        int nw = 0, ne = 0;
        int X[4], Y[4];
        Moments weight[4] = {};
        for (int64_t x : {a, b}) {
            const bool touch = x >= 10 && x + 10 < len;
            auto* h = w + nw;
            const bool ok = touch && h->read(seq + x - 10, T, U);
            bool keep = false;
            int n0 = nw + 1;
            for (int y : {-1, 1}) {
                if (!touch || x + y < 10 || x + y + 10 >= len) { ++audit[0]; continue; }
                if (!ok || !w[n0].read(seq + x + y - 10, T, U)) { ++audit[1]; continue; }
                ++audit[2];
                keep = true;
                h->offer(w[n0], 1.0, weight[ne]);
                X[ne] = nw;
                Y[ne] = n0;
                ++ne;
                ++n0;
            }
            if (keep) nw = n0;
        }
        ++audit[3];
        if (!nw) return;
        ++audit[4];
        int rep[6];
        for (int i = 0; i < nw; ++i) {
            rep[i] = i;
            for (int j = 0; j < i; ++j) {
                bool direct = true, opposite = true;
                for (int k = 0; k < W; ++k) {
                    direct &= (w[i].base[k] == w[j].base[k]);
                    opposite &= (w[i].base[k] + w[j].base[W - 1 - k] == 3);
                }
                if (direct || opposite) { rep[i] = rep[j]; break; }
            }
        }
        int64_t table[2][6][6] = {};
        for (int i = 0; i < nw; ++i) {
            w[i].weight = {};
            for (int j = 0; j <= i; ++j) {
                const auto kv = rkhs_kernel(w[i], w[j]);
                for (int m = 0; m < 2; ++m) table[m][i][j] = table[m][j][i] = kv[size_t(m)];
            }
        }
        for (int i = 0; i < ne; ++i) {
            const int lo = rep[X[i]], hi = rep[Y[i]];
            for (int j = 0; j < N_COL; ++j) {
                weight[i][j] *= mass;
                if (lo != hi) {
                    w[lo].weight[j] += weight[i][j];
                    w[hi].weight[j] -= weight[i][j];
                }
            }
        }
        for (int i = 0; i < nw; ++i) {
            if (rep[i] == i) w[i].emit(field);
        }
        for (int band = 0; band < 2; ++band) {
            auto& kv = table[band];
            int64_t mat[4][4] = {};
            for (int i = 0; i < ne; ++i) {
                for (int j = 0; j < ne; ++j) {
                    mat[i][j] = kv[X[i]][X[j]] - kv[X[i]][Y[j]] - kv[Y[i]][X[j]] + kv[Y[i]][Y[j]];
                }
            }
            int64_t prev = 1;
            for (int i = 0; i < ne; ++i) {
                const int64_t p = mat[i][i];
                if (!p) continue;
                for (int t = 0; t < N_COL; ++t) {
                    double u = 0.0;
                    for (int j = i; j < ne; ++j) u += double(mat[i][j]) * weight[j][t];
                    diag[band][t] += 0.5 * u * u / (double(p) * double(prev));
                }
                for (int j = i + 1; j < ne; ++j) {
                    for (int k = i + 1; k < ne; ++k) {
#if defined(__SIZEOF_INT128__)
                        mat[j][k] = int64_t((__int128(mat[j][k]) * p - __int128(mat[j][i]) * mat[i][k]) / prev);
#else
                        mat[j][k] = int64_t(std::llround((static_cast<long double>(mat[j][k]) * p -
                            static_cast<long double>(mat[j][i]) * mat[i][k]) / static_cast<long double>(prev)));
#endif
                    }
                }
                prev = p;
            }
        }
    }
};

static inline void clustered(
    const unsigned char* dna, int64_t len,
    const int32_t* L, const int32_t* R, int64_t rows,
    const double* weight, const double* a, const double* b,
    double* coeff, double* scatter, int64_t* audit
) {
    const int nt = omp_threads_max();
    std::vector<Acc> acc(static_cast<size_t>(nt));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1 && rows >= 1024)
#endif
    for (int64_t i = 0; i < rows; ++i) {
        acc[size_t(omp_tid())].add(dna, len, L[i], R[i], a, b, weight[i]);
    }
    for (const auto& t : acc) {
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < N_COL; ++j) coeff[i * N_COL + j] += t.field[i][j];
        }
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < N_COL; ++j) scatter[i * N_COL + j] += t.diag[i][j];
        }
        for (int i = 0; i < 5; ++i) audit[i] += t.audit[i];
    }
}
}  // namespace signature

// =========================================================================
// 5. Packed 7-triplet per-base finite Tn5 propensity prediction
// =========================================================================
namespace track_pred {
constexpr int groups = 7, K = 64, cells = K * K;

static inline double predict_odds(double y, double k) {
    const double x = std::exp(-std::abs(y));
    const double a = (k + x) / (1.0 + k * x);
    return y < 0.0 ? 1.0 / a : a;
}

static inline void pack_field(const double* field, double* out) {
    int start[21] = {};
    for (int d = 2; d <= 20; ++d) start[d] = start[d - 1] + 22 - d;
    for (int a = 0; a < groups - 1; ++a) {
        for (int b = a + 1; b < groups; ++b, out += cells) {
            for (int h = 0; h < cells; ++h) {
                int c[6];
                for (int j = 0; j < 6; ++j) c[j] = (h >> (2 * (5 - j))) & 3;
                double y = 0.0;
                auto add = [&](int i, int j, int u, int v) {
                    y += field[16 * (start[j - i] + i) + 4 * c[u] + c[v]];
                };
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) add(3 * a + i, 3 * b + j, i, 3 + j);
                }
                if (b == a + 1) {
                    for (int i = 0; i < 2; ++i) {
                        for (int j = i + 1; j < 3; ++j) {
                            add(3 * a + i, 3 * a + j, i, j);
                            if (b == groups - 1) add(3 * b + i, 3 * b + j, 3 + i, 3 + j);
                        }
                    }
                }
                out[h] = y;
            }
        }
    }
}

static inline double fast_eval(const int* x, const double* table) {
    int h[7];
    for (int j = 0; j < 7; ++j) h[j] = 16 * x[3 * j] + 4 * x[3 * j + 1] + x[3 * j + 2];
    double y = 0.0;
    for (int j = 0; j < 6; ++j) {
        for (int k = j + 1; k < 7; ++k, table += cells) y += table[(h[j] << 6) + h[k]];
    }
    return y;
}

static inline void predict_sites(
    const unsigned char* s, int64_t len, const int32_t* pos, int n, int r,
    double dose, const double* packed_table, float* result
) {
    if (n <= 0 || r < 0 || len < 0) return;
    const int64_t w64 = 2 * int64_t(r) + 1;
    if (w64 > (1 << 24)) return;
    const int w = int(w64);
    const double k_val = 2.0 * dose + 1.0;
    const int nt = (n >= 64) ? omp_threads_max() : 1;
    std::vector<std::vector<int>> scratch(static_cast<size_t>(nt), std::vector<int>(static_cast<size_t>(w + 20)));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
    {
        std::vector<int>& letter = scratch[size_t(omp_tid())];
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const int64_t j0 = int64_t(pos[i]) - r - 10;
            int mask = 0;
            for (int j = 0; j < w + 20; ++j) {
                const int64_t idx = j + j0;
                letter[size_t(j)] = (idx < 0 || idx >= len) ? 4 : base_code(s[idx]);
            }
            for (int j = 0; j < 20; ++j) mask += int(letter[size_t(j)] >= 4);
            for (int j = 0; j < w; ++j) {
                const int* x = letter.data() + j;
                mask += int(x[20] >= 4);
                const double y = mask ? 0.0 : fast_eval(x, packed_table);
                result[size_t(i) * size_t(w) + size_t(j)] = float(predict_odds(y, k_val));
                mask -= int(x[0] >= 4);
            }
        }
    }
}
}  // namespace track_pred

// =========================================================================
// 6. Exact compensated-Poisson Fourier tail certificate (closed_axis)
// =========================================================================
namespace closed_axis {
constexpr double PI_VAL = 3.14159265358979323846;

struct Atom { double x, w; };
struct Integral { double J = 0.0, J2 = 0.0, J4 = 0.0; };

static inline Integral intg(double a, bool half) {
    Integral w;
    if (a <= 1.0) {
        double p = 1.0, r = half ? 0.5 : 0.0;
        int k = 0;
        do {
            w.J  += p * (1.0 - r) / (2 * k + 1);
            w.J2 += p * (1.0 - r * 0.25) / (2 * k + 3);
            w.J4 += p * (1.0 - r * 0.0625) / (2 * k + 5);
            p *= -a / (++k);
            r *= 0.25;
        } while (std::abs(p) > std::numeric_limits<double>::epsilon());
    } else {
        const double f = std::sqrt(a), l = half ? 0.5 : 0.0;
        const double s = half ? std::exp(-a * 0.25) : 0.0, h = std::exp(-a);
        w.J = std::sqrt(PI_VAL) * 0.5 * (half ? std::erfc(0.5 * f) - std::erfc(f) : std::erf(f)) / f;
        w.J2 = 0.5 * (w.J + l * s - h) / a;
        w.J4 = 0.5 * (3.0 * w.J2 + 0.25 * l * s - h) / a;
    }
    return w;
}

struct Summary {
    double V = 0.0, h = 0.0, m2 = 0.0, delta = 0.0, cross = 0.0, right = -INFINITY;
    void add(double x, double p) {
        if (!(p > 0.0)) return;
        if (V > 0.0) {
            if (x > right) { const double d = (x - right) * V; delta += d; cross += d * h; }
            else { const double d = (right - x) * p; delta += d; cross += d * x; }
        }
        right = std::max(x, right);
        const double e = x - h, v = V + p;
        m2 += e * e * (V / v) * p;
        h = (V > p) ? h + e * (p / v) : x - e * (V / v);
        V = v;
    }
};

struct Eval { double k = 0.0, g = 0.0, v = 0.0; };

struct Majorant {
    Atom nodes[4] = {};
    Atom groups[2] = {};
    int n = 0, k = 0;
    double M = 0.0;

    void add(const Summary& h) {
        if (!(h.V > 0.0)) return;
        groups[k++] = {h.h, h.V};
        const double d = h.delta / h.V;
        if (!(h.m2 > 0.0 && d > 0.0)) { nodes[n++] = {h.h, h.V}; return; }
        const double m = h.m2 / h.V, r = d * d + m;
        nodes[n++] = {h.cross / h.delta, h.V * (d * d / r)};
        nodes[n++] = {h.right, h.V * (m / r)};
    }

    Eval at(double t, bool fourier) const {
        Eval y;
        for (int j = 0; j < n; ++j) {
            const auto a = nodes[j];
            const double x = a.x, s = t * x;
            const double e = std::exp(s), r = std::expm1(s);
            if (std::abs(s) <= std::cbrt(std::numeric_limits<double>::epsilon())) {
                y.k += a.w * t * t * (0.5 + s * (1.0 / 6.0 + s / 24.0));
                y.g += a.w * t * (1.0 + s * (0.5 + s / 6.0));
            } else {
                y.k += a.w * ((r - s) / x / x);
                y.g += a.w * (r / x);
            }
            y.v += a.w * e;
        }
        if (!fourier) return y;
        if (!std::isfinite(y.k + y.v)) return {INFINITY, INFINITY, INFINITY};
        double A = 0.0, B = 0.0, C = 0.0;
        for (int j = 0; j < k; ++j) {
            const auto q = groups[j];
            const double f = q.w * std::exp(q.x * t) / (M * M);
            A += f;
            B += f * q.x;
            C += f * q.x * q.x;
        }
        const auto w = intg(A, false);
        const double u = w.J2 / w.J, w4 = w.J4 / w.J;
        const double gamma = 4.0 * M, z = gamma * t, s = std::exp(-z), p = -std::expm1(-z), c = gamma / p;
        y.k += std::log(2.0 * w.J) - std::log(p);
        y.g -= u * B + c * s;
        y.v += (w4 - u * u) * B * B - u * C + c * c * s;
        return y;
    }

    int fit(double z, double* o, int arm) const {
        double upper = INFINITY, maxneg = -INFINITY, m = 0.0, rate = 0.0;
        for (int j = 0; j < n; ++j) {
            const auto a = nodes[j];
            const double x = a.x;
            if (x > 0.0) upper = std::min(upper, std::log1p(z * x / a.w) / x);
            else if (x == 0.0) upper = std::min(upper, z / a.w);
            else { m += a.w / x; rate += a.w / x / x; maxneg = std::max(maxneg, x); }
        }
        if (!std::isfinite(upper)) {
            if (m + z >= 0.0) { o[arm] = o[10 + arm] = rate; o[2 + arm] = 1.0; return 0; }
            upper = (z / m > -1.0 ? std::log1p(z / m) : std::log((z + m) / m)) / maxneg;
        }
        if (!(upper > 0.0 && std::isfinite(upper))) return 16;
        double t = std::min(z, upper);
        for (int method = 0; method < 2; ++method) {
            double lo = 0.0, hi = method ? INFINITY : upper;
            for (;;) {
                const Eval v = at(t, method != 0);
                ++o[14 + method];
                const double f = v.g - z, I = t * z - v.k;
                if (std::isnan(f) || std::isnan(I)) return 32;
                if (f > 0.0) hi = t; else lo = t;
                if (std::abs(f) <= 32.0 * std::numeric_limits<double>::epsilon() * (1.0 + z) ||
                    std::nextafter(lo, hi) >= hi) {
                    const double err = std::abs(t * f) / (1.0 + std::abs(I));
                    o[6] = std::max(o[6], err);
                    if (method) { o[10 + arm] = std::max(I, o[arm]); o[12 + arm] = t; }
                    else { o[arm] = std::max(0.0, I); o[7 + arm] = t; o[4 + arm] = t * std::sqrt(v.v); }
                    break;
                }
                double t1 = t - f / v.v;
                if (!std::isfinite(hi)) t1 = std::min(2.0 * t, t1);
                if (!(t1 > lo && t1 < hi)) t1 = std::isfinite(hi) ? lo * 0.5 + hi * 0.5 : 2.0 * t;
                if (!(t1 > 0.0 && std::isfinite(t1))) return 64;
                t = t1;
            }
        }
        return 0;
    }
};

static inline int solve(double observed, double variance, const std::vector<Atom>& atoms, double* out) {
    for (int k = 0; k < 20; ++k) out[k] = 0.0;
    if (!(variance > 0.0) || observed == 0.0) return 0;
    const double sign = observed < 0.0 ? -1.0 : 1.0;
    const double sd = std::sqrt(variance), z = std::abs(observed) / sd;
    Summary h, l, r;
    Majorant whole, both;
    double M = 0.0;
    for (const auto& a : atoms) {
        const double x = a.x * sign / sd, p = x * x * a.w;
        M = std::max(M, std::abs(x));
        h.add(x, p);
        (x > 0.0 ? r : l).add(x, p);
    }
    if (l.V > 0.0) {
        const double d = -l.right * l.V;
        l.delta += d;
        l.cross += d * l.h;
        l.right = 0.0;
    }
    whole.M = both.M = M;
    whole.add(h);
    both.add(l);
    both.add(r);
    out[9] = sign;
    out[16] = h.V;
    out[17] = h.h;
    out[18] = h.m2;
    out[19] = M;
    if (!(M > 0.0 && h.V > 0.0)) return 128;
    return whole.fit(z, out, 0) | both.fit(z, out, 1);
}
}  // namespace closed_axis

// =========================================================================
// 7. Conditional matched-mate molecular measurement + span/outer counts
// =========================================================================
namespace mates {
using coord = int64_t;
using V = std::array<double, 4>;

struct Products {
    double a = 0.0, b = 0.0, c = 0.0, d = 0.0;
    void add(double x) { d += 4.0 * c * x; c += 3.0 * b * x; b += 2.0 * a * x; a += x; }
};

struct Group {
    std::vector<coord> obs;
    double rate = 0.0;
    size_t off = 0;
};

struct Row {
    double mass = 0.0, observed = 0.0;
    int size = 0;
    V sum{};
};

struct Unit {
    double norm = 0.0, mean = 0.0, v = 0.0;
    std::array<double, 2> y{}, z{};
    void add(const V& p, double r) {
        const double a = r * p[0];
        norm += a * p[0];
        mean += a * p[1];
        v += r * p[1] * p[1];
        for (int i = 0; i < 2; ++i) {
            y[size_t(i)] += a * p[size_t(i + 2)];
            z[size_t(i)] += r * p[1] * p[size_t(i + 2)];
        }
    }
    int solve() {
        if (!(norm > 0.0)) return 1;
        mean /= norm;
        v -= mean * mean * norm;
        if (!(v > 0.0)) return 2;
        for (int j = 0; j < 2; ++j) {
            z[size_t(j)] = (z[size_t(j)] - y[size_t(j)] * mean) / v;
            y[size_t(j)] = y[size_t(j)] / norm - mean * z[size_t(j)];
        }
        return 0;
    }
    V subtract(V p) const {
        for (int k = 0; k < 2; ++k) p[size_t(k + 2)] -= p[0] * y[size_t(k)] + p[1] * z[size_t(k)];
        return p;
    }
};

static inline int run_site(
    const int32_t* a, const int32_t* b, coord n, coord c, int r,
    const float* B, const double* F, coord lo, coord hi,
    double* out, double* cert
) {
    for (int k = 0; k < 14; ++k) out[k] = 0.0;
    for (int k = 0; k < 20; ++k) cert[k] = 0.0;
    const int w = 2 * r + 1;
    const coord origin = c - r, left = std::max(origin, lo), right = std::min(c + r + 1, hi);
    if (left >= right) return 0;
    const int start = int(left - origin), N = int(right - left);
    auto live = [&](coord p) { return p >= 0 && p < N; };
    auto begin_pos = [&](const int32_t* v, coord p) {
        coord x = 0, y = n;
        while (x < y) {
            const coord m = x + (y - x) / 2;
            if (v[2 * m] < p) x = m + 1; else y = m;
        }
        return x;
    };
    std::map<coord, Group> groups;
    int64_t n_cuts_site = 0, n_mol = 0, n_pair = 0;
    for (int s = 0; s < 2; ++s) {
        const int32_t* v = s ? b : a;
        for (coord m = begin_pos(v, left), end = begin_pos(v, right); m < end; ++m) {
            const coord x = coord(v[2 * m + s]) - left;
            const coord y = coord(v[2 * m + 1 - s]) - left;
            ++n_cuts_site;
            if (s && live(x)) continue;
            ++n_mol;
            n_pair += int64_t(live(x) && live(y));
            groups[y - x].obs.push_back(x);
        }
    }
    out[13] = double(n_pair);
    if (n_mol + n_pair != n_cuts_site) return 1;
    if (!n_mol) return 0;

    std::vector<V> f(static_cast<size_t>(N));
    double outer = 0.0;
    for (int i = 0; i < N; ++i) {
        const int j = i + start;
        const double xv = double(2 * i + 1 - N) / double(N);
        if (!(B[j] > 0.0f)) return 2;
        outer += double(B[j]);
        f[size_t(i)] = {xv, xv * xv, -F[j], 0.5 * ((j + 1 < w ? F[j + 1] : 0.0) - (j > 0 ? F[j - 1] : 0.0))};
    }
    outer /= double(N);
    auto value = [&](coord p) { return live(p) ? double(B[start + p]) : outer; };

    coord end_c = 0;
    size_t size = 0;
    coord min_diff = N, prev = 0;
    bool extra = false;
    int64_t n_atoms = 0;
    for (auto& [g, q] : groups) {
        if (size) {
            const coord t = g - prev;
            min_diff = std::min(min_diff, t);
            extra |= (t == N - 1);
        }
        prev = g;
        q.off = size - ((size && g < end_c) ? size_t(end_c - g) : 0);
        end_c = g + N;
        size = q.off + size_t(N);
        double mass = 0.0;
        for (int i = 0; i < N; ++i) {
            mass += value(i) * value(i + g);
            if (!live(i - g)) mass += value(i) * value(i - g);
        }
        q.rate = double(q.obs.size()) / mass;
        n_atoms += 2 * N - std::max(coord(0), N - std::abs(g));
    }
    if (N <= 3 || min_diff >= N - 1 || (min_diff == N - 2 && !extra)) return 0;

    std::vector<Row> R(size * 2);
    auto row_at = [&](const Group& q, int i, int s) -> Row& {
        return R[q.off + (s ? size + size_t(N - 1 - i) : size_t(i))];
    };
    for (auto& [g, q] : groups) {
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i < N; ++i) {
                auto& k = row_at(q, i, s);
                const double m = q.rate * value(i);
                k.mass += m;
                ++k.size;
                for (int j = 0; j < 4; ++j) k.sum[size_t(j)] += m * f[size_t(i)][size_t(j)];
            }
        }
        for (coord x : q.obs) {
            if (live(x)) ++row_at(q, int(x), 0).observed;
            if (live(x + g)) ++row_at(q, int(x + g), 1).observed;
        }
    }
    for (auto& u : R) {
        if (u.mass > 0.0) {
            for (auto& v : u.sum) v /= u.mass;
        }
    }
    auto delta = [&](const Group& q, coord i, int s) {
        V p{};
        if (live(i)) {
            const auto& k = row_at(q, int(i), s);
            if (k.size > 1) {
                for (int t = 0; t < 4; ++t) p[size_t(t)] = f[size_t(i)][size_t(t)] - k.sum[size_t(t)];
            }
        }
        return p;
    };
    Unit h;
    for (auto& [g, q] : groups) {
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i < N; ++i) {
                const double mass = q.rate * value(i);
                const double p = mass * value(i + (s ? -g : g));
                h.add(delta(q, i, s), p);
            }
        }
    }
    const int ok = h.solve();
    if (ok) return 4 * ok;

    Products signal, precision;
    double cov = 0.0, slope = 0.0, d = 0.0, dd = 0.0, xy = 0.0, xx = 0.0;
    std::vector<closed_axis::Atom> atom;
    atom.reserve(static_cast<size_t>(n_atoms));
    for (auto& [g, q] : groups) {
        double v_g = 0.0, g3 = 0.0, g4 = 0.0, low = INFINITY, high = -INFINITY;
        auto mark = [&](coord i) {
            const V x = h.subtract(delta(q, i, 0));
            const V y = h.subtract(delta(q, i + g, 1));
            return std::array<double, 2>{x[2] + y[2], x[3] + y[3]};
        };
        auto emit = [&](coord i) {
            const auto [x, y] = mark(i);
            const double a_w = q.rate * value(i) * value(i + g), b_w = a_w * x * x;
            atom.push_back({x, a_w});
            v_g += b_w;
            g3 += b_w * x;
            g4 += b_w * x * x;
            cov += a_w * x * y;
            slope += a_w * y * y;
            low = std::min(low, x);
            high = std::max(high, x);
        };
        for (int i = 0; i < N; ++i) {
            emit(i);
            if (!live(i - g)) emit(i - g);
        }
        v_g /= double(q.obs.size());
        out[2] += g3;
        out[3] += g4;
        out[4] += low * double(q.obs.size());
        out[5] += high * double(q.obs.size());
        for (coord i : q.obs) {
            const auto [x, y] = mark(i);
            signal.add(x);
            precision.add(v_g);
            d += y;
            dd += y * y;
            xy += x * y;
            xx += x * x;
        }
    }
    if (atom.size() != size_t(n_atoms)) return 16;
    const double v = precision.a, u = signal.a;
    const double beta = v > 0.0 ? cov / v : 0.0;
    const double residual = slope - beta * cov;
    const double eps_t = std::numeric_limits<double>::epsilon() * double(atom.size() + size_t(n_cuts_site) + size_t(w));
    out[0] = u;
    out[1] = v;
    out[6] = (residual > eps_t * slope)
        ? ((d - beta * u) * (d - beta * u) - (dd - beta * (2.0 * xy - beta * xx))) / residual
        : 0.0;
    out[7] = signal.b;
    out[8] = signal.c;
    out[9] = signal.d;
    out[10] = precision.b;
    out[11] = precision.c;
    out[12] = precision.d;
    return closed_axis::solve(u, v, atom, cert) * 32;
}

static inline void span_counts(
    const int32_t* cuts, int64_t n_cuts,
    const int32_t* mid, const int32_t* left, const int32_t* right, int64_t n_frag,
    const int32_t* center, const int32_t* half_width, int n_sites, int radius, int nfr,
    int32_t* out_T, int32_t* out_Nsp, int32_t* out_Nloc, int32_t* out_Nout,
    double* out_span_mean, double* out_span_var
) {
    const int64_t width = 2 * int64_t(radius) + 1;
    auto range_bounds = [](const int32_t* arr, int64_t n_arr, int64_t lo, int64_t hi)
        -> std::pair<const int32_t*, const int32_t*> {
        if (n_arr <= 0 || !arr || hi < INT32_MIN || lo > INT32_MAX || lo > hi) {
            return {arr, arr};
        }
        const int32_t lo32 = int32_t(std::max<int64_t>(INT32_MIN, lo));
        const int32_t hi32 = int32_t(std::min<int64_t>(INT32_MAX, hi));
        const auto a = std::lower_bound(arr, arr + n_arr, lo32);
        const auto b = std::upper_bound(a, arr + n_arr, hi32);
        return {a, b};
    };
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n_sites >= 64)
#endif
    for (int i = 0; i < n_sites; ++i) {
        const int64_t c = center[i], r = radius, hw = half_width[i];
        const auto [first, last] = range_bounds(cuts, n_cuts, c - r, c + r);
        const auto [ol, oh] = range_bounds(cuts, n_cuts, c - 5 * r, c + 5 * r);
        const auto [mf, ml] = range_bounds(mid, n_frag, c - r, c + r);
        const int64_t begin_f = mf - mid;
        const int64_t end_f = ml - mid;
        out_T[i] = int32_t(last - first);
        out_Nout[i] = int32_t((first - ol) + (oh - last));
        int32_t n_loc = 0, n_sp = 0;
        double sm = 0.0, sv = 0.0;
        for (int64_t j = begin_f; j < end_f; ++j) {
            const int64_t l = left[j], h = right[j], flen = h - l;
            if (flen > 0 && flen <= nfr) {
                ++n_loc;
                if (l < c - hw && h > c + hw) ++n_sp;
                const int64_t poss = std::clamp<int64_t>(flen - 2 * hw - 1, 0, width);
                const double p = double(poss) / double(width);
                sm += p;
                sv += p * (1.0 - p);
            }
        }
        out_Nloc[i] = n_loc;
        out_Nsp[i] = n_sp;
        out_span_mean[i] = sm;
        out_span_var[i] = sv;
    }
}
}  // namespace mates

}  // namespace intaglio_fp

extern "C" {

int64_t intaglio_fp_edges(
    const uint8_t* seq, int64_t length,
    const int32_t* positions, const int32_t* counts, int64_t n,
    int32_t* pairs, uint8_t* codes, int64_t* audit
) {
    if (length <= 0 || n <= 0 || !seq || !positions || !counts || !pairs || !codes || !audit) {
        return 0;
    }
    try {
        return intaglio_fp::extract_edges(seq, length, positions, counts, n, pairs, codes, audit);
    } catch (...) {
        return -1;
    }
}

void intaglio_fp_sign_weighted_order1(
    const uint8_t* code, const double* labels, int64_t n,
    const double* coef, double* gradient, double* loss
) {
    if (n <= 0 || !code || !labels || !coef || !gradient || !loss) return;
    try {
        intaglio_fp::sign_weighted_order1(code, labels, n, coef, gradient, loss);
    } catch (...) {
    }
}

void intaglio_fp_pack_fit(
    const uint8_t* code, const double* labels, int64_t rows,
    const double* theta, double* gradient, double* value
) {
    if (rows <= 0 || !code || !labels || !theta || !gradient || !value) return;
    try {
        intaglio_fp::packed_field::pack_fit(code, labels, rows, theta, gradient, value);
    } catch (...) {
    }
}

void intaglio_fp_clustered(
    const unsigned char* dna, int64_t len,
    const int32_t* L, const int32_t* R, int64_t rows,
    const double* weight, const double* a, const double* b,
    double* coeff, double* scatter, int64_t* audit
) {
    if (len <= 0 || rows <= 0 || !dna || !L || !R || !weight || !a || !b || !coeff || !scatter || !audit) {
        return;
    }
    try {
        intaglio_fp::signature::clustered(dna, len, L, R, rows, weight, a, b, coeff, scatter, audit);
    } catch (...) {
    }
}

void intaglio_fp_pack_field(const double* field, double* table) {
    if (!field || !table) return;
    try {
        intaglio_fp::track_pred::pack_field(field, table);
    } catch (...) {
    }
}

void intaglio_fp_table_predict(
    const unsigned char* s, int64_t len, const int32_t* pos, int n, int r,
    double dose, const double* packed_table, float* result
) {
    if (len <= 0 || n <= 0 || r < 0 || !s || !pos || !packed_table || !result) return;
    try {
        intaglio_fp::track_pred::predict_sites(s, len, pos, n, r, dose, packed_table, result);
    } catch (...) {
    }
}

int intaglio_fp_mate_marks(
    const int32_t* a, const int32_t* b, int64_t n,
    const int32_t* center, int nsites, int r,
    const float* bias, const double* kernel, int64_t low, int64_t high,
    double* out, double* cert
) {
    if (nsites <= 0) return 0;
    if (r < 0 || n < 0 || !center || !bias || !kernel || !out || !cert) return -1;
    if (n > 0 && (!a || !b)) return -1;
    if (2 * int64_t(r) + 1 > (1 << 24)) return -1;
    int failure = 0;
    const size_t w = static_cast<size_t>(2 * int64_t(r) + 1);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) reduction(|:failure) if (nsites >= 32)
#endif
    for (int j = 0; j < nsites; ++j) {
        try {
            failure |= intaglio_fp::mates::run_site(
                a, b, n, center[j], r, bias + w * size_t(j), kernel + w * size_t(j),
                low, high, out + size_t(j) * 14, cert + size_t(j) * 20
            );
        } catch (...) {
            failure |= 1;
        }
    }
    return failure;
}

void intaglio_fp_span_counts(
    const int32_t* cuts, int64_t n_cuts,
    const int32_t* mid, const int32_t* left, const int32_t* right, int64_t n_frag,
    const int32_t* center, const int32_t* half_width, int n_sites, int radius, int nfr,
    int32_t* out_T, int32_t* out_Nsp, int32_t* out_Nloc, int32_t* out_Nout,
    double* out_span_mean, double* out_span_var
) {
    if (n_sites <= 0 || radius < 0 || radius > (1 << 23) || n_cuts < 0 || n_frag < 0) return;
    if (!center || !half_width || !out_T || !out_Nsp || !out_Nloc || !out_Nout || !out_span_mean || !out_span_var) {
        return;
    }
    if (n_cuts > 0 && !cuts) return;
    if (n_frag > 0 && (!mid || !left || !right)) return;
    try {
        intaglio_fp::mates::span_counts(
            cuts, n_cuts, mid, left, right, n_frag, center, half_width,
            n_sites, radius, nfr, out_T, out_Nsp, out_Nloc, out_Nout, out_span_mean, out_span_var
        );
    } catch (...) {
    }
}

}  // extern "C"
