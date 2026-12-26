// INTAGLIO v0.14.8 — Optional CUDA Bit-Packed Spectral & OPK Kernels (int64_t CSR pointers, --fmad=false).
// Compiled lazily at runtime via CuPy RawModule when a CUDA GPU is present; zero build-time nvcc dependency.
// Compile macros: AX/AY in {unsigned int, unsigned long long}, BX/BY = bit width of col/row index.
using I = int;
using L = long long;
using U = unsigned long long;
using V = unsigned int;

template<class Word, int Bits>
struct Codec {
    using T = Word;
    static constexpr int S = 8 * sizeof(T) - 4;
    static constexpr T MASK = (T(1) << Bits) - 1;
    static constexpr T KEEP = (T(1) << S) - 1;
    __device__ static I index(T x) { return I(x & MASK); }
    __device__ static V count(T x) { return 1u + V((x & KEEP) >> Bits); }
    __device__ static V stamp(T x) { return V(x >> S); }
    __device__ static T zip(I j, V x, V q = 0) { return T(j) | (T(x - 1u) << Bits) | (T(q) << S); }
    __device__ static T set(T x, V q) { return (x & KEEP) | (T(q) << S); }
};

using A = Codec<AX, BX>;
using B = Codec<AY, BY>;
using R = typename A::T;
using C = typename B::T;

constexpr U H1 = 0x9E3779B97F4A7C15ULL;
constexpr U H2 = 0xBF58476D1CE4E5B9ULL;
constexpr U H3 = 0x94D049BB133111EBULL;

__device__ inline U mix64(U x) {
    x = (x ^ (x >> 30)) * H2;
    x = (x ^ (x >> 27)) * H3;
    return x ^ (x >> 31);
}

__device__ inline float unit_val(V x, double t) { return float(double(x) * t); }
__device__ inline float weight_val(V x, double t, float a, float b) { return unit_val(x, t) * (a * b); }

__device__ inline V mask4(U h, I j, const I *g, const U *seeds) {
    V s = 0;
    #pragma unroll
    for (I u = 0; u < 4; ++u) {
        U z = h ^ (U(g[4LL * j + u]) * H2) ^ ((seeds[u] * H1) ^ H2);
        s |= V(mix64(z) & 1ULL) << u;
    }
    return s;
}

// ---- Tape encode, content hash, sign stamping, and slab transpose ----
extern "C" __global__ void encode(
    I n, I p, L shift, const L *rp, const I *ix, const float *x, R *y, I *df, U *bad
) {
    I k = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (k >= n) return;
    I lane = threadIdx.x % 32;
    for (L q = rp[k] + lane; q < rp[k + 1]; q += 32) {
        L z = q - shift;
        I j = ix[z];
        float v = x[z];
        if (j < 0 || j >= p || (q > rp[k] && ix[z - 1] >= j) || !(v >= 1.f && v <= 16777216.f && floorf(v) == v)) {
            atomicAdd(bad, 1ULL);
            continue;
        }
        R a = A::zip(j, V(v));
        if (A::index(a) != j || A::count(a) != V(v) || A::stamp(a) != 0) {
            atomicAdd(bad, 1ULL);
            continue;
        }
        y[q] = a;
        atomicAdd(&df[j], 1);
    }
}

extern "C" __global__ void key(I n, const L *r, const R *v, const double *d, const I *rank, U *out) {
    I i = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    I lane = threadIdx.x % 32;
    U z = 0;
    for (L q = r[i] + lane; q < r[i + 1]; q += 32) {
        R u = v[q];
        I j = A::index(u);
        float f = unit_val(A::count(u), d[i]);
        U h = (U(rank[j]) * H1) ^ (U(nearbyint(double(f) * 1024.0)) * H2);
        z += (h ^ (h >> 30)) * H3;
    }
    for (I u = 16; u > 0; u /= 2) z += __shfl_down_sync(0xffffffff, z, u);
    if (!lane) out[i] = mix64(z ^ (U(r[i + 1] - r[i]) * H1));
}

extern "C" __global__ void stamp(I n, const L *r, R *v, const U *h, const I *g, const U *seeds) {
    I i = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    I lane = threadIdx.x % 32;
    for (L q = r[i] + lane; q < r[i + 1]; q += 32) {
        R u = v[q];
        v[q] = A::set(u, mask4(h[i], A::index(u), g, seeds));
    }
}

extern "C" __global__ void restamp(I p, const L *r, C *v, const U *h, const I *g, const U *seeds) {
    I j = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (j >= p) return;
    I lane = threadIdx.x % 32;
    for (L q = r[j] + lane; q < r[j + 1]; q += 32) {
        C z = v[q];
        v[q] = B::set(z, mask4(h[B::index(z)], j, g, seeds));
    }
}

extern "C" __global__ void mark(I n, I p, const L *r, const R *v, V *maps) {
    I k = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (k >= n) return;
    I lane = threadIdx.x % 32;
    L off = L(k / 32) * p;
    V bit = V(1) << (k % 32);
    for (L q = r[k] + lane; q < r[k + 1]; q += 32) atomicOr(maps + off + A::index(v[q]), bit);
}

extern "C" __global__ void prefix(I blocks, I p, const V *maps, L *positions, L *next) {
    L j = L(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= p) return;
    L h = next[j];
    for (I b = 0; b < blocks; ++b) {
        L k = L(b) * p + j;
        positions[k] = h;
        h += __popc(maps[k]);
    }
    next[j] = h;
}

extern "C" __global__ void populate(I n, I p, I start, const L *r, const R *v, const V *maps, const L *positions, C *y) {
    I k = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (k >= n) return;
    I lane = threadIdx.x % 32;
    L off = L(k / 32) * p;
    V below = (V(1) << (k % 32)) - 1u;
    for (L q = r[k] + lane; q < r[k + 1]; q += 32) {
        R u = v[q];
        L h = off + A::index(u);
        L t = positions[h] + __popc(maps[h] & below);
        y[t] = B::zip(start + k, A::count(u), A::stamp(u));
    }
}

// ---- SpMM (k=1, k=4 signed, k=8) & slab unpack ----
template<class Codec, bool Rev, int D, bool Signed>
__device__ void multiply_impl(
    I n, const L *ptr, const typename Codec::T *tape, const double *depth,
    const float *a, const float *b, const double *x, double *y
) {
    I r = (L(blockDim.x) * blockIdx.x + threadIdx.x) / 32;
    if (r >= n) return;
    I lane = threadIdx.x % 32;
    double u[D] = {};
    for (L k = ptr[r] + lane; k < ptr[r + 1]; k += 32) {
        auto w = tape[k];
        I j = Codec::index(w);
        I row = Rev ? j : r;
        I col = Rev ? r : j;
        double q = double(weight_val(Codec::count(w), depth[row], a[row], b[col]));
        const double *v = x + L(D) * j;
        #pragma unroll
        for (I s = 0; s < D; ++s) {
            u[s] += (Signed && ((Codec::stamp(w) >> s) & 1u) ? -q : q) * v[s];
        }
    }
    #pragma unroll
    for (int t = 16; t > 0; t /= 2) {
        #pragma unroll
        for (I s = 0; s < D; ++s) u[s] += __shfl_down_sync(0xffffffff, u[s], t);
    }
    if (!lane) {
        #pragma unroll
        for (I s = 0; s < D; ++s) y[L(D) * r + s] = u[s];
    }
}

#define DECL_MUL(name, CD, Rev, D, Signed) \
extern "C" __global__ void name(I n, const L *ptr, const typename CD::T *tape, const double *depth, const float *a, const float *b, const double *x, double *y) { \
    multiply_impl<CD, Rev, D, Signed>(n, ptr, tape, depth, a, b, x, y); \
}
DECL_MUL(left1, A, false, 1, false)
DECL_MUL(right1, B, true, 1, false)
DECL_MUL(left4, A, false, 4, true)
DECL_MUL(right4, B, true, 4, true)
DECL_MUL(left8, A, false, 8, false)
DECL_MUL(right8, B, true, 8, false)

template<class Codec, bool Rev>
__device__ void unpack_impl(
    I nr, const L *r, const typename Codec::T *y, const double *depth,
    const float *a, const float *b, const I *sel, const L *rp, I *jout, float *out
) {
    I h = blockIdx.x;
    if (h >= nr) return;
    I i = sel[h];
    L base = rp[h];
    for (L k = r[i] + threadIdx.x; k < r[i + 1]; k += blockDim.x) {
        auto e = y[k];
        I j = Codec::index(e);
        I row = Rev ? j : i;
        I col = Rev ? i : j;
        L t = base + (k - r[i]);
        jout[t] = j;
        out[t] = weight_val(Codec::count(e), depth[row], a[row], b[col]);
    }
}

extern "C" __global__ void extract_A(I nr, const L *r, const R *y, const double *depth, const float *a, const float *b, const I *sel, const L *rp, I *jout, float *out) {
    unpack_impl<A, false>(nr, r, y, depth, a, b, sel, rp, jout, out);
}
extern "C" __global__ void extract_B(I nr, const L *r, const C *y, const double *depth, const float *a, const float *b, const I *sel, const L *rp, I *jout, float *out) {
    unpack_impl<B, true>(nr, r, y, depth, a, b, sel, rp, jout, out);
}

// ---- Moments, row sums, dense projections & grouped matmul ----
struct PosSum {
    double sum, err;
    __device__ void add(double x) {
        double q = sum + x;
        err += (sum >= x) ? ((sum - q) + x) : ((x - q) + sum);
        sum = q;
    }
    __device__ double val() const { return sum + err; }
};

template<class Code, bool Rev>
struct EncodedOps {
    const L *r;
    const typename Code::T *x;
    const double *rat;
    const float *a;
    const float *b;
    __device__ double load(I i, L k, I &j) const {
        auto y = x[k];
        j = Code::index(y);
        I h = Rev ? j : i;
        I t = Rev ? i : j;
        return double(weight_val(Code::count(y), rat[h], a[h], b[t]));
    }
    __device__ void moments(I n, double *m2, double *m4, double *pairs) const {
        L iz = L(blockIdx.x) * blockDim.x + threadIdx.x;
        if (iz >= n) return;
        I i = I(iz), t = 0, count = 0;
        double z = 0.0, h = 0.0;
        PosSum S{0.0, 0.0}, Bacc{0.0, 0.0};
        for (L k = r[i]; k < r[i + 1]; ++k) {
            double y = load(i, k, t);
            double s = y * y;
            z += s;
            h += s * s;
            if (pairs) {
                Bacc.add(s * S.val());
                S.add(s);
                count += (s > 0.0);
            }
        }
        m2[i] = z;
        m4[i] = h;
        if (pairs) {
            double v = 2.0 * Bacc.val();
            pairs[i] = ((count >= 2) == (v > 0.0) && (count > 0) == (z > 0.0)) ? v : -1.0;
        }
    }
    __device__ void sums(I n, const double *col, double *u, double *v) const {
        I i = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
        if (i >= n) return;
        I lane = threadIdx.x % 32;
        double z = 0.0, h = 0.0;
        for (L k = r[i] + lane; k < r[i + 1]; k += 32) {
            I t = 0;
            double y = load(i, k, t);
            z += y;
            h += y * y * col[t];
        }
        for (I l = 16; l > 0; l /= 2) {
            z += __shfl_down_sync(0xffffffff, z, l);
            h += __shfl_down_sync(0xffffffff, h, l);
        }
        if (!lane) { u[i] = z; v[i] = h; }
    }
    __device__ void scaled(I n, I w, const double *Y, double *O) const {
        I i = blockIdx.x * blockDim.y + threadIdx.y;
        I t = blockIdx.y * blockDim.x + threadIdx.x;
        if (i >= n || t >= w) return;
        double z = 0.0;
        for (L k = r[i]; k < r[i + 1]; ++k) {
            I j = 0;
            double v = load(i, k, j);
            z += v * Y[L(j) * w + t];
        }
        O[L(i) * w + t] = z;
    }
    __device__ void grouped(I n, I w, const I *g, const double *v, double *y) const {
        L iz = L(blockIdx.x) * blockDim.x + threadIdx.x;
        if (iz >= n) return;
        I i = I(iz);
        for (L k = r[i]; k < r[i + 1]; ++k) {
            I j = 0;
            double q = load(i, k, j);
            y[L(i) * w + g[j]] += q * v[j];
        }
    }
};

extern "C" __global__ void moments_A(I n, const L *r, const R *x, const double *rat, const float *a, const float *b, double *u, double *v, double *w) { EncodedOps<A, false>{r, x, rat, a, b}.moments(n, u, v, w); }
extern "C" __global__ void sums_A(I n, const L *r, const R *x, const double *rat, const float *a, const float *b, const double *y, double *u, double *v) { EncodedOps<A, false>{r, x, rat, a, b}.sums(n, y, u, v); }
extern "C" __global__ void scaled_A(I n, const L *r, const R *x, const double *rat, const float *a, const float *b, int w, const double *y, double *o) { EncodedOps<A, false>{r, x, rat, a, b}.scaled(n, w, y, o); }
extern "C" __global__ void grouped_A(I n, const L *r, const R *x, const double *rat, const float *a, const float *b, int w, const I *g, const double *y, double *o) { EncodedOps<A, false>{r, x, rat, a, b}.grouped(n, w, g, y, o); }
extern "C" __global__ void moments_B(I n, const L *r, const C *x, const double *rat, const float *a, const float *b, double *u, double *v, double *w) { EncodedOps<B, true>{r, x, rat, a, b}.moments(n, u, v, w); }
extern "C" __global__ void sums_B(I n, const L *r, const C *x, const double *rat, const float *a, const float *b, const double *y, double *u, double *v) { EncodedOps<B, true>{r, x, rat, a, b}.sums(n, y, u, v); }
extern "C" __global__ void scaled_B(I n, const L *r, const C *x, const double *rat, const float *a, const float *b, int w, const double *y, double *o) { EncodedOps<B, true>{r, x, rat, a, b}.scaled(n, w, y, o); }
extern "C" __global__ void grouped_B(I n, const L *r, const C *x, const double *rat, const float *a, const float *b, int w, const I *g, const double *y, double *o) { EncodedOps<B, true>{r, x, rat, a, b}.grouped(n, w, g, y, o); }

// ---- OPK projection pass1 & pass2 (int64_t CSR/CSC pointers, bit-exact source entry order) ----
extern "C" __global__ void opk_load(
    I m, I d, I b, const L *ptr, const C *rec, const double *inv, const I *ids, const double *Z,
    double *sum, double *sq, L *nnz, double *W, double *batch
) {
    I i = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    I q = blockIdx.y * 32 + (threadIdx.x % 32);
    if (i >= m || q >= d) return;
    double a = 0.0, h = 0.0, z = 0.0;
    L beg = ptr[i], end = ptr[i + 1];
    for (L k = beg; k < end; ++k) {
        auto y = rec[k];
        I row = B::index(y);
        double r = double(B::count(y)) * inv[row];
        z += r * Z[L(row) * d + q];
        if (q == 0) {
            a += r;
            h += r * r;
            if (b > 1) batch[L(ids[row]) * m + i] += r;
        }
    }
    if (q == 0) {
        sum[i] = a;
        sq[i] = h;
        nnz[i] = end - beg;
    }
    W[L(i) * d + q] = z;
}

extern "C" __global__ void opk_predict(
    I m, I d, const L *ptr, const R *rec, const double *inv, const double *W,
    const double *mean, const double *scale, const double *Z, double *out
) {
    I i = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    I q = blockIdx.y * 32 + (threadIdx.x % 32);
    if (i >= m || q >= d) return;
    double a = 0.0, h = 0.0, u = inv[i];
    L beg = ptr[i], end = ptr[i + 1];
    for (L k = beg; k < end; ++k) {
        auto y = rec[k];
        I col = A::index(y);
        double r = double(A::count(y)) * u;
        a += r * W[L(col) * d + q];
        h += r * r * scale[col];
    }
    out[L(i) * d + q] = (a - mean[q]) - h * Z[L(i) * d + q];
}
