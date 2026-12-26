// INTAGLIO v0.14.9 - Optional CuPy/NVRTC CUDA Kernels (int64_t CSR/CSC pointers, --fmad=false).
using I = int;
using L = long long;
using V = unsigned int;
using U = unsigned long long;

template<class Word, int Bits>
struct Codec {
    using T = Word;
    static constexpr Word MASK = (Word(1) << Bits) - Word(1);
    static __device__ __forceinline__ I index(Word w) { return I(w & MASK); }
    static __device__ __forceinline__ V count(Word w) { return V((w >> Bits) & Word(0x00ffffffu)) + 1u; }
    static __device__ __forceinline__ Word zip(I i, V c) {
        return Word(V(i)) | (Word(c - 1u) << Bits);
    }
};

using A = Codec<AX, BX>;
using B = Codec<AY, BY>;
using R = typename A::T;
using C = typename B::T;

static __device__ __forceinline__ float unit_val(V count, double inv_depth) {
    return float(double(count) * inv_depth);
}

static __device__ __forceinline__ float weight_val(V count, double inv_depth, float row_w, float col_w) {
    return unit_val(count, inv_depth) * (row_w * col_w);
}

// ---- Tape encode & parallel 32-row-bitmap CSC transpose (int64_t pointers) ----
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
        if (A::index(a) != j || A::count(a) != V(v)) {
            atomicAdd(bad, 1ULL);
            continue;
        }
        y[q] = a;
        atomicAdd(&df[j], 1);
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
        y[t] = B::zip(start + k, A::count(u));
    }
}

// ---- Exact sparse column-pair dot products <C[fu], C[fv]> for deterministic Block-QVE ----
extern "C" __global__ void block_pair_dots(
    L n_pairs, const I *pair_u, const I *pair_v,
    const L *cp, const C *tape, const double *depth,
    const float *a, const float *b, double *out_dots
) {
    L tid = L(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_pairs) return;
    I fu = pair_u[tid], fv = pair_v[tid];
    L pa = cp[fu], a1 = cp[fu + 1];
    L pb = cp[fv], b1 = cp[fv + 1];
    float bu = b[fu], bv = b[fv];
    double dot = 0.0;
    while (pa < a1 && pb < b1) {
        C wa = tape[pa], wb = tape[pb];
        I ia = B::index(wa), ib = B::index(wb);
        if (ia == ib) {
            double xa = double(weight_val(B::count(wa), depth[ia], a[ia], bu));
            double xb = double(weight_val(B::count(wb), depth[ib], a[ib], bv));
            dot += xa * xb;
            ++pa; ++pb;
        } else if (ia < ib) {
            ++pa;
        } else {
            ++pb;
        }
    }
    out_dots[tid] = dot;
}

// ---- SpMM (k=1, k=8) & slab unpack ----
template<class Codec, bool Rev, int D>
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
            u[s] += q * v[s];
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

#define DECL_MUL(name, CD, Rev, D) \
extern "C" __global__ void name(I n, const L *ptr, const typename CD::T *tape, const double *depth, const float *a, const float *b, const double *x, double *y) { \
    multiply_impl<CD, Rev, D>(n, ptr, tape, depth, a, b, x, y); \
}
DECL_MUL(left1, A, false, 1)
DECL_MUL(right1, B, true, 1)
DECL_MUL(left8, A, false, 8)
DECL_MUL(right8, B, true, 8)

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
    __device__ __forceinline__ void add(double x) {
        double t = sum + x;
        err += (fabs(sum) >= fabs(x)) ? ((sum - t) + x) : ((x - t) + sum);
        sum = t;
    }
    __device__ __forceinline__ double val() const { return sum + err; }
};

template<class Code, bool Rev>
struct EncodedOps {
    const L *r;
    const typename Code::T *x;
    const double *rat;
    const float *a, *b;
    __device__ __forceinline__ double load(I i, L k, I &j) const {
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
            pairs[i] = (isfinite(z + v) && (count >= 2) == (v > 0.0) && (count > 0) == (z > 0.0)) ? v : -1.0;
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
        L i = L(blockIdx.x) * blockDim.y + threadIdx.y;
        L t = L(blockIdx.y) * blockDim.x + threadIdx.x;
        if (i >= n || t >= w) return;
        double z = 0.0;
        for (L k = r[i]; k < r[i + 1]; ++k) {
            I j = 0;
            double v = load(I(i), k, j);
            z += v * Y[L(j) * w + t];
        }
        O[i * w + t] = z;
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
    L p0 = ptr[i], p1 = ptr[i + 1];
    for (L k = p0; k < p1; ++k) {
        C w = rec[k];
        I r = B::index(w);
        double v = double(B::count(w)) * inv[r];
        z += v * Z[L(r) * d + q];
        if (!q) {
            a += v;
            h += v * v;
            if (b > 1) batch[L(ids[r]) * m + i] += v;
        }
    }
    W[L(i) * d + q] = z;
    if (!q) {
        sum[i] = a;
        sq[i] = h;
        nnz[i] = p1 - p0;
    }
}

extern "C" __global__ void opk_predict(
    I n, I d, const L *ptr, const R *rec, const double *inv,
    const double *W, const double *mean, const double *scale, const double *Z, double *out
) {
    I i = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    I q = blockIdx.y * 32 + (threadIdx.x % 32);
    if (i >= n || q >= d) return;
    double a = 0.0, s = 0.0, r_inv = inv[i];
    for (L k = ptr[i]; k < ptr[i + 1]; ++k) {
        R w = rec[k];
        I j = A::index(w);
        double v = double(A::count(w)) * r_inv;
        a += v * W[L(j) * d + q];
        s += v * v * scale[j];
    }
    out[L(i) * d + q] = (a - mean[q]) - s * Z[L(i) * d + q];
}
