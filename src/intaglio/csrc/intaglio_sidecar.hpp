// INTAGLIO Opt-In Organelle (chrM/Plastid) Base-Pileup & Het-SNP Sidecar Collectors
// Zero-overhead when disabled; bounded-RAM, read-order- and thread-count-invariant when enabled.
// Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. MIT License.
#pragma once

#include "intaglio_index.hpp"
#include "intaglio_barcode.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace intaglio_aligner {

// Recognize organelle contigs from .iidx flag OR canonical mitochondrial/plastid accession names
// (handles pre-built .iidx files where e.g. >NC_012920.1 had no FASTA description text).
inline bool is_organelle_contig_for_pileup(const ContigInfo& ci) {
    if (ci.is_organelle != 0U) return true;
    std::string ln;
    ln.reserve(ci.name.size());
    for (char c : ci.name) {
        ln.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (ln == "chrm" || ln == "mt" || ln == "chrmt" || ln == "m" ||
        ln == "mitochondrion" || ln == "mito" || ln == "chrc" ||
        ln == "pt" || ln == "pltd" || ln == "chrpt" || ln == "chrcp" ||
        ln == "chloroplast" || ln == "plastid" || ln == "chrmito" ||
        ln == "nc_012920.1" || ln == "nc_012920" ||
        ln == "nc_005089.1" || ln == "nc_005089" ||
        ln == "nc_000932.1" || ln == "nc_000932" ||
        ln == "nc_001665.2" || ln == "nc_001665" ||
        ln == "nc_002333.2" || ln == "nc_002333" ||
        ln == "nc_001328.1" || ln == "nc_001328") {
        return true;
    }
    return false;
}

// Forward-reference-oriented 4-bit nibble encoding per mate base:
//   0..3 = A,C,G,T (passes baseQ >= min_baseq)
//   4..7 = A,C,G,T (low-Q < min_baseq; preserves nucleotide identity for indel DP without emitting!)
//   15   = N / ambiguous base
inline void pack_mate_fwd_nibbles(
    const char* seq, int len,
    const char* qual, int qlen,
    uint8_t strand,
    int min_baseq,
    std::vector<uint8_t>& out_nibbles,
    uint32_t& out_qsum,
    uint64_t& out_hash,
    std::vector<uint8_t>* out_fwd_quals = nullptr
) {
    const size_t nbytes = (static_cast<size_t>(len) + 1U) >> 1U;
    out_nibbles.assign(nbytes, 0U);
    if (out_fwd_quals != nullptr) out_fwd_quals->resize(static_cast<size_t>(len));
    out_qsum = 0U;
    uint64_t h = 14695981039346656037ULL;
    const bool has_q = (qual != nullptr && qlen >= len);
    for (int k = 0; k < len; ++k) {
        const int src_i = (strand == 0U) ? k : (len - 1 - k);
        int8_t b = ascii_to_2bit(static_cast<uint8_t>(seq[src_i]));
        if (b >= 0 && strand != 0U) b = static_cast<int8_t>(3 - b);
        int q = 40;
        if (has_q) {
            q = static_cast<int>(static_cast<unsigned char>(qual[src_i])) - 33;
            if (q < 0) q = 0;
            if (q > 255) q = 255;
        }
        if (out_fwd_quals != nullptr) (*out_fwd_quals)[static_cast<size_t>(k)] = static_cast<uint8_t>(q);
        out_qsum += static_cast<uint32_t>(q);
        const uint8_t nib = (b >= 0) ? static_cast<uint8_t>((q >= min_baseq) ? b : (b + 4)) : 15U;
        if ((k & 1) == 0) {
            out_nibbles[static_cast<size_t>(k >> 1)] |= nib;
        } else {
            out_nibbles[static_cast<size_t>(k >> 1)] |= static_cast<uint8_t>(nib << 4);
        }
        h ^= static_cast<uint64_t>(nib + 1U);
        h *= 1099511628211ULL;
    }
    out_hash = h;
}

inline uint8_t get_nibble(const uint8_t* nibs, int k) {
    const uint8_t byte = nibs[static_cast<size_t>(k >> 1)];
    return (k & 1) == 0 ? (byte & 0x0FU) : ((byte >> 4) & 0x0FU);
}

// Exact indel-safe base-to-reference emitter for one mate aligned to [ref_start, ref_end)
// (linear genome 0-based coordinates; contig starts at coff).
// Calls emit(uint32_t rel_pos, uint8_t base_2b, uint8_t strand) for each aligned base passing baseQ.
template <typename EmitFn>
inline void emit_aligned_mate_obs(
    const MappedIndex& idx,
    uint64_t coff,
    uint64_t ref_start,
    uint64_t ref_end,
    uint8_t strand,
    int mate_ed,
    const uint8_t* fwd_nibs,
    int m,
    EmitFn&& emit
) {
    if (m <= 0 || ref_end <= ref_start || ref_start < coff) return;
    const uint64_t tlen_u64 = ref_end - ref_start;
    if (tlen_u64 > 4096ULL) return;
    const int n = static_cast<int>(tlen_u64);
    const uint64_t rel_base = ref_start - coff;

    // Fast path 1: exact match (mate_ed == 0) and equal length (~85% of reads)
    if (mate_ed == 0 && n == m) {
        for (int k = 0; k < m; ++k) {
            const uint8_t nib = get_nibble(fwd_nibs, k);
            if (nib < 4U) emit(static_cast<uint32_t>(rel_base + static_cast<uint64_t>(k)), nib, strand, k);
        }
        return;
    }

    // Extract reference 2-bit bases for [ref_start, ref_end)
    uint8_t ref_stack[512];
    std::vector<uint8_t> ref_vec;
    uint8_t* ref_b = ref_stack;
    if (n > 512) {
        ref_vec.resize(static_cast<size_t>(n));
        ref_b = ref_vec.data();
    }
    const uint64_t* s2 = idx.seq2bit();
    for (int j = 0; j < n; ++j) {
        const uint64_t gp = ref_start + static_cast<uint64_t>(j);
        ref_b[j] = static_cast<uint8_t>((s2[gp >> 5] >> ((gp & 31ULL) << 1)) & 3ULL);
    }

    // Fast path 2: equal length gapless mismatches (~13% of reads)
    if (n == m) {
        int mm = 0;
        for (int k = 0; k < m; ++k) {
            const uint8_t nib = get_nibble(fwd_nibs, k);
            if (nib >= 8U || (nib & 3U) != ref_b[k]) {
                ++mm;
            }
        }
        if (mm <= mate_ed) {
            for (int k = 0; k < m; ++k) {
                const uint8_t nib = get_nibble(fwd_nibs, k);
                if (nib < 4U) emit(static_cast<uint32_t>(rel_base + static_cast<uint64_t>(k)), nib, strand, k);
            }
            return;
        }
    }

    // General path: exact banded Levenshtein DP traceback for indels (~2% of reads)
    const int diff_len = (m >= n) ? (m - n) : (n - m);
    const int band = std::min(64, std::max(mate_ed + 2, diff_len + 2));
    const int W = 2 * band + 1;
    const size_t ncells = static_cast<size_t>(m + 1) * static_cast<size_t>(W);
    static constexpr int16_t INF16 = 10000;

    std::vector<int16_t> dp(ncells, INF16);
    std::vector<uint8_t> bt(ncells, 0U); // 0=diag, 1=up(ins in read), 2=left(del in read)

    auto idx_of = [&](int i, int j) -> size_t {
        return static_cast<size_t>(i) * static_cast<size_t>(W) + static_cast<size_t>(j - i + band);
    };
    dp[idx_of(0, 0)] = 0;
    for (int j = 1; j <= std::min(n, band); ++j) {
        dp[idx_of(0, j)] = static_cast<int16_t>(j);
        bt[idx_of(0, j)] = 2U;
    }
    for (int i = 1; i <= m; ++i) {
        const uint8_t qnib = get_nibble(fwd_nibs, i - 1);
        const int j_lo = std::max(0, i - band);
        const int j_hi = std::min(n, i + band);
        for (int j = j_lo; j <= j_hi; ++j) {
            int16_t best = INF16;
            uint8_t move = 0U;
            if (j > 0) {
                const int16_t cost = (qnib < 8U && (qnib & 3U) == ref_b[j - 1]) ? 0 : 1;
                const int16_t cand = static_cast<int16_t>(dp[idx_of(i - 1, j - 1)] + cost);
                best = cand;
                move = 0U;
            }
            if (j <= (i - 1) + band) {
                const int16_t cand = static_cast<int16_t>(dp[idx_of(i - 1, j)] + 1);
                if (cand < best) { best = cand; move = 1U; }
            }
            if (j > j_lo) {
                const int16_t cand = static_cast<int16_t>(dp[idx_of(i, j - 1)] + 1);
                if (cand < best) { best = cand; move = 2U; }
            }
            dp[idx_of(i, j)] = best;
            bt[idx_of(i, j)] = move;
        }
    }

    // Backtrack from (m, n)
    int ci = m, cj = n;
    if (std::abs(m - n) > band || dp[idx_of(m, n)] >= INF16) return;
    while (ci > 0 && cj > 0) {
        const uint8_t mv = bt[idx_of(ci, cj)];
        if (mv == 0U) {
            const uint8_t nib = get_nibble(fwd_nibs, ci - 1);
            if (nib < 4U) {
                emit(static_cast<uint32_t>(rel_base + static_cast<uint64_t>(cj - 1)), nib, strand, ci - 1);
            }
            --ci;
            --cj;
        } else if (mv == 1U) {
            --ci; // insertion in read
        } else {
            --cj; // deletion in read
        }
    }
}

// Shared helper to decode canonical barcode string for any resolved bc_id
inline std::string decode_barcode_str(
    uint32_t bc_id,
    bool use_wl,
    bool has_cb,
    const WhitelistTable* active_wl,
    const std::vector<std::string>& sidecar_nonwl_bcs,
    const std::string& bc_suffix = ""
) {
    if (!has_cb) return "BULK";
    if (use_wl) {
        static constexpr char BASES[4] = {'A', 'C', 'G', 'T'};
        const uint64_t code = active_wl->codes[bc_id];
        const int L = active_wl->bc_len;
        std::string s(static_cast<size_t>(L) + bc_suffix.size(), 'A');
        for (int p = 0; p < L; ++p) {
            s[static_cast<size_t>(p)] = BASES[(code >> (2 * (L - 1 - p))) & 3ULL];
        }
        if (!bc_suffix.empty()) {
            std::memcpy(&s[static_cast<size_t>(L)], bc_suffix.data(), bc_suffix.size());
        }
        return s;
    }
    return sidecar_nonwl_bcs[bc_id];
}

// Helper: write little-endian scalars cleanly
inline void write_u32_le(FILE* f, uint32_t v) {
    if (std::fwrite(&v, sizeof(uint32_t), 1, f) != 1) throw std::runtime_error("Sidecar write failed");
}

// ============================================================================
// 1. Organelle (chrM / Plastid) Strand-Aware Base-Pileup Collector
// ============================================================================
struct OrgPairRecord {
    uint32_t bc_id = 0;        // resolved wl_id / nonwl_id, or 0x80000000U | sidecar_ambig_idx
    uint32_t contig_id = 0;
    uint32_t frag_start = 0;   // pre-Tn5 contig-relative 0-based inclusive
    uint32_t frag_end = 0;     // pre-Tn5 contig-relative 0-based exclusive
    uint64_t r1_ref_start = 0; // linear genome 0-based
    uint64_t r1_ref_end = 0;
    uint64_t r2_ref_start = 0;
    uint64_t r2_ref_end = 0;
    uint32_t qsum = 0;
    uint64_t seq_hash = 0;
    uint16_t l1 = 0;
    uint16_t l2 = 0;
    uint8_t r1_strand = 0;
    uint8_t r1_ed = 0;
    uint8_t r2_ed = 0;
    uint8_t mapq = 0;
    std::vector<uint8_t> r1_nibs;
    std::vector<uint8_t> r2_nibs;
};

struct ChrMPileupStats {
    uint64_t n_reads_captured = 0;
    uint64_t n_unique_frags = 0;
    uint64_t n_entries = 0;
    uint64_t n_barcodes = 0;
};

class ChrMPileupCollector {
public:
    static constexpr size_t MAX_INMEM_RECS = 262144U; // ~24 MB cap before disk spill

    void init(const std::string& raw_out_path, int min_mapq, int min_baseq, const std::string& spill_base) {
        out_path_ = raw_out_path;
        min_mapq_ = min_mapq;
        min_baseq_ = min_baseq;
        spill_path_ = spill_base + "_chrm.spill";
        enabled_ = !out_path_.empty();
    }

    bool enabled() const { return enabled_; }

    void add(OrgPairRecord&& rec) {
        if (!enabled_) return;
        ++total_captured_;
        recs_.push_back(std::move(rec));
        if (recs_.size() >= MAX_INMEM_RECS) {
            flush_to_spill();
        }
    }

    ~ChrMPileupCollector() {
        if (spill_fp_) { std::fclose(spill_fp_); spill_fp_ = nullptr; }
        if (spilled_) std::remove(spill_path_.c_str());
    }

    ChrMPileupStats finalize(
        const MappedIndex& idx,
        bool use_wl,
        bool has_cb,
        const WhitelistTable* active_wl,
        const std::vector<std::string>& sidecar_nonwl_bcs,
        const std::vector<int32_t>& sidecar_resolved_ambig,
        const std::string& bc_suffix = ""
    ) {
        ChrMPileupStats st{};
        if (!enabled_) return st;
        st.n_reads_captured = total_captured_;

        if (spilled_) {
            flush_to_spill();
            if (spill_fp_) { std::fclose(spill_fp_); spill_fp_ = nullptr; }
            load_all_from_spill();
        }

        // 1. Resolve deferred ambiguous whitelist barcodes & filter unresolved
        size_t keep = 0;
        for (size_t i = 0; i < recs_.size(); ++i) {
            auto& r = recs_[i];
            if (r.bc_id & 0x80000000U) {
                const int32_t rid = sidecar_resolved_ambig[r.bc_id & 0x7FFFFFFFU];
                if (rid < 0) continue;
                r.bc_id = static_cast<uint32_t>(rid);
            }
            if (keep != i) recs_[keep] = std::move(r);
            ++keep;
        }
        recs_.resize(keep);

        // 2. Single deterministic sort by (canonical_bc, contig_id, frag_start, frag_end, mapq, qsum, hash)
        //    performs exact PCR deduplication AND barcode grouping in ONE pass!
        auto bc_less = [&](uint32_t a, uint32_t b) -> bool {
            if (a == b) return false;
            if (use_wl || !has_cb) return a < b;
            return sidecar_nonwl_bcs[a] < sidecar_nonwl_bcs[b];
        };
        std::sort(recs_.begin(), recs_.end(), [&](const OrgPairRecord& a, const OrgPairRecord& b) {
            if (a.bc_id != b.bc_id) return bc_less(a.bc_id, b.bc_id);
            if (a.contig_id != b.contig_id) return a.contig_id < b.contig_id;
            if (a.frag_start != b.frag_start) return a.frag_start < b.frag_start;
            if (a.frag_end != b.frag_end) return a.frag_end < b.frag_end;
            if (a.mapq != b.mapq) return a.mapq > b.mapq;
            if (a.qsum != b.qsum) return a.qsum > b.qsum;
            return a.seq_hash < b.seq_hash;
        });

        // Keep 1 best deterministic molecule per unique (bc_id, contig_id, frag_start, frag_end)
        size_t ukeep = 0;
        for (size_t i = 0; i < recs_.size(); ++i) {
            if (ukeep > 0 &&
                recs_[i].bc_id == recs_[ukeep - 1].bc_id &&
                recs_[i].contig_id == recs_[ukeep - 1].contig_id &&
                recs_[i].frag_start == recs_[ukeep - 1].frag_start &&
                recs_[i].frag_end == recs_[ukeep - 1].frag_end) {
                continue;
            }
            if (ukeep != i) recs_[ukeep] = std::move(recs_[i]);
            ++ukeep;
        }
        recs_.resize(ukeep);
        st.n_unique_frags = static_cast<uint64_t>(ukeep);

        // 3. Collect observed organelle contigs & build flat offsets for O(1) L1-resident accumulation
        const auto& contigs = idx.contigs();
        std::vector<int32_t> cid_to_orgidx(contigs.size(), -1);
        std::vector<uint32_t> org_cids;
        std::vector<uint64_t> org_flat_off;
        uint64_t total_org_bp = 0;
        for (size_t ci = 0; ci < contigs.size(); ++ci) {
            if (is_organelle_contig_for_pileup(contigs[ci])) {
                cid_to_orgidx[ci] = static_cast<int32_t>(org_cids.size());
                org_cids.push_back(static_cast<uint32_t>(ci));
                org_flat_off.push_back(total_org_bp);
                total_org_bp += contigs[ci].length;
            }
        }
        const bool use_flat = (total_org_bp > 0ULL && total_org_bp <= 524288ULL);

        // Partition unique records into barcode spans for deterministic OpenMP parallel base emission
        struct BcSpan { uint32_t bc_id; size_t lo; size_t hi; };
        std::vector<BcSpan> spans;
        {
            size_t i = 0;
            while (i < recs_.size()) {
                const uint32_t cur_bc = recs_[i].bc_id;
                size_t j = i + 1;
                while (j < recs_.size() && recs_[j].bc_id == cur_bc) ++j;
                spans.push_back({cur_bc, i, j});
                i = j;
            }
        }

        struct CellPosRow {
            uint16_t org_idx;
            uint32_t pos;
            uint16_t c[8];
        };
        const size_t n_spans = spans.size();
        std::vector<std::vector<CellPosRow>> span_rows(n_spans);

#ifdef _OPENMP
        #pragma omp parallel
#endif
        {
            std::vector<std::array<uint16_t, 8>> flat_buf(use_flat ? static_cast<size_t>(total_org_bp) : 0U);
            std::vector<uint8_t> flat_seen(use_flat ? static_cast<size_t>(total_org_bp) : 0U, 0U);
            std::vector<uint64_t> dirty;
            dirty.reserve(4096);
            std::unordered_map<uint64_t, std::array<uint16_t, 8>> pos_acc;

#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 16)
#endif
            for (size_t si = 0; si < n_spans; ++si) {
                const auto& sp = spans[si];
                if (use_flat) {
                    dirty.clear();
                    for (size_t k = sp.lo; k < sp.hi; ++k) {
                        const auto& r = recs_[k];
                        const int32_t oidx = (r.contig_id < cid_to_orgidx.size()) ? cid_to_orgidx[r.contig_id] : -1;
                        if (oidx < 0) continue;
                        const uint64_t coff = contigs[r.contig_id].offset;
                        const uint64_t clen = contigs[r.contig_id].length;
                        const uint64_t fbase = org_flat_off[static_cast<size_t>(oidx)];
                        auto emit_fn = [&](uint32_t rel_pos, uint8_t b2, uint8_t strd, int) {
                            if (rel_pos >= clen || b2 >= 4U) return;
                            const uint64_t idx_f = fbase + static_cast<uint64_t>(rel_pos);
                            if (!flat_seen[idx_f]) {
                                flat_seen[idx_f] = 1U;
                                flat_buf[idx_f].fill(0U);
                                dirty.push_back((static_cast<uint64_t>(oidx) << 32) | static_cast<uint64_t>(rel_pos));
                            }
                            const size_t ch = static_cast<size_t>(strd != 0U ? 4U : 0U) + static_cast<size_t>(b2);
                            if (flat_buf[idx_f][ch] < 65535U) ++flat_buf[idx_f][ch];
                        };
                        emit_aligned_mate_obs(idx, coff, r.r1_ref_start, r.r1_ref_end, r.r1_strand, r.r1_ed, r.r1_nibs.data(), r.l1, emit_fn);
                        emit_aligned_mate_obs(idx, coff, r.r2_ref_start, r.r2_ref_end, static_cast<uint8_t>(r.r1_strand ^ 1U), r.r2_ed, r.r2_nibs.data(), r.l2, emit_fn);
                    }
                    if (!dirty.empty()) {
                        std::sort(dirty.begin(), dirty.end());
                        auto& rows = span_rows[si];
                        rows.reserve(dirty.size());
                        for (uint64_t key : dirty) {
                            const uint16_t oi = static_cast<uint16_t>(key >> 32);
                            const uint32_t rp = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
                            const uint64_t idx_f = org_flat_off[oi] + static_cast<uint64_t>(rp);
                            CellPosRow row{};
                            row.org_idx = oi;
                            row.pos = rp;
                            for (int ch = 0; ch < 8; ++ch) row.c[ch] = flat_buf[idx_f][static_cast<size_t>(ch)];
                            rows.push_back(row);
                            flat_seen[idx_f] = 0U;
                        }
                    }
                } else {
                    pos_acc.clear();
                    for (size_t k = sp.lo; k < sp.hi; ++k) {
                        const auto& r = recs_[k];
                        const int32_t oidx = (r.contig_id < cid_to_orgidx.size()) ? cid_to_orgidx[r.contig_id] : -1;
                        if (oidx < 0) continue;
                        const uint64_t coff = contigs[r.contig_id].offset;
                        const uint64_t clen = contigs[r.contig_id].length;
                        const uint64_t okey_hi = static_cast<uint64_t>(oidx) << 32;
                        auto emit_fn = [&](uint32_t rel_pos, uint8_t b2, uint8_t strd, int) {
                            if (rel_pos >= clen || b2 >= 4U) return;
                            const uint64_t key = okey_hi | static_cast<uint64_t>(rel_pos);
                            auto& arr = pos_acc[key];
                            const size_t ch = static_cast<size_t>(strd != 0U ? 4U : 0U) + static_cast<size_t>(b2);
                            if (arr[ch] < 65535U) ++arr[ch];
                        };
                        emit_aligned_mate_obs(idx, coff, r.r1_ref_start, r.r1_ref_end, r.r1_strand, r.r1_ed, r.r1_nibs.data(), r.l1, emit_fn);
                        emit_aligned_mate_obs(idx, coff, r.r2_ref_start, r.r2_ref_end, static_cast<uint8_t>(r.r1_strand ^ 1U), r.r2_ed, r.r2_nibs.data(), r.l2, emit_fn);
                    }
                    if (!pos_acc.empty()) {
                        auto& rows = span_rows[si];
                        rows.reserve(pos_acc.size());
                        for (const auto& kv : pos_acc) {
                            CellPosRow row{};
                            row.org_idx = static_cast<uint16_t>(kv.first >> 32);
                            row.pos = static_cast<uint32_t>(kv.first & 0xFFFFFFFFULL);
                            for (int ch = 0; ch < 8; ++ch) row.c[ch] = kv.second[static_cast<size_t>(ch)];
                            rows.push_back(row);
                        }
                        std::sort(rows.begin(), rows.end(), [](const CellPosRow& a, const CellPosRow& b) {
                            return (a.org_idx != b.org_idx) ? (a.org_idx < b.org_idx) : (a.pos < b.pos);
                        });
                    }
                }
            }
        }

        // Gather deterministic columnar vectors in canonical barcode order
        size_t total_entries = 0;
        for (const auto& rvec : span_rows) total_entries += rvec.size();
        std::vector<std::string> out_barcodes;
        out_barcodes.reserve(n_spans);
        std::vector<uint32_t> out_bc_idx; out_bc_idx.reserve(total_entries);
        std::vector<uint16_t> out_cid_idx; out_cid_idx.reserve(total_entries);
        std::vector<uint32_t> out_pos; out_pos.reserve(total_entries);
        std::array<std::vector<uint16_t>, 8> out_cnts;
        for (int ch = 0; ch < 8; ++ch) out_cnts[static_cast<size_t>(ch)].reserve(total_entries);
        for (size_t si = 0; si < n_spans; ++si) {
            const auto& rows = span_rows[si];
            if (rows.empty()) continue;
            const uint32_t dense_bc = static_cast<uint32_t>(out_barcodes.size());
            out_barcodes.push_back(decode_barcode_str(spans[si].bc_id, use_wl, has_cb, active_wl, sidecar_nonwl_bcs, bc_suffix));
            for (const auto& row : rows) {
                out_bc_idx.push_back(dense_bc);
                out_cid_idx.push_back(row.org_idx);
                out_pos.push_back(row.pos);
                for (int ch = 0; ch < 8; ++ch) out_cnts[static_cast<size_t>(ch)].push_back(row.c[ch]);
            }
        }
        recs_.clear();
        recs_.shrink_to_fit();

        st.n_barcodes = static_cast<uint64_t>(out_barcodes.size());
        st.n_entries = static_cast<uint64_t>(out_pos.size());

        // 4. Write compact columnar raw payload INTM0001 (Python wraps in Zstd / NPZ / Parquet)
        std::ostringstream js;
        js << "{"
           << "\"format\":\"intaglio_chrm_pileup_v1\","
           << "\"min_mapq\":" << min_mapq_ << ","
           << "\"min_baseq\":" << min_baseq_ << ","
           << "\"pcr_deduplicated\":true,"
           << "\"strand_aware\":true,"
           << "\"n_reads_captured\":" << st.n_reads_captured << ","
           << "\"n_unique_frags\":" << st.n_unique_frags << ","
           << "\"n_barcodes\":" << st.n_barcodes << ","
           << "\"n_entries\":" << st.n_entries << ","
           << "\"contigs\":[";
        for (size_t ci = 0; ci < org_cids.size(); ++ci) {
            if (ci > 0) js << ",";
            const auto& cinfo = contigs[org_cids[ci]];
            js << "{\"name\":\"";
            for (char ch : cinfo.name) {
                if (ch == '"' || ch == '\\') js << '\\';
                js << ch;
            }
            js << "\",\"length\":" << cinfo.length << ",\"contig_id\":" << org_cids[ci] << "}";
        }
        js << "]}";
        const std::string hdr_json = js.str();

        std::string bc_blob;
        for (const auto& s : out_barcodes) {
            bc_blob.append(s);
            bc_blob.push_back('\n');
        }

        FILE* fo = std::fopen(out_path_.c_str(), "wb");
        if (!fo) throw std::runtime_error("Cannot open chrM pileup staging path: " + out_path_);
        try {
            static constexpr char MAGIC[8] = {'I', 'N', 'T', 'M', '0', '0', '0', '1'};
            if (std::fwrite(MAGIC, 1, 8, fo) != 8) throw std::runtime_error("Write magic failed");
            write_u32_le(fo, static_cast<uint32_t>(hdr_json.size()));
            if (!hdr_json.empty() && std::fwrite(hdr_json.data(), 1, hdr_json.size(), fo) != hdr_json.size()) {
                throw std::runtime_error("Write header json failed");
            }
            write_u32_le(fo, static_cast<uint32_t>(bc_blob.size()));
            if (!bc_blob.empty() && std::fwrite(bc_blob.data(), 1, bc_blob.size(), fo) != bc_blob.size()) {
                throw std::runtime_error("Write barcodes blob failed");
            }
            const size_t ne = out_pos.size();
            if (ne > 0) {
                if (std::fwrite(out_bc_idx.data(), sizeof(uint32_t), ne, fo) != ne) throw std::runtime_error("Write bc_idx failed");
                if (std::fwrite(out_cid_idx.data(), sizeof(uint16_t), ne, fo) != ne) throw std::runtime_error("Write cid_idx failed");
                if (std::fwrite(out_pos.data(), sizeof(uint32_t), ne, fo) != ne) throw std::runtime_error("Write pos failed");
                for (int ch = 0; ch < 8; ++ch) {
                    if (std::fwrite(out_cnts[static_cast<size_t>(ch)].data(), sizeof(uint16_t), ne, fo) != ne) {
                        throw std::runtime_error("Write counts failed");
                    }
                }
            }
            std::fclose(fo);
        } catch (...) {
            std::fclose(fo);
            throw;
        }
        return st;
    }

private:
    struct FlatOrgHdr {
        uint32_t bc_id, contig_id, frag_start, frag_end;
        uint64_t r1_ref_start, r1_ref_end, r2_ref_start, r2_ref_end;
        uint32_t qsum;
        uint64_t seq_hash;
        uint16_t l1, l2;
        uint8_t r1_strand, r1_ed, r2_ed, mapq;
        uint32_t n1b, n2b;
    };

    void flush_to_spill() {
        if (recs_.empty()) return;
        if (!spill_fp_) {
            spill_fp_ = std::fopen(spill_path_.c_str(), "wb");
            if (!spill_fp_) throw std::runtime_error("Cannot open chrM spill file: " + spill_path_);
            spilled_ = true;
        }
        for (const auto& r : recs_) {
            FlatOrgHdr h{};
            h.bc_id = r.bc_id; h.contig_id = r.contig_id;
            h.frag_start = r.frag_start; h.frag_end = r.frag_end;
            h.r1_ref_start = r.r1_ref_start; h.r1_ref_end = r.r1_ref_end;
            h.r2_ref_start = r.r2_ref_start; h.r2_ref_end = r.r2_ref_end;
            h.qsum = r.qsum; h.seq_hash = r.seq_hash;
            h.l1 = r.l1; h.l2 = r.l2;
            h.r1_strand = r.r1_strand; h.r1_ed = r.r1_ed; h.r2_ed = r.r2_ed; h.mapq = r.mapq;
            h.n1b = static_cast<uint32_t>(r.r1_nibs.size());
            h.n2b = static_cast<uint32_t>(r.r2_nibs.size());
            if (std::fwrite(&h, sizeof(h), 1, spill_fp_) != 1) throw std::runtime_error("chrM spill write hdr failed");
            if (h.n1b > 0 && std::fwrite(r.r1_nibs.data(), 1, h.n1b, spill_fp_) != h.n1b) throw std::runtime_error("chrM spill write r1 failed");
            if (h.n2b > 0 && std::fwrite(r.r2_nibs.data(), 1, h.n2b, spill_fp_) != h.n2b) throw std::runtime_error("chrM spill write r2 failed");
        }
        recs_.clear();
    }

    void load_all_from_spill() {
        FILE* fi = std::fopen(spill_path_.c_str(), "rb");
        if (!fi) return;
        FlatOrgHdr h{};
        while (std::fread(&h, sizeof(h), 1, fi) == 1) {
            OrgPairRecord r{};
            r.bc_id = h.bc_id; r.contig_id = h.contig_id;
            r.frag_start = h.frag_start; r.frag_end = h.frag_end;
            r.r1_ref_start = h.r1_ref_start; r.r1_ref_end = h.r1_ref_end;
            r.r2_ref_start = h.r2_ref_start; r.r2_ref_end = h.r2_ref_end;
            r.qsum = h.qsum; r.seq_hash = h.seq_hash;
            r.l1 = h.l1; r.l2 = h.l2;
            r.r1_strand = h.r1_strand; r.r1_ed = h.r1_ed; r.r2_ed = h.r2_ed; r.mapq = h.mapq;
            r.r1_nibs.resize(h.n1b);
            r.r2_nibs.resize(h.n2b);
            if (h.n1b > 0 && std::fread(r.r1_nibs.data(), 1, h.n1b, fi) != h.n1b) { std::fclose(fi); throw std::runtime_error("chrM spill read r1 failed"); }
            if (h.n2b > 0 && std::fread(r.r2_nibs.data(), 1, h.n2b, fi) != h.n2b) { std::fclose(fi); throw std::runtime_error("chrM spill read r2 failed"); }
            recs_.push_back(std::move(r));
        }
        std::fclose(fi);
        std::remove(spill_path_.c_str());
        spilled_ = false;
    }

    bool enabled_ = false;
    std::string out_path_;
    std::string spill_path_;
    int min_mapq_ = 20;
    int min_baseq_ = 20;
    FILE* spill_fp_ = nullptr;
    bool spilled_ = false;
    uint64_t total_captured_ = 0;
    std::vector<OrgPairRecord> recs_;
};

// ============================================================================
// 2. Optional Common Het-SNP BED Allele Tally Hook (--snp-bed)
// ============================================================================
struct SnpSite {
    uint32_t pos = 0;       // 0-based contig position
    uint32_t site_idx = 0;  // original dense site index in sidecar sites table
    uint8_t ref_2b = 0;     // 0=A, 1=C, 2=G, 3=T
    uint8_t alt_2b = 255;   // 0..3 if biallelic alt specified, else 255 (any non-ref counts as alt)
};

struct SnpObs {
    uint32_t bc_id = 0;
    uint32_t site_idx = 0;
    uint32_t frag_start = 0;
    uint32_t frag_end = 0;
    uint8_t base_2b = 0;
    uint8_t strand = 0;
    uint8_t mapq = 0;
    uint8_t baseq = 0;
};

struct SnpPileupStats {
    uint64_t n_sites = 0;
    uint64_t n_obs_raw = 0;
    uint64_t n_obs_dedup = 0;
    uint64_t n_entries = 0;
    uint64_t n_barcodes = 0;
};

class SnpBedIndex {
public:
    bool load(const std::string& bed_path, const MappedIndex& idx) {
        if (bed_path.empty()) return false;
        auto ends_with_gz = [](const std::string& s) {
            return s.size() >= 3 && s.compare(s.size() - 3, 3, ".gz") == 0;
        };
        std::vector<std::string> bed_lines;
        if (ends_with_gz(bed_path)) {
#ifdef INTAGLIO_NO_ZLIB
            throw std::runtime_error("Gzipped SNP BED requires zlib support: " + bed_path);
#else
            gzFile gz = gzopen(bed_path.c_str(), "rb");
            if (!gz) throw std::runtime_error("Cannot open gzipped SNP BED file: " + bed_path);
            std::string cur;
            char buf[65536];
            while (true) {
                const char* got = gzgets(gz, buf, static_cast<int>(sizeof(buf)));
                if (!got) break;
                cur.append(got);
                if (!cur.empty() && cur.back() == '\n') {
                    bed_lines.push_back(std::move(cur));
                    cur.clear();
                }
            }
            if (!cur.empty()) bed_lines.push_back(std::move(cur));
            gzclose(gz);
#endif
        } else {
            std::ifstream fi(bed_path);
            if (!fi.is_open()) throw std::runtime_error("Cannot open SNP BED file: " + bed_path);
            std::string line_tmp;
            while (std::getline(fi, line_tmp)) bed_lines.push_back(std::move(line_tmp));
        }

        const auto& contigs = idx.contigs();
        std::unordered_map<std::string, uint32_t> name_to_cid;
        name_to_cid.reserve(contigs.size() * 2U + 1U);
        for (size_t i = 0; i < contigs.size(); ++i) {
            name_to_cid.emplace(contigs[i].name, static_cast<uint32_t>(i));
        }

        per_contig_.assign(contigs.size(), {});
        uint64_t max_lin = 0ULL;
        for (const auto& c : contigs) {
            max_lin = std::max(max_lin, c.offset + c.length);
        }
        const size_t n_bins = static_cast<size_t>((max_lin >> 12) + 2ULL);
        bitset_4kb_.assign((n_bins + 63U) >> 6U, 0ULL);

        const uint64_t* s2 = idx.seq2bit();
        for (const std::string& line : bed_lines) {
            if (line.empty() || line[0] == '#') continue;
            if (line.rfind("track ", 0) == 0 || line.rfind("browser ", 0) == 0) continue;
            std::istringstream iss(line);
            std::string chrom, col4, col5;
            int64_t s_pos = -1, e_pos = -1;
            if (!(iss >> chrom >> s_pos >> e_pos)) continue;
            if (s_pos < 0) continue;
            auto it = name_to_cid.find(chrom);
            if (it == name_to_cid.end()) continue;
            const uint32_t cid = it->second;
            const auto& ci = contigs[cid];
            if (static_cast<uint64_t>(s_pos) >= ci.length) continue;
            if (static_cast<uint64_t>(s_pos) > static_cast<uint64_t>(UINT32_MAX)) {
                throw std::runtime_error("SNP BED coordinate exceeds uint32_t range (>4.29 Gb contig): " + chrom);
            }

            uint8_t ref_b = 255;
            uint8_t alt_b = 255;
            if (iss >> col4) {
                const bool has_c5 = static_cast<bool>(iss >> col5);
                if (has_c5 && col4.size() == 1 && col5.size() == 1) {
                    const int8_t rb = ascii_to_2bit(static_cast<uint8_t>(col4[0]));
                    const int8_t ab = ascii_to_2bit(static_cast<uint8_t>(col5[0]));
                    if (rb >= 0) ref_b = static_cast<uint8_t>(rb);
                    if (ab >= 0) alt_b = static_cast<uint8_t>(ab);
                }
                if (alt_b >= 4U && col4.size() == 3 && (col4[1] == '/' || col4[1] == ':' || col4[1] == '>')) {
                    const int8_t rb = ascii_to_2bit(static_cast<uint8_t>(col4[0]));
                    const int8_t ab = ascii_to_2bit(static_cast<uint8_t>(col4[2]));
                    if (rb >= 0) ref_b = static_cast<uint8_t>(rb);
                    if (ab >= 0) alt_b = static_cast<uint8_t>(ab);
                }
            }
            if (ref_b >= 4U) {
                const uint64_t gp = ci.offset + static_cast<uint64_t>(s_pos);
                ref_b = static_cast<uint8_t>((s2[gp >> 5] >> ((gp & 31ULL) << 1)) & 3ULL);
            }
            SnpSite site{};
            site.pos = static_cast<uint32_t>(s_pos);
            site.ref_2b = ref_b;
            site.alt_2b = alt_b;
            per_contig_[cid].push_back(site);
        }

        // Sort & deduplicate per contig, assign dense site_idx, populate 4-kb bitset
        site_cids_.clear();
        site_pos_.clear();
        site_ref_.clear();
        site_alt_.clear();
        for (uint32_t cid = 0; cid < static_cast<uint32_t>(contigs.size()); ++cid) {
            auto& vec = per_contig_[cid];
            if (vec.empty()) continue;
            std::sort(vec.begin(), vec.end(), [](const SnpSite& a, const SnpSite& b) {
                return a.pos < b.pos;
            });
            size_t u = 0;
            for (size_t i = 0; i < vec.size(); ++i) {
                if (u > 0 && vec[i].pos == vec[u - 1].pos) continue;
                vec[i].site_idx = static_cast<uint32_t>(site_pos_.size());
                site_cids_.push_back(cid);
                site_pos_.push_back(vec[i].pos);
                site_ref_.push_back(vec[i].ref_2b);
                site_alt_.push_back(vec[i].alt_2b);
                const uint64_t lin = contigs[cid].offset + static_cast<uint64_t>(vec[i].pos);
                const size_t bin = static_cast<size_t>(lin >> 12);
                bitset_4kb_[bin >> 6] |= (1ULL << (bin & 63U));
                vec[u++] = vec[i];
            }
            vec.resize(u);
        }
        loaded_ = !site_pos_.empty();
        return loaded_;
    }

    bool loaded() const { return loaded_; }
    size_t n_sites() const { return site_pos_.size(); }

    // Ultra-fast 1-ns L2-cache 4-kb bitset check for a linear genomic mate span [lin_s, lin_e)
    inline bool span_may_hit_snp(uint64_t lin_s, uint64_t lin_e) const {
        if (!loaded_ || lin_e <= lin_s) return false;
        const size_t b0 = static_cast<size_t>(lin_s >> 12);
        const size_t b1 = static_cast<size_t>((lin_e - 1ULL) >> 12);
        for (size_t b = b0; b <= b1; ++b) {
            if ((bitset_4kb_[b >> 6] >> (b & 63U)) & 1ULL) return true;
        }
        return false;
    }

    // Collect SNP base observations for one aligned mate
    inline void collect_mate_snps(
        const MappedIndex& idx,
        uint32_t contig_id,
        uint64_t coff,
        uint64_t ref_start,
        uint64_t ref_end,
        uint8_t strand,
        int mate_ed,
        const char* seq, int m,
        const char* qual, int qlen,
        int min_baseq,
        uint32_t bc_id,
        uint32_t frag_start,
        uint32_t frag_end,
        uint8_t mapq,
        std::vector<SnpObs>& out_obs
    ) const {
        if (!span_may_hit_snp(ref_start, ref_end)) return;
        const auto& sites = per_contig_[contig_id];
        if (sites.empty()) return;
        if (ref_start < coff || (ref_end - coff) > static_cast<uint64_t>(UINT32_MAX)) return;
        const uint32_t rel_s = static_cast<uint32_t>(ref_start - coff);
        const uint32_t rel_e = static_cast<uint32_t>(ref_end - coff);
        auto it0 = std::lower_bound(sites.begin(), sites.end(), rel_s, [](const SnpSite& s, uint32_t p) {
            return s.pos < p;
        });
        if (it0 == sites.end() || it0->pos >= rel_e) return;

        // Pack nibbles & actual forward-oriented Phred baseQ only for reads overlapping a SNP!
        std::vector<uint8_t> nibs;
        std::vector<uint8_t> fwd_quals;
        uint32_t qsum = 0;
        uint64_t h = 0;
        pack_mate_fwd_nibbles(seq, m, qual, qlen, strand, min_baseq, nibs, qsum, h, &fwd_quals);

        auto it_end = it0;
        while (it_end != sites.end() && it_end->pos < rel_e) ++it_end;

        // Emit base obs with exact per-base Phred baseQ and match against tiny [it0, it_end) slice
        emit_aligned_mate_obs(idx, coff, ref_start, ref_end, strand, mate_ed, nibs.data(), m,
            [&](uint32_t rel_pos, uint8_t b2, uint8_t strd, int read_idx) {
                for (auto it = it0; it != it_end; ++it) {
                    if (it->pos == rel_pos) {
                        SnpObs obs{};
                        obs.bc_id = bc_id;
                        obs.site_idx = it->site_idx;
                        obs.frag_start = frag_start;
                        obs.frag_end = frag_end;
                        obs.base_2b = b2;
                        obs.strand = strd;
                        obs.mapq = mapq;
                        obs.baseq = (read_idx >= 0 && static_cast<size_t>(read_idx) < fwd_quals.size())
                            ? fwd_quals[static_cast<size_t>(read_idx)] : 40U;
                        out_obs.push_back(obs);
                        break;
                    }
                }
            }
        );
    }

    const std::vector<uint32_t>& site_cids() const { return site_cids_; }
    const std::vector<uint32_t>& site_pos() const { return site_pos_; }
    const std::vector<uint8_t>& site_ref() const { return site_ref_; }
    const std::vector<uint8_t>& site_alt() const { return site_alt_; }

private:
    bool loaded_ = false;
    std::vector<std::vector<SnpSite>> per_contig_;
    std::vector<uint64_t> bitset_4kb_;
    std::vector<uint32_t> site_cids_;
    std::vector<uint32_t> site_pos_;
    std::vector<uint8_t> site_ref_;
    std::vector<uint8_t> site_alt_;
};

class SnpPileupCollector {
public:
    void init(const std::string& raw_out_path, int min_mapq, int min_baseq) {
        out_path_ = raw_out_path;
        min_mapq_ = min_mapq;
        min_baseq_ = min_baseq;
        enabled_ = !out_path_.empty();
    }
    bool enabled() const { return enabled_; }
    void append(const std::vector<SnpObs>& batch) {
        if (!enabled_ || batch.empty()) return;
        obs_.insert(obs_.end(), batch.begin(), batch.end());
    }

    SnpPileupStats finalize(
        const MappedIndex& idx,
        const SnpBedIndex& snps,
        bool use_wl,
        bool has_cb,
        const WhitelistTable* active_wl,
        const std::vector<std::string>& sidecar_nonwl_bcs,
        const std::vector<int32_t>& sidecar_resolved_ambig,
        const std::string& bc_suffix = ""
    ) {
        SnpPileupStats st{};
        if (!enabled_) return st;
        st.n_sites = static_cast<uint64_t>(snps.n_sites());
        st.n_obs_raw = static_cast<uint64_t>(obs_.size());

        // Resolve ambiguous barcodes
        size_t keep = 0;
        for (size_t i = 0; i < obs_.size(); ++i) {
            auto o = obs_[i];
            if (o.bc_id & 0x80000000U) {
                const int32_t rid = sidecar_resolved_ambig[o.bc_id & 0x7FFFFFFFU];
                if (rid < 0) continue;
                o.bc_id = static_cast<uint32_t>(rid);
            }
            obs_[keep++] = o;
        }
        obs_.resize(keep);

        auto bc_less = [&](uint32_t a, uint32_t b) -> bool {
            if (a == b) return false;
            if (use_wl || !has_cb) return a < b;
            return sidecar_nonwl_bcs[a] < sidecar_nonwl_bcs[b];
        };

        // Symmetric deterministic SplitMix64 tie-breaker when mapq AND baseq are exactly equal (zero A>C>G>T bias!)
        auto tie_hash = [](const SnpObs& o) -> uint64_t {
            uint64_t z = (static_cast<uint64_t>(o.site_idx) << 32) ^
                         (static_cast<uint64_t>(o.frag_start) * 0x9e3779b97f4a7c15ULL) ^
                         (static_cast<uint64_t>(o.frag_end) * 0xbf58476d1ce4e5b9ULL) ^
                         (static_cast<uint64_t>(o.base_2b) * 0x94d049bb133111ebULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        // Deterministic sort & molecule-level PCR deduplication: 1 vote per (bc_id, site_idx, frag_start, frag_end)
        std::sort(obs_.begin(), obs_.end(), [&](const SnpObs& a, const SnpObs& b) {
            if (a.bc_id != b.bc_id) return bc_less(a.bc_id, b.bc_id);
            if (a.site_idx != b.site_idx) return a.site_idx < b.site_idx;
            if (a.frag_start != b.frag_start) return a.frag_start < b.frag_start;
            if (a.frag_end != b.frag_end) return a.frag_end < b.frag_end;
            if (a.mapq != b.mapq) return a.mapq > b.mapq;
            if (a.baseq != b.baseq) return a.baseq > b.baseq;
            if (a.base_2b != b.base_2b) {
                const uint64_t ha = tie_hash(a), hb = tie_hash(b);
                if (ha != hb) return ha < hb;
                return a.base_2b < b.base_2b;
            }
            return a.strand < b.strand;
        });

        size_t ukeep = 0;
        for (size_t i = 0; i < obs_.size(); ++i) {
            if (ukeep > 0 &&
                obs_[i].bc_id == obs_[ukeep - 1].bc_id &&
                obs_[i].site_idx == obs_[ukeep - 1].site_idx &&
                obs_[i].frag_start == obs_[ukeep - 1].frag_start &&
                obs_[i].frag_end == obs_[ukeep - 1].frag_end) {
                continue;
            }
            obs_[ukeep++] = obs_[i];
        }
        obs_.resize(ukeep);
        st.n_obs_dedup = static_cast<uint64_t>(ukeep);

        // Aggregate per (dense_bc_idx, site_idx) -> (ref_fwd, alt_fwd, ref_rev, alt_rev, other_cnt)
        std::vector<std::string> out_barcodes;
        std::vector<uint32_t> out_bc_idx;
        std::vector<uint32_t> out_site_idx;
        std::array<std::vector<uint16_t>, 5> out_cnts;

        const auto& sref = snps.site_ref();
        const auto& salt = snps.site_alt();
        size_t i = 0;
        while (i < obs_.size()) {
            const uint32_t cur_bc = obs_[i].bc_id;
            const uint32_t dense_bc = static_cast<uint32_t>(out_barcodes.size());
            out_barcodes.push_back(decode_barcode_str(cur_bc, use_wl, has_cb, active_wl, sidecar_nonwl_bcs, bc_suffix));
            while (i < obs_.size() && obs_[i].bc_id == cur_bc) {
                const uint32_t cur_site = obs_[i].site_idx;
                uint16_t c[5] = {0, 0, 0, 0, 0};
                const uint8_t rb = sref[cur_site];
                const uint8_t ab = salt[cur_site];
                while (i < obs_.size() && obs_[i].bc_id == cur_bc && obs_[i].site_idx == cur_site) {
                    const auto& o = obs_[i];
                    size_t slot = 4;
                    if (o.base_2b == rb) {
                        slot = (o.strand == 0U) ? 0U : 2U;
                    } else if (ab < 4U ? (o.base_2b == ab) : (o.base_2b < 4U)) {
                        slot = (o.strand == 0U) ? 1U : 3U;
                    }
                    if (c[slot] < 65535U) ++c[slot];
                    ++i;
                }
                out_bc_idx.push_back(dense_bc);
                out_site_idx.push_back(cur_site);
                for (int ch = 0; ch < 5; ++ch) out_cnts[static_cast<size_t>(ch)].push_back(c[ch]);
            }
        }
        obs_.clear();
        obs_.shrink_to_fit();

        st.n_barcodes = static_cast<uint64_t>(out_barcodes.size());
        st.n_entries = static_cast<uint64_t>(out_site_idx.size());

        // Write compact columnar raw payload INTS0001
        const auto& contigs = idx.contigs();
        std::ostringstream js;
        js << "{"
           << "\"format\":\"intaglio_snp_pileup_v1\","
           << "\"min_mapq\":" << min_mapq_ << ","
           << "\"min_baseq\":" << min_baseq_ << ","
           << "\"pcr_deduplicated\":true,"
           << "\"strand_aware\":true,"
           << "\"n_sites\":" << st.n_sites << ","
           << "\"n_obs_raw\":" << st.n_obs_raw << ","
           << "\"n_obs_dedup\":" << st.n_obs_dedup << ","
           << "\"n_barcodes\":" << st.n_barcodes << ","
           << "\"n_entries\":" << st.n_entries << ","
           << "\"contig_names\":[";
        for (size_t ci = 0; ci < contigs.size(); ++ci) {
            if (ci > 0) js << ",";
            js << "\"";
            for (char ch : contigs[ci].name) {
                if (ch == '"' || ch == '\\') js << '\\';
                js << ch;
            }
            js << "\"";
        }
        js << "]}";
        const std::string hdr_json = js.str();

        std::string bc_blob;
        for (const auto& s : out_barcodes) { bc_blob.append(s); bc_blob.push_back('\n'); }

        FILE* fo = std::fopen(out_path_.c_str(), "wb");
        if (!fo) throw std::runtime_error("Cannot open SNP pileup staging path: " + out_path_);
        try {
            static constexpr char MAGIC[8] = {'I', 'N', 'T', 'S', '0', '0', '0', '1'};
            if (std::fwrite(MAGIC, 1, 8, fo) != 8) throw std::runtime_error("Write magic failed");
            write_u32_le(fo, static_cast<uint32_t>(hdr_json.size()));
            if (!hdr_json.empty() && std::fwrite(hdr_json.data(), 1, hdr_json.size(), fo) != hdr_json.size()) throw std::runtime_error("Write hdr failed");
            write_u32_le(fo, static_cast<uint32_t>(bc_blob.size()));
            if (!bc_blob.empty() && std::fwrite(bc_blob.data(), 1, bc_blob.size(), fo) != bc_blob.size()) throw std::runtime_error("Write bcs failed");
            // Sites table
            const size_t ns = snps.n_sites();
            if (ns > 0) {
                if (std::fwrite(snps.site_cids().data(), sizeof(uint32_t), ns, fo) != ns) throw std::runtime_error("Write site_cids failed");
                if (std::fwrite(snps.site_pos().data(), sizeof(uint32_t), ns, fo) != ns) throw std::runtime_error("Write site_pos failed");
                if (std::fwrite(snps.site_ref().data(), sizeof(uint8_t), ns, fo) != ns) throw std::runtime_error("Write site_ref failed");
                if (std::fwrite(snps.site_alt().data(), sizeof(uint8_t), ns, fo) != ns) throw std::runtime_error("Write site_alt failed");
            }
            // Entries
            const size_t ne = out_site_idx.size();
            if (ne > 0) {
                if (std::fwrite(out_bc_idx.data(), sizeof(uint32_t), ne, fo) != ne) throw std::runtime_error("Write bc_idx failed");
                if (std::fwrite(out_site_idx.data(), sizeof(uint32_t), ne, fo) != ne) throw std::runtime_error("Write site_idx failed");
                for (int ch = 0; ch < 5; ++ch) {
                    if (std::fwrite(out_cnts[static_cast<size_t>(ch)].data(), sizeof(uint16_t), ne, fo) != ne) throw std::runtime_error("Write snp cnts failed");
                }
            }
            std::fclose(fo);
        } catch (...) {
            std::fclose(fo);
            throw;
        }
        return st;
    }

private:
    bool enabled_ = false;
    std::string out_path_;
    int min_mapq_ = 20;
    int min_baseq_ = 20;
    std::vector<SnpObs> obs_;
};

} // namespace intaglio_aligner
