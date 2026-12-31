// INTAGLIO native C++20/OpenMP paired-end ATAC-seq aligner, short-NFR overlap/adapter trimmer,
// bit-parallel Myers semi-global aligner, Bayesian MAPQ, Tn5 +4/-5 shift, deterministic
// coordinate-bucket PCR deduplication, and native parallel BGZF fragments.tsv.gz writer.
// Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. MIT License.
#pragma once

#include "intaglio_index.hpp"
#include "intaglio_barcode.hpp"
#include "intaglio_sidecar.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef INTAGLIO_NO_ZLIB
#include <zlib.h>
#endif

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#ifdef __GLIBC__
#include <malloc.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace intaglio_aligner {

// ============================================================================
// 1. Streaming FASTQ reader (zero-alloc FastqSlab + parallel OpenMP BGZF inflate
//    + 4 MiB buffered gzip/plain streaming with RFC-1952 fallback)
// ============================================================================
struct FastqRecord {
    std::string seq;
    std::string qual;
};

struct FastqSlab {
    std::vector<char> seq_buf;
    std::vector<char> qual_buf;
    std::vector<uint64_t> seq_off;
    std::vector<uint32_t> seq_len;
    std::vector<uint64_t> qual_off;
    std::vector<uint32_t> qual_len;

    void clear() {
        seq_buf.clear();
        qual_buf.clear();
        seq_off.clear();
        seq_len.clear();
        qual_off.clear();
        qual_len.clear();
    }
    void release() {
        std::vector<char>().swap(seq_buf);
        std::vector<char>().swap(qual_buf);
        std::vector<uint64_t>().swap(seq_off);
        std::vector<uint32_t>().swap(seq_len);
        std::vector<uint64_t>().swap(qual_off);
        std::vector<uint32_t>().swap(qual_len);
    }
    void reserve_records(size_t n) {
        if (seq_off.capacity() < n) {
            seq_off.reserve(n);
            seq_len.reserve(n);
            qual_off.reserve(n);
            qual_len.reserve(n);
        }
        if (seq_buf.capacity() < n * 64ULL) {
            seq_buf.reserve(n * 64ULL);
            qual_buf.reserve(n * 64ULL);
        }
    }
    size_t size() const { return seq_off.size(); }
    const char* seq_data(size_t i) const { return seq_buf.data() + seq_off[i]; }
    int seq_size(size_t i) const { return static_cast<int>(seq_len[i]); }
    const char* qual_data(size_t i) const { return qual_buf.data() + qual_off[i]; }
    int qual_size(size_t i) const { return static_cast<int>(qual_len[i]); }
};

class FastqReader {
public:
    enum class StreamMode : int { UNKNOWN = 0, PLAIN = 1, GZIP = 2, BGZF = 3 };

    explicit FastqReader(const std::vector<std::string>& paths) : paths_(paths) {}
    ~FastqReader() { close_current(); }
    void release_buffers() {
        close_current();
        std::vector<char>().swap(buf_);
        std::vector<char>().swap(comp_buf_);
        buf_pos_ = buf_len_ = comp_have_ = 0;
    }
    FastqReader(const FastqReader&) = delete;
    FastqReader& operator=(const FastqReader&) = delete;

    // Inspect first file magic to determine reader mode without consuming records
    StreamMode peek_mode() const {
        if (paths_.empty()) return StreamMode::PLAIN;
        FILE* f = std::fopen(paths_[0].c_str(), "rb");
        if (!f) return StreamMode::PLAIN;
        uint8_t hdr[64] = {};
        const size_t got = std::fread(hdr, 1, sizeof(hdr), f);
        std::fclose(f);
        if (got >= 18 && hdr[0] == 0x1FU && hdr[1] == 0x8BU && hdr[2] == 0x08U) {
            if (bgzf_block_len(reinterpret_cast<const char*>(hdr), got) > 0) return StreamMode::BGZF;
            return StreamMode::GZIP;
        }
        if (got >= 2 && hdr[0] == 0x1FU && hdr[1] == 0x8BU) return StreamMode::GZIP;
        return StreamMode::PLAIN;
    }

    bool next_record(FastqRecord& rec, int inflate_threads = 1) {
        while (true) {
            if (!is_open_) {
                if (file_idx_ >= paths_.size()) return false;
                open_next();
            }
            if (!read_line_str(line_hdr_, inflate_threads)) {
                close_current();
                continue;
            }
            if (line_hdr_.empty()) continue;
            if (!read_line_str(rec.seq, inflate_threads) ||
                !read_line_str(line_plus_, inflate_threads) ||
                !read_line_str(rec.qual, inflate_threads)) {
                close_current();
                throw std::runtime_error("Truncated FASTQ record");
            }
            return true;
        }
    }

    size_t read_batch(std::vector<FastqRecord>& out, size_t max_records, int inflate_threads = 1) {
        out.clear();
        if (out.capacity() < max_records) out.reserve(max_records);
        FastqRecord rec;
        while (out.size() < max_records && next_record(rec, inflate_threads)) {
            out.push_back(std::move(rec));
        }
        return out.size();
    }

    size_t read_batch_slab(
        FastqSlab& out,
        size_t max_records,
        int inflate_threads = 1,
        size_t max_bytes = SIZE_MAX
    ) {
        out.clear();
        out.reserve_records(max_records);
        while (out.size() < max_records && (out.size() == 0 || out.seq_buf.size() < max_bytes)) {
            if (!is_open_) {
                if (file_idx_ >= paths_.size()) break;
                open_next();
            }
            if (buf_pos_ >= buf_len_) {
                if (!refill(inflate_threads)) {
                    close_current();
                    continue;
                }
            }
            // Fast parallel 4-line FASTQ block parser when >= 128 KiB buffered and multi-threaded
            if (inflate_threads > 1 && (buf_len_ - buf_pos_) >= 131072ULL) {
                const size_t avail = buf_len_ - buf_pos_;
                const char* base = buf_.data() + buf_pos_;
                const int pt = std::max(1, std::min<int>(inflate_threads, 64));
                std::vector<std::vector<uint32_t>> tl_nl(static_cast<size_t>(pt));
#ifdef _OPENMP
                #pragma omp parallel num_threads(pt) if(pt > 1)
#endif
                {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
                    const int nt_act = omp_get_num_threads();
#else
                    const int tid = 0;
                    const int nt_act = 1;
#endif
                    const size_t c0 = (avail * static_cast<size_t>(tid)) / static_cast<size_t>(nt_act);
                    const size_t c1 = (avail * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt_act);
                    auto& dst = tl_nl[static_cast<size_t>(tid)];
                    dst.reserve((c1 - c0) / 24ULL + 16ULL);
                    size_t p = c0;
                    while (p < c1) {
                        const void* hit = std::memchr(base + p, '\n', c1 - p);
                        if (!hit) break;
                        const size_t idx = static_cast<size_t>(static_cast<const char*>(hit) - base);
                        dst.push_back(static_cast<uint32_t>(idx));
                        p = idx + 1;
                    }
                }
                size_t total_nl = 0;
                for (int t = 0; t < pt; ++t) total_nl += tl_nl[static_cast<size_t>(t)].size();
                const size_t want_recs = std::min<size_t>(max_records - out.size(), total_nl / 4ULL);
                if (want_recs >= 64ULL) {
                    const size_t need_nl = want_recs * 4ULL;
                    std::vector<size_t> nl_off(static_cast<size_t>(pt + 1), 0ULL);
                    for (int t = 0; t < pt; ++t) {
                        nl_off[static_cast<size_t>(t + 1)] = std::min<size_t>(
                            need_nl, nl_off[static_cast<size_t>(t)] + tl_nl[static_cast<size_t>(t)].size()
                        );
                    }
                    std::vector<uint32_t> nl_pos(need_nl);
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) num_threads(pt) if(pt > 1)
#endif
                    for (int t = 0; t < pt; ++t) {
                        const size_t o0 = nl_off[static_cast<size_t>(t)];
                        const size_t o1 = nl_off[static_cast<size_t>(t + 1)];
                        if (o1 > o0) {
                            std::memcpy(nl_pos.data() + o0, tl_nl[static_cast<size_t>(t)].data(), (o1 - o0) * sizeof(uint32_t));
                        }
                    }
                    // Verify clean 4-line FASTQ framing (@ header, + separator, no blank lines)
                    bool clean_4line = true;
                    std::vector<uint32_t> s_src(want_recs), s_ln(want_recs), q_src(want_recs), q_ln(want_recs);
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) num_threads(pt) reduction(&&:clean_4line) if(pt > 1)
#endif
                    for (size_t r = 0; r < want_recs; ++r) {
                        const uint32_t h0 = (r == 0) ? 0U : (nl_pos[4 * r - 1] + 1U);
                        const uint32_t h1 = nl_pos[4 * r];
                        const uint32_t s0 = h1 + 1U;
                        uint32_t s1 = nl_pos[4 * r + 1];
                        const uint32_t p0 = s1 + 1U;
                        const uint32_t p1 = nl_pos[4 * r + 2];
                        const uint32_t q0 = p1 + 1U;
                        uint32_t q1 = nl_pos[4 * r + 3];
                        if (h1 <= h0 || base[h0] != '@' || p1 <= p0 || base[p0] != '+') {
                            clean_4line = false;
                            continue;
                        }
                        if (s1 > s0 && base[s1 - 1] == '\r') --s1;
                        if (q1 > q0 && base[q1 - 1] == '\r') --q1;
                        s_src[r] = s0;
                        s_ln[r] = s1 - s0;
                        q_src[r] = q0;
                        q_ln[r] = q1 - q0;
                    }
                    if (clean_4line) {
                        const size_t old_n = out.size();
                        const size_t old_sb = out.seq_buf.size();
                        const size_t old_qb = out.qual_buf.size();
                        out.seq_off.resize(old_n + want_recs);
                        out.seq_len.resize(old_n + want_recs);
                        out.qual_off.resize(old_n + want_recs);
                        out.qual_len.resize(old_n + want_recs);
                        size_t s_acc = old_sb, q_acc = old_qb;
                        for (size_t r = 0; r < want_recs; ++r) {
                            out.seq_off[old_n + r] = static_cast<uint64_t>(s_acc);
                            out.seq_len[old_n + r] = s_ln[r];
                            s_acc += s_ln[r];
                            out.qual_off[old_n + r] = static_cast<uint64_t>(q_acc);
                            out.qual_len[old_n + r] = q_ln[r];
                            q_acc += q_ln[r];
                        }
                        out.seq_buf.resize(s_acc);
                        out.qual_buf.resize(q_acc);
#ifdef _OPENMP
                        #pragma omp parallel for schedule(static) num_threads(pt) if(pt > 1)
#endif
                        for (size_t r = 0; r < want_recs; ++r) {
                            if (s_ln[r] > 0) std::memcpy(out.seq_buf.data() + out.seq_off[old_n + r], base + s_src[r], s_ln[r]);
                            if (q_ln[r] > 0) std::memcpy(out.qual_buf.data() + out.qual_off[old_n + r], base + q_src[r], q_ln[r]);
                        }
                        buf_pos_ += static_cast<size_t>(nl_pos[4 * want_recs - 1]) + 1ULL;
                        continue;
                    }
                }
            }

            // Exact sequential fallback (handles cross-buffer records, blank lines, EOF boundaries)
            bool got_hdr = false;
            while (true) {
                int st = skip_line(inflate_threads);
                if (st < 0) { close_current(); break; }
                if (st > 0) { got_hdr = true; break; }
            }
            if (!got_hdr) continue;

            const uint64_t s_off = static_cast<uint64_t>(out.seq_buf.size());
            if (!read_line_append(out.seq_buf, inflate_threads)) {
                close_current();
                throw std::runtime_error("Truncated FASTQ record");
            }
            const uint32_t s_len = static_cast<uint32_t>(out.seq_buf.size() - static_cast<size_t>(s_off));

            if (skip_line(inflate_threads) < 0) {
                close_current();
                throw std::runtime_error("Truncated FASTQ record");
            }

            const uint64_t q_off = static_cast<uint64_t>(out.qual_buf.size());
            if (!read_line_append(out.qual_buf, inflate_threads)) {
                close_current();
                throw std::runtime_error("Truncated FASTQ record");
            }
            const uint32_t q_len = static_cast<uint32_t>(out.qual_buf.size() - static_cast<size_t>(q_off));

            out.seq_off.push_back(s_off);
            out.seq_len.push_back(s_len);
            out.qual_off.push_back(q_off);
            out.qual_len.push_back(q_len);
        }
        return out.size();
    }

private:
    static constexpr size_t BUF_SIZE = 4ULL << 20;  // 4 MiB streaming buffer
    static inline size_t bgzf_chunk_for(int inflate_threads) {
        const size_t t = static_cast<size_t>(std::max(1, inflate_threads));
        return std::clamp<size_t>(t * (512ULL << 10), 4ULL << 20, 32ULL << 20);
    }

    static inline uint32_t rd_le16(const char* p) {
        return static_cast<uint32_t>(static_cast<uint8_t>(p[0])) |
               (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8U);
    }
    static inline uint32_t rd_le32(const char* p) {
        return rd_le16(p) | (rd_le16(p + 2) << 16U);
    }
    static inline int64_t bgzf_block_len(const char* p, size_t avail) {
        if (avail < 12) return 0;
        if (rd_le16(p) != 0x8b1fU || static_cast<uint8_t>(p[2]) != 8U || !(static_cast<uint8_t>(p[3]) & 4U)) return -1;
        const size_t h = 12U + rd_le16(p + 10);
        if (avail < h) return 0;
        for (size_t t = 12; t + 4 <= h; t += 4U + rd_le16(p + t + 2)) {
            if (p[t] == 'B' && p[t + 1] == 'C' && rd_le16(p + t + 2) == 2U && t + 6 <= h) {
                const int64_t len = 1 + static_cast<int64_t>(rd_le16(p + t + 4));
                return len >= static_cast<int64_t>(h) + 8 ? len : -1;
            }
        }
        return -1;
    }

    void open_next() {
        current_path_ = paths_[file_idx_++];
        buf_pos_ = 0;
        buf_len_ = 0;
        comp_have_ = 0;
        total_comp_read_ = 0;
        bgzf_eof_ = false;
        mode_ = StreamMode::PLAIN;

        fp_ = std::fopen(current_path_.c_str(), "rb");
        if (!fp_) throw std::runtime_error(std::string("Cannot open FASTQ: ") + current_path_);
        uint8_t probe[64] = {};
        const size_t pgot = std::fread(probe, 1, sizeof(probe), fp_);
        const bool is_gz = (pgot >= 2 && probe[0] == 0x1FU && probe[1] == 0x8BU);
#ifdef INTAGLIO_NO_ZLIB
        if (is_gz) {
            std::fclose(fp_);
            fp_ = nullptr;
            throw std::runtime_error(std::string("INTAGLIO was compiled without zlib; cannot read gzip-compressed FASTQ: ") + current_path_);
        }
        std::rewind(fp_);
        mode_ = StreamMode::PLAIN;
        if (buf_.size() < BUF_SIZE) buf_.resize(BUF_SIZE);
#else
        if (is_gz && bgzf_block_len(reinterpret_cast<const char*>(probe), pgot) > 0) {
            std::rewind(fp_);
            mode_ = StreamMode::BGZF;
            const size_t init_chunk = 4ULL << 20;
            if (comp_buf_.size() < init_chunk) comp_buf_.resize(init_chunk);
            comp_have_ = std::fread(comp_buf_.data(), 1, init_chunk, fp_);
            if (std::ferror(fp_)) {
                std::fclose(fp_); fp_ = nullptr;
                throw std::runtime_error(std::string("I/O error reading FASTQ: ") + current_path_);
            }
            total_comp_read_ = static_cast<int64_t>(comp_have_);
        } else if (is_gz) {
            std::fclose(fp_);
            fp_ = nullptr;
            gz_ = gzopen(current_path_.c_str(), "rb");
            if (!gz_) throw std::runtime_error(std::string("Cannot open FASTQ: ") + current_path_);
            gzbuffer(gz_, static_cast<unsigned>(BUF_SIZE));
            mode_ = StreamMode::GZIP;
            if (buf_.size() < BUF_SIZE) buf_.resize(BUF_SIZE);
        } else {
            std::rewind(fp_);
            mode_ = StreamMode::PLAIN;
            if (buf_.size() < BUF_SIZE) buf_.resize(BUF_SIZE);
        }
#endif
        is_open_ = true;
    }

    void close_current() {
        if (!is_open_) return;
#ifndef INTAGLIO_NO_ZLIB
        if (gz_) { gzclose(gz_); gz_ = nullptr; }
#endif
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
        is_open_ = false;
    }

    bool refill(int inflate_threads) {
#ifndef INTAGLIO_NO_ZLIB
        if (mode_ == StreamMode::BGZF) {
            return refill_bgzf(inflate_threads);
        }
        if (mode_ == StreamMode::GZIP) {
            if (buf_.size() < BUF_SIZE) buf_.resize(BUF_SIZE);
            int got = gzread(gz_, buf_.data(), static_cast<unsigned>(BUF_SIZE));
            if (got < 0) throw std::runtime_error("Gzip/IO error reading FASTQ");
            buf_pos_ = 0;
            buf_len_ = static_cast<size_t>(got);
            return got > 0;
        }
#else
        (void)inflate_threads;
#endif
        if (buf_.size() < BUF_SIZE) buf_.resize(BUF_SIZE);
        size_t got = std::fread(buf_.data(), 1, BUF_SIZE, fp_);
        if (std::ferror(fp_)) throw std::runtime_error("I/O error reading FASTQ");
        buf_pos_ = 0;
        buf_len_ = got;
        return got > 0;
    }

#ifndef INTAGLIO_NO_ZLIB
    bool refill_bgzf(int inflate_threads) {
        struct Blk { size_t at, len, out, total; };
        const size_t comp_chunk = bgzf_chunk_for(inflate_threads);
        if (comp_buf_.size() < comp_chunk) comp_buf_.resize(comp_chunk);
        while (true) {
            if (comp_have_ == 0) {
                if (bgzf_eof_) return false;
                const size_t got = std::fread(comp_buf_.data(), 1, comp_chunk, fp_);
                if (std::ferror(fp_)) throw std::runtime_error("I/O error reading BGZF FASTQ");
                total_comp_read_ += static_cast<int64_t>(got);
                comp_have_ = got;
                if (comp_have_ == 0) { bgzf_eof_ = true; return false; }
            }
            std::vector<Blk> blocks;
            size_t at = 0, out_tot = 0;
            bool switch_to_gz = false;
            while (at < comp_have_) {
                const int64_t blen = bgzf_block_len(comp_buf_.data() + at, comp_have_ - at);
                if (blen < 0) {
                    if (comp_have_ - at >= 3 && rd_le16(comp_buf_.data() + at) == 0x8b1fU &&
                        static_cast<uint8_t>(comp_buf_.data()[at + 2]) == 8U) {
                        switch_to_gz = true;
                        break;
                    }
                    throw std::runtime_error("Damaged BGZF FASTQ block");
                }
                if (blen == 0 || at + static_cast<size_t>(blen) > comp_have_) break;
                const size_t total = rd_le32(comp_buf_.data() + at + static_cast<size_t>(blen) - 4);
                if (total > 65536U) throw std::runtime_error("Damaged BGZF FASTQ block ISIZE");
                blocks.push_back({at, static_cast<size_t>(blen), out_tot, total});
                at += static_cast<size_t>(blen);
                out_tot += total;
            }
            if (blocks.empty() && !switch_to_gz) {
                // Need more compressed bytes to complete one BGZF block
                if (comp_have_ == comp_buf_.size()) comp_buf_.resize(comp_buf_.size() + 131072U);
                const size_t got = std::fread(comp_buf_.data() + comp_have_, 1, comp_buf_.size() - comp_have_, fp_);
                if (std::ferror(fp_)) throw std::runtime_error("I/O error reading BGZF FASTQ");
                total_comp_read_ += static_cast<int64_t>(got);
                comp_have_ += got;
                if (got == 0) {
                    if (comp_have_ > 0) throw std::runtime_error("Truncated BGZF FASTQ block");
                    bgzf_eof_ = true;
                    return false;
                }
                continue;
            }

            if (!blocks.empty()) {
                if (buf_.size() < std::max<size_t>(out_tot, 1)) buf_.resize(std::max<size_t>(out_tot, 1));
                bool bad = false;
                const int nt = std::max(1, std::min<int>(inflate_threads, static_cast<int>(blocks.size())));
                (void)nt;
#ifdef _OPENMP
                #pragma omp parallel num_threads(nt) if(nt > 1)
#endif
                {
                    z_stream z{};
                    bool mine = (inflateInit2(&z, 16 + MAX_WBITS) != Z_OK);
                    const bool ready = !mine;
                    Bytef dummy = 0;
#ifdef _OPENMP
                    #pragma omp for schedule(dynamic, 4)
#endif
                    for (size_t bi = 0; bi < blocks.size(); ++bi) {
                        if (mine) continue;
                        z.next_in = reinterpret_cast<Bytef*>(comp_buf_.data() + blocks[bi].at);
                        z.avail_in = static_cast<uInt>(blocks[bi].len);
                        z.next_out = blocks[bi].total > 0 ? reinterpret_cast<Bytef*>(buf_.data() + blocks[bi].out) : &dummy;
                        z.avail_out = static_cast<uInt>(blocks[bi].total);
                        if (inflateReset2(&z, 16 + MAX_WBITS) != Z_OK ||
                            inflate(&z, Z_FINISH) != Z_STREAM_END ||
                            z.total_out != blocks[bi].total) {
                            mine = true;
                        }
                    }
                    if (ready) inflateEnd(&z);
#ifdef _OPENMP
                    #pragma omp critical
#endif
                    bad = bad || mine;
                }
                if (bad) throw std::runtime_error("Damaged BGZF FASTQ block payload");
            }

            if (switch_to_gz) {
                const int64_t off = total_comp_read_ - static_cast<int64_t>(comp_have_ - at);
                std::fclose(fp_);
                fp_ = nullptr;
                comp_have_ = 0;
#if !defined(_WIN32)
                const int fd = ::open(current_path_.c_str(), O_RDONLY);
                if (fd < 0 || ::lseek(fd, static_cast<off_t>(off), SEEK_SET) < 0) {
                    if (fd >= 0) ::close(fd);
                    throw std::runtime_error("Cannot seek concatenated gzip FASTQ");
                }
                gz_ = gzdopen(fd, "rb");
                if (!gz_) { ::close(fd); throw std::runtime_error("Cannot reopen concatenated gzip FASTQ"); }
                gzbuffer(gz_, static_cast<unsigned>(BUF_SIZE));
                mode_ = StreamMode::GZIP;
#else
                (void)off;
                throw std::runtime_error("Concatenated BGZF+gzip FASTQ requires POSIX seek");
#endif
                if (out_tot > 0) {
                    buf_pos_ = 0;
                    buf_len_ = out_tot;
                    return true;
                }
                return refill(inflate_threads);
            }

            if (comp_have_ > at) std::memmove(comp_buf_.data(), comp_buf_.data() + at, comp_have_ - at);
            comp_have_ -= at;
            if (comp_have_ < comp_chunk) {
                const size_t got = std::fread(comp_buf_.data() + comp_have_, 1, comp_chunk - comp_have_, fp_);
                if (std::ferror(fp_)) throw std::runtime_error("I/O error reading BGZF FASTQ");
                total_comp_read_ += static_cast<int64_t>(got);
                comp_have_ += got;
                if (got == 0 && comp_have_ == 0) bgzf_eof_ = true;
            }
            if (out_tot > 0) {
                buf_pos_ = 0;
                buf_len_ = out_tot;
                return true;
            }
            if (bgzf_eof_) return false;
        }
    }
#endif

    // Returns: -1 on EOF with 0 chars, 0 on empty line, +1 on non-empty line
    int skip_line(int inflate_threads) {
        size_t n_chars = 0;
        while (true) {
            if (buf_pos_ >= buf_len_) {
                if (!refill(inflate_threads)) return n_chars > 0 ? 1 : -1;
            }
            const char* start = buf_.data() + buf_pos_;
            const size_t avail = buf_len_ - buf_pos_;
            const void* nl = std::memchr(start, '\n', avail);
            if (nl) {
                const size_t chunk = static_cast<const char*>(nl) - start;
                size_t eff = chunk;
                if (eff > 0 && start[eff - 1] == '\r') --eff;
                n_chars += eff;
                buf_pos_ += chunk + 1;
                return n_chars > 0 ? 1 : 0;
            }
            n_chars += avail;
            buf_pos_ = buf_len_;
        }
    }

    bool read_line_append(std::vector<char>& out, int inflate_threads) {
        const size_t init_sz = out.size();
        while (true) {
            if (buf_pos_ >= buf_len_) {
                if (!refill(inflate_threads)) return out.size() > init_sz;
            }
            const char* start = buf_.data() + buf_pos_;
            const size_t avail = buf_len_ - buf_pos_;
            const void* nl = std::memchr(start, '\n', avail);
            if (nl) {
                size_t chunk = static_cast<const char*>(nl) - start;
                buf_pos_ += chunk + 1;
                if (chunk > 0 && start[chunk - 1] == '\r') --chunk;
                out.insert(out.end(), start, start + chunk);
                return true;
            }
            out.insert(out.end(), start, start + avail);
            buf_pos_ = buf_len_;
        }
    }

    bool read_line_str(std::string& out, int inflate_threads) {
        out.clear();
        while (true) {
            if (buf_pos_ >= buf_len_) {
                if (!refill(inflate_threads)) return !out.empty();
            }
            const char* start = buf_.data() + buf_pos_;
            const size_t avail = buf_len_ - buf_pos_;
            const void* nl = std::memchr(start, '\n', avail);
            if (nl) {
                const size_t chunk = static_cast<const char*>(nl) - start;
                out.append(start, chunk);
                buf_pos_ += chunk + 1;
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
            out.append(start, avail);
            buf_pos_ = buf_len_;
        }
    }

    std::vector<std::string> paths_;
    std::string current_path_;
    size_t file_idx_ = 0;
    bool is_open_ = false;
    StreamMode mode_ = StreamMode::PLAIN;
#ifndef INTAGLIO_NO_ZLIB
    gzFile gz_ = nullptr;
#endif
    FILE* fp_ = nullptr;
    std::vector<char> comp_buf_;
    size_t comp_have_ = 0;
    int64_t total_comp_read_ = 0;
    bool bgzf_eof_ = false;
    std::vector<char> buf_;
    size_t buf_pos_ = 0;
    size_t buf_len_ = 0;
    std::string line_hdr_;
    std::string line_plus_;
};

// ============================================================================
// 2. Bit-Parallel Short-NFR Dovetail Overlap & Nextera ME Adapter Trimmer
// ============================================================================
static constexpr char NEXTERA_ME[20] = "CTGTCTCTTATACACATCT";

inline char comp_base(char c) {
    switch (c) {
        case 'A': case 'a': return 'T';
        case 'C': case 'c': return 'G';
        case 'G': case 'g': return 'C';
        case 'T': case 't': return 'A';
        default: return 'N';
    }
}

inline int match_nextera_prefix(const char* s, int avail) {
    const int check = std::min(avail, 12);
    if (check < 4) return 0;
    int mm = 0;
    for (int i = 0; i < check; ++i) {
        const char c = static_cast<char>(std::toupper(static_cast<unsigned char>(s[i])));
        if (c != NEXTERA_ME[i]) ++mm;
    }
    const int max_mm = std::max(1, check / 4);
    return (mm <= max_mm) ? 1 : 0;
}

// Find 3' Nextera ME adapter occurrence (>= 10 bp match with <= 1 mismatch)
inline int find_nextera_3p(const char* s, int len) {
    if (len < 22) return len;
    // Quick 6-mer filter on "CTGTCT" allowing 1 mismatch at pos 0..5
    for (int pos = 18; pos <= len - 10; ++pos) {
        const int cmp_len = std::min(14, len - pos);
        int mm = 0;
        for (int j = 0; j < cmp_len; ++j) {
            const char c = static_cast<char>(std::toupper(static_cast<unsigned char>(s[pos + j])));
            if (c != NEXTERA_ME[j]) {
                if (++mm > 1) break;
            }
        }
        if (mm <= 1) return pos;
    }
    return len;
}

// Symmetric short-NFR overlap + Nextera read-through trimmer (< 40 ns/pair).
// Modifies len1 and len2 in-place to the trimmed genomic insert lengths.
// Single shared effective per-base sequencing/divergence rate across dovetail trimming, max_ed, and MAPQ log-odds
static constexpr double ALIGNER_EPS_EFF = 0.04;

inline void trim_short_nfr_pair(const char* r1, int& len1, const char* r2, int& len2) {
    const int min_l = std::min(len1, len2);
    if (min_l < 20) return;

    // Pack R1 and RC(R2) prefix into 2-bit LSB-first words (up to 160 bp fast path)
    // Dovetail overlap of length d means R1[0..d) == rc(R2[0..d)).
    // Check d from min_l - 1 down to 20 (skip d == min_l since full-length has no adapter tail).
    // Fast pre-check: check Nextera prefix or exact 8-bp end match to avoid O(L^2) work on normal long fragments!
    const int max_d = min_l - 1;
    // Notice: if true fragment length is d < min_l, then BOTH:
    //   R1[0..3] == rc(R2[d-4..d)) AND R1[d-4..d) == rc(R2[0..3])!
    // Encoding R2[0..7] RC once lets us filter candidate d in O(L) with a single 16-bit integer compare!
    uint16_t r2_head_rc8 = 0;
    bool r2_head_ok = true;
    for (int i = 0; i < 8; ++i) {
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(r2[7 - i]));
        if (b < 0) { r2_head_ok = false; break; }
        r2_head_rc8 = static_cast<uint16_t>((r2_head_rc8 << 2) | (3 - b));
    }

    uint16_t r1_head_rc8 = 0;
    bool r1_head_ok = true;
    for (int i = 0; i < 8; ++i) {
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(r1[7 - i]));
        if (b < 0) { r1_head_ok = false; break; }
        r1_head_rc8 = static_cast<uint16_t>((r1_head_rc8 << 2) | (3 - b));
    }

    // Build rolling 8-mer codes on R1 and R2 to find candidate overlap lengths d in O(L)
    // Derived 1-sigma Binomial(d, ALIGNER_EPS_EFF) mismatch budget
    auto verify_dovetail = [&](int d) -> bool {
        const double mu = static_cast<double>(d) * ALIGNER_EPS_EFF;
        const int max_mm = std::max(1, static_cast<int>(std::floor(mu + std::sqrt(mu * (1.0 - ALIGNER_EPS_EFF)))));
        int mm = 0;
        for (int i = 0; i < d; ++i) {
            const char c1 = static_cast<char>(std::toupper(static_cast<unsigned char>(r1[i])));
            const char c2 = comp_base(r2[d - 1 - i]);
            if (c1 != c2) {
                if (++mm > max_mm) return false;
            }
        }
        const int tail1 = len1 - d;
        const int tail2 = len2 - d;
        const bool ad1 = (tail1 >= 4) && match_nextera_prefix(r1 + d, tail1);
        const bool ad2 = (tail2 >= 4) && match_nextera_prefix(r2 + d, tail2);
        if (ad1 || ad2) return true;
        // Adapter-free exact/1-mm dovetail for synthetic or non-Nextera short fragments
        if (d >= 26 && mm <= 1) return true;
        return false;
    };

    if (r2_head_ok) {
        uint16_t w = 0;
        int run = 0;
        for (int i = 0; i < max_d; ++i) {
            const int8_t b = ascii_to_2bit(static_cast<uint8_t>(r1[i]));
            if (b < 0) { run = 0; w = 0; continue; }
            w = static_cast<uint16_t>((w << 2) | b);
            if (++run >= 8) {
                const int d = i + 1;  // R1[d-8..d) matches rc(R2[0..8))
                if (d >= 20 && d <= max_d && w == r2_head_rc8) {
                    if (verify_dovetail(d)) {
                        len1 = d;
                        len2 = d;
                        return;
                    }
                }
            }
        }
    }
    if (r1_head_ok) {
        uint16_t w = 0;
        int run = 0;
        for (int i = 0; i < max_d; ++i) {
            const int8_t b = ascii_to_2bit(static_cast<uint8_t>(r2[i]));
            if (b < 0) { run = 0; w = 0; continue; }
            w = static_cast<uint16_t>((w << 2) | b);
            if (++run >= 8) {
                const int d = i + 1;  // R2[d-8..d) matches rc(R1[0..8))
                if (d >= 20 && d <= max_d && w == r1_head_rc8) {
                    if (verify_dovetail(d)) {
                        len1 = d;
                        len2 = d;
                        return;
                    }
                }
            }
        }
    }

    // Fallback: independent 3' Nextera ME suffix check on each mate (catches cases with 1 error in the 8-bp head)
    const int t1 = find_nextera_3p(r1, len1);
    const int t2 = find_nextera_3p(r2, len2);
    if (t1 < len1 && t2 < len2 && std::abs(t1 - t2) <= 2) {
        const int d = std::min(t1, t2);
        if (d >= 20 && verify_dovetail(d)) {
            len1 = d;
            len2 = d;
            return;
        }
    }
    if (t1 < len1 && t1 >= 20) len1 = t1;
    if (t2 < len2 && t2 >= 20) len2 = t2;
}

// ============================================================================
// 3. 2-Bit Fast-Path Gapless Verifier & Portable Multi-Word Myers Edit Distance
// ============================================================================
struct PackedQuery {
    static constexpr int MAX_WORDS = 8;  // up to 256 bp fast path
    int len = 0;
    int n_words = 0;
    uint64_t seq2[MAX_WORDS] = {};       // LSB-first 2-bit bases (matches seq2bit!)
    uint64_t nmask[MAX_WORDS] = {};      // 1 at even bit (2*i) where base i is N
    std::string ascii;                   // uppercase A/C/G/T/N
};

inline void pack_query(const char* s, int len, bool rc, PackedQuery& pq) {
    pq.len = len;
    pq.ascii.resize(static_cast<size_t>(len));
    pq.n_words = (len <= PackedQuery::MAX_WORDS * 32) ? ((len + 31) >> 5) : 0;
    for (int w = 0; w < pq.n_words; ++w) { pq.seq2[w] = 0; pq.nmask[w] = 0; }
    static constexpr char BASES[4] = {'A', 'C', 'G', 'T'};
    for (int i = 0; i < len; ++i) {
        const char raw = rc ? s[len - 1 - i] : s[i];
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(raw));
        if (b < 0) {
            pq.ascii[static_cast<size_t>(i)] = 'N';
            if (pq.n_words > 0) {
                pq.nmask[i >> 5] |= (1ULL << ((i & 31) << 1));
            }
        } else {
            const uint8_t ub = rc ? static_cast<uint8_t>(3 - b) : static_cast<uint8_t>(b);
            pq.ascii[static_cast<size_t>(i)] = BASES[ub];
            if (pq.n_words > 0) {
                pq.seq2[i >> 5] |= (static_cast<uint64_t>(ub) << ((i & 31) << 1));
            }
        }
    }
}

// Ultra-fast gapless mismatch count directly against 2-bit packed genome (~6-12 ns for 50-100 bp!)
inline int count_gapless_mm_2bit(
    const MappedIndex& idx,
    const PackedQuery& pq,
    uint64_t ref_start,
    int max_mm
) {
    if (pq.n_words > 0) {
        const uint64_t* seq2bit = idx.seq2bit();
        const uint64_t n_ref_words = idx.seq2bit_words();
        int mm = 0;
        for (int w = 0; w < pq.n_words; ++w) {
            const int rem = pq.len - (w << 5);
            const uint64_t refw = extract_packed_u64_lsb(seq2bit, ref_start + static_cast<uint64_t>(w << 5), n_ref_words);
            uint64_t diff = pq.seq2[w] ^ refw;
            uint64_t mm_bits = ((diff | (diff >> 1)) & 0x5555555555555555ULL) | pq.nmask[w];
            if (rem < 32) {
                mm_bits &= ((1ULL << (2 * rem)) - 1ULL);
            }
            mm += static_cast<int>(std::popcount(mm_bits));
            if (mm > max_mm) return mm;
        }
        return mm;
    }
    // Fallback for reads > 256 bp
    int mm = 0;
    const uint64_t* seq2bit = idx.seq2bit();
    for (int i = 0; i < pq.len; ++i) {
        const int8_t qb = ascii_to_2bit(static_cast<uint8_t>(pq.ascii[static_cast<size_t>(i)]));
        if (qb < 0 || static_cast<uint8_t>(qb) != get_packed_base(seq2bit, ref_start + static_cast<uint64_t>(i))) {
            if (++mm > max_mm) return mm;
        }
    }
    return mm;
}

// Portable 64-bit single-word & multi-word Myers semi-global edit-distance aligner.
// Finds min edit distance of query Q[0..m-1] aligned semi-globally inside ref[t_start .. t_start+t_len).
// Returns best edit distance and sets best_end_rel (exclusive end offset in [1..t_len]).
struct MyersResult {
    int ed = 999999;
    int start_rel = 0;  // 0-based inclusive start relative to t_start
    int end_rel = 0;    // 0-based exclusive end relative to t_start
};

inline void myers_scan_forward_1w(
    const char* q, int m,
    const uint64_t* seq2bit, uint64_t t_start, int t_len,
    bool reverse_q, bool reverse_t,
    int& best_ed, int& best_end_inclusive
) {
    uint64_t peq[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    for (int i = 0; i < m; ++i) {
        const char ch = reverse_q ? q[m - 1 - i] : q[i];
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(ch));
        if (b >= 0) peq[static_cast<size_t>(b)] |= (1ULL << i);
    }
    const uint64_t high_bit = 1ULL << (m - 1);
    uint64_t pv = ~0ULL;
    uint64_t mv = 0ULL;
    int score = m;
    best_ed = m;
    best_end_inclusive = m - 1;

    for (int j = 0; j < t_len; ++j) {
        const uint64_t rpos = reverse_t ? (t_start + static_cast<uint64_t>(t_len - 1 - j)) : (t_start + static_cast<uint64_t>(j));
        const uint8_t rb = get_packed_base(seq2bit, rpos);
        const uint64_t eq = peq[rb];
        const uint64_t xv = eq | mv;
        const uint64_t xh = (((eq & pv) + pv) ^ pv) | eq;
        uint64_t ph = mv | ~(xh | pv);
        uint64_t mh = pv & xh;
        if (ph & high_bit) ++score;
        else if (mh & high_bit) --score;
        ph <<= 1;
        mh <<= 1;
        pv = mh | ~(xv | ph);
        mv = ph & xv;
        if (score < best_ed) {
            best_ed = score;
            best_end_inclusive = j;
        }
    }
}

inline void myers_scan_forward_mw(
    const char* q, int m,
    const uint64_t* seq2bit, uint64_t t_start, int t_len,
    bool reverse_q, bool reverse_t,
    int& best_ed, int& best_end_inclusive
) {
    // Small-Buffer-Optimized Myers bitvectors: zero heap allocation for <= 1,024 bp short reads,
    // automatic dynamic heap fallback for arbitrarily long reads (> 1,024 bp NanoATAC/Fiber-seq/HiFi).
    static constexpr int MAX_STACK_MW = 16;
    const int n_w = (m + 63) >> 6;
    if (n_w <= 0) { best_ed = 0; best_end_inclusive = 0; return; }

    uint64_t peq_stack[4 * MAX_STACK_MW];
    uint64_t pv_stack[MAX_STACK_MW];
    uint64_t mv_stack[MAX_STACK_MW];
    std::vector<uint64_t> peq_heap, pv_heap, mv_heap;
    uint64_t* peq = peq_stack;
    uint64_t* pv = pv_stack;
    uint64_t* mv = mv_stack;
    if (n_w <= MAX_STACK_MW) {
        std::memset(peq_stack, 0, sizeof(uint64_t) * 4U * static_cast<size_t>(n_w));
    } else {
        peq_heap.assign(static_cast<size_t>(4 * n_w), 0ULL);
        pv_heap.resize(static_cast<size_t>(n_w));
        mv_heap.resize(static_cast<size_t>(n_w));
        peq = peq_heap.data();
        pv = pv_heap.data();
        mv = mv_heap.data();
    }

    for (int i = 0; i < m; ++i) {
        const char ch = reverse_q ? q[m - 1 - i] : q[i];
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(ch));
        if (b >= 0) peq[static_cast<size_t>(b) * static_cast<size_t>(n_w) + static_cast<size_t>(i >> 6)] |= (1ULL << (i & 63));
    }
    for (int w = 0; w < n_w; ++w) { pv[w] = ~0ULL; mv[w] = 0ULL; }
    const int last_w = n_w - 1;
    const uint64_t high_bit = 1ULL << ((m - 1) & 63);
    int score = m;
    best_ed = m;
    best_end_inclusive = m - 1;

    for (int j = 0; j < t_len; ++j) {
        const uint64_t rpos = reverse_t ? (t_start + static_cast<uint64_t>(t_len - 1 - j)) : (t_start + static_cast<uint64_t>(j));
        const uint8_t rb = get_packed_base(seq2bit, rpos);
        const uint64_t* peq_rb = peq + static_cast<size_t>(rb) * static_cast<size_t>(n_w);
        uint64_t ph_in = 0ULL, mh_in = 0ULL;
        uint64_t add_carry = 0ULL;
        for (int w = 0; w < n_w; ++w) {
            const uint64_t eq = peq_rb[w];
            const uint64_t pvw = pv[w];
            const uint64_t mvw = mv[w];
            const uint64_t xv = eq | mvw;
            const uint64_t eq_or_mh = eq | mh_in;
            const uint64_t a = eq_or_mh & pvw;
            const uint64_t sum1 = a + pvw;
            const uint64_t c1 = (sum1 < a) ? 1ULL : 0ULL;
            const uint64_t sum2 = sum1 + add_carry;
            const uint64_t c2 = (sum2 < sum1) ? 1ULL : 0ULL;
            add_carry = c1 | c2;
            const uint64_t xh = (sum2 ^ pvw) | eq_or_mh;
            uint64_t ph = mvw | ~(xh | pvw);
            uint64_t mh = pvw & xh;
            if (w == last_w) {
                if (ph & high_bit) ++score;
                else if (mh & high_bit) --score;
            }
            const uint64_t ph_out = ph >> 63;
            const uint64_t mh_out = mh >> 63;
            ph = (ph << 1) | ph_in;
            mh = (mh << 1) | mh_in;
            pv[w] = mh | ~(xv | ph);
            mv[w] = ph & xv;
            ph_in = ph_out;
            mh_in = mh_out;
        }
        if (score < best_ed) {
            best_ed = score;
            best_end_inclusive = j;
        }
    }
}

inline MyersResult align_semiglobal_myers(
    const MappedIndex& idx,
    const PackedQuery& pq,
    uint64_t contig_start,
    uint64_t contig_end,
    uint64_t approx_start,
    int max_ed
) {
    MyersResult res;
    const int m = pq.len;
    if (m <= 0) return res;

    // 1. Ultra-fast gapless 2-bit XOR/popcount fast path!
    if (approx_start >= contig_start && approx_start + static_cast<uint64_t>(m) <= contig_end &&
        !idx.overlaps_nrun(approx_start, approx_start + static_cast<uint64_t>(m))) {
        const int fast_cap = std::min(max_ed, std::max(2, m / 25));
        const int mm = count_gapless_mm_2bit(idx, pq, approx_start, fast_cap);
        if (mm <= fast_cap) {
            res.ed = mm;
            res.start_rel = 0;
            res.end_rel = m;
            return res;
        }
    }

    // 2. Banded Myers semi-global forward scan
    const int band = std::max(8, max_ed + 4);
    const uint64_t t_start = (approx_start > contig_start + static_cast<uint64_t>(band))
        ? (approx_start - static_cast<uint64_t>(band))
        : contig_start;
    const uint64_t t_end = std::min<uint64_t>(contig_end, approx_start + static_cast<uint64_t>(m + band));
    if (t_end <= t_start || static_cast<int>(t_end - t_start) < std::max(1, m - max_ed)) {
        return res;
    }
    const int t_len = static_cast<int>(t_end - t_start);
    int best_ed = m;
    int best_end_inc = m - 1;
    if (m <= 64) {
        myers_scan_forward_1w(pq.ascii.data(), m, idx.seq2bit(), t_start, t_len, false, false, best_ed, best_end_inc);
    } else {
        myers_scan_forward_mw(pq.ascii.data(), m, idx.seq2bit(), t_start, t_len, false, false, best_ed, best_end_inc);
    }
    if (best_ed > max_ed) {
        res.ed = best_ed;
        return res;
    }

    // Check N-runs inside the winning slice: any N in reference counts as mismatch (avoid aligning into poly-N gap!)
    const uint64_t win_end = t_start + static_cast<uint64_t>(best_end_inc + 1);
    const uint64_t rev_span = std::min<uint64_t>(win_end - contig_start, static_cast<uint64_t>(m + best_ed));
    const uint64_t rev_start = win_end - rev_span;
    if (idx.overlaps_nrun(rev_start, win_end)) {
        // Reject alignments overlapping reference N-gaps (> max_ed Ns or boundary gap)
        return res;
    }

    // 3. Reverse Myers pass from win_end to recover EXACT 5' alignment start coordinate!
    int rev_ed = m;
    int rev_end_inc = m - 1;
    if (best_ed == 0) {
        rev_ed = 0;
        rev_end_inc = m - 1;
    } else if (m <= 64) {
        myers_scan_forward_1w(pq.ascii.data(), m, idx.seq2bit(), rev_start, static_cast<int>(rev_span), true, true, rev_ed, rev_end_inc);
    } else {
        myers_scan_forward_mw(pq.ascii.data(), m, idx.seq2bit(), rev_start, static_cast<int>(rev_span), true, true, rev_ed, rev_end_inc);
    }
    const uint64_t exact_start = win_end - static_cast<uint64_t>(rev_end_inc + 1);

    res.ed = best_ed;
    res.start_rel = static_cast<int>(static_cast<int64_t>(exact_start) - static_cast<int64_t>(approx_start));
    res.end_rel = static_cast<int>(static_cast<int64_t>(win_end) - static_cast<int64_t>(approx_start));
    return res;
}

// ============================================================================
// 4. Per-Mate Seeding, Diagonal Clustering, Local Mate Rescue & Paired MAPQ
// ============================================================================
struct AnchorCluster {
    uint64_t approx_start = 0;
    int32_t contig_id = -1;
    uint8_t strand = 0;  // 0 = read maps +, 1 = read maps - (rc)
    uint16_t votes = 0;
};

struct VerifiedHit {
    int32_t contig_id = -1;
    uint64_t ref_start = 0;  // linear genome 0-based inclusive
    uint64_t ref_end = 0;    // linear genome 0-based exclusive
    uint8_t strand = 0;
    int ed = 999999;
};

struct MateScratch {
    struct RawHit {
        uint64_t diag;  // (strand << 48) | approx_start
    };
    struct SeedQ {
        uint64_t kmer;
        int rpos;
        uint8_t qstrand;
        MappedIndex::LookupHit hit;
    };
    struct CandPair {
        int32_t contig_id;
        uint64_t t_start;
        uint64_t t_end;
        int ed;
        int from_rescue;
    };
    struct SidecarPairSpan {
        uint64_t r1_start = 0;
        uint64_t r1_end = 0;
        uint64_t r2_start = 0;
        uint64_t r2_end = 0;
        uint8_t r1_strand = 0;
        uint8_t r1_ed = 0;
        uint8_t r2_ed = 0;
    };
    struct RawPairCand {
        int32_t contig_id;
        uint16_t votes;
        bool is_fr;
        AnchorCluster fwd_cl;
        AnchorCluster rc_cl;
    };
    std::vector<SeedQ> qseeds;
    std::vector<RawHit> hits;
    std::vector<AnchorCluster> clusters_fwd;  // sorted by approx_start (strand == 0)
    std::vector<AnchorCluster> clusters_rc;   // sorted by approx_start (strand == 1)
    std::vector<AnchorCluster> top_clusters;  // top voted clusters across both strands for mate rescue
    std::vector<CandPair> pairs_buf;          // reusable pair candidates buffer (no 64-pair cap)
    std::vector<SidecarPairSpan> pairs_sc_buf;
    std::vector<RawPairCand> raw_cands_buf;   // reusable concordant pair buffer (no 128-pair cap)
    std::vector<int> split_pref;              // reusable O(m) split-indel prefix mismatch array
    PackedQuery pq_fwd;
    PackedQuery pq_rc;
    bool pq_fwd_ready = false;
    bool pq_rc_ready = false;
    int n_seeds_extracted = 0;
    int n_hyper_repeats = 0;
    int n_unique_seeds = 0;
    int n_disjoint_uniq_seeds = 0;
    int best_uniq_seed_minq = 40;
    int u_lo = 0;
    int u_hi = 0;
    int n_skipped_high = 0;
};

inline void find_mate_clusters(
    const MappedIndex& idx,
    const char* seq,
    int len,
    MateScratch& sc,
    const char* qual = nullptr,
    int qlen = 0
) {
    sc.hits.clear();
    sc.clusters_fwd.clear();
    sc.clusters_rc.clear();
    sc.top_clusters.clear();
    sc.pq_fwd_ready = false;
    sc.pq_rc_ready = false;
    sc.n_seeds_extracted = 0;
    sc.n_hyper_repeats = 0;
    sc.n_unique_seeds = 0;
    sc.n_disjoint_uniq_seeds = 0;
    sc.best_uniq_seed_minq = 40;
    sc.u_lo = 0;
    sc.u_hi = len;
    sc.n_skipped_high = 0;
    const auto& hdr = idx.header();
    const int k = static_cast<int>(hdr.k);
    if (len < k) return;

    sc.qseeds.clear();
    int n_disjoint_primary = 0;
    int last_prim_end = -1;
    int last_uniq_end = -1;
    int best_uq = -1;

    extract_open_syncmers_ascii(seq, len, k, static_cast<int>(hdr.s), static_cast<int>(hdr.t),
        [&](uint64_t ck, int rpos, uint8_t qs) {
            ++sc.n_seeds_extracted;
            auto h = idx.lookup(ck);
            if (h.is_hyper_repeat) {
                ++sc.n_hyper_repeats;
            } else if (h.count > 0) {
                sc.qseeds.push_back({ck, rpos, qs, h});
                if (h.count == 1U) {
                    ++sc.n_unique_seeds;
                    if (rpos > sc.u_lo) sc.u_lo = rpos;
                    if (rpos + k < sc.u_hi) sc.u_hi = rpos + k;
                    if (rpos >= last_uniq_end) {
                        ++sc.n_disjoint_uniq_seeds;
                        last_uniq_end = rpos + k;
                    }
                    int s_minq = 40;
                    if (qual && qlen >= rpos + k) {
                        s_minq = 60;
                        for (int j = rpos; j < rpos + k; ++j) {
                            int ph = static_cast<int>(static_cast<unsigned char>(qual[j])) - 33;
                            if (ph < 0) ph = 0;
                            if (ph < s_minq) s_minq = ph;
                        }
                    }
                    if (s_minq > best_uq) best_uq = s_minq;
                }
                if (h.count <= hdr.f_primary && rpos >= last_prim_end) {
                    ++n_disjoint_primary;
                    last_prim_end = rpos + k;
                }
            }
        }
    );
    if (best_uq >= 0) sc.best_uniq_seed_minq = best_uq;
    if (sc.qseeds.empty()) return;

    // Two-tier empirical multiplicity cap: require >=2 DISJOINT primary syncmers before capping at f_primary,
    // so a 1-SNP paralog inside a multi-copy repeat expands all <= f_rescue consensus competitors cleanly!
    const uint32_t occ_cap = (n_disjoint_primary >= 2) ? hdr.f_primary : hdr.f_rescue;

    for (size_t i = 0; i < sc.qseeds.size(); ++i) {
        const auto& sq = sc.qseeds[i];
        if (sq.hit.count > occ_cap) {
            ++sc.n_skipped_high;
            continue;
        }
        if (!sq.hit.is_multi) {
            const uint8_t align_strand = sq.qstrand ^ sq.hit.single_strand;
            const uint64_t qoff = (align_strand == 0U)
                ? static_cast<uint64_t>(sq.rpos)
                : static_cast<uint64_t>(len - k - sq.rpos);
            if (sq.hit.single_pos >= qoff) {
                const uint64_t approx = sq.hit.single_pos - qoff;
                sc.hits.push_back({(static_cast<uint64_t>(align_strand) << 48) | approx});
            }
        } else {
            const uint64_t base_off = sq.hit.multi_off;
            for (uint32_t m = 0; m < sq.hit.count; ++m) {
                uint64_t pos = 0;
                uint8_t rst = 0;
                idx.get_multi_occ(base_off + m, pos, rst);
                const uint8_t align_strand = sq.qstrand ^ rst;
                const uint64_t qoff = (align_strand == 0U)
                    ? static_cast<uint64_t>(sq.rpos)
                    : static_cast<uint64_t>(len - k - sq.rpos);
                if (pos >= qoff) {
                    const uint64_t approx = pos - qoff;
                    sc.hits.push_back({(static_cast<uint64_t>(align_strand) << 48) | approx});
                }
            }
        }
    }
    if (sc.hits.empty()) return;

    std::sort(sc.hits.begin(), sc.hits.end(), [](const MateScratch::RawHit& a, const MateScratch::RawHit& b) {
        return a.diag < b.diag;
    });

    // Cluster hits within +-8 bp on the same strand, keeping ALL clusters in sorted coordinate order
    // (ZERO truncation before paired co-location -> sees ALL competing repeat copies up to f_rescue!)
    size_t i = 0;
    while (i < sc.hits.size()) {
        const uint8_t st = static_cast<uint8_t>(sc.hits[i].diag >> 48);
        const uint64_t start0 = sc.hits[i].diag & ((1ULL << 48) - 1ULL);
        uint64_t prev = start0;
        size_t j = i + 1;
        while (j < sc.hits.size()) {
            const uint8_t st2 = static_cast<uint8_t>(sc.hits[j].diag >> 48);
            const uint64_t p2 = sc.hits[j].diag & ((1ULL << 48) - 1ULL);
            if (st2 != st || p2 > prev + 8ULL) break;
            prev = p2;
            ++j;
        }
        const uint64_t med = sc.hits[i + (j - i) / 2].diag & ((1ULL << 48) - 1ULL);
        const int32_t cid = idx.pos_to_contig(med);
        if (cid >= 0) {
            AnchorCluster cl{med, cid, st, static_cast<uint16_t>(std::min<size_t>(j - i, 65535))};
            if (st == 0U) sc.clusters_fwd.push_back(cl);
            else sc.clusters_rc.push_back(cl);
        }
        i = j;
    }

    // Build top-16 list by votes strictly for single-mate rescue fallback (evaluates up to 12 copies)
    sc.top_clusters.reserve(sc.clusters_fwd.size() + sc.clusters_rc.size());
    sc.top_clusters.insert(sc.top_clusters.end(), sc.clusters_fwd.begin(), sc.clusters_fwd.end());
    sc.top_clusters.insert(sc.top_clusters.end(), sc.clusters_rc.begin(), sc.clusters_rc.end());
    if (sc.top_clusters.size() > 16) {
        std::nth_element(sc.top_clusters.begin(), sc.top_clusters.begin() + 16, sc.top_clusters.end(),
            [](const AnchorCluster& a, const AnchorCluster& b) {
                return (a.votes != b.votes) ? (a.votes > b.votes) : (a.approx_start < b.approx_start);
            });
        sc.top_clusters.resize(16);
    }
    std::sort(sc.top_clusters.begin(), sc.top_clusters.end(), [](const AnchorCluster& a, const AnchorCluster& b) {
        return (a.votes != b.votes) ? (a.votes > b.votes) : (a.approx_start < b.approx_start);
    });
}

inline const PackedQuery& get_packed_mate(const char* seq, int len, uint8_t strand, MateScratch& sc) {
    if (strand == 0U) {
        if (!sc.pq_fwd_ready) { pack_query(seq, len, false, sc.pq_fwd); sc.pq_fwd_ready = true; }
        return sc.pq_fwd;
    } else {
        if (!sc.pq_rc_ready) { pack_query(seq, len, true, sc.pq_rc); sc.pq_rc_ready = true; }
        return sc.pq_rc;
    }
}

inline VerifiedHit verify_cluster(
    const MappedIndex& idx,
    const char* seq,
    int len,
    const AnchorCluster& cl,
    int max_ed,
    MateScratch& sc
) {
    VerifiedHit vh;
    const auto& ci = idx.contigs()[static_cast<size_t>(cl.contig_id)];
    const uint64_t cstart = ci.offset;
    const uint64_t cend = ci.offset + ci.length;
    const PackedQuery& pq = get_packed_mate(seq, len, cl.strand, sc);
    auto mr = align_semiglobal_myers(idx, pq, cstart, cend, cl.approx_start, max_ed);
    if (mr.ed <= max_ed) {
        const int64_t rs = static_cast<int64_t>(cl.approx_start) + mr.start_rel;
        const int64_t re = static_cast<int64_t>(cl.approx_start) + mr.end_rel;
        if (rs >= static_cast<int64_t>(cstart) && re <= static_cast<int64_t>(cend) && re > rs) {
            vh.contig_id = cl.contig_id;
            vh.ref_start = static_cast<uint64_t>(rs);
            vh.ref_end = static_cast<uint64_t>(re);
            vh.strand = cl.strand;
            vh.ed = mr.ed;
            return vh;
        }
    }

    // Collinear split-cluster affine-gap recovery for structural indels (>24 bp deletions/insertions inside a read)
    const auto& same_vec = (cl.strand == 0U) ? sc.clusters_fwd : sc.clusters_rc;
    if (len >= 40 && same_vec.size() >= 2) {
        const uint64_t max_sv_gap = 2048ULL;
        const uint64_t* seq2bit = idx.seq2bit();
        auto it_lo = std::lower_bound(
            same_vec.begin(), same_vec.end(),
            (cl.approx_start > max_sv_gap) ? (cl.approx_start - max_sv_gap) : 0ULL,
            [](const AnchorCluster& a, uint64_t v) { return a.approx_start < v; }
        );
        const int min_anchor = std::min(20, len / 4);
        int best_eff_ed = max_ed + 1;
        uint64_t best_rs = 0, best_re = 0;

        for (auto it = it_lo; it != same_vec.end(); ++it) {
            if (it->approx_start > cl.approx_start + max_sv_gap) break;
            if (it->contig_id != cl.contig_id || it->approx_start == cl.approx_start) continue;
            const uint64_t d1 = cl.approx_start;
            const uint64_t d2 = it->approx_start;
            const uint64_t gap = (d2 > d1) ? (d2 - d1) : (d1 - d2);
            if (gap <= 8ULL || gap > max_sv_gap) continue;

            // Test BOTH orientations: (prefix @ d1, suffix @ d2) -> deletion if d2 > d1, insertion if d2 < d1
            // Only keep non-overlapping insertions (gap < len - 2 * min_anchor)
            auto eval_split = [&](uint64_t p_diag, uint64_t s_diag) {
                const bool is_del = (s_diag > p_diag);
                const uint64_t g = is_del ? (s_diag - p_diag) : (p_diag - s_diag);
                if (!is_del && static_cast<int>(g) >= len - 2 * min_anchor) return;
                if (p_diag < cstart || s_diag + static_cast<uint64_t>(len) > cend) return;
                const uint64_t rs = p_diag;
                const uint64_t re = s_diag + static_cast<uint64_t>(len);
                if (re <= rs || idx.overlaps_nrun(rs, re)) return;

                const int suf_shift = is_del ? 0 : static_cast<int>(g);
                const int pref_lim = len - suf_shift;
                if (pref_lim < min_anchor) return;
                // Affine gap penalty: 2 + floor(log2(g))/2 (recovers >24bp indels on 100bp+ reads while blocking random splits)
                int lg2 = 0;
                uint64_t tmp_g = g;
                while (tmp_g >>= 1) ++lg2;
                const int gap_pen = 2 + (lg2 >> 1);
                if (gap_pen > max_ed) return;

                sc.split_pref.assign(static_cast<size_t>(pref_lim + 1), 0);
                for (int i = 0; i < pref_lim; ++i) {
                    const int8_t qb = ascii_to_2bit(static_cast<uint8_t>(pq.ascii[static_cast<size_t>(i)]));
                    const uint8_t rb = get_packed_base(seq2bit, p_diag + static_cast<uint64_t>(i));
                    sc.split_pref[static_cast<size_t>(i + 1)] = sc.split_pref[static_cast<size_t>(i)] + ((qb < 0 || static_cast<uint8_t>(qb) != rb) ? 1 : 0);
                }
                int suf_mm = 0;
                int best_mm = len + 1;
                for (int k = len - 1; k >= min_anchor + suf_shift; --k) {
                    const int8_t qb = ascii_to_2bit(static_cast<uint8_t>(pq.ascii[static_cast<size_t>(k)]));
                    const uint8_t rb = get_packed_base(seq2bit, s_diag + static_cast<uint64_t>(k));
                    if (qb < 0 || static_cast<uint8_t>(qb) != rb) ++suf_mm;
                    if (len - k >= min_anchor) {
                        const int p_end = k - suf_shift;
                        if (p_end >= min_anchor) {
                            const int tot_mm = sc.split_pref[static_cast<size_t>(p_end)] + suf_mm;
                            if (tot_mm < best_mm) best_mm = tot_mm;
                        }
                    }
                }
                const int eff_ed = best_mm + gap_pen;
                if (eff_ed < best_eff_ed) {
                    best_eff_ed = eff_ed;
                    best_rs = rs;
                    best_re = re;
                }
            };
            eval_split(d1, d2);
            eval_split(d2, d1);
        }
        if (best_eff_ed <= max_ed && best_re > best_rs) {
            vh.contig_id = cl.contig_id;
            vh.ref_start = best_rs;
            vh.ref_end = best_re;
            vh.strand = cl.strand;
            vh.ed = best_eff_ed;
        }
    }
    return vh;
}

// Local seed-free 11-mer mate rescue inside a <= 2 kb window on the same contig!
inline VerifiedHit rescue_mate_in_window(
    const MappedIndex& idx,
    const char* seq,
    int len,
    uint8_t target_strand,
    int32_t contig_id,
    uint64_t win_start,
    uint64_t win_end,
    int max_ed,
    MateScratch& sc
) {
    VerifiedHit best;
    if (win_end <= win_start || static_cast<int>(win_end - win_start) < std::max(16, len - max_ed)) return best;
    const PackedQuery& pq = get_packed_mate(seq, len, target_strand, sc);
    const auto& ci = idx.contigs()[static_cast<size_t>(contig_id)];

    // Extract up to 6 evenly-spaced 11-mers from pq.ascii
    constexpr int RK = 11;
    if (len < RK) return best;
    uint32_t q_codes[6];
    int q_offs[6];
    int n_q = 0;
    const int step = std::max(4, (len - RK) / 5);
    for (int pos = 0; pos <= len - RK && n_q < 6; pos += step) {
        uint32_t code = 0;
        bool ok = true;
        for (int j = 0; j < RK; ++j) {
            const int8_t b = ascii_to_2bit(static_cast<uint8_t>(pq.ascii[static_cast<size_t>(pos + j)]));
            if (b < 0) { ok = false; break; }
            code = (code << 2) | static_cast<uint32_t>(b);
        }
        if (ok) {
            q_codes[n_q] = code;
            q_offs[n_q] = pos;
            ++n_q;
        }
    }
    if (n_q == 0) return best;

    // Scan the local <= 2 kb window with a rolling 11-mer and verify matching diagonals
    const uint32_t rmask = (1U << (2 * RK)) - 1U;
    uint32_t rw = 0;
    uint64_t cand_diags[16];
    int n_cands = 0;
    const uint64_t* seq2bit = idx.seq2bit();
    for (uint64_t p = win_start; p < win_end; ++p) {
        rw = ((rw << 2) | static_cast<uint32_t>(get_packed_base(seq2bit, p))) & rmask;
        if (p - win_start >= static_cast<uint64_t>(RK - 1)) {
            const uint64_t kpos = p - static_cast<uint64_t>(RK - 1);
            for (int qi = 0; qi < n_q; ++qi) {
                if (rw == q_codes[qi] && kpos >= static_cast<uint64_t>(q_offs[qi])) {
                    const uint64_t approx = kpos - static_cast<uint64_t>(q_offs[qi]);
                    if (approx >= ci.offset && approx + static_cast<uint64_t>(len) <= ci.offset + ci.length + static_cast<uint64_t>(max_ed)) {
                        bool dup = false;
                        for (int c = 0; c < n_cands; ++c) {
                            if (approx + 8ULL >= cand_diags[c] && cand_diags[c] + 8ULL >= approx) { dup = true; break; }
                        }
                        if (!dup && n_cands < 16) cand_diags[n_cands++] = approx;
                    }
                }
            }
        }
    }

    for (int c = 0; c < n_cands; ++c) {
        AnchorCluster cl{cand_diags[c], contig_id, target_strand, 1};
        auto vh = verify_cluster(idx, seq, len, cl, max_ed, sc);
        if (vh.contig_id >= 0 && vh.ed < best.ed) {
            best = vh;
            if (best.ed == 0) break;
        }
    }
    return best;
}

struct PairAlignResult {
    bool mapped = false;
    int32_t contig_id = -1;
    uint64_t frag_start = 0;  // contig-relative 0-based inclusive (post-Tn5 shift if enabled)
    uint64_t frag_end = 0;    // contig-relative 0-based exclusive
    int mapq = 0;
    int total_ed = 999999;
    uint64_t pre_frag_start = 0;
    uint64_t pre_frag_end = 0;
    uint64_t r1_ref_start = 0;
    uint64_t r1_ref_end = 0;
    uint64_t r2_ref_start = 0;
    uint64_t r2_ref_end = 0;
    uint16_t l1_used = 0;
    uint16_t l2_used = 0;
    uint8_t r1_strand = 0;
    uint8_t r1_ed = 0;
    uint8_t r2_ed = 0;
};

template <bool CaptureSidecar = false>
inline PairAlignResult align_read_pair(
    const MappedIndex& idx,
    const char* r1_seq, int r1_len,
    const char* r2_seq, int r2_len,
    int max_insert,
    int min_mapq,
    bool tn5_shift,
    MateScratch& sc1,
    MateScratch& sc2,
    const char* r1_qual = nullptr, int r1_qlen = 0,
    const char* r2_qual = nullptr, int r2_qlen = 0
) {
    PairAlignResult out;
    // 1. Symmetric short-NFR overlap & Nextera read-through adapter trimming
    int l1 = r1_len, l2 = r2_len;
    trim_short_nfr_pair(r1_seq, l1, r2_seq, l2);
    if (l1 < 18 || l2 < 18) return out;

    // Effective per-base error/divergence rate eps_eff = 0.04 (also derives LAMBDA = ln(3*(1-eps)/eps) = ln(72))
    auto derived_max_ed = [](int len) -> int {
        const double mu = static_cast<double>(len) * ALIGNER_EPS_EFF;
        return std::max(2, static_cast<int>(std::floor(mu + 2.0 * std::sqrt(mu * (1.0 - ALIGNER_EPS_EFF)))));
    };
    const int max_ed1 = derived_max_ed(l1);
    const int max_ed2 = derived_max_ed(l2);

    // 2. Seed & cluster both mates (ALL clusters retained + unique-seed Phred quality tracked!)
    find_mate_clusters(idx, r1_seq, l1, sc1, r1_qual, r1_qlen);
    find_mate_clusters(idx, r2_seq, l2, sc2, r2_qual, r2_qlen);
    if (sc1.top_clusters.empty() && sc2.top_clusters.empty()) return out;

    const uint64_t eff_max_insert = std::max<uint64_t>(
        static_cast<uint64_t>(max_insert),
        static_cast<uint64_t>(std::max(l1, l2)) + static_cast<uint64_t>(max_ed1 + max_ed2) + 64ULL
    );
    auto& pairs = sc1.pairs_buf;
    pairs.clear();
    auto& pairs_sc = sc1.pairs_sc_buf;
    if constexpr (CaptureSidecar) pairs_sc.clear();

    auto add_pair = [&](
        int32_t cid, uint64_t ts, uint64_t te, int ed, int from_r,
        uint64_t r1s, uint64_t r1e, uint64_t r2s, uint64_t r2e,
        uint8_t r1_str, int ed1, int ed2
    ) -> bool {
        if (te <= ts || (te - ts) > eff_max_insert) return false;
        for (size_t i = 0; i < pairs.size(); ++i) {
            if (pairs[i].contig_id == cid &&
                ts + 50ULL >= pairs[i].t_start && pairs[i].t_start + 50ULL >= ts) {
                const bool became_exact = (ed == 0 && pairs[i].ed > 0);
                if (ed < pairs[i].ed) {
                    pairs[i].t_start = ts;
                    pairs[i].t_end = te;
                    pairs[i].ed = ed;
                    pairs[i].from_rescue = from_r;
                    if constexpr (CaptureSidecar) {
                        pairs_sc[i] = {r1s, r1e, r2s, r2e, r1_str, static_cast<uint8_t>(std::clamp(ed1, 0, 255)), static_cast<uint8_t>(std::clamp(ed2, 0, 255))};
                    }
                } else if (ed == pairs[i].ed && from_r == 0) {
                    pairs[i].from_rescue = 0;
                }
                return became_exact;
            }
        }
        pairs.push_back({cid, ts, te, ed, from_r});
        if constexpr (CaptureSidecar) {
            pairs_sc.push_back({r1s, r1e, r2s, r2e, r1_str, static_cast<uint8_t>(std::clamp(ed1, 0, 255)), static_cast<uint8_t>(std::clamp(ed2, 0, 255))});
        }
        return true;
    };

    // 3. Exact O(n1 + n2) two-pointer linear co-location merge across ALL clusters (FR and RF symmetrically!)
    auto& raw_cands = sc1.raw_cands_buf;
    raw_cands.clear();
    int n_raw_total = 0;
    const uint64_t ins_pad = eff_max_insert + 32ULL;

    auto sweep_concordant = [&](
        const std::vector<AnchorCluster>& fwd_vec,
        const std::vector<AnchorCluster>& rc_vec,
        int rc_len,
        bool is_fr
    ) {
        size_t j0 = 0;
        const size_t nf = fwd_vec.size();
        const size_t nr = rc_vec.size();
        for (size_t i = 0; i < nf; ++i) {
            const auto& cf = fwd_vec[i];
            const uint64_t min_rc = (cf.approx_start > 16ULL) ? (cf.approx_start - 16ULL) : 0ULL;
            while (j0 < nr && rc_vec[j0].approx_start < min_rc) ++j0;
            for (size_t j = j0; j < nr; ++j) {
                const auto& cr = rc_vec[j];
                const uint64_t approx_e = cr.approx_start + static_cast<uint64_t>(rc_len);
                if (approx_e > cf.approx_start + ins_pad) break;
                if (cr.contig_id != cf.contig_id) continue;
                if (approx_e <= cf.approx_start) continue;
                ++n_raw_total;
                const uint16_t vsum = static_cast<uint16_t>(std::min<int>(65535, static_cast<int>(cf.votes) + static_cast<int>(cr.votes)));
                raw_cands.push_back({cf.contig_id, vsum, is_fr, cf, cr});
            }
        }
    };

    sweep_concordant(sc1.clusters_fwd, sc2.clusters_rc, l2, true);
    sweep_concordant(sc2.clusters_fwd, sc1.clusters_rc, l1, false);

    // Sort candidate pairs by seed votes descending (tie-break deterministically by position) and verify dynamically
    std::sort(raw_cands.begin(), raw_cands.end(), [](const MateScratch::RawPairCand& a, const MateScratch::RawPairCand& b) {
        return (a.votes != b.votes) ? (a.votes > b.votes) : (a.fwd_cl.approx_start < b.fwd_cl.approx_start);
    });
    const int n_raw = static_cast<int>(raw_cands.size());
    const uint16_t top_pair_votes = raw_cands.empty() ? 0 : raw_cands[0].votes;
    int eval_limit = 0;
    int exact_ties = 0;
    for (int ci = 0; ci < n_raw; ++ci) {
        const auto& rc = raw_cands[static_cast<size_t>(ci)];
        // Evaluate all candidates up to 256 plus all top-vote-tier candidates beyond 256 (no hard 64 cap)
        if (ci >= 256 && rc.votes + 2 < top_pair_votes) break;
        ++eval_limit;
        VerifiedHit vf, vr;
        if (rc.is_fr) {
            vf = verify_cluster(idx, r1_seq, l1, rc.fwd_cl, max_ed1, sc1);
            if (vf.contig_id < 0) continue;
            vr = verify_cluster(idx, r2_seq, l2, rc.rc_cl, max_ed2, sc2);
            if (vr.contig_id < 0) continue;
        } else {
            vf = verify_cluster(idx, r2_seq, l2, rc.fwd_cl, max_ed2, sc2);
            if (vf.contig_id < 0) continue;
            vr = verify_cluster(idx, r1_seq, l1, rc.rc_cl, max_ed1, sc1);
            if (vr.contig_id < 0) continue;
        }
        if (vr.ref_end > vf.ref_start && (vr.ref_end - vf.ref_start) <= eff_max_insert) {
            const int ed = vf.ed + vr.ed;
            const bool new_locus = rc.is_fr
                ? add_pair(rc.contig_id, vf.ref_start, vr.ref_end, ed, 0, vf.ref_start, vf.ref_end, vr.ref_start, vr.ref_end, 0U, vf.ed, vr.ed)
                : add_pair(rc.contig_id, vf.ref_start, vr.ref_end, ed, 0, vr.ref_start, vr.ref_end, vf.ref_start, vf.ref_end, 1U, vr.ed, vf.ed);
            if (ed == 0 && new_locus && ++exact_ties >= 2 && min_mapq >= 10) {
                return out;
            }
        }
    }

    // 4. Symmetric Mate Rescue across all top-tier anchor clusters if no exact concordant pair was found
    int n_pairs = static_cast<int>(pairs.size());
    int best_so_far = 999999;
    for (int i = 0; i < n_pairs; ++i) if (pairs[static_cast<size_t>(i)].ed < best_so_far) best_so_far = pairs[static_cast<size_t>(i)].ed;
    int tried1 = 0, tried2 = 0;

    if (n_pairs == 0 || best_so_far > 0) {
        const auto& contigs = idx.contigs();
        const uint16_t tv1 = sc1.top_clusters.empty() ? 0 : sc1.top_clusters[0].votes;
        for (size_t i = 0; i < sc1.top_clusters.size(); ++i) {
            const auto& c1 = sc1.top_clusters[i];
            if (tried1 >= 6 && c1.votes + 1 < tv1) break;
            auto vh1 = verify_cluster(idx, r1_seq, l1, c1, max_ed1, sc1);
            if (vh1.contig_id < 0) continue;
            ++tried1;
            const auto& ci = contigs[static_cast<size_t>(c1.contig_id)];
            const uint64_t cstart = ci.offset, cend = ci.offset + ci.length;
            uint64_t ws, we;
            if (c1.strand == 0U) {
                ws = vh1.ref_start;
                we = std::min<uint64_t>(cend, vh1.ref_start + eff_max_insert);
            } else {
                ws = (vh1.ref_end > cstart + eff_max_insert)
                    ? (vh1.ref_end - eff_max_insert) : cstart;
                we = vh1.ref_end;
            }
            auto vh2 = rescue_mate_in_window(idx, r2_seq, l2, c1.strand ^ 1U, c1.contig_id, ws, we, max_ed2, sc2);
            if (vh2.contig_id >= 0) {
                const uint64_t ts = (c1.strand == 0U) ? vh1.ref_start : vh2.ref_start;
                const uint64_t te = (c1.strand == 0U) ? vh2.ref_end : vh1.ref_end;
                const int ed = vh1.ed + vh2.ed;
                const bool nl = add_pair(c1.contig_id, ts, te, ed, 1, vh1.ref_start, vh1.ref_end, vh2.ref_start, vh2.ref_end, c1.strand, vh1.ed, vh2.ed);
                if (ed == 0 && nl && ++exact_ties >= 2 && min_mapq >= 10) return out;
            }
        }
        const uint16_t tv2 = sc2.top_clusters.empty() ? 0 : sc2.top_clusters[0].votes;
        for (size_t j = 0; j < sc2.top_clusters.size(); ++j) {
            const auto& c2 = sc2.top_clusters[j];
            if (tried2 >= 6 && c2.votes + 1 < tv2) break;
            auto vh2 = verify_cluster(idx, r2_seq, l2, c2, max_ed2, sc2);
            if (vh2.contig_id < 0) continue;
            ++tried2;
            const auto& ci = contigs[static_cast<size_t>(c2.contig_id)];
            const uint64_t cstart = ci.offset, cend = ci.offset + ci.length;
            uint64_t ws, we;
            if (c2.strand == 0U) {
                ws = vh2.ref_start;
                we = std::min<uint64_t>(cend, vh2.ref_start + eff_max_insert);
            } else {
                ws = (vh2.ref_end > cstart + eff_max_insert)
                    ? (vh2.ref_end - eff_max_insert) : cstart;
                we = vh2.ref_end;
            }
            auto vh1 = rescue_mate_in_window(idx, r1_seq, l1, c2.strand ^ 1U, c2.contig_id, ws, we, max_ed1, sc1);
            if (vh1.contig_id >= 0) {
                const uint64_t ts = (c2.strand == 0U) ? vh2.ref_start : vh1.ref_start;
                const uint64_t te = (c2.strand == 0U) ? vh1.ref_end : vh2.ref_end;
                const int ed = vh1.ed + vh2.ed;
                const bool nl = add_pair(c2.contig_id, ts, te, ed, 2, vh1.ref_start, vh1.ref_end, vh2.ref_start, vh2.ref_end, c2.strand ^ 1U, vh1.ed, vh2.ed);
                if (ed == 0 && nl && ++exact_ties >= 2 && min_mapq >= 10) return out;
            }
        }
    }
    n_pairs = static_cast<int>(pairs.size());

    if (n_pairs == 0) return out;

    // Hyper-repeat guard for mutated hits where both mates are completely masked by hyper-repeats
    int min_ed_chk = 999999;
    for (int i = 0; i < n_pairs; ++i) if (pairs[i].ed < min_ed_chk) min_ed_chk = pairs[i].ed;
    const bool r1_only_hyper = (sc1.n_hyper_repeats > 0 && sc1.n_seeds_extracted <= sc1.n_hyper_repeats + 1);
    const bool r2_only_hyper = (sc2.n_hyper_repeats > 0 && sc2.n_seeds_extracted <= sc2.n_hyper_repeats + 1);
    if (min_ed_chk > 0 && r1_only_hyper && r2_only_hyper && min_mapq > 0) return out;

    // 5. Select best pair & compute calibrated Bayesian Phred MAPQ with search-completeness posterior
    //    P(wrong | R1, R2) = (M_seen + M_unseen) / (1 + M_seen + M_unseen)
    int best_idx = 0;
    for (int i = 1; i < n_pairs; ++i) {
        if (pairs[i].ed < pairs[best_idx].ed ||
            (pairs[i].ed == pairs[best_idx].ed && pairs[i].t_start < pairs[best_idx].t_start)) {
            best_idx = i;
        }
    }
    const int best_ed = pairs[best_idx].ed;
    const int fr = pairs[best_idx].from_rescue;

    // Smooth continuous Phred-aware per-edit log-odds: combine genomic divergence ALIGNER_EPS_EFF with the
    // anchoring unique seed's Phred sequencing-error probability via exact union probability (zero Q-cutoff cliff!).
    int disc_q_pair = 40;
    if (sc1.n_unique_seeds > 0 && sc2.n_unique_seeds == 0) disc_q_pair = sc1.best_uniq_seed_minq;
    else if (sc2.n_unique_seeds > 0 && sc1.n_unique_seeds == 0) disc_q_pair = sc2.best_uniq_seed_minq;
    else if (sc1.n_unique_seeds > 0 && sc2.n_unique_seeds > 0) disc_q_pair = std::max(sc1.best_uniq_seed_minq, sc2.best_uniq_seed_minq);
    const double p_q_disc = std::min(std::pow(10.0, -0.1 * static_cast<double>(disc_q_pair)), 0.74);
    const double eps_eff_q = std::min(0.74, ALIGNER_EPS_EFF + p_q_disc * (1.0 - ALIGNER_EPS_EFF));
    const double LAMBDA = std::log(3.0 * (1.0 - eps_eff_q) / eps_eff_q);
    double sum_seen = 0.0;
    for (int i = 0; i < n_pairs; ++i) {
        if (i == best_idx) continue;
        const int delta = pairs[i].ed - best_ed;
        if (delta <= 12) sum_seen += std::exp(-LAMBDA * static_cast<double>(delta));
    }

    // Additive Horvitz-Thompson + Laplace search-completeness unseen-locus mass M_unseen:
    //   1) Scales observed competitor Boltzmann mass sum_seen by (eff_unch / K) (zero gap_est constant!)
    //   2) Adds exact Laplace unseen-origin probability eff_unch / (K + 1) whenever best_ed > 0
    double m_unseen = 0.0;
    const int hk1 = sc1.n_hyper_repeats + sc1.n_skipped_high;
    const int hk2 = sc2.n_hyper_repeats + sc2.n_skipped_high;
    const bool both_non_unique = (sc1.n_unique_seeds == 0 && sc2.n_unique_seeds == 0);
    const bool both_repeat_masked = (hk1 > 0 && hk2 > 0);

    auto count_competing_cl = [](const MateScratch& sc) -> int {
        uint16_t mv = 0;
        for (const auto& c : sc.clusters_fwd) if (c.votes > mv) mv = c.votes;
        for (const auto& c : sc.clusters_rc)  if (c.votes > mv) mv = c.votes;
        if (mv == 0) return 0;
        const uint16_t thr = (mv > 1) ? static_cast<uint16_t>(mv - 1) : 1;
        int cnt = 0;
        for (const auto& c : sc.clusters_fwd) if (c.votes >= thr) ++cnt;
        for (const auto& c : sc.clusters_rc)  if (c.votes >= thr) ++cnt;
        return cnt;
    };

    if (fr > 0) {
        const int anc_cl = (fr == 1) ? count_competing_cl(sc1) : count_competing_cl(sc2);
        const int anc_tr = std::max(1, (fr == 1) ? tried1 : tried2);
        const int anc_u  = (fr == 1) ? sc1.n_unique_seeds : sc2.n_unique_seeds;
        const double n_unch = (anc_cl > anc_tr) ? static_cast<double>(anc_cl - anc_tr) : 0.0;
        if (both_non_unique && (both_repeat_masked || n_unch > 0.0)) {
            const double eff_unch = n_unch + (both_repeat_masked ? static_cast<double>(std::min(hk1, hk2)) : 0.0);
            if (sum_seen > 0.0) {
                m_unseen += (eff_unch / static_cast<double>(anc_tr)) * sum_seen;
            }
            if (best_ed > 0) {
                m_unseen += eff_unch / static_cast<double>(anc_tr + 1);
            } else if (both_repeat_masked) {
                m_unseen += (eff_unch / static_cast<double>(anc_tr + 1)) * std::exp(-LAMBDA);
            }
        } else if (anc_u == 0 && best_ed >= 2 && (hk1 + hk2) > 0) {
            // Non-unique anchor mate with >=2 edits and repeat-masked seeds
            m_unseen += static_cast<double>(hk1 + hk2) / static_cast<double>(anc_tr + 1);
        }
    }

    if (n_raw_total > eval_limit && eval_limit > 0) {
        const double n_drop = static_cast<double>(n_raw_total - eval_limit);
        if (sum_seen > 0.0) {
            m_unseen += (n_drop / static_cast<double>(eval_limit)) * sum_seen;
        }
        if (best_ed > 0 && both_non_unique) {
            m_unseen += n_drop / static_cast<double>(eval_limit + 1);
        }
    }

    // Hyper-repeat (> f_rescue / > 8191, e.g. Alu/LINE1) 1-SNP paralog guard (O(k) <= 51 hash lookups, zero new constants!):
    // When mate rescue pairs a hyper-repeat mate with an anchor mate carrying only 1 disjoint unique syncmer cluster
    // alongside hyper-repeats, test whether substituting 1 base inside the narrow unique-seed intersection [u_lo, u_hi)
    // maps ALL anchor syncmers into hyper-repeat / high-copy (> f_primary) consensus repeat space; if so, add smooth
    // Phred-weighted competing-copy mass via the exact same ALIGNER_EPS_EFF + p_q*(1 - ALIGNER_EPS_EFF) law!
    if (fr > 0 && sc1.n_hyper_repeats > 0 && sc2.n_hyper_repeats > 0 &&
        (sc1.n_unique_seeds == 0 || sc2.n_unique_seeds == 0) &&
        (sc1.n_disjoint_uniq_seeds + sc2.n_disjoint_uniq_seeds == 1)) {
        const bool anc_is_1 = (sc1.n_unique_seeds > 0);
        const MateScratch& sc_a = anc_is_1 ? sc1 : sc2;
        const char* a_seq = anc_is_1 ? r1_seq : r2_seq;
        const int a_len = anc_is_1 ? l1 : l2;
        const char* a_qual = anc_is_1 ? r1_qual : r2_qual;
        const int a_qlen = anc_is_1 ? r1_qlen : r2_qlen;
        const auto& hdr_h = idx.header();
        const int kh = static_cast<int>(hdr_h.k);
        const int sh = static_cast<int>(hdr_h.s);
        const int th = static_cast<int>(hdr_h.t);
        if (a_len >= kh && a_len <= 512 && sc_a.u_lo < sc_a.u_hi) {
            char mut_buf[512];
            std::memcpy(mut_buf, a_seq, static_cast<size_t>(a_len));
            static constexpr char BASES[4] = {'A', 'C', 'G', 'T'};
            double max_hyp_mass = 0.0;
            const int p_lo = std::max(0, sc_a.u_lo);
            const int p_hi = std::min(a_len, sc_a.u_hi);
            for (int pos = p_lo; pos < p_hi; ++pos) {
                const char orig_b = mut_buf[pos];
                for (int bi = 0; bi < 4; ++bi) {
                    if (BASES[bi] == orig_b || BASES[bi] == (orig_b & ~32)) continue;
                    mut_buf[pos] = BASES[bi];
                    int n_tot_s = 0, n_rep_s = 0;
                    uint32_t max_c_occ = hdr_h.f_rescue;
                    extract_open_syncmers_ascii(mut_buf, a_len, kh, sh, th,
                        [&](uint64_t ck, int /*rp*/, uint8_t /*qs*/) {
                            ++n_tot_s;
                            auto hh = idx.lookup(ck);
                            if (hh.is_hyper_repeat) {
                                ++n_rep_s;
                            } else if (hh.count > hdr_h.f_primary) {
                                ++n_rep_s;
                                if (hh.count > max_c_occ) max_c_occ = hh.count;
                            }
                        }
                    );
                    if (n_tot_s > 0 && n_rep_s == n_tot_s) {
                        int ph_p = 40;
                        if (a_qual && pos < a_qlen) {
                            ph_p = static_cast<int>(static_cast<unsigned char>(a_qual[pos])) - 33;
                            if (ph_p < 0) ph_p = 0;
                            if (ph_p > 60) ph_p = 60;
                        }
                        const double p_qp = std::min(0.74, std::pow(10.0, -0.1 * static_cast<double>(ph_p)));
                        const double eps_p = std::min(0.74, ALIGNER_EPS_EFF + p_qp * (1.0 - ALIGNER_EPS_EFF));
                        const double lam_p = std::log(3.0 * (1.0 - eps_p) / eps_p);
                        const double cand_m = static_cast<double>(max_c_occ) * std::exp(-lam_p);
                        if (cand_m > max_hyp_mass) max_hyp_mass = cand_m;
                    }
                }
                mut_buf[pos] = orig_b;
            }
            m_unseen += max_hyp_mass;
        }
    }

    const double sum_alt = sum_seen + m_unseen;
    int mapq = 60;
    if (sum_alt > 0.0) {
        const double p_wrong = sum_alt / (1.0 + sum_alt);
        mapq = static_cast<int>(std::lround(-10.0 * std::log10(std::max(1e-12, p_wrong))));
        if (mapq < 0) mapq = 0;
        if (mapq > 60) mapq = 60;
    }
    if (mapq < min_mapq) return out;

    const auto& ci = idx.contigs()[static_cast<size_t>(pairs[best_idx].contig_id)];
    int64_t rel_s = static_cast<int64_t>(pairs[best_idx].t_start - ci.offset);
    int64_t rel_e = static_cast<int64_t>(pairs[best_idx].t_end - ci.offset);
    if (tn5_shift) {
        rel_s += 4;
        rel_e -= 5;
    }
    if (rel_s < 0) rel_s = 0;
    if (rel_e > static_cast<int64_t>(ci.length)) rel_e = static_cast<int64_t>(ci.length);
    if (rel_e <= rel_s) return out;

    out.mapped = true;
    out.contig_id = pairs[best_idx].contig_id;
    out.frag_start = static_cast<uint64_t>(rel_s);
    out.frag_end = static_cast<uint64_t>(rel_e);
    out.mapq = mapq;
    out.total_ed = best_ed;
    if constexpr (CaptureSidecar) {
        const auto& sp = pairs_sc[static_cast<size_t>(best_idx)];
        out.pre_frag_start = pairs[best_idx].t_start - ci.offset;
        out.pre_frag_end = pairs[best_idx].t_end - ci.offset;
        out.r1_ref_start = sp.r1_start;
        out.r1_ref_end = sp.r1_end;
        out.r2_ref_start = sp.r2_start;
        out.r2_ref_end = sp.r2_end;
        out.l1_used = static_cast<uint16_t>(l1);
        out.l2_used = static_cast<uint16_t>(l2);
        out.r1_strand = sp.r1_strand;
        out.r1_ed = sp.r1_ed;
        out.r2_ed = sp.r2_ed;
    }
    return out;
}

// ============================================================================
// 5. Native Parallel BGZF Block Encoder (RFC-1952 + SAMtools BC subfield)
// ============================================================================
#ifndef INTAGLIO_NO_ZLIB
inline void bgzf_compress_block(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out, int level = 3) {
    // BGZF block max uncompressed size is 65280 bytes
    out.resize(src_len + 128 + 26);
    z_stream zs{};
    if (deflateInit2(&zs, level, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        throw std::runtime_error("zlib deflateInit2 failed");
    }
    zs.next_in = const_cast<Bytef*>(src);
    zs.avail_in = static_cast<uInt>(src_len);
    zs.next_out = out.data() + 18;
    zs.avail_out = static_cast<uInt>(out.size() - 26);
    const int st = deflate(&zs, Z_FINISH);
    const size_t cdata_len = zs.total_out;
    deflateEnd(&zs);
    if (st != Z_STREAM_END) throw std::runtime_error("zlib deflate failed for BGZF block");

    const size_t total_len = 18 + cdata_len + 8;
    const uint16_t bsize = static_cast<uint16_t>(total_len - 1);
    const uint32_t crc = static_cast<uint32_t>(crc32(0L, src, static_cast<uInt>(src_len)));
    const uint32_t isize = static_cast<uint32_t>(src_len);

    // 18-byte BGZF header
    out[0] = 0x1F; out[1] = 0x8B; out[2] = 0x08; out[3] = 0x04;
    out[4] = 0; out[5] = 0; out[6] = 0; out[7] = 0;
    out[8] = 0; out[9] = 0xFF;
    out[10] = 6; out[11] = 0;  // XLEN = 6
    out[12] = 'B'; out[13] = 'C';
    out[14] = 2; out[15] = 0;  // SLEN = 2
    out[16] = static_cast<uint8_t>(bsize & 0xFFU);
    out[17] = static_cast<uint8_t>((bsize >> 8) & 0xFFU);

    // 8-byte CRC32 + ISIZE footer
    uint8_t* ftr = out.data() + 18 + cdata_len;
    std::memcpy(ftr, &crc, 4);
    std::memcpy(ftr + 4, &isize, 4);
    out.resize(total_len);
}

static constexpr uint8_t BGZF_EOF_BLOCK[28] = {
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff,
    0x06, 0x00, 0x42, 0x43, 0x02, 0x00, 0x1b, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};

// Native C++20 SAMtools/htslib-compliant Tabix (.tbi) index builder for BED fragments.tsv.gz
static constexpr uint32_t TBI_PSEUDO_BIN = 37450U;
static constexpr uint64_t TBI_MAX_COORD = 1ULL << 29;  // 512 Mb standard TBI coordinate ceiling

inline uint32_t tbi_reg2bin(uint64_t beg, uint64_t end) {
    if (end > beg) --end;
    if ((beg >> 14) == (end >> 14)) return static_cast<uint32_t>(((1U << 15) - 1U) / 7U + (beg >> 14));
    if ((beg >> 17) == (end >> 17)) return static_cast<uint32_t>(((1U << 12) - 1U) / 7U + (beg >> 17));
    if ((beg >> 20) == (end >> 20)) return static_cast<uint32_t>(((1U << 9) - 1U) / 7U + (beg >> 20));
    if ((beg >> 23) == (end >> 23)) return static_cast<uint32_t>(((1U << 6) - 1U) / 7U + (beg >> 23));
    if ((beg >> 26) == (end >> 26)) return static_cast<uint32_t>(((1U << 3) - 1U) / 7U + (beg >> 26));
    return 0U;
}

struct RelChunk {
    uint32_t beg_blk;
    uint16_t beg_uoff;
    uint32_t end_blk;
    uint16_t end_uoff;
};

struct RelOff {
    uint32_t blk = UINT32_MAX;
    uint16_t uoff = 0;
};

struct BucketRefTbi {
    uint32_t chrom_id = 0;
    uint64_t n_records = 0;
    uint32_t first_blk = 0;
    uint16_t first_uoff = 0;
    uint32_t last_blk = 0;
    uint16_t last_uoff = 0;
    std::map<uint32_t, std::vector<RelChunk>> bins;
    uint32_t intv_base = 0;
    bool has_intv = false;
    std::vector<RelOff> intvs;

    void add_record(uint64_t start, uint64_t end, uint32_t rel_blk, uint16_t uoff_beg, uint16_t uoff_end) {
        if (n_records == 0) {
            first_blk = rel_blk;
            first_uoff = uoff_beg;
        }
        ++n_records;
        last_blk = rel_blk;
        last_uoff = uoff_end;

        const uint32_t b = tbi_reg2bin(start, end);
        auto& cv = bins[b];
        if (!cv.empty() && cv.back().end_blk == rel_blk) {
            cv.back().end_uoff = uoff_end;
        } else {
            cv.push_back({rel_blk, uoff_beg, rel_blk, uoff_end});
        }

        const uint32_t ib = static_cast<uint32_t>(start >> 14);
        const uint32_t ie = static_cast<uint32_t>(((end > start) ? (end - 1ULL) : start) >> 14);
        if (!has_intv) {
            has_intv = true;
            intv_base = ib;
        }
        if (ib < intv_base) {
            // Defensive (buckets are start-sorted, so ib >= intv_base holds)
            const uint32_t shift = intv_base - ib;
            intvs.insert(intvs.begin(), shift, RelOff{});
            intv_base = ib;
        }
        const uint32_t need = (ie - intv_base) + 1U;
        if (intvs.size() < need) intvs.resize(need);
        for (uint32_t k = ib - intv_base; k <= ie - intv_base; ++k) {
            if (intvs[k].blk == UINT32_MAX) {
                intvs[k] = {rel_blk, uoff_beg};
            }
        }
    }
};

struct GlobalRefTbi {
    uint32_t chrom_id = 0;
    uint64_t n_records = 0;
    uint64_t ref_beg = 0;
    uint64_t ref_end = 0;
    std::map<uint32_t, std::vector<std::pair<uint64_t, uint64_t>>> bins;
    std::vector<uint64_t> ioff;
};

struct TabixBuilder {
    bool overflow = false;
    std::vector<GlobalRefTbi> refs;
    std::unordered_map<uint32_t, size_t> chrom_to_ref;

    void merge_bucket_ref(
        const BucketRefTbi& br,
        const std::vector<uint64_t>& blk_coffs,
        const std::vector<uint16_t>& blk_ulens
    ) {
        if (overflow || br.n_records == 0) return;
        auto to_beg = [&](uint32_t b, uint16_t u) -> uint64_t {
            return (blk_coffs[b] << 16) | static_cast<uint64_t>(u);
        };
        auto to_end = [&](uint32_t b, uint16_t u) -> uint64_t {
            if (u == blk_ulens[b]) return blk_coffs[b + 1] << 16;
            return (blk_coffs[b] << 16) | static_cast<uint64_t>(u);
        };

        size_t ridx = 0;
        auto it = chrom_to_ref.find(br.chrom_id);
        if (it == chrom_to_ref.end()) {
            ridx = refs.size();
            chrom_to_ref.emplace(br.chrom_id, ridx);
            GlobalRefTbi gr;
            gr.chrom_id = br.chrom_id;
            gr.ref_beg = to_beg(br.first_blk, br.first_uoff);
            refs.push_back(std::move(gr));
        } else {
            ridx = it->second;
        }
        GlobalRefTbi& gr = refs[ridx];
        gr.n_records += br.n_records;
        gr.ref_end = to_end(br.last_blk, br.last_uoff);

        for (const auto& kv : br.bins) {
            auto& dst = gr.bins[kv.first];
            for (const auto& rc : kv.second) {
                const uint64_t cb = to_beg(rc.beg_blk, rc.beg_uoff);
                const uint64_t ce = to_end(rc.end_blk, rc.end_uoff);
                if (!dst.empty() && ((dst.back().second >> 16) == (cb >> 16) || dst.back().second == cb)) {
                    if (ce > dst.back().second) dst.back().second = ce;
                } else {
                    dst.emplace_back(cb, ce);
                }
            }
        }
        if (br.has_intv && !br.intvs.empty()) {
            const size_t need = static_cast<size_t>(br.intv_base) + br.intvs.size();
            if (gr.ioff.size() < need) gr.ioff.resize(need, UINT64_MAX);
            for (size_t k = 0; k < br.intvs.size(); ++k) {
                if (br.intvs[k].blk == UINT32_MAX) continue;
                const uint64_t v = to_beg(br.intvs[k].blk, br.intvs[k].uoff);
                const size_t gidx = static_cast<size_t>(br.intv_base) + k;
                if (v < gr.ioff[gidx]) gr.ioff[gidx] = v;
            }
        }
    }

    template <typename ContigVec>
    void write_tbi(const std::string& path, const ContigVec& contigs) {
        std::vector<uint8_t> raw;
        raw.reserve(4096);
        auto put_i32 = [&](int32_t v) {
            const size_t p = raw.size();
            raw.resize(p + 4);
            std::memcpy(raw.data() + p, &v, 4);
        };
        auto put_u32 = [&](uint32_t v) {
            const size_t p = raw.size();
            raw.resize(p + 4);
            std::memcpy(raw.data() + p, &v, 4);
        };
        auto put_u64 = [&](uint64_t v) {
            const size_t p = raw.size();
            raw.resize(p + 8);
            std::memcpy(raw.data() + p, &v, 8);
        };

        // Header: "TBI", n_ref, format=0x10000 (TBX_GENERIC | TBX_UCSC BED 0-based half-open),
        // col_seq=1, col_beg=2, col_end=3, meta='#', skip=0, l_nm, names
        raw.insert(raw.end(), {'T', 'B', 'I', 1});
        put_i32(static_cast<int32_t>(refs.size()));
        put_i32(0x10000);  // BED 0-based half-open
        put_i32(1);        // col_seq
        put_i32(2);        // col_beg
        put_i32(3);        // col_end
        put_i32(static_cast<int32_t>('#'));
        put_i32(0);        // skip

        std::string names;
        for (const auto& r : refs) {
            names.append(contigs[r.chrom_id].name);
            names.push_back('\0');
        }
        put_i32(static_cast<int32_t>(names.size()));
        raw.insert(raw.end(), names.begin(), names.end());

        for (auto& r : refs) {
            // Add htslib pseudo-bin 37450 with [(ref_beg, ref_end), (n_records, 0)]
            const int32_t n_bin = static_cast<int32_t>(r.bins.size()) + 1;
            put_i32(n_bin);
            for (const auto& kv : r.bins) {
                put_u32(kv.first);
                put_i32(static_cast<int32_t>(kv.second.size()));
                for (const auto& ch : kv.second) {
                    put_u64(ch.first);
                    put_u64(ch.second);
                }
            }
            put_u32(TBI_PSEUDO_BIN);
            put_i32(2);
            put_u64(r.ref_beg);
            put_u64(r.ref_end);
            put_u64(r.n_records);
            put_u64(0ULL);

            // Forward-fill empty 16 kb linear index slots (matching htslib hts_idx_finish)
            uint64_t last_off = 0ULL;
            for (size_t k = 0; k < r.ioff.size(); ++k) {
                if (r.ioff[k] == UINT64_MAX) r.ioff[k] = last_off;
                else last_off = r.ioff[k];
            }
            put_i32(static_cast<int32_t>(r.ioff.size()));
            for (uint64_t v : r.ioff) put_u64(v);
        }
        put_u64(0ULL);  // n_no_coor

        FILE* ft = std::fopen(path.c_str(), "wb");
        if (!ft) throw std::runtime_error("Cannot open output Tabix index: " + path);
        struct TGuard { FILE* f; ~TGuard() { if (f) std::fclose(f); } } tg{ft};
        static constexpr size_t TBI_BLK = 65280;
        size_t off = 0;
        std::vector<uint8_t> cblk;
        while (off < raw.size()) {
            const size_t take = std::min(TBI_BLK, raw.size() - off);
            bgzf_compress_block(raw.data() + off, take, cblk, 6);
            if (std::fwrite(cblk.data(), 1, cblk.size(), ft) != cblk.size()) {
                throw std::runtime_error("Failed writing Tabix index block");
            }
            off += take;
        }
        if (std::fwrite(BGZF_EOF_BLOCK, 1, sizeof(BGZF_EOF_BLOCK), ft) != sizeof(BGZF_EOF_BLOCK)) {
            throw std::runtime_error("Failed writing Tabix index EOF");
        }
    }
};
#endif

// ============================================================================
// 6. Full End-to-End Streaming Align + Dedup + Native BGZF + Direct Shard Pipeline
// ============================================================================
struct AlignConfig {
    std::vector<std::string> r1_paths;
    std::vector<std::string> r2_paths;
    std::vector<std::string> cb_paths;       // empty for bulk ATAC
    std::string index_path;
    std::string out_fragments_path;          // optional (.tsv.gz BGZF or plain .tsv)
    std::string direct_shard_dir;            // optional: write per-chrom INTAGLIO binary shards directly!
    std::vector<std::string> whitelist_paths;
    std::vector<std::string> whitelist_names;
    int min_mapq = 30;
    int max_insert = 2000;
    bool tn5_shift = true;
    bool exclude_organelle = false;
    bool strict_barcode_qc = false;
    int threads = 0;
    std::string barcode_suffix = "auto";  // "auto" -> "-1" on bundled 10x whitelists, "" otherwise
    std::string chrm_pileup_raw_path;
    std::string snp_bed_path;
    std::string snp_pileup_raw_path;
    int sidecar_min_mapq = 20;
    int sidecar_min_baseq = 20;
};

struct AlignSummary {
    uint64_t total_pairs = 0;
    uint64_t mapped_pairs = 0;
    uint64_t unique_fragments = 0;
    uint64_t pcr_duplicates = 0;
    uint64_t bc_exact_pairs = 0;
    uint64_t bc_corrected_pairs = 0;
    uint64_t bc_rejected_pairs = 0;
    uint64_t organelle_fragments = 0;
    uint64_t n_unique_barcodes = 0;
    bool tbi_written = false;
    std::string out_fragments_tbi;
    std::string effective_barcode_suffix;
    std::string fastq_reader_mode = "gzip_prefetch";
    uint32_t phase_c_wave_buckets = 1;
    BarcodeChemistry chemistry;
    std::vector<std::string> organelle_contigs;
    std::array<uint64_t, 1024> len_hist{};
    // Direct dataset outputs (populated when direct_shard_dir is non-empty)
    std::vector<std::string> direct_barcodes;
    std::vector<uint64_t> direct_cell_nfrag;
    std::vector<uint64_t> direct_cell_collisions;
    std::vector<double> direct_cell_gc_moments;  // n_cells * 4
    std::vector<uint64_t> direct_cell_mito_nfrag;
    std::vector<uint64_t> direct_cell_nfr_nfrag;
    std::vector<uint64_t> direct_cell_mono_nfrag;
    ChrMPileupStats chrm_stats;
    SnpPileupStats snp_stats;
};

// Blind stream-role identification when caller provides 2 (bulk), 3 (scATAC), or 4 (SRA I1+R1+CB+R2) unordered FASTQ paths
struct StreamRoles {
    int r1_idx = 0;
    int r2_idx = 1;
    int cb_idx = -1;
    int sample_idx = -1;
    std::string reason;
};

inline StreamRoles detect_stream_roles(
    const MappedIndex& idx,
    const std::vector<std::string>& fastq_paths,
    const std::vector<WhitelistTable>& whitelists
) {
    const int n = static_cast<int>(fastq_paths.size());
    if (n < 2 || n > 4) throw std::runtime_error("detect_stream_roles expects 2, 3, or 4 FASTQ files");

    // Sample first 2000 reads from each stream
    std::vector<std::vector<std::string>> samples(static_cast<size_t>(n));
    std::vector<double> mean_len(static_cast<size_t>(n), 0.0);
    std::vector<double> wl_score(static_cast<size_t>(n), 0.0);
    std::vector<double> map_score(static_cast<size_t>(n), 0.0);

    const auto& hdr = idx.header();
    for (int s = 0; s < n; ++s) {
        FastqReader rdr({fastq_paths[static_cast<size_t>(s)]});
        std::vector<FastqRecord> batch;
        rdr.read_batch(batch, 2000);
        samples[static_cast<size_t>(s)].reserve(batch.size());
        double lsum = 0.0;
        int seed_hits = 0;
        for (const auto& rec : batch) {
            lsum += static_cast<double>(rec.seq.size());
            samples[static_cast<size_t>(s)].push_back(rec.seq);
            bool hit = false;
            extract_open_syncmers_ascii(rec.seq.data(), static_cast<int>(rec.seq.size()),
                static_cast<int>(hdr.k), static_cast<int>(hdr.s), static_cast<int>(hdr.t),
                [&](uint64_t ck, int, uint8_t) {
                    if (!hit && idx.lookup(ck).count > 0) hit = true;
                });
            if (hit) ++seed_hits;
        }
        if (!batch.empty()) {
            mean_len[static_cast<size_t>(s)] = lsum / static_cast<double>(batch.size());
            map_score[static_cast<size_t>(s)] = static_cast<double>(seed_hits) / static_cast<double>(batch.size());
        }
        auto chem = detect_barcode_chemistry(samples[static_cast<size_t>(s)], whitelists);
        wl_score[static_cast<size_t>(s)] = chem.on_wl_1bp_frac;
    }

    if (n == 2) {
        return {0, 1, -1, -1, "2-stream bulk paired-end ATAC"};
    }

    int sample_idx = -1;
    if (n == 4) {
        // 4-stream SRA dump (I1 + R1 + CB + R2): identify the unique short (<12 bp) sample-index stream
        std::vector<int> short_idxs;
        for (int s = 0; s < 4; ++s) {
            if (mean_len[static_cast<size_t>(s)] > 0.0 && mean_len[static_cast<size_t>(s)] < 12.0 &&
                wl_score[static_cast<size_t>(s)] < 0.05 && map_score[static_cast<size_t>(s)] < 0.05) {
                short_idxs.push_back(s);
            }
        }
        if (short_idxs.size() != 1) {
            throw std::runtime_error(
                "Ambiguous 4-stream FASTQ input: expected exactly one short (<12 bp) sample-index stream alongside (R1, R2, CB)"
            );
        }
        sample_idx = short_idxs[0];
    }

    // 3 active streams (scATAC): pick CB as the stream with highest (wl_score - map_score), breaking ties by shorter length
    int cb_idx = -1;
    double best_cb_score = -1e9;
    for (int s = 0; s < n; ++s) {
        if (s == sample_idx) continue;
        // Biological R1/R2 have high genomic syncmer hit rate (~0.5-1.0); CB has either high wl_score or low map_score & short length
        const double sc = 3.0 * wl_score[static_cast<size_t>(s)] - 2.0 * map_score[static_cast<size_t>(s)]
            - 0.005 * mean_len[static_cast<size_t>(s)];
        if (sc > best_cb_score) {
            best_cb_score = sc;
            cb_idx = s;
        }
    }
    int r1_idx = -1, r2_idx = -1;
    for (int s = 0; s < n; ++s) {
        if (s == sample_idx || s == cb_idx) continue;
        if (r1_idx < 0) r1_idx = s;
        else r2_idx = s;
    }
    return {
        r1_idx, r2_idx, cb_idx, sample_idx,
        (n == 4)
            ? "4-stream SRA scATAC blind role detection (skipped <12 bp sample-index stream)"
            : "3-stream scATAC blind role detection (whitelist + genomic syncmer concordance)"
    };
}

// Helper: fast unsigned integer formatting to char buffer
inline char* append_u64(char* p, uint64_t v) {
    char tmp[24];
    int n = 0;
    do {
        tmp[n++] = static_cast<char>('0' + (v % 10ULL));
        v /= 10ULL;
    } while (v > 0ULL);
    while (n > 0) *p++ = tmp[--n];
    return p;
}

inline AlignSummary run_atac_alignment(const AlignConfig& cfg) {
#ifdef _OPENMP
    int n_threads = (cfg.threads > 0) ? cfg.threads : omp_get_max_threads();
    if (n_threads < 1) n_threads = 1;
#else
    int n_threads = 1;
#endif
    if (cfg.r1_paths.empty() || cfg.r1_paths.size() != cfg.r2_paths.size()) {
        throw std::runtime_error("r1_paths and r2_paths must be non-empty and equal length");
    }
    const bool has_cb = !cfg.cb_paths.empty();
    if (has_cb && cfg.cb_paths.size() != cfg.r1_paths.size()) {
        throw std::runtime_error("cb_paths length must match r1_paths length");
    }
    if (cfg.max_insert <= 0) {
        throw std::runtime_error("max_insert must be positive");
    }
    if (cfg.min_mapq < 0) {
        throw std::runtime_error("min_mapq must be non-negative");
    }

    MappedIndex idx;
    idx.open(cfg.index_path.c_str(), /*preload_sequential=*/true);
    const auto& contigs = idx.contigs();
    const uint32_t n_contigs = static_cast<uint32_t>(contigs.size());

    // Load candidate whitelists (if scATAC)
    std::vector<WhitelistTable> whitelists;
    if (has_cb) {
        whitelists.resize(cfg.whitelist_paths.size());
        for (size_t i = 0; i < cfg.whitelist_paths.size(); ++i) {
            const std::string wname = (i < cfg.whitelist_names.size()) ? cfg.whitelist_names[i] : cfg.whitelist_paths[i];
            whitelists[i].load_file(cfg.whitelist_paths[i].c_str(), wname);
        }
    }

    AlignSummary summary;
    summary.len_hist.fill(0);

    // Phase A: Probe first 50,000 CB reads for blind chemistry & multi-layout detection (ZERO FASTQ rewrite!)
    if (has_cb) {
        FastqReader cb_probe(cfg.cb_paths);
        std::vector<FastqRecord> probe_recs;
        cb_probe.read_batch(probe_recs, 50000);
        std::vector<std::string> probe_seqs;
        probe_seqs.reserve(probe_recs.size());
        for (const auto& r : probe_recs) probe_seqs.push_back(r.seq);
        summary.chemistry = detect_barcode_chemistry(probe_seqs, whitelists);
        if (cfg.strict_barcode_qc && summary.chemistry.is_truncated) {
            throw std::runtime_error(
                "Truncated ATAC barcode length (" + std::to_string(summary.chemistry.effective_bc_len) +
                " bp < 12 bp); pools ~10+ nuclei per barcode"
            );
        }
    } else {
        summary.chemistry.kind = ChemistryKind::BULK;
        summary.chemistry.mode_name = "bulk";
        summary.chemistry.whitelist_name = "none";
    }

    const bool use_wl = (summary.chemistry.kind == ChemistryKind::WHITELIST_SINGLE ||
                         summary.chemistry.kind == ChemistryKind::WHITELIST_MULTI);
    const WhitelistTable* active_wl = use_wl ? &whitelists[static_cast<size_t>(summary.chemistry.wl_index)] : nullptr;

    // Global exact-match whitelist counts for deferred Bayesian 1-bp MAP resolution
    std::vector<uint64_t> global_wl_counts(active_wl ? active_wl->size() : 0ULL, 0ULL);

    // Dynamic barcode string interning table for non-whitelist (combinatorial / passthrough / bulk) modes
    std::vector<std::string> nonwl_bcs;
    std::unordered_map<std::string, uint32_t> nonwl_map;
    if (!use_wl && !has_cb) {
        nonwl_bcs.push_back("BULK");
        nonwl_map["BULK"] = 0U;
    }

    // Deferred ambiguous 1-bp barcode candidates (< 0.5% of reads!)
    struct AmbigCand {
        uint8_t n_cands;
        int32_t ids[4];
        uint8_t quals[4];
    };
    std::vector<AmbigCand> ambig_table;

    // Coordinate-ordered 256 buckets across the genome (keeps peak RAM bounded AND sorts in parallel!)
    static constexpr uint32_t N_BUCKETS = 512U;
    const uint64_t total_span = std::max<uint64_t>(1ULL, idx.header().padded_bp);
    auto frag_bucket = [&](uint32_t cid, uint64_t rel_start) -> uint32_t {
        const uint64_t lin = contigs[static_cast<size_t>(cid)].offset + rel_start;
        uint64_t b = (lin * static_cast<uint64_t>(N_BUCKETS)) / total_span;
        if (b >= N_BUCKETS) b = N_BUCKETS - 1U;
        return static_cast<uint32_t>(b);
    };

    struct MappedFrag {
        uint64_t start;
        uint64_t end;
        uint32_t chrom_id;
        uint32_t bc_id;  // bit 31 = 1 -> deferred ambig_idx = bc_id & 0x7FFFFFFFU
    };

    // Spill-to-disk guard for massive >32M-fragment libraries (~768 MB in-memory buffer)
    static constexpr size_t MAX_INMEM_FRAGS = 32ULL << 20;
    std::vector<std::vector<MappedFrag>> buckets(N_BUCKETS);
    std::vector<FILE*> spill_fps(N_BUCKETS, nullptr);
    std::vector<std::string> spill_paths(N_BUCKETS);
    bool spilled = false;
    size_t inmem_frags = 0;

    static std::atomic<uint64_t> spill_nonce{0ULL};
    const uint64_t s_nonce = spill_nonce.fetch_add(1ULL, std::memory_order_relaxed);
    std::string spill_dir_prefix;
    if (!cfg.direct_shard_dir.empty()) {
        spill_dir_prefix = cfg.direct_shard_dir + "/.intaglio_spill";
    } else if (!cfg.out_fragments_path.empty()) {
        spill_dir_prefix = cfg.out_fragments_path + ".intaglio_spill";
    } else {
        const char* env_tmp = std::getenv("TMPDIR");
        std::string tdir = (env_tmp && *env_tmp) ? std::string(env_tmp) : std::string("/tmp");
        spill_dir_prefix = tdir + "/intaglio_spill";
    }
#if !defined(_WIN32)
    const unsigned long s_pid = static_cast<unsigned long>(::getpid());
#else
    const unsigned long s_pid = 0UL;
#endif
    auto spill_base = spill_dir_prefix + "_" + std::to_string(s_pid) + "_" + std::to_string(s_nonce);

    auto flush_all_to_spill = [&]() {
        if (!spilled) {
            spilled = true;
            for (uint32_t b = 0; b < N_BUCKETS; ++b) {
                spill_paths[b] = spill_base + "_" + std::to_string(b) + ".bin";
                spill_fps[b] = std::fopen(spill_paths[b].c_str(), "wb");
                if (!spill_fps[b]) throw std::runtime_error("Cannot open spill bucket file");
            }
        }
        for (uint32_t b = 0; b < N_BUCKETS; ++b) {
            if (!buckets[b].empty()) {
                if (std::fwrite(buckets[b].data(), sizeof(MappedFrag), buckets[b].size(), spill_fps[b]) != buckets[b].size()) {
                    throw std::runtime_error("Failed writing spill bucket");
                }
                buckets[b].clear();
            }
        }
        inmem_frags = 0;
    };

    auto cleanup_spills = [&]() {
        for (uint32_t b = 0; b < N_BUCKETS; ++b) {
            if (spill_fps[b]) { std::fclose(spill_fps[b]); spill_fps[b] = nullptr; }
            if (!spill_paths[b].empty()) std::remove(spill_paths[b].c_str());
        }
    };

    // Resolve effective 10x / custom barcode suffix (never applied to BULK)
    std::string effective_suffix;
    if (has_cb) {
        if (cfg.barcode_suffix == "auto") {
            if (use_wl && active_wl) {
                if (active_wl->had_gem_suffix) effective_suffix = active_wl->detected_suffix;
                else if (active_wl->name == "atac_737K-arc-v1" || active_wl->name == "737K-cratac-v1") {
                    effective_suffix = "-1";
                }
            }
        } else {
            effective_suffix = cfg.barcode_suffix;
        }
    }
    summary.effective_barcode_suffix = effective_suffix;

    const bool write_direct = !cfg.direct_shard_dir.empty();
    static constexpr uint32_t ORG_EXCL_BIT = 0x80000000U;

    const bool want_chrm_sc = !cfg.chrm_pileup_raw_path.empty();
    const bool want_snp_sc = (!cfg.snp_bed_path.empty() && !cfg.snp_pileup_raw_path.empty());
    const bool sidecar_on = (want_chrm_sc || want_snp_sc);
    const int sc_min_mapq = std::max(0, cfg.sidecar_min_mapq);
    const int sc_min_baseq = std::max(0, cfg.sidecar_min_baseq);
    ChrMPileupCollector chrm_col;
    SnpBedIndex snp_idx;
    SnpPileupCollector snp_col;
    std::vector<uint8_t> is_org_pileup(n_contigs, 0U);
    if (want_chrm_sc) {
        for (uint32_t c = 0; c < n_contigs; ++c) {
            if (is_organelle_contig_for_pileup(contigs[c])) is_org_pileup[c] = 1U;
        }
        chrm_col.init(cfg.chrm_pileup_raw_path, sc_min_mapq, sc_min_baseq, spill_base);
    }
    if (want_snp_sc) {
        snp_idx.load(cfg.snp_bed_path, idx);
        snp_col.init(cfg.snp_pileup_raw_path, sc_min_mapq, sc_min_baseq);
    }
    struct SidecarThreadBuf {
        std::vector<OrgPairRecord> chrm_recs;
        std::vector<SnpObs> snp_obs;
        std::vector<std::string> chrm_nonwl;
        std::vector<std::string> snp_nonwl;
        std::vector<std::pair<uint32_t, AmbigCand>> chrm_ambigs;
        std::vector<std::pair<uint32_t, AmbigCand>> snp_ambigs;
        void clear() {
            chrm_recs.clear(); snp_obs.clear();
            chrm_nonwl.clear(); snp_nonwl.clear();
            chrm_ambigs.clear(); snp_ambigs.clear();
        }
    };
    std::vector<SidecarThreadBuf> tl_sc(sidecar_on ? static_cast<size_t>(n_threads) : 0U);
    std::vector<AmbigCand> sc_ambig_table;
    std::vector<std::string> sc_nonwl_bcs;
    std::unordered_map<std::string, uint32_t> sc_nonwl_map;
    auto record_sidecar_hit = [&](
        SidecarThreadBuf& scb,
        const PairAlignResult& aln,
        uint32_t raw_cid,
        const char* r1s, const char* r1q, int r1ql,
        const char* r2s, const char* r2q, int r2ql,
        const BcExtractResult* bc_wl_ptr,
        const std::string* nonwl_bc_ptr
    ) __attribute__((noinline)) {
        if (want_chrm_sc && is_org_pileup[raw_cid] != 0U) {
            OrgPairRecord rec{};
            rec.contig_id = raw_cid;
            rec.frag_start = static_cast<uint32_t>(aln.pre_frag_start);
            rec.frag_end = static_cast<uint32_t>(aln.pre_frag_end);
            rec.r1_ref_start = aln.r1_ref_start;
            rec.r1_ref_end = aln.r1_ref_end;
            rec.r2_ref_start = aln.r2_ref_start;
            rec.r2_ref_end = aln.r2_ref_end;
            rec.l1 = aln.l1_used;
            rec.l2 = aln.l2_used;
            rec.r1_strand = aln.r1_strand;
            rec.r1_ed = aln.r1_ed;
            rec.r2_ed = aln.r2_ed;
            rec.mapq = static_cast<uint8_t>(std::clamp(aln.mapq, 0, 255));
            uint32_t q1 = 0, q2 = 0;
            uint64_t h1 = 0, h2 = 0;
            pack_mate_fwd_nibbles(r1s, static_cast<int>(aln.l1_used), r1q, r1ql, aln.r1_strand, sc_min_baseq, rec.r1_nibs, q1, h1);
            pack_mate_fwd_nibbles(r2s, static_cast<int>(aln.l2_used), r2q, r2ql, static_cast<uint8_t>(aln.r1_strand ^ 1U), sc_min_baseq, rec.r2_nibs, q2, h2);
            rec.qsum = q1 + q2;
            rec.seq_hash = h1 ^ (h2 * 0x9e3779b97f4a7c15ULL);
            if (nonwl_bc_ptr != nullptr) {
                scb.chrm_nonwl.push_back(*nonwl_bc_ptr);
            } else if (bc_wl_ptr != nullptr) {
                if (bc_wl_ptr->wl_id >= 0) {
                    rec.bc_id = static_cast<uint32_t>(bc_wl_ptr->wl_id);
                } else {
                    AmbigCand ac{};
                    ac.n_cands = bc_wl_ptr->n_cands;
                    for (int j = 0; j < 4; ++j) { ac.ids[j] = bc_wl_ptr->cand_ids[j]; ac.quals[j] = bc_wl_ptr->cand_quals[j]; }
                    scb.chrm_ambigs.emplace_back(static_cast<uint32_t>(scb.chrm_recs.size()), ac);
                    rec.bc_id = 0x80000000U;
                }
            }
            scb.chrm_recs.push_back(std::move(rec));
        }
        if (want_snp_sc && snp_idx.loaded()) {
            const uint64_t coff = contigs[raw_cid].offset;
            const size_t obs_before = scb.snp_obs.size();
            const uint32_t s_bc = (bc_wl_ptr && bc_wl_ptr->wl_id >= 0) ? static_cast<uint32_t>(bc_wl_ptr->wl_id) : (bc_wl_ptr ? 0x80000000U : 0U);
            const uint8_t mq_u8 = static_cast<uint8_t>(std::clamp(aln.mapq, 0, 255));
            snp_idx.collect_mate_snps(idx, raw_cid, coff, aln.r1_ref_start, aln.r1_ref_end, aln.r1_strand, aln.r1_ed, r1s, static_cast<int>(aln.l1_used), r1q, r1ql, sc_min_baseq, s_bc, static_cast<uint32_t>(aln.pre_frag_start), static_cast<uint32_t>(aln.pre_frag_end), mq_u8, scb.snp_obs);
            snp_idx.collect_mate_snps(idx, raw_cid, coff, aln.r2_ref_start, aln.r2_ref_end, static_cast<uint8_t>(aln.r1_strand ^ 1U), aln.r2_ed, r2s, static_cast<int>(aln.l2_used), r2q, r2ql, sc_min_baseq, s_bc, static_cast<uint32_t>(aln.pre_frag_start), static_cast<uint32_t>(aln.pre_frag_end), mq_u8, scb.snp_obs);
            if (nonwl_bc_ptr != nullptr) {
                for (size_t oi = obs_before; oi < scb.snp_obs.size(); ++oi) scb.snp_nonwl.push_back(*nonwl_bc_ptr);
            } else if (bc_wl_ptr && bc_wl_ptr->wl_id < 0 && scb.snp_obs.size() > obs_before) {
                AmbigCand ac{};
                ac.n_cands = bc_wl_ptr->n_cands;
                for (int j = 0; j < 4; ++j) { ac.ids[j] = bc_wl_ptr->cand_ids[j]; ac.quals[j] = bc_wl_ptr->cand_quals[j]; }
                for (size_t oi = obs_before; oi < scb.snp_obs.size(); ++oi) {
                    scb.snp_ambigs.emplace_back(static_cast<uint32_t>(oi), ac);
                }
            }
        }
    };

    // Phase B: Stream FASTQ batches (parallel BGZF inflate OR async double-buffered prefetch)
    //          + align & scatter in parallel across all OpenMP threads
    FastqReader r1_reader(cfg.r1_paths);
    FastqReader r2_reader(cfg.r2_paths);
    std::unique_ptr<FastqReader> cb_reader = has_cb ? std::make_unique<FastqReader>(cfg.cb_paths) : nullptr;

    const auto mode_r1 = r1_reader.peek_mode();
    const auto mode_r2 = r2_reader.peek_mode();
    const auto mode_cb = has_cb ? cb_reader->peek_mode() : FastqReader::StreamMode::PLAIN;
    const bool any_bgzf = (mode_r1 == FastqReader::StreamMode::BGZF ||
                           mode_r2 == FastqReader::StreamMode::BGZF ||
                           mode_cb == FastqReader::StreamMode::BGZF);
    const bool any_gz = (mode_r1 == FastqReader::StreamMode::GZIP ||
                         mode_r2 == FastqReader::StreamMode::GZIP ||
                         mode_cb == FastqReader::StreamMode::GZIP);
    summary.fastq_reader_mode = any_bgzf ? "bgzf_parallel" : (any_gz ? "gzip_prefetch" : "plain_prefetch");

    // Thread-scaled batch size keeps 64-128 core OpenMP barriers amortized while bounding slab RAM
    const size_t BATCH_SIZE = std::clamp<size_t>(
        static_cast<size_t>(n_threads) * 2048ULL, 65536ULL, 262144ULL
    );

    FastqSlab cur_r1, cur_r2, cur_cb;
    FastqSlab nxt_r1, nxt_r2, nxt_cb;

    struct NonWlResult {
        bool valid = false;
        uint32_t chrom_id = 0;
        uint64_t start = 0;
        uint64_t end = 0;
        std::string bc_str;
    };
    std::vector<NonWlResult> nonwl_out;

    // Per-thread flat alignment output for lock-free parallel scatter on whitelist/bulk paths
    struct ThreadOut {
        std::vector<MappedFrag> frags;
        std::vector<uint16_t> bkts;
        std::vector<uint32_t> exact_wl_ids;
        std::vector<std::pair<uint32_t, AmbigCand>> ambigs;  // (index into frags, AmbigCand)
        std::array<uint32_t, N_BUCKETS> bkt_cnt{};
        std::array<uint32_t, N_BUCKETS> bkt_off{};
        std::vector<MappedFrag> sorted_frags;
        void clear() {
            frags.clear();
            bkts.clear();
            exact_wl_ids.clear();
            ambigs.clear();
            bkt_cnt.fill(0);
        }
    };
    std::vector<ThreadOut> tl_out(static_cast<size_t>(n_threads));

    std::vector<MateScratch> thread_sc1(static_cast<size_t>(n_threads));
    std::vector<MateScratch> thread_sc2(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        thread_sc1[static_cast<size_t>(t)].hits.reserve(4096);
        thread_sc1[static_cast<size_t>(t)].clusters_fwd.reserve(256);
        thread_sc1[static_cast<size_t>(t)].clusters_rc.reserve(256);
        thread_sc1[static_cast<size_t>(t)].top_clusters.reserve(64);
        thread_sc2[static_cast<size_t>(t)].hits.reserve(4096);
        thread_sc2[static_cast<size_t>(t)].clusters_fwd.reserve(256);
        thread_sc2[static_cast<size_t>(t)].clusters_rc.reserve(256);
        thread_sc2[static_cast<size_t>(t)].top_clusters.reserve(64);
    }

    static constexpr size_t MAX_SLAB_BYTES = 512ULL << 20;  // bound batch RAM on ultra-long reads without desyncing R1/R2/CB
    auto read_one_batch_bgzf = [&](FastqSlab& sr1, FastqSlab& sr2, FastqSlab& scb,
                                   size_t& n1, size_t& n2, size_t& nc) {
        n1 = r1_reader.read_batch_slab(sr1, BATCH_SIZE, n_threads, MAX_SLAB_BYTES);
        const size_t want_mate = (n1 > 0) ? n1 : 1ULL;
        n2 = r2_reader.read_batch_slab(sr2, want_mate, n_threads, SIZE_MAX);
        nc = has_cb ? cb_reader->read_batch_slab(scb, want_mate, n_threads, SIZE_MAX) : n1;
    };

    auto read_one_batch_threads = [&](FastqSlab& sr1, FastqSlab& sr2, FastqSlab& scb,
                                      size_t& n1, size_t& n2, size_t& nc) {
        n1 = r1_reader.read_batch_slab(sr1, BATCH_SIZE, 1, MAX_SLAB_BYTES);
        const size_t want_mate = (n1 > 0) ? n1 : 1ULL;
        std::exception_ptr e2 = nullptr, ec = nullptr;
        std::thread t2([&]() {
            try { n2 = r2_reader.read_batch_slab(sr2, want_mate, 1, SIZE_MAX); } catch (...) { e2 = std::current_exception(); }
        });
        std::thread tc;
        if (has_cb) {
            tc = std::thread([&]() {
                try { nc = cb_reader->read_batch_slab(scb, want_mate, 1, SIZE_MAX); } catch (...) { ec = std::current_exception(); }
            });
        }
        t2.join();
        if (tc.joinable()) tc.join();
        if (e2) std::rethrow_exception(e2);
        if (ec) std::rethrow_exception(ec);
        if (!has_cb) nc = n1;
    };

    try {
        size_t n1 = 0, n2 = 0, nc = 0;
        if (!any_bgzf) {
            read_one_batch_threads(cur_r1, cur_r2, cur_cb, n1, n2, nc);
        }

        while (true) {
            if (any_bgzf) {
                read_one_batch_bgzf(cur_r1, cur_r2, cur_cb, n1, n2, nc);
            }
            if (!has_cb) nc = n1;
            if (n1 == 0 && n2 == 0 && (!has_cb || nc == 0)) break;
            if (n1 != n2 || (has_cb && nc != n1)) {
                throw std::runtime_error("Mismatched read counts across R1, R2, and CB FASTQ files");
            }

            // Launch asynchronous background prefetch for batch k+1 while aligning & scattering batch k
            size_t nxt_n1 = 0, nxt_n2 = 0, nxt_nc = 0;
            std::exception_ptr pf_e1 = nullptr, pf_e2 = nullptr, pf_ec = nullptr;
            std::vector<std::thread> pf_threads;
            struct ThreadJoinGuard {
                std::vector<std::thread>& ts;
                ~ThreadJoinGuard() { for (auto& t : ts) if (t.joinable()) t.join(); }
            } join_guard{pf_threads};

            if (!any_bgzf) {
                pf_threads.reserve(1);
                pf_threads.emplace_back([&]() {
                    try { read_one_batch_threads(nxt_r1, nxt_r2, nxt_cb, nxt_n1, nxt_n2, nxt_nc); }
                    catch (...) { pf_e1 = std::current_exception(); }
                });
            }

            summary.total_pairs += n1;
            const bool fast_scatter = (use_wl || !has_cb);
            if (!fast_scatter) nonwl_out.resize(n1);

            bool tried_midstream_redetect = false;
        retry_batch_after_layout_add:
            uint64_t batch_bc_exact = 0;
            uint64_t batch_bc_corr = 0;
            uint64_t batch_bc_rej = 0;
            uint64_t batch_mapped = 0;

            if (fast_scatter) {
                for (int t = 0; t < n_threads; ++t) tl_out[static_cast<size_t>(t)].clear();
            }
            if (sidecar_on) {
                for (int t = 0; t < n_threads; ++t) tl_sc[static_cast<size_t>(t)].clear();
            }

            std::exception_ptr align_err = nullptr;
            std::atomic<bool> has_align_err{false};
            const int eff_sc_min_mapq = std::min(cfg.min_mapq, sc_min_mapq);
#ifdef _OPENMP
            #pragma omp parallel num_threads(n_threads) reduction(+:batch_bc_exact,batch_bc_corr,batch_bc_rej,batch_mapped)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                MateScratch& sc1 = thread_sc1[static_cast<size_t>(tid)];
                MateScratch& sc2 = thread_sc2[static_cast<size_t>(tid)];
                ThreadOut& tout = tl_out[static_cast<size_t>(tid)];

#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 256)
#endif
                for (size_t i = 0; i < n1; ++i) {
                    if (has_align_err.load(std::memory_order_relaxed)) continue;
                    try {
                        if (fast_scatter) {
                            BcExtractResult bc_wl{};
                            if (use_wl) {
                                bc_wl = extract_whitelist_barcode(
                                    cur_cb.seq_data(i), cur_cb.qual_data(i),
                                    cur_cb.seq_size(i), cur_cb.qual_size(i),
                                    summary.chemistry, *active_wl
                                );
                                if (bc_wl.wl_id == -1) {
                                    ++batch_bc_rej;
                                    continue;
                                }
                                if (bc_wl.is_exact) ++batch_bc_exact;
                                else ++batch_bc_corr;
                            }
                            const auto aln = sidecar_on
                                ? align_read_pair<true>(
                                    idx, cur_r1.seq_data(i), cur_r1.seq_size(i), cur_r2.seq_data(i), cur_r2.seq_size(i),
                                    cfg.max_insert, eff_sc_min_mapq, cfg.tn5_shift, sc1, sc2,
                                    cur_r1.qual_data(i), cur_r1.qual_size(i), cur_r2.qual_data(i), cur_r2.qual_size(i))
                                : align_read_pair<false>(
                                    idx, cur_r1.seq_data(i), cur_r1.seq_size(i), cur_r2.seq_data(i), cur_r2.seq_size(i),
                                    cfg.max_insert, cfg.min_mapq, cfg.tn5_shift, sc1, sc2,
                                    cur_r1.qual_data(i), cur_r1.qual_size(i), cur_r2.qual_data(i), cur_r2.qual_size(i));
                            if (!aln.mapped) continue;
                            const bool is_org = (contigs[static_cast<size_t>(aln.contig_id)].is_organelle != 0U);
                            const uint32_t raw_cid = static_cast<uint32_t>(aln.contig_id);
                            if (sidecar_on && aln.mapq >= sc_min_mapq) {
                                record_sidecar_hit(tl_sc[static_cast<size_t>(tid)], aln, raw_cid,
                                    cur_r1.seq_data(i), cur_r1.qual_data(i), cur_r1.qual_size(i),
                                    cur_r2.seq_data(i), cur_r2.qual_data(i), cur_r2.qual_size(i),
                                    use_wl ? &bc_wl : nullptr, nullptr);
                            }
                            if (aln.mapq < cfg.min_mapq) continue;
                            if (cfg.exclude_organelle && is_org) {
                                if (!write_direct) continue;
                            } else {
                                ++batch_mapped;
                            }
                            const uint32_t stored_cid = (cfg.exclude_organelle && is_org) ? (raw_cid | ORG_EXCL_BIT) : raw_cid;
                            uint32_t bc_id = 0U;
                            if (use_wl) {
                                if (bc_wl.wl_id >= 0) {
                                    bc_id = static_cast<uint32_t>(bc_wl.wl_id);
                                    if (bc_wl.is_exact && !(cfg.exclude_organelle && is_org)) {
                                        tout.exact_wl_ids.push_back(bc_id);
                                    }
                                } else {
                                    AmbigCand ac{};
                                    ac.n_cands = bc_wl.n_cands;
                                    for (int j = 0; j < 4; ++j) {
                                        ac.ids[j] = bc_wl.cand_ids[j];
                                        ac.quals[j] = bc_wl.cand_quals[j];
                                    }
                                    tout.ambigs.emplace_back(static_cast<uint32_t>(tout.frags.size()), ac);
                                    bc_id = 0x80000000U;
                                }
                            }
                            const uint32_t b = frag_bucket(raw_cid, aln.frag_start);
                            tout.frags.push_back({aln.frag_start, aln.frag_end, stored_cid, bc_id});
                            tout.bkts.push_back(static_cast<uint16_t>(b));
                            ++tout.bkt_cnt[b];
                        } else {
                            NonWlResult& br = nonwl_out[i];
                            br.valid = false;
                            extract_nonwl_barcode(
                                cur_cb.seq_data(i), cur_cb.seq_size(i),
                                summary.chemistry, br.bc_str
                            );
                            if (br.bc_str.empty()) {
                                ++batch_bc_rej;
                                continue;
                            }
                            ++batch_bc_exact;
                            const auto aln = sidecar_on
                                ? align_read_pair<true>(
                                    idx, cur_r1.seq_data(i), cur_r1.seq_size(i), cur_r2.seq_data(i), cur_r2.seq_size(i),
                                    cfg.max_insert, eff_sc_min_mapq, cfg.tn5_shift, sc1, sc2,
                                    cur_r1.qual_data(i), cur_r1.qual_size(i), cur_r2.qual_data(i), cur_r2.qual_size(i))
                                : align_read_pair<false>(
                                    idx, cur_r1.seq_data(i), cur_r1.seq_size(i), cur_r2.seq_data(i), cur_r2.seq_size(i),
                                    cfg.max_insert, cfg.min_mapq, cfg.tn5_shift, sc1, sc2,
                                    cur_r1.qual_data(i), cur_r1.qual_size(i), cur_r2.qual_data(i), cur_r2.qual_size(i));
                            if (!aln.mapped) continue;
                            const bool is_org = (contigs[static_cast<size_t>(aln.contig_id)].is_organelle != 0U);
                            const uint32_t raw_cid = static_cast<uint32_t>(aln.contig_id);
                            if (sidecar_on && aln.mapq >= sc_min_mapq) {
                                record_sidecar_hit(tl_sc[static_cast<size_t>(tid)], aln, raw_cid,
                                    cur_r1.seq_data(i), cur_r1.qual_data(i), cur_r1.qual_size(i),
                                    cur_r2.seq_data(i), cur_r2.qual_data(i), cur_r2.qual_size(i),
                                    nullptr, &br.bc_str);
                            }
                            if (aln.mapq < cfg.min_mapq) continue;
                            if (cfg.exclude_organelle && is_org) {
                                if (!write_direct) continue;
                                br.chrom_id = raw_cid | ORG_EXCL_BIT;
                            } else {
                                br.chrom_id = raw_cid;
                                ++batch_mapped;
                            }
                            br.valid = true;
                            br.start = aln.frag_start;
                            br.end = aln.frag_end;
                        }
                    } catch (...) {
#ifdef _OPENMP
                        #pragma omp critical
#endif
                        { if (!align_err) align_err = std::current_exception(); has_align_err.store(true, std::memory_order_relaxed); }
                    }
                }
            }
            if (align_err) std::rethrow_exception(align_err);

            if (use_wl && !tried_midstream_redetect && summary.chemistry.layouts.size() < 4 &&
                n1 >= 100 && batch_bc_rej * 5ULL >= n1 * 2ULL) {
                tried_midstream_redetect = true;
                std::vector<std::string> probe_b;
                const size_t step = std::max<size_t>(1, n1 / 8000);
                probe_b.reserve(std::min<size_t>(n1, 8000));
                for (size_t i = 0; i < n1; i += step) {
                    probe_b.emplace_back(cur_cb.seq_data(i), static_cast<size_t>(cur_cb.seq_size(i)));
                }
                int new_off = -1;
                bool new_rc = false;
                size_t best_new_hits = 0;
                int max_blen = 0;
                for (const auto& s : probe_b) max_blen = std::max<int>(max_blen, static_cast<int>(s.size()));
                const int max_off = std::min(std::max(0, max_blen - active_wl->bc_len), 24);
                for (int off = 0; off <= max_off; ++off) {
                    for (int rci = 0; rci < 2; ++rci) {
                        const bool rc_flag = (rci == 1);
                        bool exists = false;
                        for (const auto& ex : summary.chemistry.layouts) {
                            if (ex.offset == off && ex.is_rc == rc_flag) { exists = true; break; }
                        }
                        if (exists) continue;
                        size_t hits = 0;
                        for (const auto& s : probe_b) {
                            if (static_cast<int>(s.size()) < off + active_wl->bc_len) continue;
                            uint64_t code = 0;
                            int npos = -1;
                            if (encode_dna_2bit_msb(s.data() + off, active_wl->bc_len, rc_flag, code, npos) == 0 &&
                                active_wl->find_exact(code) >= 0) {
                                ++hits;
                            }
                        }
                        if (hits > best_new_hits) {
                            best_new_hits = hits;
                            new_off = off;
                            new_rc = rc_flag;
                        }
                    }
                }
                if (new_off >= 0 && best_new_hits >= 25 &&
                    static_cast<double>(best_new_hits) >= 0.10 * static_cast<double>(probe_b.size())) {
                    BarcodeLayout nlay;
                    nlay.offset = new_off;
                    nlay.length = active_wl->bc_len;
                    nlay.is_rc = new_rc;
                    nlay.exact_frac = static_cast<double>(best_new_hits) / static_cast<double>(probe_b.size());
                    nlay.ham1_frac = nlay.exact_frac;
                    nlay.mode_label = "s" + std::to_string(new_off) + "_" +
                        std::to_string(new_off + active_wl->bc_len) + (new_rc ? "_rc" : "_fwd");
                    std::vector<uint8_t> mask(probe_b.size(), 0);
                    for (size_t pi = 0; pi < probe_b.size(); ++pi) {
                        const auto& s = probe_b[pi];
                        uint64_t code = 0; int npos = -1;
                        if (static_cast<int>(s.size()) >= new_off + active_wl->bc_len &&
                            encode_dna_2bit_msb(s.data() + new_off, active_wl->bc_len, new_rc, code, npos) == 0 &&
                            active_wl->find_exact(code) >= 0) {
                            mask[pi] = 1;
                        }
                    }
                    learn_empirical_flank(probe_b, mask, summary.chemistry.raw_len_mode, nlay);
                    summary.chemistry.layouts.push_back(std::move(nlay));
                    summary.chemistry.kind = ChemistryKind::WHITELIST_MULTI;
                    summary.chemistry.mode_name = "multi_layout:";
                    for (size_t li = 0; li < summary.chemistry.layouts.size(); ++li) {
                        if (li > 0) summary.chemistry.mode_name += "+";
                        summary.chemistry.mode_name += summary.chemistry.layouts[li].mode_label;
                    }
                    goto retry_batch_after_layout_add;
                }
            }

            summary.bc_exact_pairs += batch_bc_exact;
            summary.bc_corrected_pairs += batch_bc_corr;
            summary.bc_rejected_pairs += batch_bc_rej;
            summary.mapped_pairs += batch_mapped;

            if (fast_scatter) {
                // 1. Register rare deferred ambiguous 1-bp whitelist candidates (<0.5% of reads)
                size_t total_batch_frags = 0;
                for (int t = 0; t < n_threads; ++t) {
                    auto& tout = tl_out[static_cast<size_t>(t)];
                    total_batch_frags += tout.frags.size();
                    for (const auto& ap : tout.ambigs) {
                        const uint32_t aidx = static_cast<uint32_t>(ambig_table.size());
                        ambig_table.push_back(ap.second);
                        tout.frags[ap.first].bc_id = 0x80000000U | aidx;
                    }
                }
                // 2. Parallel counting-sort per thread + atomic exact WL count accumulation
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
                for (int t = 0; t < n_threads; ++t) {
                    auto& tout = tl_out[static_cast<size_t>(t)];
                    if (use_wl && !tout.exact_wl_ids.empty()) {
                        std::sort(tout.exact_wl_ids.begin(), tout.exact_wl_ids.end());
                        size_t ei = 0;
                        const size_t en = tout.exact_wl_ids.size();
                        while (ei < en) {
                            const uint32_t bid = tout.exact_wl_ids[ei];
                            size_t ej = ei + 1;
                            while (ej < en && tout.exact_wl_ids[ej] == bid) ++ej;
                            const uint64_t rcnt = static_cast<uint64_t>(ej - ei);
#if defined(__GNUC__) || defined(__clang__)
                            __atomic_fetch_add(&global_wl_counts[bid], rcnt, __ATOMIC_RELAXED);
#else
                            #pragma omp atomic
                            global_wl_counts[bid] += rcnt;
#endif
                            ei = ej;
                        }
                    }
                    if (tout.frags.empty()) continue;
                    uint32_t acc = 0;
                    std::array<uint32_t, N_BUCKETS> cur_off{};
                    for (uint32_t b = 0; b < N_BUCKETS; ++b) {
                        tout.bkt_off[b] = acc;
                        cur_off[b] = acc;
                        acc += tout.bkt_cnt[b];
                    }
                    tout.sorted_frags.resize(tout.frags.size());
                    for (size_t k = 0; k < tout.frags.size(); ++k) {
                        const uint16_t b = tout.bkts[k];
                        tout.sorted_frags[cur_off[b]++] = tout.frags[k];
                    }
                }
                // 3. Parallel scatter into all 256 genome buckets (zero locks, zero contention!)
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 4) num_threads(n_threads)
#endif
                for (uint32_t b = 0; b < N_BUCKETS; ++b) {
                    size_t add_n = 0;
                    for (int t = 0; t < n_threads; ++t) add_n += tl_out[static_cast<size_t>(t)].bkt_cnt[b];
                    if (add_n == 0) continue;
                    auto& dst = buckets[b];
                    const size_t old_sz = dst.size();
                    dst.resize(old_sz + add_n);
                    size_t pos = old_sz;
                    for (int t = 0; t < n_threads; ++t) {
                        const auto& tout = tl_out[static_cast<size_t>(t)];
                        const uint32_t cnt = tout.bkt_cnt[b];
                        if (cnt > 0) {
                            std::memcpy(dst.data() + pos, tout.sorted_frags.data() + tout.bkt_off[b], cnt * sizeof(MappedFrag));
                            pos += cnt;
                        }
                    }
                }
                inmem_frags += total_batch_frags;
            } else {
                for (size_t i = 0; i < n1; ++i) {
                    const auto& br = nonwl_out[i];
                    if (!br.valid) continue;
                    auto it = nonwl_map.find(br.bc_str);
                    uint32_t bc_id = 0U;
                    if (it == nonwl_map.end()) {
                        bc_id = static_cast<uint32_t>(nonwl_bcs.size());
                        nonwl_map.emplace(br.bc_str, bc_id);
                        nonwl_bcs.push_back(br.bc_str);
                    } else {
                        bc_id = it->second;
                    }
                    const uint32_t raw_cid = br.chrom_id & ~ORG_EXCL_BIT;
                    const uint32_t b = frag_bucket(raw_cid, br.start);
                    buckets[b].push_back({br.start, br.end, br.chrom_id, bc_id});
                    ++inmem_frags;
                }
            }

            if (sidecar_on) {
                auto intern_sc_bc = [&](const std::string& s) -> uint32_t {
                    auto it = sc_nonwl_map.find(s);
                    if (it != sc_nonwl_map.end()) return it->second;
                    const uint32_t nid = static_cast<uint32_t>(sc_nonwl_bcs.size());
                    sc_nonwl_map.emplace(s, nid);
                    sc_nonwl_bcs.push_back(s);
                    return nid;
                };
                for (int t = 0; t < n_threads; ++t) {
                    auto& scb = tl_sc[static_cast<size_t>(t)];
                    if (want_chrm_sc && !scb.chrm_recs.empty()) {
                        if (fast_scatter) {
                            for (const auto& ap : scb.chrm_ambigs) {
                                const uint32_t aidx = static_cast<uint32_t>(sc_ambig_table.size());
                                sc_ambig_table.push_back(ap.second);
                                scb.chrm_recs[ap.first].bc_id = 0x80000000U | aidx;
                            }
                        } else {
                            for (size_t k = 0; k < scb.chrm_recs.size(); ++k) {
                                scb.chrm_recs[k].bc_id = intern_sc_bc(scb.chrm_nonwl[k]);
                            }
                        }
                        for (auto& rec : scb.chrm_recs) chrm_col.add(std::move(rec));
                    }
                    if (want_snp_sc && !scb.snp_obs.empty()) {
                        if (fast_scatter) {
                            for (const auto& ap : scb.snp_ambigs) {
                                const uint32_t aidx = static_cast<uint32_t>(sc_ambig_table.size());
                                sc_ambig_table.push_back(ap.second);
                                scb.snp_obs[ap.first].bc_id = 0x80000000U | aidx;
                            }
                        } else {
                            for (size_t k = 0; k < scb.snp_obs.size(); ++k) {
                                scb.snp_obs[k].bc_id = intern_sc_bc(scb.snp_nonwl[k]);
                            }
                        }
                        snp_col.append(scb.snp_obs);
                    }
                    scb.clear();
                }
            }
            if (inmem_frags >= MAX_INMEM_FRAGS) {
                flush_all_to_spill();
            }

            // Finish asynchronous prefetch threads & swap slabs for next iteration
            if (!any_bgzf) {
                for (auto& t : pf_threads) if (t.joinable()) t.join();
                pf_threads.clear();
                if (pf_e1) std::rethrow_exception(pf_e1);
                if (pf_e2) std::rethrow_exception(pf_e2);
                if (pf_ec) std::rethrow_exception(pf_ec);
                n1 = nxt_n1; n2 = nxt_n2; nc = has_cb ? nxt_nc : nxt_n1;
                std::swap(cur_r1, nxt_r1);
                std::swap(cur_r2, nxt_r2);
                std::swap(cur_cb, nxt_cb);
            }
        }

        // Release Phase-B slabs & thread-local scratch before Phase C to keep peak RSS minimal
        cur_r1 = FastqSlab{}; cur_r2 = FastqSlab{}; cur_cb = FastqSlab{};
        nxt_r1 = FastqSlab{}; nxt_r2 = FastqSlab{}; nxt_cb = FastqSlab{};
        std::vector<ThreadOut>().swap(tl_out);
        std::vector<NonWlResult>().swap(nonwl_out);
        std::vector<MateScratch>().swap(thread_sc1);
        std::vector<MateScratch>().swap(thread_sc2);

        // Release all Phase-B reader/slab/scratch memory before Phase-C sort+BGZF so RSS peaks never stack
        r1_reader.release_buffers();
        r2_reader.release_buffers();
        if (cb_reader) cb_reader->release_buffers();
        cur_r1.release(); cur_r2.release(); cur_cb.release();
        nxt_r1.release(); nxt_r2.release(); nxt_cb.release();
        std::vector<ThreadOut>().swap(tl_out);
        std::vector<MateScratch>().swap(thread_sc1);
        std::vector<MateScratch>().swap(thread_sc2);
        std::vector<NonWlResult>().swap(nonwl_out);
        if (spilled) {
            flush_all_to_spill();
            for (uint32_t b = 0; b < N_BUCKETS; ++b) {
                if (spill_fps[b]) { std::fclose(spill_fps[b]); spill_fps[b] = nullptr; }
            }
            std::vector<std::vector<MappedFrag>>().swap(buckets);
        }
#ifdef __GLIBC__
        malloc_trim(0);
#endif

        // Phase C: Resolve deferred ambiguous 1-bp whitelist barcodes using exact global empirical posterior
        std::vector<int32_t> resolved_ambig(ambig_table.size(), -1);
        for (size_t i = 0; i < ambig_table.size(); ++i) {
            resolved_ambig[i] = resolve_ambiguous_wl_barcode(
                ambig_table[i].ids, ambig_table[i].quals, ambig_table[i].n_cands, global_wl_counts
            );
        }
        if (sidecar_on) {
            std::vector<SidecarThreadBuf>().swap(tl_sc);
            std::vector<int32_t> sc_resolved_ambig(sc_ambig_table.size(), -1);
            for (size_t i = 0; i < sc_ambig_table.size(); ++i) {
                sc_resolved_ambig[i] = resolve_ambiguous_wl_barcode(
                    sc_ambig_table[i].ids, sc_ambig_table[i].quals, sc_ambig_table[i].n_cands, global_wl_counts
                );
            }
            if (want_chrm_sc) {
                summary.chrm_stats = chrm_col.finalize(idx, use_wl, has_cb, active_wl, sc_nonwl_bcs, sc_resolved_ambig, effective_suffix);
            }
            if (want_snp_sc) {
                summary.snp_stats = snp_col.finalize(idx, snp_idx, use_wl, has_cb, active_wl, sc_nonwl_bcs, sc_resolved_ambig, effective_suffix);
            }
        }

        // Prepare output fragments file (native BGZF + companion .tbi if ends with .gz, else plain TSV)
        const bool write_frags = !cfg.out_fragments_path.empty();
        const bool want_bgzf = write_frags &&
            cfg.out_fragments_path.size() >= 3 &&
            cfg.out_fragments_path.compare(cfg.out_fragments_path.size() - 3, 3, ".gz") == 0;
#ifdef INTAGLIO_NO_ZLIB
        if (want_bgzf) {
            throw std::runtime_error(
                "INTAGLIO was compiled without zlib; cannot write gzip/BGZF .gz output (use plain .tsv or recompile with zlib)"
            );
        }
#endif
        struct OutFileGuard { FILE* f = nullptr; ~OutFileGuard() { if (f) std::fclose(f); } } out_guard;
        if (write_frags) {
            out_guard.f = std::fopen(cfg.out_fragments_path.c_str(), "wb");
            if (!out_guard.f) throw std::runtime_error("Cannot open output fragments file: " + cfg.out_fragments_path);
        }
        FILE* f_out = out_guard.f;
#ifndef INTAGLIO_NO_ZLIB
        uint64_t out_file_off = 0ULL;
        TabixBuilder tbi_builder;
#endif

        const size_t max_bc_id = use_wl ? active_wl->size() : nonwl_bcs.size();
        std::vector<uint8_t> bc_seen(max_bc_id, 0);
        std::vector<uint64_t> chrom_uniq_counts(n_contigs, 0ULL);
        std::vector<uint64_t> raw_excl_mito_counts(write_direct ? max_bc_id : 0ULL, 0ULL);

        struct DirectTrip { int64_t start; int64_t end; int32_t bc_id; };
        std::vector<std::vector<DirectTrip>> direct_chrom_trips(write_direct ? n_contigs : 0U);

        // Cap concurrent in-flight Phase-C buckets to <= 16 (completely independent of n_threads!)
        // so 128-core RSS stays <= ~1.1x of 16-core RSS while BGZF deflation still uses ALL n_threads!
        static constexpr uint32_t PHASE_C_MAX_BUCKETS = 32U;
        const uint32_t chunk_b = std::min<uint32_t>(
            PHASE_C_MAX_BUCKETS, static_cast<uint32_t>(std::max(1, n_threads))
        );
        summary.phase_c_wave_buckets = chunk_b;
        static constexpr size_t BGZF_CHUNK = 65280;

        for (uint32_t b0 = 0; b0 < N_BUCKETS; b0 += chunk_b) {
            const uint32_t b1 = std::min<uint32_t>(N_BUCKETS, b0 + chunk_b);
            const uint32_t nb = b1 - b0;

            struct DedupFrag {
                uint64_t start;
                uint64_t end;
                uint32_t chrom_id;
                uint32_t bc_id;
                uint32_t cnt;
            };
            struct SubChunkOut {
                std::vector<uint16_t> chunk_ulens;
                std::vector<std::vector<uint8_t>> bgzf_blocks;
                std::string plain_text;
#ifndef INTAGLIO_NO_ZLIB
                std::vector<BucketRefTbi> tbi_refs;
                bool tbi_overflow = false;
#endif
            };
            struct BucketOutput {
                std::vector<DedupFrag> deduped;
                std::vector<SubChunkOut> sub_outs;
                uint64_t uniq = 0;
                uint64_t dups = 0;
                std::array<uint64_t, 1024> lhist{};
                std::vector<uint64_t> c_counts;
                std::vector<uint32_t> seen_bcs;
                std::vector<uint32_t> excl_mito_bcs;
                std::vector<std::pair<uint32_t, DirectTrip>> direct_rows;
            };
            std::vector<BucketOutput> outs(nb);
            std::exception_ptr bkt_err = nullptr;

            // Step C1: Load, resolve, sort, and deduplicate the <=16-bucket wave into compact DedupFrag
            const int c1_threads = std::max(1, std::min<int>(n_threads, static_cast<int>(nb)));
            (void)c1_threads;
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1) num_threads(c1_threads)
#endif
            for (uint32_t bi = 0; bi < nb; ++bi) {
                if (bkt_err) continue;
                try {
                const uint32_t b = b0 + bi;
                auto& bo = outs[bi];
                bo.lhist.fill(0);
                bo.c_counts.assign(n_contigs, 0ULL);

                std::vector<MappedFrag> frags;
                if (spilled) {
                    FILE* fp = std::fopen(spill_paths[b].c_str(), "rb");
                    if (fp) {
                        std::fseek(fp, 0, SEEK_END);
                        const long sz = std::ftell(fp);
                        std::fseek(fp, 0, SEEK_SET);
                        if (sz > 0) {
                            frags.resize(static_cast<size_t>(sz) / sizeof(MappedFrag));
                            if (std::fread(frags.data(), sizeof(MappedFrag), frags.size(), fp) != frags.size()) {
                                std::fclose(fp);
                                throw std::runtime_error("Failed reading spill bucket");
                            }
                        }
                        std::fclose(fp);
                    }
                    if (!spill_paths[b].empty()) {
                        std::remove(spill_paths[b].c_str());
                        spill_paths[b].clear();
                    }
                } else {
                    frags.swap(buckets[b]);
                }

                size_t keep = 0;
                for (size_t i = 0; i < frags.size(); ++i) {
                    auto f = frags[i];
                    if (f.bc_id & 0x80000000U) {
                        const int32_t rid = resolved_ambig[f.bc_id & 0x7FFFFFFFU];
                        if (rid < 0) continue;
                        f.bc_id = static_cast<uint32_t>(rid);
                    }
                    frags[keep++] = f;
                }
                frags.resize(keep);
                if (frags.empty()) continue;

                std::sort(frags.begin(), frags.end(), [&](const MappedFrag& a, const MappedFrag& b) {
                    if (a.chrom_id != b.chrom_id) return a.chrom_id < b.chrom_id;
                    if (a.start != b.start) return a.start < b.start;
                    if (a.end != b.end) return a.end < b.end;
                    if (use_wl) return a.bc_id < b.bc_id;
                    return nonwl_bcs[a.bc_id] < nonwl_bcs[b.bc_id];
                });

                if (write_frags) bo.deduped.reserve(frags.size());
                size_t i = 0;
                while (i < frags.size()) {
                    size_t j = i + 1;
                    while (j < frags.size() &&
                           frags[j].chrom_id == frags[i].chrom_id &&
                           frags[j].start == frags[i].start &&
                           frags[j].end == frags[i].end &&
                           frags[j].bc_id == frags[i].bc_id) {
                        ++j;
                    }
                    const uint64_t cnt = static_cast<uint64_t>(j - i);
                    const auto& f = frags[i];
                    if (f.chrom_id & ORG_EXCL_BIT) {
                        if (write_direct) bo.excl_mito_bcs.push_back(f.bc_id);
                        i = j;
                        continue;
                    }
                    ++bo.uniq;
                    bo.dups += (cnt - 1ULL);
                    ++bo.c_counts[f.chrom_id];
                    bo.seen_bcs.push_back(f.bc_id);

                    const uint64_t flen = (f.end > f.start) ? (f.end - f.start) : 0ULL;
                    if (flen < 1024ULL) ++bo.lhist[static_cast<size_t>(flen)];

                    if (write_direct) {
                        bo.direct_rows.push_back({f.chrom_id, {static_cast<int64_t>(f.start), static_cast<int64_t>(f.end), static_cast<int32_t>(f.bc_id)}});
                    }
                    if (write_frags) {
                        bo.deduped.push_back({f.start, f.end, f.chrom_id, f.bc_id, static_cast<uint32_t>(std::min<uint64_t>(cnt, UINT32_MAX))});
                    }
                    i = j;
                }
                std::vector<MappedFrag>().swap(frags);
                } catch (...) {
#ifdef _OPENMP
                    #pragma omp critical
#endif
                    if (!bkt_err) bkt_err = std::current_exception();
                }
            }
            if (bkt_err) std::rethrow_exception(bkt_err);

            // Step C2: Deterministic sub-chunked TSV formatting + Tabix binning + BGZF deflate across ALL n_threads!
            // Each sub-chunk holds <= SUB_N records (~45 KiB ASCII) on thread-local L2 cache and immediately deflates.
            if (write_frags) {
                static constexpr size_t SUB_N = 1024ULL;
                struct SubJob { uint32_t bi; uint32_t si; size_t beg; size_t end; };
                std::vector<SubJob> jobs;
                for (uint32_t bi = 0; bi < nb; ++bi) {
                    const size_t n_d = outs[bi].deduped.size();
                    const size_t n_sub = (n_d + SUB_N - 1ULL) / SUB_N;
                    outs[bi].sub_outs.resize(n_sub);
                    for (size_t si = 0; si < n_sub; ++si) {
                        jobs.push_back({bi, static_cast<uint32_t>(si), si * SUB_N, std::min<size_t>(n_d, (si + 1ULL) * SUB_N)});
                    }
                }
                const size_t sfx_len = effective_suffix.size();
                std::exception_ptr fmt_err = nullptr;
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 2) num_threads(n_threads)
#endif
                for (size_t ji = 0; ji < jobs.size(); ++ji) {
                    if (fmt_err) continue;
                    try {
                        const auto& jb = jobs[ji];
                        const auto& dvec = outs[jb.bi].deduped;
                        auto& so = outs[jb.bi].sub_outs[jb.si];
                        std::string cur_chunk;
                        cur_chunk.reserve(BGZF_CHUNK);
                        char line_buf[320];
                        char bc_tmp[96];

#ifndef INTAGLIO_NO_ZLIB
                        auto flush_bgzf_chunk = [&]() {
                            if (cur_chunk.empty()) return;
                            so.chunk_ulens.push_back(static_cast<uint16_t>(cur_chunk.size()));
                            std::vector<uint8_t> cblk;
                            bgzf_compress_block(
                                reinterpret_cast<const uint8_t*>(cur_chunk.data()),
                                cur_chunk.size(),
                                cblk,
                                3
                            );
                            so.bgzf_blocks.push_back(std::move(cblk));
                            cur_chunk.clear();
                        };
#endif

                        for (size_t idx_r = jb.beg; idx_r < jb.end; ++idx_r) {
                            const auto& f = dvec[idx_r];
                            const auto& cname = contigs[f.chrom_id].name;
                            const char* bc_ptr = nullptr;
                            size_t bc_len = 0;
                            if (use_wl) {
                                const uint64_t code = active_wl->codes[f.bc_id];
                                static constexpr char BASES[4] = {'A', 'C', 'G', 'T'};
                                const int L = active_wl->bc_len;
                                for (int p = 0; p < L; ++p) {
                                    bc_tmp[p] = BASES[(code >> (2 * (L - 1 - p))) & 3ULL];
                                }
                                bc_ptr = bc_tmp;
                                bc_len = static_cast<size_t>(L);
                            } else {
                                bc_ptr = nonwl_bcs[f.bc_id].data();
                                bc_len = nonwl_bcs[f.bc_id].size();
                            }

                            std::string long_line;
                            const char* lptr = nullptr;
                            size_t llen = 0;
                            if (cname.size() + bc_len + sfx_len + 48 < sizeof(line_buf)) {
                                char* p = line_buf;
                                std::memcpy(p, cname.data(), cname.size()); p += cname.size();
                                *p++ = '\t';
                                p = append_u64(p, f.start);
                                *p++ = '\t';
                                p = append_u64(p, f.end);
                                *p++ = '\t';
                                std::memcpy(p, bc_ptr, bc_len); p += bc_len;
                                if (sfx_len > 0) {
                                    std::memcpy(p, effective_suffix.data(), sfx_len);
                                    p += sfx_len;
                                }
                                *p++ = '\t';
                                p = append_u64(p, f.cnt);
                                *p++ = '\n';
                                lptr = line_buf;
                                llen = static_cast<size_t>(p - line_buf);
                            } else {
                                long_line.append(cname); long_line.push_back('\t');
                                long_line.append(std::to_string(f.start)); long_line.push_back('\t');
                                long_line.append(std::to_string(f.end)); long_line.push_back('\t');
                                long_line.append(bc_ptr, bc_len);
                                if (sfx_len > 0) long_line.append(effective_suffix);
                                long_line.push_back('\t');
                                long_line.append(std::to_string(f.cnt)); long_line.push_back('\n');
                                lptr = long_line.data();
                                llen = long_line.size();
                            }

#ifndef INTAGLIO_NO_ZLIB
                            if (want_bgzf) {
                                if (!cur_chunk.empty() && cur_chunk.size() + llen > BGZF_CHUNK) {
                                    flush_bgzf_chunk();
                                }
                                const uint32_t rel_blk = static_cast<uint32_t>(so.bgzf_blocks.size());
                                const uint16_t uoff_beg = static_cast<uint16_t>(cur_chunk.size());
                                cur_chunk.append(lptr, llen);
                                const uint16_t uoff_end = static_cast<uint16_t>(cur_chunk.size());
                                if (f.end > TBI_MAX_COORD) {
                                    so.tbi_overflow = true;
                                } else if (!so.tbi_overflow) {
                                    if (so.tbi_refs.empty() || so.tbi_refs.back().chrom_id != f.chrom_id) {
                                        BucketRefTbi br;
                                        br.chrom_id = f.chrom_id;
                                        so.tbi_refs.push_back(std::move(br));
                                    }
                                    so.tbi_refs.back().add_record(f.start, f.end, rel_blk, uoff_beg, uoff_end);
                                }
                            } else {
                                cur_chunk.append(lptr, llen);
                            }
#else
                            cur_chunk.append(lptr, llen);
#endif
                        }
#ifndef INTAGLIO_NO_ZLIB
                        if (want_bgzf) {
                            flush_bgzf_chunk();
                        } else {
                            so.plain_text.swap(cur_chunk);
                        }
#else
                        so.plain_text.swap(cur_chunk);
#endif
                    } catch (...) {
#ifdef _OPENMP
                        #pragma omp critical
#endif
                        if (!fmt_err) fmt_err = std::current_exception();
                    }
                }
                if (fmt_err) std::rethrow_exception(fmt_err);
                for (uint32_t bi = 0; bi < nb; ++bi) std::vector<DedupFrag>().swap(outs[bi].deduped);
            }

            // Step C3: Write compressed blocks & merge Tabix / stats in strict deterministic bucket + sub-chunk order
            for (uint32_t bi = 0; bi < nb; ++bi) {
                auto& bo = outs[bi];
                summary.unique_fragments += bo.uniq;
                summary.pcr_duplicates += bo.dups;
                for (int k = 0; k < 1024; ++k) summary.len_hist[static_cast<size_t>(k)] += bo.lhist[static_cast<size_t>(k)];
                for (uint32_t c = 0; c < n_contigs; ++c) chrom_uniq_counts[c] += bo.c_counts[c];
                for (uint32_t bid : bo.seen_bcs) {
                    if (bid < bc_seen.size()) bc_seen[bid] = 1;
                }
                if (write_direct) {
                    for (uint32_t bid : bo.excl_mito_bcs) {
                        if (bid < raw_excl_mito_counts.size()) ++raw_excl_mito_counts[bid];
                    }
                    for (const auto& dr : bo.direct_rows) {
                        direct_chrom_trips[dr.first].push_back(dr.second);
                    }
                }
                if (write_frags) {
                    for (auto& so : bo.sub_outs) {
#ifndef INTAGLIO_NO_ZLIB
                        if (want_bgzf) {
                            std::vector<uint64_t> blk_coffs(so.bgzf_blocks.size() + 1ULL, out_file_off);
                            for (size_t bk = 0; bk < so.bgzf_blocks.size(); ++bk) {
                                blk_coffs[bk] = out_file_off;
                                const auto& blk = so.bgzf_blocks[bk];
                                if (std::fwrite(blk.data(), 1, blk.size(), f_out) != blk.size()) {
                                    throw std::runtime_error("Failed writing BGZF block");
                                }
                                out_file_off += static_cast<uint64_t>(blk.size());
                            }
                            blk_coffs[so.bgzf_blocks.size()] = out_file_off;
                            if (so.tbi_overflow) tbi_builder.overflow = true;
                            if (!tbi_builder.overflow) {
                                for (const auto& br : so.tbi_refs) {
                                    tbi_builder.merge_bucket_ref(br, blk_coffs, so.chunk_ulens);
                                }
                            }
                        } else if (!so.plain_text.empty()) {
                            if (std::fwrite(so.plain_text.data(), 1, so.plain_text.size(), f_out) != so.plain_text.size()) {
                                throw std::runtime_error("Failed writing TSV fragments");
                            }
                        }
#else
                        if (!so.plain_text.empty()) {
                            if (std::fwrite(so.plain_text.data(), 1, so.plain_text.size(), f_out) != so.plain_text.size()) {
                                throw std::runtime_error("Failed writing TSV fragments");
                            }
                        }
#endif
                    }
                }
            }
        }

        if (write_frags) {
#ifndef INTAGLIO_NO_ZLIB
            if (want_bgzf) {
                if (std::fwrite(BGZF_EOF_BLOCK, 1, sizeof(BGZF_EOF_BLOCK), f_out) != sizeof(BGZF_EOF_BLOCK)) {
                    throw std::runtime_error("Failed writing BGZF EOF block");
                }
            }
#endif
            if (out_guard.f) { std::fclose(out_guard.f); out_guard.f = nullptr; }
            f_out = nullptr;
#ifndef INTAGLIO_NO_ZLIB
            if (want_bgzf && !tbi_builder.overflow) {
                const std::string tbi_path = cfg.out_fragments_path + ".tbi";
                tbi_builder.write_tbi(tbi_path, contigs);
                summary.tbi_written = true;
                summary.out_fragments_tbi = tbi_path;
            }
#endif
        }
        cleanup_spills();

        // Count unique observed barcodes & remap dense cell_ids for direct zero-copy dataset mode
        std::vector<int32_t> raw_to_dense(bc_seen.size(), -1);
        for (size_t i = 0; i < bc_seen.size(); ++i) {
            if (bc_seen[i]) {
                raw_to_dense[i] = static_cast<int32_t>(summary.n_unique_barcodes);
                ++summary.n_unique_barcodes;
                if (write_direct) {
                    std::string bstr = use_wl ? active_wl->barcode_string(static_cast<int32_t>(i)) : nonwl_bcs[i];
                    if (!effective_suffix.empty()) bstr.append(effective_suffix);
                    summary.direct_barcodes.push_back(std::move(bstr));
                }
            }
        }

        // Write direct INTAGLIO per-chrom binary shards & compute exact cell nfrag / GC moments / QC counts
        if (write_direct && summary.n_unique_barcodes > 0) {
            const size_t nc = static_cast<size_t>(summary.n_unique_barcodes);
            summary.direct_cell_nfrag.assign(nc, 0ULL);
            summary.direct_cell_collisions.assign(nc, 0ULL);
            summary.direct_cell_gc_moments.assign(nc * 4ULL, 0.0);
            summary.direct_cell_mito_nfrag.assign(nc, 0ULL);
            summary.direct_cell_nfr_nfrag.assign(nc, 0ULL);
            summary.direct_cell_mono_nfrag.assign(nc, 0ULL);
            for (size_t i = 0; i < raw_excl_mito_counts.size(); ++i) {
                if (raw_excl_mito_counts[i] > 0ULL && raw_to_dense[i] >= 0) {
                    summary.direct_cell_mito_nfrag[static_cast<size_t>(raw_to_dense[i])] += raw_excl_mito_counts[i];
                }
            }

            static constexpr int64_t SHARD64_MAGIC = -0x494E543634LL;
            const bool has_pooled = (n_contigs > 256U);
            bool pool_is_64 = false;
            if (has_pooled) {
                for (uint32_t c = 255U; c < n_contigs; ++c) {
                    if (contigs[c].length > static_cast<uint64_t>(INT32_MAX)) { pool_is_64 = true; break; }
                }
            }
            struct PoolGuard { FILE* f = nullptr; ~PoolGuard() { if (f) std::fclose(f); } } pool_guard;
            if (has_pooled) {
                std::string ppath = cfg.direct_shard_dir + "/chr_pooled.bin";
                pool_guard.f = std::fopen(ppath.c_str(), "wb");
                if (!pool_guard.f) throw std::runtime_error("Cannot open direct chr_pooled.bin");
                if (pool_is_64) {
                    const int64_t hdr4[4] = {SHARD64_MAGIC, 1LL, 0LL, 0LL};
                    std::fwrite(hdr4, sizeof(int64_t), 4, pool_guard.f);
                }
            }
            FILE* f_pool = pool_guard.f;
            std::vector<int64_t> active_e1(nc, -1);
            std::vector<int64_t> active_e2(nc, -1);

            for (uint32_t c = 0; c < n_contigs; ++c) {
                auto& trips = direct_chrom_trips[c];
                const uint64_t coff = contigs[c].offset;
                const bool is_org_c = (contigs[c].is_organelle != 0U);
                const bool use_64 = contigs[c].length > static_cast<uint64_t>(INT32_MAX);
                if (!trips.empty()) {
                    std::fill(active_e1.begin(), active_e1.end(), -1);
                    std::fill(active_e2.begin(), active_e2.end(), -1);
                }
                for (auto& tr : trips) {
                    const int32_t cell = raw_to_dense[static_cast<size_t>(tr.bc_id)];
                    tr.bc_id = cell;
                    const size_t cu = static_cast<size_t>(cell);
                    ++summary.direct_cell_nfrag[cu];
                    if (is_org_c) ++summary.direct_cell_mito_nfrag[cu];
                    if (active_e1[cu] > tr.start && active_e2[cu] > tr.start) {
                        ++summary.direct_cell_collisions[cu];
                    }
                    if (tr.end >= active_e1[cu]) {
                        active_e2[cu] = active_e1[cu];
                        active_e1[cu] = tr.end;
                    } else if (tr.end > active_e2[cu]) {
                        active_e2[cu] = tr.end;
                    }
                    const uint64_t flen = static_cast<uint64_t>(std::max<int64_t>(1, tr.end - tr.start));
                    if (flen < 147ULL) ++summary.direct_cell_nfr_nfrag[cu];
                    else if (flen <= 294ULL) ++summary.direct_cell_mono_nfrag[cu];
                    const uint32_t gc_cnt = idx.count_gc_in_span(coff + static_cast<uint64_t>(tr.start), coff + static_cast<uint64_t>(tr.end));
                    const double g = static_cast<double>(gc_cnt) / static_cast<double>(flen);
                    const double x = 2.0 * g - 1.0;
                    double* gm = &summary.direct_cell_gc_moments[cu * 4ULL];
                    gm[0] += 1.0;
                    gm[1] += x;
                    gm[2] += 0.5 * (3.0 * x * x - 1.0);
                    gm[3] += 0.5 * (5.0 * x * x * x - 3.0 * x);
                }
                if (has_pooled && c >= 255U) {
                    if (pool_is_64) {
                        std::vector<int64_t> quad(trips.size() * 4ULL);
                        for (size_t ti = 0; ti < trips.size(); ++ti) {
                            quad[ti * 4 + 0] = trips[ti].start;
                            quad[ti * 4 + 1] = trips[ti].end;
                            quad[ti * 4 + 2] = static_cast<int64_t>(trips[ti].bc_id);
                            quad[ti * 4 + 3] = static_cast<int64_t>(c);
                        }
                        if (!quad.empty()) std::fwrite(quad.data(), sizeof(int64_t), quad.size(), f_pool);
                    } else {
                        std::vector<int32_t> quad(trips.size() * 4ULL);
                        for (size_t ti = 0; ti < trips.size(); ++ti) {
                            quad[ti * 4 + 0] = static_cast<int32_t>(trips[ti].start);
                            quad[ti * 4 + 1] = static_cast<int32_t>(trips[ti].end);
                            quad[ti * 4 + 2] = trips[ti].bc_id;
                            quad[ti * 4 + 3] = static_cast<int32_t>(c);
                        }
                        if (!quad.empty()) std::fwrite(quad.data(), sizeof(int32_t), quad.size(), f_pool);
                    }
                } else {
                    std::string cpath = cfg.direct_shard_dir + "/chr_" + std::to_string(c) + ".bin";
                    FILE* fc = std::fopen(cpath.c_str(), "wb");
                    if (!fc) throw std::runtime_error("Cannot open direct chr shard");
                    if (use_64) {
                        const int64_t hdr3[3] = {SHARD64_MAGIC, 1LL, 0LL};
                        std::fwrite(hdr3, sizeof(int64_t), 3, fc);
                        if (!trips.empty()) {
                            std::vector<int64_t> tri(trips.size() * 3ULL);
                            for (size_t ti = 0; ti < trips.size(); ++ti) {
                                tri[ti * 3 + 0] = trips[ti].start;
                                tri[ti * 3 + 1] = trips[ti].end;
                                tri[ti * 3 + 2] = static_cast<int64_t>(trips[ti].bc_id);
                            }
                            std::fwrite(tri.data(), sizeof(int64_t), tri.size(), fc);
                        }
                    } else if (!trips.empty()) {
                        std::vector<int32_t> tri(trips.size() * 3ULL);
                        for (size_t ti = 0; ti < trips.size(); ++ti) {
                            tri[ti * 3 + 0] = static_cast<int32_t>(trips[ti].start);
                            tri[ti * 3 + 1] = static_cast<int32_t>(trips[ti].end);
                            tri[ti * 3 + 2] = trips[ti].bc_id;
                        }
                        std::fwrite(tri.data(), sizeof(int32_t), tri.size(), fc);
                    }
                    std::fclose(fc);
                }
            }
            if (pool_guard.f) { std::fclose(pool_guard.f); pool_guard.f = nullptr; }
        }

        // Empirical high-copy organelle detection (catches header-stripped mtDNA/cpDNA too!)
        std::vector<double> auto_dens;
        for (uint32_t c = 0; c < n_contigs; ++c) {
            if (!contigs[c].is_organelle && contigs[c].length >= 1000000ULL && chrom_uniq_counts[c] > 0) {
                auto_dens.push_back(static_cast<double>(chrom_uniq_counts[c]) / static_cast<double>(contigs[c].length));
            }
        }
        double med_dens = 0.0;
        if (!auto_dens.empty()) {
            std::sort(auto_dens.begin(), auto_dens.end());
            med_dens = auto_dens[auto_dens.size() / 2];
        }
        for (uint32_t c = 0; c < n_contigs; ++c) {
            bool is_org = (contigs[c].is_organelle != 0U);
            if (!is_org && med_dens > 0.0 && contigs[c].length >= 10000ULL && contigs[c].length <= 250000ULL) {
                const double dens = static_cast<double>(chrom_uniq_counts[c]) / static_cast<double>(contigs[c].length);
                const double share = static_cast<double>(chrom_uniq_counts[c]) / static_cast<double>(std::max<uint64_t>(1ULL, summary.unique_fragments));
                if (dens > 50.0 * med_dens && share >= 0.01) {
                    is_org = true;
                }
            }
            if (is_org) {
                summary.organelle_contigs.push_back(contigs[c].name);
                summary.organelle_fragments += chrom_uniq_counts[c];
            }
        }
    } catch (...) {
        cleanup_spills();
        throw;
    }

    return summary;
}

} // namespace intaglio_aligner
