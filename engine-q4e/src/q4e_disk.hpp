// q4e_disk.hpp: a second level for the parked conversations, on disk (23 Dec 2026; Q4E_PARK_DISK=dir turns it on).
//
// Without it a parked conversation that no longer fits the page-locked pool (Q4E_PARK_MIB) is thrown out, and its next turn reads
// it again whole (~115 s at 200k tokens). With it a thread copies parked conversations to files while the engine works, the oldest
// first; one whose copy is complete leaves the pool for free and stays findable, and comes back from the file straight into a slot.
//
// A file holds one conversation: K/V rows by position, which never change once written, and up to PTS "points": the recurrent
// states (~33 MB a card) after some number of its tokens. A longer form of the conversation adds only its new rows and a point; a
// prompt parked as read is only a point. Every row block (BLK positions of one buffer) and every point has a 64-bit sum, checked
// when it is read back: a damaged file is dropped and the prompt is read as if it were not there, never answered from bad rows.
//
//   [header A][header B][PTS x (card 0's states, card 1's states)][buffer 0: MAXPOS rows][buffer 1] ...   (sparse)
// The header (tokens, sums, points) goes to A and B in turn after the data is on the disk, so a crash leaves the one before.
//
// No CUDA here: q4e_disk_test.cpp runs it on plain memory.
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "q4e_serve.hpp"   // Image

namespace q4e {
// a buffer of a slot's state on one card, in each_slot_buf's order: per1 bytes a position, or per4 every 4 positions, or fixed bytes
// of recurrent state
struct BufSpec {
    size_t per1 = 0, per4 = 0, fixed = 0;
    size_t bytes(int npos) const { return fixed ? fixed : per1 ? per1 * (size_t) npos : per4 * (size_t) (npos / 4); }
};

struct DiskFile;
// a point of a conversation without its rows: the recurrent states after npos of its tokens (a card's in each_slot_buf's order)
struct StatePt {
    std::vector<int> toks;
    std::vector<uint8_t> st[2];
};
struct Parked {
    std::vector<int> toks;
    std::vector<Image> geo;   // its pictures (no rows)
    uint8_t* h[2] = {};
    size_t off = 0, bytes = 0;   // its place in the pools, its size (a card's); on disk only: 0
    long used = 0;               // the last park or bring back (the oldest goes first)
    bool pin = false;            // never thrown out to make room (a decoding conversation parked for a moment)
    bool prompt = false;         // a prompt as read (park_slot at_ckpt), not a whole conversation
    // the disk's (under DiskPark::mu)
    long id = 0;
    bool ram = true;    // in the pools; false: on disk only
    bool wr = false;    // being written: not thrown out meanwhile
    bool stale = false; // an older branch of a conversation the file holds in a newer form (its last tenth differs): not written again
    bool dead = false;  // on disk only and its point is gone: never found, erased at the next parking
    double t = 0;       // when it was last used (seconds)
    std::shared_ptr<DiskFile> file;   // its file, null: not on disk
    long pt = 0;                      // its point's uid there
    std::vector<std::shared_ptr<StatePt>> extra;   // points of its start to go to the file with it (prompts the pool had no room for)
};

inline double disk_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// four lanes of 64-bit words, a tail of bytes
inline uint64_t disk_sum(const uint8_t* p, size_t n, uint64_t seed = 0) {
    const uint64_t P = 0x9E3779B97F4A7C15ull, Q = 0xC2B2AE3D27D4EB4Full;
    uint64_t a[4] = {seed + P, seed ^ Q, seed + 3 * P, seed ^ (5 * Q)};
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w[4];
        std::memcpy(w, p + i, 32);
        for (int j = 0; j < 4; ++j) a[j] = (a[j] ^ w[j]) * P, a[j] ^= a[j] >> 29;
    }
    uint64_t t = n * Q;
    for (; i < n; ++i) t = (t ^ p[i]) * P;
    for (int j = 0; j < 4; ++j) t = (t ^ a[j]) * Q, t ^= t >> 31;
    return t;
}

struct DiskFile {
    struct Pt {
        long uid = 0;       // 0: a free place
        int npos = 0;
        bool prompt = false;
        uint64_t sum[2] = {};
    };
    std::string path;
    int fd = -1;
    std::vector<int> toks;               // the rows' tokens: every point is of a prefix of them
    std::vector<Image> geo;
    std::vector<std::vector<uint64_t>> sums;   // [buffer, card 0's then card 1's][block]
    std::vector<Pt> pts;
    uint64_t seq = 0;
    int64_t stamp = 0;                   // wall clock of the last write or read
    size_t disk = 0;                     // its bytes on the disk
    bool reading = false, writing = false, bad = false;
    ~DiskFile() {
        if (fd >= 0) ::close(fd);
    }
};

class DiskPark {
public:
    static constexpr int BLK = 1024, PTS = 8;
    std::mutex mu;                       // the parked vector's shape and the fields above
    std::condition_variable cv;
    std::vector<Parked>* park = nullptr;
    size_t cap = 0;                      // the pool's bytes a card
    const size_t* used = nullptr;        // the pool's used bytes
    double idle_s = 20;                  // a parked conversation this long unused is written even with room in the pool
    size_t budget = 0;                   // the files' bytes in all
    std::vector<Parked> born;            // points the thread wrote from extra: the engine takes them into the vector (purge)
    double rate = 450e6;                 // measured bytes a second of the last large read

    bool on() const { return enabled; }

    // dir made when it is not there (0700: these are people's conversations); fp: what must be the same for a file to be of use
    // again (the model, the K/V's types and sizes). Files of another fp are left alone, not deleted
    void open(const std::string& d, size_t max_bytes, const std::vector<BufSpec>& spec, int maxpos, const std::string& fp,
              std::vector<Parked>* v, size_t pool_cap, const size_t* pool_used, long* clock) {
        dir = d, budget = max_bytes, sp = spec, mp = maxpos, park = v, cap = pool_cap, used = pool_used, print = fp;
        ::mkdir(dir.c_str(), 0700);
        const std::string probe = dir + "/.probe";
        const int f = ::open(probe.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
        if (f < 0) {
            std::fprintf(stderr, "q4e: Q4E_PARK_DISK=%s: %s; parked conversations stay in memory only\n", dir.c_str(), std::strerror(errno));
            return;
        }
        ::close(f), ::unlink(probe.c_str());
        nb = sp.size();
        st_bytes = 0;
        for (const BufSpec& b : sp) st_bytes += b.fixed;
        const size_t nblk = (size_t) (mp + BLK - 1) / BLK;
        hdr = round_up(4096 + print.size() + (size_t) mp * 4 + 2 * nb * nblk * 8 + PTS * sizeof(DiskFile::Pt) + 65536);
        size_t o = 2 * hdr + PTS * 2 * round_up(st_bytes);
        for (int c = 0; c < 2; ++c)
            for (const BufSpec& b : sp) {
                at.push_back(o);
                if (!b.fixed) o += round_up(b.bytes(mp));
            }
        enabled = true;
        scan(clock);
        th = std::thread([this] { loop(); });
    }
    ~DiskPark() { stop(); }
    void stop() {
        if (!th.joinable()) return;
        {
            std::lock_guard<std::mutex> g(mu);
            quit = true;
        }
        cv.notify_all();
        th.join();
    }

    // (engine thread, mu held) out: what is gone, and all but one of those that are on disk only through the same point
    void purge(std::vector<Parked>& v) {
        for (Parked& p : born) v.push_back(std::move(p));
        born.clear();
        std::vector<long> seen;
        std::stable_sort(v.begin(), v.end(), [](const Parked& a, const Parked& b) { return a.ram > b.ram; });
        v.erase(std::remove_if(v.begin(), v.end(), [&](const Parked& p) {
            if (p.dead) return true;
            if (!p.pt) return false;
            const bool dup = !p.ram && std::find(seen.begin(), seen.end(), p.pt) != seen.end();
            seen.push_back(p.pt);
            return dup;
        }), v.end());
    }
    // (engine thread, mu held) p can leave the pool: its copy is complete
    static bool clean(const Parked& p) { return p.file != nullptr; }
    // (engine thread, mu held through lk) wait until parked conversation id is on disk; false: it will not be
    bool flush(std::unique_lock<std::mutex>& lk, long id) {
        if (!enabled || broken) return false;
        want = id;
        int tries = 0;
        cv.notify_all();
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (true) {
            const Parked* p = find(id);
            if (!p) return false;
            if (clean(*p)) return true;
            if (p->stale) {
                want = 0;
                return false;
            }
            if (want != id && !p->wr) {   // tried: it failed, or its point went at once with the next one's rows (a branch of it)
                if (++tries > 2) return false;
                want = id;
                cv.notify_all();
            }
            if (broken || cv.wait_until(lk, until) == std::cv_status::timeout) {
                want = 0;
                return false;
            }
        }
    }
    // (engine thread) p's point into a slot: put(card, buffer, offset, bytes, n) for each piece, on a thread a card. false: the file
    // is no longer good, what put got so far is worth nothing
    bool read(Parked& p, const std::function<void(int, size_t, size_t, const uint8_t*, size_t)>& put) {
        std::shared_ptr<DiskFile> f;
        DiskFile::Pt pt;
        int rows = 0;
        std::vector<std::vector<uint64_t>> sums;
        {
            std::unique_lock<std::mutex> lk(mu);
            if (p.dead || !p.file) return false;
            f = p.file;
            f->reading = true;   // the thread starts nothing on it, and lets this read have the disk
            while (f->writing) cv.wait(lk);   // (before readers: the thread's own copies wait for those)
            ++readers;
            for (const auto& q : f->pts)
                if (q.uid == p.pt) pt = q;
            if (f->bad || p.dead || !pt.uid) {
                f->reading = false, --readers;
                cv.notify_all();
                return false;
            }
            rows = (int) f->toks.size(), sums = f->sums;
        }
        const double t0 = disk_now();
        std::atomic<bool> ok{true};
        std::atomic<size_t> total{0};
        const size_t slot = (size_t) (std::find_if(f->pts.begin(), f->pts.end(), [&](const DiskFile::Pt& q) { return q.uid == pt.uid; }) - f->pts.begin());
        auto one = [&](int c) {
            try {
                std::vector<uint8_t> b(st_bytes);
                if (!rd(f->fd, b.data(), st_bytes, st_at(slot, c)) || disk_sum(b.data(), st_bytes) != pt.sum[c]) {
                    ok = false;
                    return;
                }
                size_t so = 0;
                for (size_t i = 0; i < nb; ++i)
                    if (sp[i].fixed) put(c, i, 0, b.data() + so, sp[i].fixed), so += sp[i].fixed;
                total += st_bytes;
                for (size_t i = 0; i < nb && ok; ++i) {
                    if (sp[i].fixed) continue;
                    const size_t bi = (size_t) c * nb + i, need = sp[i].bytes(pt.npos), all = sp[i].bytes(rows), bb = sp[i].bytes(BLK);
                    const size_t step = std::max<size_t>(1, ((size_t) 4 << 20) / bb) * bb;
                    if (b.size() < step) b.resize(step);
                    if (need) ::posix_fadvise(f->fd, (off_t) at[bi], (off_t) need, POSIX_FADV_WILLNEED);
                    for (size_t o = 0; o < need && ok; o += step) {
                        const size_t n = std::min(step, all - o);   // whole blocks: their sums
                        if (!rd(f->fd, b.data(), n, at[bi] + o)) {
                            ok = false;
                            return;
                        }
                        for (size_t q = 0; q < n; q += bb)
                            if (disk_sum(b.data() + q, std::min(bb, n - q)) != sums[bi][(o + q) / bb]) {
                                if (o + q >= need) break;
                                ok = false;
                                return;
                            }
                        put(c, i, o, b.data(), std::min(n, need - o));
                        total += n;
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "q4e: %s: %s\n", f->path.c_str(), e.what());
                ok = false;
            }
        };
        std::thread t1(one, 1);
        one(0);
        t1.join();
        const double s = disk_now() - t0;
        std::lock_guard<std::mutex> g(mu);
        f->reading = false, --readers;
        f->stamp = (int64_t) std::time(nullptr);
        if (ok && total > ((size_t) 256 << 20) && s > 0) rate = (double) total / s;
        if (!ok) {
            std::fprintf(stderr, "q4e: %s does not read back as it was written: dropped, the prompt is read whole\n", f->path.c_str());
            drop(f);
        }
        cv.notify_all();
        return ok;
    }
    // a card's worth of bytes read for npos positions (both cards), for the choice between the disk and a read of the prompt
    double read_s(int npos) const {
        size_t b = 0;
        for (const BufSpec& q : sp) b += q.bytes(npos);
        return 2.0 * (double) b / rate;
    }
    size_t files_bytes() {
        size_t b = 0;
        for (auto& f : files) b += f->disk;
        return b;
    }
    size_t nfiles() const { return files.size(); }
    size_t points_at() const { return 2 * hdr; }   // (the test's)
    size_t rows_at(size_t b) const { return at[b]; }

private:
    std::string dir, print;
    std::vector<BufSpec> sp;
    std::vector<size_t> at;   // each buffer's place in a file, card 0's then card 1's
    size_t nb = 0, st_bytes = 0, hdr = 0;
    int mp = 0, readers = 0;
    bool enabled = false, broken = false, quit = false;
    long want = 0, next_uid = 1;
    std::vector<std::shared_ptr<DiskFile>> files;
    std::thread th;

    static size_t round_up(size_t n) { return (n + 4095) / 4096 * 4096; }
    size_t st_at(size_t slot, int c) const { return 2 * hdr + (slot * 2 + (size_t) c) * round_up(st_bytes); }
    static bool rd(int fd, uint8_t* d, size_t n, size_t o) {
        while (n) {
            const ssize_t r = ::pread(fd, d, n, (off_t) o);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            d += r, n -= (size_t) r, o += (size_t) r;
        }
        return true;
    }
    static void wr(int fd, const uint8_t* d, size_t n, size_t o) {
        while (n) {
            const ssize_t r = ::pwrite(fd, d, n, (off_t) o);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error(std::string("write: ") + std::strerror(errno));
            d += r, n -= (size_t) r, o += (size_t) r;
        }
    }
    static void sync_fd(int fd) {
        if (::fdatasync(fd)) throw std::runtime_error(std::string("fdatasync: ") + std::strerror(errno));
    }
    Parked* find(long id) {
        for (Parked& p : *park)
            if (p.id == id) return &p;
        return nullptr;
    }
    // (mu held) the point uid is gone: what is on disk only through it is dead, what is in the pool is not on disk any more
    void lose(const std::shared_ptr<DiskFile>& f, long uid) {
        for (std::vector<Parked>* v : {park, &born})
            for (Parked& p : *v)
                if (p.file == f && (uid < 0 || p.pt == uid)) {
                    p.file.reset(), p.pt = 0;
                    if (!p.ram) p.dead = true;
                }
    }
    // (mu held)
    void drop(std::shared_ptr<DiskFile> f) {
        lose(f, -1);
        f->bad = true;
        ::unlink(f->path.c_str());
        files.erase(std::remove(files.begin(), files.end(), f), files.end());
    }
    static bool same_geo(const std::vector<Image>& a, const std::vector<Image>& b, int upto) {
        size_t i = 0, j = 0;
        auto end = [&](const std::vector<Image>& v, size_t q) { return q >= v.size() || v[q].cell >= upto; };
        for (; !end(a, i) && !end(b, j); ++i, ++j)
            if (a[i].cell != b[j].cell || a[i].n != b[j].n || a[i].nx != b[j].nx || a[i].ny != b[j].ny) return false;
        return end(a, i) && end(b, j);
    }

    // ---- the header
    template <class T>
    static void putv(std::vector<uint8_t>& b, const T* p, size_t n) {
        const uint8_t* q = (const uint8_t*) p;
        b.insert(b.end(), q, q + n * sizeof(T));
    }
    void write_header(DiskFile& f) {
        ++f.seq;
        std::vector<uint8_t> b;
        const uint64_t magic = 0x31304B5344453451ull;   // "Q4EDSK01"
        const uint64_t h[8] = {magic, f.seq, print.size(), f.toks.size(), f.geo.size(), 2 * nb, (uint64_t) f.stamp, (uint64_t) PTS};
        putv(b, h, 8);
        putv(b, print.data(), print.size());
        putv(b, f.toks.data(), f.toks.size());
        for (const Image& g : f.geo) {
            const int q[4] = {g.cell, g.n, g.nx, g.ny};
            putv(b, q, 4);
        }
        for (const auto& p : f.pts) {
            const uint64_t q[5] = {(uint64_t) p.uid, (uint64_t) p.npos, p.prompt ? 1u : 0u, p.sum[0], p.sum[1]};
            putv(b, q, 5);
        }
        for (const auto& s : f.sums) {
            const uint64_t n = s.size();
            putv(b, &n, 1);
            putv(b, s.data(), n);
        }
        const uint64_t sum = disk_sum(b.data(), b.size()), len = b.size();
        std::vector<uint8_t> out;
        putv(out, &len, 1), putv(out, &sum, 1);
        out.insert(out.end(), b.begin(), b.end());
        if (out.size() > hdr) throw std::runtime_error("a header larger than its place");
        wr(f.fd, out.data(), out.size(), (f.seq & 1) * hdr);
        sync_fd(f.fd);
    }
    bool parse(const std::vector<uint8_t>& b, DiskFile& f) const {
        size_t o = 0;
        auto get = [&](void* d, size_t n) {
            if (o + n > b.size()) return false;
            std::memcpy(d, b.data() + o, n);
            o += n;
            return true;
        };
        uint64_t h[8];
        if (!get(h, sizeof h) || h[0] != 0x31304B5344453451ull || h[2] != print.size() || h[5] != 2 * nb || h[7] != PTS || h[3] > (uint64_t) mp || h[4] > h[3])
            return false;
        std::string s(h[2], 0);
        if (!get(&s[0], s.size()) || s != print) return false;
        f.seq = h[1], f.stamp = (int64_t) h[6];
        f.toks.resize(h[3]);
        if (!get(f.toks.data(), h[3] * 4)) return false;
        for (uint64_t i = 0; i < h[4]; ++i) {
            int q[4];
            if (!get(q, sizeof q)) return false;
            Image g;
            g.cell = q[0], g.n = q[1], g.nx = q[2], g.ny = q[3];
            f.geo.push_back(g);
        }
        for (int i = 0; i < PTS; ++i) {
            uint64_t q[5];
            if (!get(q, sizeof q)) return false;
            DiskFile::Pt p;
            p.uid = (long) q[0], p.npos = (int) q[1], p.prompt = q[2] != 0, p.sum[0] = q[3], p.sum[1] = q[4];
            if (p.uid && (p.npos < 1 || p.npos > (int) f.toks.size())) return false;
            f.pts.push_back(p);
        }
        for (size_t i = 0; i < 2 * nb; ++i) {
            uint64_t n;
            if (!get(&n, 8) || n > (uint64_t) (mp + BLK - 1) / BLK) return false;
            f.sums.emplace_back(n);
            if (!get(f.sums.back().data(), n * 8)) return false;
        }
        return true;
    }
    // the files a server before this one left: their conversations, on disk only, the last used the youngest. One with pictures is
    // not taken: a picture's cells are known by the request that sent it
    void scan(long* clock) {
        std::vector<std::shared_ptr<DiskFile>> v;
        int other = 0;
        if (DIR* d = ::opendir(dir.c_str())) {
            while (dirent* e = ::readdir(d)) {
                const std::string n = e->d_name;
                if (n.size() < 5 || n.substr(n.size() - 4) != ".q4c") continue;
                auto best = std::shared_ptr<DiskFile>();
                const std::string path = dir + "/" + n;
                const int fd = ::open(path.c_str(), O_RDWR);
                if (fd < 0) continue;
                for (int s = 0; s < 2; ++s) {
                    uint64_t l[2];
                    if (!rd(fd, (uint8_t*) l, 16, (size_t) s * hdr) || l[0] > hdr - 16 || l[0] < 64) continue;
                    std::vector<uint8_t> b(l[0]);
                    if (!rd(fd, b.data(), l[0], (size_t) s * hdr + 16) || disk_sum(b.data(), l[0]) != l[1]) continue;
                    auto f = std::make_shared<DiskFile>();
                    if (parse(b, *f) && (!best || f->seq > best->seq)) best = f;
                }
                if (!best) {
                    ::close(fd), ++other;
                    continue;
                }
                best->fd = fd, best->path = path, best->disk = blocks(fd);
                if (!best->geo.empty()) {
                    ::unlink(path.c_str());
                    continue;
                }
                v.push_back(best);
            }
            ::closedir(d);
        }
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a->stamp < b->stamp; });
        size_t n = 0;
        for (auto& f : v) {
            for (auto& q : f->pts)
                if (q.uid) {
                    q.uid = next_uid++;   // (the uids are this process's)
                    Parked p;
                    p.toks.assign(f->toks.begin(), f->toks.begin() + q.npos);
                    p.ram = false, p.file = f, p.pt = q.uid, p.prompt = q.prompt, p.used = ++*clock, p.t = disk_now();
                    park->push_back(std::move(p));
                    ++n;
                }
            files.push_back(f);
        }
        std::fprintf(stderr, "q4e: parked conversations on disk in %s: %zu files, %zu points, %.1f GB of %.0f", dir.c_str(), files.size(), n,
                     files_bytes() / 1e9, budget / 1e9);
        if (other) std::fprintf(stderr, " (%d files of another model or setup left alone)", other);
        std::fprintf(stderr, "\n");
    }
    static size_t blocks(int fd) {
        struct stat s;
        return ::fstat(fd, &s) ? 0 : (size_t) s.st_blocks * 512;
    }

    // ---- the thread
    // (mu held) the next one to write: what the engine waits for; the oldest in a pool more than half full; the oldest left unused
    Parked* next() {
        Parked* o = nullptr;
        for (Parked& p : *park)
            if (p.ram && !p.pin && !clean(p) && !p.stale) {
                if (p.id == want) return &p;
                if (!o || p.used < o->used) o = &p;
            }
        if (!o || readers) return nullptr;
        return *used > cap / 2 || disk_now() - o->t > idle_s ? o : nullptr;
    }
    void loop() {
        std::unique_lock<std::mutex> lk(mu);
        while (!quit) {
            Parked* p = broken ? nullptr : next();
            if (!p) {
                cv.wait_for(lk, std::chrono::seconds(1));
                continue;
            }
            const long id = p->id;
            p->wr = true;
            bool ok = false;
            try {
                ok = store(lk, id);
            } catch (const std::exception& e) {
                if (!lk.owns_lock()) lk.lock();
                std::fprintf(stderr, "q4e: parked conversations to disk: %s; off until the next start\n", e.what());
                broken = true;
            }
            if ((p = find(id))) {
                p->wr = false;
                if (!ok && !p->stale) p->t = disk_now() + 60;   // (not again at once)
            }
            if (want == id) want = 0;
            cv.notify_all();
        }
    }
    // (mu held) the budget: the files longest unused go, never one in use
    bool room(size_t need, const std::shared_ptr<DiskFile>& keep) {
        while (true) {
            struct statvfs s;
            const size_t fr = ::statvfs(dir.c_str(), &s) ? 0 : (size_t) s.f_bavail * s.f_frsize;
            if (files_bytes() + need <= budget && fr > need + ((size_t) 4 << 30)) return true;
            std::shared_ptr<DiskFile> o;
            for (auto& f : files)
                if (f != keep && !f->reading && !f->writing && (!o || f->stamp < o->stamp)) o = f;
            if (!o) return false;
            std::fprintf(stderr, "q4e: %s (%zu tokens) deleted: the disk's share is full\n", o->path.c_str(), o->toks.size());
            drop(o);
        }
    }
    // parked conversation id to its file (mu held on entry and return, not while it reads the pool's bytes' sums or writes)
    bool store(std::unique_lock<std::mutex>& lk, long id) {
        const double t0 = disk_now();
        Parked* p = find(id);
        const std::vector<int> toks = p->toks;
        const std::vector<Image> geo = p->geo;
        const bool prompt = p->prompt;
        const int n = (int) toks.size();
        const long mine = p->used;
        std::vector<std::shared_ptr<StatePt>> extra = p->extra;
        // the file that holds most of it already, when little of that file is lost (its tail past the shared start: at most a tenth)
        std::shared_ptr<DiskFile> f;
        int c = 0;
        for (auto& q : files) {
            if (q->bad || q->reading) continue;
            const int m = (int) std::min(q->toks.size(), toks.size());
            const int s = (int) (std::mismatch(toks.begin(), toks.begin() + m, q->toks.begin()).first - toks.begin());
            if (s > c && (s == n || (size_t) s * 10 >= q->toks.size() * 9) && same_geo(geo, q->geo, s)) f = q, c = s;
        }
        if (f && c == n && extra.empty())   // there already (it came back from the disk and is parked again): the point is the same
            for (const auto& t : f->pts)
                if (t.uid && t.npos == n) {
                    p->file = f, p->pt = t.uid;
                    f->stamp = (int64_t) std::time(nullptr);
                    return true;
                }
        // two branches of one conversation (a reply cut and sent again) share a file, and only one of them its last rows: the one
        // used last. The other is what the pool calls an older form: not written, first to go
        if (f && c < n && c < (int) f->toks.size()) {
            for (const Parked& q : *park)
                if (q.file == f && q.used > mine)
                    for (const auto& t : f->pts)
                        if (t.uid == q.pt && t.npos > c) {
                            p->stale = true;
                            return false;
                        }
            for (Parked& q : *park)
                if (q.file == f && q.ram)
                    for (const auto& t : f->pts)
                        if (t.uid == q.pt && t.npos > c) q.stale = true;
        }
        size_t need = 2 * st_bytes * (1 + extra.size());
        for (const BufSpec& b : sp) need += 2 * (b.fixed ? 0 : b.bytes(n) - b.bytes(c));
        if (need > budget || !room(need, f)) return false;
        const bool fresh = !f;
        if (fresh) {
            f = std::make_shared<DiskFile>();
            char nm[64];
            std::snprintf(nm, sizeof nm, "/%lld-%ld.q4c", (long long) std::time(nullptr), id);
            f->path = dir + nm;
            f->fd = ::open(f->path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
            if (f->fd < 0) throw std::runtime_error(f->path + ": " + std::strerror(errno));
            f->pts.resize(PTS), f->sums.resize(2 * nb);
            files.push_back(f);
        }
        f->writing = true;
        struct Done {
            std::unique_lock<std::mutex>& lk;
            DiskPark& d;
            std::shared_ptr<DiskFile> f;
            bool ok = false;
            ~Done() {
                if (!lk.owns_lock()) lk.lock();
                f->writing = false;
                if (!ok) d.drop(f);   // half written: no use
                d.cv.notify_all();
            }
        } done{lk, *this, f};
        // the points past the shared start are lost with their rows, and a place for the new one: a free one, else the shortest
        const bool keeps = c == n && c < (int) f->toks.size();   // nothing of the rows changes: only a point more
        bool cut = false;
        size_t slot = PTS;
        for (size_t i = 0; i < f->pts.size(); ++i)
            if (f->pts[i].uid && !keeps && f->pts[i].npos > c) lose(f, f->pts[i].uid), f->pts[i] = {}, cut = true;
        std::vector<size_t> xs;   // extra's places
        auto place = [&] {
            size_t q = PTS;
            for (size_t i = 0; i < f->pts.size(); ++i)
                if (!f->pts[i].uid && i != slot && std::find(xs.begin(), xs.end(), i) == xs.end()) return i;
            for (size_t i = 0; i < f->pts.size(); ++i)
                if (i != slot && f->pts[i].uid && (q == PTS || f->pts[i].npos < f->pts[q].npos)) q = i;
            lose(f, f->pts[q].uid), f->pts[q] = {}, cut = true;
            return q;
        };
        slot = place();
        if (extra.size() > PTS / 2) extra.erase(extra.begin(), extra.end() - PTS / 2);
        for (size_t i = 0; i < extra.size(); ++i) {
            const size_t q = place();
            xs.push_back(q);
        }
        const int old = (int) f->toks.size();
        lk.unlock();
        if (cut) write_header(*f);   // before anything of theirs is written over
        // the bytes: copied out of the pool a piece at a time under the lock (the pool may be compacted between two)
        DiskFile::Pt np;
        np.npos = n, np.prompt = prompt;
        size_t wrote = 0, dirty = 0;
        auto grab = [&](int cd, size_t off, uint8_t* d, size_t m) {
            std::unique_lock<std::mutex> g(mu);
            while (readers && !quit) cv.wait(g);   // the engine reads a conversation back: the disk is its
            const Parked* q = find(id);
            if (!q || !q->ram) throw std::runtime_error("the conversation being written left the pool");
            std::memcpy(d, q->h[cd] + off, m);
        };
        auto push = [&](const uint8_t* d, size_t m, size_t o) {
            wr(f->fd, d, m, o);
            wrote += m, dirty += m;
            if (dirty > ((size_t) 64 << 20)) {   // a little at a time to the disk, and out of the page cache
                sync_fd(f->fd);
                ::posix_fadvise(f->fd, 0, 0, POSIX_FADV_DONTNEED);
                dirty = 0;
            }
        };
        std::vector<uint8_t> b(st_bytes);
        std::vector<DiskFile::Pt> xp(extra.size());
        for (size_t i = 0; i < extra.size(); ++i) {
            xp[i].npos = (int) extra[i]->toks.size(), xp[i].prompt = true;
            for (int cd = 0; cd < 2; ++cd) {
                xp[i].sum[cd] = disk_sum(extra[i]->st[cd].data(), st_bytes);
                push(extra[i]->st[cd].data(), st_bytes, st_at(xs[i], cd));
            }
        }
        for (int cd = 0; cd < 2; ++cd) {
            size_t off = 0, so = 0;
            for (size_t i = 0; i < nb; ++i) {
                const size_t len = sp[i].bytes(n);
                if (sp[i].fixed) {
                    if (b.size() < so + len) b.resize(so + len);
                    grab(cd, off, b.data() + so, len);
                    so += len;
                }
                off += len;
            }
            np.sum[cd] = disk_sum(b.data(), st_bytes);
            push(b.data(), st_bytes, st_at(slot, cd));
            if (keeps) continue;   // its rows are the file's own
            off = 0;
            for (size_t i = 0; i < nb; ++i) {
                const size_t len = sp[i].bytes(n), bb = sp[i].bytes(BLK), bi = (size_t) cd * nb + i;
                if (!sp[i].fixed) {
                    std::vector<uint64_t>& s = f->sums[bi];
                    const size_t was = sp[i].bytes(old);
                    s.resize((len + bb - 1) / bb);
                    const size_t step = std::max<size_t>(1, ((size_t) 2 << 20) / bb) * bb;
                    if (b.size() < step) b.resize(step);
                    for (size_t o = 0; o < len; o += step) {
                        const size_t m = std::min(step, len - o);
                        grab(cd, off + o, b.data(), m);
                        for (size_t q = 0; q < m; q += bb) {
                            const size_t w = std::min(bb, m - q), k = (o + q) / bb;
                            const uint64_t x = disk_sum(b.data() + q, w);
                            const size_t had = o + q < was ? std::min(bb, was - o - q) : 0;   // the block's bytes in the file
                            if (had == w && s[k] == x) continue;                               // there already
                            push(b.data() + q, w, at[bi] + o + q);
                            s[k] = x;
                        }
                    }
                }
                off += len;
            }
        }
        sync_fd(f->fd);
        ::posix_fadvise(f->fd, 0, 0, POSIX_FADV_DONTNEED);
        lk.lock();
        if (!keeps) f->toks = toks, f->geo = geo;
        np.uid = next_uid++;
        f->pts[slot] = np;
        for (size_t i = 0; i < extra.size(); ++i) {
            xp[i].uid = next_uid++;
            f->pts[xs[i]] = xp[i];
            Parked q;
            q.toks = extra[i]->toks, q.geo = geo, q.ram = false, q.prompt = true, q.used = mine, q.t = disk_now(), q.file = f, q.pt = xp[i].uid;
            q.geo.erase(std::remove_if(q.geo.begin(), q.geo.end(), [&](const Image& g) { return g.cell >= xp[i].npos; }), q.geo.end());
            born.push_back(std::move(q));
        }
        f->stamp = (int64_t) std::time(nullptr);
        lk.unlock();
        write_header(*f);
        if (fresh) {   // the name itself on the disk
            const int d = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
            if (d >= 0) ::fsync(d), ::close(d);
        }
        lk.lock();
        f->disk = blocks(f->fd);
        p = find(id);
        if (p) p->file = f, p->pt = np.uid, p->extra.clear();
        done.ok = true;
        std::fprintf(stderr, "q4e: parked conversation of %d tokens%s to disk: %.0f MB written (%d shared) in %.1f s; %zu files, %.1f GB\n", n,
                     prompt ? " (its prompt)" : "", wrote / 1e6, c, disk_now() - t0, files.size(), files_bytes() / 1e9);
        return true;
    }
};
}  // namespace q4e
