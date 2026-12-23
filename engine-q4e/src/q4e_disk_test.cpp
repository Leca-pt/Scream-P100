// q4e_disk_test.cpp: q4e_disk.hpp on plain memory, no cards. Conversations that grow, branch and come back in random order, a small
// pool, restarts, damaged files, a full disk share; every byte that comes back is checked against what it must be.
//   g++ -std=c++17 -O2 -pthread engine-q4e/src/q4e_disk_test.cpp -o /tmp/dt && /tmp/dt /tmp/dt.d [rounds] [seed]
#include <random>

#include "q4e_disk.hpp"
using namespace q4e;

static const int MP = 20000;
static std::vector<BufSpec> spec() {
    std::vector<BufSpec> v;
    auto rows = [&](size_t a) { BufSpec b; b.per1 = a; v.push_back(b); };
    auto pool = [&](size_t a) { BufSpec b; b.per4 = a; v.push_back(b); };
    auto fix = [&](size_t a) { BufSpec b; b.fixed = a; v.push_back(b); };
    for (int l = 0; l < 4; ++l) {
        if (l % 2 == 0) rows(272), rows(272), rows(256), pool(256);
        fix(16384), fix(1000);
    }
    rows(272), rows(272), rows(256), pool(256);
    return v;
}
static uint64_t mix(uint64_t x) { return x ^= x >> 31, x *= 0x9E3779B97F4A7C15ull, x ^= x >> 29, x * 0xBF58476D1CE4E5B9ull; }
// what the engine would hold: a row's bytes from the tokens up to it, the states' from all of them
static void fill(const std::vector<BufSpec>& sp, const std::vector<int>& t, int card, std::vector<uint8_t>& out) {
    const int n = (int) t.size();
    std::vector<uint64_t> h((size_t) n + 1, 7);
    for (int i = 0; i < n; ++i) h[(size_t) i + 1] = mix(h[(size_t) i] + (uint64_t) t[(size_t) i] + 1);
    out.clear();
    for (size_t b = 0; b < sp.size(); ++b) {
        const size_t unit = sp[b].fixed ? sp[b].fixed : sp[b].per1 ? sp[b].per1 : sp[b].per4, cnt = sp[b].bytes(n) / unit;
        for (size_t r = 0; r < cnt; ++r) {
            const size_t at = sp[b].fixed ? (size_t) n : sp[b].per1 ? r + 1 : 4 * r + 4;
            uint64_t x = mix(h[at] + b * 131 + (uint64_t) card * 977 + (sp[b].fixed ? 5 : 0));
            for (size_t i = 0; i < unit; i += 8) {
                x = mix(x + i);
                const uint8_t* q = (const uint8_t*) &x;
                out.insert(out.end(), q, q + std::min<size_t>(8, unit - i));
            }
        }
    }
}
struct Sim {
    std::vector<BufSpec> sp = spec();
    size_t cap;
    std::vector<uint8_t> pool[2];
    std::vector<Parked> park;
    size_t used = 0;
    long clock = 0, ids = 0;
    std::unique_ptr<DiskPark> d;
    long back = 0, back_disk = 0, lost = 0, bad = 0, thrown = 0, older = 0;
    Sim(size_t c, const std::string& dir, size_t budget, const char* fp = "fp1") : cap(c), d(new DiskPark) {
        pool[0].resize(c), pool[1].resize(c);
        d->idle_s = 0.05;
        d->open(dir, budget, sp, MP, fp, &park, cap, &used, &clock);
    }
    size_t bytes(int n) { size_t b = 0; for (auto& s : sp) b += s.bytes(n); return b; }
    size_t fit(size_t b) {
        std::vector<std::pair<size_t, size_t>> u;
        for (auto& p : park) if (p.ram) u.push_back({p.off, p.off + p.bytes});
        std::sort(u.begin(), u.end());
        size_t at = 0;
        for (auto& r : u) { if (r.first >= at + b) return at; at = std::max(at, r.second); }
        return at + b <= cap ? at : SIZE_MAX;
    }
    void compact() {
        size_t at = 0;
        std::vector<Parked*> v;
        for (auto& p : park) if (p.ram) v.push_back(&p);
        std::sort(v.begin(), v.end(), [](Parked* a, Parked* b) { return a->off < b->off; });
        for (Parked* p : v) {
            for (int c = 0; c < 2; ++c) std::memmove(pool[c].data() + at, pool[c].data() + p->off, p->bytes), p->h[c] = pool[c].data() + at;
            p->off = at, at += p->bytes;
        }
    }
    void put(const std::vector<int>& t, bool prompt, int at = 0) {   // at: with the states after its first at tokens
        const size_t b = bytes((int) t.size());
        std::vector<uint8_t> x[2];
        for (int c = 0; c < 2; ++c) fill(sp, t, c, x[c]);
        std::unique_lock<std::mutex> lk(d->mu);
        d->purge(park);
        for (auto& p : park) if (p.ram && p.toks == t) { p.used = ++clock, p.t = disk_now(), p.stale = false; return; }
        size_t off;
        while ((off = fit(b)) == SIZE_MAX) {
            if (used + b <= cap) { compact(); continue; }
            Parked *o = nullptr, *cl = nullptr;
            for (auto& p : park) if (p.ram && !p.wr) {
                if (!o || p.used < o->used) o = &p;
                if (DiskPark::clean(p) && (!cl || p.used < cl->used)) cl = &p;
            }
            if (cl) { used -= cl->bytes, cl->bytes = 0, cl->ram = false; continue; }
            if (!o) { d->cv.wait(lk); continue; }
            const long id = o->id;
            if (!d->flush(lk, id)) {
                for (size_t i = 0; i < park.size(); ++i) if (park[i].id == id && park[i].ram && !park[i].wr) { ++(park[i].stale ? older : thrown), used -= park[i].bytes, park.erase(park.begin() + (long) i); break; }
            }
        }
        Parked p;
        p.toks = t, p.off = off, p.bytes = b, p.used = ++clock, p.prompt = prompt, p.id = ++ids, p.t = disk_now();
        for (int c = 0; c < 2; ++c) std::memcpy(p.h[c] = pool[c].data() + off, x[c].data(), b);
        if (at > 0 && at < (int) t.size()) {
            auto q = std::make_shared<StatePt>();
            q->toks.assign(t.begin(), t.begin() + at);
            for (int c = 0; c < 2; ++c) {
                std::vector<uint8_t> y;
                fill(sp, q->toks, c, y);
                size_t o = 0;
                for (auto& z : sp) { if (z.fixed) q->st[c].insert(q->st[c].end(), y.begin() + (long) o, y.begin() + (long) (o + z.fixed)); o += z.bytes(at); }
            }
            p.extra.push_back(q);
        }
        used += b;
        park.push_back(p);
        lk.unlock();
        d->cv.notify_all();
    }
    // the longest parked start of t back, checked; its length
    int get(const std::vector<int>& t) {
        int best = -1, len = 0;
        {
            std::lock_guard<std::mutex> g(d->mu);
            for (size_t i = 0; i < park.size(); ++i) {
                auto& q = park[i];
                if (q.dead || q.toks.size() > t.size() || ((int) q.toks.size() < len || ((int) q.toks.size() == len && !q.ram)) || !std::equal(q.toks.begin(), q.toks.end(), t.begin())) continue;
                best = (int) i, len = (int) q.toks.size();
            }
        }
        if (best < 0) return 0;
        Parked& p = park[(size_t) best];
        std::vector<uint8_t> want[2], got[2];
        for (int c = 0; c < 2; ++c) fill(sp, p.toks, c, want[c]), got[c].assign(want[c].size(), 0xEE);
        if (p.ram) {
            for (int c = 0; c < 2; ++c) std::memcpy(got[c].data(), p.h[c], p.bytes);
        } else {
            std::vector<size_t> o;
            size_t a = 0;
            for (auto& s : sp) o.push_back(a), a += s.bytes(len);
            if (!d->read(p, [&](int c, size_t b, size_t off, const uint8_t* q, size_t n) { std::memcpy(got[c].data() + o[b] + off, q, n); })) { ++lost; return -1; }
            ++back_disk;
        }
        ++back;
        for (int c = 0; c < 2; ++c) if (got[c] != want[c]) { ++bad; std::printf("WRONG BYTES: %d tokens, card %d, %s\n", len, c, p.ram ? "pool" : "disk"); }
        { std::lock_guard<std::mutex> g(d->mu); p.used = ++clock, p.t = disk_now(), p.stale = false; }
        return len;
    }
};
int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp/dt.d";
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 400;
    std::mt19937 r(argc > 3 ? (unsigned) std::atoi(argv[3]) : 1);
    if (std::system(("rm -rf '" + dir + "'").c_str())) return 2;
    std::vector<std::vector<int>> conv;
    long back = 0, disk = 0, lost = 0, bad = 0, thrown = 0, miss = 0, edits = 0;
    auto grow = [&](std::vector<int>& c, int n) { for (int i = 0; i < n && (int) c.size() < MP; ++i) c.push_back((int) (r() % 50000)); };
    const size_t one = [] { size_t b = 0; for (auto& s : spec()) b += s.bytes(MP); return b; }();
    for (int life = 0; life < 4; ++life) {   // four servers, one after the other
        Sim s(one * 3 / 2, dir, 2 * one * 60);
        for (int i = 0; i < rounds; ++i) {
            const int k = (int) (r() % 10);
            if (conv.size() < 8 || (k == 0 && conv.size() < 14)) { conv.emplace_back(); grow(conv.back(), 300 + (int) (r() % 9000)); s.put(conv.back(), true); continue; }
            std::vector<int>& c = conv[r() % conv.size()];
            if (k < 7) { if (s.get(c) == 0) ++miss; std::vector<int> p = c; grow(c, 50 + (int) (r() % 1500)); if (k < 3) s.put(c, true); const int at = (int) c.size(); grow(c, 20 + (int) (r() % 700)); s.put(c, false, k > 4 ? at : 0); if (k > 5) { std::vector<int> e(c.begin(), c.begin() + at); s.get(e), ++edits; } }
            else if (k == 7) { c.resize(c.size() * (size_t) (10 + r() % 90) / 100 + 1); grow(c, 400); s.put(c, false); }   // an edit
            else if (k == 8) { if (c.size() > 2) c.resize(c.size() - 1), grow(c, 60), s.put(c, false); }                      // a reply sent again
            else s.get(c);
            if (c.size() > (size_t) MP - 2500) c.clear(), grow(c, 500), s.put(c, false);
            if (r() % 6 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(r() % 60));
        }
        back += s.back, disk += s.back_disk, lost += s.lost, bad += s.bad, thrown += s.thrown;
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        s.d->stop();
    }
    std::printf("back %ld (%ld from disk), not readable %ld, thrown out %ld, not found %ld, prompts asked again %ld, WRONG %ld\n", back, disk, lost, thrown, miss, edits, bad);
    int fail = bad || lost || thrown || disk < 20;
    {   // another model's files are not taken, nor deleted
        Sim s(one * 3 / 2, dir, 2 * one * 60, "fp2");
        if (!s.park.empty()) fail = 1, std::printf("took another model's files\n");
    }
    {   // a byte changed in each file: never wrong bytes
        std::vector<std::string> fs;
        if (DIR* d = ::opendir(dir.c_str())) { while (dirent* e = ::readdir(d)) if (std::string(e->d_name).find(".q4c") != std::string::npos) fs.push_back(dir + "/" + e->d_name); ::closedir(d); }
        Sim s(one * 3 / 2, dir, 2 * one * 60);
        const size_t n0 = s.park.size();
        for (auto& f : fs) {
            const int fd = ::open(f.c_str(), O_RDWR);
            for (size_t b = 0; b < 2 * s.sp.size(); ++b)
                if (!s.sp[b % s.sp.size()].fixed) { uint8_t x; const off_t o = (off_t) s.d->rows_at(b) + 77; if (::pread(fd, &x, 1, o) == 1) x ^= 1, (void) !::pwrite(fd, &x, 1, o); }
            ::close(fd);
        }
        int refused = 0, took = 0;
        for (size_t i = 0; i < n0; ++i) { const std::vector<int> t = s.park[i].toks; const int g = s.get(t); refused += g < 0, took += g > 0; }
        std::printf("damaged: %zu files, %zu points: %d refused, %d taken, WRONG %ld\n", fs.size(), n0, refused, took, s.bad);
        if (s.bad || took || !refused) fail = 1;
    }
    {   // a small share of the disk: the oldest files go, what is left is right
        if (std::system(("rm -rf '" + dir + "'").c_str())) return 2;
        Sim s(one * 3 / 2, dir, 2 * one * 2);
        std::vector<std::vector<int>> v(12);
        for (auto& c : v) grow(c, 9000), s.put(c, false), std::this_thread::sleep_for(std::chrono::milliseconds(120));
        int have = 0;
        for (auto& c : v) have += s.get(c) > 0;
        std::printf("small share: %d of 12 there, %.0f MB of %.0f, WRONG %ld\n", have, s.d->files_bytes() / 1e6, 2 * one * 2 / 1e6, s.bad);
        if (s.bad || have < 3 || have == 12 || s.d->files_bytes() > 2 * one * 2 + (1 << 20)) fail = 1;
    }
    std::printf(fail ? "FAILED\n" : "all right\n");
    return fail;
}
