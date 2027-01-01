#include "baby_table.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace baby {
namespace {
constexpr char MAGIC[9] = "BABYYOL1";
constexpr size_t VALUE_BYTES = 9, RECORD_BYTES = 10;

int image_square(int s, int k) {
    const int f = s % 8, r = s / 8;
    switch (k) {
        case 1: return 63 - s;                    // half turn
        case 2: return f * 8 + r;                 // across a1-h8
        case 3: return 63 - (f * 8 + r);          // across a8-h1
        default: return s;
    }
}
uint64_t mix(uint64_t x) {                        // splitmix64's finaliser
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
template <class T> void put(std::string& s, T v) { s.append(reinterpret_cast<const char*>(&v), sizeof v); }
template <class T> T get(const char*& p) { T v; std::memcpy(&v, p, sizeof v); p += sizeof v; return v; }
}   // namespace

uint64_t sym(uint64_t b, int k) {
    if (k == 0) return b;
    uint64_t r = 0;
    for (; b; b &= b - 1) r |= uint64_t(1) << image_square(std::countr_zero(b), k);
    return r;
}
Move sym(Move m, int k) { return Move(Square(image_square(m.from_sq(), k)), Square(image_square(m.to_sq(), k))); }

Image smallest(const Yolah& y) {
    Image best{};
    for (int k = 0; k < 4; k++) {
        const std::array<uint64_t, 3> bb{sym(y.bitboard(Yolah::BLACK), k), sym(y.bitboard(Yolah::WHITE), k), sym(y.empty_bitboard(), k)};
        if (k == 0 || bb < best.bb) best = {bb, k};
    }
    return best;
}
uint64_t key(const Image& i, int side) { return mix(mix(mix(i.bb[0]) ^ i.bb[1]) ^ i.bb[2]) ^ mix(uint64_t(side) + 1); }

void Table::save(const std::string& file) const {
    std::string s(MAGIC, 8);
    for (uint64_t b : {start.bitboard(Yolah::BLACK), start.bitboard(Yolah::WHITE), start.empty_bitboard()}) put(s, b);
    put(s, uint32_t(cut)); put(s, uint32_t(values.size())); put(s, uint32_t(records.size()));
    for (const Value& v : values) { put(s, v.key); put(s, v.black); }
    for (const Record& r : records) { put(s, r.key); put(s, r.move); }
    std::ofstream f(file, std::ios::binary);
    if (!f.write(s.data(), std::streamsize(s.size())).flush()) throw std::runtime_error("cannot write " + file);
}

void Table::load(const std::string& file) {
    std::ifstream f(file, std::ios::binary);
    const std::string s((std::istreambuf_iterator<char>(f)), {});
    const size_t head = 8 + 3 * 8 + 3 * 4;
    if (s.size() < head || std::memcmp(s.data(), MAGIC, 8)) throw std::runtime_error("not a Baby Yolah table: " + file);
    const char* p = s.data() + 8;
    const uint64_t b = get<uint64_t>(p), w = get<uint64_t>(p), h = get<uint64_t>(p);
    start.set_state(b, w, h, 0, 0, Yolah::BLACK);
    cut = int(get<uint32_t>(p));
    const size_t nv = get<uint32_t>(p), nr = get<uint32_t>(p);
    if (s.size() != head + nv * VALUE_BYTES + nr * RECORD_BYTES) throw std::runtime_error("a Baby Yolah table cut short: " + file);
    values.resize(nv);
    for (Value& v : values) { v.key = get<uint64_t>(p); v.black = get<int8_t>(p); }
    records.resize(nr);
    for (Record& r : records) { r.key = get<uint64_t>(p); r.move = get<uint16_t>(p); }
}

std::optional<Table::Answer> Table::answer(const Yolah& y) const {
    const Image i = smallest(y);
    const uint64_t k = key(i, y.current_player());
    const auto it = std::lower_bound(records.begin(), records.end(), k, [](const Record& r, uint64_t x) { return r.key < x; });
    if (it == records.end() || it->key != k) return std::nullopt;
    return Answer{sym(Move(Square(it->move & 63), Square(it->move >> 6 & 63)), i.k), it->move >> 12 & 1};
}

std::optional<int> Table::value(const Yolah& y) const {
    if (y.current_player() != Yolah::BLACK) return std::nullopt;
    const uint64_t k = key(smallest(y), Yolah::BLACK);
    for (const Value& v : values) if (v.key == k) return v.black;
    return std::nullopt;
}

}   // namespace baby
