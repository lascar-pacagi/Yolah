// ════════════════════════════════════════════════════════════════════════════
//  YOLAH — the graphical application (SDL3)
// ════════════════════════════════════════════════════════════════════════════
//
//  One source file on purpose: everything the application does is here, in
//  sections. Each section starts with a tag: search for it (e.g. "@@AI") to
//  jump there. Resources (fonts, themes, sprites, the AI roster) live in
//  app/assets/; the engine and the AI players are the repository's sources
//  (game/, player/, nnue/), compiled by app/CMakeLists.txt.
//
//  Table of contents
//  ─────────────────
//   @@INCLUDES      SDL3, stb (images, fonts), the engine, the standard library
//   @@CONFIG        constants and paths (assets, repository, preferences)
//   @@UTIL          small tools: vectors, boxes, colours, easing, noise, files
//   @@ENGINE        a game in progress (Match): moves, passes, undo, scores
//   @@BABY          Baby Yolah: the 6 × 6 start, a ring of holes on the 8 × 8 board
//   @@AI            the AI roster (assets/ai_roster.json), AIs thinking in a
//                   background thread (AiAgent), the analysis engine that feeds
//                   the evaluation bar, the hint and the principal variation
//   @@DRAW          anti-aliased vector drawing with SDL_RenderGeometry
//                   (rounded boxes, circles, rings, gradients, soft shadows)
//   @@I18N          the language: French texts, English from assets/i18n/en.json
//   @@TEXT          text with stb_truetype (glyph atlases, UTF-8, wrapping)
//   @@THEME         board themes (assets/themes/*.json) and the procedural
//                   board textures (wood, marble, stone, neon, flat)
//   @@SPRITE        piece sprites (assets/sprites/sprites.json): stones,
//                   rings, emblems drawn by code, optional PNG replacements,
//                   PNG export
//   @@ART           pixel-art drawings of the workshop (assets/art): frames,
//                   animations, the nearest-pixel texture, 9-grid frames
//   @@FX            animations and effects (particles, floating text, ripples,
//                   confetti); the Effect interface is the hook for future
//                   effects
//   @@UI            immediate-mode widgets (buttons, toggles, segmented
//                   choices, panels, scrolling lists)
//   @@BOARD         the board: layout, drawing, piece animation, mouse input
//   @@COURSE        "Comprendre cette IA": the courses on the AIs (assets/courses),
//                   their animations, step by step, and their boards to change with
//                   the mouse (the labs); in two parts, before and after @@APP
//   @@APP           the application state, settings, scene switching
//   @@AUDIO         the sounds (assets/sounds), mixed in SDL's audio callback
//   @@SCENE_MENU    main menu
//   @@SCENE_SETUP   choice of the players (human or AI) and of the options
//   @@SCENE_GAME    a game: board, evaluation bar, players, moves, analysis
//   @@POWERS        the powers won in the campaign, one per game
//   @@EXPLOIT       the number a win against an AI is worth
//   @@THUNDER       the thunder trial and its armour
//   @@SCENE_THEMES  themes, the sprite of each player (picker over the sprite
//                   library), PNG export
//   @@SCENE_TUTORIAL learn to play: lessons on the board, each with a goal
//                   checked by code (reach a square, shut a piece in, win an
//                   endgame...), a small perfect solver for the endgames
//   @@PUZZLE        puzzles and levels: data, JSON files, validity, hole styles,
//                   the starting bonus, the verification ("Vérifier": the exact
//                   endgame solver in a thread, PuzzleCheck; doc/final_solver)
//   @@SCENE_CAMPAIGN the campaign: beat every AI in order at 2 s per move, six levels
//                   from White against 3 pieces shut in to Black without handicap; the
//                   player's armour (figurine fig_human_a1..6) and stars; the celebrations
//   @@SCENE_PUZZLES levels and puzzles to play (each solved puzzle unlocks the
//                   next), the level editor, the introduction card, the goal
//   @@SCENE_EDITOR  puzzle editor: paint the board, who starts, the player's
//                   side, the AI, the goal, the bonuses, theme, holes, sprites,
//                   background, "Vérifier" (its verdict under the board);
//                   shift + click in the list selects puzzles to delete together;
//                   shift + drag on the board moves anything (piece, target, decoration, hole, square),
//                   or shift + click on it then a click where it goes
//   @@SCENE_STUDIO  the workshop: pixel editor (tools, colours, frames, undo,
//                   import) and board editor (theme colours and drawings)
//   @@MAIN          the SDL callbacks: SDL_AppInit, SDL_AppEvent,
//                   SDL_AppIterate, SDL_AppQuit; screenshot mode
//
//  Command line (all optional):
//   --size WxH            window size
//   --screenshot FILE     render, save FILE (.bmp) and quit (tests, docs)
//   --fixed-dt            every frame advances the clock by 1/60 s (with --frames N: the picture at N/60 s)
//   --frames N            frames rendered before the screenshot (default 30)
//   --scene NAME          menu, setup, game, themes, tutorial, puzzles, editor, studio
//   --scene setup         (--params ID: the settings box of that AI open)
//   --lesson N            lesson of the tutorial scene (0 = the first)
//   --pick ID             themes scene: open the sprite picker of player ID
//   --level ID            puzzles scene: the puzzles of a level
//   --ptab N              puzzles scene: 0 play, 1 edit the levels
//   --puzzle ID           play a puzzle (--no-intro: skip its introduction)
//   --keylog              print the keyboard's events (keys, typed text) on stderr
//   --scene studio        the workshop (--tab 1: the boards; --art ID: open a drawing)
//   --black ID --white ID players of the game scene (human or an AI id)
//   --plies N             random moves played before the game scene starts
//   --moves "a1a2 h1f3"   moves played when the game scene starts, listed in its panel
//   --hint                show the hint (game scene)
//   --tab N               tab of the game scene (0 moves, 1 analysis, 2 AI)
//   --mouse X,Y           the mouse at that point (to show a hover)
//   --time N              time per move: index in 0,5 s, 1 s, 2 s, 5 s
//   --theme ID            board theme
//   --lang fr|en          language of the interface
//   --pieces SET          a set of pieces for this run
//   --course ID           the course of an AI open (--course-anim NAME: at that animation;
//                         --anim-time T: started T seconds in; --scroll N: N pixels down)
//   --edit ID             editor scene: that puzzle open
//   --verbose             let the AI players print to the terminal
//   --export-puzzle ID --out FILE   write the puzzle's export file (puzzle_export) and quit
//   --import-puzzle FILE  import a puzzle file (puzzle_import) and quit
//   --export-level ID --out FILE.zip   write a level and its puzzles (level_export) and quit
//   --import-level FILE.zip   import a level (level_import) and quit
//   --verify-puzzle ID|FILE.json   the editor's "Vérifier" without a window: print the verdict and quit
//   --browse export|import|image  the file browser open (over any --scene)
// ════════════════════════════════════════════════════════════════════════════

// ─── @@INCLUDES ─────────────────────────────────────────────────────────────
// SDL_MAIN_USE_CALLBACKS: instead of writing main() and a loop, the program
// gives SDL four functions (see @@MAIN); SDL owns the loop. This is the
// recommended structure in SDL3 and works the same on every platform.
#define SDL_MAIN_USE_CALLBACKS 1
#ifdef __linux__
#include <malloc.h>
#endif
#ifdef __APPLE__
#include <copyfile.h>
#endif
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG    // the formats of the file browser; not GIF (its decoder has known flaws: CVE-2026-5185)
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_TGA
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#define STB_TRUETYPE_IMPLEMENTATION
#include "stb_truetype.h"

#include "game.h"
#include "magic.h"
#include "zobrist.h"
#include "player.h"
#include "minmax_nnue_dev_player.h"
#include "policy_player.h"
#ifdef ENABLE_ONNX
#include "openvino.h"
#include "resnet_onnx.h"
#endif
#include "target_rules.h"
#include "solver_player.h"
#include "endgame_solver.h"
#include "heuristic.h"

#include <algorithm>
#include <numeric>
#include <deque>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <unordered_set>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <variant>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace yapp {

// ─── @@CONFIG ───────────────────────────────────────────────────────────────
// The layout is designed for a 1600 × 900 window and scaled to the real size
// (App::s, the scale factor): every length below is in "design pixels".
constexpr float DESIGN_W = 1600.0f;
constexpr float DESIGN_H = 900.0f;
constexpr const char* APP_NAME = "Yolah";
constexpr const char* APP_VERSION = "1.0";

#ifndef YOLAH_APP_ASSETS
#define YOLAH_APP_ASSETS "assets"
#endif
#ifndef YOLAH_APP_ROOT
#define YOLAH_APP_ROOT ".."
#endif

struct Paths {
    fs::path assets;   // app/assets: fonts, themes, sprites, ai_roster.json
    fs::path root;     // the repository: config/, models/, nnue/ (the AI weights)
    fs::path prefs;    // per-user folder (SDL_GetPrefPath): settings.json
};
Paths g_paths;

// The application writes into its assets (puzzles, levels, themes, drawings, sprites), which a
// packaged application must not do: it would break its signature, and its folder may be
// read-only. It works on a copy in the user's folder, made at the first launch (instantly on
// APFS: clones) and updated when the package changes, except the files modified since.
// `package`: the folder holding assets/ and BUILD_ID. Empty if the copy failed.
fs::path user_assets(const fs::path& package, const fs::path& prefs) {
    auto text = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(f), {});
    };
    const fs::path from = package / "assets", to = prefs / "assets", stamp = prefs / "assets.build";
    const std::string build = text(package / "BUILD_ID");
    std::error_code ec;
    const bool installed = fs::exists(stamp, ec);
    if (installed && text(stamp) == build && fs::exists(to / "ai_roster.json", ec)) return to;
    const fs::file_time_type since = installed ? fs::last_write_time(stamp, ec) : fs::file_time_type::max();
    try {
        for (const auto& e : fs::recursive_directory_iterator(from)) {
            const fs::path dst = to / e.path().lexically_relative(from);
            if (e.is_directory()) { fs::create_directories(dst); continue; }
            if (fs::exists(dst) && fs::last_write_time(dst) > since) continue;   // the user's version
            fs::path tmp = dst;
            tmp += ".tmp";
            fs::create_directories(dst.parent_path());
            fs::remove(tmp);
#ifdef __APPLE__
            if (copyfile(e.path().c_str(), tmp.c_str(), nullptr, COPYFILE_CLONE) != 0)
                throw std::runtime_error("cannot copy " + e.path().string());
#else
            fs::copy_file(e.path(), tmp);
#endif
            fs::permissions(tmp, fs::perms::owner_write, fs::perm_options::add);
            fs::rename(tmp, dst);
        }
        std::ofstream f(stamp, std::ios::binary);
        f << build;
        f.close();
        if (!f) throw std::runtime_error("cannot write " + stamp.string());
    } catch (const std::exception& e) {
        SDL_Log("assets: %s", e.what());
        return {};
    }
    return to;
}

// Packaged (app/package_macos.sh): assets/, config/, models/ and nnue/ are next to the
// executable (SDL_GetBasePath: Contents/Resources in a macOS bundle). Otherwise the paths
// given at compile time, those of the repository; assets/ alone may be next to the executable.
void init_paths() {
    const char* base = SDL_GetBasePath();
    const fs::path exe = base ? fs::path(base) : fs::path(".");
    if (char* pref = SDL_GetPrefPath("Yolah", "YolahApp")) {
        g_paths.prefs = pref;
        SDL_free(pref);
    } else {
        g_paths.prefs = ".";
    }
    const bool assets_here = fs::exists(exe / "assets" / "ai_roster.json");
    const bool packaged = assets_here && fs::exists(exe / "BUILD_ID");
    g_paths.root = packaged ? exe : fs::weakly_canonical(fs::path(YOLAH_APP_ROOT));
    g_paths.assets = assets_here ? exe / "assets" : fs::path(YOLAH_APP_ASSETS);
    if (packaged)
        if (fs::path mine = user_assets(exe, g_paths.prefs); !mine.empty()) g_paths.assets = mine;
}

// ─── @@UTIL ─────────────────────────────────────────────────────────────────
struct V2 {
    float x = 0, y = 0;
};
inline V2 operator+(V2 a, V2 b) { return {a.x + b.x, a.y + b.y}; }
inline V2 operator-(V2 a, V2 b) { return {a.x - b.x, a.y - b.y}; }
inline V2 operator*(V2 a, float k) { return {a.x * k, a.y * k}; }
inline float dot(V2 a, V2 b) { return a.x * b.x + a.y * b.y; }
inline float length(V2 a) { return std::sqrt(dot(a, a)); }
inline V2 normalized(V2 a) {
    float l = length(a);
    return l > 1e-6f ? a * (1.0f / l) : V2{0, 0};
}
inline V2 perp(V2 a) { return {-a.y, a.x}; }

// An axis-aligned box (x, y: top-left corner).
struct Box {
    float x = 0, y = 0, w = 0, h = 0;
    bool contains(V2 p) const { return p.x >= x && p.x < x + w && p.y >= y && p.y < y + h; }
    V2 center() const { return {x + w * 0.5f, y + h * 0.5f}; }
    Box inset(float d) const { return {x + d, y + d, w - 2 * d, h - 2 * d}; }
    Box inset(float dx, float dy) const { return {x + dx, y + dy, w - 2 * dx, h - 2 * dy}; }
    float right() const { return x + w; }
    float bottom() const { return y + h; }
    SDL_FRect frect() const { return {x, y, w, h}; }
};

struct Rgba {
    uint8_t r = 0, g = 0, b = 0, a = 255;
};
constexpr Rgba hex(uint32_t rgb, uint8_t a = 255) {
    return {uint8_t(rgb >> 16), uint8_t(rgb >> 8), uint8_t(rgb), a};
}
inline float clamp01(float t) { return t < 0 ? 0 : (t > 1 ? 1 : t); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline Rgba mix(Rgba a, Rgba b, float t) {
    t = clamp01(t);
    return {uint8_t(lerpf(a.r, b.r, t) + 0.5f), uint8_t(lerpf(a.g, b.g, t) + 0.5f),
            uint8_t(lerpf(a.b, b.b, t) + 0.5f), uint8_t(lerpf(a.a, b.a, t) + 0.5f)};
}
inline Rgba with_alpha(Rgba c, float k) { return {c.r, c.g, c.b, uint8_t(clamp01(k * c.a / 255.0f) * 255.0f + 0.5f)}; }
// k > 0: towards white, k < 0: towards black.
inline Rgba shade(Rgba c, float k) {
    return k >= 0 ? mix(c, Rgba{255, 255, 255, c.a}, k) : mix(c, Rgba{0, 0, 0, c.a}, -k);
}
inline SDL_FColor fcolor(Rgba c) { return {c.r / 255.0f, c.g / 255.0f, c.b / 255.0f, c.a / 255.0f}; }

// "#rrggbb" or "#rrggbbaa" (themes and sprites files).
Rgba parse_color(const std::string& s, Rgba fallback = {255, 0, 255, 255}) {
    if (s.size() != 7 && s.size() != 9) return fallback;
    if (s[0] != '#') return fallback;
    uint32_t v = 0;
    for (size_t i = 1; i < s.size(); i++) {
        char c = s[i];
        int d = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
        if (d < 0) return fallback;
        v = v * 16 + d;
    }
    if (s.size() == 7) return hex(v);
    return {uint8_t(v >> 24), uint8_t(v >> 16), uint8_t(v >> 8), uint8_t(v)};
}
std::string color_string(Rgba c) {
    char buf[16];
    if (c.a == 255) std::snprintf(buf, sizeof buf, "#%02x%02x%02x", c.r, c.g, c.b);
    else std::snprintf(buf, sizeof buf, "#%02x%02x%02x%02x", c.r, c.g, c.b, c.a);
    return buf;
}

// Easing curves: t in [0, 1] → [0, 1], for animations.
inline float ease_out_cubic(float t) { t = clamp01(t); return 1 - std::pow(1 - t, 3.0f); }
inline float ease_in_out_cubic(float t) {
    t = clamp01(t);
    return t < 0.5f ? 4 * t * t * t : 1 - std::pow(-2 * t + 2, 3.0f) / 2;
}
inline float ease_out_back(float t) {
    t = clamp01(t);
    const float c1 = 1.70158f, c3 = c1 + 1;
    return 1 + c3 * std::pow(t - 1, 3.0f) + c1 * std::pow(t - 1, 2.0f);
}
inline float smoothstep(float a, float b, float x) {
    float t = clamp01((x - a) / (b - a));
    return t * t * (3 - 2 * t);
}

// Seconds since SDL started (SDL_GetTicksNS: nanoseconds).
inline double now_seconds() { return SDL_GetTicksNS() * 1e-9; }

// The language (@@I18N): declared here, before strf, which translates its format.
namespace i18n {
inline std::string lang = "fr";                               // "fr" or "en" (Settings::lang)
inline std::unordered_map<std::string, std::string> en;       // French → English (assets/i18n/en.json)
}  // namespace i18n

// The text in the current language (the French text when no translation).
inline std::string tr(const std::string& fr) {
    if (i18n::lang == "fr") return fr;
    auto it = i18n::en.find(fr);
    return it == i18n::en.end() ? fr : it->second;
}
// tr, then each "{}" replaced by the next argument.
template <class... A>
std::string trf(const std::string& fr, const A&... args) {
    std::string s = tr(fr);
    std::vector<std::string> v;
    (v.push_back([](const auto& x) {
        if constexpr (std::is_arithmetic_v<std::decay_t<decltype(x)>>) return std::to_string(x);
        else return std::string(x);
    }(args)), ...);
    std::string out;
    size_t k = 0;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '{' && i + 1 < s.size() && s[i + 1] == '}' && k < v.size()) { out += v[k++]; i++; }
        else out += s[i];
    }
    return out;
}

// printf into a std::string; the format is translated first (tr): the
// English of "%d coups" is "%d moves", same conversions in the same order.
std::string strf(const char* format0, ...) {
    std::string format = tr(format0);
    char buf[1024];
    va_list args;
    va_start(args, format0);
    std::vsnprintf(buf, sizeof buf, format.c_str(), args);
    va_end(args);
    return buf;
}

// A file name from a title: lower case letters, digits and '_'.
std::string slug(const std::string& name) {
    // The accented letters of French (UTF-8, 2 bytes) → their plain letter
    // ("Le grand écart" → le_grand_ecart, not le_grand_cart).
    static const std::vector<std::pair<std::string, std::string>> accents = {
        {"\xC3\xA0", "a"}, {"\xC3\xA2", "a"}, {"\xC3\xA4", "a"}, {"\xC3\xA7", "c"}, {"\xC3\xA8", "e"}, {"\xC3\xA9", "e"},
        {"\xC3\xAA", "e"}, {"\xC3\xAB", "e"}, {"\xC3\xAE", "i"}, {"\xC3\xAF", "i"}, {"\xC3\xB4", "o"}, {"\xC3\xB6", "o"},
        {"\xC3\xB9", "u"}, {"\xC3\xBB", "u"}, {"\xC3\xBC", "u"}, {"\xC3\x80", "a"}, {"\xC3\x82", "a"}, {"\xC3\x87", "c"},
        {"\xC3\x88", "e"}, {"\xC3\x89", "e"}, {"\xC3\x8A", "e"}, {"\xC3\x8E", "i"}, {"\xC3\x94", "o"}, {"\xC3\x99", "u"},
        {"\xC3\x9B", "u"}, {"\xC5\x93", "oe"}, {"\xC5\x92", "oe"}, {"\xC3\xA6", "ae"}, {"\xC3\x86", "ae"}};
    std::string plain;
    for (size_t i = 0; i < name.size();) {
        bool done = false;
        for (auto& [u, r] : accents)
            if (name.compare(i, u.size(), u) == 0) { plain += r; i += u.size(); done = true; break; }
        if (!done) plain += name[i++];
    }
    std::string out;
    for (unsigned char c : plain) {
        if (std::isalnum(c)) out += char(std::tolower(c));
        else if ((c == ' ' || c == '-' || c == '_') && !out.empty() && out.back() != '_') out += '_';
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out.empty() ? "puzzle" : out;
}
std::optional<std::string> read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return std::nullopt;
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
// Through a temporary file renamed over the old one: an interrupted write never leaves a
// truncated file.
bool write_file(const fs::path& p, const std::string& data) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    fs::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary);
        if (!f) return false;
        f << data;
        f.close();
        if (!f) { fs::remove(tmp, ec); return false; }
    }
    fs::rename(tmp, p, ec);
    if (ec) { fs::remove(tmp, ec); return false; }
    return true;
}
json load_json(const fs::path& p) {
    auto text = read_file(p);
    if (!text) return json();
    try {
        return json::parse(*text, nullptr, true, true);   // comments allowed
    } catch (const std::exception& e) {
        SDL_Log("JSON error in %s: %s", p.string().c_str(), e.what());
        return json();
    }
}
std::string jstr(const json& j, const char* key, const std::string& def = "") {
    return j.is_object() && j.contains(key) && j[key].is_string() ? j[key].get<std::string>() : def;
}
bool jbool(const json& j, const char* key, bool def) {
    return j.is_object() && j.contains(key) && j[key].is_boolean() ? j[key].get<bool>() : def;
}
float jnum(const json& j, const char* key, float def) {
    return j.is_object() && j.contains(key) && j[key].is_number() ? j[key].get<float>() : def;
}
// The images read from files that may come from someone else (a puzzle received, an image
// dropped on the window): a side of 8192 pixels at most, 32 million pixels in all, checked
// before decoding (a few kilobytes of PNG can hold gigabytes of pixels).
bool image_size_ok(int w, int h) { return w > 0 && h > 0 && w <= 8192 && h <= 8192 && int64_t(w) * h <= 32'000'000; }
// The pixels (RGBA; stbi_image_free), nullptr if the file cannot be read or is too large.
unsigned char* load_image(const fs::path& p, int& w, int& h) {
    int n;
    if (!stbi_info(p.string().c_str(), &w, &h, &n) || !image_size_ok(w, h)) return nullptr;
    return stbi_load(p.string().c_str(), &w, &h, &n, 4);
}
// A file name alone (no folder, no "..", no drive): what a puzzle or a theme may name.
bool plain_file_name(const std::string& s) {
    return !s.empty() && s[0] != '.' && s.find_first_of("/\\:") == std::string::npos;
}
Rgba jcolor(const json& j, const char* key, Rgba def) {
    return j.is_object() && j.contains(key) && j[key].is_string() ? parse_color(j[key].get<std::string>(), def) : def;
}

// Value noise and fractal noise (fbm), for the procedural board textures.
inline float hash2(int x, int y, uint32_t seed) {
    uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u + seed * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return float((h ^ (h >> 16)) & 0xffffff) / float(0xffffff);
}
inline float value_noise(float x, float y, uint32_t seed) {
    int xi = int(std::floor(x)), yi = int(std::floor(y));
    float fx = x - xi, fy = y - yi;
    float u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
    float a = hash2(xi, yi, seed), b = hash2(xi + 1, yi, seed);
    float c = hash2(xi, yi + 1, seed), d = hash2(xi + 1, yi + 1, seed);
    return lerpf(lerpf(a, b, u), lerpf(c, d, u), v);
}
inline float fbm(float x, float y, uint32_t seed, int octaves = 4) {
    float sum = 0, amp = 0.5f, norm = 0;
    for (int i = 0; i < octaves; i++) {
        sum += amp * value_noise(x, y, seed + i * 17);
        norm += amp;
        x *= 2.03f;
        y *= 2.03f;
        amp *= 0.5f;
    }
    return sum / norm;
}

// ─── @@ENGINE ───────────────────────────────────────────────────────────────
// The rules are those of the engine (game/game.h): 8 × 8 board, 4 pieces per
// side, a piece moves like a chess queen over free squares, the square it
// leaves becomes a hole, every move scores 1 point; a side that cannot move
// passes (Move::none); the game ends when neither side can move; the higher
// score wins. Squares: 0 = a1 … 63 = h8 (file = s % 8, rank = s / 8).
constexpr int BLACK = Yolah::BLACK, WHITE = Yolah::WHITE;

inline int sq_file(int s) { return s & 7; }
inline int sq_rank(int s) { return s >> 3; }
// The board shown (@@BABY): Baby Yolah shows its 6 × 6 alone, named a1-f6 like a board of
// its own (square b2 of the engine is "a1"); set by scene_game, 0 everywhere else.
int g_view_lo = 0;
std::string sq_name(int s) { return {char('a' + sq_file(s) - g_view_lo), char('1' + sq_rank(s) - g_view_lo)}; }
std::string move_name(Move m) {
    if (m == Move::none()) return tr("passe");
    return sq_name(m.from_sq()) + "\xE2\x86\x92" + sq_name(m.to_sq());   // "e4→f3"
}
const char* side_name(int side) {
    if (i18n::lang == "en") return side == BLACK ? "Black" : "White";
    return side == BLACK ? "Noirs" : "Blancs";
}

// Legal moves of the side to move ({Move::none()} when it must pass). walls: a target
// puzzle's (game/target_rules.h; nullptr: none), which some moves cannot land on or cross.
std::vector<Move> legal_moves(const Yolah& y, const TargetRules* walls = nullptr) {
    Yolah::MoveList ml;
    if (walls) walls->moves(y, ml);
    else y.moves(ml);
    return {ml.begin(), ml.end()};
}
bool must_pass(const Yolah& y, const TargetRules* walls = nullptr) {
    auto v = legal_moves(y, walls);
    return v.size() == 1 && v[0] == Move::none();
}
bool is_legal(const Yolah& y, Move m, const TargetRules* walls = nullptr) {
    for (Move x : legal_moves(y, walls))
        if (x == m) return true;
    return false;
}

// A game in progress: the start position (any position, for the puzzles),
// the moves played, the current position.
class Match {
public:
    Yolah start, pos;
    std::vector<Move> history;
    const TargetRules* walls = nullptr;   // a target puzzle's walls (nullptr: none): the end of the game follows them

    // A game stopped before its end (a puzzle whose outcome is settled: PuzzleOutcome).
    bool stopped = false;
    void reset(const Yolah& s = Yolah()) {
        start = pos = s;
        history.clear();
        stopped = false;
    }
    void play(Move m) {
        pos.play(m);
        history.push_back(m);
    }
    bool undo() {
        stopped = false;
        if (history.empty()) return false;
        pos.undo(history.back());
        history.pop_back();
        return true;
    }
    bool over() const { return stopped || (walls ? walls->over(pos) : pos.game_over()); }
    int to_move() const { return pos.current_player(); }
    int score(int side) const {
        auto [b, w] = pos.score();
        return side == BLACK ? b : w;
    }
    // BLACK, WHITE, or -1 for a draw.
    int winner() const {
        int b = score(BLACK), w = score(WHITE);
        return b > w ? BLACK : (w > b ? WHITE : -1);
    }
    // The side that played history[i].
    int side_of(size_t i) const { return (start.nb_plies() + i) % 2 == 0 ? BLACK : WHITE; }
    // Whether side has already passed (a blocked side stays blocked: holes never fill).
    bool has_passed(int side) const {
        for (size_t i = 0; i < history.size(); i++)
            if (history[i] == Move::none() && side_of(i) == side) return true;
        return false;
    }
};

// A handicap (new-game screen, campaign): n pieces (0..3) of a side shut in its
// corner, a1 for Black and a8 for White, the free squares around them made holes
// (holes score nothing): those pieces never move. The side keeps its other pieces
// on their starting squares (Black a1 d5 e4 h8, White a8 e5 d4 h1), the central
// one (e4, d4) to the last. Black still moves first, the scores start at 0.
// bonus_black, bonus_white: points each side starts with (a finer handicap: in the
// dev's games, 64 % end within one point; Black +1 scores 85 %, +2 92.5 % at equal strength).
//   n = 3 for Black:   3  # # . .      pieces a1 a2 b1 (d5 and h8 moved there),
//                      2  B # # .      holes a3 b2 b3 c1 c2, e4 the only free piece
//                      1  B B # .
//                         a b c d
Yolah handicap_position(int black_n, int white_n, int bonus_black = 0, int bonus_white = 0) {
    static const char* const PIECES[2][4] = {{"a1 d5 e4 h8", "a1 d5 e4 h8", "a1 a2 e4 h8", "a1 a2 b1 e4"},
                                             {"a8 e5 d4 h1", "a8 e5 d4 h1", "a8 a7 d4 h1", "a8 a7 b8 d4"}};
    static const char* const HOLES[2][4] = {{"", "a2 b1 b2", "a3 b1 b2 b3", "a3 b2 b3 c1 c2"},
                                            {"", "a7 b8 b7", "a6 b8 b7 b6", "a6 b7 b6 c8 c7"}};
    auto bits = [](const char* list) {
        uint64_t b = 0;
        for (const char* c = list; c[0] && c[1]; c += c[2] ? 3 : 2) b |= uint64_t(1) << ((c[1] - '1') * 8 + (c[0] - 'a'));
        return b;
    };
    const int n[2] = {std::clamp(black_n, 0, 3), std::clamp(white_n, 0, 3)};
    Yolah y;
    if (n[0] == 0 && n[1] == 0 && bonus_black == 0 && bonus_white == 0) return y;
    y.set_state(bits(PIECES[0][n[0]]), bits(PIECES[1][n[1]]), bits(HOLES[0][n[0]]) | bits(HOLES[1][n[1]]),
                uint16_t(std::max(0, bonus_black)), uint16_t(std::max(0, bonus_white)), 0);
    return y;
}

// ─── @@BABY: Baby Yolah ──────────────────────────────────────────────────────
// Baby Yolah: Yolah on 6 × 6, the 8 × 8 board
// with a ring of holes around b2-g7 and the start reproduced inside it: Black b2 g7 e4 d5,
// White b7 g2 d4 e5, 28 free squares (test/sixsix_solve_main.cpp, being solved on the
// cluster). Chosen in the new-game screen ("Plateau"): no handicap (its corners are in the
// ring), no power, no Exploit (its points are to be decided).
constexpr uint64_t BABY_RING = 0xff818181818181ffULL;   // files a, h and ranks 1, 8
Yolah baby_position(int bonus_black = 0, int bonus_white = 0) {
    auto sq = [](const char* c) { return uint64_t(1) << ((c[1] - '1') * 8 + (c[0] - 'a')); };
    Yolah y;
    y.set_state(sq("b2") | sq("g7") | sq("e4") | sq("d5"), sq("b7") | sq("g2") | sq("d4") | sq("e5"), BABY_RING,
                uint16_t(std::max(0, bonus_black)), uint16_t(std::max(0, bonus_white)), 0);
    return y;
}
// A game started on the Baby Yolah board (its start: the ring all holes).
bool is_baby(const Yolah& start) { return (start.empty_bitboard() & BABY_RING) == BABY_RING; }

// ─── @@AI ───────────────────────────────────────────────────────────────────
// assets/ai_roster.json lists the AIs, weakest first: an id, a name, an
// indicative Elo, a sprite, the engine configuration (a .cfg of config/, the
// same files as the tournaments) and optional overrides of that
// configuration ("overrides"; "torch overrides" with YOLAH_APP_TORCH,
// "onnx overrides" with ENABLE_ONNX when their .onnx weights are there, and a GPU: on the
// processor, the ResNet's own backend is faster).
// Relative weight paths: "../x" is relative to config/ (the convention of the
// .cfg files), anything else to the repository.
// An AI setting the player can change before a game (the "Régler" box of the
// new-game screen): a key of the engine configuration ("nb threads", "tt
// size", ...) or of the application ("time factor", "random moves"), and the
// values offered. def: the value without a setting (the roster's).
struct AiParam {
    std::string key, label, help, unit;
    bool app = false;                 // "time factor" / "random moves": not an engine key
    std::vector<json> values;
    json def;
    std::string value_text(const json& v) const {
        if (key == "time factor") return strf("\xC3\x97 %g", v.get<double>());
        if (key == "random moves") return strf("%d %%", int(std::lround(v.get<double>() * 100)));
        if (v.is_boolean()) return tr(v.get<bool>() ? "oui" : "non");
        if (v.is_number()) {   // French: the singular below 2 ("1 demi-coup", "2 demi-coups")
            const double x = v.get<double>();
            std::string u = unit;
            if (std::abs(x) < 2 && u.size() > 1 && u.back() == 's') u.pop_back();
            return strf("%g", x) + (u.empty() ? "" : " " + tr(u));
        }
        return v.is_string() ? v.get<std::string>() : v.dump();
    }
};

struct AiSpec {
    std::string id, name, family, sprite, description, config_file;
    int elo = 0;
    json elo_by;              // "elo by depth": {"3": …, "4": …} (Minimax basique: no clock, the depth decides)
    double time_factor = 1;   // × the time per move chosen in the application
    double random_moves = 0;  // probability of a random legal move instead of a search
    json config;          // the engine configuration, overrides applied, paths absolute
    bool available = false;
    std::string reason;   // why it is not available
    std::vector<AiParam> params;   // what the player may set (AiParam)
    bool threads_set = false;      // "nb threads" chosen by the player: not capped
    bool puzzles_only = false;     // "puzzles only": an opponent of the puzzles, not offered for a game (the exact solver)
    bool no_search = false;        // "no search": plays at once (the intuitive player), no "time factor" setting
    bool baby_only = false;        // "baby only": offered on the Baby Yolah board only (its perfect player), no settings
};

int hardware_threads() { return std::max(2u, std::thread::hardware_concurrency()); }

// The Elo shown for an AI with the player's settings: for an AI rated per depth
// (Minimax basique), the one of the chosen depth, else the roster's.
int shown_elo(const AiSpec& ai, const json& opts) {
    if (ai.elo_by.is_object()) {
        json d = opts.is_object() && opts.contains("depth") ? opts["depth"] : (ai.config.is_object() ? ai.config.value("depth", json()) : json());
        if (d.is_number()) {
            const std::string k = std::to_string(d.get<int>());
            if (ai.elo_by.contains(k) && ai.elo_by[k].is_number()) return ai.elo_by[k].get<int>();
        }
    }
    return ai.elo;
}
// What the interface says of an AI's strength: "Elo ≈ N", or, for the exact
// solver of the puzzles, "jeu parfait" (it proves its moves: no rating).
std::string elo_label(const AiSpec& ai, const json& opts) {
    if (ai.puzzles_only || ai.baby_only) return tr("jeu parfait");
    return strf("Elo \xE2\x89\x88 %d", shown_elo(ai, opts));
}

// The roster's "params" of an AI, then the two settings every AI but the random
// one has (time factor, random moves). A default missing from the values is
// added to them, in order.
void load_params(AiSpec& s, const json& e) {
    const int hw = hardware_threads();
    auto add = [&](AiParam p) {
        if (p.def.is_null()) return;
        bool found = false;
        for (auto& v : p.values)   // numbers read as float (jnum): the nearest value
            if (v == p.def || (v.is_number() && p.def.is_number() && std::abs(v.get<double>() - p.def.get<double>()) < 1e-6 * std::max(1.0, std::abs(v.get<double>())))) {
                p.def = v;
                found = true;
            }
        if (!found) {
            p.values.push_back(p.def);
            if (p.def.is_number())
                std::sort(p.values.begin(), p.values.end(), [](const json& x, const json& y) { return x.get<double>() < y.get<double>(); });
        }
        s.params.push_back(p);
    };
    if (e.contains("params") && e["params"].is_array())
        for (const json& q : e["params"]) {
            AiParam p;
            p.key = jstr(q, "key");
            p.label = jstr(q, "label", p.key);
            p.help = jstr(q, "help");
            p.unit = jstr(q, "unit");
            if (p.key.empty() || !s.config.contains(p.key)) continue;   // not a key of this engine
            p.def = s.config[p.key];
            if (q.contains("values") && q["values"].is_array()) p.values = q["values"].get<std::vector<json>>();
            else if (jstr(q, "values") == "threads") {   // 1 .. the cores of this computer
                for (int n : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128})
                    if (n <= hw) p.values.push_back(n);
                if (p.values.back() != hw) p.values.push_back(hw);
                if (p.def.is_number()) p.def = std::max(1, std::min(p.def.get<int>(), hw - 2));   // what game_config gives
            } else if (p.def.is_boolean()) p.values = {false, true};
            if (p.def.is_number() && p.key == "nb threads" && p.def.get<int>() > hw) p.def = hw;
            add(p);
        }
    if (s.id == "random" || s.baby_only) return;
    if (!s.no_search) {
        AiParam t;
        t.key = "time factor";
        t.label = "Temps de r\xC3\xA9" "flexion";
        t.help = "multiplie le temps par coup choisi pour la partie";
        t.app = true;
        t.values = {0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0};
        t.def = s.time_factor;
        add(t);
    }
    AiParam r;
    r.key = "random moves";
    r.label = "Coups au hasard";
    r.help = "part des coups jou\xC3\xA9s au hasard au lieu de r\xC3\xA9" "fl\xC3\xA9" "chir";
    r.app = true;
    r.values = {0.0, 0.05, 0.1, 0.2, 0.3, 0.5};
    r.def = s.random_moves;
    add(r);
}

// An AI with the player's settings (Settings::ai_options[id]): values that are
// not among those offered are ignored.
AiSpec with_options(const AiSpec& base, const json& opts) {
    AiSpec s = base;
    if (!opts.is_object()) return s;
    for (const AiParam& p : base.params) {
        if (!opts.contains(p.key)) continue;
        const json& v = opts[p.key];
        if (std::find(p.values.begin(), p.values.end(), v) == p.values.end()) continue;
        if (p.key == "time factor") s.time_factor = v.get<double>();
        else if (p.key == "random moves") s.random_moves = v.get<double>();
        else {
            s.config[p.key] = v;
            if (p.key == "nb threads") s.threads_set = true;
        }
    }
    return s;
}

fs::path resolve_engine_path(const std::string& p) {
    fs::path path(p);
    if (path.is_absolute()) return path;
    if (p.rfind("../", 0) == 0) return fs::weakly_canonical(g_paths.root / "config" / path);
    return fs::weakly_canonical(g_paths.root / path);
}

std::vector<AiSpec> load_roster(const fs::path& file) {
    std::vector<AiSpec> list;
    json j = load_json(file);
    if (!j.is_object() || !j.contains("ais")) {
        SDL_Log("no AI roster in %s", file.string().c_str());
        return list;
    }
    for (const json& e : j["ais"]) {
        AiSpec s;
        s.id = jstr(e, "id");
        s.name = jstr(e, "name", s.id);
        s.family = jstr(e, "family");
        s.sprite = jstr(e, "sprite", "default");
        s.config_file = jstr(e, "config");
        s.elo = int(jnum(e, "elo", 0));
        if (e.contains("elo by depth") && e["elo by depth"].is_object()) s.elo_by = e["elo by depth"];
        s.time_factor = jnum(e, "time factor", 1);
        s.random_moves = jnum(e, "random moves", 0);
        s.puzzles_only = jbool(e, "puzzles only", false);
        s.no_search = jbool(e, "no search", false);
        s.baby_only = jbool(e, "baby only", false);
        s.config = load_json(g_paths.root / "config" / s.config_file);
        if (!s.config.is_object()) {
            s.reason = tr("configuration introuvable : config/") + s.config_file;
            list.push_back(s);
            continue;
        }
        auto apply = [&](const char* key) {
            if (e.contains(key) && e[key].is_object())
                for (auto& [k, v] : e[key].items()) s.config[k] = v;
        };
        apply("overrides");
        // A player built on another one (SolverPlayer's "fallback"): that configuration,
        // read from its file and embedded, with its network path resolved like the others.
        if (s.config.contains("fallback") && s.config["fallback"].is_string()) {
            json f = load_json(g_paths.root / "config" / s.config["fallback"].get<std::string>());
            if (f.is_object()) {
                if (f.contains("weights") && f["weights"].is_string()) f["weights"] = resolve_engine_path(f["weights"].get<std::string>()).string();
                if (e.contains("fallback overrides") && e["fallback overrides"].is_object())
                    for (auto& [k, v] : e["fallback overrides"].items()) f[k] = v;
                s.config["fallback"] = f;
            } else s.config.erase("fallback");
        }
#ifdef YOLAH_APP_TORCH
        apply("torch overrides");
#else
        bool onnx = false;
#ifdef ENABLE_ONNX
        // Without its .onnx file: the CPU backend and its .bin, as before.
        if (e.contains("onnx overrides") && e["onnx overrides"].is_object()
            && (jbool(e, "torch only", false) || (fs::exists(resolve_engine_path(jstr(e["onnx overrides"], "weights"))) && nn::onnx_gpu()))) {
            apply("onnx overrides");
            onnx = true;
        }
#endif
        if (!onnx && jbool(e, "torch only", false)) {   // a network the CPU backend cannot run (the from-to policy head)
            s.reason = tr("demande une version de l'application avec ONNX Runtime ou libtorch (GPU)");
            list.push_back(s);
            continue;
        }
#endif
        s.description = jstr(e, "description", jstr(s.config, "description"));
        s.available = true;
        load_params(s, e);
        if (s.config.contains("weights") && s.config["weights"].is_string()) {
            fs::path w = resolve_engine_path(s.config["weights"].get<std::string>());
            s.config["weights"] = w.string();
            if (!fs::exists(w)) {
                s.available = false;
                s.reason = tr("réseau introuvable : ") + w.string() + (e.contains("missing hint") ? "\n" + jstr(e, "missing hint") : "");
            }
        }
        list.push_back(s);
    }
    return list;
}

// The configuration for one game: time per move, threads capped to leave
// cores to the interface and to the analysis.
json game_config(const AiSpec& s, double seconds) {
    json c = s.config;
    if (c.contains("microseconds")) c["microseconds"] = std::max<uint64_t>(1000, uint64_t(seconds * s.time_factor * 1e6));
    const int hw = hardware_threads();
    if (c.contains("nb threads") && c["nb threads"].is_number() && !s.threads_set)
        c["nb threads"] = std::max(1, std::min(c["nb threads"].get<int>(), hw - 2));
    c["verbose"] = false;
    return c;
}

// Threads that are no longer wanted (a game abandoned while an AI thinks):
// they are not killed (a search cannot be interrupted safely), they finish in
// the background and are joined here, at the latest when the application quits.
struct Graveyard {
    std::vector<std::pair<std::shared_ptr<std::atomic<bool>>, std::thread>> threads;
    void bury(std::shared_ptr<std::atomic<bool>> done, std::thread t) {
        if (t.joinable()) threads.emplace_back(std::move(done), std::move(t));
    }
    void reap() {
        for (size_t i = 0; i < threads.size();) {
            if (threads[i].first->load()) {
                threads[i].second.join();
                threads.erase(threads.begin() + i);
            } else {
                i++;
            }
        }
    }
    void join_all() {
        for (auto& [d, t] : threads) t.join();
        threads.clear();
    }
};
Graveyard g_graveyard;

// An AI that thinks in a background thread, so that the window stays
// responsive. The engine player (Player::create, player/player.cpp) is created
// by the first search (loading a network takes time) and is only used by one
// thread at a time (the mutex of Shared).
class AiAgent {
public:
    // random_moves: probability of playing a random legal move (weaker AIs).
    // The engine players are kept from one game to the next (a pool, by configuration):
    // a network is loaded and warmed up once a session, not at every game (on the GPU,
    // the first load also starts CUDA: a second, during which WSL's display stalls).
    explicit AiAgent(json cfg, double random_moves = 0) : sh_(take(std::move(cfg))), random_moves_(random_moves) {}
    ~AiAgent() {
        cancel();
        if (ins_) g_graveyard.bury(ins_->done, std::move(ins_thread_));
        give_back(sh_);
    }
    // Creates the player of this configuration in the background and keeps it in the
    // pool (the campaign's next opponent, during the end-of-game card): its game then
    // starts without the load. Nothing if one is already pooled.
    // Frees the pooled players (at quit, after the search threads are joined: a static
    // destroyed after main would free its GPU tensors once CUDA is shut down, and abort).
    static void clear_pool() { pool().clear(); }
    static void preload(const json& cfg) {
        const std::string key = cfg.dump();
        for (auto& p : pool())
            if (p->cfg.dump() == key) return;
        auto sh = std::make_shared<Shared>();
        sh->cfg = cfg;
        give_back(sh);
        auto done = std::make_shared<std::atomic<bool>>(false);
        g_graveyard.bury(done, std::thread([sh, done] {
            {
                std::lock_guard lock(sh->m);   // a game that takes it meanwhile waits for the end of the load
                try {
                    if (!sh->player) {
                        sh->player = Player::create(sh->cfg);
                        { std::lock_guard il(sh->info_m); sh->info = sh->player->info(); }
                    }
                } catch (const std::exception&) {}   // the game will try again (and say why)
            }
            done->store(true);
        }));
    }

    // dead, keys: the goal "all"'s flags and the goal Keys's key pieces of the game
    // (TargetsTaken::dead, keys), for the exact solver.
    void think(const Yolah& pos, uint64_t token, uint8_t dead = 0, KeyState keys = {}) {
        cancel();
        auto job = std::make_shared<Job>();
        job->token = token;
        job_ = job;
        auto sh = sh_;
        const bool random = random_moves_ > 0 && std::uniform_real_distribution<double>(0, 1)(rng_) < random_moves_;
        const uint32_t seed = rng_();
        thread_ = std::thread([sh, job, pos, random, seed, dead, keys] {
            std::lock_guard lock(sh->m);
            if (random) {   // a random move, after a short pause (as if it thought)
                auto mv = legal_moves(pos);
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                job->move = mv[seed % mv.size()];
                job->seconds = 0.3;
                job->done->store(true);
                return;
            }
            try {
                if (!sh->player) {
                    sh->player = Player::create(sh->cfg);
                    { std::lock_guard il(sh->info_m); sh->info = sh->player->info(); }
                }
                if (auto* sp = dynamic_cast<SolverPlayer*>(sh->player.get())) sp->set_state(dead, keys);
                const double t0 = now_seconds();
                // running: the player cancel() may ask to stop; a cancel that came before is
                // seen here (play() clears the player's stop flag when it starts)
                sh->running = sh->player.get();
                if (!job->cancelled->load()) job->move = sh->player->play(pos);
                sh->running = nullptr;
                job->seconds = now_seconds() - t0;
            } catch (const std::exception& e) {
                job->error = e.what();
            }
            job->done->store(true);
        });
    }
    // The move of the search started with `token`, once it is finished.
    bool poll(uint64_t token, Move& move, double& seconds, std::string& error) {
        if (!job_ || job_->token != token || !job_->done->load()) return false;
        if (thread_.joinable()) thread_.join();
        move = job_->move;
        seconds = job_->seconds;
        error = job_->error;
        job_.reset();
        return true;
    }
    bool thinking(uint64_t token) const { return job_ && job_->token == token; }
    bool thinking() const { return job_ != nullptr; }
    // Abandons the current search: every player is asked to stop (Player::request_stop: it
    // returns its best move so far, ignored), and the thread goes to the graveyard, which
    // joins it once it has ended, a fraction of a second later.
    void cancel() {
        if (!job_) return;
        job_->cancelled->store(true);
        if (Player* p = sh_->running.load()) p->request_stop();
        g_graveyard.bury(job_->done, std::move(thread_));
        job_.reset();
    }
    std::string info() const { std::lock_guard il(sh_->info_m); return sh_->info; }

    // What the network of the intuitive player sees in `pos` (PolicyPlayer::insight), computed
    // in the background on the same player (the same mutex as its searches: the network is
    // loaded once). request_insight starts it unless the one of this token (with the map if
    // asked) is under way or done; insight() gives it once done (nullptr before; an empty
    // one if the player is not a PolicyPlayer).
    void request_insight(const Yolah& pos, uint64_t token, bool map) {
        if (ins_ && ins_->token == token && (ins_->map || !map)) return;
        if (ins_) g_graveyard.bury(ins_->done, std::move(ins_thread_));
        auto job = std::make_shared<InsightJob>();
        job->token = token;
        job->map = map;
        ins_ = job;
        auto sh = sh_;
        ins_thread_ = std::thread([sh, job, pos, map] {
            std::lock_guard lock(sh->m);
            try {
                if (!sh->player) {
                    sh->player = Player::create(sh->cfg);
                    { std::lock_guard il(sh->info_m); sh->info = sh->player->info(); }
                }
                if (auto* pp = dynamic_cast<PolicyPlayer*>(sh->player.get())) job->in = pp->insight(pos, map);
            } catch (const std::exception&) {}
            job->done->store(true);
        });
    }
    const PolicyPlayer::Insight* insight(uint64_t token) {
        if (!ins_ || ins_->token != token || !ins_->done->load()) return nullptr;
        if (ins_thread_.joinable()) ins_thread_.join();
        return &ins_->in;
    }

private:
    struct InsightJob {
        std::shared_ptr<std::atomic<bool>> done = std::make_shared<std::atomic<bool>>(false);
        uint64_t token = 0;
        bool map = false;
        PolicyPlayer::Insight in;
    };
    std::shared_ptr<InsightJob> ins_;
    std::thread ins_thread_;
    struct Shared {
        std::mutex m;
        json cfg;
        std::unique_ptr<Player> player;
        std::mutex info_m;   // info: written by the worker, read by the interface
        std::string info;
        std::atomic<Player*> running{nullptr};   // the player in play() (cancel asks it to stop)
    };
    struct Job {
        std::shared_ptr<std::atomic<bool>> done = std::make_shared<std::atomic<bool>>(false);
        std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
        uint64_t token = 0;
        Move move = Move::none();
        double seconds = 0;
        std::string error;
    };
    std::shared_ptr<Shared> sh_;
    std::shared_ptr<Job> job_;
    std::thread thread_;
    double random_moves_ = 0;
    std::mt19937 rng_{std::random_device{}()};
    // The pool: players not in a game, the oldest first (at most POOL_MAX: the networks
    // and the transposition tables take memory). Main thread only.
    static constexpr size_t POOL_MAX = 6;
    static std::vector<std::shared_ptr<Shared>>& pool() { static std::vector<std::shared_ptr<Shared>> p; return p; }
    static std::shared_ptr<Shared> take(json cfg) {
        const std::string key = cfg.dump();
        auto& p = pool();
        for (size_t i = 0; i < p.size(); i++)
            if (p[i]->cfg.dump() == key) {
                auto sh = p[i];
                p.erase(p.begin() + long(i));
                return sh;
            }
        auto sh = std::make_shared<Shared>();
        sh->cfg = std::move(cfg);
        return sh;
    }
    static void give_back(std::shared_ptr<Shared> sh) {
        if (!sh) return;
        auto& p = pool();
        p.push_back(std::move(sh));
        if (p.size() > POOL_MAX) p.erase(p.begin());   // the oldest goes (freed when its last search ends)
    }
};

// The analysis engine: the dev minimax player searches the current position
// in the background, in short slices (each slice restarts the iterative
// deepening, the transposition table makes it cheap), and publishes after each
// slice its value, its depth, its best move and its principal variation. It
// feeds the evaluation bar, the hint and the analysis tab, for every game,
// whatever the players are.
// Values: from the side to move in the engine, here from Black's point of view;
// |v| < WIN: tanh of the network × WIN (an expected result in [−1, 1]);
// |v| > WIN: a proven result, WIN + the final score difference.
constexpr int EVAL_WIN = heuristic::MAX_VALUE;   // = MinMaxNNUE_DevPlayer::WIN

class Analyzer {
public:
    struct Snapshot {
        uint64_t token = 0;
        bool valid = false;      // at least one slice finished
        bool running = false;
        int value = 0;           // Black's point of view
        int depth = 0;
        Move best = Move::none();
        std::vector<Move> pv;
        uint64_t nodes = 0;
        double seconds = 0;
        std::string error;
    };

    ~Analyzer() { stop(); }
    void configure(json cfg) {
        stop();
        st_ = std::make_shared<State>();
        st_->cfg = std::move(cfg);
    }
    bool configured() const { return st_ != nullptr; }

    void analyse(const Yolah& pos, uint64_t token, double budget) {
        if (!st_) return;
        stop();
        st_->stop.store(false);
        {
            std::lock_guard lock(st_->snap_m);
            st_->snap = Snapshot{};
            st_->snap.token = token;
            st_->snap.running = true;
        }
        auto st = st_;
        thread_ = std::thread([st, pos, token, budget] {
            std::lock_guard lock(st->m);
            try {
                if (!st->dev.load()) {
                    st->player = Player::create(st->cfg);
                    st->dev = dynamic_cast<MinMaxNNUE_DevPlayer*>(st->player.get());
                    if (!st->dev.load()) throw std::runtime_error("the analysis engine must be a MinMaxNNUE_DevPlayer");
                }
                const double t0 = now_seconds();
                const int sign = pos.current_player() == BLACK ? 1 : -1;
                uint64_t nodes = 0;
                while (!st->stop.load() && now_seconds() - t0 < budget && !pos.game_over()) {
                    auto r = st->dev.load()->search(pos, 64, 120000);
                    if (st->stop.load()) break;
                    nodes += r.nb_nodes;
                    Snapshot s;
                    s.token = token;
                    s.valid = true;
                    s.running = true;
                    s.value = sign * int(r.value);
                    s.depth = r.depth;
                    s.best = r.move;
                    s.pv = st->dev.load()->principal_variation(pos, 16);
                    if (s.pv.empty() && r.move != Move::none()) s.pv.push_back(r.move);
                    s.nodes = nodes;
                    s.seconds = now_seconds() - t0;
                    {
                        std::lock_guard l2(st->snap_m);
                        st->snap = s;
                    }
                    if ((std::abs(int(r.value)) > EVAL_WIN && r.depth >= 8) || r.depth >= 63) break;   // proven, or searched to the end
                }
            } catch (const std::exception& e) {
                std::lock_guard l2(st->snap_m);
                st->snap.error = e.what();
            }
            std::lock_guard l2(st->snap_m);
            st->snap.running = false;
        });
    }
    void stop() {
        if (!st_) return;
        st_->stop.store(true);
        if (auto* dev = st_->dev.load()) dev->stop_flag()->store(true);
        if (thread_.joinable()) thread_.join();
    }
    Snapshot snapshot() const {
        if (!st_) return {};
        std::lock_guard lock(st_->snap_m);
        return st_->snap;
    }

private:
    struct State {
        std::mutex m, snap_m;
        json cfg;
        std::unique_ptr<Player> player;
        std::atomic<MinMaxNNUE_DevPlayer*> dev{nullptr};
        std::atomic<bool> stop{false};
        Snapshot snap;
    };
    std::shared_ptr<State> st_;
    std::thread thread_;
};

// Black's share of the evaluation bar, in [0, 1].
float eval_share(int value) {
    if (value > EVAL_WIN) return 1;
    if (value < -EVAL_WIN) return 0;
    return clamp01(0.5f + 0.5f * float(value) / EVAL_WIN);
}
// "62 %", "Gain +3"...: the text of a value for the side it favours.
std::string eval_text(int value) {
    if (std::abs(value) > EVAL_WIN) return strf("Gain +%d", std::abs(value) - EVAL_WIN);
    float p = eval_share(value);
    return strf("%d %%", int(std::round(100 * std::max(p, 1 - p))));
}

// ─── @@DRAW ─────────────────────────────────────────────────────────────────
// SDL_RenderGeometry draws triangles whose vertices carry a colour: enough
// for every shape of the interface, at any size, with gradients for free.
// Anti-aliasing: around each filled shape, a thin "fringe" of triangles goes
// from the shape's colour to transparent (1 pixel); a wide fringe makes a soft
// shadow. Shapes are "fans": a centre and a closed outline (convex or
// star-shaped around the centre).
namespace draw {

SDL_Renderer* R = nullptr;   // set by the App at start

void fan(V2 c, Rgba cc, const std::vector<V2>& ring, const std::vector<Rgba>& cols, float feather = 1.0f) {
    const int n = int(ring.size());
    if (n < 3) return;
    std::vector<SDL_Vertex> v;
    std::vector<int> idx;
    v.reserve(2 * n + 1);
    idx.reserve(9 * n);
    v.push_back({{c.x, c.y}, fcolor(cc), {0, 0}});
    for (int i = 0; i < n; i++) v.push_back({{ring[i].x, ring[i].y}, fcolor(cols[i]), {0, 0}});
    for (int i = 0; i < n; i++) {
        idx.push_back(0);
        idx.push_back(1 + i);
        idx.push_back(1 + (i + 1) % n);
    }
    if (feather > 0) {
        // Outward normal of each outline vertex (mean of its two edges).
        for (int i = 0; i < n; i++) {
            V2 a = ring[(i + n - 1) % n], b = ring[i], d = ring[(i + 1) % n];
            V2 n1 = normalized(perp(b - a)), n2 = normalized(perp(d - b));
            V2 nm = normalized(n1 + n2);
            if (dot(nm, b - c) < 0) nm = nm * -1.0f;
            V2 o = b + nm * feather;
            Rgba t = cols[i];
            t.a = 0;
            v.push_back({{o.x, o.y}, fcolor(t), {0, 0}});
        }
        for (int i = 0; i < n; i++) {
            int a = 1 + i, b = 1 + (i + 1) % n, ao = 1 + n + i, bo = 1 + n + (i + 1) % n;
            idx.insert(idx.end(), {a, b, bo, a, bo, ao});
        }
    }
    SDL_RenderGeometry(R, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
}

std::vector<V2> round_box_outline(Box b, float r, int seg = 0) {   // seg 0: from the radius
    r = std::max(0.0f, std::min(r, std::min(b.w, b.h) * 0.5f));
    std::vector<V2> pts;
    if (seg <= 0) seg = std::clamp(int(r * 0.6f), 2, 18);
    const V2 corners[4] = {{b.x + b.w - r, b.y + r}, {b.x + b.w - r, b.y + b.h - r}, {b.x + r, b.y + b.h - r}, {b.x + r, b.y + r}};
    for (int c = 0; c < 4; c++) {
        float a0 = -float(M_PI) / 2 + c * float(M_PI) / 2;
        for (int i = 0; i <= seg; i++) {
            float a = a0 + float(M_PI) / 2 * i / seg;
            pts.push_back({corners[c].x + r * std::cos(a), corners[c].y + r * std::sin(a)});
        }
    }
    return pts;
}

// A rounded box, with a vertical gradient (top → bottom).
void round_box(Box b, float r, Rgba top, Rgba bottom, float feather = 1.0f) {
    if (b.w <= 0 || b.h <= 0) return;
    auto pts = round_box_outline(b, r);
    std::vector<Rgba> cols(pts.size());
    for (size_t i = 0; i < pts.size(); i++) cols[i] = mix(top, bottom, (pts[i].y - b.y) / b.h);
    fan(b.center(), mix(top, bottom, 0.5f), pts, cols, feather);
}
void round_box(Box b, float r, Rgba c) { round_box(b, r, c, c); }

// A soft shadow under a rounded box: the box shrunk by blur / 2, with a fringe
// of `blur` pixels.
void shadow(Box b, float r, float blur, Rgba c) {
    Box in = b.inset(blur * 0.5f);
    auto pts = round_box_outline(in, std::max(0.0f, r - blur * 0.5f));
    std::vector<Rgba> cols(pts.size(), c);
    fan(in.center(), c, pts, cols, blur);
}

// A rounded outline (frame) of thickness t, drawn as a ring of quads.
void round_frame(Box b, float r, float t, Rgba c) {
    // Both outlines with the same number of points (a smaller inner radius gave
    // fewer, and the frame was silently not drawn).
    const float ro = std::max(0.0f, std::min(r, std::min(b.w, b.h) * 0.5f));
    const int seg = std::clamp(int(ro * 0.6f), 2, 18);
    auto outer = round_box_outline(b, r, seg);
    auto inner = round_box_outline(b.inset(t), std::max(0.0f, r - t), seg);
    if (outer.size() != inner.size()) return;
    const int n = int(outer.size());
    std::vector<SDL_Vertex> v;
    std::vector<int> idx;
    for (int i = 0; i < n; i++) v.push_back({{outer[i].x, outer[i].y}, fcolor(c), {0, 0}});
    for (int i = 0; i < n; i++) v.push_back({{inner[i].x, inner[i].y}, fcolor(c), {0, 0}});
    for (int i = 0; i < n; i++) {
        int a = i, b2 = (i + 1) % n, ai = n + i, bi = n + (i + 1) % n;
        idx.insert(idx.end(), {a, b2, bi, a, bi, ai});
    }
    SDL_RenderGeometry(R, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
}

std::vector<V2> circle_outline(V2 c, float r, int seg = 0) {
    if (seg <= 0) seg = std::clamp(int(r * 0.9f), 12, 96);
    std::vector<V2> pts(seg);
    for (int i = 0; i < seg; i++) {
        float a = 2 * float(M_PI) * i / seg;
        pts[i] = {c.x + r * std::cos(a), c.y + r * std::sin(a)};
    }
    return pts;
}
// A disc; inner != outer: radial gradient from the centre.
void circle(V2 c, float r, Rgba inner, Rgba outer, float feather = 1.0f) {
    if (r <= 0) return;
    auto pts = circle_outline(c, r);
    std::vector<Rgba> cols(pts.size(), outer);
    fan(c, inner, pts, cols, feather);
}
void circle(V2 c, float r, Rgba col, float feather = 1.0f) { circle(c, r, col, col, feather); }
// A radial gradient centred elsewhere than the disc (light coming from a side).
void circle_lit(V2 c, float r, V2 light, Rgba inner, Rgba outer) {
    auto pts = circle_outline(c, r);
    std::vector<Rgba> cols(pts.size());
    for (size_t i = 0; i < pts.size(); i++) cols[i] = mix(inner, outer, 0.55f + 0.45f * length(pts[i] - light) / (2 * r));
    fan(light, inner, pts, cols, 1.0f);
}

// A ring (annulus) of outer radius r and thickness t, with an AA fringe on
// both sides; top/bottom: vertical gradient.
void ring(V2 c, float r, float t, Rgba top, Rgba bottom) {
    const int seg = std::clamp(int(r * 0.9f), 16, 128);
    std::vector<SDL_Vertex> v;
    std::vector<int> idx;
    auto col = [&](float y, float a_mul) {
        Rgba k = mix(top, bottom, (y - (c.y - r)) / (2 * r));
        return fcolor(with_alpha(k, a_mul));
    };
    const float rs[4] = {r + 0.8f, r, r - t, r - t - 0.8f};
    const float al[4] = {0, 1, 1, 0};
    for (int i = 0; i < seg; i++) {
        float a = 2 * float(M_PI) * i / seg;
        for (int k = 0; k < 4; k++) {
            float x = c.x + rs[k] * std::cos(a), y = c.y + rs[k] * std::sin(a);
            v.push_back({{x, y}, col(y, al[k]), {0, 0}});
        }
    }
    for (int i = 0; i < seg; i++) {
        int j = (i + 1) % seg;
        for (int k = 0; k < 3; k++) {
            int a = i * 4 + k, b = j * 4 + k, a2 = i * 4 + k + 1, b2 = j * 4 + k + 1;
            idx.insert(idx.end(), {a, b, b2, a, b2, a2});
        }
    }
    SDL_RenderGeometry(R, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
}
void ring(V2 c, float r, float t, Rgba col) { ring(c, r, t, col, col); }

// A convex polygon (or star-shaped around its centroid).
void poly(const std::vector<V2>& pts, Rgba col, float feather = 1.0f) {
    if (pts.size() < 3) return;
    V2 c{0, 0};
    for (V2 p : pts) c = c + p;
    c = c * (1.0f / pts.size());
    std::vector<Rgba> cols(pts.size(), col);
    fan(c, col, pts, cols, feather);
}
void poly_around(V2 c, const std::vector<V2>& pts, Rgba col, float feather = 1.0f) {
    std::vector<Rgba> cols(pts.size(), col);
    fan(c, col, pts, cols, feather);
}
// A thick segment with round-ish ends (a quad with an AA fringe).
void line(V2 a, V2 b, float w, Rgba col) {
    V2 d = normalized(b - a), n = perp(d) * (w * 0.5f);
    poly({a + n, b + n, b - n, a - n}, col);
}
// Many small shapes in ONE SDL_RenderGeometry call: the celebrations draw thousands of
// sparks and confetti, and a call per shape made the app stall at a grand victory.
struct Batch {
    std::vector<SDL_Vertex> v;
    std::vector<int> idx;
    // a quad a b c d (in order around it): a and b in colour ca, c and d in cb
    void quad(V2 a, V2 b, V2 c, V2 d, Rgba ca, Rgba cb) {
        const int i = int(v.size());
        for (auto [p, k] : {std::pair{a, ca}, {b, ca}, {c, cb}, {d, cb}}) v.push_back({{p.x, p.y}, fcolor(k), {0, 0}});
        for (int j : {0, 1, 2, 0, 2, 3}) idx.push_back(i + j);
    }
    void quad(V2 a, V2 b, V2 c, V2 d, Rgba col) { quad(a, b, c, d, col, col); }
    // a segment of width w fading from transparent at a to col at b
    void streak(V2 a, V2 b, float w, Rgba col) {
        V2 n = perp(normalized(b - a)) * (w * 0.5f);
        quad(a + n, a - n, b - n, b + n, with_alpha(col, 0), col);
    }
    void dot(V2 c, float r, Rgba col) { quad(c + V2{0, -r}, c + V2{r, 0}, c + V2{0, r}, c + V2{-r, 0}, col); }   // a small diamond
    void flush() {
        if (!v.empty()) SDL_RenderGeometry(R, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
        v.clear();
        idx.clear();
    }
};
// An arrow from a to b (hint, principal variation).
void arrow(V2 a, V2 b, float w, Rgba col) {
    V2 d = normalized(b - a), n = perp(d);
    float head = w * 2.6f;
    V2 base = b - d * head;
    poly({a + n * (w * 0.5f), base + n * (w * 0.5f), base - n * (w * 0.5f), a - n * (w * 0.5f)}, col);
    poly({base + n * (head * 0.75f), b, base - n * (head * 0.75f)}, col);
}
// A thick polyline: segments joined by discs.
void polyline(const std::vector<V2>& pts, float w, Rgba col, bool closed = false) {
    const size_t n = pts.size();
    if (n < 2) return;
    const size_t segs = closed ? n : n - 1;
    for (size_t i = 0; i < segs; i++) line(pts[i], pts[(i + 1) % n], w, col);
    for (size_t i = closed ? 0 : 1; i < (closed ? n : n - 1); i++) circle(pts[i], w * 0.5f, col);
}
void rect(Box b, Rgba c) {
    SDL_SetRenderDrawColor(R, c.r, c.g, c.b, c.a);
    SDL_FRect f = b.frect();
    SDL_RenderFillRect(R, &f);
}
// The whole window, vertical gradient.
void gradient_rect(Box b, Rgba top, Rgba bottom) {
    SDL_Vertex v[4] = {{{b.x, b.y}, fcolor(top), {0, 0}}, {{b.right(), b.y}, fcolor(top), {0, 0}},
                       {{b.right(), b.bottom()}, fcolor(bottom), {0, 0}}, {{b.x, b.bottom()}, fcolor(bottom), {0, 0}}};
    int idx[6] = {0, 1, 2, 0, 2, 3};
    SDL_RenderGeometry(R, nullptr, v, 4, idx, 6);
}
// Darkens the borders of b softly (a ring of quads from transparent inside to
// `alpha` outside).
void vignette(Box b, float s, uint8_t alpha) {
    auto inner = round_box_outline(b.inset(std::min(b.w, b.h) * 0.22f), 260 * s);
    auto outer = round_box_outline(b.inset(-40 * s), 300 * s);
    if (inner.size() != outer.size()) return;
    const int n = int(inner.size());
    std::vector<SDL_Vertex> v;
    std::vector<int> idx;
    for (int i = 0; i < n; i++) v.push_back({{inner[i].x, inner[i].y}, fcolor(hex(0x000000, 0)), {0, 0}});
    for (int i = 0; i < n; i++) v.push_back({{outer[i].x, outer[i].y}, fcolor(hex(0x000000, alpha)), {0, 0}});
    for (int i = 0; i < n; i++) {
        int a = i, b2 = (i + 1) % n, ao = n + i, bo = n + (i + 1) % n;
        idx.insert(idx.end(), {a, b2, bo, a, bo, ao});
    }
    SDL_RenderGeometry(R, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
}
void clip(const Box* b) {
    if (!b) {
        SDL_SetRenderClipRect(R, nullptr);
        return;
    }
    SDL_Rect r{int(b->x), int(b->y), int(std::ceil(b->w)), int(std::ceil(b->h))};
    SDL_SetRenderClipRect(R, &r);
}

}   // namespace draw

// ─── @@I18N ─────────────────────────────────────────────────────────────────
// The language of the interface. The texts are written in French in the code
// and in the assets; assets/i18n/en.json maps each French text to its English
// translation. The text engine (@@TEXT) translates every string it draws or
// measures (tr), so literals, JSON contents (courses, roster, puzzles, sets)
// and labels all follow the setting. Texts built from pieces use trf with
// "{}" holes: the whole sentence is translated, then the holes filled.
inline void i18n_load(const fs::path& file) {
    i18n::en.clear();
    json j = load_json(file);
    if (!j.is_object()) return;
    for (auto& [k, v] : j.items())
        if (v.is_string() && !v.get<std::string>().empty()) i18n::en[k] = v.get<std::string>();
}

// ─── @@TEXT ─────────────────────────────────────────────────────────────────
// stb_truetype rasterises the glyphs of a font at a given pixel size into one
// texture (an "atlas"); a string is then drawn glyph by glyph, each glyph a
// rectangle of the atlas (SDL_RenderTexture), tinted by the texture's colour
// modulation. One atlas per (font, size), created on first use.
enum class Font { Regular, Bold, Black, Title, Mono };   // Mono: the pseudo-code of the AI courses (@@COURSE)
enum class Align { Left, Center, Right };

class TextEngine {
public:
    bool load(const fs::path& dir) {
        const char* files[NF] = {"Lato-Regular.ttf", "Lato-Bold.ttf", "Lato-Black.ttf", "Comfortaa-Bold.ttf", "DejaVuSansMono.ttf"};
        for (int i = 0; i < NF; i++) {
            auto data = read_file(dir / files[i]);
            if (!data) {
                SDL_Log("font missing: %s", (dir / files[i]).string().c_str());
                return false;
            }
            faces_[i].data.assign(data->begin(), data->end());
            if (!stbtt_InitFont(&faces_[i].info, faces_[i].data.data(), stbtt_GetFontOffsetForIndex(faces_[i].data.data(), 0)))
                return false;
        }
        // The characters packed: ASCII, Latin-1 (French accents), a few symbols.
        for (int c = 32; c < 127; c++) codepoints_.push_back(c);
        for (int c = 160; c < 256; c++) codepoints_.push_back(c);
        for (int c : {0x152, 0x153, 0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2026, 0x2039, 0x203A, 0x20AC,
                      0x2190, 0x2191, 0x2192, 0x2193, 0x21C4, 0x2248, 0x2212, 0x2605, 0x2606, 0x2713, 0x2715, 0x25B6, 0x25C0,
                      // the pseudo-code and formulas of the AI courses (only the fonts that have them: the others draw '?')
                      0x3B1, 0x3B2, 0x3B5, 0x3BC, 0x3B7, 0x3C0, 0x3C4, 0x3BB, 0x3C0, 0x3C3, 0x394, 0x3A3, 0x2200, 0x2208, 0x2211, 0x221A, 0x221E,
                      0x2260, 0x2264, 0x2265, 0x2227, 0x2228, 0x22C5, 0x2016, 0x2500, 0x2502, 0x251C, 0x2514, 0x25CF, 0x25CB,
                      0x2080, 0x2081, 0x2082, 0x2083, 0x2084, 0x2074, 0x2076, 0x2207, 0x16B, 0x1D62, 0x2C7C, 0x23F8, 0x27F2, 0x2193, 0x21BB})
            if (std::find(codepoints_.begin(), codepoints_.end(), c) == codepoints_.end()) codepoints_.push_back(c);
        return true;
    }
    void clear() {
        for (auto& f : faces_)
            for (auto& [k, a] : f.atlases)
                if (a.tex) SDL_DestroyTexture(a.tex);
        for (auto& f : faces_) f.atlases.clear();
    }

    // Draws `s` with its top-left (Align::Left) / top-centre / top-right at p;
    // returns the width.
    float draw(Font f, float size, const std::string& s0, V2 p, Rgba col, Align al = Align::Left) {
        const std::string s = tr(s0);
        Atlas& a = atlas(f, size);
        if (!a.tex) return 0;
        const float k = scale_of(a, size);
        float w = width(f, size, s);
        const float x = p.x - (al == Align::Center ? w * 0.5f : al == Align::Right ? w : 0.0f);
        const float y = p.y + a.ascent * k;
        SDL_SetTextureColorMod(a.tex, col.r, col.g, col.b);
        SDL_SetTextureAlphaMod(a.tex, col.a);
        float cx = 0;   // the pen, in the atlas's pixels
        for (size_t i = 0; i < s.size();) {
            uint32_t cp = next_codepoint(s, i);
            auto it = a.index.find(cp);
            if (it == a.index.end()) it = a.index.find('?');
            stbtt_aligned_quad q;
            float xx = cx, yy = 0;
            stbtt_GetPackedQuad(a.chars.data(), a.w, a.h, it->second, &xx, &yy, &q, 0);
            SDL_FRect src{q.s0 * a.w, q.t0 * a.h, (q.s1 - q.s0) * a.w, (q.t1 - q.t0) * a.h};
            SDL_FRect dst{x + q.x0 * k, y + q.y0 * k, (q.x1 - q.x0) * k, (q.y1 - q.y0) * k};
            if (dst.w > 0) SDL_RenderTexture(draw::R, a.tex, &src, &dst);
            cx = xx;
        }
        return w;
    }
    // Text with a soft shadow below (titles).
    float draw_shadowed(Font f, float size, const std::string& s, V2 p, Rgba col, Align al, Rgba sh, float off) {
        draw(f, size, s, p + V2{0, off}, sh, al);
        return draw(f, size, s, p, col, al);
    }
    float width(Font f, float size, const std::string& s0) {
        const std::string s = tr(s0);
        Atlas& a = atlas(f, size);
        float w = 0;
        for (size_t i = 0; i < s.size();) {
            uint32_t cp = next_codepoint(s, i);
            auto it = a.index.find(cp);
            if (it == a.index.end()) it = a.index.find('?');
            w += a.chars[it->second].xadvance;
        }
        return w * scale_of(a, size);
    }
    float line_height(Font f, float size) {
        Atlas& a = atlas(f, size);
        return (a.ascent - a.descent + a.gap) * scale_of(a, size);
    }
    // Splits `s` into lines of at most `max_w` pixels (on spaces; "\n" breaks). French puts a space before : ; ! ? % »
    // and after «: no line begins with one of the former or ends with «.
    std::vector<std::string> wrap(Font f, float size, const std::string& s0, float max_w) {
        const std::string s = tr(s0);
        std::vector<std::string> lines;
        std::string para;
        std::stringstream ss(s);
        while (std::getline(ss, para, '\n')) {
            std::vector<std::string> words;   // each with the signs that stay beside it
            std::stringstream ws(para);
            std::string word;
            while (ws >> word) {
                const bool sign = std::strchr(":;!?%", word[0]) || word.starts_with("\xC2\xBB");
                if (!words.empty() && (sign || words.back().ends_with("\xC2\xAB"))) words.back() += " " + word;
                else words.push_back(word);
            }
            std::string cur;
            for (const std::string& w : words) {
                std::string trial = cur.empty() ? w : cur + " " + w;
                if (!cur.empty() && width(f, size, trial) > max_w) {
                    lines.push_back(cur);
                    cur = w;
                } else {
                    cur = trial;
                }
            }
            lines.push_back(cur);
        }
        return lines;
    }
    // Draws wrapped text; returns the height used.
    float paragraph(Font f, float size, const std::string& s, Box b, Rgba col, float spacing = 1.25f, Align al = Align::Left) {
        float lh = line_height(f, size) * spacing / 1.2f, y = b.y;
        for (auto& l : wrap(f, size, s, b.w)) {
            if (y + lh > b.bottom() + 1) break;
            if (al == Align::Center) draw(f, size, l, {b.center().x, y}, col, Align::Center);
            else draw(f, size, l, {b.x, y}, col);
            y += lh;
        }
        return y - b.y;
    }

private:
    struct Atlas {
        SDL_Texture* tex = nullptr;
        int px = 0;   // its font size (TextEngine::atlas_px)
        int w = 0, h = 0;
        std::vector<stbtt_packedchar> chars;
        std::unordered_map<uint32_t, int> index;
        float ascent = 0, descent = 0, gap = 0;
    };
    struct Face {
        std::vector<unsigned char> data;
        stbtt_fontinfo info{};
        std::map<int, Atlas> atlases;
    };
    static constexpr int NF = 5;
    Face faces_[NF];
    std::vector<int> codepoints_;

    static uint32_t next_codepoint(const std::string& s, size_t& i) {
        unsigned char c = s[i];
        uint32_t cp;
        int extra;
        if (c < 0x80) { cp = c; extra = 0; }
        else if ((c >> 5) == 6) { cp = c & 0x1f; extra = 1; }
        else if ((c >> 4) == 14) { cp = c & 0x0f; extra = 2; }
        else { cp = c & 0x07; extra = 3; }
        i++;
        for (int k = 0; k < extra && i < s.size(); k++, i++) cp = (cp << 6) | (s[i] & 0x3f);
        return cp;
    }

    // One atlas per size up to 40 px; above, a few sizes 12 % apart (the next one up, drawn
    // scaled down: scale_of): an animated title would otherwise make an atlas of 16 to 64 MB
    // for each whole pixel it goes through.
    static int atlas_px(float size) {
        if (size <= 40.5f) return std::max(6, int(std::round(size)));
        const float steps = std::ceil(std::log(size / 40.0f) / std::log(1.12f) - 1e-3f);
        return int(std::round(40.0f * std::pow(1.12f, steps)));
    }
    static float scale_of(const Atlas& a, float size) { return a.px > 40 ? size / float(a.px) : 1.0f; }
    Atlas& atlas(Font f, float size) {
        Face& face = faces_[int(f)];
        const int px = atlas_px(size);
        auto it = face.atlases.find(px);
        if (it != face.atlases.end()) return it->second;
        Atlas& a = face.atlases[px];
        a.px = px;
        const int over = px <= 36 ? 2 : 1;   // horizontal oversampling: sharper small text
        a.w = px <= 20 ? 512 : px <= 44 ? 1024 : px <= 100 ? 2048 : 4096;
        a.h = a.w;
        std::vector<unsigned char> alpha(size_t(a.w) * a.h);
        a.chars.resize(codepoints_.size());
        stbtt_pack_context pc;
        stbtt_PackBegin(&pc, alpha.data(), a.w, a.h, 0, 2, nullptr);
        stbtt_PackSetOversampling(&pc, over, 1);
        stbtt_pack_range range{};
        range.font_size = float(px);
        range.array_of_unicode_codepoints = codepoints_.data();
        range.num_chars = int(codepoints_.size());
        range.chardata_for_range = a.chars.data();
        stbtt_PackFontRanges(&pc, face.data.data(), 0, &range, 1);
        stbtt_PackEnd(&pc);
        for (size_t i = 0; i < codepoints_.size(); i++)   // a character the font lacks is drawn as '?'
            if (codepoints_[i] < 128 || stbtt_FindGlyphIndex(&face.info, codepoints_[i])) a.index[uint32_t(codepoints_[i])] = int(i);
        int asc, desc, gap;
        stbtt_GetFontVMetrics(&face.info, &asc, &desc, &gap);
        float scale = stbtt_ScaleForPixelHeight(&face.info, float(px));
        a.ascent = asc * scale;
        a.descent = desc * scale;
        a.gap = gap * scale;
        // White pixels whose alpha is the glyph coverage, tinted when drawn.
        std::vector<uint32_t> rgba(alpha.size());
        for (size_t i = 0; i < alpha.size(); i++) rgba[i] = 0x00ffffffu | (uint32_t(alpha[i]) << 24);
        a.tex = SDL_CreateTexture(draw::R, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STATIC, a.w, a.h);
        SDL_UpdateTexture(a.tex, nullptr, rgba.data(), a.w * 4);
        SDL_SetTextureBlendMode(a.tex, SDL_BLENDMODE_BLEND);
        SDL_SetTextureScaleMode(a.tex, SDL_SCALEMODE_LINEAR);
        return a;
    }
};

// ─── @@THEME ────────────────────────────────────────────────────────────────
// A theme (assets/themes/<id>.json) gives the colours of the board, of the
// holes, of the highlights and of the window background, and the pattern of
// the squares: "wood", "marble", "stone", "neon" or "flat". To create a theme,
// copy a file, change its "id", "name" and colours: it appears in the list.
struct Theme {
    std::string id = "default", name = "Défaut", pattern = "flat";
    Rgba light = hex(0xe8d3b0), dark = hex(0xb58863);
    Rgba frame_top = hex(0x5a3a22), frame_bottom = hex(0x3a2414), frame_line = hex(0xd9b382);
    Rgba coords = hex(0xf3e2c4);
    Rgba hole = hex(0x1b120c), hole_rim = hex(0x6b4a2e);
    Rgba bg_top = hex(0x2a2f3a), bg_bottom = hex(0x12151c);
    Rgba last_move = hex(0xf6d55c, 110), select = hex(0x7fd1ff, 150), legal = hex(0x1d2733, 110), hint = hex(0x4ade80, 220);
    Rgba accent = hex(0xf2b45a);
    float strength = 0.5f;   // how visible the pattern is
    float seed = 1;
    // Drawings of the workshop (@@ART ids, "" = none): the light and dark
    // squares, the holes and the frame, instead of the procedural ones.
    std::string tile_light, tile_dark, hole_art, frame_art;
    // A scenery (assets/backgrounds): a picture behind every scene instead of
    // the gradient, twinkling stars and shooting stars drawn over the picture.
    std::string bg_image;
    bool stars = false;
    bool embers = false;     // embers rising over the picture
    bool petals = false;     // cherry petals falling over the picture
    bool smoke = false;      // smoke drifting along the bottom of the picture
    bool snow = false;       // snow falling over the picture
    bool aurora = false;     // an aurora shimmering in the sky of the picture
    bool cranes = false;     // paper cranes flying across the picture
    bool motes = false;      // glowing motes drifting up through the picture
    // How a square breaks when a piece leaves it (Shatter): "debris" (the
    // default), "stone", "space", "ink", "cannon", "ice", "paper", "lava", "atoms"; stronger players break harder.
    std::string break_fx = "debris";
    // The set of pieces that goes with the board (assets/sprites/sets.json):
    // used when the settings say "Selon le plateau"; "" = the classic stones.
    std::string piece_set;
    std::string file;        // its file in assets/themes (the board editor rewrites it)
};

Theme parse_theme(const json& j) {
    Theme t;
    t.id = jstr(j, "id", t.id);
    t.name = jstr(j, "name", t.name);
    t.pattern = jstr(j, "pattern", t.pattern);
    t.light = jcolor(j, "light", t.light);
    t.dark = jcolor(j, "dark", t.dark);
    t.frame_top = jcolor(j, "frame top", t.frame_top);
    t.frame_bottom = jcolor(j, "frame bottom", t.frame_bottom);
    t.frame_line = jcolor(j, "frame line", t.frame_line);
    t.coords = jcolor(j, "coordinates", t.coords);
    t.hole = jcolor(j, "hole", t.hole);
    t.hole_rim = jcolor(j, "hole rim", t.hole_rim);
    t.bg_top = jcolor(j, "background top", t.bg_top);
    t.bg_bottom = jcolor(j, "background bottom", t.bg_bottom);
    t.last_move = jcolor(j, "last move", t.last_move);
    t.select = jcolor(j, "selection", t.select);
    t.legal = jcolor(j, "legal move", t.legal);
    t.hint = jcolor(j, "hint", t.hint);
    t.accent = jcolor(j, "accent", t.accent);
    t.strength = jnum(j, "pattern strength", t.strength);
    t.seed = jnum(j, "seed", t.seed);
    t.tile_light = jstr(j, "tile light");
    t.tile_dark = jstr(j, "tile dark");
    t.hole_art = jstr(j, "hole art");
    t.frame_art = jstr(j, "frame art");
    t.bg_image = jstr(j, "background image");
    t.stars = jbool(j, "stars", false);
    t.embers = jbool(j, "embers", false);
    t.petals = jbool(j, "petals", false);
    t.smoke = jbool(j, "smoke", false);
    t.snow = jbool(j, "snow", false);
    t.aurora = jbool(j, "aurora", false);
    t.cranes = jbool(j, "cranes", false);
    t.motes = jbool(j, "motes", false);
    t.break_fx = jstr(j, "break fx", t.break_fx);
    t.piece_set = jstr(j, "piece set");
    return t;
}
json theme_to_json(const Theme& t) {
    json j = {{"id", t.id}, {"name", t.name}, {"pattern", t.pattern}, {"pattern strength", t.strength}, {"seed", t.seed},
              {"light", color_string(t.light)}, {"dark", color_string(t.dark)}, {"frame top", color_string(t.frame_top)},
              {"frame bottom", color_string(t.frame_bottom)}, {"frame line", color_string(t.frame_line)},
              {"coordinates", color_string(t.coords)}, {"hole", color_string(t.hole)}, {"hole rim", color_string(t.hole_rim)},
              {"background top", color_string(t.bg_top)}, {"background bottom", color_string(t.bg_bottom)},
              {"last move", color_string(t.last_move)}, {"selection", color_string(t.select)},
              {"legal move", color_string(t.legal)}, {"hint", color_string(t.hint)}, {"accent", color_string(t.accent)}};
    if (!t.tile_light.empty()) j["tile light"] = t.tile_light;
    if (!t.tile_dark.empty()) j["tile dark"] = t.tile_dark;
    if (!t.hole_art.empty()) j["hole art"] = t.hole_art;
    if (!t.frame_art.empty()) j["frame art"] = t.frame_art;
    if (!t.bg_image.empty()) j["background image"] = t.bg_image;
    if (t.stars) j["stars"] = true;
    if (t.embers) j["embers"] = true;
    if (t.petals) j["petals"] = true;
    if (t.smoke) j["smoke"] = true;
    if (t.snow) j["snow"] = true;
    if (t.aurora) j["aurora"] = true;
    if (t.cranes) j["cranes"] = true;
    if (t.motes) j["motes"] = true;
    if (t.break_fx != "debris") j["break fx"] = t.break_fx;
    if (!t.piece_set.empty()) j["piece set"] = t.piece_set;
    return j;
}

std::vector<Theme> load_themes(const fs::path& dir) {
    std::vector<Theme> themes;
    std::error_code ec;
    std::vector<fs::path> files;
    for (auto& e : fs::directory_iterator(dir, ec))
        if (e.path().extension() == ".json") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    for (auto& f : files) {
        json j = load_json(f);
        if (j.is_object()) { themes.push_back(parse_theme(j)); themes.back().file = f.filename().string(); }
    }
    // "order" in the files would be nicer; the file names start with a number.
    if (themes.empty()) themes.push_back(Theme{});
    return themes;
}

// The pictures of the themes' sceneries (assets/backgrounds), loaded once.
SDL_Texture* scenery_texture(const std::string& file) {
    static std::map<std::string, SDL_Texture*> cache;
    if (file.empty()) return nullptr;
    auto it = cache.find(file);
    if (it != cache.end()) return it->second;
    SDL_Texture* tex = nullptr;
    int w, h;
    fs::path p = g_paths.assets / "backgrounds" / file;
    if (unsigned char* px = plain_file_name(file) ? load_image(p, w, h) : nullptr) {
        tex = SDL_CreateTexture(draw::R, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, w, h);
        SDL_UpdateTexture(tex, nullptr, px, w * 4);
        SDL_SetTextureBlendMode(tex, SDL_BLENDMODE_BLEND);
        SDL_SetTextureScaleMode(tex, SDL_SCALEMODE_LINEAR);
        stbi_image_free(px);
    } else {
        SDL_Log("scenery picture not loaded: %s", p.string().c_str());
    }
    return cache[file] = tex;
}

// Stars over a scenery: fixed places, each twinkling at its own pace, a few
// coloured; now and then a shooting star crosses the top of the window.
void draw_star_field(Box b, double time, float s) {
    using namespace draw;
    for (int i = 0; i < 160; i++) {
        float x = b.x + b.w * hash2(i, 1, 91), y = b.y + b.h * hash2(i, 2, 91);
        float size = (0.6f + 1.6f * std::pow(hash2(i, 3, 91), 4.0f)) * s;
        float tw = 0.55f + 0.45f * float(std::sin(time * (0.7 + 2.3 * hash2(i, 4, 91)) + 6.28 * hash2(i, 5, 91)));
        float hue = hash2(i, 6, 91);
        Rgba c = hue < 0.15f ? hex(0xffd9a8) : hue < 0.3f ? hex(0xa8c8ff) : hex(0xffffff);
        circle({x, y}, size * 2.5f, with_alpha(c, 0.25f * tw), with_alpha(c, 0), 0);
        circle({x, y}, size, with_alpha(c, 0.9f * tw));
    }
    // A shooting star every 9 s, for 0.9 s, along a line that changes each time.
    const double period = 9.0, life = 0.9;
    int k = int(time / period);
    double u = (time - k * period) / life;
    if (u < 1) {
        float x0 = b.x + b.w * (0.15f + 0.6f * hash2(k, 7, 17)), y0 = b.y + b.h * (0.05f + 0.25f * hash2(k, 8, 17));
        V2 dir = normalized(V2{0.8f + 0.4f * hash2(k, 9, 17), 0.35f + 0.3f * hash2(k, 10, 17)});
        float len = 260 * s, e = float(ease_out_cubic(float(u)));
        V2 head = V2{x0, y0} + dir * (e * 520 * s);
        float fade = float(std::sin(u * M_PI));
        for (int j = 0; j < 12; j++) {
            float a0 = j / 12.0f, a1 = (j + 1) / 12.0f;
            line(head - dir * (len * a0), head - dir * (len * a1), (2.2f - 1.8f * a0) * s, hex(0xffffff, uint8_t(220 * fade * (1 - a0))));
        }
        circle(head, 3.5f * s, hex(0xdff0ff, uint8_t(230 * fade)), hex(0x9fd0ff, 0), 0);
    }
}

// Embers rising over a scenery: each one starts at a hashed place along the
// bottom, rises at its own speed while swaying, glows and fades out.
void draw_embers(Box b, double time, float s) {
    using namespace draw;
    for (int i = 0; i < 70; i++) {
        float speed = 0.04f + 0.08f * hash2(i, 1, 33);           // window heights per second
        double life = 1.0 / speed;
        double u = std::fmod(time + life * hash2(i, 2, 33), life) / life;   // 0 → 1 along its rise
        float x = b.x + b.w * hash2(i, 3, 33) + std::sin(float(time) * (0.6f + hash2(i, 4, 33)) + i) * 30 * s;
        float y = b.bottom() - float(u) * b.h * 1.1f;
        float fade = float(std::sin(u * M_PI));
        float size = (1.0f + 2.0f * hash2(i, 5, 33)) * s;
        Rgba c = hash2(i, 6, 33) < 0.5f ? hex(0xffb040) : hex(0xff6a20);
        circle({x, y}, size * 4, with_alpha(c, 0.25f * fade), with_alpha(c, 0), 0);
        circle({x, y}, size, with_alpha(hex(0xffe0a0), 0.9f * fade));
    }
}

// Cherry petals falling: each one drifts down at its own speed, sways and
// turns (an ellipse that narrows as it turns edge-on).
void draw_petals(Box b, double time, float s) {
    using namespace draw;
    for (int i = 0; i < 46; i++) {
        float speed = 0.05f + 0.06f * hash2(i, 1, 57);
        double life = 1.0 / speed;
        double u = std::fmod(time + life * hash2(i, 2, 57), life) / life;
        float x = b.x + b.w * hash2(i, 3, 57) + std::sin(float(time) * (0.8f + hash2(i, 4, 57)) + i) * 60 * s - float(u) * 120 * s;
        float y = b.y - 20 * s + float(u) * (b.h + 40 * s);
        float turn = float(std::sin(time * (1.5 + 2 * hash2(i, 5, 57)) + i * 1.3));
        float w = (5 + 4 * hash2(i, 6, 57)) * s, h = w * 0.55f * std::abs(turn) + 0.6f * s;
        float ang = float(time) * (0.5f + hash2(i, 7, 57)) + i;
        std::vector<V2> pts;
        for (int k = 0; k < 10; k++) {
            float a = k * 0.6283f;
            V2 q{std::cos(a) * w, std::sin(a) * h};
            pts.push_back(V2{x, y} + V2{q.x * std::cos(ang) - q.y * std::sin(ang), q.x * std::sin(ang) + q.y * std::cos(ang)});
        }
        poly_around({x, y}, pts, with_alpha(hex(0xffc2d4), 0.85f));
    }
}

// Snow falling over a scenery: flakes of three sizes (the nearer, the bigger,
// the faster), swaying as they fall.
void draw_snow(Box b, double time, float s) {
    using namespace draw;
    for (int i = 0; i < 140; i++) {
        float depth = hash2(i, 8, 61);                  // 0 far … 1 near
        float speed = 0.025f + 0.07f * depth;
        double life = 1.0 / speed;
        double u = std::fmod(time + life * hash2(i, 2, 61), life) / life;
        float x = b.x + b.w * hash2(i, 3, 61) + std::sin(float(time) * (0.4f + 0.6f * hash2(i, 4, 61)) + i) * (20 + 30 * depth) * s;
        float y = b.y - 10 * s + float(u) * (b.h + 20 * s);
        float r = (1.0f + 2.6f * depth * depth) * s;
        circle({x, y}, r * 2.2f, with_alpha(hex(0xffffff), 0.12f * depth), with_alpha(hex(0xffffff), 0), 0);
        circle({x, y}, r, with_alpha(hex(0xf2f8ff), 0.45f + 0.45f * depth));
    }
}

// An aurora shimmering over a scenery whose picture already has one: faint
// curtains of light, slowly waving, in the upper part of the sky.
void draw_aurora(Box b, double time, float s) {
    using namespace draw;
    const int N = 90;
    for (int band = 0; band < 2; band++) {
        float y0 = b.y + b.h * (band ? 0.2f : 0.3f);
        for (int i = 0; i < N; i++) {
            float u = (i + 0.5f) / N;
            float x = b.x + b.w * u;
            float yy = y0 + std::sin(u * 7 + float(time) * 0.17f + band * 2) * b.h * 0.035f + std::sin(u * 17 - float(time) * 0.31f) * b.h * 0.01f;
            float k = 0.5f + 0.5f * std::sin(u * 23 + float(time) * (0.6f + 0.2f * band) + band);
            k *= 0.5f + 0.5f * std::sin(u * 3.1f - float(time) * 0.12f + band * 4);
            float h = b.h * (0.1f + 0.06f * k);
            Box r{x - b.w / N * 0.6f, yy - h, b.w / N * 1.2f, h};
            gradient_rect(r, with_alpha(band ? hex(0xb06aff) : hex(0x7a8aff), 0.0f), with_alpha(band ? hex(0x5cffc8) : hex(0x3dffa0), 0.10f * k));
        }
    }
    (void)s;
}

// Paper cranes flying across a scenery, slowly, wings beating: each a few
// folded triangles, lit on one side.
void draw_cranes(Box b, double time, float s) {
    using namespace draw;
    for (int i = 0; i < 6; i++) {
        float speed = 0.012f + 0.01f * hash2(i, 1, 83);
        double life = 1.0 / speed;
        double u = std::fmod(time + life * hash2(i, 2, 83), life) / life;
        bool right = hash2(i, 5, 83) < 0.5f;
        float x = right ? b.x - 80 * s + float(u) * (b.w + 160 * s) : b.right() + 80 * s - float(u) * (b.w + 160 * s);
        float y = b.y + b.h * (0.08f + 0.35f * hash2(i, 3, 83)) + std::sin(float(time) * 0.7f + i) * 14 * s;
        float sz = (14 + 14 * hash2(i, 4, 83)) * s, dir = right ? 1.0f : -1.0f;
        float flap = std::sin(float(time) * (3.0f + hash2(i, 6, 83)) + i * 1.7f);
        V2 c{x, y};
        auto P = [&](float px, float py) { return c + V2{px * sz * dir, py * sz}; };
        const Rgba lit = hex(0xfbf3e6), shade_ = hex(0xd8c8b0), col = i % 3 == 0 ? hex(0xe0503a) : i % 3 == 1 ? hex(0xf1e6d2) : hex(0x5a7ab8);
        poly({P(-0.9f, 0.05f), P(0.0f, -0.12f), P(0.0f, 0.18f)}, mix(col, shade_, 0.3f));          // body and tail
        poly({P(0.0f, -0.12f), P(0.85f, -0.45f), P(0.75f, -0.38f), P(0.0f, 0.1f)}, mix(col, lit, 0.2f));   // neck and head
        poly({P(0.75f, -0.38f), P(0.95f, -0.3f), P(0.85f, -0.45f)}, col);
        poly({P(-0.25f, -0.02f), P(0.25f, -0.02f), P(-0.05f, -0.1f - 0.9f * flap)}, mix(col, lit, 0.45f));   // the near wing
        poly({P(-0.2f, 0.0f), P(0.2f, 0.0f), P(0.05f, -0.05f - 0.6f * flap)}, mix(col, shade_, 0.5f));      // the far wing
    }
}

// Glowing motes drifting slowly up through a scenery (the reactor's light).
void draw_motes(Box b, double time, float s) {
    using namespace draw;
    for (int i = 0; i < 60; i++) {
        float speed = 0.015f + 0.025f * hash2(i, 1, 97);
        double life = 1.0 / speed;
        double u = std::fmod(time + life * hash2(i, 2, 97), life) / life;
        float x = b.x + b.w * hash2(i, 3, 97) + std::sin(float(time) * 0.5f + i) * 25 * s;
        float y = b.bottom() + 10 * s - float(u) * (b.h + 20 * s);
        float k = std::sin(float(u) * 3.14159f) * (0.5f + 0.5f * std::sin(float(time) * 3 + i));
        float r = (1.5f + 2.0f * hash2(i, 4, 97)) * s;
        circle({x, y}, r * 4, with_alpha(hex(0x5ad8ff), 0.15f * k), with_alpha(hex(0x5ad8ff), 0), 0);
        circle({x, y}, r, with_alpha(hex(0xd8f6ff), 0.8f * k));
    }
}

// Smoke drifting along the bottom of a scenery: soft puffs moving to the
// right at their own speed, swelling and fading as they go.
void draw_smoke(Box b, double time, float s) {
    using namespace draw;
    for (int i = 0; i < 18; i++) {
        float speed = 0.012f + 0.02f * hash2(i, 1, 71);
        double life = 1.0 / speed;
        double u = std::fmod(time + life * hash2(i, 2, 71), life) / life;
        float x = b.x - 200 * s + float(u) * (b.w + 400 * s);
        float y = b.y + b.h * (0.62f + 0.3f * hash2(i, 3, 71)) + std::sin(float(time) * 0.3f + i) * 10 * s;
        float r = (90 + 120 * hash2(i, 4, 71)) * s * (0.7f + 0.6f * float(u));
        float a = 0.18f * float(std::sin(u * M_PI));
        circle({x, y}, r, with_alpha(hex(0xd8d0c4), a), with_alpha(hex(0xd8d0c4), 0), r * 0.9f);
    }
}

// The 8 × 8 squares of a theme as one texture of px × px pixels, computed
// pixel by pixel (procedural patterns), with a small bevel on each square.
SDL_Texture* make_board_texture(const Theme& t, int px) {
    std::vector<uint32_t> pix(size_t(px) * px);
    const float sq = px / 8.0f;
    const uint32_t seed = uint32_t(t.seed * 7919);
    for (int y = 0; y < px; y++) {
        for (int x = 0; x < px; x++) {
            int f = std::min(7, int(x / sq)), r = std::min(7, int(y / sq));
            bool light = (f + r) % 2 == 0;
            Rgba base = light ? t.light : t.dark;
            float u = x / sq, v = y / sq;          // in squares
            float k = 0;                            // brightness change in [−1, 1]
            if (t.pattern == "wood") {
                // Grain along the square, horizontal or vertical in turn.
                // a: across the grain, b: along it; the rings bend slowly.
                bool horiz = (f + r) % 2 == 0;
                float a = horiz ? v : u, b = horiz ? u : v;
                float bend = fbm(a * 1.2f + f * 3.1f, b * 0.35f + r * 1.7f, seed);
                float rings = std::sin((a * 5.5f + bend * 2.2f + f * 0.37f + r * 0.61f) * float(M_PI) * 2);
                float fibres = fbm(a * 40.0f, b * 1.5f, seed + 9, 2) - 0.5f;
                k = 0.45f * std::pow(0.5f + 0.5f * rings, 3.0f) - 0.2f + fibres * 0.55f + (bend - 0.5f) * 0.4f;
            } else if (t.pattern == "marble") {
                // Soft veins: a sine bent by turbulence, sharpened a little.
                float n = fbm(u * 0.45f, v * 0.45f, seed, 6);
                float vein = std::abs(std::sin((u * 0.35f + v * 0.55f + n * 3.2f) * float(M_PI)));
                float cloud = fbm(u * 1.1f + 7, v * 1.1f, seed + 3, 4);
                k = -std::pow(1.0f - vein, 3.5f) * 1.1f + (cloud - 0.5f) * 0.7f;
            } else if (t.pattern == "stone") {
                float n = fbm(u * 3.0f, v * 3.0f, seed, 5);
                float speck = hash2(x, y, seed) > 0.985f ? 0.6f : 0.0f;
                k = (n - 0.5f) * 1.2f + speck;
            } else if (t.pattern == "neon") {
                float fu = u - std::floor(u), fv = v - std::floor(v);
                float edge = std::min(std::min(fu, 1 - fu), std::min(fv, 1 - fv));
                k = std::exp(-edge * 28.0f) * 1.6f + (fbm(u * 2, v * 2, seed, 3) - 0.5f) * 0.25f;
            } else {
                k = (fbm(u * 2, v * 2, seed, 3) - 0.5f) * 0.3f;
            }
            k *= t.strength;
            // Bevel: light on the top-left edges of each square, dark bottom-right.
            float fu = u - std::floor(u), fv = v - std::floor(v);
            float bev = 0.06f;
            if (fu < bev || fv < bev) k += 0.10f * (1 - std::min(fu, fv) / bev);
            if (fu > 1 - bev || fv > 1 - bev) k -= 0.12f * (1 - std::min(1 - fu, 1 - fv) / bev);
            Rgba c = shade(base, std::clamp(k, -1.0f, 1.0f) * 0.35f);
            pix[size_t(y) * px + x] = (0xffu << 24) | (uint32_t(c.r) << 16) | (uint32_t(c.g) << 8) | c.b;
        }
    }
    SDL_Texture* tex = SDL_CreateTexture(draw::R, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STATIC, px, px);
    SDL_UpdateTexture(tex, nullptr, pix.data(), px * 4);
    SDL_SetTextureScaleMode(tex, SDL_SCALEMODE_LINEAR);
    return tex;
}

// Board textures, one per (theme, size): computed once, reused every frame.
class BoardTextures {
public:
    SDL_Texture* get(const Theme& t, int px) {
        std::string key = t.id + "@" + std::to_string(px);
        auto it = cache_.find(key);
        if (it != cache_.end()) return it->second;
        if (cache_.size() > 24) clear();
        return cache_[key] = make_board_texture(t, px);
    }
    void clear() {
        for (auto& [k, t] : cache_) SDL_DestroyTexture(t);
        cache_.clear();
    }

private:
    std::unordered_map<std::string, SDL_Texture*> cache_;
};

// ─── @@SPRITE ───────────────────────────────────────────────────────────────
// A piece is a stone (black or white, a lit gradient), a coloured ring whose
// metal tells the strength of its player, small pips for the tier, an emblem
// drawn by code, and a halo for the human player. assets/sprites/sprites.json
// describes them; "image": "x.png" replaces the drawing by a picture (with the
// same size as the stone). The editor will change these files.
struct SpriteDef {
    std::string id = "default", name = "Pi\xC3\xA8" "ce", emblem = "none", image, category;
    std::string art;         // a pixel-art sprite of the workshop (@@ART): drawn instead
    std::string style;       // "" (stone + ring + emblem) or a plain stone: go, flat, checkers, glass, marble
    Rgba ring_top = hex(0xcfd6df), ring_bottom = hex(0x7d8794), emblem_color = hex(0xffffff);
    int tier = 0;            // 0..8: pips under the emblem
    bool halo = false;       // pulsing halo (the human player)
    Rgba halo_color = hex(0x5ee7ff);
    SDL_Texture* texture = nullptr;   // the picture, if any
    // A sprite drawn as another one for White (a set of pieces: its black
    // and its white unit): the id, and the sprite once linked (link_sprites).
    std::string white_id;
    const SpriteDef* white_alt = nullptr;
    float grow = 1;          // a figurine's size on the board: the stronger its AI, the more imposing (set_growth)
};

// A set of pieces (assets/sprites/sets.json): what the pieces look like when
// the set is chosen. "players": each player keeps its own sprite (the robots
// and the human); otherwise "black" and "white" list the sprites of the four
// pieces of each side (the units of a faction; one sprite = all alike).
struct PieceSet {
    std::string id, name, description;
    bool players = false;
    std::vector<std::string> black, white;
    std::string human;       // the human player's pieces in this set (the author's figurine, dressed for it)
    std::map<std::string, std::string> cast;   // "cast": a figurine per player (AI id or "human"), whatever the side
    float grow = 0;          // "grow": one size on the board for the whole cast (0: by the AI's strength, set_growth)
};

std::vector<PieceSet> load_piece_sets(const fs::path& file) {
    std::vector<PieceSet> v;
    json j = load_json(file);
    if (j.is_object() && j.contains("sets") && j["sets"].is_array())
        for (auto& e : j["sets"]) {
            PieceSet ps;
            ps.id = jstr(e, "id");
            ps.name = jstr(e, "name", ps.id);
            ps.description = jstr(e, "description");
            ps.players = jbool(e, "players", false);
            ps.human = jstr(e, "human");
            ps.grow = jnum(e, "grow", 0.0f);
            if (e.contains("cast") && e["cast"].is_object())
                for (auto& [k, v] : e["cast"].items())
                    if (v.is_string()) ps.cast[k] = v.get<std::string>();
            for (const char* k : {"black", "white"})
                if (e.contains(k) && e[k].is_array())
                    for (auto& x : e[k])
                        if (x.is_string()) (k[0] == 'b' ? ps.black : ps.white).push_back(x.get<std::string>());
            if (!ps.id.empty()) v.push_back(ps);
        }
    if (v.empty()) v.push_back({"classique", "Pi\xC3\xA8" "ces classiques", "", false, {"classic_go"}, {"classic_go"}, "", {}});
    return v;
}

// Each set is also a sprite of the library ("set:<id>", category "Jeux de
// pièces"), so that a player or a side of a puzzle can take a whole set: it
// is drawn as its first black unit, or its first white unit for White.
void add_set_sprites(std::vector<SpriteDef>& sprites, const std::vector<PieceSet>& sets) {
    sprites.erase(std::remove_if(sprites.begin(), sprites.end(), [](const SpriteDef& sp) { return sp.id.rfind("set:", 0) == 0; }), sprites.end());
    for (const PieceSet& ps : sets) {
        SpriteDef sp;
        sp.id = "set:" + ps.id;
        sp.name = ps.name;
        sp.category = "Jeux de pi\xC3\xA8" "ces";
        std::string b = ps.players ? "fig_human" : ps.black.empty() ? "classic_go" : ps.black[0];
        std::string w = ps.players ? "fig_sentinel" : ps.white.empty() ? b : ps.white[0];
        sp.emblem = "none";
        sp.style = "go";
        for (const SpriteDef& o : sprites)
            if (o.id == b) { sp.art = o.art; sp.style = o.style; sp.emblem = o.emblem; }
        sp.white_id = w;
        sprites.push_back(sp);
    }
}
// Resolves the white alternatives (after any change to the list).
void link_sprites(std::vector<SpriteDef>& sprites) {
    for (SpriteDef& sp : sprites) {
        sp.white_alt = nullptr;
        if (!sp.white_id.empty())
            for (const SpriteDef& o : sprites)
                if (o.id == sp.white_id && &o != &sp) sp.white_alt = &o;
    }
}

std::vector<SpriteDef> load_sprites(const fs::path& file) {
    std::vector<SpriteDef> list;
    json j = load_json(file);
    if (j.is_object() && j.contains("sprites")) {
        for (const json& e : j["sprites"]) {
            SpriteDef s;
            s.id = jstr(e, "id", s.id);
            s.name = jstr(e, "name", s.id);
            s.emblem = jstr(e, "emblem", s.emblem);
            s.image = jstr(e, "image");
            s.category = jstr(e, "category");
            s.ring_top = jcolor(e, "ring top", s.ring_top);
            s.ring_bottom = jcolor(e, "ring bottom", s.ring_bottom);
            s.emblem_color = jcolor(e, "emblem color", s.emblem_color);
            s.tier = int(jnum(e, "tier", 0));
            s.halo = jbool(e, "halo", false);
            s.halo_color = jcolor(e, "halo color", s.halo_color);
            s.style = jstr(e, "style");
            s.art = jstr(e, "art");      // a drawing of assets/art (a rendered figurine)
            if (!s.image.empty()) {
                int w, h;
                fs::path p = file.parent_path() / s.image;
                if (unsigned char* px = load_image(p, w, h)) {
                    s.texture = SDL_CreateTexture(draw::R, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, w, h);
                    SDL_UpdateTexture(s.texture, nullptr, px, w * 4);
                    SDL_SetTextureBlendMode(s.texture, SDL_BLENDMODE_BLEND);
                    SDL_SetTextureScaleMode(s.texture, SDL_SCALEMODE_LINEAR);
                    stbi_image_free(px);
                } else {
                    SDL_Log("sprite image not loaded: %s", p.string().c_str());
                }
            }
            list.push_back(s);
        }
    }
    if (list.empty()) list.push_back(SpriteDef{});
    return list;
}

// The emblems: each one built from discs, segments and convex polygons, in a
// box of "radius" s around c. `under`: the colour of the stone below, used to
// cut holes (moon, gear, eyes); transparent for the emblem's shadow.
const std::vector<std::string> EMBLEMS = {
    "none", "star", "dice", "branch", "tree", "hex", "prism", "bolt", "eye", "crown", "heart", "shield", "dot",
    "moon", "sun", "flame", "drop", "leaf", "snowflake", "clover", "target", "atom", "planet", "gear", "triangle",
    "square", "plus", "cross", "diamond", "hexagram", "star4", "rook", "pawn", "note", "spade", "mountain", "check",
    "infinity", "paw", "flower", "ring", "arrow", "ghost", "cat", "anchor", "key"};

void draw_emblem(const std::string& e, V2 c, float s, Rgba col, Rgba under = {0, 0, 0, 0}) {
    using namespace draw;
    auto P = [&](float x, float y) { return V2{c.x + x * s, c.y + y * s}; };
    if (e == "star") {
        std::vector<V2> pts;
        for (int i = 0; i < 10; i++) {
            float a = -float(M_PI) / 2 + i * float(M_PI) / 5;
            float r = (i % 2 == 0) ? 0.95f : 0.42f;
            pts.push_back(P(r * std::cos(a), r * std::sin(a) + 0.05f));
        }
        poly_around(P(0, 0.05f), pts, col);
    } else if (e == "dice") {
        round_box({c.x - 0.72f * s, c.y - 0.72f * s, 1.44f * s, 1.44f * s}, 0.3f * s, with_alpha(col, 0.22f));
        round_frame({c.x - 0.72f * s, c.y - 0.72f * s, 1.44f * s, 1.44f * s}, 0.3f * s, std::max(1.5f, 0.12f * s), col);
        for (V2 d : {V2{-0.35f, -0.35f}, V2{0, 0}, V2{0.35f, 0.35f}}) circle(P(d.x, d.y), 0.15f * s, col);
    } else if (e == "branch") {   // a minimax tree: a root, two levels
        float w = std::max(1.5f, 0.12f * s);
        V2 root = P(0, -0.6f), l = P(-0.5f, 0.05f), r = P(0.5f, 0.05f);
        line(root, l, w, col);
        line(root, r, w, col);
        for (V2 leaf : {P(-0.75f, 0.65f), P(-0.25f, 0.65f)}) line(l, leaf, w, col);
        for (V2 leaf : {P(0.25f, 0.65f), P(0.75f, 0.65f)}) line(r, leaf, w, col);
        for (V2 p : {root, l, r}) circle(p, 0.16f * s, col);
        for (V2 p : {P(-0.75f, 0.65f), P(-0.25f, 0.65f), P(0.25f, 0.65f), P(0.75f, 0.65f)}) circle(p, 0.11f * s, col);
    } else if (e == "tree") {     // a search tree that grows unevenly (MCTS)
        float w = std::max(1.2f, 0.09f * s);
        V2 a = P(0, -0.7f), b = P(-0.45f, -0.1f), d = P(0.4f, -0.2f), e2 = P(0.6f, 0.4f), f = P(0.15f, 0.35f), g = P(0.35f, 0.8f), h = P(-0.6f, 0.5f);
        for (auto [p, q] : std::vector<std::pair<V2, V2>>{{a, b}, {a, d}, {d, e2}, {d, f}, {f, g}, {b, h}}) line(p, q, w, col);
        for (V2 p : {a, d, f}) circle(p, 0.15f * s, col);
        for (V2 p : {b, e2, g, h}) circle(p, 0.1f * s, col);
    } else if (e == "hex") {      // a neuron cell (NNUE)
        std::vector<V2> pts;
        for (int i = 0; i < 6; i++) {
            float a = float(M_PI) / 6 + i * float(M_PI) / 3;
            pts.push_back(P(0.8f * std::cos(a), 0.8f * std::sin(a)));
        }
        poly(pts, with_alpha(col, 0.3f));
        for (int i = 0; i < 6; i++) line(pts[i], pts[(i + 1) % 6], std::max(1.5f, 0.1f * s), col);
        circle(c, 0.25f * s, col);
        for (int i = 0; i < 6; i += 2) line(c, pts[i], std::max(1.0f, 0.07f * s), col);
    } else if (e == "prism") {    // hand-crafted features: a cut gem
        std::vector<V2> outer = {P(0, -0.85f), P(0.7f, -0.2f), P(0, 0.9f), P(-0.7f, -0.2f)};
        poly(outer, col);
        poly({P(0, -0.85f), P(0.7f, -0.2f), P(0, -0.2f)}, shade(col, 0.45f));
        poly({P(-0.7f, -0.2f), P(0, -0.2f), P(0, 0.9f)}, shade(col, -0.25f));
    } else if (e == "bolt") {     // the fast, deep minimax
        poly({P(0.15f, -0.95f), P(-0.55f, 0.12f), P(-0.02f, 0.12f), P(0.08f, -0.2f)}, col);
        poly({P(-0.05f, 0.95f), P(0.55f, -0.12f), P(0.02f, -0.12f), P(-0.08f, 0.2f)}, col);
        poly({P(0.08f, -0.2f), P(-0.02f, 0.12f), P(-0.08f, 0.2f), P(0.02f, -0.12f)}, col);
    } else if (e == "eye") {      // the convolutional network "sees" the board
        std::vector<V2> pts;
        for (int i = 0; i <= 20; i++) {
            float t = float(i) / 20, x = -0.9f + 1.8f * t;
            pts.push_back(P(x, -0.55f * std::sin(float(M_PI) * t)));
        }
        for (int i = 1; i < 20; i++) {
            float t = 1 - float(i) / 20, x = -0.9f + 1.8f * t;
            pts.push_back(P(x, 0.55f * std::sin(float(M_PI) * t)));
        }
        poly(pts, col);
        circle(c, 0.36f * s, shade(col, -0.75f));
        circle(c, 0.16f * s, col);
        circle(P(0.1f, -0.12f), 0.07f * s, hex(0xffffff, 220));
    } else if (e == "crown") {    // the champion
        poly({P(-0.8f, 0.55f), P(0.8f, 0.55f), P(0.75f, 0.2f), P(-0.75f, 0.2f)}, col);
        poly({P(-0.8f, 0.3f), P(-0.85f, -0.55f), P(-0.35f, 0.25f)}, col);
        poly({P(-0.35f, 0.3f), P(0, -0.75f), P(0.35f, 0.3f)}, col);
        poly({P(0.35f, 0.25f), P(0.85f, -0.55f), P(0.8f, 0.3f)}, col);
        for (V2 p : {P(-0.85f, -0.6f), P(0, -0.82f), P(0.85f, -0.6f)}) circle(p, 0.12f * s, col);
        circle(P(0, 0.38f), 0.1f * s, shade(col, -0.5f));
    } else if (e == "heart") {
        circle(P(-0.35f, -0.2f), 0.42f * s, col);
        circle(P(0.35f, -0.2f), 0.42f * s, col);
        poly({P(-0.76f, -0.05f), P(0.76f, -0.05f), P(0, 0.85f)}, col);
    } else if (e == "shield") {
        poly({P(-0.7f, -0.7f), P(0.7f, -0.7f), P(0.65f, 0.15f), P(0, 0.9f), P(-0.65f, 0.15f)}, col);
        poly({P(0, -0.7f), P(0.7f, -0.7f), P(0.65f, 0.15f), P(0, 0.9f)}, shade(col, -0.2f));
    } else if (e == "dot") {
        circle(c, 0.4f * s, col);
    } else if (e == "moon") {
        circle(c, 0.8f * s, col);
        if (under.a) circle(P(0.36f, -0.26f), 0.66f * s, under);
    } else if (e == "sun") {
        circle(c, 0.44f * s, col);
        for (int i = 0; i < 8; i++) {
            float a = i * float(M_PI) / 4, d = 0.13f;
            poly({P(0.58f * std::cos(a - d), 0.58f * std::sin(a - d)), P(0.95f * std::cos(a), 0.95f * std::sin(a)),
                  P(0.58f * std::cos(a + d), 0.58f * std::sin(a + d))}, col);
        }
    } else if (e == "flame" || e == "drop") {
        // A round bottom and a pointed top (the flame's tip is bent).
        auto shape = [&](float ox, float oy, float k, Rgba kc) {
            auto Q = [&](float x, float y) { return P(ox + k * x, oy + k * y); };
            std::vector<V2> pts;
            for (int i = 0; i <= 16; i++) {
                float a = float(M_PI) * i / 16;
                pts.push_back(Q(0.55f * std::cos(a), 0.3f + 0.55f * std::sin(a)));
            }
            V2 L{-0.55f, 0.3f}, T{e == "flame" ? 0.15f : 0.0f, -0.95f}, Rr{0.55f, 0.3f};
            V2 cl{-0.6f, -0.25f}, cr{e == "flame" ? 0.75f : 0.6f, -0.25f};
            for (int i = 1; i <= 12; i++) {
                float t = i / 12.0f;
                V2 q = L * ((1 - t) * (1 - t)) + cl * (2 * t * (1 - t)) + T * (t * t);
                pts.push_back(Q(q.x, q.y));
            }
            for (int i = 1; i < 12; i++) {
                float t = i / 12.0f;
                V2 q = T * ((1 - t) * (1 - t)) + cr * (2 * t * (1 - t)) + Rr * (t * t);
                pts.push_back(Q(q.x, q.y));
            }
            poly_around(Q(0, 0.3f), pts, kc);
        };
        shape(0, 0, 1, col);
        if (e == "flame") shape(0.0f, 0.3f, 0.5f, shade(col, 0.55f));
        else circle(P(-0.2f, 0.38f), 0.12f * s, shade(col, 0.6f));
    } else if (e == "leaf") {
        auto rot = [&](float x, float y) { const float k = 0.7071f; return P((x - y) * k, (x + y) * k); };
        std::vector<V2> pts;
        for (int i = 0; i <= 16; i++) { float t = i / 16.0f; pts.push_back(rot(-0.95f + 1.9f * t, -0.42f * std::sin(float(M_PI) * t))); }
        for (int i = 15; i >= 1; i--) { float t = i / 16.0f; pts.push_back(rot(-0.95f + 1.9f * t, 0.42f * std::sin(float(M_PI) * t))); }
        poly(pts, col);
        line(rot(-0.95f, 0), rot(0.75f, 0), std::max(1.0f, 0.07f * s), shade(col, -0.35f));
    } else if (e == "snowflake") {
        float w = std::max(1.5f, 0.11f * s);
        for (int i = 0; i < 3; i++) {
            float a = float(M_PI) / 2 + i * float(M_PI) / 3;
            V2 d{std::cos(a), std::sin(a)};
            line(c - d * (0.9f * s), c + d * (0.9f * s), w, col);
            for (float sg : {1.0f, -1.0f}) {
                V2 u = d * sg, b = c + u * (0.55f * s);
                for (float tw : {0.8f, -0.8f}) {
                    V2 r{u.x * std::cos(tw) - u.y * std::sin(tw), u.x * std::sin(tw) + u.y * std::cos(tw)};
                    line(b, b + r * (0.3f * s), w * 0.8f, col);
                }
            }
        }
    } else if (e == "clover") {
        for (int i = 0; i < 3; i++) {
            float a = -float(M_PI) / 2 + i * 2 * float(M_PI) / 3;
            circle(P(0.38f * std::cos(a), -0.1f + 0.38f * std::sin(a)), 0.34f * s, col);
        }
        poly({P(-0.08f, 0.1f), P(0.08f, 0.1f), P(0.18f, 0.9f), P(-0.18f, 0.9f)}, col);
    } else if (e == "target") {
        ring(c, 0.88f * s, 0.17f * s, col);
        ring(c, 0.55f * s, 0.15f * s, col);
        circle(c, 0.2f * s, col);
    } else if (e == "atom" || e == "planet") {
        auto ellipse = [&](float rx, float ry, float rt) {
            std::vector<V2> pts;
            for (int i = 0; i < 48; i++) {
                float a = 2 * float(M_PI) * i / 48, x = rx * std::cos(a), y = ry * std::sin(a);
                pts.push_back(P(x * std::cos(rt) - y * std::sin(rt), x * std::sin(rt) + y * std::cos(rt)));
            }
            return pts;
        };
        float w = std::max(1.2f, 0.08f * s);
        if (e == "atom") {
            for (int i = 0; i < 3; i++) polyline(ellipse(0.92f, 0.32f, i * float(M_PI) / 3), w, col, true);
            circle(c, 0.17f * s, col);
        } else {
            circle(c, 0.48f * s, col);
            polyline(ellipse(0.95f, 0.28f, -0.4f), w * 1.3f, shade(col, 0.4f), true);
        }
    } else if (e == "gear") {
        std::vector<V2> pts;
        for (int i = 0; i < 8; i++) {
            float a = i * float(M_PI) / 4;
            for (auto [da, r] : std::vector<std::pair<float, float>>{{-0.3f, 0.66f}, {-0.17f, 0.92f}, {0.17f, 0.92f}, {0.3f, 0.66f}})
                pts.push_back(P(r * std::cos(a + da), r * std::sin(a + da)));
        }
        poly_around(c, pts, col);
        if (under.a) circle(c, 0.26f * s, under);
    } else if (e == "triangle") {
        poly({P(0, -0.85f), P(0.82f, 0.6f), P(-0.82f, 0.6f)}, col);
    } else if (e == "square") {
        round_box({c.x - 0.65f * s, c.y - 0.65f * s, 1.3f * s, 1.3f * s}, 0.22f * s, col);
    } else if (e == "plus" || e == "cross") {
        float rt = e == "cross" ? float(M_PI) / 4 : 0;
        for (int k = 0; k < 2; k++) {
            float a = rt + k * float(M_PI) / 2;
            V2 d{std::cos(a), std::sin(a)};
            line(c - d * (0.8f * s), c + d * (0.8f * s), 0.36f * s, col);
        }
    } else if (e == "diamond") {
        poly({P(0, -0.9f), P(0.65f, 0), P(0, 0.9f), P(-0.65f, 0)}, col);
    } else if (e == "hexagram") {
        poly({P(0, -0.9f), P(0.78f, 0.45f), P(-0.78f, 0.45f)}, col);
        poly({P(0, 0.9f), P(0.78f, -0.45f), P(-0.78f, -0.45f)}, col);
    } else if (e == "star4") {
        poly_around(c, {P(0, -0.95f), P(0.2f, -0.2f), P(0.95f, 0), P(0.2f, 0.2f), P(0, 0.95f), P(-0.2f, 0.2f), P(-0.95f, 0), P(-0.2f, -0.2f)}, col);
    } else if (e == "rook") {
        round_box({c.x - 0.62f * s, c.y + 0.5f * s, 1.24f * s, 0.3f * s}, 0.06f * s, col);
        poly({P(-0.42f, 0.52f), P(0.42f, 0.52f), P(0.34f, -0.35f), P(-0.34f, -0.35f)}, col);
        round_box({c.x - 0.55f * s, c.y - 0.55f * s, 1.1f * s, 0.25f * s}, 0.04f * s, col);
        for (float x : {-0.55f, -0.12f, 0.31f}) round_box({c.x + x * s, c.y - 0.85f * s, 0.24f * s, 0.32f * s}, 0.04f * s, col);
    } else if (e == "pawn") {
        circle(P(0, -0.5f), 0.3f * s, col);
        poly({P(-0.18f, -0.25f), P(0.18f, -0.25f), P(0.42f, 0.55f), P(-0.42f, 0.55f)}, col);
        round_box({c.x - 0.6f * s, c.y + 0.5f * s, 1.2f * s, 0.3f * s}, 0.08f * s, col);
    } else if (e == "note") {
        circle(P(-0.22f, 0.52f), 0.3f * s, col);
        line(P(0.05f, 0.5f), P(0.05f, -0.8f), std::max(1.5f, 0.12f * s), col);
        poly({P(0.05f, -0.8f), P(0.55f, -0.45f), P(0.55f, -0.2f), P(0.05f, -0.5f)}, col);
    } else if (e == "spade") {
        circle(P(-0.35f, 0.12f), 0.4f * s, col);
        circle(P(0.35f, 0.12f), 0.4f * s, col);
        poly({P(-0.73f, 0.0f), P(0.73f, 0.0f), P(0, -0.88f)}, col);
        poly({P(0, 0.2f), P(0.3f, 0.85f), P(-0.3f, 0.85f)}, col);
    } else if (e == "mountain") {
        poly({P(-0.95f, 0.65f), P(-0.25f, -0.6f), P(0.45f, 0.65f)}, shade(col, -0.2f));
        poly({P(-0.3f, 0.65f), P(0.35f, -0.25f), P(0.95f, 0.65f)}, col);
        poly({P(-0.25f, -0.6f), P(-0.06f, -0.26f), P(-0.44f, -0.26f)}, shade(col, 0.6f));
    } else if (e == "check") {
        polyline({P(-0.7f, 0.05f), P(-0.2f, 0.55f), P(0.75f, -0.55f)}, 0.24f * s, col);
    } else if (e == "infinity") {
        std::vector<V2> pts;
        for (int i = 0; i < 60; i++) {
            float t = 2 * float(M_PI) * i / 60;
            pts.push_back(P(0.9f * std::cos(t), 0.8f * std::sin(t) * std::cos(t)));
        }
        polyline(pts, std::max(1.5f, 0.15f * s), col, true);
    } else if (e == "paw") {
        circle(P(0, 0.3f), 0.38f * s, col);
        for (V2 t : {V2{-0.58f, -0.12f}, V2{-0.22f, -0.5f}, V2{0.22f, -0.5f}, V2{0.58f, -0.12f}}) circle(P(t.x, t.y), 0.17f * s, col);
    } else if (e == "flower") {
        for (int i = 0; i < 6; i++) {
            float a = i * float(M_PI) / 3;
            circle(P(0.5f * std::cos(a), 0.5f * std::sin(a)), 0.3f * s, col);
        }
        circle(c, 0.3f * s, shade(col, 0.5f));
    } else if (e == "ring") {
        ring(c, 0.78f * s, 0.24f * s, col);
    } else if (e == "arrow") {
        poly({P(-0.18f, 0.85f), P(0.18f, 0.85f), P(0.18f, -0.1f), P(-0.18f, -0.1f)}, col);
        poly({P(-0.62f, -0.05f), P(0.62f, -0.05f), P(0, -0.9f)}, col);
    } else if (e == "ghost") {
        circle(P(0, -0.2f), 0.6f * s, col);
        poly({P(-0.6f, -0.2f), P(0.6f, -0.2f), P(0.6f, 0.6f), P(-0.6f, 0.6f)}, col);
        for (float x : {-0.4f, 0.0f, 0.4f}) circle(P(x, 0.62f), 0.2f * s, col);
        if (under.a) {
            circle(P(-0.22f, -0.22f), 0.13f * s, under);
            circle(P(0.22f, -0.22f), 0.13f * s, under);
        }
    } else if (e == "cat") {
        circle(P(0, 0.12f), 0.62f * s, col);
        poly({P(-0.6f, -0.05f), P(-0.55f, -0.85f), P(-0.15f, -0.45f)}, col);
        poly({P(0.6f, -0.05f), P(0.55f, -0.85f), P(0.15f, -0.45f)}, col);
        if (under.a) {
            circle(P(-0.24f, 0.05f), 0.11f * s, under);
            circle(P(0.24f, 0.05f), 0.11f * s, under);
            poly({P(-0.09f, 0.27f), P(0.09f, 0.27f), P(0, 0.38f)}, under);
        }
    } else if (e == "anchor") {
        float w = std::max(1.5f, 0.12f * s);
        ring(P(0, -0.68f), 0.2f * s, 0.09f * s, col);
        line(P(0, -0.48f), P(0, 0.8f), w, col);
        line(P(-0.4f, -0.25f), P(0.4f, -0.25f), w, col);
        std::vector<V2> arc;
        for (int i = 0; i <= 16; i++) {
            float a = float(M_PI) * (0.1f + 0.8f * i / 16);
            arc.push_back(P(0.7f * std::cos(a), 0.15f + 0.65f * std::sin(a)));
        }
        polyline(arc, w, col);
    } else if (e == "key") {
        float w = std::max(1.5f, 0.14f * s);
        ring(P(-0.45f, -0.45f), 0.38f * s, 0.13f * s, col);
        line(P(-0.18f, -0.18f), P(0.75f, 0.75f), w, col);
        line(P(0.45f, 0.45f), P(0.62f, 0.28f), w, col);
        line(P(0.62f, 0.62f), P(0.8f, 0.44f), w, col);
    }
}


// ─── @@ART ──────────────────────────────────────────────────────────────────
// Pixel art made in the workshop (@@SCENE_STUDIO): pieces, decorations, board
// squares, holes and board frames, each with its animations. A drawing is a
// square of size × size pixels; an animation is a list of such frames played
// at `fps` frames per second, in a loop or once.
//
//   assets/art/<id>.json   {"name", "kind", "size", "on stone",
//                           "animations": [{"name", "fps", "loop", "frames"}]}
//   assets/art/<id>.png    the frames: one row per animation (in the order of
//                           the JSON), one column per frame
//
// On screen the frames are drawn from one texture with SDL_SCALEMODE_NEAREST:
// each pixel becomes a crisp square, whatever the zoom (pixel art blurred by
// a linear filter looks wrong).
//
// Rendered drawings ("smooth": true, made by app/tools/sprites, up to 512
// pixels): drawn with a linear filter from a chain of halved textures (the
// level closest to the size on screen, so no shimmering when they are much
// smaller than their pixels). They are not edited in the workshop. A piece
// of this kind is a figurine: "box" = its size in squares, "anchor" = the
// point of the frame placed at the centre of its square (the figure stands
// above it), it carries its own shadow; "white" = the drawing used for the
// white side (the black one is this one), "variant of" marks such a drawing
// (not offered on its own).
struct ArtKind {
    const char* id;
    const char* label;
    std::vector<std::pair<const char*, const char*>> anims;   // (name, label); the first one is the default
};
const std::vector<ArtKind> ART_KINDS = {
    {"piece", "Pi\xC3\xA8" "ce", {{"idle", "Repos"}, {"move", "D\xC3\xA9placement"}, {"blocked", "Bloqu\xC3\xA9"}, {"win", "Victoire"}}},
    {"decor", "D\xC3\xA9" "cor", {{"idle", "Animation"}}},
    {"tile", "Case", {{"idle", "Case"}}},
    {"hole", "Trou", {{"idle", "Trou"}, {"open", "Apparition"}}},
    {"frame", "Cadre", {{"idle", "Cadre"}}},
};
const ArtKind& art_kind(const std::string& id) {
    for (auto& k : ART_KINDS)
        if (id == k.id) return k;
    return ART_KINDS[0];
}

// A pixel: 0xAABBGGRR, i.e. the bytes R, G, B, A in memory (stb_image's
// order, SDL_PIXELFORMAT_ABGR8888 on little-endian machines).
using Pixel = uint32_t;
inline Pixel pack(Rgba c) { return Pixel(c.r) | Pixel(c.g) << 8 | Pixel(c.b) << 16 | Pixel(c.a) << 24; }
inline Rgba unpack(Pixel p) { return {uint8_t(p), uint8_t(p >> 8), uint8_t(p >> 16), uint8_t(p >> 24)}; }

struct ArtAnim {
    std::string name;
    float fps = 8;
    bool loop = true;
    std::vector<std::vector<Pixel>> frames;   // size × size each
    double duration() const { return frames.empty() ? 0 : frames.size() / std::max(0.1f, fps); }
};

fs::path art_dir();

struct Art {
    std::string id, name = "Nouveau dessin", kind = "piece";
    int size = 32;
    bool on_stone = true;          // a piece: drawn on the stone of its side (black or white)
    bool smooth = false;           // rendered: linear filter, halved levels (see above)
    float box = 1.0f, ax = 0.5f, ay = 0.5f;   // a figurine: size in squares, anchor in the frame
    std::string white, variant_of; // the white side's drawing; the drawing this one is a variant of
    std::string plate;             // a figurine: the name written on a plaque at the front of its base, on the board
    int stars = 0;                 // gold stars above the plaque (the Généraux: the rank in the set, 1 to 5)
    std::string theme;             // a decoration: its theme (the editor's decoration window filters by it; "" = the workshop's)
    std::vector<ArtAnim> anims;
    SDL_Texture* tex = nullptr;    // the frames, rebuilt when `dirty`
    std::vector<SDL_Texture*> levels;   // smooth: the sheet halved 1, 2, ... times
    bool dirty = true;
    bool lazy = false;             // rendered sheet whose pixels stay on disk: read from the PNG when the texture is made, then dropped (the frames are empty vectors)
    int cols = 1;                  // frames per row in the texture
    // A lazy sheet's textures come and go (g_art_stream):
    size_t bytes = 0;              // their size on the graphics card
    double used = 0, shown_at = 0; // last drawn; arrived
    bool loading = false, failed = false;
    bool wanted = false;           // a drawing waited for it: it fades in
    // Can be drawn now; else a lazy sheet is asked for, and will be in a few frames.
    bool ready();
    float fade() const;            // its opacity, 0 to 1
    void drop_textures();

    ArtAnim* anim(const std::string& n) {
        for (auto& a : anims)
            if (a.name == n) return &a;
        return nullptr;
    }
    const ArtAnim* anim(const std::string& n) const { return const_cast<Art*>(this)->anim(n); }
    // Every animation of its kind, with at least one frame for the first one.
    void complete() {
        for (auto& [n, label] : art_kind(kind).anims)
            if (!anim(n)) anims.push_back(ArtAnim{n});
        auto& first = *anim(art_kind(kind).anims[0].first);
        if (first.frames.empty()) first.frames.push_back(std::vector<Pixel>(size_t(size) * size, 0));
        // Animations of another kind (the kind changed) are kept but unused.
    }
    // The sheet and, when smooth, its halved levels, in memory (no SDL call: load_arts
    // runs it on every core at start-up, the textures are made later on the main thread).
    struct Level { int w, h; std::vector<Pixel> px; };
    std::vector<Level> pending;
    void build_levels() {
        cols = 1;
        for (auto& a : anims) cols = std::max(cols, int(a.frames.size()));
        int rows = std::max(1, int(anims.size()));
        std::vector<Pixel> sheet(size_t(cols) * size * rows * size, 0);
        if (lazy) {   // the sheet as saved: rows = animations, columns = frames
            int w = 0, h = 0;
            if (unsigned char* px = load_image(art_dir() / (id + ".png"), w, h)) {
                const int cw = std::min(w, cols * size);
                for (int y = 0; y < std::min(h, rows * size); y++)
                    std::memcpy(&sheet[size_t(y) * cols * size], px + size_t(y) * w * 4, size_t(cw) * 4);
                stbi_image_free(px);
            }
        } else
            for (int r = 0; r < int(anims.size()); r++)
                for (int c = 0; c < int(anims[r].frames.size()); c++)
                    for (int y = 0; y < size; y++)
                        std::memcpy(&sheet[(size_t(r) * size + y) * cols * size + size_t(c) * size], &anims[r].frames[c][size_t(y) * size], size * sizeof(Pixel));
        pending.clear();
        int w = cols * size, h = rows * size, fs = size;
        pending.push_back({w, h, std::move(sheet)});
        if (smooth)   // halve while the frames stay even and larger than 16 pixels
            while (fs % 2 == 0 && fs / 2 >= 16) {
                const std::vector<Pixel>& cur = pending.back().px;
                int w2 = w / 2, h2 = h / 2;
                std::vector<Pixel> nx(size_t(w2) * h2);
                for (int y = 0; y < h2; y++)
                    for (int x = 0; x < w2; x++) {
                        // average of 4 pixels with premultiplied alpha (no dark fringes)
                        float r = 0, g = 0, b = 0, al = 0;
                        for (int k = 0; k < 4; k++) {
                            Rgba c = unpack(cur[size_t(2 * y + k / 2) * w + 2 * x + k % 2]);
                            float aa = c.a / 255.0f;
                            r += c.r * aa; g += c.g * aa; b += c.b * aa; al += aa;
                        }
                        Rgba o{0, 0, 0, 0};
                        if (al > 0) o = {uint8_t(r / al + 0.5f), uint8_t(g / al + 0.5f), uint8_t(b / al + 0.5f), uint8_t(al / 4 * 255 + 0.5f)};
                        nx[size_t(y) * w2 + x] = pack(o);
                    }
                pending.push_back({w2, h2, std::move(nx)});
                w = w2; h = h2; fs /= 2;
            }
    }
    void update_texture() {
        if (!dirty && tex) return;
        if (pending.empty()) build_levels();
        if (tex) SDL_DestroyTexture(tex);
        for (SDL_Texture* l : levels) SDL_DestroyTexture(l);
        levels.clear();
        for (size_t i = 0; i < pending.size(); i++) {
            const Level& L = pending[i];
            SDL_Texture* t = SDL_CreateTexture(draw::R, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, L.w, L.h);
            SDL_UpdateTexture(t, nullptr, L.px.data(), L.w * int(sizeof(Pixel)));
            SDL_SetTextureBlendMode(t, SDL_BLENDMODE_BLEND);
            SDL_SetTextureScaleMode(t, smooth ? SDL_SCALEMODE_LINEAR : SDL_SCALEMODE_NEAREST);
            if (i == 0) tex = t;
            else levels.push_back(t);
        }
        pending.clear();
        pending.shrink_to_fit();
        dirty = false;
    }
    // The frame of animation `n` shown `t` seconds after it started (its row
    // and column in the texture), falling back to the first animation when
    // `n` has no frame; nullopt when there is nothing to draw.
    std::optional<SDL_FRect> frame_rect(const std::string& n, double t) {
        const ArtAnim* a = anim(n);
        if (!a || a->frames.empty()) a = anim(art_kind(kind).anims[0].first);
        if (!a || a->frames.empty()) return std::nullopt;
        int k = int(std::floor(std::max(0.0, t) * a->fps));
        int nf = int(a->frames.size());
        k = a->loop ? k % nf : std::min(k, nf - 1);
        if (!ready()) return std::nullopt;
        if (!lazy) update_texture();
        int row = int(a - anims.data());
        return SDL_FRect{float(k * size), float(row * size), float(size), float(size)};
    }
};

// A decoration placed on a puzzle's board.
struct PlacedDecor {
    std::string art;                  // a "decor" drawing
    float x = 4, y = 4, scale = 1;    // its centre, in squares from the top-left corner of the board (a8 side); its size in squares
};

// All the drawings, by id (load_arts; changed by the workshop).
std::map<std::string, std::unique_ptr<Art>> g_arts;
Art* find_art(const std::string& id) {
    auto it = g_arts.find(id);
    return it == g_arts.end() ? nullptr : it->second.get();
}
// A drawing that can be drawn now, or nullptr (none, or still loading: the caller draws the plain look).
Art* ready_art(const std::string& id) {
    Art* art = id.empty() ? nullptr : find_art(id);
    return art && art->ready() ? art : nullptr;
}

// Draws frame `t` of animation `n` of `art` in box `b`.
// A colour multiplying the next drawings (a frozen figurine: icy blue); white: none.
Rgba g_tint{255, 255, 255, 255};
void draw_art(Art& art, const std::string& n, double t, Box b, float alpha = 1, bool flip_h = false) {
    auto src = art.frame_rect(n, t);
    if (!src) return;
    alpha *= art.fade();
    SDL_FRect dst = b.frect();
    SDL_Texture* tex = art.tex;
    if (art.smooth) {   // the smallest level still at least as large as the box
        float k = 1;
        for (SDL_Texture* l : art.levels) {
            if (art.size * k * 0.5f < b.w * 0.95f) break;
            tex = l;
            k *= 0.5f;
        }
        src = SDL_FRect{src->x * k, src->y * k, src->w * k, src->h * k};
    }
    SDL_SetTextureAlphaModFloat(tex, alpha);
    const bool tinted = g_tint.r != 255 || g_tint.g != 255 || g_tint.b != 255;
    if (tinted) SDL_SetTextureColorMod(tex, g_tint.r, g_tint.g, g_tint.b);
    SDL_RenderTextureRotated(draw::R, tex, &*src, &dst, 0, nullptr, flip_h ? SDL_FLIP_HORIZONTAL : SDL_FLIP_NONE);
    if (tinted) SDL_SetTextureColorMod(tex, 255, 255, 255);   // the texture is shared
}
// A board frame: the drawing cut in 3 × 3 (SDL_RenderTexture9Grid): the
// corners keep their shape, the edges stretch along the frame, the centre
// (under the board) fills the rest; `border` is the frame's thickness on screen.
void draw_art_frame(Art& art, double t, Box b, float border) {
    auto src = art.frame_rect("idle", t);
    if (!src) return;
    float third = art.size / 3.0f;
    SDL_FRect dst = b.frect();
    SDL_SetTextureAlphaModFloat(art.tex, 1);
    SDL_RenderTexture9Grid(draw::R, art.tex, &*src, third, third, third, third, border / third, &dst);
}

fs::path art_dir() {          // by value: load_arts and the stream call it from several threads
    return g_paths.assets / "art";
}

// lazy: a rendered sheet (smooth) keeps no frames in memory: only its description is read
// here, its PNG when it is needed (g_art_stream).
bool load_art(const std::string& id, Art& out, bool lazy = false) {
    json j = load_json(art_dir() / (id + ".json"));
    if (!j.is_object()) return false;
    out.id = id;
    out.name = jstr(j, "name", id);
    out.kind = jstr(j, "kind", "piece");
    out.smooth = jbool(j, "smooth", false);
    out.size = std::clamp(int(jnum(j, "size", 32)), 4, out.smooth ? 512 : 128);
    out.on_stone = jbool(j, "on stone", true);
    out.box = jnum(j, "box", 1.0f);
    if (j.contains("anchor") && j["anchor"].is_array() && j["anchor"].size() == 2) {
        if (j["anchor"][0].is_number()) out.ax = j["anchor"][0].get<float>();
        if (j["anchor"][1].is_number()) out.ay = j["anchor"][1].get<float>();
    }
    out.white = jstr(j, "white");
    out.variant_of = jstr(j, "variant of");
    out.plate = jstr(j, "plate");
    out.stars = int(jnum(j, "stars", 0));
    out.theme = jstr(j, "theme");
    out.lazy = lazy && out.smooth;
    int w = 0, h = 0;
    unsigned char* px = out.lazy ? nullptr : load_image(art_dir() / (id + ".png"), w, h);
    if (j.contains("animations") && j["animations"].is_array()) {
        int row = 0;
        for (auto& e : j["animations"]) {
            ArtAnim a;
            a.name = jstr(e, "name", "idle");
            a.fps = std::clamp(jnum(e, "fps", 8), 0.5f, 60.0f);
            a.loop = jbool(e, "loop", true);
            int nf = int(std::clamp(jnum(e, "frames", 0), 0.0f, 256.0f));
            if (out.lazy) a.frames.resize(nf);   // the count only
            else for (int c = 0; c < nf; c++) {
                std::vector<Pixel> f(size_t(out.size) * out.size, 0);
                if (px)
                    for (int y = 0; y < out.size; y++)
                        for (int x = 0; x < out.size; x++) {
                            int sx = c * out.size + x, sy = row * out.size + y;
                            if (sx < w && sy < h) std::memcpy(&f[size_t(y) * out.size + x], px + (size_t(sy) * w + sx) * 4, 4);
                        }
                a.frames.push_back(std::move(f));
            }
            out.anims.push_back(std::move(a));
            row++;
        }
    }
    if (px) stbi_image_free(px);
    out.complete();
    out.dirty = true;
    return true;
}

bool save_art(Art& art) {
    if (art.id.empty()) {
        std::string base = slug(art.name), id = base;
        for (int k = 2; fs::exists(art_dir() / (id + ".json")); k++) id = base + "_" + std::to_string(k);
        art.id = id;
    }
    int cols = 1, rows = std::max(1, int(art.anims.size()));
    for (auto& a : art.anims) cols = std::max(cols, int(a.frames.size()));
    std::vector<Pixel> sheet(size_t(cols) * art.size * rows * art.size, 0);
    json anims = json::array();
    for (int r = 0; r < int(art.anims.size()); r++) {
        auto& a = art.anims[r];
        anims.push_back({{"name", a.name}, {"fps", a.fps}, {"loop", a.loop}, {"frames", a.frames.size()}});
        for (int c = 0; c < int(a.frames.size()); c++)
            for (int y = 0; y < art.size; y++)
                std::memcpy(&sheet[(size_t(r) * art.size + y) * cols * art.size + size_t(c) * art.size], &a.frames[c][size_t(y) * art.size], art.size * sizeof(Pixel));
    }
    std::error_code ec;
    fs::create_directories(art_dir(), ec);
    bool ok = stbi_write_png((art_dir() / (art.id + ".png")).string().c_str(), cols * art.size, rows * art.size, 4, sheet.data(), cols * art.size * 4) != 0;
    json j = {{"name", art.name}, {"kind", art.kind}, {"size", art.size}, {"on stone", art.on_stone}, {"animations", anims}};
    if (!art.theme.empty()) j["theme"] = art.theme;
    return ok && write_file(art_dir() / (art.id + ".json"), j.dump(2));
}

// The rendered sheets (figurines, decorations) on the graphics card. All of them together
// would take 4.5 GB, and a board shows one set (about 350 MB): a sheet is loaded when a
// drawing first needs it (Art::ready), or a little ahead (request_art: the chosen board's
// set, App::prefetch_arts). Worker threads decode the PNG and make its halved levels, the
// main thread sends them to the graphics card a few milliseconds per frame (pump_arts).
// Beyond ART_BUDGET bytes, the sheets not drawn for ART_KEEP seconds are dropped, the
// oldest first; they come back the same way. A sheet that arrives after it was needed
// fades in (Art::fade).
constexpr size_t ART_BUDGET = size_t(768) << 20;
constexpr double ART_KEEP = 5;
struct ArtStream {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::string> queue;   // to decode: what is drawn now first, then what may come
    std::deque<std::pair<std::string, std::unique_ptr<Art>>> ready;   // decoded, waiting for their texture (nullptr: failed)
    bool stop = false;
    int waiting = 0;                 // asked for, not yet on the graphics card (main thread)
    size_t bytes = 0;                // on the graphics card (main thread)
    std::vector<std::jthread> pool;
} g_art_stream;
bool g_art_sync = false;             // the tests' screenshots: a sheet is loaded at once, the picture must not depend on the timing

// A sheet decoded, with its levels, in an Art of its own (any thread); nullptr if it cannot be read.
std::unique_ptr<Art> decode_art(const std::string& id) {
    auto art = std::make_unique<Art>();
    int w, h, n;
    if (!load_art(id, *art, true) || !stbi_info((art_dir() / (id + ".png")).string().c_str(), &w, &h, &n)) return nullptr;
    art->build_levels();
    return art;
}
// Main thread: textures made for the sheet `id` (its size in bytes), into the table.
void place_art(const std::string& id, std::vector<SDL_Texture*> made, size_t bytes) {
    Art* art = find_art(id);
    if (!art || !art->lazy || art->tex) {   // erased or replaced meanwhile (the workshop, an import)
        for (SDL_Texture* t : made) SDL_DestroyTexture(t);
        return;
    }
    art->tex = made[0];
    art->levels.assign(made.begin() + 1, made.end());
    art->dirty = false;
    art->loading = false;
    art->bytes = bytes;
    art->used = art->shown_at = now_seconds();
    g_art_stream.bytes += bytes;
}
// Main thread: asks for the textures of a sheet; urgent: it is being drawn.
void request_art(Art& art, bool urgent) {
    if (!art.lazy || art.tex || art.failed) return;
    auto& st = g_art_stream;
    if (g_art_sync) {
        auto d = decode_art(art.id);
        if (!d) { art.failed = true; return; }
        size_t bytes = 0;
        for (auto& L : d->pending) bytes += L.px.size() * sizeof(Pixel);
        d->update_texture();
        std::vector<SDL_Texture*> made{d->tex};
        made.insert(made.end(), d->levels.begin(), d->levels.end());
        place_art(art.id, made, bytes);
        art.shown_at = 0;
        return;
    }
    if (art.loading) {
        if (!urgent || art.wanted) return;
        std::lock_guard lock(st.m);   // asked for ahead, needed now: before the others
        if (auto it = std::find(st.queue.begin(), st.queue.end(), art.id); it != st.queue.end()) {
            st.queue.erase(it);
            st.queue.push_front(art.id);
        }
        art.wanted = true;
        return;
    }
    art.loading = true;
    art.wanted = urgent;
    st.waiting++;
    if (st.pool.empty()) {   // half the cores: the interface and the AIs keep the others
        const unsigned nt = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
        for (unsigned t = 0; t < nt; t++)
            st.pool.emplace_back([&st] {
                std::unique_lock lock(st.m);
                for (;;) {
                    st.cv.wait(lock, [&] { return st.stop || !st.queue.empty(); });
                    if (st.stop) return;
                    const std::string id = std::move(st.queue.front());
                    st.queue.pop_front();
                    lock.unlock();
                    auto art = decode_art(id);
                    lock.lock();
                    st.ready.push_back({id, std::move(art)});
                }
            });
    }
    {
        std::lock_guard lock(st.m);
        if (urgent) st.queue.push_front(art.id);
        else st.queue.push_back(art.id);
    }
    st.cv.notify_one();
}
bool Art::ready() {
    if (!lazy) return true;
    if (!tex) request_art(*this, true);
    if (!tex) return false;
    used = now_seconds();
    return true;
}
float Art::fade() const {
    return lazy && wanted ? float(std::clamp((now_seconds() - shown_at) / 0.2, 0.0, 1.0)) : 1.0f;
}
// The table of the drawings, at start-up: their descriptions, and the pixels of the
// workshop's small drawings (it edits them). The rendered sheets keep no pixels.
void load_arts() {
    std::vector<std::string> ids;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(art_dir(), ec))
        if (e.path().extension() == ".json") ids.push_back(e.path().stem().string());
    std::vector<std::unique_ptr<Art>> arts(ids.size());
    std::vector<char> ok(ids.size(), 0);
    std::atomic<size_t> next{0};
    const unsigned nt = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
    {
        std::vector<std::jthread> pool;
        for (unsigned t = 0; t < nt; t++)
            pool.emplace_back([&] {
                for (size_t i; (i = next.fetch_add(1)) < ids.size();) {
                    arts[i] = std::make_unique<Art>();
                    ok[i] = load_art(ids[i], *arts[i], true);
                }
            });
    }
    for (size_t i = 0; i < ids.size(); i++)
        if (ok[i]) g_arts[ids[i]] = std::move(arts[i]);
}
// Main thread, each frame: the decoded sheets onto the graphics card, for about `budget`
// seconds. A big sheet (up to 60 ms in one go under WSL) is sent in bands of ~1.5 MB over
// several frames (big enough for an efficient transfer, small enough for a smooth frame).
// Then the oldest sheets are dropped, beyond ART_BUDGET. True when nothing is on its way.
bool pump_arts(double budget) {
    auto& st = g_art_stream;
    static std::pair<std::string, std::unique_ptr<Art>> cur;   // the sheet being sent
    static size_t level = 0, bytes = 0;
    static int row = 0;
    static std::vector<SDL_Texture*> made;
    const double t0 = now_seconds();
    while (st.waiting > 0 && now_seconds() - t0 < budget) {
        if (!cur.second) {
            {
                std::lock_guard lock(st.m);
                if (st.ready.empty()) break;
                cur = std::move(st.ready.front());
                st.ready.pop_front();
            }
            if (!cur.second) {
                if (Art* art = find_art(cur.first)) { art->failed = true; art->loading = false; }
                st.waiting--;
                continue;
            }
            level = bytes = 0;
            row = 0;
            made.clear();
        }
        Art& art = *cur.second;
        const Art::Level& L = art.pending[level];
        if (row == 0) {
            SDL_Texture* t = SDL_CreateTexture(draw::R, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, L.w, L.h);
            SDL_SetTextureBlendMode(t, SDL_BLENDMODE_BLEND);
            SDL_SetTextureScaleMode(t, SDL_SCALEMODE_LINEAR);
            made.push_back(t);
            bytes += L.px.size() * sizeof(Pixel);
        }
        const int band = std::max(16, int((1536 * 1024) / (size_t(L.w) * sizeof(Pixel))));
        const int n = std::min(band, L.h - row);
        const SDL_Rect r{0, row, L.w, n};
        SDL_UpdateTexture(made.back(), &r, L.px.data() + size_t(row) * L.w, L.w * int(sizeof(Pixel)));
        row += n;
        if (row < L.h) continue;
        row = 0;
        if (++level < art.pending.size()) continue;
        place_art(cur.first, std::move(made), bytes);   // complete
        made.clear();
        cur = decltype(cur){};
        st.waiting--;
#ifdef __GLIBC__
        if (st.waiting == 0) malloc_trim(0);   // the freed pixels go back to the system (glibc keeps them otherwise)
#endif
    }
    if (st.bytes > ART_BUDGET) {
        std::vector<Art*> old;
        for (auto& [id, art] : g_arts)
            if (art->lazy && art->tex && t0 - art->used > ART_KEEP) old.push_back(art.get());
        std::sort(old.begin(), old.end(), [](Art* x, Art* y) { return x->used < y->used; });
        for (Art* art : old) {
            if (st.bytes <= ART_BUDGET) break;
            art->drop_textures();
        }
    }
    return st.waiting == 0;
}
void Art::drop_textures() {
    if (tex) SDL_DestroyTexture(tex);
    for (SDL_Texture* l : levels) SDL_DestroyTexture(l);
    tex = nullptr;
    levels.clear();
    dirty = true;
    g_art_stream.bytes -= bytes;
    bytes = 0;
}
void stop_art_stream() {
    {
        std::lock_guard lock(g_art_stream.m);
        g_art_stream.stop = true;
    }
    g_art_stream.cv.notify_all();
    g_art_stream.pool.clear();
}
// The drawings of a kind, by name (smooth_too: also the rendered ones, which
// the workshop does not edit; never the white variants).
std::vector<Art*> arts_of(const std::string& kind, bool smooth_too = true) {
    std::vector<Art*> v;
    for (auto& [id, a] : g_arts)
        if (a->kind == kind && (smooth_too || !a->smooth) && a->variant_of.empty()) v.push_back(a.get());
    std::sort(v.begin(), v.end(), [](Art* x, Art* y) { return x->name < y->name; });
    return v;
}
// The pieces of the workshop are sprites too ("art:<id>", category
// "Mes dessins"): the sprite picker, the themes scene and the puzzles use
// them like the others.
void register_art_sprites(std::vector<SpriteDef>& sprites) {
    sprites.erase(std::remove_if(sprites.begin(), sprites.end(), [](const SpriteDef& sp) { return sp.id.rfind("art:", 0) == 0; }), sprites.end());
    for (Art* a : arts_of("piece", false)) {
        SpriteDef sp;
        sp.id = "art:" + a->id;
        sp.name = a->name;
        sp.category = "Mes dessins";
        sp.art = a->id;
        sp.emblem = "none";
        sprites.push_back(sp);
    }
    link_sprites(sprites);
}

// Classic stones without any sign: black or white by the side.
//   go       slate and shell: biconvex, a broad soft light, a darker rim
//   flat     a flat counter with a thin edge
//   checkers a draughts piece: flat, two grooves
//   glass    a glass bead: deep colour, a sharp highlight, light through it
//   marble   polished stone with a few soft veins
void draw_plain_stone(const std::string& style, int side, V2 c, float r, float alpha) {
    using namespace draw;
    const bool B = side == BLACK;
    auto A = [&](Rgba k) { return with_alpha(k, alpha); };
    V2 light = c + V2{-r * 0.35f, -r * 0.4f};
    if (style == "go") {
        if (B) circle_lit(c, r, light, A(hex(0x4a4e55)), A(hex(0x050608)));
        else circle_lit(c, r, light, A(hex(0xffffff)), A(hex(0xc9c4b6)));
        ring(c, r, r * 0.10f, A(hex(0x000000, 0)), A(hex(0x000000, B ? 90 : 45)));     // the rim turns away
        circle(c + V2{-r * 0.28f, -r * 0.34f}, r * 0.42f, A(hex(0xffffff, B ? 45 : 110)), A(hex(0xffffff, 0)), r * 0.3f);
    } else if (style == "flat") {
        circle(c, r, A(B ? hex(0x111318) : hex(0xb8bcc4)));
        circle(c, r * 0.9f, A(B ? hex(0x262a31) : hex(0xf4f5f7)));
        circle(c + V2{-r * 0.2f, -r * 0.25f}, r * 0.55f, A(hex(0xffffff, B ? 18 : 40)), A(hex(0xffffff, 0)), r * 0.4f);
    } else if (style == "checkers") {
        Rgba face = B ? hex(0x23262c) : hex(0xeeeae0), edge = B ? hex(0x0b0c0f) : hex(0xb3ad9e);
        circle(c, r, A(edge));
        circle_lit(c, r * 0.93f, light, A(shade(face, 0.10f)), A(face));
        for (float k : {0.72f, 0.48f}) {   // grooves: a dark line with a light line under it
            ring(c, r * k, r * 0.035f, A(with_alpha(edge, 0.9f)));
            ring(c, r * k - r * 0.035f, r * 0.025f, A(hex(0xffffff, B ? 25 : 120)));
        }
    } else if (style == "glass") {
        if (B) circle_lit(c, r, c + V2{r * 0.3f, r * 0.35f}, A(hex(0x3a4150)), A(hex(0x020306)));   // light comes out at the bottom
        else circle_lit(c, r, c + V2{r * 0.3f, r * 0.35f}, A(hex(0xffffff)), A(hex(0xd5dbe4)));
        ring(c, r, r * 0.06f, A(hex(0xffffff, B ? 40 : 70)), A(hex(0x000000, B ? 60 : 30)));
        circle(c + V2{-r * 0.36f, -r * 0.42f}, r * 0.20f, A(hex(0xffffff, 230)), A(hex(0xffffff, 0)), r * 0.10f);
        circle(c + V2{r * 0.30f, r * 0.42f}, r * 0.16f, A(hex(0xffffff, B ? 40 : 90)), A(hex(0xffffff, 0)), r * 0.12f);
    } else {   // marble
        if (B) circle_lit(c, r, light, A(hex(0x3d3f46)), A(hex(0x0c0d10)));
        else circle_lit(c, r, light, A(hex(0xfbfaf7)), A(hex(0xcfcac0)));
        Rgba vein = B ? hex(0x8a8f99, 70) : hex(0x8c8576, 80);
        for (int i = 0; i < 3; i++) {   // veins: a few gentle curves inside the stone
            std::vector<V2> pts;
            float y0 = (-0.45f + 0.45f * i) * r, ph = 1.3f * i;
            for (int k = 0; k <= 40; k++) {
                float x = (-0.85f + 1.7f * k / 40) * r, y = y0 + std::sin(x / r * 3.1f + ph) * r * 0.14f + x * 0.25f;
                if (x * x + y * y < r * r * 0.80f) pts.push_back(c + V2{x, y});
            }
            if (pts.size() > 1) polyline(pts, r * 0.035f, A(vein));
        }
        circle(c + V2{-r * 0.3f, -r * 0.36f}, r * 0.3f, A(hex(0xffffff, B ? 60 : 130)), A(hex(0xffffff, 0)), r * 0.2f);
    }
}

// Draws a piece of `side` with sprite `sp`, centred at c, radius r.
// lift: 0 on the board, up to 1 when picked up (bigger, higher shadow).
// time: seconds, for the halo's pulse.
// halo: no longer used (the sprites tell who is who; a sprite can still ask
// for a halo in sprites.json).
// state, state_t: a drawing of the workshop plays its animation `state`
// ("idle", "move", "blocked", "win"), started `state_t` seconds ago (the
// other sprites ignore them).
// The campaign's badges (App::campaign_look): one per AI beaten in the level being
// played (none at the start of a level), in a small row along the front of the base of
// the player's figurine, twinkling; once the campaign is won, the stars of the last level.
// They show what the level wins (g_human_badge = the level, 0..5): bronze stars, silver
// stars, gold stars, shields like the armour's (red, the eight-armed star), swords, dazzling stars (whiter, longer glints).
int g_human_stars = 0;
int g_human_badge = 0;
int g_human_exploit = 0;   // the best Exploit (@@EXPLOIT), on a plate on the base (draw_exploit_plate)
bool g_human_exploit_pure = false;   // a pure one: the plate is gold, else silver
int g_human_puzzles = 0;   // @@MEDALS: the puzzles of the levels finished without a hint, on a medal on the breastplate
// Squash and stretch of the next figurines drawn (the free jump's crouch, take-off and
// landing): widths × x, heights × y, around the point the figurine stands on.
V2 g_squash{1, 1};
TextEngine* g_text = nullptr;   // the application's text engine, for the drawings that write (the plate)
// A five-pointed gold star with a dark edge (the fonts have no star glyph).
void draw_star(V2 c, float r, float alpha = 1, uint32_t col = 0xffd45a) {
    std::vector<V2> pts, in;
    for (int k = 0; k < 10; k++) {
        float a = -float(M_PI) / 2 + k * float(M_PI) / 5, rr = (k % 2 ? 0.45f : 1.0f);
        pts.push_back(c + V2{std::cos(a), std::sin(a)} * (r * 1.3f * rr));
        in.push_back(c + V2{std::cos(a), std::sin(a)} * (r * rr));
    }
    draw::poly_around(c, pts, hex(0x2a1e14, uint8_t(220 * alpha)));
    draw::poly_around(c, in, with_alpha(hex(col), alpha));
}
// A small oval shield like the armour's (the campaign's level 4): a cream rim, a red face with a ring of
// studs, a cream eight-armed star with an orange heart.
void draw_shield_icon(V2 c, float r, float alpha = 1) {
    auto oval = [&](float k) {
        std::vector<V2> pts;
        for (int i = 0; i < 28; i++) {
            const float th = float(2 * M_PI) * i / 28;
            pts.push_back(c + V2{0.82f * std::cos(th), std::sin(th)} * (r * k));
        }
        return pts;
    };
    const Rgba cream = hex(0xf4e7c6, uint8_t(255 * alpha)), red = hex(0xc4202c, uint8_t(255 * alpha)), dot = hex(0xff6a3d, uint8_t(255 * alpha));
    draw::poly_around(c, oval(1.18f), hex(0x2a1e14, uint8_t(220 * alpha)));
    draw::poly_around(c, oval(1.0f), cream);
    draw::poly_around(c, oval(0.8f), red);
    if (r >= 6)   // the ring of studs, where it can be seen
        for (int i = 0; i < 8; i++) {
            const float th = float(2 * M_PI) * (i + 0.5f) / 8;
            draw::circle(c + V2{0.53f * std::cos(th), 0.66f * std::sin(th)} * r, r * 0.07f, dot);
        }
    for (int i = 0; i < 4; i++) {   // the eight-armed star, its heart orange
        const float th = float(M_PI) * i / 4;
        const V2 d = V2{std::cos(th), std::sin(th)} * (r * 0.5f);
        draw::line(c - d, c + d, r * 0.17f, cream);
    }
    draw::circle(c, r * 0.14f, dot);
}
// A small sword, point down, its blade silver, its guard and pommel gold (the campaign's level 5).
void draw_sword_icon(V2 c, float r, float alpha = 1, uint32_t col = 0xffd45a) {
    const Rgba edge = hex(0x2a1e14, uint8_t(220 * alpha)), gold_ = with_alpha(hex(col), alpha);
    const V2 tip = c + V2{0, 1.25f * r}, guard = c + V2{0, -0.45f * r}, top = c + V2{0, -1.05f * r};
    draw::line(tip, guard, r * 0.55f, edge);
    draw::line(tip, guard, r * 0.32f, with_alpha(hex(0xe8ecf2), alpha));
    draw::line(guard - V2{0.7f * r, 0}, guard + V2{0.7f * r, 0}, r * 0.42f, edge);
    draw::line(guard - V2{0.62f * r, 0}, guard + V2{0.62f * r, 0}, r * 0.24f, gold_);
    draw::line(guard, top, r * 0.4f, edge);
    draw::line(guard, top, r * 0.22f, with_alpha(hex(0x6b4423), alpha));
    draw::circle(top, r * 0.3f, edge);
    draw::circle(top, r * 0.2f, gold_);
}
constexpr uint32_t CAMP_BADGE_COLORS[6] = {0xcd8a48, 0xdfe4ec, 0xffd45a, 0xffd45a, 0xffd45a, 0xfff4c2};
// The badge of a campaign level (level 0..5) at c: a star, a shield (level 3), a sword (level 4).
void draw_camp_badge(int level, V2 c, float r, float alpha = 1) {
    const uint32_t col = CAMP_BADGE_COLORS[std::clamp(level, 0, 5)];
    if (level == 3) draw_shield_icon(c, r * 1.1f, alpha);
    else if (level == 4) draw_sword_icon(c, r * 1.1f, alpha, col);
    else draw_star(c, r, alpha, col);
}
// @@MEDALS ─ A level's medal (1 bronze, 2 silver, 3 gold) at c, disc radius r: its ribbon
// above (green, blue, red with a white stripe), a dark edge, the metal with a rim and a
// star, a soft highlight top left and, now and then, a glint.
constexpr uint32_t MEDAL_COLORS[4] = {0x6b6f78, 0xcd8a48, 0xdfe4ec, 0xffd45a};
constexpr uint32_t MEDAL_RIBBONS[4] = {0x555a63, 0x2f8a4a, 0x2f5fb0, 0xc8361f};
const char* const MEDAL_NAMES[4] = {"", "m\xC3\xA9" "daille de bronze", "m\xC3\xA9" "daille d'argent", "m\xC3\xA9" "daille d'or"};
void draw_medal(V2 c, float r, int medal, float alpha = 1, double time = 0, bool ribbon = true, const std::string& label = "") {
    medal = std::clamp(medal, 0, 3);
    const Rgba metal = hex(MEDAL_COLORS[medal]), edge = hex(0x2a1e14, uint8_t(225 * alpha));
    if (ribbon) {   // two straps meeting behind the disc
        draw::Batch b;
        const Rgba rc = with_alpha(hex(MEDAL_RIBBONS[medal]), alpha), white = hex(0xf2efe6, uint8_t(255 * alpha));
        for (int sgn : {-1, 1}) {
            const V2 top{c.x + sgn * r * 0.95f, c.y - r * 2.3f}, bot{c.x + sgn * r * 0.15f, c.y - r * 0.4f};
            const V2 d = V2{r * 0.36f, 0};
            b.quad(top - d * 1.12f, top + d * 1.12f, bot + d * 1.12f, bot - d * 1.12f, edge);
            b.quad(top - d, top + d, bot + d, bot - d, rc, shade(rc, -0.25f));
            b.quad(top - d * 0.25f, top + d * 0.25f, bot + d * 0.25f, bot - d * 0.25f, white, shade(white, -0.2f));
        }
        b.flush();
    }
    draw::circle(c, r * 1.1f, edge);
    draw::circle(c, r, with_alpha(shade(metal, 0.15f), alpha), with_alpha(shade(metal, -0.25f), alpha), r * 0.9f);
    draw::ring(c, r * 0.82f, std::max(1.0f, r * 0.07f), with_alpha(shade(metal, -0.35f), alpha), with_alpha(shade(metal, 0.3f), alpha));
    static constexpr uint32_t STARS[4] = {0x9aa0aa, 0xf0b888, 0xffffff, 0xfff0b0};
    if (label.empty() || !g_text) draw_star(c, r * 0.42f, alpha, STARS[medal]);
    else {   // a number engraved instead of the star, smaller as it grows longer
        const float fs = r * (label.size() <= 2 ? 0.95f : 0.75f);
        g_text->draw(Font::Black, fs, label, {c.x, c.y - fs * 0.62f}, hex(0x5a3a0c, uint8_t(255 * alpha)), Align::Center);
    }
    draw::circle(c + V2{-r * 0.32f, -r * 0.36f}, r * 0.45f, hex(0xffffff, uint8_t(70 * alpha)), hex(0xffffff, 0), r * 0.45f);
    const float glint = std::pow(std::max(0.0f, float(std::sin(time * 1.1 + c.x * 0.01))), 14.0f);
    if (glint > 0.02f && medal > 0) {
        const V2 g = c + V2{r * 0.45f, -r * 0.5f};
        const float L = r * 0.9f * glint, wd = std::max(1.0f, r * 0.06f);
        const Rgba wc = hex(0xfffbe8, uint8_t(255 * alpha * glint));
        draw::line(g - V2{L, 0}, g + V2{L, 0}, wd, wc);
        draw::line(g - V2{0, L}, g + V2{0, L}, wd, wc);
    }
}
// The best Exploit engraved on a small plate, gold (a pure one) or silver, at the front of the base (c: the base's
// top, size: the figurine's box); only where the figurine is big enough to read it.
void draw_exploit_plate(V2 c, float size, float alpha) {
    if (g_human_exploit <= 0 || size < 150 || !g_text) return;
    TextEngine& text = *g_text;
    const float fs = size * 0.045f;
    const std::string label = std::to_string(g_human_exploit);
    const float w = text.width(Font::Black, fs, label) + fs * 1.2f, h = fs * 1.45f;
    const Box b{c.x - w / 2, c.y + size * 0.075f, w, h};
    const bool gold = g_human_exploit_pure;
    draw::round_box(b, h * 0.25f, hex(gold ? 0x2a1e14 : 0x1d2127, uint8_t(235 * alpha)));
    draw::round_frame(b, h * 0.25f, std::max(1.0f, size * 0.004f), hex(gold ? 0xd9a441 : 0x9aa5b1, uint8_t(240 * alpha)));
    text.draw(Font::Black, fs, label, {b.center().x, b.y + h * 0.12f}, hex(gold ? 0xffe28a : 0xdfe5ec, uint8_t(255 * alpha)), Align::Center);
}
// @@MEDALS ─ The puzzles' medal pinned on the breastplate of the player's figurine (c: the base's
// top, size: the figurine's box; flip: mirrored): gold, on its ribbon, the number of puzzles of
// the levels finished without a hint engraved on it (the star where it is too small to read).
void draw_puzzle_medal(V2 c, float size, bool flip, float alpha, double time) {
    if (g_human_puzzles <= 0) return;
    const V2 m{c.x + (flip ? -1 : 1) * size * 0.105f, c.y - size * 0.105f};
    draw_medal(m, size * 0.034f, 3, alpha, time, true, size >= 150 ? std::to_string(g_human_puzzles) : "");
}
// A tick (the fonts have no check-mark glyph either).
void draw_tick(V2 c, float r, Rgba col) {
    draw::line(c + V2{-r * 0.55f, 0}, c + V2{-r * 0.12f, r * 0.45f}, r * 0.32f, col);
    draw::line(c + V2{-r * 0.12f, r * 0.45f}, c + V2{r * 0.6f, -r * 0.5f}, r * 0.32f, col);
}
void draw_base_stars(V2 c, float size, int n, float alpha, double time) {
    for (int i = 0; i < n; i++) {
        // along the front half of the base's rim (the base's top is at c: build.py anchor)
        float th = float(M_PI) * (n == 1 ? 0.5f : 0.14f + 0.72f * i / (n - 1));
        V2 sc = c + V2{std::cos(th) * size * 0.255f, std::sin(th) * size * 0.128f + size * 0.04f};
        // each star twinkles in its own rhythm: it swells a little, and now and then
        // a white glint (a thin cross) flares over it
        float ph = float(time * (1.3 + 0.17 * i) + i * 1.9);
        float tw = 0.5f + 0.5f * std::sin(ph);
        draw_camp_badge(g_human_badge, sc, size * 0.019f * (0.9f + 0.2f * tw), alpha);
        const bool dazzling = g_human_badge == 5;
        float glint = std::pow(std::max(0.0f, std::sin(ph * 0.5f + 0.7f)), dazzling ? 6.0f : 12.0f);
        if (glint > 0.02f) {
            float L = size * (dazzling ? 0.075f : 0.05f) * glint, wd = size * 0.0035f;
            Rgba wc = hex(0xfffbe8, uint8_t(255 * alpha * glint));
            draw::line(sc - V2{L, 0}, sc + V2{L, 0}, wd, wc);
            draw::line(sc - V2{0, L}, sc + V2{0, L}, wd, wc);
        }
    }
}

// A block of ice around a frozen figurine standing at c (q: the square; grow: the
// figurine's size): the picture of app/tools/fx/ice_block.py (a cube seen a little from
// above, clear in the middle, frosty at the edges, cracked, a snow drift at its foot),
// and a glint that flares now and then on its top left corner.
void draw_ice_block(V2 c, float q, float grow, double now, int seed) {
    using namespace draw;
    SDL_Texture* tex = scenery_texture("fx_ice_block.png");
    const float tw = q * 1.2f * std::max(1.0f, grow), th = tw * 448.0f / 384.0f;   // the picture's 384 × 448
    const Box b{c.x - tw * 0.445f, c.y + q * 0.3f - th * 0.86f, tw, th};           // the front face over the figurine, the snow at its foot
    if (tex) {
        SDL_FRect dst = b.frect();
        SDL_RenderTexture(R, tex, nullptr, &dst);
    }
    // the glint: a four-pointed star with a halo on the front face's top left corner
    const float ph = float(std::fmod(now * 0.45 + seed * 0.17, 1.0));
    const float f = std::pow(std::max(0.0f, std::sin(ph * float(M_PI))), 6.0f);
    if (f > 0.03f) {
        const V2 p{b.x + tw * 0.06f, b.y + th * 0.255f};
        const float L = q * 0.32f * f;
        circle(p, q * 0.12f * f, hex(0xffffff, uint8_t(200 * f)), hex(0xffffff, 0), q * 0.08f);
        line(p - V2{L, 0}, p + V2{L, 0}, q * 0.018f, hex(0xffffff, uint8_t(255 * f)));
        line(p - V2{0, L * 0.8f}, p + V2{0, L * 0.8f}, q * 0.018f, hex(0xffffff, uint8_t(255 * f)));
        line(p - V2{L, L} * 0.35f, p + V2{L, L} * 0.35f, q * 0.01f, hex(0xffffff, uint8_t(180 * f)));
        line(p - V2{L, -L} * 0.35f, p + V2{L, -L} * 0.35f, q * 0.01f, hex(0xffffff, uint8_t(180 * f)));
    }
}

void draw_piece(const SpriteDef& sp, int side, V2 c, float r, float lift = 0, double time = 0, float alpha = 1, bool halo = false,
                const char* state = "idle", double state_t = -1, bool flip = false) {
    using namespace draw;
    if (side == WHITE && sp.white_alt) {   // a set of pieces: its white unit
        draw_piece(*sp.white_alt, side, c, r, lift, time, alpha, halo, state, state_t, flip);
        return;
    }
    r *= 1 + 0.08f * lift;
    Art* art = sp.art.empty() ? nullptr : find_art(sp.art);
    Art* drawn = art;
    if (art && side == WHITE && !art->white.empty())   // a rendered figurine: the white side's drawing
        if (Art* w = find_art(art->white)) drawn = w;
    if (art && art->smooth && !drawn->failed) {   // it has its own base and shadow
        float size = 2.5f * r * art->box;      // r = 0.4 square
        float ay = art->ay;
        if (state_t >= 0) size *= sp.grow;     // on the board, the weak small, the strong imposing
        if (state_t < 0) {   // not on a board (panels, lists, the picker): the whole figurine around c
            size *= 0.72f;
            ay = 0.6f;
        }
        Box b{c.x - size * (flip ? 1 - art->ax : art->ax), c.y - size * ay, size, size};
        if (g_squash.x != 1 || g_squash.y != 1) {   // squashed or stretched around where it stands
            const float fx = flip ? 1 - art->ax : art->ax;
            b = {c.x - size * fx * g_squash.x, c.y - size * ay * g_squash.y, size * g_squash.x, size * g_squash.y};
        }
        draw_art(*drawn, state, state_t >= 0 ? state_t : time, b, alpha, flip);
        if (art->id == "fig_human" || art->id.rfind("fig_human_a", 0) == 0) {   // the campaign's badges, the best Exploit
            const V2 base_top{b.x + size * (flip ? 1 - art->ax : art->ax), b.y + size * ay};
            if (g_human_stars > 0) draw_base_stars(base_top, size, g_human_stars, alpha, time);
            draw_exploit_plate(base_top, size, alpha);
            draw_puzzle_medal(base_top, size, flip, alpha, time);
        }
        return;
    }
    // Shadow.
    float soff = r * (0.10f + 0.25f * lift);
    circle(c + V2{soff * 0.4f, soff}, r * (1.0f + 0.05f * lift), hex(0x000000, uint8_t(110 * alpha)), hex(0x000000, 0), r * 0.35f);
    (void)halo;
    if (sp.halo) {
        float p = 0.5f + 0.5f * float(std::sin(time * 3.0));
        ring(c, r * (1.18f + 0.05f * p), r * 0.10f, with_alpha(sp.halo_color, (0.35f + 0.35f * p) * alpha));
    }
    if (sp.texture) {
        SDL_FRect dst{c.x - r, c.y - r, 2 * r, 2 * r};
        SDL_SetTextureAlphaModFloat(sp.texture, alpha);
        SDL_RenderTexture(R, sp.texture, nullptr, &dst);
        return;
    }
    if (art) {
        double t = state_t >= 0 ? state_t : time;
        if (art->on_stone) {   // the stone tells the side; the drawing sits on it
            V2 light = c + V2{-r * 0.35f, -r * 0.4f};
            if (side == BLACK) circle_lit(c, r, light, with_alpha(hex(0x5b6170), alpha), with_alpha(hex(0x0a0c11), alpha));
            else circle_lit(c, r, light, with_alpha(hex(0xffffff), alpha), with_alpha(hex(0xb9bec8), alpha));
            draw_art(*art, state, t, {c.x - r * 0.78f, c.y - r * 0.78f, r * 1.56f, r * 1.56f}, alpha);
        } else {
            draw_art(*art, state, t, {c.x - r * 1.1f, c.y - r * 1.1f, r * 2.2f, r * 2.2f}, alpha);
        }
        return;
    }
    if (!sp.style.empty()) { draw_plain_stone(sp.style, side, c, r, alpha); return; }
    // The stone: lit from the top left.
    V2 light = c + V2{-r * 0.35f, -r * 0.4f};
    if (side == BLACK)
        circle_lit(c, r, light, with_alpha(hex(0x5b6170), alpha), with_alpha(hex(0x0a0c11), alpha));
    else
        circle_lit(c, r, light, with_alpha(hex(0xffffff), alpha), with_alpha(hex(0xb9bec8), alpha));
    // The ring (the player's metal).
    ring(c, r * 0.97f, r * 0.17f, with_alpha(sp.ring_top, alpha), with_alpha(sp.ring_bottom, alpha));
    ring(c, r * 0.80f, r * 0.025f, with_alpha(hex(0x000000, 70), alpha));
    // Specular highlight.
    circle(c + V2{-r * 0.32f, -r * 0.38f}, r * 0.22f, with_alpha(hex(0xffffff, side == BLACK ? 70 : 150), alpha), with_alpha(hex(0xffffff, 0), alpha), r * 0.12f);
    // The emblem, with a small shadow; darker on the white stone.
    Rgba ec = side == BLACK ? sp.emblem_color : shade(sp.emblem_color, -0.45f);
    draw_emblem(sp.emblem, c + V2{0, r * 0.04f}, r * 0.42f, with_alpha(hex(0x000000, 90), alpha));
    Rgba under = side == BLACK ? hex(0x25282f) : hex(0xd0d3d9);   // the stone's colour at its centre
    draw_emblem(sp.emblem, c, r * 0.42f, with_alpha(ec, alpha), with_alpha(under, alpha));
    // Tier pips along the bottom of the ring.
    for (int i = 0; i < sp.tier; i++) {
        float a = float(M_PI) / 2 + (i - (sp.tier - 1) * 0.5f) * 0.2f;
        V2 p = c + V2{std::cos(a), std::sin(a)} * (r * 0.885f);
        circle(p, r * 0.05f, with_alpha(hex(0xffffff, 230), alpha));
    }
}

// ─── @@FX ───────────────────────────────────────────────────────────────────
// Short-lived visual effects. An Effect is updated every frame (dt in seconds)
// and drawn; update returns false when it is over. Future effects (puzzle
// effects, weather, special squares...) only have to implement this interface
// and be added to an FxLayer.
struct Effect {
    virtual ~Effect() = default;
    virtual bool update(float dt) = 0;
    virtual void draw(TextEngine& text) = 0;
};

// Debris thrown up when a hole opens.
struct Debris : Effect {
    struct P { V2 p, v; float life, max, size; Rgba c; };
    std::vector<P> ps;
    Debris(V2 c, float sq, Rgba col, int n, std::mt19937& rng) {
        std::uniform_real_distribution<float> U(0, 1);
        for (int i = 0; i < n; i++) {
            float a = U(rng) * 2 * float(M_PI), sp = sq * (0.6f + 1.6f * U(rng));
            P p{c + V2{(U(rng) - 0.5f) * sq * 0.5f, (U(rng) - 0.5f) * sq * 0.5f},
                V2{std::cos(a) * sp, std::sin(a) * sp - sq * 1.2f}, 0, 0.45f + 0.4f * U(rng), sq * (0.03f + 0.05f * U(rng)),
                shade(col, (U(rng) - 0.5f) * 0.5f)};
            ps.push_back(p);
        }
    }
    bool update(float dt) override {
        bool alive = false;
        for (auto& p : ps) {
            p.life += dt;
            p.v.y += 900 * dt * (p.size > 0 ? 1 : 0) * 0.004f * p.size * 60;
            p.p = p.p + p.v * dt;
            alive |= p.life < p.max;
        }
        return alive;
    }
    void draw(TextEngine&) override {
        for (auto& p : ps)
            if (p.life < p.max) draw::circle(p.p, p.size, with_alpha(p.c, 1 - p.life / p.max));
    }
};

// A square breaking when a piece leaves it, in the style of the theme, as
// strong as the player who moved (power 0..1: its Elo on the roster's scale).
//   debris  chips thrown up (the classic boards)
//   stone   rock chunks under gravity, a dust cloud, sparks for the strong
//   space   matter sucked in a spiral to the centre, a flash, a blue shock
//           ring; star rays for the strongest
//   ink     manga impact: ink speed lines, a white starburst, ink drops, a ring
//   cannon  a muzzle flash, smoke puffs, grapeshot, earth thrown up
//   glass   a stained-glass pane shatters (the Vitraux set): a flash of light,
//           shards of coloured glass (blue, ruby, gold, green, cream) tumbling
//           down, glints; the strong add a ring of light
//   pixel   an 8-bit arcade explosion (the Vaisseaux set): everything on a grid
//           of big pixels, drawn at 12 frames a second like the old games — a
//           blocky jagged fireball white → yellow → red → brown that hollows
//           out into a dithered ring, square debris flying in 8 directions and
//           blinking before they vanish; the strong add a cyan shock ring
struct Shatter : Effect {
    struct P { V2 p, v; float life, max, size, spin, ang; Rgba c; int kind; };   // kind: 0 dot, 1 chunk, 2 puff, 3 spark, 4 scrap of paper
    std::vector<P> ps;
    std::string style;
    V2 c;
    float sq, power, t = 0, dur;
    std::vector<float> rays;      // angles of the speed lines / star rays
    std::vector<std::vector<V2>> cracks;   // ice: jagged cracks from the centre (offsets in squares)
    int tier = 0;                 // blast: 0 firecracker ... 9 nuclear bomb
    uint32_t seed = 0;            // pixel: the fireball's jagged outline
    bool window_fx = true;        // the styles that darken or light up the whole window (space, blast); off when
                                  // several squares break at once (@@POWERS: it would add up to a black screen)
    Shatter(V2 c, float sq, const Theme& th, float power, std::mt19937& rng)
        : style(th.break_fx), c(c), sq(sq), power(std::clamp(power, 0.0f, 1.0f)) {
        std::uniform_real_distribution<float> U(0, 1);
        const float P = this->power;
        dur = 0.7f + 0.5f * P;
        auto add = [&](V2 p, V2 v, float max, float size, Rgba col, int kind) {
            ps.push_back({p, v, 0, max, size, (U(rng) - 0.5f) * 12, U(rng) * 6.3f, col, kind});
        };
        if (style == "stone") {
            int n = 10 + int(22 * P);
            for (int i = 0; i < n; i++) {
                float a = -float(M_PI) * (0.1f + 0.8f * U(rng)), sp = sq * (0.8f + 2.2f * U(rng)) * (0.7f + 0.6f * P);
                add(c + V2{(U(rng) - 0.5f) * sq * 0.6f, (U(rng) - 0.5f) * sq * 0.6f}, V2{std::cos(a) * sp, std::sin(a) * sp},
                    0.7f + 0.5f * U(rng), sq * (0.07f + 0.11f * U(rng)) * (0.8f + 0.5f * P), shade(th.light, (U(rng) - 0.6f) * 0.6f), 1);
            }
            for (int i = 0; i < 6 + int(6 * P); i++)
                add(c + V2{(U(rng) - 0.5f) * sq * 0.5f, (U(rng) - 0.5f) * sq * 0.3f}, V2{(U(rng) - 0.5f) * sq * 0.8f, -sq * (0.2f + 0.4f * U(rng))},
                    0.9f + 0.6f * U(rng), sq * (0.22f + 0.18f * U(rng)) * (0.8f + 0.5f * P), hex(0xc8b8a0, 210), 2);
            if (P > 0.5f)
                for (int i = 0; i < int(30 * P); i++) {
                    float a = U(rng) * 6.283f, sp = sq * (1.5f + 3.0f * U(rng));
                    add(c, V2{std::cos(a) * sp, std::sin(a) * sp - sq}, 0.4f + 0.4f * U(rng), sq * 0.02f, hex(0xffb040), 3);
                }
        } else if (style == "space") {
            int n = 24 + int(40 * P);
            for (int i = 0; i < n; i++) {     // they start around and spiral in
                float a = U(rng) * 6.283f, rr = sq * (0.5f + 0.9f * U(rng));
                add(c + V2{std::cos(a), std::sin(a)} * rr, V2{a, rr}, 0.5f + 0.4f * U(rng), sq * (0.015f + 0.03f * U(rng)),
                    U(rng) < 0.5f ? hex(0x9fdcff) : hex(0xffd2a0), 0);
            }
            for (int i = 0; i < (P > 0.7f ? 6 : 0); i++) rays.push_back(i * 3.14159f / 3 + U(rng) * 0.2f);
        } else if (style == "ink") {
            int nl = 10 + int(18 * P);
            for (int i = 0; i < nl; i++) rays.push_back(U(rng) * 6.283f);
            for (int i = 0; i < 8 + int(16 * P); i++) {
                float a = U(rng) * 6.283f, sp = sq * (1.0f + 2.5f * U(rng)) * (0.6f + 0.7f * P);
                add(c, V2{std::cos(a) * sp, std::sin(a) * sp - sq * 0.5f}, 0.45f + 0.35f * U(rng), sq * (0.025f + 0.05f * U(rng)), hex(0x1b1420), 0);
            }
        } else if (style == "cannon") {
            for (int i = 0; i < 6 + int(8 * P); i++)
                add(c + V2{(U(rng) - 0.5f) * sq * 0.4f, 0}, V2{(U(rng) - 0.5f) * sq * 0.9f, -sq * (0.4f + 0.8f * U(rng))},
                    1.0f + 0.8f * U(rng), sq * (0.22f + 0.2f * U(rng)), hex(0xe0dad0, 220), 2);
            for (int i = 0; i < 10 + int(20 * P); i++) {
                float a = -float(M_PI) * (0.05f + 0.9f * U(rng)), sp = sq * (1.0f + 2.5f * U(rng)) * (0.7f + 0.6f * P);
                add(c, V2{std::cos(a) * sp, std::sin(a) * sp}, 0.5f + 0.4f * U(rng), sq * (0.03f + 0.05f * U(rng)), shade(th.dark, -0.2f), 1);
            }
            for (int i = 0; i < int(20 * P) + 6; i++) {
                float a = U(rng) * 6.283f, sp = sq * (2.0f + 3.0f * U(rng));
                add(c, V2{std::cos(a) * sp, std::sin(a) * sp}, 0.25f + 0.25f * U(rng), sq * 0.018f, hex(0xffd070), 3);
            }
        } else if (style == "ice") {
            // the plate cracks in a star, then breaks: shards thrown up, spray, a cold mist
            int nc = 5 + int(5 * P);
            for (int i = 0; i < nc; i++) {
                float a = i * 6.283f / nc + (U(rng) - 0.5f) * 0.5f, len = 0.45f + 0.5f * P + 0.2f * U(rng);
                std::vector<V2> pts{{0, 0}};
                for (int k = 1; k <= 5; k++) {
                    a += (U(rng) - 0.5f) * 0.7f;
                    float r = len * k / 5;
                    pts.push_back({std::cos(a) * r, std::sin(a) * r});
                }
                cracks.push_back(pts);
            }
            for (int i = 0; i < 10 + int(22 * P); i++) {
                float a = -float(M_PI) * (0.1f + 0.8f * U(rng)), sp = sq * (0.8f + 2.0f * U(rng)) * (0.7f + 0.6f * P);
                add(c + V2{(U(rng) - 0.5f) * sq * 0.6f, (U(rng) - 0.5f) * sq * 0.6f}, V2{std::cos(a) * sp, std::sin(a) * sp},
                    0.6f + 0.5f * U(rng), sq * (0.05f + 0.09f * U(rng)) * (0.8f + 0.5f * P), U(rng) < 0.5f ? hex(0xe8f6ff, 230) : hex(0x8ad0f0, 210), 1);
            }
            for (int i = 0; i < 12 + int(20 * P); i++) {
                float a = -float(M_PI) * (0.2f + 0.6f * U(rng)), sp = sq * (1.5f + 2.5f * U(rng));
                add(c, V2{std::cos(a) * sp * 0.6f, std::sin(a) * sp}, 0.4f + 0.3f * U(rng), sq * (0.015f + 0.025f * U(rng)), hex(0xcfeeff), 0);
            }
            for (int i = 0; i < 5 + int(5 * P); i++)
                add(c + V2{(U(rng) - 0.5f) * sq * 0.6f, (U(rng) - 0.5f) * sq * 0.4f}, V2{(U(rng) - 0.5f) * sq * 0.6f, -sq * (0.1f + 0.3f * U(rng))},
                    1.0f + 0.6f * U(rng), sq * (0.25f + 0.2f * U(rng)), hex(0xe0f2ff, 150), 2);
        } else if (style == "lava") {
            // the ground splits, the lava spurts: glowing drops in an arc, black rock chunks, smoke
            int nc = 4 + int(4 * P);
            for (int i = 0; i < nc; i++) {
                float a = i * 6.283f / nc + (U(rng) - 0.5f) * 0.6f, len = 0.4f + 0.4f * P;
                std::vector<V2> pts{{0, 0}};
                for (int k = 1; k <= 4; k++) {
                    a += (U(rng) - 0.5f) * 0.8f;
                    pts.push_back({std::cos(a) * len * k / 4, std::sin(a) * len * k / 4});
                }
                cracks.push_back(pts);
            }
            for (int i = 0; i < 12 + int(28 * P); i++) {
                float a = -float(M_PI) * (0.15f + 0.7f * U(rng)), sp = sq * (1.2f + 2.6f * U(rng)) * (0.7f + 0.6f * P);
                add(c, V2{std::cos(a) * sp * 0.7f, std::sin(a) * sp}, 0.6f + 0.5f * U(rng), sq * (0.025f + 0.04f * U(rng)),
                    U(rng) < 0.5f ? hex(0xffb040) : hex(0xff5a1a), 3);
            }
            for (int i = 0; i < 6 + int(10 * P); i++) {
                float a = -float(M_PI) * (0.1f + 0.8f * U(rng)), sp = sq * (0.8f + 1.6f * U(rng));
                add(c + V2{(U(rng) - 0.5f) * sq * 0.5f, 0}, V2{std::cos(a) * sp, std::sin(a) * sp}, 0.6f + 0.4f * U(rng),
                    sq * (0.05f + 0.06f * U(rng)), hex(0x2a2220), 1);
            }
            for (int i = 0; i < 5 + int(6 * P); i++)
                add(c + V2{(U(rng) - 0.5f) * sq * 0.5f, 0}, V2{(U(rng) - 0.5f) * sq * 0.5f, -sq * (0.3f + 0.4f * U(rng))},
                    0.7f + 0.4f * U(rng), sq * (0.25f + 0.2f * U(rng)), hex(0x3a3030, 190), 2);
        } else if (style == "atoms") {
            // the square disintegrates: glowing cubes drift up and fade; the strong add electric arcs
            for (int i = 0; i < 16 + int(30 * P); i++) {
                V2 p0 = c + V2{(U(rng) - 0.5f) * sq * 0.9f, (U(rng) - 0.5f) * sq * 0.9f};
                add(p0, V2{(U(rng) - 0.5f) * sq * 0.6f, -sq * (0.3f + 0.9f * U(rng)) * (0.7f + 0.6f * P)}, 0.7f + 0.7f * U(rng),
                    sq * (0.03f + 0.05f * U(rng)), U(rng) < 0.6f ? hex(0x9ae8ff) : hex(0xffffff), 5);
            }
            for (int i = 0; i < (P > 0.5f ? 3 + int(4 * P) : 0); i++) rays.push_back(U(rng) * 6.283f);
        } else if (style == "paper") {
            // the square tears: scraps of paper flutter down, turning; the strong blow a gust of them
            for (int i = 0; i < 10 + int(26 * P); i++) {
                float a = -float(M_PI) * (0.05f + 0.9f * U(rng)), sp = sq * (0.6f + 1.8f * U(rng)) * (0.7f + 0.7f * P);
                Rgba col = U(rng) < 0.5f ? th.light : th.dark;
                if (U(rng) < 0.15f) col = th.accent;
                add(c + V2{(U(rng) - 0.5f) * sq * 0.5f, (U(rng) - 0.5f) * sq * 0.5f}, V2{std::cos(a) * sp, std::sin(a) * sp},
                    1.2f + 0.8f * U(rng), sq * (0.06f + 0.08f * U(rng)) * (0.8f + 0.4f * P), col, 4);
            }
        } else if (style == "glass") {
            const Rgba cols[] = {hex(0x2448b0), hex(0x1a3a9a), hex(0xb81a28), hex(0xe0a830), hex(0x2a8a4a), hex(0xf2e4c0)};
            for (int i = 0; i < 14 + int(26 * P); i++) {
                float a = -float(M_PI) * (0.05f + 0.9f * U(rng)), sp = sq * (0.8f + 2.2f * U(rng)) * (0.7f + 0.6f * P);
                add(c + V2{(U(rng) - 0.5f) * sq * 0.6f, (U(rng) - 0.5f) * sq * 0.6f}, V2{std::cos(a) * sp, std::sin(a) * sp},
                    0.6f + 0.5f * U(rng), sq * (0.05f + 0.08f * U(rng)) * (0.8f + 0.4f * P), cols[int(U(rng) * 6) % 6], 1);
            }
            for (int i = 0; i < 10 + int(20 * P); i++) {
                float a = U(rng) * 6.283f, sp = sq * (1.0f + 2.5f * U(rng));
                add(c, V2{std::cos(a) * sp, std::sin(a) * sp - sq * 0.4f}, 0.3f + 0.3f * U(rng), sq * 0.018f, hex(0xfff4d8), 3);
            }
        } else if (style == "pixel") {
            // Debris: square blocks thrown along the 8 directions of a joystick, a little spread.
            seed = uint32_t(rng());
            dur = 0.6f + 0.4f * P;
            int n = 8 + int(16 * P);
            for (int i = 0; i < n; i++) {
                float a = (i % 8) * 0.785398f + (U(rng) - 0.5f) * 0.35f, sp = sq * (1.2f + 1.8f * U(rng)) * (0.7f + 0.6f * P);
                add(c, V2{std::cos(a) * sp, std::sin(a) * sp}, 0.45f + 0.35f * U(rng), sq / 10, hex(0xffffff), 6);
            }
        } else if (style == "blast") {
            // The square left is blown up; the stronger the piece, the bigger the blast, and each
            // strength its own shape (the Bombes set, from the firecracker to the nuclear bomb).
            tier = P < 0.1f ? 0 : P < 0.25f ? 1 : P < 0.36f ? 2 : P < 0.42f ? 3 : P < 0.5f ? 4 : P < 0.715f ? 5 : P < 0.8f ? 6 : P < 0.92f ? 7 : P < 0.97f ? 8 : 9;
            dur = std::array<float, 10>{0.45f, 0.9f, 0.8f, 0.9f, 0.8f, 1.0f, 1.2f, 1.3f, 1.4f, 3.2f}[size_t(tier)];
            auto sparks = [&](int n, float sp0, float sp1, Rgba col, V2 from, float up) {
                for (int i = 0; i < n; i++) {
                    float a = U(rng) * 6.283f, sp = sq * (sp0 + (sp1 - sp0) * U(rng));
                    add(from, V2{std::cos(a) * sp, std::sin(a) * sp - up * sq}, 0.25f + 0.4f * U(rng), sq * 0.02f, col, 3);
                }
            };
            auto smoke = [&](int n, float r0, float rise, Rgba col, float life) {
                for (int i = 0; i < n; i++) {
                    float a = U(rng) * 6.283f;
                    add(c + V2{std::cos(a), std::sin(a)} * sq * r0 * U(rng), V2{std::cos(a) * sq * 0.6f, -sq * rise * (0.5f + U(rng))},
                        life * (0.7f + 0.6f * U(rng)), sq * (0.18f + 0.2f * U(rng)) * (1 + 0.15f * tier), col, 2);
                }
            };
            auto debris = [&](int n, float sp0, float sp1) {
                for (int i = 0; i < n; i++) {
                    float a = -float(M_PI) * (0.05f + 0.9f * U(rng)), sp = sq * (sp0 + (sp1 - sp0) * U(rng));
                    add(c + V2{(U(rng) - 0.5f) * sq * 0.5f, 0}, V2{std::cos(a) * sp, std::sin(a) * sp}, 0.6f + 0.5f * U(rng),
                        sq * (0.05f + 0.07f * U(rng)), U(rng) < 0.5f ? th.light : shade(th.dark, 0.1f), 1);
                }
            };
            switch (tier) {
            case 0:   // firecracker: a few pops, sparks
                sparks(14, 1.0f, 2.2f, hex(0xffe08a), c, 0.4f);
                smoke(3, 0.2f, 0.6f, hex(0xc8c0b0, 150), 0.6f);
                break;
            case 1:   // firework rocket: a trail up, a burst of coloured stars above the square
                for (int i = 0; i < 40; i++) {
                    float a = U(rng) * 6.283f, sp = sq * (1.2f + 0.8f * U(rng));
                    const Rgba cols[] = {hex(0xff5a7a), hex(0x7ad8ff), hex(0xffe060), hex(0x9aff7a)};
                    add(c + V2{0, -sq * 1.3f}, V2{std::cos(a) * sp, std::sin(a) * sp}, 0.5f + 0.4f * U(rng), sq * 0.025f, cols[i % 4], 3);
                }
                smoke(3, 0.2f, 0.5f, hex(0xc8c0b0, 120), 0.7f);
                break;
            case 2: case 3:   // dynamite: a fireball, smoke, earth thrown up
                sparks(20 + 10 * (tier - 2), 1.2f, 2.8f, hex(0xffc060), c, 0.6f);
                smoke(5 + 3 * (tier - 2), 0.3f, 0.7f, hex(0x5a4a40, 200), 1.0f);
                debris(10 + 8 * (tier - 2), 1.2f, 3.0f);
                break;
            case 4:   // grenade: shrapnel lines all around, a small fireball
                for (int i = 0; i < 16; i++) rays.push_back(i * 6.283f / 16 + U(rng) * 0.2f);
                sparks(24, 2.0f, 3.5f, hex(0xffd080), c, 0.2f);
                smoke(5, 0.3f, 0.6f, hex(0x4a4440, 200), 1.0f);
                break;
            case 5:   // the round bomb: a cartoon BOOM, a cloud of smoke
                for (int i = 0; i < 12; i++) rays.push_back(i * 6.283f / 12 + (U(rng) - 0.5f) * 0.25f);
                smoke(9, 0.5f, 0.6f, hex(0x3a3436, 210), 1.1f);
                sparks(20, 1.5f, 3.0f, hex(0xffe08a), c, 0.4f);
                break;
            case 6:   // sea mine: a flash and a tall column of spray
                for (int i = 0; i < 70; i++) {
                    float sp = sq * (2.5f + 3.5f * U(rng)), a = -float(M_PI) / 2 + (U(rng) - 0.5f) * 0.7f;
                    add(c + V2{(U(rng) - 0.5f) * sq * 0.4f, 0}, V2{std::cos(a) * sp, std::sin(a) * sp}, 0.8f + 0.4f * U(rng),
                        sq * (0.03f + 0.04f * U(rng)), U(rng) < 0.6f ? hex(0xe8f6ff) : hex(0x9fd0f0), 0);
                }
                smoke(6, 0.4f, 0.8f, hex(0xdde8f0, 160), 1.0f);
                break;
            case 7:   // aerial bomb: a big fireball, a shock ring, earth and stones flying
                debris(26, 1.5f, 4.0f);
                smoke(10, 0.6f, 0.8f, hex(0x3a3032, 220), 1.4f);
                sparks(30, 2.0f, 4.0f, hex(0xffc060), c, 0.5f);
                break;
            case 8:   // missile: a white flash, two shock rings, fire
                debris(20, 2.0f, 4.5f);
                smoke(12, 0.7f, 0.9f, hex(0x2e2a2c, 220), 1.5f);
                sparks(44, 2.5f, 5.0f, hex(0xfff0c0), c, 0.4f);
                break;
            default:   // the nuclear bomb: the mushroom cloud does the rest (draw)
                sparks(40, 3.0f, 6.0f, hex(0xfff0c0), c, 0.3f);
                smoke(16, 1.2f, 0.4f, hex(0x7a6458, 200), 2.6f);
                break;
            }
        } else {   // debris
            int n = 12 + int(18 * P);
            for (int i = 0; i < n; i++) {
                float a = U(rng) * 2 * float(M_PI), sp = sq * (0.6f + 1.6f * U(rng)) * (0.8f + 0.5f * P);
                add(c + V2{(U(rng) - 0.5f) * sq * 0.5f, (U(rng) - 0.5f) * sq * 0.5f}, V2{std::cos(a) * sp, std::sin(a) * sp - sq * 1.2f},
                    0.45f + 0.4f * U(rng), sq * (0.03f + 0.05f * U(rng)), shade(th.dark, (U(rng) - 0.5f) * 0.5f), 0);
            }
        }
    }
    bool update(float dt) override {
        t += dt;
        for (auto& p : ps) {
            p.life += dt;
            if (style == "space") continue;              // computed from the time in draw
            if (p.kind == 6) { p.v = p.v * (1 - 2.0f * dt); p.p = p.p + p.v * dt; continue; }   // pixel debris: no gravity, as in space
            float g = p.kind == 2 ? -sq * 0.3f : p.kind == 3 ? sq * 1.5f : p.kind == 4 ? sq * 1.2f : p.kind == 5 ? -sq * 0.4f : sq * 5.0f;   // puffs rise slowly, paper floats, cubes drift up
            p.v.y += g * dt;
            if (p.kind == 2) p.v = p.v * (1 - 1.5f * dt);
            if (p.kind == 4) {   // air drag and a sway: a scrap of paper does not fall straight
                p.v = p.v * (1 - 2.2f * dt);
                p.p.x += std::sin(p.life * 5 + p.ang) * sq * 0.5f * dt;
            }
            p.p = p.p + p.v * dt;
            p.ang += p.spin * dt;
        }
        return t < dur + 0.6f;
    }
    // The 8-bit explosion of the Vaisseaux set (see the constructor): one block = an eighth of
    // a square, the time stepped at 12 frames a second, the C64 palette (the brighter
    // "Colodore" values: with Pepto's, used for the tiles, the fire looked muddy brown).
    void draw_pixel() {
        using namespace draw;
        const float px = sq / 8;
        const float ts = std::floor(t * 12) / 12;                   // the stepped time
        const int frame = int(t * 12);
        auto block = [&](V2 p, Rgba col) {                          // a block snapped to the grid around the square's centre
            V2 q{c.x + std::floor((p.x - c.x) / px + 0.5f) * px, c.y + std::floor((p.y - c.y) / px + 0.5f) * px};
            rect({q.x - px / 2, q.y - px / 2, px, px}, col);
        };
        static const Rgba pal[] = {hex(0xffffff), hex(0xedf171), hex(0xc46c71), hex(0x8e5029), hex(0x813338), hex(0x553800)};
        // the fireball: blocks within a jagged radius that grows fast, then hollows out from the centre
        const float life = 0.55f + 0.25f * power;
        if (ts < life) {
            float u = ts / life;
            float R = (2.5f + 2.5f * power) * std::min(1.0f, u * 3.5f + 0.25f);   // in blocks
            float hollow = u < 0.4f ? 0 : R * (u - 0.4f) / 0.6f * 1.05f;
            int N = int(R) + 2;
            for (int j = -N; j <= N; j++)
                for (int i = -N; i <= N; i++) {
                    uint32_t h = (uint32_t(i + 64) * 73856093u) ^ (uint32_t(j + 64) * 19349663u) ^ seed;
                    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
                    float jag = 0.75f + 0.5f * float(h & 1023) / 1023;      // each block its own reach: a ragged outline
                    float d = std::sqrt(float(i * i + j * j)) / jag;
                    if (d > R || d < hollow) continue;
                    if (u > 0.6f && ((i + j + frame) & 1)) continue;         // the end: a checkerboard dither, flickering
                    int idx = std::clamp(int((d / std::max(R, 1.0f)) * 1.6f + u * 4.5f), 0, 5);
                    block(c + V2{i * px, j * px}, pal[idx]);
                }
        }
        // the strong: a cyan shock ring of single blocks, two blocks thick
        if (power > 0.7f && ts > 0.08f && ts < 0.6f) {
            float r = (1.5f + 8.0f * (ts - 0.08f)) * px;
            int n = int(r / px * 6.3f);
            for (int k = 0; k < n; k++) {
                float a = k * 6.283f / n;
                block(c + V2{std::cos(a), std::sin(a)} * r, k % 3 ? hex(0x70a4b2) : hex(0xffffff));
            }
        }
        // the debris: white, then yellow, then light red; the last third blinks, as sprites did
        for (auto& p : ps) {
            if (p.kind != 6 || p.life >= p.max) continue;
            float u = p.life / p.max;
            if (u > 0.66f && (frame & 1)) continue;
            block(p.p, pal[std::min(2, int(u * 3))]);
        }
    }
    // The blast of the Bombes set, by tier (see the constructor).
    void draw_blast() {
        using namespace draw;
        const float k = std::clamp(t / dur, 0.0f, 1.0f);
        auto fireball = [&](float R, float speed, float fade) {
            float g = ease_out_cubic(std::min(1.0f, t * speed)), f = std::exp(-t * fade);
            if (f < 0.02f) return;
            float cool = std::clamp(t * fade * 0.5f, 0.0f, 1.0f);           // the fire turns to smoke
            circle(c, R * g * 1.3f, mix(hex(0xff4a10, uint8_t(200 * f)), hex(0x3a3032, uint8_t(200 * f)), cool), hex(0x2a2020, 0), R * 0.45f);
            circle(c, R * g, mix(hex(0xff8a20, uint8_t(255 * f)), hex(0x5a4a44, uint8_t(220 * f)), cool), mix(hex(0xff5a10, uint8_t(220 * f)), hex(0x3a3032, uint8_t(160 * f)), cool), R * 0.25f);
            circle(c, R * g * 0.62f, hex(0xfff4c0, uint8_t(255 * f * (1 - cool))), hex(0xffb030, uint8_t(230 * f * (1 - cool))), R * 0.2f);
        };
        auto shock = [&](float R, float delay, float a0) {
            float u = std::clamp((t - delay) / (dur * 0.6f), 0.0f, 1.0f);
            if (u <= 0 || u >= 1) return;
            ring(c, R * ease_out_cubic(u), sq * 0.06f * (1 - u) + 1, hex(0xfff2e0, uint8_t(a0 * (1 - u))));
        };
        switch (tier) {
        case 0: {
            float f = std::exp(-t * 10);
            circle(c, sq * 0.45f, hex(0xfff6d0, uint8_t(255 * f)), hex(0xffb040, 0), 0);
            for (int i = 0; i < 4; i++) {   // pops one after the other, each with its little ring
                float tt = t - i * 0.07f;
                if (tt <= 0 || tt >= 0.2f) continue;
                V2 p = c + V2{std::cos(i * 2.2f), std::sin(i * 2.2f)} * sq * 0.22f;
                float u = tt / 0.2f;
                circle(p, sq * 0.16f * (1 - u), hex(0xffffff, 255), hex(0xffd070, 180), sq * 0.05f);
                ring(p, sq * (0.1f + 0.3f * u), sq * 0.03f * (1 - u) + 1, hex(0xfff0c0, uint8_t(230 * (1 - u))));
            }
            break;
        }
        case 1: {
            if (t < 0.18f) line(c, c + V2{0, -sq * 1.3f * t / 0.18f}, sq * 0.04f, hex(0xffe0a0, 230));   // the trail
            float f = std::exp(-std::max(0.0f, t - 0.15f) * 8);
            if (t > 0.15f) circle(c + V2{0, -sq * 1.3f}, sq * 0.5f, hex(0xffffff, uint8_t(200 * f)), hex(0xffe0a0, 0), 0);
            break;
        }
        case 2: case 3: fireball(sq * (0.6f + 0.25f * (tier - 2)), 9, 4.5f); break;
        case 4: {
            fireball(sq * 0.5f, 10, 6);
            for (float a : rays) {
                V2 d{std::cos(a), std::sin(a)};
                float r0 = sq * (0.3f + 2.2f * ease_out_cubic(k)), r1 = r0 + sq * 0.35f;
                line(c + d * r0, c + d * r1, sq * 0.025f + 1, hex(0x2a2420, uint8_t(230 * (1 - k))));
            }
            break;
        }
        case 5: {
            float fl = std::exp(-t * 3.5f);
            if (fl > 0.02f) {   // the BOOM: a spiky yellow star with an orange edge
                std::vector<V2> star;
                float R = sq * 1.0f * (0.7f + 0.3f * ease_out_cubic(std::min(1.0f, t * 8)));
                for (size_t i = 0; i < rays.size() * 2; i++) {
                    float a = rays[i / 2] + (i % 2) * 0.26f, rr = (i % 2 ? 0.5f : 1.0f) * R;
                    star.push_back(c + V2{std::cos(a), std::sin(a)} * rr);
                }
                for (size_t i = 0; i < star.size(); i++) line(star[i], star[(i + 1) % star.size()], sq * 0.05f, hex(0xff5a1a, uint8_t(255 * fl)));
                poly_around(c, star, hex(0xffd040, uint8_t(255 * fl)));
                circle(c, R * 0.35f, hex(0xffffff, uint8_t(255 * fl)), hex(0xfff0a0, uint8_t(200 * fl)), R * 0.1f);
            }
            break;
        }
        case 6: {
            float f = std::exp(-t * 8);
            circle(c, sq * 0.9f, hex(0xf0fbff, uint8_t(240 * f)), hex(0x9fd0f0, 0), 0);
            shock(sq * 2.0f, 0.0f, 200);
            break;
        }
        case 7:
            fireball(sq * 1.2f, 7, 2.6f);
            shock(sq * 3.0f, 0.02f, 230);
            break;
        case 8: {
            float f = std::exp(-t * 12);
            circle(c, sq * 2.2f, hex(0xffffff, uint8_t(230 * f)), hex(0xfff0d0, 0), 0);
            fireball(sq * 1.4f, 8, 2.2f);
            shock(sq * 3.6f, 0.0f, 240);
            shock(sq * 2.6f, 0.15f, 180);
            break;
        }
        default: {   // the nuclear bomb: the window flashes white, a shock ring runs over the board, a mushroom cloud rises
            int ww = 0, wh = 0;
            SDL_GetCurrentRenderOutputSize(R, &ww, &wh);
            float fl = std::exp(-t * 3.0f);
            if (fl > 0.01f && window_fx) rect({0, 0, float(ww), float(wh)}, hex(0xfff8e8, uint8_t(235 * fl)));
            shock(sq * 9.0f, 0.05f, 220);
            float up = ease_out_cubic(std::min(1.0f, t / 1.6f));
            float fade = std::clamp(1 - (t - 2.2f) / 1.0f, 0.0f, 1.0f);
            if (fade <= 0) break;
            float H = sq * 3.8f * up, cool = std::clamp((t - 0.4f) / 2.0f, 0.0f, 1.0f);
            Rgba hot = mix(hex(0xfff0b0), hex(0xb08a70), cool), dark = mix(hex(0xff6a1a), hex(0x6a5a56), cool);
            circle(c + V2{0, -sq * 0.1f}, sq * (0.9f + 1.4f * up), with_alpha(dark, 0.5f * fade), with_alpha(dark, 0), sq * 0.6f);   // the dust at the foot
            for (int i = 0; i < 10; i++) {   // the stem: a column of puffs
                float u = i / 9.0f;
                V2 p = c + V2{std::sin(i * 1.7f + t * 2) * sq * 0.05f, -H * u};
                circle(p, sq * (0.32f - 0.08f * u) * (0.6f + 0.4f * up), with_alpha(mix(hot, dark, 0.4f), 0.9f * fade), with_alpha(dark, 0), sq * 0.12f);
            }
            V2 top = c + V2{0, -H};
            for (int i = 0; i < 12; i++) {   // the cap: a ring of billows rolling over
                float a = i * 6.283f / 12 + t * 0.8f;
                V2 p = top + V2{std::cos(a) * sq * 0.85f * (0.4f + 0.6f * up), std::sin(a) * sq * 0.28f * (0.4f + 0.6f * up) - sq * 0.1f};
                circle(p, sq * 0.42f * (0.4f + 0.6f * up), with_alpha(dark, 0.9f * fade), with_alpha(dark, 0), sq * 0.2f);
            }
            circle(top + V2{0, -sq * 0.15f}, sq * 0.95f * (0.4f + 0.6f * up), with_alpha(dark, 0.95f * fade), with_alpha(dark, 0.4f * fade), sq * 0.3f);
            circle(top + V2{0, -sq * 0.1f}, sq * 0.6f * (0.4f + 0.6f * up), with_alpha(hot, 0.95f * fade), with_alpha(hot, 0), sq * 0.35f);
            circle(c, sq * 0.7f, with_alpha(hot, 0.8f * fade * (1 - cool)), with_alpha(hot, 0), sq * 0.4f);   // the fire at its foot
            break;
        }
        }
    }
    void draw(TextEngine&) override {
        using namespace draw;
        const float P = power;
        const float k = std::clamp(t / dur, 0.0f, 1.0f);
        if (style == "space") {
            // The black hole swallows the light: the whole window goes dark at
            // once and comes back slowly, the hole lit by its photon ring on top.
            // (short: a blink, not a blackout; measured too long at hold 0.25 s, decay 2.2/s)
            float dark = std::min(1.0f, t / 0.05f) * std::exp(-std::max(0.0f, t - 0.07f) * (7.0f - 2.0f * P));
            if (dark > 0.01f) {
                int ww = 0, wh = 0;
                SDL_GetCurrentRenderOutputSize(R, &ww, &wh);
                if (window_fx) rect({0, 0, float(ww), float(wh)}, hex(0x000000, uint8_t(255 * (0.5f + 0.2f * P) * dark)));
                circle(c, sq * (1.6f + 1.2f * P), hex(0x000000, 0), hex(0x000000, uint8_t(120 * dark)), 0);
                circle(c, sq * 0.42f, hex(0x000000, uint8_t(255 * dark)));
                ring(c, sq * 0.46f, sq * 0.05f, hex(0xffd8a0, uint8_t(255 * dark)));
                ring(c, sq * 0.52f, sq * 0.08f, hex(0xff9a40, uint8_t(120 * dark)));
            }
            // flash and shock ring
            float fl = std::exp(-t * 5);
            circle(c, sq * (0.5f + 0.6f * P), hex(0xe8f4ff, uint8_t(240 * fl)), hex(0x9fdcff, 0), 0);
            ring(c, sq * (0.3f + (1.2f + 1.3f * P) * ease_out_cubic(k)), sq * (0.05f + 0.04f * P) * (1 - k), hex(0x7fd0ff, uint8_t(240 * (1 - k))));
            for (float a : rays) {
                float l = sq * (0.8f + 1.4f * P) * (1 - k);
                V2 d{std::cos(a), std::sin(a)};
                line(c - d * l, c + d * l, sq * 0.03f * (1 - k), hex(0xffffff, uint8_t(200 * (1 - k))));
            }
            for (auto& p : ps) {
                float u = std::clamp(p.life / p.max, 0.0f, 1.0f);
                float a = p.v.x + u * (4 + 6 * P), rr = p.v.y * (1 - u) * (1 - u);     // spiral in
                V2 q = c + V2{std::cos(a), std::sin(a) * 0.6f} * rr;
                if (u < 1) {
                    circle(q, p.size * 3 * (1 - u * 0.5f), with_alpha(p.c, 0.3f * (1 - u)), with_alpha(p.c, 0), 0);
                    circle(q, p.size * 1.4f * (1 - u * 0.5f), with_alpha(p.c, 1 - u));
                }
            }
            return;
        }
        if (style == "ink") {
            float fl = std::exp(-t * 4);
            if (fl > 0.02f) {   // a white starburst with an ink edge
                std::vector<V2> star;
                int n = 14;
                float R = sq * (0.55f + 0.5f * P) * (0.8f + 0.4f * ease_out_cubic(std::min(1.0f, t * 6)));
                for (int i = 0; i < 2 * n; i++) {
                    float a = i * 3.14159f / n, rr = (i % 2 ? 0.45f : 1.0f) * R;
                    star.push_back(c + V2{std::cos(a), std::sin(a)} * rr);
                }
                for (size_t i = 0; i < star.size(); i++) line(star[i], star[(i + 1) % star.size()], sq * 0.035f, hex(0x1b1420, uint8_t(255 * fl)));
                poly_around(c, star, hex(0xffffff, uint8_t(255 * fl)));
            }
            for (float a : rays) {   // speed lines rushing out
                V2 d{std::cos(a), std::sin(a)};
                float r0 = sq * (0.5f + 1.6f * ease_out_cubic(k)), r1 = r0 + sq * (0.4f + 0.6f * P) * (1 - k);
                line(c + d * r0, c + d * r1, sq * 0.03f * (1 - k) + 1, hex(0x1b1420, uint8_t(230 * (1 - k))));
            }
            ring(c, sq * (0.4f + (1.0f + P) * ease_out_cubic(k)), sq * 0.03f * (1 - k), hex(0x1b1420, uint8_t(200 * (1 - k))));
        }
        if (style == "cannon") {
            float fl = std::exp(-t * 6);
            circle(c, sq * (0.55f + 0.45f * P), hex(0xfff0b0, uint8_t(250 * fl)), hex(0xff7a20, 0), 0);
        }
        if (style == "ice") {   // a cold flash, the cracks running out then fading, a frost ring for the strong
            float fl = std::exp(-t * 7);
            circle(c, sq * (0.5f + 0.4f * P), hex(0xf0fbff, uint8_t(220 * fl)), hex(0x9fdcff, 0), 0);
            float grow = std::min(1.0f, t / 0.12f), fade = std::clamp(1 - (t - 0.25f) / 0.35f, 0.0f, 1.0f);
            for (auto& cr : cracks) {
                std::vector<V2> pts;
                int m = 1 + int(grow * (cr.size() - 1));
                for (int i = 0; i <= m && i < int(cr.size()); i++) pts.push_back(c + cr[i] * sq);
                if (pts.size() > 1) {
                    polyline(pts, sq * 0.05f, hex(0x0a3a5a, uint8_t(160 * fade)));
                    polyline(pts, sq * 0.022f, hex(0xffffff, uint8_t(250 * fade)));
                }
            }
            if (P > 0.5f) ring(c, sq * (0.4f + 1.5f * ease_out_cubic(k)), sq * 0.04f * (1 - k), hex(0xdff4ff, uint8_t(200 * (1 - k))));
        }
        if (style == "lava") {   // a hot flash, glowing cracks running out then cooling
            float fl = std::exp(-t * 5);
            circle(c, sq * (0.55f + 0.5f * P), hex(0xffd080, uint8_t(240 * fl)), hex(0xff6a1a, 0), 0);
            // the cracks cool from yellow to red then fade out (the glowing line used to stay on, red, as long as the smoke)
            float grow = std::min(1.0f, t / 0.15f), cool = std::clamp(1 - (t - 0.2f) / 0.3f, 0.0f, 1.0f);
            float fade = std::clamp(1 - (t - 0.35f) / 0.25f, 0.0f, 1.0f);
            if (fade > 0)
                for (auto& cr : cracks) {
                    std::vector<V2> pts;
                    int m = 1 + int(grow * (cr.size() - 1));
                    for (int i = 0; i <= m && i < int(cr.size()); i++) pts.push_back(c + cr[i] * sq);
                    if (pts.size() > 1) {
                        polyline(pts, sq * 0.06f, hex(0x1a1010, uint8_t(200 * fade)));
                        polyline(pts, sq * 0.028f, with_alpha(mix(hex(0xff4a1a), hex(0xffd080), cool), fade));
                    }
                }
        }
        if (style == "atoms") {   // a blue flash, a ring, electric arcs for the strong
            float fl = std::exp(-t * 6);
            circle(c, sq * (0.6f + 0.5f * P), hex(0xe8f8ff, uint8_t(240 * fl)), hex(0x5ad8ff, 0), 0);
            ring(c, sq * (0.3f + (1.0f + 1.2f * P) * ease_out_cubic(k)), sq * 0.04f * (1 - k), hex(0x5ad8ff, uint8_t(230 * (1 - k))));
            if (t < 0.35f)
                for (size_t r = 0; r < rays.size(); r++) {   // jagged arcs, redrawn each frame
                    std::vector<V2> pts{c};
                    float a = rays[r], len = sq * (0.6f + 0.8f * P);
                    for (int kk = 1; kk <= 6; kk++) {
                        float j = std::sin(t * 90 + kk * 7 + r * 3) * 0.5f;
                        pts.push_back(c + V2{std::cos(a + j * 0.4f), std::sin(a + j * 0.4f)} * (len * kk / 6));
                    }
                    polyline(pts, sq * 0.035f, hex(0x9ae8ff, uint8_t(200 * (1 - t / 0.35f))));
                    polyline(pts, sq * 0.012f, hex(0xffffff, uint8_t(255 * (1 - t / 0.35f))));
                }
        }
        if (style == "blast") draw_blast();
        if (style == "pixel") { draw_pixel(); return; }
        if (style == "glass") {   // a warm flash through the pane, a ring of light for the strong
            float fl = std::exp(-t * 7);
            circle(c, sq * (0.55 + 0.4 * P), hex(0xfff2d0, uint8_t(230 * fl)), hex(0xe0b048, 0), 0);
            if (P > 0.5f) ring(c, sq * (0.3f + 1.4f * ease_out_cubic(k)), sq * 0.04f * (1 - k), hex(0xffe8b0, uint8_t(200 * (1 - k))));
        }
        if (style == "paper") {   // a white tear flash
            float fl = std::exp(-t * 8);
            circle(c, sq * (0.45f + 0.3f * P), hex(0xfffaf0, uint8_t(200 * fl)), hex(0xfffaf0, 0), 0);
        }
        if (style == "stone" && P > 0.6f) {   // a shock ring of dust for the strong
            ring(c, sq * (0.3f + 1.4f * ease_out_cubic(k)), sq * 0.05f * (1 - k), hex(0xd8c8a8, uint8_t(150 * (1 - k))));
        }
        for (auto& p : ps) {
            if (p.life >= p.max) continue;
            float u = p.life / p.max, a = 1 - u;
            if (p.kind == 1) {   // a chunk: a small turning quad
                std::vector<V2> q;
                for (int i = 0; i < 4; i++) {
                    float an = p.ang + i * 1.5708f + (i % 2) * 0.3f;
                    q.push_back(p.p + V2{std::cos(an), std::sin(an)} * p.size * (i % 2 ? 0.8f : 1.1f));
                }
                poly_around(p.p, q, with_alpha(p.c, a));
            } else if (p.kind == 2) {   // a puff: grows and fades
                circle(p.p, p.size * (0.6f + 1.2f * u), with_alpha(p.c, 0.8f * a), with_alpha(p.c, 0), p.size);
            } else if (p.kind == 5) {   // a glowing cube: a small square with a halo, shrinking as it fades
                float sz = p.size * (1 - 0.5f * u);
                circle(p.p, sz * 2.5f, with_alpha(p.c, 0.25f * a), with_alpha(p.c, 0), 0);
                rect({p.p.x - sz, p.p.y - sz, 2 * sz, 2 * sz}, with_alpha(p.c, a));
            } else if (p.kind == 4) {   // a scrap of paper: a quad that turns over (its width flips with the turn)
                float flipk = std::cos(p.life * 6 + p.ang);
                V2 ax{std::cos(p.ang + p.life * 2) * p.size * flipk, std::sin(p.ang + p.life * 2) * p.size * flipk};
                V2 ay{-std::sin(p.ang + p.life * 2) * p.size * 0.7f, std::cos(p.ang + p.life * 2) * p.size * 0.7f};
                Rgba col = flipk > 0 ? p.c : shade(p.c, -0.2f);
                poly_around(p.p, {p.p - ax - ay, p.p + ax - ay, p.p + ax + ay, p.p - ax + ay}, with_alpha(col, std::min(1.0f, a * 2)));
            } else if (p.kind == 3) {   // a spark: a short streak along its speed
                line(p.p, p.p - p.v * 0.03f, std::max(1.0f, p.size), with_alpha(p.c, a));
            } else {
                circle(p.p, p.size, with_alpha(p.c, a));
            }
        }
    }
};

// "+1" that floats up and fades.
struct FloatText : Effect {
    V2 p; std::string s; Rgba c; float size, t = 0, dur = 1.0f;
    FloatText(V2 p, std::string s, Rgba c, float size) : p(p), s(std::move(s)), c(c), size(size) {}
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine& text) override {
        float k = t / dur;
        V2 q = p + V2{0, -size * 1.6f * ease_out_cubic(k)};
        text.draw_shadowed(Font::Black, size, s, q, with_alpha(c, 1 - k * k), Align::Center, hex(0x000000, uint8_t(120 * (1 - k))), size * 0.06f);
    }
};

// A new record (@@EXPLOIT): "Nouveau record !" and the Exploit, golden, growing little by
// little while the record's fanfare plays, then held, then fading.
struct RecordTitle : Effect {
    V2 p; std::string title, line; float s, grow, t = 0;
    RecordTitle(V2 p, std::string title, std::string line, float s, float grow) : p(p), title(std::move(title)), line(std::move(line)), s(s), grow(grow) {}
    float dur() const { return grow + 2.0f; }
    bool update(float dt) override { t += dt; return t < dur(); }
    void draw(TextEngine& text) override {
        const float k = ease_in_out_cubic(clamp01(t / grow));
        const float fade = clamp01((dur() - t) / 0.8f) * clamp01(t / 0.25f);
        const float size = (18 + 52 * k) * s;
        const float pulse = 0.5f + 0.5f * std::sin(t * 6.0f);
        draw::circle({p.x, p.y + size * 0.6f}, size * 3.2f, with_alpha(hex(0xffd75a), (0.10f + 0.06f * pulse) * fade), with_alpha(hex(0xffd75a), 0), 0);
        text.draw_shadowed(Font::Black, size, title, p, with_alpha(hex(0xffd75a), fade), Align::Center, hex(0x000000, uint8_t(150 * fade)), size * 0.06f);
        text.draw_shadowed(Font::Bold, size * 0.42f, line, {p.x, p.y + size * 1.15f}, with_alpha(hex(0xffffff), fade), Align::Center, hex(0x000000, uint8_t(150 * fade)), size * 0.03f);
    }
};

// A ring that grows where a piece lands.
struct Ripple : Effect {
    V2 c; float r0, r1, t = 0, dur = 0.45f; Rgba col;
    Ripple(V2 c, float r0, float r1, Rgba col) : c(c), r0(r0), r1(r1), col(col) {}
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override {
        float k = ease_out_cubic(t / dur);
        draw::ring(c, lerpf(r0, r1, k), std::max(1.5f, r0 * 0.12f * (1 - k)), with_alpha(col, 1 - k));
    }
};

// Confetti over the window (a won game).
// count pieces falling for dur seconds; gold: gold and silver foil instead of the colours.
struct Confetti : Effect {
    struct P { V2 p, v; float a, va, size; Rgba c; };
    std::vector<P> ps; float t = 0, dur = 4.0f, floor_y;
    Confetti(Box area, std::mt19937& rng, int count = 160, float duration = 4.0f, bool gold = false) : dur(duration), floor_y(area.bottom()) {
        std::uniform_real_distribution<float> U(0, 1);
        const Rgba cols[] = {hex(0xf2b45a), hex(0x5ee7ff), hex(0xff6b8b), hex(0x7cf29a), hex(0xb28dff), hex(0xffffff)};
        const Rgba foil[] = {hex(0xffd75a), hex(0xf0c040), hex(0xfff2b0), hex(0xd8dde6), hex(0xffffff), hex(0xe0a830)};
        // spread over the duration: the last ones start higher, so the rain lasts
        const float spread = 0.5f + 0.35f * std::max(0.0f, duration - 4.0f);
        for (int i = 0; i < count; i++)
            ps.push_back({{area.x + U(rng) * area.w, area.y - U(rng) * area.h * spread},
                          {(U(rng) - 0.5f) * 120, 120 + U(rng) * 220}, U(rng) * 6.28f, (U(rng) - 0.5f) * 10,
                          area.h * (0.006f + 0.006f * U(rng)) * (gold ? 1.25f : 1.0f), gold ? foil[i % 6] : cols[i % 6]});
    }
    bool update(float dt) override {
        t += dt;
        for (auto& p : ps) {
            p.p = p.p + p.v * dt;
            p.a += p.va * dt;
            p.v.x += std::sin(t * 2 + p.a) * 40 * dt;
        }
        return t < dur;
    }
    void draw(TextEngine&) override {
        float fade = clamp01((dur - t) / 0.8f);
        draw::Batch b;
        for (auto& p : ps) {
            V2 d{std::cos(p.a) * p.size, std::sin(p.a) * p.size * 0.5f};
            V2 n = perp(normalized(d)) * (p.size * 0.6f);
            b.quad(p.p + d + n, p.p - d + n, p.p - d - n, p.p + d - n, with_alpha(p.c, fade));
        }
        b.flush();
    }
};

// Fireworks over the window: n rockets launched over the first part of dur seconds,
// each rising on a trail then bursting into sparks that fall and fade.
struct Fireworks : Effect {
    struct Rocket { V2 p, v; float start, fuse; Rgba c; bool burst = false; };
    struct Spark { V2 p, v; float life, max; Rgba c; };
    std::vector<Rocket> rockets;
    std::vector<Spark> sparks;
    float t = 0, dur, unit;
    std::mt19937 rng;
    Fireworks(Box area, std::mt19937& r, int n, float duration) : dur(duration), unit(area.h / 900.0f), rng(r()) {
        std::uniform_real_distribution<float> U(0, 1);
        const Rgba cols[] = {hex(0xffd75a), hex(0x5ee7ff), hex(0xff6b8b), hex(0x7cf29a), hex(0xc8a0ff), hex(0xffffff), hex(0xff9a3a)};
        for (int i = 0; i < n; i++) {
            float x = area.x + area.w * (0.12f + 0.76f * U(rng));
            rockets.push_back({{x, area.bottom()}, {(U(rng) - 0.5f) * 80 * unit, -(620 + 260 * U(rng)) * unit},
                               (duration - 2.2f) * float(i) / std::max(1, n), 0.9f + 0.5f * U(rng), cols[i % 7]});
        }
    }
    bool update(float dt) override {
        t += dt;
        std::uniform_real_distribution<float> U(0, 1);
        for (auto& r : rockets) {
            if (r.burst || t < r.start) continue;
            r.p = r.p + r.v * dt;
            r.v.y += 260 * unit * dt;
            if (t > r.start + r.fuse) {          // the burst: a sphere of sparks, a few white ones
                r.burst = true;
                const int n = 70 + int(60 * U(rng));
                for (int k = 0; k < n; k++) {
                    float a = U(rng) * 6.2832f, sp = (120 + 220 * std::sqrt(U(rng))) * unit;
                    float life = 1.1f + 0.8f * U(rng);
                    sparks.push_back({r.p, {std::cos(a) * sp, std::sin(a) * sp}, life, life, k % 9 == 0 ? hex(0xffffff) : r.c});
                }
            }
        }
        for (auto& sk : sparks) {
            sk.p = sk.p + sk.v * dt;
            sk.v = sk.v * (1 - 1.6f * dt);
            sk.v.y += 140 * unit * dt;
            sk.life -= dt;
        }
        sparks.erase(std::remove_if(sparks.begin(), sparks.end(), [](const Spark& s) { return s.life <= 0; }), sparks.end());
        return t < dur || !sparks.empty();
    }
    void draw(TextEngine&) override {
        draw::Batch b;
        for (auto& r : rockets) {
            if (r.burst || t < r.start) continue;
            b.streak(r.p - r.v * 0.08f, r.p, 2.5f * unit, with_alpha(r.c, 0.7f));
            b.dot(r.p, 3.5f * unit, hex(0xffffff));
        }
        for (auto& sk : sparks) {
            float k = sk.life / sk.max;
            b.streak(sk.p - sk.v * 0.06f, sk.p, 2.2f * unit, with_alpha(sk.c, 0.8f * k));
            b.dot(sk.p, 2.4f * unit, with_alpha(sk.c, k));
        }
        b.flush();
    }
};

// A white flash over the window, fading in a moment (the grandest victories).
struct Flash : Effect {
    Box area; float t = 0, dur = 0.6f;
    explicit Flash(Box b) : area(b) {}
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override { draw::rect(area, hex(0xfff6dc, uint8_t(200 * (1 - t / dur) * (1 - t / dur)))); }
};

// Lightning over the window (the thunder armour, @@THUNDER): the sky darkens, then bolts
// strike one after the other from the top, each a jagged line with branches, blue-white,
// glowing, that flickers and fades in a moment, with a flash of the sky.
struct Lightning : Effect {
    struct Bolt { float start; std::vector<std::vector<V2>> lines; };   // the main line, then its branches
    std::vector<Bolt> bolts;
    Box area; float t = 0, dur;
    Lightning(Box b, std::mt19937& rng, float dur) : area(b), dur(dur) {
        std::uniform_real_distribution<float> U(0, 1);
        // a jagged line from a towards b: midpoint displacement, `depth` halvings
        auto jag = [&](V2 a, V2 z, float rough, int depth) {
            std::vector<V2> pts{a, z};
            for (int d = 0; d < depth; d++, rough *= 0.55f) {
                std::vector<V2> next{pts[0]};
                for (size_t i = 0; i + 1 < pts.size(); i++) {
                    const V2 m = (pts[i] + pts[i + 1]) * 0.5f, dir = pts[i + 1] - pts[i];
                    const V2 n{-dir.y, dir.x};
                    next.push_back(m + n * ((U(rng) - 0.5f) * rough));
                    next.push_back(pts[i + 1]);
                }
                pts = std::move(next);
            }
            return pts;
        };
        const int n = int(dur * 2.2f);
        for (int i = 0; i < n; i++) {
            Bolt bo;
            bo.start = 0.3f + (dur - 1.6f) * (i + 0.4f * U(rng)) / n;
            const V2 a{b.x + b.w * (0.1f + 0.8f * U(rng)), b.y - 10}, z{a.x + b.w * (U(rng) - 0.5f) * 0.35f, b.y + b.h * (0.55f + 0.4f * U(rng))};
            bo.lines.push_back(jag(a, z, 0.45f, 6));
            for (int k = 0; k < 3; k++) {   // branches off the main line
                const auto& m = bo.lines[0];
                const V2 from = m[size_t(m.size() * (0.2f + 0.5f * U(rng)))];
                const V2 to = from + V2{(U(rng) - 0.5f) * b.w * 0.25f, b.h * (0.1f + 0.2f * U(rng))};
                bo.lines.push_back(jag(from, to, 0.5f, 4));
            }
            bolts.push_back(std::move(bo));
        }
    }
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override {
        const float dark = clamp01(t / 0.6f) * clamp01((dur - t) / 1.2f);
        draw::rect(area, hex(0x05081a, uint8_t(120 * dark)));   // the stormy sky
        for (auto& bo : bolts) {
            const float age = t - bo.start;
            if (age < 0 || age > 0.55f) continue;
            // a strike, a re-strike, then the fading: the brightness flickers
            const float k = (age < 0.08f ? 1.0f : age < 0.14f ? 0.35f : age < 0.22f ? 0.9f : 0.9f * (1 - (age - 0.22f) / 0.33f));
            if (age < 0.25f) draw::rect(area, hex(0xcfe6ff, uint8_t(70 * k)));   // the sky lights up
            const float u = area.h / 900.0f;
            for (size_t l = 0; l < bo.lines.size(); l++) {
                const auto& pts = bo.lines[l];
                const float w = (l == 0 ? 1.0f : 0.5f) * u;
                for (size_t i = 0; i + 1 < pts.size(); i++) {
                    draw::line(pts[i], pts[i + 1], 22 * w, with_alpha(hex(0x6ab4ff), 0.22f * k));   // the glow
                    draw::line(pts[i], pts[i + 1], 8 * w, with_alpha(hex(0xbfe0ff), 0.85f * k));
                    draw::line(pts[i], pts[i + 1], 3.5f * w, with_alpha(hex(0xffffff), k));          // the core
                }
            }
        }
    }
};

// A title over the window ("Niveau terminé !"): it grows in, glows, then fades.
struct Banner : Effect {
    std::string text_, sub_; V2 c; float size, max_w; Rgba col; float t = 0, dur = 4.5f;
    Banner(std::string text, std::string sub, V2 centre, float sz, float max_width, Rgba colour)
        : text_(std::move(text)), sub_(std::move(sub)), c(centre), size(sz), max_w(max_width), col(colour) {}
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine& text) override {
        float in = ease_out_back(clamp01(t / 0.5f)), out = clamp01((dur - t) / 0.7f);
        float fit = std::min(1.0f, max_w / std::max(1.0f, text.width(Font::Title, size, text_)));   // within the window
        float fs = size * fit * (0.6f + 0.4f * in);
        draw::circle(c, size * 3.2f, with_alpha(col, 0.22f * out), with_alpha(col, 0), 0);
        text.draw_shadowed(Font::Title, fs, text_, {c.x, c.y - fs * 0.6f}, with_alpha(hex(0xfff4d6), out), Align::Center, hex(0x000000, uint8_t(170 * out)), size * 0.06f);
        if (!sub_.empty())
            text.draw_shadowed(Font::Bold, size * 0.32f, sub_, {c.x, c.y + fs * 0.62f}, with_alpha(col, out), Align::Center, hex(0x000000, uint8_t(170 * out)), size * 0.03f);
    }
};

// Rays of light turning slowly behind a title (the grandest wins): gold beams from c.
struct LightRays : Effect {
    V2 c; float len, t = 0, dur; Rgba col; int n;
    LightRays(V2 c, float len, float dur, Rgba col, int n = 14) : c(c), len(len), dur(dur), col(col), n(n) {}
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override {
        const float in = clamp01(t / 0.6f), out = clamp01((dur - t) / 1.0f), a0 = t * 0.25f;
        draw::Batch b;
        for (int i = 0; i < n; i++) {
            const float ang = a0 + i * 6.2832f / n, w = 0.07f;
            const V2 d1{std::cos(ang - w), std::sin(ang - w)}, d2{std::cos(ang + w), std::sin(ang + w)};
            b.quad(c, c, c + d2 * (len * in), c + d1 * (len * in), with_alpha(col, 0.35f * in * out), with_alpha(col, 0));
        }
        b.flush();
    }
};
// @@MEDALS ─ A level finished: its medal comes down swinging on its ribbon, glows, then fades.
struct MedalShow : Effect {
    V2 c; float r; int medal; float t = 0, dur;
    MedalShow(V2 centre, float radius, int medal, float dur) : c(centre), r(radius), medal(medal), dur(dur) {}
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override {
        const float in = ease_out_back(clamp01(t / 0.7f)), out = clamp01((dur - t) / 0.8f);
        const float swing = std::sin(t * 3.2f) * std::exp(-t * 0.9f);   // a damped swing
        const V2 p = c + V2{swing * r * 0.35f, -(1 - in) * r * 3.0f};
        draw::circle(p, r * 2.6f, hex(MEDAL_COLORS[medal], uint8_t(90 * out)), hex(MEDAL_COLORS[medal], 0), r * 2.6f);
        draw_medal(p, r * (0.7f + 0.3f * in), medal, out * clamp01(t / 0.25f), t * 2.0);
    }
};
// Glitter: gold and white stars twinkling all over the window (the grandest wins).
struct Glitter : Effect {
    struct P { V2 p; float ph, sp, size; Rgba c; };
    std::vector<P> ps; float t = 0, dur;
    Glitter(Box area, std::mt19937& rng, int n, float dur) : dur(dur) {
        std::uniform_real_distribution<float> U(0, 1);
        for (int i = 0; i < n; i++)
            ps.push_back({{area.x + U(rng) * area.w, area.y + U(rng) * area.h}, U(rng) * 6.28f, 2 + 3 * U(rng), area.h * (0.006f + 0.01f * U(rng)), i % 3 ? hex(0xffd75a) : hex(0xffffff)});
    }
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override {
        const float out = clamp01((dur - t) / 1.0f), in = clamp01(t / 0.5f);
        draw::Batch b;
        for (auto& p : ps) {
            const float tw = std::pow(std::max(0.0f, std::sin(p.ph + t * p.sp)), 6.0f) * in * out;
            if (tw < 0.03f) continue;
            const float L = p.size * (0.5f + tw);
            b.quad(p.p + V2{-L, 0}, p.p + V2{0, -L * 0.18f}, p.p + V2{L, 0}, p.p + V2{0, L * 0.18f}, with_alpha(p.c, tw));
            b.quad(p.p + V2{0, -L}, p.p + V2{L * 0.18f, 0}, p.p + V2{0, L}, p.p + V2{-L * 0.18f, 0}, with_alpha(p.c, tw));
        }
        b.flush();
    }
};

// ── The effects of the powers (@@POWERS) ──
// An effect started later (a meteor's impact, debris after the quake's first shocks).
struct Delayed : Effect {
    float wait; std::unique_ptr<Effect> e;
    Delayed(float wait, std::unique_ptr<Effect> e) : wait(wait), e(std::move(e)) {}
    bool update(float dt) override {
        if (wait > 0) { wait -= dt; return true; }
        return e->update(dt);
    }
    void draw(TextEngine& text) override { if (wait <= 0) e->draw(text); }
};
// Cracks opening in the board (the quake): crevices that run from a few points, widest
// in their middle and tapering to their ends, a dark gap between a lit lip and a shaded
// one; thinner branches fork off. They run (0–0.45 s), open (to 0.6 s), stay, then close
// (1.1–1.6 s) as the pieces land. dark: the gap's colour, edge: the lit lip's (theme).
struct Cracks : Effect {
    struct Crack { std::vector<V2> pts; float width, at; };   // at: when it starts running (0..1 of the run)
    std::vector<Crack> cracks; float t = 0, dur = 1.6f; Rgba dark, edge;
    Cracks(Box area, Rgba dark, Rgba edge, std::mt19937& rng) : dark(dark), edge(edge) {
        std::uniform_real_distribution<float> U(0, 1);
        const float q = area.w / 8;
        auto clampp = [&](V2 p) { return V2{std::clamp(p.x, area.x + 2, area.right() - 2), std::clamp(p.y, area.y + 2, area.bottom() - 2)}; };
        auto run = [&](V2 p, float ang, int n, float step, float width, float at) {
            Crack c{{p}, width, at};
            for (int k = 0; k < n; k++) {
                ang += (U(rng) - 0.5f) * 0.9f;
                p = clampp(p + V2{std::cos(ang), std::sin(ang)} * (step * (0.6f + 0.8f * U(rng))));
                c.pts.push_back(p);
            }
            cracks.push_back(c);
            return c;
        };
        for (int c = 0; c < 4; c++) {
            const V2 start{area.x + area.w * (0.2f + 0.6f * U(rng)), area.y + area.h * (0.2f + 0.6f * U(rng))};
            const float a0 = U(rng) * 6.283f;
            for (int side = 0; side < 2; side++) {   // a main crevice both ways from its start
                Crack main = run(start, a0 + side * 3.1416f, 7, q * 0.32f, q * 0.11f, 0.0f);
                for (size_t k = 2; k + 1 < main.pts.size(); k += 2)   // branches
                    if (U(rng) < 0.7f) run(main.pts[k], a0 + side * 3.1416f + (U(rng) < 0.5f ? 1.0f : -1.0f) * (0.7f + 0.5f * U(rng)), 3, q * 0.22f, q * 0.05f, 0.35f + 0.1f * k / main.pts.size());
            }
        }
    }
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override {
        const float grow = clamp01(t / 0.45f), open = ease_out_cubic(clamp01((t - 0.15f) / 0.45f)), close = 1 - clamp01((t - 1.1f) / 0.5f);
        draw::Batch gap, lip;
        for (auto& c : cracks) {
            const size_t n = c.pts.size();
            const float shown = clamp01((grow - c.at) / std::max(0.05f, 1 - c.at)) * float(n - 1);   // how far it has run
            for (size_t k = 0; k + 1 < n && float(k) < shown; k++) {
                const float f0 = float(k) / float(n - 1), f1 = std::min(float(k + 1), shown) / float(n - 1);
                const V2 a = c.pts[k], b = c.pts[k] + (c.pts[k + 1] - c.pts[k]) * std::min(1.0f, shown - float(k));
                auto half = [&](float f) { return c.width * 0.5f * std::sin(f * float(M_PI)) * open * close + 0.6f; };   // tapered ends
                const V2 d = normalized(b - a), nrm{-d.y, d.x};
                const float h0 = half(f0), h1 = half(f1);
                // the lit lip (above), the shaded lip (below), the dark gap between
                lip.quad(a + nrm * (h0 * 1.6f), b + nrm * (h1 * 1.6f), b + nrm * h1, a + nrm * h0, with_alpha(edge, 0.85f * close));
                lip.quad(a - nrm * h0, b - nrm * h1, b - nrm * (h1 * 1.45f), a - nrm * (h0 * 1.45f), hex(0x000000, uint8_t(110 * close)));
                gap.quad(a + nrm * h0, b + nrm * h1, b - nrm * h1, a - nrm * h0, with_alpha(dark, close));
            }
        }
        lip.flush();
        gap.flush();
    }
};
// A meteor falling on a square: a glowing head and its tail, from the top right.
struct Meteor : Effect {
    V2 from, to; float t = 0, dur, size; Rgba col;
    Meteor(V2 to, float q, Rgba col, float dur = 0.5f) : from(to + V2{q * 3.0f, -q * 5.0f}), to(to), dur(dur), size(q), col(col) {}
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override {
        const float k = t / dur, e = k * k;
        const V2 p = from + (to - from) * e, d = normalized(to - from);
        for (int i = 8; i >= 0; i--) {      // the tail: fading discs behind the head
            const V2 c = p - d * (size * 0.22f * i);
            draw::circle(c, size * (0.2f - 0.016f * i), with_alpha(col, 0.6f * (1 - i / 9.0f)), with_alpha(col, 0), size * 0.1f);
        }
        draw::circle(p, size * 0.3f, with_alpha(col, 0.5f), with_alpha(col, 0), size * 0.25f);
        draw::circle(p, size * 0.13f, hex(0xfff8e0));
    }
};
// Glowing sparks along a flight (the free jump, the swap): from a to b, lifted by
// height (in squares, up the screen) and bent sideways by bend, over dur seconds.
struct Trail : Effect {
    V2 a, b; float q, height, bend, dur, t = 0; Rgba col;
    struct P { V2 p; float life; };
    std::vector<P> ps; float emit = 0;
    Trail(V2 a, V2 b, float q, float height, float bend, float dur, Rgba col) : a(a), b(b), q(q), height(height), bend(bend), dur(dur), col(col) {}
    V2 at(float k) const {
        const V2 d = b - a, n = length(d) > 0 ? V2{-d.y, d.x} * (1 / length(d)) : V2{0, 0};
        const float k2 = ease_in_out_cubic(k), arc = std::sin(k * float(M_PI));
        return a + d * k2 + n * (bend * q * arc) + V2{0, -height * q * arc};
    }
    bool update(float dt) override {
        t += dt;
        if (t < dur)
            for (emit += dt * 90; emit >= 1; emit -= 1) ps.push_back({at(t / dur), 0.45f});
        for (auto& p : ps) p.life -= dt;
        std::erase_if(ps, [](const P& p) { return p.life <= 0; });
        return t < dur || !ps.empty();
    }
    void draw(TextEngine&) override {
        draw::Batch batch;
        for (auto& p : ps) batch.dot(p.p, q * 0.06f * (p.life / 0.45f) + 1, with_alpha(col, p.life / 0.45f));
        batch.flush();
    }
};
// A teleporter's beam on a square (the swap): a column of light and sparkles drifting
// up and down in it, glittering at its strongest midway, then fading.
struct Transporter : Effect {
    V2 c; float q, t = 0, dur; Rgba col;
    struct P { float x, y, ph, sp; };
    std::vector<P> ps;
    Transporter(V2 c, float q, float dur, Rgba col, std::mt19937& rng) : c(c), q(q), dur(dur), col(col) {
        std::uniform_real_distribution<float> U(0, 1);
        for (int i = 0; i < 110; i++) ps.push_back({(U(rng) - 0.5f) * 0.62f, U(rng), U(rng) * 6.28f, 0.3f + 0.7f * U(rng)});
    }
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override {
        const float k = t / dur, glow = std::sin(k * float(M_PI));            // strongest midway
        const float top = c.y - q * 1.15f, bottom = c.y + q * 0.38f, h = bottom - top;
        draw::rect({c.x - q * 0.38f, top, q * 0.76f, h}, with_alpha(col, 0.26f * glow));
        draw::rect({c.x - q * 0.2f, top, q * 0.4f, h}, with_alpha(col, 0.22f * glow));
        draw::rect({c.x - q * 0.08f, top, q * 0.16f, h}, with_alpha(hex(0xffffff), 0.25f * glow));
        draw::circle({c.x, bottom - q * 0.05f}, q * 0.42f, with_alpha(col, 0.45f * glow), with_alpha(col, 0), q * 0.2f);
        draw::Batch b;
        for (auto& p : ps) {
            const float y = top + h * std::fmod(p.y + (p.ph > 3.14f ? 1 : -1) * t * p.sp * 0.6f + 2.0f, 1.0f);
            const float tw = std::pow(std::max(0.0f, std::sin(p.ph + t * 22 * p.sp)), 4.0f) * glow;
            if (tw < 0.05f) continue;
            const V2 pt{c.x + p.x * q, y};
            const float L = q * 0.045f * (0.5f + tw);
            b.quad(pt + V2{-L, 0}, pt + V2{0, -L * 0.25f}, pt + V2{L, 0}, pt + V2{0, L * 0.25f}, with_alpha(hex(0xffffff), tw));
            b.quad(pt + V2{0, -L}, pt + V2{L * 0.25f, 0}, pt + V2{0, L}, pt + V2{-L * 0.25f, 0}, with_alpha(col, tw));
        }
        b.flush();
    }
};
// Ice bursting on a piece (the freeze, the thaw): shards flying out and a cold ring.
struct FrostBurst : Effect {
    struct P { V2 p, v; float life, ang; };
    std::vector<P> ps; V2 c; float q, t = 0;
    FrostBurst(V2 c, float q, std::mt19937& rng) : c(c), q(q) {
        std::uniform_real_distribution<float> U(0, 1);
        for (int i = 0; i < 26; i++) {
            const float a = U(rng) * 6.283f, sp = q * (1.2f + 2.4f * U(rng));
            ps.push_back({c, {std::cos(a) * sp, std::sin(a) * sp - q}, 0.5f + 0.4f * U(rng), U(rng) * 6.283f});
        }
    }
    bool update(float dt) override {
        t += dt;
        for (auto& p : ps) { p.p = p.p + p.v * dt; p.v.y += q * 4 * dt; p.life -= dt; p.ang += dt * 6; }
        return t < 0.9f;
    }
    void draw(TextEngine&) override {
        const float k = std::clamp(t / 0.5f, 0.0f, 1.0f);
        draw::ring(c, q * (0.3f + 0.4f * k), q * 0.05f * (1 - k) + 1, hex(0xbfefff, uint8_t(220 * (1 - k))));
        for (auto& p : ps) {
            if (p.life <= 0) continue;
            const V2 d{std::cos(p.ang), std::sin(p.ang)};
            draw::line(p.p - d * (q * 0.05f), p.p + d * (q * 0.05f), q * 0.025f, hex(0xe6faff, uint8_t(255 * std::min(1.0f, p.life * 2))));
        }
    }
};
// A cage of light closing on a piece (the prison): a ring of runes tightens on the
// ground, bars of light fall from the sky around the piece and stick in the board, a
// ring caps them, the cage glows, then fades (the holes stay, the real prison).
struct Cage : Effect {
    V2 c; float q, t = 0, dur = 1.8f; Rgba col;
    static constexpr int BARS = 8;
    Cage(V2 c, float q, Rgba col) : c(c), q(q), col(col) {}
    bool update(float dt) override { t += dt; return t < dur; }
    // a point of the cage's ring at height h (up the screen), angle a: an ellipse (the board seen from above, tilted)
    V2 at(float a, float r, float h) const { return c + V2{std::cos(a) * r, std::sin(a) * r * 0.45f - h + q * 0.22f}; }
    void draw(TextEngine&) override {
        const float fade = 1 - clamp01((t - 1.3f) / 0.5f);
        const float r = q * 0.52f, top_h = q * 1.0f;
        // the ring of runes on the ground, tightening
        const float rk = ease_out_cubic(clamp01(t / 0.45f)), rr = r * (2.4f - 1.4f * rk);
        for (int i = 0; i < 24; i++) {
            const float a0 = i * 6.2832f / 24 + t * 1.5f, a1 = a0 + 0.17f;
            draw::line(at(a0, rr, 0), at(a1, rr, 0), q * 0.035f, with_alpha(col, 0.85f * rk * fade));
            if (i % 3 == 0) draw::line(at(a0, rr * 0.88f, 0), at(a0, rr * 1.12f, 0), q * 0.025f, with_alpha(hex(0xffffff), 0.7f * rk * fade));
        }
        // the bars: each falls in turn from above, back ones first, and sticks in the board
        auto bar = [&](int i) {
            const float a = i * 6.2832f / BARS - 1.5708f;
            const float start = 0.3f + 0.05f * i, k = ease_in_out_cubic(clamp01((t - start) / 0.28f));
            if (k <= 0) return;
            const float drop = (1 - k) * q * 2.5f;
            const V2 bot = at(a, r, -0.0f) - V2{0, drop}, topp = at(a, r, top_h) - V2{0, drop};
            draw::line(bot, topp, q * 0.11f, with_alpha(col, 0.35f * fade));
            draw::line(bot, topp, q * 0.05f, with_alpha(hex(0xfff6d8), 0.95f * fade));
            if (k >= 1 && t < start + 0.45f) {   // the impact's spark
                const float sk = (t - start - 0.28f) / 0.17f;
                draw::circle(bot, q * 0.16f * (1 - sk), with_alpha(hex(0xffffff), 0.8f * (1 - sk)), with_alpha(col, 0), q * 0.08f);
            }
        };
        for (int i = 0; i < BARS; i++) if (std::sin(i * 6.2832f / BARS - 1.5708f) < 0) bar(i);   // behind the piece
        // the cap: a ring at the top once the bars are in
        const float ck = clamp01((t - 0.75f) / 0.2f);
        if (ck > 0)
            for (int i = 0; i < 32; i++) {
                const float a0 = i * 6.2832f / 32, a1 = a0 + 6.2832f / 32;
                draw::line(at(a0, r, top_h), at(a1, r, top_h), q * 0.05f, with_alpha(hex(0xfff6d8), ck * fade));
            }
        // the glow inside, strongest once closed
        draw::circle(c, q * 0.6f, with_alpha(col, 0.3f * ck * fade), with_alpha(col, 0), q * 0.3f);
        for (int i = 0; i < BARS; i++) if (std::sin(i * 6.2832f / BARS - 1.5708f) >= 0) bar(i);   // in front of it
    }
};

class FxLayer {
public:
    void add(std::unique_ptr<Effect> e) { list_.push_back(std::move(e)); }
    void update(float dt) {
        for (size_t i = 0; i < list_.size();)
            if (!list_[i]->update(dt)) list_.erase(list_.begin() + i);
            else i++;
    }
    void draw(TextEngine& text) {
        for (auto& e : list_) e->draw(text);
    }
    void clear() { list_.clear(); }
    bool empty() const { return list_.empty(); }

private:
    std::vector<std::unique_ptr<Effect>> list_;
};

// ─── @@UI ───────────────────────────────────────────────────────────────────
// Immediate-mode widgets: there is no widget object; every frame, the scene
// calls ui.button(...) where the button must be, and the call both draws it and
// tells whether it was clicked. The only memory is a small per-id animation
// value (hover, press), kept in a map.
struct Input {
    V2 mouse{-1, -1};
    bool down = false;       // left button held
    bool pressed = false;    // went down this frame
    bool released = false;   // went up this frame
    bool rdown = false, rpressed = false;   // right button: held, went down this frame
    float wheel = 0;
    // Files given this frame: dropped on the window ("drop") or chosen in a
    // file dialog (the purpose given to App::choose_file).
    std::vector<std::pair<std::string, std::string>> files;   // (purpose, path)
    std::vector<SDL_Keycode> keys;   // keys pressed this frame
    std::string text;                // characters typed this frame (UTF-8, SDL_EVENT_TEXT_INPUT)
    int clicks = 1;                  // the left press of this frame: 1 single, 2 double, 3 triple click (SDL counts them)
    // The editing keys of the text fields this frame, key repeats included, with
    // the modifiers held: ← → Home End Backspace Delete, and with Ctrl (or ⌘):
    // A C X V Z Y.
    struct EditKey { SDL_Keycode key; SDL_Keymod mod; };
    std::vector<EditKey> edit_keys;
    bool key(SDL_Keycode k) const { return std::find(keys.begin(), keys.end(), k) != keys.end(); }
    void eat(SDL_Keycode k) { keys.erase(std::remove(keys.begin(), keys.end(), k), keys.end()); }
};

// The colours of the interface (independent of the board theme).
namespace pal {
const Rgba panel = hex(0x1a202b, 235), panel_border = hex(0xffffff, 22), text = hex(0xeef2f7), dim = hex(0x9aa6b6),
           faint = hex(0x5c6878), accent = hex(0xf2b45a), accent2 = hex(0x5ee7ff), good = hex(0x4ade80), bad = hex(0xff6b6b),
           button = hex(0x2a3342), button_hi = hex(0x3a4659);
}

enum class Style { Normal, Primary, Ghost, Danger };

class Ui {
public:
    Ui(TextEngine& t, Input& in) : text(t), in(in) {}
    TextEngine& text;
    Input& in;
    float s = 1;              // scale (design → pixels)
    float dt = 0;
    bool hovering = false;    // a clickable widget is under the mouse (hand cursor)
    std::string focus;        // the text field being typed in ("" = none)
    // The focused text field's editing state: the caret and the other end of the
    // selection (bytes, at UTF-8 character boundaries; anchor == caret: no
    // selection), a drag selecting with the mouse, and its undo / redo history.
    size_t caret = 0, anchor = 0;
    bool selecting = false;
    struct TextState { std::string value; size_t caret; };
    std::vector<TextState> undo_stack, redo_stack;
    std::string history_of;   // the field the history belongs to
    bool last_typed = false;  // the last change was typing (typing in a row is one undo step)
    bool blocked = false;     // a modal box is open: widgets outside it ignore the mouse

    float anim(const std::string& id, bool target, float speed = 14) {
        float& v = anims_[id];
        v += ((target ? 1.0f : 0.0f) - v) * std::min(1.0f, speed * dt);
        return v;
    }
    bool hover(Box b) const { return !blocked && b.contains(in.mouse); }

    bool button(const std::string& id, Box b, const std::string& label, Style st = Style::Normal, bool enabled = true, float font = 20) {
        bool h = enabled && hover(b);
        if (h) hovering = true;
        float k = anim(id, h), pr = anim(id + "#p", h && in.down, 30);
        Rgba top, bottom, fg = pal::text;
        switch (st) {
        case Style::Primary: top = shade(pal::accent, 0.15f + 0.1f * k); bottom = shade(pal::accent, -0.2f + 0.1f * k); fg = hex(0x1a1206); break;
        case Style::Ghost: top = with_alpha(hex(0xffffff), 0.04f + 0.08f * k); bottom = top; break;
        case Style::Danger: top = shade(pal::bad, -0.2f + 0.1f * k); bottom = shade(pal::bad, -0.45f + 0.1f * k); break;
        default: top = mix(pal::button, pal::button_hi, k); bottom = shade(mix(pal::button, pal::button_hi, k), -0.15f); break;
        }
        if (!enabled) { top = with_alpha(top, 0.4f); bottom = with_alpha(bottom, 0.4f); fg = with_alpha(fg, 0.45f); }
        Box bb = b;
        bb.y += 2 * s * pr - s * k;
        draw::shadow({bb.x, bb.y + 3 * s, bb.w, bb.h}, 10 * s, 10 * s, hex(0x000000, 70));
        draw::round_box(bb, 10 * s, top, bottom);
        if (st != Style::Primary) draw::round_frame(bb, 10 * s, 1, with_alpha(hex(0xffffff), 0.06f + 0.1f * k));
        float fs = font * s;
        text.draw(Font::Bold, fs, label, {bb.center().x, bb.center().y - text.line_height(Font::Bold, fs) * 0.42f}, fg, Align::Center);
        return h && in.released;
    }
    bool toggle(const std::string& id, Box b, const std::string& label, bool& v, float font = 18) {
        bool h = hover(b);
        if (h) hovering = true;
        float k = anim(id, v), hv = anim(id + "#h", h);
        float th = b.h * 0.62f, tw = th * 1.8f;
        Box track{b.right() - tw, b.center().y - th / 2, tw, th};
        draw::round_box(track, th / 2, mix(hex(0x39424f), pal::accent, k));
        draw::circle({track.x + th / 2 + (tw - th) * k, track.center().y}, th * 0.4f, hex(0xffffff));
        text.draw(Font::Regular, font * s, label, {b.x, b.center().y - text.line_height(Font::Regular, font * s) * 0.45f},
                  mix(pal::dim, pal::text, std::max(k, hv)));
        if (h && in.released) { v = !v; return true; }
        return false;
    }
    // A row of choices; returns the selected index.
    int segmented(const std::string& id, Box b, const std::vector<std::string>& opts, int sel, float font = 17) {
        draw::round_box(b, b.h / 2, hex(0x0f141c, 200));
        float w = b.w / opts.size();
        float target = sel * w;
        float& x = anims_[id + "#x"];
        if (x == 0 && sel != 0) x = target;
        x += (target - x) * std::min(1.0f, 16 * dt);
        draw::round_box({b.x + x + 3, b.y + 3, w - 6, b.h - 6}, (b.h - 6) / 2, shade(pal::accent, 0.1f), shade(pal::accent, -0.15f));
        for (size_t i = 0; i < opts.size(); i++) {
            Box c{b.x + i * w, b.y, w, b.h};
            bool h = hover(c);
            if (h) hovering = true;
            Rgba fg = int(i) == sel ? hex(0x1a1206) : (h ? pal::text : pal::dim);
            text.draw(Font::Bold, font * s, opts[i], {c.center().x, c.center().y - text.line_height(Font::Bold, font * s) * 0.42f}, fg, Align::Center);
            if (h && in.released) sel = int(i);
        }
        return sel;
    }
    void panel(Box b, float radius = 16, Rgba col = pal::panel) {
        draw::shadow({b.x, b.y + 8 * s, b.w, b.h}, radius * s, 28 * s, hex(0x000000, 90));
        draw::round_box(b, radius * s, col, shade(col, -0.12f));
        draw::round_frame(b, radius * s, 1, pal::panel_border);
    }
    // Tabs; returns the selected index.
    int tabs(const std::string& id, Box b, const std::vector<std::string>& names, int sel) {
        float w = b.w / names.size();
        for (size_t i = 0; i < names.size(); i++) {
            Box c{b.x + i * w, b.y, w, b.h};
            bool h = hover(c);
            if (h) hovering = true;
            float k = anim(id + std::to_string(i), int(i) == sel);
            text.draw(Font::Bold, 17 * s, names[i], {c.center().x, c.y + (b.h - text.line_height(Font::Bold, 17 * s)) * 0.5f},
                      mix(h ? pal::text : pal::dim, pal::accent, k), Align::Center);
            draw::round_box({c.x + w * 0.2f, c.bottom() - 3 * s, w * 0.6f, 3 * s}, 1.5f * s, with_alpha(pal::accent, k));
            if (h && in.released) sel = int(i);
        }
        draw::rect({b.x, b.bottom(), b.w, 1}, pal::panel_border);
        return sel;
    }
    // A one-line text field: click to type; Enter, Escape or a click elsewhere
    // to stop. SDL only sends typed text between SDL_StartTextInput and
    // SDL_StopTextInput (see SDL_AppIterate, which follows `focus`).
    // A text field, edited as in any application:
    //   mouse   a click puts the caret at the clicked character (with Shift: extends
    //           the selection); dragging selects; a double click selects the word,
    //           a triple click the whole text;
    //   keys    ← → by character, with Ctrl by word, with Shift extending the
    //           selection; Home / End; Backspace / Delete (with Ctrl: a word);
    //           Ctrl+A selects all, Ctrl+C / X / V copy, cut, paste (the system
    //           clipboard), Ctrl+Z / Y (or Ctrl+Shift+Z) undo and redo;
    //   typing replaces the selection; Enter or Escape leaves the field.
    bool text_field(const std::string& id, Box b, std::string& value, const std::string& placeholder, float font = 17) {
        bool h = hover(b);
        if (h) hovering = true;
        const float fs = font * s, ty = b.center().y - text.line_height(Font::Regular, fs) * 0.45f;
        const float avail = b.w - 26 * s;
        auto prev_char = [&](size_t k) { if (k == 0) return k; k--; while (k > 0 && (uint8_t(value[k]) & 0xC0) == 0x80) k--; return k; };
        auto next_char = [&](size_t k) { if (k >= value.size()) return value.size(); k++; while (k < value.size() && (uint8_t(value[k]) & 0xC0) == 0x80) k++; return k; };
        // A word character: a letter or digit (any non-ASCII byte counts as a letter).
        auto word_at = [&](size_t k) { const unsigned char c = value[k]; return c >= 0x80 || std::isalnum(c) || c == '_'; };
        auto prev_word = [&](size_t k) {   // start of the word before k (skipping the separators)
            while (k > 0 && !word_at(prev_char(k))) k = prev_char(k);
            while (k > 0 && word_at(prev_char(k))) k = prev_char(k);
            return k;
        };
        auto next_word = [&](size_t k) {   // end of the word after k
            while (k < value.size() && !word_at(k)) k = next_char(k);
            while (k < value.size() && word_at(k)) k = next_char(k);
            return k;
        };
        // The part of the text shown starts at `first`, as far right as needed for the caret to show.
        auto first_shown = [&](size_t c) {
            size_t first = 0;
            while (first < c && text.width(Font::Regular, fs, value.substr(first, c - first)) > avail) first = next_char(first);
            return first;
        };
        // The character boundary nearest to the mouse's x, the text shown from `first`.
        auto index_at = [&](size_t first, float mx) {
            size_t k = first;
            while (k < value.size() && b.x + 12 * s + text.width(Font::Regular, fs, value.substr(first, next_char(k) - first))
                                           - 0.5f * text.width(Font::Regular, fs, value.substr(k, next_char(k) - k)) < mx)
                k = next_char(k);
            return k;
        };
        const bool was = focus == id;
        if (in.pressed && !blocked) {
            if (h) {
                focus = id;
                if (history_of != id) { undo_stack.clear(); redo_stack.clear(); history_of = id; last_typed = false; }
                const size_t first = was ? first_shown(std::min(caret, value.size())) : first_shown(value.size());
                const size_t k = index_at(first, in.mouse.x);
                const bool shift = SDL_GetModState() & SDL_KMOD_SHIFT;
                if (in.clicks >= 3) { anchor = 0; caret = value.size(); selecting = false; }
                else if (in.clicks == 2) {   // the word under the mouse (or the separators)
                    size_t a = k, c = k;
                    const bool w = k < value.size() ? word_at(k) : (k > 0 && word_at(prev_char(k)));
                    while (a > 0 && word_at(prev_char(a)) == w) a = prev_char(a);
                    while (c < value.size() && word_at(c) == w) c = next_char(c);
                    anchor = a; caret = c; selecting = false;
                } else {
                    caret = k;
                    if (!(shift && was)) anchor = k;
                    selecting = true;
                }
            } else if (was) focus.clear();
        }
        const bool f = focus == id;
        if (!in.down) selecting = false;
        if (f && selecting && in.down)   // dragging: the caret follows the mouse, the anchor stays
            caret = index_at(first_shown(std::min(caret, value.size())), in.mouse.x);
        bool changed = false;
        if (f) {
            caret = std::min(caret, value.size());
            anchor = std::min(anchor, value.size());
            auto sel_lo = [&] { return std::min(caret, anchor); };
            auto sel_hi = [&] { return std::max(caret, anchor); };
            // Before a change: the state goes to the undo history (typing in a row: once).
            auto remember = [&](bool typing) {
                if (!(typing && last_typed)) { undo_stack.push_back({value, caret}); if (undo_stack.size() > 200) undo_stack.erase(undo_stack.begin()); }
                redo_stack.clear();
                last_typed = typing;
            };
            auto erase_selection = [&] {
                value.erase(sel_lo(), sel_hi() - sel_lo());
                caret = anchor = sel_lo();
            };
            for (const Input::EditKey& e : in.edit_keys) {
                const bool shift = e.mod & SDL_KMOD_SHIFT, ctrl = e.mod & (SDL_KMOD_CTRL | SDL_KMOD_GUI);
                const bool has_sel = caret != anchor;
                auto move_to = [&](size_t k) { caret = k; if (!shift) anchor = k; };
                switch (e.key) {
                case SDLK_LEFT:
                    if (has_sel && !shift && !ctrl) move_to(sel_lo());
                    else move_to(ctrl ? prev_word(caret) : prev_char(caret));
                    last_typed = false;
                    break;
                case SDLK_RIGHT:
                    if (has_sel && !shift && !ctrl) move_to(sel_hi());
                    else move_to(ctrl ? next_word(caret) : next_char(caret));
                    last_typed = false;
                    break;
                case SDLK_HOME: move_to(0); last_typed = false; break;
                case SDLK_END: move_to(value.size()); last_typed = false; break;
                case SDLK_BACKSPACE:
                case SDLK_DELETE:
                    if (!has_sel) {   // select what the key removes: a character, or a word with Ctrl
                        if (e.key == SDLK_BACKSPACE) anchor = ctrl ? prev_word(caret) : prev_char(caret);
                        else anchor = ctrl ? next_word(caret) : next_char(caret);
                    }
                    if (caret != anchor) { remember(false); erase_selection(); changed = true; }
                    break;
                case SDLK_A: anchor = 0; caret = value.size(); break;
                case SDLK_C:
                case SDLK_X:
                    if (has_sel) {
                        SDL_SetClipboardText(value.substr(sel_lo(), sel_hi() - sel_lo()).c_str());
                        if (e.key == SDLK_X) { remember(false); erase_selection(); changed = true; }
                    }
                    break;
                case SDLK_V:
                    if (char* clip = SDL_GetClipboardText()) {
                        std::string t = clip;
                        SDL_free(clip);
                        std::replace(t.begin(), t.end(), '\n', ' ');   // one line
                        t.erase(std::remove(t.begin(), t.end(), '\r'), t.end());
                        if (!t.empty()) {
                            remember(false);
                            erase_selection();
                            value.insert(caret, t);
                            caret = anchor = caret + t.size();
                            changed = true;
                        }
                    }
                    break;
                case SDLK_Z:
                case SDLK_Y: {
                    const bool redo = e.key == SDLK_Y || shift;
                    auto& from = redo ? redo_stack : undo_stack;
                    auto& to = redo ? undo_stack : redo_stack;
                    if (!from.empty()) {
                        to.push_back({value, caret});
                        value = from.back().value;
                        caret = anchor = std::min(from.back().caret, value.size());
                        from.pop_back();
                        changed = true;
                    }
                    last_typed = false;
                    break;
                }
                default: break;
                }
            }
            if (!in.text.empty()) {
                remember(true);
                erase_selection();
                value.insert(caret, in.text);
                caret = anchor = caret + in.text.size();
                changed = true;
            }
            if (in.key(SDLK_RETURN) || in.key(SDLK_ESCAPE)) { focus.clear(); in.eat(SDLK_RETURN); in.eat(SDLK_ESCAPE); }
        }
        draw::round_box(b, 8 * s, hex(0x0f141c, 230));
        draw::round_frame(b, 8 * s, f ? 2 * s : 1, f ? pal::accent : pal::panel_border);
        if (value.empty() && !f) {   // the placeholder, cut with "…" to the field's width
            std::string ph = placeholder;
            if (text.width(Font::Regular, fs, ph) > avail) {
                while (!ph.empty() && text.width(Font::Regular, fs, ph + "\xE2\x80\xA6") > avail) {
                    ph.pop_back();
                    while (!ph.empty() && (uint8_t(ph.back()) & 0xC0) == 0x80) ph.pop_back();
                    if (!ph.empty() && uint8_t(ph.back()) >= 0xC0) ph.pop_back();   // a lead byte left alone
                }
                ph += "\xE2\x80\xA6";
            }
            text.draw(Font::Regular, fs, ph, {b.x + 12 * s, ty}, pal::faint);
        } else {
            const size_t c = f ? caret : value.size();
            const size_t first = first_shown(c);
            size_t last = c;   // after the caret: as much as fits
            while (last < value.size() && text.width(Font::Regular, fs, value.substr(first, next_char(last) - first)) <= avail) last = next_char(last);
            auto x_of = [&](size_t k) { k = std::clamp(k, first, last); return b.x + 12 * s + text.width(Font::Regular, fs, value.substr(first, k - first)); };
            if (f && caret != anchor) {   // the selection, behind the text
                const float x0 = x_of(std::min(caret, anchor)), x1 = x_of(std::max(caret, anchor));
                draw::rect({x0, ty, x1 - x0, fs * 1.15f}, with_alpha(pal::accent, 0.35f));
            }
            text.draw(Font::Regular, fs, value.substr(first, last - first), {b.x + 12 * s, ty}, pal::text);
            if (f && std::fmod(now_seconds(), 1.0) < 0.55)
                draw::rect({x_of(c), ty + 2 * s, 2 * s, fs * 1.05f}, pal::accent);
        }
        return changed;
    }
    // A label and "‹ value ›": returns the new index in names.
    int cycler(const std::string& id, Box b, const std::string& label, const std::vector<std::string>& names, int idx, float font = 16) {
        if (names.empty()) return 0;
        text.draw(Font::Regular, font * s, label, {b.x, b.center().y - text.line_height(Font::Regular, font * s) * 0.45f}, pal::dim);
        float vw = b.w * 0.62f;
        Box v{b.right() - vw, b.y, vw, b.h};
        draw::round_box(v, b.h / 2, hex(0x0f141c, 220));
        Box l{v.x, v.y, v.h, v.h}, r{v.right() - v.h, v.y, v.h, v.h};
        for (int k = 0; k < 2; k++) {
            Box a = k ? r : l;
            bool h = hover(a);
            if (h) hovering = true;
            float an = anim(id + (k ? ">" : "<"), h);
            draw::circle(a.center(), a.h * 0.4f, with_alpha(pal::accent, 0.15f + 0.5f * an));
            text.draw(Font::Black, font * 1.2f * s, k ? "\xE2\x80\xBA" : "\xE2\x80\xB9", {a.center().x, a.center().y - text.line_height(Font::Black, font * 1.2f * s) * 0.5f}, pal::text, Align::Center);
            if (h && in.released) idx = (idx + (k ? 1 : int(names.size()) - 1)) % int(names.size());
        }
        // The mouse wheel anywhere over the control (label, arrows, value) steps through the
        // choices, up like "›", and round like the arrows (long lists: the goals go up to 50).
        if (hover(b) && in.wheel != 0 && !blocked) {
            const int step = in.wheel > 0 ? 1 : -1, n = int(names.size());
            idx = ((idx + step) % n + n) % n;
            in.wheel = 0;
        }
        std::string shown = names[std::clamp(idx, 0, int(names.size()) - 1)];
        while (shown.size() > 3 && text.width(Font::Bold, font * s, shown) > vw - 2.4f * v.h) shown = shown.substr(0, shown.size() - 4) + "\xE2\x80\xA6";
        text.draw(Font::Bold, font * s, shown, {v.center().x, v.center().y - text.line_height(Font::Bold, font * s) * 0.45f}, pal::text, Align::Center);
        return idx;
    }
    void forget(const std::string& prefix) {
        for (auto it = anims_.begin(); it != anims_.end();)
            if (it->first.rfind(prefix, 0) == 0) it = anims_.erase(it);
            else ++it;
    }

private:
    std::unordered_map<std::string, float> anims_;
};

// ─── @@BOARD ────────────────────────────────────────────────────────────────
// The board on screen: where the squares are (rank 8 at the top, or at the
// bottom when flipped), how the pieces, holes and highlights are drawn, the
// animation of the last move, and the mouse (click a piece then a square, or
// drag it).
class BoardView {
public:
    Box area;                 // the squares shown (n × n)
    bool flipped = false;
    // The squares shown: files and ranks lo .. lo + n − 1 (8 × 8: 0, 8; Baby Yolah: 1, 6,
    // its ring of holes not drawn).
    int lo = 0, n = 8;
    const TargetRules* walls = nullptr;   // a target puzzle's walls: the human's moves follow them
    bool shown(int s) const { return sq_file(s) >= lo && sq_file(s) < lo + n && sq_rank(s) >= lo && sq_rank(s) < lo + n; }
    int selected = -1;        // the human's selected piece
    int drag_from = -1;       // a piece being dragged
    bool dragging = false;
    V2 press_pos;
    struct MoveAnim { bool active = false; Move m = Move::none(); int side = BLACK; double t0 = 0, dur = 0.34; float height = 1; } anim;   // height: the arc (the free jump: high)
    // Pieces moved together by a power (@@POWERS: the quake, the swap): each flies from
    // `from` to `to` on an arc lifted by height and bent sideways by bend (in squares).
    struct Slide { int from, to, side; float height, bend; };
    std::vector<Slide> slides;
    double slides_t0 = 0, slides_dur = 0;
    // Two pieces that turn into each other where they stand (the swap, a teleporter's
    // beam): over the morph each square shows the piece leaving fading out, flickering,
    // and the piece arriving fading in (the position already changed).
    int morph_a = -1, morph_b = -1;
    double morph_t0 = 0, morph_dur = 0;
    void set_morph(int a, int b, double t0, double dur) {
        std::swap(unit[a], unit[b]);
        std::swap(unit_side[a], unit_side[b]);
        std::swap(face_left[a], face_left[b]);
        morph_a = a; morph_b = b; morph_t0 = t0; morph_dur = dur;
        selected = -1;
    }
    bool morphing(double now) const { return morph_a >= 0 && now < morph_t0 + morph_dur; }
    // Starts slides (the position already changed): the units follow their pieces.
    void set_slides(std::vector<Slide> v, double t0, double dur) {
        const auto u0 = unit, us0 = unit_side;
        for (auto& sl : v) {
            unit[sl.to] = u0[sl.from];
            unit_side[sl.to] = us0[sl.from];
            float dx = center(sl.to).x - center(sl.from).x;
            face_left[sl.to] = dx < -1 ? true : dx > 1 ? false : face_left[sl.from];
        }
        slides = std::move(v);
        slides_t0 = t0;
        slides_dur = dur;
        selected = -1;
    }
    std::array<double, 64> hole_since{};   // time each hole appeared (for its animation)
    std::array<bool, 64> face_left{};      // the piece on this square looks left (its last move went left)
    // Which piece of its side stands on each square (0..3), so that the units
    // of a set keep their identity as they move: unit_side[sq] = its side.
    std::array<int8_t, 64> unit{}, unit_side{};
    // Numbers the pieces again (in square order) when the position does not
    // match what we know (a new game, a jump in the history).
    void sync_units(const Yolah& pos) {
        for (int side : {BLACK, WHITE}) {
            uint64_t bb = pos.bitboard(side);
            bool ok = true;
            std::array<bool, 8> seen{};
            for (uint64_t b = bb; b; b &= b - 1) {
                int sq = std::countr_zero(b);
                int u = unit[sq];
                if (unit_side[sq] != side || u < 0 || u > 7 || seen[u]) { ok = false; break; }
                seen[u] = true;
            }
            if (ok) continue;
            int k = 0;
            for (uint64_t b = bb; b; b &= b - 1) {
                int sq = std::countr_zero(b);
                unit[sq] = int8_t(k++);
                unit_side[sq] = int8_t(side);
            }
        }
    }
    Move last = Move::none();
    int hover_sq = -1;
    // Effects in the ground (the quake's cracks): drawn over the squares and the holes,
    // under the pieces; updated by the scene (scene_game).
    FxLayer ground_fx;

    float sq() const { return area.w / n; }
    Box square(int s) const {
        int f = sq_file(s), r = sq_rank(s);
        int col = (flipped ? 7 - f : f) - lo, row = (flipped ? r : 7 - r) - lo;
        return {area.x + col * sq(), area.y + row * sq(), sq(), sq()};
    }
    V2 center(int s) const { return square(s).center(); }
    int at(V2 p) const {
        if (!area.contains(p)) return -1;
        int col = std::clamp(int((p.x - area.x) / sq()), 0, n - 1) + lo, row = std::clamp(int((p.y - area.y) / sq()), 0, n - 1) + lo;
        int f = flipped ? 7 - col : col, r = flipped ? row : 7 - row;
        return r * 8 + f;
    }
    bool animating(double now) const { return (anim.active && now < anim.t0 + anim.dur) || (!slides.empty() && now < slides_t0 + slides_dur) || morphing(now); }
    void reset() {
        anim = {};
        slides.clear();
        ground_fx.clear();
        morph_a = morph_b = -1;
        hole_since.fill(-100);
        face_left.fill(false);
        unit.fill(-1);
        unit_side.fill(-1);
        last = Move::none();
        selected = drag_from = -1;
        dragging = false;
    }
    // A move was played (match already updated): animate it.
    void on_move(Move m, int side, double now, FxLayer& fx, const Theme& theme, std::mt19937& rng, float power = 0.4f) {
        selected = -1;
        if (m == Move::none()) return;   // a pass: the other side's last move stays marked
        last = m;
        anim = {true, m, side, now, 0.34};
        hole_since[m.from_sq()] = now + 0.08;
        float dx = center(m.to_sq()).x - center(m.from_sq()).x;     // on screen (the board may be flipped)
        face_left[m.to_sq()] = dx < -1 ? true : dx > 1 ? false : face_left[m.from_sq()];
        unit[m.to_sq()] = unit[m.from_sq()];          // (kept on from: an undo finds it there)
        unit_side[m.to_sq()] = unit_side[m.from_sq()];
        fx.add(std::make_unique<Shatter>(center(m.from_sq()), sq(), theme, power, rng));
    }

    // The human's input; returns a move when one is made.
    std::optional<Move> input(const Input& in, const Yolah& pos, bool human_turn, bool blocked) {
        hover_sq = blocked ? -1 : at(in.mouse);
        if (!human_turn || blocked) {
            if (!human_turn) selected = drag_from = -1, dragging = false;
            return std::nullopt;
        }
        const int me = pos.current_player();
        auto own = [&](int s) { return s >= 0 && (pos.bitboard(me) >> s & 1); };
        std::optional<Move> result;
        if (in.pressed && hover_sq >= 0) {
            if (own(hover_sq)) {
                selected = drag_from = hover_sq;
                press_pos = in.mouse;
            } else {
                // A click on a destination: the selected piece's move if it can go
                // there; else the move of the only piece that can (none or several:
                // nothing, the piece has to be chosen first).
                if (selected >= 0 && is_legal(pos, Move{Square(selected), Square(hover_sq)}, walls)) result = Move{Square(selected), Square(hover_sq)};
                else {
                    const auto moves = legal_moves(pos, walls);
                    int found = 0;
                    Move only = Move::none();
                    for (Move m : moves)
                        if (m != Move::none() && m.to_sq() == hover_sq) { found++; only = m; }
                    if (found == 1) result = only;
                    selected = -1;
                }
            }
        }
        if (in.down && drag_from >= 0 && length(in.mouse - press_pos) > sq() * 0.15f) dragging = true;
        if (in.released && drag_from >= 0) {
            if (dragging && hover_sq >= 0 && hover_sq != drag_from) {
                Move m{Square(drag_from), Square(hover_sq)};
                if (is_legal(pos, m, walls)) result = m;
            }
            dragging = false;
            drag_from = -1;
        }
        return result;
    }

    struct Look {
        const SpriteDef* sprite[2] = {nullptr, nullptr};
        std::vector<const SpriteDef*> units[2];   // the sprites of the 4 pieces of a side (a set's units); empty: sprite[side]
        bool halo[2] = {false, false};   // the human players
        std::string hole_style = "pit";  // HOLE_STYLES
        bool coords = true;
        std::optional<Move> hint;
        std::string hint_label;
        std::vector<Move> pv;     // drawn as faint numbered arrows (analysis tab)
        bool human_turn = false;
        int winner = -1;          // the game is over and this side won: its pieces play "win"
        int frozen = -1;          // this side's pieces are frozen (@@POWERS: Gel): icy, still, in a block of ice
        const std::map<int, std::string>* tiles = nullptr;          // a puzzle's special squares
        const std::vector<PlacedDecor>* decor = nullptr;            // a puzzle's decorations
        // The intuitive player's network (PolicyPlayer::insight) on the board: its preferred
        // moves as arrows and glowing pieces (intent), the squares that weigh (matters).
        const PolicyPlayer::Insight* insight = nullptr;
        bool intent = false, matters = false;
        // Drawn on the squares, below the legal moves and the pieces (a puzzle's targets:
        // a figurine standing over the square above covers them).
        std::function<void()> under_pieces;
    };

    void draw(TextEngine& text, BoardTextures& textures, const Theme& t, const Yolah& pos, const Look& look, double now, float s) {
        using namespace draw;
        const float q = sq();
        sync_units(pos);
        // The sprite of the piece on square sq of `side` (its unit in a set).
        auto piece_sprite = [&](int side, int sq) -> const SpriteDef& {
            const auto& u = look.units[side];
            if (u.empty()) return *look.sprite[side];
            int k = sq >= 0 && unit[sq] >= 0 ? unit[sq] : 0;
            return *u[size_t(k) % u.size()];
        };
        // Frame and shadow.
        Box frame = area.inset(-26 * s);
        shadow({frame.x, frame.y + 14 * s, frame.w, frame.h}, 22 * s, 46 * s, hex(0x000000, 150));
        if (Art* fa = ready_art(t.frame_art)) {
            draw_art_frame(*fa, now, frame, 26 * s);
        } else {
            round_box(frame, 22 * s, t.frame_top, t.frame_bottom);
            round_frame(frame.inset(6 * s), 17 * s, std::max(1.0f, 1.5f * s), with_alpha(t.frame_line, 0.55f));
            round_frame(area.inset(-3 * s), 4 * s, std::max(1.0f, 2 * s), with_alpha(hex(0x000000), 0.35f));
        }
        // The squares (flipped boards rotate the texture by 180°).
        const int full = int(std::lround(q * 8));
        SDL_Texture* tex = textures.get(t, full);
        SDL_FRect dst = area.frect(), src{lo * full / 8.0f, lo * full / 8.0f, n * full / 8.0f, n * full / 8.0f};
        SDL_RenderTextureRotated(R, tex, &src, &dst, flipped ? 180.0 : 0.0, nullptr, SDL_FLIP_NONE);
        // Squares drawn in the workshop: the theme's, then the puzzle's special ones.
        Art* tl = ready_art(t.tile_light);
        Art* td = ready_art(t.tile_dark);
        for (int s2 = 0; s2 < 64; s2++) {
            if (!shown(s2)) continue;
            Art* ta = (sq_file(s2) + sq_rank(s2)) % 2 == 1 ? tl : td;   // a1 is dark
            if (look.tiles) {
                auto it = look.tiles->find(s2);
                if (it != look.tiles->end())
                    if (Art* pa = ready_art(it->second)) ta = pa;
            }
            if (ta) draw_art(*ta, "idle", now, square(s2));
        }
        // Coordinates in the frame.
        if (look.coords) {
            float fs = 15 * s;
            for (int i = 0; i < n; i++) {   // named in the window's own frame (sq_name)
                int f = flipped ? n - 1 - i : i;
                text.draw(Font::Bold, fs, std::string(1, char('a' + f)), {area.x + (i + 0.5f) * q, area.bottom() + 5 * s}, with_alpha(t.coords, 0.85f), Align::Center);
                int r = flipped ? i : n - 1 - i;
                text.draw(Font::Bold, fs, std::string(1, char('1' + r)), {area.x - 14 * s, area.y + (i + 0.5f) * q - fs * 0.6f}, with_alpha(t.coords, 0.85f), Align::Center);
            }
        }
        // Last move.
        if (last != Move::none()) {
            for (int s2 : {int(last.from_sq()), int(last.to_sq())}) rect(square(s2), t.last_move);
        }
        // Holes.
        uint64_t holes = pos.empty_bitboard();
        for (int s2 = 0; s2 < 64; s2++) {
            if (!(holes >> s2 & 1) || !shown(s2)) continue;
            float k = ease_out_back(float((now - hole_since[s2]) / 0.35));
            if (now < hole_since[s2]) continue;
            draw_hole(square(s2), t, k, s, look.hole_style, now, s2);
        }
        ground_fx.draw(text);
        // The squares that weigh in the network's value (look.matters): each free square
        // tinted by the value the side to move would lose if it became a hole, scaled by the
        // largest; green: it helps the side to move, red: the opponent. The strongest show
        // the change of the win chance in points.
        const int stm = pos.current_player();
        if (look.matters && look.insight && look.insight->has_map) {
            const auto& in = *look.insight;
            float mx = 0.02f;
            for (int s2 = 0; s2 < 64; s2++)
                if (in.map_squares >> s2 & 1) mx = std::max(mx, std::abs(in.delta[s2]));
            for (int s2 = 0; s2 < 64; s2++) {
                if (!(in.map_squares >> s2 & 1) || !shown(s2)) continue;
                const float d = in.delta[s2], k = std::min(1.0f, std::abs(d) / mx);
                if (k < 0.04f) continue;
                const Rgba c = d > 0 ? hex(0x34e0a0) : hex(0xff4a6a);
                const Box b = square(s2).inset(q * 0.05f);
                round_box(b, q * 0.14f, with_alpha(c, 0.12f + 0.5f * k));
                round_frame(b, q * 0.14f, std::max(1.0f, q * 0.035f * k), with_alpha(c, 0.4f + 0.6f * k));
                const int pts = int(std::lround(50 * d));   // the value is in [−1, 1]: half of it is the win chance
                if (k > 0.3f && pts != 0)
                    text.draw(Font::Black, q * 0.21f, strf("%+d", pts), {b.right() - q * 0.07f, b.y + q * 0.03f}, hex(0xffffff, uint8_t(150 + 105 * k)), Align::Right);   // in the corner: the arrows cross the centre
            }
        }
        // Decorations (a puzzle's), above the squares and the holes, below the pieces.
        if (look.decor)
            for (auto& d : *look.decor)
                if (Art* da = find_art(d.art)) {
                    float x = flipped ? 8 - d.x : d.x, y = flipped ? 8 - d.y : d.y, w = d.scale * q;
                    draw_art(*da, "idle", now + d.x * 0.37 + d.y * 0.61, {area.x + x * q - w / 2, area.y + y * q - w / 2, w, w});
                }
        if (look.under_pieces) look.under_pieces();
        // Selection and legal moves.
        const int me = pos.current_player();
        int sel = drag_from >= 0 ? drag_from : selected;
        if (sel >= 0 && look.human_turn) {
            rect(square(sel), t.select);
            for (Move m : legal_moves(pos, walls)) {
                if (m == Move::none() || m.from_sq() != sel) continue;
                V2 c = center(m.to_sq());
                if (hover_sq == m.to_sq()) ring(c, q * 0.44f, q * 0.07f, with_alpha(t.legal, 1.6f));
                else circle(c, q * 0.15f, t.legal);
            }
        } else if (look.human_turn && hover_sq >= 0 && (pos.bitboard(me) >> hover_sq & 1)) {
            rect(square(hover_sq), with_alpha(t.select, 0.45f));
        }
        // The pieces the network wants to move (look.intent): a soft golden aura behind each
        // piece of the side to move, as bright as the probability of its moves together, breathing.
        std::array<float, 64> piece_p{};
        if (look.intent && look.insight)
            for (size_t i = 0; i < look.insight->moves.size(); i++)
                if (look.insight->moves[i] != Move::none()) piece_p[look.insight->moves[i].from_sq()] += look.insight->prob[i];
        if (look.intent && look.insight)
            for (int s2 = 0; s2 < 64; s2++) {
                const float pk = piece_p[s2];
                if (pk < 0.01f || !(pos.bitboard(stm) >> s2 & 1)) continue;
                const float br = 0.85f + 0.15f * float(std::sin(now * 3 + s2));
                const float a = std::min(1.0f, 0.25f + 0.75f * std::sqrt(pk)) * br;
                circle(center(s2), q * 0.5f, hex(0xffd34a, uint8_t(200 * a)), hex(0xffd34a, 0));
            }
        // Pieces (the one moving or dragged is drawn last, above everything).
        const uint64_t taken = pos.bitboard(BLACK) | pos.bitboard(WHITE) | pos.empty_bitboard();
        auto blocked = [&](int s2) {   // no free square around: the piece cannot move
            for (int df = -1; df <= 1; df++)
                for (int dr = -1; dr <= 1; dr++) {
                    int f = sq_file(s2) + df, r = sq_rank(s2) + dr;
                    if ((df || dr) && f >= 0 && f < 8 && r >= 0 && r < 8 && !(taken >> (r * 8 + f) & 1)) return false;
                }
            return true;
        };
        // From the top of the screen to the bottom: figurines standing above
        // their square overlap the ones behind them.
        std::vector<std::pair<int, int>> pieces;      // (square, side)
        for (int side : {BLACK, WHITE}) {
            uint64_t bb = pos.bitboard(side);
            for (int s2 = 0; s2 < 64; s2++)
                if (bb >> s2 & 1) pieces.push_back({s2, side});
        }
        std::sort(pieces.begin(), pieces.end(), [&](auto& x, auto& y) { return center(x.first).y < center(y.first).y; });
        const bool sliding = !slides.empty() && now < slides_t0 + slides_dur;
        auto slid = [&](int s2) {
            if (sliding)
                for (auto& sl : slides) if (sl.to == s2) return true;
            return false;
        };
        for (auto [s2, side] : pieces) {
            if (anim.active && now < anim.t0 + anim.dur && s2 == anim.m.to_sq()) continue;
            if (slid(s2)) continue;
            if (dragging && s2 == drag_from) continue;
            if (morphing(now) && (s2 == morph_a || s2 == morph_b)) {   // the swap: the leaving piece fades out, the arriving one in
                const int other = s2 == morph_a ? morph_b : morph_a, oside = pos.bitboard(BLACK) >> other & 1 ? BLACK : WHITE;
                const float k = clamp01(float((now - morph_t0) / morph_dur));
                const float in = smoothstep(0.3f, 0.85f, k), flick = 0.75f + 0.25f * std::sin(float(now) * 47 + s2);
                const float out = (1 - smoothstep(0.15f, 0.7f, k)) * flick;
                if (out > 0.01f) draw_piece(piece_sprite(oside, other), oside, center(s2), q * 0.4f, 0, now, out, false, "idle", now + s2 * 0.29, face_left[other]);
                if (in > 0.01f) draw_piece(piece_sprite(side, s2), side, center(s2), q * 0.4f, 0, now, in * (k < 0.85f ? flick : 1), look.halo[side], "idle", now + s2 * 0.29, face_left[s2]);
                continue;
            }
            const char* st = look.winner == side ? "win" : blocked(s2) ? "blocked" : "idle";
            if (look.frozen == side) {   // frozen: icy blue, still (one frame), then its block of ice
                g_tint = {165, 215, 255, 255};
                draw_piece(piece_sprite(side, s2), side, center(s2), q * 0.4f, 0, 0.37, 1, look.halo[side], "idle", 0.37 + s2 * 0.29, face_left[s2]);
                g_tint = {255, 255, 255, 255};
                draw_ice_block(center(s2), q, piece_sprite(side, s2).grow, now, s2);
                name_plate(text, piece_sprite(side, s2), center(s2));
                continue;
            }
            draw_piece(piece_sprite(side, s2), side, center(s2), q * 0.4f, 0, now, 1, look.halo[side], st, now + s2 * 0.29, face_left[s2]);
            name_plate(text, piece_sprite(side, s2), center(s2));
        }
        // Principal variation: numbered faint arrows.
        for (size_t i = 0; i < look.pv.size() && i < 6; i++) {
            Move m = look.pv[i];
            if (m == Move::none()) continue;
            Rgba col = i % 2 == 0 ? hex(0x5ee7ff, uint8_t(170 - i * 22)) : hex(0xff9ec0, uint8_t(170 - i * 22));
            V2 a = center(m.from_sq()), b = center(m.to_sq());
            arrow(a, b - normalized(b - a) * (q * 0.25f), q * 0.07f, col);
            circle(b, q * 0.14f, with_alpha(col, 1.2f));
            text.draw(Font::Black, q * 0.18f, std::to_string(i + 1), {b.x, b.y - q * 0.12f}, hex(0x10141c), Align::Center);
        }
        // The network's preferred moves (look.intent): its five best as arrows, gold, silver,
        // bronze, then blue and violet, as wide as their probability, sparks running along
        // them (the faster, the likelier), a medallion with the rank and the percentage.
        if (look.intent && look.insight && !look.insight->moves.empty()) {
            const auto& in = *look.insight;
            std::vector<size_t> ord(in.moves.size());
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return in.prob[x] > in.prob[y]; });
            static const uint32_t RANK_C[5] = {0xffd34a, 0xdfe8f4, 0xe0975a, 0x8ab4ff, 0xc89aff};
            size_t n = 0;
            while (n < std::min<size_t>(5, ord.size()) && (n == 0 || in.prob[ord[n]] >= 0.02f) && in.moves[ord[n]] != Move::none()) n++;
            for (size_t r = n; r-- > 0;) {   // the best drawn last, on top
                const Move m = in.moves[ord[r]];
                const float pk = in.prob[ord[r]];
                const Rgba c = hex(RANK_C[r]);
                const V2 a = center(m.from_sq()), b = center(m.to_sq());
                const V2 dir = normalized(b - a), tip = b - dir * (q * 0.2f);
                const float w = q * (0.035f + 0.1f * std::sqrt(pk));
                arrow(a + dir * (q * 0.2f), tip, w * 1.6f, hex(0x000000, 70));                  // its shadow
                arrow(a + dir * (q * 0.2f), tip, w, with_alpha(c, 0.55f + 0.45f * std::sqrt(pk)));
                const float len = length(tip - a), speed = 0.6f + 1.6f * pk;
                for (int k = 0; k < 3; k++) {   // sparks running to the head
                    const float u = std::fmod(float(now) * speed + k / 3.0f, 1.0f);
                    circle(a + dir * (q * 0.2f + (len - q * 0.2f) * u), w * 0.55f * (1 - 0.5f * u), hex(0xffffff, uint8_t(220 * (1 - u))));
                }
                const std::string lbl = strf("%zu \xC2\xB7 %d %%", r + 1, int(std::lround(100 * pk)));
                const float fs = q * 0.2f, tw = text.width(Font::Black, fs, lbl) + q * 0.16f;
                Box tag{b.x - tw / 2, b.y + q * 0.08f + 0.0f, tw, fs * 1.4f};
                round_box(tag, tag.h / 2, with_alpha(c, 0.95f));
                round_frame(tag, tag.h / 2, std::max(1.0f, q * 0.015f), hex(0x000000, 90));
                text.draw(Font::Black, fs, lbl, {tag.center().x, tag.y + fs * 0.1f}, hex(0x141820), Align::Center);
            }
        }
        // Hint arrow.
        if (look.hint && *look.hint != Move::none()) {
            V2 a = center(look.hint->from_sq()), b = center(look.hint->to_sq());
            float p = 0.75f + 0.25f * float(std::sin(now * 4));
            arrow(a, b - normalized(b - a) * (q * 0.18f), q * 0.11f, with_alpha(t.hint, p));
            if (!look.hint_label.empty()) {
                float fs = q * 0.2f, w = text.width(Font::Black, fs, look.hint_label) + q * 0.2f;
                V2 mid = a + (b - a) * 0.5f;
                Box tag{mid.x - w / 2, mid.y - q * 0.42f, w, fs * 1.45f};
                round_box(tag, tag.h / 2, with_alpha(t.hint, 0.95f));
                text.draw(Font::Black, fs, look.hint_label, {tag.center().x, tag.y + fs * 0.12f}, hex(0x0b1a10), Align::Center);
            }
        }
        // The free jump (@@POWERS, anim.height > 1.5): a real leap. It crouches (squashed),
        // takes off stretched, flies high on an arc arms up (its "win" animation) above its
        // shadow, lands squashed and bounces back. Phases of anim.dur: crouch 0–16 %,
        // flight 16–82 %, landing 82–100 %.
        if (anim.active && now < anim.t0 + anim.dur && anim.height > 1.5f) {
            const float u = float((now - anim.t0) / anim.dur);
            const V2 a = center(anim.m.from_sq()), b = center(anim.m.to_sq());
            V2 p = a, sq_scale{1, 1};
            float h = 0;
            const char* st = "idle";
            if (u < 0.16f) {   // the crouch
                const float k = std::sin(u / 0.16f * float(M_PI) * 0.5f);
                sq_scale = {1 + 0.18f * k, 1 - 0.28f * k};
            } else if (u < 0.82f) {   // the flight (the same path as its Trail: power_leap)
                const float k = (u - 0.16f) / 0.66f;
                p = a + (b - a) * ease_in_out_cubic(k);
                h = anim.height * q * std::sin(k * float(M_PI));
                const float stretch = std::max(0.0f, 1 - k * 4) * 0.25f + std::max(0.0f, k * 4 - 3) * 0.12f;   // at take-off, then before landing
                sq_scale = {1 - stretch * 0.5f, 1 + stretch};
                st = "win";
            } else {   // the landing and its bounce
                const float k = (u - 0.82f) / 0.18f;
                p = b;
                const float s1 = std::sin(k * float(M_PI)) * (1 - k * 0.5f);
                sq_scale = {1 + 0.22f * s1, 1 - 0.3f * s1};
                h = std::max(0.0f, std::sin(k * float(M_PI) * 2 - float(M_PI))) * q * 0.12f;   // a small rebound
            }
            const V2 ground = p;
            const float hk = std::clamp(h / (anim.height * q), 0.0f, 1.0f);
            circle(ground + V2{0, q * 0.22f}, q * (0.36f - 0.18f * hk), hex(0x000000, uint8_t(120 * (1 - 0.6f * hk))), hex(0x000000, 0), q * 0.12f);
            g_squash = sq_scale;
            draw_piece(piece_sprite(anim.side, anim.m.to_sq()), anim.side, p - V2{0, h}, q * 0.4f, hk, now, 1, look.halo[anim.side], st, now - anim.t0,
                       face_left[anim.m.to_sq()]);
            g_squash = {1, 1};
        } else if (anim.active && now < anim.t0 + anim.dur) {
            float k = ease_in_out_cubic(float((now - anim.t0) / anim.dur));
            V2 a = center(anim.m.from_sq()), b = center(anim.m.to_sq());
            V2 p = a + (b - a) * k;
            float lift = std::sin(k * float(M_PI));
            draw_piece(piece_sprite(anim.side, anim.m.to_sq()), anim.side, p + V2{0, -lift * q * 0.12f * anim.height}, q * 0.4f, lift, now, 1, look.halo[anim.side], "move", now - anim.t0,
                       face_left[anim.m.to_sq()]);
        }
        // The pieces a power moves (each on its arc, the lower ones on top).
        if (sliding) {
            const float k = std::clamp(float((now - slides_t0) / slides_dur), 0.0f, 1.0f), e = ease_in_out_cubic(k), arc = std::sin(k * float(M_PI));
            for (auto& sl : slides) {
                const V2 a = center(sl.from), b = center(sl.to), d = b - a;
                const V2 n = length(d) > 0 ? V2{-d.y, d.x} * (1 / length(d)) : V2{0, 0};
                const V2 p = a + d * e + n * (sl.bend * q * arc) + V2{0, -sl.height * q * arc};
                draw_piece(piece_sprite(sl.side, sl.to), sl.side, p, q * 0.4f, arc, now, 1, look.halo[sl.side], "move", now - slides_t0, face_left[sl.to]);
            }
        }
        // The dragged piece follows the mouse.
        if (dragging && drag_from >= 0 && (pos.bitboard(me) >> drag_from & 1))
            draw_piece(piece_sprite(me, drag_from), me, drag_pos, q * 0.4f, 1, now, 1, look.halo[me], "move", now, drag_pos.x < center(drag_from).x - 2);
    }
    V2 drag_pos;

private:
    // The plaque at the front of a figurine's base with its name ("plate" in
    // its drawing's file: the Généraux), engraved gold on dark bronze.
    void name_plate(TextEngine& text, const SpriteDef& sp, V2 c) {
        using namespace draw;
        const float q = sq();
        Art* art = sp.art.empty() ? nullptr : find_art(sp.art);
        if (!art || art->plate.empty() || q < 40) return;
        float fs = q * 0.125f;
        float w = text.width(Font::Bold, fs, art->plate) + q * 0.1f, h = fs * 1.35f;
        Box b{c.x - w / 2, c.y + q * 0.25f * sp.grow - h / 2, w, h};
        round_box(b, h * 0.25f, hex(0x2a1e14, 235));
        round_frame(b, h * 0.25f, std::max(1.0f, q * 0.012f), hex(0xc8a050, 230));
        text.draw(Font::Bold, fs, art->plate, {b.center().x, b.y + h * 0.1f}, hex(0xf0d890), Align::Center);
        // the rank: gold stars in a row, just above the plaque
        const float sr = fs * 0.42f, gap = sr * 2.3f;
        for (int i = 0; i < art->stars; i++) {
            V2 sc{b.center().x + (i - (art->stars - 1) * 0.5f) * gap, b.y - sr * 1.15f};
            std::vector<V2> pts, in;
            for (int k = 0; k < 10; k++) {
                float a = -float(M_PI) / 2 + k * float(M_PI) / 5, rr = (k % 2 ? 0.45f : 1.0f);
                pts.push_back(sc + V2{std::cos(a), std::sin(a)} * (sr * 1.25f * rr));
                in.push_back(sc + V2{std::cos(a), std::sin(a)} * (sr * rr));
            }
            poly_around(sc, pts, hex(0x2a1e14, 220));
            poly_around(sc, in, hex(0xf0c850));
        }
    }
    // The look of a hole: "pit" (the theme's colours), "lava", "water",
    // "void", "ice" or "bush" (HOLE_STYLES); k: its size while it opens.
    void draw_hole(Box b, const Theme& t, float k, float s, const std::string& style, double now, int sq) {
        using namespace draw;
        // A drawing: the puzzle's ("art:<id>"), or the theme's for the default style.
        std::string art_id = style.rfind("art:", 0) == 0 ? style.substr(4) : (style == "pit" ? t.hole_art : "");
        if (Art* ha = ready_art(art_id)) {
            double age = now - hole_since[sq];
            const ArtAnim* open = ha->anim("open");
            if (open && !open->frames.empty() && age < open->duration()) draw_art(*ha, "open", age, b);
            else draw_art(*ha, "idle", now + sq * 0.23, b);
            return;
        }
        Box h = b.inset(b.w * 0.07f);
        V2 c = h.center();
        h = {c.x - h.w * 0.5f * k, c.y - h.h * 0.5f * k, h.w * k, h.h * k};
        c = h.center();
        float r = h.w * 0.22f;
        const float seed = hash2(sq, 7, 3);
        auto deep = [&] { round_box({h.x, h.y, h.w, h.h * 0.45f}, r, hex(0x000000, 110), hex(0x000000, 0)); };
        if (style == "lava") {
            float p = 0.7f + 0.3f * float(std::sin(now * 2.5 + seed * 6));
            round_box(h.inset(-1.5f * s), r + 1.5f * s, hex(0x2a0c05));
            round_box(h, r, hex(0x5a1205), hex(0x260602));
            circle(c, h.w * 0.46f, hex(0xff9a2a, uint8_t(230 * p)), hex(0xff3d00, 0), 0);
            for (int i = 0; i < 3; i++) {
                float a = seed * 6 + i * 2.1f;
                line(c, c + V2{std::cos(a), std::sin(a)} * (h.w * 0.38f), std::max(1.0f, h.w * 0.035f), hex(0xffe08a, uint8_t(200 * p)));
            }
        } else if (style == "water") {
            round_box(h.inset(-1.5f * s), r + 1.5f * s, hex(0x0a2a40));
            round_box(h, r, hex(0x0f4f7a), hex(0x062033));
            // Calm water: three short ripples placed differently in each hole, each swaying a
            // little, slowly and out of step (no rings spreading from the centre: they drew the eye).
            for (int i = 0; i < 3; i++) {
                const float ph = float(now * 0.6 + seed * 6.3 + i * 2.1);
                const V2 o{h.x + h.w * (0.22f + 0.5f * hash2(sq, i, 31)) + h.w * 0.03f * std::sin(ph),
                           h.y + h.h * (0.24f + 0.18f * i + 0.06f * hash2(sq, i, 37))};
                const float half = h.w * (0.09f + 0.05f * hash2(sq, i, 41));
                std::vector<V2> wave;
                for (int k = 0; k <= 8; k++) {
                    const float u = k / 8.0f;
                    wave.push_back(o + V2{(2 * u - 1) * half, -std::sin(u * 6.28318f) * half * 0.22f});   // a flat "~"
                }
                polyline(wave, std::max(1.0f, h.w * 0.028f), hex(0x9fdcff, uint8_t(70 + 30 * std::sin(ph * 0.7f))));
            }
            deep();
        } else if (style == "void") {
            round_box(h.inset(-1.5f * s), r + 1.5f * s, hex(0x2b2160));
            round_box(h, r, hex(0x05030f), hex(0x120a35));
            for (int i = 0; i < 6; i++) {
                V2 p{h.x + h.w * (0.15f + 0.7f * hash2(sq, i, 11)), h.y + h.h * (0.15f + 0.7f * hash2(sq, i, 13))};
                float tw = 0.5f + 0.5f * float(std::sin(now * 3 + i * 1.7 + seed * 9));
                circle(p, std::max(0.8f, h.w * 0.025f), hex(0xffffff, uint8_t(90 + 160 * tw)));
            }
        } else if (style == "ice") {
            round_box(h.inset(-1.5f * s), r + 1.5f * s, hex(0x6fa9cf));
            round_box(h, r, hex(0xe6f7ff), hex(0x8cc4e6));
            V2 a = c + V2{-h.w * 0.3f, -h.h * 0.1f}, m = c + V2{h.w * 0.02f, h.h * 0.05f}, z = c + V2{h.w * 0.32f, -h.h * 0.22f};
            float w = std::max(1.0f, h.w * 0.025f);
            line(a, m, w, hex(0x3e7fae));
            line(m, z, w, hex(0x3e7fae));
            line(m, c + V2{h.w * 0.1f, h.h * 0.34f}, w, hex(0x3e7fae));
        } else if (style == "bush") {
            round_box(h.inset(-1.5f * s), r + 1.5f * s, hex(0x0c2a12));
            round_box(h, r, hex(0x24642f), hex(0x0f3317));
            for (int i = 0; i < 7; i++) {
                V2 p{h.x + h.w * (0.2f + 0.6f * hash2(sq, i, 5)), h.y + h.h * (0.2f + 0.6f * hash2(sq, i, 9))};
                circle(p, h.w * (0.12f + 0.08f * hash2(sq, i, 17)), shade(hex(0x3f9a4a), (hash2(sq, i, 21) - 0.5f) * 0.6f));
            }
        } else {
            round_box(h.inset(-1.5f * s), r + 1.5f * s, with_alpha(t.hole_rim, 0.9f), with_alpha(shade(t.hole_rim, 0.25f), 0.9f));
            round_box(h, r, shade(t.hole, -0.3f), shade(t.hole, 0.12f));
            deep();   // inner shadow at the top: the hole is deep
        }
    }
};

// Time per move offered to the AIs.
const std::vector<double> TIMES = {0.5, 1.0, 2.0, 5.0};
const std::vector<std::string> TIME_LABELS = {"0,5 s", "1 s", "2 s", "5 s"};
// The new-game screen also offers a time of one's choice (Settings::custom_time),
// within these values (the − / + buttons step through them).
const std::vector<double> CUSTOM_TIMES = {0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 45, 60, 90, 120};
std::string seconds_text(double v) {
    std::string t = strf("%g s", v);
    if (i18n::lang != "en") std::replace(t.begin(), t.end(), '.', ',');
    return t;
}
constexpr double CAMPAIGN_SECONDS = 2.0;    // the campaign's time per move (@@SCENE_CAMPAIGN)
constexpr int NB_CAMP_LEVELS = 6;           // its levels (App::CAMP_LEVELS)
// The thunder armour (@@THUNDER): a surprise, outside the campaign and never announced.
// The human's figurine wears it (fig_human_a7) once, in games of "Jouer" without any help
// or advantage, the player has beaten each of these AIs with Black and held each of
// them at least to a draw with White (thunder_check). ARMOR_LEVELS: the campaign's six
// armours and this one.
const char* const THUNDER_AIS[2] = {"resnet", "dev"};
constexpr int ARMOR_LEVELS = NB_CAMP_LEVELS + 1;
// The powers the campaign's levels unlock (@@POWERS), by level.
const char* const POWERS_NAMES[6] = {"Tremblement de terre", "Saut libre", "M\xC3\xA9t\xC3\xA9ores", "\xC3\x89" "change", "Gel", "Prison"};

// ─── @@PUZZLE ───────────────────────────────────────────────────────────────
// A puzzle (assets/puzzles/<id>.json): a position (any placement of the 4
// pieces of each side and of the holes), who starts, which side the player
// takes, the opposing AI, the goal (win by at least `margin` points) and its
// look (board theme, hole style, piece sprites, background image). A level
// (assets/levels/<id>.json) is a sequence of puzzles: each one unlocks the next.
const std::vector<std::pair<std::string, std::string>> HOLE_STYLES = {
    {"pit", "Selon le th\xC3\xA8me"}, {"lava", "Lave"}, {"water", "Eau"}, {"void", "Vide \xC3\xA9toil\xC3\xA9"}, {"ice", "Glace"}, {"bush", "Buisson"}};

constexpr int MAX_BONUS = 20;   // a puzzle's starting points per side: 0..MAX_BONUS
constexpr int MAX_MARGIN = 50;   // a puzzle's margin: 0..50 (the editor's goal list; a file's value is clamped)
constexpr int MAX_TURNS = 30;   // a puzzle's limit in turns (goal Keys): 0..MAX_TURNS
constexpr int MAX_END_DELAY = 3;   // a puzzle stops at most this many player moves after its outcome is settled
// The largest number of a target (the editor's "Ordre", the wheel, the files).
constexpr int MAX_TARGET_NUM = 16;
struct Puzzle {
    std::string id, name = "Nouveau puzzle", text;
    std::array<char, 64> cells{};   // by square (a1 = 0): '.' free, '#' hole, 'B' black, 'W' white
    int to_move = BLACK, human = BLACK;
    std::string opponent = "dev";
    int margin = 1;                 // win by at least this many points (Collect: targets)
    // The goal: Points (the score, win by `margin`), Collect (take at least `margin`
    // more targets than the opponent: a target is taken by the piece that lands on
    // it; equal: a draw, not reached), First (be the first to land on a target;
    // nobody: a draw). The target goals need the exact solver as opponent
    // (puzzle_opponent): the other AIs play for points.
    // All: be the first to take ALL one's targets (one's own and those of nobody: a target of
    // nobody taken by the opponent makes it impossible); nobody: a draw.
    // Keys: some pieces are key pieces (game/key_rules.h); a side whose key piece can no
    // longer move loses at once, the side that moved winning when one move blocks a key piece
    // of each. With `turns` > 0: after that many moves of each side, the sides with key
    // pieces have held (one side alone: it wins; both: a draw).
    enum Goal { Points = 0, Collect = 1, First = 2, All = 3, Keys = 4 };
    int goal = Points;
    uint64_t key_pieces = 0;        // Keys: the squares of the key pieces at the start (a1 = bit 0)
    int turns = 0;                  // Keys: the limit, in moves of each side (0: none)
    uint64_t targets = 0;           // the target squares (a1 = bit 0)
    // The targets of one side (BLACK, WHITE; the others: of nobody) and their numbers (0: no
    // order): the walls of game/target_rules.h (puzzle_walls). Target goals only.
    std::array<uint64_t, 2> target_only{0, 0};
    std::array<uint8_t, 64> target_order{};
    // Points each side starts with (BLACK, WHITE): written into the position's
    // score, so every AI sees them at the end of the game and in its exact
    // endgame search (not in its mid-game evaluation, which reads the board only).
    std::array<int, 2> bonus{0, 0};
    int time_index = 1;             // index in TIMES
    // When the game stops early (PuzzleOutcome): −1 = played to the end; k ≥ 0 =
    // k moves of the player after the outcome is settled (0: at once).
    // end_win: the goal is CERTAIN (no moves of either side can prevent it);
    // end_loss: the goal is out of reach against the best defence.
    int end_win = -1, end_loss = -1;
    // "N more targets": stop, lost, as soon as the targets still free cannot make up the
    // lead asked for, even if the player took them all (a loss the player sees by counting;
    // "end_loss" proves it earlier with the solver, which the player may not follow).
    bool stop_short = false;
    // A side that can no longer move (blocked for good): stop at once rather than
    // watch the other side play alone to the end. The result is then the exact one
    // with the best play of the side that can still move (puzzle_lead).
    // stop_blocked: when the player is blocked; stop_ai_blocked: when the opponent is.
    bool stop_blocked = false, stop_ai_blocked = false;
    // Target goals: stop as soon as the player can no longer take a target (First, Collect: none
    // of those it may take is within reach; All: it can no longer take all of its own). The
    // result: First, All lost; Collect the exact one, the opponent playing its best (PuzzleOutcome).
    bool stop_no_target = false;
    // The goal's sentence under the introduction and in the game panel: "" = the
    // automatic one (goal_text); goal_hidden: none at all.
    std::string goal_custom;
    bool goal_hidden = false;
    std::string theme, hole_style = "pit", sprite_black, sprite_white, background;
    // Drawings of the workshop placed on this puzzle's board.
    std::map<int, std::string> tiles;   // square → a "tile" drawing over it
    using Decor = PlacedDecor;
    std::vector<Decor> decor;
    Puzzle() {
        // The starting position of the game.
        Yolah y;
        for (int sq = 0; sq < 64; sq++)
            cells[sq] = (y.bitboard(BLACK) >> sq & 1) ? 'B' : (y.bitboard(WHITE) >> sq & 1) ? 'W' : '.';
    }
    int count(char c) const { return int(std::count(cells.begin(), cells.end(), c)); }
};

json puzzle_to_json(const Puzzle& p) {
    json rows = json::array();
    for (int r = 7; r >= 0; r--) {
        std::string row;
        for (int f = 0; f < 8; f++) row += p.cells[r * 8 + f];
        rows.push_back(row);
    }
    return {{"name", p.name}, {"text", p.text}, {"board", rows}, {"to move", p.to_move == BLACK ? "black" : "white"},
            {"player", p.human == BLACK ? "black" : "white"}, {"opponent", p.opponent}, {"margin", p.margin},
            {"bonus black", p.bonus[BLACK]}, {"bonus white", p.bonus[WHITE]},
            {"goal", p.goal == Puzzle::Collect ? "collect" : p.goal == Puzzle::First ? "first" : p.goal == Puzzle::All ? "all" : p.goal == Puzzle::Keys ? "keys" : "points"},
            {"key pieces", [&] {      // ["e5"]: the squares of the key pieces at the start
                 json t = json::array();
                 for (int sq = 0; sq < 64; sq++)
                     if ((p.key_pieces >> sq & 1) && (p.cells[sq] == 'B' || p.cells[sq] == 'W')) t.push_back(std::string{char('a' + sq % 8), char('1' + sq / 8)});
                 return t;
             }()},
            {"turns", p.turns},
            {"targets", [&] {
                 json t = json::array();
                 for (int sq = 0; sq < 64; sq++)
                     if (p.targets >> sq & 1) t.push_back(std::string{char('a' + sq % 8), char('1' + sq / 8)});
                 return t;
             }()},
            {"target owners", [&] {   // {"c3": "black"}: the targets of one side
                 json t = json::object();
                 for (int sq = 0; sq < 64; sq++)
                     for (int side : {BLACK, WHITE})
                         if (p.targets >> sq & p.target_only[side] >> sq & 1) t[std::string{char('a' + sq % 8), char('1' + sq / 8)}] = side == BLACK ? "black" : "white";
                 return t;
             }()},
            {"target order", [&] {    // {"c3": 1}: the numbers
                 json t = json::object();
                 for (int sq = 0; sq < 64; sq++)
                     if ((p.targets >> sq & 1) && p.target_order[sq]) t[std::string{char('a' + sq % 8), char('1' + sq / 8)}] = p.target_order[sq];
                 return t;
             }()},
            {"time index", p.time_index}, {"end on win", p.end_win}, {"end on loss", p.end_loss}, {"stop when targets short", p.stop_short}, {"stop when blocked", p.stop_blocked}, {"stop when ai blocked", p.stop_ai_blocked}, {"stop when no target", p.stop_no_target},  {"goal text", p.goal_custom}, {"hide goal", p.goal_hidden}, {"theme", p.theme}, {"hole style", p.hole_style},
            {"sprite black", p.sprite_black}, {"sprite white", p.sprite_white}, {"background", p.background},
            {"tiles", [&] {
                 json t = json::object();
                 for (auto& [sq, id] : p.tiles) t[std::string{char('a' + sq % 8), char('1' + sq / 8)}] = id;
                 return t;
             }()},
            {"decor", [&] {
                 json d = json::array();
                 for (auto& e : p.decor) d.push_back({{"art", e.art}, {"x", e.x}, {"y", e.y}, {"scale", e.scale}});
                 return d;
             }()}};
}
Puzzle puzzle_from_json(const json& j, const std::string& id) {
    Puzzle p;
    p.id = id;
    p.name = jstr(j, "name", p.name);
    p.text = jstr(j, "text");
    if (j.contains("board") && j["board"].is_array() && j["board"].size() == 8)
        for (int r = 0; r < 8; r++) {
            std::string row = j["board"][r].is_string() ? j["board"][r].get<std::string>() : "";
            for (int f = 0; f < 8; f++) {
                char c = f < int(row.size()) ? row[f] : '.';
                p.cells[(7 - r) * 8 + f] = (c == '#' || c == 'B' || c == 'W') ? c : '.';
            }
        }
    p.to_move = jstr(j, "to move", "black") == "white" ? WHITE : BLACK;
    p.human = jstr(j, "player", "black") == "white" ? WHITE : BLACK;
    p.opponent = jstr(j, "opponent", p.opponent);
    p.margin = std::clamp(int(jnum(j, "margin", 1)), 0, MAX_MARGIN);   // 0: at least a draw (« Égalité », « Autant de cibles »)
    p.bonus[BLACK] = std::clamp(int(jnum(j, "bonus black", 0)), 0, MAX_BONUS);
    p.bonus[WHITE] = std::clamp(int(jnum(j, "bonus white", 0)), 0, MAX_BONUS);
    p.time_index = std::clamp(int(jnum(j, "time index", 1)), 0, int(TIMES.size()) - 1);
    {
        const std::string g = jstr(j, "goal", "points");
        p.goal = g == "collect" ? Puzzle::Collect : g == "first" ? Puzzle::First : g == "all" ? Puzzle::All : g == "keys" ? Puzzle::Keys : Puzzle::Points;
    }
    p.turns = std::clamp(int(jnum(j, "turns", 0)), 0, MAX_TURNS);
    if (j.contains("targets") && j["targets"].is_array())
        for (auto& t : j["targets"])
            if (t.is_string() && t.get<std::string>().size() == 2) {
                const std::string k = t.get<std::string>();
                if (k[0] >= 'a' && k[0] <= 'h' && k[1] >= '1' && k[1] <= '8') p.targets |= uint64_t(1) << ((k[1] - '1') * 8 + (k[0] - 'a'));
            }
    auto square_of = [](const std::string& k) { return k.size() == 2 && k[0] >= 'a' && k[0] <= 'h' && k[1] >= '1' && k[1] <= '8' ? (k[1] - '1') * 8 + (k[0] - 'a') : -1; };
    if (j.contains("target owners") && j["target owners"].is_object())
        for (auto& [k, v] : j["target owners"].items()) {
            const int sq = square_of(k);
            if (sq >= 0 && v.is_string()) p.target_only[v.get<std::string>() == "white" ? WHITE : BLACK] |= uint64_t(1) << sq;
        }
    if (j.contains("key pieces") && j["key pieces"].is_array())
        for (auto& k : j["key pieces"])
            if (k.is_string() && square_of(k.get<std::string>()) >= 0) p.key_pieces |= uint64_t(1) << square_of(k.get<std::string>());
    if (j.contains("target order") && j["target order"].is_object())
        for (auto& [k, v] : j["target order"].items()) {
            const int sq = square_of(k);
            if (sq >= 0 && v.is_number()) p.target_order[sq] = uint8_t(std::clamp(v.get<int>(), 0, MAX_TARGET_NUM));
        }
    p.end_win = std::clamp(int(jnum(j, "end on win", -1)), -1, MAX_END_DELAY);
    p.end_loss = std::clamp(int(jnum(j, "end on loss", -1)), -1, MAX_END_DELAY);
    p.stop_short = jbool(j, "stop when targets short", false);
    p.stop_blocked = jbool(j, "stop when blocked", false) || jbool(j, "win when blocked", false) || jbool(j, "lose when blocked", false);   // (older names)
    p.stop_ai_blocked = jbool(j, "stop when ai blocked", false);
    p.stop_no_target = jbool(j, "stop when no target", false);
    p.goal_custom = jstr(j, "goal text");
    p.goal_hidden = jbool(j, "hide goal", false);
    p.theme = jstr(j, "theme");
    p.hole_style = jstr(j, "hole style", "pit");
    p.sprite_black = jstr(j, "sprite black");
    p.sprite_white = jstr(j, "sprite white");
    p.background = jstr(j, "background");
    if (!plain_file_name(p.background)) p.background.clear();
    if (j.contains("tiles") && j["tiles"].is_object())
        for (auto& [k, v] : j["tiles"].items())
            if (k.size() == 2 && k[0] >= 'a' && k[0] <= 'h' && k[1] >= '1' && k[1] <= '8' && v.is_string())
                p.tiles[(k[1] - '1') * 8 + (k[0] - 'a')] = v.get<std::string>();
    if (j.contains("decor") && j["decor"].is_array())
        for (auto& e : j["decor"])
            if (e.is_object()) p.decor.push_back({jstr(e, "art"), jnum(e, "x", 4), jnum(e, "y", 4), jnum(e, "scale", 1)});
    return p;
}
Yolah puzzle_position(const Puzzle& p) {
    uint64_t b = 0, w = 0, e = 0;
    for (int sq = 0; sq < 64; sq++) {
        uint64_t bit = uint64_t(1) << sq;
        if (p.cells[sq] == 'B') b |= bit;
        else if (p.cells[sq] == 'W') w |= bit;
        else if (p.cells[sq] == '#') e |= bit;
    }
    Yolah y;
    y.set_state(b, w, e, uint16_t(p.bonus[BLACK]), uint16_t(p.bonus[WHITE]), p.to_move == BLACK ? 0 : 1);
    return y;
}
// The key pieces at the start (goal Keys; none otherwise): those still on a piece of the
// board (the editor may have moved or removed one), and the limit in plies.
KeyState puzzle_keys(const Puzzle& p) {
    KeyState k;
    if (p.goal != Puzzle::Keys) return k;
    for (int sq = 0; sq < 64; sq++)
        if (p.key_pieces >> sq & 1) {
            if (p.cells[sq] == 'B') k.pieces[BLACK] |= uint64_t(1) << sq;
            else if (p.cells[sq] == 'W') k.pieces[WHITE] |= uint64_t(1) << sq;
        }
    k.left = p.turns > 0 ? 2 * p.turns : -1;
    return k;
}
// Why the puzzle cannot be played ("" when it can).
// The walls of a target puzzle (game/target_rules.h): its targets, their owners and
// numbers. Inactive (no walls) with the Points goal or without owners and numbers.
TargetRules puzzle_walls(const Puzzle& p) {
    TargetRules r;
    if (p.goal == Puzzle::Points || p.goal == Puzzle::Keys) return r;
    r.targets = p.targets;
    for (int side : {BLACK, WHITE}) r.only[side] = p.target_only[size_t(side)] & p.targets;
    for (int s = 0; s < 64; s++) r.order[s] = p.targets >> s & 1 ? p.target_order[size_t(s)] : 0;
    return r;
}
// The same, as a pointer for legal_moves and the like: nullptr when there are no walls.
const TargetRules* walls_or_null(const TargetRules& r) { return r.active() ? &r : nullptr; }
// Whether y is over: both sides blocked (with the walls of a target puzzle, if any).
bool over_with(const Yolah& y, const TargetRules* walls) { return walls ? walls->over(y) : y.game_over(); }
uint64_t all_targets_of(const Puzzle& p, int side);   // (below, with targets_taken)
// 4 pieces a side: any AI may play it. Fewer: only the exact solver (start_puzzle).
bool puzzle_full(const Puzzle& p) { return p.count('B') == 4 && p.count('W') == 4; }
std::string puzzle_opponent(const Puzzle& p);
std::string puzzle_problem(const Puzzle& p) {
    const TargetRules walls = puzzle_walls(p);
    // Up to 4 pieces a side (the engine's game); fewer only against the exact solver, the
    // other AIs having learnt on games of 4 against 4 (puzzle_full).
    if (p.count('B') > 4) return strf("Au plus 4 pi\xC3\xA8" "ces noires (il y en a %d).", p.count('B'));
    if (p.count('W') > 4) return strf("Au plus 4 pi\xC3\xA8" "ces blanches (il y en a %d).", p.count('W'));
    if (p.count(p.human == BLACK ? 'B' : 'W') == 0) return "Le joueur doit avoir au moins une pi\xC3\xA8" "ce.";
    if (!puzzle_full(p) && puzzle_opponent(p) != "solver")
        return "Moins de 4 pi\xC3\xA8" "ces dans un camp : choisis l'adversaire \xC2\xAB Solveur exact \xC2\xBB (page R\xC3\xA8gles).";
    if (over_with(puzzle_position(p), walls_or_null(walls))) return "Personne ne peut bouger : la partie serait d\xC3\xA9j\xC3\xA0 finie.";
    if (p.goal == Puzzle::Keys) {
        const KeyState k = puzzle_keys(p);
        if (!k.active()) return "Rois : d\xC3\xA9signe au moins un roi (pinceau Roi).";
        if (KeyState::any_blocked(k.pieces[BLACK] | k.pieces[WHITE], puzzle_position(p).free_squares())) return "Un roi est d\xC3\xA9j\xC3\xA0 bloqu\xC3\xA9.";
        if (p.turns == 0 && (k.pieces[BLACK] == 0 || k.pieces[WHITE] == 0))
            return "Rois d'un seul camp : fixe un nombre de tours (sans limite, ce camp finit toujours bloqu\xC3\xA9).";
    }
    else if (p.goal != Puzzle::Points && (p.targets & puzzle_position(p).free_squares()) == 0) return "Place au moins une cible sur une case libre (pinceau Cible).";
    if (p.goal == Puzzle::All && all_targets_of(p, p.human) == 0) return "Toutes les cibles : il faut au moins une cible au joueur (la sienne ou \xC3\xA0 personne).";
    return "";
}
// The opponent of a puzzle: its AI, or the exact solver for the target goals
// (the other AIs play for points and would not defend them).
std::string puzzle_opponent(const Puzzle& p) { return p.goal == Puzzle::Points ? p.opponent : "solver"; }
// The targets taken so far by each side: the destinations of the moves on a target.
// And, for the goal "all", the sides that can no longer take all their targets: a target
// of nobody taken by their opponent (who took a target is not on the board: a hole).
// And, for the goal Keys, where the key pieces stand and the plies left (KeyState).
struct TargetsTaken {
    std::array<int, 2> n{0, 0};
    uint8_t dead = 0;
    KeyState keys;
    int& operator[](int side) { return n[size_t(side)]; }
    int operator[](int side) const { return n[size_t(side)]; }
};
// At the start of the puzzle: nothing taken, the key pieces where the puzzle puts them.
TargetsTaken puzzle_start_state(const Puzzle& p) {
    TargetsTaken t;
    t.keys = puzzle_keys(p);
    return t;
}
TargetsTaken targets_taken(const Puzzle& p, const Match& m) {
    TargetsTaken t = puzzle_start_state(p);
    for (size_t i = 0; i < m.history.size(); i++) {
        const Move mv = m.history[i];
        if (p.goal == Puzzle::Keys) t.keys = t.keys.after(m.side_of(i), mv);
        if (mv == Move::none() || !(p.targets >> mv.to_sq() & 1)) continue;
        const int side = m.side_of(i);
        t[side]++;
        if (!(p.target_only[size_t(side)] >> mv.to_sq() & 1)) t.dead |= uint8_t(1 << (1 - side));
    }
    return t;
}
// Goal "all": the targets `side` must take (its own and those of nobody), and whether move
// m of the side to move of y takes the last of them, by itself all along (it wins).
uint64_t all_targets_of(const Puzzle& p, int side) { return p.targets & ~p.target_only[size_t(1 - side)]; }
bool finishes_all(const Puzzle& p, const Yolah& y, uint8_t dead, Move m) {
    if (p.goal != Puzzle::All || m == Move::none() || !(p.targets >> m.to_sq() & 1)) return false;
    const int us = y.current_player();
    return !(dead >> us & 1) && (all_targets_of(p, us) & y.free_squares() & ~(uint64_t(1) << m.to_sq())) == 0;
}
// The state after move m of the side to move of y: the targets it takes, the dead flags
// (All), the key pieces (Keys).
void advance(const Puzzle& p, TargetsTaken& t, const Yolah& y, Move m) {
    const int side = y.current_player();
    if (p.goal == Puzzle::Keys) { t.keys = t.keys.after(side, m); return; }
    if (m == Move::none() || p.goal == Puzzle::Points || !(p.targets >> m.to_sq() & 1)) return;
    t[side]++;
    if (!(p.target_only[size_t(side)] >> m.to_sq() & 1)) t.dead |= uint8_t(1 << (1 - side));
}
// Whether move m of the side to move of y ends the game at once, and how for its player
// (value: +1 won, −1 lost, 0 a draw): First, a target; All, its last target; Keys, a key
// piece blocked or the limit (t: the state before m).
bool ends_at_once(const Puzzle& p, const Yolah& y, const TargetsTaken& t, Move m, int& value) {
    value = 1;
    if (p.goal == Puzzle::First) return m != Move::none() && (p.targets >> m.to_sq() & 1);
    if (p.goal == Puzzle::All) return finishes_all(p, y, t.dead, m);
    if (p.goal != Puzzle::Keys) return false;
    Yolah c = y;
    c.play(m);
    return t.keys.after(y.current_player(), m).ends(c, y.current_player(), value);
}
// The exact solver set for a puzzle's goal.
EndgameSolver::Options puzzle_solver_options(const Puzzle& p, int tt_bits) {
    EndgameSolver::Options opt;
    opt.pass_rule = false;   // a puzzle's starting bonus can let a blocked player win
    opt.tt_bits = tt_bits;
    opt.goal = p.goal == Puzzle::Collect ? EndgameGoal::Collect : p.goal == Puzzle::First ? EndgameGoal::First : p.goal == Puzzle::All ? EndgameGoal::All
             : p.goal == Puzzle::Keys ? EndgameGoal::Keys : EndgameGoal::Points;
    // The private regions as exact reserves (Points goal): on positions of 22 to 26
    // free squares from real games, 2.5× faster on one thread, 4.4× on eight.
    opt.regions = true;
    opt.targets = p.targets;
    for (int side : {BLACK, WHITE}) opt.only[size_t(side)] = p.target_only[size_t(side)] & p.targets;
    opt.order = p.target_order;
    return opt;
}
// The solver of "Vérifier" (and of the Points goal's proofs of moves): 2^23 entries of
// 16 bytes (128 MB), its work shared between threads (EndgameSolver::split): measured
// ≈ 3× faster with 4 to 8 threads; beyond 8 the work searched in vain (after a winning
// move) grows faster than the cores it uses.
EndgameSolver::Options puzzle_check_options(const Puzzle& p) {
    EndgameSolver::Options opt = puzzle_solver_options(p, 23);
    opt.threads = std::clamp(hardware_threads() - 2, 1, 8);
    return opt;
}
// Whether the player reaches the goal from y with perfect play on both sides:
// > 0 reached, ≤ 0 not. taken: the targets taken so far (Collect).
// "At least N more" is "more", the opponent given N − 1 more: then only the
// sign is needed, far cheaper than the exact value.
int puzzle_lead(EndgameSolver& solver, const Yolah& y0, const Puzzle& p, TargetsTaken taken, const std::atomic_bool* stop, bool& ok) {
    const int human = p.human, stm = y0.current_player();
    const int sign = stm == human ? 1 : -1;
    // Reached or not: one null window ("the player's value ≥ 1?", or "the opponent's ≥ 0?").
    const int t = sign > 0 ? 1 : 0;
    const int* at_least = &t;
    EndgameSolver::Result r;
    if (p.goal == Puzzle::Points) {
        Yolah y = y0;
        auto [b, w] = y.score();
        // "lead ≥ margin" is "lead − (margin − 1) > 0": the shift goes to the opponent, or to
        // the player for margin 0 (at least a draw)
        if (p.margin >= 1) (human == BLACK ? w : b) += uint16_t(p.margin - 1);
        else (human == BLACK ? b : w) += uint16_t(1 - p.margin);
        y.set_state(y.bitboard(BLACK), y.bitboard(WHITE), y.empty_bitboard(), b, w, y.nb_plies());
        r = solver.solve(y, true, stop, nullptr, 0, nullptr, at_least);
    } else {
        const int current = p.goal == Puzzle::Collect ? sign * (taken[human] - taken[1 - human] - (p.margin - 1)) : 0;
        r = solver.solve(y0, true, stop, &current, taken.dead, &taken.keys, at_least);
    }
    ok = r.complete;
    return sign * r.value;
}
// The targets of a puzzle on a board: a red target on a square still free; once
// taken, a small badge of the taker's colour in the square's corner (the square
// holds its piece, then a hole). m: the game (who took what), nullptr in the editor.
// The walls (puzzle_walls): a target of one side has its outer ring in that side's
// colour (a wall for the other); a numbered one its number in a corner; one closed by
// the order (a wall for now) is dimmed, with a padlock of the colour of each side it
// is closed to.
const Rgba TARGET_RED = hex(0xff4d4d);
const Rgba KEY_GOLD = hex(0xffc93c);   // the key pieces (goal Keys)
// A key piece's mark: a small crown (a band and three points), of radius r around c.
void draw_key_mark(V2 c, float r, Rgba col) {
    const std::vector<V2> crown{{-1.0f, 0.55f}, {1.0f, 0.55f}, {1.0f, -0.55f}, {0.5f, -0.05f}, {0.0f, -0.75f}, {-0.5f, -0.05f}, {-1.0f, -0.55f}};
    std::vector<V2> pts;
    for (V2 v : crown) pts.push_back(c + v * r);
    draw::poly_around(c + V2{0, 0.2f * r}, pts, col);
}
// The key pieces on a board, in two layers like the targets: a gold ring on their square
// under the piece, and a crown in the square's corner over it. A key piece that can no
// longer move (its side has lost, or will: KeyState::verdict) turns red.
void draw_keys(const BoardView& board, const KeyState& k, const Yolah& pos, bool badges) {
    const float q = board.sq();
    for (int side : {BLACK, WHITE})
        for (uint64_t b = k.pieces[side]; b; b &= b - 1) {
            const int sq = __builtin_ctzll(b);
            const Box c = board.square(sq);
            const Rgba col = KeyState::any_blocked(b & -b, pos.free_squares()) ? TARGET_RED : KEY_GOLD;
            if (!badges) {
                draw::circle(c.center(), q * 0.44f, with_alpha(col, 0.2f));
                draw::ring(c.center(), q * 0.44f, q * 0.045f, col);
            } else {
                const V2 o{c.x + q * 0.18f, c.y + q * 0.17f};
                draw::circle(o, q * 0.14f, hex(0x000000, 150));
                draw_key_mark(o, q * 0.09f, col);
            }
        }
}
// Two layers: the targets still free under the pieces (a figurine standing over the
// square above covers them: BoardView::Look::under_pieces), the badges (taken) above them.
// force: also with the Points goal (the editor's "Cible" brush shows them).
void draw_targets(const BoardView& board, const Puzzle& p, const Yolah& pos, const Match* m, bool badges, bool force = false) {
    if ((p.goal == Puzzle::Points && !force) || !p.targets) return;
    const float q = board.sq();
    const TargetRules walls = puzzle_walls(p);
    const uint64_t closed[2] = {walls.walls(pos, BLACK) & ~walls.only[WHITE], walls.walls(pos, WHITE) & ~walls.only[BLACK]};   // by the order
    auto side_col = [](int side) { return side == BLACK ? hex(0x1b1f27) : hex(0xf4f6fa); };
    for (int sq = 0; sq < 64; sq++) {
        if (!(p.targets >> sq & 1)) continue;
        int owner = -1;
        if (m)
            for (size_t i = 0; i < m->history.size(); i++)
                if (m->history[i] != Move::none() && m->history[i].to_sq() == sq) owner = m->side_of(i);
        const Box c = board.square(sq);
        if ((owner >= 0) != badges) continue;
        if (owner >= 0) {
            const V2 b{c.right() - q * 0.17f, c.y + q * 0.17f};
            draw::circle(b, q * 0.14f, hex(0x000000, 140));
            draw::circle(b, q * 0.11f, owner == BLACK ? hex(0x1b1f27) : hex(0xf4f6fa));
            draw::ring(b, q * 0.11f, q * 0.03f, TARGET_RED);
        } else if (pos.free_squares() >> sq & 1) {
            const V2 o = c.center();
            const int only = p.goal != Puzzle::Points && (walls.only[BLACK] >> sq & 1) ? BLACK : p.goal != Puzzle::Points && (walls.only[WHITE] >> sq & 1) ? WHITE : -1;
            const bool shut[2] = {bool(closed[BLACK] >> sq & 1), bool(closed[WHITE] >> sq & 1)};
            const float al = shut[0] || shut[1] ? 0.45f : 1.0f;   // closed by the order: dimmed
            draw::circle(o, q * 0.36f, hex(0x000000, 70));
            if (only >= 0) {   // a side's target: its outer ring in that side's colour
                draw::circle(o, q * 0.43f, with_alpha(side_col(only), al));
                draw::ring(o, q * 0.43f, q * 0.025f, with_alpha(only == BLACK ? hex(0xf4f6fa) : hex(0x1b1f27), 0.8f * al));
            }
            draw::ring(o, q * 0.32f, q * 0.06f, with_alpha(TARGET_RED, al));
            draw::ring(o, q * 0.19f, q * 0.05f, hex(0xffffff, uint8_t(230 * al)));
            draw::circle(o, q * 0.09f, with_alpha(TARGET_RED, al));
            if (p.goal != Puzzle::Points && walls.order[sq]) {   // its number, top left
                const V2 b{c.x + q * 0.19f, c.y + q * 0.19f};
                draw::circle(b, q * 0.15f, hex(0x000000, 150));
                draw::circle(b, q * 0.13f, hex(0xffd34a));
                if (g_text) {   // two digits a little smaller, to stay in the badge
                    const float fs = walls.order[sq] >= 10 ? q * 0.16f : q * 0.2f;
                    g_text->draw(Font::Black, fs, std::to_string(walls.order[sq]), {b.x, b.y - fs * 0.6f}, hex(0x141820), Align::Center);
                }
            }
            for (int side : {BLACK, WHITE}) {   // a padlock for each side it is closed to (bottom right; White's left of Black's)
                if (!shut[side]) continue;
                const float k = 1.4f;
                const V2 l{c.right() - q * (side == BLACK ? 0.2f : 0.5f), c.bottom() - q * 0.24f};
                draw::ring({l.x, l.y - q * 0.06f * k}, q * 0.065f * k, q * 0.028f * k, side == BLACK ? hex(0x8a92a0) : hex(0xf4f6fa));   // (Black's shackle grey: seen on dark squares)
                const Box body{l.x - q * 0.1f * k, l.y - q * 0.04f * k, q * 0.2f * k, q * 0.15f * k};
                draw::round_box(body, q * 0.03f * k, side_col(side));
                draw::round_frame(body, q * 0.03f * k, std::max(1.0f, q * 0.012f * k), side == BLACK ? hex(0xf4f6fa, 200) : hex(0x1b1f27, 200));
                draw::circle({l.x, l.y + q * 0.03f * k}, q * 0.022f * k, TARGET_RED);
            }
        }
    }
}

// ─── Puzzle verification (the editor's "Vérifier") ───────────────────────────
// The exact endgame solver (player/endgame_solver.h) searches the puzzle to the
// end of the game, in a thread of its own, within a time budget. Verdicts:
// "Faisable" (proved: the player reaches the goal against any defence),
// "Impossible" (proved: the best defence stops every attempt), or "Inconnu"
// (too many free squares, or no proof within the budget). When the player
// moves first, the key moves (those that keep the goal reachable) are counted:
// a good puzzle often has a single one.
// "Win by at least N" is checked as "win" with N − 1 more points for the
// opponent: the solver then only has to tell win / draw / loss, which is far
// cheaper than computing the exact final score.
// The solver's "pass rule" is switched off: it says that a player who must
// pass has lost, which is only true when the scores come from normal play; a
// puzzle's starting bonus can let a blocked player win.
uint64_t reachable_free(const Yolah& y, int side, const TargetRules* walls = nullptr);   // (below, with the early end)

// The player's moves from `pos` (the player to move) after which the goal is
// still reached with perfect play: 1 yes, 0 no, −1 no proof (stopped). taken:
// the targets taken so far. One proof per move, independent of the others:
// spread over the cores, each thread with its own solver (and table), taking
// the next move until none is left. Points and Keys goals: one move after the other
// with a single solver on all the threads instead, `shared` when given (its table
// already holds most of the work: the verdict's, the previous defences'), else a new
// one (Points, pascal_15: the 6 key moves 0.9 s after the verdict, the whole difficulty
// line 1.6 s; Keys, with EndgameSolver::keys_last_plies: tiens_bon 48 s → 4.7 s, pascal_21
// 50 s → 19 s; the target goals keep one solver per thread: not measured).
// Used by "Vérifier" (the key moves) and by
// the puzzle's "Indice". `moves` receives the moves, in the same order.
// beat_good, beat_n (hardest_defence): the count is abandoned (*gave_up) as soon as this
// position can no longer have fewer good moves than beat_good, or as few in a smaller
// share than beat_good / beat_n (the count only grows); then `key` is incomplete.
std::vector<int> prove_moves(const Puzzle& p, const Yolah& pos, TargetsTaken taken, const std::atomic_bool* stop, Yolah::MoveList& moves,
                             int beat_good = 0, int beat_n = 0, bool* gave_up = nullptr, EndgameSolver* shared = nullptr) {
    Yolah y = pos;
    const TargetRules walls = puzzle_walls(p);
    if (walls.active()) walls.moves(y, moves);
    else y.moves(moves);
    const size_t n = moves.size();
    std::vector<int> key(n, 0);
    // beaten at `limit` good moves: as many as beat_good when the share is not smaller, one more otherwise
    const int limit = beat_good <= 0 ? 1 << 30 : size_t(beat_n) >= n ? beat_good : beat_good + 1;
    std::atomic<int> good{0};
    std::atomic<size_t> next{0};
    std::unique_ptr<EndgameSolver> own;
    if ((p.goal == Puzzle::Points || p.goal == Puzzle::Keys) && !shared) {
        own = std::make_unique<EndgameSolver>(puzzle_check_options(p));
        shared = own.get();
    }
    auto prove = [&] {
        std::unique_ptr<EndgameSolver> mine;
        if (!shared) mine = std::make_unique<EndgameSolver>(puzzle_solver_options(p, 21));
        EndgameSolver& s = shared ? *shared : *mine;
        for (size_t i; good.load(std::memory_order_relaxed) < limit && (i = next.fetch_add(1)) < n;) {
            const Move m = moves[i];
            // won or lost at once: a target (First), its last one (All), a key piece blocked or the limit (Keys)
            if (int v; ends_at_once(p, y, taken, m, v)) { key[i] = v > 0; good += key[i]; continue; }
            Yolah c = y;
            c.play(m);
            TargetsTaken t = taken;
            advance(p, t, y, m);
            bool ok = false;
            const int d = puzzle_lead(s, c, p, t, stop, ok);
            key[i] = !ok ? -1 : d > 0;
            good += key[i] > 0;
        }
    };
    const int nb_threads = shared ? 1 : std::clamp(hardware_threads() - 2, 1, int(std::max<size_t>(n, 1)));
    std::vector<std::thread> helpers;
    for (int k = 1; k < nb_threads; k++) helpers.emplace_back(prove);
    prove();
    for (auto& h : helpers) h.join();
    if (gave_up) *gave_up = good.load() >= limit;
    return key;
}

// The puzzle's "Indice": the moves that still reach the goal from the position
// the player has to play, proved in a thread (prove_moves), within a budget.
struct PuzzleHint {
    static constexpr double BUDGET = 600.0;   // seconds (long: a second click on the button stops it)
    uint64_t token = 0;                      // the position (GameState::token)
    std::atomic_bool stop{false}, done{false};
    std::vector<Move> keys;                  // written before `done`
    bool unknown = false;                    // no proof in time, or too many free squares
    bool shown = false;                      // the list has been told (notify)
    bool fallback = false;                   // the analysis engine searches too (goal in points without walls, scene_game)
    bool counted = false;                    // counted in the hints of the attempt (@@MEDALS)
    Move ai_move = Move::none();             // the engine's move (fallback), shown while no move is proved
    bool ai_shown = false;                   // it has been told (notify)
    double start = now_seconds();            // when it was asked (the button shows the time spent)
    std::thread worker, watchdog;
    std::mutex m;
    std::condition_variable cv;
    ~PuzzleHint() {
        { std::lock_guard lk(m); stop = true; }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        if (watchdog.joinable()) watchdog.join();
    }
};

struct PuzzleCheck {
    // No time limit: in the editor, how long the proof takes tells how hard the
    // puzzle is; a second click on the button ("Arrêter") stops it at any time.
    static constexpr int MAX_FREE = 44;          // more free squares: no attempt, "Inconnu"
    enum class Verdict { Running, Feasible, Impossible, Unknown };
    std::string key;                             // the puzzle as checked (puzzle_check_key)
    std::atomic_bool stop{false}, done{false};
    Verdict verdict = Verdict::Running;          // written by the thread before `done`
    std::string text;                            // the verdict, explained
    std::string details;                         // how hard it is (the most demanding line), "" if not measured
    double start = 0;                            // SDL ticks (s) at the start
    std::thread worker, watchdog;
    std::mutex m;
    std::condition_variable cv;
    // Sets stop (and done), under the lock: a waiter cannot miss the wake-up.
    void signal(bool finished) {
        {
            std::lock_guard lk(m);
            stop = true;
            if (finished) done = true;
        }
        cv.notify_all();
    }
    ~PuzzleCheck() {
        signal(false);
        if (worker.joinable()) worker.join();
        if (watchdog.joinable()) watchdog.join();
    }
};

// What the verdict depends on: the board, who moves, who plays, the goal and the bonuses.
std::string puzzle_check_key(const Puzzle& p) {
    return std::string(p.cells.begin(), p.cells.end()) + strf("|%d|%d|%d|%d|%d|%d|%llx|%llx|%llx|%llx|%d|", p.to_move, p.human, p.margin, p.bonus[BLACK], p.bonus[WHITE], p.goal, (unsigned long long)p.targets,
                                                                     (unsigned long long)p.target_only[BLACK], (unsigned long long)p.target_only[WHITE], (unsigned long long)p.key_pieces, p.turns)
           + std::string(p.target_order.begin(), p.target_order.end());
}

// The opponent's most demanding defence in `y` (opponent to move): the reply after which
// the player has the fewest moves that still reach the goal, then the smallest share of
// them. The replies that end the game, or reach the opponent's goal at once, are left
// out (the puzzle is feasible: they do not exist or do not help). Fills `out` (the
// position after the reply, its targets, the player's moves and which reach the goal)
// and returns 1; 0 when no reply is left, -1 when a proof was stopped.
struct PuzzleDefence {
    Move reply = Move::none();
    Yolah y;
    TargetsTaken taken;
    std::vector<Move> moves;
    std::vector<int> key;
};
int hardest_defence(const Puzzle& p, const Yolah& y, const TargetsTaken& taken, const std::atomic_bool* stop, PuzzleDefence& out, EndgameSolver* shared = nullptr) {
    const TargetRules walls = puzzle_walls(p);
    const TargetRules* wp = walls_or_null(walls);
    Yolah::MoveList opp;
    if (wp) walls.moves(y, opp);
    else y.moves(opp);
    int best_good = 1 << 30, best_n = 1;
    bool any = false;
    for (Move mo : opp) {
        if (int v; ends_at_once(p, y, taken, mo, v)) continue;
        Yolah c = y;
        TargetsTaken tc = taken;
        advance(p, tc, c, mo);
        c.play(mo);
        if (over_with(c, wp)) continue;
        // Beaten for sure: on a feasible line every reply leaves at least one good move, so
        // after a defence with a single one, a reply leaving no more moves is not searched.
        if (any && best_good == 1) {
            Yolah::MoveList cm;
            if (wp) walls.moves(c, cm);
            else c.moves(cm);
            if (int(cm.size()) <= best_n) continue;
        }
        Yolah::MoveList pm;
        bool beaten = false;
        const std::vector<int> pk = prove_moves(p, c, tc, stop, pm, any ? best_good : 0, best_n, &beaten, shared);
        if (std::find(pk.begin(), pk.end(), -1) != pk.end()) return -1;
        if (beaten) continue;
        const int g = int(std::count(pk.begin(), pk.end(), 1));
        if (!any || g < best_good || (g == best_good && g * best_n < best_good * int(pm.size()))) {   // fewer good moves, then a smaller share
            any = true;
            best_good = g;
            best_n = int(pm.size());
            out.reply = mo;
            out.y = c;
            out.taken = tc;
            out.moves.assign(pm.begin(), pm.end());
            out.key = pk;
        }
    }
    return any ? 1 : 0;
}

// How hard a feasible puzzle is, for its designer ("Vérifier"): the most demanding line of
// play. At each of the player's turns, the moves that still reach the goal among those
// possible (prove_moves); the player takes the first of them; the opponent then answers
// with the most demanding defence, the reply after which the player has the fewest such
// moves (then the smallest share of them). The line stops when every move of the player
// reaches the goal (the rest is free), when the goal is reached, or at the end of the
// game. A FORCED move: a turn with a single move that reaches the goal among several. `pos`, `taken`, `moves`
// and `key`: the player's first turn, already proved (after the opponent's defence when
// the opponent moves first). Told as "3 coups forcés sur 5 : 1/14 · 1/9 · 3/8 · 1/6
// · 1/4, puis tout gagne" (good moves / possible moves at each turn), with the proof's
// time. Stopped ("Arrêter"): what was measured so far, marked "au moins".
std::string puzzle_difficulty(const Puzzle& p, const Yolah& pos, TargetsTaken taken, std::vector<Move> moves, std::vector<int> key, const std::atomic_bool* stop, double proof_s, EndgameSolver* shared) {
    const TargetRules walls = puzzle_walls(p);
    const TargetRules* wp = walls_or_null(walls);
    Yolah y = pos;
    std::vector<std::pair<int, int>> line;   // at each of the player's turns: good moves, possible moves
    bool partial = false, free_after = false;
    for (int turn = 0; turn < 64; turn++) {
        int good = 0;
        Move first = Move::none();
        for (size_t i = 0; i < moves.size(); i++)
            if (key[i] > 0 && good++ == 0) first = moves[i];
        if (good == 0) break;   // (cannot happen on the line of a feasible puzzle)
        line.push_back({good, int(moves.size())});
        if (moves.size() > 1 && good == int(moves.size())) { free_after = true; break; }
        // the goal reached by this move: a target first, the last of the player's targets, a key piece blocked
        if (int v; ends_at_once(p, y, taken, first, v)) break;
        advance(p, taken, y, first);
        y.play(first);
        if (over_with(y, wp)) break;
        PuzzleDefence d;
        const int r = hardest_defence(p, y, taken, stop, d, shared);
        if (r < 0) partial = true;
        if (r <= 0) break;
        y = d.y;
        taken = d.taken;
        moves = std::move(d.moves);
        key = std::move(d.key);
    }
    int forced = 0;
    std::string seq;
    for (size_t i = 0; i < line.size(); i++) {
        forced += line[i].first == 1 && line[i].second > 1;   // (a single possible move is no choice)
        if (i < 12) seq += strf("%s%d/%d", i ? " \xC2\xB7 " : "", line[i].first, line[i].second);
        else if (i == 12) seq += " \xC2\xB7 \xE2\x80\xA6";
    }
    const int n = int(line.size()) - (free_after ? 1 : 0);   // the player's moves that count (not the free ones)
    std::string t = partial ? strf("Difficult\xC3\xA9 (mesure arr\xC3\xAAt\xC3\xA9" "e) : au moins %d coup%s forc\xC3\xA9%s : %s", forced, forced > 1 ? "s" : "", forced > 1 ? "s" : "", seq.c_str())
                            : strf("Difficult\xC3\xA9 : %d coup%s forc\xC3\xA9%s sur %d : %s", forced, forced > 1 ? "s" : "", forced > 1 ? "s" : "", std::max(n, 0), seq.c_str());
    if (free_after && !partial) t += tr(line.size() > 1 ? ", puis tout gagne" : " (tout gagne)");
    t += strf(" \xE2\x80\xA2 preuve %.1f s", proof_s);
    return t;
}

std::shared_ptr<PuzzleCheck> puzzle_check_start(const Puzzle& p, double now) {
    auto job = std::make_shared<PuzzleCheck>();
    job->key = puzzle_check_key(p);
    job->start = now;
    const Yolah pos = puzzle_position(p);
    const int free_sq = std::popcount(pos.free_squares());
    if (free_sq > PuzzleCheck::MAX_FREE) {
        job->verdict = PuzzleCheck::Verdict::Unknown;
        job->text = strf("Inconnu : %d cases libres, trop pour une preuve (au plus %d).", free_sq, PuzzleCheck::MAX_FREE);
        job->done = true;
        return job;
    }
    const int human = p.human, margin = p.margin;
    PuzzleCheck* j = job.get();   // the threads end before the job is destroyed (its destructor joins them)
    j->worker = std::thread([j, pos, human, margin, p] {
        EndgameSolver solver(puzzle_check_options(p));
        auto finish = [&](PuzzleCheck::Verdict v, std::string t) {
            j->text = std::move(t);
            j->verdict = v;
            j->signal(true);
        };
        const auto t0 = std::chrono::steady_clock::now();
        auto unknown = [&] {   // stopped by the "Arrêter" button
            finish(PuzzleCheck::Verdict::Unknown, tr("V\xC3\xA9rification arr\xC3\xAAt\xC3\xA9" "e."));
        };
        // Whether the player reaches the goal with perfect play on both sides
        // (puzzle_lead: > 0 reached). Not reached, a draw is told from a loss where the
        // text says which ("la meilleure défense obtient le nul"): a second question,
        // at least a draw (margin 0), on the same table.
        bool ok = false;
        int d = puzzle_lead(solver, pos, p, puzzle_start_state(p), &j->stop, ok);
        if (!ok) return unknown();
        if (d <= 0 && p.goal == Puzzle::Points && margin == 1) {
            Puzzle p0 = p;
            p0.margin = 0;
            d = puzzle_lead(solver, pos, p0, puzzle_start_state(p), &j->stop, ok) > 0 ? 0 : -1;
            if (!ok) return unknown();
        }
        const bool feasible = d > 0;
        std::string t;
        if (p.goal == Puzzle::First) t = feasible ? tr("le joueur atteint une cible le premier contre toute d\xC3\xA9" "fense") : tr("la meilleure d\xC3\xA9" "fense l'en emp\xC3\xAA" "che");
        else if (p.goal == Puzzle::All) t = feasible ? tr("le joueur prend toutes ses cibles le premier contre toute d\xC3\xA9" "fense") : tr("la meilleure d\xC3\xA9" "fense l'en emp\xC3\xAA" "che");
        else if (p.goal == Puzzle::Collect) t = feasible ? (margin == 0 ? std::string(tr("le joueur prend au moins autant de cibles contre toute d\xC3\xA9" "fense"))
                                                            : margin == 1 ? std::string(tr("le joueur prend plus de cibles contre toute d\xC3\xA9" "fense")) : strf("le joueur prend %d cibles de plus contre toute d\xC3\xA9" "fense", margin))
                                                         : std::string(tr("la meilleure d\xC3\xA9" "fense l'en emp\xC3\xAA" "che"));
        else if (margin == 0) t = feasible ? tr("le joueur obtient au moins l'\xC3\xA9galit\xC3\xA9 contre toute d\xC3\xA9" "fense") : tr("la meilleure d\xC3\xA9" "fense gagne");
        else if (margin == 1) t = feasible ? tr("le joueur gagne contre toute d\xC3\xA9" "fense") : (d == 0 ? tr("la meilleure d\xC3\xA9" "fense obtient le nul") : tr("la meilleure d\xC3\xA9" "fense gagne"));
        else t = feasible ? strf("le joueur gagne de %d ou plus contre toute d\xC3\xA9" "fense", margin) : strf("la meilleure d\xC3\xA9" "fense emp\xC3\xAA" "che de gagner de %d", margin);
        // The opponent blocked from the start: there is no defence, only a number of moves.
        if (p.goal == Puzzle::Points && reachable_free(pos, 1 - human) == 0) {
            const int needed = margin - (p.bonus[human] - p.bonus[1 - human]);   // (not feasible: ≥ 1)
            t = !feasible ? strf("le joueur ne peut pas jouer %d coup%s, m\xC3\xAAme au mieux", needed, needed > 1 ? "s" : "")
              : needed <= 0 ? std::string(tr("les bonus donnent d\xC3\xA9j\xC3\xA0 l'avance demand\xC3\xA9" "e"))
              : needed == 1 ? std::string(tr("le joueur peut jouer le coup demand\xC3\xA9"))
                            : strf("le joueur peut jouer les %d coups demand\xC3\xA9s", needed);
        }
        if (feasible) {
            // The key moves: those after which the goal is still reached (prove_moves;
            // Points and Keys: with the verdict's solver and table). When the opponent moves first, they are counted after its most
            // demanding defence (hardest_defence), which is named.
            EndgameSolver* shared = p.goal == Puzzle::Points || p.goal == Puzzle::Keys ? &solver : nullptr;
            Yolah start = pos;
            TargetsTaken taken = puzzle_start_state(p);
            std::vector<Move> moves;
            std::vector<int> key;
            std::string after;
            auto not_counted = [&] {   // stopped while counting, by the "Arrêter" button (as unknown())
                return std::string(tr("Faisable : ")) + t + tr(" (coups cl\xC3\xA9s non compt\xC3\xA9s : v\xC3\xA9rification arr\xC3\xAAt\xC3\xA9" "e).");
            };
            if (pos.current_player() == human) {
                Yolah::MoveList ml;
                key = prove_moves(p, pos, taken, &j->stop, ml, 0, 0, nullptr, shared);
                moves.assign(ml.begin(), ml.end());
            } else {
                PuzzleDefence d;
                const int r = hardest_defence(p, pos, taken, &j->stop, d, shared);
                if (r < 0) return finish(PuzzleCheck::Verdict::Feasible, not_counted());
                if (r > 0) {
                    start = d.y;
                    taken = d.taken;
                    moves = std::move(d.moves);
                    key = std::move(d.key);
                    after = strf(" apr\xC3\xA8s la meilleure d\xC3\xA9" "fense (%s)", move_name(d.reply).c_str());
                }
            }
            std::vector<Move> keys;
            for (size_t i = 0; i < moves.size(); i++) {
                if (key[i] < 0) return finish(PuzzleCheck::Verdict::Feasible, not_counted());
                if (key[i] > 0) keys.push_back(moves[i]);
            }
            if (!keys.empty()) {
                std::string list;
                for (size_t i = 0; i < keys.size() && i < 4; i++) list += (i ? ", " : "") + move_name(keys[i]);
                if (keys.size() > 4) list += ", \xE2\x80\xA6";
                t += keys.size() == 1 ? strf(" \xE2\x80\xA2 un seul coup cl\xC3\xA9%s : %s", after.c_str(), list.c_str())
                                      : strf(" \xE2\x80\xA2 %zu coups cl\xC3\xA9s sur %zu%s : %s", keys.size(), moves.size(), after.c_str(), list.c_str());
                const double proof_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                j->details = puzzle_difficulty(p, start, taken, moves, key, &j->stop, proof_s, shared);
            }
        }
        finish(feasible ? PuzzleCheck::Verdict::Feasible : PuzzleCheck::Verdict::Impossible,
               std::string(tr(feasible ? "Faisable : " : "Impossible : ")) + t + ".");
    });
    return job;
}

std::unique_ptr<PuzzleHint> puzzle_hint_start(const Puzzle& p, const Yolah& pos, uint64_t token, TargetsTaken taken) {
    auto job = std::make_unique<PuzzleHint>();
    job->token = token;
    PuzzleHint* j = job.get();   // the threads end before the job is destroyed (its destructor joins them)
    if (std::popcount(pos.free_squares()) > PuzzleCheck::MAX_FREE) {   // too early for an exact answer
        j->unknown = true;
        j->done = true;
        return job;
    }
    j->worker = std::thread([j, p, pos, taken] {
        Yolah::MoveList moves;
        const std::vector<int> key = prove_moves(p, pos, taken, &j->stop, moves);
        for (size_t i = 0; i < moves.size(); i++) {
            if (key[i] < 0) { j->unknown = true; continue; }   // not proved in time; the moves proved stay
            if (key[i] > 0) j->keys.push_back(moves[i]);
        }
        { std::lock_guard lk(j->m); j->done = true; }
        j->cv.notify_all();
    });
    j->watchdog = std::thread([j] {
        std::unique_lock lk(j->m);
        j->cv.wait_for(lk, std::chrono::duration<double>(PuzzleHint::BUDGET), [j] { return j->done.load() || j->stop.load(); });
        j->stop = true;
    });
    return job;
}

// ─── Early end of a puzzle (Puzzle::end_win, end_loss) ──────────────────────
// After each move of a puzzle that asks for it, a thread settles the outcome of
// the new position, within a time budget:
//   Win   the goal is CERTAIN: no moves of either side can prevent it (not
//         merely reachable with perfect play: a feasible puzzle is that from
//         its first move, and must still be played);
//   Loss  the goal is out of reach against the best defence (the exact solver,
//         as "Vérifier": the player's best play no longer reaches it);
//   Open  neither (proved); Unknown: no answer within the budget.
// The game then stops when the same outcome has lasted for the puzzle's number
// of player moves (game_logic).
struct PuzzleOutcome {
    static constexpr int MAX_FREE = 36;          // more free squares: the solver is not tried (Loss)
    static constexpr double BUDGET = 4.0;        // seconds per position
    enum Result : int { Unknown = 0, Win = 1, Loss = -1, Open = 2, Running = 3 };
    uint64_t token = 0;                          // the position (GameState::token)
    int player_moves = 0;                        // the player's moves (passes included) before it
    std::atomic_int result{Running};
    std::atomic_bool stop{false};
    bool used = false;                           // game_logic has read the result
    std::thread worker, watchdog;
    std::mutex m;
    std::condition_variable cv;
    void finish(Result r) {
        { std::lock_guard lk(m); result = r; }
        cv.notify_all();
    }
    ~PuzzleOutcome() {
        { std::lock_guard lk(m); stop = true; }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        if (watchdog.joinable()) watchdog.join();
    }
};

// The free squares a side can still ever move to: the free regions (king
// steps through free squares) next to its pieces. A move lands on a free square
// of such a region, and squares never become free again, so the side's moves to
// come are at most this many (and its targets to take, at most those in it).
// walls: a target puzzle's; the opponent's targets are walls for good (the others may open).
uint64_t reachable_free(const Yolah& y, int side, const TargetRules* walls) {
    const uint64_t free = y.free_squares() & ~(walls ? walls->only[1 - side] : 0);
    uint64_t r = shift_all_directions(y.bitboard(side)) & free, prev = 0;
    while (r != prev) { prev = r; r |= shift_all_directions(r) & free; }
    return r;
}

// Whether some game from y (any moves of both sides) ends with the player's
// lead below the puzzle's margin. me: the player's lead now, in the goal's unit
// (Points: points, Collect: targets). No: the goal is certain. Bounds first: the
// opponent gains at most what its reachable free squares hold (squares, or
// targets), the player at most what his hold. `certain` remembers the positions
// (with their lead) already proved certain. Sets `aborted` when the stop flag
// ends the search (the answer is then meaningless).
bool can_fail(const Yolah& y, int me, const Puzzle& p, const TargetRules* walls, std::unordered_set<uint64_t>& certain, const std::atomic_bool& stop, bool& aborted, uint64_t& nodes) {
    if (aborted || ((++nodes & 1023) == 0 && stop.load(std::memory_order_relaxed))) { aborted = true; return false; }
    const int human = p.human, margin = p.margin;
    if (over_with(y, walls)) return me < margin;
    // what each side can still gain: squares (Points), or the targets it may take (Collect)
    auto mask = [&](int side) { return p.goal != Puzzle::Collect ? ~uint64_t(0) : walls ? walls->eligible(side) : p.targets; };
    if (me - std::popcount(reachable_free(y, 1 - human, walls) & mask(1 - human)) >= margin) return false;
    if (me + std::popcount(reachable_free(y, human, walls) & mask(human)) < margin) return true;
    const uint64_t key = zobrist::hash(y) ^ (uint64_t(uint32_t(me + 1000)) * 0x9E3779B97F4A7C15ull);
    if (certain.count(key)) return false;
    Yolah::MoveList moves;
    if (walls) walls->moves(y, moves);
    else y.moves(moves);
    const int sign = y.current_player() == human ? 1 : -1;
    for (Move mv : moves) {
        const bool gain = mv != Move::none() && (p.goal == Puzzle::Points || (p.targets >> mv.to_sq() & 1));
        Yolah c = y;
        c.play(mv);
        if (can_fail(c, me + (gain ? sign : 0), p, walls, certain, stop, aborted, nodes)) return true;
        if (aborted) return false;
    }
    certain.insert(key);
    return false;
}

std::unique_ptr<PuzzleOutcome> puzzle_outcome_start(const Puzzle& p, const Yolah& pos, uint64_t token, int player_moves, TargetsTaken taken) {
    auto job = std::make_unique<PuzzleOutcome>();
    job->token = token;
    job->player_moves = player_moves;
    PuzzleOutcome* j = job.get();   // the threads end before the job is destroyed (its destructor joins them)
    // "Won in advance" has no meaning for First: the game ends on the target.
    const bool want_win = p.end_win >= 0 && p.goal != Puzzle::First && p.goal != Puzzle::All && p.goal != Puzzle::Keys, want_loss = p.end_loss >= 0;
    j->worker = std::thread([j, pos, p, want_win, want_loss, taken] {
        // The player blocked for good: settled without a search, at any size. Its
        // lead can only shrink (lost if already below the goal; First: no target can
        // be reached any more); won if even the opponent filling every free square
        // (or taking every target) of its regions cannot bring it below the goal.
        const TargetRules walls_ = puzzle_walls(p);
        const TargetRules* walls = walls_or_null(walls_);
        if (reachable_free(pos, p.human, walls) == 0) {
            const int me = p.goal == Puzzle::Collect ? taken[p.human] - taken[1 - p.human] : pos.score(uint8_t(p.human));
            const uint64_t mask = p.goal == Puzzle::Collect ? walls_.eligible(1 - p.human) : ~uint64_t(0);
            if (want_loss && (p.goal == Puzzle::First || p.goal == Puzzle::All || p.goal == Puzzle::Keys || me < p.margin)) return j->finish(PuzzleOutcome::Loss);
            if (want_win && me - std::popcount(reachable_free(pos, 1 - p.human, walls) & mask) >= p.margin) return j->finish(PuzzleOutcome::Win);
        }
        if (want_loss && std::popcount(pos.free_squares()) <= PuzzleOutcome::MAX_FREE) {
            // As "Vérifier": the goal with perfect play (≤ 0: out of reach).
            EndgameSolver solver(puzzle_solver_options(p, 21));
            bool ok = false;
            const int d = puzzle_lead(solver, pos, p, taken, &j->stop, ok);
            if (!ok) return j->finish(PuzzleOutcome::Unknown);
            if (d <= 0) return j->finish(PuzzleOutcome::Loss);
            if (!want_win) return j->finish(PuzzleOutcome::Open);
        }
        if (want_win) {
            std::unordered_set<uint64_t> certain;
            bool aborted = false;
            uint64_t nodes = 0;
            const int lead = p.goal == Puzzle::Collect ? taken[p.human] - taken[1 - p.human] : pos.score(uint8_t(p.human));
            const bool fail = can_fail(pos, lead, p, walls, certain, j->stop, aborted, nodes);
            if (aborted) return j->finish(PuzzleOutcome::Unknown);
            return j->finish(fail ? PuzzleOutcome::Open : PuzzleOutcome::Win);
        }
        j->finish(PuzzleOutcome::Unknown);   // too many free squares for the solver
    });
    j->watchdog = std::thread([j] {
        std::unique_lock lk(j->m);
        j->cv.wait_for(lk, std::chrono::duration<double>(PuzzleOutcome::BUDGET), [j] { return j->result.load() != PuzzleOutcome::Running || j->stop.load(); });
        j->stop = true;
    });
    return job;
}

std::vector<std::string> json_files(const fs::path& dir) {   // file names without ".json"
    std::vector<std::string> ids;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(dir, ec))
        if (e.path().extension() == ".json") ids.push_back(e.path().stem().string());
    std::sort(ids.begin(), ids.end());
    return ids;
}
std::vector<Puzzle> load_puzzles() {
    std::vector<Puzzle> list;
    fs::path dir = g_paths.assets / "puzzles";
    for (auto& id : json_files(dir)) {
        json j = load_json(dir / (id + ".json"));
        if (j.is_object()) list.push_back(puzzle_from_json(j, id));
    }
    return list;
}
// Saves the puzzle; a new one gets an id: base_1, base_2, … (the first free one) when a
// base is given (the editor: the level's name), else from its name.
bool save_puzzle(Puzzle& p, const std::string& base = "") {
    fs::path dir = g_paths.assets / "puzzles";
    if (p.id.empty() && !base.empty()) {
        int k = 1;
        while (fs::exists(dir / (base + "_" + std::to_string(k) + ".json"))) k++;
        p.id = base + "_" + std::to_string(k);
    } else if (p.id.empty()) {
        std::string b = slug(p.name), id = b;
        for (int k = 2; fs::exists(dir / (id + ".json")); k++) id = b + "_" + std::to_string(k);
        p.id = id;
    }
    return write_file(dir / (p.id + ".json"), puzzle_to_json(p).dump(2));
}

// ── Exporting and importing a puzzle (one file to send) ──
// A player of the app invents a puzzle and sends it as ONE file:
//   {"format": "yolah-puzzle", "version": 1, "puzzle": {...the puzzle's JSON...},
//    "files": {"art/<id>.json": {...}, "art/<id>.png": "<base64>",
//              "themes/<id>.json": {...}, "backgrounds/<name>": "<base64>"}}
// "files" holds what the puzzle uses besides the app's own content: the
// workshop's drawings (tiles, decorations, hole style, pieces "art:<id>", and
// the drawings THEY name: the white side, the variant), the board theme and its
// drawings, the background image. Found by walking the strings of the JSONs:
// a string that names a drawing (with or without "art:"), a theme (key
// "theme") or a background (key "background") is embedded, then its own JSON
// walked in turn. The rendered figurines (drawings with "smooth": true, the
// sheets of assets/art/fig_*) are never embedded: every app has them, and
// they weigh megabytes. The import writes each file unless an identical one
// is there; a different file with the same name is imported under a new name
// (and the puzzle's references follow). A bare puzzle JSON (assets/puzzles/
// <id>.json) is accepted too.
namespace base64 {
    const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string encode(const std::string& in) {
        std::string out;
        out.reserve((in.size() + 2) / 3 * 4);
        for (size_t i = 0; i < in.size(); i += 3) {
            uint32_t v = uint32_t(uint8_t(in[i])) << 16;
            if (i + 1 < in.size()) v |= uint32_t(uint8_t(in[i + 1])) << 8;
            if (i + 2 < in.size()) v |= uint32_t(uint8_t(in[i + 2]));
            out += A[v >> 18 & 63];
            out += A[v >> 12 & 63];
            out += i + 1 < in.size() ? A[v >> 6 & 63] : '=';
            out += i + 2 < in.size() ? A[v & 63] : '=';
        }
        return out;
    }
    std::optional<std::string> decode(const std::string& in) {
        int rev[256];
        std::fill(rev, rev + 256, -1);
        for (int k = 0; k < 64; k++) rev[uint8_t(A[k])] = k;
        std::string out;
        uint32_t v = 0;
        int bits = 0;
        for (char c : in) {
            if (c == '=' || c == '\n' || c == '\r') continue;
            int d = rev[uint8_t(c)];
            if (d < 0) return std::nullopt;
            v = v << 6 | uint32_t(d);
            bits += 6;
            if (bits >= 8) { bits -= 8; out += char(v >> bits & 0xff); }
        }
        return out;
    }
}

// ── A .zip in memory (a level is sent as one: level_export) ──
// Written with the compression of stb_image_write, read with that of stb_image: plain zip
// files (no encryption, no zip64), which every system opens and makes.
namespace zip {
    struct Entry { std::string name, data; };
    constexpr size_t MAX_ENTRIES = 2000, MAX_BYTES = size_t(512) << 20;   // what a received file may hold, unpacked
    uint32_t crc(const std::string& s) { return stbiw__crc32(reinterpret_cast<unsigned char*>(const_cast<char*>(s.data())), int(s.size())); }
    std::string write(const std::vector<Entry>& entries) {
        std::string out, dir;
        auto put = [](std::string& o, uint32_t v, int bytes) { for (int i = 0; i < bytes; i++) o += char(v >> 8 * i & 0xff); };
        for (const Entry& e : entries) {
            int n = 0;
            unsigned char* z = stbi_zlib_compress(reinterpret_cast<unsigned char*>(const_cast<char*>(e.data.data())), int(e.data.size()), &n, 8);
            // a zip holds the bare compressed data: without zlib's header (2 bytes) and checksum (4)
            const bool packed = z && n > 6 && size_t(n - 6) < e.data.size();
            const std::string body = packed ? std::string(reinterpret_cast<char*>(z) + 2, size_t(n - 6)) : e.data;
            STBIW_FREE(z);
            // What the file's own header and the directory at the end both say of it.
            std::string h;
            put(h, 20, 2);                 // zip version needed
            put(h, 0x800, 2);              // the name is in UTF-8
            put(h, packed ? 8 : 0, 2);     // 8: compressed, 0: stored
            put(h, 0, 2);                  // time: none
            put(h, 0x21, 2);               // date: 1 January 1980, the first one (the same level gives the same file)
            put(h, crc(e.data), 4);
            put(h, uint32_t(body.size()), 4);
            put(h, uint32_t(e.data.size()), 4);
            put(h, uint32_t(e.name.size()), 2);
            put(h, 0, 2);                  // no extra field
            const uint32_t at = uint32_t(out.size());
            put(out, 0x04034b50, 4);
            out += h + e.name + body;
            put(dir, 0x02014b50, 4);
            put(dir, 20, 2);               // zip version of the writer
            dir += h;
            for (int bytes : {2, 2, 2, 4}) put(dir, 0, bytes);   // comment, disk, attributes
            put(dir, at, 4);
            dir += e.name;
        }
        const uint32_t start = uint32_t(out.size());
        out += dir;
        put(out, 0x06054b50, 4);
        put(out, 0, 4);
        put(out, uint32_t(entries.size()), 2);
        put(out, uint32_t(entries.size()), 2);
        put(out, uint32_t(dir.size()), 4);
        put(out, start, 4);
        put(out, 0, 2);
        return out;
    }
    // The files of a zip (folders left out); nullopt if it is damaged, encrypted or too large.
    // Every offset and size read is checked: the file may come from anyone.
    std::optional<std::vector<Entry>> read(const std::string& in) {
        auto get = [&](size_t at, int bytes) {
            uint32_t v = 0;
            for (int i = 0; i < bytes; i++) v |= uint32_t(uint8_t(in[at + size_t(i)])) << 8 * i;
            return v;
        };
        if (in.size() < 22 || in.size() > MAX_BYTES) return std::nullopt;
        // The end record, after which only a comment of 65535 bytes at most may come.
        size_t end = in.size() - 22;
        const size_t lowest = end > 65535 ? end - 65535 : 0;
        while (get(end, 4) != 0x06054b50) if (end-- == lowest) return std::nullopt;
        const size_t count = get(end + 10, 2);
        size_t at = get(end + 16, 4), total = 0;
        if (count > MAX_ENTRIES) return std::nullopt;
        std::vector<Entry> entries;
        for (size_t k = 0; k < count; k++) {
            if (at + 46 > in.size() || get(at, 4) != 0x02014b50) return std::nullopt;
            const uint32_t flags = get(at + 8, 2), method = get(at + 10, 2), sum = get(at + 16, 4);
            const size_t packed = get(at + 20, 4), size = get(at + 24, 4), name_len = get(at + 28, 2), local = get(at + 42, 4);
            if (at + 46 + name_len > in.size()) return std::nullopt;
            Entry e;
            e.name = in.substr(at + 46, name_len);
            at += 46 + name_len + get(at + 30, 2) + get(at + 32, 2);
            if (e.name.empty() || e.name.back() == '/') continue;   // a folder
            total += size;
            if ((flags & 1) || (method != 0 && method != 8) || total > MAX_BYTES) return std::nullopt;
            if (local + 30 > in.size() || get(local, 4) != 0x04034b50) return std::nullopt;
            const size_t data = local + 30 + get(local + 26, 2) + get(local + 28, 2);
            if (data + packed > in.size()) return std::nullopt;
            if (method == 0) {
                if (packed != size) return std::nullopt;
                e.data = in.substr(data, size);
            } else if (size > 0) {
                e.data.resize(size);
                if (stbi_zlib_decode_noheader_buffer(e.data.data(), int(size), in.data() + data, int(packed)) != int(size)) return std::nullopt;
            }
            if (crc(e.data) != sum) return std::nullopt;
            entries.push_back(std::move(e));
        }
        return entries;
    }
}

// The files a puzzle uses (see above), keyed "folder/name".
json puzzle_files(const Puzzle& p) {
    json files = json::object();
    std::function<void(const json&, const std::string&)> walk = [&](const json& j, const std::string& key) {
        if (j.is_object()) { for (auto& [k, v] : j.items()) walk(v, k); return; }
        if (j.is_array()) { for (auto& v : j) walk(v, key); return; }
        if (!j.is_string()) return;
        const std::string s = j.get<std::string>();
        if (s.empty() || s.find('/') != std::string::npos || s.find("..") != std::string::npos) return;
        if (key == "background") {
            const std::string k = "backgrounds/" + s;
            if (files.contains(k)) return;
            if (auto data = read_file(g_paths.assets / "backgrounds" / s)) files[k] = base64::encode(*data);
            return;
        }
        if (key == "theme") {
            // A theme's file is named "<n>_<name>.json"; its id is inside ("id").
            std::error_code ec;
            for (auto& e : fs::directory_iterator(g_paths.assets / "themes", ec)) {
                if (e.path().extension() != ".json") continue;
                const std::string k = "themes/" + e.path().filename().string();
                if (files.contains(k)) continue;
                json t = load_json(e.path());
                if (!t.is_object() || jstr(t, "id") != s) continue;
                files[k] = t;
                walk(t, "");
                break;
            }
            return;
        }
        const std::string id = s.rfind("art:", 0) == 0 ? s.substr(4) : s;
        const Art* art = find_art(id);
        if (!art || art->smooth || files.contains("art/" + id + ".json")) return;
        json aj = load_json(art_dir() / (id + ".json"));
        if (!aj.is_object()) return;
        files["art/" + id + ".json"] = aj;
        if (auto png = read_file(art_dir() / (id + ".png"))) files["art/" + id + ".png"] = base64::encode(*png);
        walk(aj, "");
    };
    walk(puzzle_to_json(p), "");
    return files;
}

json puzzle_export(const Puzzle& p) {
    return {{"format", "yolah-puzzle"}, {"version", 1}, {"puzzle", puzzle_to_json(p)}, {"files", puzzle_files(p)}};
}

// Imports an exported puzzle (or a bare puzzle JSON): writes its files, then
// the puzzle under a new id. Returns the puzzle (its id set) or an error message.
std::variant<Puzzle, std::string> puzzle_import(const json& j) {
    if (!j.is_object()) return std::string("Ce fichier n'est pas un puzzle Yolah (JSON illisible).");
    json pj = j.contains("puzzle") ? j["puzzle"] : j;
    if (!pj.is_object() || !pj.contains("board")) return std::string("Ce fichier n'est pas un puzzle Yolah (pas de plateau).");
    json files = j.contains("files") && j["files"].is_object() ? j["files"] : json::object();
    // 1. Where each file goes: its own name, or a new one if a different
    //    file already has it. Renamed: name → new name, per kind.
    std::map<std::string, std::string> art_ren, theme_ren, bg_ren;
    auto content_of = [](const json& v) -> std::optional<std::string> {
        if (v.is_string()) return base64::decode(v.get<std::string>());
        return v.dump(2);
    };
    auto same = [](const fs::path& f, const std::string& data, bool is_json) {
        if (is_json) { json a = load_json(f); return a.is_object() && a == json::parse(data, nullptr, false); }
        auto cur = read_file(f);
        return cur && *cur == data;
    };
    // A picture that the application can read (whatever the name says).
    auto is_image = [](const std::string& data) {
        int w, h, n;
        return data.size() < (size_t(1) << 30)
            && stbi_info_from_memory(reinterpret_cast<const unsigned char*>(data.data()), int(data.size()), &w, &h, &n) && image_size_ok(w, h);
    };
    std::vector<std::tuple<fs::path, std::string, bool>> writes;   // file, content, is JSON (references to rewrite)
    for (auto& [k, v] : files.items()) {
        const auto slash = k.find('/');
        if (slash == std::string::npos) continue;
        const std::string folder = k.substr(0, slash), name = k.substr(slash + 1);
        if (!plain_file_name(name)) continue;
        if (folder != "art" && folder != "themes" && folder != "backgrounds") continue;
        auto data = content_of(v);
        if (!data) continue;
        fs::path dir = g_paths.assets / folder;
        if (folder == "art") {
            // A drawing is two files (.json, .png) under one id: decided once, from its .json.
            if (fs::path(name).extension() != ".json" || !json::parse(*data, nullptr, false).is_object()) continue;
            const std::string id = fs::path(name).stem().string();
            std::string png;
            const std::string pk = "art/" + id + ".png";
            if (files.contains(pk)) if (auto d = content_of(files[pk]); d && is_image(*d)) png = *d;
            std::string nid = id;
            for (int n = 2; fs::exists(dir / (nid + ".json")) &&
                            !(same(dir / (nid + ".json"), *data, true) && (png.empty() || same(dir / (nid + ".png"), png, false))); n++)
                nid = id + "_" + std::to_string(n);
            if (nid != id) art_ren[id] = nid;
            if (!png.empty()) writes.push_back({dir / (nid + ".png"), png, false});   // the image first: loading the .json reads it
            writes.push_back({dir / (nid + ".json"), *data, true});
        } else if (folder == "themes") {
            if (fs::path(name).extension() != ".json") continue;
            // Matched by its id (inside the file), not by its file name.
            json t = json::parse(*data, nullptr, false);
            if (!t.is_object()) continue;   // not a theme
            const std::string id = jstr(t, "id");
            if (id.empty()) continue;
            std::map<std::string, fs::path> by_id;   // the themes there, by id
            std::error_code ec;
            for (auto& e : fs::directory_iterator(dir, ec))
                if (e.path().extension() == ".json") { json x = load_json(e.path()); if (x.is_object()) by_id[jstr(x, "id")] = e.path(); }
            if (by_id.count(id) && same(by_id[id], *data, true)) continue;   // already there, identical
            std::string nid = id;
            bool there = false;   // already imported under that other name (by another puzzle of the same level)
            for (int n = 2; by_id.count(nid) && !there; n++) {
                nid = id + "_" + std::to_string(n);
                t["id"] = nid;
                there = by_id.count(nid) && load_json(by_id[nid]) == t;
            }
            if (nid != id) theme_ren[id] = nid;
            if (there) continue;
            std::string file = name;
            for (int n = 2; fs::exists(dir / file); n++) file = fs::path(name).stem().string() + "_" + std::to_string(n) + ".json";
            writes.push_back({dir / file, t.dump(2), true});
        } else {
            const fs::path f(name);
            std::string ext = f.extension().string();
            for (auto& c : ext) c = char(std::tolower(uint8_t(c)));
            if ((ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".bmp" && ext != ".tga") || !is_image(*data)) continue;
            std::string nn = name;
            for (int n = 2; fs::exists(dir / nn) && !same(dir / nn, *data, false); n++)
                nn = f.stem().string() + "_" + std::to_string(n) + f.extension().string();
            if (nn != name) bg_ren[name] = nn;
            writes.push_back({dir / nn, *data, false});
        }
    }
    // 2. The references follow the renamed files (in the puzzle and in the embedded JSONs).
    std::function<void(json&, const std::string&)> fix = [&](json& x, const std::string& key) {
        if (x.is_object()) { for (auto& [k, v] : x.items()) fix(v, k); return; }
        if (x.is_array()) { for (auto& v : x) fix(v, key); return; }
        if (!x.is_string()) return;
        std::string s = x.get<std::string>();
        if (key == "background") { if (bg_ren.count(s)) x = bg_ren[s]; return; }
        if (key == "theme") { if (theme_ren.count(s)) x = theme_ren[s]; return; }
        for (const char* k : {"name", "text", "goal", "goal text", "opponent", "player", "to move", "id", "kind"})
            if (key == k) return;   // words, not drawings (an opponent and a drawing may both be "dev")
        const bool prefixed = s.rfind("art:", 0) == 0;
        const std::string id = prefixed ? s.substr(4) : s;
        if (art_ren.count(id)) x = (prefixed ? "art:" : "") + art_ren[id];
    };
    for (auto& [f, data, is_json] : writes) {
        if (is_json && !(art_ren.empty() && theme_ren.empty() && bg_ren.empty())) {
            json d = json::parse(data, nullptr, false);
            if (!d.is_discarded()) { fix(d, ""); data = d.dump(2); }
        }
        if (fs::exists(f) && same(f, data, is_json)) continue;
        if (!write_file(f, data)) return tr("Impossible d'\xC3\xA9" "crire ") + f.string();
        // A drawing written: known to the app at once.
        if (f.parent_path() == art_dir() && f.extension() == ".json") {
            auto art = std::make_unique<Art>();
            if (load_art(f.stem().string(), *art, true)) g_arts[f.stem().string()] = std::move(art);
        }
    }
    fix(pj, "");
    // 3. The puzzle itself, under a new id (never over an existing puzzle).
    Puzzle p = puzzle_from_json(pj, "");
    if (!save_puzzle(p)) return std::string("Impossible d'enregistrer le puzzle.");
    return p;
}

struct Level {
    std::string id, name = "Nouveau niveau", text;
    std::vector<std::string> puzzles;   // ids, in order
};
std::vector<Level> load_levels() {
    std::vector<Level> list;
    fs::path dir = g_paths.assets / "levels";
    for (auto& id : json_files(dir)) {
        if (id == "order") continue;
        json j = load_json(dir / (id + ".json"));
        if (!j.is_object()) continue;
        Level l;
        l.id = id;
        l.name = jstr(j, "name", l.name);
        l.text = jstr(j, "text");
        if (j.contains("puzzles") && j["puzzles"].is_array())
            for (auto& x : j["puzzles"])
                if (x.is_string()) l.puzzles.push_back(x.get<std::string>());
        list.push_back(l);
    }
    // Their order (assets/levels/order.json, written by the editor); levels
    // not listed there come after, by file name.
    json o = load_json(dir / "order.json");
    std::vector<std::string> order;
    if (o.is_object() && o.contains("levels") && o["levels"].is_array())
        for (auto& x : o["levels"]) if (x.is_string()) order.push_back(x.get<std::string>());
    auto rank = [&](const Level& l) {
        auto it = std::find(order.begin(), order.end(), l.id);
        return it == order.end() ? int(order.size()) : int(it - order.begin());
    };
    std::stable_sort(list.begin(), list.end(), [&](const Level& a, const Level& b) { return rank(a) < rank(b); });
    return list;
}
bool save_level_order(const std::vector<Level>& levels) {
    json ids = json::array();
    for (auto& l : levels) ids.push_back(l.id);
    return write_file(g_paths.assets / "levels" / "order.json", json{{"levels", ids}}.dump(2));
}
bool save_level(Level& l) {
    fs::path dir = g_paths.assets / "levels";
    if (l.id.empty()) {
        std::string base = slug(l.name), id = base;
        for (int k = 2; fs::exists(dir / (id + ".json")); k++) id = base + "_" + std::to_string(k);
        l.id = id;
    }
    return write_file(dir / (l.id + ".json"), json{{"name", l.name}, {"text", l.text}, {"puzzles", l.puzzles}}.dump(2));
}
// ── Exporting and importing a level (a .zip with the level's name) ──
//   <name>/level.json       {"format": "yolah-level", "version": 1, "name": …, "text": …,
//                            "puzzles": ["01_<title>.json", …]}: their order
//   <name>/01_<title>.json  each puzzle, as "Exporter" writes it (puzzle_export)
std::string level_export(const Level& l, const std::vector<Puzzle>& puzzles) {
    const std::string folder = slug(l.name) + "/";
    std::vector<zip::Entry> files;
    json names = json::array();
    for (const Puzzle& p : puzzles) {
        const std::string name = strf("%02zu_", names.size() + 1) + slug(p.name) + ".json";
        names.push_back(name);
        files.push_back({folder + name, puzzle_export(p).dump(1)});
    }
    const json about = {{"format", "yolah-level"}, {"version", 1}, {"name", l.name}, {"text", l.text}, {"puzzles", names}};
    files.insert(files.begin(), {folder + "level.json", about.dump(2)});
    return zip::write(files);
}
// Imports a level: its puzzles (puzzle_import), then the level that holds them, after the
// others. A zip made by hand, of exported puzzles without a level.json, is accepted: the
// level takes the zip's name, the puzzles come by file name. A file that is not a puzzle is
// left out (`skipped`). Returns the level or an error message.
std::variant<Level, std::string> level_import(const fs::path& path, int& skipped) {
    skipped = 0;
    std::error_code ec;
    if (fs::file_size(path, ec) > zip::MAX_BYTES || ec) return std::string("Ce fichier zip est illisible.");
    const auto data = read_file(path);
    const auto files = data ? zip::read(*data) : std::nullopt;
    if (!files) return std::string("Ce fichier zip est illisible.");
    std::map<std::string, json> found;   // by file name, without the folders
    json about;
    for (const zip::Entry& e : *files) {
        const std::string name = e.name.substr(e.name.find_last_of('/') + 1);
        if (!name.ends_with(".json") || name[0] == '.') continue;   // ("._x.json": what macOS adds to its zips)
        json j = json::parse(e.data, nullptr, false);
        if (name == "level.json") about = std::move(j);
        else found[name] = std::move(j);
    }
    std::vector<std::string> order;
    if (about.is_object() && about.contains("puzzles") && about["puzzles"].is_array())
        for (const auto& x : about["puzzles"])
            if (x.is_string() && found.count(x.get<std::string>())) order.push_back(x.get<std::string>());
    if (order.empty()) for (const auto& [name, j] : found) order.push_back(name);
    Level l;
    l.name = jstr(about, "name");
    if (l.name.empty()) l.name = path.stem().string();
    l.text = jstr(about, "text");
    for (const std::string& name : order) {
        const auto r = puzzle_import(found[name]);
        if (const Puzzle* p = std::get_if<Puzzle>(&r)) l.puzzles.push_back(p->id);
        else skipped++;
    }
    if (l.puzzles.empty()) return std::string("Ce fichier zip ne contient aucun puzzle Yolah.");
    std::vector<Level> levels = load_levels();
    if (!save_level(l)) return std::string("Impossible d'enregistrer le niveau.");
    levels.push_back(l);
    save_level_order(levels);
    return l;
}
std::vector<std::string> list_backgrounds() {
    std::vector<std::string> files;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(g_paths.assets / "backgrounds", ec)) {
        auto ext = e.path().extension().string();
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") files.push_back(e.path().filename().string());
    }
    std::sort(files.begin(), files.end());
    return files;
}

// ─── @@COURSE ───────────────────────────────────────────────────────────────
// "Comprendre cette IA": a course on each AI, for students. The window shows
// the AI's summary first (name, family, strength, description), then the
// chapters of its course: text, pseudo-code, notes and animations, in one
// column that scrolls (wheel, scroll bar, keys, the table of contents).
//
// The texts are data: assets/courses/ai_courses.json, a list of chapters
// (blocks "h" heading, "p" paragraph, "list" bullets, "tip" note, "code"
// pseudo-code lines, "anim" an animation of this section with its height and
// caption) and, for each AI id, the chapters of its course in order. The
// animations are code (course::anims below): each one draws itself in a box
// from its own clock, which runs while it is on screen and not paused (a
// click on it pauses it; the round arrow starts it again). Several use real
// positions and the real rules (legal moves, random playouts) of the engine.

struct CourseBlock {
    std::string kind, text, anim;       // kind: h, p, list, tip, code, anim
    std::vector<std::string> lines;     // list items, code lines
    float height = 260;                 // anim: its height (design pixels)
};
struct CourseChapter {
    std::string id, title;
    std::vector<CourseBlock> blocks;
};
struct CourseLibrary {
    std::map<std::string, CourseChapter> chapters;
    std::map<std::string, std::vector<std::string>> plans;   // AI id → chapter ids
    void load(const fs::path& file) {
        json j = load_json(file);
        chapters.clear();
        plans.clear();
        if (!j.is_object()) return;
        if (j.contains("chapters") && j["chapters"].is_array())
            for (auto& c : j["chapters"]) {
                CourseChapter ch;
                ch.id = jstr(c, "id");
                ch.title = jstr(c, "title");
                if (c.contains("blocks") && c["blocks"].is_array())
                    for (auto& b : c["blocks"]) {
                        CourseBlock k;
                        for (const char* kind : {"h", "p", "tip", "list", "code", "anim"})
                            if (b.contains(kind)) k.kind = kind;
                        if (k.kind.empty()) continue;
                        const json& v = b[k.kind];
                        if (v.is_string()) (k.kind == "anim" ? k.anim : k.text) = v.get<std::string>();
                        else if (v.is_array())
                            for (auto& l : v) k.lines.push_back(l.is_string() ? l.get<std::string>() : l.dump());
                        if (k.kind == "anim") {
                            k.height = jnum(b, "height", 260.0f);
                            k.text = jstr(b, "caption");
                        }
                        ch.blocks.push_back(std::move(k));
                    }
                chapters[ch.id] = std::move(ch);
            }
        if (j.contains("ais") && j["ais"].is_object())
            for (auto& [id, list] : j["ais"].items())
                if (list.is_array())
                    for (auto& c : list)
                        if (c.is_string()) plans[id].push_back(c.get<std::string>());
    }
};

// ─── @@APP ──────────────────────────────────────────────────────────────────
enum class Scene { Menu, Setup, Game, Themes, Tutorial, Puzzles, Editor, Studio, Campaign };

// Saved in the preferences folder (settings.json).
struct Settings {
    std::string theme = "espace";
    // (No "show pv": the variation on the board is not a setting, only a display of the
    // Analyse tab for the current game; a "show pv" left in an old settings.json is ignored
    // — it kept switching the variation on at every new game.)
    bool show_eval = false, show_hint = false, show_coords = true;
    int time_index = 1;                       // index in TIMES; TIMES.size(): "Autre", custom_time
    double custom_time = 3.0;                 // seconds per move of the AIs when time_index == TIMES.size()
    int handicap[2] = {0, 0};                 // pieces of each side shut in its corner at the start (0..3, handicap_position)
    int bonus[2] = {0, 0};                    // points each side starts with (0..5)
    bool baby = false;                        // the Baby Yolah board (@@BABY) for a new game; not saved: every launch starts on 8 × 8
    std::string black = "human", white = "dev";
    // The campaign (@@SCENE_CAMPAIGN): the level (0..5, App::CAMP_LEVELS; 6: finished),
    // the AIs beaten in the level being played, the stars (AIs beaten in the last level,
    // without handicap). The level is also the armour's.
    int camp_level = 0;
    std::vector<std::string> camp_beaten;
    int camp_stars = 0;
    // The best "Exploit" (exploit_score), and the best pure one (no help, no power, no
    // advantage): their values and what they were (the AI, the time).
    int best_exploit = 0, best_pure = 0;
    std::string best_exploit_info, best_pure_info;
    // The thunder trial's results obtained (@@THUNDER): "<AI id>:black" (won), "<AI id>:white"
    // (won or drawn). Kept when the campaign starts over: it is not the campaign's.
    std::vector<std::string> thunder;
    bool thunder_won() const {
        for (const char* id : THUNDER_AIS)
            for (const char* c : {":black", ":white"})
                if (std::find(thunder.begin(), thunder.end(), std::string(id) + c) == thunder.end()) return false;
        return true;
    }
    double ai_seconds() const { return time_index >= 0 && time_index < int(TIMES.size()) ? TIMES[time_index] : custom_time; }
    std::vector<int> tutorial_done;           // lessons completed in this session (not saved: the tutorial starts over at each launch)
    std::vector<std::string> puzzles_done;    // puzzles solved
    // @@MEDALS: the hints ("Indice") asked for each puzzle until it was first solved (a puzzle
    // solved before they were counted: none): playing it again changes nothing, or a hint
    // would cost nothing. And the best medal of each level (1 bronze, 2 silver, 3 gold), to
    // celebrate a level finished (or a better medal, once its list of puzzles has changed).
    std::map<std::string, int> puzzle_hints;
    std::map<std::string, int> level_medals;
    std::map<std::string, int> hints_pending; // the hints asked for a puzzle not solved yet (a retry does not wipe them)
    json ai_options = json::object();         // AI id → {setting: value} (AiParam), games only
    std::string piece_set = "auto";           // "auto": the board's set (Theme::piece_set), else a set's id
    std::string lang = "fr";                  // language of the interface (@@I18N): "fr", "en"
    bool sound = true;                        // the sounds (@@AUDIO), the speaker button next to the language
    json to_json() const {
        return {{"theme", theme}, {"show eval", show_eval}, {"show hint", show_hint}, {"show coordinates", show_coords},
                {"time index", time_index}, {"custom time", custom_time}, {"black", black}, {"white", white},
                {"handicap black", handicap[0]}, {"handicap white", handicap[1]},
                {"bonus black", bonus[0]}, {"bonus white", bonus[1]},
                {"campaign", {{"level", camp_level}, {"beaten", camp_beaten}, {"stars", camp_stars}}},
                {"best exploit", best_exploit}, {"best exploit info", best_exploit_info},
                {"best pure exploit", best_pure}, {"best pure exploit info", best_pure_info}, {"thunder", thunder},
                {"puzzles done", puzzles_done}, {"puzzle hints", puzzle_hints}, {"level medals", level_medals}, {"hints pending", hints_pending}, {"ai options", ai_options},
                {"piece set", piece_set}, {"language", lang}, {"sound", sound}};
    }
    void from_json(const json& j) {
        if (!j.is_object()) return;
        // the theme is not restored: the application always opens on the default one (espace)
        show_eval = j.value("show eval", show_eval);
        show_hint = j.value("show hint", show_hint);
        show_coords = j.value("show coordinates", show_coords);
        time_index = std::clamp(j.value("time index", time_index), 0, int(TIMES.size()));
        custom_time = std::clamp(j.value("custom time", custom_time), CUSTOM_TIMES.front(), CUSTOM_TIMES.back());
        handicap[0] = std::clamp(j.value("handicap black", 0), 0, 3);
        handicap[1] = std::clamp(j.value("handicap white", 0), 0, 3);
        bonus[0] = std::clamp(j.value("bonus black", 0), 0, 5);
        bonus[1] = std::clamp(j.value("bonus white", 0), 0, 5);
        best_exploit = std::max(0, j.value("best exploit", 0));
        best_exploit_info = j.value("best exploit info", std::string());
        best_pure = std::max(0, j.value("best pure exploit", 0));
        best_pure_info = j.value("best pure exploit info", std::string());
        if (j.contains("thunder") && j["thunder"].is_array())
            for (auto& t : j["thunder"])
                if (t.is_string()) thunder.push_back(t.get<std::string>());
        if (j.contains("campaign") && j["campaign"].is_object()) {
            const json& c = j["campaign"];
            camp_level = std::clamp(c.value("level", 0), 0, NB_CAMP_LEVELS);
            camp_stars = std::max(0, c.value("stars", 0));
            if (c.contains("beaten") && c["beaten"].is_array())
                for (auto& b : c["beaten"])
                    if (b.is_string()) camp_beaten.push_back(b.get<std::string>());
        }
        black = j.value("black", black);
        white = j.value("white", white);
        if (j.contains("puzzles done") && j["puzzles done"].is_array()) puzzles_done = j["puzzles done"].get<std::vector<std::string>>();
        if (j.contains("puzzle hints") && j["puzzle hints"].is_object()) puzzle_hints = j["puzzle hints"].get<std::map<std::string, int>>();
        if (j.contains("level medals") && j["level medals"].is_object()) level_medals = j["level medals"].get<std::map<std::string, int>>();
        if (j.contains("hints pending") && j["hints pending"].is_object()) hints_pending = j["hints pending"].get<std::map<std::string, int>>();
        if (j.contains("ai options") && j["ai options"].is_object())
            for (auto& [k, v] : j["ai options"].items())
                if (v.is_object()) ai_options[k] = v;   // AI id → {setting: value}
        piece_set = j.value("piece set", piece_set);
        lang = j.value("language", lang);
        if (lang != "en") lang = "fr";
        sound = j.value("sound", sound);
    }
};

// ─── @@AUDIO ────────────────────────────────────────────────────────────────
// The sounds: few on purpose (a piece moving; later the end of a game, a record, an
// armour). Each is a WAV of assets/sounds, computed by app/tools/sounds/sounds.py, loaded
// once and converted to 32-bit float mono at 44.1 kHz. SDL3 plays one stream, open for the
// whole run; its callback, on SDL's audio thread, mixes the sounds playing (Voice) into it,
// so several can overlap.
// Off (Settings::sound, the speaker button next to the language): play() does nothing.
// No audio device, or the screenshot mode: never opened, play() does nothing either.
struct Audio {
    static constexpr int RATE = 44100;
    bool on = true;
    // The audio subsystem, the sounds and the stream, on a thread of their own: a sound
    // server that does not answer (WSL's, now and then) makes SDL wait 30 s before it gives
    // up, and the app must not wait with it.
    void open() {
        if (state != NONE) return;
        state = STARTING;
        starter = std::thread([this] {
            if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) { state = FAILED; return; }
            std::error_code ec;
            for (const auto& e : fs::directory_iterator(g_paths.assets / "sounds", ec))
                if (e.path().extension() == ".wav") load(e.path());
            const SDL_AudioSpec spec{SDL_AUDIO_F32, 1, RATE};
            stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, &Audio::feed, this);
            if (!stream) { SDL_Log("audio: %s", SDL_GetError()); state = FAILED; return; }
            SDL_ResumeAudioStreamDevice(stream);
            state = READY;   // clips and stream are only read from here on
        });
    }
    void close() {
        if (starter.joinable()) {
            if (state == STARTING) { starter.detach(); return; }   // still waiting for the sound server: see stuck()
            starter.join();
        }
        if (stream) SDL_DestroyAudioStream(stream);   // stops the callback first
        stream = nullptr;
    }
    // Still waiting for the sound server at the end: the app leaves at once (std::_Exit in
    // SDL_AppQuit) rather than wait for it, or quit SDL under the thread that is in it.
    bool stuck() const { return state == STARTING; }
    // Plays the sound `name` (the WAV's name without .wav) at `gain`, `delay` seconds from now.
    void play(const std::string& name, float gain = 1.0f, float delay = 0.0f) {
        if (!on || state != READY) return;
        auto it = clips.find(name);
        if (it == clips.end()) return;
        std::lock_guard lk(mu);
        if (voices.size() < 16) voices.push_back({&it->second, -int64_t(std::max(0.0f, delay) * RATE), gain * VOLUME});
    }
    // Every sound playing or waiting to play stops (a change of scene, the sound switched off),
    // with what the stream already holds.
    void clear() {
        {
            std::lock_guard lk(mu);
            voices.clear();
        }
        if (state == READY) SDL_ClearAudioStream(stream);
    }
    // The length of a sound in seconds (0 if there is none).
    float length(const std::string& name) const {
        if (state != READY) return 0.0f;   // `starter` is still filling clips
        auto it = clips.find(name);
        return it == clips.end() ? 0.0f : float(it->second.size()) / RATE;
    }

private:
    static constexpr float VOLUME = 0.55f;   // all the sounds: discreet by default
    struct Voice { const std::vector<float>* clip; int64_t pos; float gain; };   // pos < 0: not started yet
    SDL_AudioStream* stream = nullptr;                 // set by `starter`, for the whole run
    enum { NONE, STARTING, READY, FAILED };
    std::atomic<int> state{NONE};                      // the subsystem and the sounds (open, on `starter`)
    std::thread starter;
    std::map<std::string, std::vector<float>> clips;   // filled before the stream starts, then read only
    std::mutex mu;                                     // voices: added by play(), read by the callback
    std::vector<Voice> voices;
    std::vector<float> mix;

    void load(const fs::path& path) {
        SDL_AudioSpec src{};
        Uint8* buf = nullptr;
        Uint32 len = 0;
        if (!SDL_LoadWAV(path.string().c_str(), &src, &buf, &len)) return;
        const SDL_AudioSpec dst{SDL_AUDIO_F32, 1, RATE};
        Uint8* out = nullptr;
        int out_len = 0;
        if (SDL_ConvertAudioSamples(&src, buf, int(len), &dst, &out, &out_len)) {
            const float* f = reinterpret_cast<const float*>(out);
            clips[path.stem().string()].assign(f, f + out_len / sizeof(float));
            SDL_free(out);
        }
        SDL_free(buf);
    }
    // SDL asks for `additional` more bytes: the sum of the voices playing, clamped to [−1, 1].
    static void SDLCALL feed(void* self, SDL_AudioStream* st, int additional, int) {
        Audio& au = *static_cast<Audio*>(self);
        const size_t n = size_t(std::max(additional, 0)) / sizeof(float);
        if (!n) return;
        au.mix.assign(n, 0.0f);
        {
            std::lock_guard lk(au.mu);
            for (auto& v : au.voices) {
                const int64_t size = int64_t(v.clip->size());
                for (size_t i = 0; i < n; i++) {
                    const int64_t at = v.pos + int64_t(i);
                    if (at >= 0 && at < size) au.mix[i] += (*v.clip)[size_t(at)] * v.gain;
                }
                v.pos += int64_t(n);
            }
            std::erase_if(au.voices, [](const Voice& v) { return v.pos >= int64_t(v.clip->size()); });
        }
        for (float& x : au.mix) x = std::clamp(x, -1.0f, 1.0f);
        SDL_PutAudioStreamData(st, au.mix.data(), int(n * sizeof(float)));
    }
};

// One side of a game: a human or an AI of the roster.
struct Slot {
    std::string who = "human";            // "human" or an AI id
    const AiSpec* spec = nullptr;
    std::unique_ptr<AiAgent> agent;
    double last_seconds = 0;
    std::string error;
    // For the Exploit (exploit_score): its Elo with the player's settings, its time per move
    // relative to the one its Elo was measured at (1 s, its roster's time factor and threads),
    // its random moves beyond its roster's (Débutant's 30 % are in its Elo already).
    int elo = 0;
    double eff_seconds = 1, random_moves = 0;
    bool clocked = false;   // its strength depends on the time ("microseconds" in its configuration)
    bool human() const { return spec == nullptr; }
};

struct App {
    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;
    int w = 1600, h = 900;
    float s = 1;                          // design → pixels
    double time = 0, dt = 0;
    std::mt19937 rng{12345};

    TextEngine text;
    Input in;
    Ui ui{text, in};
    BoardTextures board_textures;
    FxLayer fx;
    FxLayer celebration;                  // the victory celebrations (App::celebrate), over everything, any scene
    Audio audio;                          // @@AUDIO
    bool mute_move = false;               // play_move without its sound (the leap plays its own)
    std::vector<Theme> themes;
    std::vector<SpriteDef> sprites;
    std::vector<PieceSet> piece_sets;     // assets/sprites/sets.json
    bool fixed_dt = false;                // --fixed-dt: frames of 1/60 s (screenshots of animations at a given time)
    std::string debug_fx;                 // --fx style,power (screenshots): a square breaks at the board's centre
    std::vector<AiSpec> roster;
    Settings settings;
    // The analysis displays of the current game (evaluation bar, hint, variation on the board).
    // A game starts with the setup screen's ones (the variation: off); changed in the game (Analyse tab, H, E,
    // the Indice button), they only last for this game and its "Rejouer", not for the next games
    // nor the next launches.
    // intent / matters: the intuitive player's network on the board (its preferred moves; the
    // squares that weigh in its value), when it plays in the game (tab_ai, keys I and C)
    struct View { bool eval = true, hint = false, pv = false, intent = false, matters = false; } view;
    std::string setup_params;             // the AI whose settings box is open (new-game screen)
    bool camp_reset_open = false;         // the campaign's "start over?" box (@@SCENE_CAMPAIGN)

    Scene scene = Scene::Menu;
    double scene_t0 = 0;                  // for the fade-in
    double last_input = 0;                // the last event (mouse, keys): the frame rate drops at rest
    SDL_Cursor* cursor_arrow = nullptr;
    SDL_Cursor* cursor_hand = nullptr;
    std::string toast;
    double toast_t = -10;
    V2 toast_at{-1, -1};                  // its centre (x < 0: at the bottom of the window)
    float toast_size = 17;                // its font size (design pixels)

    // Screenshot mode.
    std::string screenshot;
    int frames_left = -1;
    // --clicks "X,Y,FRAME[,X2,Y2[,SHIFT]];…" (screenshots): left clicks played at those frames
    // (press, release 2 frames later); with X2,Y2 a drag released there (the mouse moves there
    // the next frame, the release 3 frames after the press), Shift held through it with SHIFT = 1.
    struct ScriptClick { float x, y; int frame; float x2 = -1, y2 = -1; int shift = 0; };
    std::vector<ScriptClick> script_clicks;
    int frame_no = 0;
    bool key_log = false;      // --keylog: the keyboard's events printed (diagnosis of a key that types nothing)
    std::string debug_power;   // --power K[,SQ1[,SQ2]] (scene_game, @@POWERS)
    int powers_level = -1;     // --powers LEVEL: the powers unlocked in this run (-1: the campaign's)
    bool thunder_test = false;   // --thunder-test: any won game wins the thunder armour
    bool settings_loaded = false;   // settings.json read (an init that fails before must not overwrite it)
    bool no_save = false;      // a test run (--exploit: a made-up record): the settings are not written

    // The game scene.
    struct GameState {
        Match match;
        Slot slot[2];
        BoardView board;
        Analyzer analyzer;
        uint64_t token = 1;               // changes with every position
        uint64_t analysed = 0;
        double pass_at = -1;
        bool paused = false;
        bool over = false;
        double over_t = 0;
        int tab = 0;
        float move_scroll = 0;
        float eval_shown = 0.5f;          // the bar's animated share
        double think_t0 = 0;
        // A game of the campaign (@@SCENE_CAMPAIGN): no analysis, no undo, the result recorded;
        // camp_event after a win: 1 the level is finished, 2 the whole campaign.
        bool campaign = false;
        int camp_event = 0;
        // A puzzle being played (@@SCENE_PUZZLES): no analysis, its own look.
        bool puzzle_mode = false;
        Puzzle puzzle;
        // The puzzle's walls (puzzle_walls; inactive otherwise): match.walls and board.walls point here.
        TargetRules walls;
        std::string level;                // the level being played ("" = none)
        int level_pos = -1;               // the puzzle's index in it
        bool from_editor = false;         // a test from the editor
        bool intro = false;               // the introduction card is shown
        bool intro_details = false;       // there, the automatic goal unfolded (folded under the designer's text)
        bool recorded = false;            // the result was saved
        // The early end (Puzzle::end_win, end_loss): the job on the current position,
        // the outcome that lasts and since how many player moves, the final one.
        std::unique_ptr<PuzzleOutcome> outcome_job;
        int streak = 0, streak_from = 0;  // PuzzleOutcome::Win / Loss (0: none)
        int settled = 0;                  // Win / Loss when the game was stopped early
        bool short_of_targets = false;    // stopped because the targets left could no longer make up the lead (Puzzle::stop_short)
        uint64_t blocked_checked = 0;     // the position whose "blocked" stop was tried (Puzzle::stop_blocked)
        uint64_t no_target_checked = 0;   // the same for Puzzle::stop_no_target
        bool no_target_stop = false;      // the game was stopped by it (the end card says why)
        // The puzzle's "Indice": the job on the position it was asked in, and whether it is shown.
        std::unique_ptr<PuzzleHint> hint_job;
        bool hint_on = false;
        int hints_used = 0;               // the hints asked for the puzzle until it is solved (one per position: asking again is free)
        bool replayed = false;            // the puzzle was solved before this run (the end card says so)
        int medal = 0;                    // this run finished a level (or won it a better medal): 1 bronze, 2 silver, 3 gold
        std::string medal_level;          // that level's name
        bool medal_first = false;         // its first medal (else a better one)
        int medal_hints = 0;              // the hints of the level's puzzles
        // The powers (@@POWERS): the one each side used (1..6, 0: none, one per game), the
        // one being aimed and its first chosen square, the turns each side still passes
        // (Gel), the first move an undo may take back (none before a power), the quake's
        // shaking.
        int power_used[2] = {0, 0};
        int power_aim = 0;
        int power_pick = -1;
        int frozen[2] = {0, 0};
        size_t undo_floor = 0;
        double shake_t0 = -10;
        bool forced_pass = false;
        // The helps the human used in this game (the Exploit: exploit_score): during the
        // human's turn, whether each was shown (turn_*); at each of his moves against an AI,
        // the moves played with it (*_moves) and all of them (human_moves); the undos; the
        // free squares when each side used its power. Then the result: the Exploit, whether
        // it is "pure" (no help, no power, no advantage), and the records it beat.
        bool turn_hint = false, turn_eval = false;
        // The intuitive player's network on the board (App::View intent / matters): the token
        // of the position whose insight is shown, since when (its own move waits to be seen).
        uint64_t insight_token = 0;
        double insight_t0 = 0;
        int hint_moves = 0, eval_moves = 0, human_moves = 0;
        int undos = 0;
        int power_free[2] = {0, 0};
        int exploit = 0;
        bool exploit_pure = false;
        bool exploit_record = false, exploit_pure_record = false;
        std::vector<std::pair<std::string, int>> exploit_parts;   // its terms, shown on the end card
        bool thunder_event = false;   // this game completed the thunder trial (@@THUNDER)
    } game;

    // The tutorial scene (@@SCENE_TUTORIAL).
    struct TutorialState {
        int index = 0;                    // the lesson
        Match match;
        BoardView board;
        std::vector<int> targets;         // squares to reach
        int victim = -1;                  // the white piece to shut in
        int moves_done = 0;
        std::vector<int> found;           // Goal::Find: own pieces clicked
        enum class Phase { Play, Success, Failed } phase = Phase::Play;
        double phase_t = 0, reply_at = -1, pass_at = -1;
        std::string feedback;
        bool hint = false;
        Move hint_move = Move::none();
        size_t hint_ply = size_t(-1);     // the position the hint was computed for
    } tuto;

    // The sprite picker (a modal grid over the library), used by the themes
    // scene and the editor: on_pick receives the chosen sprite id.
    float themes_scroll = 0;              // the theme cards (@@SCENE_THEMES)
    // "Comprendre cette IA" (@@COURSE): the AI whose course is open ("" = closed)
    CourseLibrary courses;
    std::string course;
    float course_scroll = 0, course_target = 0, course_drag_dy = 0;
    bool course_drag = false;
    std::set<std::string> course_paused;       // the animations paused
    std::map<std::string, float> course_clock; // the clock of each animation
    float course_t_offset = 0;                 // tests: the animations start this many seconds in
    std::string course_seek;                   // tests: scroll to this animation
    // Step by step: an animation gives, while it is drawn, the times at which its steps start
    // (course::steps) and its period. A step played alone stops just before the next one.
    struct CourseSteps { std::vector<float> at; float period = 0; } course_steps;   // of the animation drawn last
    std::map<std::string, float> course_stop;  // the clock at which an animation played by one step pauses
    std::unique_ptr<AiAgent> course_net;       // the network of the ResNet's board (course::lab_resnet), while the course is open
    void open_course(const std::string& id) {
        course = id;
        course_net.reset();
        course_scroll = course_target = 0;
        course_clock.clear();
        course_paused.clear();
        course_stop.clear();
    }
    struct Picker {
        bool open = false;
        std::string title, current;
        bool halo = false;
        std::function<void(const std::string&)> on_pick;
        float scroll = 0;
        std::string focus;   // a category to show first: the grid opens scrolled to it ("" = the top)
    } picker;
    void open_picker(std::string title, std::string current, bool halo, std::function<void(const std::string&)> f, std::string focus = "") {
        picker = Picker{true, std::move(title), std::move(current), halo, std::move(f), 0, std::move(focus)};
    }
    // The category of the sprites of a theme's set of pieces (the picker opens on it).
    std::string set_category(const Theme& t) const {
        const PieceSet& ps = active_set(t);
        const std::string id = !ps.cast.empty() ? ps.cast.begin()->second : !ps.black.empty() ? ps.black.front() : "fig_android";
        return sprite(id).category;
    }

    // The puzzle editor (@@SCENE_EDITOR).
    struct EditorState {
        Puzzle p;
        std::string saved;                // the puzzle as last saved (JSON): "modified" when it differs
        std::string level;                // the level the puzzle was opened from ("" = none)
        std::string level_selected;       // the level whose name is edited
        std::set<std::string> open_levels;   // levels unfolded in the list
        std::string tester;               // the AI playing the player's side in "AI against AI"
        std::string tester_opp;           // the opponent's AI there ("" = the puzzle's opponent)
        int tool = 1;                     // 0 free square, 1 hole, 2 black piece, 3 white piece, 4 special square, 5 decoration
        std::string tile_art, decor_art;  // the drawings of the brushes "Case" ("" = the theme's square) and "Décor"
        int target_owner = 0, target_order = 0;   // the "Cible" brush: 0 nobody, 1 Black, 2 White; 0 no number, 1..9
        int decor_size = 2;               // index in DECOR_SIZES
        int decor_drag = -1;              // the decoration being moved
        int decor_click = -1;             // the decoration of the last click, and its time: a second click on it soon after removes it
        double decor_click_time = -10;
        float scroll = 0;
        BoardView board;
        bool painting = false;            // the button went down on the board
        int painted = -1;                 // the last square painted by a drag
        bool erasing = false;             // this stroke removes (right button, or it started on what the brush puts)
        // Shift + left button, whatever the brush: what is under the mouse is grabbed and moved
        // (dragged, or Shift + click then a click where it goes).
        int move_from = -1;               // the square grabbed (-1: none; a decoration uses decor_drag)
        int move_kind = 0;                // what moves: 1 its piece or hole, 2 its target, 3 its drawn square
        bool move_held = false;           // grabbed by a Shift + click: it follows the mouse until the next click
        std::string drag_pid, drag_level; // the puzzle pressed on in the list, and the level of its row ("" = none)
        V2 drag_start{};                  // where the press was
        bool dragging = false;            // the mouse has moved: the puzzle follows it
        bool confirm_delete = false;
        std::set<std::string> marked;     // the puzzles selected by shift + click in the list: "Supprimer" deletes them all
        std::string confirm_level;        // the level whose deletion waits for a second click
        std::string export_level;         // the level being exported, while the browser asks where
        // The "new puzzle" dialog: start from the starting position or from any puzzle.
        bool choose_new = false;
        // The decoration window ("Décor" brush): open, the theme shown ("" = all), its scroll.
        bool choose_decor = false;
        std::string decor_theme;
        float decor_scroll = 0;
        std::string new_level;            // the level the new puzzle goes into
        float new_scroll = 0;
            std::shared_ptr<PuzzleCheck> check;   // the last "Vérifier" (running or done)
        int panel_tab = 0;                // the right panel: 0 the rules, 1 the look
        // The guide ("Aide", F1; editor_help): its step (−1: closed), the count it waits
        // to see grow (the holes, for "dig a hole"), the boxes of the editor's parts
        // drawn last frame (the step lights one), the guide's card (the clicks on it do
        // not reach the editor under it).
        int help = -1;
        int help_base = 0;
        std::map<std::string, Box> spots;
        Box help_card{};
        Puzzle help_before;               // the puzzle when the guide was opened: its exercises change it
        bool help_ask = false;            // the guide closed on a changed puzzle: keep the changes, or put it back
    } editor;

    // The workshop (@@SCENE_STUDIO): pixel drawings and board themes.
    struct StudioState {
        int tab = 0;                      // 0 drawings, 1 boards
        // Drawings.
        Art edit;                         // the drawing being edited (a copy: g_arts changes on saving)
        bool loaded = false, modified = false;
        std::string anim = "idle";        // the animation being edited
        int frame = 0;
        int tool = 0;                     // STUDIO_TOOLS
        bool mirror = false, grid = true, onion = true, playing = true;
        Rgba color = hex(0xf2b45a);
        float hue = 36, sat = 0.63f, val = 0.95f;   // the colour in HSV (the picker's state)
        struct Snap { std::vector<ArtAnim> anims; int size = 0; };   // the frames and their size ("Taille" resamples them)
        std::vector<Snap> undo, redo;
        bool stroke = false;              // the button went down on the canvas
        int last_x = -1, last_y = -1, start_x = 0, start_y = 0;
        std::vector<Pixel> before;        // the frame when a line / rectangle started
        std::string drag;                 // the colour picker part being dragged
        bool new_open = false;            // the "new drawing" dialog
        int new_kind = 0, new_size = 2;
        bool confirm_delete = false;
        float list_scroll = 0;
        std::string back_to_theme;        // opened from the board editor: return there after
        Scene return_to = Scene::Menu;    // where "Retour" goes (the puzzle editor when opened from it)
        // Boards.
        Theme theme;                      // the theme being edited (a copy)
        bool theme_loaded = false, theme_modified = false, confirm_theme_delete = false;
        float theme_scroll = 0;   // the list of themes
        int color_slot = 0;               // the colour the picker edits
        double tex_changed = -1, tex_built = 0;   // the board texture follows the colours, at most 5 times a second
        BoardView board;
    } studio;

    // The puzzles and levels (@@SCENE_PUZZLES).
    struct PuzzlesState {
        int tab = 0;                      // 0 play, 1 edit the levels
        std::string open_level;           // the level whose puzzles are listed ("" = the levels)
        Level edit;                       // the level being edited
        bool editing = false;
        float scroll = 0, scroll2 = 0;
    } puzzles_ui;
    std::vector<Puzzle> puzzles;
    std::vector<Level> levels;
    void reload_puzzles() {
        puzzles = load_puzzles();
        levels = load_levels();
    }
    const Puzzle* find_puzzle(const std::string& id) const {
        for (auto& p : puzzles)
            if (p.id == id) return &p;
        return nullptr;
    }
    bool solved(const std::string& id) const {
        return std::find(settings.puzzles_done.begin(), settings.puzzles_done.end(), id) != settings.puzzles_done.end();
    }

    // Background images (assets/backgrounds), loaded on first use.
    std::map<std::string, SDL_Texture*> backgrounds;
    SDL_Texture* background(const std::string& file) {
        auto it = backgrounds.find(file);
        if (it != backgrounds.end()) return it->second;
        SDL_Texture* tex = nullptr;
        int w, h;
        fs::path p = g_paths.assets / "backgrounds" / file;
        if (unsigned char* px = plain_file_name(file) ? load_image(p, w, h) : nullptr) {
            tex = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, w, h);
            SDL_UpdateTexture(tex, nullptr, px, w * 4);
            SDL_SetTextureScaleMode(tex, SDL_SCALEMODE_LINEAR);
            stbi_image_free(px);
        }
        return backgrounds[file] = tex;
    }

    // Files from the system's file dialog and from drag and drop. The dialog's
    // callback may run on another thread: the paths wait here, behind a
    // mutex, until the next frame hands them to the scene (Input::files).
    std::mutex files_mutex;
    std::vector<std::pair<std::string, std::string>> pending_files;
    void push_file(const std::string& purpose, const std::string& path) {
        std::lock_guard lock(files_mutex);
        pending_files.push_back({purpose, path});
    }
    std::vector<std::pair<std::string, std::string>> take_files() {
        std::lock_guard lock(files_mutex);
        return std::exchange(pending_files, {});
    }
    // Opens the app's file browser to choose an image; the answer comes back
    // as a file of Input::files with this purpose (nothing if cancelled).
    void choose_image(const std::string& purpose) {
        // The app's file browser (see FileBrowser), in open mode, on images.
        browser = {};
        browser.open = true;
        browser.purpose = purpose;
        browser.title = "Choisir une image";
        browser.exts = {".png", ".jpg", ".jpeg", ".bmp", ".tga"};
        open_browser_dir();
    }
    // The file browser of the app (file_browser): to export a puzzle (save
    // mode: a folder and a name) or import one (open mode: a .json file).
    // Drawn by the app itself, not the system's dialog: SDL's dialogs need
    // a desktop portal or zenity on Linux, absent under WSL, and the export
    // then failed silently. The chosen path comes back like a dialog's, as a
    // file of Input::files with the purpose "puzzle-export" / "puzzle-import".
    struct FileBrowser {
        bool open = false, save = false;
        std::string purpose, title, name;   // name: the file name typed (save mode)
        fs::path dir;                       // the folder shown
        std::string selected;               // the file clicked (open mode)
        std::vector<std::string> exts{".json"};   // the files shown (lower-case extensions)
        float scroll = 0;
        bool confirm_replace = false;
        bool remember = true;               // its folder is where the browser opens next time
        fs::path own;                       // save mode: the file being saved again (no "Remplacer ?" for it)
        // What the disk said, read again only when the folder changes or every 2 s (file_browser
        // is drawn 60 times a second, and on WSL a folder of Windows costs milliseconds to list)
        std::vector<std::pair<std::string, fs::path>> places;
        std::vector<fs::path> dirs, files;
        fs::path listed;                    // the folder dirs and files belong to
        double listed_at = -1e9;            // when (now_seconds)
    } browser;
    fs::path browser_last_dir;              // where the browser opens next time (this session)
    void choose_puzzle_file(bool save, const std::string& default_file = "") {
        browser = {};
        browser.open = true;
        browser.save = save;
        browser.purpose = save ? "puzzle-export" : "puzzle-import";
        browser.title = save ? "Exporter le puzzle" : "Importer un puzzle ou un niveau";
        browser.name = default_file;
        if (!save) browser.exts = {".json", ".zip"};
        open_browser_dir();
    }
    // Where to write a level's .zip ("level-export").
    void choose_level_export(const std::string& default_file) {
        browser = {};
        browser.open = true;
        browser.save = true;
        browser.purpose = "level-export";
        browser.title = "Exporter le niveau";
        browser.name = default_file;
        browser.exts = {".zip"};
        open_browser_dir();
    }
    // The browser in save mode, opened in `dir` with `name` proposed (not remembered as the
    // next folder: "Enregistrer" always starts from the app's puzzles).
    void choose_save_file(const std::string& purpose, const std::string& title, const fs::path& dir, const std::string& name) {
        browser = {};
        browser.open = true;
        browser.save = true;
        browser.purpose = purpose;
        browser.title = title;
        browser.name = name;
        browser.remember = false;
        browser.own = dir / name;
        std::error_code ec;
        if (fs::is_directory(dir, ec)) browser.dir = dir;
        else open_browser_dir();
    }
    void open_browser_dir() {
        std::error_code ec;
        if (!browser_last_dir.empty() && fs::is_directory(browser_last_dir, ec)) browser.dir = browser_last_dir;
        else if (const char* d = SDL_GetUserFolder(SDL_FOLDER_DOCUMENTS); d && fs::is_directory(d, ec)) browser.dir = d;
        else if (const char* h = SDL_GetUserFolder(SDL_FOLDER_HOME)) browser.dir = h;
        else browser.dir = fs::current_path(ec);
    }
    // Copies an image into assets/<folder>/ (a free name from its own);
    // returns the new file name, "" on failure.
    std::string import_image(const std::string& path, const std::string& folder) {
        fs::path src(path);
        std::string ext = src.extension().string();
        for (auto& c : ext) c = char(std::tolower(uint8_t(c)));
        int w, h, n;
        if (!stbi_info(path.c_str(), &w, &h, &n) || !image_size_ok(w, h)) { notify(tr("Ce fichier n'est pas une image lisible : ") + src.filename().string()); return ""; }
        fs::path dir = g_paths.assets / folder;
        std::error_code ec;
        fs::create_directories(dir, ec);
        std::string base = slug(src.stem().string()), name = base + ext;
        for (int k = 2; fs::exists(dir / name); k++) name = base + "_" + std::to_string(k) + ext;
        fs::copy_file(src, dir / name, ec);
        if (ec) { notify(tr("Copie impossible : ") + ec.message()); return ""; }
        return name;
    }

    // Sprite of each player (assets/sprites/assignments.json): player id
    // ("human" or an AI id) → sprite id; default: the roster's sprite.
    std::map<std::string, std::string> assigned;

    // ── helpers ──
    // The tutorial always plays on the classic board with the classic stones,
    // whatever the player's theme (theme_override, set by go()).
    std::string theme_override;
    const Theme& theme() const {
        const std::string& id = theme_override.empty() ? settings.theme : theme_override;
        for (auto& t : themes)
            if (t.id == id) return t;
        return themes.front();
    }
    // The player's figurine wears the campaign's armour (armor_level, fig_human_a1..6)
    // wherever it appears, as long as the campaign is not started over; the thunder
    // armour (7, @@THUNDER) for good once won.
    int armor_level = 0;
    const SpriteDef& sprite(const std::string& id) const {
        if (armor_level > 0 && id == "fig_human") {
            const std::string armored = "fig_human_a" + std::to_string(armor_level);
            for (auto& sp : sprites)
                if (sp.id == armored) return sp;
        }
        for (auto& sp : sprites)
            if (sp.id == id) return sp;
        return sprites.front();
    }
    const AiSpec* ai(const std::string& id) const {
        for (auto& a : roster)
            if (a.id == id) return &a;
        return nullptr;
    }
    bool has_sprite(const std::string& id) const {
        for (auto& sp : sprites)
            if (sp.id == id) return true;
        return false;
    }
    // The sprite of a player: "human" or an AI id.
    const SpriteDef& player_sprite(const std::string& who) const {
        auto it = assigned.find(who);
        if (it != assigned.end() && has_sprite(it->second)) return sprite(it->second);
        if (who == "human") return sprite(has_sprite("fig_human") ? "fig_human" : "human");
        const AiSpec* sp = ai(who);
        return sprite(sp ? sp->sprite : who);
    }
    void assign_sprite(const std::string& who, const std::string& sprite_id) {
        assigned[who] = sprite_id;
        json j = json::object();
        for (auto& [k, v] : assigned) j[k] = v;
        write_file(g_paths.assets / "sprites" / "assignments.json", json{{"players", j}}.dump(2));
    }
    const SpriteDef& slot_sprite(const Slot& sl) const { return player_sprite(sl.human() ? "human" : sl.spec->id); }

    // ── sets of pieces ──
    const PieceSet* piece_set(const std::string& id) const {
        for (auto& ps : piece_sets)
            if (ps.id == id) return &ps;
        return nullptr;
    }
    // The figurines grow with the strength of their AI (Elo 600 -> 0.85, 3600 -> 1.22, the tournament's scale):
    // every cast's figurine and each AI's own sprite. The human keeps 1.
    void set_growth() {
        auto g = [](int elo) { return 0.85f + 0.37f * std::clamp((elo - 600) / 3000.0f, 0.0f, 1.0f); };
        for (auto& ai : roster) {
            for (auto& ps : piece_sets) {
                auto it = ps.cast.find(ai.id);
                if (it != ps.cast.end())
                    for (auto& sp : sprites)
                        if (sp.id == it->second) sp.grow = ps.grow > 0 ? ps.grow : g(ai.elo);
            }
            for (auto& sp : sprites)
                if (sp.id == ai.sprite) sp.grow = g(ai.elo);
        }
    }
    // The set in use on a board: the one of the settings, or the board's own
    // ("Selon le plateau"), the classic stones when the board has none.
    const PieceSet& active_set(const Theme& t) const {
        // a puzzle (played, edited, listed) has the pieces of its theme, not the player's choice
        const bool puzzle = (scene == Scene::Game && game.puzzle_mode) || scene == Scene::Editor || scene == Scene::Puzzles;
        std::string id = settings.piece_set == "auto" || puzzle ? (t.piece_set.empty() ? "classique" : t.piece_set) : settings.piece_set;
        if (!theme_override.empty()) id = "classique";
        if (const PieceSet* ps = piece_set(id)) return *ps;
        return piece_sets.front();
    }
    // A player's own sprite, never a set (for the set "players").
    const SpriteDef& own_sprite(const std::string& who) const {
        const SpriteDef& sp = player_sprite(who);
        if (sp.id.rfind("set:", 0) != 0) return sp;
        if (who == "human") return sprite(has_sprite("fig_human") ? "fig_human" : "human");
        const AiSpec* ai_ = ai(who);
        return sprite(ai_ ? ai_->sprite : who);
    }
    // The sprites of the four pieces of `side` for sprite sp (a set sprite
    // gives its units), played by `who`.
    std::vector<const SpriteDef*> expand(const SpriteDef& sp, int side, const std::string& who) const {
        if (sp.id.rfind("set:", 0) == 0)
            if (const PieceSet* ps = piece_set(sp.id.substr(4))) return set_units(*ps, side, who);
        return {&sp};
    }
    std::vector<const SpriteDef*> set_units(const PieceSet& ps, int side, const std::string& who) const {
        if (ps.players) return {&own_sprite(who)};
        // In a set of figurines (a cast), the human is the author's figurine, never dressed up;
        // in a set of plain pieces (Classique: go stones), the human plays them like everyone.
        if (who == "human" && !ps.cast.empty()) return {&sprite(has_sprite("fig_human") ? "fig_human" : "human")};
        if (!ps.cast.empty()) {   // one character per player, never a mix: an AI outside the cast takes one of it
            auto it = ps.cast.find(who);
            if (it == ps.cast.end()) it = std::next(ps.cast.begin(), long(std::hash<std::string>{}(who) % ps.cast.size()));
            if (has_sprite(it->second)) return {&sprite(it->second)};
        }
        std::vector<const SpriteDef*> v;
        for (auto& id : side == BLACK ? ps.black : ps.white)
            if (has_sprite(id)) v.push_back(&sprite(id));
        if (v.empty()) v.push_back(&sprite("classic_go"));
        return v;
    }
    // The pieces of `who` playing `side` on board theme t: a set of the
    // player's own (its sprite is a set), else the active set.
    std::vector<const SpriteDef*> board_units(const Theme& t, int side, const std::string& who) const {
        const PieceSet& ps = active_set(t);
        if (ps.players) return expand(player_sprite(who), side, who);
        return set_units(ps, side, who);
    }
    // The figurine of a player in the current theme's set (menus, the choice
    // of the players, the tutorial): the pieces follow the board everywhere.
    const SpriteDef& themed_sprite(const std::string& who, int side = BLACK) const { return *board_units(theme(), side, who).front(); }
    // The rendered sheets that board theme t may show, asked for ahead (request_art).
    void prefetch_arts(const Theme& t) const {
        if (g_art_sync) return;
        auto want = [](const std::string& id) { if (Art* art = id.empty() ? nullptr : find_art(id)) request_art(*art, false); };
        for (const std::string* id : {&t.tile_light, &t.tile_dark, &t.hole_art, &t.frame_art}) want(*id);
        auto units = [&](const std::string& who) {
            for (int side : {BLACK, WHITE})
                for (const SpriteDef* sp : board_units(t, side, who)) {
                    const Art* art = sp->art.empty() ? nullptr : find_art(sp->art);
                    if (art) want(side == WHITE && !art->white.empty() ? art->white : sp->art);
                }
        };
        units("human");
        for (auto& ai_ : roster) units(ai_.id);
    }
    // Each frame: when the board changes, or a game begins.
    std::string prefetched;
    void prefetch_board() {
        const bool playing = scene == Scene::Game;
        const Theme& t = playing ? game_theme() : theme();
        const std::string key = t.id + "/" + active_set(t).id + "/" + std::to_string(armor_level) + (playing ? "/game" : "");
        if (key == prefetched) return;
        prefetched = key;
        prefetch_arts(t);
    }
    // Fills look.sprite and look.units for two players on theme t; a puzzle's
    // sprite (or set) for a side wins when given.
    void set_look(BoardView::Look& look, const Theme& t, const std::string& who_black, const std::string& who_white,
                  const std::string& force_black = "", const std::string& force_white = "") const {
        for (int side : {BLACK, WHITE}) {
            const std::string& who = side == BLACK ? who_black : who_white;
            const std::string& force = side == BLACK ? force_black : force_white;
            look.units[side] = !force.empty() && has_sprite(force) ? expand(sprite(force), side, who) : board_units(t, side, who);
            look.sprite[side] = look.units[side].front();
        }
    }
    // Whose pieces a side of the game shows: its player's; in a puzzle, the puzzle's (the
    // player's side human, the other its opponent, as in the editor), whoever tests it
    // ("IA contre IA" keeps the puzzle's figurines).
    std::string game_look_who(int side) const {
        if (game.puzzle_mode) {
            if (side == game.puzzle.human) return "human";
            const AiSpec* opp = ai(puzzle_opponent(game.puzzle));
            return opp ? opp->id : "dev";
        }
        return game.slot[side].human() ? "human" : game.slot[side].spec->id;
    }
    // In a game: the puzzle's sprites and theme when it has some.
    const SpriteDef& game_sprite(int side) const {
        const std::string who = game_look_who(side);
        if (game.puzzle_mode) {
            const std::string& id = side == BLACK ? game.puzzle.sprite_black : game.puzzle.sprite_white;
            if (!id.empty() && has_sprite(id)) return *expand(sprite(id), side, who).front();
        }
        return *board_units(game_theme(), side, who).front();
    }
    const Theme& theme_or(const std::string& id) const {
        for (auto& t : themes)
            if (!id.empty() && t.id == id) return t;
        return theme();
    }
    // A puzzle keeps its creator's theme, whatever the player's (an old puzzle saved
    // without one: the default theme, the one its creator saw); the player's comes back after.
    const Theme& puzzle_theme(const Puzzle& p) const { return theme_or(p.theme.empty() ? Settings{}.theme : p.theme); }
    const Theme& game_theme() const { return game.puzzle_mode ? puzzle_theme(game.puzzle) : theme(); }
    std::string slot_name(const Slot& sl) const { return sl.human() ? "Toi" : sl.spec->name; }
    void notify(const std::string& msg) {
        toast = msg;
        toast_t = time;
        toast_at = {-1, -1};
        toast_size = 17;
    }
    // A message centred at `at` (pixels), with a bigger font: the board's news.
    void notify_at(const std::string& msg, V2 at, float size = 24) {
        notify(msg);
        toast_at = at;
        toast_size = size;
    }
    void go(Scene sc) {
        if (scene == Scene::Game && sc != Scene::Game) leave_game();
        // out of the editor ("Retour", the menu): its "Vérifier" stops (a test game keeps it running)
        if (scene == Scene::Editor && sc != Scene::Editor && sc != Scene::Game && editor.check && !editor.check->done) editor.check->signal(false);
        if (sc == Scene::Puzzles || sc == Scene::Editor) reload_puzzles();
        theme_override = sc == Scene::Tutorial ? "bois" : "";
        scene = sc;
        scene_t0 = time;
        fx.clear();
        celebration.clear();   // a win's celebration stops with the game it crowned ("Campagne", the menu...)
        audio.clear();         // and its sounds still to come (the record's fanfare after the victory's)
        ui.focus.clear();
        picker.open = false;
    }
    void save_settings() {
        if (screenshot.empty() && !no_save && settings_loaded) write_file(g_paths.prefs / "settings.json", settings.to_json().dump(2));
    }

    // ── game management (@@SCENE_GAME uses these) ──
    void start_game(const Yolah& start = Yolah(), bool keep_view = false) {
        game.puzzle_mode = false;
        game.campaign = false;
        launch(start, settings.black, settings.white, settings.ai_seconds(), keep_view);
    }

    // ── the campaign (@@SCENE_CAMPAIGN) ──
    // The AIs to beat, weakest first (the roster's order): those that can play here
    // (an AI that needs a missing library is left out), not the puzzles' solver.
    std::vector<const AiSpec*> campaign_ais() const {
        std::vector<const AiSpec*> v;
        for (auto& ai : roster)
            if (!ai.puzzles_only && !ai.baby_only && ai.available) v.push_back(&ai);
        return v;
    }
    bool camp_beaten(const std::string& id) const {
        return std::find(settings.camp_beaten.begin(), settings.camp_beaten.end(), id) != settings.camp_beaten.end();
    }
    const AiSpec* campaign_next() const {
        if (settings.camp_level >= NB_CAMP_LEVELS) return nullptr;
        for (const AiSpec* ai : campaign_ais())
            if (!camp_beaten(ai->id)) return ai;
        return nullptr;
    }
    // The look that follows the campaign: the armour, the stars under the figurine.
    void campaign_look();
    // The six levels, from the easiest: the player's colour, the AI's
    // pieces shut in, the player's points at the start. A quick look, Minimax in the player's
    // place against MCTS ResNet at 0.5 s, 4 games each, gave the mean margins +23, +19, +10,
    // +1, -1.2, -2 (the last three: 2 wins 2 draws, 0 wins 1 draw, 0 wins).
    struct CampLevel { int side, ai_shut, bonus; };
    static constexpr CampLevel CAMP_LEVELS[NB_CAMP_LEVELS] = {{WHITE, 3, 0}, {WHITE, 2, 0}, {WHITE, 1, 1},
                                                              {BLACK, 0, 3}, {BLACK, 0, 1}, {BLACK, 0, 0}};
    void start_campaign_game() {
        const AiSpec* ai_ = campaign_next();
        if (!ai_) { go(Scene::Campaign); return; }
        game.puzzle_mode = false;
        game.campaign = true;
        game.camp_event = 0;
        const CampLevel& L = CAMP_LEVELS[std::min(settings.camp_level, NB_CAMP_LEVELS - 1)];
        const int shut[2] = {L.side == BLACK ? 0 : L.ai_shut, L.side == WHITE ? 0 : L.ai_shut};
        const int bonus[2] = {L.side == BLACK ? L.bonus : 0, L.side == WHITE ? L.bonus : 0};
        const std::string ai_id = ai_->id;
        launch(handicap_position(shut[BLACK], shut[WHITE], bonus[BLACK], bonus[WHITE]),
               L.side == BLACK ? "human" : ai_id, L.side == WHITE ? "human" : ai_id, CAMPAIGN_SECONDS);
    }
    // A won game of the campaign: the AI is beaten in this level; all of them: the next level.
    void campaign_won(const std::string& id) {
        auto& st = settings;
        if (st.camp_level >= NB_CAMP_LEVELS) return;
        if (!camp_beaten(id)) st.camp_beaten.push_back(id);
        if (st.camp_level == NB_CAMP_LEVELS - 1) st.camp_stars = int(st.camp_beaten.size());
        bool all = true;
        for (const AiSpec* ai_ : campaign_ais()) all = all && camp_beaten(ai_->id);
        if (all) {
            st.camp_level++;
            st.camp_beaten.clear();
            game.camp_event = st.camp_level >= NB_CAMP_LEVELS ? 2 : 1;
        }
        save_settings();
        campaign_look();
    }
    // The campaign's next opponent loaded in the background (AiAgent::preload), with the
    // configuration its game will have (the campaign ignores the player's AI settings):
    // its game then starts at once. Once per opponent and session.
    std::string preloaded_ai;
    void preload_campaign_next() {
        const AiSpec* n = campaign_next();
        if (!n || n->id == preloaded_ai) return;
        preloaded_ai = n->id;
        AiAgent::preload(game_config(with_options(*n, json::object()), CAMPAIGN_SECONDS));
    }
    void reset_campaign() {
        settings.camp_level = 0;
        settings.camp_beaten.clear();
        settings.camp_stars = 0;
        save_settings();
        campaign_look();
    }
    // The end of a won game, grander with the strength of the beaten AI and smaller
    // with the power used (@@POWERS: none is best; the stronger the power, the smaller
    // the party). Five tiers, each clearly apart from the next:
    //   0 a burst of confetti; 1 + a rain of confetti and "Victoire"; 2 + gold, a few
    //   fireworks, "Belle victoire !"; 3 + many fireworks, rays of light, a flash,
    //   "Victoire \xC3\xA9" "clatante !"; 4 + glitter everywhere, more of all, "Victoire l\xC3\xA9gendaire !".
    // In the campaign (no powers), the level and its events (campaign_celebrate).
    void celebrate(const AiSpec* beaten) {
        if (game.thunder_event) { thunder_celebrate(); return; }
        if (game.campaign) { campaign_celebrate(beaten); return; }
        const Box W{0, 0, float(w), float(h)};
        static constexpr float POWER_FACTOR[7] = {1.0f, 0.8f, 0.68f, 0.58f, 0.48f, 0.38f, 0.28f};
        int win = game.match.winner(), used = win >= 0 ? game.power_used[win] : 0;
        float score = beaten ? std::clamp((beaten->elo - 400) / 3200.0f, 0.0f, 1.0f) : 0.3f;
        score *= POWER_FACTOR[std::clamp(used, 0, 6)];
        const int tier = score < 0.2f ? 0 : score < 0.45f ? 1 : score < 0.7f ? 2 : score < 0.9f ? 3 : 4;
        static const char* const TITLES[5] = {"", "Victoire", "Belle victoire !", "Victoire \xC3\xA9" "clatante !", "Victoire l\xC3\xA9gendaire !"};
        const std::string sub = used ? trf("avec le pouvoir \xC2\xAB {} \xC2\xBB", tr(POWERS_NAMES[used - 1]))
                                     : beaten ? trf("contre {}", tr(beaten->name)) : std::string();
        const V2 top{w * 0.5f, h * 0.22f};
        switch (tier) {
        case 0:   // a burst from the bottom, short
            celebration.add(std::make_unique<Confetti>(Box{0, h * 0.5f, float(w), h * 0.5f}, rng, 70, 2.5f, false));
            break;
        case 1:
            celebration.add(std::make_unique<Confetti>(W, rng, 180, 4.0f, false));
            break;
        case 2:
            celebration.add(std::make_unique<Confetti>(W, rng, 300, 5.0f, false));
            celebration.add(std::make_unique<Confetti>(W, rng, 120, 5.0f, true));
            celebration.add(std::make_unique<Fireworks>(W, rng, 4, 4.5f));
            break;
        case 3:
            celebration.add(std::make_unique<Flash>(W));
            celebration.add(std::make_unique<LightRays>(top, w * 0.6f, 6.0f, hex(0xffd75a)));
            celebration.add(std::make_unique<Confetti>(W, rng, 420, 6.5f, true));
            celebration.add(std::make_unique<Fireworks>(W, rng, 11, 6.0f));
            break;
        default:
            celebration.add(std::make_unique<Flash>(W));
            celebration.add(std::make_unique<LightRays>(top, w * 0.9f, 8.5f, hex(0xffd75a), 20));
            celebration.add(std::make_unique<Glitter>(W, rng, 160, 8.5f));
            celebration.add(std::make_unique<Confetti>(W, rng, 380, 8.0f, true));
            celebration.add(std::make_unique<Confetti>(W, rng, 300, 8.0f, false));
            celebration.add(std::make_unique<Fireworks>(W, rng, 18, 8.0f));
            break;
        }
        if (tier >= 1) {
            auto b = std::make_unique<Banner>(tr(TITLES[tier]), tier >= 2 ? sub : std::string(), top, float(48 + 14 * tier) * s, w * 0.8f, hex(0xffd75a));
            b->dur = 2.5f + 1.2f * tier;
            celebration.add(std::move(b));
        }
    }
    // The thunder trial won (@@THUNDER): the grandest of all. The sky darkens, lightning
    // strikes again and again over the window, the flashes, blue-white rays, glitter.
    void thunder_celebrate() {
        const Box W{0, 0, float(w), float(h)};
        const V2 top{w * 0.5f, h * 0.22f};
        celebration.add(std::make_unique<Lightning>(W, rng, 10.0f));
        celebration.add(std::make_unique<LightRays>(top, w * 0.55f, 10.0f, hex(0x7fbfff), 10));
        celebration.add(std::make_unique<Glitter>(W, rng, 220, 10.0f));
        celebration.add(std::make_unique<Fireworks>(W, rng, 14, 9.0f));
        auto b = std::make_unique<Banner>(tr("L'armure du tonnerre !"), tr("Les IA les plus fortes sont dompt\xC3\xA9" "es"), top, 76 * s, w * 0.85f, hex(0xa8d8ff));
        b->dur = 9.0f;
        celebration.add(std::move(b));
    }
    // The campaign's: grander with the AI, the level, and a level or the campaign finished.
    void campaign_celebrate(const AiSpec* beaten) {
        const Box W{0, 0, float(w), float(h)};
        float power = beaten ? std::clamp((beaten->elo - 400) / 3200.0f, 0.0f, 1.0f) : 0.3f;
        std::string title, sub;
        {
            power += 0.09f * std::min(settings.camp_level, NB_CAMP_LEVELS - 1);
            if (game.camp_event == 1) { power += 0.5f; title = "Niveau termin\xC3\xA9 !"; sub = settings.thunder_won() ? "Tu gardes l'armure du tonnerre" : "Ton armure s'enrichit"; }
            if (game.camp_event == 2) { power = 2.0f; title = "Campagne termin\xC3\xA9" "e !"; sub = "Toutes les IA sont battues"; }
        }
        if (title.empty() && power > 0.75f) title = "Victoire !";
        const float k = std::clamp(power / 1.5f, 0.0f, 1.0f);
        celebration.add(std::make_unique<Confetti>(W, rng, int(110 + 420 * k), 4.0f + 3.5f * k, power > 0.55f));
        if (power > 0.4f) celebration.add(std::make_unique<Fireworks>(W, rng, 2 + int(12 * std::clamp((power - 0.4f) / 1.2f, 0.0f, 1.0f)), 4.0f + 2.5f * k));
        if (power > 1.0f) {
            celebration.add(std::make_unique<Flash>(W));
            celebration.add(std::make_unique<Confetti>(W, rng, 260, 8.0f, true));
        }
        if (power > 1.6f) celebration.add(std::make_unique<Fireworks>(W, rng, 10, 7.0f));
        if (!title.empty()) celebration.add(std::make_unique<Banner>(tr(title), tr(sub), V2{w * 0.5f, h * 0.22f}, (power > 1.0f ? 96 : 72) * s, w * 0.8f, hex(0xffd75a)));
    }
    // @@MEDALS ─ Every puzzle of a level solved (or a better medal): after the puzzle's own
    // confetti, the medal comes down over the board with a title, grander with the medal
    // (bronze: confetti; silver: + fireworks; gold: + rays, gold confetti, glitter, flash),
    // and the record's fanfare after the victory's.
    void level_celebrate(int medal, const std::string& level, int hints, bool first) {
        const Box W{0, 0, float(w), float(h)};
        const float at = std::max(0.0f, audio.length("win") - 0.4f);
        audio.play("record", 1.0f, at);
        const V2 top{w * 0.5f, h * 0.2f}, mc{w * 0.5f, h * 0.47f};
        const float dur = std::max(5.5f, audio.length("record") + 1.0f);
        auto later = [&](std::unique_ptr<Effect> e) { celebration.add(std::make_unique<Delayed>(at, std::move(e))); };
        if (medal >= 3) {
            later(std::make_unique<Flash>(W));
            later(std::make_unique<LightRays>(mc, w * 0.5f, dur, hex(0xffd75a), 16));
            later(std::make_unique<Glitter>(W, rng, 140, dur));
        }
        later(std::make_unique<Confetti>(W, rng, medal >= 2 ? 320 : 180, dur, medal >= 3));
        if (medal >= 2) later(std::make_unique<Fireworks>(W, rng, medal >= 3 ? 10 : 4, dur - 0.5f));
        later(std::make_unique<MedalShow>(mc, 70 * s, medal, dur));
        const std::string what = tr(MEDAL_NAMES[medal]);
        const std::string sub = trf("\xC2\xAB {} \xC2\xBB \xE2\x80\xA2 {} \xE2\x80\xA2 {}", tr(level), std::string(1, char(std::toupper(static_cast<unsigned char>(what[0])))) + what.substr(1),
                                    hints == 0 ? tr("sans indice") : hints == 1 ? tr("1 indice") : trf("{} indices", hints));
        auto b = std::make_unique<Banner>(tr(first ? "Niveau termin\xC3\xA9 !" : "Meilleure m\xC3\xA9" "daille !"), sub, top, 76 * s, w * 0.8f, hex(MEDAL_COLORS[medal]));
        b->dur = dur;
        later(std::move(b));
    }
    // A game from `start` between two players ("human" or AI ids).
    void launch(const Yolah& start, const std::string& black, const std::string& white, double seconds, bool keep_view = false) {
        leave_game();
        celebration.clear();   // the last win's celebration stops with the new game ("Suivant", "Rejouer"…)
        audio.clear();
        auto& g = game;
        g.match.reset(start);
        g.walls = g.puzzle_mode ? puzzle_walls(g.puzzle) : TargetRules{};
        g.match.walls = g.board.walls = walls_or_null(g.walls);
        g.board.reset();
        g.board.flipped = false;
        g.token++;
        g.analysed = 0;
        g.over = false;
        g.paused = false;
        g.pass_at = -1;
        g.move_scroll = 0;
        g.eval_shown = 0.5f;
        g.power_used[0] = g.power_used[1] = 0;
        g.power_aim = 0;
        g.power_pick = -1;
        g.frozen[0] = g.frozen[1] = 0;
        g.undo_floor = 0;
        g.shake_t0 = -10;
        g.forced_pass = false;
        g.turn_hint = g.turn_eval = false;
        g.hint_moves = g.eval_moves = g.human_moves = 0;
        g.undos = 0;
        g.power_free[0] = g.power_free[1] = 0;
        g.exploit = 0;
        g.exploit_pure = false;
        g.exploit_record = g.exploit_pure_record = false;
        g.exploit_parts.clear();
        g.thunder_event = false;
        g.intro = false;   // start_puzzle sets it (left set by a puzzle abandoned on its card, it would freeze the next game)
        // The analysis displays come from the setup screen ("Barre d'évaluation", "Indices"),
        // the variation on the board starts off; unless the game is played again ("Rejouer"):
        // then they stay as they were changed during the game.
        if (!keep_view) view = {settings.show_eval, settings.show_hint, false};
        const std::string who[2] = {black, white};
        for (int side : {BLACK, WHITE}) {
            Slot& sl = g.slot[side];
            sl = Slot{};
            sl.who = who[side];
            sl.spec = ai(who[side]);
            if (sl.spec && sl.spec->available) {
                // The player's settings in a game; a puzzle keeps the roster's AI.
                const json none = json::object();
                const json& opts = !g.puzzle_mode && !g.campaign && settings.ai_options.contains(sl.who) ? settings.ai_options[sl.who] : none;
                AiSpec eff = with_options(*sl.spec, opts);
                json cfg = game_config(eff, seconds);
                sl.elo = shown_elo(*sl.spec, opts);
                sl.random_moves = eff.random_moves - sl.spec->random_moves;
                sl.clocked = sl.spec->config.contains("microseconds");
                {   // more threads than its default count as more time (a parallel search: ~0.5 doubling per doubling)
                    const json& d = sl.spec->config;
                    // (its default capped as game_config caps the threads: a machine with fewer cores is not a handicap chosen)
                    const double t0 = std::min(d.contains("nb threads") && d["nb threads"].is_number() ? d["nb threads"].get<double>() : 1.0,
                                               double(std::max(1, hardware_threads() - 2)));
                    const double t1 = cfg.contains("nb threads") && cfg["nb threads"].is_number() ? cfg["nb threads"].get<double>() : t0;
                    sl.eff_seconds = seconds * eff.time_factor / sl.spec->time_factor * std::pow(std::max(1.0, t1) / std::max(1.0, t0), 0.5);
                }
                if (g.puzzle_mode && g.puzzle.goal != Puzzle::Points) {   // the solver plays for the puzzle's goal
                    cfg["goal"] = g.puzzle.goal == Puzzle::Collect ? "collect" : g.puzzle.goal == Puzzle::All ? "all" : g.puzzle.goal == Puzzle::Keys ? "keys" : "first";
                    cfg["targets"] = std::to_string(g.puzzle.targets);
                    cfg["only black"] = std::to_string(g.walls.only[BLACK]);
                    cfg["only white"] = std::to_string(g.walls.only[WHITE]);
                    cfg["order"] = std::vector<int>(g.walls.order, g.walls.order + 64);
                }
                sl.agent = std::make_unique<AiAgent>(cfg, eff.random_moves);
            }
            else
                sl.spec = nullptr;   // unknown or unavailable AI: a human plays it
        }
        // A human playing White only: White at the bottom.
        g.board.flipped = g.slot[WHITE].human() && !g.slot[BLACK].human();
        go(Scene::Game);
    }
    void leave_game() {
        for (auto& sl : game.slot)
            if (sl.agent) sl.agent->cancel();
        game.analyzer.stop();
        game.hint_job.reset();      // the puzzle's searches too (their destructors stop and join them)
        game.outcome_job.reset();
        game.hint_on = false;
    }
    void play_move(Move m) {
        auto& g = game;
        const int side = g.match.to_move();
        // Told once; not in a puzzle whose side is blocked from the start (the
        // puzzle is built that way, there is nothing to tell).
        const bool first_pass = m == Move::none() && !g.forced_pass && !g.match.has_passed(side) && !(g.puzzle_mode && reachable_free(g.match.start, side, g.match.walls) == 0);
        if (m != Move::none() && g.slot[side].human() && !g.slot[1 - side].human()) {   // the helps of this move (the Exploit)
            g.human_moves++;
            g.hint_moves += g.turn_hint;
            g.eval_moves += g.turn_eval;
        }
        if (g.slot[side].human()) g.turn_hint = g.turn_eval = false;   // (those seen during the AI's turn stay for the human's move)
        g.match.play(m);
        // How hard the square breaks: the player's strength (Elo 600 → 0, 2250 → 1; the human: 0.6).
        const Slot& sl = g.slot[side];
        float power = sl.human() ? 0.6f : std::clamp((sl.spec->elo - 600) / 3000.0f, 0.0f, 1.0f);
        g.board.on_move(m, side, time, fx, game_theme(), rng, power);
        if (m != Move::none()) {
            if (!mute_move) audio.play("move");
            float q = g.board.sq();
            V2 c = g.board.center(m.to_sq());
            fx.add(std::make_unique<FloatText>(c + V2{0, -q * 0.3f}, "+1", side == BLACK ? hex(0xb6c2d6) : hex(0xffffff), q * 0.32f));
            fx.add(std::make_unique<Ripple>(c, q * 0.35f, q * 0.62f, game_theme().accent));
        } else if (first_pass) {   // told once; then the other side plays on without waiting
            audio.play("pass");
            notify_at(strf("%s ne peuvent plus bouger : ils passent.", side_name(side)), g.board.area.center());
        }
        g.token++;
        g.move_scroll = 1e9f;   // scroll the move list to its end
    }
    void undo_move() {
        auto& g = game;
        if (g.match.history.size() <= g.undo_floor) return;   // nothing before a power is taken back
        for (auto& sl : g.slot)
            if (sl.agent) sl.agent->cancel();
        // Against an AI: back to the human's previous turn.
        bool any_human = g.slot[0].human() || g.slot[1].human();
        g.undos++;
        do {
            g.match.undo();
        } while (any_human && g.match.history.size() > g.undo_floor && !g.slot[g.match.to_move()].human());
        g.board.last = g.match.history.empty() ? Move::none() : g.match.history.back();
        g.board.anim = {};
        g.board.selected = -1;
        g.over = false;
        g.outcome_job.reset();
        g.streak = g.streak_from = g.settled = 0;
        g.short_of_targets = false;
        g.no_target_stop = false;
        g.no_target_checked = 0;
        g.hint_on = false;
        g.blocked_checked = 0;
        g.power_aim = 0;          // a power being aimed: its picked square was of the position undone
        g.power_pick = -1;
        g.pass_at = -1;
        g.exploit = 0;            // undone after the end: that end's Exploit, record and party are gone
        g.exploit_pure = false;
        g.exploit_record = g.exploit_pure_record = false;
        g.exploit_parts.clear();
        g.thunder_event = false;
        celebration.clear();
        g.token++;
    }
};
App* g_app = nullptr;
void start_lesson(App& a, int i);
int first_lesson_to_do(const App& a);
// @@MEDALS ─ A level's medal, once every puzzle of it is solved (0 before), from the hints
// asked (until each puzzle was first solved, summed over the level): gold with
// none, silver with at most one hint for every two puzzles, bronze beyond.
int level_medal(const App& a, const Level& l, int* hints_out = nullptr);
void start_puzzle(App& a, const Puzzle& p, const std::string& level, int pos, bool from_editor, const std::string& player_ai = "",
                  const std::string& opponent_ai = "");
void draw_image_background(App& a, const std::string& file, uint8_t dim = 70, bool vignette = true, const Theme* th = nullptr);
std::string goal_text(const App& a, const Puzzle& p);
std::string auto_goal_text(const App& a, const Puzzle& p);

// Drawn behind every scene: the theme's gradient, a vignette, faint shapes.
// th: the board theme whose scenery is drawn (default: the player's).
void draw_background(App& a, bool decorated = true, const Theme* th = nullptr) {
    const Theme& t = th ? *th : a.theme();
    if (SDL_Texture* tex = scenery_texture(t.bg_image)) {   // a scenery: its picture, its stars
        float tw, th;
        SDL_GetTextureSize(tex, &tw, &th);
        float k = std::max(a.w / tw, a.h / th);
        SDL_FRect dst{(a.w - tw * k) / 2, (a.h - th * k) / 2, tw * k, th * k};
        SDL_RenderTexture(a.renderer, tex, nullptr, &dst);
        if (t.stars) draw_star_field({0, 0, float(a.w), float(a.h)}, a.time, a.s);
        if (t.embers) draw_embers({0, 0, float(a.w), float(a.h)}, a.time, a.s);
        if (t.petals) draw_petals({0, 0, float(a.w), float(a.h)}, a.time, a.s);
        if (t.smoke) draw_smoke({0, 0, float(a.w), float(a.h)}, a.time, a.s);
        if (t.aurora) draw_aurora({0, 0, float(a.w), float(a.h)}, a.time, a.s);
        if (t.cranes) draw_cranes({0, 0, float(a.w), float(a.h)}, a.time, a.s);
        if (t.snow) draw_snow({0, 0, float(a.w), float(a.h)}, a.time, a.s);
        if (t.motes) draw_motes({0, 0, float(a.w), float(a.h)}, a.time, a.s);
        draw::vignette({0, 0, float(a.w), float(a.h)}, a.s, 60);
        return;
    }
    draw::gradient_rect({0, 0, float(a.w), float(a.h)}, t.bg_top, t.bg_bottom);
    if (decorated) {
        for (int i = 0; i < 5; i++) {
            float x = a.w * (0.12f + 0.2f * i) + std::sin(float(a.time) * 0.11f + i) * 40 * a.s;
            float y = a.h * (0.3f + 0.35f * ((i * 37) % 3) / 2.0f) + std::cos(float(a.time) * 0.09f + i * 2) * 30 * a.s;
            draw::circle({x, y}, 260 * a.s, with_alpha(t.accent, 0.035f), with_alpha(t.accent, 0), 0);
        }
    }
    draw::vignette({0, 0, float(a.w), float(a.h)}, a.s, 80);
}

void draw_title(App& a, const std::string& title, const std::string& subtitle = "") {
    float s = a.s;
    a.text.draw_shadowed(Font::Title, 44 * s, title, {60 * s, 34 * s}, pal::text, Align::Left, hex(0x000000, 120), 3 * s);
    if (!subtitle.empty())   // light text with a dark shadow: readable on the light backgrounds too (Origami)
        a.text.draw_shadowed(Font::Regular, 18 * s, subtitle, {62 * s, 92 * s}, hex(0xdfe5ee), Align::Left, hex(0x000000, 170), 2 * s);
}
bool back_button(App& a) {
    float s = a.s;
    return a.ui.button("back", {a.w - 200 * s, 40 * s, 150 * s, 50 * s}, "\xE2\x86\x90  Retour", Style::Ghost) || a.in.key(SDLK_ESCAPE);
}

// ─── @@COURSE (continued): the animations and the window ──────────────────
namespace course {

// ── shared drawing helpers ──
const Rgba C_BLACK = hex(0x7aa2ff), C_WHITE = hex(0xffb35c), C_GOOD = pal::good, C_BAD = pal::bad;

Box mini_sq(Box b, int s) {
    float q = b.w / 8;
    return {b.x + sq_file(s) * q, b.y + (7 - sq_rank(s)) * q, q, q};
}
V2 mini_c(Box b, int s) { return mini_sq(b, s).center(); }

// A small board: squares, holes, the pieces (black and white stones).
void mini_board(Box b, uint64_t black, uint64_t white, uint64_t holes, float alpha = 1) {
    float q = b.w / 8;
    draw::round_box(b.inset(-4), 6, with_alpha(hex(0x0b0f16), alpha));
    for (int s = 0; s < 64; s++) {
        Box r = mini_sq(b, s);
        bool dark = (sq_file(s) + sq_rank(s)) % 2 == 0;
        draw::rect(r, with_alpha(dark ? hex(0x2a3445) : hex(0x364257), alpha));
        if (holes >> s & 1) {   // a hole: a dark square pit (the pieces are discs)
            draw::round_box(r.inset(q * 0.06f), q * 0.12f, with_alpha(hex(0x020305), alpha), with_alpha(hex(0x10141c), alpha));
            draw::round_frame(r.inset(q * 0.06f), q * 0.12f, 1, with_alpha(hex(0x000000), alpha));
        }
    }
    for (int s = 0; s < 64; s++) {
        V2 c = mini_c(b, s);
        if (black >> s & 1) {
            draw::circle(c, q * 0.36f, with_alpha(hex(0x5a6272), alpha), with_alpha(hex(0x16191f), alpha));
            draw::ring(c, q * 0.36f, 1.5f, with_alpha(hex(0xaab3c3), alpha * 0.7f));
        } else if (white >> s & 1) {
            draw::circle(c, q * 0.36f, with_alpha(hex(0xffffff), alpha), with_alpha(hex(0xc9c2b4), alpha));
            draw::ring(c, q * 0.36f, 1.2f, with_alpha(hex(0x6b6455), alpha * 0.6f));
        }
    }
}
void mini_board(Box b, const Yolah& y, float alpha = 1) { mini_board(b, y.bitboard(BLACK), y.bitboard(WHITE), y.empty_bitboard(), alpha); }

std::vector<Move> legal(const Yolah& y) {
    Yolah::MoveList ml;
    y.moves(ml);
    std::vector<Move> v;
    for (size_t i = 0; i < ml.size(); i++)
        if (ml[i] != Move::none()) v.push_back(ml[i]);
    return v;
}

// A position from a game of random moves (deterministic): the first one, at
// `plies` plies or later, whose side to move has between lo and hi moves.
Yolah sample_position(uint32_t seed, int plies, int lo, int hi) {
    for (uint32_t k = 0; k < 2000; k++) {
        std::mt19937 rng(seed + k * 7919);
        Yolah y;
        for (int i = 0; !y.game_over(); i++) {
            auto mv = legal(y);
            int n = int(mv.size());
            if (i >= plies && n >= lo && n <= hi) return y;
            if (mv.empty()) { y.play(Move::none()); continue; }
            y.play(mv[rng() % mv.size()]);
        }
    }
    return Yolah();
}

// Plays random moves to the end; the result for `player`: its points minus the other's.
float playout(Yolah y, uint8_t player, std::mt19937& rng, std::vector<Move>* trace = nullptr) {
    while (!y.game_over()) {
        auto mv = legal(y);
        Move m = mv.empty() ? Move::none() : mv[rng() % mv.size()];
        if (trace) trace->push_back(m);
        y.play(m);
    }
    return float(y.score(player));
}

float phase(float t, float a, float b) { return clamp01((t - a) / (b - a)); }
float smooth(float x) { x = clamp01(x); return x * x * (3 - 2 * x); }

void label(App& a, const std::string& s, V2 p, Rgba c, float size = 14, Font f = Font::Regular, Align al = Align::Left) {
    a.text.draw(f, size * a.s, s, p, c, al);
}
// The coordinates of a small board: the letters of the files under it, the ranks on its left.
void coords(App& a, Box b, float alpha = 1) {
    const float q = b.w / 8, size = std::clamp(q / a.s * 0.36f, 9.0f, 12.0f);
    for (int i = 0; i < 8; i++) {
        label(a, std::string(1, char('a' + i)), {b.x + (i + 0.5f) * q, b.bottom() + 5 * a.s}, with_alpha(pal::dim, alpha), size, Font::Regular, Align::Center);
        label(a, std::string(1, char('8' - i)), {b.x - 13 * a.s, b.y + (i + 0.5f) * q - size * 0.65f * a.s}, with_alpha(pal::dim, alpha), size, Font::Regular, Align::Center);
    }
}
// The steps of the animation being drawn: the start of each (the first is 0), and the period.
void steps(App& a, std::vector<float> at, float period) { a.course_steps = {std::move(at), period}; }
// A caption box in the corner of an animation (the step being shown).
void step_title(App& a, Box b, const std::string& s, float alpha = 1) {
    float fs = 15 * a.s, w = a.text.width(Font::Bold, fs, s) + 24 * a.s;
    Box r{b.x + 12 * a.s, b.y + 10 * a.s, w, 28 * a.s};
    draw::round_box(r, 14 * a.s, with_alpha(hex(0x0b0f16), 0.85f * alpha));
    draw::round_frame(r, 14 * a.s, 1, with_alpha(pal::accent, 0.6f * alpha));
    a.text.draw(Font::Bold, fs, s, {r.x + 12 * a.s, r.y + 5 * a.s}, with_alpha(pal::text, alpha));
}
void node_disc(App& a, V2 c, float r, Rgba fill, Rgba rim, const std::string& txt, float fs = 14) {
    draw::circle(c, r, shade(fill, 0.15f), shade(fill, -0.15f));
    draw::ring(c, r, 2 * a.s, rim);
    if (!txt.empty()) a.text.draw(Font::Bold, fs * a.s, txt, {c.x, c.y - a.text.line_height(Font::Bold, fs * a.s) * 0.45f}, hex(0x0b0f16), Align::Center);
}
void move_arrow(Box bd, Move m, Rgba c, float w = 0.11f) {
    V2 p = mini_c(bd, m.from_sq()), q = mini_c(bd, m.to_sq());
    draw::arrow(p, q - normalized(q - p) * (bd.w / 8 * 0.25f), bd.w / 8 * w, c);
}
// A labelled box (diagrams).
void card(App& a, Box r, const std::string& title, const std::string& sub, Rgba col, float glow = 0) {
    if (glow > 0) draw::shadow(r, 10 * a.s, 18 * a.s, with_alpha(col, 0.5f * glow));
    draw::round_box(r, 10 * a.s, hex(0x1d2532), hex(0x141a24));
    draw::round_frame(r, 10 * a.s, 1.5f * a.s, with_alpha(col, 0.5f + 0.5f * glow));
    a.text.draw(Font::Bold, 15 * a.s, title, {r.center().x, r.y + 8 * a.s}, pal::text, Align::Center);
    if (!sub.empty()) a.text.paragraph(Font::Regular, 12 * a.s, sub, {r.x + 8 * a.s, r.y + 30 * a.s, r.w - 16 * a.s, r.h - 32 * a.s}, pal::dim, 1.2f, Align::Center);
}
// A dot travelling along a segment (data flowing in a diagram).
void flow(V2 p, V2 q, float t, Rgba c, float r, int n = 3) {
    for (int i = 0; i < n; i++) {
        float u = std::fmod(t + i / float(n), 1.0f);
        draw::circle(p + (q - p) * u, r, with_alpha(c, std::sin(u * 3.14159f)));
    }
}

// ── 1. random: the moves, a draw, the move ──
void anim_random(App& a, Box b, float t) {
    static Yolah y0 = sample_position(11, 12, 8, 16);
    const float P = 7;
    int loop = int(t / P);
    t = std::fmod(t, P);
    steps(a, {0, 1.5f, 3, 5}, P);
    auto mv = legal(y0);
    const float side = std::min(b.h - 72 * a.s, b.w * 0.45f);
    Box bd{b.x + 34 * a.s, b.y + 48 * a.s, side, side};
    int pick = int((loop * 7919u + 3) % mv.size());
    Yolah y = y0;
    if (t > 5.0f) y.play(mv[pick]);
    mini_board(bd, y);
    coords(a, bd);
    float q = bd.w / 8;
    const bool black = y0.current_player() == BLACK;
    // the draw: the moves go by, slower and slower, down to the chosen one
    const float u = phase(t, 3.0f, 4.6f);
    const int shown = u >= 1 ? pick : int((loop * 7919u + 3 + int(40 * (1 - (1 - u) * (1 - u)))) % mv.size());
    if (t < 1.5f) {
        step_title(a, b, "1. Nos pi\xC3\xA8" "ces");
        uint64_t mine = y0.bitboard(y0.current_player());
        for (int s = 0; s < 64; s++)
            if (mine >> s & 1) draw::ring(mini_c(bd, s), q * 0.45f, 3 * a.s, with_alpha(pal::accent, 0.5f + 0.5f * std::sin(t * 6)));
    } else if (t < 3.0f) {
        step_title(a, b, strf("2. Les coups possibles : %zu", mv.size()));
        float k = phase(t, 1.5f, 2.2f);
        for (size_t i = 0; i < mv.size(); i++) move_arrow(bd, mv[i], with_alpha(pal::accent2, 0.55f * k), 0.06f);
    } else if (t < 5.0f) {
        step_title(a, b, "3. Tirage au sort");
        for (size_t i = 0; i < mv.size(); i++) move_arrow(bd, mv[i], with_alpha(pal::accent2, 0.18f), 0.05f);
        move_arrow(bd, mv[shown], u >= 1 ? pal::accent : with_alpha(pal::accent2, 0.9f), 0.13f);
    } else {
        step_title(a, b, "4. Nous le jouons : +1 point");
        draw::ring(mini_c(bd, mv[pick].to_sq()), q * 0.45f, 3 * a.s, pal::accent);
    }
    // Right: the pseudo-random choice, as numbers.
    float x = bd.right() + 40 * a.s, yy = bd.y + 10 * a.s;
    label(a, black ? "Aux Noirs de jouer" : "Aux Blancs de jouer", {x, yy}, pal::dim, 15);
    yy += 30 * a.s;
    label(a, strf("coups = %zu coups l\xC3\xA9gaux", mv.size()), {x, yy}, pal::text, 15, Font::Mono);
    yy += 26 * a.s;
    if (t >= 3.0f) {
        label(a, strf("i = hasard() mod %zu = %d", mv.size(), shown), {x, yy}, pal::text, 15, Font::Mono);
        yy += 26 * a.s;
        label(a, tr("jouer coups[i] = ") + sq_name(mv[shown].from_sq()) + "\xE2\x86\x92" + sq_name(mv[shown].to_sq()), {x, yy}, u >= 1 ? pal::accent : pal::accent2, 15, Font::Mono);
    }
}

// ── 2. Monte Carlo: random playouts after each move, the averages ──
struct McData {
    Yolah pos;
    std::vector<Move> moves;
    std::vector<std::vector<float>> results;   // [move][playout]
    std::vector<std::vector<Move>> shown;      // the first playout of the first moves, move by move
};
const McData& mc_data() {
    static McData d = [] {
        McData d;
        // A position whose moves differ: the best average ahead, the worst behind.
        for (uint32_t seed = 5; seed < 200; seed++) {
            d = McData{};
            d.pos = sample_position(seed, 14, 4, 6);
            d.moves = legal(d.pos);
            if (d.moves.size() > 6) d.moves.resize(6);
            std::mt19937 rng(42);
            uint8_t me = d.pos.current_player();
            d.results.assign(d.moves.size(), {});
            for (int r = 0; r < 120; r++)
                for (size_t i = 0; i < d.moves.size(); i++) {
                    Yolah y = d.pos;
                    y.play(d.moves[i]);
                    std::vector<Move> tr;
                    d.results[i].push_back(playout(y, me, rng, r == 0 && i < 3 ? &tr : nullptr));
                    if (r == 0 && i < 3) d.shown.push_back(tr);
                }
            float lo = 1e9f, hi = -1e9f;
            for (auto& v : d.results) {
                float m = 0;
                for (float x : v) m += x;
                m /= v.size();
                lo = std::min(lo, m), hi = std::max(hi, m);
            }
            if (d.moves.size() >= 4 && hi > 1.5f && lo < -1.5f) break;
        }
        return d;
    }();
    return d;
}
void anim_monte_carlo(App& a, Box b, float t) {
    const McData& d = mc_data();
    const float SLOW = 3.2f, T0 = 1.2f, T1 = T0 + 3 * SLOW, T2 = T1 + 5.0f, P = T2 + 3.0f;
    t = std::fmod(t, P);
    float side = std::min(b.h - 40 * a.s, b.w * 0.42f);
    Box bd{b.x + 34 * a.s, b.y + 46 * a.s, side - 28 * a.s, side - 28 * a.s};
    const size_t n = d.moves.size();
    // the steps: each move of the playouts shown, then their result
    std::vector<float> at{0};
    for (int k = 0; k < 3; k++) {
        const size_t len = d.shown[k].size();
        for (size_t i = 0; i < len; i++) at.push_back(T0 + (k + 0.75f * i / len) * SLOW);
        at.push_back(T0 + (k + 0.755f) * SLOW);
    }
    at.push_back(T1);
    at.push_back(T2);
    steps(a, at, P);
    // how many playouts of each move are counted at time t
    std::vector<int> counted(n, 0);
    Yolah shown = d.pos;
    std::string title;
    if (t < T0) {
        title = strf("Position : %zu coups possibles", n);
    } else if (t < T1) {
        int k = int((t - T0) / SLOW);
        float u = std::fmod(t - T0, SLOW) / SLOW;
        title = strf("Partie au hasard n\xC2\xB0%d apr\xC3\xA8s le coup %d", k + 1, k + 1);
        for (int i = 0; i < k; i++) counted[i] = 1;
        shown.play(d.moves[k]);
        const auto& tr = d.shown[k];
        int m = int(std::min(1.0f, u / 0.75f) * tr.size());
        for (int i = 0; i < m; i++) shown.play(tr[i]);
        if (u > 0.78f) counted[k] = 1;
        if (u > 0.78f) {
            float r = d.results[k][0];
            label(a, r > 0 ? strf("gagn\xC3\xA9" "e de %d points", int(r)) : r < 0 ? strf("perdue de %d points", int(-r)) : std::string("nulle"),
                  {bd.center().x, bd.bottom() + 20 * a.s}, r > 0 ? pal::good : r < 0 ? pal::bad : pal::dim, 15, Font::Bold, Align::Center);
        }
    } else if (t < T2) {
        float u = smooth(phase(t, T1, T2));
        title = "Et ainsi de suite, des milliers de fois...";
        for (size_t i = 0; i < n; i++) counted[i] = std::max(i < 3 ? 1 : 0, int(u * d.results[i].size()));
    } else {
        title = "Nous jouons le coup au meilleur \xC3\xA9" "cart de points moyen";
        for (size_t i = 0; i < n; i++) counted[i] = int(d.results[i].size());
    }
    step_title(a, b, title);
    mini_board(bd, shown);
    coords(a, bd);
    // bars
    float x = bd.right() + 36 * a.s, w = b.right() - x - 30 * a.s, rh = std::min(44 * a.s, (b.h - 70 * a.s) / n);
    int best = 0;
    std::vector<float> avg(n, 0);
    float M = 1;   // the scale of the bars: the largest |average| at the end
    for (size_t i = 0; i < n; i++) {
        float s = 0;
        for (float r : d.results[i]) s += r;
        M = std::max(M, std::abs(s / d.results[i].size()) * 1.3f);
    }
    for (size_t i = 0; i < n; i++) {
        float s = 0;
        for (int k = 0; k < counted[i]; k++) s += d.results[i][k];
        avg[i] = counted[i] ? s / counted[i] : 0;
        if (avg[i] > avg[best]) best = int(i);
    }
    bool final_ = t >= T2;
    for (size_t i = 0; i < n; i++) {
        float y = b.y + 56 * a.s + i * rh;
        Rgba col = final_ && int(i) == best ? pal::accent : pal::accent2;
        label(a, strf("coup %zu  ", i + 1) + sq_name(d.moves[i].from_sq()) + "\xE2\x86\x92" + sq_name(d.moves[i].to_sq()), {x, y}, pal::text, 14, Font::Mono);
        Box bar{x + 150 * a.s, y + 2 * a.s, w - 300 * a.s, 16 * a.s};
        draw::round_box(bar, 8 * a.s, hex(0xffffff, 20));
        float mid = bar.x + bar.w / 2, len = bar.w / 2 * std::clamp(avg[i] / M, -1.0f, 1.0f);
        draw::rect({mid - 1, bar.y - 3 * a.s, 2, bar.h + 6 * a.s}, hex(0xffffff, 90));
        if (counted[i]) draw::round_box({std::min(mid, mid + len), bar.y, std::abs(len), bar.h}, 6 * a.s, shade(avg[i] >= 0 ? col : pal::bad, -0.2f), avg[i] >= 0 ? col : pal::bad);
        label(a, counted[i] ? strf("%+5.1f pts (%d)", avg[i], counted[i]) : "  \xE2\x80\x94", {bar.right() + 10 * a.s, y}, pal::dim, 14, Font::Mono);
        if (t < T0 + 3 * SLOW || final_) {
            if (final_ && int(i) == best) move_arrow(bd, d.moves[i], pal::accent, 0.13f);
            else if (t < T0) move_arrow(bd, d.moves[i], with_alpha(pal::accent2, 0.6f), 0.07f);
        }
    }
}

// ── trees (minimax, alpha-beta, MCTS) ──
struct TNode {
    int parent = -1, depth = 0, leaf = 0;   // leaf: its value (minimax trees)
    std::vector<int> kids;
    V2 p;
};
// The minimax tree of the course: MAX root, 3 MIN nodes, 2 MAX nodes each, 2 leaves each.
std::vector<TNode> mm_tree() {
    static const int L[12] = {3, 5, 6, 9, 1, 2, 4, 8, 7, 4, 8, 6};
    std::vector<TNode> t(1);
    int li = 0;
    for (int i = 0; i < 3; i++) {
        int c = int(t.size()); t.push_back({0, 1}); t[0].kids.push_back(c);
        for (int j = 0; j < 2; j++) {
            int g = int(t.size()); t.push_back({c, 2}); t[c].kids.push_back(g);
            for (int k = 0; k < 2; k++) {
                int l = int(t.size()); t.push_back({g, 3, L[li++]}); t[g].kids.push_back(l);
            }
        }
    }
    return t;
}
void layout_tree(std::vector<TNode>& t, Box b, int depth_max) {
    // leaves evenly spaced, parents above the middle of their children
    std::function<float(int, float&)> place = [&](int n, float& x) -> float {
        float y = b.y + b.h * (t[n].depth + 0.5f) / (depth_max + 1);
        if (t[n].kids.empty()) { t[n].p = {x, y}; x += 1; return t[n].p.x; }
        float lo = 1e9f, hi = -1e9f;
        for (int k : t[n].kids) { float c = place(k, x); lo = std::min(lo, c); hi = std::max(hi, c); }
        t[n].p = {(lo + hi) / 2, y};
        return t[n].p.x;
    };
    float x = 0;
    place(0, x);
    float n = x;
    for (auto& nd : t) nd.p.x = b.x + b.w * (nd.p.x + 0.5f) / n;
}
int mm_value(const std::vector<TNode>& t, int n) {
    if (t[n].kids.empty()) return t[n].leaf;
    int v = t[n].depth % 2 == 0 ? -99 : 99;
    for (int k : t[n].kids) v = t[n].depth % 2 == 0 ? std::max(v, mm_value(t, k)) : std::min(v, mm_value(t, k));
    return v;
}
void level_labels(App& a, Box b, const std::vector<TNode>& t, int depth_max) {
    const char* names[4] = {"MAX (nous)", "MIN (l'adversaire)", "MAX (nous)", "feuilles : h(position)"};
    for (int d = 0; d <= depth_max; d++) {
        float y = b.y + b.h * (d + 0.5f) / (depth_max + 1);
        label(a, names[std::min(d, 3)], {b.x + 8 * a.s, y - 8 * a.s}, d % 2 == 0 ? C_BLACK : C_WHITE, 13, Font::Bold);
    }
}

void anim_minimax(App& a, Box b, float t) {
    auto tr = mm_tree();
    Box area{b.x + 150 * a.s, b.y + 40 * a.s, b.w - 170 * a.s, b.h - 50 * a.s};
    layout_tree(tr, area, 3);
    level_labels(a, {b.x, area.y, area.w, area.h}, tr, 3);
    // the order in which the values appear: level 2, then 1, then the root
    std::vector<int> order;
    for (int d = 2; d >= 0; d--)
        for (size_t i = 0; i < tr.size(); i++) if (tr[i].depth == d) order.push_back(int(i));
    const float T0 = 1.5f, STEP = 0.7f, P = T0 + order.size() * STEP + 4.0f;
    t = std::fmod(t, P);
    std::vector<float> at{0};
    for (size_t k = 0; k <= order.size(); k++) at.push_back(T0 + k * STEP);
    steps(a, at, P);
    std::vector<float> shown(tr.size(), 0);
    for (size_t i = 0; i < tr.size(); i++) if (tr[i].kids.empty()) shown[i] = phase(t, 0, T0);
    for (size_t k = 0; k < order.size(); k++) shown[order[k]] = phase(t, T0 + k * STEP, T0 + k * STEP + 0.3f);
    bool done = t > T0 + order.size() * STEP;
    step_title(a, b, t < T0 ? "Les feuilles sont \xC3\xA9valu\xC3\xA9" "es par l'heuristique" : !done ? "Nous remontons : MAX prend le plus grand, MIN le plus petit" : "Valeur de la racine : 7, nous jouons le troisi\xC3\xA8me coup");
    // the best path once done
    std::vector<bool> best(tr.size(), false);
    if (done) {
        int n = 0;
        best[0] = true;
        while (!tr[n].kids.empty()) {
            int v = mm_value(tr, n), nxt = tr[n].kids[0];
            for (int k : tr[n].kids) if (mm_value(tr, k) == v) { nxt = k; break; }
            n = nxt;
            best[n] = true;
        }
    }
    for (size_t i = 1; i < tr.size(); i++) {
        bool on = best[i] && best[tr[i].parent];
        draw::line(tr[tr[i].parent].p, tr[i].p, (on ? 4 : 2) * a.s, on ? pal::accent : hex(0x5c6878));
    }
    for (size_t i = 0; i < tr.size(); i++) {
        bool leaf = tr[i].kids.empty();
        Rgba fill = leaf ? hex(0x9aa6b6) : tr[i].depth % 2 == 0 ? C_BLACK : C_WHITE;
        float r = (leaf ? 15 : 19) * a.s;
        std::string txt = shown[i] > 0.5f ? std::to_string(leaf ? tr[i].leaf : mm_value(tr, int(i))) : "?";
        if (shown[i] > 0 && shown[i] < 1) draw::circle(tr[i].p, r * (1 + 0.6f * (1 - shown[i])), with_alpha(pal::accent, 0.4f * (1 - shown[i])));
        node_disc(a, tr[i].p, r, best[i] ? pal::accent : fill, hex(0x0b0f16), txt, leaf ? 13 : 15);
    }
}

// Alpha-beta on the same tree: the trace of the search, played back.
struct AbEvent { int node; int alpha, beta; int value; bool cut; };
void ab_trace(const std::vector<TNode>& t, int n, int alpha, int beta, std::vector<AbEvent>& ev, std::vector<int>& val, std::vector<int>& pruned_by) {
    ev.push_back({n, alpha, beta, 0, false});
    if (t[n].kids.empty()) { val[n] = t[n].leaf; ev.push_back({n, alpha, beta, val[n], false}); return; }
    bool mx = t[n].depth % 2 == 0;
    int v = mx ? -99 : 99;
    for (size_t i = 0; i < t[n].kids.size(); i++) {
        int k = t[n].kids[i];
        ab_trace(t, k, alpha, beta, ev, val, pruned_by);
        v = mx ? std::max(v, val[k]) : std::min(v, val[k]);
        if (mx) alpha = std::max(alpha, v); else beta = std::min(beta, v);
        if (alpha >= beta) {
            for (size_t j = i + 1; j < t[n].kids.size(); j++) pruned_by[t[n].kids[j]] = int(ev.size());
            val[n] = v;
            ev.push_back({n, alpha, beta, v, true});
            return;
        }
    }
    val[n] = v;
    ev.push_back({n, alpha, beta, v, false});
}
void anim_alphabeta(App& a, Box b, float t) {
    auto tr = mm_tree();
    Box area{b.x + 150 * a.s, b.y + 44 * a.s, b.w - 170 * a.s, b.h - 54 * a.s};
    layout_tree(tr, area, 3);
    level_labels(a, {b.x, area.y, area.w, area.h}, tr, 3);
    std::vector<AbEvent> ev;
    std::vector<int> val(tr.size(), 0), pruned_by(tr.size(), -1);
    ab_trace(tr, 0, -99, 99, ev, val, pruned_by);
    const float STEP = 0.55f, P = ev.size() * STEP + 4.5f;
    t = std::fmod(t, P);
    std::vector<float> at;
    for (size_t k = 0; k <= ev.size(); k++) at.push_back(k * STEP);
    steps(a, at, P);
    int cur = std::min(int(t / STEP), int(ev.size()) - 1);
    bool done = t > ev.size() * STEP;
    // 0 unseen, 1 entered, 2 valued (its last event, the value, is reached)
    std::vector<int> state(tr.size(), 0), first(tr.size(), -1), last(tr.size(), -1);
    std::vector<bool> cut_node(tr.size(), false);
    for (size_t i = 0; i < ev.size(); i++) {
        if (first[ev[i].node] < 0) first[ev[i].node] = int(i);
        last[ev[i].node] = int(i);
        if (ev[i].cut && int(i) <= cur) cut_node[ev[i].node] = true;
    }
    for (size_t n = 0; n < tr.size(); n++) state[n] = last[n] >= 0 && cur >= last[n] ? 2 : first[n] >= 0 && cur >= first[n] ? 1 : 0;
    auto pruned = [&](int n) {   // n or an ancestor is cut off at this time
        for (int m = n; m >= 0; m = tr[m].parent) if (pruned_by[m] >= 0 && cur >= pruned_by[m]) return true;
        return false;
    };
    int leaves = 0;
    for (size_t n = 0; n < tr.size(); n++) if (tr[n].kids.empty() && state[n] == 2) leaves++;
    const AbEvent& e = ev[cur];
    step_title(a, b, done ? strf("Valeur 7 comme minimax, avec %d feuilles sur 12", leaves)
                          : e.cut ? "Coupure : la suite ne peut plus changer le choix"
                                  : strf("Fen\xC3\xAAtre [\xCE\xB1, \xCE\xB2] = [%s, %s]", e.alpha <= -99 ? "\xE2\x88\x92\xE2\x88\x9E" : std::to_string(e.alpha).c_str(),
                                         e.beta >= 99 ? "+\xE2\x88\x9E" : std::to_string(e.beta).c_str()));
    for (size_t i = 1; i < tr.size(); i++) {
        bool pr = pruned(int(i));
        draw::line(tr[tr[i].parent].p, tr[i].p, 2 * a.s, pr ? hex(0x5c6878, 70) : state[i] ? hex(0xb8c2d0) : hex(0x5c6878));
        if (pr && pruned_by[i] >= 0) {   // scissors mark on the cut edge
            V2 m = (tr[tr[i].parent].p + tr[i].p) * 0.5f;
            draw::line(m + V2{-8 * a.s, -8 * a.s}, m + V2{8 * a.s, 8 * a.s}, 3 * a.s, C_BAD);
            draw::line(m + V2{-8 * a.s, 8 * a.s}, m + V2{8 * a.s, -8 * a.s}, 3 * a.s, C_BAD);
        }
    }
    for (size_t i = 0; i < tr.size(); i++) {
        bool leaf = tr[i].kids.empty(), pr = pruned(int(i));
        Rgba fill = leaf ? hex(0x9aa6b6) : tr[i].depth % 2 == 0 ? C_BLACK : C_WHITE;
        if (pr || state[i] == 0) fill = mix(hex(0x121822), fill, pr ? 0.25f : 0.45f);   // opaque: the edges stay behind
        float r = (leaf ? 15 : 19) * a.s;
        std::string txt = pr ? "" : state[i] == 2 ? (cut_node[i] ? (tr[i].depth % 2 == 0 ? "\xE2\x89\xA5" : "\xE2\x89\xA4") : "") + std::to_string(val[i]) : "";
        if (int(i) == e.node && !done) draw::circle(tr[i].p, r * 1.5f, with_alpha(pal::accent, 0.35f));
        node_disc(a, tr[i].p, r, fill, int(i) == e.node && !done ? pal::accent : hex(0x0b0f16), txt, 13);
        if (int(i) == e.node && !done && !leaf) {
            std::string w = strf("[%s, %s]", e.alpha <= -99 ? "-\xE2\x88\x9E" : std::to_string(e.alpha).c_str(), e.beta >= 99 ? "+\xE2\x88\x9E" : std::to_string(e.beta).c_str());
            label(a, w, tr[i].p + V2{r + 6 * a.s, -r - 6 * a.s}, pal::accent, 13, Font::Mono);
        }
    }
    label(a, strf("feuilles \xC3\xA9valu\xC3\xA9" "es : %d / 12", leaves), {b.right() - 220 * a.s, b.y + 14 * a.s}, pal::dim, 14, Font::Mono);
}

// ── MCTS: the four phases, iteration by iteration, with UCT at the root ──
struct MctsIter {
    std::vector<int> path;              // node ids from the root
    int added = -1;                     // node created by the expansion
    float result = 0;                   // the random playout, for the root player
    std::vector<float> W, N;            // after the iteration
    std::vector<float> uct;             // UCT score of the root's children at the selection
    int created = 0;                    // number of nodes after the iteration
};
struct MctsData {
    std::vector<TNode> tree;            // 1 + 3 + 9 nodes, in creation order
    std::vector<int> slot;              // the fixed place of each node (0..12) in the full tree
    std::vector<MctsIter> it;
};
const MctsData& mcts_data() {
    static MctsData d = [] {
        MctsData d;
        const float P[3][3] = {{0.6f, 0.3f, 0.5f}, {0.8f, 0.7f, 0.75f}, {0.2f, 0.5f, 0.4f}};   // hidden win chances (root player)
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> U(0, 1);
        struct N_ { int parent, slot, depth; std::vector<int> kids; float W = 0, N = 0; };
        std::vector<N_> n = {{-1, 0, 0, {}}};
        const float C = 1.2f;
        for (int iter = 0; iter < 22; iter++) {
            MctsIter I;
            int cur = 0;
            I.path.push_back(0);
            // UCT of the root's children (when all exist)
            while (true) {
                N_& nd = n[cur];
                int maxk = 3;
                if (nd.depth < 2 && int(nd.kids.size()) < maxk) {   // expansion
                    int k = int(nd.kids.size());
                    int id = int(n.size());
                    n.push_back({cur, nd.depth == 0 ? 1 + k : 4 + 3 * (n[cur].slot - 1) + k, nd.depth + 1, {}});
                    n[cur].kids.push_back(id);
                    I.added = id;
                    I.path.push_back(id);
                    cur = id;
                    break;
                }
                if (nd.kids.empty()) break;   // a leaf of the tree (depth 2)
                int best = nd.kids[0];
                float bv = -1e9f;
                std::vector<float> scores;
                for (int k : nd.kids) {
                    float q = n[k].W / n[k].N;
                    if (nd.depth == 1) q = 1 - q;   // the opponent maximises his own chances
                    float v = q + C * std::sqrt(std::log(nd.N) / n[k].N);
                    scores.push_back(v);
                    if (v > bv) { bv = v; best = k; }
                }
                if (cur == 0) I.uct = scores;
                cur = best;
                I.path.push_back(cur);
            }
            // simulation from cur
            float p;
            if (n[cur].depth == 2) { int s = n[cur].slot - 4; p = P[s / 3][s % 3]; }
            else if (n[cur].depth == 1) { int s = n[cur].slot - 1; p = (P[s][0] + P[s][1] + P[s][2]) / 3; }
            else p = 0.5f;
            I.result = U(rng) < p ? 1.0f : 0.0f;
            for (int k : I.path) { n[k].W += I.result; n[k].N += 1; }
            for (auto& x : n) { I.W.push_back(x.W); I.N.push_back(x.N); }
            I.created = int(n.size());
            d.it.push_back(I);
        }
        for (auto& x : n) {
            TNode t;
            t.parent = x.parent;
            t.depth = x.depth;
            t.kids = x.kids;
            d.tree.push_back(t);
            d.slot.push_back(x.slot);
        }
        return d;
    }();
    return d;
}
void anim_mcts(App& a, Box b, float t) {
    const MctsData& d = mcts_data();
    auto dur = [](size_t i) { return i < 4 ? 4.0f : i < 8 ? 2.0f : 0.9f; };
    float total = 0;
    for (size_t i = 0; i < d.it.size(); i++) total += dur(i);
    const float P = total + 4.0f;
    t = std::fmod(t, P);
    std::vector<float> at;   // the four phases of each iteration, then the move played
    float start = 0;
    for (size_t i = 0; i < d.it.size(); start += dur(i++))
        for (float u : {0.0f, 0.3f, 0.45f, 0.7f}) at.push_back(start + u * dur(i));
    at.push_back(total);
    steps(a, at, P);
    size_t k = 0;
    float t0 = 0;
    while (k < d.it.size() && t >= t0 + dur(k)) { t0 += dur(k); k++; }
    bool done = k >= d.it.size();
    float u = done ? 1 : (t - t0) / dur(k);
    const MctsIter* I = done ? &d.it.back() : &d.it[k];
    const MctsIter* before = k > 0 ? &d.it[k - 1] : nullptr;
    int ph = done ? 4 : u < 0.3f ? 0 : u < 0.45f ? 1 : u < 0.7f ? 2 : 3;
    // Fixed layout of the 13 places.
    Box area{b.x + 30 * a.s, b.y + 70 * a.s, b.w * 0.62f, b.h - 120 * a.s};
    V2 pos[13];
    pos[0] = {area.center().x, area.y + 20 * a.s};
    for (int i = 0; i < 3; i++) pos[1 + i] = {area.x + area.w * (i + 0.5f) / 3, area.y + area.h * 0.45f};
    for (int i = 0; i < 9; i++) pos[4 + i] = {area.x + area.w * (i + 0.5f) / 9, area.y + area.h * 0.85f};
    // phases legend
    const char* names[4] = {"1. S\xC3\xA9lection", "2. Expansion", "3. Simulation", "4. R\xC3\xA9tropropagation"};
    float lx = b.x + 16 * a.s;
    for (int i = 0; i < 4; i++) {
        float w = a.text.width(Font::Bold, 14 * a.s, names[i]) + 22 * a.s;
        Box r{lx, b.y + 12 * a.s, w, 28 * a.s};
        bool on = i == ph;
        draw::round_box(r, 14 * a.s, on ? pal::accent : hex(0xffffff, 18));
        a.text.draw(Font::Bold, 14 * a.s, names[i], {r.x + 11 * a.s, r.y + 6 * a.s}, on ? hex(0x1a1206) : pal::dim);
        lx += w + 8 * a.s;
    }
    label(a, done ? strf("%zu it\xC3\xA9rations : nous jouons le coup le plus visit\xC3\xA9", d.it.size()) : strf("it\xC3\xA9ration %zu", k + 1),
          {lx + 10 * a.s, b.y + 17 * a.s}, pal::dim, 14);
    // which nodes exist, which labels
    int exist = before ? before->created : 1;
    if (!done && I->added >= 0 && ph >= 1) exist = I->added + 1;
    if (done) exist = I->created;
    const std::vector<float>& W = (ph >= 3 && u > 0.85f) || done ? I->W : (before ? before->W : std::vector<float>(1, 0));
    const std::vector<float>& Nn = (ph >= 3 && u > 0.85f) || done ? I->N : (before ? before->N : std::vector<float>(1, 0));
    auto on_path = [&](int n) { return !done && std::find(I->path.begin(), I->path.end(), n) != I->path.end(); };
    int best_child = -1;
    if (done) {
        float bn = -1;
        for (int c : d.tree[0].kids) if (I->N[c] > bn) { bn = I->N[c]; best_child = c; }
    }
    for (int n = 1; n < exist; n++) {
        int p = d.tree[n].parent;
        bool lit = (on_path(n) && ph <= 3) || n == best_child;
        draw::line(pos[d.slot[p]], pos[d.slot[n]], (lit ? 4 : 2) * a.s, lit ? (ph == 3 ? pal::good : pal::accent) : hex(0x5c6878));
    }
    // simulation squiggle below the last node of the path
    if (!done && ph >= 2) {
        V2 s0 = pos[d.slot[I->path.back()]];
        float len = 70 * a.s * (ph == 2 ? smooth((u - 0.45f) / 0.25f) : 1);
        std::vector<V2> pts;
        for (int i = 0; i <= 20; i++) {
            float v = i / 20.0f * len;
            pts.push_back(s0 + V2{std::sin(v * 0.25f / a.s) * 7 * a.s, 22 * a.s + v});
        }
        draw::polyline(pts, 2 * a.s, with_alpha(pal::accent2, 0.9f));
        if (ph >= 2 && u > 0.62f) {
            V2 e = pts.back() + V2{0, 14 * a.s};
            draw::round_box({e.x - 34 * a.s, e.y - 2 * a.s, 68 * a.s, 22 * a.s}, 11 * a.s, I->result > 0.5f ? pal::good : pal::bad);
            a.text.draw(Font::Bold, 13 * a.s, I->result > 0.5f ? "gagn\xC3\xA9" : "perdu", {e.x, e.y + 1 * a.s}, hex(0x0b0f16), Align::Center);
        }
    }
    for (int n = 0; n < exist; n++) {
        V2 c = pos[d.slot[n]];
        bool lit = on_path(n);
        float pop = (!done && n == I->added) ? smooth((u - 0.3f) / 0.15f) : 1;
        Rgba fill = d.tree[n].depth % 2 == 0 ? C_BLACK : C_WHITE;
        if (n == best_child) fill = pal::accent;
        float r = 24 * a.s * pop;
        if (lit && ph <= 3) draw::circle(c, r * 1.4f, with_alpha(ph == 3 ? pal::good : pal::accent, 0.3f));
        std::string txt = n < int(Nn.size()) && Nn[n] > 0 ? strf("%d/%d", int(W[n]), int(Nn[n])) : "0/0";
        node_disc(a, c, r, fill, hex(0x0b0f16), pop > 0.6f ? txt : "", 12);
    }
    // UCT panel: the root's children
    Box pnl{area.right() + 30 * a.s, b.y + 60 * a.s, b.right() - area.right() - 50 * a.s, b.h - 80 * a.s};
    draw::round_box(pnl, 10 * a.s, hex(0x0b0f16, 160));
    label(a, "UCT \xC3\xA0 la racine", {pnl.x + 14 * a.s, pnl.y + 10 * a.s}, pal::text, 15, Font::Bold);
    label(a, "gain moyen + C\xC2\xB7\xE2\x88\x9A(ln N / n)", {pnl.x + 14 * a.s, pnl.y + 34 * a.s}, pal::dim, 13, Font::Mono);
    const MctsIter& src = done ? *I : (before ? *before : *I);
    for (int i = 0; i < 3; i++) {
        float y = pnl.y + 70 * a.s + i * 56 * a.s;
        int c = i + 1;
        bool exists = c < (before ? before->created : 1) || done;
        label(a, strf("coup %d", i + 1), {pnl.x + 14 * a.s, y}, pal::text, 14, Font::Bold);
        if (!exists || src.N[0] == 0 || c >= int(src.N.size()) || src.N[c] == 0) { label(a, "pas encore essay\xC3\xA9", {pnl.x + 80 * a.s, y}, pal::faint, 13); continue; }
        float q = src.W[c] / src.N[c], e = 1.2f * std::sqrt(std::log(src.N[0]) / src.N[c]);
        float sc = 70 * a.s;
        Box bq{pnl.x + 80 * a.s, y + 2 * a.s, q * sc, 14 * a.s}, be{bq.right(), bq.y, std::min(e, 2.0f) * sc, 14 * a.s};
        draw::rect(bq, pal::accent2);
        draw::rect(be, with_alpha(pal::accent, 0.7f));
        label(a, strf("%.2f + %.2f   n=%d", q, e, int(src.N[c])), {pnl.x + 80 * a.s, y + 20 * a.s}, pal::dim, 12, Font::Mono);
    }
    label(a, "bleu : exploitation    orange : exploration", {pnl.x + 14 * a.s, pnl.bottom() - 26 * a.s}, pal::faint, 12);
}

int king_dist_fill(uint64_t from, uint64_t free, int out[64]) {   // BFS by king steps through free squares
    for (int i = 0; i < 64; i++) out[i] = 99;
    std::vector<int> q;
    for (int s = 0; s < 64; s++) if (from >> s & 1) { out[s] = 0; q.push_back(s); }
    for (size_t h = 0; h < q.size(); h++) {
        int s = q[h];
        for (int df = -1; df <= 1; df++) for (int dr = -1; dr <= 1; dr++) {
            int f = sq_file(s) + df, r = sq_rank(s) + dr;
            if ((!df && !dr) || f < 0 || f > 7 || r < 0 || r > 7) continue;
            int n = r * 8 + f;
            if (!(free >> n & 1) || out[n] <= out[s] + 1) continue;
            out[n] = out[s] + 1;
            q.push_back(n);
        }
    }
    return 0;
}
// ── the heuristic of the minimax: its eight features, on a position ──
// The numbers and the weights are those of player/heuristic.cpp. The animation shows the features
// one after the other; the lab lets the reader change the board and see each contribution.
constexpr int NB_FEATURES = 8;
const char* const FEATURE_NAMES[NB_FEATURES] = {"Blocage", "Mobilit\xC3\xA9", "Connexit\xC3\xA9 des pi\xC3\xA8" "ces", "Connexit\xC3\xA9 du camp",
                                                "Territoire", "Cases exclusives", "Influence", "Libert\xC3\xA9"};
const char* const FEATURE_TITLES[NB_FEATURES] = {
    "Blocage : un camp n'a plus aucun coup",
    "Mobilit\xC3\xA9 : le nombre de coups possibles",
    "Connexit\xC3\xA9 des pi\xC3\xA8" "ces : les cases libres reli\xC3\xA9" "es \xC3\xA0 chaque pi\xC3\xA8" "ce, additionn\xC3\xA9" "es",
    "Connexit\xC3\xA9 du camp : les m\xC3\xAAmes cases, compt\xC3\xA9" "es une seule fois",
    "Territoire : les cases que l'adversaire ne peut plus atteindre",
    "Cases exclusives : un seul camp peut y aller en un coup",
    "Influence : les cases dont un camp est le plus proche, pas \xC3\xA0 pas",
    "Libert\xC3\xA9 : les cases libres autour de chaque pi\xC3\xA8" "ce"};
const char* const PHASE_NAMES[3] = {"ouverture", "milieu", "fin"};
// The first weight of each feature (the opening's; the next two are the middle's and the end's).
const int FEATURE_WEIGHT[NB_FEATURES] = {heuristic::NO_MOVE_WEIGHT, heuristic::NB_MOVES_OPENING_WEIGHT, heuristic::CONNECTIVITY_OPENING_WEIGHT,
                                         heuristic::CONNECTIVITY_SET_OPENING_WEIGHT, heuristic::ALONE_OPENING_WEIGHT, heuristic::FIRST_OPENING_WEIGHT,
                                         heuristic::INFLUENCE_OPENING_WEIGHT, heuristic::FREEDOM_0_OPENING_WEIGTH};

struct Features {
    int phase = 0;                    // 0 opening, 1 middle, 2 end
    int n[NB_FEATURES][2] = {};       // the count of each side (0 Black, 1 White); not used by "Liberté"
    float part[NB_FEATURES] = {};     // the contribution to h, seen from Black
    float h = 0;
    uint64_t zone[NB_FEATURES][2] = {};   // the squares counted, for those drawn as zones
};
std::vector<int> squares_of(uint64_t bb) {
    std::vector<int> v;
    for (; bb; bb &= bb - 1) v.push_back(std::countr_zero(bb));
    return v;
}
int liberties(int sq, uint64_t free) { return std::popcount(AROUND[sq] & free); }

Features measure(const Yolah& y) {
    Features F;
    const uint64_t side[2] = {y.bitboard(BLACK), y.bitboard(WHITE)}, free = y.free_squares();
    const int nfree = std::popcount(free);
    F.phase = nfree <= int(heuristic::END_GAME) ? 2 : nfree <= int(heuristic::MIDDLE_GAME) ? 1 : 0;
    Yolah::MoveList ml[2];
    y.moves(uint8_t(BLACK), ml[0]);
    y.moves(uint8_t(WHITE), ml[1]);
    const auto [first_b, first_w] = heuristic::first(ml[0], ml[1]);
    const auto [infl_b, infl_w] = heuristic::influence(y);
    const uint64_t first[2] = {first_b, first_w}, infl[2] = {infl_b, infl_w};
    float freedom[2] = {};
    for (int c = 0; c < 2; c++) {
        const uint8_t player = c == 0 ? BLACK : WHITE;
        F.n[0][c] = ml[c][0] == Move::none();
        F.n[1][c] = int(ml[c].size());
        F.n[2][c] = heuristic::connectivity(player, y);
        F.zone[3][c] = heuristic::floodfill(side[c], free);
        F.n[3][c] = std::popcount(F.zone[3][c]);
        const uint64_t other = heuristic::floodfill(side[1 - c], free);
        for (int sq : squares_of(side[c]))
            if (uint64_t z = heuristic::floodfill(1ULL << sq, free); !(z & other)) F.zone[4][c] |= z;
        F.n[4][c] = heuristic::alone(player, y);
        F.zone[5][c] = first[c] & free;
        F.n[5][c] = std::popcount(first[c]);
        F.zone[6][c] = infl[c] & free;
        F.n[6][c] = std::popcount(F.zone[6][c]);
        for (int sq : squares_of(side[c])) freedom[c] += float(heuristic::WEIGHTS[FEATURE_WEIGHT[7] + 9 * F.phase + liberties(sq, free)]);
    }
    for (int f = 0; f < NB_FEATURES; f++) {
        F.part[f] = f == 7 ? freedom[0] - freedom[1]
                           : float(heuristic::WEIGHTS[FEATURE_WEIGHT[f] + (f == 0 ? 0 : F.phase)]) * float(F.n[f][0] - F.n[f][1]);
        F.h += F.part[f];
    }
    F.h = std::clamp(F.h, float(heuristic::MIN_VALUE), float(heuristic::MAX_VALUE));
    return F;
}

// The feature f drawn on the board; t: seconds since it is shown (the zones spread).
void draw_feature(App& a, Box bd, const Yolah& y, const Features& F, int f, float t) {
    const float q = bd.w / 8, k = smooth(phase(t, 0, 0.8f));
    const uint64_t side[2] = {y.bitboard(BLACK), y.bitboard(WHITE)}, free = y.free_squares();
    const Rgba col[2] = {C_BLACK, C_WHITE}, both = hex(0x9aa6b6);
    auto badge = [&](int s, int n, Rgba c) {
        V2 p = mini_c(bd, s) + V2{q * 0.3f, -q * 0.3f};
        draw::circle(p, q * 0.23f, with_alpha(c, k));
        a.text.draw(Font::Bold, q * 0.28f, std::to_string(n), {p.x, p.y - q * 0.17f}, with_alpha(hex(0x0b0f16), k), Align::Center);
    };
    auto tint = [&](uint64_t bb, Rgba c) { for (int s : squares_of(bb)) draw::rect(mini_sq(bd, s).inset(2), with_alpha(c, 0.5f * k)); };
    for (int c = 0; c < 2; c++) {
        if (f == 0) {
            for (int s : squares_of(side[c])) {
                V2 p = mini_c(bd, s);
                if (liberties(s, free) > 0) { draw::ring(p, q * 0.42f, 3 * a.s, with_alpha(C_GOOD, k)); continue; }
                for (int d : {-1, 1}) draw::line(p + V2{-q * 0.3f, -d * q * 0.3f}, p + V2{q * 0.3f, d * q * 0.3f}, 4 * a.s, with_alpha(C_BAD, k));
            }
        } else if (f == 1) {
            Yolah::MoveList ml;
            y.moves(uint8_t(c == 0 ? BLACK : WHITE), ml);
            for (size_t i = 0; i < ml.size(); i++)
                if (ml[i] != Move::none()) draw::circle(mini_c(bd, ml[i].to_sq()) + V2{(c == 0 ? -1 : 1) * q * 0.15f, 0}, q * 0.11f, with_alpha(col[c], k));
        } else if (f == 2) {   // the region of one piece after the other, and the count of each
            const auto v = squares_of(side[0] | side[1]);
            const int s0 = v[size_t(t / 0.55f) % v.size()];
            if (side[c] >> s0 & 1) { tint(heuristic::floodfill(1ULL << s0, free), col[c]); draw::ring(mini_c(bd, s0), q * 0.42f, 3 * a.s, col[c]); }
            for (int s : squares_of(side[c])) badge(s, std::popcount(heuristic::floodfill(1ULL << s, free)), col[c]);
        } else if (f == 6) {
            int dist[64];
            king_dist_fill(side[c], free, dist);
            for (int s : squares_of(F.zone[6][c])) if (dist[s] <= int(t / 0.4f)) draw::rect(mini_sq(bd, s).inset(2), with_alpha(col[c], 0.5f));
        } else if (f == 7) {
            for (int s : squares_of(side[c])) badge(s, liberties(s, free), col[c]);
        } else {
            tint(F.zone[f][c] & ~F.zone[f][1 - c], col[c]);
        }
    }
    if (f == 3) tint(F.zone[3][0] & F.zone[3][1], both);
}
std::string signed_int(float v) { const int n = int(std::lround(v)); return n == 0 ? "0" : strf("%+d", n); }

// A position of the middle game where every feature but the first has something to show.
const Yolah& heuristic_position() {
    static const Yolah y = [] {
        for (uint32_t seed = 1; seed < 4000; seed++) {
            Yolah p = sample_position(seed, 24 + int(seed % 10), 6, 30);
            const Features F = measure(p);
            bool stuck = false;
            for (int s : squares_of(p.bitboard(BLACK) | p.bitboard(WHITE))) stuck |= liberties(s, p.free_squares()) == 0;
            if (F.phase == 1 && stuck && !F.n[0][0] && !F.n[0][1] && F.n[4][0] + F.n[4][1] >= 2 && F.n[4][0] != F.n[4][1]
                && F.n[3][0] != F.n[3][1] && F.n[5][0] > 0 && F.n[5][1] > 0) return p;
        }
        return Yolah();
    }();
    return y;
}

void anim_heuristic(App& a, Box b, float t) {
    const Yolah& y = heuristic_position();
    static const Features F = measure(y);
    const float STEP = 5.5f;
    const int f = int(t / STEP) % NB_FEATURES;
    std::vector<float> at;
    for (int k = 0; k < NB_FEATURES; k++) at.push_back(k * STEP);
    steps(a, at, NB_FEATURES * STEP);
    const float side = std::min(b.h - 60 * a.s, b.w * 0.45f) - 10 * a.s;
    Box bd{b.x + 34 * a.s, b.y + 50 * a.s, side, side};
    mini_board(bd, y);
    coords(a, bd);
    draw_feature(a, bd, y, F, f, std::fmod(t, STEP));
    step_title(a, b, FEATURE_TITLES[f]);
    const float x = bd.right() + 36 * a.s, y0 = bd.y + 4 * a.s, w = b.right() - 24 * a.s - x;
    if (f != 7) {
        label(a, strf("Noirs  : %d", F.n[f][0]), {x, y0}, C_BLACK, 18, Font::Bold);
        label(a, strf("Blancs : %d", F.n[f][1]), {x + w * 0.45f, y0}, C_WHITE, 18, Font::Bold);
    } else label(a, "Un poids pour chaque nombre, de 0 \xC3\xA0 8 :", {x, y0}, pal::text, 16, Font::Bold);
    // the weights: a line per phase, the one of the position lit
    label(a, f == 0 ? "poids, le m\xC3\xAAme dans les trois phases" : "poids appris pour chaque phase", {x, y0 + 38 * a.s}, pal::dim, 14);
    const float rh = 44 * a.s, y1 = y0 + 66 * a.s;
    for (int p = 0; p < (f == 0 ? 1 : 3); p++) {
        const bool on = f == 0 || p == F.phase;
        const float ry = y1 + p * rh, bx = x + 86 * a.s, bw = w - 86 * a.s;
        if (f != 0) label(a, PHASE_NAMES[p], {x, ry + 8 * a.s}, on ? pal::accent : pal::dim, 15, on ? Font::Bold : Font::Regular);
        const int nw = f == 7 ? 9 : 1;
        for (int i = 0; i < nw; i++) {
            const float v = float(heuristic::WEIGHTS[FEATURE_WEIGHT[f] + p * nw + i]);
            const Rgba c = with_alpha(v >= 0 ? pal::good : pal::bad, on ? 0.95f : 0.35f);
            if (f == 7) {   // nine small bars, up or down
                const float cw = bw / 9, h = std::abs(v) / 1100 * rh * 0.46f, mid = ry + rh * 0.42f;
                draw::rect({bx + i * cw + 2 * a.s, v >= 0 ? mid - h : mid, cw - 4 * a.s, std::max(h, 1.0f)}, c);
                if (p == 2) label(a, std::to_string(i), {bx + (i + 0.5f) * cw, ry + rh}, pal::dim, 13, Font::Mono, Align::Center);
            } else {
                draw::round_box({bx, ry + 8 * a.s, std::max(3 * a.s, std::abs(v) / 1100 * (bw - 70 * a.s)), 18 * a.s}, 4 * a.s, c);
                label(a, signed_int(v), {bx + std::abs(v) / 1100 * (bw - 70 * a.s) + 10 * a.s, ry + 8 * a.s}, on ? pal::text : pal::dim, 14, Font::Mono);
            }
        }
    }
    const float y2 = y1 + 3 * rh + 26 * a.s;
    const std::string part = signed_int(F.part[f]);
    if (f == 7) label(a, strf("ici, les Noirs moins les Blancs : %s", part.c_str()), {x, y2}, pal::text, 15, Font::Bold);
    else label(a, strf("ici : %s \xC3\x97 (%d \xE2\x88\x92 %d) = %s", strf("%+.1f", float(heuristic::WEIGHTS[FEATURE_WEIGHT[f] + (f == 0 ? 0 : F.phase)])).c_str(),
                       F.n[f][0], F.n[f][1], part.c_str()), {x, y2}, pal::text, 15, Font::Bold);
    for (int i = 0; i < NB_FEATURES; i++) draw::circle({x + (6 + i * 18) * a.s, y2 + 40 * a.s}, 5 * a.s, i == f ? pal::accent : hex(0xffffff, 40));
}

// A board that the reader changes with the mouse, shared by the labs: the pieces are dragged, a
// click on a square makes or fills a hole.
struct BoardLab {
    Yolah y;
    Box bd{};
    int over = -1;    // the square under the mouse
    int from = -1;    // the piece being dragged
    float bottom = 0; // the top of the buttons, under the board

    // The mouse and the buttons. first: the position to start from, when the lab (re)starts.
    void edit(App& a, Box b, const std::string& id, const Yolah* first, bool turn_button) {
        if (first) { y = *first; from = -1; }
        const float side = std::min(b.h - 116 * a.s, b.w * 0.42f);
        bd = {b.x + 34 * a.s, b.y + 46 * a.s, side, side};
        over = -1;
        for (int s = 0; s < 64; s++) if (mini_sq(bd, s).contains(a.in.mouse)) over = s;
        uint64_t bl = y.bitboard(BLACK), wh = y.bitboard(WHITE), holes = y.empty_bitboard();
        if (over >= 0) a.ui.hovering = true;
        if (a.in.pressed && over >= 0) {
            if (has(bl | wh)) from = over;
            else holes ^= 1ULL << over;
        }
        if (from >= 0 && !a.in.down) {   // dropped: on a free square, the piece moves
            if (over >= 0 && !has(bl | wh | holes)) (bl >> from & 1 ? bl : wh) ^= 1ULL << from | 1ULL << over;
            from = -1;
        }
        int turn = y.current_player();
        const int nb = turn_button ? 3 : 2;
        const float gap = 8 * a.s, bw = (side - (nb - 1) * gap) / nb;
        bottom = bd.bottom() + 26 * a.s;   // under the letters of the files
        auto button = [&](int i, const char* name, const char* text) {
            return a.ui.button(id + name, {bd.x + i * (bw + gap), bottom, bw, 34 * a.s}, text, Style::Ghost, true, turn_button ? 13 : 14);
        };
        if (turn_button && button(2, "_turn", turn == BLACK ? "Trait : Noirs" : "Trait : Blancs")) turn = 1 - turn;
        y.set_state(bl, wh, holes, 0, 0, uint16_t(turn == BLACK ? 0 : 1));
        if (button(0, "_start", "D\xC3\xA9" "but de partie")) y = Yolah();
        if (button(1, "_random", "Au hasard")) {
            static uint32_t seed = 0;
            seed++;
            y = sample_position(seed * 31, 6 + int(seed * 17 % 38), 1, 75);
        }
        step_title(a, b, "Glisse une pi\xC3\xA8" "ce, ou clique sur une case pour faire ou boucher un trou");
    }
    bool has(uint64_t bb) const { return over >= 0 && (bb >> over & 1); }
    void draw_board(App& a) const {
        const uint64_t held = from >= 0 ? 1ULL << from : 0;
        mini_board(bd, y.bitboard(BLACK) & ~held, y.bitboard(WHITE) & ~held, y.empty_bitboard());
        coords(a, bd);
    }
    void draw_held(App& a) const {
        if (from < 0) return;
        const bool black = y.bitboard(BLACK) >> from & 1;
        if (over >= 0) draw::round_frame(mini_sq(bd, over).inset(2), 4 * a.s, 2 * a.s, !has(y.free_squares()) && over != from ? C_BAD : C_GOOD);
        draw::circle(a.in.mouse, bd.w / 8 * 0.4f, black ? hex(0x5a6272) : hex(0xffffff), black ? hex(0x16191f) : hex(0xc9c2b4));
    }
};

// The lab: the reader drags the pieces and digs holes; the heuristic follows. t = 0 (the restart
// button): the first position again.
void lab_heuristic(App& a, Box b, float t) {
    static BoardLab B;
    static int shown = -1;         // the feature under the mouse...
    static double shown_t0 = 0;    // ... and since when
    B.edit(a, b, "lab", t == 0 ? &heuristic_position() : nullptr, false);
    const Box bd = B.bd;
    const Yolah& y = B.y;
    const uint64_t bl = y.bitboard(BLACK), wh = y.bitboard(WHITE);
    const float by = B.bottom;
    const V2 m = a.in.mouse;
    const Features F = measure(y);
    // the table: a line per feature
    const float x = bd.right() + 26 * a.s, w = b.right() - 16 * a.s - x, rh = (bd.h - 26 * a.s) / (NB_FEATURES + 1);
    const float cb = x + w * 0.44f, cw = x + w * 0.56f, cp = x + w * 0.70f, mid = x + w * 0.86f, half = w * 0.13f;
    label(a, "Noirs", {cb, bd.y}, C_BLACK, 13, Font::Bold, Align::Right);
    label(a, "Blancs", {cw, bd.y}, C_WHITE, 13, Font::Bold, Align::Right);
    label(a, strf("poids (%s)", tr(PHASE_NAMES[F.phase]).c_str()), {cp + 4 * a.s, bd.y}, pal::dim, 12, Font::Regular, Align::Right);
    label(a, "contribution", {mid, bd.y}, pal::dim, 12, Font::Regular, Align::Center);
    int hover = -1;
    for (int f = 0; f < NB_FEATURES; f++) {
        Box r{x - 8 * a.s, bd.y + 24 * a.s + f * rh, w + 12 * a.s, rh};
        const float ty = r.y + rh / 2 - 9 * a.s;
        if (r.contains(m)) { hover = f; draw::round_box(r, 6 * a.s, hex(0xffffff, 22)); }
        label(a, FEATURE_NAMES[f], {x, ty}, pal::text, 14, Font::Bold);
        if (f == 7) {
            for (int c = 0; c < 2; c++) {
                std::string l;
                for (int s : squares_of(c == 0 ? bl : wh)) l += (l.empty() ? "" : " ") + std::to_string(liberties(s, y.free_squares()));
                label(a, l, {c == 0 ? cb : cw, ty}, c == 0 ? C_BLACK : C_WHITE, 12, Font::Mono, Align::Right);
            }
            label(a, "par pi\xC3\xA8" "ce", {cp, ty}, pal::dim, 12, Font::Regular, Align::Right);
        } else {
            label(a, std::to_string(F.n[f][0]), {cb, ty}, C_BLACK, 14, Font::Mono, Align::Right);
            label(a, std::to_string(F.n[f][1]), {cw, ty}, C_WHITE, 14, Font::Mono, Align::Right);
            label(a, signed_int(float(heuristic::WEIGHTS[FEATURE_WEIGHT[f] + (f == 0 ? 0 : F.phase)])), {cp, ty}, pal::dim, 14, Font::Mono, Align::Right);
        }
        const float len = std::min(1.0f, std::abs(F.part[f]) / 6000) * half;   // towards Black (left) or White (right)
        draw::rect({F.part[f] > 0 ? mid - len : mid, r.y + rh * 0.62f, len, rh * 0.2f}, F.part[f] > 0 ? C_BLACK : C_WHITE);
        draw::rect({mid - 0.5f * a.s, r.y + rh * 0.55f, a.s, rh * 0.34f}, hex(0xffffff, 90));
        label(a, signed_int(F.part[f]), {mid, r.y + rh * 0.06f}, pal::text, 13, Font::Mono, Align::Center);
    }
    const float ty = bd.y + 24 * a.s + NB_FEATURES * rh + 6 * a.s;
    draw::rect({x, ty - 3 * a.s, w, a.s}, hex(0xffffff, 60));
    label(a, strf("h = %s", signed_int(F.h).c_str()), {mid, ty + 2 * a.s}, F.h > 0 ? C_BLACK : F.h < 0 ? C_WHITE : pal::text, 18, Font::Bold, Align::Center);
    label(a, F.h > 0 ? "Les Noirs sont mieux" : F.h < 0 ? "Les Blancs sont mieux" : "Position \xC3\xA9quilibr\xC3\xA9" "e", {x, ty + 4 * a.s}, pal::text, 15, Font::Bold);
    label(a, strf("%d cases libres", std::popcount(y.free_squares())), {x, by + 8 * a.s}, pal::dim, 14);
    label(a, "Passe la souris sur une ligne pour la voir sur le plateau", {b.right() - 16 * a.s, by + 8 * a.s}, pal::faint, 13, Font::Regular, Align::Right);
    if (hover != shown) { shown = hover; shown_t0 = a.time; }
    // the board, and the feature under the mouse
    B.draw_board(a);
    if (shown >= 0) draw_feature(a, bd, y, F, shown, float(a.time - shown_t0));
    B.draw_held(a);
}

// ── the labs of the NNUEs: the network's opinion on a position the reader changes ──
// The networks themselves (nnue/), read from the players' weights at the first use; every value is
// seen from Black, between −1 and 1.
struct NetOpinion {
    float value = 0;
    float p[3] = {};                                // Black wins, draw, White wins (first network)
    int head = 0, set = 0;                          // the phase of the dev's network, from 0
    std::vector<std::pair<Move, float>> moves[2];   // the moves of each side, the best first, with the value after
};
struct NetLab {
    std::unique_ptr<NNUE_Persp> dev;
    std::unique_ptr<NNUE_Quantized> first;
    std::string error;
    BoardLab board;
    Yolah balanced;           // start()
    NetOpinion op;
    uint64_t key[4] = {};     // the position of `op`

    void load(App& a, bool persp) {
        if (dev || first || !error.empty()) return;
        try {
            const std::string file = resolve_engine_path(a.ai(persp ? "dev" : "nnue193")->config.at("weights").get<std::string>()).string();
            if (persp) dev = std::make_unique<NNUE_Persp>(file);
            else first = std::make_unique<NNUE_Quantized>(file);
        } catch (const std::exception& e) { error = e.what(); }
    }
    float value(const Yolah& y, float* p = nullptr) const {
        if (dev) {
            static NNUE_Persp::Accumulator acc;
            dev->init(y, acc);
            return (y.current_player() == BLACK ? 1 : -1) * dev->value(acc, y);
        }
        static NNUE_Quantized::Accumulator acc;
        first->init(y, acc);
        const auto [b, d, w] = first->output(acc);
        if (p) { p[0] = b; p[1] = d; p[2] = w; }
        return b - w;
    }
    // The first position: a middle game that the network finds balanced.
    const Yolah& start() {
        if (balanced.nb_plies() > 0) return balanced;
        for (uint32_t seed = 1; seed < 300; seed++) {
            balanced = sample_position(seed * 101, 18, 12, 40);
            if (std::abs(value(balanced)) < 0.1f) break;
        }
        return balanced;
    }
    void think() {
        const Yolah& y = board.y;
        const uint64_t now[4] = {y.bitboard(BLACK), y.bitboard(WHITE), y.empty_bitboard(), uint64_t(y.current_player()) + 1};
        if (std::equal(now, now + 4, key)) return;
        std::copy(now, now + 4, key);
        op = {};
        op.value = value(y, op.p);
        if (dev) { op.head = dev->bucket(y); op.set = dev->fc1_bucket(now[2]); }
        for (int c = 0; c < 2; c++) {
            Yolah z;
            z.set_state(now[0], now[1], now[2], 0, 0, uint16_t(c == 0 ? BLACK : WHITE));
            for (Move m : legal(z)) {
                Yolah after = z;
                after.play(m);
                op.moves[c].push_back({m, value(after)});
            }
            std::stable_sort(op.moves[c].begin(), op.moves[c].end(), [&](auto& u, auto& v) { return c == 0 ? u.second > v.second : u.second < v.second; });
        }
    }
};

void lab_nnue(App& a, Box b, float t, bool persp) {
    static NetLab labs[2];
    NetLab& L = labs[persp];
    L.load(a, persp);
    if (!L.error.empty()) { a.text.paragraph(Font::Regular, 15 * a.s, L.error, {b.x + 20 * a.s, b.y + 20 * a.s, b.w - 40 * a.s, b.h}, pal::bad); return; }
    BoardLab& B = L.board;
    B.edit(a, b, persp ? "net" : "net193", t == 0 ? &L.start() : nullptr, true);
    L.think();
    const NetOpinion& O = L.op;
    const Yolah& y = B.y;
    const Box bd = B.bd;
    const float q = bd.w / 8, x = bd.right() + 30 * a.s, w = b.right() - 20 * a.s - x;
    auto colour = [](float v) { return v > 0 ? C_BLACK : v < 0 ? C_WHITE : pal::text; };
    // a bar from the middle: to the left for Black, to the right for White
    auto bar = [&](Box r, float v) {
        const float mid = r.center().x, len = std::min(1.0f, std::abs(v)) * r.w / 2;
        draw::round_box(r, 3 * a.s, hex(0xffffff, 18));
        draw::rect({v > 0 ? mid - len : mid, r.y, len, r.h}, colour(v));
        draw::rect({mid - a.s, r.y - 2 * a.s, 2 * a.s, r.h + 4 * a.s}, hex(0xffffff, 120));
    };
    // the value
    label(a, "Le r\xC3\xA9seau pense :", {x, bd.y}, pal::text, 16, Font::Bold);
    label(a, strf("%+.2f", O.value), {x + w, bd.y - 4 * a.s}, colour(O.value), 22, Font::Bold, Align::Right);
    float yy = bd.y + 32 * a.s;
    if (persp) {
        bar({x, yy, w, 14 * a.s}, O.value);
        label(a, "+1 : les Noirs gagnent", {x, yy + 20 * a.s}, C_BLACK, 12);
        label(a, "\xE2\x88\x92" "1 : les Blancs gagnent", {x + w, yy + 20 * a.s}, C_WHITE, 12, Font::Regular, Align::Right);
        yy += 42 * a.s;
        label(a, strf("T\xC3\xAAte %d sur %d, premi\xC3\xA8re couche %d sur %d", O.head + 1, L.dev->k, O.set + 1, L.dev->fc1_buckets), {x, yy}, pal::dim, 13);
        yy += 30 * a.s;
    } else {
        const char* names[3] = {"Noirs", "nul", "Blancs"};
        const Rgba cols[3] = {C_BLACK, hex(0x9aa6b6), C_WHITE};
        for (int i = 0; i < 3; i++, yy += 22 * a.s) {
            label(a, names[i], {x, yy - 2 * a.s}, cols[i], 13, Font::Bold);
            draw::round_box({x + 60 * a.s, yy, w - 110 * a.s, 14 * a.s}, 3 * a.s, hex(0xffffff, 18));
            draw::round_box({x + 60 * a.s, yy, std::max(2.0f, O.p[i] * (w - 110 * a.s)), 14 * a.s}, 3 * a.s, cols[i]);
            label(a, strf("%d %%", int(std::lround(100 * O.p[i]))), {x + w, yy - 2 * a.s}, pal::text, 13, Font::Mono, Align::Right);
        }
        yy += 6 * a.s;
    }
    // its favourite moves, each judged by one evaluation
    const int turn = y.current_player() == BLACK ? 0 : 1;
    label(a, turn == 0 ? "Ses coups pr\xC3\xA9" "f\xC3\xA9r\xC3\xA9s pour les Noirs, sans recherche :" : "Ses coups pr\xC3\xA9" "f\xC3\xA9r\xC3\xA9s pour les Blancs, sans recherche :", {x, yy}, pal::text, 14, Font::Bold);
    yy += 26 * a.s;
    const float rh = std::min(28 * a.s, (bd.bottom() - yy) / 5);
    Move pointed = Move::none();
    for (size_t i = 0; i < 5 && i < O.moves[turn].size(); i++, yy += rh) {
        const auto& [m, v] = O.moves[turn][i];
        Box r{x - 8 * a.s, yy, w + 16 * a.s, rh};
        if (r.contains(a.in.mouse)) { pointed = m; draw::round_box(r, 6 * a.s, hex(0xffffff, 22)); }
        label(a, move_name(m), {x, yy + 4 * a.s}, pal::text, 14, Font::Mono);
        bar({x + 80 * a.s, yy + rh / 2 - 5 * a.s, w - 140 * a.s, 10 * a.s}, v);
        label(a, strf("%+.2f", v), {x + w, yy + 4 * a.s}, colour(v), 14, Font::Mono, Align::Right);
    }
    if (O.moves[turn].empty()) label(a, "Aucun coup : ce camp passe", {x, yy + 4 * a.s}, pal::dim, 14);
    // the board: the squares its moves reach (those of the piece under the mouse, or of the side to
    // move), with the best value found there; the greener, the better for that side
    B.draw_board(a);
    const bool on_piece = B.from < 0 && B.has(y.bitboard(BLACK) | y.bitboard(WHITE));
    if (pointed != Move::none()) move_arrow(bd, pointed, pal::accent);
    else if (B.from < 0) {
        const auto& moves = O.moves[on_piece ? (B.has(y.bitboard(BLACK)) ? 0 : 1) : turn];
        uint64_t seen = 0;
        for (auto& [m, v] : moves) {   // the best first
            if ((on_piece && m.from_sq() != B.over) || (seen >> m.to_sq() & 1)) continue;
            seen |= 1ULL << m.to_sq();
            const float best = moves.front().second, worst = moves.back().second;
            const float good = best == worst ? 1 : (v - worst) / (best - worst);
            draw::rect(mini_sq(bd, m.to_sq()).inset(2), with_alpha(pal::good, 0.05f + 0.6f * good * good));
            const V2 c = mini_c(bd, m.to_sq());
            a.text.draw(Font::Bold, q * 0.3f, signed_int(100 * v), {c.x, c.y - q * 0.19f}, pal::text, Align::Center);
        }
    }
    B.draw_held(a);
    label(a, on_piece ? "Sur le plateau : la valeur apr\xC3\xA8s chaque coup de cette pi\xC3\xA8" "ce, en centi\xC3\xA8mes"
                      : "Sur le plateau : la valeur apr\xC3\xA8s le meilleur coup vers chaque case, en centi\xC3\xA8mes", {x, B.bottom}, pal::dim, 13);
    label(a, "Passe la souris sur une pi\xC3\xA8" "ce ou sur un coup", {x, B.bottom + 18 * a.s}, pal::faint, 13);
}
void lab_nnue_dev(App& a, Box b, float t) { lab_nnue(a, b, t, true); }
void lab_nnue_first(App& a, Box b, float t) { lab_nnue(a, b, t, false); }

// ── the labs of the ResNets: the network's opinion, and the filters of its first layer ──
// The AI whose network a ResNet chapter shows: the one of the course, MCTS ResNet elsewhere.
const char* resnet_of(App& a) { return a.course == "intuitive" ? "intuitive" : "resnet"; }

// The network itself, in the background (AiAgent): its value, the probability of each move, and
// the squares that matter (PolicyPlayer::insight).
void lab_resnet(App& a, Box b, float t) {
    static BoardLab B;
    static bool squares = false;        // on the board: the squares that matter, or the moves
    static uint64_t key[4] = {}, token = 0;
    static PolicyPlayer::Insight in;    // the last opinion...
    static uint64_t in_token = 0;       // ... and its position
    static std::string whose;           // the AI of this opinion
    static const Yolah first = sample_position(7, 18, 12, 40);
    const std::string id = resnet_of(a);
    const AiSpec* spec = a.ai(id);
    if (!spec || !spec->available) {
        a.text.paragraph(Font::Regular, 15 * a.s, spec ? spec->reason : id, {b.x + 20 * a.s, b.y + 20 * a.s, b.w - 40 * a.s, b.h}, pal::bad);
        return;
    }
    if (!a.course_net) {
        json cfg = game_config(*spec, 1);
        cfg["name"] = "PolicyPlayer";
        a.course_net = std::make_unique<AiAgent>(cfg);
    }
    if (whose != id) { whose = id; in_token = 0; std::fill(key, key + 4, 0); }
    B.edit(a, b, "resnet", t == 0 ? &first : nullptr, true);
    const Yolah& y = B.y;
    const Box bd = B.bd;
    const float q = bd.w / 8, x = bd.right() + 30 * a.s, w = b.right() - 20 * a.s - x;
    const uint64_t now[4] = {y.bitboard(BLACK), y.bitboard(WHITE), y.empty_bitboard(), uint64_t(y.current_player()) + 1};
    if (!std::equal(now, now + 4, key)) { std::copy(now, now + 4, key); token++; }
    a.course_net->request_insight(y, token, squares);
    if (const auto* done = a.course_net->insight(token)) { in = *done; in_token = token; }
    const bool fresh = in_token == token;
    const int turn = y.current_player() == BLACK ? 0 : 1;
    if (!in_token || (fresh && in.moves.empty())) {
        label(a, !fresh ? "Chargement du r\xC3\xA9seau..." : y.game_over() ? "Partie finie : plus aucun coup" : "Le r\xC3\xA9seau n'a pas pu \xC3\xAAtre charg\xC3\xA9", {x, bd.y}, pal::dim, 16);
        B.draw_board(a);
        B.draw_held(a);
        return;
    }
    // the value, seen from Black
    static float value = 0;
    if (fresh) value = turn == 0 ? in.value : -in.value;
    const Rgba vc = value > 0 ? C_BLACK : C_WHITE;
    label(a, "Le r\xC3\xA9seau pense :", {x, bd.y}, pal::text, 16, Font::Bold);
    label(a, strf("%+.2f", value), {x + w, bd.y - 4 * a.s}, vc, 22, Font::Bold, Align::Right);
    float yy = bd.y + 32 * a.s;
    const float mid = x + w / 2, len = std::min(1.0f, std::abs(value)) * w / 2;
    draw::round_box({x, yy, w, 14 * a.s}, 3 * a.s, hex(0xffffff, 18));
    draw::rect({value > 0 ? mid - len : mid, yy, len, 14 * a.s}, vc);
    draw::rect({mid - a.s, yy - 2 * a.s, 2 * a.s, 18 * a.s}, hex(0xffffff, 120));
    label(a, "+1 : les Noirs gagnent", {x, yy + 20 * a.s}, C_BLACK, 12);
    label(a, "\xE2\x88\x92" "1 : les Blancs gagnent", {x + w, yy + 20 * a.s}, C_WHITE, 12, Font::Regular, Align::Right);
    yy += 52 * a.s;
    // the policy: the most probable moves
    label(a, turn == 0 ? "Les coups qu'il jouerait pour les Noirs :" : "Les coups qu'il jouerait pour les Blancs :", {x, yy}, pal::text, 14, Font::Bold);
    yy += 26 * a.s;
    std::vector<size_t> best(in.moves.size());
    std::iota(best.begin(), best.end(), size_t(0));
    std::stable_sort(best.begin(), best.end(), [&](size_t i, size_t j) { return in.prob[i] > in.prob[j]; });
    const float rh = std::min(30 * a.s, (bd.bottom() - yy) / 5);
    Move pointed = Move::none();
    for (size_t i = 0; i < 5 && i < best.size(); i++, yy += rh) {
        const Move m = in.moves[best[i]];
        const float p = in.prob[best[i]];
        Box r{x - 8 * a.s, yy, w + 16 * a.s, rh};
        if (fresh && r.contains(a.in.mouse)) { pointed = m; draw::round_box(r, 6 * a.s, hex(0xffffff, 22)); }
        label(a, m == Move::none() ? tr("passe") : move_name(m), {x, yy + 4 * a.s}, pal::text, 14, Font::Mono);
        const Box bar{x + 80 * a.s, yy + rh / 2 - 5 * a.s, w - 140 * a.s, 10 * a.s};
        draw::round_box(bar, 3 * a.s, hex(0xffffff, 18));
        draw::round_box({bar.x, bar.y, std::max(2.0f, p * bar.w), bar.h}, 3 * a.s, pal::good);
        label(a, strf("%.0f %%", 100 * p), {x + w, yy + 4 * a.s}, pal::text, 14, Font::Mono, Align::Right);
    }
    // the board
    B.draw_board(a);
    const bool on_piece = B.from < 0 && B.has(y.bitboard(y.current_player()));
    auto number = [&](int s, const std::string& n) {
        const V2 c = mini_c(bd, s);
        a.text.draw(Font::Bold, q * 0.3f, n, {c.x, c.y - q * 0.19f}, pal::text, Align::Center);
    };
    if (pointed != Move::none()) move_arrow(bd, pointed, pal::accent);
    else if (fresh && B.from < 0 && squares && in.has_map) {
        float top = 0.05f;
        for (int s = 0; s < 64; s++) if (in.map_squares >> s & 1) top = std::max(top, std::abs(in.delta[s]));
        for (int s = 0; s < 64; s++) {
            if (!(in.map_squares >> s & 1)) continue;
            const float d = turn == 0 ? in.delta[s] : -in.delta[s];   // > 0: the square helps Black
            draw::rect(mini_sq(bd, s).inset(2), with_alpha(d > 0 ? C_BLACK : C_WHITE, 0.75f * std::abs(d) / top));
            if (std::abs(d) >= 0.005f) number(s, std::to_string(int(std::lround(100 * std::abs(d)))));
        }
    } else if (fresh && B.from < 0 && !squares) {
        float to[64] = {};
        for (size_t i = 0; i < in.moves.size(); i++)
            if (in.moves[i] != Move::none() && (!on_piece || in.moves[i].from_sq() == B.over)) to[in.moves[i].to_sq()] += in.prob[i];
        const float top = std::max(0.02f, *std::max_element(to, to + 64));
        for (int s = 0; s < 64; s++) {
            if (to[s] <= 0) continue;
            draw::rect(mini_sq(bd, s).inset(2), with_alpha(pal::good, 0.05f + 0.6f * to[s] / top));
            if (to[s] >= 0.005f) number(s, std::to_string(int(std::lround(100 * to[s]))));
        }
    }
    B.draw_held(a);
    const float bw = (w - 8 * a.s) / 2;
    if (a.ui.button("resnet_moves", {x, B.bottom, bw, 34 * a.s}, "Ses coups", squares ? Style::Ghost : Style::Primary, true, 13)) squares = false;
    if (a.ui.button("resnet_squares", {x + bw + 8 * a.s, B.bottom, bw, 34 * a.s}, "Les cases qui comptent", squares ? Style::Primary : Style::Ghost, true, 13)) squares = true;
    label(a, squares ? "Ce que perd le camp de cette couleur si la case devient un trou, en centi\xC3\xA8mes"
             : on_piece ? "Les chances de chaque coup de cette pi\xC3\xA8" "ce, en %" : "Les chances d'aller sur chaque case, en %",
          {x, bd.bottom() + 4 * a.s}, pal::dim, 13);
}

// The filters of the first layer, the only one that looks at the board itself: 3 × 3 weights for
// each input plane (Black, White, holes, side to move), the batch normalisation folded in the
// weights and the bias. Read from assets/courses/<network>.filters.bin (nnue/resnet_filters.py).
struct Filters {
    struct One { float w[9][4]; };          // [tap][plane], a tap = 3 * row + column of the network's planes
    std::vector<One> w;
    std::vector<float> bias, top;           // top: the largest weight, in absolute value
    std::vector<int> used;                  // those that the training kept, the largest weights on the pieces and the holes first
    explicit Filters(const fs::path& file) {
        std::ifstream f(file, std::ios::binary);
        char magic[8] = {};
        uint32_t n = 0;
        if (!f.read(magic, 8) || std::memcmp(magic, "YOLAHFLT", 8) != 0 || !f.read(reinterpret_cast<char*>(&n), 4) || n > 4096) return;
        w.resize(n);
        bias.resize(n);
        f.read(reinterpret_cast<char*>(w.data()), std::streamsize(n * sizeof(One)));
        if (!f.read(reinterpret_cast<char*>(bias.data()), std::streamsize(n * sizeof(float)))) { w.clear(); return; }
        std::vector<float> board;           // the largest weight without the plane of the side to move
        for (const One& o : w) {
            float m = 0;
            for (auto& tap : o.w) for (int p = 0; p < 3; p++) m = std::max(m, std::abs(tap[p]));
            board.push_back(m);
            for (auto& tap : o.w) m = std::max(m, std::abs(tap[3]));
            top.push_back(m);
        }
        // below 1e-5 the filters change nothing to the network's answers (measured by removing them)
        for (int i = 0; i < int(n); i++) if (top[i] > 1e-5f) used.push_back(i);
        std::stable_sort(used.begin(), used.end(), [&](int i, int j) { return board[i] > board[j]; });
    }
    // The weight for the square df files and dr ranks away. The network sees the board turned
    // (nn::encode_planes): its first row is the 8th rank, its first column the h file.
    float weight(int f, int plane, int df, int dr) const { return w[f].w[3 * (1 - dr) + 1 - df][plane]; }
    // The sum on the 3 × 3 squares around s, before the ReLU.
    float sum(int f, const Yolah& y, int s) const {
        const uint64_t planes[4] = {y.bitboard(BLACK), y.bitboard(WHITE), y.empty_bitboard(), y.current_player() == WHITE ? ~0ULL : 0};
        float v = bias[f];
        for (int dr = -1; dr <= 1; dr++)
            for (int df = -1; df <= 1; df++) {
                const int file = sq_file(s) + df, rank = sq_rank(s) + dr;
                if (file < 0 || file > 7 || rank < 0 || rank > 7) continue;
                for (int p = 0; p < 4; p++) if (planes[p] >> (rank * 8 + file) & 1) v += weight(f, p, df, dr);
            }
        return v;
    }
};

void lab_filters(App& a, Box b, float t) {
    static std::map<std::string, Filters> nets;
    static std::map<std::string, int> chosen;   // the filter shown, by network
    static BoardLab B;
    static const Yolah first = sample_position(7, 18, 12, 40);
    const AiSpec* spec = a.ai(resnet_of(a));
    const std::string net = spec && spec->config.contains("weights") ? fs::path(spec->config["weights"].get<std::string>()).stem().string() : "";
    const Filters& F = nets.try_emplace(net, g_paths.assets / "courses" / (net + ".filters.bin")).first->second;
    if (F.used.empty()) { label(a, "Filtres introuvables pour ce r\xC3\xA9seau", {b.x + 20 * a.s, b.y + 20 * a.s}, pal::bad, 15); return; }
    int& sel = chosen[net];
    const int n = int(F.used.size());
    B.edit(a, b, "filters", t == 0 ? &first : nullptr, true);
    const Box bd = B.bd;
    const float x = bd.right() + 30 * a.s, w = b.right() - 20 * a.s - x;
    const Rgba plus = pal::accent2, minus = hex(0xff7a4a);
    auto shade = [&](float v) { return mix(hex(0x283244), v > 0 ? plus : minus, std::min(1.0f, std::abs(v))); };
    // a plane of a filter, as the board shows it: the h file on the right, the 8th rank at the top
    auto kernel = [&](int f, int plane, V2 at, float cell, float gap) {
        for (int k = 0; k < 9; k++)
            draw::rect({at.x + (k % 3) * cell, at.y + (k / 3) * cell, cell - gap, cell - gap}, shade(F.weight(f, plane, k % 3 - 1, 1 - k / 3) / F.top[f]));
    };
    // the gallery: every filter used, by pages, its four planes in a square
    const float gy = bd.y + 172 * a.s, tile = 29 * a.s, cell = 3.8f * a.s;
    const int cols = std::max(1, int((w + 4 * a.s) / tile)), rows = std::max(1, int((bd.bottom() - gy) / tile)), page = sel / (cols * rows), pages = (n + cols * rows - 1) / (cols * rows);
    for (int i = page * cols * rows; i < std::min(n, (page + 1) * cols * rows); i++) {
        const int k = i - page * cols * rows;
        const Box r{x + (k % cols) * tile, gy + (k / cols) * tile, tile - 3 * a.s, tile - 3 * a.s};
        const bool h = r.contains(a.in.mouse);
        if (h) { a.ui.hovering = true; if (a.in.pressed) sel = i; }
        if (i == sel || h) draw::round_frame({r.x - 2 * a.s, r.y - 2 * a.s, r.w + 2 * a.s, r.h + 2 * a.s}, 3 * a.s, 1.5f * a.s, i == sel ? pal::accent : hex(0xffffff, 120));
        for (int p = 0; p < 4; p++) kernel(F.used[i], p, {r.x + (p % 2) * 12 * a.s, r.y + (p / 2) * 12 * a.s}, cell, 0.6f * a.s);
    }
    const float bw = (w - 8 * a.s) / 2;
    if (a.ui.button("filters_prev", {x, B.bottom, bw, 34 * a.s}, pages > 1 ? "Page pr\xC3\xA9" "c\xC3\xA9" "dente" : "Filtre pr\xC3\xA9" "c\xC3\xA9" "dent", Style::Ghost, true, 13))
        sel = pages > 1 ? (page + pages - 1) % pages * cols * rows : (sel + n - 1) % n;
    if (a.ui.button("filters_next", {x + bw + 8 * a.s, B.bottom, bw, 34 * a.s}, pages > 1 ? "Page suivante" : "Filtre suivant", Style::Ghost, true, 13))
        sel = pages > 1 ? (page + 1) % pages * cols * rows : (sel + 1) % n;
    label(a, pages > 1 ? strf("%d filtres utiles sur %d, page %d sur %d", n, int(F.w.size()), page + 1, pages) : strf("%d filtres utiles sur %d", n, int(F.w.size())), {x, bd.bottom() + 4 * a.s}, pal::dim, 13);
    label(a, "bleu : poids positif, orange : n\xC3\xA9gatif", {x + w, bd.bottom() + 4 * a.s}, pal::dim, 13, Font::Regular, Align::Right);
    // the filter chosen: its four planes, and its map on this position
    const int f = F.used[sel];
    label(a, strf("Filtre %d", sel + 1), {x, bd.y - 6 * a.s}, pal::text, 16, Font::Bold);
    const char* names[4] = {"Noirs", "Blancs", "trous", "trait"};
    const Rgba cols4[4] = {C_BLACK, C_WHITE, pal::dim, pal::dim};
    const float map_w = 136 * a.s, kw = (w - map_w - 24 * a.s) / 4, big = std::min((kw - 10 * a.s) / 3, 26 * a.s), ky = bd.y + 46 * a.s;
    for (int p = 0; p < 4; p++) {
        label(a, names[p], {x + p * kw + 1.5f * big, bd.y + 22 * a.s}, cols4[p], 13, Font::Bold, Align::Center);
        kernel(f, p, {x + p * kw, ky}, big, 2 * a.s);
    }
    const Box map{x + w - map_w, bd.y + 22 * a.s, map_w, map_w};
    label(a, "sa carte", {map.x, bd.y - 2 * a.s}, pal::text, 13, Font::Bold);
    float out[64], top = 1e-9f;
    for (int s = 0; s < 64; s++) { out[s] = F.sum(f, B.y, s); top = std::max(top, out[s]); }
    for (int s = 0; s < 64; s++) draw::rect(mini_sq(map, s).inset(1), mix(hex(0x1c2432), plus, std::max(0.0f, out[s]) / top));
    // the window: under the mouse, or sliding over the board
    const int k = int(t * 3) % 64, at = B.from >= 0 ? -1 : B.over >= 0 ? B.over : (7 - k / 8) * 8 + k % 8;
    B.draw_board(a);
    if (at >= 0) {
        const float q = bd.w / 8;
        const Box c = mini_sq(bd, at);
        const float x0 = std::max(bd.x, c.x - q), y0 = std::max(bd.y, c.y - q);
        draw::round_frame({x0, y0, std::min(bd.right(), c.right() + q) - x0, std::min(bd.bottom(), c.bottom() + q) - y0}, 4 * a.s, 3 * a.s, pal::accent);
        draw::round_frame(mini_sq(map, at), 2 * a.s, 2 * a.s, pal::accent);
        label(a, out[at] > 0 ? strf("autour de %s : %+.3f", sq_name(at).c_str(), out[at]) : strf("autour de %s : %+.3f, donc 0 (ReLU)", sq_name(at).c_str(), out[at]),
              {x, ky + 3 * big + 12 * a.s}, pal::text, 14);
    }
    B.draw_held(a);
}

// ── the end of the game when the board is cut: each side counts its own moves ──
// The longest sequence of moves of the pieces of one side, alone in their zones (a depth-first
// search: the zones shown are small). first: the move to play now.
int longest(uint64_t pieces, uint64_t holes, Move& first, std::map<std::pair<uint64_t, uint64_t>, std::pair<int, Move>>& seen) {
    if (auto it = seen.find({pieces, holes}); it != seen.end()) { first = it->second.second; return it->second.first; }
    int best = 0;
    first = Move::none();
    for (int s : squares_of(pieces))
        for (int df = -1; df <= 1; df++) for (int dr = -1; dr <= 1; dr++) {
            if (!df && !dr) continue;
            for (int f = sq_file(s) + df, r = sq_rank(s) + dr; f >= 0 && f < 8 && r >= 0 && r < 8; f += df, r += dr) {
                const int to = r * 8 + f;
                if ((pieces | holes) >> to & 1) break;
                Move next = Move::none();
                const int n = 1 + longest((pieces ^ 1ULL << s) | 1ULL << to, holes | 1ULL << s, next, seen);
                if (n > best) { best = n; first = Move(Square(s), Square(to)); }
            }
        }
    seen[{pieces, holes}] = {best, first};
    return best;
}
void anim_split(App& a, Box b, float t) {
    struct Film { std::vector<Yolah> pos; std::vector<Move> moves; int left[2] = {}; };   // the positions, and the moves between them
    static const Film film = [] {
        Film F;
        for (uint32_t seed = 1; seed < 6000 && F.pos.empty(); seed++) {
            std::mt19937 rng(seed);
            Yolah y;
            while (!y.game_over()) {
                const uint64_t free = y.free_squares(), bl = y.bitboard(BLACK), wh = y.bitboard(WHITE);
                const uint64_t zb = heuristic::floodfill(bl, free), zw = heuristic::floodfill(wh, free);
                if (!(zb & zw)) {   // cut: kept if there are enough moves to show, and not too many
                    const int nb = std::popcount(zb), nw = std::popcount(zw);
                    if (nb < 5 || nw < 5 || nb > 9 || nw > 9) break;
                    std::map<std::pair<uint64_t, uint64_t>, std::pair<int, Move>> seen;
                    Move m;
                    F.left[0] = longest(bl, ~(free | bl), m, seen);
                    F.left[1] = longest(wh, ~(free | wh), m, seen);
                    if (F.left[0] < 4 || F.left[1] < 4 || F.left[0] == F.left[1]) break;
                    F.pos.push_back(y);
                    while (!y.game_over()) {
                        const uint64_t us = y.bitboard(y.current_player());
                        longest(us, ~(y.free_squares() | us), m, seen);
                        y.play(m);
                        if (m != Move::none()) { F.moves.push_back(m); F.pos.push_back(y); }
                    }
                    break;
                }
                auto mv = legal(y);
                y.play(mv.empty() ? Move::none() : mv[rng() % mv.size()]);
            }
        }
        return F;
    }();
    if (film.pos.empty()) return;
    const float INTRO = 3.5f, STEP = 0.8f, END = 4;
    const int n = int(film.moves.size());
    t = std::fmod(t, INTRO + n * STEP + END);
    std::vector<float> at{0};
    for (int k = 0; k <= n; k++) at.push_back(INTRO + k * STEP);
    steps(a, at, INTRO + n * STEP + END);
    const int played = std::clamp(int((t - INTRO) / STEP) + (t >= INTRO ? 1 : 0), 0, n);
    const Yolah& y = film.pos[played];
    const float side = std::min(b.h - 60 * a.s, b.w * 0.45f) - 10 * a.s;
    Box bd{b.x + 34 * a.s, b.y + 50 * a.s, side, side};
    mini_board(bd, y);
    coords(a, bd);
    const uint64_t free = y.free_squares();
    const Rgba col[2] = {C_BLACK, C_WHITE};
    int done[2] = {};
    for (int i = 0; i < played; i++) done[film.pos[i].bitboard(BLACK) >> film.moves[i].from_sq() & 1 ? 0 : 1]++;
    for (int c = 0; c < 2; c++)
        for (int s : squares_of(heuristic::floodfill(y.bitboard(c == 0 ? BLACK : WHITE), free)))
            draw::rect(mini_sq(bd, s).inset(2), with_alpha(col[c], 0.45f * smooth(phase(t, 0.3f, 1.3f))));
    if (played > 0 && played <= n && t < INTRO + n * STEP) move_arrow(bd, film.moves[played - 1], pal::accent);
    step_title(a, b, t < INTRO ? "Aucune case libre n'est atteinte par les deux camps" : played < n || t < INTRO + n * STEP ? "Chacun joue dans ses zones, le plus longtemps possible" : "Le score final \xC3\xA9tait connu d'avance");
    // the moves of each side: one cell per move, filled when it is played
    const float x = bd.right() + 36 * a.s, w = b.right() - 24 * a.s - x;
    float yy = bd.y + 6 * a.s;
    for (int c = 0; c < 2; c++, yy += 78 * a.s) {
        label(a, strf(c == 0 ? "Coups restants des Noirs : %d" : "Coups restants des Blancs : %d", film.left[c] - done[c]), {x, yy}, col[c], 16, Font::Bold);
        const float cw = std::min(34 * a.s, w / film.left[c]);
        for (int i = 0; i < film.left[c]; i++) {
            Box r{x + i * cw, yy + 28 * a.s, cw - 5 * a.s, 22 * a.s};
            draw::round_box(r, 4 * a.s, i < done[c] ? with_alpha(col[c], 0.9f) : hex(0xffffff, 28));
            label(a, std::to_string(i + 1), {r.center().x, r.y + 3 * a.s}, i < done[c] ? hex(0x0b0f16) : pal::dim, 12, Font::Bold, Align::Center);
        }
    }
    // current score + a − b, seen from Black
    const int now = film.pos[0].score(uint8_t(BLACK)), total = now + film.left[0] - film.left[1];
    const std::string names[4] = {"score actuel", "coups des Noirs", "coups des Blancs", "score final"};
    const std::string nums[4] = {signed_int(float(now)), strf("+ %d", film.left[0]), strf("\xE2\x88\x92 %d", film.left[1]), strf("= %s", signed_int(float(total)).c_str())};
    const Rgba cols[4] = {pal::text, C_BLACK, C_WHITE, pal::accent};
    for (int i = 0; i < 4; i++) {
        const float cx = x + w * (i + 0.5f) / 4;
        label(a, nums[i], {cx, yy + 10 * a.s}, cols[i], 22, Font::Bold, Align::Center);
        label(a, names[i], {cx, yy + 42 * a.s}, pal::dim, 12, Font::Regular, Align::Center);
    }
}

// ── iterative deepening: depth after depth until the clock runs out ──
void anim_iterdeep(App& a, Box b, float t) {
    const float P = 11;
    t = std::fmod(t, P);
    const int nodes[8] = {28, 160, 900, 4100, 16000, 61000, 240000, 900000};
    const char* moves[8] = {"c3\xE2\x86\x92" "f6", "c3\xE2\x86\x92" "f6", "d1\xE2\x86\x92" "d5", "d1\xE2\x86\x92" "d5", "d1\xE2\x86\x92" "d5", "g7\xE2\x86\x92" "g3", "g7\xE2\x86\x92" "g3", "?"};
    const float budget = 7.5f;   // seconds of animation = the time per move
    float x0 = b.x + 140 * a.s, w = b.w - 340 * a.s, rh = (b.h - 90 * a.s) / 8;
    float clock = std::min(t, budget);
    float cum = 0;
    int finished = 0;
    std::vector<float> at{0};   // the steps: a step ends just after its depth is finished
    step_title(a, b, t < budget ? "Profondeur 1, puis 2, puis 3... tant qu'il reste du temps" : "Temps \xC3\xA9" "coul\xC3\xA9 : nous jouons le meilleur coup de la derni\xC3\xA8re profondeur termin\xC3\xA9" "e");
    for (int d = 0; d < 8; d++) {
        float need = 0.25f + std::log10(float(nodes[d])) * 0.35f * (d >= 5 ? 1.8f : 1.0f);
        float start = cum;
        cum += need;
        if (cum < budget) at.push_back(cum + 0.05f);
        float y = b.y + 54 * a.s + d * rh;
        if (clock < start) continue;
        float frac = clamp01((clock - start) / need);
        bool ok = frac >= 1;
        if (ok) finished = d + 1;
        label(a, strf("profondeur %d", d + 1), {b.x + 16 * a.s, y + 2 * a.s}, pal::dim, 14);
        float full = w * std::log10(float(nodes[d])) / 6.0f;
        draw::round_box({x0, y, full * frac, rh - 8 * a.s}, 5 * a.s, ok ? shade(pal::accent2, -0.2f) : with_alpha(pal::accent, 0.8f));
        label(a, ok ? strf("%d n\xC5\x93uds  meilleur %s", nodes[d], moves[d]) : (t >= budget ? "abandonn\xC3\xA9" "e" : "..."),
              {x0 + full * frac + 10 * a.s, y + 2 * a.s}, ok ? pal::text : pal::faint, 13, Font::Mono);
    }
    at.push_back(budget);
    steps(a, at, P);
    // the clock
    Box cb{b.x + 16 * a.s, b.bottom() - 30 * a.s, b.w - 32 * a.s, 10 * a.s};
    draw::round_box(cb, 5 * a.s, hex(0xffffff, 25));
    draw::round_box({cb.x, cb.y, cb.w * clock / budget, cb.h}, 5 * a.s, clock >= budget ? pal::bad : pal::good);
    if (t >= budget && finished > 0) label(a, strf("jou\xC3\xA9 : %s (profondeur %d)", moves[finished - 1], finished), {cb.right() - 260 * a.s, cb.y - 26 * a.s}, pal::accent, 15, Font::Bold);
}

// ── NNUE: the accumulator updated by a move, then the small layers ──
void anim_nnue(App& a, Box b, float t, bool persp) {
    static Yolah y0 = sample_position(31, 14, 6, 14);
    static Move mv = legal(y0).front();
    const float P = 12;
    t = std::fmod(t, P);
    steps(a, {0, 3.5f, 7}, P);
    Yolah y = y0;
    bool moved = t > 3.5f;
    if (moved) y.play(mv);
    float g = std::min((b.h - 80 * a.s) / 3.3f, 110 * a.s);   // grid size
    float gx = b.x + 24 * a.s, gy = b.y + 50 * a.s;
    const char* names[3] = {persp ? "nos pi\xC3\xA8" "ces" : "Noirs", persp ? "ses pi\xC3\xA8" "ces" : "Blancs", "trous"};
    bool flip = persp && y0.current_player() == WHITE;
    uint64_t bbs[3] = {y.bitboard(flip ? WHITE : BLACK), y.bitboard(flip ? BLACK : WHITE), y.empty_bitboard()};
    uint64_t prev[3] = {y0.bitboard(flip ? WHITE : BLACK), y0.bitboard(flip ? BLACK : WHITE), y0.empty_bitboard()};
    if (!persp) { bbs[0] = y.bitboard(BLACK); bbs[1] = y.bitboard(WHITE); prev[0] = y0.bitboard(BLACK); prev[1] = y0.bitboard(WHITE); }
    V2 acc_top{b.x + b.w * 0.42f, b.y + 76 * a.s};
    float acc_h = b.h - 110 * a.s, cell = acc_h / 24;
    std::vector<V2> changed_pts;
    for (int k = 0; k < 3; k++) {
        Box gb{gx, gy + k * (g + 12 * a.s), g, g};
        draw::rect(gb, hex(0x0b0f16));
        float c = g / 8;
        for (int s = 0; s < 64; s++) {
            Box r = mini_sq(gb, s).inset(1);
            bool on = bbs[k] >> s & 1, was = prev[k] >> s & 1;
            Rgba col = k == 0 ? C_BLACK : k == 1 ? C_WHITE : hex(0x9aa6b6);
            draw::rect(r, on ? col : hex(0x1d2532));
            if (moved && on != was) {
                float pulse = 0.5f + 0.5f * std::sin(t * 8);
                draw::rect(r.inset(-2), with_alpha(on ? pal::good : pal::bad, 0.5f + 0.4f * pulse));
                changed_pts.push_back(r.center());
            }
        }
        (void)c;
        label(a, names[k], {gb.right() + 8 * a.s, gb.y + g / 2 - 8 * a.s}, pal::dim, 13);
    }
    if (!persp) {   // the 193rd input: the side to move (1 for White)
        Box r{gx + g + 8 * a.s, gy + 3 * g + 24 * a.s - 16 * a.s, 14 * a.s, 14 * a.s};
        draw::rect(r, y.current_player() == WHITE ? pal::text : hex(0x1d2532));
        if (moved) {
            const bool on = y.current_player() == WHITE;
            draw::rect(r.inset(-2), with_alpha(on ? pal::good : pal::bad, 0.7f + 0.2f * std::sin(t * 8)));
            changed_pts.push_back(r.center());
        }
        label(a, "trait", {r.right() + 6 * a.s, r.y - 2 * a.s}, pal::dim, 13);
    }
    // accumulator
    for (int i = 0; i < 24; i++) {
        float v = std::sin(i * 1.7f + (moved ? 0.9f * smooth(phase(t, 4.5f, 6.0f)) : 0));
        Box r{acc_top.x, acc_top.y + i * cell, 26 * a.s, cell - 2};
        draw::rect(r, mix(hex(0x283244), v > 0 ? pal::accent : pal::accent2, std::abs(v)));
    }
    label(a, persp ? "accumulateur (1024 \xC3\x97 2 vues)" : "accumulateur (1024)", {acc_top.x - 30 * a.s, acc_top.y - 26 * a.s}, pal::text, 13, Font::Bold);
    // links
    if (t < 3.5f) {
        step_title(a, b, "D\xC3\xA9part : somme des colonnes des entr\xC3\xA9" "es allum\xC3\xA9" "es");
        float k = phase(t, 0.5f, 2.5f);
        for (int kk = 0; kk < 3; kk++) {
            Box gb{gx, gy + kk * (g + 12 * a.s), g, g};
            for (int s = 0; s < 64; s++)
                if (bbs[kk] >> s & 1) flow(mini_c(gb, s), acc_top + V2{0, acc_h * 0.5f}, k + s * 0.01f, pal::accent, 2 * a.s, 1);
        }
    } else if (t < 7.0f) {
        step_title(a, b, strf("Un coup ne change que %zu entr\xC3\xA9" "es : %zu colonnes au lieu de tout recalculer", changed_pts.size(), changed_pts.size()));
        for (V2 p : changed_pts) flow(p, acc_top + V2{0, acc_h * 0.5f}, t * 0.8f, pal::good, 3.5f * a.s, 2);
        label(a, persp ? "acc \xE2\x86\x90 acc \xE2\x88\x92 W[d\xC3\xA9part] + W[arriv\xC3\xA9" "e] + W[trou]"
                       : "acc \xE2\x86\x90 acc \xE2\x88\x92 W[d\xC3\xA9part] + W[arriv\xC3\xA9" "e] + W[trou] \xC2\xB1 W[trait]", {gx, b.bottom() - 26 * a.s}, pal::accent, 14, Font::Mono);
    } else {
        int heads = persp ? 8 : 1;
        const int holes_n = std::popcount(y.empty_bitboard());
        int hsel = persp ? holes_n * 8 / 57 : 0;
        step_title(a, b, persp ? strf("Puis les petites couches : la t\xC3\xAA" "te de la phase (%d trous)", holes_n) : "Puis les petites couches (64, 32, 3) : les trois probabilit\xC3\xA9s");
        float x1 = acc_top.x + 90 * a.s, x3 = b.right() - 90 * a.s;
        for (int h = 0; h < heads; h++) {
            float yy = b.y + 60 * a.s + (heads == 1 ? acc_h * 0.4f : h * acc_h / 8.5f);
            bool on = h == hsel;
            Box r{x1, yy, 70 * a.s, heads == 1 ? 40 * a.s : acc_h / 10};
            draw::round_box(r, 5 * a.s, on ? pal::accent : hex(0x283244));
            if (heads > 1) label(a, strf("t\xC3\xAA" "te %d", h + 1), {r.x + 8 * a.s, r.y + 2 * a.s}, on ? hex(0x1a1206) : pal::faint, 12);
            if (on) {
                flow(acc_top + V2{26 * a.s, acc_h * 0.5f}, r.center(), t, pal::accent, 3 * a.s);
                flow(r.center(), {x3 - (persp ? 0 : 90 * a.s), b.y + b.h * 0.5f}, t + 0.3f, pal::accent, 3 * a.s);
            }
        }
        // the output: one value, or the three probabilities of the first network
        const float outs[3] = {0.62f, 0.08f, 0.30f};
        const char* out_names[3] = {persp ? "valeur" : "Noirs", "nul", "Blancs"};
        const Rgba out_cols[3] = {persp ? pal::good : C_BLACK, hex(0x9aa6b6), C_WHITE};
        for (int o = 0; o < (persp ? 1 : 3); o++) {
            const float v = outs[o], step = 54 * a.s;
            Box gauge{x3 + (persp ? 0 : (o - 1.5f) * step), b.y + 70 * a.s, 22 * a.s, b.h - 140 * a.s};
            draw::round_box(gauge, 6 * a.s, hex(0xffffff, 25));
            draw::round_box({gauge.x, gauge.y + gauge.h * (1 - v), gauge.w, gauge.h * v}, 6 * a.s, out_cols[o]);
            label(a, out_names[o], {gauge.center().x, gauge.bottom() + 6 * a.s}, pal::text, 13, Font::Regular, Align::Center);
        }
    }
}
void anim_nnue193(App& a, Box b, float t) { anim_nnue(a, b, t, false); }
void anim_nnue_persp(App& a, Box b, float t) { anim_nnue(a, b, t, true); }

// ── the features network: the space measured (waves), then the network ──
void anim_features(App& a, Box b, float t) {
    static Yolah y = sample_position(41, 20, 6, 14);
    const float P = 12;
    t = std::fmod(t, P);
    float side = std::min(b.h - 60 * a.s, b.w * 0.42f);
    Box bd{b.x + 34 * a.s, b.y + 50 * a.s, side - 14 * a.s, side - 14 * a.s};
    mini_board(bd, y);
    coords(a, bd);
    uint64_t free = y.free_squares();
    int db[64], dw[64];
    king_dist_fill(y.bitboard(BLACK), free, db);
    king_dist_fill(y.bitboard(WHITE), free, dw);
    std::vector<float> at;   // each wave, then the numbers, then the network
    int last = 0;
    for (int s = 0; s < 64; s++) if (free >> s & 1 && std::min(db[s], dw[s]) < 99) last = std::max(last, std::min(db[s], dw[s]));
    for (int k = 0; k <= last && k * 0.6f < 4.9f; k++) at.push_back(k * 0.6f);
    at.push_back(5);
    at.push_back(6.5f);
    steps(a, at, P);
    int wave = int(t / 0.6f);
    int nb = 0, nw = 0;
    for (int s = 0; s < 64; s++) {
        if (!(free >> s & 1)) continue;
        int m = std::min(db[s], dw[s]);
        if (m > wave || m >= 99) continue;
        Rgba c = db[s] < dw[s] ? C_BLACK : dw[s] < db[s] ? C_WHITE : hex(0x9aa6b6);
        draw::rect(mini_sq(bd, s).inset(2), with_alpha(c, 0.45f));
        if (db[s] < dw[s]) nb++; else if (dw[s] < db[s]) nw++;
    }
    step_title(a, b, t < 5 ? "Les deux camps s'\xC3\xA9tendent en m\xC3\xAAme temps : qui arrive le premier ?" : "119 nombres calcul\xC3\xA9s sur la position \xE2\x86\x92 r\xC3\xA9seau \xE2\x86\x92 valeur");
    float x = bd.right() + 30 * a.s;
    if (t >= 5) {
        const char* f[6] = {"nos cases d'abord", "ses cases d'abord", "nos coups", "ses coups", "nos pi\xC3\xA8" "ces bloqu\xC3\xA9" "es", "zones isol\xC3\xA9" "es"};
        float vals[6] = {nb / 30.0f, nw / 30.0f, 0.55f, 0.4f, 0.1f, 0.3f};
        float k = smooth(phase(t, 5, 6.5f));
        for (int i = 0; i < 6; i++) {
            float yy = bd.y + i * 30 * a.s;
            label(a, f[i], {x, yy}, pal::dim, 13);
            draw::round_box({x + 150 * a.s, yy + 2 * a.s, 90 * a.s * clamp01(vals[i]) * k, 14 * a.s}, 4 * a.s, pal::accent2);
        }
        label(a, "... 119 caract\xC3\xA9ristiques", {x, bd.y + 6 * 30 * a.s}, pal::faint, 13);
        Box net{x + 260 * a.s, bd.y + 20 * a.s, 170 * a.s, 110 * a.s};
        if (net.right() < b.right() - 10 * a.s) {
            card(a, net, "r\xC3\xA9seau", "119 \xE2\x86\x92 256 \xE2\x86\x92 64 \xE2\x86\x92 1\nentiers 16 bits", pal::accent2, smooth(phase(t, 6.5f, 7.5f)));
            if (t > 6.5f) flow({x + 245 * a.s, bd.y + 80 * a.s}, {net.x, net.center().y}, t * 0.7f, pal::accent2, 3 * a.s);
        }
    } else {
        label(a, strf("Noirs d'abord  : %d cases", nb), {x, bd.y}, C_BLACK, 16, Font::Bold);
        label(a, strf("Blancs d'abord : %d cases", nw), {x, bd.y + 28 * a.s}, C_WHITE, 16, Font::Bold);
        label(a, "(pas de roi : un pas dans les 8 directions)", {x, bd.y + 60 * a.s}, pal::faint, 13);
    }
}

// ── the residual network: a 3×3 filter slides, 30 blocks, two heads ──
void anim_resnet(App& a, Box b, float t) {
    static Yolah y = sample_position(51, 10, 8, 16);
    const float P = 13;
    t = std::fmod(t, P);
    steps(a, {0, 5, 9}, P);
    float g = std::min(b.h - 90 * a.s, 170 * a.s);
    Box in{b.x + 34 * a.s, b.y + 56 * a.s, g, g};
    mini_board(in, y);
    coords(a, in);
    float q = g / 8;
    if (t < 5) {
        step_title(a, b, "Convolution : le m\xC3\xAAme filtre 3\xC3\x97" "3 glisse sur les 64 cases");
        int pos = int(t / 5 * 64) % 64, f = pos % 8, r = 7 - pos / 8;
        Box k{in.x + (f - 1) * q, in.y + (7 - r - 1) * q, 3 * q, 3 * q};
        draw::round_frame(k, 4 * a.s, 3 * a.s, pal::accent);
        Box out{in.right() + 60 * a.s, in.y, g, g};
        for (int s = 0; s < 64; s++) {
            int idx = (7 - sq_rank(s)) * 8 + sq_file(s);
            if (idx > pos) continue;
            float v = 0.5f + 0.5f * std::sin(s * 0.7f);
            draw::rect(mini_sq(out, s).inset(1), mix(hex(0x283244), pal::accent2, v));
        }
        flow(k.center(), mini_c(out, r * 8 + f), t * 2, pal::accent, 3 * a.s, 1);
        label(a, "une carte par filtre", {out.x, out.bottom() + 8 * a.s}, pal::dim, 13);
    } else {
        float k = smooth(phase(t, 5, 6));
        step_title(a, b, t < 9 ? "30 blocs r\xC3\xA9siduels : x + F(x), le raccourci laisse passer l'information" : "Deux t\xC3\xAA" "tes : les coups probables (politique) et la valeur");
        float x = in.right() + 30 * a.s, w = (b.w - (x - b.x) - 220 * a.s) / 6;
        for (int i = 0; i < 6; i++) {
            Box r{x + i * w, in.y + 20 * a.s, w - 14 * a.s, g - 40 * a.s};
            bool lit = int(std::fmod(t * 2.5f, 6)) == i;
            draw::round_box(r, 6 * a.s, with_alpha(lit ? pal::accent2 : hex(0x283244), k));
            label(a, i == 5 ? "..." : strf("bloc %d", i + 1), {r.center().x, r.bottom() + 6 * a.s}, with_alpha(pal::faint, k), 12, Font::Regular, Align::Center);
            // the skip connection arc
            std::vector<V2> arc;
            for (int j = 0; j <= 12; j++) {
                float u = j / 12.0f;
                arc.push_back({r.x - 7 * a.s + (r.w + 14 * a.s) * u, r.y - 6 * a.s - std::sin(u * 3.14159f) * 16 * a.s});
            }
            draw::polyline(arc, 2 * a.s, with_alpha(pal::accent, 0.6f * k));
        }
        if (t >= 9) {
            float k2 = smooth(phase(t, 9, 10));
            Box pol{b.right() - 190 * a.s, b.y + 50 * a.s, 120 * a.s, 120 * a.s};
            mini_board(pol, y, k2);
            coords(a, pol, k2);
            auto mv = legal(y);
            for (size_t i = 0; i < mv.size(); i++) {
                float p = 0.15f + 0.85f * std::pow(0.6f, float(i));
                move_arrow(pol, mv[i], with_alpha(pal::accent, k2 * p), 0.06f + 0.08f * p);
            }
            label(a, "politique : P(coup)", {pol.x, pol.bottom() + 20 * a.s}, with_alpha(pal::text, k2), 13);
            Box val{b.right() - 190 * a.s, pol.bottom() + 48 * a.s, 120 * a.s, 14 * a.s};
            draw::round_box(val, 7 * a.s, with_alpha(hex(0xffffff), 0.1f * k2));
            draw::round_box({val.x, val.y, val.w * 0.64f * k2, val.h}, 7 * a.s, pal::good);
            label(a, "valeur : 64 % de gagner", {val.x, val.bottom() + 6 * a.s}, with_alpha(pal::text, k2), 13);
        }
    }
}

// ── PUCT and batches: threads go down the tree, the leaves wait in a batch for the GPU ──
void anim_batch(App& a, Box b, float t) {
    const float P = 10;
    t = std::fmod(t, P);
    steps(a, {0, 4.8f, 6.5f}, P);
    Box area{b.x + 20 * a.s, b.y + 56 * a.s, b.w * 0.55f, b.h - 80 * a.s};
    V2 root{area.center().x, area.y + 16 * a.s};
    V2 l1[4], l2[8];
    for (int i = 0; i < 4; i++) l1[i] = {area.x + area.w * (i + 0.5f) / 4, area.y + area.h * 0.45f};
    for (int i = 0; i < 8; i++) l2[i] = {area.x + area.w * (i + 0.5f) / 8, area.y + area.h * 0.9f};
    for (int i = 0; i < 4; i++) draw::line(root, l1[i], 2 * a.s, hex(0x5c6878));
    for (int i = 0; i < 8; i++) draw::line(l1[i / 2], l2[i], 2 * a.s, hex(0x5c6878));
    const Rgba th[4] = {hex(0x7aa2ff), hex(0x4ade80), hex(0xf472b6), hex(0xfacc15)};
    const int leaf_of[4] = {1, 2, 5, 6};
    float slot_k = 0;
    int in_batch = 0;
    for (int i = 0; i < 4; i++) {
        float st = 0.5f + i * 0.6f, u = clamp01((t - st) / 1.2f);
        if (t < st) continue;
        V2 a1 = root, a2 = l1[leaf_of[i] / 2], a3 = l2[leaf_of[i]];
        V2 p = u < 0.5f ? a1 + (a2 - a1) * (u * 2) : a2 + (a3 - a2) * ((u - 0.5f) * 2);
        draw::line(a1, u < 0.5f ? p : a2, 4 * a.s, with_alpha(th[i], 0.8f));
        if (u >= 0.5f) draw::line(a2, p, 4 * a.s, with_alpha(th[i], 0.8f));
        if (t < 6.5f) draw::circle(p, 7 * a.s, th[i]);
        if (u >= 1) in_batch++;
        if (u > 0 && t < 6.5f) label(a, "\xE2\x88\x92" "1", a2 + V2{8 * a.s, -18 * a.s + i * 3 * a.s}, with_alpha(th[i], 0.9f), 12, Font::Bold);
    }
    node_disc(a, root, 14 * a.s, C_BLACK, hex(0x0b0f16), "");
    for (auto& p : l1) node_disc(a, p, 11 * a.s, C_WHITE, hex(0x0b0f16), "");
    for (auto& p : l2) node_disc(a, p, 9 * a.s, C_BLACK, hex(0x0b0f16), "");
    // the batch and the GPU
    float x = area.right() + 30 * a.s;
    Box batch{x, b.y + 70 * a.s, 4 * 34 * a.s + 10 * a.s, 44 * a.s};
    draw::round_box(batch, 8 * a.s, hex(0x0b0f16, 180));
    label(a, "lot de positions", {batch.x, batch.y - 22 * a.s}, pal::dim, 13);
    for (int i = 0; i < 4; i++) {
        Box s{batch.x + 6 * a.s + i * 34 * a.s, batch.y + 6 * a.s, 30 * a.s, 32 * a.s};
        bool full = i < in_batch && t < 6.5f;
        draw::round_box(s, 5 * a.s, full ? th[i] : hex(0xffffff, 20));
    }
    Box gpu{x, batch.bottom() + 40 * a.s, batch.w, 70 * a.s};
    float glow = t > 4.8f && t < 6.5f ? 0.5f + 0.5f * std::sin(t * 12) : 0;
    slot_k = glow;
    card(a, gpu, "GPU", "le r\xC3\xA9seau \xC3\xA9value les 4 d'un coup", pal::accent2, slot_k);
    if (t > 4.8f && t < 6.5f) flow(batch.center() + V2{0, 22 * a.s}, {gpu.center().x, gpu.y}, t * 2, pal::accent2, 3 * a.s);
    step_title(a, b, t < 4.8f ? "Plusieurs threads descendent (perte virtuelle \xE2\x88\x92" "1 : ils s'\xC3\xA9" "cartent)"
                    : t < 6.5f ? "Le lot part sur le GPU" : "Valeurs et politiques remontent, la perte virtuelle est retir\xC3\xA9" "e");
    if (t >= 6.5f) {
        float u = smooth(phase(t, 6.5f, 8.5f));
        for (int i = 0; i < 4; i++) {
            V2 a3 = l2[leaf_of[i]], a1 = root;
            draw::circle(a3 + (a1 - a3) * u, 6 * a.s, with_alpha(pal::good, 1 - u * 0.5f));
        }
    }
    label(a, "PUCT : Q + c\xC2\xB7P\xC2\xB7\xE2\x88\x9AN / (1 + n)", {x, gpu.bottom() + 24 * a.s}, pal::text, 14, Font::Mono);
}

// ── AlphaZero: the loop self-play → training → new network ──
void anim_selfplay(App& a, Box b, float t) {
    V2 c = b.center() + V2{0, 14 * a.s};
    const char* names[4] = {"Parties contre soi-m\xC3\xAAme", "Donn\xC3\xA9" "es", "Entra\xC3\xAEnement", "Nouveau r\xC3\xA9seau"};
    const char* subs[4] = {"MCTS + r\xC3\xA9seau actuel", "positions, visites du MCTS, r\xC3\xA9sultat", "politique \xE2\x86\x92 visites\nvaleur \xE2\x86\x92 r\xC3\xA9sultat", "remplace l'ancien"};
    float gen = t / 4.0f;
    int active = int(std::fmod(t, 4.0f));
    steps(a, {0, 1, 2, 3}, 4);
    auto station = [&](int i) {   // the four stations around the plot
        const float ang = (i - 1) * 3.14159f / 2;
        return c + V2{std::cos(ang) * b.w * 0.33f, std::sin(ang) * (b.h * 0.5f - 52 * a.s)};
    };
    for (int i = 0; i < 4; i++) draw::line(station(i), station(i + 1), 2 * a.s, hex(0x5c6878));   // all under the cards
    flow(station(active), station(active + 1), std::fmod(t, 1.0f), pal::accent, 4 * a.s, 2);
    for (int i = 0; i < 4; i++) {
        const V2 p = station(i);
        Box r{p.x - 95 * a.s, p.y - 34 * a.s, 190 * a.s, 68 * a.s};
        card(a, r, names[i], subs[i], i == active ? pal::accent : pal::accent2, i == active ? 1.0f : 0.0f);
    }
    step_title(a, b, strf("G\xC3\xA9n\xC3\xA9ration %d", int(gen) + 1));
    // Elo climbing in the middle
    Box plot{c.x - 100 * a.s, c.y - 40 * a.s, 200 * a.s, 80 * a.s};
    draw::round_box(plot.inset(-6 * a.s), 6 * a.s, hex(0x0b0f16, 160));
    std::vector<V2> pts;
    int n = std::min(20, int(gen) + 2);
    for (int i = 0; i < n; i++) {
        float e = 1 - std::exp(-i * 0.25f);
        pts.push_back({plot.x + plot.w * i / 19.0f, plot.bottom() - plot.h * e});
    }
    if (pts.size() > 1) draw::polyline(pts, 2.5f * a.s, pal::good);
    label(a, "force", {plot.x, plot.y - 4 * a.s}, pal::faint, 12);
}

// ── distillation: the teacher labels, the student learns ──
void anim_distill(App& a, Box b, float t) {
    Box teacher{b.x + 24 * a.s, b.y + 60 * a.s, 190 * a.s, 110 * a.s};
    Box student{b.right() - 214 * a.s, b.y + 60 * a.s, 190 * a.s, 110 * a.s};
    card(a, teacher, "Ma\xC3\xAEtre", "r\xC3\xA9seau convolutif\n30 blocs, lent, pr\xC3\xA9" "cis", pal::accent2, 0.3f);
    card(a, student, "\xC3\x89l\xC3\xA8ve : NNUE", "petit, en entiers\ntr\xC3\xA8s rapide", pal::accent, 0.3f);
    step_title(a, b, "Des millions de positions : le ma\xC3\xAEtre donne sa valeur, l'\xC3\xA9l\xC3\xA8ve apprend \xC3\xA0 la reproduire");
    for (int i = 0; i < 4; i++) {
        float u = std::fmod(t * 0.35f + i * 0.25f, 1.0f);
        V2 p = V2{teacher.right(), teacher.center().y} + (V2{student.x, student.center().y} - V2{teacher.right(), teacher.center().y}) * u;
        Box cardb{p.x - 26 * a.s, p.y - 26 * a.s, 52 * a.s, 52 * a.s};
        mini_board(cardb.inset(4 * a.s), uint64_t(0x8100001008000001ull) ^ (uint64_t(i) << 20), uint64_t(0x0100001010000080ull), uint64_t(0x0000240000660000ull) >> i, std::sin(u * 3.14159f));
        label(a, strf("%+.2f", std::sin(i * 2.1f) * 0.8f), {p.x, p.y + 30 * a.s}, with_alpha(pal::text, std::sin(u * 3.14159f)), 13, Font::Mono, Align::Center);
    }
    // the loss decreasing
    Box plot{b.x + b.w * 0.3f, b.bottom() - 110 * a.s, b.w * 0.4f, 80 * a.s};
    draw::round_box(plot.inset(-6 * a.s), 6 * a.s, hex(0x0b0f16, 160));
    std::vector<V2> pts;
    float span = std::fmod(t, 12.0f) / 12.0f;
    for (int i = 0; i <= int(60 * span); i++) {
        float u = i / 60.0f, e = 0.15f + 0.85f * std::exp(-u * 4) + 0.03f * std::sin(i * 1.3f);
        pts.push_back({plot.x + plot.w * u, plot.bottom() - plot.h * e});
    }
    if (pts.size() > 1) draw::polyline(pts, 2.5f * a.s, pal::accent);
    label(a, "erreur de l'\xC3\xA9l\xC3\xA8ve (\xC3\xA9poques)", {plot.x, plot.y - 22 * a.s}, pal::dim, 13);
    label(a, "L = 0,8\xC2\xB7(v \xE2\x88\x92 v_ma\xC3\xAEtre)\xC2\xB2 + 0,2\xC2\xB7(v \xE2\x88\x92 r\xC3\xA9sultat)\xC2\xB2", {b.center().x, b.bottom() - 22 * a.s}, pal::text, 14, Font::Mono, Align::Center);
}

// ── late move reductions ──
void anim_lmr(App& a, Box b, float t) {
    const float P = 10;
    t = std::fmod(t, P);
    std::vector<float> at{0};   // move after move, then the surprise
    for (int k = 1; k < 10; k++) at.push_back(0.3f + k * 0.5f);
    at.push_back(6);
    steps(a, at, P);
    const int n = 10, full = 8;
    const int red[n] = {0, 0, 1, 1, 2, 2, 2, 3, 3, 3};
    const int surprise = 6;   // a late move that turns out good: searched again at full depth
    step_title(a, b, t < 6 ? "Les coups tard dans l'ordre sont cherch\xC3\xA9s moins profond\xC3\xA9ment" : "Surprise : le coup 7 d\xC3\xA9passe \xCE\xB1, nous le cherchons \xC3\xA0 nouveau \xC3\xA0 pleine profondeur");
    float rh = (b.h - 80 * a.s) / n, x0 = b.x + 150 * a.s, w = b.w - 340 * a.s;
    for (int i = 0; i < n; i++) {
        float y = b.y + 54 * a.s + i * rh;
        float st = 0.3f + i * 0.5f, k = smooth(phase(t, st, st + 0.45f));
        label(a, strf("coup %d", i + 1), {b.x + 20 * a.s, y + 1 * a.s}, i < 2 ? pal::text : pal::dim, 14);
        int d = full - red[i];
        if (i == surprise && t >= 6) d = full;
        float frac = d / float(full);
        Rgba col = i == surprise && t >= 6 ? pal::accent : i < 2 ? pal::accent2 : shade(pal::accent2, -0.35f);
        draw::round_box({x0, y, w * frac * (i == surprise && t >= 6 ? 1 : k), rh - 8 * a.s}, 4 * a.s, col);
        if (k > 0.9f) label(a, strf("profondeur %d", d), {x0 + w * frac + 10 * a.s, y + 1 * a.s}, pal::faint, 13, Font::Mono);
    }
    label(a, "r = base + ln(profondeur)\xC2\xB7ln(n\xC2\xB0 du coup) / diviseur", {b.x + 20 * a.s, b.bottom() - 24 * a.s}, pal::text, 14, Font::Mono);
}

// ── aspiration windows ──
void anim_aspiration(App& a, Box b, float t) {
    const float P = 10;
    t = std::fmod(t, P);
    steps(a, {0, 2, 3.5f, 7}, P);
    Box line{b.x + 60 * a.s, b.center().y, b.w - 120 * a.s, 4 * a.s};
    draw::rect(line, hex(0x5c6878));
    auto X = [&](float v) { return line.x + line.w * (v + 100) / 200; };
    for (int v = -100; v <= 100; v += 25) {
        draw::rect({X(float(v)) - 1, line.y - 6 * a.s, 2, 16 * a.s}, hex(0x5c6878));
        label(a, std::to_string(v), {X(float(v)), line.y + 14 * a.s}, pal::faint, 12, Font::Mono, Align::Center);
    }
    float prev = 10, delta = 12, truth = 38;
    float lo = prev - delta, hi = prev + delta;
    std::string title = "Nous cherchons autour de la valeur de la profondeur pr\xC3\xA9" "c\xC3\xA9" "dente : fen\xC3\xAAtre \xC3\xA9troite, plus de coupures";
    if (t > 3.5f) { hi = prev + delta * 1.25f * 2.5f; title = "La valeur sort par le haut : nous \xC3\xA9largissons (d'un tiers \xC3\xA0 chaque \xC3\xA9" "chec) et nous recommen\xC3\xA7ons"; }
    if (t > 7) { title = "Trouv\xC3\xA9" "e dans la fen\xC3\xAAtre : valeur exacte, coup jou\xC3\xA9"; }
    step_title(a, b, title);
    draw::round_box({X(lo), line.y - 22 * a.s, X(hi) - X(lo), 48 * a.s}, 8 * a.s, with_alpha(pal::accent2, 0.25f));
    draw::round_frame({X(lo), line.y - 22 * a.s, X(hi) - X(lo), 48 * a.s}, 8 * a.s, 2 * a.s, pal::accent2);
    label(a, "pr\xC3\xA9" "c\xC3\xA9" "dente", {X(prev), line.y - 50 * a.s}, pal::dim, 13, Font::Regular, Align::Center);
    draw::circle({X(prev), line.y + 2 * a.s}, 6 * a.s, pal::dim);
    if (t > 2) {
        float shown = t < 3.5f ? hi + 4 : truth;
        draw::circle({X(shown), line.y + 2 * a.s}, 8 * a.s, t < 3.5f ? pal::bad : pal::good);
        label(a, t < 3.5f ? "\xE2\x89\xA5 " + std::to_string(int(hi)) + tr(" : \xC3\xA9" "chec haut") : "38", {X(shown), line.y - 50 * a.s}, t < 3.5f ? pal::bad : pal::good, 14, Font::Bold, Align::Center);
    }
}

// ── the cross-entropy method (the weights of the heuristic) ──
// Two of the weights as a plane; the fitness is highest at the star. Each
// iteration draws 30 sets of weights around the mean, keeps the best 15 % and
// moves the mean and the spread onto them (plus a little extra noise).
void anim_cem(App& a, Box b, float t) {
    const int iters = 5, n = 30, ne = 5;
    const float per = 2.6f, P = iters * per + 1.5f;
    t = std::fmod(t, P);
    std::vector<float> at;   // for each iteration: the draw, the elite, the new mean
    for (int k = 0; k < iters; k++) for (float u : {0.0f, 1.0f, 1.6f}) at.push_back(k * per + u);
    steps(a, at, P);
    Box pl{b.x + 40 * a.s, b.y + 50 * a.s, b.h - 90 * a.s, b.h - 90 * a.s};
    draw::round_box(pl.inset(-6 * a.s), 8 * a.s, hex(0x0b0f16, 170));
    V2 opt{0.72f, 0.3f};
    SDL_Rect prev_clip{};   // within the clip of the course window (it scrolls)
    bool had_clip = SDL_RenderClipEnabled(a.renderer) && SDL_GetRenderClipRect(a.renderer, &prev_clip);
    {
        SDL_Rect r{int(pl.x), int(pl.y), int(pl.w), int(pl.h)}, both = r;
        if (had_clip) SDL_GetRectIntersection(&r, &prev_clip, &both);
        SDL_SetRenderClipRect(a.renderer, &both);
    }
    for (int k = 6; k >= 1; k--)   // the fitness: rings around the best weights
        draw::circle({pl.x + pl.w * opt.x, pl.y + pl.h * opt.y}, pl.w * 0.11f * k, with_alpha(pal::accent2, 0.05f + 0.03f * (6 - k)));
    SDL_SetRenderClipRect(a.renderer, had_clip ? &prev_clip : nullptr);
    auto P2 = [&](V2 u) { return V2{pl.x + pl.w * u.x, pl.y + pl.h * u.y}; };
    label(a, "poids 1", {pl.center().x, pl.bottom() + 8 * a.s}, pal::faint, 12, Font::Regular, Align::Center);
    label(a, "poids 2", {pl.x - 30 * a.s, pl.center().y}, pal::faint, 12, Font::Regular, Align::Center);
    V2 mu{0.22f, 0.75f};
    float sd = 0.17f;
    int cur = std::min(iters - 1, int(t / per));
    float ft = t - cur * per;
    std::vector<V2> pts;
    std::vector<int> elite;
    for (int it = 0; it <= cur; it++) {
        std::mt19937 rng(77 + it);
        std::normal_distribution<float> g(0, 1);
        pts.clear();
        std::vector<std::pair<float, int>> fit;
        for (int i = 0; i < n; i++) {
            V2 p{std::clamp(mu.x + sd * g(rng), 0.02f, 0.98f), std::clamp(mu.y + sd * g(rng), 0.02f, 0.98f)};
            pts.push_back(p);
            V2 d = p - opt;
            fit.push_back({-(d.x * d.x + d.y * d.y) + 0.004f * g(rng), i});   // noisy: matches against MCTS
        }
        std::sort(fit.rbegin(), fit.rend());
        elite.clear();
        for (int i = 0; i < ne; i++) elite.push_back(fit[size_t(i)].second);
        if (it < cur) {
            V2 m{0, 0};
            for (int i : elite) m = m + pts[size_t(i)];
            m = m * (1.0f / ne);
            float v = 0;
            for (int i : elite) { V2 d = pts[size_t(i)] - m; v += d.x * d.x + d.y * d.y; }
            mu = m;
            sd = std::sqrt(v / (2 * ne)) + 0.02f;
        }
    }
    // the distribution of this iteration, then the samples, then the elite, then the move
    draw::ring(P2(mu), pl.w * sd * 2, 1.5f * a.s, with_alpha(pal::accent, 0.6f));
    draw::circle(P2(mu), 5 * a.s, pal::accent);
    float k1 = phase(ft, 0.1f, 0.9f), k2 = phase(ft, 1.0f, 1.4f);
    for (int i = 0; i < n; i++) {
        if (i > k1 * n) break;
        bool e = std::find(elite.begin(), elite.end(), i) != elite.end();
        Rgba c = e && k2 > 0 ? mix(hex(0xaab3c3), pal::good, k2) : with_alpha(hex(0xaab3c3), 1 - 0.6f * k2);
        draw::circle(P2(pts[size_t(i)]), (e && k2 > 0 ? 5.5f : 4.0f) * a.s, c);
    }
    if (ft > 1.6f) {   // the new mean, at the centre of the elite
        V2 m{0, 0};
        for (int i : elite) m = m + pts[size_t(i)];
        m = m * (1.0f / ne);
        float k3 = smooth(phase(ft, 1.6f, 2.3f));
        draw::arrow(P2(mu), P2(mu + (m - mu) * k3), 2.5f * a.s, pal::good);
    }
    draw::circle(P2(opt), 7 * a.s, hex(0xffd166));
    draw::ring(P2(opt), 11 * a.s, 1.5f * a.s, hex(0xffd166));
    step_title(a, b, ft < 1.0f ? strf("It\xC3\xA9ration %d : 30 jeux de poids tir\xC3\xA9s autour de la moyenne", cur + 1)
                 : ft < 1.6f ? "Chacun joue contre MCTS : nous gardons les 15 % qui gagnent le plus (l'\xC3\xA9lite)"
                             : "Nouvelle moyenne et nouvel \xC3\xA9" "cart sur l'\xC3\xA9lite : la distribution se resserre");
    float tx = pl.right() + 40 * a.s, ty = pl.y + 10 * a.s, tw = b.right() - tx - 20 * a.s;
    a.text.paragraph(Font::Regular, 14 * a.s, "Chaque point est un jeu complet de 46 poids (ici, deux seulement sont dessin\xC3\xA9s). "
                     "Sa note : environ 580 parties d'un minimax qui utilise ces poids contre MCTS, avec les deux couleurs, "
                     "100 000 points par victoire, moins par d\xC3\xA9" "faite, plus l'\xC3\xA9" "cart de score.", {tx, ty, tw, 200 * a.s}, pal::dim);
    label(a, strf("\xC3\xA9" "cart-type : %.2f", sd), {tx, pl.bottom() - 24 * a.s}, pal::text, 14, Font::Mono);
}

// ── the genealogy of the AIs: who learnt from whom ──
void anim_lineage(App& a, Box b, float t) {
    struct N { const char* title; const char* sub; float x, y; Rgba c; };
    const N nodes[] = {
        {"Heuristique + CEM", "mai-sept. 2024 : 46 poids appris contre MCTS", 0.13f, 0.14f, pal::accent2},
        {"Bon minimax (Minimax)", "juillet 2024 : profondeur it\xC3\xA9rative, table, r\xC3\xA9" "ductions, 9 c\xC5\x93urs", 0.13f, 0.47f, pal::accent2},
        {"Parties du minimax", "oct. 2024 : contre lui-m\xC3\xAAme, 1 s par coup, 2 \xC3\xA0 9 premiers coups au hasard", 0.13f, 0.80f, hex(0xaab3c3)},
        {"Premier NNUE", "oct. 2024 \xE2\x86\x92 mai 2025 : 193 entr\xC3\xA9" "es, gagne / nul / perd, puis en entiers", 0.38f, 0.80f, pal::accent},
        {"Parties du minimax NNUE", "d\xC3\xA9" "c. 2025 - mars 2026 : 15 s par coup, 1 c\xC5\x93ur", 0.38f, 0.47f, hex(0xaab3c3)},
        {"R\xC3\xA9seau de caract\xC3\xA9ristiques", "mars-avril 2026 : caract\xC3\xA9ristiques calcul\xC3\xA9" "es, cherch\xC3\xA9" "es aussi avec un LLM", 0.38f, 0.14f, pal::accent},
        {"ResNet supervis\xC3\xA9", "mai 2026 : 30 blocs \xC3\x97 256, valeur et coups, appris sur ces parties", 0.63f, 0.47f, pal::good},
        {"Distillation", "juillet 2026 : le ResNet ma\xC3\xAEtre ; \xC3\xA9l\xC3\xA8ves : le NNUE 193 et le r\xC3\xA9seau de caract\xC3\xA9ristiques", 0.87f, 0.14f, pal::accent},
        {"AlphaZero", "sept. 2026 : joue contre lui-m\xC3\xAAme, part du ResNet", 0.87f, 0.47f, pal::accent},
        {"NNUE perspective (dev)", "oct. 2026 : distill\xC3\xA9 d'AlphaZero, recherche retravaill\xC3\xA9" "e", 0.87f, 0.80f, pal::good},
        {"ResNet intuitif", "d\xC3\xA9" "c. 2026 : 30 blocs \xC3\x97 512, joue sans recherche", 0.63f, 0.14f, pal::accent},
        {"MCTS NNUE", "d\xC3\xA9" "c. 2025 : l'arbre du MCTS, le premier NNUE juge les feuilles", 0.63f, 0.80f, pal::accent},
    };
    const int E[][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {4, 6}, {6, 7}, {6, 8}, {8, 9}, {4, 10}, {3, 11}};
    const int nn = int(sizeof(nodes) / sizeof(nodes[0])), ne = int(sizeof(E) / sizeof(E[0]));
    const float P = 16;
    float tt = std::fmod(t, P);
    std::vector<float> at{0};   // one box, with the arrow that leads to it, at each step
    for (int k = 0; k + 1 < nn; k++) at.push_back(k * 0.9f + 0.55f);
    steps(a, at, P);
    float bw = std::min(200 * a.s, b.w * 0.22f), bh = 84 * a.s;
    auto box = [&](int i) { return Box{b.x + b.w * nodes[i].x - bw / 2, b.y + 30 * a.s + (b.h - 60 * a.s) * nodes[i].y - bh / 2, bw, bh}; };
    auto edge_pt = [&](Box r, V2 to) {   // where the segment from the centre to `to` leaves the box
        V2 c = r.center(), d = to - c;
        float kx = std::abs(d.x) > 1e-3f ? (r.w / 2) / std::abs(d.x) : 1e9f, ky = std::abs(d.y) > 1e-3f ? (r.h / 2) / std::abs(d.y) : 1e9f;
        return c + d * std::min(kx, ky);
    };
    for (int e = 0; e < ne; e++) {
        float k = smooth(phase(tt, 0.5f + e * 0.9f, 1.1f + e * 0.9f));
        if (k <= 0) continue;
        Box ra = box(E[e][0]), rb = box(E[e][1]);
        V2 p = edge_pt(ra, rb.center()), q = edge_pt(rb, ra.center());
        draw::arrow(p, p + (q - p) * k, 2 * a.s, with_alpha(hex(0x5c6878), 0.9f));
        if (k >= 1) flow(p, q, tt * 0.5f + e * 0.13f, pal::accent, 3 * a.s, 2);
    }
    for (int i = 0; i < nn; i++) {
        float k = smooth(phase(tt, i * 0.9f, i * 0.9f + 0.6f));
        if (k <= 0) continue;
        Box r = box(i);
        r.y += (1 - k) * 10 * a.s;
        card(a, r, nodes[i].title, nodes[i].sub, nodes[i].c, 0.3f * k);
    }
}

// The registry: anim name → drawing function.
using AnimFn = void (*)(App&, Box, float);
const std::map<std::string, AnimFn>& anims() {
    static const std::map<std::string, AnimFn> m = {
        {"random", anim_random}, {"monte_carlo", anim_monte_carlo}, {"minimax", anim_minimax}, {"alphabeta", anim_alphabeta},
        {"mcts", anim_mcts}, {"heuristic", anim_heuristic}, {"heuristic_lab", lab_heuristic}, {"nnue_lab", lab_nnue_dev}, {"nnue193_lab", lab_nnue_first}, {"resnet_lab", lab_resnet}, {"filters_lab", lab_filters}, {"iterdeep", anim_iterdeep}, {"split", anim_split}, {"nnue193", anim_nnue193},
        {"nnue_persp", anim_nnue_persp}, {"features", anim_features}, {"resnet", anim_resnet}, {"batch", anim_batch},
        {"selfplay", anim_selfplay}, {"distill", anim_distill}, {"lmr", anim_lmr}, {"aspiration", anim_aspiration},
        {"cem", anim_cem}, {"lineage", anim_lineage}};
    return m;
}

// The blocks that the reader handles with the mouse: no pause, a restart button only.
bool is_lab(const std::string& anim) { return anim.ends_with("_lab"); }

// Pseudo-code colouring: keywords, comments, numbers.
bool is_keyword(const std::string& w) {
    static const std::set<std::string> k = {"fonction", "si", "sinon", "alors", "pour", "chaque", "dans", "tant", "que", "retourner", "fin",
                                            "faire", "et", "ou", "non", "r\xC3\xA9p\xC3\xA9ter", "jusqu'\xC3\xA0", "de", "\xC3\xA0", "vrai", "faux",
                                            // the English of the pseudo-code (@@I18N)
                                            "function", "if", "else", "then", "for", "each", "in", "while", "return", "end", "do",
                                            "and", "or", "not", "repeat", "until", "from", "to", "true", "false"};
    return k.count(w) > 0;
}
void code_line(App& a, const std::string& line0, V2 p, float fs) {
    const std::string line = tr(line0);     // the whole line translated, then drawn word by word
    size_t cpos = line.find("//");
    std::string code = cpos == std::string::npos ? line : line.substr(0, cpos);
    float x = p.x;
    size_t i = 0;
    while (i < code.size()) {
        size_t j = i;
        auto word_char = [&](unsigned char c) { return std::isalnum(c) || c == '_' || c == '\'' || c >= 0x80; };
        if (word_char(code[i])) while (j < code.size() && word_char(code[j])) j++;
        else j = i + 1;
        std::string tok = code.substr(i, j - i);
        Rgba col = is_keyword(tok) ? pal::accent : std::isdigit((unsigned char)tok[0]) ? hex(0xc4a7ff) : hex(0xdfe6ef);
        x += a.text.draw(Font::Mono, fs, tok, {x, p.y}, col);
        i = j;
    }
    if (cpos != std::string::npos) a.text.draw(Font::Mono, fs, line.substr(cpos), {x, p.y}, hex(0x7f8ea3));
}

}   // namespace course

// The course window, drawn above the scene (SDL_AppIterate) while a.course is set.
void draw_course(App& a) {
    using namespace course;
    const float s = a.s;
    auto it = a.courses.plans.find(a.course);
    const AiSpec* spec = a.ai(a.course);
    draw::rect({0, 0, float(a.w), float(a.h)}, hex(0x05070b, 200));
    Box win{40 * s, 30 * s, a.w - 80 * s, a.h - 60 * s};
    draw::shadow({win.x, win.y + 10 * s, win.w, win.h}, 22 * s, 40 * s, hex(0x000000, 160));
    draw::round_box(win, 22 * s, hex(0x161c26), hex(0x10151d));
    draw::round_frame(win, 22 * s, 1, pal::panel_border);
    bool close = a.ui.button("course_close", {win.right() - 150 * s, win.y + 20 * s, 126 * s, 44 * s}, "Fermer", Style::Ghost, true, 17)
                 || a.in.key(SDLK_ESCAPE);
    if (close) { a.in.eat(SDLK_ESCAPE); a.course.clear(); a.course_net.reset(); return; }
    // the chapters
    std::vector<const CourseChapter*> chs;
    if (it != a.courses.plans.end())
        for (auto& id : it->second) {
            auto c = a.courses.chapters.find(id);
            if (c != a.courses.chapters.end()) chs.push_back(&c->second);
        }
    // table of contents (left), content (right)
    Box toc{win.x + 24 * s, win.y + 90 * s, 250 * s, win.h - 110 * s};
    Box view{toc.right() + 28 * s, win.y + 20 * s, win.right() - toc.right() - 70 * s, win.h - 40 * s};
    // The header (left top): the AI.
    if (spec) {
        draw_piece(a.themed_sprite(spec->id, BLACK), BLACK, {win.x + 54 * s, win.y + 48 * s}, 26 * s, 0, a.time);
        a.text.draw(Font::Title, 18 * s, "Comprendre", {win.x + 92 * s, win.y + 24 * s}, pal::dim);
        a.text.draw(Font::Black, 20 * s, spec->name, {win.x + 92 * s, win.y + 46 * s}, pal::text);
    }
    // Layout: the y of every block (design: measured each frame, the texts wrap to the width).
    const float W = std::min(view.w - 30 * s, 980 * s);
    const float fs_p = 17 * s, fs_code = 15 * s;
    struct Item { int ch; const CourseBlock* b; float y, h; };
    std::vector<Item> items;
    std::vector<float> ch_y;
    float y = 0;
    // the summary
    float sum_h = 0;
    std::string summary = spec ? spec->description : "";
    if (spec) {
        sum_h = 64 * s + a.text.wrap(Font::Regular, 18 * s, summary, W - 40 * s).size() * a.text.line_height(Font::Regular, 18 * s) * 1.3f / 1.2f + 50 * s;
    }
    y += sum_h + 20 * s;
    for (size_t c = 0; c < chs.size(); c++) {
        ch_y.push_back(y);
        y += 64 * s;
        for (auto& b : chs[c]->blocks) {
            float h = 0;
            if (b.kind == "h") h = 44 * s;
            else if (b.kind == "p") h = a.text.wrap(Font::Regular, fs_p, b.text, W).size() * a.text.line_height(Font::Regular, fs_p) * 1.4f / 1.2f + 12 * s;
            else if (b.kind == "tip") h = a.text.wrap(Font::Regular, 16 * s, b.text, W - 50 * s).size() * a.text.line_height(Font::Regular, 16 * s) * 1.35f / 1.2f + 34 * s;
            else if (b.kind == "list") {
                for (auto& l : b.lines) h += a.text.wrap(Font::Regular, fs_p, l, W - 30 * s).size() * a.text.line_height(Font::Regular, fs_p) * 1.35f / 1.2f + 6 * s;
                h += 10 * s;
            } else if (b.kind == "code") h = b.lines.size() * a.text.line_height(Font::Mono, fs_code) * 1.3f + 40 * s;
            else if (b.kind == "anim") h = b.height * s + 50 * s + (b.text.empty() ? 0 : 30 * s);
            items.push_back({int(c), &b, y, h});
            y += h + 10 * s;
        }
        y += 30 * s;
    }
    const float content_h = y;
    if (!a.course_seek.empty()) {   // tests (--course-anim NAME): scroll to that animation
        for (auto& itm : items)
            if (itm.b->kind == "anim" && itm.b->anim == a.course_seek) { a.course_target = a.course_scroll = itm.y - 20 * s; break; }
        a.course_seek.clear();
    }
    const float max_scroll = std::max(0.0f, content_h - view.h + 40 * s);
    // scrolling: wheel, keys, the bar
    if (view.contains(a.in.mouse)) a.course_target -= a.in.wheel * 90 * s;
    if (a.in.key(SDLK_DOWN)) a.course_target += 60 * s;
    if (a.in.key(SDLK_UP)) a.course_target -= 60 * s;
    if (a.in.key(SDLK_PAGEDOWN) || a.in.key(SDLK_SPACE)) a.course_target += view.h * 0.85f;
    if (a.in.key(SDLK_PAGEUP)) a.course_target -= view.h * 0.85f;
    if (a.in.key(SDLK_HOME)) a.course_target = 0;
    if (a.in.key(SDLK_END)) a.course_target = max_scroll;
    Box track{view.right() + 18 * s, view.y + 10 * s, 10 * s, view.h - 20 * s};
    float thumb_h = std::max(50 * s, track.h * std::min(1.0f, view.h / std::max(content_h, 1.0f)));
    float thumb_y = track.y + (track.h - thumb_h) * (max_scroll > 0 ? a.course_scroll / max_scroll : 0);
    Box thumb{track.x - 3 * s, thumb_y, track.w + 6 * s, thumb_h};
    Box hit{track.x - 12 * s, track.y, track.w + 24 * s, track.h};
    if (a.in.pressed && hit.contains(a.in.mouse)) {
        a.course_drag = true;
        a.course_drag_dy = thumb.contains(a.in.mouse) ? a.in.mouse.y - thumb_y : thumb_h / 2;
    }
    if (!a.in.down) a.course_drag = false;
    if (a.course_drag && track.h > thumb_h) {
        a.course_target = (a.in.mouse.y - a.course_drag_dy - track.y) / (track.h - thumb_h) * max_scroll;
        a.course_scroll = std::clamp(a.course_target, 0.0f, max_scroll);
    }
    a.course_target = std::clamp(a.course_target, 0.0f, max_scroll);
    a.course_scroll += (a.course_target - a.course_scroll) * std::min(1.0f, float(a.dt) * 14);
    if (std::abs(a.course_target - a.course_scroll) < 0.5f) a.course_scroll = a.course_target;
    if (a.ui.hover(hit)) a.ui.hovering = true;
    draw::round_box(track, 5 * s, hex(0xffffff, 18));
    draw::round_box(thumb, 8 * s, a.course_drag || a.ui.hover(thumb) ? pal::accent : hex(0xffffff, 90));
    // the table of contents
    int current = 0;
    for (size_t c = 0; c < ch_y.size(); c++) if (a.course_scroll + 80 * s >= ch_y[c]) current = int(c);
    float ty = toc.y;
    {
        Box r{toc.x, ty, toc.w, 34 * s};
        bool h = a.ui.hover(r);
        if (h) a.ui.hovering = true;
        if (h && a.in.released) a.course_target = 0;
        a.text.draw(Font::Bold, 15 * s, "R\xC3\xA9sum\xC3\xA9", {r.x + 12 * s, r.y + 8 * s}, a.course_scroll < sum_h * 0.5f ? pal::accent : h ? pal::text : pal::dim);
        ty += 38 * s;
    }
    for (size_t c = 0; c < chs.size(); c++) {
        auto lines = a.text.wrap(Font::Bold, 15 * s, strf("%zu. ", c + 1) + tr(chs[c]->title), toc.w - 24 * s);
        Box r{toc.x, ty, toc.w, lines.size() * 21 * s + 14 * s};
        bool h = a.ui.hover(r), on = int(c) == current && a.course_scroll >= sum_h * 0.5f;
        if (h) a.ui.hovering = true;
        if (on) draw::round_box(r, 8 * s, with_alpha(pal::accent, 0.12f));
        if (on) draw::rect({r.x, r.y + 6 * s, 3 * s, r.h - 12 * s}, pal::accent);
        if (h && a.in.released) a.course_target = ch_y[c] - 10 * s;
        float ly = r.y + 7 * s;
        for (auto& l : lines) { a.text.draw(Font::Bold, 15 * s, l, {r.x + 14 * s, ly}, on ? pal::text : h ? pal::text : pal::dim); ly += 21 * s; }
        ty += r.h + 4 * s;
    }
    // the content, clipped to the view
    draw::clip(&view);
    const float x = view.x + std::max(0.0f, (view.w - 30 * s - W) / 2), top = view.y + 20 * s - a.course_scroll;
    if (spec) {
        Box sb{x, top, W, sum_h};
        draw::round_box(sb, 16 * s, hex(0x1d2532), hex(0x171d28));
        a.text.draw(Font::Title, 30 * s, spec->name, {sb.x + 20 * s, sb.y + 16 * s}, pal::text);
        a.text.draw(Font::Regular, 16 * s, tr(spec->family) + " \xE2\x80\xA2 " + elo_label(*spec, json()), {sb.right() - 20 * s, sb.y + 28 * s}, pal::accent, Align::Right);
        a.text.paragraph(Font::Regular, 18 * s, summary, {sb.x + 20 * s, sb.y + 64 * s, W - 40 * s, sum_h}, pal::text, 1.3f);
    }
    for (size_t c = 0; c < chs.size(); c++) {
        float cy = top + ch_y[c];
        if (cy > view.bottom() || cy + 64 * s < view.y) continue;
        a.text.draw(Font::Title, 26 * s, strf("%zu. ", c + 1) + tr(chs[c]->title), {x, cy + 14 * s}, pal::text);
        draw::rect({x, cy + 54 * s, W, 2 * s}, with_alpha(pal::accent, 0.5f));
    }
    std::set<std::string> visible;
    int key_anim = -1;   // the animation the arrow keys lead: the nearest to the middle of the view
    float nearest = view.h / 2;
    for (size_t i = 0; i < items.size(); i++) {
        const float far = std::abs(top + items[i].y + items[i].h / 2 - view.center().y);
        if (items[i].b->kind == "anim" && !is_lab(items[i].b->anim) && far < nearest) { nearest = far; key_anim = int(i); }
    }
    for (size_t i = 0; i < items.size(); i++) {
        const Item& itm = items[i];
        float by = top + itm.y;
        if (by > view.bottom() || by + itm.h < view.y) continue;
        const CourseBlock& b = *itm.b;
        if (b.kind == "h") a.text.draw(Font::Black, 21 * s, b.text, {x, by + 10 * s}, pal::accent);
        else if (b.kind == "p") a.text.paragraph(Font::Regular, fs_p, b.text, {x, by, W, itm.h + 10 * s}, hex(0xd9e0ea), 1.4f);
        else if (b.kind == "tip") {
            Box r{x, by, W, itm.h};
            draw::round_box(r, 10 * s, with_alpha(pal::accent2, 0.08f));
            draw::rect({r.x, r.y + 8 * s, 4 * s, r.h - 16 * s}, pal::accent2);
            a.text.paragraph(Font::Regular, 16 * s, b.text, {r.x + 28 * s, r.y + 16 * s, W - 50 * s, r.h}, pal::text, 1.35f);
        } else if (b.kind == "list") {
            float ly = by;
            for (auto& l : b.lines) {
                draw::circle({x + 10 * s, ly + 12 * s}, 3.5f * s, pal::accent);
                float h = a.text.paragraph(Font::Regular, fs_p, l, {x + 28 * s, ly, W - 30 * s, 1000 * s}, hex(0xd9e0ea), 1.35f);
                ly += h + 6 * s;
            }
        } else if (b.kind == "code") {
            Box r{x, by, W, itm.h};
            draw::round_box(r, 10 * s, hex(0x0b0f16), hex(0x090c12));
            draw::round_frame(r, 10 * s, 1, hex(0xffffff, 20));
            float lh = a.text.line_height(Font::Mono, fs_code) * 1.3f, ly = r.y + 20 * s;
            for (auto& l : b.lines) { code_line(a, l, {r.x + 22 * s, ly}, fs_code); ly += lh; }
        } else if (b.kind == "anim") {
            Box r{x, by, W, b.height * s + 40 * s};
            draw::round_box(r, 12 * s, hex(0x121822), hex(0x0d1219));
            draw::round_frame(r, 12 * s, 1, hex(0xffffff, 22));
            std::string key = std::to_string(itm.ch) + ":" + std::to_string(i);
            visible.insert(key);
            const bool lab = is_lab(b.anim);
            bool paused = a.course_paused.count(key) > 0;
            // controls: the step before, pause / play, the next step, restart
            auto cell = [&](int k) { return Box{r.right() - (50 + 42 * k) * s, r.y + 10 * s, 36 * s, 30 * s}; };   // k: from the right
            const Box rb = cell(0), nb = cell(1), bb = cell(3);
            auto over = [&](Box c) { return a.ui.hover(c) && view.contains(a.in.mouse); };
            auto it2 = anims().find(b.anim);
            Box inner{r.x + 6 * s, r.y + 34 * s, r.w - 12 * s, r.h - 40 * s};
            draw::clip(nullptr);
            Box cl{std::max(view.x, r.x), std::max(view.y, r.y), 0, 0};
            cl.w = std::min(view.right(), r.right()) - cl.x;
            cl.h = std::min(view.bottom(), r.bottom()) - cl.y;
            draw::clip(&cl);
            const V2 mouse = a.in.mouse;
            if (!view.contains(mouse)) a.in.mouse = {-1, -1};   // a lab does not see the mouse outside the text
            a.course_steps = {};
            if (it2 != anims().end()) it2->second(a, inner, a.course_clock[key]);
            else a.text.draw(Font::Regular, 15 * s, tr("animation inconnue : ") + b.anim, {inner.x + 20 * s, inner.y + 20 * s}, pal::bad);
            a.in.mouse = mouse;
            const App::CourseSteps& st = a.course_steps;
            const int n_steps = int(st.at.size());
            const bool by_step = !lab && n_steps > 1;   // (an animation without steps: pause only)
            const Box pb = cell(by_step ? 2 : 1);
            const bool hp = !lab && over(pb), hr = over(rb), hn = by_step && over(nb), hb = by_step && over(bb);
            const bool on_anim = !lab && !hp && !hr && !hn && !hb && over(r);
            float& clock = a.course_clock[key];
            if ((hp || on_anim) && a.in.released) {
                if (paused) a.course_paused.erase(key); else a.course_paused.insert(key);
                a.course_stop.erase(key);
                paused = !paused;
            }
            if (hr && a.in.released) { clock = 0; a.course_paused.erase(key); a.course_stop.erase(key); paused = false; }
            if (hp || hr || hn || hb) a.ui.hovering = true;
            int step = 0;   // the current one
            if (by_step) {
                const float EPS = 0.01f;
                auto begin = [&](int k) { return k < n_steps ? st.at[k] : st.period; };
                auto find = [&](float in) { int k = 0; while (k + 1 < n_steps && in >= st.at[k + 1]) k++; return k; };
                const bool keys = int(i) == key_anim;   // the arrow keys: the animation in the middle of the view
                if ((hn && a.in.released) || (keys && a.in.key(SDLK_RIGHT))) {   // plays one step, then pauses
                    if (auto stop = a.course_stop.find(key); stop != a.course_stop.end()) clock = stop->second;   // the step being played: finished at once
                    const float base = std::floor(clock / st.period) * st.period;
                    int k = find(clock - base);
                    if (!paused || begin(k + 1) - (clock - base) < 0.05f) clock = base + begin(++k);   // else the rest of this step
                    a.course_stop[key] = base + begin(k + 1) - EPS;
                    if (k == n_steps) a.course_stop[key] = base + st.period + begin(1) - EPS;   // the first step again
                    a.course_paused.erase(key);
                    paused = false;
                }
                if ((hb && a.in.released) || (keys && a.in.key(SDLK_LEFT))) {    // the end of the step before
                    const float base = std::floor(clock / st.period) * st.period;
                    clock = std::max(0.0f, base + st.at[find(clock - base)] - EPS);
                    a.course_stop.erase(key);
                    a.course_paused.insert(key);
                    paused = true;
                }
                step = find(std::fmod(clock, st.period));
            }
            if (!lab) draw::round_box(pb, 8 * s, hp ? hex(0xffffff, 50) : hex(0xffffff, 22));
            draw::round_box(rb, 8 * s, hr ? hex(0xffffff, 50) : hex(0xffffff, 22));
            for (int side : {-1, 1}) {   // the arrows of the steps: a triangle against a bar
                if (!by_step) break;
                const Box c = side > 0 ? nb : bb;
                const V2 m = c.center();
                draw::round_box(c, 8 * s, (side > 0 ? hn : hb) ? hex(0xffffff, 50) : hex(0xffffff, 22));
                const V2 tip = m + V2{side * 4 * s, 0}, up = m + V2{-side * 7 * s, -7 * s}, down = m + V2{-side * 7 * s, 7 * s};
                if (side > 0) draw::poly({up, tip, down}, pal::text); else draw::poly({up, down, tip}, pal::text);
                draw::rect({m.x + side * 6 * s - 1.5f * s, m.y - 7 * s, 3 * s, 14 * s}, pal::text);
            }
            V2 pc = pb.center(), rc = rb.center();
            if (!lab && paused) draw::poly({pc + V2{-5 * s, -8 * s}, pc + V2{9 * s, 0}, pc + V2{-5 * s, 8 * s}}, pal::accent);
            else if (!lab) { draw::rect({pc.x - 6 * s, pc.y - 7 * s, 4 * s, 14 * s}, pal::text); draw::rect({pc.x + 2 * s, pc.y - 7 * s, 4 * s, 14 * s}, pal::text); }
            std::vector<V2> arc;
            for (int k = 0; k <= 16; k++) { float an = 0.6f + k / 16.0f * 4.9f; arc.push_back(rc + V2{std::cos(an), std::sin(an)} * (7 * s)); }
            draw::polyline(arc, 2 * s, pal::text);
            draw::poly({arc.back() + V2{-4 * s, -3 * s}, arc.back() + V2{4 * s, -4 * s}, arc.back() + V2{1 * s, 4 * s}}, pal::text);
            if (by_step) a.text.draw(Font::Bold, 13 * s, strf("%d / %d", step + 1, n_steps), {bb.x - 10 * s, bb.y + 7 * s}, paused ? pal::accent : pal::dim, Align::Right);
            else if (paused) a.text.draw(Font::Bold, 13 * s, "en pause", {pb.x - 10 * s, pb.y + 7 * s}, pal::accent, Align::Right);
            draw::clip(nullptr);
            draw::clip(&view);
            if (!b.text.empty()) a.text.paragraph(Font::Regular, 14 * s, b.text, {x + 6 * s, r.bottom() + 8 * s, W - 12 * s, 40 * s}, pal::dim, 1.25f);
            if (!paused) clock += float(a.dt);
            if (auto stop = a.course_stop.find(key); stop != a.course_stop.end() && clock >= stop->second) {   // the step is over
                clock = stop->second;
                a.course_stop.erase(stop);
                a.course_paused.insert(key);
            }
            clock = std::max(clock, a.course_t_offset);
        }
    }
    draw::clip(nullptr);
    (void)visible;
    if (chs.empty()) a.text.paragraph(Font::Regular, 17 * s, "Pas encore de cours pour cette IA.", {x, top + sum_h + 40 * s, W, 60 * s}, pal::dim);
}

// ─── @@SCENE_MENU ───────────────────────────────────────────────────────────
void scene_menu(App& a) {
    const float s = a.s;
    draw_background(a);
    // Pieces drifting around the title: the human and the sprites of the roster, each
    // figurine once (the puzzles' solver shares the dev player's: it is left out then).
    std::vector<std::string> who{"human"};
    std::vector<const SpriteDef*> seen{&a.themed_sprite("human", BLACK)};
    for (auto& ai : a.roster) {
        const SpriteDef* sp = &a.themed_sprite(ai.id, BLACK);
        if (std::find(seen.begin(), seen.end(), sp) != seen.end()) continue;
        seen.push_back(sp);
        who.push_back(ai.id);
    }
    const int n = int(who.size());
    for (int i = 0; i < n; i++) {
        float ang = float(a.time) * 0.12f + i * 2 * float(M_PI) / n;
        float rx = a.w * 0.40f, ry = a.h * 0.36f;
        V2 c{a.w * 0.5f + std::cos(ang) * rx, a.h * 0.55f + std::sin(ang) * ry};
        // Faded out when passing behind the title and the buttons.
        float fade = smoothstep(260 * s, 420 * s, std::abs(c.x - a.w * 0.5f));
        if (fade <= 0.01f) continue;
        const SpriteDef& sp = a.themed_sprite(who[i], i % 2 ? WHITE : BLACK);
        draw_piece(sp, i % 2 ? WHITE : BLACK, c, (36 + 6 * std::sin(float(a.time) + i)) * s, 0.4f, a.time, 0.9f * fade, i == 0);
    }
    // Title on a soft light.
    V2 tp{a.w * 0.5f, 75 * s};
    draw::circle({a.w * 0.5f, 150 * s}, 330 * s, with_alpha(a.theme().accent, 0.16f), with_alpha(a.theme().accent, 0), 0);
    a.text.draw_shadowed(Font::Title, 140 * s, "YOLAH", tp, pal::text, Align::Center, hex(0x000000, 150), 6 * s);

    struct Item { const char* label; std::function<void()> act; Style st; };
    std::vector<Item> items = {
        {"Jouer", [&] {   // from the menu, the new-game screen starts from its defaults (not from the last game's)
            const Settings d;
            a.settings.black = d.black;
            a.settings.white = d.white;
            a.settings.time_index = d.time_index;
            a.settings.custom_time = d.custom_time;
            a.settings.show_eval = d.show_eval;
            a.settings.show_hint = d.show_hint;
            a.settings.baby = d.baby;
            for (int side : {BLACK, WHITE}) { a.settings.handicap[side] = d.handicap[side]; a.settings.bonus[side] = d.bonus[side]; }
            a.go(Scene::Setup);
        }, Style::Primary},
        {"Campagne", [&] { a.go(Scene::Campaign); }, Style::Normal},
        {"Puzzles", [&] { a.go(Scene::Puzzles); }, Style::Normal},
        {"\xC3\x89" "diteur de puzzles", [&] { a.go(Scene::Editor); }, Style::Normal},
        {"Th\xC3\xA8mes", [&] { a.go(Scene::Themes); }, Style::Normal},
        // {"Atelier : dessins et plateaux", [&] { a.go(Scene::Studio); }, Style::Normal},   // the workshop, put aside for now
        {"Apprendre \xC3\xA0 jouer", [&] { start_lesson(a, first_lesson_to_do(a)); }, Style::Normal},
        {"Quitter", [&] { SDL_Event e{}; e.type = SDL_EVENT_QUIT; SDL_PushEvent(&e); }, Style::Ghost},
    };
    float bw = 440 * s, bh = 54 * s, gap = 12 * s, y = 296 * s;
    for (size_t i = 0; i < items.size(); i++) {
        float appear = ease_out_cubic(float((a.time - a.scene_t0) * 3 - i * 0.12f));
        Box b{a.w * 0.5f - bw / 2, y + i * (bh + gap) + (1 - appear) * 30 * s, bw, bh};
        if (a.ui.button(std::string("menu") + std::to_string(i), b, items[i].label, items[i].st, true, 21)) items[i].act();
    }
    a.text.draw(Font::Regular, 14 * s, trf("Yolah version {} \xE2\x80\xA2 {} IA \xE2\x80\xA2 Pascal Garcia", APP_VERSION, a.roster.size()),
                {a.w * 0.5f, a.h - 34 * s}, pal::faint, Align::Center);
    // The language of the interface, top right.
    int cur = a.settings.lang == "en" ? 1 : 0;
    int sel = a.ui.segmented("lang", {a.w - 24 * s - 168 * s, 22 * s, 168 * s, 38 * s}, {"Fran\xC3\xA7" "ais", "English"}, cur, 15);
    if (sel != cur) {
        a.settings.lang = i18n::lang = sel == 1 ? "en" : "fr";
        a.save_settings();
    }
    // The sound on or off (@@AUDIO): a speaker, with waves when on, crossed out when off.
    const Box sb{a.w - 24 * s - 168 * s - 12 * s - 38 * s, 22 * s, 38 * s, 38 * s};
    if (a.ui.button("sound", sb, "", Style::Ghost)) {
        a.settings.sound = a.audio.on = !a.settings.sound;
        if (!a.audio.on) a.audio.clear();   // the sounds playing stop too
        a.save_settings();
        a.audio.play("move");   // a sample of what was just switched on
    }
    {
        // A speaker: a rounded body and a flared cone (lit from above) and three sound
        // waves of the same colour (round ends, fainter outwards, swelling gently under the
        // mouse); the sound off: the same drawing, greyed.
        const bool on = a.settings.sound;
        const float k = a.ui.anim("sound_hover", a.ui.hover(sb));
        const V2 c = sb.center() + V2{-6 * s, 0};
        const Rgba body_top = on ? hex(0xf4f6fa) : hex(0x7d8592), body_bottom = on ? hex(0xc9d0dc) : hex(0x5f6672);
        draw::round_box({c.x - 9 * s, c.y - 4.5f * s, 6 * s, 9 * s}, 1.6f * s, body_top, body_bottom);
        draw::poly({c + V2{-3.5f * s, -4.5f * s}, c + V2{3.5f * s, -10 * s}, c + V2{3.5f * s, 10 * s}, c + V2{-3.5f * s, 4.5f * s}}, body_bottom);
        draw::poly({c + V2{-3.5f * s, -4.5f * s}, c + V2{3.5f * s, -10 * s}, c + V2{3.5f * s, 0}, c + V2{-3.5f * s, 0}}, body_top);
        for (int w = 0; w < 3; w++) {
            const float r = (5.5f + 5.2f * w + 0.8f * k) * s, half = 0.7f - 0.08f * w;
            const Rgba col = with_alpha(body_top, (1.0f - 0.25f * w) * (on ? 1.0f : 0.55f));
            std::vector<V2> arc;
            for (int i = 0; i <= 12; i++) {
                const float t = -half + 2 * half * i / 12.0f;
                arc.push_back(c + V2{3.5f * s + r * std::cos(t), r * std::sin(t)});
            }
            draw::polyline(arc, 1.7f * s, col);
            draw::circle(arc.front(), 0.85f * s, col);
            draw::circle(arc.back(), 0.85f * s, col);
        }
        if (a.ui.hover(sb))
            a.text.draw(Font::Regular, 13 * s, a.settings.sound ? "Couper le son" : "Activer le son", {sb.center().x, sb.bottom() + 8 * s}, pal::dim, Align::Center);
    }
}

// ─── @@SCENE_SETUP ──────────────────────────────────────────────────────────
void draw_ai_params(App& a);
void scene_setup(App& a) {
    const float s = a.s;
    draw_background(a);
    draw_title(a, "Nouvelle partie",
               "Choisis qui joue les Noirs (ils commencent) et qui joue les Blancs : un humain ou une IA de chaque c\xC3\xB4t\xC3\xA9. Les IA sont class\xC3\xA9" "es de la plus faible \xC3\xA0 la plus forte.");
    const bool params_open = !a.setup_params.empty();
    if (params_open && a.in.key(SDLK_ESCAPE)) { a.in.eat(SDLK_ESCAPE); a.setup_params.clear(); }
    a.ui.blocked = params_open;
    if (back_button(a)) { a.ui.blocked = false; a.go(Scene::Menu); return; }
    std::string board_desc;   // the board's description, while hovered (@@BABY)
    {
        const float bx = 60 * s + a.text.width(Font::Title, 44 * s, "Nouvelle partie") + 48 * s;
        a.text.draw(Font::Regular, 14 * s, "Plateau", {bx, 48 * s}, pal::dim);
        Box pb{bx + a.text.width(Font::Regular, 14 * s, "Plateau") + 14 * s, 38 * s, 330 * s, 36 * s};
        a.settings.baby = a.ui.segmented("board", pb, {"Yolah 8 \xC3\x97 8", "B\xC3\xA9" "b\xC3\xA9 Yolah 6 \xC3\x97 6"}, a.settings.baby ? 1 : 0, 14) == 1;
        if (a.ui.hover({bx, pb.y, pb.right() - bx, pb.h}))
            board_desc = "B\xC3\xA9" "b\xC3\xA9 Yolah : le plateau 6 \xC3\x97 6, un anneau de trous autour du d\xC3\xA9part habituel (28 cases libres). Sans pouvoirs ni handicap. Un joueur parfait est en pr\xC3\xA9paration : c'est lui qui dira qui gagne.";
    }

    struct Entry { std::string id, name, sub, sprite; bool available; std::string reason, description; };
    std::vector<Entry> entries;
    entries.push_back({"human", "Humain", "Tu joues \xC3\xA0 la souris", "human", true, "", "Clique sur une de tes pi\xC3\xA8" "ces puis sur la case d'arriv\xC3\xA9" "e, ou fais-la glisser."});
    for (auto& ai : a.roster) {
        if (ai.puzzles_only) continue;   // the exact solver: for the puzzles only
        if (ai.baby_only && !a.settings.baby) {   // Baby Yolah's perfect player: on its board only
            for (std::string* c : {&a.settings.black, &a.settings.white})
                if (*c == ai.id) *c = "dev";
            continue;
        }
        const bool set = a.settings.ai_options.contains(ai.id);
        entries.push_back({ai.id, ai.name, strf("%s \xE2\x80\xA2 %s", elo_label(ai, set ? a.settings.ai_options[ai.id] : json()).c_str(), tr(ai.family).c_str()),
                           ai.sprite, ai.available, ai.reason, ai.description});
    }

    const float top = 122 * s, bottom_bar = 150 * s;
    const float col_w = std::min(560 * s, (a.w - 180 * s) / 2), gap = 40 * s;
    float desc_h = 52 * s;   // tall enough for the longest description (minimax's takes 3 lines)
    {
        const float lh = a.text.line_height(Font::Regular, 16 * s) * 1.25f / 1.2f;
        for (auto& e : entries) {
            const std::string& d = e.available ? e.description : e.reason;
            desc_h = std::max(desc_h, lh * a.text.wrap(Font::Regular, 16 * s, d, 2 * col_w + gap).size() + 4 * s);
        }
    }
    const float x0 = a.w * 0.5f - col_w - gap / 2;
    const float hdr2 = 42 * s;   // the second header line of each column: handicap and bonus
    const float avail = a.h - top - bottom_bar - desc_h - 80 * s - hdr2;   // the description sits 80 below the rows and ends above the bar
    const float row_h = std::min(74 * s, avail / entries.size());
    std::string* choice[2] = {&a.settings.black, &a.settings.white};
    std::string hovered_desc = board_desc;
    // Against Baby Yolah's perfect player: no bonus (its result is that of the position itself).
    bool perfect = false;
    for (auto& ai : a.roster)
        if (ai.baby_only && a.settings.baby && (*choice[BLACK] == ai.id || *choice[WHITE] == ai.id)) perfect = true;
    for (int side : {BLACK, WHITE}) {
        Box col{x0 + side * (col_w + gap), top, col_w, row_h * entries.size() + 64 * s + hdr2};
        a.ui.panel(col);
        a.text.draw(Font::Black, 22 * s, side == BLACK ? "Noirs" : "Blancs", {col.x + 22 * s, col.y + 16 * s}, pal::text);
        a.text.draw(Font::Regular, 15 * s, side == BLACK ? "jouent en premier" : "jouent en second", {col.x + 110 * s, col.y + 22 * s}, pal::dim);
        {   // the handicap (pieces of this side shut in its corner, handicap_position) and the bonus (points at the start)
            const float hy = col.y + 52 * s;
            Box hb{col.x + 104 * s, hy, 148 * s, 30 * s};
            a.text.draw(Font::Regular, 14 * s, "Handicap", {col.x + 22 * s, hy + 6 * s}, pal::dim);
            if (a.settings.baby) a.text.draw(Font::Regular, 14 * s, "aucun sur B\xC3\xA9" "b\xC3\xA9 Yolah", {hb.x + 8 * s, hy + 6 * s}, pal::dim);
            else a.settings.handicap[side] = a.ui.segmented("hcap" + std::to_string(side), hb, {"0", "1", "2", "3"}, a.settings.handicap[side], 13);
            if (a.ui.hover({col.x + 16 * s, hy, hb.right() - col.x - 16 * s, hb.h}))
                hovered_desc = side == BLACK ? "Handicap des Noirs : ce nombre de leurs pi\xC3\xA8" "ces est enferm\xC3\xA9 dans le coin a1, entour\xC3\xA9 de trous ; elles ne bougeront pas de la partie."
                                             : "Handicap des Blancs : ce nombre de leurs pi\xC3\xA8" "ces est enferm\xC3\xA9 dans le coin a8, entour\xC3\xA9 de trous ; elles ne bougeront pas de la partie.";
            Box bb{col.right() - 18 * s - 204 * s, hy, 204 * s, 30 * s};
            a.text.draw(Font::Regular, 14 * s, "Bonus", {bb.x - 10 * s, hy + 6 * s}, pal::dim, Align::Right);
            if (perfect) a.text.draw(Font::Regular, 14 * s, "aucun contre le joueur parfait", {bb.x, hy + 6 * s}, pal::dim);
            else a.settings.bonus[side] = a.ui.segmented("bonus" + std::to_string(side), bb, {"0", "+1", "+2", "+3", "+4", "+5"}, a.settings.bonus[side], 13);
            if (!perfect && a.ui.hover({bb.x - 64 * s, hy, bb.w + 64 * s, bb.h}))
                hovered_desc = side == BLACK ? "Bonus des Noirs : ils commencent la partie avec ces points d'avance. Entre joueurs de m\xC3\xAAme force, 64 % des parties se finissent \xC3\xA0 un point d'\xC3\xA9" "cart ou moins."
                                             : "Bonus des Blancs : ils commencent la partie avec ces points d'avance. Entre joueurs de m\xC3\xAAme force, 64 % des parties se finissent \xC3\xA0 un point d'\xC3\xA9" "cart ou moins.";
        }
        for (size_t i = 0; i < entries.size(); i++) {
            const Entry& e = entries[i];
            Box r{col.x + 10 * s, col.y + 56 * s + hdr2 + i * row_h, col.w - 20 * s, row_h - 4 * s};
            bool sel = *choice[side] == e.id;
            bool h = a.ui.hover(r) && e.available;
            if (a.ui.hover(r)) hovered_desc = e.available ? e.description : e.reason;
            if (h) a.ui.hovering = true;
            float k = a.ui.anim("setup" + std::to_string(side) + e.id, h), ks = a.ui.anim("setsel" + std::to_string(side) + e.id, sel);
            draw::round_box(r, 12 * s, with_alpha(mix(hex(0xffffff), a.theme().accent, ks), 0.03f + 0.06f * k + 0.12f * ks));
            if (ks > 0.01f) draw::round_frame(r, 12 * s, 2 * s, with_alpha(a.theme().accent, ks));
            float alpha = e.available ? 1.0f : 0.35f;
            float pr = std::min(row_h * 0.36f, 27 * s);
            draw_piece(a.themed_sprite(e.id, side), side, {r.x + 16 * s + pr, r.center().y}, pr, 0.2f * k, a.time, alpha, e.id == "human");
            float tx = r.x + 30 * s + 2 * pr;
            // name over subtitle, centred in the row and shrunk when the rows are tight (they must stay inside the selection frame)
            const float fz = std::clamp((r.h - 6 * s) / (a.text.line_height(Font::Bold, 19 * s) + a.text.line_height(Font::Regular, 14 * s)), 0.75f, 1.0f);
            const float name_lh = a.text.line_height(Font::Bold, 19 * s * fz), sub_lh = a.text.line_height(Font::Regular, 14 * s * fz);
            const float ty = r.center().y - (name_lh + sub_lh) / 2;
            a.text.draw(Font::Bold, 19 * s * fz, e.name, {tx, ty}, with_alpha(pal::text, alpha));
            std::string sub = e.available ? e.sub : "indisponible : survole pour savoir pourquoi";
            const float sub_w = r.right() - 202 * s - tx;   // up to the "?" button
            if (e.id != "human" && a.text.width(Font::Regular, 14 * s * fz, sub) > sub_w) {   // shortened, with an ellipsis
                while (!sub.empty() && a.text.width(Font::Regular, 14 * s * fz, sub + "\xE2\x80\xA6") > sub_w) {
                    size_t k = sub.size() - 1;
                    while (k > 0 && (uint8_t(sub[k]) & 0xC0) == 0x80) k--;
                    sub.erase(k);
                }
                sub += "\xE2\x80\xA6";
            }
            a.text.draw(Font::Regular, 14 * s * fz, sub, {tx, ty + name_lh}, with_alpha(e.available ? pal::dim : pal::bad, std::max(alpha, 0.7f)));
            bool on_gear = false;
            if (e.id != "human") {   // "Comprendre cette IA" (@@COURSE)
                const float qd = std::min(30 * s, r.h - 2 * s);   // inside the row, however tight (14 rows on Baby Yolah)
                Box qb{r.right() - 179 * s - qd / 2, r.center().y - qd / 2, qd, qd};
                on_gear = a.ui.hover(qb);
                if (on_gear) { a.ui.hovering = true; hovered_desc = "Comprendre cette IA : son r\xC3\xA9sum\xC3\xA9 puis un cours (pseudo-code, sch\xC3\xA9mas, animations)."; }
                draw::circle(qb.center(), qd / 2, on_gear ? a.theme().accent : hex(0xffffff, 30));
                const float qf = 17 * s * qd / (30 * s);
                a.text.draw(Font::Black, qf, "?", {qb.center().x, qb.center().y - a.text.line_height(Font::Black, qf) / 2}, on_gear ? hex(0x1a1206) : pal::text, Align::Center);
                if (on_gear && a.in.released && !a.ui.blocked) { a.open_course(e.id); a.in.released = false; }
            }
            if (e.id != "human" && e.available) {   // strength gauge, settings button
                float frac = float(i) / (entries.size() - 1);
                Box gb{r.right() - 152 * s, r.center().y - 4 * s, 64 * s, 8 * s};
                draw::round_box(gb, 4 * s, hex(0xffffff, 25));
                draw::round_box({gb.x, gb.y, gb.w * frac, gb.h}, 4 * s, shade(a.theme().accent, -0.2f), a.theme().accent);
                const AiSpec* spec = a.ai(e.id);
                if (spec && !spec->params.empty()) {
                    const float bh = std::min(32 * s, r.h - 2 * s);
                    Box bb{r.right() - 78 * s, r.center().y - bh / 2, 68 * s, bh};
                    on_gear = on_gear || a.ui.hover(bb);
                    if (a.ui.button("setp" + std::to_string(side) + e.id, bb, "R\xC3\xA9gler", Style::Ghost, true, 13)) a.setup_params = e.id;
                }
            }
            if (h && !on_gear && a.in.released) *choice[side] = e.id;
        }
    }
    // Description of the hovered player.
    Box db{x0, top + row_h * entries.size() + 80 * s + hdr2, 2 * col_w + gap, desc_h};
    if (!hovered_desc.empty()) {   // on a dark plate: over a light background (Origami, Banquise) the text was hard to read
        const float lh = a.text.line_height(Font::Regular, 16 * s) * 1.25f / 1.2f;
        const float th = lh * a.text.wrap(Font::Regular, 16 * s, hovered_desc, db.w).size();
        draw::round_box({db.x - 16 * s, db.y - 10 * s, db.w + 32 * s, th + 20 * s}, 12 * s, hex(0x10151d, 225));
        a.text.paragraph(Font::Regular, 16 * s, hovered_desc, db, pal::text);
    }

    // Bottom bar: options and start.
    Box bar{x0, a.h - bottom_bar + 10 * s, 2 * col_w + gap, bottom_bar - 40 * s};
    a.ui.panel(bar);
    a.text.draw(Font::Bold, 16 * s, "Temps de r\xC3\xA9" "flexion des IA", {bar.x + 24 * s, bar.y + 14 * s}, pal::dim);
    std::vector<std::string> time_labels = TIME_LABELS;
    time_labels.push_back("Autre");
    a.settings.time_index = a.ui.segmented("time", {bar.x + 24 * s, bar.y + 42 * s, 400 * s, 40 * s}, time_labels, a.settings.time_index);
    // The wheel over the time controls: one step of CUSTOM_TIMES per notch (up: longer; round,
    // the longest then the shortest),
    // from the time in use, which becomes the time of one's choice ("Autre").
    if (!a.ui.blocked && a.in.wheel != 0 && a.ui.hover({bar.x + 16 * s, bar.y + 4 * s, 416 * s, bar.h - 8 * s})) {
        const double cur = a.settings.ai_seconds();
        int ci = int(std::min_element(CUSTOM_TIMES.begin(), CUSTOM_TIMES.end(), [&](double x, double y) { return std::abs(x - cur) < std::abs(y - cur); }) - CUSTOM_TIMES.begin());
        const int nt = int(CUSTOM_TIMES.size());
        ci = ((ci + (a.in.wheel > 0 ? 1 : -1)) % nt + nt) % nt;
        a.settings.custom_time = CUSTOM_TIMES[ci];
        a.settings.time_index = int(TIMES.size());
        a.in.wheel = 0;
    }
    if (a.settings.time_index == int(TIMES.size())) {   // a time of one's choice: − / + through CUSTOM_TIMES
        auto it = std::lower_bound(CUSTOM_TIMES.begin(), CUSTOM_TIMES.end(), a.settings.custom_time - 1e-9);
        int ci = int(std::min<size_t>(it - CUSTOM_TIMES.begin(), CUSTOM_TIMES.size() - 1));
        Box cb{bar.x + 270 * s, bar.y + 8 * s, 154 * s, 28 * s};
        if (a.ui.button("ctime-", {cb.x, cb.y, 34 * s, cb.h}, "\xE2\x80\x93", Style::Normal, ci > 0, 16)) ci--;
        if (a.ui.button("ctime+", {cb.right() - 34 * s, cb.y, 34 * s, cb.h}, "+", Style::Normal, ci + 1 < int(CUSTOM_TIMES.size()), 16)) ci++;
        a.settings.custom_time = CUSTOM_TIMES[ci];
        a.text.draw(Font::Bold, 16 * s, seconds_text(a.settings.custom_time), {cb.center().x, cb.y + 3 * s}, pal::accent, Align::Center);
    }
    a.ui.toggle("t_eval", {bar.x + 444 * s, bar.y + 18 * s, 270 * s, 30 * s}, "Barre d'\xC3\xA9valuation", a.settings.show_eval);
    a.ui.toggle("t_hint", {bar.x + 444 * s, bar.y + 56 * s, 270 * s, 30 * s}, "Indices (meilleur coup)", a.settings.show_hint);
    if (a.ui.button("swap", {bar.right() - 400 * s, bar.y + 26 * s, 160 * s, 50 * s}, "\xC3\x89" "changer")) {
        std::swap(a.settings.black, a.settings.white);
        std::swap(a.settings.handicap[BLACK], a.settings.handicap[WHITE]);
        std::swap(a.settings.bonus[BLACK], a.settings.bonus[WHITE]);
    }
    if (a.ui.button("start", {bar.right() - 224 * s, bar.y + 26 * s, 200 * s, 50 * s}, "Commencer", Style::Primary) || (!params_open && a.in.key(SDLK_RETURN))) {
        a.ui.blocked = false;
        a.setup_params.clear();
        a.save_settings();
        a.start_game(perfect ? baby_position()
                     : a.settings.baby ? baby_position(a.settings.bonus[BLACK], a.settings.bonus[WHITE])
                                     : handicap_position(a.settings.handicap[BLACK], a.settings.handicap[WHITE], a.settings.bonus[BLACK], a.settings.bonus[WHITE]));
        return;
    }
    a.ui.blocked = false;
    if (params_open) draw_ai_params(a);
}

// The settings box of an AI (App::setup_params): one row per AiParam, a row of
// choices for a few values, − / + around the value for more. A value equal to
// the default is not stored, so a later change of the roster still applies.
void draw_ai_params(App& a) {
    const float s = a.s;
    const AiSpec* spec = a.ai(a.setup_params);
    if (!spec) { a.setup_params.clear(); return; }
    json& all = a.settings.ai_options;
    json opts = all.contains(spec->id) ? all[spec->id] : json::object();
    draw::rect({0, 0, float(a.w), float(a.h)}, hex(0x000000, 160));
    // Each setting: its label, then its help wrapped in the left column (beside the control, 300 px).
    const float W = 680 * s, help_w = W - 60 * s - 300 * s - 24 * s, lh = a.text.line_height(Font::Regular, 13 * s);
    auto help_lines = [&](const AiParam& p) {
        // the default ("défaut : 0 %") never cut: after the help on its last line if it fits, else alone
        const std::string def = tr("d\xC3\xA9" "faut : ") + p.value_text(p.def);
        if (p.help.empty()) return std::vector<std::string>{def};
        auto lines = a.text.wrap(Font::Regular, 13 * s, tr(p.help), help_w);
        const std::string last = lines.back() + " \xE2\x80\xA2 " + def;
        if (a.text.width(Font::Regular, 13 * s, last) <= help_w) lines.back() = last;
        else lines.push_back(def);
        return lines;
    };
    auto row_h = [&](const AiParam& p) { return std::max(70 * s, 38 * s + lh * help_lines(p).size() + 14 * s); };
    float rows = 0;
    for (const AiParam& p : spec->params) rows += row_h(p);
    Box m{a.w * 0.5f - W / 2, 0, W, 104 * s + rows + 96 * s};
    m.y = a.h * 0.5f - m.h / 2;
    a.ui.panel(m, 20, hex(0x1a202b));
    a.text.draw(Font::Black, 24 * s, tr("R\xC3\xA9glages : ") + spec->name, {m.x + 30 * s, m.y + 24 * s}, pal::text);
    a.text.draw(Font::Regular, 14 * s, "Pour les parties ; les puzzles gardent les IA telles qu'elles sont pr\xC3\xA9vues.", {m.x + 30 * s, m.y + 62 * s}, pal::dim);
    float y = m.y + 104 * s;
    for (const AiParam& p : spec->params) {
        int cur = 0;
        const json v = opts.contains(p.key) ? opts[p.key] : p.def;
        for (size_t i = 0; i < p.values.size(); i++)
            if (p.values[i] == v) cur = int(i);
        int sel = cur;
        a.text.draw(Font::Bold, 17 * s, p.label, {m.x + 30 * s, y + 6 * s}, pal::text);
        float ly = y + 32 * s;
        for (auto& l : help_lines(p)) { a.text.draw(Font::Regular, 13 * s, l, {m.x + 30 * s, ly}, pal::dim); ly += lh; }
        Box c{m.right() - 30 * s - 300 * s, y + 6 * s, 300 * s, 40 * s};
        if (p.values.size() <= 5) {
            std::vector<std::string> labels;
            float widest = 0;
            for (auto& x : p.values) {
                labels.push_back(p.value_text(x));
                widest = std::max(widest, a.text.width(Font::Bold, 15 * s, labels.back()));
            }
            if (widest > c.w / p.values.size() - 12 * s && !p.unit.empty()) {   // too wide: the numbers alone, the unit above
                for (size_t i = 0; i < labels.size(); i++)
                    if (p.values[i].is_number()) labels[i] = strf("%g", p.values[i].get<double>());
                a.text.draw(Font::Regular, 12 * s, tr("en ") + p.unit, {c.right(), c.y - 16 * s}, pal::dim, Align::Right);
            }
            sel = a.ui.segmented("prm" + p.key, c, labels, cur, 15);
        } else {
            if (a.ui.button("prm-" + p.key, {c.x, c.y, 50 * s, c.h}, "\xE2\x80\x93", Style::Normal, cur > 0, 20)) sel = cur - 1;
            if (a.ui.button("prm+" + p.key, {c.right() - 50 * s, c.y, 50 * s, c.h}, "+", Style::Normal, cur + 1 < int(p.values.size()), 20)) sel = cur + 1;
            draw::round_box({c.x + 58 * s, c.y, c.w - 116 * s, c.h}, c.h / 2, hex(0x0f141c, 200));
            a.text.draw(Font::Bold, 17 * s, p.value_text(p.values[cur]), {c.center().x, c.center().y - a.text.line_height(Font::Bold, 17 * s) * 0.42f},
                        p.values[cur] == p.def ? pal::text : pal::accent, Align::Center);
        }
        if (sel != cur) {
            if (p.values[sel] == p.def) opts.erase(p.key);
            else opts[p.key] = p.values[sel];
            if (opts.empty()) all.erase(spec->id);
            else all[spec->id] = opts;
        }
        y += row_h(p);
    }
    float by = m.bottom() - 74 * s;
    if (a.ui.button("prm_reset", {m.x + 30 * s, by, 220 * s, 50 * s}, "Valeurs par d\xC3\xA9" "faut", Style::Ghost, all.contains(spec->id), 17)) all.erase(spec->id);
    if (a.ui.button("prm_close", {m.right() - 30 * s - 180 * s, by, 180 * s, 50 * s}, "Fermer", Style::Primary, true, 17) || a.in.key(SDLK_RETURN)) {
        a.in.eat(SDLK_RETURN);
        a.setup_params.clear();
        a.save_settings();
    }
}

// ─── @@SCENE_GAME ───────────────────────────────────────────────────────────
// Each frame: (1) the logic — whose turn, AI searches, passes, end of game,
// analysis; (2) the layout; (3) the drawing: evaluation bar, board, side
// panel (players, tabs, buttons), end-of-game box.
// The early end of a puzzle: a PuzzleOutcome job on each new position; the game
// stops when the same outcome (Win or Loss) has lasted for the puzzle's number
// of player moves (0: at once). Open breaks the streak; Unknown leaves it as it is.
// Whether the puzzle being played is won: stopped early, by its outcome; else
// by its goal at the end of the game (a draw never reaches a goal).
bool puzzle_goal_met(const App& a) {
    const auto& g = a.game;
    const Puzzle& p = g.puzzle;
    if (g.match.stopped) return g.settled == PuzzleOutcome::Win;
    if (p.goal == Puzzle::Collect) {
        const auto t = targets_taken(p, g.match);
        return t[p.human] - t[1 - p.human] >= p.margin;
    }
    if (p.goal == Puzzle::First || p.goal == Puzzle::All || p.goal == Puzzle::Keys) return false;   // the game ended without a target reached / nobody took all theirs / no key piece blocked
    return g.match.score(p.human) - g.match.score(1 - p.human) >= p.margin;
}

void puzzle_early_end(App& a) {
    auto& g = a.game;
    const Puzzle& p = g.puzzle;
    int player_moves = 0;
    for (size_t i = 0; i < g.match.history.size(); i++) player_moves += g.match.side_of(i) == p.human;
    if (!g.outcome_job || g.outcome_job->token != g.token)
        g.outcome_job = puzzle_outcome_start(p, g.match.pos, g.token, player_moves, targets_taken(p, g.match));
    PuzzleOutcome& j = *g.outcome_job;
    const int r = j.result.load();
    if (r == PuzzleOutcome::Running || j.used) return;
    j.used = true;
    if (r == PuzzleOutcome::Unknown) return;
    if (r == PuzzleOutcome::Open) { g.streak = 0; return; }
    if (r != g.streak) { g.streak = r; g.streak_from = j.player_moves; }
    const int delay = r == PuzzleOutcome::Win ? p.end_win : p.end_loss;
    if (delay >= 0 && j.player_moves - g.streak_from >= delay) {
        g.settled = r;
        g.match.stopped = true;
        for (auto& sl : g.slot)
            if (sl.agent) sl.agent->cancel();
    }
}

// ─── @@POWERS ───────────────────────────────────────────────────────────────
// The campaign's rewards in a game of "Jouer": each finished level of the campaign
// unlocks a power (the thunder armour, @@THUNDER, all of them); the human uses ONE of them, once, in a game against an AI (none in
// the campaign itself nor in the puzzles). In the order of the levels, each stronger:
//   1 Tremblement de terre: the pieces and a few holes move a little at random (holes:
//     a third of min(holes, free squares); pieces: never through a wall)
//     (a gamble when all looks lost); then the move.
//   2 Saut libre: one of one's pieces jumps to any free square, over everything (the
//     move itself: +1 point, a hole where it was).
//   3 Météores: two holes on free squares of one's choice; then the move.
//   4 Échange: one of one's pieces and an enemy piece swap squares; then the move.
//   5 Gel: the opponent passes its next two turns (three moves in a row); then the move.
//   6 Prison: every free square around an enemy piece becomes a hole; then the move.
// The pieces stay 4 per side (the engines and the move generator count on it). Nothing
// before a power can be undone (GameState::undo_floor). The effects follow the board's
// theme (Shatter: its way of breaking; Cracks: its hole and frame colours).
struct PowerDef { const char* name; const char* desc; const char* aim1; const char* aim2; };
const PowerDef POWERS[6] = {
    {POWERS_NAMES[0], "Le plateau tremble : les pi\xC3\xA8" "ces et quelques trous bougent un peu, au hasard. Ensuite, tu joues ton coup.", "", ""},
    {POWERS_NAMES[1], "Une de tes pi\xC3\xA8" "ces saute sur n'importe quelle case libre, par-dessus tout. C'est ton coup.", "Saut libre : choisis une de tes pi\xC3\xA8" "ces", "Saut libre : choisis la case d'arriv\xC3\xA9" "e"},
    {POWERS_NAMES[2], "Deux trous o\xC3\xB9 tu veux, sur des cases libres. Ensuite, tu joues ton coup.", "M\xC3\xA9t\xC3\xA9ores : choisis une case libre", "M\xC3\xA9t\xC3\xA9ores : choisis la deuxi\xC3\xA8me case"},
    {POWERS_NAMES[3], "Une de tes pi\xC3\xA8" "ces et une pi\xC3\xA8" "ce adverse \xC3\xA9" "changent leurs places. Ensuite, tu joues ton coup.", "\xC3\x89" "change : choisis une de tes pi\xC3\xA8" "ces", "\xC3\x89" "change : choisis une pi\xC3\xA8" "ce adverse"},
    {POWERS_NAMES[4], "Les pi\xC3\xA8" "ces adverses g\xC3\xA8lent : l'adversaire passe ses deux prochains tours. Ensuite, tu joues ton coup.", "", ""},
    {POWERS_NAMES[5], "Toutes les cases libres autour d'une pi\xC3\xA8" "ce adverse deviennent des trous. Ensuite, tu joues ton coup.", "Prison : choisis une pi\xC3\xA8" "ce adverse", ""}};
constexpr int NB_POWERS = 6;

bool powers_in_game(const App& a) {
    const auto& g = a.game;
    return !g.campaign && !g.puzzle_mode && !is_baby(g.match.start) && (g.slot[0].human() || g.slot[1].human());
}
// Unlocked by the campaign's levels, or all of them by the thunder armour (@@THUNDER).
bool power_unlocked(const App& a, int k) {
    if (a.powers_level >= 0) return a.powers_level >= k;
    return a.settings.thunder_won() || a.settings.camp_level >= k;
}
// Side may still use a power in this game (its turn or not).
bool power_ready(const App& a, int side) {
    const auto& g = a.game;
    return powers_in_game(a) && g.slot[side].human() && g.power_used[side] == 0 && power_unlocked(a, 1) && !g.match.over();
}
// ... and now: its turn, nothing moving.
bool power_can_act(const App& a, int side) {
    const auto& g = a.game;
    return power_ready(a, side) && g.match.to_move() == side && !g.board.animating(a.time) && !g.over &&
           g.frozen[side] == 0 && !must_pass(g.match.pos, g.match.walls);   // not while frozen or about to pass
}
uint64_t free_around(const Yolah& y, int sq) {
    uint64_t b = 0;
    for (int df = -1; df <= 1; df++)
        for (int dr = -1; dr <= 1; dr++) {
            const int f = sq_file(sq) + df, r = sq_rank(sq) + dr;
            if ((df || dr) && f >= 0 && f < 8 && r >= 0 && r < 8) b |= uint64_t(1) << (r * 8 + f);
        }
    return b & y.free_squares();
}
// The squares the power being aimed accepts now.
uint64_t power_targets(const App& a) {
    const auto& g = a.game;
    const Yolah& y = g.match.pos;
    const int me = y.current_player();
    switch (g.power_aim) {
    case 2: return g.power_pick < 0 ? y.bitboard(me) : y.free_squares();
    case 3: return y.free_squares() & ~(g.power_pick >= 0 ? uint64_t(1) << g.power_pick : 0);
    case 4: return g.power_pick < 0 ? y.bitboard(me) : y.bitboard(1 - me);
    case 6: {
        uint64_t t = 0;
        for (uint64_t b = y.bitboard(1 - me); b; b &= b - 1)
            if (free_around(y, std::countr_zero(b))) t |= b & -b;
        return t;
    }
    default: return 0;
    }
}
// The position after an edit (same scores, same side to move): the game goes on from it.
void power_set_position(App& a, uint64_t black, uint64_t white, uint64_t holes) {
    auto& g = a.game;
    Yolah y = g.match.pos;
    const auto [sb, sw] = y.score();
    y.set_state(black, white, holes, uint16_t(sb), uint16_t(sw), y.nb_plies());
    g.match.pos = y;
    g.token++;
}
// A power used: no other one in this game, nothing before it undone.
void power_done(App& a, int k) {
    auto& g = a.game;
    g.power_used[g.match.to_move()] = k;
    g.power_free[g.match.to_move()] = std::popcount(g.match.pos.free_squares());
    g.power_aim = 0;
    g.power_pick = -1;
    g.board.selected = -1;
    g.undo_floor = g.match.history.size();
    a.notify_at(POWERS[k - 1].name, {g.board.area.center().x, g.board.area.y + g.board.sq() * 0.4f});   // at the top: not over the effect
}
std::mt19937& power_rng() { static std::mt19937 r{std::random_device{}()}; return r; }
// A square breaking in a power's effect: the theme's way, without the whole-window part.
std::unique_ptr<Shatter> power_shatter(App& a, int sq, float power) {
    auto e = std::make_unique<Shatter>(a.game.board.center(sq), a.game.board.sq(), a.game_theme(), power, power_rng());
    e->window_fx = false;
    return e;
}

void power_quake(App& a) {
    auto& g = a.game;
    auto& rng = power_rng();
    std::uniform_real_distribution<float> U(0, 1);
    const Yolah& y = g.match.pos;
    uint64_t bb[2] = {y.bitboard(BLACK), y.bitboard(WHITE)}, holes = y.empty_bitboard();
    std::vector<BoardView::Slide> slides;
    std::vector<int> new_holes;
    for (int attempt = 0; attempt < 20 && slides.empty() && new_holes.empty(); attempt++) {
        bb[0] = y.bitboard(BLACK); bb[1] = y.bitboard(WHITE); holes = y.empty_bitboard();
        slides.clear(); new_holes.clear();
        // the pieces, in a random order: each slides 1 or 2 squares to a free square, or stays
        std::vector<std::pair<int, int>> pieces;
        for (int side : {BLACK, WHITE})
            for (uint64_t b = bb[side]; b; b &= b - 1) pieces.push_back({std::countr_zero(b), side});
        std::shuffle(pieces.begin(), pieces.end(), rng);
        for (auto [sq, side] : pieces) {
            if (U(rng) < 0.2f) continue;
            const uint64_t taken = bb[0] | bb[1] | holes;
            std::vector<int> cand;
            for (int df = -2; df <= 2; df++)
                for (int dr = -2; dr <= 2; dr++) {
                    const int f = sq_file(sq) + df, r = sq_rank(sq) + dr;
                    if (!(df || dr) || f < 0 || f > 7 || r < 0 || r > 7 || (taken >> (r * 8 + f) & 1)) continue;
                    // two squares only over a free square: never through a wall
                    if ((std::abs(df) == 2 || std::abs(dr) == 2) && !(free_around(y, sq) & free_around(y, r * 8 + f) & ~taken)) continue;
                    cand.push_back(r * 8 + f);
                }
            if (cand.empty()) continue;
            const int to = cand[rng() % cand.size()];
            bb[side] ^= (uint64_t(1) << sq) | (uint64_t(1) << to);
            slides.push_back({sq, to, side, 0.9f + 0.6f * U(rng), (U(rng) - 0.5f) * 0.8f});
        }
        // about a third of min(holes, free squares) slide to a free neighbour: a third of the holes
        // early, but late (many holes, few free squares) not enough to reopen a lost endgame
        std::vector<int> hs;
        for (uint64_t b = y.empty_bitboard(); b; b &= b - 1) hs.push_back(std::countr_zero(b));
        std::shuffle(hs.begin(), hs.end(), rng);
        int to_move = int(0.35f * float(std::min(int(hs.size()), std::popcount(y.free_squares()))) + U(rng));
        for (int h : hs) {
            if (to_move <= 0) break;
            const uint64_t taken = bb[0] | bb[1] | holes;
            std::vector<int> cand;
            for (int df = -1; df <= 1; df++)
                for (int dr = -1; dr <= 1; dr++) {
                    const int f = sq_file(h) + df, r = sq_rank(h) + dr;
                    if ((df || dr) && f >= 0 && f < 8 && r >= 0 && r < 8 && !(taken >> (r * 8 + f) & 1)) cand.push_back(r * 8 + f);
                }
            if (cand.empty()) continue;
            const int to = cand[rng() % cand.size()];
            holes ^= (uint64_t(1) << h) | (uint64_t(1) << to);
            new_holes.push_back(to);
            to_move--;
        }
    }
    // a slide whose start square became a hole: keep the pieces' squares free of holes
    holes &= ~(bb[0] | bb[1]);
    power_set_position(a, bb[0], bb[1], holes);
    const double now = a.time;
    const Theme& th = a.game_theme();
    g.shake_t0 = now;
    a.audio.play("power_quake");
    g.board.set_slides(slides, now + 0.35, 0.75);
    for (int h : new_holes) g.board.hole_since[h] = now + 0.6;
    g.board.ground_fx.add(std::make_unique<Cracks>(g.board.area, mix(th.hole, hex(0x05060a), 0.6f), mix(th.light, hex(0xffffff), 0.35f), rng));   // in the ground, under the pieces
    for (int i = 0; i < 7; i++)   // debris over the board, in the theme's way of breaking
        a.fx.add(std::make_unique<Delayed>(0.05f + 0.09f * i, power_shatter(a, int(rng() % 64), 0.6f)));
    for (int h : new_holes) a.fx.add(std::make_unique<Delayed>(0.6f, power_shatter(a, h, 0.7f)));
    power_done(a, 1);
}
void power_leap(App& a, int from, int to) {
    auto& g = a.game;
    const Move m{Square(from), Square(to)};
    const float q = g.board.sq();
    power_done(a, 2);
    a.mute_move = true;   // its sound is the leap's, whose landing is at 1.07 s, not the move's at the take-off
    a.play_move(m);   // the move itself (its hole, its point)
    a.mute_move = false;
    a.audio.play("power_leap");
    // a real leap (BoardView: crouch, flight 2.2 squares high, landing): 1.3 s
    g.board.anim.dur = 1.3;
    g.board.anim.height = 2.2f;
    g.board.hole_since[from] = a.time + 0.21;   // its square gives way at the take-off, not under the crouch
    a.fx.add(std::make_unique<Delayed>(0.21f, std::make_unique<Trail>(g.board.center(from), g.board.center(to), q, 2.2f, 0, 0.86f, a.game_theme().accent)));
    a.fx.add(std::make_unique<Delayed>(1.07f, std::make_unique<Ripple>(g.board.center(to), q * 0.3f, q * 1.4f, a.game_theme().accent)));
    a.fx.add(std::make_unique<Delayed>(1.07f, power_shatter(a, to, 0.3f)));   // small: the piece stays in sight
    g.undo_floor = g.match.history.size();
}
void power_meteors(App& a, int s1, int s2) {
    auto& g = a.game;
    const Yolah& y = g.match.pos;
    power_set_position(a, y.bitboard(BLACK), y.bitboard(WHITE), y.empty_bitboard() | (uint64_t(1) << s1) | (uint64_t(1) << s2));
    const double now = a.time;
    const float q = g.board.sq();
    const Theme& th = a.game_theme();
    const Rgba fire = mix(hex(0xff8a3a), th.accent, 0.35f);
    a.audio.play("power_meteors");   // its impacts at 0.5 and 0.75 s, as below
    int i = 0;
    for (int sq : {s1, s2}) {
        const float d = 0.25f * i++;
        g.board.hole_since[sq] = now + d + 0.5;
        a.fx.add(std::make_unique<Delayed>(d, std::make_unique<Meteor>(g.board.center(sq), q, fire)));
        a.fx.add(std::make_unique<Delayed>(d + 0.5f, power_shatter(a, sq, 1.0f)));
        a.fx.add(std::make_unique<Delayed>(d + 0.5f, std::make_unique<Ripple>(g.board.center(sq), q * 0.3f, q * 1.6f, fire)));
    }
    g.shake_t0 = now + 0.4;   // a short jolt at the impacts
    power_done(a, 3);
}
void power_swap(App& a, int mine, int his) {
    auto& g = a.game;
    const Yolah& y = g.match.pos;
    const int me = y.current_player();
    const uint64_t m = uint64_t(1) << mine, h = uint64_t(1) << his;
    uint64_t bb[2] = {y.bitboard(BLACK), y.bitboard(WHITE)};
    bb[me] = (bb[me] & ~m) | h;
    bb[1 - me] = (bb[1 - me] & ~h) | m;
    power_set_position(a, bb[0], bb[1], y.empty_bitboard());
    const double now = a.time;
    const float q = g.board.sq();
    // a teleporter: both pieces turn into each other where they stand, in beams of light
    g.board.set_morph(mine, his, now, 1.6);
    a.audio.play("power_swap");
    const Rgba beam = mix(hex(0x9ad8ff), a.game_theme().accent, 0.3f);
    for (int sq : {mine, his}) {
        a.fx.add(std::make_unique<Transporter>(g.board.center(sq), q, 1.9f, beam, power_rng()));
        a.fx.add(std::make_unique<Delayed>(1.6f, std::make_unique<Ripple>(g.board.center(sq), q * 0.3f, q * 1.0f, beam)));
    }
    power_done(a, 4);
}
void power_freeze(App& a) {
    auto& g = a.game;
    const int me = g.match.to_move();
    g.frozen[1 - me] = 2;
    const float q = g.board.sq();
    for (uint64_t b = g.match.pos.bitboard(1 - me); b; b &= b - 1)
        a.fx.add(std::make_unique<FrostBurst>(g.board.center(std::countr_zero(b)), q, power_rng()));
    a.fx.add(std::make_unique<Flash>(Box{0, 0, float(a.w), float(a.h)}));
    a.audio.play("power_freeze");
    power_done(a, 5);
}
// The thaw: the ice breaks off the side's pieces.
void power_thaw(App& a, int side) {
    auto& g = a.game;
    const float q = g.board.sq();
    for (uint64_t b = g.match.pos.bitboard(side); b; b &= b - 1)
        a.fx.add(std::make_unique<FrostBurst>(g.board.center(std::countr_zero(b)), q, power_rng()));
    a.notify_at(strf("%s d\xC3\xA9g\xC3\xA8lent.", side_name(side)), g.board.area.center());
}
void power_prison(App& a, int his) {
    auto& g = a.game;
    const Yolah& y = g.match.pos;
    const uint64_t ring = free_around(y, his);
    power_set_position(a, y.bitboard(BLACK), y.bitboard(WHITE), y.empty_bitboard() | ring);
    const double now = a.time;
    const float q = g.board.sq();
    const Theme& th = a.game_theme();
    a.fx.add(std::make_unique<Cage>(g.board.center(his), q, mix(hex(0xffd75a), th.accent, 0.35f)));
    a.audio.play("power_prison");   // the door as the bars land, the lock as the holes open
    int i = 0;
    for (uint64_t b = ring; b; b &= b - 1, i++) {
        const int sq = std::countr_zero(b);
        const float d = 0.9f + 0.08f * i;   // once the cage is closed
        g.board.hole_since[sq] = now + d;
        a.fx.add(std::make_unique<Delayed>(d, power_shatter(a, sq, 0.8f)));
    }
    power_done(a, 6);
}
// A power chosen in the bar: the quake and the freeze act at once, the others are aimed.
void power_start(App& a, int k) {
    auto& g = a.game;
    if (k == 1) power_quake(a);
    else if (k == 5) power_freeze(a);
    else { g.power_aim = k; g.power_pick = -1; g.board.selected = -1; }
}
// A click on the board while a power is aimed.
void power_click(App& a, int sq) {
    auto& g = a.game;
    if (sq < 0 || !(power_targets(a) >> sq & 1)) return;
    switch (g.power_aim) {
    case 2: if (g.power_pick < 0) g.power_pick = sq; else power_leap(a, g.power_pick, sq); break;
    case 3: if (g.power_pick < 0) g.power_pick = sq; else power_meteors(a, g.power_pick, sq); break;
    case 4: if (g.power_pick < 0) g.power_pick = sq; else power_swap(a, g.power_pick, sq); break;
    case 6: power_prison(a, sq); break;
    default: break;
    }
}

// ─── @@EXPLOIT ──────────────────────────────────────────────────────────────
// The "Exploit" of a win over an AI: one number, the strength of the AI beaten as it
// played (Elo), less the helps of the human, more his handicaps. Two records are kept
// (Settings): the best of all, and the best "pure" one (no help, no undo, no power, no
// starting advantage), engraved on the human's figurine (draw_exploit_plate).
// Reviewed by Gemini and Sol (2 December 2026): every help counted at each use, no cap.
//   the AI: its Elo (shown_elo: measured at 1 s per move with its roster's settings) +
//     G·log2(t), t its time relative to those settings: the time per move / 1 s × its time
//     factor / the roster's × (threads / the roster's)^0.5, within 0.05..30; G = 70·S, S =
//     (Elo − 1000) / 2000 within 0..1 (a strong search gains about 70 Elo per doubling of
//     its time, a weak one almost nothing); random moves beyond the roster's pull the Elo towards
//     Hasard (490) in proportion, and S is that of the Elo so reduced.
//   the helps: each move played with the hint or the analysis shown (both name the best move)
//     −150 for the first, −100 each next; the evaluation bar −60 − 240 × the share of the moves
//     played with it; each undo −60; the power used 300 … 900 (the stronger, the more) ×
//     (0.4 + 0.6 × free squares / 56): the earlier, the dearer.
//   the start: an advantage costs in full, a handicap counts × S (against a weak AI it is
//     no feat): n enemy pieces shut in −300·n^1.5 (two are much more than twice one), n of
//     one's own +300·n·S; each point of bonus for oneself −50, for the AI +50·S; Black −40,
//     White +40·S (Black's first move: 47 % wins, 20 % losses at equal strength).
//   the margin: +2 a point, at most +30, none after a power (the beaten AI may collapse).
struct Exploit { int total = 0; bool pure = true; std::vector<std::pair<std::string, int>> parts; };
Exploit exploit_score(const App& a, int human) {
    const auto& g = a.game;
    const Slot& ai = g.slot[1 - human];
    Exploit e;
    auto add = [&](const std::string& what, double v) {
        const int iv = int(std::lround(v));
        if (iv != 0 || e.parts.empty()) e.parts.push_back({what, iv});
        e.total += iv;
    };
    const double weakened = (ai.elo - 490) * ai.random_moves;   // by the random moves
    const double S = std::clamp((ai.elo - weakened - 1000) / 2000.0, 0.0, 1.0);
    add(trf("{} (Elo)", tr(ai.spec->name)), ai.elo);
    if (ai.clocked) add(strf("%s %.2g s", tr("temps").c_str(), ai.eff_seconds), 70 * S * std::log2(std::clamp(ai.eff_seconds, 0.05, 30.0)));
    if (ai.random_moves != 0) add(tr("coups au hasard"), -weakened);
    const double moves = std::max(1, g.human_moves);
    if (g.hint_moves) { add(trf("{} coup(s) avec l'indice ou l'analyse", g.hint_moves), -150.0 - 100.0 * (g.hint_moves - 1)); e.pure = false; }
    if (g.eval_moves) { add(trf("barre d'\xC3\xA9valuation ({} % des coups)", int(std::lround(100 * g.eval_moves / moves))), -60 - 240 * g.eval_moves / moves); e.pure = false; }
    if (g.undos) { add(trf("{} retour(s) en arri\xC3\xA8re", g.undos), -60.0 * g.undos); e.pure = false; }
    static constexpr int POWER_COST[6] = {300, 450, 550, 650, 750, 900};
    if (const int k = g.power_used[human]) {
        add(trf("pouvoir \xC2\xAB {} \xC2\xBB, {} cases libres", tr(POWERS_NAMES[k - 1]), g.power_free[human]), -POWER_COST[k - 1] * (0.4 + 0.6 * g.power_free[human] / 56.0));
        e.pure = false;
    }
    int shut[2] = {0, 0};
    for (int side : {BLACK, WHITE})
        for (uint64_t b = g.match.start.bitboard(side); b; b &= b - 1)
            if (!free_around(g.match.start, std::countr_zero(b))) shut[side]++;
    if (shut[1 - human]) { add(trf("{} pi\xC3\xA8" "ce(s) adverse(s) enferm\xC3\xA9" "e(s)", shut[1 - human]), -300.0 * std::pow(shut[1 - human], 1.5)); e.pure = false; }
    if (shut[human]) add(trf("{} de tes pi\xC3\xA8" "ces enferm\xC3\xA9" "e(s)", shut[human]), 300.0 * shut[human] * S);
    const auto [b0, w0] = g.match.start.score();
    const int bonus = human == BLACK ? int(b0) - int(w0) : int(w0) - int(b0);
    if (bonus > 0) { add(tr("points de bonus"), -50.0 * bonus); e.pure = false; }
    if (bonus < 0) add(tr("points de bonus"), -50.0 * bonus * S);
    add(tr(human == WHITE ? "avec les Blancs" : "avec les Noirs"), human == WHITE ? 40 * S : -40);
    const int margin = g.match.score(human) - g.match.score(1 - human);
    if (!g.power_used[human]) add(trf("{} point(s) d'\xC3\xA9" "cart", margin), std::min(30, 2 * margin));
    e.total = std::max(0, e.total);
    return e;
}

// ─── @@THUNDER ──────────────────────────────────────────────────────────────
// The thunder trial (THUNDER_AIS), a surprise: nothing announces it. Won, it also unlocks
// every power (power_unlocked). A game counts when it
// is a game of "Jouer" from the starting position (no piece shut in, no bonus point), the
// human against one of these AIs, without hint, evaluation bar, analysis, undo or power,
// and the AI not weakened (its Elo with the player's settings at least its roster's, no
// extra random moves, at least 2 s per move: eff_seconds >= 2, twice the time its Elo was
// measured at, as in the campaign). A win
// with Black, a win or a draw with White: the result is kept (Settings::thunder); the
// last one wins the armour (game.thunder_event: thunder_celebrate, the end card's line).
void thunder_check(App& a) {
    auto& g = a.game;
    if (g.campaign || g.puzzle_mode || g.slot[0].human() == g.slot[1].human()) return;
    const int human = g.slot[BLACK].human() ? BLACK : WHITE;
    if (a.thunder_test) {   // --thunder-test: any game won against an AI wins the armour (not saved)
        if (g.match.winner() != human || a.settings.thunder_won()) return;
        for (const char* id : THUNDER_AIS)
            for (const char* c : {":black", ":white"}) a.settings.thunder.push_back(std::string(id) + c);
        g.thunder_event = true;
        a.campaign_look();
        return;
    }
    const Slot& ai = g.slot[1 - human];
    if (std::find_if(std::begin(THUNDER_AIS), std::end(THUNDER_AIS), [&](const char* id) { return ai.who == id; }) == std::end(THUNDER_AIS)) return;
    if (g.hint_moves || g.eval_moves || g.undos || g.power_used[0] || g.power_used[1]) return;
    const Yolah start;
    if (g.match.start.bitboard(BLACK) != start.bitboard(BLACK) || g.match.start.bitboard(WHITE) != start.bitboard(WHITE) ||
        g.match.start.empty_bitboard() != start.empty_bitboard() || g.match.start.score() != start.score()) return;
    if (ai.elo < ai.spec->elo || ai.random_moves > 0 || (ai.clocked && ai.eff_seconds < 1.999)) return;
    const int win = g.match.winner();
    if (!(win == human || (win < 0 && human == WHITE))) return;
    const std::string key = ai.who + (human == BLACK ? ":black" : ":white");
    auto& st = a.settings.thunder;
    if (std::find(st.begin(), st.end(), key) != st.end()) return;
    const bool before = a.settings.thunder_won();
    st.push_back(key);
    g.thunder_event = !before && a.settings.thunder_won();
    a.save_settings();
    if (g.thunder_event) a.campaign_look();   // the figurine puts the armour on
}

void game_logic(App& a) {
    auto& g = a.game;
    const bool anim = g.board.animating(a.time);
    if (g.puzzle_mode && g.intro) return;   // a puzzle's introduction card
    // First: the move that lands on a target ends the game, won for its player.
    // (also when that move ends the game: the target is taken before the board is blocked)
    if (g.puzzle_mode && g.puzzle.goal == Puzzle::First && !g.match.stopped && !g.over && !g.match.history.empty()) {
        const Move last = g.match.history.back();
        if (last != Move::none() && (g.puzzle.targets >> last.to_sq() & 1)) {
            g.settled = g.match.side_of(g.match.history.size() - 1) == g.puzzle.human ? PuzzleOutcome::Win : PuzzleOutcome::Loss;
            g.match.stopped = true;
            for (auto& sl : g.slot)
                if (sl.agent) sl.agent->cancel();
        }
    }
    // All: the move that takes a side's last target (all taken by itself) ends the game, won for it.
    if (g.puzzle_mode && g.puzzle.goal == Puzzle::All && !g.match.stopped && !g.over && !g.match.history.empty() &&
        g.match.history.back() != Move::none() && (g.puzzle.targets >> g.match.history.back().to_sq() & 1)) {
        const Move last = g.match.history.back();
        Match before = g.match;   // (copied only after a move onto a target)
        if (before.undo() && finishes_all(g.puzzle, before.pos, targets_taken(g.puzzle, before).dead, last)) {
            g.settled = g.match.side_of(g.match.history.size() - 1) == g.puzzle.human ? PuzzleOutcome::Win : PuzzleOutcome::Loss;
            g.match.stopped = true;
            for (auto& sl : g.slot)
                if (sl.agent) sl.agent->cancel();
        }
    }
    // Keys: the move that blocks a key piece ends the game (won by the side that moved when it
    // blocks one of the opponent's, else lost), and so does the limit of turns.
    if (g.puzzle_mode && g.puzzle.goal == Puzzle::Keys && !g.match.stopped && !g.over && !g.match.history.empty()) {
        const int mover = g.match.side_of(g.match.history.size() - 1);
        if (int v; targets_taken(g.puzzle, g.match).keys.ends(g.match.pos, mover, v)) {
            g.settled = v == 0 ? PuzzleOutcome::Open : (v > 0) == (mover == g.puzzle.human) ? PuzzleOutcome::Win : PuzzleOutcome::Loss;
            g.match.stopped = true;
            for (auto& sl : g.slot)
                if (sl.agent) sl.agent->cancel();
        }
    }
    // "N more targets" settled by counting: won (always) when the player's lead stays at the
    // goal even if the opponent took every target still within its reach; lost (Puzzle::stop_short)
    // when the lead plus every target still within the player's reach is below the goal. (The
    // reach only shrinks: squares never become free again, and the walls counted, the opponent's
    // own targets, never open; walls by order may open, they are not counted as closed.)
    if (g.puzzle_mode && g.puzzle.goal == Puzzle::Collect && !g.match.over() && !g.match.history.empty()) {
        const auto t = targets_taken(g.puzzle, g.match);
        // (with owners: each side counts only the targets it may take)
        const int left_me = std::popcount(g.walls.eligible(g.puzzle.human) & reachable_free(g.match.pos, g.puzzle.human, &g.walls));
        const int left_opp = std::popcount(g.walls.eligible(1 - g.puzzle.human) & reachable_free(g.match.pos, 1 - g.puzzle.human, &g.walls));
        const int lead = t[g.puzzle.human] - t[1 - g.puzzle.human];
        if (lead - left_opp >= g.puzzle.margin) {
            g.settled = PuzzleOutcome::Win;
            g.match.stopped = true;
            for (auto& sl : g.slot)
                if (sl.agent) sl.agent->cancel();
        } else if (g.puzzle.stop_short && lead + left_me < g.puzzle.margin) {
            g.settled = PuzzleOutcome::Loss;
            g.short_of_targets = true;
            g.match.stopped = true;
            for (auto& sl : g.slot)
                if (sl.agent) sl.agent->cancel();
        }
    }
    // A side blocked for good (Puzzle::stop_blocked, stop_ai_blocked): the result with
    // the best play of the other side, by the exact solver (Points: instant, the
    // regions are all private to the side that can move), within a node budget;
    // without an answer the game goes on. Tried once per position.
    if (g.puzzle_mode && (g.puzzle.stop_blocked || g.puzzle.stop_ai_blocked) && !g.match.over() && g.blocked_checked != g.token) {
        g.blocked_checked = g.token;
        const Puzzle& p = g.puzzle;
        // (a side blocked from the start, as in a puzzle played alone, does not end it)
        const bool me_blocked = reachable_free(g.match.pos, p.human, g.match.walls) == 0 && reachable_free(g.match.start, p.human, g.match.walls) != 0;
        const bool ai_blocked = reachable_free(g.match.pos, 1 - p.human, g.match.walls) == 0 && reachable_free(g.match.start, 1 - p.human, g.match.walls) != 0;
        if ((me_blocked && p.stop_blocked) || (ai_blocked && p.stop_ai_blocked)) {
            EndgameSolver solver(puzzle_solver_options(p, 20));
            solver.set_node_limit(4000000);
            bool ok = false;
            const int d = puzzle_lead(solver, g.match.pos, p, targets_taken(p, g.match), nullptr, ok);
            if (ok) {
                g.settled = d > 0 ? PuzzleOutcome::Win : PuzzleOutcome::Loss;
                g.match.stopped = true;
                for (auto& sl : g.slot)
                    if (sl.agent) sl.agent->cancel();
            }
        }
    }
    // The player can no longer take a target (Puzzle::stop_no_target): stop, lost. First, All: the
    // goal is out of reach. Collect: its lead can only shrink; below the goal, lost; else lost if
    // the opponent, playing its best, catches up (exact solver; a win or no answer: play on).
    if (g.puzzle_mode && g.puzzle.goal != Puzzle::Points && g.puzzle.goal != Puzzle::Keys && g.puzzle.stop_no_target && !g.match.over() && g.no_target_checked != g.token) {
        g.no_target_checked = g.token;
        const Puzzle& p = g.puzzle;
        const uint64_t reach = reachable_free(g.match.pos, p.human, g.match.walls), free = g.match.pos.free_squares();
        const TargetsTaken taken = targets_taken(p, g.match);
        const bool cannot = p.goal == Puzzle::All ? ((taken.dead >> p.human & 1) || (all_targets_of(p, p.human) & free & ~reach) != 0)
                                                  : (reach & g.walls.eligible(p.human)) == 0;
        if (cannot) {
            int settled = PuzzleOutcome::Loss;
            if (p.goal == Puzzle::Collect && taken[p.human] - taken[1 - p.human] >= p.margin) {
                EndgameSolver solver(puzzle_solver_options(p, 20));
                solver.set_node_limit(4000000);
                bool ok = false;
                const int d = puzzle_lead(solver, g.match.pos, p, taken, nullptr, ok);
                settled = ok && d <= 0 ? PuzzleOutcome::Loss : PuzzleOutcome::Running;
            }
            if (settled != PuzzleOutcome::Running) {
                g.settled = settled;
                g.no_target_stop = true;
                g.match.stopped = true;
                for (auto& sl : g.slot)
                    if (sl.agent) sl.agent->cancel();
            }
        }
    }
    if (g.puzzle_mode && (g.puzzle.end_win >= 0 || g.puzzle.end_loss >= 0) && !g.match.over()) puzzle_early_end(a);
    if (g.match.over()) {
        if (!g.over && !anim) {
            g.over = true;
            g.over_t = a.time;
            if (g.puzzle_mode) {   // the goal: win by at least `margin` (or settled early)
                bool ok = puzzle_goal_met(a);
                int medal_event = 0;   // a level finished, or finished better (@@MEDALS)
                if (ok && !g.from_editor) {
                    if (!a.solved(g.puzzle.id)) {
                        // the hints asked up to this first success (retries and undone moves included)
                        a.settings.puzzles_done.push_back(g.puzzle.id);
                        a.settings.puzzle_hints[g.puzzle.id] = g.hints_used;
                        a.settings.hints_pending.erase(g.puzzle.id);
                    }
                    for (const Level& l : a.levels) {   // every level that holds the puzzle
                        if (std::find(l.puzzles.begin(), l.puzzles.end(), g.puzzle.id) == l.puzzles.end()) continue;
                        int hints = 0;
                        const int m = level_medal(a, l, &hints);
                        int& best = a.settings.level_medals[l.id];
                        if (m > best) {
                            g.medal_level = l.name;
                            g.medal_first = best == 0;
                            g.medal_hints = hints;
                            medal_event = m;
                            best = m;
                        }
                    }
                    a.save_settings();
                    if (medal_event == 3) a.campaign_look();   // the breastplate's medal counts the level (@@MEDALS)
                }
                g.medal = medal_event;
                if (ok) {
                    a.fx.add(std::make_unique<Confetti>(Box{0, 0, float(a.w), float(a.h)}, a.rng));
                    a.audio.play("win");   // the puzzle solved: the victory's fanfare (@@AUDIO)
                    if (medal_event) a.level_celebrate(medal_event, g.medal_level, g.medal_hints, g.medal_first);
                } else a.audio.play("lose");   // failed: the defeat's falling scale
                return;
            }
            int win = g.match.winner();
            bool human_won = win >= 0 && g.slot[win].human() && !g.slot[1 - win].human();
            if (g.campaign && human_won) a.campaign_won(g.slot[1 - win].who);
            if (human_won && !is_baby(g.match.start)) {   // the Exploit (@@EXPLOIT), a new best one kept (none on Baby Yolah yet)
                Exploit e = exploit_score(a, win);
                g.exploit = e.total;
                g.exploit_pure = e.pure;
                g.exploit_parts = std::move(e.parts);
                const std::string info = trf("{}, {} s par coup", tr(g.slot[1 - win].spec->name), strf("%.2g", g.slot[1 - win].eff_seconds));
                g.exploit_record = g.exploit > a.settings.best_exploit;
                g.exploit_pure_record = e.pure && g.exploit > a.settings.best_pure;
                if (g.exploit_record) { a.settings.best_exploit = g.exploit; a.settings.best_exploit_info = info; }
                if (g.exploit_pure_record) { a.settings.best_pure = g.exploit; a.settings.best_pure_info = info; }
                if (g.exploit_record || g.exploit_pure_record) {
                    a.save_settings();
                    a.campaign_look();   // the plate
                }
            }
            thunder_check(a);
            {   // the sound of the end (@@AUDIO), the rarest event first; a missing WAV plays nothing
                const bool vs_ai = g.slot[0].human() != g.slot[1].human();
                const int human = g.slot[BLACK].human() ? BLACK : WHITE;
                if (g.thunder_event) a.audio.play("thunder");
                else if (g.campaign && g.camp_event) a.audio.play("armour");
                else if (g.exploit_record || g.exploit_pure_record) {   // the victory's fanfare, then the record's as it ends, with its title
                    const float at = std::max(0.0f, a.audio.length("win") - 0.4f);
                    a.audio.play("win");
                    a.audio.play("record", 1.0f, at);
                    const std::string what = trf(g.exploit_pure ? "Exploit pur : {}" : "Exploit : {}", g.exploit);
                    a.celebration.add(std::make_unique<Delayed>(at, std::make_unique<RecordTitle>(V2{a.w * 0.5f, a.h * 0.8f}, tr("Nouveau record !"), what, a.s,
                                                                                                  std::max(4.0f, a.audio.length("record")))));
                }
                else if (vs_ai) a.audio.play(win < 0 ? "draw" : win == human ? "win" : "lose");
                else if (g.slot[0].human()) a.audio.play(win < 0 ? "draw" : "win");   // two humans
            }
            if (human_won) a.celebrate(g.slot[1 - win].spec);
            else if (g.thunder_event) a.celebrate(nullptr);   // won by a draw with White
            else if (win >= 0 && g.slot[0].human() && g.slot[1].human()) a.celebrate(nullptr);
        }
        return;
    }
    if (anim) return;
    const int side = g.match.to_move();
    Slot& sl = g.slot[side];
    if (g.frozen[side] > 0) {   // Gel (@@POWERS): this side passes, though it could move
        if (g.pass_at < 0) g.pass_at = a.time + 0.7;
        if (a.time >= g.pass_at) {
            g.pass_at = -1;
            g.frozen[side]--;
            g.forced_pass = true;
            a.play_move(Move::none());
            g.forced_pass = false;
            g.undo_floor = g.match.history.size();
            if (g.frozen[side] == 0) power_thaw(a, side);
            else a.notify_at(strf("%s sont gel\xC3\xA9s : ils passent.", side_name(side)), g.board.area.center());
        }
        return;
    }
    if (must_pass(g.match.pos, g.match.walls)) {
        // the first pass waits a moment (the message); the next ones are immediate
        // The first pass waits for its message; none (no wait) for a puzzle side blocked from the start.
        const bool silent = g.puzzle_mode && reachable_free(g.match.start, side, g.match.walls) == 0;
        if (g.pass_at < 0) g.pass_at = a.time + (g.match.has_passed(side) || silent ? 0.0 : 0.8);
        if (a.time >= g.pass_at) {
            g.pass_at = -1;
            a.play_move(Move::none());
        }
        return;
    }
    if (!sl.human() && !g.paused) {
        if (!sl.agent->thinking(g.token)) {
            if (g.puzzle_mode) {
                const TargetsTaken t = targets_taken(g.puzzle, g.match);
                sl.agent->think(g.match.pos, g.token, t.dead, t.keys);
            } else sl.agent->think(g.match.pos, g.token);
            g.think_t0 = a.time;
        }
        // The intuitive player shows its network on the board: its move waits until what it
        // saw in this position has been on the board for 1.5 s (it plays at once otherwise).
        if (sl.who == "intuitive" && (a.view.intent || a.view.matters) && (!g.puzzle_mode || g.from_editor) && !g.campaign
            && (g.insight_token != g.token || a.time - g.insight_t0 < 1.5)) return;
        Move m = Move::none();
        double secs = 0;
        std::string err;
        if (sl.agent->poll(g.token, m, secs, err)) {
            sl.last_seconds = secs;
            if (!err.empty()) {
                sl.error = err;
                g.paused = true;
                a.notify(sl.spec->name + tr(" : erreur (") + err + ")");
            } else if (!is_legal(g.match.pos, m, g.match.walls)) {
                g.paused = true;
                a.notify(sl.spec->name + tr(" a propos\xC3\xA9 un coup ill\xC3\xA9gal : ") + move_name(m));
            } else {
                a.play_move(m);
            }
        }
    }
}

void draw_eval_bar(App& a, Box bar, const Analyzer::Snapshot& snap) {
    auto& g = a.game;
    const float s = a.s;
    float target = snap.valid && snap.token == g.token ? eval_share(snap.value) : g.eval_shown;
    if (g.match.over()) {
        int win = g.match.winner();
        target = win == BLACK ? 1.0f : win == WHITE ? 0.0f : 0.5f;
    }
    g.eval_shown += (target - g.eval_shown) * std::min(1.0f, 5 * a.ui.dt);
    // The side at the bottom of the board fills the bar from the bottom.
    const int bottom_side = g.board.flipped ? WHITE : BLACK;
    float bottom_share = bottom_side == BLACK ? g.eval_shown : 1 - g.eval_shown;
    Rgba col_black = hex(0x20242c), col_white = hex(0xf1f3f6);
    Rgba col_bottom = bottom_side == BLACK ? col_black : col_white, col_top = bottom_side == BLACK ? col_white : col_black;
    draw::shadow({bar.x, bar.y + 4 * s, bar.w, bar.h}, bar.w / 2, 14 * s, hex(0x000000, 120));
    draw::round_box(bar, bar.w / 2, col_top);
    float hb = bar.h * bottom_share;
    draw::clip(&bar);
    draw::round_box({bar.x, bar.bottom() - hb, bar.w, hb + bar.w}, bar.w / 2, col_bottom);
    draw::clip(nullptr);
    draw::rect({bar.x, bar.y + bar.h / 2, bar.w, 1}, hex(0xff0000, 120));
    draw::round_frame(bar, bar.w / 2, 1, hex(0xffffff, 40));
    if (snap.valid && snap.token == g.token) {
        bool black_ahead = snap.value >= 0;
        // a won game: "Gain", "+", the margin on three lines (on one they overflow the bar)
        std::vector<std::string> lines;
        if (std::abs(snap.value) > EVAL_WIN) lines = {tr("Gain"), "+", std::to_string(std::abs(snap.value) - EVAL_WIN)};
        else lines = {eval_text(snap.value)};
        bool lead_bottom = (black_ahead == (bottom_side == BLACK));
        float fs = 12 * s;
        for (auto& l : lines)   // shrunk until the widest line fits in the bar
            fs = std::min(fs, 12 * s * (bar.w - 4 * s) / std::max(1.0f, a.text.width(Font::Black, 12 * s, l)));
        const float lh = a.text.line_height(Font::Black, fs) * 0.9f, th = lh * lines.size();
        float y = lead_bottom ? bar.bottom() - 8 * s - th : bar.y + 8 * s;
        Rgba fg = (lead_bottom ? col_bottom : col_top).r > 128 ? hex(0x20242c) : hex(0xf1f3f6);
        for (auto& l : lines) { a.text.draw(Font::Black, fs, l, {bar.center().x, y}, fg, Align::Center); y += lh; }
    }
}

void draw_player_card(App& a, Box b, int side, bool active) {
    auto& g = a.game;
    const float s = a.s;
    const Slot& sl = g.slot[side];
    float k = a.ui.anim(strf("card%d", side), active);
    draw::round_box(b, 14 * s, with_alpha(mix(hex(0xffffff), a.theme().accent, k), 0.04f + 0.1f * k));
    draw::round_frame(b, 14 * s, 1.5f * s, with_alpha(a.theme().accent, 0.15f + 0.85f * k));
    float pr = b.h * 0.33f;
    draw_piece(a.game_sprite(side), side, {b.x + 18 * s + pr, b.center().y}, pr, 0.3f * k, a.time, 1, sl.human());
    float tx = b.x + 34 * s + 2 * pr;
    a.text.draw(Font::Bold, 19 * s, a.slot_name(sl), {tx, b.y + 14 * s}, pal::text);
    std::string sub = sl.human() ? strf("Humain \xE2\x80\xA2 %s", side_name(side))
                                 : elo_label(*sl.spec, a.settings.ai_options.contains(sl.who) ? a.settings.ai_options[sl.who] : json()) + " \xE2\x80\xA2 " + side_name(side);
    a.text.draw(Font::Regular, 14 * s, sub, {tx, b.y + 40 * s}, pal::dim);
    std::string status;
    if (active && !g.match.over()) {
        if (sl.human()) status = "\xC3\x80 toi de jouer";
        else if (g.paused) status = "en pause";
        else {
            int dots = int(a.time * 3) % 4;
            status = strf("r\xC3\xA9" "fl\xC3\xA9" "chit%s  %.1f s", std::string(dots, '.').c_str(), a.time - g.think_t0);
        }
    } else if (!sl.human() && sl.last_seconds > 0) {
        status = strf("dernier coup : %.2f s", sl.last_seconds);
    }
    a.text.draw(Font::Regular, 14 * s, status, {tx, b.y + 60 * s}, active ? a.theme().accent : pal::faint);
    if (g.puzzle_mode && g.puzzle.goal == Puzzle::All) {   // what counts: its targets taken out of all of them
        const auto t = targets_taken(g.puzzle, g.match);
        const int total = std::popcount(all_targets_of(g.puzzle, side));
        a.text.draw(Font::Black, 40 * s, strf("%d/%d", t[side], total), {b.right() - 20 * s, b.center().y - 34 * s}, t.dead >> side & 1 ? pal::faint : TARGET_RED, Align::Right);
        a.text.draw(Font::Regular, 13 * s, t.dead >> side & 1 ? std::string(tr("ne peut plus finir")) : strf("cibles \xE2\x80\xA2 %d points", g.match.score(side)), {b.right() - 20 * s, b.center().y + 14 * s}, pal::faint, Align::Right);
    } else if (g.puzzle_mode && g.puzzle.goal == Puzzle::Keys && g.puzzle.turns > 0) {   // what counts: the moves still to play before the limit
        const KeyState ks = targets_taken(g.puzzle, g.match).keys;
        const int left = g.match.to_move() == side ? (std::max(ks.left, 0) + 1) / 2 : std::max(ks.left, 0) / 2;
        a.text.draw(Font::Black, 40 * s, std::to_string(left), {b.right() - 20 * s, b.center().y - 34 * s}, KEY_GOLD, Align::Right);
        a.text.draw(Font::Regular, 13 * s, strf("%s \xE2\x80\xA2 %d points", tr(left > 1 ? "coups restants" : "coup restant").c_str(), g.match.score(side)), {b.right() - 20 * s, b.center().y + 14 * s}, pal::faint, Align::Right);
    } else if (g.puzzle_mode && g.puzzle.goal == Puzzle::Collect) {   // what counts: the targets taken (the points below them)
        const auto t = targets_taken(g.puzzle, g.match);
        a.text.draw(Font::Black, 40 * s, std::to_string(t[side]), {b.right() - 20 * s, b.center().y - 34 * s}, TARGET_RED, Align::Right);
        a.text.draw(Font::Regular, 13 * s, strf("cibles \xE2\x80\xA2 %d points", g.match.score(side)), {b.right() - 20 * s, b.center().y + 14 * s}, pal::faint, Align::Right);
    } else a.text.draw(Font::Black, 40 * s, std::to_string(g.match.score(side)), {b.right() - 20 * s, b.center().y - 26 * s}, pal::text, Align::Right);
}

void tab_moves(App& a, Box b) {
    auto& g = a.game;
    const float s = a.s;
    const auto& hist = g.match.history;
    const int first = g.match.start.current_player();   // the side of the first move
    const int n_rows = int((hist.size() + first + 1) / 2);
    const float rh = 30 * s;
    float content = n_rows * rh;
    Box list{b.x, b.y + 26 * s, b.w, b.h - 26 * s};     // the rows, under the header
    if (a.ui.hover(b)) g.move_scroll -= a.in.wheel * rh * 3;
    g.move_scroll = std::clamp(g.move_scroll, 0.0f, std::max(0.0f, content - list.h + 10 * s));
    a.text.draw(Font::Bold, 14 * s, "Noirs", {b.x + 70 * s, b.y}, pal::faint);
    a.text.draw(Font::Bold, 14 * s, "Blancs", {b.x + 230 * s, b.y}, pal::faint);
    draw::clip(&list);
    for (int row = 0; row < n_rows; row++) {
        float y = list.y + row * rh - g.move_scroll;
        if (y < list.y - rh || y > list.bottom()) continue;
        if (row % 2 == 0) draw::round_box({list.x, y, list.w, rh}, 6 * s, hex(0xffffff, 8));
        a.text.draw(Font::Regular, 15 * s, strf("%d.", row + 1), {list.x + 12 * s, y + 6 * s}, pal::faint);
        for (int col = 0; col < 2; col++) {
            int i = row * 2 + col - first;
            if (i < 0 || i >= int(hist.size())) continue;
            bool last = i == int(hist.size()) - 1;
            V2 p{list.x + (70 + 160 * col) * s, y + 5 * s};
            if (last) draw::round_box({p.x - 8 * s, y + 3 * s, 130 * s, rh - 6 * s}, 6 * s, with_alpha(a.theme().accent, 0.25f));
            a.text.draw(last ? Font::Bold : Font::Regular, 16 * s, move_name(hist[i]), p, hist[i] == Move::none() ? pal::faint : pal::text);
        }
    }
    draw::clip(nullptr);
    if (hist.empty()) a.text.draw(Font::Regular, 15 * s, "Aucun coup jou\xC3\xA9 pour l'instant.", {list.x + 12 * s, list.y + 8 * s}, pal::faint);
}

void tab_analysis(App& a, Box b, const Analyzer::Snapshot& snap) {
    auto& g = a.game;
    const float s = a.s;
    float y = b.y;
    bool fresh = snap.valid && snap.token == g.token;
    if (g.match.over()) {
        a.text.draw(Font::Bold, 18 * s, "Partie termin\xC3\xA9" "e.", {b.x, y}, pal::text);
        return;
    }
    if (!fresh) {
        a.text.draw(Font::Regular, 16 * s, snap.error.empty() ? "Analyse en cours\xE2\x80\xA6" : tr("Analyse impossible : ") + snap.error, {b.x, y}, pal::dim);
        return;
    }
    bool black = snap.value >= 0;
    std::string who = std::abs(snap.value) > EVAL_WIN ? strf("%s gagnent \xC3\xA0 coup s\xC3\xBBr", tr(black ? "Les Noirs" : "Les Blancs").c_str())
                                                      : (std::abs(snap.value) < 600 ? std::string("Position \xC3\xA9quilibr\xC3\xA9" "e") : strf("Avantage %s", side_name(black ? BLACK : WHITE)));
    a.text.draw(Font::Black, 26 * s, eval_text(snap.value), {b.x, y}, pal::text);
    a.text.draw(Font::Bold, 17 * s, who, {b.x + 120 * s, y + 6 * s}, pal::dim);
    y += 44 * s;
    // A horizontal version of the bar.
    Box hb{b.x, y, b.w, 10 * s};
    draw::round_box(hb, 5 * s, hex(0xf1f3f6));
    draw::round_box({hb.x, hb.y, hb.w * eval_share(snap.value), hb.h}, 5 * s, hex(0x20242c));
    draw::round_frame(hb, 5 * s, 1, hex(0xffffff, 50));
    y += 24 * s;
    a.text.draw(Font::Regular, 15 * s, strf("Profondeur %d \xE2\x80\xA2 %.1f M n\xC5\x93uds \xE2\x80\xA2 %.1f s%s", snap.depth, snap.nodes / 1e6, snap.seconds, snap.running ? " \xE2\x80\xA2 en cours" : ""),
                {b.x, y}, pal::dim);
    y += 30 * s;
    a.text.draw(Font::Bold, 16 * s, "Meilleur coup", {b.x, y}, pal::faint);
    a.text.draw(Font::Black, 18 * s, move_name(snap.best) + strf("  (%s)", side_name(g.match.to_move())), {b.x + 140 * s, y - 1 * s}, a.theme().hint);
    y += 34 * s;
    a.text.draw(Font::Bold, 16 * s, "Variante principale", {b.x, y}, pal::faint);
    y += 26 * s;
    // The variation as chips, wrapped.
    float x = b.x;
    int side = g.match.to_move();
    for (size_t i = 0; i < snap.pv.size(); i++) {
        std::string lbl = move_name(snap.pv[i]);
        float w = a.text.width(Font::Bold, 15 * s, lbl) + 18 * s;
        if (x + w > b.right()) { x = b.x; y += 32 * s; }
        if (y > b.bottom() - 110 * s) break;
        draw::round_box({x, y, w, 26 * s}, 13 * s, side == BLACK ? hex(0x20242c) : hex(0xe9ecf1));
        a.text.draw(Font::Bold, 15 * s, lbl, {x + w / 2, y + 4 * s}, side == BLACK ? hex(0xf1f3f6) : hex(0x20242c), Align::Center);
        x += w + 6 * s;
        side = 1 - side;
    }
    y = std::max(y + 44 * s, b.bottom() - 112 * s);
    a.ui.toggle("g_hint", {b.x, y, b.w, 30 * s}, "Indice sur le plateau (H)", a.view.hint);
    a.ui.toggle("g_pv", {b.x, y + 36 * s, b.w, 30 * s}, "Variante sur le plateau", a.view.pv);
    a.ui.toggle("g_eval", {b.x, y + 72 * s, b.w, 30 * s}, "Barre d'\xC3\xA9valuation (E)", a.view.eval);
}

// The intuitive player's network, in the AI tab: the two displays on the board, and what it
// sees in the position (whoever is to move): the win chance it gives the side to move, how
// sure it is of its move, its five preferred moves with their probabilities.
float tab_ai_network(App& a, Box b, float y, AiAgent& agent) {
    auto& g = a.game;
    const float s = a.s;
    a.ui.toggle("g_intent", {b.x, y, b.w, 30 * s}, "Ses coups pr\xC3\xA9" "f\xC3\xA9r\xC3\xA9s sur le plateau (I)", a.view.intent);
    a.ui.toggle("g_matters", {b.x, y + 34 * s, b.w, 30 * s}, "Les cases qui comptent (C)", a.view.matters);
    y += 74 * s;
    if (a.view.matters)
        y += a.text.paragraph(Font::Regular, 14 * s, "Le r\xC3\xA9seau rejuge la position avec un trou \xC3\xA0 la place de chaque case libre, l'une apr\xC3\xA8s l'autre. En vert, les cases qui servent le camp qui doit jouer ; en rouge, celles qui servent son adversaire. Le nombre : les points de chances de gagner que ce camp perdrait sans la case.",
                                {b.x, y, b.w, 80 * s}, pal::dim) + 10 * s;
    if (!(a.view.intent || a.view.matters) || g.match.over()) return y;
    const PolicyPlayer::Insight* in = agent.insight(g.token);
    if (!in || in->moves.empty()) {
        a.text.draw(Font::Regular, 14 * s, "Le r\xC3\xA9seau regarde la position\xE2\x80\xA6", {b.x, y}, pal::dim);
        return y + 26 * s;
    }
    const int stm = g.match.to_move();
    const float chance = 0.5f + 0.5f * in->value;
    a.text.draw(Font::Bold, 17 * s, strf("Chances des %s selon lui : %d %%", tr(stm == BLACK ? "Noirs" : "Blancs").c_str(), int(std::lround(100 * chance))), {b.x, y}, pal::text);
    y += 28 * s;
    // the bar: the side to move's share in its colour, the rest in the other's, framed, the middle marked
    Box hb{b.x, y, b.w, 14 * s};
    const Rgba dark = hex(0x2c313b), light = hex(0xf1f3f6);
    draw::round_box(hb, 7 * s, stm == BLACK ? light : dark);
    draw::round_box({hb.x, hb.y, std::max(hb.h, hb.w * chance), hb.h}, 7 * s, stm == BLACK ? dark : light);
    draw::round_frame(hb, 7 * s, std::max(1.0f, 1.5f * s), hex(0x9aa4b4));
    draw::rect({hb.center().x - 1 * s, hb.y - 3 * s, 2 * s, hb.h + 6 * s}, a.theme().accent);
    y += 24 * s;
    std::vector<size_t> ord(in->moves.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](size_t x, size_t z) { return in->prob[x] > in->prob[z]; });
    const float top = in->prob[ord[0]];
    a.text.draw(Font::Regular, 16 * s, top > 0.8f ? "Il est s\xC3\xBBr de son coup." : top > 0.45f ? "Il a une pr\xC3\xA9" "f\xC3\xA9rence nette." : "Il h\xC3\xA9site entre plusieurs coups.", {b.x, y}, pal::dim);
    y += 28 * s;
    static const uint32_t RANK_C[5] = {0xffd34a, 0xdfe8f4, 0xe0975a, 0x8ab4ff, 0xc89aff};
    for (size_t r = 0; r < std::min<size_t>(5, ord.size()) && y < b.bottom() - 26 * s; r++) {
        const float pk = in->prob[ord[r]];
        draw::circle({b.x + 11 * s, y + 11 * s}, 11 * s, hex(RANK_C[r]));
        a.text.draw(Font::Black, 14 * s, std::to_string(r + 1), {b.x + 11 * s, y + 2 * s}, hex(0x141820), Align::Center);
        a.text.draw(Font::Bold, 17 * s, move_name(in->moves[ord[r]]), {b.x + 32 * s, y}, pal::text);
        Box bar{b.x + 130 * s, y + 7 * s, b.w - 210 * s, 9 * s};
        draw::round_box(bar, 4.5f * s, hex(0xffffff, 18));
        draw::round_box({bar.x, bar.y, std::max(bar.h, bar.w * pk), bar.h}, 4.5f * s, hex(RANK_C[r]));
        a.text.draw(Font::Bold, 16 * s, strf("%.1f %%", 100 * pk), {b.right(), y}, pal::text, Align::Right);
        y += 28 * s;
    }
    return y + 6 * s;
}

void tab_ai(App& a, Box b) {
    auto& g = a.game;
    const float s = a.s;
    float y = b.y;
    bool any = false;
    // The intuitive AI's network displays (tab_ai_network) need room: with two AIs, the
    // other one is shown short (no description, no engine line), and so is its own engine line.
    auto with_net = [&](const Slot& sl) { return sl.who == "intuitive" && sl.agent && (!g.puzzle_mode || g.from_editor) && !g.campaign; };
    const bool tight = !g.slot[BLACK].human() && !g.slot[WHITE].human() && (with_net(g.slot[BLACK]) || with_net(g.slot[WHITE]));
    draw::clip(&b);
    for (int side : {BLACK, WHITE}) {
        const Slot& sl = g.slot[side];
        if (sl.human()) continue;
        any = true;
        draw_piece(a.game_sprite(side), side, {b.x + 24 * s, y + 24 * s}, 22 * s, 0, a.time);
        a.text.draw(Font::Bold, 18 * s, sl.spec->name, {b.x + 58 * s, y + 2 * s}, pal::text);
        a.text.draw(Font::Regular, 14 * s, elo_label(*sl.spec, a.settings.ai_options.contains(sl.who) ? a.settings.ai_options[sl.who] : json()) + strf(" \xE2\x80\xA2 %s \xE2\x80\xA2 joue les %s", tr(sl.spec->family).c_str(), side_name(side)),
                    {b.x + 58 * s, y + 26 * s}, pal::dim);
        y += 56 * s;
        // the network's displays on: its panel takes the room of the description
        const bool net_panel = with_net(sl) && (a.view.intent || a.view.matters);
        const bool brief = tight && !with_net(sl);
        float hgt = 0;
        if (!net_panel) {
            if (!brief) {
                hgt = a.text.paragraph(Font::Regular, 14 * s, sl.spec->description, {b.x, y, b.w, 120 * s}, pal::text);
                y += hgt + 8 * s;
            }
            if (!sl.spec->baby_only) {   // (Baby Yolah's perfect player: no lesson yet)
                if (a.ui.button("course" + std::to_string(side), {b.x, y, std::min(b.w, 260 * s), 36 * s}, "Comprendre cette IA  \xE2\x86\x92", Style::Primary, true, 15))
                    a.open_course(sl.who);
                y += 46 * s;
            }
        }
        std::string info = sl.agent && !net_panel && !tight ? sl.agent->info() : "";
        if (!info.empty()) {
            hgt = a.text.paragraph(Font::Regular, 12 * s, tr("Moteur : ") + info, {b.x, y, b.w, 70 * s}, pal::faint);
            y += hgt + 4 * s;
        }
        if (with_net(sl)) y = tab_ai_network(a, b, y, *sl.agent);
        y += 16 * s;
    }
    draw::clip(nullptr);
    if (!any) a.text.paragraph(Font::Regular, 15 * s, "Deux humains s'affrontent : pas d'IA dans cette partie. L'onglet Analyse reste disponible.", b, pal::dim);
    if (y < b.bottom() - 24 * s)   // (under the network's panel: no room)
        a.text.paragraph(Font::Regular, 12 * s, "Analyse : Minimax NNUE dev (1 thread), ind\xC3\xA9pendant des joueurs.", {b.x, b.bottom() - 18 * s, b.w, 20 * s}, pal::faint);
}

// Leaving a puzzle: back to the editor (a test) or to the puzzles.
void leave_puzzle(App& a) {
    if (a.game.from_editor) a.go(Scene::Editor);
    else a.go(Scene::Puzzles);
}

void draw_puzzle_over(App& a, Box area, float k) {
    auto& g = a.game;
    const float s = a.s;
    const Puzzle& p = g.puzzle;
    int margin = g.match.score(p.human) - g.match.score(1 - p.human);
    bool ok = puzzle_goal_met(a);
    const auto taken = targets_taken(p, g.match);
    const bool ai_test = !g.slot[p.human].human();
    const bool hint_line = ok && !ai_test && !g.from_editor;   // the hints of this success, the level's medal (@@MEDALS)
    Box card{area.center().x - 250 * s, area.center().y - 160 * s - (hint_line ? 18 : 0) * s + (1 - k) * 40 * s, 500 * s, (320 + (hint_line ? 36 : 0)) * s};
    a.ui.panel(card, 22, with_alpha(pal::panel, k));
    if (hint_line) {
        // what counts for the medal: the hints of the first success
        const auto it = a.settings.puzzle_hints.find(p.id);
        const int hints = it == a.settings.puzzle_hints.end() ? 0 : it->second;
        std::string line = g.replayed ? tr("Premi\xC3\xA8re r\xC3\xA9ussite : ") + (hints == 0 ? tr("sans indice") : hints == 1 ? tr("1 indice") : trf("{} indices", hints))
                                      : hints == 0 ? tr("Sans indice") : hints == 1 ? tr("Avec 1 indice") : trf("Avec {} indices", hints);
        int medal = 0;
        for (const Level& l : a.levels)
            if (l.id == g.level) medal = level_medal(a, l);
        if (!medal) medal = g.medal;   // a level finished from "Tous les puzzles" (no level open)
        if (medal) line += trf(" \xE2\x80\xA2 niveau termin\xC3\xA9 : {}", tr(MEDAL_NAMES[medal]));
        const float fs = 16 * s, tw = a.text.width(Font::Bold, fs, line), mr = medal ? 11 * s : 0;
        const float y = card.bottom() - 108 * s, x0 = card.center().x - (tw + (medal ? 3 * mr : 0)) / 2;
        if (medal) draw_medal({x0 + mr, y + 10 * s}, mr, medal, k, a.time, false);
        a.text.draw(Font::Bold, fs, line, {x0 + (medal ? 3 * mr : 0), y}, with_alpha(medal ? hex(MEDAL_COLORS[medal]) : pal::dim, k));
    }
    a.text.draw_shadowed(Font::Title, 34 * s, ai_test ? (ok ? "L'IA r\xC3\xA9ussit le puzzle" : "L'IA \xC3\xA9" "choue") : (ok ? "Puzzle r\xC3\xA9ussi !" : "Pas encore\xE2\x80\xA6"), {card.center().x, card.y + 28 * s}, with_alpha(ok ? pal::good : pal::text, k), Align::Center, hex(0x000000, 100), 2 * s);
    if (p.goal == Puzzle::Collect || p.goal == Puzzle::All)   // the targets taken, which decide
        a.text.draw(Font::Black, 50 * s, strf("%d \xE2\x80\x93 %d", taken[BLACK], taken[WHITE]), {card.center().x, card.y + 84 * s}, with_alpha(TARGET_RED, k), Align::Center);
    else a.text.draw(Font::Black, 50 * s, strf("%d \xE2\x80\x93 %d", g.match.score(BLACK), g.match.score(WHITE)), {card.center().x, card.y + 84 * s}, with_alpha(a.game_theme().accent, k), Align::Center);
    // The player blocked and the goal lost: not only blocked, the opponent plays on and the lead
    // asked for is out of reach (behind: it can no longer be caught up; ahead: the opponent's
    // remaining moves will catch the player up).
    auto blocked_loss = [&]() -> std::string {
        if (p.goal == Puzzle::Collect)
            return tr(ai_test ? "Les pi\xC3\xA8" "ces du joueur ne peuvent plus bouger : il ne peut plus prendre assez de cibles."
                              : "Tes pi\xC3\xA8" "ces ne peuvent plus bouger : tu ne peux plus prendre assez de cibles.");
        if (margin < 0)
            return tr(ai_test ? "Les pi\xC3\xA8" "ces du joueur ne peuvent plus bouger : il ne peut plus rattraper l'adversaire."
                              : "Tes pi\xC3\xA8" "ces ne peuvent plus bouger : tu ne peux plus rattraper l'adversaire.");
        if (margin < p.margin)
            return tr(ai_test ? "Les pi\xC3\xA8" "ces du joueur ne peuvent plus bouger : il ne peut plus prendre l'avance demand\xC3\xA9" "e."
                              : "Tes pi\xC3\xA8" "ces ne peuvent plus bouger : tu ne peux plus prendre l'avance demand\xC3\xA9" "e.");
        return tr(ai_test ? "Les pi\xC3\xA8" "ces du joueur ne peuvent plus bouger, et l'adversaire, qui joue encore, va le rattraper."
                          : "Tes pi\xC3\xA8" "ces ne peuvent plus bouger, et l'adversaire, qui joue encore, va te rattraper.");
    };
    if (g.no_target_stop)   // stopped: the player can no longer take a target (Puzzle::stop_no_target)
        a.text.paragraph(Font::Regular, 16 * s, tr(p.goal == Puzzle::All ? (ai_test ? "Le joueur ne peut plus prendre toutes ses cibles." : "Tu ne peux plus prendre toutes tes cibles.")
                                                   : p.goal == Puzzle::First ? (ai_test ? "Le joueur ne peut plus atteindre de cible." : "Tu ne peux plus atteindre de cible.")
                                                   : (ai_test ? "Le joueur ne peut plus prendre de cible, et l'adversaire va le rattraper." : "Tu ne peux plus prendre de cible, et l'adversaire va te rattraper.")),
                         {card.x + 24 * s, card.y + 140 * s, card.w - 48 * s, 60 * s}, with_alpha(pal::dim, k), 1.2f, Align::Center);
    else if (p.goal == Puzzle::First)
        a.text.draw(Font::Regular, 16 * s, !g.match.stopped ? std::string(tr("Personne n'a atteint de cible.")) : strf("Les %s ont atteint une cible en premier.", side_name(g.settled == PuzzleOutcome::Win ? p.human : 1 - p.human)),
                    {card.center().x, card.y + 150 * s}, with_alpha(pal::dim, k), Align::Center);
    else if (p.goal == Puzzle::All && g.match.stopped && g.match.history.size() && (g.settled == PuzzleOutcome::Win || g.settled == PuzzleOutcome::Loss)
             && (p.targets >> g.match.history.back().to_sq() & 1) && g.match.history.back() != Move::none())
        a.text.draw(Font::Regular, 16 * s, strf("Les %s ont pris toutes leurs cibles en premier.", side_name(g.match.side_of(g.match.history.size() - 1))),
                    {card.center().x, card.y + 150 * s}, with_alpha(pal::dim, k), Align::Center);
    else if (p.goal == Puzzle::All && !g.match.stopped)
        a.text.draw(Font::Regular, 16 * s, tr("Personne n'a pris toutes ses cibles : match nul."), {card.center().x, card.y + 150 * s}, with_alpha(pal::dim, k), Align::Center);
    else if (p.goal == Puzzle::Collect && g.match.stopped && g.settled == PuzzleOutcome::Win && !g.short_of_targets) {   // won by counting
        const int left = std::popcount(g.walls.eligible(1 - p.human) & reachable_free(g.match.pos, 1 - p.human, &g.walls));   // those the opponent can still take
        const bool none_free = (g.walls.eligible(1 - p.human) & g.match.pos.free_squares()) == 0;
        a.text.paragraph(Font::Regular, 16 * s, left == 0 ? (none_free ? tr(ai_test ? "Toutes les cibles sont prises : l'objectif est atteint." : "Toutes les cibles sont prises : objectif atteint !")
                                                                       : tr(ai_test ? "L'adversaire ne peut plus atteindre aucune cible : l'objectif est atteint." : "L'adversaire ne peut plus atteindre aucune cible : objectif atteint !"))
                                                          : trf(ai_test ? "Objectif atteint : m\xC3\xAAme en prenant les {} cible(s) restante(s), l'adversaire ne peut plus rattraper le joueur."
                                                                        : "Objectif atteint : m\xC3\xAAme en prenant les {} cible(s) restante(s), l'adversaire ne peut plus te rattraper.", left),
                         {card.x + 30 * s, card.y + 140 * s, card.w - 60 * s, 60 * s}, with_alpha(pal::dim, k), 1.25f, Align::Center);
    }
    else if (p.goal == Puzzle::Collect && g.short_of_targets) {   // stopped by counting (Puzzle::stop_short)
        const int left = std::popcount(g.walls.eligible(p.human) & reachable_free(g.match.pos, p.human, &g.walls)), lead = taken[p.human] - taken[1 - p.human];   // those the player can still take
        a.text.paragraph(Font::Regular, 16 * s, left == 0 ? trf(ai_test ? "Plus aucune cible n'est \xC3\xA0 la port\xC3\xA9" "e du joueur : il finirait \xC3\xA0 {}, il faut {}."
                                                                      : "Plus aucune cible n'est \xC3\xA0 ta port\xC3\xA9" "e : tu finirais \xC3\xA0 {}, il faut {}.", strf("%+d", lead), strf("%+d", p.margin))
                                                    : trf(ai_test ? "Il ne reste que {} cible(s) \xC3\xA0 la port\xC3\xA9" "e du joueur : m\xC3\xAAme en les prenant toutes, il finirait \xC3\xA0 {}, il faut {}."
                                                         : "Il ne reste que {} cible(s) \xC3\xA0 ta port\xC3\xA9" "e : m\xC3\xAAme en les prenant toutes, tu finirais \xC3\xA0 {}, il faut {}.",
                                                    left, strf("%+d", lead + left), strf("%+d", p.margin)),
                         {card.x + 30 * s, card.y + 140 * s, card.w - 60 * s, 60 * s}, with_alpha(pal::dim, k), 1.25f, Align::Center);
    }
    else if (p.goal == Puzzle::Keys && g.match.stopped && g.settled != PuzzleOutcome::Win && g.settled != PuzzleOutcome::Loss)   // the limit, both held
        a.text.draw(Font::Regular, 16 * s, trf("Les deux camps ont tenu {} tours : match nul.", p.turns), {card.center().x, card.y + 150 * s}, with_alpha(pal::dim, k), Align::Center);
    else if (p.goal == Puzzle::Keys && g.match.stopped) {
        const uint64_t free = g.match.pos.free_squares();
        const bool shut[2] = {KeyState::any_blocked(taken.keys.pieces[BLACK], free), KeyState::any_blocked(taken.keys.pieces[WHITE], free)};
        const int winner = g.settled == PuzzleOutcome::Win ? p.human : 1 - p.human;
        std::string t = shut[1 - winner] ? strf("Un roi des %s ne peut plus bouger.", side_name(1 - winner))
                                         : strf("Les %s ont tenu %d tours.", side_name(winner), p.turns);
        if (shut[0] && shut[1]) t += tr(" (Celui qui joue gagne.)");
        a.text.paragraph(Font::Regular, 16 * s, t, {card.x + 24 * s, card.y + 140 * s, card.w - 48 * s, 60 * s}, with_alpha(pal::dim, k), 1.2f, Align::Center);
    }
    else if (p.goal == Puzzle::Collect && !g.match.stopped)
        a.text.draw(Font::Regular, 16 * s, strf("Cibles prises (Noirs \xE2\x80\x93 Blancs) \xE2\x80\xA2 objectif : %+d pour le joueur", p.margin), {card.center().x, card.y + 150 * s}, with_alpha(pal::dim, k), Align::Center);
    else if (g.match.stopped)   // stopped early: why, rather than a final lead (blocked for good: that says it all)
        a.text.paragraph(Font::Regular, 16 * s, ok ? (reachable_free(g.match.pos, p.human, g.match.walls) == 0 ? (ai_test ? "Bloqu\xC3\xA9, mais l'adversaire ne peut plus rattraper le joueur." : "Tu ne peux plus bouger, mais l'adversaire ne peut plus te rattraper.")
                                                    : reachable_free(g.match.pos, 1 - p.human, g.match.walls) == 0 ? "L'adversaire ne peut plus bouger : l'objectif est atteint en jouant au mieux."
                                                    : "Victoire certaine : plus rien ne peut emp\xC3\xAA" "cher l'objectif.")
                                              : reachable_free(g.match.pos, p.human, g.match.walls) == 0 ? blocked_loss()
                                                                                          : reachable_free(g.match.pos, 1 - p.human, g.match.walls) == 0 && reachable_free(g.match.start, 1 - p.human, g.match.walls) != 0
                                                                                                ? "L'adversaire ne peut plus bouger, mais l'objectif est hors d'atteinte."
                                                                                                : reachable_free(g.match.start, 1 - p.human, g.match.walls) == 0
                                                                                                ? "Il ne reste plus assez de coups possibles pour atteindre l'objectif."   // played alone: no defence
                                                                                                : "L'objectif est hors d'atteinte contre la meilleure d\xC3\xA9" "fense.",
                    {card.x + 24 * s, card.y + 140 * s, card.w - 48 * s, 60 * s}, with_alpha(pal::dim, k), 1.2f, Align::Center);
    else if (reachable_free(g.match.start, 1 - p.human, g.match.walls) == 0) {   // played alone: moves, not a lead
        int played = 0;
        for (size_t i = 0; i < g.match.history.size(); i++) played += g.match.side_of(i) == p.human && g.match.history[i] != Move::none();
        const int needed = p.margin - (p.bonus[p.human] - p.bonus[1 - p.human]);
        a.text.draw(Font::Regular, 16 * s, strf("Coups jou\xC3\xA9s : %d \xE2\x80\xA2 objectif : %d", played, needed), {card.center().x, card.y + 150 * s}, with_alpha(pal::dim, k), Align::Center);
    }
    else a.text.draw(Font::Regular, 16 * s, strf("Avance du joueur : %+d \xE2\x80\xA2 objectif : %+d", margin, p.margin), {card.center().x, card.y + 150 * s}, with_alpha(pal::dim, k), Align::Center);
    // The next puzzle of the level.
    const Level* lvl = nullptr;
    for (auto& l : a.levels) if (l.id == g.level) lvl = &l;
    const Puzzle* next = nullptr;
    std::string next_level = g.level;
    int next_pos = g.level_pos + 1;
    if (ok && lvl && g.level_pos + 1 < int(lvl->puzzles.size())) next = a.find_puzzle(lvl->puzzles[g.level_pos + 1]);
    else if (ok && lvl)   // the last puzzle of the level: the first of the next level
        for (size_t i = 0; i + 1 < a.levels.size(); i++)
            if (a.levels[i].id == lvl->id && !a.levels[i + 1].puzzles.empty()) {
                next = a.find_puzzle(a.levels[i + 1].puzzles.front());
                next_level = a.levels[i + 1].id;
                next_pos = 0;
            }
    float bw = 140 * s, by = card.bottom() - 74 * s;
    if (next) {
        if (a.ui.button("pz_next", {card.x + 24 * s, by, bw, 50 * s}, next_level == g.level ? "Puzzle suivant" : "Niveau suivant", Style::Primary, true, 17)) {
            Puzzle n = *next;
            start_puzzle(a, n, next_level, next_pos, false);
            return;
        }
    } else if (a.ui.button("pz_retry", {card.x + 24 * s, by, bw, 50 * s}, "R\xC3\xA9" "essayer", ok ? Style::Normal : Style::Primary, true, 17)) {
        Puzzle again = p;
        start_puzzle(a, again, g.level, g.level_pos, g.from_editor, ai_test ? g.slot[p.human].who : "", ai_test ? g.slot[1 - p.human].who : "");
        a.game.intro = false;   // a retry goes straight to the board
        return;
    }
    if (next && a.ui.button("pz_retry2", {card.center().x - bw / 2, by, bw, 50 * s}, "Rejouer", Style::Normal, true, 17)) { Puzzle again = p; start_puzzle(a, again, g.level, g.level_pos, false); a.game.intro = false; return; }
    if (a.ui.button("pz_leave", {card.right() - 24 * s - bw, by, bw, 50 * s}, g.from_editor ? "\xC3\x89" "diteur" : "Puzzles", Style::Ghost, true, 17)) leave_puzzle(a);
}

// What a finished level gives the armour (level = the level just reached, 1..5; the
// sixth one ends the campaign: the dazzling armour).
const char* campaign_reward(int level) {
    switch (level) {
    case 1: return "une cuirasse et un casque de bronze";
    case 2: return "de l'argent et des ornements";
    case 3: return "de l'or et encore plus d'ornements";
    case 4: return "un bouclier";
    default: return "une \xC3\xA9p\xC3\xA9" "e";
    }
}

void draw_game_over(App& a, Box area) {
    auto& g = a.game;
    const float s = a.s;
    float k = ease_out_cubic(float((a.time - g.over_t) / 0.5));
    a.ui.blocked = false;
    draw::round_box(area, 6 * s, hex(0x000000, uint8_t(110 * k)));
    if (g.puzzle_mode) { draw_puzzle_over(a, area, k); return; }
    const float extra = (g.exploit > 0 ? 34 * s : 0) + (g.exploit > 0 && g.thunder_event ? 26 * s : 0);   // the Exploit's line (under the thunder's two)
    Box card{area.center().x - 230 * s, area.center().y - 150 * s - extra / 2 + (1 - k) * 40 * s, 460 * s, 300 * s + extra};
    a.ui.panel(card, 22, with_alpha(pal::panel, k));
    int win = g.match.winner();
    if (g.exploit > 0) {   // "Exploit : N" (a new record?), its terms when hovered
        // pure: against the pure record (the plate's); else against the record of all
        const bool rec = g.exploit_pure ? g.exploit_pure_record : g.exploit_record;
        const std::string line = trf(g.exploit_pure ? "Exploit pur : {}" : "Exploit : {}", g.exploit) +
            (rec ? tr(" \xE2\x80\xA2 nouveau record !") : trf(" \xE2\x80\xA2 record : {}", g.exploit_pure ? a.settings.best_pure : a.settings.best_exploit));
        const V2 at{card.center().x, card.y + (g.thunder_event ? 238 : 212) * s};
        a.text.draw(Font::Black, 18 * s, line, at, with_alpha(rec ? hex(0xffd75a) : pal::text, k), Align::Center);
        const float lw = a.text.width(Font::Black, 18 * s, line);
        if (Box hb{at.x - lw / 2, at.y, lw, 24 * s}; a.ui.hover(hb)) {
            const float lh = 20 * s, tw = 340 * s, th = lh * (g.exploit_parts.size() + 1) + 20 * s;
            Box tip{card.right() + 12 * s, std::max(8 * s, hb.y - th / 2), tw, th};   // beside the card, over nothing of it
            draw::round_box(tip, 12 * s, hex(0x10151d, 245));
            draw::round_frame(tip, 12 * s, 1.5f * s, hex(0xffd75a, 160));
            float y = tip.y + 10 * s;
            for (auto& [what, v] : g.exploit_parts) {
                a.text.draw(Font::Regular, 14 * s, what, {tip.x + 14 * s, y}, pal::dim);
                a.text.draw(Font::Bold, 14 * s, strf("%+d", v), {tip.right() - 14 * s, y}, v >= 0 ? pal::text : hex(0xff8a7a), Align::Right);
                y += lh;
            }
            a.text.draw(Font::Black, 14 * s, "Exploit", {tip.x + 14 * s, y}, hex(0xffd75a));
            a.text.draw(Font::Black, 14 * s, std::to_string(g.exploit), {tip.right() - 14 * s, y}, hex(0xffd75a), Align::Right);
        }
    }
    std::string title = win < 0 ? "\xC3\x89" "galit\xC3\xA9 !" : strf("Victoire des %s !", side_name(win));
    if (win >= 0 && g.slot[win].human() && !g.slot[1 - win].human()) title = "Tu as gagn\xC3\xA9 !";
    if (win >= 0 && !g.slot[win].human() && g.slot[1 - win].human()) title = strf("%s gagne", tr(g.slot[win].spec->name).c_str());
    a.text.draw_shadowed(Font::Title, 34 * s, title, {card.center().x, card.y + 30 * s}, with_alpha(pal::text, k), Align::Center, hex(0x000000, 100), 2 * s);
    a.text.draw(Font::Black, 54 * s, strf("%d \xE2\x80\x93 %d", g.match.score(BLACK), g.match.score(WHITE)), {card.center().x, card.y + 88 * s}, with_alpha(a.theme().accent, k), Align::Center);
    a.text.draw(Font::Regular, 16 * s, strf("Noirs \xE2\x80\x94 Blancs \xE2\x80\xA2 %zu coups", g.match.history.size()), {card.center().x, card.y + 158 * s}, with_alpha(pal::dim, k), Align::Center);
    float bw = 130 * s, by = card.bottom() - 74 * s;
    if (g.campaign) {   // the campaign: where it stands, then the next opponent or another try
        const bool won = win >= 0 && g.slot[win].human();
        std::string line;
        if (g.camp_event && a.settings.thunder_won())   // the thunder armour stays (@@THUNDER): the campaign's does not replace it
            line = g.camp_event == 2 ? "Campagne termin\xC3\xA9" "e ! Tu gardes l'armure du tonnerre." : "Niveau termin\xC3\xA9 ! Tu gardes l'armure du tonnerre.";
        else if (g.camp_event == 2) line = "Campagne termin\xC3\xA9" "e : ton armure \xC3\xA9tincelle !";
        else if (g.camp_event == 1) line = trf("Niveau termin\xC3\xA9 ! Ton armure gagne {}.", tr(campaign_reward(a.settings.camp_level)));
        else if (won) line = trf("Niveau {} : {} / {} IA battues", a.settings.camp_level + 1, a.settings.camp_beaten.size(), a.campaign_ais().size());
        else line = "Il faut gagner pour passer \xC3\xA0 l'IA suivante.";
        a.text.draw(Font::Bold, 15 * s, line, {card.center().x, card.y + 186 * s}, with_alpha(won ? a.theme().accent : pal::dim, k), Align::Center);
        const bool more = a.campaign_next() != nullptr;
        if (won && more) a.preload_campaign_next();   // while the card is read: the next game starts without a load
        if (a.ui.button("go_camp_next", {card.x + 24 * s, by, bw, 50 * s}, won ? "Suivant" : "R\xC3\xA9" "essayer", Style::Primary, more)) { a.start_campaign_game(); return; }
        if (a.ui.button("go_camp", {card.center().x - bw / 2, by, bw, 50 * s}, "Campagne")) { a.go(Scene::Campaign); return; }
        if (a.ui.button("go_menu", {card.right() - 24 * s - bw, by, bw, 50 * s}, "Menu", Style::Ghost)) a.go(Scene::Menu);
        return;
    }
    if (g.thunder_event) {   // the thunder trial won (@@THUNDER): the armour, and every power
        a.text.draw(Font::Bold, 15 * s, "Ta figurine rev\xC3\xAAt l'armure du tonnerre !", {card.center().x, card.y + 186 * s}, with_alpha(hex(0xa8d8ff), k), Align::Center);
        a.text.draw(Font::Regular, 14 * s, "Tous les pouvoirs sont d\xC3\xA9" "bloqu\xC3\xA9s.", {card.center().x, card.y + 208 * s}, with_alpha(hex(0xa8d8ff), k), Align::Center);
    }
    else if (win >= 0 && g.slot[win].human() && g.power_used[win])   // a win with a power (@@POWERS) says so
        a.text.draw(Font::Bold, 15 * s, trf("Avec le pouvoir \xC2\xAB {} \xC2\xBB", tr(POWERS[g.power_used[win] - 1].name)), {card.center().x, card.y + 186 * s}, with_alpha(a.theme().accent, k), Align::Center);
    if (a.ui.button("go_again", {card.x + 24 * s, by, bw, 50 * s}, "Rejouer", Style::Primary)) a.start_game(g.match.start, true);   // the analysis displays of this game are kept
    if (a.ui.button("go_setup", {card.center().x - bw / 2, by, bw, 50 * s}, "Joueurs")) a.go(Scene::Setup);
    if (a.ui.button("go_menu", {card.right() - 24 * s - bw, by, bw, 50 * s}, "Menu", Style::Ghost)) a.go(Scene::Menu);
}

// The powers' marks on the board: the targets of the power being aimed (and its first
// choice), its instruction above the board. (The frozen pieces: BoardView, Look::frozen.)
void draw_power_marks(App& a) {
    auto& g = a.game;
    const float q = g.board.sq(), s = a.s;
    if (!g.power_aim) return;
    const uint64_t t = power_targets(a);
    const float p = 0.5f + 0.5f * float(std::sin(a.time * 5));
    const Rgba col = a.game_theme().accent;
    for (uint64_t b = t; b; b &= b - 1) {
        const int sq = std::countr_zero(b);
        if (sq == g.board.hover_sq) draw::ring(g.board.center(sq), q * 0.44f, q * 0.07f, with_alpha(col, 0.95f));
        else draw::ring(g.board.center(sq), q * 0.3f, q * 0.04f, with_alpha(col, 0.35f + 0.35f * p));
    }
    if (t >> std::max(0, g.board.hover_sq) & 1 && g.board.hover_sq >= 0) a.ui.hovering = true;
    if (g.power_pick >= 0) draw::rect(g.board.square(g.power_pick), with_alpha(col, 0.45f));
    const PowerDef& pd = POWERS[g.power_aim - 1];
    const std::string msg = tr(g.power_pick < 0 || !*pd.aim2 ? pd.aim1 : pd.aim2) + tr(" (\xC3\x89" "chap : annuler)");
    const float w = a.text.width(Font::Bold, 16 * s, msg) + 36 * s;
    const Box pill{g.board.area.center().x - w / 2, g.board.area.y - 26 * s - 20 * s, w, 34 * s};
    draw::round_box(pill, pill.h / 2, hex(0x10151d, 230));
    draw::round_frame(pill, pill.h / 2, 2 * s, with_alpha(col, 0.9f));
    a.text.draw(Font::Bold, 16 * s, msg, {pill.center().x, pill.y + 7 * s}, pal::text, Align::Center);
}

// The icon of power k (1..6) in a medallion of radius r, drawn (the fonts have no such glyphs).
void draw_power_icon(int k, V2 c, float r, Rgba col) {
    switch (k) {
    case 1:   // a crack: a zigzag
        draw::line(c + V2{-0.55f, -0.6f} * r, c + V2{-0.1f, -0.15f} * r, r * 0.16f, col);
        draw::line(c + V2{-0.1f, -0.15f} * r, c + V2{-0.35f, 0.1f} * r, r * 0.16f, col);
        draw::line(c + V2{-0.35f, 0.1f} * r, c + V2{0.2f, 0.6f} * r, r * 0.16f, col);
        draw::line(c + V2{0.15f, -0.5f} * r, c + V2{0.5f, -0.1f} * r, r * 0.1f, col);
        break;
    case 2: {   // a jump: an arc and its arrowhead
        V2 prev = c + V2{-0.6f, 0.45f} * r;
        for (int i = 1; i <= 10; i++) {
            const float u = i / 10.0f;
            const V2 pt = c + V2{-0.6f + 1.2f * u, 0.45f - 1.2f * std::sin(u * float(M_PI)) * 0.8f} * r;
            draw::line(prev, pt, r * 0.14f, col);
            prev = pt;
        }
        draw::line(prev, prev + V2{-0.32f, -0.08f} * r, r * 0.14f, col);
        draw::line(prev, prev + V2{0.0f, -0.34f} * r, r * 0.14f, col);
        break;
    }
    case 3:   // two meteors falling
        for (V2 o : {V2{-0.25f, 0.2f}, V2{0.3f, -0.15f}}) {
            draw::line(c + (o + V2{0.45f, -0.45f}) * r, c + o * r, r * 0.1f, with_alpha(col, 0.6f));
            draw::circle(c + o * r, r * 0.2f, col);
        }
        break;
    case 4:   // the swap: two arrows, opposite
        draw::line(c + V2{-0.55f, -0.25f} * r, c + V2{0.55f, -0.25f} * r, r * 0.13f, col);
        draw::line(c + V2{0.55f, -0.25f} * r, c + V2{0.3f, -0.48f} * r, r * 0.13f, col);
        draw::line(c + V2{0.55f, 0.25f} * r, c + V2{-0.55f, 0.25f} * r, r * 0.13f, col);
        draw::line(c + V2{-0.55f, 0.25f} * r, c + V2{-0.3f, 0.48f} * r, r * 0.13f, col);
        break;
    case 5:   // a snowflake
        for (int i = 0; i < 3; i++) {
            const float ang = float(i * M_PI / 3);
            const V2 d{std::cos(ang), std::sin(ang)};
            draw::line(c - d * (r * 0.62f), c + d * (r * 0.62f), r * 0.12f, col);
        }
        draw::circle(c, r * 0.14f, col);
        break;
    default:   // the prison: a frame and its bars
        draw::round_frame({c.x - r * 0.5f, c.y - r * 0.5f, r, r}, r * 0.12f, r * 0.12f, col);
        for (float x : {-0.17f, 0.17f}) draw::line(c + V2{x, -0.5f} * r, c + V2{x, 0.5f} * r, r * 0.1f, col);
        break;
    }
}
// A padlock (a locked power).
void draw_padlock(V2 c, float r, Rgba col) {
    draw::ring(c + V2{0, -r * 0.25f}, r * 0.32f, r * 0.12f, col);
    draw::round_box({c.x - r * 0.48f, c.y - r * 0.15f, r * 0.96f, r * 0.75f}, r * 0.12f, col);
}

// The powers' bar beside the board: six medallions in the colours of the campaign's
// badges. Locked: grey with a padlock (finish level k to unlock it); ready: lit, pulsing
// at the player's turn, a click starts it; the one used: a tick, the others dimmed.
// A blocked player passes at once, like any blocked player: the pass is forced, a power
// can only be used on a turn where one can move.
void draw_power_bar(App& a, Box area) {
    auto& g = a.game;
    const float s = a.s;
    int side = g.match.to_move();
    if (!g.slot[side].human()) side = 1 - side;   // the human's powers (the AI is thinking)
    if (!g.slot[side].human()) return;
    const float r = std::min({30 * s, area.w * 0.34f, area.h / (NB_POWERS * 2.9f)});
    if (r < 12 * s) return;
    const float step = r * 2.7f, x = area.center().x, y0 = area.center().y - step * (NB_POWERS - 1) / 2;
    // the title on a dark label: readable whatever the scenery behind it
    const float tw = a.text.width(Font::Bold, 13 * s, "Pouvoirs") + 18 * s, th = a.text.line_height(Font::Bold, 13 * s) + 6 * s, ty = y0 - r - 29 * s;
    draw::round_box({x - tw / 2, ty, tw, th}, th / 2, hex(0x10151d, 190));
    a.text.draw(Font::Bold, 13 * s, "Pouvoirs", {x, ty + 3 * s}, pal::text, Align::Center);
    const bool can = power_can_act(a, side);
    int hovered = 0;
    for (int k = 1; k <= NB_POWERS; k++) {
        const V2 c{x, y0 + (k - 1) * step};
        const bool unlocked = power_unlocked(a, k), used = g.power_used[side] == k, spent = g.power_used[side] != 0;
        const bool live = unlocked && !spent && can, aimed = g.power_aim == k;
        const Box hb{c.x - r, c.y - r, 2 * r, 2 * r};
        if (a.ui.hover(hb)) { hovered = k; if (live) a.ui.hovering = true; }
        const Rgba metal = hex(CAMP_BADGE_COLORS[k - 1]);
        float pulse = live ? 0.5f + 0.5f * float(std::sin(a.time * 3 + k)) : 0;
        if (aimed) draw::ring(c, r * 1.22f, 3 * s, with_alpha(a.game_theme().accent, 0.9f));
        else if (live) draw::ring(c, r * (1.12f + 0.06f * pulse), 2 * s, with_alpha(metal, 0.35f + 0.4f * pulse));
        draw::circle(c + V2{0, 3 * s}, r * 1.04f, hex(0x000000, 110), hex(0x000000, 0), r * 0.3f);
        if (!unlocked) {
            draw::circle(c, r, hex(0x3a3f48), hex(0x2a2e35), 1);
            draw::ring(c, r, 2 * s, hex(0x555b66));
            draw_padlock(c, r * 0.62f, hex(0x7d8592));
        } else {
            const float dim = spent && !used ? 0.35f : used ? 0.55f : 1.0f;
            draw::circle(c, r, with_alpha(mix(metal, hex(0xffffff), 0.25f), dim), with_alpha(mix(metal, hex(0x000000), 0.25f), dim), 1);
            draw::ring(c, r, 2 * s, with_alpha(mix(metal, hex(0x2a1e14), 0.5f), dim));
            draw_power_icon(k, c, r * 0.8f, with_alpha(hex(0x2a1e14), dim));
            if (used) { draw::circle(c + V2{r * 0.7f, r * 0.7f}, 9 * s, pal::good); draw_tick(c + V2{r * 0.7f, r * 0.7f}, 6 * s, hex(0x0b1a10)); }
        }
        if (live && a.ui.hover(hb) && a.in.pressed) {
            if (aimed) { g.power_aim = 0; g.power_pick = -1; }   // a second click takes it back
            else power_start(a, k);
        }
    }
    // The hovered power: its name and what it does, or how to unlock it.
    if (hovered) {
        const PowerDef& pd = POWERS[hovered - 1];
        const std::string body = !power_unlocked(a, hovered) ? trf("D\xC3\xA9" "bloqu\xC3\xA9 en terminant le niveau {} de la campagne.", hovered)
                               : g.power_used[side] && g.power_used[side] != hovered ? std::string(tr("Un seul pouvoir par partie : tu as d\xC3\xA9j\xC3\xA0 utilis\xC3\xA9 le tien."))
                               : std::string(tr(pd.desc));
        const float tw = 300 * s;
        const float th = 34 * s + a.text.line_height(Font::Regular, 14 * s) * 1.2f * a.text.wrap(Font::Regular, 14 * s, body, tw - 28 * s).size();
        const V2 c{x, y0 + (hovered - 1) * step};
        const bool on_right = c.x + r + 14 * s + tw < float(a.w) - 10 * s;
        Box tip{on_right ? c.x + r + 14 * s : c.x - r - 14 * s - tw, c.y - th / 2, tw, th};
        tip.y = std::clamp(tip.y, 10 * s, float(a.h) - th - 10 * s);
        draw::round_box(tip, 12 * s, hex(0x10151d, 240));
        draw::round_frame(tip, 12 * s, 1.5f * s, hex(CAMP_BADGE_COLORS[hovered - 1], 200));
        a.text.draw(Font::Bold, 16 * s, pd.name, {tip.x + 14 * s, tip.y + 8 * s}, pal::text);
        a.text.paragraph(Font::Regular, 14 * s, body, {tip.x + 14 * s, tip.y + 30 * s, tw - 28 * s, th - 34 * s}, pal::dim, 1.2f);
    }
}

// A puzzle whose goal the analysis engine understands: points, no walls
// (the puzzle's hint without proof, PuzzleHint::fallback).
bool p_points_plain(const App::GameState& g) {
    return g.puzzle.goal == Puzzle::Points && !g.walls.active();   // (a points goal ignores its targets)
}
void scene_game(App& a) {
    auto& g = a.game;
    const float s = a.s;
    // Baby Yolah (@@BABY): its 6 × 6 alone on screen, named a1-f6 (sq_name)
    const bool baby = !g.puzzle_mode && is_baby(g.match.start);   // (a puzzle keeps the 8 × 8 view and names, as in its editor)
    g.board.lo = baby ? 1 : 0;
    g.board.n = baby ? 6 : 8;
    g_view_lo = g.board.lo;
    // A puzzle starts with its introduction: its image, its title, its goal.
    if (g.puzzle_mode && g.intro) {
        draw_image_background(a, g.puzzle.background, 0, false, &a.game_theme());   // the whole window, as it is
        float k = ease_out_cubic(float((a.time - a.scene_t0) / 0.6));
        // The title the biggest; the introduction and the goal below it, each wrapped on its
        // lines. The designer's words come first: under an introduction, the automatic goal is
        // folded behind a small link ("Objectif détaillé"), and unfolded it is smaller and
        // dimmer. Without an introduction, or with a goal sentence of the designer's, the
        // goal is shown at once in bold and in the theme's colour.
        const float body = 22 * s;
        const Box text_box{0, 0, 740 * s, 0};
        const std::string goal = goal_text(a, g.puzzle);
        const bool folded_goal = !g.puzzle.text.empty() && g.puzzle.goal_custom.empty() && !goal.empty();
        const bool goal_shown = !goal.empty() && (!folded_goal || g.intro_details);
        const float goal_size = folded_goal ? 17 * s : body;
        const Font goal_font = folded_goal ? Font::Regular : Font::Bold;
        const float lh = a.text.line_height(Font::Regular, body) * 1.25f / 1.2f;
        const float glh = a.text.line_height(Font::Regular, goal_size) * 1.25f / 1.2f;
        const float intro_h = g.puzzle.text.empty() ? 0 : lh * a.text.wrap(Font::Regular, body, g.puzzle.text, text_box.w).size();
        const float goal_h = goal_shown ? glh * a.text.wrap(goal_font, goal_size, goal, text_box.w).size() : 0;   // hidden goal: no line
        const float link_h = folded_goal ? 34 * s : 0;
        const float card_h = 100 * s + intro_h + (intro_h > 0 && (goal_h > 0 || link_h > 0) ? 18 * s : 0) + link_h + goal_h + 110 * s;
        Box card{a.w * 0.5f - 420 * s, a.h * 0.5f - card_h / 2 + (1 - k) * 60 * s, 840 * s, card_h};   // centred in the window
        a.ui.panel(card, 24, hex(0x10151d, uint8_t(225 * k)));
        // the title at 44 px, smaller if it would not fit in the card with a margin (down to 26 px)
        const float title_w = a.text.width(Font::Title, 44 * s, g.puzzle.name), title_max = card.w - 80 * s;
        const float title_px = title_w > title_max ? std::max(26 * s, 44 * s * title_max / title_w) : 44 * s;
        a.text.draw_shadowed(Font::Title, title_px, g.puzzle.name, {card.center().x, card.y + 26 * s + (44 * s - title_px) * 0.5f}, with_alpha(pal::text, k), Align::Center, hex(0x000000, 120), 3 * s);
        float ty = card.y + 100 * s;
        if (intro_h > 0) {
            a.text.paragraph(Font::Regular, body, g.puzzle.text, {card.center().x - text_box.w / 2, ty, text_box.w, intro_h}, with_alpha(pal::text, k), 1.25f, Align::Center);
            ty += intro_h + 18 * s;
        }
        if (folded_goal) {   // the link that unfolds (or folds) the automatic goal
            const std::string label = g.intro_details ? "Masquer l'objectif d\xC3\xA9taill\xC3\xA9" : "Voir l'objectif d\xC3\xA9taill\xC3\xA9";
            const float lw = a.text.width(Font::Regular, 15 * s, label) + 28 * s;
            if (a.ui.button("pz_details", {card.center().x - lw / 2, ty, lw, 28 * s}, label, Style::Ghost, true, 15)) g.intro_details = !g.intro_details;
            ty += link_h;
        }
        if (goal_h > 0)
            a.text.paragraph(goal_font, goal_size, goal, {card.center().x - text_box.w / 2, ty, text_box.w, goal_h},
                             with_alpha(folded_goal ? pal::dim : a.game_theme().accent, k), 1.25f, Align::Center);
        if (a.ui.button("pz_start", {card.center().x + 10 * s, card.bottom() - 74 * s, 220 * s, 52 * s}, "Commencer", Style::Primary) || a.in.key(SDLK_RETURN)) {
            g.intro = false;
            a.scene_t0 = a.time;
        }
        if (a.ui.button("pz_back", {card.center().x - 230 * s, card.bottom() - 74 * s, 220 * s, 52 * s}, "Retour", Style::Ghost) || a.in.key(SDLK_ESCAPE)) { leave_puzzle(a); return; }
        return;
    }
    // Keyboard shortcuts (Échap first takes back a power being aimed).
    if (g.power_aim && (a.in.key(SDLK_ESCAPE) || a.in.rpressed)) {
        g.power_aim = 0;
        g.power_pick = -1;
        a.in.eat(SDLK_ESCAPE);
    }
    if (a.in.key(SDLK_ESCAPE)) {
        if (g.puzzle_mode) leave_puzzle(a);
        else a.go(g.campaign ? Scene::Campaign : Scene::Menu);
        return;
    }
    // The analysis is a help: none in a puzzle played from a level (it would
    // give the solution), but there when the editor tests a puzzle; none in the campaign.
    const bool help = (!g.puzzle_mode || g.from_editor) && !g.campaign;
    if (a.in.key(SDLK_H) && help) a.view.hint = !a.view.hint;
    // The intuitive player's network on the board (PolicyPlayer::insight): when it plays in this game.
    Slot* nn = nullptr;
    for (auto& sl : g.slot)
        if (!sl.human() && sl.who == "intuitive" && sl.agent) nn = &sl;
    if (nn && help && a.in.key(SDLK_I)) a.view.intent = !a.view.intent;
    if (nn && help && a.in.key(SDLK_C)) a.view.matters = !a.view.matters;
    if (a.in.key(SDLK_E) && help) a.view.eval = !a.view.eval;
    if (a.in.key(SDLK_F)) g.board.flipped = !g.board.flipped;
    if ((a.in.key(SDLK_U) || a.in.key(SDLK_BACKSPACE)) && !g.campaign) a.undo_move();
    if (a.in.key(SDLK_SPACE) && !g.slot[0].human() && !g.slot[1].human()) g.paused = !g.paused;

    game_logic(a);
    if (!a.debug_power.empty() && a.frame_no >= 3) {   // --power: a power's effect for screenshots
        int k = 0, s1 = -1, s2 = -1;
        std::sscanf(a.debug_power.c_str(), "%d,%d,%d", &k, &s1, &s2);
        a.debug_power.clear();
        power_start(a, k);
        if (s1 >= 0) power_click(a, s1);
        if (s2 >= 0) power_click(a, s2);
    }

    // Analysis: restarted whenever the position changes and something shows it.
    if (!help && g.tab == 1) g.tab = 0;
    const bool show_eval = a.view.eval && help;
    // the helps shown (the Exploit): during the human's turn, or during the AI's before it (they count
    // for the human's next move: play_move clears them after a human's move only)
    if (!g.match.over() && (g.slot[BLACK].human() || g.slot[WHITE].human()) && help) {
        // a hint: all that names good moves, the variation on the board, the analysis tab ("Meilleur
        // coup"), the intuitive player's network (its tab lists its preferred moves with either display)
        g.turn_hint |= a.view.hint || a.view.pv || g.tab == 1 || (nn && (a.view.intent || a.view.matters));
        g.turn_eval |= show_eval;
    }
    const PolicyPlayer::Insight* insight = nullptr;
    if (nn && help && (a.view.intent || a.view.matters) && !g.match.over() && !g.board.animating(a.time)) {
        nn->agent->request_insight(g.match.pos, g.token, a.view.matters);
        insight = nn->agent->insight(g.token);
        if (insight && g.insight_token != g.token) { g.insight_token = g.token; g.insight_t0 = a.time; }
    }
    bool need = help && (a.view.eval || a.view.hint || a.view.pv || g.tab == 1);
    if (need && g.analysed != g.token && !g.board.animating(a.time) && !g.match.over()) {
        g.analyzer.analyse(g.match.pos, g.token, 20.0);
        g.analysed = g.token;
    }
    if ((!need || g.match.over()) && g.analysed) { g.analyzer.stop(); g.analysed = 0; }   // also at the end: the last position's search would run on
    Analyzer::Snapshot snap = g.analyzer.snapshot();
    bool fresh = snap.valid && snap.token == g.token;

    // Layout.
    const float margin = 34 * s, panel_w = 450 * s, bar_w = 26 * s, frame = 26 * s, gap = 22 * s;
    const float left_w = a.w - panel_w - 3 * margin;
    float B = std::min(a.h - 2 * margin - 2 * frame - 10 * s, left_w - bar_w - gap - 2 * frame);
    B = std::floor(B / 24) * 24;   // whole pixels per square on 8 × 8 and on 6 × 6
    float block_w = (show_eval ? bar_w + gap : 0) + 2 * frame + B;
    float bx = margin + (left_w - block_w) / 2 + (show_eval ? bar_w + gap : 0) + frame;
    float by = (a.h - B) / 2;
    g.board.area = {std::floor(bx), std::floor(by), B, B};
    Box panel{a.w - margin - panel_w, margin, panel_w, a.h - 2 * margin};

    if (g.puzzle_mode) draw_image_background(a, g.puzzle.background, 70, true, &a.game_theme());
    else draw_background(a, false);
    if (!a.debug_fx.empty()) {   // --fx: one square breaking, for screenshots of the effects
        Theme th = a.game_theme();
        size_t comma = a.debug_fx.find(',');
        th.break_fx = a.debug_fx.substr(0, comma);
        float pw = comma == std::string::npos ? 0.5f : std::stof(a.debug_fx.substr(comma + 1));
        a.fx.add(std::make_unique<Shatter>(g.board.center(27), g.board.sq(), th, pw, a.rng));
        a.debug_fx.clear();
    }
    if (show_eval) draw_eval_bar(a, {g.board.area.x - frame - gap - bar_w, g.board.area.y, bar_w, B}, snap);

    // Board.
    const int side = g.match.to_move();
    bool human_turn = !g.match.over() && g.slot[side].human() && !must_pass(g.match.pos, g.match.walls);
    bool modal = g.over && a.time > g.over_t + 0.3;
    if (g.power_aim && !power_can_act(a, side)) g.power_aim = 0, g.power_pick = -1;
    auto mv = g.board.input(a.in, g.match.pos, human_turn && !g.board.animating(a.time) && !g.power_aim, modal);
    g.board.drag_pos = a.in.mouse;
    if (mv) a.play_move(*mv);
    if (g.power_aim && !modal && a.in.pressed) power_click(a, g.board.at(a.in.mouse));
    BoardView::Look look;
    a.set_look(look, a.game_theme(), a.game_look_who(BLACK), a.game_look_who(WHITE),
               g.puzzle_mode ? g.puzzle.sprite_black : "", g.puzzle_mode ? g.puzzle.sprite_white : "");
    if (g.puzzle_mode) {
        look.hole_style = g.puzzle.hole_style;
        look.tiles = &g.puzzle.tiles;
        look.decor = &g.puzzle.decor;
    }
    if (g.match.over()) {
        int sb = g.match.score(BLACK), sw = g.match.score(WHITE);
        look.winner = sb > sw ? BLACK : sw > sb ? WHITE : -1;
        // a puzzle: the goal decides who is glad, not the score (a lead may fall short of it)
        if (g.puzzle_mode) look.winner = puzzle_goal_met(a) ? g.puzzle.human : 1 - g.puzzle.human;
    }
    look.frozen = g.frozen[BLACK] > 0 ? BLACK : g.frozen[WHITE] > 0 ? WHITE : -1;
    // (No forced halo for the human any more: the sprites tell who is who.)
    look.coords = a.settings.show_coords;
    look.human_turn = human_turn;
    look.insight = insight;
    look.intent = a.view.intent;
    look.matters = a.view.matters;
    if (fresh && !g.board.animating(a.time) && !g.match.over()) {
        // (the analysis knows nothing of a target puzzle's walls: no hint that crosses one)
        if (a.view.hint && snap.best != Move::none() && (!g.match.walls || is_legal(g.match.pos, snap.best, g.match.walls))) {
            look.hint = snap.best;
            int v = side == BLACK ? snap.value : -snap.value;
            look.hint_label = std::abs(v) > EVAL_WIN ? (v > 0 ? strf("gagne +%d", v - EVAL_WIN) : "perd") : strf("%d %%", int(std::round(100 * eval_share(v))));
        }
        if (a.view.pv) look.pv = snap.pv;
    }
    // The puzzle's "Indice": one of the moves that still reach the goal on the board,
    // the list in a message (once).
    if (g.puzzle_mode && g.hint_job && g.hint_job->token != g.token) {   // a move was played: the hint was for before
        if (g.hint_job->fallback && !need) g.analyzer.stop();   // its engine too
        g.hint_job.reset();   // stops its search (it would take the cores from the AI)
        g.hint_on = false;
    }
    if (g.puzzle_mode && g.hint_on && g.hint_job) {
        PuzzleHint& h = *g.hint_job;
        // a hint counts (@@MEDALS) once it gives a move: not when it finds none in time
        auto count_hint = [&] {
            if (h.counted || (h.keys.empty() && h.ai_move == Move::none())) return;
            h.counted = true;
            g.hints_used++;
            if (!g.from_editor && !a.solved(g.puzzle.id)) { a.settings.hints_pending[g.puzzle.id]++; a.save_settings(); }
        };
        // On a goal in points without walls, the analysis engine (the dev minimax, which knows
        // neither targets nor walls) searches at the same time as the proof: its move is shown
        // after about 4 s when no move is proved yet (it goes on searching, up to 60 s), and
        // replaced by the proved ones when the proof ends (up to 10 min, or until stopped).
        const bool plain = p_points_plain(g);
        if (plain && !h.fallback) {
            h.fallback = true;   // the engine runs for this hint
            if (!(snap.token == g.token && (snap.valid || snap.running))) g.analyzer.analyse(g.match.pos, g.token, 60.0);
        }
        const bool proved = h.done && !h.keys.empty();   // moves proved (all of them, or those proved in time)
        const bool settled = h.done && !h.unknown;        // the proof's whole answer
        if (plain && !h.ai_shown && !proved && !settled) {
            const Analyzer::Snapshot fs = g.analyzer.snapshot();
            if (fs.token == g.token && !fs.error.empty()) {   // the engine failed: said once the proof gave nothing either
                if (h.done) {
                    h.ai_shown = h.shown = true;
                    a.notify_at("Indice : pas de r\xC3\xA9ponse dans le temps imparti.", g.board.area.center());
                }
            } else if (fs.token == g.token && fs.valid && fs.best != Move::none() && (!fs.running || fs.seconds >= 3.5)) {
                h.ai_shown = true;
                h.ai_move = fs.best;
                a.notify_at(h.done ? strf("Indice (sans preuve) : l'IA jouerait %s", move_name(fs.best).c_str())
                                   : strf("Indice (sans preuve) : l'IA jouerait %s ; la preuve continue\xE2\x80\xA6", move_name(fs.best).c_str()),
                            g.board.area.center());
                count_hint();
            }
        }
        if (h.done && !h.shown) {
            if (plain && h.unknown && h.keys.empty()) {   // no proof: the engine's move says it (told above)
                if (h.ai_shown) h.shown = true;
            }
            else {
                h.shown = true;
                count_hint();
                if (h.unknown && !h.keys.empty()) {   // the budget ran out: the moves proved so far
                    std::string list;
                    for (size_t i = 0; i < h.keys.size(); i++) list += (i ? ", " : "") + move_name(h.keys[i]);
                    a.notify_at(strf("Indice (recherche incompl\xC3\xA8te) : %s", list.c_str()), g.board.area.center());
                }
                else if (h.unknown) a.notify_at(std::popcount(g.match.pos.free_squares()) > PuzzleCheck::MAX_FREE
                                               ? "Indice : trop t\xC3\xB4t dans la partie pour un calcul exact." : "Indice : pas de r\xC3\xA9ponse dans le temps imparti.",
                                           g.board.area.center());
                else if (h.keys.empty()) a.notify_at("Indice : plus aucun coup ne permet d'atteindre l'objectif.", g.board.area.center());
                else {
                    std::string list;
                    for (size_t i = 0; i < h.keys.size(); i++) list += (i ? ", " : "") + move_name(h.keys[i]);
                    a.notify_at(h.keys.size() == 1 ? strf("Indice : un seul bon coup, %s", list.c_str())
                                                   : strf("Indice : %zu bons coups, %s", h.keys.size(), list.c_str()), g.board.area.center());
                }
            }
        }
        if (g.hint_on && proved) { look.hint = h.keys.front(); look.hint_label = "indice"; }
        else if (g.hint_on && !settled && h.ai_move != Move::none()) { look.hint = h.ai_move; look.hint_label = "IA"; }
    }
    if (human_turn && g.board.hover_sq >= 0 && (g.match.pos.bitboard(side) >> g.board.hover_sq & 1)) a.ui.hovering = true;
    // The quake shakes the board (and what is drawn on it) for a second, decaying.
    const Box board_area = g.board.area;
    if (const double st = a.time - g.shake_t0; st >= 0 && st < 1.1) {
        const float amp = g.board.sq() * 0.07f * float(1 - st / 1.1);
        g.board.area.x += amp * float(std::sin(st * 97));
        g.board.area.y += amp * 0.7f * float(std::sin(st * 71 + 1.3));
    }
    const KeyState keys_now = g.puzzle_mode ? targets_taken(g.puzzle, g.match).keys : KeyState{};
    if (g.puzzle_mode) look.under_pieces = [&] {
        draw_targets(g.board, g.puzzle, g.match.pos, &g.match, false);
        draw_keys(g.board, keys_now, g.match.pos, false);
    };
    g.board.draw(a.text, a.board_textures, a.game_theme(), g.match.pos, look, a.time, s);
    if (g.puzzle_mode) {
        draw_targets(g.board, g.puzzle, g.match.pos, &g.match, true);
        draw_keys(g.board, keys_now, g.match.pos, true);
    }
    draw_power_marks(a);
    a.fx.update(float(a.ui.dt));
    a.fx.draw(a.text);
    g.board.ground_fx.update(float(a.ui.dt));
    g.board.area = board_area;

    // Side panel.
    a.ui.blocked = modal;
    a.ui.panel(panel);
    const int top_side = g.board.flipped ? BLACK : WHITE;
    Box card_top{panel.x + 16 * s, panel.y + 16 * s, panel.w - 32 * s, 92 * s};
    Box card_bottom{panel.x + 16 * s, panel.bottom() - 108 * s, panel.w - 32 * s, 92 * s};
    draw_player_card(a, card_top, top_side, side == top_side && !g.match.over());
    draw_player_card(a, card_bottom, 1 - top_side, side != top_side && !g.match.over());
    float tabs_y = card_top.bottom() + 14 * s;
    if (g.puzzle_mode && !goal_text(a, g.puzzle).empty()) {   // the puzzle's goal, always in sight (unless hidden)
        // as tall as it needs (the walls of a target puzzle add their rules), up to 7 lines
        const float h = a.text.paragraph(Font::Bold, 15 * s, tr("Objectif : ") + goal_text(a, g.puzzle), {panel.x + 24 * s, tabs_y, panel.w - 48 * s, 140 * s}, a.game_theme().accent);
        tabs_y += std::max(44 * s, h) + 6 * s;
    }
    Box tabs{panel.x + 20 * s, tabs_y, panel.w - 40 * s, 38 * s};
    if (help) g.tab = a.ui.tabs("gtabs", tabs, {"Coups", "Analyse", "IA"}, g.tab);
    else g.tab = a.ui.tabs("gtabs2", tabs, {"Coups", "IA"}, g.tab == 2 ? 1 : 0) == 1 ? 2 : 0;   // no analysis tab
    Box buttons{panel.x + 16 * s, card_bottom.y - 66 * s, panel.w - 32 * s, 50 * s};
    Box content{panel.x + 24 * s, tabs.bottom() + 16 * s, panel.w - 48 * s, buttons.y - tabs.bottom() - 30 * s};
    if (g.tab == 0) tab_moves(a, content);
    else if (g.tab == 1) tab_analysis(a, content, snap);
    else tab_ai(a, content);
    bool ai_vs_ai = !g.slot[0].human() && !g.slot[1].human();
    float bw = (buttons.w - 4 * 6 * s) / 5;
    auto bbox = [&](int i) { return Box{buttons.x + i * (bw + 6 * s), buttons.y, bw, buttons.h}; };
    if (ai_vs_ai) {
        if (a.ui.button("g_pause", bbox(0), g.paused ? "Reprendre" : "Pause", g.paused ? Style::Primary : Style::Normal, true, 16)) g.paused = !g.paused;
    } else if (g.puzzle_mode) {
        // The puzzle's hint: the exact solver on the position the player has to play.
        // While its search runs, the button says so (a turning wheel, the seconds spent) and a
        // second click stops it; once answered, a second click only hides the hint.
        const bool can = human_turn && !g.match.over();
        const bool searching = g.hint_on && g.hint_job && !g.hint_job->done;
        const Box hb = bbox(0);
        const bool clicked = a.ui.button("g_hintb", hb, searching ? "Arr\xC3\xAAter" : "Indice", g.hint_on ? Style::Primary : Style::Normal, can, 16);
        if (searching) {   // above the buttons: a turning wheel (8 dots, the brightest one turning) and the seconds spent
            const float r = 7 * s, t = float(now_seconds() * 1.4);
            const V2 c{hb.x + r + 2 * s, hb.y - 14 * s};
            for (int i = 0; i < 8; i++) {
                const float ang = i * 0.785398f, k = float(std::fmod(t - i / 8.0f + 8.0f, 1.0f));
                draw::circle(c + V2{std::cos(ang), std::sin(ang)} * r, 1.6f * s, with_alpha(pal::accent, 0.25f + 0.75f * (1 - k)));
            }
            a.text.draw(Font::Regular, 13 * s, strf("%s %.0f s", tr("Indice : recherche en cours\xE2\x80\xA6").c_str(), now_seconds() - g.hint_job->start),
                        {c.x + r + 8 * s, c.y - a.text.line_height(Font::Regular, 13 * s) * 0.5f}, pal::text);
        }
        if (clicked) {
            if (searching) {   // stopped: the search ends (its destructor stops and joins it), the engine too
                if (g.hint_job->fallback) g.analyzer.stop();
                g.hint_job.reset();
                g.hint_on = false;
                a.notify_at("Indice : recherche arr\xC3\xAAt\xC3\xA9" "e.", g.board.area.center());
            } else if (g.hint_on) g.hint_on = false;
            else {
                if (!g.hint_job || g.hint_job->token != g.token)   // (counted once it gives a move: count_hint)
                    g.hint_job = puzzle_hint_start(g.puzzle, g.match.pos, g.token, targets_taken(g.puzzle, g.match));
                else g.hint_job->shown = g.hint_job->ai_shown = false;   // asked again: the list (or the engine's move) again
                g.hint_on = true;
                if (!g.hint_job->done) a.notify_at("Indice : recherche des bons coups\xE2\x80\xA6", g.board.area.center());
            }
        }
    } else if (a.ui.button("g_hintb", bbox(0), "Indice", a.view.hint && help ? Style::Primary : Style::Normal, help, 16)) {
        a.view.hint = !a.view.hint;
    }
    if (a.ui.button("g_undo", bbox(1), "Annuler", Style::Normal, g.match.history.size() > g.undo_floor && !g.campaign, 16)) a.undo_move();
    if (a.ui.button("g_flip", bbox(2), "Retourner", Style::Normal, true, 16)) g.board.flipped = !g.board.flipped;
    if (!g.puzzle_mode && a.ui.button("g_players", bbox(3), g.campaign ? "Campagne" : "Joueurs", Style::Normal, true, 16)) {   // back to the choice of the players
        a.go(g.campaign ? Scene::Campaign : Scene::Setup);
        return;
    }
    if (g.puzzle_mode && a.ui.button("g_restart", bbox(3), "Recommencer", Style::Normal, !g.match.history.empty(), 15)) {
        // From the start again, the same players (an AI on the player's side in a test), no introduction.
        Puzzle again = g.puzzle;
        const bool ai_test = !g.slot[again.human].human();
        start_puzzle(a, again, g.level, g.level_pos, g.from_editor, ai_test ? g.slot[again.human].who : "", ai_test ? g.slot[1 - again.human].who : "");
        a.game.intro = false;
        return;
    }
    if (a.ui.button("g_menu", bbox(4), g.puzzle_mode ? "Quitter" : "Menu", Style::Ghost, true, 16)) {
        if (g.puzzle_mode) leave_puzzle(a);
        else a.go(Scene::Menu);
        return;
    }

    // The powers, in the free space beside the board.
    if (powers_in_game(a)) {
        const float right_x = g.board.area.right() + 26 * s, right_w = panel.x - right_x;
        const float left_x = margin, left_w2 = g.board.area.x - 26 * s - (show_eval ? bar_w + gap : 0) - margin;
        const bool right = right_w >= left_w2;
        draw_power_bar(a, {right ? right_x : left_x, g.board.area.y, right ? right_w : left_w2, g.board.area.h});
    }

    if (g.over && a.time > g.over_t + 0.3) draw_game_over(a, g.board.area.inset(-26 * s));
    a.ui.blocked = false;
}

// ─── @@SCENE_THEMES ─────────────────────────────────────────────────────────
// Renders every sprite (both colours) into a 256 × 256 texture and saves it as
// a PNG in assets/sprites/export/: a starting point to draw one's own sprites
// ("image" in sprites.json).
std::string export_sprites(App& a) {
    fs::path dir = g_paths.assets / "sprites" / "export";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const int N = 256;
    int count = 0;
    SDL_Texture* target = SDL_CreateTexture(a.renderer, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_TARGET, N, N);
    if (!target) return std::string("export impossible : ") + SDL_GetError();
    SDL_SetTextureBlendMode(target, SDL_BLENDMODE_BLEND);
    for (const SpriteDef& sp : a.sprites) {
        for (int side : {BLACK, WHITE}) {
            SDL_SetRenderTarget(a.renderer, target);
            SDL_SetRenderDrawColor(a.renderer, 0, 0, 0, 0);
            SDL_RenderClear(a.renderer);
            SpriteDef plain = sp;
            plain.texture = nullptr;
            draw_piece(plain, side, {N / 2.0f, N / 2.0f}, N * 0.36f, 0, 0);
            SDL_Surface* surf = SDL_RenderReadPixels(a.renderer, nullptr);
            SDL_SetRenderTarget(a.renderer, nullptr);
            if (!surf) continue;
            SDL_Surface* rgba = SDL_ConvertSurface(surf, SDL_PIXELFORMAT_ABGR8888);
            SDL_DestroySurface(surf);
            if (!rgba) continue;
            // The blending stored premultiplied colours: undo it.
            auto* px = static_cast<uint8_t*>(rgba->pixels);
            for (int y = 0; y < rgba->h; y++)
                for (int x = 0; x < rgba->w; x++) {
                    uint8_t* p = px + y * rgba->pitch + x * 4;
                    if (p[3] > 0 && p[3] < 255)
                        for (int k = 0; k < 3; k++) p[k] = uint8_t(std::min(255, p[k] * 255 / p[3]));
                }
            fs::path file = dir / (sp.id + (side == BLACK ? "_noir.png" : "_blanc.png"));
            if (stbi_write_png(file.string().c_str(), rgba->w, rgba->h, 4, rgba->pixels, rgba->pitch)) count++;
            SDL_DestroySurface(rgba);
        }
    }
    SDL_DestroyTexture(target);
    return strf("%d images export\xC3\xA9" "es dans %s", count, dir.string().c_str());
}

void sprite_picker(App& a);

void scene_themes(App& a) {
    const float s = a.s;
    const bool picking = a.picker.open;
    draw_background(a);
    draw_title(a, "Th\xC3\xA8mes", "Le plateau et les pi\xC3\xA8" "ces de chaque joueur.");
    a.ui.blocked = picking;
    if (picking && a.in.key(SDLK_ESCAPE)) { a.picker.open = false; a.in.eat(SDLK_ESCAPE); }
    if (back_button(a)) { a.save_settings(); a.go(Scene::Menu); return; }
    // Themes: cards with a small live board (with the drawings of the
    // workshop when the theme has some), in a grid that scrolls.
    const float card_w = 236 * s, card_h = 272 * s, gap = 20 * s;
    const int cols = 3;
    Box area{60 * s, 140 * s, cols * card_w + (cols - 1) * gap, a.h - 230 * s};
    if (a.ui.hover(area)) a.themes_scroll = std::max(0.0f, a.themes_scroll - a.in.wheel * 60 * s);
    const int rows = (int(a.themes.size()) + cols - 1) / cols;
    a.themes_scroll = std::clamp(a.themes_scroll, 0.0f, std::max(0.0f, rows * (card_h + gap) - gap - area.h + 12 * s));
    Box clip_box{area.x - 12 * s, area.y - 10 * s, area.w + 24 * s, area.h + 20 * s};
    draw::clip(&clip_box);
    for (size_t i = 0; i < a.themes.size(); i++) {
        const Theme& t = a.themes[i];
        Box c{area.x + (i % cols) * (card_w + gap), area.y + (i / cols) * (card_h + gap) - a.themes_scroll, card_w, card_h};
        if (c.bottom() < area.y - 10 * s || c.y > area.bottom()) continue;
        bool sel = t.id == a.settings.theme, h = a.ui.hover(c) && area.contains(a.in.mouse);
        if (h) a.ui.hovering = true;
        float k = a.ui.anim("th" + t.id, h), ks = a.ui.anim("ths" + t.id, sel);
        Box cc{c.x, c.y - 6 * s * k, c.w, c.h};
        draw::shadow({cc.x, cc.y + 10 * s, cc.w, cc.h}, 18 * s, 30 * s, hex(0x000000, 110));
        draw::round_box(cc, 18 * s, t.bg_top, t.bg_bottom);
        if (ks > 0.01f) draw::round_frame(cc, 18 * s, 3 * s, with_alpha(t.accent, ks));
        Box b{cc.x + 28 * s, cc.y + 22 * s, 180 * s, 180 * s};
        if (Art* fa = ready_art(t.frame_art)) draw_art_frame(*fa, a.time, b.inset(-10 * s), 10 * s);
        else draw::round_box(b.inset(-10 * s), 10 * s, t.frame_top, t.frame_bottom);
        SDL_FRect dst = b.frect();
        SDL_RenderTexture(a.renderer, a.board_textures.get(t, int(b.w)), nullptr, &dst);
        float q = b.w / 8;
        Art* tl = ready_art(t.tile_light);
        Art* td = ready_art(t.tile_dark);
        if (tl || td)
            for (int y = 0; y < 8; y++)
                for (int x = 0; x < 8; x++)
                    if (Art* ta = (x + y) % 2 == 0 ? tl : td) draw_art(*ta, "idle", a.time, {b.x + x * q, b.y + y * q, q, q});
        Art* ha = ready_art(t.hole_art);
        for (V2 hsq : {V2{3, 3}, V2{4, 2}, V2{2, 5}}) {
            Box hb{b.x + hsq.x * q, b.y + hsq.y * q, q, q};
            if (ha) draw_art(*ha, "idle", a.time + hsq.x, hb);
            else draw::round_box(hb.inset(q * 0.08f), q * 0.2f, shade(t.hole, -0.3f), shade(t.hole, 0.12f));
        }
        {   // two pieces of the set this board would use
            auto ub = a.board_units(t, BLACK, "human"), uw = a.board_units(t, WHITE, "dev");
            draw_piece(*ub.front(), BLACK, {b.x + 2.5f * q, b.y + 2.5f * q}, q * 0.4f, 0, a.time, 1, false, "idle", a.time);
            draw_piece(*uw.front(), WHITE, {b.x + 5.5f * q, b.y + 4.5f * q}, q * 0.4f, 0, a.time, 1, false, "idle", a.time + 0.5);
        }
        a.text.draw(Font::Bold, 18 * s, t.name, {cc.center().x, cc.bottom() - 56 * s}, pal::text, Align::Center);
        a.text.draw(Font::Regular, 13 * s, sel ? "th\xC3\xA8me actuel" : "cliquer pour choisir", {cc.center().x, cc.bottom() - 30 * s}, sel ? t.accent : pal::dim, Align::Center);
        if (h && k > 0.9f) a.prefetch_arts(t);   // probably the next board
        if (h && a.in.released) a.settings.theme = t.id;
    }
    draw::clip(nullptr);
    // The workshop (Atelier) is put aside for now.
    // if (a.ui.button("th_studio", {area.x, a.h - 80 * s, area.w, 46 * s}, "Cr\xC3\xA9" "er ou modifier des plateaux et des sprites dans l'atelier\xE2\x80\xA6", Style::Ghost, true, 16)) {
    //     a.save_settings();
    //     a.go(Scene::Studio);
    //     a.studio.return_to = Scene::Themes;
    //     a.studio.tab = 1;
    //     return;
    // }
    // The players and their sprites.
    Box gal{area.right() + 50 * s, 140 * s, a.w - area.right() - 110 * s, a.h - 180 * s};
    a.ui.panel(gal);
    // The set of pieces: the board's own, or one for every board (a grid of
    // chips: a segmented bar is too narrow for all of them).
    a.text.draw(Font::Black, 22 * s, "Jeu de pi\xC3\xA8" "ces", {gal.x + 22 * s, gal.y + 18 * s}, pal::text);
    float y = gal.y + 56 * s;
    {
        std::vector<std::string> opts = {"Selon le plateau"}, ids = {"auto"};
        for (auto& ps : a.piece_sets) { opts.push_back(ps.name); ids.push_back(ps.id); }
        const int pc = 4;
        const float cw = (gal.w - 44 * s - (pc - 1) * 8 * s) / pc, ch = 34 * s;
        for (size_t i = 0; i < ids.size(); i++) {
            Box cb{gal.x + 22 * s + (i % pc) * (cw + 8 * s), y + (i / pc) * (ch + 8 * s), cw, ch};
            bool on = ids[i] == a.settings.piece_set;
            if (a.ui.button("pset" + ids[i], cb, opts[i], on ? Style::Primary : Style::Ghost, true, 14)) a.settings.piece_set = ids[i];
        }
        y += ((ids.size() + pc - 1) / pc) * (ch + 8 * s) + 6 * s;
        const PieceSet& act = a.active_set(a.theme());
        std::string why = a.settings.piece_set == "auto"
            ? strf("Chaque plateau prend son jeu : ici \xC2\xAB %s \xC2\xBB.", tr(act.name).c_str())
            : tr("Ce jeu sert sur tous les plateaux.");
        if (!act.description.empty()) why += " " + tr(act.description);
        y += a.text.paragraph(Font::Regular, 14 * s, why, {gal.x + 22 * s, y, gal.w - 44 * s, 90 * s}, pal::dim) + 14 * s;
    }
    // The pieces of each player on the chosen board, as they will be played.
    const PieceSet& act = a.active_set(a.theme());
    a.text.draw(Font::Black, 20 * s, "Les pi\xC3\xA8" "ces sur ce plateau", {gal.x + 22 * s, y}, pal::text);
    y += 34 * s;
    if (act.players) {
        a.text.paragraph(Font::Regular, 13 * s, "Avec ce jeu, chaque joueur garde sa figurine : clique sur un joueur pour en choisir une autre.",
                         {gal.x + 22 * s, y, gal.w - 44 * s, 40 * s}, pal::dim);
        y += 26 * s;
    }
    std::vector<std::pair<std::string, std::string>> players = {{"human", "Joueur humain"}};
    for (auto& ai : a.roster) players.push_back({ai.id, ai.name});
    // One column; two when the rows would be too low for the name and the piece's name.
    const float avail = gal.bottom() - 14 * s - y;
    const int lcols = avail / players.size() < 46 * s ? 2 : 1;
    const size_t per_col = (players.size() + lcols - 1) / lcols;
    float rh = std::min(64.0f * s, avail / per_col);
    const float cw = (gal.w - 24 * s - (lcols - 1) * 8 * s) / lcols;
    for (size_t i = 0; i < players.size(); i++) {
        const auto& [id, name] = players[i];
        auto ub = a.board_units(a.theme(), BLACK, id), uw = a.board_units(a.theme(), WHITE, id);
        Box r{gal.x + 12 * s + (i / per_col) * (cw + 8 * s), y + (i % per_col) * rh, cw, rh - 4 * s};
        bool h = act.players && a.ui.hover(r);
        if (h) a.ui.hovering = true;
        float k = a.ui.anim("pl" + id, h);
        draw::round_box(r, 10 * s, with_alpha(hex(0xffffff), 0.02f + 0.07f * k));
        float pr = std::min(rh * 0.40f, 24 * s);
        draw_piece(*ub.front(), BLACK, {r.x + 14 * s + pr, r.center().y}, pr, 0.2f * k, a.time, 1, id == "human");
        draw_piece(*uw.front(), WHITE, {r.x + 22 * s + 3 * pr, r.center().y}, pr, 0.2f * k, a.time, 1, id == "human");
        float tx = r.x + 40 * s + 4 * pr;
        const float fn = lcols > 1 ? 15 * s : 17 * s;
        a.text.draw(Font::Bold, fn, name, {tx, r.center().y - fn - 2 * s}, pal::text);
        a.text.draw(Font::Regular, 13 * s, ub.front()->name, {tx, r.center().y + 2 * s}, pal::dim);
        if (!act.players) continue;
        const SpriteDef& sp = a.player_sprite(id);
        a.text.draw(Font::Bold, 15 * s, lcols > 1 ? "\xE2\x86\x92" : "Changer \xE2\x86\x92", {r.right() - 12 * s, r.center().y - 9 * s}, mix(pal::faint, a.theme().accent, k), Align::Right);
        if (h && a.in.released) {
            std::string pid = id, pname = name;
            a.open_picker(tr("Figurine de ") + name, sp.id, id == "human", [&a, pid, pname](const std::string& sid) {
                a.assign_sprite(pid, sid);
                a.notify(pname + " : " + a.sprite(sid).name);
            }, sp.category);   // opened on the player's sprite
        }
    }
    a.ui.blocked = false;
    if (picking) sprite_picker(a);
}

// The sprite library as a grid, by category (App::picker): a click calls
// picker.on_pick with the sprite's id.
void sprite_picker(App& a) {
    const float s = a.s;
    auto& pk = a.picker;
    draw::rect({0, 0, float(a.w), float(a.h)}, hex(0x000000, 160));
    Box p{a.w * 0.5f - 600 * s, 60 * s, 1200 * s, a.h - 120 * s};
    a.ui.panel(p, 22, hex(0x1a202b));
    a.text.draw(Font::Black, 26 * s, pk.title, {p.x + 30 * s, p.y + 24 * s}, pal::text);
    if (a.ui.button("pick_close", {p.right() - 170 * s, p.y + 20 * s, 140 * s, 46 * s}, "Fermer", Style::Ghost) || a.in.key(SDLK_ESCAPE)) {
        pk.open = false;
        a.in.eat(SDLK_ESCAPE);
        return;
    }
    Box grid{p.x + 24 * s, p.y + 84 * s, p.w - 48 * s, p.h - 190 * s};
    const float cell = 104 * s;
    const int cols = std::max(1, int(grid.w / cell));
    std::vector<std::string> cats;   // the drawings of the workshop first, then in the order of the file
    for (auto& sp : a.sprites) {
        if (sp.category == "Campagne") continue;   // the armour is earned in the campaign, not picked
        std::string c = sp.category.empty() ? "Divers" : sp.category;
        if (std::find(cats.begin(), cats.end(), c) == cats.end()) cats.push_back(c);
    }
    std::stable_partition(cats.begin(), cats.end(), [](const std::string& c) { return c == "Mes dessins"; });
    if (!pk.focus.empty()) {   // opened on a category: scrolled to it, once (the same layout as below)
        float off = 0;
        for (auto& cat : cats) {
            if (cat == pk.focus) { pk.scroll = off; break; }
            size_t n = 0;
            for (auto& sp : a.sprites) n += (sp.category.empty() ? "Divers" : sp.category) == cat;
            off += 34 * s + float((n + cols - 1) / cols) * cell + 8 * s;
        }
        pk.focus.clear();
    }
    if (a.ui.hover(grid)) pk.scroll -= a.in.wheel * cell * 0.8f;
    float y = grid.y - pk.scroll;
    const SpriteDef* hovered = nullptr;
    std::string picked;
    draw::clip(&grid);
    for (auto& cat : cats) {
        a.text.draw(Font::Bold, 17 * s, cat, {grid.x + 6 * s, y + 4 * s}, a.theme().accent);
        y += 34 * s;
        int col = 0;
        for (auto& sp : a.sprites) {
            if ((sp.category.empty() ? "Divers" : sp.category) != cat) continue;
            Box c{grid.x + col * cell, y, cell - 8 * s, cell - 8 * s};
            bool vis = c.bottom() > grid.y && c.y < grid.bottom();
            bool h = vis && a.ui.hover(c) && grid.contains(a.in.mouse);
            if (h) { a.ui.hovering = true; hovered = &sp; }
            if (vis) {
                float k = a.ui.anim("pk" + sp.id, h);
                bool cur = sp.id == pk.current;
                draw::round_box(c, 12 * s, with_alpha(cur ? a.theme().accent : hex(0xffffff), cur ? 0.22f : 0.03f + 0.08f * k));
                if (cur) draw::round_frame(c, 12 * s, 2 * s, a.theme().accent);
                draw_piece(sp, (col % 2) ? WHITE : BLACK, c.center(), c.w * 0.34f, 0.3f * k, a.time, 1, pk.halo);
                if (h && a.in.released) picked = sp.id;
            }
            if (++col == cols) { col = 0; y += cell; }
        }
        if (col) y += cell;
        y += 8 * s;
    }
    draw::clip(nullptr);
    float content = y + pk.scroll - grid.y;
    pk.scroll = std::clamp(pk.scroll, 0.0f, std::max(0.0f, content - grid.h));
    Box info{p.x + 24 * s, p.bottom() - 96 * s, p.w - 48 * s, 76 * s};
    draw::round_box(info, 14 * s, hex(0x0f141c, 200));
    if (hovered) {
        draw_piece(*hovered, BLACK, {info.x + 44 * s, info.center().y}, 28 * s, 0, a.time, 1, pk.halo);
        draw_piece(*hovered, WHITE, {info.x + 108 * s, info.center().y}, 28 * s, 0, a.time, 1, pk.halo);
        a.text.draw(Font::Bold, 20 * s, hovered->name, {info.x + 160 * s, info.y + 14 * s}, pal::text);
        a.text.draw(Font::Regular, 14 * s, strf("embl\xC3\xA8me \xC2\xAB %s \xC2\xBB \xE2\x80\xA2 niveau %d \xE2\x80\xA2 id %s", hovered->emblem.c_str(), hovered->tier, hovered->id.c_str()),
                    {info.x + 160 * s, info.y + 44 * s}, pal::dim);
    } else {
        a.text.draw(Font::Regular, 16 * s, "Survole une figurine pour la voir sur les deux socles, noir et blanc ; clique pour la choisir.", {info.x + 24 * s, info.y + 28 * s}, pal::dim);
    }
    if (!picked.empty()) {
        pk.open = false;
        if (pk.on_pick) pk.on_pick(picked);
    }
}

// ─── @@SCENE_TUTORIAL ───────────────────────────────────────────────────────
// Learn to play. Each lesson is a position and a goal that the code checks
// after the player's move. A board is 8 strings, rank 8 first:
//   B black (the player)  W white  X the white piece to shut in
//   # hole  . free square  * target (a free square to reach)
// The engine needs exactly 4 pieces per side. The positions were checked by a
// small solver (one solution for "reach", the endgame lesson won by 2 with the
// big zone and lost by 2 with the small one).
struct Lesson {
    enum class Goal { Read, Find, Reach, Moves, Immobilize, Win };   // Find: click each of one's own pieces
    std::string title, text, task, success, failure;
    std::vector<std::string> board;    // empty: the starting position
    Goal goal = Goal::Read;
    int moves = 1;                     // Goal::Moves: the player's moves
    bool replies = false;              // the opponent answers: at random (Moves), perfectly (Win)
    int score = 0;                     // starting score of both sides
    std::string button = "Continuer";
};

const std::vector<Lesson>& lessons() {
    using G = Lesson::Goal;
    static const std::vector<Lesson> L = [] {
        std::vector<Lesson> v;
        Lesson l;
        l = {};
        l.title = "Bienvenue dans Yolah !";
        l.text = "Yolah se joue \xC3\xA0 deux sur un plateau de 8 \xC3\x97 8 cases. Tu joues les Noirs : tes pi\xC3\xA8" "ces sont noires, ou pos\xC3\xA9" "es sur un socle noir. L'adversaire joue les Blancs. Chaque camp a 4 pi\xC3\xA8" "ces, et les Noirs commencent toujours.";
        l.task = "Clique sur chacune de tes 4 pi\xC3\xA8" "ces.";
        l.success = "Bravo, tu as trouv\xC3\xA9 tes 4 pi\xC3\xA8" "ces : deux dans les coins (a1 et h8), deux au centre (d5 et e4).";
        l.goal = G::Find;
        v.push_back(l);

        l = {};
        l.title = "Comme une dame";
        l.text = "Une pi\xC3\xA8" "ce se d\xC3\xA9place en ligne droite ou en diagonale, comme la dame aux \xC3\xA9" "checs, d'autant de cases libres qu'elle veut. Clique sur une pi\xC3\xA8" "ce : des points montrent o\xC3\xB9 elle peut aller.";
        l.task = "Am\xC3\xA8ne ta pi\xC3\xA8" "ce de d4 sur la case bleue.";
        l.success = "Parfait ! Toute une diagonale en un seul coup.";
        l.board = {"W......W", "......*.", "........", "........", "...B....", "........", "........", "BBB...WW"};
        l.goal = G::Reach;
        v.push_back(l);

        l = {};
        l.title = "Pas de saut !";
        l.text = "Une pi\xC3\xA8" "ce ne saute jamais : ni par-dessus une autre pi\xC3\xA8" "ce, ni par-dessus un trou (les cases creus\xC3\xA9" "es). Les trous coupent les lignes.";
        l.task = "Une seule de tes pi\xC3\xA8" "ces peut atteindre la case bleue. Trouve-la !";
        l.success = "Bien vu : les trous barraient la route aux trois autres.";
        l.board = {"W..W...W", "........", "........", "B.#.*...", "....#...", "..#.....", ".......B", "B...B.W."};
        l.goal = G::Reach;
        v.push_back(l);

        l = {};
        l.title = "Chaque pas creuse un trou";
        l.text = "Quand une pi\xC3\xA8" "ce part, la case qu'elle quitte s'effondre : elle devient un trou, et plus personne ne pourra y aller. Le plateau r\xC3\xA9tr\xC3\xA9" "cit \xC3\xA0 chaque coup.";
        l.task = "Joue le coup de ton choix et regarde ce qui reste derri\xC3\xA8re toi.";
        l.success = "Tu vois le trou ? Il restera l\xC3\xA0 jusqu'\xC3\xA0 la fin de la partie.";
        l.goal = G::Moves;
        l.moves = 1;
        v.push_back(l);

        l = {};
        l.title = "Un coup, un point";
        l.text = "Chaque coup rapporte 1 point, \xC3\xA0 toi comme \xC3\xA0 l'adversaire. Le score, c'est le nombre de coups jou\xC3\xA9s : le gagnant est celui qui peut bouger le plus longtemps.";
        l.task = "Joue 3 coups. L'adversaire r\xC3\xA9pond \xC3\xA0 chaque fois.";
        l.success = "3 points ! Le score suit le nombre de coups.";
        l.goal = G::Moves;
        l.moves = 3;
        l.replies = true;
        v.push_back(l);

        l = {};
        l.title = "Bloqu\xC3\xA9 ? Tour pass\xC3\xA9 !";
        l.text = "Un camp qui ne peut plus bouger passe son tour, et l'autre rejoue. La partie ne s'arr\xC3\xAAte que quand plus personne ne peut bouger. Ici, les quatre pi\xC3\xA8" "ces blanches sont enferm\xC3\xA9" "es.";
        l.task = "Joue deux coups : les Blancs passeront entre les deux.";
        l.success = "Les Blancs ont pass\xC3\xA9 : leurs pi\xC3\xA8" "ces ne rapporteront plus rien.";
        l.board = {"W#....#W", "##....##", "........", "...BB...", "...BB...", "........", "##....##", "W#....#W"};
        l.goal = G::Moves;
        l.moves = 2;
        l.replies = true;
        v.push_back(l);

        l = {};
        l.title = "Enfermer une pi\xC3\xA8" "ce";
        l.text = "Une pi\xC3\xA8" "ce entour\xC3\xA9" "e de trous et de pi\xC3\xA8" "ces ne peut plus bouger : elle ne rapporte plus de points. Enfermer les pi\xC3\xA8" "ces adverses, c'est leur voler des coups.";
        l.task = "En un seul coup, enferme la pi\xC3\xA8" "ce blanche du coin h8 (entour\xC3\xA9" "e de rouge).";
        l.success = "Enferm\xC3\xA9" "e ! Cette pi\xC3\xA8" "ce ne jouera plus de la partie.";
        l.board = {"WWW...#X", "......#.", "........", "........", "........", ".......B", "........", "BBB....."};
        l.goal = G::Immobilize;
        v.push_back(l);

        l = {};
        l.title = "Choisir son territoire";
        l.text = "En fin de partie, le plateau se d\xC3\xA9" "coupe en zones s\xC3\xA9par\xC3\xA9" "es. Chaque case d'une zone, c'est un coup de plus pour celui qui l'occupe. Ta pi\xC3\xA8" "ce en c5 peut entrer dans l'une de deux zones ; la pi\xC3\xA8" "ce blanche a d\xC3\xA9j\xC3\xA0 la sienne, de 4 cases.";
        l.task = "Gagne cette fin de partie : choisis la bonne zone, puis ne te coupe pas le chemin.";
        l.success = "Gagn\xC3\xA9 ! Tu as gard\xC3\xA9 plus de cases que l'adversaire.";
        l.failure = "Perdu : entre dans la plus grande zone, puis parcours-la case par case.";
        l.board = {"########", "#...####", "#...#W##", "##B##..#", "##.##..#", "##.#####", "B######W", "BB####WW"};
        l.goal = G::Win;
        l.replies = true;
        l.score = 20;
        v.push_back(l);

        l = {};
        l.title = "Pr\xC3\xAAt pour une vraie partie !";
        l.text = "Tu connais toutes les r\xC3\xA8gles. Le secret : garde de la place pour tes pi\xC3\xA8" "ces et prends-en \xC3\xA0 l'adversaire. Commence par l'IA la plus douce, D\xC3\xA9" "butant, puis monte en puissance.";
        l.task = "Lance ta premi\xC3\xA8re partie !";
        l.button = "Jouer contre D\xC3\xA9" "butant";
        v.push_back(l);
        return v;
    }();
    return L;
}

Yolah lesson_position(const Lesson& l, std::vector<int>& targets, int& victim) {
    targets.clear();
    victim = -1;
    if (l.board.size() != 8) return Yolah();
    uint64_t b = 0, w = 0, e = 0;
    for (int r = 0; r < 8; r++)
        for (int f = 0; f < 8; f++) {
            char ch = l.board[r][f];
            int sq = (7 - r) * 8 + f;
            uint64_t bit = uint64_t(1) << sq;
            if (ch == 'B') b |= bit;
            else if (ch == 'W' || ch == 'X') w |= bit;
            else if (ch == '#') e |= bit;
            if (ch == '*') targets.push_back(sq);
            if (ch == 'X') victim = sq;
        }
    Yolah y;
    y.set_state(b, w, e, uint16_t(l.score), uint16_t(l.score), 0);
    return y;
}

// Perfect play in the tiny endgames of the lessons: the final score
// difference for the side to move.
int solve(Yolah& y, int depth = 0) {
    if (y.game_over() || depth > 48) return y.score(y.current_player());
    int best = -10000;
    for (Move m : legal_moves(y)) {
        y.play(m);
        best = std::max(best, -solve(y, depth + 1));
        y.undo(m);
    }
    return best;
}
Move best_move(Yolah y) {
    Move best = Move::none();
    int bv = -10000;
    for (Move m : legal_moves(y)) {
        y.play(m);
        int v = -solve(y);
        y.undo(m);
        if (v > bv) { bv = v; best = m; }
    }
    return best;
}

// Does the move m (already played: `after`) reach the lesson's goal?
bool goal_reached(const Lesson& l, const Yolah& after, Move m, const std::vector<int>& targets, int victim) {
    if (l.goal == Lesson::Goal::Reach)
        return std::find(targets.begin(), targets.end(), int(m.to_sq())) != targets.end();
    if (l.goal == Lesson::Goal::Immobilize) {
        if (victim < 0 || !(after.bitboard(WHITE) >> victim & 1)) return false;
        Yolah::MoveList ml;
        after.moves(uint8_t(WHITE), ml);
        for (Move x : ml)
            if (x != Move::none() && x.from_sq() == victim) return false;
        return true;
    }
    return false;
}

int first_lesson_to_do(const App& a) {
    for (int i = 0; i < int(lessons().size()); i++)
        if (std::find(a.settings.tutorial_done.begin(), a.settings.tutorial_done.end(), i) == a.settings.tutorial_done.end()) return i;
    return 0;
}

void start_lesson(App& a, int i) {
    auto& t = a.tuto;
    t.index = std::clamp(i, 0, int(lessons().size()) - 1);
    t.match.reset(lesson_position(lessons()[t.index], t.targets, t.victim));
    t.board.reset();
    t.moves_done = 0;
    t.found.clear();
    t.phase = App::TutorialState::Phase::Play;
    t.reply_at = t.pass_at = -1;
    t.feedback.clear();
    t.hint = false;
    t.hint_ply = size_t(-1);
    a.go(Scene::Tutorial);
}

void tutorial_play(App& a, Move m) {
    auto& t = a.tuto;
    const int side = t.match.to_move();
    const bool first_pass = m == Move::none() && !t.match.has_passed(side);
    t.match.play(m);
    t.board.on_move(m, side, a.time, a.fx, a.theme(), a.rng);
    if (m != Move::none()) {
        float q = t.board.sq();
        V2 c = t.board.center(m.to_sq());
        a.fx.add(std::make_unique<FloatText>(c + V2{0, -q * 0.3f}, "+1", side == BLACK ? hex(0x7ff0ff) : hex(0xffffff), q * 0.32f));
        a.fx.add(std::make_unique<Ripple>(c, q * 0.35f, q * 0.62f, a.theme().accent));
    } else if (first_pass) {
        a.notify_at(strf("%s ne peuvent plus bouger : ils passent.", side_name(side)), t.board.area.center());
    }
}

void tutorial_result(App& a, bool ok, const std::string& msg) {
    auto& t = a.tuto;
    t.phase = ok ? App::TutorialState::Phase::Success : App::TutorialState::Phase::Failed;
    t.phase_t = a.time;
    t.feedback = msg;
    t.hint = false;
    if (ok) {
        auto& done = a.settings.tutorial_done;
        if (std::find(done.begin(), done.end(), t.index) == done.end()) done.push_back(t.index);
        a.save_settings();
        a.fx.add(std::make_unique<Confetti>(Box{0, 0, float(a.w), float(a.h) * 0.6f}, a.rng));
    }
}

void tutorial_human_move(App& a, Move m) {
    auto& t = a.tuto;
    const Lesson& l = lessons()[t.index];
    tutorial_play(a, m);
    switch (l.goal) {
    case Lesson::Goal::Reach:
        if (goal_reached(l, t.match.pos, m, t.targets, t.victim)) tutorial_result(a, true, l.success);
        else tutorial_result(a, false, strf("Ce coup arrive en %s, pas sur la case bleue. Essaie encore !", sq_name(m.to_sq()).c_str()));
        break;
    case Lesson::Goal::Immobilize:
        if (goal_reached(l, t.match.pos, m, t.targets, t.victim)) tutorial_result(a, true, l.success);
        else tutorial_result(a, false, strf("La pi\xC3\xA8" "ce de %s peut encore bouger. Essaie encore !", sq_name(t.victim).c_str()));
        break;
    case Lesson::Goal::Moves:
        if (++t.moves_done >= l.moves) tutorial_result(a, true, l.success);
        break;
    default: break;   // Win: checked at the end of the game
    }
}

void scene_tutorial(App& a) {
    auto& t = a.tuto;
    using Phase = App::TutorialState::Phase;
    const float s = a.s;
    const auto& L = lessons();
    const Lesson& l = L[t.index];
    if (a.in.key(SDLK_ESCAPE)) { a.go(Scene::Menu); return; }

    // ── logic ──
    const bool anim = t.board.animating(a.time);
    Yolah& pos = t.match.pos;
    if (t.phase == Phase::Play && !anim && l.goal != Lesson::Goal::Read) {
        if (t.match.over()) {
            if (l.goal == Lesson::Goal::Win)
                tutorial_result(a, t.match.score(BLACK) > t.match.score(WHITE), t.match.score(BLACK) > t.match.score(WHITE) ? l.success : l.failure);
        } else if (must_pass(pos)) {
            if (t.pass_at < 0) t.pass_at = a.time + (t.match.has_passed(t.match.to_move()) ? 0.0 : 0.8);
            if (a.time >= t.pass_at) { t.pass_at = -1; tutorial_play(a, Move::none()); }
        } else if (pos.current_player() == WHITE && l.replies) {
            if (t.reply_at < 0) t.reply_at = a.time + 0.55;
            if (a.time >= t.reply_at) {
                t.reply_at = -1;
                Move m;
                if (l.goal == Lesson::Goal::Win) m = best_move(pos);
                else {
                    auto mv = legal_moves(pos);
                    m = mv[a.rng() % mv.size()];
                }
                tutorial_play(a, m);
            }
        }
    }
    if (t.phase == Phase::Failed && l.goal != Lesson::Goal::Win && a.time > t.phase_t + 1.8) start_lesson(a, t.index);

    // ── layout ──
    draw_background(a, false);
    draw_title(a, "Apprendre \xC3\xA0 jouer", "Neuf petites le\xC3\xA7ons, du premier coup \xC3\xA0 la premi\xC3\xA8re victoire.");
    if (back_button(a)) { a.go(Scene::Menu); return; }
    const float margin = 34 * s, list_w = 290 * s, panel_w = 470 * s, frame = 26 * s, top = 130 * s;
    Box list{margin, top, list_w, a.h - top - margin};
    Box panel{a.w - margin - panel_w, top, panel_w, a.h - top - margin};
    float avail_w = panel.x - list.right() - 2 * margin - 2 * frame;
    float B = std::floor(std::min(a.h - top - margin - 2 * frame - 20 * s, avail_w) / 8) * 8;
    t.board.area = {std::floor(list.right() + margin + frame + (avail_w - B) / 2), std::floor(top + frame + (a.h - top - margin - 2 * frame - B) / 2), B, B};

    // Lesson list.
    a.ui.panel(list);
    float rh = std::min(66 * s, (list.h - 20 * s) / L.size());
    for (size_t i = 0; i < L.size(); i++) {
        Box r{list.x + 10 * s, list.y + 10 * s + i * rh, list.w - 20 * s, rh - 4 * s};
        bool cur = int(i) == t.index;
        bool done = std::find(a.settings.tutorial_done.begin(), a.settings.tutorial_done.end(), int(i)) != a.settings.tutorial_done.end();
        bool h = a.ui.hover(r);
        if (h) a.ui.hovering = true;
        float k = a.ui.anim("ls" + std::to_string(i), h), kc = a.ui.anim("lc" + std::to_string(i), cur);
        draw::round_box(r, 10 * s, with_alpha(mix(hex(0xffffff), a.theme().accent, kc), 0.03f + 0.06f * k + 0.14f * kc));
        V2 cc{r.x + 24 * s, r.center().y};
        draw::circle(cc, 16 * s, done ? pal::good : (cur ? a.theme().accent : hex(0x3a4352)));
        if (done) draw_emblem("check", cc, 9 * s, hex(0x0b1a10));
        else a.text.draw(Font::Black, 15 * s, std::to_string(i + 1), {cc.x, cc.y - 9 * s}, cur ? hex(0x1a1206) : pal::text, Align::Center);
        auto lines = a.text.wrap(Font::Bold, 15 * s, L[i].title, r.w - 60 * s);
        float ty = r.center().y - lines.size() * 9 * s;
        for (auto& ln : lines) { a.text.draw(Font::Bold, 15 * s, ln, {r.x + 50 * s, ty}, cur ? pal::text : pal::dim); ty += 18 * s; }
        if (h && a.in.released && !cur) { start_lesson(a, int(i)); return; }
    }

    // Board.
    const bool human_turn = t.phase == Phase::Play && l.goal != Lesson::Goal::Read && !t.match.over() &&
                            pos.current_player() == BLACK && !must_pass(pos) && !anim;
    const bool finding = l.goal == Lesson::Goal::Find;
    auto mv = t.board.input(a.in, pos, human_turn && !finding, false);
    if (finding && t.phase == Phase::Play) {   // clicking one's pieces
        int sq = t.board.at(a.in.mouse);
        bool mine = sq >= 0 && (pos.bitboard(BLACK) >> sq & 1), theirs = sq >= 0 && (pos.bitboard(WHITE) >> sq & 1);
        if (mine || theirs) a.ui.hovering = true;
        if (a.in.pressed && mine && std::find(t.found.begin(), t.found.end(), sq) == t.found.end()) {
            t.found.push_back(sq);
            float q = t.board.sq();
            V2 c = t.board.center(sq);
            a.fx.add(std::make_unique<FloatText>(c + V2{0, -q * 0.3f}, strf("%zu / 4", t.found.size()), hex(0x7ff0ff), q * 0.32f));
            a.fx.add(std::make_unique<Ripple>(c, q * 0.35f, q * 0.62f, pal::good));
            t.feedback.clear();
            t.hint = false;
            if (int(t.found.size()) >= std::popcount(pos.bitboard(BLACK))) tutorial_result(a, true, l.success);
        } else if (a.in.pressed && theirs) {
            t.feedback = strf("La pi\xC3\xA8" "ce en %s est blanche : c'est une pi\xC3\xA8" "ce de l'adversaire.", sq_name(sq).c_str());
            t.phase_t = a.time;
        }
    }
    t.board.drag_pos = a.in.mouse;
    if (mv) tutorial_human_move(a, *mv);
    if (t.hint && t.hint_ply != t.match.history.size()) {
        t.hint_ply = t.match.history.size();
        t.hint_move = Move::none();
        if (l.goal == Lesson::Goal::Win) t.hint_move = best_move(pos);
        else
            for (Move m : legal_moves(pos)) {
                if (m == Move::none()) continue;
                Yolah after = pos;
                after.play(m);
                if (l.goal == Lesson::Goal::Moves || goal_reached(l, after, m, t.targets, t.victim)) { t.hint_move = m; break; }
            }
    }
    BoardView::Look look;
    a.set_look(look, a.theme(), "human", "beginner");
    look.human_turn = human_turn;
    look.coords = true;
    if (t.hint && human_turn && t.hint_move != Move::none()) { look.hint = t.hint_move; look.hint_label = "indice"; }
    t.board.draw(a.text, a.board_textures, a.theme(), pos, look, a.time, s);
    // Target squares: bright azure, with a white frame inside a dark navy rim.
    // Blue keeps apart from the wood, stone and grass colours for every kind of
    // colour blindness (red/green ones confuse gold with tan and brown), and the
    // white/navy frame gives a contrast of lightness on the blue boards too.
    float pulse = 0.75f + 0.25f * float(std::sin(a.time * 4));
    for (int sq : t.targets) {
        if (!pos.free_squares() || !((pos.free_squares() >> sq) & 1)) continue;
        const float q = t.board.sq(), rim = std::max(1.5f, q * 0.03f);
        Box b = t.board.square(sq).inset(q * 0.05f);
        const float r = b.w * 0.18f, wf = std::max(2.0f, q * 0.07f);
        for (int i = 3; i >= 1; i--)   // halo, spilling over the neighbours
            draw::round_frame(b.inset(-q * 0.05f * i * pulse), r + q * 0.05f * i, q * 0.05f, hex(0x5ab8ff, uint8_t(70 * pulse / i)));
        draw::round_box(b, r, hex(0x1e88f0, uint8_t(190 + 50 * pulse)));
        draw::round_frame(b, r, wf + rim, hex(0x081a33, 235));   // dark rim
        draw::round_frame(b.inset(rim), r, wf, hex(0xffffff, uint8_t(210 + 45 * pulse)));
    }
    if (finding) {
        for (int sq : t.found) draw::ring(t.board.center(sq), t.board.sq() * 0.48f, t.board.sq() * 0.06f, pal::good);
        if (t.hint)
            for (int sq = 0; sq < 64; sq++)
                if ((pos.bitboard(BLACK) >> sq & 1) && std::find(t.found.begin(), t.found.end(), sq) == t.found.end()) {
                    draw::ring(t.board.center(sq), t.board.sq() * 0.5f, t.board.sq() * 0.07f, hex(0xffd36b, uint8_t(255 * pulse)));
                    break;
                }
    }
    if (t.victim >= 0 && (pos.bitboard(WHITE) >> t.victim & 1))
        draw::ring(t.board.center(t.victim), t.board.sq() * 0.5f, t.board.sq() * 0.06f, hex(0xff5a5a, uint8_t(255 * pulse)));
    a.fx.update(float(a.ui.dt));
    a.fx.draw(a.text);

    // The guide's panel.
    a.ui.panel(panel);
    float y = panel.y + 22 * s;
    draw_piece(a.themed_sprite("human"), BLACK, {panel.x + 54 * s, y + 34 * s}, 32 * s, 0.3f, a.time, 1, true);
    a.text.draw(Font::Bold, 14 * s, strf("Le\xC3\xA7on %d sur %zu", t.index + 1, L.size()), {panel.x + 104 * s, y + 6 * s}, a.theme().accent);
    a.text.draw(Font::Black, 24 * s, l.title, {panel.x + 104 * s, y + 26 * s}, pal::text);
    y += 86 * s;
    // Speech bubble.
    auto lines = a.text.wrap(Font::Regular, 17 * s, l.text, panel.w - 80 * s);
    float bh = lines.size() * 25 * s + 30 * s;
    Box bubble{panel.x + 22 * s, y, panel.w - 44 * s, bh};
    draw::poly({V2{panel.x + 46 * s, y + 1}, V2{panel.x + 64 * s, y - 14 * s}, V2{panel.x + 76 * s, y + 1}}, hex(0xf4efe6));
    draw::round_box(bubble, 16 * s, hex(0xf8f4ec), hex(0xebe4d6));
    float ly = bubble.y + 15 * s;
    for (auto& ln : lines) { a.text.draw(Font::Regular, 17 * s, ln, {bubble.x + 18 * s, ly}, hex(0x2a2218)); ly += 25 * s; }
    y = bubble.bottom() + 20 * s;
    // The task.
    a.text.draw(Font::Black, 15 * s, "\xC3\x80 TOI !", {panel.x + 24 * s, y}, a.theme().accent);
    y += 24 * s;
    y += a.text.paragraph(Font::Bold, 18 * s, l.task, {panel.x + 24 * s, y, panel.w - 48 * s, 90 * s}, pal::text) + 10 * s;
    if (finding) {
        a.text.draw(Font::Regular, 16 * s, strf("Pi\xC3\xA8" "ces trouv\xC3\xA9" "es : %zu / %d", t.found.size(), std::popcount(pos.bitboard(BLACK))), {panel.x + 24 * s, y}, pal::dim);
        y += 30 * s;
    }
    if (l.goal == Lesson::Goal::Moves || l.goal == Lesson::Goal::Win) {
        std::string sc = strf("Score : Noirs %d \xE2\x80\x93 Blancs %d", t.match.score(BLACK), t.match.score(WHITE));
        if (l.goal == Lesson::Goal::Moves) sc += strf("   \xE2\x80\xA2   coups : %d / %d", t.moves_done, l.moves);
        a.text.draw(Font::Regular, 16 * s, sc, {panel.x + 24 * s, y}, pal::dim);
        y += 30 * s;
    }
    // Feedback.
    if (!t.feedback.empty()) {
        bool ok = t.phase == Phase::Success;
        float k = ease_out_back(float((a.time - t.phase_t) / 0.4));
        auto fl = a.text.wrap(Font::Bold, 17 * s, t.feedback, panel.w - 96 * s);
        Box fb{panel.x + 22 * s, y, panel.w - 44 * s, fl.size() * 24 * s + 26 * s};
        Box fbk{fb.center().x - fb.w * 0.5f * k, fb.y, fb.w * k, fb.h};
        draw::round_box(fbk, 14 * s, with_alpha(ok ? pal::good : pal::bad, 0.9f), with_alpha(shade(ok ? pal::good : pal::bad, -0.25f), 0.9f));
        if (k > 0.9f) {
            draw_emblem(ok ? "check" : "cross", {fb.x + 26 * s, fb.y + fb.h / 2}, 12 * s, hex(0xffffff));
            float fy = fb.y + 13 * s;
            for (auto& ln : fl) { a.text.draw(Font::Bold, 17 * s, ln, {fb.x + 52 * s, fy}, hex(0xffffff)); fy += 24 * s; }
        }
    }
    // Buttons.
    Box bar{panel.x + 22 * s, panel.bottom() - 74 * s, panel.w - 44 * s, 52 * s};
    const bool last = t.index + 1 == int(L.size());
    const bool can_next = l.goal == Lesson::Goal::Read || t.phase == Phase::Success;
    float bw3 = (bar.w - 16 * s) / 3;
    if (l.goal != Lesson::Goal::Read) {
        if (a.ui.button("t_hint", {bar.x, bar.y, bw3, bar.h}, "Indice", t.hint ? Style::Primary : Style::Normal, human_turn, 17)) t.hint = !t.hint;
        if (a.ui.button("t_retry", {bar.x + bw3 + 8 * s, bar.y, bw3, bar.h}, "Recommencer", Style::Normal, true, 17)) { start_lesson(a, t.index); return; }
    }
    Box next = l.goal == Lesson::Goal::Read ? bar : Box{bar.x + 2 * (bw3 + 8 * s), bar.y, bw3, bar.h};
    std::string label = last ? l.button : (l.goal == Lesson::Goal::Read ? l.button : "Suivant \xE2\x86\x92");
    if (a.ui.button("t_next", next, label, can_next ? Style::Primary : Style::Normal, can_next, 17) || (can_next && a.in.key(SDLK_RETURN))) {
        if (last) {
            a.settings.black = "human";
            a.settings.white = "beginner";
            a.start_game();
        } else {
            start_lesson(a, t.index + 1);
        }
        return;
    }
}


// ─── @@SCENE_CAMPAIGN ───────────────────────────────────────────────────────
// Six levels (App::CAMP_LEVELS): White against 3, then 2 pieces shut in its corner
// (handicap_position), White with 1 point against 1 piece shut in, Black with 3 points,
// with 1 point, Black without handicap. In each level the player beats every AI of the
// roster in order (App::campaign_ais), 2 s per move, no analysis, no undo; a lost or
// drawn game is played again. Each finished level changes the armour of the player's
// figurine (fig_human_a1..6, App::sprite): 1 bronze breastplate and helmet, 2 silver
// with ornaments, 3 gold with more ornaments, 4 + the shield, 5 + the sword, 6 (the
// campaign won) a dazzling armour and sunglasses; each AI beaten in the level being played
// a twinkling badge under it (draw_base_stars, draw_camp_badge: what the level wins,
// bronze, silver, gold stars, shields, swords, dazzling stars), started over at each level; the campaign won, the last level's stars. The progress is saved in
// settings.json ("campaign"); "Recommencer la campagne" takes all of it back.
void App::campaign_look() {
    armor_level = settings.thunder_won() ? ARMOR_LEVELS : std::min(settings.camp_level, NB_CAMP_LEVELS);
    const int lv = settings.camp_level;
    // the thunder armour's base is set with diamonds: no campaign stars on it (@@THUNDER)
    g_human_stars = settings.thunder_won() ? 0 : lv >= NB_CAMP_LEVELS ? settings.camp_stars : int(settings.camp_beaten.size());
    g_human_badge = std::min(lv, NB_CAMP_LEVELS - 1);
    // the plate: the pure record (gold), else (none yet) the best of all (silver)
    g_human_exploit_pure = settings.best_pure > 0;
    g_human_exploit = g_human_exploit_pure ? settings.best_pure : settings.best_exploit;
    // the puzzles' medal (@@MEDALS): the puzzles of the levels finished without a hint (the
    // levels are read here when no scene has loaded them yet)
    const std::vector<Level> lv_all = levels.empty() ? load_levels() : levels;
    std::set<std::string> counted;
    for (const Level& l : lv_all)
        if (level_medal(*this, l) == 3) counted.insert(l.puzzles.begin(), l.puzzles.end());
    g_human_puzzles = int(counted.size());
}

void scene_campaign(App& a) {
    const float s = a.s;
    auto& st = a.settings;
    draw_background(a);
    draw_title(a, "Campagne", "Bats toutes les IA, de la plus faible \xC3\xA0 la plus forte, avec un avantage de d\xC3\xA9part qui diminue de niveau en niveau.");
    if (a.camp_reset_open && a.in.key(SDLK_ESCAPE)) { a.in.eat(SDLK_ESCAPE); a.camp_reset_open = false; }
    a.ui.blocked = a.camp_reset_open;
    if (back_button(a)) { a.ui.blocked = false; a.go(Scene::Menu); return; }
    const auto ais = a.campaign_ais();
    const AiSpec* next = a.campaign_next();
    if (next && a.time - a.scene_t0 > 0.6) a.preload_campaign_next();   // once the page is shown
    const float top = 136 * s, bottom = a.h - 132 * s;

    // The player's figurine with its armour and stars, large: its close-up portrait
    // (build.py --hd: fig_human[_aN]_hd, 512 px) when there is one, else the board's figurine.
    Box L{60 * s, top, 420 * s, bottom - top};
    a.ui.panel(L);
    draw::circle(L.center(), 200 * s, with_alpha(a.theme().accent, 0.14f + 0.05f * float(std::sin(a.time * 1.5))), with_alpha(a.theme().accent, 0), 0);
    const std::string hd = a.armor_level > 0 ? "fig_human_a" + std::to_string(a.armor_level) + "_hd" : "fig_human_hd";
    if (Art* art = find_art(hd); art && !art->failed) {
        const float size = std::min(L.w * 1.12f, L.h * 1.0f);
        Box b{L.center().x - size / 2, L.center().y - size * 0.5f, size, size};
        draw::clip(&L);
        draw_art(*art, "idle", a.time, b, 1, false);
        if (g_human_stars > 0) draw_base_stars({b.x + size * art->ax, b.y + size * art->ay}, size, g_human_stars, 1, a.time);
        draw_exploit_plate({b.x + size * art->ax, b.y + size * art->ay}, size, 1);
        draw_puzzle_medal({b.x + size * art->ax, b.y + size * art->ay}, size, false, 1, a.time);
        draw::clip(nullptr);
        // the medals of the puzzle levels (@@MEDALS), at the foot of the armour, the best first
        std::vector<int> ms;
        for (const Level& l : a.levels)
            if (const int m = level_medal(a, l)) ms.push_back(m);
        std::sort(ms.rbegin(), ms.rend());
        if (!ms.empty()) {
            const float r = 13 * s, step = std::min(34 * s, (L.w - 60 * s) / ms.size()), y = L.bottom() - 30 * s;
            const float x0 = L.center().x - step * (ms.size() - 1) / 2;
            a.text.draw(Font::Bold, 13 * s, "Puzzles", {L.center().x, y - 62 * s}, pal::dim, Align::Center);
            for (size_t i = 0; i < ms.size(); i++) draw_medal({x0 + step * i, y}, r, ms[i], 1, a.time + i * 0.7, true);
        }
    } else {
        draw_piece(a.sprite("fig_human"), BLACK, {L.center().x, L.center().y + 40 * s}, 150 * s, 0, a.time, 1, false, "idle", -1);
    }

    // The six levels, the AIs of each one: beaten, the next one, still to come.
    Box R{L.right() + 28 * s, top, a.w - L.right() - 88 * s, bottom - top};
    const float gap = 10 * s, ch = (R.h - (NB_CAMP_LEVELS - 1) * gap) / NB_CAMP_LEVELS;
    std::string hovered;
    for (int lv = 0; lv < NB_CAMP_LEVELS; lv++) {
        Box c{R.x, R.y + lv * (ch + gap), R.w, ch};
        const bool done = lv < st.camp_level, cur = lv == st.camp_level, locked = lv > st.camp_level;
        a.ui.panel(c, 16, cur ? with_alpha(mix(pal::panel, a.theme().accent, 0.12f), 0.95f) : pal::panel);
        if (cur) draw::round_frame(c, 16 * s, 2 * s, with_alpha(a.theme().accent, 0.8f));
        a.text.draw(Font::Black, 18 * s, trf("Niveau {}", lv + 1), {c.x + 22 * s, c.y + 9 * s}, locked ? pal::faint : pal::text);
        static const char* const SUBS[NB_CAMP_LEVELS] = {"tu joues les Blancs ; l'adversaire a 3 pi\xC3\xA8" "ces enferm\xC3\xA9" "es",
                                                         "tu joues les Blancs ; l'adversaire a 2 pi\xC3\xA8" "ces enferm\xC3\xA9" "es",
                                                         "tu joues les Blancs avec 1 point d'avance ; l'adversaire a 1 pi\xC3\xA8" "ce enferm\xC3\xA9" "e",
                                                         "tu joues les Noirs avec 3 points d'avance",
                                                         "tu joues les Noirs avec 1 point d'avance",
                                                         "tu joues les Noirs sans handicap"};
        const std::string sub = tr(SUBS[lv]);
        a.text.draw(Font::Regular, 14 * s, sub, {c.x + 120 * s, c.y + 12 * s}, locked ? pal::faint : pal::dim);
        a.text.draw(Font::Bold, 14 * s, done ? "Termin\xC3\xA9" : cur ? trf("{} / {}", st.camp_beaten.size(), ais.size()) : "\xC3\x80 venir",
                    {c.right() - 22 * s, c.y + 11 * s}, done ? pal::good : cur ? a.theme().accent : pal::faint, Align::Right);
        // the AIs in a row
        const int n = std::max<int>(1, int(ais.size()));
        const float cell = std::min(84 * s, (c.w - 40 * s) / n), ry = c.y + 34 * s, rh = c.bottom() - ry - 6 * s;
        const float r = std::min(cell * 0.42f, rh * 0.36f);
        for (int i = 0; i < int(ais.size()); i++) {
            const AiSpec* ai_ = ais[i];
            V2 pc{c.x + 20 * s + cell * (i + 0.5f), ry + rh * 0.55f};
            const bool beaten = done || (cur && a.camp_beaten(ai_->id)), target = cur && ai_ == next;
            Box hb{pc.x - cell / 2, ry, cell, rh};
            if (!a.ui.blocked && a.ui.hover(hb)) hovered = trf("{} \xE2\x80\xA2 Elo \xE2\x89\x88 {}", tr(ai_->name), ai_->elo) + (beaten ? tr(" \xE2\x80\xA2 battue") : "");
            if (target) {
                float p = 0.5f + 0.5f * float(std::sin(a.time * 4));
                draw::ring(pc, r * (1.25f + 0.08f * p), 3 * s, with_alpha(a.theme().accent, 0.5f + 0.5f * p));
            }
            // the AI as the current theme shows it (its set, its cast), in the colour it plays in this level
            const int ai_side = App::CAMP_LEVELS[lv].side == BLACK ? WHITE : BLACK;
            draw_piece(a.themed_sprite(ai_->id, ai_side), ai_side, pc, r, 0, a.time + i * 0.37, locked ? 0.3f : beaten ? 1.0f : 0.75f, false, "idle", -1);
            if (beaten) {   // a green tick at the bottom right
                V2 tc = pc + V2{r * 0.75f, r * 0.7f};
                draw::circle(tc, 9 * s, pal::good);
                draw_tick(tc, 6 * s, hex(0x0b1a10));
                // and over it the badge of the level, what the level wins (draw_camp_badge)
                draw_camp_badge(lv, {pc.x, ry + 3 * s}, 8.5f * s);
            }
        }
    }

    // The bottom bar: the next game, the reminder of the rules, start over.
    Box bar{60 * s, a.h - 112 * s, a.w - 120 * s, 84 * s};
    a.ui.panel(bar);
    if (!hovered.empty()) a.text.draw(Font::Bold, 16 * s, hovered, {bar.x + 24 * s, bar.y + 16 * s}, pal::text);
    else a.text.draw(Font::Regular, 15 * s, "2 s par coup pour l'IA, sans indice ni retour en arri\xC3\xA8re. Une partie perdue se rejoue.",
                     {bar.x + 24 * s, bar.y + 18 * s}, pal::dim);
    a.text.draw(Font::Regular, 14 * s, ais.empty() ? "Aucune IA disponible." : trf("{} IA \xC3\xA0 battre par niveau", ais.size()), {bar.x + 24 * s, bar.y + 46 * s}, pal::faint);
    const std::string play = next ? trf("Jouer contre {}", tr(next->name)) : std::string(tr(st.camp_level >= NB_CAMP_LEVELS ? "Campagne termin\xC3\xA9" "e !" : "Aucune IA disponible"));
    const float pw = std::max(260 * s, a.text.width(Font::Bold, 18 * s, play) + 60 * s);
    if (a.ui.button("camp_play", {bar.right() - 24 * s - pw, bar.y + 16 * s, pw, 52 * s}, play, Style::Primary, next != nullptr, 18) || (next && !a.camp_reset_open && a.in.key(SDLK_RETURN))) {
        a.ui.blocked = false;
        a.start_campaign_game();
        return;
    }
    const bool any = st.camp_level > 0 || !st.camp_beaten.empty() || st.camp_stars > 0;
    if (a.ui.button("camp_reset", {bar.right() - 48 * s - pw - 260 * s, bar.y + 16 * s, 260 * s, 52 * s}, "Recommencer la campagne", Style::Ghost, any, 16))
        a.camp_reset_open = true;
    a.ui.blocked = false;
    if (a.camp_reset_open) {   // the confirmation: everything is lost, the figurine takes back its plain look
        draw::rect({0, 0, float(a.w), float(a.h)}, hex(0x000000, 160));
        Box m{a.w * 0.5f - 300 * s, a.h * 0.5f - 120 * s, 600 * s, 240 * s};
        a.ui.panel(m, 20, hex(0x1a202b));
        a.text.draw(Font::Black, 24 * s, "Recommencer la campagne ?", {m.center().x, m.y + 28 * s}, pal::text, Align::Center);
        a.text.paragraph(Font::Regular, 16 * s, a.settings.thunder_won()   // the thunder armour is not the campaign's: it stays
                             ? "Toute la progression sera effac\xC3\xA9" "e : ta figurine perd ses \xC3\xA9toiles et la campagne reprend au niveau 1. Tu gardes l'armure du tonnerre."
                             : "Toute la progression sera effac\xC3\xA9" "e : ta figurine perd son armure et ses \xC3\xA9toiles, et la campagne reprend au niveau 1.",
                         {m.x + 36 * s, m.y + 76 * s, m.w - 72 * s, 80 * s}, pal::dim, 1.25f, Align::Center);
        if (a.ui.button("camp_no", {m.x + 36 * s, m.bottom() - 74 * s, 230 * s, 50 * s}, "Annuler", Style::Ghost, true, 17)) a.camp_reset_open = false;
        if (a.ui.button("camp_yes", {m.right() - 36 * s - 230 * s, m.bottom() - 74 * s, 230 * s, 50 * s}, "Recommencer", Style::Primary, true, 17)) {
            a.reset_campaign();
            a.camp_reset_open = false;
        }
    }
}

// ─── @@SCENE_PUZZLES ────────────────────────────────────────────────────────
// Plays a puzzle: a game from its position, the player against its AI, with
// its look; the introduction card first (scene_game shows it while
// game.intro is set), and at the end the goal is checked (draw_game_over).
// player_ai: an AI plays the player's side (the editor's "AI against AI" test).
// opponent_ai: another AI for the opponent (the editor's "AI against AI"); ignored
// with the target goals, which need the exact solver.
int level_medal(const App& a, const Level& l, int* hints_out) {
    int hints = 0;
    for (const auto& id : l.puzzles) {
        if (!a.solved(id)) return 0;
        const auto it = a.settings.puzzle_hints.find(id);
        if (it != a.settings.puzzle_hints.end()) hints += it->second;
    }
    if (hints_out) *hints_out = hints;
    if (l.puzzles.empty()) return 0;
    return hints == 0 ? 3 : 2 * hints <= int(l.puzzles.size()) ? 2 : 1;
}
void start_puzzle(App& a, const Puzzle& p, const std::string& level, int pos, bool from_editor, const std::string& player_ai, const std::string& opponent_ai) {
    if (const std::string problem = puzzle_problem(p); !problem.empty()) {   // a draft saved by the editor: not playable
        a.notify(tr("Ce puzzle est \xC3\xA0 corriger dans l'\xC3\xA9" "diteur : ") + tr(problem));
        return;
    }
    std::string who[2];
    // The target goals: the exact solver on both sides that an AI plays (puzzle_opponent).
    // Fewer than 4 pieces a side: the exact solver too (puzzle_full).
    who[p.human] = player_ai.empty() ? "human" : (p.goal == Puzzle::Points && puzzle_full(p) ? player_ai : "solver");
    who[1 - p.human] = p.goal == Puzzle::Points && puzzle_full(p) && !opponent_ai.empty() ? opponent_ai : puzzle_opponent(p);
    a.game.puzzle_mode = true;   // before launch: the look of the first frames
    a.game.campaign = false;
    a.game.puzzle = p;
    a.launch(puzzle_position(p), who[BLACK], who[WHITE], TIMES[p.time_index]);
    auto& g = a.game;
    g.puzzle_mode = true;
    g.puzzle = p;
    g.level = level;
    g.level_pos = pos;
    g.from_editor = from_editor;
    g.intro = true;
    g.intro_details = false;
    g.recorded = false;
    g.outcome_job.reset();
    g.streak = g.streak_from = g.settled = 0;
    g.short_of_targets = false;
    g.hint_job.reset();
    g.hint_on = false;
    g.replayed = !from_editor && a.solved(p.id);
    // the hints that count: those asked until the puzzle is first solved (a retry keeps them)
    if (const auto it = a.settings.hints_pending.find(p.id); it != a.settings.hints_pending.end() && !from_editor && !g.replayed) g.hints_used = it->second;
    else g.hints_used = 0;
    g.blocked_checked = 0;
    g.no_target_checked = 0;
    g.no_target_stop = false;
    g.board.flipped = p.human == WHITE;
}
// The sentence shown: hidden, the designer's own, or the automatic one.
std::string goal_text(const App& a, const Puzzle& p) {
    if (p.goal_hidden) return "";
    if (!p.goal_custom.empty()) return p.goal_custom;
    // The automatic one with the number of free squares at the end of its first
    // sentence: "Gagne avec les Noirs contre X (31 cases libres)."
    std::string t = auto_goal_text(a, p);
    const int free_sq = std::popcount(puzzle_position(p).free_squares());
    const size_t dot = t.find('.');
    const std::string count = strf(" (%d case%s libre%s)", free_sq, free_sq > 1 ? "s" : "", free_sq > 1 ? "s" : "");
    if (dot == std::string::npos) t += count;
    else t.insert(dot, count);
    // the walls, told (puzzle_walls)
    const TargetRules w = puzzle_walls(p);
    if (w.only[BLACK] | w.only[WHITE])
        t += " " + tr("Une cible cercl\xC3\xA9" "e de noir ou de blanc est \xC3\xA0 ce camp seul : un mur pour l'autre.");
    bool numbered = false;
    for (int s = 0; s < 64; s++) numbered |= w.order[s] != 0;
    if (numbered)
        t += " " + tr("Les cibles num\xC3\xA9rot\xC3\xA9" "es se prennent dans l'ordre : les suivantes sont des murs (cadenas).");
    return t;
}
// The goal said by the program, from the goal, the sides and the starting points.
std::string auto_goal_text(const App& a, const Puzzle& p) {
    const std::string opp = puzzle_opponent(p);
    const AiSpec* ai = a.ai(opp);
    std::string vs = ai ? tr(ai->name) : opp;
    if (p.goal == Puzzle::Collect)
        return p.margin == 0 ? strf("Prends au moins autant de cibles que %s avec les %s : une cible est \xC3\xA0 celui qui s'y pose le premier.", vs.c_str(), side_name(p.human))
             : p.margin == 1 ? strf("Prends plus de cibles que %s avec les %s : une cible est \xC3\xA0 celui qui s'y pose le premier.", vs.c_str(), side_name(p.human))
                             : strf("Prends au moins %d cibles de plus que %s avec les %s : une cible est \xC3\xA0 celui qui s'y pose le premier.", p.margin, vs.c_str(), side_name(p.human));
    if (p.goal == Puzzle::First)
        return strf("Pose-toi sur une cible avant %s, avec les %s.", vs.c_str(), side_name(p.human));
    if (p.goal == Puzzle::Keys) {   // who has key pieces, and the limit
        const KeyState k = puzzle_keys(p);
        const bool mine = k.pieces[p.human] != 0, theirs = k.pieces[1 - p.human] != 0;
        const std::string rule = tr("Un roi (couronne) qui ne peut plus bouger fait perdre son camp.");
        if (mine && !theirs)
            return strf("Avec les %s, tiens %d tour%s sans que %s enferme ton roi.", side_name(p.human), p.turns, p.turns > 1 ? "s" : "", vs.c_str()) + " " + rule;
        if (theirs && !mine)
            return strf("Avec les %s, enferme un roi de %s en %d tour%s au plus.", side_name(p.human), vs.c_str(), p.turns, p.turns > 1 ? "s" : "") + " " + rule;
        std::string t = strf("Avec les %s, enferme un roi de %s avant qu'il enferme un des tiens.", side_name(p.human), vs.c_str()) + " " + rule;
        if (p.turns > 0) t += " " + strf("Au bout de %d tour%s : match nul.", p.turns, p.turns > 1 ? "s" : "");
        return t;
    }
    if (p.goal == Puzzle::All) {   // the targets of nobody are told only when there are some
        const uint64_t nobody = p.targets & ~p.target_only[BLACK] & ~p.target_only[WHITE], mine = p.targets & p.target_only[p.human];
        if (!nobody) return strf("Prends toutes tes cibles avant %s, avec les %s.", vs.c_str(), side_name(p.human));
        if (!mine) return strf("Prends toutes les cibles avant %s, avec les %s : si l'adversaire en prend une, tu ne peux plus finir.", vs.c_str(), side_name(p.human));
        return strf("Prends toutes tes cibles avant %s, avec les %s : les tiennes et celles qui ne sont \xC3\xA0 personne (si l'adversaire en prend une, tu ne peux plus finir).", vs.c_str(), side_name(p.human));
    }
    // The opponent blocked from the start: the player plays alone, and the goal is a
    // number of moves (the lead asked for, minus the lead the bonuses already give).
    if (reachable_free(puzzle_position(p), 1 - p.human) == 0) {
        const int needed = p.margin - (p.bonus[p.human] - p.bonus[1 - p.human]);
        if (needed <= 0) return strf("L'adversaire est bloqu\xC3\xA9 : avec les %s, tu as d\xC3\xA9j\xC3\xA0 l'avance demand\xC3\xA9" "e.", side_name(p.human));
        return strf("L'adversaire est bloqu\xC3\xA9 : joue %d coup%s avec les %s.", needed, needed > 1 ? "s" : "", side_name(p.human));
    }
    std::string t = p.margin == 0 ? strf("Avec les %s contre %s, ne perds pas : l'\xC3\xA9galit\xC3\xA9 suffit.", side_name(p.human), vs.c_str())
                  : p.margin == 1 ? strf("Gagne avec les %s contre %s.", side_name(p.human), vs.c_str())
                                  : strf("Gagne avec les %s contre %s, avec au moins %d points d'avance.", side_name(p.human), vs.c_str(), p.margin);
    // The starting points, as a lead: what matters is the difference.
    const int mine = p.bonus[p.human], theirs = p.bonus[1 - p.human], lead = mine - theirs;
    if (lead > 0) t += " " + (lead == 1 ? std::string(tr("Tu pars avec 1 point d'avance.")) : strf("Tu pars avec %d points d'avance.", lead));
    else if (lead < 0) t += " " + (lead == -1 ? std::string(tr("L'adversaire part avec 1 point d'avance.")) : strf("L'adversaire part avec %d points d'avance.", -lead));
    else if (mine > 0) t += " " + strf("Chaque camp part avec %d point%s.", mine, mine > 1 ? "s" : "");
    return t;
}

// The window covered by a background image (cropped to keep its proportions),
// darkened a little so that the board and the panels stay readable.
// vignette: darken the edges (behind a board); off for a full-window picture.
void draw_image_background(App& a, const std::string& file, uint8_t dim, bool vignette, const Theme* theme) {
    SDL_Texture* tex = file.empty() ? nullptr : a.background(file);
    if (!tex) { draw_background(a, false, theme); return; }   // no picture: the scenery of the board's theme
    float tw, th;
    SDL_GetTextureSize(tex, &tw, &th);
    float k = std::max(a.w / tw, a.h / th);
    SDL_FRect dst{(a.w - tw * k) / 2, (a.h - th * k) / 2, tw * k, th * k};
    SDL_RenderTexture(a.renderer, tex, nullptr, &dst);
    draw::rect({0, 0, float(a.w), float(a.h)}, hex(0x000000, dim));
    if (vignette) draw::vignette({0, 0, float(a.w), float(a.h)}, a.s, 50);
}

// A small picture of a puzzle: its squares, holes and pieces, always on the
// light wooden board ("bois"), where the holes and pieces read best at this size.
void draw_mini_board(App& a, Box b, const Puzzle& p) {
    const Theme& t = a.theme_or("bois");
    draw::round_box(b.inset(-6 * a.s), 8 * a.s, t.frame_top, t.frame_bottom);
    SDL_FRect dst = b.frect();
    SDL_RenderTexture(a.renderer, a.board_textures.get(t, int(b.w)), nullptr, &dst);
    float q = b.w / 8;
    for (int sq = 0; sq < 64; sq++) {
        Box c{b.x + sq_file(sq) * q, b.y + (7 - sq_rank(sq)) * q, q, q};
        if (p.cells[sq] == '#') draw::round_box(c.inset(q * 0.08f), q * 0.2f, shade(t.hole, -0.3f), shade(t.hole, 0.12f));
        else if (p.cells[sq] == 'B') draw::circle_lit(c.center(), q * 0.38f, c.center() + V2{-q * 0.12f, -q * 0.14f}, hex(0x5b6170), hex(0x0a0c11));
        else if (p.cells[sq] == 'W') draw::circle_lit(c.center(), q * 0.38f, c.center() + V2{-q * 0.12f, -q * 0.14f}, hex(0xffffff), hex(0xb9bec8));
        else if (p.goal != Puzzle::Points && (p.targets >> sq & 1)) { draw::ring(c.center(), q * 0.3f, q * 0.1f, TARGET_RED); draw::circle(c.center(), q * 0.1f, TARGET_RED); }
    }
}

// "Tous les puzzles": the levels in their order, each with its puzzles in its order (a puzzle in
// several levels: its first place), then the puzzles of no level.
std::vector<std::string> all_puzzles_in_order(const App& a) {
    std::vector<std::string> ids;
    std::unordered_set<std::string> seen;
    auto add = [&](const std::string& id) {
        if (a.find_puzzle(id) && seen.insert(id).second) ids.push_back(id);
    };
    for (const Level& l : a.levels)
        for (const std::string& id : l.puzzles) add(id);
    for (const Puzzle& p : a.puzzles) add(p.id);
    return ids;
}

void scene_puzzles(App& a) {
    const float s = a.s;
    auto& st = a.puzzles_ui;
    draw_background(a);
    draw_title(a, "Puzzles", "Des positions \xC3\xA0 r\xC3\xA9soudre, regroup\xC3\xA9" "es en niveaux : chaque puzzle r\xC3\xA9ussi ouvre le suivant.");
    a.ui.blocked = !a.ui.focus.empty() && false;
    if (a.ui.focus.empty() && back_button(a)) {
        if (!st.open_level.empty()) st.open_level.clear();
        else { a.go(Scene::Menu); return; }
    }
    st.tab = 0;
    Box area{60 * s, 140 * s, a.w - 120 * s, a.h - 170 * s};

    if (st.tab == 0 && st.open_level.empty()) {
        // The levels, plus every puzzle in one list.
        std::vector<Level> shown = a.levels;
        Level all;
        all.id = "*";
        all.name = "Tous les puzzles";
        all.text = "Chaque puzzle de assets/puzzles, niveau par niveau, tous ouverts.";
        all.puzzles = all_puzzles_in_order(a);
        shown.push_back(all);
        const float cw = 360 * s, ch = 170 * s, gap = 24 * s;
        int cols = std::max(1, int((area.w + gap) / (cw + gap)));
        // many levels: the grid scrolls with the wheel (st.scroll, 0 when a level opens)
        const int rows = int((shown.size() + size_t(cols) - 1) / size_t(cols));
        const float max_scroll = std::max(0.0f, rows * (ch + gap) - gap + 8 * s - area.h);
        if (a.ui.hover(area)) st.scroll -= a.in.wheel * 60 * s;
        st.scroll = std::clamp(st.scroll, 0.0f, max_scroll);
        Box view{area.x - 8 * s, area.y - 8 * s, area.w + 16 * s, area.h + 8 * s};   // room for the lift on hover
        draw::clip(&view);
        for (size_t i = 0; i < shown.size(); i++) {
            const Level& l = shown[i];
            Box c{area.x + (i % cols) * (cw + gap), area.y + (i / cols) * (ch + gap) - st.scroll, cw, ch};
            // A level opens when the one before is finished ("Tous les puzzles": always).
            bool unlocked = l.id == "*" || i == 0;
            if (!unlocked) {
                unlocked = true;
                for (auto& id : shown[i - 1].puzzles) unlocked &= a.solved(id);
            }
            bool h = unlocked && a.ui.hover(c) && view.contains(a.in.mouse);
            if (h) a.ui.hovering = true;
            float k = a.ui.anim("lv" + l.id, h);
            Box cc{c.x, c.y - 4 * s * k, c.w, c.h};
            a.ui.panel(cc, 18);
            int done = 0;
            for (auto& id : l.puzzles) done += a.solved(id);
            a.text.draw(Font::Black, 22 * s, l.name, {cc.x + 22 * s, cc.y + 18 * s}, pal::text);
            if (l.id != "*") {   // the level's medal (@@MEDALS), with the hints it cost
                int hints = 0;
                if (const int m = level_medal(a, l, &hints)) {
                    draw_medal({cc.right() - 40 * s, cc.y + 52 * s}, 19 * s, m, 1, a.time);
                    a.text.draw(Font::Regular, 12 * s, hints == 0 ? tr("sans indice") : hints == 1 ? tr("1 indice") : trf("{} indices", hints),
                                {cc.right() - 40 * s, cc.y + 76 * s}, pal::dim, Align::Center);
                }
            }
            a.text.paragraph(Font::Regular, 14 * s, l.text, {cc.x + 22 * s, cc.y + 52 * s, cc.w - 44 * s, 50 * s}, pal::dim);
            a.text.draw(Font::Bold, 15 * s, strf("%zu puzzles \xE2\x80\xA2 %d r\xC3\xA9ussis", l.puzzles.size(), done), {cc.x + 22 * s, cc.bottom() - 52 * s}, a.theme().accent);
            Box bar{cc.x + 22 * s, cc.bottom() - 24 * s, cc.w - 44 * s, 8 * s};
            draw::round_box(bar, 4 * s, hex(0xffffff, 25));
            if (!l.puzzles.empty()) draw::round_box({bar.x, bar.y, bar.w * done / l.puzzles.size(), bar.h}, 4 * s, pal::good);
            if (!unlocked) {
                draw::round_box(cc, 18 * s, hex(0x000000, 130));
                a.text.draw(Font::Black, 17 * s, strf("verrouill\xC3\xA9 : termine \xC2\xAB %s \xC2\xBB", tr(shown[i - 1].name).c_str()), {cc.center().x, cc.center().y - 10 * s}, pal::dim, Align::Center);
            }
            if (h && a.in.released) { st.open_level = l.id; st.scroll = 0; }
        }
        draw::clip(nullptr);
        if (a.levels.empty())
            a.text.draw(Font::Regular, 16 * s, "Aucun niveau pour l'instant : cr\xC3\xA9" "es-en un dans l'\xC3\xA9" "diteur.", {area.x, area.bottom() - 30 * s}, pal::faint);
    } else if (st.tab == 0) {
        // The puzzles of one level.
        Level l;
        bool any_order = st.open_level == "*";
        if (any_order) { l.name = "Tous les puzzles"; l.puzzles = all_puzzles_in_order(a); }
        else for (auto& x : a.levels) if (x.id == st.open_level) l = x;
        a.text.draw(Font::Black, 24 * s, l.name, {area.x, area.y - 6 * s}, pal::text);
        const float cw = 230 * s, ch = 290 * s, gap = 22 * s;
        int cols = std::max(1, int((area.w + gap) / (cw + gap)));
        Box grid{area.x, area.y + 40 * s, area.w, area.h - 40 * s};
        // The scroll stops at the last row. In the Informatique room only, the page goes on far
        // below it (25 heights of the grid, some 300 notches of the wheel): at the very bottom,
        // a note for whoever scrolls that far.
        const bool den = a.theme().id == "informatique";
        const float content_h = float((l.puzzles.size() + cols - 1) / cols) * (ch + gap);
        const float far = 25 * grid.h, bottom = den ? content_h + far : std::max(0.0f, content_h - grid.h);
        if (a.ui.hover(grid)) st.scroll = std::clamp(st.scroll - a.in.wheel * 60 * s, 0.0f, bottom);
        draw::clip(&grid);
        if (const float y = grid.y + bottom + grid.h * 0.5f - st.scroll; den && y > grid.y - grid.h && y < grid.bottom() + grid.h) {
            // A terminal's look for the room of computers: the monospace font, phosphor green.
            const char* lines[4] = {"Coucou c'est Pascal,", "je me demandais si un jour quelqu'un viendrait",
                                    "me rendre visite dans ce recoin de l'application :-)",
                                    "C'est ma salle favorite, j'y suis tout le temps."};
            const float fs = 24 * s, lh = a.text.line_height(Font::Mono, fs) * 1.4f;
            float tw = 0;
            for (const char* t : lines) tw = std::max(tw, a.text.width(Font::Mono, fs, tr(t)));
            const Box screen{grid.center().x - tw * 0.5f - 40 * s, y - 2.0f * lh - 30 * s, tw + 80 * s, 4 * lh + 60 * s};   // a terminal's screen behind
            draw::round_box(screen.inset(-4 * s), 18 * s, hex(0x1d2a22, 235));
            draw::round_box(screen, 14 * s, hex(0x020805, 245));
            for (int i = 0; i < 4; i++)
                a.text.draw(Font::Mono, fs, tr(lines[i]), {grid.center().x, y + (i - 2.0f) * lh}, hex(0x5cff8a), Align::Center);
            if (std::fmod(a.time, 1.0) < 0.55) {   // the blinking cursor after the last line
                const float w = a.text.width(Font::Mono, fs, tr(lines[3]));
                draw::rect({grid.center().x + w * 0.5f + 6 * s, y + 1.0f * lh + fs * 0.1f, fs * 0.55f, fs}, hex(0x5cff8a));
            }
        }
        for (size_t i = 0; i < l.puzzles.size(); i++) {
            const Puzzle* p = a.find_puzzle(l.puzzles[i]);
            Box c{grid.x + (i % cols) * (cw + gap), grid.y + (i / cols) * (ch + gap) - st.scroll, cw, ch};
            bool unlocked = any_order || i == 0 || a.solved(l.puzzles[i - 1]);
            bool ok = p && a.solved(p->id);
            bool h = p && unlocked && a.ui.hover(c) && grid.contains(a.in.mouse);
            if (h) a.ui.hovering = true;
            float k = a.ui.anim("pz" + l.puzzles[i], h);
            a.ui.panel({c.x, c.y - 4 * s * k, c.w, c.h}, 16);
            if (!p) { a.text.draw(Font::Regular, 14 * s, tr("introuvable : ") + l.puzzles[i], {c.x + 16 * s, c.y + 20 * s}, pal::bad); continue; }
            Box mb{c.x + 25 * s, c.y + 22 * s - 4 * s * k, 180 * s, 180 * s};
            draw_mini_board(a, mb, *p);
            if (!unlocked) {
                draw::round_box(mb.inset(-6 * s), 8 * s, hex(0x000000, 150));
                a.text.draw(Font::Black, 18 * s, "verrouill\xC3\xA9", {mb.center().x, mb.center().y - 12 * s}, pal::dim, Align::Center);
            }
            a.text.draw(Font::Black, 15 * s, strf("%zu.", i + 1), {c.x + 16 * s, c.bottom() - 74 * s}, a.theme().accent);
            {   // the title on one line: smaller when long (17 → 13 px), cut with "…" past that
                const float max_w = c.right() - (ok ? 48 : 16) * s - (c.x + 44 * s);   // clear of the tick
                std::string name = tr(p->name);
                float fs = 17 * s;
                while (fs > 13 * s && a.text.width(Font::Bold, fs, name) > max_w) fs -= 0.5f * s;
                if (a.text.width(Font::Bold, fs, name) > max_w) {
                    while (!name.empty() && a.text.width(Font::Bold, fs, name + "\xE2\x80\xA6") > max_w) {
                        while (!name.empty() && (uint8_t(name.back()) & 0xC0) == 0x80) name.pop_back();   // a whole UTF-8 character
                        if (!name.empty()) name.pop_back();
                    }
                    name += "\xE2\x80\xA6";
                }
                a.text.draw(Font::Bold, fs, name, {c.x + 44 * s, c.bottom() - 76 * s + (17 * s - fs) * 0.6f}, pal::text);
            }
            a.text.draw(Font::Regular, 13 * s, ok ? "r\xC3\xA9ussi" : p->goal == Puzzle::First ? std::string("premi\xC3\xA8re cible") : p->goal == Puzzle::All ? std::string("toutes les cibles")
                                                    : p->goal == Puzzle::Keys ? std::string("rois")
                                                    : p->goal == Puzzle::Collect ? (p->margin > 1 ? strf("%d cibles de plus", p->margin) : std::string(p->margin == 1 ? "plus de cibles" : "autant de cibles"))
                                                    : (p->margin > 1 ? strf("gagner de %d+", p->margin) : std::string(p->margin == 1 ? "gagner" : "\xC3\xA9galit\xC3\xA9")),
                        {c.x + 44 * s, c.bottom() - 50 * s}, ok ? pal::good : pal::dim);
            if (ok) draw_emblem("check", {c.right() - 30 * s, c.bottom() - 56 * s}, 12 * s, pal::good);
            if (h && a.in.released) { draw::clip(nullptr); start_puzzle(a, *p, any_order ? "" : l.id, int(i), false); return; }
        }
        draw::clip(nullptr);
        if (l.puzzles.empty())
            a.text.draw(Font::Regular, 16 * s, "Ce niveau est vide : dans l'\xC3\xA9" "diteur, choisis-le dans \xC2\xAB Niveau \xC2\xBB d'un puzzle, ou glisses-y un puzzle de la liste.", {grid.x, grid.y}, pal::faint);
    }
}

// ─── @@SCENE_EDITOR ─────────────────────────────────────────────────────────
// One screen for everything: on the left the levels and their puzzles (open,
// add, duplicate, delete, reorder, create a level), in the middle the board
// and its brushes (click or drag), on the right the puzzle's settings and the
// two tests (me against the AI, AI against AI). Every change is saved when the
// puzzle is left or tested.
bool editor_save(App& a) {
    auto& ed = a.editor;
    // A new puzzle's file: <level>_1, <level>_2, … (puzzle_1, … out of a level); "Enregistrer" renames it.
    std::string base = "puzzle";
    for (auto& l : a.levels)
        if (l.id == ed.level && !slug(l.name).empty()) base = slug(l.name);
    if (!save_puzzle(ed.p, base)) { a.notify("Impossible d'enregistrer le puzzle."); return false; }
    ed.saved = puzzle_to_json(ed.p).dump();
    // A puzzle created in a level belongs to it.
    for (auto& l : a.levels)
        if (l.id == ed.level && std::find(l.puzzles.begin(), l.puzzles.end(), ed.p.id) == l.puzzles.end()) {
            l.puzzles.push_back(ed.p.id);
            save_level(l);
        }
    std::string keep_level = ed.level;
    a.reload_puzzles();
    ed.level = keep_level;
    return true;
}
bool editor_dirty(const App& a) { return puzzle_to_json(a.editor.p).dump() != a.editor.saved; }
// "Enregistrer" chose `target`. In assets/puzzles: the puzzle's file there, under that name
// (a new name renames the file, and the levels follow: the old id becomes the new one).
// Elsewhere: saved in place, and a copy of its file written to `target` (to keep or send;
// "Exporter" also brings the drawings, theme and image it uses).
void editor_save_as(App& a, fs::path target) {
    auto& ed = a.editor;
    if (target.extension() != ".json") target += ".json";
    std::error_code ec;
    const fs::path dir = g_paths.assets / "puzzles";
    const bool in_app = fs::equivalent(target.parent_path(), dir, ec);
    if (!in_app) {
        if (!editor_save(a)) return;
        if (write_file(target, puzzle_to_json(ed.p).dump(2))) a.notify(tr("Copie enregistr\xC3\xA9" "e : ") + target.string());
        else a.notify(tr("Impossible d'\xC3\xA9" "crire ") + target.string());
        return;
    }
    const std::string old_id = ed.p.id, new_id = target.stem().string();
    if (new_id.empty()) return;
    if (new_id != old_id) {
        // Replacing another puzzle's file (the browser asked first): it goes, so do its places in the levels.
        Puzzle moved = ed.p;
        moved.id = new_id;
        if (!save_puzzle(moved)) { a.notify("Impossible d'enregistrer le puzzle."); return; }
        if (!old_id.empty()) fs::remove(dir / (old_id + ".json"), ec);
        for (auto& l : a.levels) {
            bool changed = false;
            if (!old_id.empty())
                for (auto& id : l.puzzles)
                    if (id == old_id) { id = new_id; changed = true; }
            // One place per puzzle in a level (the replaced one may have been there too).
            std::vector<std::string> once;
            for (auto& id : l.puzzles)
                if (std::find(once.begin(), once.end(), id) == once.end()) once.push_back(id);
            if (once.size() != l.puzzles.size()) { l.puzzles = once; changed = true; }
            if (changed) save_level(l);
        }
        ed.p.id = new_id;
    }
    if (editor_save(a)) a.notify(tr("Enregistr\xC3\xA9 : assets/puzzles/") + ed.p.id + ".json");
}
void editor_open(App& a, const Puzzle& p, const std::string& level) {
    auto& ed = a.editor;
    if (ed.check && !ed.check->done) ed.check->signal(false);   // "Vérifier" was for the other puzzle
    if (editor_dirty(a) && !ed.p.id.empty()) editor_save(a);
    ed.p = p;
    ed.level = level;
    ed.saved = puzzle_to_json(p).dump();
    ed.confirm_delete = false;
    ed.move_from = -1;        // nothing held from the other puzzle
    ed.move_held = false;
    ed.help_before = p;       // the guide, if open, goes on with this one
    ed.help_ask = false;
}
// A new puzzle in `level`: the starting position, or a copy of `model` (its
// board, its settings and its look) under a new name.
void editor_new(App& a, const std::string& level, const Puzzle* model = nullptr) {
    auto& ed = a.editor;
    if (ed.check && !ed.check->done) ed.check->signal(false);
    if (editor_dirty(a) && !ed.p.id.empty()) editor_save(a);
    ed.p = model ? *model : Puzzle{};
    if (model) { ed.p.id.clear(); ed.p.name = model->name + tr(" (variante)"); }
    ed.level = level;
    editor_save(a);   // it appears at once in the list (and in its level)
    ed.confirm_delete = false;
    ed.help_before = ed.p;    // the guide, if open, goes on with this one
    ed.help_ask = false;
}

// The "new puzzle" dialog: the starting position, or any existing puzzle as a
// model (by level, then those in no level).
void editor_new_dialog(App& a) {
    const float s = a.s;
    auto& ed = a.editor;
    draw::rect({0, 0, float(a.w), float(a.h)}, hex(0x000000, 160));
    Box p{a.w * 0.5f - 380 * s, 70 * s, 760 * s, a.h - 140 * s};
    a.ui.panel(p, 22, hex(0x1a202b));
    a.text.draw(Font::Black, 24 * s, "Nouveau puzzle", {p.x + 28 * s, p.y + 22 * s}, pal::text);
    a.text.draw(Font::Regular, 15 * s, "Partir de la position de d\xC3\xA9part, ou d'une copie de n'importe quel puzzle (plateau, r\xC3\xA9glages, apparence).",
                {p.x + 28 * s, p.y + 60 * s}, pal::dim);
    // A puzzle received from someone (a file made by "Exporter"): the answer is handled by the editor (scene_editor).
    if (a.ui.button("nw_import", {p.right() - 380 * s, p.y + 18 * s, 220 * s, 42 * s}, "Importer un fichier\xE2\x80\xA6", Style::Normal)) {
        ed.choose_new = false;
        a.choose_puzzle_file(false);
        return;
    }
    if (a.ui.button("nw_close", {p.right() - 150 * s, p.y + 18 * s, 122 * s, 42 * s}, "Annuler", Style::Ghost) || a.in.key(SDLK_ESCAPE)) {
        ed.choose_new = false;
        a.in.eat(SDLK_ESCAPE);
        return;
    }
    Box list{p.x + 20 * s, p.y + 96 * s, p.w - 40 * s, p.h - 116 * s};
    if (a.ui.hover(list)) ed.new_scroll = std::max(0.0f, ed.new_scroll - a.in.wheel * 40 * s);
    float y = list.y - ed.new_scroll;
    const float rh = 54 * s;
    const Puzzle* chosen = nullptr;
    bool blank = false;
    draw::clip(&list);
    auto row = [&](const std::string& id, const std::string& title, const std::string& sub, const Puzzle* pz) {
        Box r{list.x, y, list.w, rh - 6 * s};
        bool h = a.ui.hover(r) && list.contains(a.in.mouse);
        if (h) a.ui.hovering = true;
        draw::round_box(r, 10 * s, with_alpha(hex(0xffffff), h ? 0.1f : 0.03f));
        // A small view of the board.
        Box mb{r.x + 8 * s, r.y + 4 * s, r.h - 8 * s, r.h - 8 * s};
        Puzzle start;
        const Puzzle& src = pz ? *pz : start;
        float q = mb.w / 8;
        draw::rect(mb, a.puzzle_theme(src).light);
        for (int sq = 0; sq < 64; sq++) {
            char c = src.cells[sq];
            V2 cc{mb.x + (sq % 8 + 0.5f) * q, mb.y + (7 - sq / 8 + 0.5f) * q};
            if (c == '#') draw::rect({cc.x - q / 2, cc.y - q / 2, q, q}, hex(0x101318));
            else if (c == 'B') draw::circle(cc, q * 0.4f, hex(0x222630));
            else if (c == 'W') draw::circle(cc, q * 0.4f, hex(0xf4f6fa));
        }
        a.text.draw(Font::Bold, 16 * s, title, {mb.right() + 14 * s, r.y + 7 * s}, pal::text);
        a.text.draw(Font::Regular, 13 * s, sub, {mb.right() + 14 * s, r.y + 27 * s}, pal::dim);
        if (h && a.in.released) { if (pz) chosen = pz; else blank = true; }
        y += rh;
        (void)id;
    };
    row("", "Position de d\xC3\xA9part", "le plateau du d\xC3\xA9" "but de partie", nullptr);
    std::set<std::string> seen;
    for (auto& l : a.levels) {
        a.text.draw(Font::Bold, 14 * s, l.name, {list.x + 4 * s, y + 10 * s}, a.theme().accent);
        y += 36 * s;
        for (auto& id : l.puzzles)
            if (const Puzzle* pz = a.find_puzzle(id)) { seen.insert(id); row(id, pz->name, pz->text.empty() ? id : pz->text, pz); }
    }
    bool header = false;
    for (auto& pz : a.puzzles) {
        if (seen.count(pz.id)) continue;
        if (!header) { a.text.draw(Font::Bold, 14 * s, "Hors niveau", {list.x + 4 * s, y + 10 * s}, pal::faint); y += 36 * s; header = true; }
        row(pz.id, pz.name, pz.text.empty() ? pz.id : pz.text, &pz);
    }
    draw::clip(nullptr);
    float content = y + ed.new_scroll - list.y;
    ed.new_scroll = std::clamp(ed.new_scroll, 0.0f, std::max(0.0f, content - list.h));
    if (chosen || blank) {
        Puzzle model = chosen ? *chosen : Puzzle{};
        ed.choose_new = false;
        editor_new(a, ed.new_level, chosen ? &model : nullptr);
        if (!ed.new_level.empty()) ed.open_levels.insert(ed.new_level);
        a.notify(chosen ? tr("Variante cr\xC3\xA9\xC3\xA9" "e : ") + ed.p.name : std::string("Nouveau puzzle cr\xC3\xA9\xC3\xA9 : peins le plateau."));
    }
}

// The app's file browser (App::FileBrowser): a modal window over any scene
// (drawn by SDL_AppIterate after the scene, which gets no input meanwhile).
// Left: shortcuts (home, Documents, Desktop, Downloads, and under WSL the
// Windows user folders); right: the folder's sub-folders, then its .json
// files. A click on a folder enters it; on a file selects it (open mode) or
// takes its name (save mode); a second click on the selected file opens it.
// Save mode: the name field, "Enregistrer" (asks before replacing a file).
void file_browser(App& a) {
    const float s = a.s;
    auto& b = a.browser;
    draw::rect({0, 0, float(a.w), float(a.h)}, hex(0x000000, 170));
    Box p{a.w * 0.5f - 470 * s, 60 * s, 940 * s, a.h - 120 * s};
    a.ui.panel(p, 22, hex(0x1a202b));
    a.text.draw(Font::Black, 24 * s, b.title, {p.x + 28 * s, p.y + 20 * s}, pal::text);
    auto close = [&] { if (b.remember) a.browser_last_dir = b.dir; b.open = false; };
    auto choose = [&](const fs::path& f) { a.push_file(b.purpose, f.string()); close(); };
    if (a.ui.button("fb_cancel", {p.right() - 150 * s, p.y + 16 * s, 122 * s, 42 * s}, "Annuler", Style::Ghost) ||
        (a.ui.focus.empty() && a.in.key(SDLK_ESCAPE))) {
        a.in.eat(SDLK_ESCAPE);
        close();
        return;
    }
    // The current folder, and "up".
    std::error_code ec;
    if (a.ui.button("fb_up", {p.x + 28 * s, p.y + 66 * s, 130 * s, 36 * s}, "\xE2\x86\x91 Parent", Style::Normal, b.dir.has_parent_path() && b.dir != b.dir.root_path(), 14)) {
        b.dir = b.dir.parent_path();
        b.scroll = 0;
    }
    std::string shown = b.dir.string();
    while (shown.size() > 4 && a.text.width(Font::Regular, 15 * s, shown) > p.w - 220 * s) shown = "\xE2\x80\xA6" + shown.substr(std::min<size_t>(shown.size(), 5));
    a.text.draw(Font::Regular, 15 * s, shown, {p.x + 172 * s, p.y + 74 * s}, pal::dim);

    // Shortcuts and the folder's content, read again when the folder changes or every 2 s.
    const bool reread = b.listed != b.dir || now_seconds() - b.listed_at > 2.0;
    std::vector<std::pair<std::string, fs::path>> places;
    if (!reread) places = b.places;
    else {
    auto place = [&](const std::string& n, const fs::path& d) { if (!d.empty() && fs::is_directory(d, ec)) places.push_back({n, d}); };
    if (const char* h = SDL_GetUserFolder(SDL_FOLDER_HOME)) place("Dossier personnel", h);
    if (const char* d = SDL_GetUserFolder(SDL_FOLDER_DOCUMENTS)) place("Documents", d);
    if (const char* d = SDL_GetUserFolder(SDL_FOLDER_DESKTOP)) place("Bureau", d);
    if (const char* d = SDL_GetUserFolder(SDL_FOLDER_DOWNLOADS)) place("T\xC3\xA9l\xC3\xA9" "chargements", d);
    if (fs::is_directory("/mnt/c/Users", ec))   // WSL: the Windows side
        for (auto& e : fs::directory_iterator("/mnt/c/Users", ec)) {
            const std::string u = e.path().filename().string();
            if (u == "Public" || u == "Default" || u == "All Users" || u == "Default User" || !e.is_directory(ec)) continue;
            for (auto [n, sub] : {std::pair<const char*, const char*>{"Documents", "Documents"}, {"Bureau", "Desktop"}, {"T\xC3\xA9l\xC3\xA9" "chargements", "Downloads"}})
                place(std::string("Windows : ") + n + " (" + u + ")", e.path() / sub);
        }
    if (b.exts[0] == ".json") place("Puzzles de l'app", g_paths.assets / "puzzles");
    b.places = places;
    }
    Box side{p.x + 20 * s, p.y + 116 * s, 250 * s, p.h - 136 * s - (b.save ? 70 * s : 60 * s)};
    float y = side.y;
    for (size_t i = 0; i < places.size(); i++) {
        Box r{side.x, y, side.w, 36 * s};
        const bool cur = places[i].second == b.dir;
        if (a.ui.button("fb_pl" + std::to_string(i), r, places[i].first, cur ? Style::Primary : Style::Ghost, true, 13)) { b.dir = places[i].second; b.scroll = 0; b.selected.clear(); }
        y += 40 * s;
        if (y > side.bottom() - 36 * s) break;
    }

    // The folder's content: sub-folders, then .json files (hidden ones left out), sorted.
    if (reread) {
    std::vector<fs::path> dirs, files;
    for (auto& e : fs::directory_iterator(b.dir, fs::directory_options::skip_permission_denied, ec)) {
        const std::string n = e.path().filename().string();
        if (n.empty() || n[0] == '.') continue;
        std::error_code e2;
        if (e.is_directory(e2)) dirs.push_back(e.path());
        else {
            std::string x = e.path().extension().string();
            for (auto& c : x) c = char(std::tolower(uint8_t(c)));
            if (std::find(b.exts.begin(), b.exts.end(), x) != b.exts.end()) files.push_back(e.path());
        }
    }
    auto by_name = [](const fs::path& x, const fs::path& y) {
        std::string u = x.filename().string(), v = y.filename().string();
        for (auto& c : u) c = char(std::tolower(uint8_t(c)));
        for (auto& c : v) c = char(std::tolower(uint8_t(c)));
        return u < v;
    };
    std::sort(dirs.begin(), dirs.end(), by_name);
    std::sort(files.begin(), files.end(), by_name);
    b.dirs = std::move(dirs);
    b.files = std::move(files);
    b.listed = b.dir;
    b.listed_at = now_seconds();
    }
    const auto& dirs = b.dirs;
    const auto& files = b.files;
    Box list{side.right() + 16 * s, side.y, p.right() - 20 * s - side.right() - 16 * s, side.h};
    draw::round_box(list, 10 * s, hex(0x0f141c, 200));
    if (a.ui.hover(list)) b.scroll = std::max(0.0f, b.scroll - a.in.wheel * 40 * s);
    const float rh = 34 * s;
    y = list.y + 6 * s - b.scroll;
    draw::clip(&list);
    fs::path enter;
    auto row = [&](const fs::path& f, bool is_dir) {
        Box r{list.x + 6 * s, y, list.w - 12 * s, rh - 4 * s};
        y += rh;
        if (r.bottom() < list.y || r.y > list.bottom()) return;
        const bool h = a.ui.hover(r) && list.contains(a.in.mouse);
        if (h) a.ui.hovering = true;
        const std::string n = f.filename().string();
        const bool sel = !is_dir && (b.save ? n == b.name : n == b.selected);
        draw::round_box(r, 8 * s, sel ? with_alpha(pal::accent, 0.35f) : with_alpha(hex(0xffffff), h ? 0.1f : 0.0f));
        // A folder: a small drawn folder; a file: a sheet.
        Box ic{r.x + 10 * s, r.y + 6 * s, 20 * s, 16 * s};
        if (is_dir) { draw::round_box({ic.x, ic.y - 3 * s, 9 * s, 5 * s}, 2 * s, hex(0xe0b050)); draw::round_box(ic, 3 * s, hex(0xe0b050)); }
        else draw::round_box({ic.x + 3 * s, ic.y - 3 * s, 14 * s, 20 * s}, 2 * s, hex(0xdfe4ee));
        a.text.draw(is_dir ? Font::Bold : Font::Regular, 15 * s, n, {r.x + 40 * s, r.y + 5 * s}, pal::text);
        if (h && a.in.released) {
            if (is_dir) enter = f;
            else if (b.save) { b.name = n; b.confirm_replace = false; }
            else if (b.selected == n) choose(f);
            else b.selected = n;
        }
    };
    for (auto& d : dirs) row(d, true);
    for (auto& f : files) { if (!b.open) break; row(f, false); }
    draw::clip(nullptr);
    if (!b.open) return;
    if (dirs.empty() && files.empty())
        a.text.draw(Font::Regular, 15 * s, b.save ? "Dossier vide" : "Rien \xC3\xA0 ouvrir ici", {list.x + 16 * s, list.y + 14 * s}, pal::faint);
    if (!enter.empty()) { b.dir = enter; b.scroll = 0; b.selected.clear(); }

    // The bottom row.
    Box bot{p.x + 20 * s, p.bottom() - (b.save ? 64 * s : 56 * s), p.w - 40 * s, 44 * s};
    if (b.save) {
        a.text.draw(Font::Bold, 15 * s, "Nom du fichier", {bot.x, bot.y + 12 * s}, pal::dim);
        if (a.ui.text_field("fb_name", {bot.x + 150 * s, bot.y, bot.w - 150 * s - 230 * s, 44 * s}, b.name, "puzzle" + b.exts[0], 16)) b.confirm_replace = false;
        std::string n = b.name;
        if (!n.empty() && fs::path(n).extension() != b.exts[0]) n += b.exts[0];
        const bool ok = !n.empty() && n.find('/') == std::string::npos && n.find('\\') == std::string::npos;
        const fs::path target = b.dir / n;
        const bool exists = ok && fs::exists(target, ec) && !(!b.own.empty() && fs::equivalent(target, b.own, ec));
        if (a.ui.button("fb_save", {bot.right() - 210 * s, bot.y, 210 * s, 44 * s}, b.confirm_replace ? "Remplacer ?" : "Enregistrer", Style::Primary, ok, 16) ||
            (ok && a.ui.focus.empty() && a.in.key(SDLK_RETURN))) {
            if (exists && !b.confirm_replace) b.confirm_replace = true;
            else choose(target);
        }
    } else {
        a.text.draw(Font::Regular, 14 * s, b.selected.empty() ? (b.purpose == "puzzle-import" ? "Choisis un puzzle (.json) ou un niveau (.zip) export\xC3\xA9" : "Choisis une image") : b.selected,
                    {bot.x, bot.y + 12 * s}, b.selected.empty() ? pal::faint : pal::text);
        if (a.ui.button("fb_open", {bot.right() - 210 * s, bot.y, 210 * s, 44 * s}, b.purpose == "puzzle-import" ? "Importer" : "Ouvrir", Style::Primary, !b.selected.empty(), 16) ||
            (!b.selected.empty() && a.in.key(SDLK_RETURN)))
            choose(b.dir / b.selected);
    }
}

// ─── The decoration window (@@SCENE_EDITOR) ─────────────────────────────────
// Every decoration as an animated picture in a grid, filtered by theme (the "theme"
// of its .json; the workshop's drawings under "Mes dessins"); hovering one shows it
// large below, a click takes it for the "Décor" brush. Escape or "Fermer" closes.
void decor_window(App& a) {
    const float s = a.s;
    auto& ed = a.editor;
    auto list = arts_of("decor");
    auto theme_of = [](const Art* d) { return d->theme.empty() ? std::string("Mes dessins") : d->theme; };
    std::vector<std::string> themes;
    for (Art* d : list)
        if (std::find(themes.begin(), themes.end(), theme_of(d)) == themes.end()) themes.push_back(theme_of(d));
    std::sort(themes.begin(), themes.end());
    draw::rect({0, 0, float(a.w), float(a.h)}, hex(0x000000, 170));
    Box p{a.w * 0.5f - 620 * s, 50 * s, 1240 * s, a.h - 100 * s};
    a.ui.panel(p, 22, hex(0x1a202b));
    a.text.draw(Font::Black, 26 * s, "Choisir un d\xC3\xA9" "cor", {p.x + 30 * s, p.y + 22 * s}, pal::text);
    if (a.ui.button("dw_close", {p.right() - 170 * s, p.y + 18 * s, 140 * s, 46 * s}, "Fermer", Style::Ghost) || a.in.key(SDLK_ESCAPE)) {
        a.in.eat(SDLK_ESCAPE);
        ed.choose_decor = false;
        return;
    }
    // the themes: "Tous" then each one, as chips over two lines at most
    float cx = p.x + 30 * s, cy = p.y + 80 * s;
    auto chip = [&](const std::string& label, const std::string& value) {
        const float w = a.text.width(Font::Bold, 14 * s, label) + 30 * s;
        if (cx + w > p.right() - 30 * s) { cx = p.x + 30 * s; cy += 40 * s; }
        if (a.ui.button("dw_t" + label, {cx, cy, w, 34 * s}, label, ed.decor_theme == value ? Style::Primary : Style::Ghost, true, 14)) {
            ed.decor_theme = value;
            ed.decor_scroll = 0;
        }
        cx += w + 8 * s;
    };
    chip("Tous", "");
    for (auto& t : themes) chip(t, t);
    // the grid
    Box grid{p.x + 24 * s, cy + 50 * s, p.w - 48 * s, p.bottom() - 150 * s - (cy + 50 * s)};
    const float cell = 148 * s;
    const int cols = std::max(1, int(grid.w / cell));
    if (a.ui.hover(grid)) ed.decor_scroll -= a.in.wheel * cell * 0.6f;
    float y = grid.y - ed.decor_scroll;
    Art* hovered = nullptr;
    std::string picked;
    draw::clip(&grid);
    int col = 0;
    for (Art* d : list) {
        if (!ed.decor_theme.empty() && theme_of(d) != ed.decor_theme) continue;
        Box c{grid.x + col * cell, y, cell - 10 * s, cell - 10 * s};
        const bool vis = c.bottom() > grid.y && c.y < grid.bottom();
        const bool h = vis && a.ui.hover(c) && grid.contains(a.in.mouse);
        if (h) { a.ui.hovering = true; hovered = d; }
        if (vis) {
            const float k = a.ui.anim("dw" + d->id, h);
            const bool cur = d->id == ed.decor_art;
            draw::round_box(c, 12 * s, with_alpha(cur ? a.theme().accent : hex(0xffffff), cur ? 0.22f : 0.04f + 0.08f * k));
            if (cur) draw::round_frame(c, 12 * s, 2 * s, a.theme().accent);
            const float pw = c.w - 30 * s;
            draw_art(*d, "idle", a.time, {c.center().x - pw / 2, c.y + 4 * s, pw, pw});
            a.text.draw(Font::Regular, 12 * s, d->name, {c.center().x, c.bottom() - 22 * s}, pal::dim, Align::Center);
            if (h && a.in.released) picked = d->id;
        }
        if (++col == cols) { col = 0; y += cell; }
    }
    if (col) y += cell;
    draw::clip(nullptr);
    ed.decor_scroll = std::clamp(ed.decor_scroll, 0.0f, std::max(0.0f, y + ed.decor_scroll - grid.y - grid.h));
    // the one under the mouse, large
    Box info{p.x + 24 * s, p.bottom() - 136 * s, p.w - 48 * s, 116 * s};
    draw::round_box(info, 14 * s, hex(0x0f141c, 200));
    if (hovered) {
        draw_art(*hovered, "idle", a.time, {info.x + 8 * s, info.y + 4 * s, info.h - 8 * s, info.h - 8 * s});
        a.text.draw(Font::Bold, 22 * s, hovered->name, {info.x + info.h + 20 * s, info.y + 30 * s}, pal::text);
        a.text.draw(Font::Regular, 15 * s, theme_of(hovered), {info.x + info.h + 20 * s, info.y + 64 * s}, pal::dim);
    } else {
        a.text.draw(Font::Regular, 16 * s, "Survole un d\xC3\xA9" "cor pour le voir en grand ; clique pour le choisir.", {info.x + 24 * s, info.y + 46 * s}, pal::dim);
    }
    if (!picked.empty()) {
        ed.decor_art = picked;
        ed.tool = 5;
        ed.choose_decor = false;
    }
}

// ─── The editor's guide (@@SCENE_EDITOR) ───────────────────────────────────
// A tour of the editor like "Apprendre à jouer": each step lights one part of the
// screen (the rest dimmed), explains it in a bubble, and some ask for a small action
// that the code checks (a brush chosen, a hole dug, a goal chosen, a target put). The editor
// stays usable under it: one learns by doing. "Aide" or F1 opens it, Escape closes it. The
// exercises change the open puzzle: when the guide closes, a card offers to put it back.
struct HelpStep {
    enum class Check { None, ToolBlack, NewHole, TabRules, TabLook, GoalAll, PutTarget, OwnTarget, Numbered, GoalKeys, Crown, Limit };
    const char* title;
    const char* text;
    const char* spot;    // EditorState::spots ("": the whole screen)
    const char* task;    // "": nothing to do
    Check check = Check::None;
    // What the lit part needs to be on screen, set when the step opens (−1: nothing to set).
    int tool = -1;       // the brush whose choices are in the second row (1: any of the first four)
    int tab = -1;        // the page of the right panel
};
const std::vector<HelpStep>& editor_help_steps() {
    using C = HelpStep::Check;
    static const std::vector<HelpStep> S = {
        {"Bienvenue dans l'\xC3\xA9" "diteur !",
         "Ici, tu cr\xC3\xA9" "es tes propres puzzles : une position, un objectif, un adversaire. Ce guide te montre chaque partie de l'\xC3\xA9" "cran, avec de petits exercices : l'\xC3\xA9" "diteur reste utilisable pendant le guide. Les exercices changent le puzzle ouvert ; \xC3\xA0 la fin, tu pourras garder ces changements ou remettre le puzzle comme avant.",
         "", "", C::None, -1, -1},
        {"Niveaux et puzzles",
         "\xC3\x80 gauche, tes niveaux et leurs puzzles. Clique sur un niveau pour le d\xC3\xA9plier, sur un puzzle pour l'ouvrir. \xC2\xAB + nouveau puzzle dans ce niveau\xE2\x80\xA6 \xC2\xBB en cr\xC3\xA9" "e un ; les puzzles qui ne sont dans aucun niveau sont rang\xC3\xA9s sous \xC2\xAB Hors niveau \xC2\xBB.",
         "tree", "", C::None, -1, -1},
        {"Ranger ses puzzles",
         "Fais glisser un puzzle pour le mettre dans un niveau, ou entre deux puzzles. Sur le puzzle ouvert, \xE2\x86\x91 \xE2\x86\x93 le d\xC3\xA9placent et \xC3\x97 le retire du niveau (il existe toujours). Maj + clic s\xC3\xA9lectionne plusieurs puzzles : la touche Suppr ou \xC2\xAB Supprimer (n) \xC2\xBB, en bas \xC3\xA0 droite, les supprime.",
         "tree", "", C::None, -1, -1},
        {"Le niveau s\xC3\xA9lectionn\xC3\xA9",
         "Son nom se modifie ici. Les fl\xC3\xA8" "ches \xE2\x86\x91 \xE2\x86\x93 sur sa ligne changent l'ordre dans lequel les niveaux se jouent. \xC2\xAB Supprimer le niveau \xC2\xBB ne supprime que le niveau : ses puzzles restent. \xC2\xAB + Nouveau niveau \xC2\xBB en cr\xC3\xA9" "e un.",
         "levelbox", "", C::None, -1, -1},
        {"Les pinceaux",
         "Ils peignent le plateau : Libre (une case vide), Trou, Noir et Blanc (les pi\xC3\xA8" "ces), Case (une case dessin\xC3\xA9" "e), D\xC3\xA9" "cor (un ornement), Cible (une case \xC3\xA0 prendre), Roi (une pi\xC3\xA8" "ce \xC3\xA0 prot\xC3\xA9ger ou \xC3\xA0 enfermer). Les touches 1 \xC3\xA0 8 les choisissent aussi.",
         "tools", "Choisis le pinceau Noir.", C::ToolBlack, -1, -1},
        {"Peindre le plateau",
         "Clique ou glisse sur le plateau pour peindre. Un clic sur ce que le pinceau pose d\xC3\xA9j\xC3\xA0 le retire, et le clic droit efface. Pour d\xC3\xA9placer quoi que ce soit (une pi\xC3\xA8" "ce, un trou, une cible, une case dessin\xC3\xA9" "e, un d\xC3\xA9" "cor), garde Maj enfonc\xC3\xA9" "e et fais-le glisser, ou Maj + clic dessus puis un clic sur sa nouvelle case, quel que soit le pinceau.",
         "board", "Reprends le pinceau Trou et creuse un trou.", C::NewHole, -1, -1},
        {"Les pi\xC3\xA8" "ces",
         "Chaque camp a au plus 4 pi\xC3\xA8" "ces. Avec moins de 4 pi\xC3\xA8" "ces dans un camp, l'adversaire doit \xC3\xAAtre le Solveur exact : inutile d'enfermer des pi\xC3\xA8" "ces pour les mettre hors jeu. Avec le pinceau Noir ou Blanc, un clic pose une pi\xC3\xA8" "ce et un second clic la retire. Pour en d\xC3\xA9placer une, Maj + glisser jusqu'\xC3\xA0 une autre case (ou Maj + clic dessus, puis un clic sur la case) ; sur une autre pi\xC3\xA8" "ce, les deux \xC3\xA9" "changent leur place.",
         "board", "", C::None, -1, -1},
        {"Partir vite",
         "Tout noircir remplit le plateau de trous : il ne reste qu'\xC3\xA0 sculpter les cases libres. Tout vider repart d'un plateau vide. D\xC3\xA9part remet la position de d\xC3\xA9part du jeu.",
         "row2", "", C::None, 1, -1},
        {"D\xC3\xA9" "corer le plateau",
         "Le pinceau Case change le dessin d'une case. Le pinceau D\xC3\xA9" "cor pose un ornement sur la grille, ou n'importe o\xC3\xB9 avec Ctrl ; son bouton, au-dessus du plateau, ouvre la fen\xC3\xAAtre des d\xC3\xA9" "cors, rang\xC3\xA9s par th\xC3\xA8me. Un double-clic sur un d\xC3\xA9" "cor le retire. Rien de tout cela ne change le jeu.",
         "mid", "", C::None, 5, -1},
        {"Titre et pr\xC3\xA9sentation",
         "Le titre du puzzle, une phrase d'introduction montr\xC3\xA9" "e avant de jouer, et la phrase d'objectif. Laiss\xC3\xA9" "e vide, celle-ci s'\xC3\xA9" "crit toute seule d'apr\xC3\xA8s les r\xC3\xA8gles ; \xC2\xAB Masquer \xC2\xBB la retire.",
         "title", "", C::None, -1, -1},
        {"L'apparence",
         "Le niveau du puzzle, son th\xC3\xA8me (plateau et pi\xC3\xA8" "ces), le style des trous, l'image de fond, et les pi\xC3\xA8" "ces de chaque camp.",
         "settings", "Ouvre l'onglet Pr\xC3\xA9sentation.", C::TabLook, -1, -1},
        {"Les r\xC3\xA8gles",
         "L'IA adverse, le camp du joueur, qui commence, l'objectif, le temps de r\xC3\xA9" "flexion de l'IA, et quand la partie s'arr\xC3\xAAte. Il y a trois sortes d'objectifs : aux points, avec des cibles, avec des rois. Les \xC3\xA9tapes suivantes les montrent une par une.",
         "settings", "Reviens \xC3\xA0 l'onglet R\xC3\xA8gles.", C::TabRules, -1, -1},
        {"Gagner aux points",
         "\xC3\x89galit\xC3\xA9 (ne pas perdre), Gagner, ou Gagner de 2 points et plus, jusqu'\xC3\xA0 50 : l'avance que le joueur doit avoir \xC3\xA0 la fin. Dessous, le bonus : les points que chaque camp a d\xC3\xA8s le d\xC3\xA9part. La molette sur un r\xC3\xA9glage fait d\xC3\xA9" "filer ses valeurs. C'est la seule sorte d'objectif o\xC3\xB9 tu choisis l'IA adverse : pour les autres, c'est toujours le Solveur exact, qui joue sans erreur.",
         "goal", "", C::None, -1, 0},
        {"Les objectifs \xC3\xA0 cibles",
         "Autant de cibles, Plus de cibles, 2 ou 3 cibles de plus : \xC3\xA0 la fin, on compte les cibles prises par chaque camp. Premi\xC3\xA8re cible : le premier camp qui se pose sur une cible gagne. Toutes les cibles : le premier camp qui a pris toutes les siennes gagne ; si personne n'y arrive, le puzzle est rat\xC3\xA9. Ces objectifs sont \xC3\xA0 la fin de la liste : depuis Gagner, la fl\xC3\xA8" "che \xE2\x80\xB9 y m\xC3\xA8ne vite.",
         "goal", "Choisis l'objectif Toutes les cibles.", C::GoalAll, -1, 0},
        {"Poser des cibles",
         "Le pinceau Cible pose une cible sur une case libre, ou sur un trou (le trou dispara\xC3\xAEt). Une pi\xC3\xA8" "ce prend la cible en se posant dessus : la traverser ne suffit pas. Un second clic ou un clic droit retire la cible.",
         "mid", "Prends le pinceau Cible et pose une cible.", C::PutTarget, -1, -1},
        {"\xC3\x80 qui est la cible ?",
         "\xC2\xAB Pour \xC2\xBB, au-dessus du plateau, dit \xC3\xA0 qui sera la cible que tu poses. Pour tous : elle est au premier qui s'y pose. Pour les Noirs ou les Blancs : elle ne compte que pour ce camp, et c'est un mur pour l'autre, qui ne peut ni s'y poser ni la traverser. Avec Toutes les cibles, un camp doit prendre les siennes et celles qui sont pour tous : si l'adversaire prend une de ces derni\xC3\xA8res, ce camp ne peut plus finir.",
         "mid", "Mets \xC2\xAB Pour \xC2\xBB sur Noirs, puis pose une cible.", C::OwnTarget, 6, -1},
        {"Des cibles dans l'ordre",
         "\xC2\xAB Ordre \xC2\xBB donne un num\xC3\xA9ro \xC3\xA0 la cible, de 1 \xC3\xA0 16. Chaque camp prend ses cibles num\xC3\xA9rot\xC3\xA9" "es dans l'ordre : pour lui, les suivantes sont des murs jusqu'\xC3\xA0 leur tour (un cadenas les montre). Le num\xC3\xA9ro avance tout seul \xC3\xA0 chaque cible pos\xC3\xA9" "e, et la molette sur une cible change le sien. Deux cibles de m\xC3\xAAme num\xC3\xA9ro se prennent dans l'ordre qu'on veut.",
         "mid", "Mets \xC2\xAB Ordre \xC2\xBB sur 1, puis pose deux cibles.", C::Numbered, 6, -1},
        {"Les rois",
         "Avec l'objectif Rois, certaines pi\xC3\xA8" "ces portent une couronne. Un camp dont un roi ne peut plus bouger perd aussit\xC3\xB4t ; si un coup en bloque un de chaque camp, celui qui l'a jou\xC3\xA9 gagne. Les points et les cibles ne comptent plus.",
         "goal", "Choisis l'objectif Rois.", C::GoalKeys, -1, 0},
        {"Couronner une pi\xC3\xA8" "ce",
         "Le pinceau Roi couronne une pi\xC3\xA8" "ce d'un clic ; un second clic retire la couronne. Tu peux couronner des pi\xC3\xA8" "ces d'un seul camp ou des deux, et plusieurs dans le m\xC3\xAAme camp : il suffit alors qu'une seule soit bloqu\xC3\xA9" "e pour perdre. La couronne suit la pi\xC3\xA8" "ce quand elle bouge.",
         "mid", "Prends le pinceau Roi et couronne une pi\xC3\xA8" "ce.", C::Crown, -1, -1},
        {"Tenir ou enfermer",
         "Sous l'objectif Rois, la limite est un nombre de tours. Des rois au joueur seulement : il doit tenir jusque-l\xC3\xA0. Des rois \xC3\xA0 l'IA seulement : il doit en enfermer un avant. Dans ces deux cas, la limite est obligatoire. Des rois des deux c\xC3\xB4t\xC3\xA9s : le premier camp bloqu\xC3\xA9 perd ; la limite est facultative, et l'atteindre donne un match nul, donc un puzzle rat\xC3\xA9. Pour un 4 contre 1, pose une seule pi\xC3\xA8" "ce dans un camp.",
         "goal", "Fixe une limite de tours.", C::Limit, -1, 0},
        {"Quand la partie s'arr\xC3\xAAte",
         "Si gagn\xC3\xA9 ou perdu d'avance : jouer jusqu'au bout, arr\xC3\xAAter aussit\xC3\xB4t, ou quelques coups apr\xC3\xA8s. Avec des cibles, \xC2\xAB perdu \xC2\xBB peut aussi se d\xC3\xA9" "cider quand il n'en reste plus assez, ou quand le joueur ne peut plus en prendre. Si bloqu\xC3\xA9 : continuer, ou arr\xC3\xAAter quand un camp ne peut plus bouger. Premi\xC3\xA8re cible, Toutes les cibles et Rois s'arr\xC3\xAAtent aussi d'eux-m\xC3\xAAmes sur le coup qui d\xC3\xA9" "cide.",
         "ends", "", C::None, -1, 0},
        {"Est-il jouable ?",
         "Sous le plateau, l'\xC3\xA9tat du puzzle : les pi\xC3\xA8" "ces, les cases libres, et en rouge ce qui manque pour qu'il soit jouable. \xC2\xAB pr\xC3\xAAt \xC3\xA0 jouer \xC2\xBB, en vert : tout est bon.",
         "status", "", C::None, -1, -1},
        {"V\xC3\xA9rifier",
         "V\xC3\xA9rifier lance le solveur exact, quel que soit l'objectif : il prouve que le puzzle est faisable avec le meilleur jeu, ou impossible. Sur un plateau encore tr\xC3\xA8s ouvert, il peut chercher longtemps : un second clic l'arr\xC3\xAAte. Le verdict s'affiche sous le plateau, avec la difficult\xC3\xA9 : sur la ligne la plus exigeante (l'adversaire choisit chaque fois la r\xC3\xA9ponse qui laisse le moins de bons coups), le nombre de bons coups sur les coups possibles \xC3\xA0 chaque tour, et les coups forc\xC3\xA9s, o\xC3\xB9 un seul coup gagne.",
         "row2", "", C::None, 1, -1},
        {"Tester",
         "\xC2\xAB Moi contre l'IA \xC2\xBB : tu joues le puzzle comme un joueur. \xC2\xAB IA contre IA \xC2\xBB : deux IA de ton choix le jouent, pour voir s'il est trop facile ou trop dur ; avec des cibles ou des rois, le solveur exact joue des deux c\xC3\xB4t\xC3\xA9s. Tester enregistre le puzzle.",
         "tests", "", C::None, -1, -1},
        {"Enregistrer et partager",
         "Enregistrer demande o\xC3\xB9 et sous quel nom (Ctrl + S enregistre sur place). Dupliquer fait une copie \xC3\xA0 modifier. Exporter fait un seul fichier, avec les dessins et le th\xC3\xA8me, \xC3\xA0 envoyer. Supprimer demande une confirmation. Le puzzle s'enregistre aussi quand tu en ouvres un autre ou que tu le testes. Pour envoyer un niveau entier, choisis-le \xC3\xA0 gauche puis \xC2\xAB Exporter le niveau \xC2\xBB : un fichier .zip \xC3\xA0 son nom, avec tous ses puzzles.",
         "files", "", C::None, -1, -1},
        {"Recevoir un puzzle",
         "\xC2\xAB Importer un fichier\xE2\x80\xA6 \xC2\xBB ouvre un puzzle re\xC3\xA7u, ou un niveau entier (.zip) ; tu peux aussi le faire glisser sur la fen\xC3\xAAtre.",
         "import", "", C::None, -1, -1},
        {"\xC3\x80 toi !",
         "Cr\xC3\xA9" "e un puzzle, v\xC3\xA9rifie-le, teste-le, puis range-le dans un niveau. Ce guide reste dans le bouton Aide.",
         "", "", C::None, -1, -1}};
    return S;
}

// What the step's exercise counts in the puzzle (its holes, its targets…): done when it grows.
int editor_help_count(const Puzzle& p, HelpStep::Check check) {
    using C = HelpStep::Check;
    switch (check) {
    case C::NewHole: return p.count('#');
    case C::PutTarget: return std::popcount(p.targets);
    case C::OwnTarget: return std::popcount(p.target_only[BLACK] | p.target_only[WHITE]);
    case C::Numbered: return int(std::count_if(p.target_order.begin(), p.target_order.end(), [](uint8_t n) { return n > 0; }));
    case C::Crown: return std::popcount(p.key_pieces);
    default: return 0;
    }
}

void editor_help_go(App& a, int k) {
    auto& ed = a.editor;
    const auto& S = editor_help_steps();
    ed.help = k;
    if (k < 0 || k >= int(S.size())) return;
    const HelpStep& st = S[k];
    ed.help_base = editor_help_count(ed.p, st.check);
    if (st.tool == 1 ? ed.tool > 3 : st.tool >= 0) ed.tool = st.tool;
    if (st.tab >= 0) ed.panel_tab = st.tab;
}
// Opened on a step: the puzzle is kept as it is now, to be put back at the end if wanted.
void editor_help_open(App& a, int k = 0) {
    a.editor.help_before = a.editor.p;
    a.editor.help_ask = false;
    editor_help_go(a, k);
}
// Closed: if the puzzle has changed since the guide was opened, a card asks what to do with it.
void editor_help_close(App& a) {
    auto& ed = a.editor;
    ed.help = -1;
    ed.help_card = {};
    Puzzle& before = ed.help_before;
    before.id = ed.p.id;   // saved meanwhile: a new puzzle has received its file's name
    if (before.theme.empty() && ed.p.theme == a.puzzle_theme(before).id) before.theme = ed.p.theme;   // (written by the page "Présentation", not a change)
    ed.help_ask = puzzle_to_json(before).dump() != puzzle_to_json(ed.p).dump();
}

bool editor_help_done(const App& a, const HelpStep& st) {
    const auto& ed = a.editor;
    using C = HelpStep::Check;
    const int more = editor_help_count(ed.p, st.check) - ed.help_base;
    switch (st.check) {
    case C::ToolBlack: return ed.tool == 2;
    case C::TabRules: return ed.panel_tab == 0;
    case C::TabLook: return ed.panel_tab == 1;
    case C::GoalAll: return ed.p.goal == Puzzle::All;
    case C::GoalKeys: return ed.p.goal == Puzzle::Keys;
    case C::Limit: return ed.p.goal == Puzzle::Keys && ed.p.turns > 0;
    case C::NewHole: case C::PutTarget: case C::OwnTarget: case C::Crown: return more >= 1;
    case C::Numbered: return more >= 2;
    default: return true;
    }
}

// The card shown when the guide closes on a changed puzzle: keep the changes, or not.
void editor_help_ask(App& a) {
    auto& ed = a.editor;
    const float s = a.s, cw = 480 * s;
    draw::rect({0, 0, float(a.w), float(a.h)}, hex(0x05070b, 150));
    const auto lines = a.text.wrap(Font::Regular, 16 * s, strf("\xC2\xAB %s \xC2\xBB a chang\xC3\xA9 depuis l'ouverture du guide.", tr(ed.p.name).c_str()), cw - 44 * s);
    const float ch = 142 * s + lines.size() * 23 * s;
    const Box card{(a.w - cw) * 0.5f, (a.h - ch) * 0.5f, cw, ch};
    a.ui.panel(card, 18, hex(0x1a202b));
    a.text.draw(Font::Black, 21 * s, "Garder les changements ?", {card.x + 22 * s, card.y + 20 * s}, pal::text);
    float y = card.y + 58 * s;
    for (auto& ln : lines) { a.text.draw(Font::Regular, 16 * s, ln, {card.x + 22 * s, y}, pal::dim); y += 23 * s; }
    const float bw = (cw - 3 * 18 * s) / 2;
    if (a.ui.button("help_undo", {card.x + 18 * s, card.bottom() - 62 * s, bw, 44 * s}, "Remettre comme avant", Style::Normal, true, 15)) {
        ed.p = ed.help_before;
        ed.help_ask = false;
    } else if (a.ui.button("help_keep", {card.right() - 18 * s - bw, card.bottom() - 62 * s, bw, 44 * s}, "Garder", Style::Primary, true, 15)) ed.help_ask = false;
}

// The guide, drawn over the editor: the lit part, the card with its bubble and buttons.
void editor_help(App& a) {
    auto& ed = a.editor;
    const float s = a.s;
    const auto& S = editor_help_steps();
    if (ed.help_ask) return editor_help_ask(a);
    if (ed.help < 0 || ed.help >= int(S.size())) { ed.help = -1; ed.help_card = {}; return; }
    const HelpStep& st = S[ed.help];
    const float pulse = 0.75f + 0.25f * float(std::sin(a.time * 4));
    // The dim, around the lit part (all of it when the step lights nothing).
    auto it = ed.spots.find(st.spot);
    const bool lit = *st.spot && it != ed.spots.end();
    const Rgba dim = hex(0x05070b, 150);
    if (lit) {
        const Box b = it->second.inset(-8 * s);
        draw::rect({0, 0, float(a.w), b.y}, dim);
        draw::rect({0, b.bottom(), float(a.w), float(a.h) - b.bottom()}, dim);
        draw::rect({0, b.y, b.x, b.h}, dim);
        draw::rect({b.right(), b.y, float(a.w) - b.right(), b.h}, dim);
        draw::round_frame(b, 12 * s, 3 * s, with_alpha(a.theme().accent, pulse));
    } else draw::rect({0, 0, float(a.w), float(a.h)}, dim);
    // The card: on the side away from the lit part, in the middle of the height.
    const float cw = 440 * s;
    const bool right = !lit || it->second.center().x < a.w * 0.5f;
    auto lines = a.text.wrap(Font::Regular, 16 * s, st.text, cw - 76 * s);
    const float bh = lines.size() * 23 * s + 26 * s;
    const float ch = 96 * s + bh + (*st.task ? 78 * s : 14 * s) + 66 * s;   // head, bubble, task, buttons
    Box card{right ? a.w - cw - 40 * s : 40 * s, std::max(110 * s, (a.h - ch) * 0.5f), cw, ch};
    if (!lit) card.x = (a.w - cw) * 0.5f;
    ed.help_card = card;
    a.ui.panel(card, 18, hex(0x1a202b));
    float y = card.y + 20 * s;
    draw_piece(a.themed_sprite("human"), BLACK, {card.x + 50 * s, y + 30 * s}, 30 * s, 0.3f, a.time, 1, true);
    a.text.draw(Font::Bold, 13 * s, trf("Aide \xC2\xB7 {} sur {}", ed.help + 1, S.size()), {card.x + 96 * s, y + 4 * s}, a.theme().accent);
    a.text.draw(Font::Black, 21 * s, st.title, {card.x + 96 * s, y + 24 * s}, pal::text);
    if (a.ui.button("help_x", {card.right() - 46 * s, card.y + 12 * s, 34 * s, 34 * s}, "\xC3\x97", Style::Ghost, true, 17)) return editor_help_close(a);
    y += 76 * s;
    Box bubble{card.x + 18 * s, y, cw - 36 * s, bh};
    draw::poly({V2{card.x + 40 * s, y + 1}, V2{card.x + 56 * s, y - 12 * s}, V2{card.x + 68 * s, y + 1}}, hex(0xf4efe6));
    draw::round_box(bubble, 14 * s, hex(0xf8f4ec), hex(0xebe4d6));
    float ly = bubble.y + 13 * s;
    for (auto& ln : lines) { a.text.draw(Font::Regular, 16 * s, ln, {bubble.x + 16 * s, ly}, hex(0x2a2218)); ly += 23 * s; }
    y = bubble.bottom() + 14 * s;
    const bool done = editor_help_done(a, st);
    if (*st.task) {
        a.text.draw(Font::Black, 14 * s, "\xC3\x80 TOI !", {card.x + 22 * s, y}, a.theme().accent);
        const Rgba tc = done ? pal::good : pal::text;
        if (done) draw_emblem("check", {card.x + 30 * s, y + 35 * s}, 8 * s, pal::good);
        a.text.draw(Font::Bold, 16 * s, st.task, {card.x + (done ? 46 : 22) * s, y + 25 * s}, tc);
    }
    const float bw = (cw - 3 * 18 * s) / 2;
    const bool last = ed.help + 1 >= int(S.size());
    if (a.ui.button("help_prev", {card.x + 18 * s, card.bottom() - 60 * s, bw, 44 * s}, "Pr\xC3\xA9" "c\xC3\xA9" "dent", Style::Ghost, ed.help > 0, 15)) editor_help_go(a, ed.help - 1);
    else if (a.ui.button("help_next", {card.right() - 18 * s - bw, card.bottom() - 60 * s, bw, 44 * s}, last ? "Terminer" : (*st.task && !done ? "Passer" : "Suivant"),
                         done || !*st.task ? Style::Primary : Style::Normal, true, 15) || (a.in.key(SDLK_RIGHT) && a.ui.focus.empty())) {
        if (last) editor_help_close(a);
        else editor_help_go(a, ed.help + 1);
    }
}

void scene_editor(App& a) {
    const float s = a.s;
    auto& ed = a.editor;
    Puzzle& p = ed.p;
    if (p.id.empty() && ed.saved.empty()) {   // first visit: the first puzzle of the first level, unfolded
        for (auto& l : a.levels)
            if (!l.puzzles.empty() && a.find_puzzle(l.puzzles.front())) {
                editor_open(a, *a.find_puzzle(l.puzzles.front()), l.id);
                ed.open_levels.insert(l.id);
                ed.level_selected = l.id;
                break;
            }
        if (ed.saved.empty() && !a.puzzles.empty()) editor_open(a, a.puzzles.front(), "");
    }
    const bool modal = a.picker.open || ed.choose_new || ed.choose_decor || a.browser.open;
    ed.spots.clear();
    if (ed.help_ask && a.in.key(SDLK_ESCAPE)) { a.in.eat(SDLK_ESCAPE); ed.help_ask = false; }   // the guide's last question: the changes kept
    if (ed.help >= 0 && a.in.key(SDLK_ESCAPE)) { a.in.eat(SDLK_ESCAPE); editor_help_close(a); }   // Escape closes the guide first
    if (!modal && !ed.help_ask && a.ui.focus.empty() && a.in.key(SDLK_F1)) {
        if (ed.help < 0) editor_help_open(a);
        else editor_help_close(a);
    }
    // The guide's card takes the clicks; its last question takes them everywhere.
    const bool over_help = !modal && (ed.help_ask || (ed.help >= 0 && ed.help_card.contains(a.in.mouse)));
    a.ui.blocked = ed.help_ask;
    draw_image_background(a, p.background, 120, true, &a.puzzle_theme(p));
    // Import, at the top (next to "Retour"): a puzzle or a level received from someone.
    if (!modal && a.ui.button("ed_import", {a.w - 440 * s, 40 * s, 220 * s, 50 * s}, "Importer un fichier\xE2\x80\xA6", Style::Normal, true, 15))
        a.choose_puzzle_file(false);
    ed.spots["import"] = {a.w - 440 * s, 40 * s, 220 * s, 50 * s};
    if (!modal && a.ui.button("ed_help", {a.w - 560 * s, 40 * s, 106 * s, 50 * s}, "Aide", ed.help >= 0 ? Style::Primary : Style::Normal, true, 15)) {
        if (ed.help < 0) editor_help_open(a);
        else editor_help_close(a);
    }
    a.text.draw_shadowed(Font::Title, 34 * s, "\xC3\x89" "diteur de puzzles", {40 * s, 24 * s}, pal::text, Align::Left, hex(0x000000, 120), 3 * s);
    a.ui.blocked = modal || over_help;
    if (!modal && !ed.marked.empty() && a.in.key(SDLK_ESCAPE)) {   // Escape first clears the selection
        a.in.eat(SDLK_ESCAPE);
        ed.marked.clear();
        ed.confirm_delete = false;
    }
    // Suppr: the selected puzzles' "Supprimer (n)", the same two steps (then "Confirmer ?").
    bool del_key = false;
    if (!modal && !ed.marked.empty() && a.ui.focus.empty() && a.in.key(SDLK_DELETE)) {
        a.in.eat(SDLK_DELETE);
        del_key = true;
    }
    if (!modal && a.ui.focus.empty() && back_button(a)) {
        if (editor_dirty(a)) editor_save(a);
        a.go(Scene::Menu);
        return;
    }
    if (a.ui.focus.empty() && !modal)
        for (int k = 0; k < 8; k++)
            if (a.in.key(SDLK_1 + k)) ed.tool = k;   // keys 1-8: the brushes

    const float margin = 26 * s, tree_w = 330 * s, panel_w = 440 * s, top = 100 * s;
    Box tree{margin, top, tree_w, a.h - top - margin};
    Box panel{a.w - margin - panel_w, top, panel_w, a.h - top - margin};
    Box mid{tree.right() + margin, top, panel.x - tree.right() - 2 * margin, a.h - top - margin};

    const float frame = 26 * s;
    float bavail_h = mid.h - 96 * s - 62 * s - 2 * frame;   // under the board: the status and the difficulty
    float B = std::floor(std::min(bavail_h, mid.w - 2 * frame) / 8) * 8;
    ed.board.area = {std::floor(mid.x + (mid.w - B) / 2), std::floor(mid.y + 96 * s + frame), B, B};

    // ── left: levels and puzzles ──
    const bool was_blocked = a.ui.blocked;
    if (ed.dragging) a.ui.blocked = true;   // while a puzzle is dragged, the rows' buttons and headers do not react
    a.ui.panel(tree);
    ed.spots["tree"] = tree;
    a.text.draw(Font::Black, 18 * s, "Niveaux et puzzles", {tree.x + 16 * s, tree.y + 14 * s}, pal::text);
    if (!ed.marked.empty())
        a.text.draw(Font::Bold, 12 * s, strf("%zu s\xC3\xA9lectionn\xC3\xA9%s \xC2\xB7 Suppr \xC2\xB7 \xC3\x89" "chap", ed.marked.size(), ed.marked.size() > 1 ? "s" : ""), {tree.right() - 14 * s, tree.y + 19 * s}, pal::bad, Align::Right);
    const bool shift = SDL_GetModState() & SDL_KMOD_SHIFT;   // shift + click: (un)select a puzzle in the list; shift + drag on the board: move a thing
    Box list{tree.x + 8 * s, tree.y + 48 * s, tree.w - 16 * s, tree.h - 168 * s};
    if (a.ui.hover(list)) ed.scroll = std::max(0.0f, ed.scroll - a.in.wheel * 40 * s);
    float y = list.y - ed.scroll;
    const float rh = 34 * s;
    std::string action, action_level, action_puzzle;   // done after the loop (the lists may change)
    int move_dir = 0;
    draw::clip(&list);
    // Drag and drop of the puzzles: where a dragged puzzle can land. A row: before
    // or after it (index), in its level; a level's header or its "+" row: at the
    // end of that level (index −1); "Hors niveau": out of the level it came from.
    struct DropSlot { Box box; std::string level; int index; };
    std::vector<DropSlot> slots;
    auto puzzle_row = [&](const std::string& pid, const std::string& lid, int idx, int count) {
        Box r{list.x + 18 * s, y, list.w - 18 * s, rh - 3 * s};
        const Puzzle* pz = a.find_puzzle(pid);
        bool cur = pid == p.id && lid == ed.level;
        bool h = a.ui.hover(r) && list.contains(a.in.mouse);
        if (h) a.ui.hovering = true;
        slots.push_back({r, lid, idx});
        const bool on_buttons = cur && !lid.empty() && a.in.mouse.x > r.right() - 96 * s;
        if (h && a.in.pressed && shift && !on_buttons) {   // (un)selected for deletion; the puzzle is not opened
            if (!ed.marked.erase(pid)) ed.marked.insert(pid);
            ed.confirm_delete = false;
            ed.confirm_level.clear();   // a level's deletion waiting for its second click is called off
        }
        // A press on the row (not on its buttons) may start a drag.
        else if (h && a.in.pressed && pz && !on_buttons) {
            ed.drag_pid = pid;
            ed.drag_level = lid;
            ed.drag_start = a.in.mouse;
            ed.dragging = false;
        }
        const bool dragged = ed.dragging && ed.drag_pid == pid && ed.drag_level == lid;
        if (dragged) draw::round_box(r, 7 * s, hex(0xffffff, 18));
        draw::round_box(r, 7 * s, with_alpha(cur ? a.theme().accent : hex(0xffffff), cur ? 0.3f : (h ? 0.08f : 0.0f)));
        if (ed.marked.count(pid)) {   // selected for deletion
            draw::round_box(r, 7 * s, with_alpha(pal::bad, 0.22f));
            draw::round_frame(r, 7 * s, 1.5f * s, pal::bad);
        }
        a.text.draw(cur ? Font::Bold : Font::Regular, 14 * s, pz ? pz->name : pid + tr(" (introuvable)"), {r.x + 10 * s, r.y + 8 * s}, pz ? (dragged ? pal::faint : pal::text) : pal::bad);
        if (cur && !lid.empty()) {
            // × : out of this level (the puzzle itself stays, in "Hors niveau" if no level has it).
            if (a.ui.button("mx" + pid, {r.right() - 92 * s, r.y + 2 * s, 28 * s, r.h - 4 * s}, "\xC3\x97", Style::Ghost, true, 15)) { action = "unlink"; action_level = lid; action_puzzle = pid; }
            if (idx > 0 && a.ui.button("mu" + pid, {r.right() - 62 * s, r.y + 2 * s, 28 * s, r.h - 4 * s}, "\xE2\x86\x91", Style::Ghost, true, 14)) { action = "move"; action_level = lid; action_puzzle = pid; move_dir = -1; }
            if (idx + 1 < count && a.ui.button("md" + pid, {r.right() - 32 * s, r.y + 2 * s, 28 * s, r.h - 4 * s}, "\xE2\x86\x93", Style::Ghost, true, 14)) { action = "move"; action_level = lid; action_puzzle = pid; move_dir = 1; }
        } else if (h && a.in.released && pz && !ed.dragging && !shift) { action = "open"; action_level = lid; action_puzzle = pid; }
        y += rh;
    };
    std::set<std::string> in_level;
    for (auto& l : a.levels) {
        Box hr{list.x, y, list.w, rh};
        bool open = ed.open_levels.count(l.id) > 0;
        bool sel = ed.level == l.id;
        bool h = a.ui.hover(hr) && list.contains(a.in.mouse);
        if (h) a.ui.hovering = true;
        draw::round_box(hr, 7 * s, with_alpha(hex(0xffffff), sel ? 0.12f : (h ? 0.06f : 0.03f)));
        slots.push_back({hr, l.id, -1});
        {   // a small triangle: pointing down when unfolded
            V2 c{hr.x + 15 * s, hr.center().y};
            float t = 5 * s;
            if (open) draw::poly({c + V2{-t, -t * 0.6f}, c + V2{t, -t * 0.6f}, c + V2{0, t * 0.8f}}, pal::dim);
            else draw::poly({c + V2{-t * 0.6f, -t}, c + V2{t * 0.8f, 0}, c + V2{-t * 0.6f, t}}, pal::dim);
        }
        a.text.draw(Font::Bold, 15 * s, strf("%s  (%zu)", tr(l.name).c_str(), l.puzzles.size()), {hr.x + 28 * s, hr.y + 8 * s}, pal::text);
        const int li = int(&l - &a.levels[0]);
        bool on_arrows = false;
        if (ed.level_selected == l.id) {   // the order of the levels: the order in which they are played
            Box up{hr.right() - 62 * s, hr.y + 3 * s, 28 * s, hr.h - 6 * s}, down{hr.right() - 32 * s, hr.y + 3 * s, 28 * s, hr.h - 6 * s};
            on_arrows = up.contains(a.in.mouse) || down.contains(a.in.mouse);
            if (a.ui.button("lu" + l.id, up, "\xE2\x86\x91", Style::Ghost, li > 0, 14)) { action = "lvmove"; action_level = l.id; move_dir = -1; }
            if (a.ui.button("ld" + l.id, down, "\xE2\x86\x93", Style::Ghost, li + 1 < int(a.levels.size()), 14)) { action = "lvmove"; action_level = l.id; move_dir = 1; }
        }
        if (h && a.in.released && !on_arrows) {
            if (open) ed.open_levels.erase(l.id);
            else ed.open_levels.insert(l.id);
            ed.level_selected = l.id;
        }
        y += rh;
        if (open) {
            for (size_t i = 0; i < l.puzzles.size(); i++) {
                in_level.insert(l.puzzles[i]);
                puzzle_row(l.puzzles[i], l.id, int(i), int(l.puzzles.size()));
            }
            Box add{list.x + 18 * s, y, list.w - 18 * s, rh - 4 * s};
            slots.push_back({add, l.id, -1});
            if (a.ui.button("addp" + l.id, add, "+ nouveau puzzle dans ce niveau\xE2\x80\xA6", Style::Ghost, true, 13)) { action = "new"; action_level = l.id; }
            y += rh;
            if (p.id.size() && std::find(l.puzzles.begin(), l.puzzles.end(), p.id) == l.puzzles.end()) {
                if (a.ui.button("addc" + l.id, {list.x + 18 * s, y, list.w - 18 * s, rh - 4 * s}, strf("+ ajouter \xC2\xAB %s \xC2\xBB", tr(p.name).c_str()), Style::Ghost, true, 13)) { action = "add"; action_level = l.id; }
                y += rh;
            }
        } else {
            for (auto& id : l.puzzles) in_level.insert(id);
        }
    }
    // Puzzles in no level.
    std::vector<std::string> loose;
    for (auto& pz : a.puzzles) if (!in_level.count(pz.id)) loose.push_back(pz.id);
    if (!loose.empty() || ed.dragging) {
        slots.push_back({{list.x, y, list.w, rh}, "", -1});
        a.text.draw(Font::Bold, 13 * s, "Hors niveau", {list.x + 6 * s, y + 10 * s}, pal::faint);
        y += rh;
        for (size_t i = 0; i < loose.size(); i++) puzzle_row(loose[i], "", int(i), int(loose.size()));
    }
    // The drag: started once the mouse has moved a few pixels, button held.
    if (!ed.drag_pid.empty()) {
        if (a.in.down && !ed.dragging && std::hypot(a.in.mouse.x - ed.drag_start.x, a.in.mouse.y - ed.drag_start.y) > 6 * s) ed.dragging = true;
        const DropSlot* target = nullptr;
        for (auto& sl : slots)
            if (a.in.mouse.y >= sl.box.y && a.in.mouse.y < sl.box.y + rh && list.contains(a.in.mouse)) target = &sl;
        int index = -1;   // where in the target level (−1: at its end)
        if (target && target->index >= 0 && !target->level.empty()) index = target->index + (a.in.mouse.y > target->box.center().y ? 1 : 0);
        if (ed.dragging && target) {   // where it would land: a line between two rows, or the level's header lit
            if (index >= 0) {
                const float ly = index > target->index ? target->box.bottom() + 1 * s : target->box.y - 2 * s;
                draw::round_box({target->box.x, ly - 1.5f * s, target->box.w, 3 * s}, 1.5f * s, a.theme().accent);
            } else draw::round_frame(target->box, 7 * s, 2 * s, a.theme().accent);
        }
        if (ed.dragging) {
            const Puzzle* dz = a.find_puzzle(ed.drag_pid);
            const std::string label = dz ? dz->name : ed.drag_pid;
            const float tw = a.text.width(Font::Bold, 14 * s, label);
            draw::round_box({a.in.mouse.x + 10 * s, a.in.mouse.y - 12 * s, tw + 20 * s, 26 * s}, 8 * s, with_alpha(a.theme().accent, 0.85f));
            a.text.draw(Font::Bold, 14 * s, label, {a.in.mouse.x + 20 * s, a.in.mouse.y - 8 * s}, hex(0x1a1206));
        }
        if (!a.in.down) {
            if (ed.dragging && target) { action = "drop"; action_puzzle = ed.drag_pid; action_level = target->level; move_dir = index; }
            ed.drag_pid.clear();
            ed.dragging = false;
        }
    }
    draw::clip(nullptr);
    a.ui.blocked = was_blocked;
    float content = y + ed.scroll - list.y;
    ed.scroll = std::clamp(ed.scroll, 0.0f, std::max(0.0f, content - list.h));
    // The selected level: its name, editable.
    Level* lsel = nullptr;
    for (auto& l : a.levels) if (l.id == ed.level_selected) lsel = &l;
    float by = tree.bottom() - 112 * s;
    ed.spots["levelbox"] = {tree.x, by - 22 * s, tree.w, tree.bottom() - by + 22 * s};
    if (lsel) {
        // Its deletion says what it deletes, and is off while puzzles are selected: their
        // "Supprimer (n)" is in the right panel (a level was deleted for them, 2026-12-03).
        const float dw = 148 * s;
        if (a.ui.text_field("lv_name", {tree.x + 12 * s, by, tree.w - 32 * s - dw, 40 * s}, lsel->name, "Nom du niveau")) save_level(*lsel);
        bool confirm = ed.confirm_level == lsel->id;
        if (a.ui.button("lv_del", {tree.right() - 12 * s - dw, by, dw, 40 * s}, confirm ? "Confirmer ?" : "Supprimer le niveau", Style::Danger, ed.marked.empty(), 13)) {
            if (confirm) { action = "dellevel"; action_level = lsel->id; }
            else ed.confirm_level = lsel->id;
        }
        if (confirm) a.text.draw(Font::Regular, 12 * s, "Le niveau dispara\xC3\xAEt, ses puzzles restent.", {tree.x + 14 * s, by - 18 * s}, pal::bad);
    } else {
        a.text.paragraph(Font::Regular, 13 * s, "Clique sur un niveau pour l'ouvrir, le renommer et le d\xC3\xA9placer (\xE2\x86\x91 \xE2\x86\x93 : l'ordre de jeu).", {tree.x + 16 * s, by + 4 * s, tree.w - 32 * s, 40 * s}, pal::faint);
    }
    const float lw = lsel ? (tree.w - 32 * s) / 2 : tree.w - 24 * s;
    if (a.ui.button("lv_new", {tree.x + 12 * s, tree.bottom() - 60 * s, lw, 48 * s}, "+ Nouveau niveau", Style::Normal, true, lsel ? 14 : 16)) action = "newlevel";
    // The selected level in one file, with its puzzles (level_export), to send.
    if (lsel && a.ui.button("lv_export", {tree.x + 20 * s + lw, tree.bottom() - 60 * s, lw, 48 * s}, "Exporter le niveau", Style::Normal, !lsel->puzzles.empty(), 14)) {
        action = "exportlevel";
        action_level = lsel->id;
    }

    // ── middle: brushes and board ──
    const char* names[8] = {"Libre", "Trou", "Noir", "Blanc", "Case", "D\xC3\xA9" "cor", "Cible", "Roi"};
    float tbw = (mid.w - 7 * 6 * s) / 8;
    for (int i = 0; i < 8; i++) {
        Box r{mid.x + i * (tbw + 6 * s), mid.y, tbw, 44 * s};
        if (a.ui.button("tool" + std::to_string(i), r, "", ed.tool == i ? Style::Primary : Style::Normal)) ed.tool = i;
        V2 ic{r.x + 20 * s, r.center().y};
        if (i == 0) draw::round_box({ic.x - 10 * s, ic.y - 10 * s, 20 * s, 20 * s}, 4 * s, a.puzzle_theme(p).light);
        else if (i == 1) draw::round_box({ic.x - 10 * s, ic.y - 10 * s, 20 * s, 20 * s}, 4 * s, hex(0x0d0f12));
        else if (i <= 3) draw::circle_lit(ic, 10 * s, ic + V2{-3 * s, -3 * s}, i == 2 ? hex(0x5b6170) : hex(0xffffff), i == 2 ? hex(0x0a0c11) : hex(0xb9bec8));
        else if (i == 6) {   // a target
            draw::ring(ic, 9 * s, 2.5f * s, TARGET_RED);
            draw::ring(ic, 5 * s, 2 * s, hex(0xffffff));
            draw::circle(ic, 2.5f * s, TARGET_RED);
        } else if (i == 7) draw_key_mark(ic, 10 * s, KEY_GOLD);   // a key piece's crown
        else {
            Art* ia = find_art(i == 4 ? ed.tile_art : ed.decor_art);
            Box ib{ic.x - 11 * s, ic.y - 11 * s, 22 * s, 22 * s};
            if (ia) draw_art(*ia, "idle", a.time, ib);
            else if (i == 4) draw::round_box(ib.inset(1 * s), 4 * s, a.puzzle_theme(p).light);   // the theme's square
            else draw::round_frame(ib, 4 * s, 1.5f * s, pal::dim);
        }
        // (the name's size: what fits beside the icon)
        const float fs = std::min(15 * s, 15 * s * (r.w - 42 * s) / std::max(1.0f, a.text.width(Font::Bold, 15 * s, names[i])));
        a.text.draw(Font::Bold, fs, names[i], {r.x + 38 * s, r.center().y - fs * 0.6f}, ed.tool == i ? hex(0x1a1206) : pal::text);
    }
    ed.spots["tools"] = {mid.x, mid.y, mid.w, 44 * s};
    // The second row: what the brush does.
    const std::vector<float> DECOR_SIZES = {0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 3.0f};
    Box row2{mid.x, mid.y + 50 * s, mid.w, 38 * s};
    // A dark backing: the row's labels and hints sit over the theme's background picture.
    draw::round_box({row2.x - 4 * s, row2.y - 3 * s, row2.w + 8 * s, row2.h + 6 * s}, 10 * s, hex(0x0d1118, 215));
    ed.spots["row2"] = row2;
    // A hint on two short lines, right of the row's choices.
    auto hint2 = [&](float x, const char* l1, const char* l2) {
        a.text.draw(Font::Regular, 12 * s, l1, {x, row2.y + 3 * s}, pal::dim);
        a.text.draw(Font::Regular, 12 * s, l2, {x, row2.y + 19 * s}, pal::dim);
    };
    if (ed.tool <= 3) {
        float bw2 = (row2.w - 18 * s) / 4;
        if (a.ui.button("ed_fill", {row2.x, row2.y, bw2, row2.h}, "Tout noircir", Style::Ghost, true, 14)) for (auto& c : p.cells) c = '#';   // pieces too: a blank board to carve
        if (a.ui.button("ed_clear", {row2.x + bw2 + 6 * s, row2.y, bw2, row2.h}, "Tout vider", Style::Ghost, true, 14)) {   // pieces and drawn squares too: the theme's empty board
            for (auto& c : p.cells) c = '.';
            p.tiles.clear();
        }
        if (a.ui.button("ed_start", {row2.x + 2 * (bw2 + 6 * s), row2.y, bw2, row2.h}, "D\xC3\xA9part", Style::Ghost, true, 14)) p.cells = Puzzle().cells;
        // Verify: prove the puzzle feasible or not (PuzzleCheck); a second click while it runs stops it,
        // and so does any change of the board (the proof was for the board before).
        if (ed.check && !ed.check->done && ed.check->key != puzzle_check_key(p)) ed.check->signal(false);
        const bool running = ed.check && !ed.check->done;
        if (a.ui.button("ed_verify", {row2.x + 3 * (bw2 + 6 * s), row2.y, bw2, row2.h}, running ? "Arr\xC3\xAAter" : "V\xC3\xA9rifier", Style::Normal,
                        running || puzzle_problem(p).empty(), 14)) {
            if (running) ed.check->signal(false);
            else ed.check = puzzle_check_start(p, a.time);
        }
    } else if (ed.tool == 4) {
        // The first choice, and the default, is the theme's own square: painting
        // with it removes the drawings, the square looks as the theme has it.
        {
            auto list = arts_of("tile");
            std::vector<std::string> nm{"Celle du th\xC3\xA8me"};
            int idx = 0;
            for (size_t i = 0; i < list.size(); i++) { nm.push_back(list[i]->name); if (list[i]->id == ed.tile_art) idx = int(i) + 1; }
            const int pick = a.ui.cycler("ed_tile", {row2.x, row2.y, row2.w * 0.5f, row2.h}, "Case", nm, idx, 14);
            ed.tile_art = pick == 0 ? std::string() : list[pick - 1]->id;
        }
        hint2(row2.x + row2.w * 0.53f, "re-clic ou", "clic droit : retirer");
        if (a.ui.button("ed_tiles_clear", {row2.right() - 120 * s, row2.y, 120 * s, row2.h}, "Tout effacer", Style::Ghost, !p.tiles.empty(), 13)) p.tiles.clear();
    } else if (ed.tool == 6) {
        // The brush: whose target it is (nobody: anyone's; a side's: a wall for the other) and its number
        // (each side takes its numbered targets in order; the next ones are walls until then).
        const int owner = a.ui.cycler("ed_towner", {row2.x, row2.y, row2.w * 0.31f, row2.h}, "Pour", {"tous", "Noirs", "Blancs"}, ed.target_owner, 14);
        if (owner != ed.target_owner && ed.target_order > 0) {   // numbering: the number after this owner's last
            int last = 0;
            for (int sq = 0; sq < 64; sq++) {
                const uint64_t bit = uint64_t(1) << sq;
                const int o = p.target_only[BLACK] & bit ? 1 : p.target_only[WHITE] & bit ? 2 : 0;
                if ((p.targets & bit) && o == owner) last = std::max(last, int(p.target_order[size_t(sq)]));
            }
            ed.target_order = std::min(MAX_TARGET_NUM, last + 1);
        }
        ed.target_owner = owner;
        std::vector<std::string> nums{"non"};
        for (int k = 1; k <= MAX_TARGET_NUM; k++) nums.push_back(std::to_string(k));
        ed.target_order = a.ui.cycler("ed_torder", {row2.x + row2.w * 0.32f, row2.y, row2.w * 0.29f, row2.h}, "Ordre", nums, ed.target_order, 14);
        if (p.goal == Puzzle::Points || p.goal == Puzzle::Keys) a.text.draw(Font::Regular, 12 * s, "sans effet avec cet objectif", {row2.x + row2.w * 0.63f, row2.y + 12 * s}, pal::faint);
        else hint2(row2.x + row2.w * 0.63f, "re-clic ou", "clic droit : retirer");
        if (a.ui.button("ed_targets_clear", {row2.right() - 120 * s, row2.y, 120 * s, row2.h}, "Tout retirer", Style::Ghost, p.targets != 0, 13)) p.targets = 0;
    } else if (ed.tool == 7) {
        // Key pieces: a click on a piece marks it, a second click unmarks it.
        if (p.goal != Puzzle::Keys) a.text.draw(Font::Regular, 12 * s, "sans effet sans l'objectif Rois", {row2.x, row2.y + 12 * s}, pal::faint);
        else hint2(row2.x, "clic sur une pi\xC3\xA8" "ce : roi (re-clic : retirer) ;",
                   "bloqu\xC3\xA9" "e, son camp perd");
        if (a.ui.button("ed_keys_clear", {row2.right() - 120 * s, row2.y, 120 * s, row2.h}, "Tout retirer", Style::Ghost, p.key_pieces != 0, 13)) p.key_pieces = 0;
    } else {
        {   // the decoration: a button with its picture and name, opening the decoration window
            const Box db{row2.x, row2.y, row2.w * 0.33f, row2.h};
            if (a.ui.button("ed_decor", db, "", Style::Normal)) { ed.choose_decor = true; ed.decor_scroll = 0; }
            Art* da = find_art(ed.decor_art);
            if (da) draw_art(*da, "idle", a.time, {db.x + 6 * s, db.y + 3 * s, db.h - 6 * s, db.h - 6 * s});
            a.text.draw(Font::Bold, 14 * s, da ? da->name : std::string("Choisir un d\xC3\xA9" "cor\xE2\x80\xA6"), {db.x + db.h + 6 * s, db.y + 10 * s}, pal::text);
        }
        std::vector<std::string> sz;
        for (float k : DECOR_SIZES) sz.push_back(strf("%g case%s", k, k > 1 ? "s" : ""));
        ed.decor_size = a.ui.cycler("ed_dsize", {row2.x + row2.w * 0.34f, row2.y, row2.w * 0.3f, row2.h}, "Taille", sz, ed.decor_size, 14);
        hint2(row2.x + row2.w * 0.655f, "double-clic ou", "clic droit : retirer");
        if (a.ui.button("ed_decor_clear", {row2.right() - 120 * s, row2.y, 120 * s, row2.h}, "Tout retirer", Style::Ghost, !p.decor.empty(), 13)) p.decor.clear();
    }
    ed.spots["board"] = ed.board.area.inset(-frame);
    ed.spots["mid"] = {mid.x, mid.y, mid.w, ed.board.area.bottom() + frame - mid.y};   // the brushes, their choices and the board
    // Painting: a press on the board starts it; while the button is held, the
    // brush paints every square the mouse passes over (pieces: on the press only).
    int hover_sq = modal || over_help ? -1 : ed.board.at(a.in.mouse);
    // The stroke's mode is decided on the press: the right button removes, and so
    // does a click on a square that already has what the brush puts there (a
    // hole with "Trou", the same drawing with "Case"): clicking twice undoes.
    auto stroke_mode = [&](int sq, bool right) {   // decided on the press
        ed.erasing = right;
        if (sq >= 0 && !right) {
            if (ed.tool == 1) ed.erasing = p.cells[sq] == '#';
            else if (ed.tool == 4) {
                auto it = p.tiles.find(sq);
                ed.erasing = ed.tile_art.empty() || (it != p.tiles.end() && it->second == ed.tile_art);   // the theme's square: always removes
            }
        }
    };
    // Moving, the same for everything and whatever the brush: Shift + left button pressed on
    // a thing, held, released where it goes; or Shift + click on it (released on its own
    // square), then a click where it goes (a right click puts it back). The thing grabbed is the one drawn on top: a
    // piece, a target, a decoration, a hole, a drawn square. Onto a square that has the same
    // kind of thing, the two swap places (two pieces, two targets, two drawn squares, a hole
    // and a piece); a target never goes under a piece, and one that a piece or a hole comes
    // to cover moves to the square they left. While the button is held, the board shows the
    // result as it would be.
    const float dq = ed.board.sq();
    const Box decor_zone = ed.board.area.inset(-frame - 10 * s);
    const V2 dm{(a.in.mouse.x - ed.board.area.x) / dq, (a.in.mouse.y - ed.board.area.y) / dq};   // the mouse, in squares
    int decor_hit = -1;   // the decoration under the mouse (the last drawn first)
    if (!modal && decor_zone.contains(a.in.mouse))
        for (int i = int(p.decor.size()) - 1; i >= 0 && decor_hit < 0; i--)
            if (std::abs(dm.x - p.decor[i].x) < p.decor[i].scale * 0.5f && std::abs(dm.y - p.decor[i].y) < p.decor[i].scale * 0.5f) decor_hit = i;
    auto move_square = [](Puzzle& q, int kind, int from, int to) {
        if (from == to) return;
        const uint64_t bf = uint64_t(1) << from, bt = uint64_t(1) << to;
        auto swap_targets = [&] {   // a target and its owner and number, from one square to the other
            auto swap_bit = [&](uint64_t& x) { const bool f = x & bf, g = x & bt; x = (x & ~(bf | bt)) | (f ? bt : 0) | (g ? bf : 0); };
            swap_bit(q.targets);
            swap_bit(q.target_only[BLACK]);
            swap_bit(q.target_only[WHITE]);
            std::swap(q.target_order[size_t(from)], q.target_order[size_t(to)]);
        };
        if (kind == 1) {   // a piece or a hole; onto a piece or a hole, they swap (nothing is lost)
            char& c = q.cells[size_t(from)];
            char& d = q.cells[size_t(to)];
            if (c == d) return;
            const char moved = c, there = d;
            d = moved;
            c = (there == 'B' || there == 'W' || there == '#') ? there : '.';
            {   // a key piece keeps its mark (two pieces swap theirs)
                const bool kf = q.key_pieces & bf, kt = q.key_pieces & bt;
                q.key_pieces = (q.key_pieces & ~(bf | bt)) | (kf ? bt : 0) | (kt && c != '.' ? bf : 0);
            }
            if ((q.targets & bt) && !(q.targets & bf) && c == '.') swap_targets();   // the covered target makes room
        } else if (kind == 2) {   // a target: onto a free square or a hole (which goes), or onto another target (they swap)
            char& d = q.cells[size_t(to)];
            if (d == 'B' || d == 'W') return;
            d = '.';
            swap_targets();
        } else if (kind == 3) {   // a drawn square
            auto f = q.tiles.find(from), g = q.tiles.find(to);
            std::string a_ = f != q.tiles.end() ? f->second : "", b_ = g != q.tiles.end() ? g->second : "";
            q.tiles.erase(from);
            q.tiles.erase(to);
            if (!a_.empty()) q.tiles[to] = a_;
            if (!b_.empty()) q.tiles[from] = b_;
        }
    };
    bool click = a.in.pressed && !shift;   // the press that paints
    if (ed.move_held && ed.move_from >= 0 && (a.in.pressed || a.in.rpressed)) {   // put down (or back)
        if (a.in.pressed && hover_sq >= 0) move_square(p, ed.move_kind, ed.move_from, hover_sq);
        ed.move_from = -1;
        ed.move_held = false;
        click = false;   // this click only puts down
    } else if (a.in.pressed && shift && !modal) {   // grabbing
        ed.painting = false;
        ed.move_from = -1;
        ed.move_held = false;
        const uint64_t bit = hover_sq >= 0 ? uint64_t(1) << hover_sq : 0;
        const char c = hover_sq >= 0 ? p.cells[size_t(hover_sq)] : '?';
        if (c == 'B' || c == 'W') ed.move_kind = 1, ed.move_from = hover_sq;
        else if (p.targets & bit) ed.move_kind = 2, ed.move_from = hover_sq;
        else if (decor_hit >= 0) ed.decor_drag = decor_hit;
        else if (c == '#') ed.move_kind = 1, ed.move_from = hover_sq;
        else if (hover_sq >= 0 && p.tiles.count(hover_sq)) ed.move_kind = 3, ed.move_from = hover_sq;
    } else if (click || a.in.rpressed) {
        ed.painting = hover_sq >= 0;
        stroke_mode(hover_sq, a.in.rpressed);
    }
    if (ed.move_from >= 0 && !ed.move_held && !a.in.down) {   // released: put down where the mouse is
        if (hover_sq == ed.move_from) ed.move_held = true;   // released on its own square: a Shift + click, held until the next click
        else {
            if (hover_sq >= 0) move_square(p, ed.move_kind, ed.move_from, hover_sq);
            ed.move_from = -1;
        }
    }
    if (!a.in.down && !a.in.rdown && !click) { ed.painting = false; ed.painted = -1; }
    if (ed.tool <= 3 && ed.painting && hover_sq >= 0 && hover_sq != ed.painted && (click || ed.tool <= 1 || ed.erasing)) {
        ed.painted = hover_sq;
        const char want = ed.erasing ? '.' : ed.tool == 0 ? '.' : ed.tool == 1 ? '#' : ed.tool == 2 ? 'B' : 'W';   // removing = back to a free square
        char& c = p.cells[hover_sq];
        if ((want == 'B' || want == 'W') && c != want && p.count(want) >= 4)
            a.notify(strf("D\xC3\xA9j\xC3\xA0 4 pi\xC3\xA8" "ces %s : retires-en une d'abord, d'un clic dessus.", tr(want == 'B' ? "noires" : "blanches").c_str()));
        else if (click && (want == 'B' || want == 'W') && c == want) c = '.';   // a click on a piece removes it
        else c = want;
        if (ed.tool == 0 || ed.erasing) p.tiles.erase(hover_sq);   // "Libre" and removing: the theme's own square again
    }
    if (ed.tool == 4 && ed.painting && hover_sq >= 0) {   // special squares: painted, or removed (back to the theme's square)
        if (ed.erasing) p.tiles.erase(hover_sq);
        else if (!ed.tile_art.empty()) p.tiles[hover_sq] = ed.tile_art;
    }
    if (ed.tool == 6 && ed.painting && hover_sq >= 0 && hover_sq != ed.painted) {   // targets: put, or removed by a stroke started on one
        ed.painted = hover_sq;
        const uint64_t bit = uint64_t(1) << hover_sq;
        // A click on a target just like the brush's (same owner, same number) removes it; on another
        // target, it takes the brush's owner and number (a target renumbered). Numbering (the
        // brush's number goes up at each target put): a numbered target removed (that click, or
        // the right button) gives the brush its number back, the next one put takes it again.
        const int owner = p.target_only[BLACK] & bit ? 1 : p.target_only[WHITE] & bit ? 2 : 0;
        const int num = p.target_order[size_t(hover_sq)];
        if (click && (p.targets & bit) && owner == ed.target_owner && num == ed.target_order) ed.erasing = true;
        if (ed.erasing && (p.targets & bit) && num > 0 && (click || a.in.rpressed)) ed.target_order = num;
        if (ed.erasing) p.targets &= ~bit;
        else if (p.cells[hover_sq] == '.' || p.cells[hover_sq] == '#') {   // on a hole: the hole goes, the square becomes free
            p.cells[hover_sq] = '.';
            p.targets |= bit;
            p.target_only[BLACK] = (p.target_only[BLACK] & ~bit) | (ed.target_owner == 1 ? bit : 0);
            p.target_only[WHITE] = (p.target_only[WHITE] & ~bit) | (ed.target_owner == 2 ? bit : 0);
            p.target_order[size_t(hover_sq)] = uint8_t(ed.target_order);
            if (ed.target_order > 0) ed.target_order = std::min(MAX_TARGET_NUM, ed.target_order + 1);   // numbering: the next target gets the next number
        }
    }
    // The wheel over a target (any brush): its number, 0 (none), 1 … MAX_TARGET_NUM, round (up: the next one).
    if (hover_sq >= 0 && (p.targets >> hover_sq & 1) && a.in.wheel != 0 && !a.ui.blocked) {
        uint8_t& n = p.target_order[size_t(hover_sq)];
        n = uint8_t((n + (a.in.wheel > 0 ? 1 : MAX_TARGET_NUM)) % (MAX_TARGET_NUM + 1));
        a.in.wheel = 0;
    }
    if (ed.tool == 7 && click && hover_sq >= 0 && (p.cells[hover_sq] == 'B' || p.cells[hover_sq] == 'W'))   // key pieces: marked or unmarked
        p.key_pieces ^= uint64_t(1) << hover_sq;
    {   // a key piece is a piece: a square left empty loses its mark
        uint64_t pieces = 0;
        for (int sq = 0; sq < 64; sq++) if (p.cells[sq] == 'B' || p.cells[sq] == 'W') pieces |= uint64_t(1) << sq;
        p.key_pieces &= pieces;
    }
    {   // a target lives on a free square only: covered by a hole or a piece, it goes
        uint64_t free = 0;
        for (int sq = 0; sq < 64; sq++) if (p.cells[sq] == '.') free |= uint64_t(1) << sq;
        p.targets &= free;
        for (int side : {BLACK, WHITE}) p.target_only[size_t(side)] &= p.targets;   // a removed target loses its owner and number
        for (int sq = 0; sq < 64; sq++)
            if (!(p.targets >> sq & 1)) p.target_order[size_t(sq)] = 0;
    }
    if (click && !a.in.down) { ed.painting = false; ed.painted = -1; }   // the delayed click paints once
    {   // decorations: anywhere on the board or around it
        // Put down centred on the grid: a decoration of an even number of squares (2) on the
        // nearest corner, so that it covers whole squares; any other size on the centre of
        // its square. Ctrl held: anywhere.
        const bool free_place = SDL_GetModState() & (SDL_KMOD_CTRL | SDL_KMOD_GUI);
        auto snap = [&](float v, float size) {
            if (free_place) return v;
            const bool even = size >= 1.5f && std::abs(size - std::round(size)) < 0.01f && int(std::round(size)) % 2 == 0;
            return even ? std::round(v) : std::floor(v) + 0.5f;
        };
        if (ed.tool == 5 && !modal && decor_zone.contains(a.in.mouse)) {   // the "Décor" brush
            a.ui.hovering = true;
            // Removing: right click, or a second click on the same decoration within 0.4 s.
            const bool second = click && decor_hit >= 0 && decor_hit == ed.decor_click && a.time - ed.decor_click_time < 0.4;
            if ((a.in.rpressed || second) && decor_hit >= 0) {
                p.decor.erase(p.decor.begin() + decor_hit);
                ed.decor_drag = ed.decor_click = -1;
            } else if (click) {   // on a decoration: it is taken (as with Shift); elsewhere a new one is put
                if (decor_hit >= 0) ed.decor_drag = decor_hit;
                else if (!ed.decor_art.empty()) {
                    const float sz = DECOR_SIZES[ed.decor_size];
                    p.decor.push_back({ed.decor_art, snap(dm.x, sz), snap(dm.y, sz), sz});
                    ed.decor_drag = int(p.decor.size()) - 1;
                }
                ed.decor_click = ed.decor_drag;
                ed.decor_click_time = a.time;
            }
        }
        if (ed.decor_drag >= 0 && ed.decor_drag < int(p.decor.size()) && a.in.down) {
            a.ui.hovering = true;
            const float sz = p.decor[ed.decor_drag].scale;
            p.decor[ed.decor_drag].x = std::clamp(snap(dm.x, sz), -1.0f, 9.0f);
            p.decor[ed.decor_drag].y = std::clamp(snap(dm.y, sz), -1.0f, 9.0f);
        }
        if (!a.in.down) ed.decor_drag = -1;
    }
    if (hover_sq >= 0) a.ui.hovering = true;
    // While a thing is held (Shift), the board shows the puzzle with it put down under the mouse.
    Puzzle moved_view;
    const Puzzle* view = &p;
    if (ed.move_from >= 0 && hover_sq >= 0 && hover_sq != ed.move_from) {
        moved_view = p;
        move_square(moved_view, ed.move_kind, ed.move_from, hover_sq);
        view = &moved_view;
    }
    Yolah shown;
    {
        const Puzzle& p = *view;
        uint64_t b = 0, w = 0, e = 0;
        for (int sq = 0; sq < 64; sq++) {
            uint64_t bit = uint64_t(1) << sq;
            if (p.cells[sq] == 'B') b |= bit;
            else if (p.cells[sq] == 'W') w |= bit;
            else if (p.cells[sq] == '#') e |= bit;
        }
        shown.set_state(b, w, e, 0, 0, p.to_move == BLACK ? 0 : 1);
    }
    ed.board.flipped = false;
    const AiSpec* opp = a.ai(puzzle_opponent(p));
    // The sprite of each side: the puzzle's, or the first unit of the set of its board.
    const SpriteDef& sb = !p.sprite_black.empty() ? a.sprite(p.sprite_black)
                                                  : *a.board_units(a.puzzle_theme(p), BLACK, p.human == BLACK ? "human" : (opp ? opp->id : "dev")).front();
    const SpriteDef& sw = !p.sprite_white.empty() ? a.sprite(p.sprite_white)
                                                  : *a.board_units(a.puzzle_theme(p), WHITE, p.human == WHITE ? "human" : (opp ? opp->id : "dev")).front();
    BoardView::Look look;
    a.set_look(look, a.puzzle_theme(p), p.human == BLACK ? "human" : (opp ? opp->id : "dev"),
               p.human == WHITE ? "human" : (opp ? opp->id : "dev"), p.sprite_black, p.sprite_white);
    look.hole_style = p.hole_style;
    look.tiles = &view->tiles;
    look.decor = &p.decor;
    const KeyState shown_keys = [&] {   // the key pieces shown: those of the goal, or all marked while the "Clé" brush is in hand
        Puzzle v = *view;
        v.goal = Puzzle::Keys;
        return p.goal == Puzzle::Keys || ed.tool == 7 ? puzzle_keys(v) : KeyState{};
    }();
    look.under_pieces = [&] {
        draw_targets(ed.board, *view, shown, nullptr, false, ed.tool == 6);
        draw_keys(ed.board, shown_keys, shown, false);
    };
    ed.board.draw(a.text, a.board_textures, a.puzzle_theme(p), shown, look, a.time, s);
    draw_keys(ed.board, shown_keys, shown, true);
    if (hover_sq >= 0 && (ed.tool <= 4 || ed.tool >= 6)) draw::round_frame(ed.board.square(hover_sq).inset(2 * s), 6 * s, 3 * s, hex(0xffd36b, 220));
    if (ed.move_from >= 0) {   // the square it was taken from, and where it would go
        draw::round_frame(ed.board.square(ed.move_from).inset(2 * s), 6 * s, 2.5f * s, hex(0x5ee7ff, 230));
        if (hover_sq >= 0 && hover_sq != ed.move_from) draw::round_frame(ed.board.square(hover_sq).inset(2 * s), 6 * s, 3 * s, hex(0x5ee7ff, 230));
    }
    if (ed.tool == 5 || ed.decor_drag >= 0)   // the decorations' boxes
        for (size_t i = 0; i < p.decor.size(); i++) {
            const float q = ed.board.sq(), w2 = p.decor[i].scale * q;
            Box db{ed.board.area.x + p.decor[i].x * q - w2 / 2, ed.board.area.y + p.decor[i].y * q - w2 / 2, w2, w2};
            draw::round_frame(db, 4 * s, int(i) == ed.decor_drag ? 2.5f * s : 1.2f * s, hex(0x5ee7ff, int(i) == ed.decor_drag ? 230 : 120));
        }
    std::string problem = puzzle_problem(p);
    std::string status = strf("Noirs %d/4 \xE2\x80\xA2 Blancs %d/4 \xE2\x80\xA2 %d cases libres  \xE2\x80\x94  ", p.count('B'), p.count('W'), p.count('.')) +
                         tr(problem.empty() ? "pr\xC3\xAAt \xC3\xA0 jouer" : problem);
    Rgba status_col = problem.empty() ? pal::good : pal::bad;
    // The verification's verdict replaces the status while it is about this very puzzle.
    if (ed.check && problem.empty() && ed.check->key == puzzle_check_key(p)) {
        using V = PuzzleCheck::Verdict;
        if (!ed.check->done) {
            status = strf("V\xC3\xA9rification\xE2\x80\xA6 %.0f s (clique sur Arr\xC3\xAAter pour l'interrompre)", a.time - ed.check->start);
            status_col = pal::dim;
        } else {
            status = ed.check->text;
            status_col = ed.check->verdict == V::Feasible ? pal::good : ed.check->verdict == V::Impossible ? pal::bad : pal::dim;
        }
    }
    {   // on a dark backing: over the theme's background picture, a coloured text alone is unreadable
        const float tw = a.text.width(Font::Bold, 15 * s, status), ty = ed.board.area.bottom() + frame + 2 * s;
        draw::round_box({mid.center().x - tw / 2 - 12 * s, ty - 2 * s, tw + 24 * s, 26 * s}, 13 * s, hex(0x0d1118, 225));
        ed.spots["status"] = {mid.center().x - tw / 2 - 12 * s, ty - 2 * s, tw + 24 * s, 26 * s};
        a.text.draw(Font::Bold, 15 * s, status, {mid.center().x, ed.board.area.bottom() + frame + 4 * s}, status_col, Align::Center);
        // the difficulty measured by "Vérifier" (puzzle_difficulty), on a second line
        if (ed.check && ed.check->done && problem.empty() && ed.check->key == puzzle_check_key(p) && !ed.check->details.empty()) {
            const std::string& d = ed.check->details;
            const float dw = a.text.width(Font::Regular, 14 * s, d), dy = ty + 26 * s;
            draw::round_box({mid.center().x - dw / 2 - 12 * s, dy, dw + 24 * s, 22 * s}, 11 * s, hex(0x0d1118, 225));
            a.text.draw(Font::Regular, 14 * s, d, {mid.center().x, dy + 2 * s}, pal::text, Align::Center);
        }
    }

    // ── right: settings and tests ──
    a.ui.panel(panel);
    float x = panel.x + 20 * s, w = panel.w - 40 * s;
    y = panel.y + 14 * s;
    a.text.draw(Font::Bold, 13 * s, editor_dirty(a) ? "Titre  \xE2\x80\xA2 modifi\xC3\xA9 (enregistr\xC3\xA9 en changeant de puzzle ou en testant)" : "Titre", {x, y}, pal::dim);
    a.ui.text_field("ed_name", {x, y + 18 * s, w, 36 * s}, p.name, "Titre du puzzle", 16);
    y += 60 * s;
    a.text.draw(Font::Bold, 13 * s, "Introduction (montr\xC3\xA9" "e avant le puzzle)", {x, y}, pal::dim);
    a.ui.text_field("ed_text", {x, y + 18 * s, w, 36 * s}, p.text, "Une phrase pour pr\xC3\xA9senter le d\xC3\xA9" "fi", 15);
    y += 58 * s;
    // The goal's sentence, under the introduction: empty = the automatic one (shown
    // greyed in the field); "Masquer" = none at all.
    {
        const float hw = 96 * s;
        if (!p.goal_hidden) {
            const Box gb{x, y, w - hw - 8 * s, 34 * s};
            const std::string automatic = auto_goal_text(a, p);
            // A click on the empty field: the automatic sentence becomes its text, to be
            // edited rather than retyped (the click then places the caret in it).
            if (a.in.pressed && !a.ui.blocked && a.ui.hover(gb) && a.ui.focus != "ed_goal_text" && p.goal_custom.empty()) p.goal_custom = automatic;
            a.ui.text_field("ed_goal_text", gb, p.goal_custom, automatic, 14);
            // Left unchanged: automatic again (it follows the goal's settings).
            if (a.ui.focus != "ed_goal_text" && p.goal_custom == automatic) p.goal_custom.clear();
        }
        else {
            draw::round_box({x, y, w - hw - 8 * s, 34 * s}, 8 * s, hex(0x0f141c, 230));
            a.text.draw(Font::Regular, 14 * s, "(objectif masqu\xC3\xA9)", {x + 12 * s, y + 8 * s}, pal::faint);
        }
        if (a.ui.button("ed_goal_hide", {x + w - hw, y, hw, 34 * s}, p.goal_hidden ? "Afficher" : "Masquer", Style::Ghost, true, 13)) p.goal_hidden = !p.goal_hidden;
    }
    y += 42 * s;
    ed.spots["title"] = {x, panel.y + 10 * s, w, y - panel.y - 14 * s};
    const float settings_y = y;
    // Two pages: the rules of the puzzle, and its presentation (level and look).
    ed.panel_tab = a.ui.segmented("ed_ptab", {x, y, w, 32 * s}, {"R\xC3\xA8gles", "Pr\xC3\xA9sentation"}, ed.panel_tab, 14);
    y += 38 * s;
    if (ed.panel_tab == 0) {
        std::vector<std::string> ai_names, ai_ids;
        int ai_idx = 0;
        for (auto& ai : a.roster)
            if (ai.available && !ai.baby_only) { if (ai.id == p.opponent) ai_idx = int(ai_ids.size()); ai_ids.push_back(ai.id); ai_names.push_back(ai.name); }
        if (p.goal != Puzzle::Points)   // the target goals: only the exact solver plays for them (puzzle_opponent)
            a.ui.cycler("ed_ai_forced", {x, y, w, 36 * s}, "IA adverse", {"Solveur exact (impos\xC3\xA9)"}, 0);
        else if (!ai_ids.empty()) p.opponent = ai_ids[a.ui.cycler("ed_ai", {x, y, w, 36 * s}, "IA adverse", ai_names, ai_idx)];
        y += 38 * s;
        a.text.draw(Font::Regular, 16 * s, "Le joueur a", {x, y + 8 * s}, pal::dim);
        if (const int human = a.ui.segmented("ed_human", {x + w * 0.38f, y, w * 0.62f, 34 * s}, {"les Noirs", "les Blancs"}, p.human, 15); human != p.human) {
            // The player changes sides: the figurines swap sides, each square keeping its piece's
            // colour. A side shows the other's figurine: its chosen sprite, or by default the
            // figurine shown there, unless the theme's default for the new owner already is it.
            const std::string shown[2] = {sb.id, sw.id}, chosen[2] = {p.sprite_black, p.sprite_white};
            p.human = human;
            for (int side : {BLACK, WHITE}) {
                std::string& id = side == BLACK ? p.sprite_black : p.sprite_white;
                const std::string& want = shown[1 - side];
                id = chosen[1 - side];
                if (id.empty() && a.board_units(a.puzzle_theme(p), side, p.human == side ? "human" : (opp ? opp->id : "dev")).front()->id != want) id = want;
            }
        }
        y += 37 * s;
        a.text.draw(Font::Regular, 16 * s, "Commence", {x, y + 8 * s}, pal::dim);
        p.to_move = a.ui.segmented("ed_tomove", {x + w * 0.38f, y, w * 0.62f, 34 * s}, {"Noirs", "Blancs"}, p.to_move, 15);
        y += 37 * s;
        ed.spots["goal"] = {x, y, w, 71 * s};   // the goal, and under it its bonus, its limit or its note
        {   // the goal: at least a draw or win by N points (0..MAX_MARGIN: a puzzle played alone,
            // "make as many moves as you can", needs big ones), as many or N more targets (0..3),
            // or reach a target first
            std::vector<std::string> goals;
            // margin 0 (first of each list): at least a draw, « Égalité » / « Autant de cibles »
            for (int m = 0; m <= MAX_MARGIN; m++) goals.push_back(m == 0 ? "\xC3\x89galit\xC3\xA9" : m == 1 ? "Gagner" : strf("Gagner de %d+", m));
            for (int m = 0; m <= 3; m++) goals.push_back(m == 0 ? "Autant de cibles" : m == 1 ? "Plus de cibles" : strf("%d cibles de plus", m));
            goals.push_back("Premi\xC3\xA8re cible");
            goals.push_back("Toutes les cibles");
            goals.push_back("Rois");
            const int cur = p.goal == Puzzle::Points ? std::clamp(p.margin, 0, MAX_MARGIN)
                          : p.goal == Puzzle::Collect ? MAX_MARGIN + 1 + std::clamp(p.margin, 0, 3) : p.goal == Puzzle::First ? MAX_MARGIN + 5
                          : p.goal == Puzzle::All ? MAX_MARGIN + 6 : MAX_MARGIN + 7;
            const int gi = a.ui.cycler("ed_goal", {x, y, w, 34 * s}, "Objectif", goals, cur);
            if (gi != cur) {
                if (gi <= MAX_MARGIN) { p.goal = Puzzle::Points; p.margin = gi; }
                else if (gi <= MAX_MARGIN + 4) { p.goal = Puzzle::Collect; p.margin = gi - MAX_MARGIN - 1; }
                else if (gi == MAX_MARGIN + 5) { p.goal = Puzzle::First; p.margin = 1; }
                else if (gi == MAX_MARGIN + 6) { p.goal = Puzzle::All; p.margin = 1; }
                else { p.goal = Puzzle::Keys; p.margin = 1; }
            }
        }
        y += 37 * s;
        if (p.goal == Puzzle::Keys) {   // the limit: hold that many turns (the sides with key pieces win there)
            std::vector<std::string> turns{"sans limite"};
            for (int k = 1; k <= MAX_TURNS; k++) turns.push_back(strf("%d tour%s", k, k > 1 ? "s" : ""));
            p.turns = a.ui.cycler("ed_turns", {x, y, w, 34 * s}, "Limite", turns, std::clamp(p.turns, 0, MAX_TURNS), 14);
            y += 37 * s;
        } else if (p.goal != Puzzle::Points) {   // the bonus counts points: nothing to do with the targets
            a.text.paragraph(Font::Regular, 13 * s, "Cibles : pose-les avec le pinceau Cible. Les bonus de points sont sans effet ici.", {x, y + 2 * s, w, 34 * s}, pal::faint);
            y += 37 * s;
        } else {   // the starting points of each side (a handicap, or "win by N" that the AI really defends)
            std::vector<std::string> pts;
            for (int k = 0; k <= MAX_BONUS; k++) pts.push_back(k == 0 ? "0" : strf("+%d", k));
            // One row: "Bonus", then Noirs ‹ › and Blancs ‹ ›.
            a.text.draw(Font::Regular, 16 * s, "Bonus", {x, y + 8 * s}, pal::dim);
            const float bx = x + 64 * s, bw = (w - 64 * s - 8 * s) / 2;
            p.bonus[BLACK] = a.ui.cycler("ed_bonus_b", {bx, y, bw, 34 * s}, "Noirs", pts, p.bonus[BLACK], 14);
            p.bonus[WHITE] = a.ui.cycler("ed_bonus_w", {bx + bw + 8 * s, y, bw, 34 * s}, "Blancs", pts, p.bonus[WHITE], 14);
            y += 37 * s;
        }
        a.text.draw(Font::Regular, 16 * s, "Temps de l'IA", {x, y + 8 * s}, pal::dim);
        p.time_index = a.ui.segmented("ed_time", {x + w * 0.38f, y, w * 0.62f, 34 * s}, TIME_LABELS, p.time_index, 14);
        y += 39 * s;
        const float ends_y = y;
        {   // the early end: when the outcome is settled (PuzzleOutcome), at once or a few moves later
            std::vector<std::string> ends{"jusqu'au bout", "aussit\xC3\xB4t"};
            for (int k = 1; k <= MAX_END_DELAY; k++) ends.push_back(strf("%d coup%s apr\xC3\xA8s", k, k > 1 ? "s" : ""));
            if (p.goal == Puzzle::First)   // the game ends on the target anyway
                a.text.draw(Font::Regular, 14 * s, "Premi\xC3\xA8re cible : la partie s'arr\xC3\xAAte sur la cible.", {x, y + 9 * s}, pal::faint);
            else if (p.goal == Puzzle::All)
                a.text.draw(Font::Regular, 14 * s, "Toutes les cibles : la partie s'arr\xC3\xAAte sur la derni\xC3\xA8re.", {x, y + 9 * s}, pal::faint);
            else if (p.goal == Puzzle::Keys)
                a.text.draw(Font::Regular, 14 * s, "Rois : la partie s'arr\xC3\xAAte sur le roi bloqu\xC3\xA9.", {x, y + 9 * s}, pal::faint);
            else p.end_win = a.ui.cycler("ed_end_win", {x, y, w, 34 * s}, "Si gagn\xC3\xA9" " d'avance", ends, p.end_win + 1) - 1;
            y += 37 * s;
            if (p.goal != Puzzle::Points && p.goal != Puzzle::Keys) {   // more choices: Collect, when the targets left can no longer make up the lead;
                                              // every target goal, when the player can no longer take a target
                const int short_k = p.goal == Puzzle::Collect ? int(ends.size()) : -1;
                if (p.goal == Puzzle::Collect) ends.push_back("cibles insuffisantes");   // (the end card says it in full)
                const int none_k = int(ends.size());
                ends.push_back("plus de cible pour moi");
                const int k = a.ui.cycler("ed_end_loss", {x, y, w, 34 * s}, "Si perdu d'avance", ends,
                                          p.stop_no_target ? none_k : p.stop_short && short_k >= 0 ? short_k : p.end_loss + 1, 14);
                p.stop_short = k == short_k;
                p.stop_no_target = k == none_k;
                p.end_loss = p.stop_short || p.stop_no_target ? -1 : k - 1;
            } else {
                p.stop_short = p.stop_no_target = false;
                p.end_loss = a.ui.cycler("ed_end_loss", {x, y, w, 34 * s}, "Si perdu d'avance", ends, p.end_loss + 1) - 1;
            }
            y += 37 * s;
        }
        {   // a side blocked for good: stop at once (the exact result) or let the other play on
            const std::vector<std::string> opts{"continuer", "arr\xC3\xAAter si je suis bloqu\xC3\xA9", "arr\xC3\xAAter si l'IA est bloqu\xC3\xA9" "e", "arr\xC3\xAAter dans les deux cas"};
            const int cur = (p.stop_blocked ? 1 : 0) + (p.stop_ai_blocked ? 2 : 0);
            const int k = a.ui.cycler("ed_blocked", {x, y, w, 34 * s}, "Si bloqu\xC3\xA9", opts, cur, 14);
            p.stop_blocked = k & 1;
            p.stop_ai_blocked = k & 2;
            y += 37 * s;
        }
        ed.spots["ends"] = {x, ends_y, w, y - 3 * s - ends_y};

    } else {
        {   // the level the puzzle belongs to: a puzzle in no level can only be played from "Tous les puzzles"
            std::vector<std::string> lv_names{"Hors niveau"};
            int lv_idx = 0;
            for (size_t i = 0; i < a.levels.size(); i++) {
                lv_names.push_back(a.levels[i].name);
                const auto& ps = a.levels[i].puzzles;
                const bool has = std::find(ps.begin(), ps.end(), p.id) != ps.end();
                if (has && (lv_idx == 0 || a.levels[i].id == ed.level)) lv_idx = int(i) + 1;
            }
            const int li = a.ui.cycler("ed_level", {x, y, w, 34 * s}, "Niveau", lv_names, lv_idx);
            if (li != lv_idx) {   // moved: out of the level it was in, at the end of the new one
                if (editor_dirty(a) || p.id.empty()) editor_save(a);
                if (lv_idx > 0) {
                    Level& from = a.levels[lv_idx - 1];
                    from.puzzles.erase(std::remove(from.puzzles.begin(), from.puzzles.end(), p.id), from.puzzles.end());
                    save_level(from);
                }
                ed.level.clear();
                if (li > 0) {
                    Level& to = a.levels[li - 1];
                    if (std::find(to.puzzles.begin(), to.puzzles.end(), p.id) == to.puzzles.end()) to.puzzles.push_back(p.id);
                    save_level(to);
                    ed.level = to.id;
                    ed.open_levels.insert(to.id);
                }
            }
        }
        y += 40 * s;
        // the puzzle's theme: always one (it does not follow the player's)
        std::vector<std::string> th_names;
        int th_idx = 0;
        const std::string cur = a.puzzle_theme(p).id;
        for (size_t i = 0; i < a.themes.size(); i++) { th_names.push_back(a.themes[i].name); if (a.themes[i].id == cur) th_idx = int(i); }
        int ti = a.ui.cycler("ed_theme", {x, y, w, 34 * s}, "Th\xC3\xA8me", th_names, th_idx);
        if (p.theme.empty()) p.theme = cur;   // saved with it from now on
        if (ti != th_idx) {   // a new theme: its board, holes, scenery and pieces (the puzzle's own choices are reset)
            p.theme = a.themes[ti].id;
            p.hole_style = "pit";
            p.background.clear();
            p.sprite_black.clear();
            p.sprite_white.clear();
        }
        y += 40 * s;
        std::vector<std::string> hs_names, hs_ids;
        int hs_idx = 0;
        for (auto& [id, name] : HOLE_STYLES) { hs_ids.push_back(id); hs_names.push_back(name); }
        for (Art* ha : arts_of("hole")) { hs_ids.push_back("art:" + ha->id); hs_names.push_back(ha->name + tr(" (dessin)")); }
        for (size_t i = 0; i < hs_ids.size(); i++) if (hs_ids[i] == p.hole_style) hs_idx = int(i);
        p.hole_style = hs_ids[a.ui.cycler("ed_holes", {x, y, w, 34 * s}, "Trous", hs_names, hs_idx)];
        y += 40 * s;
        std::vector<std::string> bgs = list_backgrounds(), bg_names = {"Selon le th\xC3\xA8me"};
        int bg_idx = 0;
        for (size_t i = 0; i < bgs.size(); i++) { bg_names.push_back(bgs[i]); if (bgs[i] == p.background) bg_idx = int(i) + 1; }
        const float lw = 96 * s;
        int bi = a.ui.cycler("ed_bg", {x, y, w - lw - 8 * s, 34 * s}, "Image de fond", bg_names, bg_idx);
        p.background = bi == 0 ? "" : bgs[bi - 1];
        if (a.ui.button("ed_bg_load", {x + w - lw, y, lw, 34 * s}, "Charger\xE2\x80\xA6", Style::Normal, true, 13)) a.choose_image("puzzle-background");
        y += 42 * s;
        for (int side : {BLACK, WHITE}) {
            Box r{x + side * (w / 2 + 4 * s), y, w / 2 - 4 * s, 46 * s};
            const std::string& id = side == BLACK ? p.sprite_black : p.sprite_white;
            const SpriteDef& cur = side == BLACK ? sb : sw;
            if (a.ui.button(side == BLACK ? "ed_sb" : "ed_sw", r, "", Style::Normal)) {
                Puzzle* pp = &p;
                bool black = side == BLACK;
                a.open_picker(strf("Figurine des pi\xC3\xA8" "ces %s du puzzle", tr(black ? "noires" : "blanches").c_str()), cur.id, p.human == side,
                              [pp, black](const std::string& sid) { (black ? pp->sprite_black : pp->sprite_white) = sid; },
                              a.set_category(a.puzzle_theme(p)));   // opened on the puzzle's theme
            }
            draw_piece(cur, side, {r.x + 24 * s, r.center().y}, 16 * s, 0, a.time, 1, p.human == side);
            a.text.draw(Font::Bold, 13 * s, side == BLACK ? "Pi\xC3\xA8" "ces noires" : "Pi\xC3\xA8" "ces blanches", {r.x + 46 * s, r.y + 7 * s}, pal::text);
            a.text.draw(Font::Regular, 12 * s, id.empty() ? "par d\xC3\xA9" "faut" : cur.name, {r.x + 46 * s, r.y + 25 * s}, pal::dim);
        }
    }
    ed.spots["settings"] = {x, settings_y, w, y - settings_y};
    y += 54 * s;
    // The workshop (Atelier) is put aside for now.
    // if (a.ui.button("ed_studio", {x, y, w, 36 * s}, "Atelier : dessiner pions, d\xC3\xA9" "cors, cases, plateaux\xE2\x80\xA6", Style::Ghost, true, 14)) {
    //     if (editor_dirty(a)) editor_save(a);
    //     a.go(Scene::Studio);
    //     a.studio.return_to = Scene::Editor;
    //     return;
    // }
    // Tests.
    Box tb{x, panel.bottom() - 206 * s, w, 134 * s};
    draw::round_box(tb, 12 * s, hex(0x0f141c, 200));
    ed.spots["tests"] = tb;
    a.text.draw(Font::Bold, 14 * s, "Tester ce puzzle", {tb.x + 12 * s, tb.y + 8 * s}, pal::dim);
    std::vector<std::string> me_names, me_ids;
    int me_idx = 0;
    for (auto& ai : a.roster)
        if (ai.available && !ai.baby_only) { if (ai.id == ed.tester) me_idx = int(me_ids.size()); me_ids.push_back(ai.id); me_names.push_back(ai.name); }
    if (ed.tester.empty() && !me_ids.empty()) me_idx = int(me_ids.size()) - 1;
    float half = (tb.w - 30 * s) / 2;
    if (a.ui.button("ed_play", {tb.x + 10 * s, tb.y + 32 * s, half, 34 * s}, "Moi contre l'IA", Style::Primary, problem.empty(), 16)) {
        editor_save(a);
        start_puzzle(a, p, "", -1, true);
        return;
    }
    Box ab{tb.x + 20 * s + half, tb.y + 32 * s, half, 34 * s};
    if (!me_ids.empty()) {
        // "IA contre IA": the AI of each side. The opponent's, by default the puzzle's
        // opponent; the target goals impose the exact solver on both (puzzle_opponent).
        int opp_idx = 0;
        const std::string opp_id = ed.tester_opp.empty() ? p.opponent : ed.tester_opp;
        for (size_t i = 0; i < me_ids.size(); i++) if (me_ids[i] == opp_id) opp_idx = int(i);
        if (a.ui.button("ed_ai_vs_ai", ab, "IA contre IA", Style::Normal, problem.empty(), 15)) {
            editor_save(a);
            start_puzzle(a, p, "", -1, true, me_ids[me_idx], me_ids[opp_idx]);
            return;
        }
        const float cy = tb.y + 72 * s;
        if (p.goal != Puzzle::Points) {
            a.text.draw(Font::Regular, 13 * s, p.goal == Puzzle::Keys ? "Rois : le solveur exact joue des deux c\xC3\xB4t\xC3\xA9s."
                                                                   : "Objectif \xC3\xA0 cibles : le solveur exact joue des deux c\xC3\xB4t\xC3\xA9s.", {tb.x + 12 * s, cy + 18 * s}, pal::faint);
        } else {
            ed.tester = me_ids[a.ui.cycler("ed_tester", {tb.x + 10 * s, cy, tb.w - 20 * s, 26 * s}, "IA du joueur", me_names, me_idx, 13)];
            const int k = a.ui.cycler("ed_tester_opp", {tb.x + 10 * s, cy + 30 * s, tb.w - 20 * s, 26 * s}, "IA adverse", me_names, opp_idx, 13);
            if (k != opp_idx) ed.tester_opp = me_ids[k];
        }
    }
    // File actions.
    Box fb{x, panel.bottom() - 62 * s, w, 46 * s};
    ed.spots["files"] = fb;
    float fw = (w - 3 * 8 * s) / 4;
    // "Enregistrer": where and under what name (the app's puzzles and the file's name proposed); Ctrl+S: in place.
    if (a.ui.button("ed_save", {fb.x, fb.y, fw, fb.h}, "Enregistrer", Style::Normal, true, 13)) {
        editor_save(a);   // a new puzzle gets its <level>_<n> name, proposed in the browser
        a.choose_save_file("puzzle-save", "Enregistrer le puzzle", g_paths.assets / "puzzles", p.id + ".json");
    }
    if (!a.browser.open && a.ui.focus.empty() && (SDL_GetModState() & (SDL_KMOD_CTRL | SDL_KMOD_GUI)) && a.in.key(SDLK_S)) {
        a.in.eat(SDLK_S);
        if (editor_save(a)) a.notify(tr("Enregistr\xC3\xA9 : assets/puzzles/") + p.id + ".json");
    }
    if (a.ui.button("ed_dup", {fb.x + fw + 8 * s, fb.y, fw, fb.h}, "Dupliquer", Style::Normal, true, 13)) action = "dup";
    // Export: one file with the puzzle and the drawings, theme and image it uses (puzzle_export), to send.
    if (a.ui.button("ed_export", {fb.x + 2 * (fw + 8 * s), fb.y, fw, fb.h}, "Exporter", Style::Normal, problem.empty(), 13)) {
        editor_save(a);
        a.choose_puzzle_file(true, slug(p.name) + ".json");
    }
    for (auto& [purpose, path] : a.in.files) {
        // A puzzle file: chosen in the import dialog (editor_new_dialog), or dropped on the window.
        const std::string ext = fs::path(path).extension().string();
        const bool received = purpose == "puzzle-import" || purpose == "drop";
        if (received && ext == ".zip") {   // a level
            int skipped = 0;
            auto r = level_import(fs::path(path), skipped);
            if (auto* err = std::get_if<std::string>(&r)) { a.notify(*err); continue; }
            const Level& l = std::get<Level>(r);
            register_art_sprites(a.sprites);
            a.reload_puzzles();
            a.themes = load_themes(g_paths.assets / "themes");
            if (const Puzzle* first = a.find_puzzle(l.puzzles.front())) editor_open(a, Puzzle(*first), l.id);
            ed.open_levels.insert(l.id);
            ed.level_selected = l.id;
            a.notify(tr("Niveau import\xC3\xA9 : ") + l.name + strf(" (%zu puzzles)", l.puzzles.size())
                     + (skipped ? trf(", {} fichier(s) laiss\xC3\xA9(s) de c\xC3\xB4t\xC3\xA9", skipped) : ""));
            continue;
        }
        if (purpose == "level-export") {
            for (const Level& l : a.levels) {
                if (l.id != ed.export_level) continue;
                std::vector<Puzzle> list;
                for (const auto& id : l.puzzles) if (const Puzzle* q = a.find_puzzle(id)) list.push_back(*q);
                a.notify((write_file(fs::path(path), level_export(l, list)) ? tr("Niveau export\xC3\xA9 : ") : tr("Impossible d'\xC3\xA9" "crire ")) + path);
            }
            continue;
        }
        if (received && (ext == ".json" || purpose == "puzzle-import")) {
            auto r = puzzle_import(load_json(fs::path(path)));
            if (auto* err = std::get_if<std::string>(&r)) { a.notify(*err); continue; }
            Puzzle imported = std::get<Puzzle>(r);
            register_art_sprites(a.sprites);   // the pieces drawn that it brought ("art:<id>")
            a.reload_puzzles();
            a.themes = load_themes(g_paths.assets / "themes");   // a theme it brought
            editor_open(a, imported, "");
            a.notify(tr("Puzzle import\xC3\xA9 : ") + imported.name + " (assets/puzzles/" + imported.id + ".json)");
            continue;
        }
        if (purpose == "puzzle-save") { editor_save_as(a, fs::path(path)); continue; }
        if (purpose == "puzzle-export") {
            fs::path f = fs::path(path);
            if (f.extension() != ".json") f += ".json";
            if (write_file(f, puzzle_export(p).dump(1))) a.notify(tr("Puzzle export\xC3\xA9 : ") + f.string());
            else a.notify(tr("Impossible d'\xC3\xA9" "crire ") + f.string());
            continue;
        }
    }
    // An image given to the editor (dialog or dropped on the window): the puzzle's background.
    for (auto& [purpose, path] : a.in.files) {
        if (purpose == "dialog-error") { a.notify("Pas de s\xC3\xA9lecteur de fichiers ici : glisse le fichier sur la fen\xC3\xAAtre."); continue; }
        if (purpose == "drop" && (fs::path(path).extension() == ".json" || fs::path(path).extension() == ".zip")) continue;   // a puzzle or a level, above
        if (purpose != "puzzle-background" && purpose != "drop") continue;
        std::string name = a.import_image(path, "backgrounds");
        if (!name.empty()) { p.background = name; a.notify(tr("Image de fond : ") + name + tr(" (copi\xC3\xA9" "e dans assets/backgrounds)")); }
    }
    // "Supprimer": the puzzles selected by shift + click if any, else the open one.
    const std::string del_label = ed.confirm_delete ? "Confirmer ?" : ed.marked.empty() ? "Supprimer" : strf("Supprimer (%zu)", ed.marked.size());
    if (a.ui.button("ed_del", {fb.x + 3 * (fw + 8 * s), fb.y, fw, fb.h}, del_label, Style::Danger, !p.id.empty() || !ed.marked.empty(), 13) || del_key) {
        if (ed.confirm_delete) action = "delete";
        else ed.confirm_delete = true;
    }
    a.ui.blocked = false;
    if (!modal) editor_help(a);   // the guide, over the editor (@@SCENE_EDITOR)
    if (modal && a.picker.open) sprite_picker(a);   // from the next frame: the click that opened it picks nothing
    if (ed.choose_new) { editor_new_dialog(a); return; }
    if (ed.choose_decor) decor_window(a);

    // ── actions on the lists ──
    if (action == "open") {
        if (const Puzzle* pz = a.find_puzzle(action_puzzle)) { Puzzle copy = *pz; editor_open(a, copy, action_level); }
    } else if (action == "new") {
        ed.choose_new = true;
        ed.new_level = action_level;
        ed.new_scroll = 0;
    } else if (action == "unlink") {
        for (auto& l : a.levels)
            if (l.id == action_level) {
                l.puzzles.erase(std::remove(l.puzzles.begin(), l.puzzles.end(), action_puzzle), l.puzzles.end());
                save_level(l);
            }
        if (ed.level == action_level) ed.level.clear();
        a.notify("Retir\xC3\xA9 du niveau (le puzzle existe toujours).");
    } else if (action == "dellevel") {
        std::error_code ec;
        fs::remove(g_paths.assets / "levels" / (action_level + ".json"), ec);
        a.levels.erase(std::remove_if(a.levels.begin(), a.levels.end(), [&](const Level& l) { return l.id == action_level; }), a.levels.end());
        save_level_order(a.levels);
        if (ed.level == action_level) ed.level.clear();
        ed.level_selected.clear();
        ed.confirm_level.clear();
        a.reload_puzzles();
        a.notify("Niveau supprim\xC3\xA9 ; ses puzzles sont dans \xC2\xAB Hors niveau \xC2\xBB s'ils n'ont plus de niveau.");
    } else if (action == "drop") {   // a puzzle dragged in the list: out of its level, into the target one (move_dir: the index, −1 the end)
        const std::string from = ed.drag_level;
        int index = move_dir;
        for (auto& l : a.levels)
            if (l.id == from && from != action_level) {
                l.puzzles.erase(std::remove(l.puzzles.begin(), l.puzzles.end(), action_puzzle), l.puzzles.end());
                save_level(l);
            }
        for (auto& l : a.levels)
            if (l.id == action_level) {
                auto it = std::find(l.puzzles.begin(), l.puzzles.end(), action_puzzle);
                if (it != l.puzzles.end()) {   // already there (a move inside the level, or a copy of it): taken out first
                    const int old = int(it - l.puzzles.begin());
                    l.puzzles.erase(it);
                    if (index > old) index--;
                }
                if (index < 0 || index > int(l.puzzles.size())) index = int(l.puzzles.size());
                l.puzzles.insert(l.puzzles.begin() + index, action_puzzle);
                save_level(l);
                ed.open_levels.insert(l.id);
            }
        if (action_puzzle == p.id) ed.level = action_level;
    } else if (action == "add") {
        for (auto& l : a.levels)
            if (l.id == action_level) { l.puzzles.push_back(p.id); save_level(l); }
        ed.level = action_level;
    } else if (action == "move") {
        for (auto& l : a.levels)
            if (l.id == action_level) {
                auto it = std::find(l.puzzles.begin(), l.puzzles.end(), action_puzzle);
                int i = int(it - l.puzzles.begin()), j = i + move_dir;
                if (it != l.puzzles.end() && j >= 0 && j < int(l.puzzles.size())) { std::swap(l.puzzles[i], l.puzzles[j]); save_level(l); }
            }
    } else if (action == "lvmove") {
        for (size_t i = 0; i < a.levels.size(); i++)
            if (a.levels[i].id == action_level) {
                int j = int(i) + move_dir;
                if (j >= 0 && j < int(a.levels.size())) { std::swap(a.levels[i], a.levels[j]); save_level_order(a.levels); }
                break;
            }
    } else if (action == "exportlevel") {
        if (editor_dirty(a) && !p.id.empty()) editor_save(a);
        for (const Level& l : a.levels) {
            if (l.id != action_level) continue;
            std::string problem;   // the first puzzle that cannot be played
            for (const auto& id : l.puzzles)
                if (const Puzzle* q = a.find_puzzle(id); q && problem.empty())
                    if (const std::string why = puzzle_problem(*q); !why.empty()) problem = q->name + " : " + tr(why);
            if (!problem.empty()) { a.notify(tr("\xC3\x80 corriger avant d'exporter le niveau : ") + problem); break; }
            ed.export_level = l.id;
            a.choose_level_export(slug(l.name) + ".zip");
        }
    } else if (action == "newlevel") {
        Level l;
        save_level(l);
        a.levels.push_back(l);
        save_level_order(a.levels);   // a new level comes last
        a.reload_puzzles();
        ed.open_levels.insert(l.id);
        ed.level_selected = l.id;
        a.ui.focus = "lv_name";
        a.ui.caret = a.ui.anchor = std::string::npos;   // at the end of the name
        a.notify("Niveau cr\xC3\xA9\xC3\xA9 : donne-lui un nom, puis ajoute des puzzles.");
    } else if (action == "dup") {
        if (editor_dirty(a) && !p.id.empty()) editor_save(a);
        Puzzle copy = p;
        copy.id.clear();
        copy.name += tr(" (copie)");
        ed.p = copy;
        editor_save(a);
        a.notify(tr("Copie cr\xC3\xA9\xC3\xA9" "e : ") + ed.p.name);
    } else if (action == "delete") {   // the selected puzzles, or the open one: their files, and out of every level
        std::set<std::string> ids = ed.marked;
        if (ids.empty()) ids.insert(p.id);
        const bool open_gone = ids.count(p.id) > 0;
        std::error_code ec;
        for (auto& id : ids) fs::remove(g_paths.assets / "puzzles" / (id + ".json"), ec);
        for (auto& l : a.levels) {
            auto it = std::remove_if(l.puzzles.begin(), l.puzzles.end(), [&](const std::string& id) { return ids.count(id) > 0; });
            if (it != l.puzzles.end()) { l.puzzles.erase(it, l.puzzles.end()); save_level(l); }
        }
        if (ids.size() == 1) a.notify(tr("Puzzle supprim\xC3\xA9 : ") + (open_gone ? p.name : a.find_puzzle(*ids.begin()) ? a.find_puzzle(*ids.begin())->name : *ids.begin()));
        else a.notify(strf("%zu puzzles supprim\xC3\xA9s", ids.size()));
        a.reload_puzzles();
        ed.marked.clear();
        if (open_gone) {
            ed.saved.clear();
            ed.p = Puzzle{};
            ed.p.id.clear();
            if (!a.puzzles.empty()) editor_open(a, a.puzzles.front(), "");
        }
        ed.confirm_delete = false;
    }
}

// ─── @@SCENE_STUDIO ─────────────────────────────────────────────────────────
// The workshop. Tab "Dessins": a pixel-art editor (pencil, eraser, fill,
// colour picker, line, rectangle, mirror, undo) for the drawings of @@ART,
// with their animations (frames, speed, loop, onion skin, preview), and the
// import of any image (file dialog or drag and drop). Tab "Plateaux": the
// board themes (assets/themes): colours, pattern, and the drawings used for
// the squares, the holes and the frame, on a live board.

// Colours: HSV (h in degrees, s and v in [0, 1]) ↔ RGB.
Rgba hsv_to_rgb(float h, float s, float v, uint8_t a = 255) {
    h = std::fmod(std::fmod(h, 360.0f) + 360.0f, 360.0f);
    float c = v * s, x = c * (1 - std::abs(std::fmod(h / 60.0f, 2.0f) - 1)), m = v - c;
    float r = 0, g = 0, b = 0;
    if (h < 60) r = c, g = x;
    else if (h < 120) r = x, g = c;
    else if (h < 180) g = c, b = x;
    else if (h < 240) g = x, b = c;
    else if (h < 300) r = x, b = c;
    else r = c, b = x;
    return {uint8_t((r + m) * 255 + 0.5f), uint8_t((g + m) * 255 + 0.5f), uint8_t((b + m) * 255 + 0.5f), a};
}
void rgb_to_hsv(Rgba c, float& h, float& s, float& v) {
    float r = c.r / 255.0f, g = c.g / 255.0f, b = c.b / 255.0f;
    float mx = std::max({r, g, b}), mn = std::min({r, g, b}), d = mx - mn;
    v = mx;
    s = mx > 0 ? d / mx : 0;
    if (d <= 0) return;   // grey: keep the hue
    if (mx == r) h = 60 * std::fmod((g - b) / d, 6.0f);
    else if (mx == g) h = 60 * ((b - r) / d + 2);
    else h = 60 * ((r - g) / d + 4);
    if (h < 0) h += 360;
}

// A quad with one colour per corner (SDL_RenderGeometry interpolates them).
void quad(Box b, Rgba tl, Rgba tr, Rgba br, Rgba bl) {
    SDL_Vertex v[4] = {{{b.x, b.y}, fcolor(tl), {0, 0}}, {{b.right(), b.y}, fcolor(tr), {0, 0}},
                       {{b.right(), b.bottom()}, fcolor(br), {0, 0}}, {{b.x, b.bottom()}, fcolor(bl), {0, 0}}};
    int idx[6] = {0, 1, 2, 0, 2, 3};
    SDL_RenderGeometry(draw::R, nullptr, v, 4, idx, 6);
}
// A checkerboard: what transparent pixels look like in image editors.
void checker(Box b, float cell) {
    draw::rect(b, hex(0x9aa1ab));
    int nx = int(std::ceil(b.w / cell)), ny = int(std::ceil(b.h / cell));
    for (int y = 0; y < ny; y++)
        for (int x = (y % 2); x < nx; x += 2)
            draw::rect({b.x + x * cell, b.y + y * cell, std::min(cell, b.right() - (b.x + x * cell)), std::min(cell, b.bottom() - (b.y + y * cell))}, hex(0xc9ced6));
}

// The colour picker: a saturation × value square, a hue bar and an opacity
// bar. `drag` remembers which part the mouse is dragging (it may leave it).
bool color_picker(App& a, Box b, Rgba& col, float& hue, float& sat, float& val, std::string& drag, const std::string& id) {
    const float s = a.s;
    const float bar = 18 * s, gap = 10 * s;
    Box sv{b.x, b.y, b.w, b.h - 2 * (bar + gap)};
    Box hb{b.x, sv.bottom() + gap, b.w, bar}, ab{b.x, hb.bottom() + gap, b.w, bar};
    Rgba pure = hsv_to_rgb(hue, 1, 1);
    quad(sv, hex(0xffffff), pure, pure, hex(0xffffff));
    quad(sv, hex(0x000000, 0), hex(0x000000, 0), hex(0x000000), hex(0x000000));
    for (int i = 0; i < 6; i++)
        quad({hb.x + hb.w * i / 6, hb.y, hb.w / 6 + 0.5f, hb.h}, hsv_to_rgb(i * 60.0f, 1, 1), hsv_to_rgb((i + 1) * 60.0f, 1, 1),
             hsv_to_rgb((i + 1) * 60.0f, 1, 1), hsv_to_rgb(i * 60.0f, 1, 1));
    checker(ab, ab.h / 2);
    Rgba opaque = col;
    opaque.a = 255;
    quad(ab, with_alpha(opaque, 0), opaque, opaque, with_alpha(opaque, 0));
    // Markers.
    V2 m{sv.x + sat * sv.w, sv.y + (1 - val) * sv.h};
    draw::ring(m, 7 * s, 2 * s, hex(0xffffff));
    draw::ring(m, 9 * s, 1 * s, hex(0x000000, 160));
    for (auto [bx, t] : {std::pair<Box, float>{hb, hue / 360}, {ab, col.a / 255.0f}}) {
        float x = bx.x + t * bx.w;
        draw::round_frame({x - 4 * s, bx.y - 3 * s, 8 * s, bx.h + 6 * s}, 3 * s, 2 * s, hex(0xffffff));
    }
    // Input.
    if (a.in.pressed && !a.ui.blocked) {
        if (sv.contains(a.in.mouse)) drag = id + "sv";
        else if (hb.contains(a.in.mouse)) drag = id + "h";
        else if (ab.contains(a.in.mouse)) drag = id + "a";
    }
    if (!a.in.down) {
        if (drag.rfind(id, 0) == 0) drag.clear();
        return false;
    }
    float fx = clamp01((a.in.mouse.x - b.x) / b.w);
    if (drag == id + "sv") { sat = fx; val = 1 - clamp01((a.in.mouse.y - sv.y) / sv.h); }
    else if (drag == id + "h") hue = fx * 359.9f;
    else if (drag == id + "a") col.a = uint8_t(fx * 255 + 0.5f);
    else return false;
    uint8_t al = col.a;
    col = hsv_to_rgb(hue, sat, val, al);
    return true;
}

// 32 colours to start with (dark to light, by hue), then transparent.
const std::vector<uint32_t> STUDIO_PALETTE = {
    0x0b0d12, 0x262b36, 0x4a5262, 0x7d8696, 0xb3bac6, 0xe6e9ee, 0xffffff, 0x5a2e1c,
    0x8a4b2a, 0xc47a3f, 0xf2b45a, 0xffe08a, 0x7a1f2b, 0xc2343f, 0xff6b6b, 0xff9ec0,
    0x6b2a7d, 0xa654c7, 0xd59bf0, 0x1f2d6b, 0x3456c2, 0x5ea2ff, 0x5ee7ff, 0x0f5a5a,
    0x1f9a8a, 0x4ade80, 0xb6f27a, 0x2b4a1c, 0x4f7f2a, 0x8fb83f, 0xf0e2c0, 0x9c7a54};

const std::vector<std::pair<const char*, const char*>> STUDIO_TOOLS = {
    {"Crayon", "P"}, {"Gomme", "E"}, {"Remplir", "F"}, {"Pipette", "I"}, {"Ligne", "L"}, {"Rectangle", "R"}};

// ── the drawing being edited ──
ArtAnim& studio_anim(App& a) {
    auto& st = a.studio;
    st.edit.complete();
    ArtAnim* an = st.edit.anim(st.anim);
    if (!an) { st.anim = art_kind(st.edit.kind).anims[0].first; an = st.edit.anim(st.anim); }
    return *an;
}
// The frame being edited (an animation without frames gets one).
std::vector<Pixel>& studio_frame(App& a) {
    auto& st = a.studio;
    ArtAnim& an = studio_anim(a);
    if (an.frames.empty()) an.frames.push_back(std::vector<Pixel>(size_t(st.edit.size) * st.edit.size, 0));
    st.frame = std::clamp(st.frame, 0, int(an.frames.size()) - 1);
    return an.frames[st.frame];
}
void studio_push_undo(App& a) {
    auto& st = a.studio;
    st.undo.push_back({st.edit.anims, st.edit.size});
    if (st.undo.size() > 60) st.undo.erase(st.undo.begin());
    st.redo.clear();
    st.modified = true;
    st.edit.dirty = true;
}
void studio_changed(App& a) { a.studio.edit.dirty = true; a.studio.modified = true; }

void studio_save(App& a) {
    auto& st = a.studio;
    if (!st.loaded) return;
    if (!save_art(st.edit)) { a.notify("Impossible d'enregistrer le dessin."); return; }
    auto copy = std::make_unique<Art>();
    load_art(st.edit.id, *copy);
    if (Art* old = find_art(st.edit.id); old && old->tex) SDL_DestroyTexture(old->tex);
    g_arts[st.edit.id] = std::move(copy);
    register_art_sprites(a.sprites);
    st.modified = false;
}
void studio_open(App& a, const std::string& id) {
    auto& st = a.studio;
    if (st.modified) studio_save(a);
    Art* src = find_art(id);
    if (!src) return;
    if (st.edit.tex) SDL_DestroyTexture(st.edit.tex);
    st.edit = Art{};
    load_art(id, st.edit);
    st.loaded = true;
    st.modified = false;
    st.anim = art_kind(st.edit.kind).anims[0].first;
    st.frame = 0;
    st.undo.clear();
    st.redo.clear();
    st.confirm_delete = false;
}
void studio_new(App& a, const std::string& kind, int size) {
    auto& st = a.studio;
    if (st.modified) studio_save(a);
    if (st.edit.tex) SDL_DestroyTexture(st.edit.tex);
    st.edit = Art{};
    st.edit.kind = kind;
    st.edit.size = size;
    st.edit.name = std::string(art_kind(kind).label) + " " + std::to_string(arts_of(kind).size() + 1);
    st.edit.on_stone = kind == "piece";
    st.edit.complete();
    st.loaded = true;
    st.anim = art_kind(kind).anims[0].first;
    st.frame = 0;
    st.undo.clear();
    st.redo.clear();
    studio_save(a);   // it appears at once in the list
}

// Pixel operations on one frame (size × size).
void plot(std::vector<Pixel>& f, int n, int x, int y, Pixel c, bool mirror) {
    if (x >= 0 && y >= 0 && x < n && y < n) f[size_t(y) * n + x] = c;
    if (mirror && n - 1 - x != x && y >= 0 && y < n && n - 1 - x >= 0 && n - 1 - x < n) f[size_t(y) * n + (n - 1 - x)] = c;
}
void plot_line(std::vector<Pixel>& f, int n, int x0, int y0, int x1, int y1, Pixel c, bool mirror) {
    int dx = std::abs(x1 - x0), dy = -std::abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1, err = dx + dy;
    for (;;) {   // Bresenham
        plot(f, n, x0, y0, c, mirror);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}
void plot_rect(std::vector<Pixel>& f, int n, int x0, int y0, int x1, int y1, Pixel c, bool mirror) {
    plot_line(f, n, x0, y0, x1, y0, c, mirror);
    plot_line(f, n, x1, y0, x1, y1, c, mirror);
    plot_line(f, n, x1, y1, x0, y1, c, mirror);
    plot_line(f, n, x0, y1, x0, y0, c, mirror);
}
void flood_fill(std::vector<Pixel>& f, int n, int x, int y, Pixel c) {
    if (x < 0 || y < 0 || x >= n || y >= n) return;
    Pixel target = f[size_t(y) * n + x];
    if (target == c) return;
    std::vector<std::pair<int, int>> todo = {{x, y}};
    while (!todo.empty()) {
        auto [px, py] = todo.back();
        todo.pop_back();
        if (px < 0 || py < 0 || px >= n || py >= n || f[size_t(py) * n + px] != target) continue;
        f[size_t(py) * n + px] = c;
        todo.insert(todo.end(), {{px + 1, py}, {px - 1, py}, {px, py + 1}, {px, py - 1}});
    }
}
// An image (w × h RGBA) fitted into an n × n frame, centred, its proportions
// kept: each pixel of the frame averages the pixels it covers (weighted by
// their opacity), or takes the nearest one when the image is smaller.
std::vector<Pixel> fit_image(const unsigned char* px, int w, int h, int x0, int ww, int n) {
    std::vector<Pixel> f(size_t(n) * n, 0);
    float k = float(n) / std::max(ww, h);
    int dw = std::max(1, int(ww * k + 0.5f)), dh = std::max(1, int(h * k + 0.5f));
    int ox = (n - dw) / 2, oy = (n - dh) / 2;
    for (int y = 0; y < dh; y++)
        for (int x = 0; x < dw; x++) {
            int sx0 = int(x / k), sx1 = std::max(sx0 + 1, int((x + 1) / k)), sy0 = int(y / k), sy1 = std::max(sy0 + 1, int((y + 1) / k));
            double r = 0, g = 0, b = 0, al = 0;
            int cnt = 0;
            for (int sy = sy0; sy < std::min(sy1, h); sy++)
                for (int sx = sx0; sx < std::min(sx1, ww); sx++) {
                    const unsigned char* p = px + (size_t(sy) * w + x0 + sx) * 4;
                    double wa = p[3] / 255.0;
                    r += p[0] * wa; g += p[1] * wa; b += p[2] * wa; al += wa;
                    cnt++;
                }
            if (!cnt || al <= 0) continue;
            Rgba c{uint8_t(r / al + 0.5), uint8_t(g / al + 0.5), uint8_t(b / al + 0.5), uint8_t(al / cnt * 255 + 0.5)};
            f[size_t(oy + y) * n + ox + x] = pack(c);
        }
    return f;
}
// Imports an image into the current animation: a strip of square frames
// (width = k × height) replaces its frames, any other image replaces the
// current frame.
void studio_import(App& a, const std::string& path) {
    auto& st = a.studio;
    int w, h;
    unsigned char* px = load_image(path, w, h);
    if (!px) { a.notify(tr("Image illisible : ") + fs::path(path).filename().string()); return; }
    studio_push_undo(a);
    ArtAnim& an = studio_anim(a);
    if (w > h && w % h == 0 && w / h <= 64) {
        an.frames.clear();
        for (int k = 0; k < w / h; k++) an.frames.push_back(fit_image(px, w, h, k * h, h, st.edit.size));
        st.frame = 0;
        a.notify(strf("%d images import\xC3\xA9" "es dans l'animation", w / h));
    } else {
        studio_frame(a) = fit_image(px, w, h, 0, w, st.edit.size);
        a.notify("Image import\xC3\xA9" "e dans l'image courante");
    }
    stbi_image_free(px);
    studio_changed(a);
}
// Draws frame k of animation index ai of an art in a box.
void draw_art_frame_k(Art& art, int ai, int k, Box b, float alpha = 1) {
    if (ai < 0 || ai >= int(art.anims.size()) || k < 0 || k >= int(art.anims[ai].frames.size())) return;
    art.update_texture();
    SDL_FRect src{float(k * art.size), float(ai * art.size), float(art.size), float(art.size)}, dst = b.frect();
    SDL_SetTextureAlphaModFloat(art.tex, alpha);
    SDL_RenderTexture(draw::R, art.tex, &src, &dst);
}
// A small preview of a drawing, as it is used: a piece on a square, a
// square, a hole, a frame around squares, a decoration.
void art_preview(App& a, Art& art, Box b, const std::string& anim, double t) {
    const Theme& th = a.theme();
    draw::rect(b, th.light);
    if (art.kind == "piece") {
        SpriteDef sp;
        sp.art = art.id;
        float r = std::min(b.h * 0.4f, b.w * 0.18f);
        // The art may not be saved yet: draw it from the copy.
        V2 c1{b.x + b.w * 0.3f, b.center().y}, c2{b.x + b.w * 0.7f, b.center().y};
        for (auto [c, side] : {std::pair<V2, int>{c1, BLACK}, {c2, WHITE}}) {
            draw::circle(c + V2{r * 0.06f, r * 0.12f}, r, hex(0x000000, 90), hex(0x000000, 0), r * 0.3f);
            if (art.on_stone) {
                V2 light = c + V2{-r * 0.35f, -r * 0.4f};
                if (side == BLACK) draw::circle_lit(c, r, light, hex(0x5b6170), hex(0x0a0c11));
                else draw::circle_lit(c, r, light, hex(0xffffff), hex(0xb9bec8));
                draw_art(art, anim, t, {c.x - r * 0.78f, c.y - r * 0.78f, r * 1.56f, r * 1.56f});
            } else {
                draw_art(art, anim, t, {c.x - r * 1.1f, c.y - r * 1.1f, r * 2.2f, r * 2.2f});
            }
        }
    } else if (art.kind == "tile" || art.kind == "hole") {
        float q = b.h / 3;
        for (int y = 0; y < 3; y++)
            for (int x = 0; x < 6 && b.x + x * q < b.right(); x++) {
                Box c{b.x + x * q, b.y + y * q, q, q};
                draw::rect(c, (x + y) % 2 ? th.dark : th.light);
                if (art.kind == "tile" || (x + y) % 3 == 1) draw_art(art, anim, t + x * 0.3, c);
            }
    } else if (art.kind == "frame") {
        draw::rect(b, hex(0x0f141c));
        Box inner = b.inset(b.h * 0.18f);
        draw_art_frame(art, t, inner.inset(-b.h * 0.12f), b.h * 0.12f);
        float q = inner.h / 4;
        for (int y = 0; y < 4; y++)
            for (int x = 0; x * q < inner.w - 0.5f; x++)
                draw::rect({inner.x + x * q, inner.y + y * q, std::min(q, inner.right() - inner.x - x * q), q}, (x + y) % 2 ? th.dark : th.light);
    } else {
        float q = b.h / 3;
        for (int y = 0; y < 3; y++)
            for (int x = 0; x * q < b.w; x++) draw::rect({b.x + x * q, b.y + y * q, std::min(q, b.right() - b.x - x * q), q}, (x + y) % 2 ? th.dark : th.light);
        draw_art(art, anim, t, {b.center().x - b.h * 0.45f, b.y + b.h * 0.05f, b.h * 0.9f, b.h * 0.9f});
    }
}

// ── tab "Dessins" ──
void studio_drawings(App& a) {
    const float s = a.s;
    auto& st = a.studio;
    if (!st.loaded) {
        auto all = arts_of("piece", false);
        if (all.empty())
            for (auto& k : ART_KINDS) { auto v = arts_of(k.id, false); if (!v.empty()) { all = v; break; } }
        if (!all.empty()) studio_open(a, all.front()->id);
        else studio_new(a, "piece", 32);
    }
    Art& art = st.edit;
    const int n = art.size;
    const bool modal = st.new_open;
    a.ui.blocked = modal;
    const bool typing = !a.ui.focus.empty();
    const SDL_Keymod mods = SDL_GetModState();
    const bool ctrl = mods & SDL_KMOD_CTRL;

    const float margin = 26 * s, top = 150 * s;
    Box lib{margin, top, 270 * s, a.h - top - margin};
    Box tools{lib.right() + 16 * s, top, 118 * s, a.h - top - margin};
    Box right{a.w - margin - 380 * s, top, 380 * s, a.h - top - margin};
    Box mid{tools.right() + 16 * s, top, right.x - tools.right() - 32 * s, a.h - top - margin};

    // ── the library ──
    a.ui.panel(lib);
    Box list{lib.x + 8 * s, lib.y + 12 * s, lib.w - 16 * s, lib.h - 140 * s};
    if (a.ui.hover(list)) st.list_scroll = std::max(0.0f, st.list_scroll - a.in.wheel * 40 * s);
    float y = list.y - st.list_scroll;
    std::string open_id;
    draw::clip(&list);
    for (auto& k : ART_KINDS) {
        auto v = arts_of(k.id, false);
        a.text.draw(Font::Bold, 13 * s, strf("%s (%zu)", tr(k.label).c_str(), v.size()), {list.x + 6 * s, y + 6 * s}, a.theme().accent);
        y += 28 * s;
        for (Art* x : v) {
            Box r{list.x, y, list.w, 40 * s};
            bool cur = x->id == art.id;
            bool h = a.ui.hover(r) && list.contains(a.in.mouse);
            if (h) a.ui.hovering = true;
            draw::round_box(r, 8 * s, with_alpha(cur ? a.theme().accent : hex(0xffffff), cur ? 0.28f : (h ? 0.08f : 0.0f)));
            Box th{r.x + 6 * s, r.y + 4 * s, 32 * s, 32 * s};
            checker(th, 8 * s);
            Art& shown = cur ? art : *x;
            draw_art(shown, "idle", a.time, th);
            a.text.draw(cur ? Font::Bold : Font::Regular, 14 * s, cur ? art.name : x->name, {th.right() + 10 * s, r.y + 11 * s}, pal::text);
            if (h && a.in.released && !cur) open_id = x->id;
            y += 42 * s;
        }
        y += 6 * s;
    }
    draw::clip(nullptr);
    st.list_scroll = std::clamp(st.list_scroll, 0.0f, std::max(0.0f, y + st.list_scroll - list.y - list.h));
    float bw = (lib.w - 30 * s) / 2;
    if (a.ui.button("st_new", {lib.x + 10 * s, lib.bottom() - 120 * s, lib.w - 20 * s, 42 * s}, "+ Nouveau dessin", Style::Primary, true, 15)) {
        st.new_open = true;
        for (size_t i = 0; i < ART_KINDS.size(); i++) if (art.kind == ART_KINDS[i].id) st.new_kind = int(i);
    }
    if (a.ui.button("st_dup", {lib.x + 10 * s, lib.bottom() - 70 * s, bw, 40 * s}, "Dupliquer", Style::Normal, true, 14)) {
        studio_save(a);
        Art copy = art;
        copy.tex = nullptr;
        copy.id.clear();
        copy.name += tr(" (copie)");
        if (st.edit.tex) SDL_DestroyTexture(st.edit.tex);
        st.edit = copy;
        st.edit.dirty = true;
        studio_save(a);
        a.notify(tr("Copie : ") + st.edit.name);
    }
    if (a.ui.button("st_del", {lib.x + 20 * s + bw, lib.bottom() - 70 * s, bw, 40 * s}, st.confirm_delete ? "Confirmer ?" : "Supprimer", Style::Danger, true, 14)) {
        if (!st.confirm_delete) st.confirm_delete = true;
        else {
            std::error_code ec;
            fs::remove(art_dir() / (art.id + ".json"), ec);
            fs::remove(art_dir() / (art.id + ".png"), ec);
            if (Art* old = find_art(art.id); old && old->tex) SDL_DestroyTexture(old->tex);
            g_arts.erase(art.id);
            register_art_sprites(a.sprites);
            a.notify(tr("Dessin supprim\xC3\xA9 : ") + art.name);
            st.loaded = false;
            st.modified = false;
            st.confirm_delete = false;
            return;
        }
    }

    // ── tools ──
    a.ui.panel(tools);
    float ty = tools.y + 10 * s;
    for (size_t i = 0; i < STUDIO_TOOLS.size(); i++) {
        Box r{tools.x + 8 * s, ty, tools.w - 16 * s, 38 * s};
        if (a.ui.button("tool_" + std::to_string(i), r, strf("%s (%s)", tr(STUDIO_TOOLS[i].first).c_str(), STUDIO_TOOLS[i].second), int(i) == st.tool ? Style::Primary : Style::Normal, true, 13)) st.tool = int(i);
        ty += 42 * s;
    }
    ty += 8 * s;
    auto small_toggle = [&](const char* id, const char* label, bool& v) {
        Box r{tools.x + 8 * s, ty, tools.w - 16 * s, 30 * s};
        if (a.ui.button(id, r, label, v ? Style::Primary : Style::Ghost, true, 12)) v = !v;
        ty += 34 * s;
    };
    small_toggle("st_mirror", "Miroir", st.mirror);
    small_toggle("st_grid", "Grille", st.grid);
    small_toggle("st_onion", "Pelure", st.onion);
    ty += 8 * s;
    auto action_button = [&](const char* id, const char* label) {
        Box r{tools.x + 8 * s, ty, tools.w - 16 * s, 30 * s};
        ty += 34 * s;
        return a.ui.button(id, r, label, Style::Normal, true, 12);
    };
    if (action_button("st_undo", "Annuler") || (!typing && ctrl && a.in.key(SDLK_Z) && !(mods & SDL_KMOD_SHIFT))) {
        if (!st.undo.empty()) { st.redo.push_back({art.anims, art.size}); art.anims = st.undo.back().anims; art.size = st.undo.back().size; st.undo.pop_back(); studio_changed(a); }
    }
    if (action_button("st_redo", "R\xC3\xA9tablir") || (!typing && ctrl && (a.in.key(SDLK_Y) || (a.in.key(SDLK_Z) && (mods & SDL_KMOD_SHIFT))))) {
        if (!st.redo.empty()) { st.undo.push_back({art.anims, art.size}); art.anims = st.redo.back().anims; art.size = st.redo.back().size; st.redo.pop_back(); studio_changed(a); }
    }
    std::vector<Pixel>& fr = studio_frame(a);
    if (action_button("st_fliph", "Retourner H")) {
        studio_push_undo(a);
        for (int yy = 0; yy < n; yy++) std::reverse(fr.begin() + size_t(yy) * n, fr.begin() + size_t(yy + 1) * n);
    }
    if (action_button("st_flipv", "Retourner V")) {
        studio_push_undo(a);
        for (int yy = 0; yy < n / 2; yy++) std::swap_ranges(fr.begin() + size_t(yy) * n, fr.begin() + size_t(yy + 1) * n, fr.begin() + size_t(n - 1 - yy) * n);
    }
    if (action_button("st_rot", "Tourner")) {
        studio_push_undo(a);
        std::vector<Pixel> r(fr.size());
        for (int yy = 0; yy < n; yy++)
            for (int xx = 0; xx < n; xx++) r[size_t(xx) * n + (n - 1 - yy)] = fr[size_t(yy) * n + xx];
        fr = r;
    }
    if (action_button("st_clear", "Effacer")) { studio_push_undo(a); std::fill(fr.begin(), fr.end(), 0); }
    if (action_button("st_import", "Importer\xE2\x80\xA6")) a.choose_image("studio-import");
    for (auto& [purpose, path] : a.in.files) {
        if (purpose == "dialog-error") a.notify("Pas de s\xC3\xA9lecteur de fichiers ici : glisse l'image sur la fen\xC3\xAAtre.");
        else if (purpose == "studio-import" || purpose == "drop") studio_import(a, path);
    }
    if (!typing && !ctrl)
        for (size_t i = 0; i < STUDIO_TOOLS.size(); i++)
            if (a.in.key(SDL_Keycode(std::tolower(STUDIO_TOOLS[i].second[0])))) st.tool = int(i);

    // ── canvas ── (the frame again: an import may have replaced the frames)
    std::vector<Pixel>& frc = studio_frame(a);
    ArtAnim& an = studio_anim(a);
    const int ai = int(&an - art.anims.data());
    const float strip_h = 150 * s;
    float C = std::floor(std::min(mid.w, mid.h - strip_h - 16 * s) / n) * n;
    float cell = C / n;
    Box canvas{std::floor(mid.x + (mid.w - C) / 2), mid.y, C, C};
    draw::shadow({canvas.x, canvas.y + 8 * s, canvas.w, canvas.h}, 6 * s, 24 * s, hex(0x000000, 120));
    checker(canvas, std::max(cell, 8 * s));
    if (st.onion && st.frame > 0) draw_art_frame_k(art, ai, st.frame - 1, canvas, 0.3f);
    draw_art_frame_k(art, ai, st.frame, canvas);
    if (st.grid && cell >= 6 * s) {
        for (int i = 1; i < n; i++) {
            Rgba gc = hex(0x000000, i % 8 == 0 ? 90 : 40);
            draw::rect({canvas.x + i * cell, canvas.y, 1, canvas.h}, gc);
            draw::rect({canvas.x, canvas.y + i * cell, canvas.w, 1}, gc);
        }
    }
    if (st.mirror) draw::rect({canvas.center().x - 1, canvas.y, 2, canvas.h}, hex(0x5ee7ff, 160));
    if (art.kind == "frame") {   // the 3 × 3 cut of a frame
        for (int i = 1; i <= 2; i++) {
            draw::rect({canvas.x + canvas.w * i / 3, canvas.y, 1, canvas.h}, hex(0xff9ec0, 160));
            draw::rect({canvas.x, canvas.y + canvas.h * i / 3, canvas.w, 1}, hex(0xff9ec0, 160));
        }
    }
    int px = int(std::floor((a.in.mouse.x - canvas.x) / cell)), py = int(std::floor((a.in.mouse.y - canvas.y) / cell));
    bool on = !modal && canvas.contains(a.in.mouse);
    if (on) {
        a.ui.hovering = true;
        draw::rect({canvas.x + px * cell, canvas.y + py * cell, cell, cell}, with_alpha(st.tool == 1 ? hex(0xffffff) : st.color, 0.5f));
        draw::round_frame({canvas.x + px * cell, canvas.y + py * cell, cell, cell}, 1, std::max(1.0f, s), hex(0xffffff, 200));
    }
    const bool erase = st.tool == 1 || a.in.rdown;
    const Pixel paint = erase ? 0 : pack(st.color);
    if (on && (a.in.pressed || a.in.rpressed)) {
        st.stroke = true;
        if (st.tool == 3) {   // colour picker
            Pixel c = frc[size_t(py) * n + px];
            if (c >> 24) { st.color = unpack(c); rgb_to_hsv(st.color, st.hue, st.sat, st.val); }
            st.stroke = false;
        } else {
            studio_push_undo(a);
            st.start_x = st.last_x = px;
            st.start_y = st.last_y = py;
            st.before = frc;
            if (st.tool == 2 && !a.in.rpressed) { flood_fill(frc, n, px, py, paint); st.stroke = false; }
            else if (st.tool <= 1 || a.in.rpressed) plot(frc, n, px, py, paint, st.mirror);
        }
    }
    if (st.stroke && (a.in.down || a.in.rdown)) {
        int cx = std::clamp(px, 0, n - 1), cy = std::clamp(py, 0, n - 1);
        if (st.tool <= 1 || st.tool == 2 || st.tool == 3 || a.in.rdown) {
            if (cx != st.last_x || cy != st.last_y) plot_line(frc, n, st.last_x, st.last_y, cx, cy, paint, st.mirror);
        } else {
            frc = st.before;
            if (st.tool == 4) plot_line(frc, n, st.start_x, st.start_y, cx, cy, paint, st.mirror);
            else plot_rect(frc, n, st.start_x, st.start_y, cx, cy, paint, st.mirror);
        }
        st.last_x = cx;
        st.last_y = cy;
        studio_changed(a);
    }
    if (!a.in.down && !a.in.rdown) st.stroke = false;

    // ── animation strip ──
    Box strip{mid.x, canvas.bottom() + 16 * s, mid.w, mid.bottom() - canvas.bottom() - 16 * s};
    a.ui.panel(strip, 12);
    const ArtKind& kind = art_kind(art.kind);
    std::vector<std::string> anim_labels;
    int anim_sel = 0;
    for (size_t i = 0; i < kind.anims.size(); i++) {
        anim_labels.push_back(kind.anims[i].second);
        if (st.anim == kind.anims[i].first) anim_sel = int(i);
    }
    float aw = std::min(strip.w - 350 * s, 120 * s * anim_labels.size());
    int ns = a.ui.segmented("st_anim", {strip.x + 10 * s, strip.y + 10 * s, aw, 32 * s}, anim_labels, anim_sel, 13);
    if (ns != anim_sel) { st.anim = kind.anims[ns].first; st.frame = 0; }
    // Speed and loop.
    std::vector<std::string> fps_names;
    const std::vector<float> FPS = {1, 2, 4, 6, 8, 10, 12, 15, 20, 24, 30};
    int fi = 0;
    for (size_t i = 0; i < FPS.size(); i++) { fps_names.push_back(strf("%g img/s", FPS[i])); if (std::abs(FPS[i] - an.fps) < 0.01f) fi = int(i); }
    int nf = a.ui.cycler("st_fps", {strip.right() - 330 * s, strip.y + 10 * s, 222 * s, 32 * s}, "Vitesse", fps_names, fi, 13);
    if (nf != fi) { an.fps = FPS[nf]; studio_changed(a); }
    if (a.ui.button("st_loop", {strip.right() - 100 * s, strip.y + 10 * s, 90 * s, 32 * s}, an.loop ? "En boucle" : "Une fois", an.loop ? Style::Primary : Style::Normal, true, 12)) { an.loop = !an.loop; studio_changed(a); }
    // Frames.
    float fx = strip.x + 10 * s, fy = strip.y + 52 * s, fs = strip.h - 62 * s;
    for (int k = 0; k < int(an.frames.size()); k++) {
        Box r{fx + k * (fs + 6 * s), fy, fs, fs};
        if (r.right() > strip.right() - 250 * s) break;
        bool cur = k == st.frame, h = a.ui.hover(r);
        if (h) a.ui.hovering = true;
        checker(r, 6 * s);
        draw_art_frame_k(art, ai, k, r);
        draw::round_frame(r, 4 * s, cur ? 3 * s : 1, cur ? a.theme().accent : with_alpha(hex(0xffffff), h ? 0.5f : 0.15f));
        a.text.draw(Font::Bold, 11 * s, std::to_string(k + 1), {r.x + 4 * s, r.y + 2 * s}, hex(0x10141c));
        if (h && a.in.released) st.frame = k;
    }
    Box fb{strip.right() - 240 * s, fy, 230 * s, fs};
    float bw3 = (fb.w - 12 * s) / 3, bh2 = (fb.h - 6 * s) / 2;
    if (a.ui.button("st_fadd", {fb.x, fb.y, bw3, bh2}, "+ Vide", Style::Normal, true, 12)) {
        studio_push_undo(a);
        an.frames.insert(an.frames.begin() + st.frame + 1, std::vector<Pixel>(size_t(n) * n, 0));
        st.frame++;
    }
    if (a.ui.button("st_fdup", {fb.x + bw3 + 6 * s, fb.y, bw3, bh2}, "+ Copie", Style::Normal, true, 12)) {
        studio_push_undo(a);
        an.frames.insert(an.frames.begin() + st.frame + 1, an.frames[st.frame]);
        st.frame++;
    }
    if (a.ui.button("st_fdel", {fb.x + 2 * (bw3 + 6 * s), fb.y, bw3, bh2}, "Retirer", Style::Danger, an.frames.size() > 1 || ai > 0, 12)) {
        studio_push_undo(a);
        an.frames.erase(an.frames.begin() + st.frame);
        st.frame = std::max(0, st.frame - 1);
    }
    if (a.ui.button("st_fl", {fb.x, fb.y + bh2 + 6 * s, bw3, bh2}, "\xE2\x86\x90", Style::Ghost, st.frame > 0, 14)) {
        studio_push_undo(a);
        std::swap(an.frames[st.frame], an.frames[st.frame - 1]);
        st.frame--;
    }
    if (a.ui.button("st_fr", {fb.x + bw3 + 6 * s, fb.y + bh2 + 6 * s, bw3, bh2}, "\xE2\x86\x92", Style::Ghost, st.frame + 1 < int(an.frames.size()), 14)) {
        studio_push_undo(a);
        std::swap(an.frames[st.frame], an.frames[st.frame + 1]);
        st.frame++;
    }
    if (a.ui.button("st_play", {fb.x + 2 * (bw3 + 6 * s), fb.y + bh2 + 6 * s, bw3, bh2}, st.playing ? "Pause" : "Lire", Style::Ghost, true, 12)) st.playing = !st.playing;
    if (!typing && !modal) {
        if (a.in.key(SDLK_LEFT) && !an.frames.empty()) st.frame = (st.frame + int(an.frames.size()) - 1) % int(an.frames.size());
        if (a.in.key(SDLK_RIGHT) && !an.frames.empty()) st.frame = (st.frame + 1) % int(an.frames.size());
        if (a.in.key(SDLK_SPACE)) st.playing = !st.playing;
    }

    // ── right panel ──
    a.ui.panel(right);
    float x = right.x + 18 * s, w = right.w - 36 * s;
    y = right.y + 12 * s;
    a.text.draw(Font::Bold, 12 * s, st.modified ? "Nom  \xE2\x80\xA2 modifi\xC3\xA9 (enregistr\xC3\xA9 en changeant de dessin)" : "Nom", {x, y}, pal::dim);
    if (a.ui.text_field("st_name", {x, y + 16 * s, w, 34 * s}, art.name, "Nom du dessin", 15)) st.modified = true;
    y += 58 * s;
    std::vector<std::string> kinds;
    int ki = 0;
    for (size_t i = 0; i < ART_KINDS.size(); i++) { kinds.push_back(ART_KINDS[i].label); if (art.kind == ART_KINDS[i].id) ki = int(i); }
    int nk = a.ui.cycler("st_kind", {x, y, w, 30 * s}, "Type", kinds, ki, 13);
    if (nk != ki) {   // new animations may be added: the references above are stale, next frame
        studio_push_undo(a);
        art.kind = ART_KINDS[nk].id;
        art.complete();
        st.anim = art_kind(art.kind).anims[0].first;
        st.frame = 0;
        a.ui.blocked = false;
        return;
    }
    const std::vector<int> SIZES = {16, 24, 32, 48, 64};
    std::vector<std::string> size_names;
    int si = 0;
    for (size_t i = 0; i < SIZES.size(); i++) { size_names.push_back(strf("%d px", SIZES[i])); if (SIZES[i] == n) si = int(i); }
    int nsz = a.ui.cycler("st_size", {x, y + 36 * s, w, 30 * s}, "Taille", size_names, si, 13);
    if (nsz != si) {   // every frame resampled (nearest pixel)
        studio_push_undo(a);
        int m = SIZES[nsz];
        for (auto& an2 : art.anims)
            for (auto& f : an2.frames) {
                std::vector<Pixel> g(size_t(m) * m);
                for (int yy = 0; yy < m; yy++)
                    for (int xx = 0; xx < m; xx++) g[size_t(yy) * m + xx] = f[size_t(yy * n / m) * n + xx * n / m];
                f = g;
            }
        art.size = m;
        studio_changed(a);
        a.ui.blocked = false;
        return;   // the canvas uses the old size this frame
    }
    y += 74 * s;
    if (art.kind == "piece") {
        if (a.ui.toggle("st_stone", {x, y, w, 28 * s}, "Sur le socle (noir ou blanc)", art.on_stone, 14)) studio_changed(a);
        y += 34 * s;
    } else {
        const char* help = art.kind == "frame" ? "Le cadre est coup\xC3\xA9 en 3 \xC3\x97 3 : coins, bords, centre."
                         : art.kind == "hole" ? "\xC2\xAB Apparition \xC2\xBB : jou\xC3\xA9" "e une fois quand le trou se creuse."
                         : art.kind == "tile" ? "Une case du plateau (claire, fonc\xC3\xA9" "e ou sp\xC3\xA9" "ciale)."
                         : "Pos\xC3\xA9 sur le plateau ou autour, dans l'\xC3\xA9" "diteur de puzzles.";
        a.text.draw(Font::Regular, 12 * s, help, {x, y + 6 * s}, pal::faint);
        y += 34 * s;
    }
    // Colour.
    Box cp{x, y, w - 70 * s, 168 * s};
    color_picker(a, cp, st.color, st.hue, st.sat, st.val, st.drag, "st");
    Box cur{cp.right() + 12 * s, y, 58 * s, 58 * s};
    checker(cur, 8 * s);
    draw::rect(cur, st.color);
    a.text.draw(Font::Regular, 11 * s, color_string(st.color), {cur.center().x, cur.bottom() + 4 * s}, pal::dim, Align::Center);
    y += 176 * s;
    const int PC = 11;
    float sw = (w - (PC - 1) * 4 * s) / PC;
    for (size_t i = 0; i <= STUDIO_PALETTE.size(); i++) {
        Box c{x + (i % PC) * (sw + 4 * s), y + (i / PC) * (sw + 4 * s), sw, sw};
        bool transparent = i == STUDIO_PALETTE.size();
        if (transparent) { checker(c, sw / 4); }
        else draw::round_box(c, 4 * s, hex(STUDIO_PALETTE[i]));
        bool h = a.ui.hover(c);
        if (h) { a.ui.hovering = true; draw::round_frame(c, 4 * s, 2 * s, hex(0xffffff)); }
        if (h && a.in.released) {
            st.color = transparent ? Rgba{0, 0, 0, 0} : hex(STUDIO_PALETTE[i]);
            rgb_to_hsv(st.color, st.hue, st.sat, st.val);
            if (transparent) st.tool = 1;
        }
    }
    y += float((STUDIO_PALETTE.size() + PC) / PC) * (sw + 4 * s) + 6 * s;
    // Preview.
    Box pv{x, y, w, std::max(60 * s, right.bottom() - y - 70 * s)};
    double t = st.playing ? a.time : st.frame / std::max(0.1f, an.fps) + 0.001;
    if (!an.loop && st.playing) t = std::fmod(a.time, an.duration() + 0.8);
    art_preview(a, art, pv, st.anim, t);
    draw::round_frame(pv, 6 * s, 1, pal::panel_border);
    if (a.ui.button("st_save", {x, right.bottom() - 58 * s, w, 44 * s}, "Enregistrer", Style::Primary, true, 16)) {
        studio_save(a);
        a.notify(tr("Enregistr\xC3\xA9 : assets/art/") + art.id + ".png");
    }
    if (!typing && ctrl && a.in.key(SDLK_S)) { studio_save(a); a.notify("Enregistr\xC3\xA9"); }
    a.ui.blocked = false;

    if (!open_id.empty()) studio_open(a, open_id);

    // ── the "new drawing" dialog ──
    if (st.new_open) {
        draw::rect({0, 0, float(a.w), float(a.h)}, hex(0x000000, 160));
        Box d{a.w * 0.5f - 330 * s, a.h * 0.5f - 160 * s, 660 * s, 320 * s};
        a.ui.panel(d, 20, hex(0x1a202b));
        a.text.draw(Font::Black, 24 * s, "Nouveau dessin", {d.x + 26 * s, d.y + 22 * s}, pal::text);
        std::vector<std::string> kl;
        for (auto& k : ART_KINDS) kl.push_back(k.label);
        a.text.draw(Font::Regular, 15 * s, "Type", {d.x + 26 * s, d.y + 82 * s}, pal::dim);
        st.new_kind = a.ui.segmented("nw_kind", {d.x + 120 * s, d.y + 74 * s, d.w - 146 * s, 36 * s}, kl, st.new_kind, 14);
        a.text.draw(Font::Regular, 15 * s, "Taille", {d.x + 26 * s, d.y + 138 * s}, pal::dim);
        st.new_size = a.ui.segmented("nw_size", {d.x + 120 * s, d.y + 130 * s, d.w - 146 * s, 36 * s}, size_names, st.new_size, 14);
        a.text.draw(Font::Regular, 13 * s, ART_KINDS[st.new_kind].id == std::string("frame") ? "Un cadre : une taille multiple de 3 (24 ou 48) se coupe proprement en 3 \xC3\x97 3."
                                                                                            : "16 ou 32 pixels : un vrai style pixel art ; 64 : plus de d\xC3\xA9tails.",
                    {d.x + 26 * s, d.y + 186 * s}, pal::faint);
        if (a.ui.button("nw_ok", {d.right() - 200 * s, d.bottom() - 70 * s, 174 * s, 48 * s}, "Cr\xC3\xA9" "er", Style::Primary) || a.in.key(SDLK_RETURN)) {
            st.new_open = false;
            studio_new(a, ART_KINDS[st.new_kind].id, SIZES[st.new_size]);
        }
        if (a.ui.button("nw_cancel", {d.right() - 390 * s, d.bottom() - 70 * s, 174 * s, 48 * s}, "Annuler", Style::Ghost) || a.in.key(SDLK_ESCAPE)) {
            st.new_open = false;
            a.in.eat(SDLK_ESCAPE);
        }
    }
}

// ── tab "Plateaux" ──
void studio_theme_save(App& a) {
    auto& st = a.studio;
    if (!st.theme_loaded) return;
    Theme& t = st.theme;
    if (t.file.empty()) {
        std::string base = slug(t.name), id = base;
        for (int k = 2; fs::exists(g_paths.assets / "themes" / (id + ".json")); k++) id = base + "_" + std::to_string(k);
        t.id = id;
        t.file = id + ".json";
    }
    if (!write_file(g_paths.assets / "themes" / t.file, theme_to_json(t).dump(2))) { a.notify("Impossible d'enregistrer le th\xC3\xA8me."); return; }
    a.themes = load_themes(g_paths.assets / "themes");
    a.board_textures.clear();
    st.theme_modified = false;
}
void studio_theme_open(App& a, const Theme& t) {
    auto& st = a.studio;
    if (st.theme_modified) studio_theme_save(a);
    st.theme = t;
    st.theme_loaded = true;
    st.theme_modified = false;
    st.confirm_theme_delete = false;
    st.tex_changed = a.time;
}

void studio_boards(App& a) {
    const float s = a.s;
    auto& st = a.studio;
    if (!st.theme_loaded) studio_theme_open(a, a.theme());
    Theme& t = st.theme;
    const float margin = 26 * s, top = 150 * s;
    Box lib{margin, top, 270 * s, a.h - top - margin};
    Box right{a.w - margin - 470 * s, top, 470 * s, a.h - top - margin};
    Box mid{lib.right() + 26 * s, top, right.x - lib.right() - 52 * s, a.h - top - margin};

    const float frame = 26 * s;
    float B = std::floor(std::min(mid.w, mid.h) - 2 * frame - 30 * s);
    B = std::floor(B / 8) * 8;
    st.board.area = {std::floor(mid.x + (mid.w - B) / 2), std::floor(mid.y + frame + 4 * s), B, B};

    // ── the themes ──
    a.ui.panel(lib);
    // the list above the two buttons, scrolled with the wheel when it is longer
    const Box list{lib.x, lib.y + 4 * s, lib.w, lib.h - 134 * s};
    const float list_h = a.themes.size() * 48 * s + 12 * s;
    if (a.ui.hover(list)) st.theme_scroll -= a.in.wheel * 48 * s;
    st.theme_scroll = std::clamp(st.theme_scroll, 0.0f, std::max(0.0f, list_h - list.h));
    float y = list.y + 8 * s - st.theme_scroll;
    std::string open;   // the file of the theme clicked (opened at the end: the buttons may reload a.themes)
    draw::clip(&list);
    for (auto& th : a.themes) {
        Box r{lib.x + 8 * s, y, lib.w - 16 * s, 44 * s};
        bool cur = th.file == t.file;
        bool h = a.ui.hover(r) && list.contains(a.in.mouse);
        if (h) a.ui.hovering = true;
        draw::round_box(r, 8 * s, with_alpha(cur ? a.theme().accent : hex(0xffffff), cur ? 0.28f : (h ? 0.08f : 0.0f)));
        Box sw{r.x + 8 * s, r.y + 8 * s, 28 * s, 28 * s};
        const Theme& shown = cur ? t : th;
        draw::rect({sw.x, sw.y, sw.w / 2, sw.h / 2}, shown.light);
        draw::rect({sw.x + sw.w / 2, sw.y, sw.w / 2, sw.h / 2}, shown.dark);
        draw::rect({sw.x, sw.y + sw.h / 2, sw.w / 2, sw.h / 2}, shown.dark);
        draw::rect({sw.x + sw.w / 2, sw.y + sw.h / 2, sw.w / 2, sw.h / 2}, shown.light);
        a.text.draw(cur ? Font::Bold : Font::Regular, 14 * s, shown.name, {sw.right() + 10 * s, r.y + 13 * s}, pal::text);
        if (h && a.in.released && !cur) open = th.file;
        y += 48 * s;
    }
    draw::clip(nullptr);
    if (a.ui.button("th_new", {lib.x + 10 * s, lib.bottom() - 120 * s, lib.w - 20 * s, 42 * s}, "+ Nouveau th\xC3\xA8me", Style::Primary, true, 15)) {
        studio_theme_save(a);
        Theme copy = t;
        copy.file.clear();
        copy.name = t.name + tr(" (copie)");
        st.theme = copy;
        st.theme_modified = true;
        studio_theme_save(a);
        a.notify(tr("Nouveau th\xC3\xA8me : ") + st.theme.name);
    }
    bool can_delete = a.themes.size() > 1;
    if (a.ui.button("th_del", {lib.x + 10 * s, lib.bottom() - 70 * s, lib.w - 20 * s, 40 * s}, st.confirm_theme_delete ? "Confirmer la suppression ?" : "Supprimer ce th\xC3\xA8me", Style::Danger, can_delete, 14)) {
        if (!st.confirm_theme_delete) st.confirm_theme_delete = true;
        else {
            std::error_code ec;
            fs::remove(g_paths.assets / "themes" / t.file, ec);
            a.themes = load_themes(g_paths.assets / "themes");
            a.board_textures.clear();
            st.theme_loaded = false;
            st.theme_modified = false;
            a.notify(tr("Th\xC3\xA8me supprim\xC3\xA9 : ") + t.name);
            return;
        }
    }

    // ── a live board ──
    // The board texture is computed pixel by pixel: while a colour changes,
    // it is rebuilt at most 5 times a second (under a key of its own).
    Theme shown = t;
    shown.id = "__studio_" + std::to_string(int(st.tex_built * 1000));
    if (st.tex_changed > st.tex_built && a.time - st.tex_built > 0.2) {
        a.board_textures.clear();
        st.tex_built = a.time;
        shown.id = "__studio_" + std::to_string(int(st.tex_built * 1000));
    }
    Yolah y0;
    {   // A position with holes and pieces of both sides, one of them shut in.
        uint64_t b = 0, w = 0, e = 0;
        for (int sq : {9, 18, 36, 43}) b |= uint64_t(1) << sq;
        for (int sq : {14, 29, 52, 63}) w |= uint64_t(1) << sq;
        for (int sq : {0, 1, 8, 10, 17, 19, 21, 27, 28, 35, 44, 45, 53, 54, 55, 62, 22, 30, 38, 46, 47})
            if (!((b | w) >> sq & 1)) e |= uint64_t(1) << sq;
        y0.set_state(b, w, e, 4, 4, 8);
    }
    BoardView::Look look;
    a.set_look(look, shown, "human", "dev");
    st.board.draw(a.text, a.board_textures, shown, y0, look, a.time, s);
    if (a.ui.hover(st.board.area) && a.in.released) {   // a click: a hole opens there (to see its animation)
        int sq = st.board.at(a.in.mouse);
        if (sq >= 0) st.board.hole_since[sq] = a.time;
    }
    a.text.draw(Font::Regular, 13 * s, "Clique sur un trou pour revoir son apparition.", {mid.center().x, st.board.area.bottom() + frame + 2 * s}, pal::faint, Align::Center);

    // ── settings ──
    a.ui.panel(right);
    float x = right.x + 18 * s, w = right.w - 36 * s;
    y = right.y + 12 * s;
    a.text.draw(Font::Bold, 12 * s, st.theme_modified ? "Nom  \xE2\x80\xA2 modifi\xC3\xA9" : "Nom", {x, y}, pal::dim);
    if (a.ui.text_field("th_name", {x, y + 16 * s, w, 34 * s}, t.name, "Nom du th\xC3\xA8me", 15)) st.theme_modified = true;
    y += 58 * s;
    const std::vector<std::pair<std::string, std::string>> PATTERNS = {{"wood", "Bois"}, {"marble", "Marbre"}, {"stone", "Pierre"}, {"neon", "N\xC3\xA9on"}, {"flat", "Uni"}};
    std::vector<std::string> pl;
    int pi = 0;
    for (size_t i = 0; i < PATTERNS.size(); i++) { pl.push_back(PATTERNS[i].second); if (PATTERNS[i].first == t.pattern) pi = int(i); }
    int np = a.ui.segmented("th_pat", {x, y, w, 30 * s}, pl, pi, 13);
    if (np != pi) { t.pattern = PATTERNS[np].first; st.theme_modified = true; st.tex_changed = a.time; }
    y += 36 * s;
    std::vector<std::string> strengths = {"Motif discret", "Motif l\xC3\xA9ger", "Motif moyen", "Motif marqu\xC3\xA9", "Motif fort"};
    const float STRENGTH[] = {0.15f, 0.3f, 0.5f, 0.75f, 1.0f};
    int sti = 0;
    for (int i = 0; i < 5; i++) if (std::abs(STRENGTH[i] - t.strength) < std::abs(STRENGTH[sti] - t.strength)) sti = i;
    int nst = a.ui.cycler("th_str", {x, y, w, 30 * s}, "Motif", strengths, sti, 13);
    if (nst != sti) { t.strength = STRENGTH[nst]; st.theme_modified = true; st.tex_changed = a.time; }
    y += 38 * s;
    // The drawings of the workshop.
    struct Slot { const char* label; const char* kind; std::string* id; };
    Slot slots[] = {{"Case claire", "tile", &t.tile_light}, {"Case fonc\xC3\xA9" "e", "tile", &t.tile_dark}, {"Trous", "hole", &t.hole_art}, {"Cadre", "frame", &t.frame_art}};
    for (auto& sl : slots) {
        std::vector<std::string> names = {"Aucun (couleurs)"}, ids = {""};
        int idx = 0;
        for (Art* x2 : arts_of(sl.kind)) { names.push_back(x2->name); ids.push_back(x2->id); if (x2->id == *sl.id) idx = int(ids.size()) - 1; }
        int ni = a.ui.cycler(std::string("th_art_") + sl.label, {x, y, w - 84 * s, 30 * s}, sl.label, names, idx, 13);
        if (ni != idx) { *sl.id = ids[ni]; st.theme_modified = true; }
        if (a.ui.button(std::string("th_edit_") + sl.label, {x + w - 76 * s, y, 76 * s, 30 * s}, sl.id->empty() ? "Dessiner" : "\xC3\x89" "diter", Style::Normal, true, 12)) {
            studio_theme_save(a);
            if (sl.id->empty()) {   // a new drawing of this kind, then used by the theme
                studio_new(a, sl.kind, sl.kind == std::string("frame") ? 24 : 16);
                *sl.id = st.edit.id;
                st.theme_modified = true;
                studio_theme_save(a);
            } else {
                studio_open(a, *sl.id);
            }
            st.back_to_theme = t.file;
            st.tab = 0;
            return;
        }
        y += 36 * s;
    }
    y += 4 * s;
    // The colours: a grid of swatches; the selected one is edited below.
    struct Col { const char* label; Rgba* c; bool texture; };
    Col cols[] = {{"Case claire", &t.light, true}, {"Case fonc\xC3\xA9" "e", &t.dark, true}, {"Cadre (haut)", &t.frame_top, false},
                  {"Cadre (bas)", &t.frame_bottom, false}, {"Filet du cadre", &t.frame_line, false}, {"Coordonn\xC3\xA9" "es", &t.coords, false},
                  {"Trou", &t.hole, false}, {"Bord du trou", &t.hole_rim, false}, {"Dernier coup", &t.last_move, false},
                  {"S\xC3\xA9lection", &t.select, false}, {"Coups possibles", &t.legal, false}, {"Conseil", &t.hint, false},
                  {"Accent", &t.accent, false}, {"Fond (haut)", &t.bg_top, false}, {"Fond (bas)", &t.bg_bottom, false}};
    const int NC = int(std::size(cols));
    float cw = (w - 8 * s) / 3, ch = 30 * s;
    for (int i = 0; i < NC; i++) {
        Box r{x + (i % 3) * (cw + 4 * s), y + (i / 3) * (ch + 4 * s), cw, ch};
        bool cur = i == st.color_slot, h = a.ui.hover(r);
        if (h) a.ui.hovering = true;
        draw::round_box(r, 6 * s, with_alpha(hex(0xffffff), cur ? 0.16f : (h ? 0.08f : 0.03f)));
        if (cur) draw::round_frame(r, 6 * s, 2 * s, a.theme().accent);
        Box sw{r.x + 5 * s, r.y + 5 * s, 20 * s, 20 * s};
        checker(sw, 5 * s);
        draw::rect(sw, *cols[i].c);
        a.text.draw(Font::Regular, 11 * s, cols[i].label, {sw.right() + 6 * s, r.y + 8 * s}, pal::text);
        if (h && a.in.released) { st.color_slot = i; rgb_to_hsv(*cols[i].c, st.hue, st.sat, st.val); }
    }
    y += ((NC + 2) / 3) * (ch + 4 * s) + 6 * s;
    Col& cc = cols[std::clamp(st.color_slot, 0, NC - 1)];
    Box cp{x, y, w, std::max(80 * s, right.bottom() - y - 66 * s)};
    if (color_picker(a, cp, *cc.c, st.hue, st.sat, st.val, st.drag, "th")) {
        st.theme_modified = true;
        if (cc.texture) st.tex_changed = a.time;
    }
    if (a.ui.button("th_save", {x, right.bottom() - 56 * s, w, 44 * s}, "Enregistrer le th\xC3\xA8me", Style::Primary, true, 16)) {
        studio_theme_save(a);
        a.notify(tr("Th\xC3\xA8me enregistr\xC3\xA9 : assets/themes/") + t.file);
    }
    for (const Theme& th : a.themes)
        if (!open.empty() && th.file == open) { studio_theme_open(a, th); break; }
}

void scene_studio(App& a) {
    const float s = a.s;
    auto& st = a.studio;
    draw_background(a, false);
    a.text.draw_shadowed(Font::Title, 34 * s, "Atelier", {40 * s, 24 * s}, pal::text, Align::Left, hex(0x000000, 120), 3 * s);
    a.text.draw(Font::Regular, 15 * s, st.tab == 0 ? "Dessine les pi\xC3\xA8" "ces, les d\xC3\xA9" "cors, les cases, les trous et les cadres, image par image ; glisse une image sur la fen\xC3\xAAtre pour l'importer."
                                                : "Les th\xC3\xA8mes du plateau : couleurs, motif, et les dessins de l'atelier pour les cases, les trous et le cadre.",
                {42 * s, 74 * s}, pal::dim);
    if (!st.new_open && a.ui.focus.empty() && back_button(a)) {
        if (st.modified) studio_save(a);
        if (st.theme_modified) studio_theme_save(a);
        Scene back = st.return_to;
        st.return_to = Scene::Menu;
        a.go(back);
        return;
    }
    int nt = a.ui.tabs("st_tabs", {40 * s, 104 * s, 420 * s, 36 * s}, {"Dessins", "Plateaux"}, st.tab);
    if (nt != st.tab) {
        if (st.modified) studio_save(a);
        if (st.theme_modified) studio_theme_save(a);
        if (nt == 1 && !st.back_to_theme.empty()) {   // back to the theme that opened the drawing
            for (auto& th : a.themes)
                if (th.file == st.back_to_theme) studio_theme_open(a, th);
            st.back_to_theme.clear();
        }
        st.tab = nt;
        a.ui.focus.clear();
    }
    if (st.tab == 0) studio_drawings(a);
    else studio_boards(a);
}

}   // namespace yapp

// ─── @@MAIN ─────────────────────────────────────────────────────────────────
// SDL calls SDL_AppInit once, then, until one of them returns something else
// than SDL_APP_CONTINUE: SDL_AppEvent for every event (mouse, keyboard,
// window), SDL_AppIterate once per frame (logic + drawing); finally SDL_AppQuit.
using namespace yapp;

namespace {
std::ofstream g_null_stream;   // the AI players print a lot: silenced unless --verbose
std::streambuf* g_cout_buf = nullptr;

std::string arg_value(int argc, char** argv, const char* name, const char* def = "") {
    for (int i = 1; i + 1 < argc; i++)
        if (std::string(argv[i]) == name) return argv[i + 1];
    return def;
}
bool arg_flag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; i++)
        if (std::string(argv[i]) == name) return true;
    return false;
}
}   // namespace

SDL_AppResult SDL_AppInit(void** appstate, int argc, char* argv[]) {
#ifdef ENABLE_ONNX
    if (nn::openvino_main(argc, argv)) return SDL_APP_FAILURE;   // a trial does not come back
#endif
    App* a = new App();
    *appstate = a;
    g_app = a;
    a->screenshot = arg_value(argc, argv, "--screenshot");
    std::string size = arg_value(argc, argv, "--size", "1600x900");
    std::sscanf(size.c_str(), "%dx%d", &a->w, &a->h);
    if (!a->screenshot.empty()) {
        // Tests and documentation: no window on screen, software rendering.
#ifdef __APPLE__
        SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");   // macOS: "offscreen" wants OpenGL through EGL
#else
        SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "offscreen");
#endif
        SDL_SetHint(SDL_HINT_RENDER_DRIVER, "software");
        a->frames_left = std::stoi(arg_value(argc, argv, "--frames", "30"));
    }
#ifdef __linux__
    // WSL: Mesa picks llvmpipe (drawing on the processor: 2.5 to 3.5 cores at 60
    // images/s) although the d3d12 driver goes through the graphics card (0.1 to
    // 0.2 core). Kept when the user sets GALLIUM_DRIVER.
    if (a->screenshot.empty() && !std::getenv("GALLIUM_DRIVER") && (std::getenv("WSL_DISTRO_NAME") || std::getenv("WSL_INTEROP")))
        setenv("GALLIUM_DRIVER", "d3d12", 0);
#endif
    SDL_SetAppMetadata("Yolah", APP_VERSION, "fr.yolah.app");
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_Log("SDL_Init: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }
    if (!SDL_CreateWindowAndRenderer("Yolah", a->w, a->h, SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY, &a->window, &a->renderer)) {
        SDL_Log("SDL_CreateWindowAndRenderer: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }
    SDL_SetWindowMinimumSize(a->window, 1024, 600);
    SDL_SetRenderVSync(a->renderer, 1);
    SDL_SetRenderDrawBlendMode(a->renderer, SDL_BLENDMODE_BLEND);
    draw::R = a->renderer;

    init_paths();
    if (!arg_flag(argc, argv, "--verbose")) {
        g_cout_buf = std::cout.rdbuf();
        std::cout.rdbuf(g_null_stream.rdbuf());
    }
    magic::init();
    zobrist::init();
    g_text = &a->text;
    if (!a->text.load(g_paths.assets / "fonts")) {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Yolah", (tr("Polices introuvables dans ") + (g_paths.assets / "fonts").string()).c_str(), a->window);
        return SDL_APP_FAILURE;
    }
    {   // a first frame at once: the loading below takes a moment (the drawings)
        SDL_SetRenderDrawColor(a->renderer, 14, 16, 24, 255);
        SDL_RenderClear(a->renderer);
        int ww = 0, wh = 0;
        SDL_GetCurrentRenderOutputSize(a->renderer, &ww, &wh);
        const float fs = std::max(18.0f, wh / 28.0f);
        a->text.draw(Font::Title, fs * 1.8f, "Yolah", {ww * 0.5f, wh * 0.42f}, Rgba{235, 225, 200, 255}, Align::Center);
        a->text.draw(Font::Regular, fs, "Chargement…", {ww * 0.5f, wh * 0.42f + fs * 2.6f}, Rgba{170, 170, 185, 255}, Align::Center);
        SDL_RenderPresent(a->renderer);
    }
    a->themes = load_themes(g_paths.assets / "themes");
    a->sprites = load_sprites(g_paths.assets / "sprites" / "sprites.json");
    a->piece_sets = load_piece_sets(g_paths.assets / "sprites" / "sets.json");
    add_set_sprites(a->sprites, a->piece_sets);
    a->roster = load_roster(g_paths.assets / "ai_roster.json");
    {
        const double t0 = now_seconds();
        g_art_sync = !arg_value(argc, argv, "--screenshot").empty();
        load_arts();
        if (std::getenv("YOLAH_FPS")) std::fprintf(stderr, "drawings: %zu described in %.2f s\n", g_arts.size(), now_seconds() - t0);
    }
    register_art_sprites(a->sprites);
    for (int k = 1; k <= ARMOR_LEVELS; k++) {   // the armours (App::sprite maps fig_human onto them)
        const std::string id = "fig_human_a" + std::to_string(k);
        if (!find_art(id)) continue;
        SpriteDef sp;
        sp.id = sp.art = id;
        sp.name = "Humain";
        sp.category = "Campagne";
        a->sprites.push_back(sp);
    }
    link_sprites(a->sprites);
    a->set_growth();
    a->courses.load(g_paths.assets / "courses" / "ai_courses.json");
    {
        json j = load_json(g_paths.assets / "sprites" / "assignments.json");
        if (j.is_object() && j.contains("players") && j["players"].is_object())
            for (auto& [k, v] : j["players"].items())
                if (v.is_string()) a->assigned[k] = v.get<std::string>();
    }
    {   // The analysis engine.
        json r = load_json(g_paths.assets / "ai_roster.json");
        json an = r.is_object() && r.contains("analysis") ? r["analysis"] : json::object();
        json cfg = load_json(g_paths.root / "config" / jstr(an, "config", "search_study/dev_final.cfg"));
        if (cfg.is_object()) {
            if (an.contains("overrides"))
                for (auto& [k, v] : an["overrides"].items()) cfg[k] = v;
            if (cfg.contains("weights")) cfg["weights"] = resolve_engine_path(cfg["weights"].get<std::string>()).string();
            cfg["verbose"] = false;
            a->game.analyzer.configure(cfg);
        }
    }
    try {
        const json j = load_json(g_paths.prefs / "settings.json");
        if (!j.is_object() && fs::exists(g_paths.prefs / "settings.json")) throw std::runtime_error("not readable");
        a->settings.from_json(j);
    } catch (const std::exception& e) {   // damaged, or a field of the wrong type: the defaults, the file kept aside
        SDL_Log("settings.json: %s; default settings (the file is kept as settings.json.bad)", e.what());
        std::error_code ec;
        fs::copy_file(g_paths.prefs / "settings.json", g_paths.prefs / "settings.json.bad", fs::copy_options::overwrite_existing, ec);
        a->settings = Settings{};
    }
    a->settings_loaded = true;
    a->campaign_look();
    if (!arg_value(argc, argv, "--lang").empty()) a->settings.lang = arg_value(argc, argv, "--lang");
    i18n::lang = a->settings.lang;
    if (arg_flag(argc, argv, "--sound-off")) a->settings.sound = false;   // screenshots of the button
    a->audio.on = a->settings.sound;
    if (a->screenshot.empty()) a->audio.open();   // test runs are silent
    i18n_load(g_paths.assets / "i18n" / "en.json");
    a->cursor_arrow = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_DEFAULT);
    a->cursor_hand = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_POINTER);

    // Export / import of a puzzle without the interface (tests, scripts).
    if (!arg_value(argc, argv, "--export-puzzle").empty()) {
        const std::string id = arg_value(argc, argv, "--export-puzzle"), out = arg_value(argc, argv, "--out", "puzzle.json");
        json j = load_json(g_paths.assets / "puzzles" / (id + ".json"));
        if (!j.is_object()) { std::fprintf(stderr, "no puzzle %s\n", id.c_str()); return SDL_APP_FAILURE; }
        const bool ok = write_file(out, puzzle_export(puzzle_from_json(j, id)).dump(1));
        std::fprintf(stderr, ok ? "exported %s to %s\n" : "cannot write %s to %s\n", id.c_str(), out.c_str());
        return ok ? SDL_APP_SUCCESS : SDL_APP_FAILURE;
    }
    // The editor's "Vérifier" without the interface: a puzzle id, or a .json file.
    if (!arg_value(argc, argv, "--verify-puzzle").empty()) {
        const std::string arg = arg_value(argc, argv, "--verify-puzzle");
        const bool file = fs::path(arg).extension() == ".json";
        json j = load_json(file ? fs::path(arg) : g_paths.assets / "puzzles" / (arg + ".json"));
        if (!j.is_object()) { std::fprintf(stderr, "no puzzle %s\n", arg.c_str()); return SDL_APP_FAILURE; }
        const Puzzle pz = puzzle_from_json(j, file ? fs::path(arg).stem().string() : arg);
        if (auto problem = puzzle_problem(pz); !problem.empty()) { std::fprintf(stderr, "%s\n", problem.c_str()); return SDL_APP_FAILURE; }
        const double t0 = now_seconds();
        auto job = puzzle_check_start(pz, t0);
        {
            std::unique_lock lk(job->m);
            job->cv.wait(lk, [&] { return job->done.load(); });
        }
        std::printf("%s  (%.2f s)\n", job->text.c_str(), now_seconds() - t0);
        if (!job->details.empty()) std::printf("%s\n", job->details.c_str());
        return SDL_APP_SUCCESS;
    }
    if (const std::string id = arg_value(argc, argv, "--export-level"); !id.empty()) {
        const std::string out = arg_value(argc, argv, "--out", "level.zip");
        for (const Level& l : load_levels()) {
            if (l.id != id) continue;
            std::vector<Puzzle> list;
            for (const auto& pid : l.puzzles)
                if (json j = load_json(g_paths.assets / "puzzles" / (pid + ".json")); j.is_object()) list.push_back(puzzle_from_json(j, pid));
            const bool ok = write_file(out, level_export(l, list));
            std::fprintf(stderr, ok ? "exported %s to %s\n" : "cannot write %s to %s\n", id.c_str(), out.c_str());
            return ok ? SDL_APP_SUCCESS : SDL_APP_FAILURE;
        }
        std::fprintf(stderr, "no level %s\n", id.c_str());
        return SDL_APP_FAILURE;
    }
    if (const std::string file = arg_value(argc, argv, "--import-level"); !file.empty()) {
        int skipped = 0;
        auto r = level_import(fs::path(file), skipped);
        if (auto* err = std::get_if<std::string>(&r)) { std::fprintf(stderr, "%s\n", err->c_str()); return SDL_APP_FAILURE; }
        const Level& l = std::get<Level>(r);
        std::fprintf(stderr, "imported as assets/levels/%s.json: %zu puzzles, %d files left out\n", l.id.c_str(), l.puzzles.size(), skipped);
        return SDL_APP_SUCCESS;
    }
    if (!arg_value(argc, argv, "--import-puzzle").empty()) {
        auto r = puzzle_import(load_json(fs::path(arg_value(argc, argv, "--import-puzzle"))));
        if (auto* err = std::get_if<std::string>(&r)) { std::fprintf(stderr, "%s\n", err->c_str()); return SDL_APP_FAILURE; }
        std::fprintf(stderr, "imported as assets/puzzles/%s.json\n", std::get<Puzzle>(r).id.c_str());
        return SDL_APP_SUCCESS;
    }
    // Start scene (command line).
    std::string scene = arg_value(argc, argv, "--scene", "menu");
    if (const std::string br = arg_value(argc, argv, "--browse"); br == "image") a->choose_image("studio-import");   // the file browser open (tests)
    else if (br == "save") a->choose_save_file("puzzle-save", "Enregistrer le puzzle", g_paths.assets / "puzzles", "debutant_3.json");
    else if (!br.empty()) a->choose_puzzle_file(br == "export", "deux_d_avance.json");
    a->debug_fx = arg_value(argc, argv, "--fx");
    for (std::string c = arg_value(argc, argv, "--clicks"); !c.empty();) {
        App::ScriptClick k{};
        if (std::sscanf(c.c_str(), "%f,%f,%d,%f,%f,%d", &k.x, &k.y, &k.frame, &k.x2, &k.y2, &k.shift) >= 3) a->script_clicks.push_back(k);
        const size_t semi = c.find(';');
        c = semi == std::string::npos ? "" : c.substr(semi + 1);
    }
    a->fixed_dt = arg_flag(argc, argv, "--fixed-dt");
    a->key_log = arg_flag(argc, argv, "--keylog");
    if (a->key_log) std::fprintf(stderr, "video driver: %s; keyboard layout given by the system\n", SDL_GetCurrentVideoDriver());
    if (!arg_value(argc, argv, "--pieces").empty()) a->settings.piece_set = arg_value(argc, argv, "--pieces");   // a set for this run
    // --exploit N[,PURE]: the best Exploit, and the best pure one, to show on the figurine (tests; not saved).
    if (std::string c = arg_value(argc, argv, "--exploit"); !c.empty()) { std::sscanf(c.c_str(), "%d,%d", &a->settings.best_exploit, &a->settings.best_pure); a->no_save = true; a->campaign_look(); }
    // --thunder: the thunder armour won (@@THUNDER; tests, not saved).
    if (arg_flag(argc, argv, "--thunder")) {
        a->settings.thunder.clear();
        for (const char* id : THUNDER_AIS)
            for (const char* c : {":black", ":white"}) a->settings.thunder.push_back(std::string(id) + c);
        a->no_save = true;
        a->campaign_look();
    }
    // --thunder-test: the thunder trial reset for this run, won by any game won against an AI
    // (the celebration, the end card, the armour; nothing saved).
    if (arg_flag(argc, argv, "--thunder-test")) {
        a->settings.thunder.clear();
        a->thunder_test = a->no_save = true;
        a->campaign_look();
    }
    // --powers LEVEL: the powers of that campaign level, for this run only (App::powers_level:
    // the settings' campaign is untouched, so the settings are still saved, records included).
    if (std::string c = arg_value(argc, argv, "--powers"); !c.empty())
        a->powers_level = std::clamp(std::stoi(c), 0, NB_CAMP_LEVELS);
    std::string black = arg_value(argc, argv, "--black"), white = arg_value(argc, argv, "--white");
    if (!black.empty()) a->settings.black = black;
    if (!white.empty()) a->settings.white = white;
    if (arg_flag(argc, argv, "--hint")) a->settings.show_hint = true;
    if (!arg_value(argc, argv, "--time").empty()) a->settings.time_index = std::stoi(arg_value(argc, argv, "--time"));
    if (!arg_value(argc, argv, "--theme").empty()) a->settings.theme = arg_value(argc, argv, "--theme");
    if (std::string m = arg_value(argc, argv, "--mouse"); !m.empty()) std::sscanf(m.c_str(), "%f,%f", &a->in.mouse.x, &a->in.mouse.y);   // screenshots: the mouse there (hover)
    if (!arg_value(argc, argv, "--course").empty()) {   // the course of an AI open (--scroll N: pixels down)
        a->open_course(arg_value(argc, argv, "--course"));
        a->course_scroll = a->course_target = std::stof(arg_value(argc, argv, "--scroll", "0"));
        a->course_seek = arg_value(argc, argv, "--course-anim");
        if (!arg_value(argc, argv, "--anim-time").empty()) a->course_t_offset = std::stof(arg_value(argc, argv, "--anim-time"));
    }
    if (scene == "game") {
        int plies = std::stoi(arg_value(argc, argv, "--plies", "0"));
        int hb = 0, hw = 0;   // --handicap B,W: pieces shut in at the start
        if (std::string h = arg_value(argc, argv, "--handicap"); !h.empty()) std::sscanf(h.c_str(), "%d,%d", &hb, &hw);
        Yolah y = arg_flag(argc, argv, "--baby") ? baby_position() : handicap_position(hb, hw);   // --baby: the Baby Yolah board
        std::mt19937 rng(7);
        for (int i = 0; i < plies && !y.game_over(); i++) {
            auto mv = legal_moves(y);
            y.play(mv[rng() % mv.size()]);
        }
        a->start_game(y);
        if (arg_flag(argc, argv, "--hint")) a->view.hint = true;   // after start_game, which takes the settings' displays
        if (arg_flag(argc, argv, "--intent")) a->view.intent = true;     // the intuitive player's network on the board
        if (arg_flag(argc, argv, "--matters")) a->view.matters = true;
        // --moves: the moves of a given game, up to the first illegal one.
        std::istringstream played(arg_value(argc, argv, "--moves"));
        for (std::string s; played >> s && s.size() == 4;) {
            const Move m(Square((s[1] - '1') * 8 + (s[0] - 'a')), Square((s[3] - '1') * 8 + (s[2] - 'a')));
            if (!is_legal(a->game.match.pos, m)) break;
            a->game.match.play(m);
        }
        // The holes of these moves are not animated.
        a->game.board.hole_since.fill(-100);
        a->game.tab = std::stoi(arg_value(argc, argv, "--tab", "0"));
        // --powers LEVEL: the campaign level the powers count (tests; not saved);
        // --power K[,SQ1[,SQ2]]: power K used at once on those squares (0..63), for screenshots of its effect.
        a->debug_power = arg_value(argc, argv, "--power");   // used at the 3rd frame (the board laid out)
        // --celebrate AI[,EVENT[,LEVEL]]: the celebration of a win over that AI (EVENT 1: a level, 2: the campaign, 3: the thunder trial)
        if (std::string c = arg_value(argc, argv, "--celebrate"); !c.empty()) {
            a->no_save = true;
            std::string id = c.substr(0, c.find(','));
            int ev = 0, lv = 0;
            if (c.find(',') != std::string::npos) std::sscanf(c.c_str() + c.find(',') + 1, "%d,%d", &ev, &lv);
            a->game.campaign = (ev > 0 && ev < 3) || lv > 0;
            a->game.camp_event = ev < 3 ? ev : 0;
            a->game.thunder_event = ev == 3;   // 3: the thunder trial (@@THUNDER)
            a->settings.camp_level = lv;
            a->celebrate(a->ai(id));
        }
    } else if (scene == "setup") {
        a->go(Scene::Setup);
        a->setup_params = arg_value(argc, argv, "--params");   // its settings box open
        a->settings.baby = arg_flag(argc, argv, "--baby");     // the Baby Yolah board chosen
    }
    else if (scene == "themes") {
        a->go(Scene::Themes);
        std::string who = arg_value(argc, argv, "--pick");   // open the sprite picker for this player
        if (!who.empty()) a->open_picker(tr("Figurine de ") + (a->ai(who) ? tr(a->ai(who)->name) : tr("Joueur humain")), a->player_sprite(who).id, who == "human", nullptr);
    }
    else if (scene == "tutorial" || scene == "rules") start_lesson(*a, std::stoi(arg_value(argc, argv, "--lesson", "0")));
    else if (scene == "puzzles") {
        a->go(Scene::Puzzles);
        a->puzzles_ui.open_level = arg_value(argc, argv, "--level");
        a->puzzles_ui.tab = std::stoi(arg_value(argc, argv, "--ptab", "0"));
        if (a->puzzles_ui.tab == 1 && !a->levels.empty()) { a->puzzles_ui.edit = a->levels.front(); a->puzzles_ui.editing = true; }
        std::string pid = arg_value(argc, argv, "--puzzle");
        if (const Puzzle* pz = a->find_puzzle(pid)) {
            Puzzle copy = *pz;
            start_puzzle(*a, copy, "", -1, false);
            if (arg_flag(argc, argv, "--no-intro")) a->game.intro = false;
        }
    }
    else if (scene == "editor") {
        a->go(Scene::Editor);
        // --edit ID: that puzzle open; --ed-tool K: that brush (screenshots)
        if (const Puzzle* pz = a->find_puzzle(arg_value(argc, argv, "--edit"))) editor_open(*a, *pz, "");
        if (std::string k = arg_value(argc, argv, "--ed-tool"); !k.empty()) a->editor.tool = std::stoi(k);
        // --help-step K: the editor's guide open at step K (screenshots)
        if (std::string k = arg_value(argc, argv, "--help-step"); !k.empty()) editor_help_open(*a, std::stoi(k));
        // --decor-window [THEME]: the decoration window open (screenshots)
        if (arg_flag(argc, argv, "--decor-window") || !arg_value(argc, argv, "--decor-window").empty()) {
            a->editor.choose_decor = true;
            a->editor.tool = 5;
            const std::string th = arg_value(argc, argv, "--decor-window");
            a->editor.decor_theme = th.rfind("--", 0) == 0 ? std::string() : th;   // no value: every theme
        }
    }
    else if (scene == "campaign") {   // --camp LEVEL,BEATEN,STARS: a state to show (tests; not saved)
        if (std::string c = arg_value(argc, argv, "--camp"); !c.empty()) {
            a->no_save = true;
            int lv = 0, nb = 0, st = 0;
            std::sscanf(c.c_str(), "%d,%d,%d", &lv, &nb, &st);
            a->settings.camp_level = std::clamp(lv, 0, NB_CAMP_LEVELS);
            a->settings.camp_beaten.clear();
            auto ais = a->campaign_ais();
            for (int i = 0; i < nb && i < int(ais.size()); i++) a->settings.camp_beaten.push_back(ais[i]->id);
            a->settings.camp_stars = st;
            a->campaign_look();
        }
        a->go(Scene::Campaign);
    }
    else if (scene == "studio") {
        a->go(Scene::Studio);
        a->studio.tab = std::stoi(arg_value(argc, argv, "--tab", "0"));
        std::string art = arg_value(argc, argv, "--art");   // open this drawing
        if (find_art(art)) studio_open(*a, art);
    }
    if (arg_flag(argc, argv, "--medals")) {   // test (@@MEDALS): every level solved, medals gold, silver, bronze in turn
        a->no_save = true;
        if (a->levels.empty()) a->reload_puzzles();
        for (size_t i = 0; i < a->levels.size(); i++)
            for (size_t j = 0; j < a->levels[i].puzzles.size(); j++) {
                const std::string& id = a->levels[i].puzzles[j];
                if (!a->solved(id)) a->settings.puzzles_done.push_back(id);
                a->settings.puzzle_hints[id] = i % 3 == 0 ? 0 : i % 3 == 1 ? (j == 0) : 2;
            }
        a->campaign_look();   // the breastplate's medal
    }
    if (std::string c = arg_value(argc, argv, "--celebrate-level"); !c.empty()) {   // test: a level's celebration (1 bronze .. 3 gold)
        a->no_save = true;
        a->level_celebrate(std::clamp(std::atoi(c.c_str()), 1, 3), a->levels.empty() ? std::string("Niveau") : a->levels.front().name, std::stoi(c) == 3 ? 0 : 3, true);
    }
    a->time = now_seconds();
    a->scene_t0 = a->time - 10;
    // The board's figurines, before the first image (at most 2 s: the others will come in).
    const double art_t0 = now_seconds();
    a->prefetch_board();
    while (!pump_arts(0.05) && now_seconds() - art_t0 < 2) SDL_Delay(1);
    if (std::getenv("YOLAH_FPS")) std::fprintf(stderr, "drawings: the board's in %.2f s, %zu MB\n", now_seconds() - art_t0, g_art_stream.bytes >> 20);
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* e) {
    App* a = static_cast<App*>(appstate);
    // Mouse coordinates in rendering pixels (they differ from window
    // coordinates on high-density screens).
    SDL_ConvertEventToRenderCoordinates(a->renderer, e);
    a->last_input = now_seconds();
    switch (e->type) {
    case SDL_EVENT_QUIT: return SDL_APP_SUCCESS;
    case SDL_EVENT_MOUSE_MOTION: a->in.mouse = {e->motion.x, e->motion.y}; break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (e->button.button == SDL_BUTTON_LEFT) { a->in.down = true; a->in.pressed = true; a->in.clicks = e->button.clicks; a->in.mouse = {e->button.x, e->button.y}; }
        if (e->button.button == SDL_BUTTON_RIGHT) { a->in.rdown = true; a->in.rpressed = true; a->in.mouse = {e->button.x, e->button.y}; }
        break;
    case SDL_EVENT_MOUSE_BUTTON_UP:
        if (e->button.button == SDL_BUTTON_LEFT) { a->in.down = false; a->in.released = true; a->in.mouse = {e->button.x, e->button.y}; }
        if (e->button.button == SDL_BUTTON_RIGHT) a->in.rdown = false;
        break;
    // A file dropped on the window (SDL sends one event per file).
    case SDL_EVENT_DROP_FILE:
        if (e->drop.data) a->push_file("drop", e->drop.data);
        break;
    case SDL_EVENT_MOUSE_WHEEL: a->in.wheel += e->wheel.y; break;
    case SDL_EVENT_KEY_DOWN:
        if (!e->key.repeat) a->in.keys.push_back(e->key.key);
        {
            const SDL_Keycode k = e->key.key;
            const bool ctrl = e->key.mod & (SDL_KMOD_CTRL | SDL_KMOD_GUI);
            if (k == SDLK_LEFT || k == SDLK_RIGHT || k == SDLK_HOME || k == SDLK_END || k == SDLK_DELETE || k == SDLK_BACKSPACE
                || (ctrl && (k == SDLK_A || k == SDLK_C || k == SDLK_X || k == SDLK_V || k == SDLK_Z || k == SDLK_Y)))
                a->in.edit_keys.push_back({k, e->key.mod});
        }
        break;
    case SDL_EVENT_TEXT_INPUT: {
        // The US-International layout types ç as the dead key ' then c: Windows gives ç, but
        // under Linux (WSLg, X11 and Wayland compose tables) the same keys give ć. The app is
        // written in French, which has no ć: it becomes ç (and Ć becomes Ç).
        std::string s = e->text.text;
        for (auto [from, to] : {std::pair<const char*, const char*>{"\xC4\x87", "\xC3\xA7"}, {"\xC4\x86", "\xC3\x87"}})
            for (size_t k; (k = s.find(from)) != std::string::npos;) s.replace(k, 2, to);
        a->in.text += s;
        break;
    }
    default: break;
    }
    if (a->key_log) {   // --keylog: what the keyboard sends (a key that types nothing, a wrong character)
        if (e->type == SDL_EVENT_KEY_DOWN)
            std::fprintf(stderr, "key down: scancode %d (%s), keycode 0x%x (%s), mod 0x%x\n", int(e->key.scancode), SDL_GetScancodeName(e->key.scancode),
                         unsigned(e->key.key), SDL_GetKeyName(e->key.key), unsigned(e->key.mod));
        if (e->type == SDL_EVENT_TEXT_INPUT) {
            std::fprintf(stderr, "text: \"%s\" (bytes", e->text.text);
            for (const char* c = e->text.text; *c; c++) std::fprintf(stderr, " %02x", unsigned(uint8_t(*c)));
            std::fprintf(stderr, ")\n");
        }
        if (e->type == SDL_EVENT_TEXT_EDITING) std::fprintf(stderr, "editing (composition): \"%s\"\n", e->edit.text);
    }
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void* appstate) {
    App* a = static_cast<App*>(appstate);
    double t = now_seconds();
    if (a->fixed_dt && a->time > 0) t = a->time + 1.0 / 60;   // --fixed-dt (screenshots): every frame 1/60 s, whatever it takes to draw
    a->dt = std::min(0.1, t - a->time);
    a->time = t;
    SDL_GetRenderOutputSize(a->renderer, &a->w, &a->h);
    a->s = std::min(a->w / DESIGN_W, a->h / DESIGN_H);
    a->ui.s = a->s;
    a->ui.dt = float(a->dt);
    a->ui.hovering = false;
    g_graveyard.reap();
    // the sheets asked for: onto the graphics card in bands of ~1.5 MB, about 4 ms of this frame
    a->prefetch_board();
    const bool arts_done = pump_arts(0.004);
    a->in.files = a->take_files();
    for (const auto& c : a->script_clicks) {   // --clicks
        const bool drag = c.x2 >= 0;
        if (a->frame_no == c.frame) { a->in.mouse = {c.x, c.y}; a->in.down = a->in.pressed = true; if (c.shift) SDL_SetModState(SDL_KMOD_LSHIFT); }
        if (drag && a->frame_no == c.frame + 1) a->in.mouse = {c.x2, c.y2};
        if (a->frame_no == c.frame + (drag ? 3 : 2)) {
            a->in.mouse = drag ? V2{c.x2, c.y2} : V2{c.x, c.y};
            a->in.down = false;
            a->in.released = true;
            if (c.shift) SDL_SetModState(SDL_KMOD_NONE);
        }
    }
    a->frame_no++;
    g_view_lo = 0;   // the board's names (sq_name): scene_game sets Baby Yolah's

    // A scene that returned between draw::clip(&box) and draw::clip(nullptr)
    // (a click that changes scene) must not crop the next frame.
    SDL_SetRenderClipRect(a->renderer, nullptr);
    SDL_SetRenderDrawColor(a->renderer, 0, 0, 0, 255);
    SDL_RenderClear(a->renderer);
    // The course window (@@COURSE) is above the scene: the scene is drawn without the
    // mouse, the clicks, the wheel and the keys, which go to the window.
    Input saved_in;
    const bool course_open = !a->course.empty();
    if (course_open) {
        saved_in = a->in;
        a->in.mouse = {-1e6f, -1e6f};
        a->in.pressed = a->in.released = a->in.down = a->in.rpressed = a->in.rdown = false;
        a->in.wheel = 0;
        a->in.keys.clear();
        a->in.text.clear();
    }
    // The file browser (file_browser) is above the scene in the same way.
    Input saved_browser;
    const bool browser_open = a->browser.open && !course_open;
    if (browser_open) {
        saved_browser = a->in;
        a->in.mouse = {-1e6f, -1e6f};
        a->in.pressed = a->in.released = a->in.down = a->in.rpressed = a->in.rdown = false;
        a->in.wheel = 0;
        a->in.keys.clear();
        a->in.text.clear();
        a->in.edit_keys.clear();
    }
    switch (a->scene) {
    case Scene::Menu: scene_menu(*a); break;
    case Scene::Setup: scene_setup(*a); break;
    case Scene::Game: scene_game(*a); break;
    case Scene::Themes: scene_themes(*a); break;
    case Scene::Tutorial: scene_tutorial(*a); break;
    case Scene::Puzzles: scene_puzzles(*a); break;
    case Scene::Editor: scene_editor(*a); break;
    case Scene::Studio: scene_studio(*a); break;
    case Scene::Campaign: scene_campaign(*a); break;
    }
    if (browser_open) {
        a->in = saved_browser;
        a->ui.hovering = false;
        a->ui.blocked = false;
        file_browser(*a);
    }
    if (a->scene != Scene::Game && a->scene != Scene::Tutorial) {   // (those two update and draw theirs)
        a->fx.update(float(a->dt));
        a->fx.draw(a->text);
    }
    a->celebration.update(float(a->dt));   // over the panels too
    a->celebration.draw(a->text);
    if (course_open) {
        a->in = saved_in;
        a->ui.hovering = false;
        draw_course(*a);
    }
    // A message on the board (a side that must pass) goes as soon as the game is
    // over: the scores take its place.
    if (a->toast_at.x >= 0 && ((a->scene == Scene::Game && a->game.match.over())
                               || (a->scene == Scene::Tutorial && a->tuto.match.over())))
        a->toast.clear();
    // Toast message at the bottom.
    float tk = float(a->time - a->toast_t);
    if (tk < 4.0f && !a->toast.empty()) {
        float al = clamp01(std::min(tk * 5, (4.0f - tk) * 2));
        float s = a->s, fs = a->toast_size * s;
        // On several lines when it is long (a puzzle's hint lists every good move): at most
        // 60 % of the window wide.
        const std::vector<std::string> lines = a->text.wrap(Font::Bold, fs, a->toast, std::min(a->w * 0.6f, 900 * s));
        float tw = 0;
        for (const auto& l : lines) tw = std::max(tw, a->text.width(Font::Bold, fs, l));
        const float lh = a->text.line_height(Font::Bold, fs);
        float w = tw + 2.8f * fs, h = 2.7f * fs + (lines.size() - 1) * lh;
        V2 c = a->toast_at.x >= 0 ? a->toast_at : V2{a->w * 0.5f, a->h - 67 * s};
        Box b{c.x - w / 2, c.y - h / 2 + (1 - al) * 20 * s, w, h};
        const float r = std::min(h / 2, 1.35f * fs);
        draw::shadow({b.x, b.y + 6 * s, b.w, b.h}, r, 20 * s, hex(0x000000, uint8_t(120 * al)));
        draw::round_box(b, r, with_alpha(hex(0x10151d), 0.95f * al));
        draw::round_frame(b, r, 1, with_alpha(pal::accent, 0.6f * al));
        for (size_t i = 0; i < lines.size(); i++)
            a->text.draw(Font::Bold, fs, lines[i], {b.center().x, b.center().y - lines.size() * lh / 2 + i * lh + lh * 0.05f}, with_alpha(pal::text, al), Align::Center);
    }
    // Fade-in after a scene change.
    float fade = 1 - clamp01(float(a->time - a->scene_t0) / 0.25f);
    if (fade > 0) draw::rect({0, 0, float(a->w), float(a->h)}, hex(0x000000, uint8_t(255 * fade)));
    SDL_SetCursor(a->ui.hovering ? a->cursor_hand : a->cursor_arrow);
    // Typed text only arrives while text input is on: on while a field has the focus.
    if (!a->ui.focus.empty() != SDL_TextInputActive(a->window)) {
        if (!a->ui.focus.empty()) SDL_StartTextInput(a->window);
        else SDL_StopTextInput(a->window);
        if (a->key_log) std::fprintf(stderr, "text input %s (field \"%s\")\n", a->ui.focus.empty() ? "off" : "on", a->ui.focus.c_str());
    }

    if (a->frames_left >= 0) {
        if (a->frames_left-- == 0) {
            SDL_Surface* surf = SDL_RenderReadPixels(a->renderer, nullptr);
            if (surf) {
                SDL_SaveBMP(surf, a->screenshot.c_str());
                SDL_DestroySurface(surf);
            }
            return SDL_APP_SUCCESS;
        }
    }
    // At rest (a scene without a game, no effect, nothing touched for a second):
    // 30 images/s instead of 60, the figurines' animations run at 8 to 20.
    const bool calm = arts_done && (a->scene == Scene::Menu || a->scene == Scene::Setup || a->scene == Scene::Themes || a->scene == Scene::Puzzles)
                      && a->course.empty() && a->fx.empty() && a->time - a->last_input > 1.0 && a->time - a->scene_t0 > 0.5 && a->frames_left < 0;
    if (calm) {
        const double left = 1.0 / 30 - (now_seconds() - a->time) - 0.012;   // the present waits for the next refresh (~1/60 s)
        if (left > 0) SDL_Delay(Uint32(left * 1000));
    }
    // Minimised, or hidden behind another window: 10 images/s, for the game to go on. (The
    // present may no longer wait for the screen: without this, the loop would run flat out.)
    if (a->frames_left < 0 && (SDL_GetWindowFlags(a->window) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN | SDL_WINDOW_OCCLUDED))) SDL_Delay(100);
    SDL_RenderPresent(a->renderer);
    if (static const bool show_fps = std::getenv("YOLAH_FPS") != nullptr; show_fps) {   // YOLAH_FPS=1: images per second on stderr, every 2 s
        static double t0 = a->time; static int n = 0;
        if (++n, a->time - t0 >= 2) { std::fprintf(stderr, "%.1f images/s%s\n", n / (a->time - t0), calm ? " (at rest)" : ""); t0 = a->time; n = 0; }
        static double last = now_seconds();   // and every frame slower than 50 ms (a lag)
        const double t = now_seconds();
        if (t - last > 0.05) std::fprintf(stderr, "slow frame: %.0f ms (scene %d)\n", (t - last) * 1000, int(a->scene));
        last = t;
    }
    a->in.pressed = a->in.released = a->in.rpressed = false;
    a->in.wheel = 0;
    a->in.files.clear();
    a->in.keys.clear();
    a->in.text.clear();
    a->in.edit_keys.clear();
    return SDL_APP_CONTINUE;
}

void SDL_AppQuit(void* appstate, SDL_AppResult result) {
    App* a = static_cast<App*>(appstate);
    if (!a) return;
    if (a->screenshot.empty()) a->save_settings();   // test runs leave the user's settings alone
    if (a->screenshot.empty() && a->scene == Scene::Editor && !a->editor.p.id.empty() && editor_dirty(*a)) editor_save(*a);   // the window closed in the editor
    if (a->screenshot.empty() && a->scene == Scene::Studio) {   // or in the Atelier
        if (a->studio.modified) studio_save(*a);
        if (a->studio.theme_modified) studio_theme_save(*a);
    }
    // Everything is saved: the app leaves at once. Stopping the rest could take long: the
    // AI's or the hint's search finishing its step, an old search joined (g_graveyard), and
    // above all a sound server that answers badly (WSL's, after a while: closing the stream
    // or SDL's audio waited some 20 s). The system frees the memory, the threads, the window.
    // The test runs (screenshots) still stop everything in order.
    if (a->screenshot.empty()) { std::cout.flush(); std::cerr.flush(); std::fflush(nullptr); std::_Exit(result == SDL_APP_FAILURE); }
    a->audio.close();
    const bool audio_stuck = a->audio.stuck();
    a->leave_game();
    for (auto& sl : a->game.slot) sl.agent.reset();
    a->course_net.reset();
    stop_art_stream();
    g_graveyard.join_all();
    AiAgent::clear_pool();
    a->text.clear();
    a->board_textures.clear();
    for (auto& sp : a->sprites)
        if (sp.texture) SDL_DestroyTexture(sp.texture);
    if (g_cout_buf) std::cout.rdbuf(g_cout_buf);
    if (audio_stuck) { std::fflush(nullptr); std::_Exit(0); }   // everything saved; SDL's audio still starting on its thread
    delete a;
}
