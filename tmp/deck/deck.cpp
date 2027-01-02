// Deck builder prototype for Yolah: cards (powers) chosen before the game, the
// rules of the cards, an alpha-beta AI that uses them, and the measures.
// Built against the engine's sources (game/, player/heuristic.cpp,
// nnue/nnue_persp.cpp), which it does not modify. See README.md.
#include "game.h"
#include "magic.h"
#include "zobrist.h"
#include "heuristic.h"
#include "nnue_persp.h"
#include <omp.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

// A hand: one bit per card (more than 64 cards).
using Hand = unsigned __int128;
inline Hand hbit(int c) { return Hand(1) << c; }
inline int hctz(Hand h) { uint64_t lo = uint64_t(h); return lo ? std::countr_zero(lo) : 64 + std::countr_zero(uint64_t(h >> 64)); }
inline int hpop(Hand h) { return std::popcount(uint64_t(h)) + std::popcount(uint64_t(h >> 64)); }

// ─── cards ──────────────────────────────────────────────────────────────────
enum Card : uint8_t {
    NONE = 0,
    SAUT_LIBRE, CAVALIER, FRANCHISSEMENT, ANTIPODES, FORAGE, DOUBLE_PAS,
    SILLAGE, FLANC, ECLIPSE, METEORES, CAGE,
    SOURCE, ECLUSE, GLISSEMENT, PONT,
    PERMUTATION, REFOULEMENT, ASPIRATION,
    GIVRE,
    RICOCHET1, RICOCHET2, BOUCLIER1, BOUCLIER2, TELEPORT1, TELEPORT2,
    MACHINE2, MACHINE4, ANNULATION, ZUGZWANG1, ZUGZWANG0,
    // Nouvelles cartes (31..46)
    ECLAT, PASSERELLE, DECALAGE, SAUT_AXE, ENTRAVE, CLOISON,
    EMPREINTE, OUVERTURE, CHOC, LEVITATION,
    RIPOSTE, CONTRE_TERRAIN, SANCTION,
    TEMPO, SOMMATION, SABLIER,
    // Astra (47..56)
    TRAVERSEE, PUITS, IMPACT, NASSE, TAQUIN, GALERIE, REPARATION, ATTENTE_PARITE, ATTENTE2, ACCELERATION,
    // Embargo (57..61), restrictions of movement (62..66), Abnégation (67..69)
    EMBARGO4_PTS, EMBARGO4_CARTE, EMBARGO4_TOUR, EMBARGO2_PTS, EMBARGO6_PTS,
    TOUR_ADV, FOU_ADV, TOUR_TOUS, FOU_TOUS, LENTEUR,
    ABNEGATION2, ABNEGATION3, ABNEGATION_TOUT,
    // Objectives (70..77): permanent ones are active from the start, declared ones are played
    ALIGN_PERM, ALIGN_DECL, GEOLIER_PERM, GEOLIER_DECL, DERNIER_MOT, TERRITOIRE_PERM, TERRITOIRE_DECL, CIBLES,
    // Roi (78..81): an enemy piece with 1-2 or 3+ free neighbours, 3 or 5 turns;
    // Zone interdite (82..85): 2 or 3 squares, 3 or 5 turns
    ROI_PROCHE3, ROI_PROCHE5, ROI_LOIN3, ROI_LOIN5,
    ZONE2_3, ZONE2_5, ZONE3_3, ZONE3_5,
    // Fraternité (86..88, permanent objectives): 2, 3 or 4 of our pieces touching
    FRAT2, FRAT3, FRAT4,
    // Cadrans (89..92): only two quarters of the board active, for both sides or the opponent, 3 or 5 turns
    CADRANS_TOUS3, CADRANS_TOUS5, CADRANS_ADV3, CADRANS_ADV5,
    // Joker (93, 94): played as a card of the opponent's deck (or of its hand only)
    JOKER_PAQUET, JOKER_MAIN,
    // Échange (95, 96): we slide an enemy piece, then the opponent slides one of ours;
    // the point to the piece's side, or to the side that plays
    ECHANGE_PROPRIO, ECHANGE_JOUEUR,
    // Counters by category (97..102)
    RAPPEL, MACON, EBOULEMENT, ANCRAGE, LIBERATION, SABOTAGE,
    // Blindage (103..109, kept in hand): the first counter played against us fails (any counter,
    // or only the counter of a category: Rappel, Maçon, Éboulement, Ancrage, Libération, Sabotage)
    BLINDAGE, BLINDAGE_DEPL, BLINDAGE_BLOC, BLINDAGE_TROUS, BLINDAGE_PIECES, BLINDAGE_EFFETS, BLINDAGE_OBJ,
    // Rempart (110, 111): a slide of 2 to 3 or 4 squares, the squares crossed become holes, +1
    // point each; Bélier (112, 113): an enemy piece next to the arrival pushed away from it up to
    // the last free square, the square it leaves free or a hole
    REMPART3, REMPART4, BELIER, BELIER_TROU,
    // Percée (114): instead of the slide, a piece goes in a line through holes and free squares
    // (at least one hole), up to a piece or the edge; the holes crossed and the arrival free again.
    // Explosion (115): before the move, the holes around one of our pieces with no piece around it free again
    PERCEE, EXPLOSION,
    NB_CARDS
};
const char* CARD_NAME[NB_CARDS] = {
    "-",
    "Saut libre", "Cavalier", "Franchissement", "Antipodes", "Forage", "Double pas",
    "Sillage", "Flanc", "Eclipse", "Meteores", "Cage",
    "Source", "Ecluse", "Glissement de mur", "Pont",
    "Permutation", "Refoulement", "Aspiration",
    "Givre",
    "Ricochet (1 rebond)", "Ricochet (2 rebonds)", "Bouclier (rayon 1)", "Bouclier (rayon 2)",
    "Teleportation (+1)", "Teleportation (+2)",
    "Machine (2 demi-coups)", "Machine (4 demi-coups)", "Annulation", "Zugzwang (+1)", "Zugzwang (+0)",
    "Eclat", "Passerelle", "Decalage", "Saut d'axe (2-3)", "Entrave", "Cloison",
    "Empreinte", "Ouverture", "Choc", "Levitation",
    "Riposte", "Contre-terrain", "Sanction",
    "Tempo", "Sommation", "Sablier",
    "Traversee", "Puits", "Impact", "Nasse", "Taquin", "Galerie", "Reparation",
    "Attente (impair, +1)", "Attente (+2)", "Acceleration",
    "Embargo 4 tours (-2 pts)", "Embargo 4 tours (carte)", "Embargo 4 tours (tour)", "Embargo 2 tours (-2 pts)", "Embargo 6 tours (-2 pts)",
    "Tour (adversaire, 3)", "Fou (adversaire, 3)", "Tour (les deux, 4)", "Fou (les deux, 4)", "Lenteur (adversaire, 3)",
    "Abnegation (2)", "Abnegation (3)", "Abnegation (toutes)",
    "Alignement (permanent)", "Alignement (declare)", "Geolier (permanent)", "Geolier (declare)", "Dernier mot",
    "Territoire (permanent)", "Territoire (declare)", "Cibles",
    "Roi (1-2 libertes, 3 tours)", "Roi (1-2 libertes, 5 tours)", "Roi (3+ libertes, 3 tours)", "Roi (3+ libertes, 5 tours)",
    "Zone interdite (2 cases, 3 tours)", "Zone interdite (2 cases, 5 tours)",
    "Zone interdite (3 cases, 3 tours)", "Zone interdite (3 cases, 5 tours)",
    "Fraternite (2 pieces, +1)", "Fraternite (3 pieces, +2)", "Fraternite (4 pieces, +3)",
    "Cadrans (les deux, 3)", "Cadrans (les deux, 5)", "Cadrans (adversaire, 3)", "Cadrans (adversaire, 5)",
    "Joker (paquet adverse)", "Joker (main adverse)",
    "Echange (point au proprietaire)", "Echange (point au joueur)",
    "Rappel", "Macon", "Eboulement", "Ancrage", "Liberation", "Sabotage",
    "Blindage", "Blindage (deplacement)", "Blindage (blocage)", "Blindage (trous)",
    "Blindage (pieces)", "Blindage (effets)", "Blindage (objectifs)",
    "Rempart (3 cases)", "Rempart (4 cases)", "Belier", "Belier (trou)",
    "Percee", "Explosion",
};
static_assert(sizeof(CARD_NAME) / sizeof(CARD_NAME[0]) == NB_CARDS);
// The objective of a permanent card (active from the start, never played), 0 otherwise.
uint8_t permanent_objective(int c) {
    switch (c) {
    case 70: return 1;    // O_ALIGN
    case 72: return 2;    // O_GEOLIER
    case 74: return 4;    // O_DERNIER
    case 75: return 8;    // O_TERRITOIRE
    case 86: return 32;   // O_FRAT2
    case 87: return 64;   // O_FRAT3
    case 88: return 128;  // O_FRAT4
    default: return 0;
    }
}

// The category of a card, for the counters Rappel (special moves) and Ancrage (cards that
// move our pieces); Maçon and Éboulement look at the squares the card changed.
enum Cat : uint8_t { CAT_OTHER, CAT_MOVE, CAT_PIECES };
uint8_t category(int c) {
    switch (c) {
    case 1: case 2: case 3: case 4: case 5: case 6: case 20: case 21: case 24: case 25: case 34: case 47: case 114:
        return CAT_MOVE;
    case 16: case 17: case 18: case 39: case 112: case 113:
        return CAT_PIECES;
    default: return CAT_OTHER;
    }
}

// The counters: the cards played against a card or an effect of the opponent.
bool is_counter(int c) {
    return c == ANNULATION || c == RIPOSTE || c == CONTRE_TERRAIN || c == SANCTION || c == REPARATION
        || (c >= RAPPEL && c <= SABOTAGE);
}
// The Blindage of `hand` that stops counter c (the one of its category first), 0 if none.
int blindage_for(int c, Hand hand) {
    if (!is_counter(c)) return 0;
    if (c >= RAPPEL && c <= SABOTAGE && (hand & hbit(BLINDAGE_DEPL + (c - RAPPEL)))) return BLINDAGE_DEPL + (c - RAPPEL);
    return (hand & hbit(BLINDAGE)) ? BLINDAGE : 0;
}

// ─── squares ────────────────────────────────────────────────────────────────
constexpr uint64_t bit(int sq) { return uint64_t(1) << sq; }
inline int fl(int sq) { return sq & 7; }
inline int rk(int sq) { return sq >> 3; }
inline bool on(int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; }
inline int sqr(int f, int r) { return r * 8 + f; }
const int DF[8] = {1, 1, 0, -1, -1, -1, 0, 1}, DR[8] = {0, 1, 1, 1, 0, -1, -1, -1};
uint64_t AROUND8[64], AROUND_R2[64];
std::string sqname(int sq) { return std::string(1, char('a' + fl(sq))) + char('1' + rk(sq)); }

// The bitboards of a position, to change it and put it back (Yolah::set_state).
struct Raw {
    uint64_t pc[2], hole;
    uint16_t sc[2], ply;
    explicit Raw(const Yolah& y) {
        pc[0] = y.bitboard(Yolah::BLACK); pc[1] = y.bitboard(Yolah::WHITE); hole = y.empty_bitboard();
        auto [b, w] = y.score(); sc[0] = b; sc[1] = w; ply = y.nb_plies();
    }
    uint64_t occ() const { return pc[0] | pc[1] | hole; }
    uint64_t free() const { return ~occ(); }
    void put(Yolah& y) const { y.set_state(pc[0], pc[1], hole, sc[0], sc[1], ply); }
    // a piece of `side` from a to b, a becomes a hole (no point, no ply)
    void slide(int side, int a, int b) { pc[side] ^= bit(a) | bit(b); hole |= bit(a); }
};

// ─── the state of a game with cards ─────────────────────────────────────────
struct St {
    Yolah p;
    Hand hand[2] = {0, 0};       // the cards not yet played (bit = card id)
    Hand played[2] = {0, 0};     // the cards played so far, seen by the opponent (Joker)
    uint8_t rest[2] = {0, 0};    // after a card, no card but a counter until the end of the next own turn
    uint8_t frozen = 0;          // bit per side: Givre / Riposte, the side passes its next turn
    uint8_t shield_vs = 2;       // Bouclier: the side that cannot enter `shield` during its next turn
    uint64_t shield = 0;
    uint8_t forced_vs = 2;       // Sommation: the side forced to move `forced_sq` during its next turn
    uint8_t forced_sq = 64;
    uint8_t lastcard[2] = {0, 0};// the side's last action used a card (Annulation / Riposte / Contre-terrain / Sanction)
    uint8_t lastid[2] = {0, 0};  // that card (for a Joker: the card copied)
    uint8_t passes = 0;          // consecutive passes that count for the end of the game
    uint8_t used[2] = {0, 0};    // cards played so far (statistics)
    // Embargo against a side: its turns left, the penalty (0: 2 points to the other side,
    // 1: no card, 2: the turn after a card is lost).
    uint8_t emb_turns[2] = {0, 0}, emb_kind[2] = {0, 0};
    // Restriction of a side's slides: allowed directions (bit d), maximum length, turns left.
    uint8_t dirs[2] = {255, 255}, maxlen[2] = {7, 7}, restr_turns[2] = {0, 0};
    // Objectives (bits Obj) active and reached; Cibles: the targets and those reached.
    uint8_t obj[2] = {0, 0}, obj_done[2] = {0, 0};
    uint64_t targets[2] = {0, 0}, reached[2] = {0, 0};
    int8_t last_actor = -1;      // the side of the last action that was not a pass (Dernier mot)
    uint8_t group[2] = {0, 0};   // Fraternité: the largest group of touching pieces after the last action
    // Roi of a side: the enemy piece hunted (its square, followed when it moves), the
    // enemy's turns left; enclosed in time, the side wins the game.
    uint8_t king[2] = {64, 64}, king_turns[2] = {0, 0};
    int8_t hunt_won = -1;
    // Zone interdite against a side: squares where it can neither stop nor pass, turns left.
    uint64_t zone[2] = {0, 0};
    uint8_t zone_turns[2] = {0, 0};
    // Cadrans against a side: the squares of the inactive quarters (its pieces there cannot
    // move, its slides cannot touch them), turns left.
    uint64_t off[2] = {0, 0};
    uint8_t off_turns[2] = {0, 0};
    // Échange: the side whose next turn is a slide of an enemy piece (2: none); the point
    // goes to the piece's side (swap_owner) or to the side that plays.
    uint8_t swap_vs = 2, swap_owner = 0;
    uint8_t perm[2] = {0, 0};    // the permanent objectives (bits Obj), unseen by the opponent until reached
    // Hidden hands (--hidden 1): in a search, the side whose hand the searching side does not
    // see (2: none). That side plays no card, its Blindage and permanent objectives are unknown.
    uint8_t blind = 2;
};

constexpr Hand JOKERS = Hand(1) << JOKER_PAQUET | Hand(1) << JOKER_MAIN;
const Hand COUNTERS = [] { Hand m = 0; for (int c = 1; c < NB_CARDS; c++) if (is_counter(c)) m |= hbit(c); return m; }();
// The cards that `side` may play this turn, or copy with a Joker: after a card, the counters only;
// under an Embargo of cards, Libération only.
Hand allowed(const St& s, int side) {
    Hand m = ~Hand(0);
    if (s.rest[side]) m &= COUNTERS;
    if (s.emb_turns[side] && s.emb_kind[side] == 1) m &= hbit(LIBERATION);
    return m;
}

struct Child {
    St s;
    uint8_t card = NONE;
    int8_t a = -1, b = -1, x = -1, y = -1;   // for the display
    uint8_t copy = NONE;                     // Joker: the card copied
    bool failed = false;                     // a counter stopped by a Blindage: the same side goes on
    bool lazy = false;                       // the MCTS: an effect before the move, its slides not yet generated
};
// The MCTS's generation of the cards played before the move (Météores, Glissement, Pont...):
// lazy, one child per effect (x, y) with a slide after it, its slides generated once chosen;
// or the slides of the one effect (G_FX, G_FY).
thread_local bool G_LAZY = false;
thread_local int G_FX = -99, G_FY = -99;

struct Rules {
    int threshold = 64;   // the AI plays cards only when at most this many squares are free (64: always)
    int reserve = 500;    // the value of a card still in hand for the AI (1000 = a point)
    // The value of card c in hand, per card (--profile): max(0, r0 + slope × (free − 20) / 36),
    // r0 = reserve and slope = 0 unless given. A positive slope keeps the card for the end.
    int r0[NB_CARDS], slope[NB_CARDS];
    bool profiled = false;
    int card_plies = 2;   // the AI searches the cards in the first plies only
    int bonus = 2;        // points of an objective reached
    int eval = 0;         // 0: the minimax heuristic, 1: the network of dev
    int hidden = 0;       // 1: each side searches without seeing the opponent's hand
    // The pilot of the duels (all off by default: the earlier phases are unchanged)
    int king_eval = 0;    // Roi in the evaluation: 0 4000/liberties, 1 none, 2 bounded and scaled by the
                          // turns left, 3 the same after the hunted piece's best escape when its side is to move
    int seek = 0;         // a card's opportunity in hand, at most this many thousandths of a point (--seek pts)
    int react = 0;        // 1: one more half-move at a leaf right after an opponent's card, if the side
                          // to move holds a reactive card (a counter, Machine)
    int pimc = 0;         // hidden hands: K hands sampled for the opponent, among `prior` (0: the
                          // opponent plays no card in the search)
    Hand prior = 0;       // the cards these hands are drawn from (public, never the real hand)
    int pimc_top = 8;     // the actions valued in the sampled hands: the best by static value
    int split_tie = 0;    // 1: the two colours of an opening break ties with different seeds
    int mcts = 0;         // > 0: the AI is a MCTS with this many iterations a move (instead of the alpha-beta)
    double mcts_c = 0.7;  // its exploration constant (values in [0, 1])
    int mcts_mem = 512;   // MB of actions kept by a tree
    int kc = 10, ke = 8;  // the actions kept per card, the effects kept before the slide (0: all)
    int open_hist = 0;    // 1: the opening's plies are in the game's history (Annulation, Machine can go back into them)
};
Rules RULES;

// The AI of one side in a match between two AIs (--ai-a, --ai-b). A spec is a kind, then options:
//     ab        the alpha-beta with the network; with ms, deeper and deeper until the time is over
//     mcts      the MCTS, a leaf valued by ordinary slides at random to the end
//     mctsnet   the MCTS, a leaf valued by the network (net_result)
//     mctscards the MCTS, the random end of the game plays the cards too (playout_cards)
//     mctsguide the same, its slides drawn in proportion to their strength (GUIDE; g=G: exponent)
//               and its tree visits the strong slides first (puct=P: exploration, 0: every action once first)
//     mctsgemini  the idea of mctsguide written again (mcts_gemini.inc)
//     mctsgemini2 the same, corrected: mctsgemini plays its cards too early. The cards get a smaller part
//               of the search early in the game (share=S: the least part, 0.15; 0.5: always half, as
//               mctsgemini); its random ends keep the cards during an Embargo; it plays the most visited card or none
//     mctsmix   the MCTS, the mean of the random end (cards=1: with the cards) and the network
//     ms=M  milliseconds a move    it=N  iterations a move    d=D  depth of ab (without ms)
//     c=C   exploration            t=T  net_result's temperature, × T  kc=K, ke=K  actions kept (0: all)
// e.g. "mctsnet,ms=300,c=0.3". Without a match (ME null), RULES holds the settings of both sides.
struct Player {
    int kind = 0;         // 0 alpha-beta, 1 MCTS
    int leaf = 0;         // MCTS: 0 random end, 1 network, 2 both
    int cards = 0;        // 1: the random end plays the cards
    int gemini = 0;       // 1: mcts_gemini (mcts_gemini.inc), 2: the same corrected
    double share = 0.5;   // mcts_gemini: the least part of the search for the cards (at most 1/2)
    double g = 0;         // > 0: its slides are guided
    double puct = 0;      // > 0: in the tree, the actions are ranked first (prior); the exploration constant
    int ms = 0, it = 0, depth = 3;
    double c = 0.7, t = 1;
    int kc = 10, ke = 8;
};
thread_local const Player* ME = nullptr;   // the side to move's, set by play_game
Player parse_player(const std::string& spec) {
    Player p;
    for (size_t i = 0, first = 1; i <= spec.size(); first = 0) {
        size_t j = std::min(spec.find(',', i), spec.size());
        std::string tok = spec.substr(i, j - i);
        size_t e = tok.find('=');
        if (first) {
            if (tok == "ab") p.kind = 0;
            else if (tok == "mcts") p.kind = 1;
            else if (tok == "mctsnet") p.kind = p.leaf = 1;
            else if (tok == "mctscards") p.kind = p.cards = 1;
            else if (tok == "mctsguide") p.kind = p.cards = 1, p.g = 1, p.puct = 0.7;
            else if (tok == "mctsgemini") p.kind = p.cards = p.gemini = 1, p.g = 1, p.puct = 0.7;
            else if (tok == "mctsgemini2") p.kind = p.cards = 1, p.gemini = 2, p.share = 0.15, p.g = 1, p.puct = 0.7;
            else if (tok == "mctsmix") p.kind = 1, p.leaf = 2;
            else { fprintf(stderr, "unknown AI \"%s\"\n", tok.c_str()); exit(1); }
            if (p.kind == 1) p.kc = p.ke = 0;
        } else {
            std::string k = tok.substr(0, e);
            double v = e == std::string::npos ? 0 : std::atof(tok.c_str() + e + 1);
            if (k == "ms") p.ms = int(v);
            else if (k == "it") p.it = int(v);
            else if (k == "d") p.depth = int(v);
            else if (k == "c") p.c = v;
            else if (k == "t") p.t = v;
            else if (k == "g") p.g = v;
            else if (k == "puct") p.puct = v;
            else if (k == "share") {
                if (v < 0 || v > 0.5) { fprintf(stderr, "share=%g: between 0 and 0.5\n", v); exit(1); }
                p.share = v;
            }
            else if (k == "cards") p.cards = int(v);
            else if (k == "kc") p.kc = int(v);
            else if (k == "ke") p.ke = int(v);
            else { fprintf(stderr, "unknown option \"%s\"\n", tok.c_str()); exit(1); }
        }
        i = j + 1;
    }
    if (p.kind == 1 && !p.ms && !p.it) p.it = 100000;
    return p;
}

int free_count(const St& s) { return std::popcount(s.p.free_squares()); }

// The squares of a slide from a (excluded) to b (included).
uint64_t PATH[64][64];
void init_tables() {
    for (int s = 0; s < 64; s++) {
        AROUND8[s] = AROUND_R2[s] = 0;
        for (int df = -2; df <= 2; df++)
            for (int dr = -2; dr <= 2; dr++) {
                if (!df && !dr) continue;
                int f = fl(s) + df, r = rk(s) + dr;
                if (!on(f, r)) continue;
                AROUND_R2[s] |= bit(sqr(f, r));
                if (std::abs(df) <= 1 && std::abs(dr) <= 1) AROUND8[s] |= bit(sqr(f, r));
            }
        for (int t = 0; t < 64; t++) PATH[s][t] = 0;
        for (int d = 0; d < 8; d++) {
            uint64_t acc = 0;
            for (int f = fl(s) + DF[d], r = rk(s) + DR[d]; on(f, r); f += DF[d], r += DR[d]) {
                acc |= bit(sqr(f, r));
                PATH[s][sqr(f, r)] = acc;
            }
        }
    }
}

// ─── objectives ─────────────────────────────────────────────────────────────
// Reached after an action of their side, they give RULES.bonus points at once
// (Dernier mot: at the end of the game, to the side of the last action).
// Fraternité: reached when an action of its side forms a group of 2, 3 or 4 touching pieces
// (the group at the start does not count); 1, 2 or 3 points.
enum Obj : uint8_t { O_ALIGN = 1, O_GEOLIER = 2, O_DERNIER = 4, O_TERRITOIRE = 8, O_CIBLES = 16,
                     O_FRAT2 = 32, O_FRAT3 = 64, O_FRAT4 = 128 };
int obj_bonus(int o) { return o == O_FRAT2 ? 1 : o == O_FRAT3 ? 2 : o == O_FRAT4 ? 3 : RULES.bonus; }
int frat_size(int o) { return o == O_FRAT2 ? 2 : o == O_FRAT3 ? 3 : 4; }
constexpr int TERRITORY = 8;   // Territoire: a region of at least this many free squares

// The most pieces of `pc` on one rank, file or diagonal.
int most_aligned(uint64_t pc) {
    int rank[8] = {}, file[8] = {}, diag[15] = {}, anti[15] = {}, best = 0;
    for (uint64_t b = pc; b; b &= b - 1) {
        int q = std::countr_zero(b), f = fl(q), r = rk(q);
        best = std::max({best, ++rank[r], ++file[f], ++diag[f - r + 7], ++anti[f + r]});
    }
    return best;
}
// The fewest free neighbours of a piece of `pc`.
int fewest_liberties(uint64_t pc, uint64_t free) {
    int m = 9;
    for (uint64_t b = pc; b; b &= b - 1) m = std::min(m, std::popcount(AROUND8[std::countr_zero(b)] & free));
    return m;
}
// The largest group of 8-connected pieces of `pc`.
int largest_group(uint64_t pc) {
    int best = 0;
    while (pc) {
        uint64_t g = pc & -pc, grow;
        do {
            grow = g;
            for (uint64_t b = g; b; b &= b - 1) g |= AROUND8[std::countr_zero(b)] & pc;
        } while (g != grow);
        pc &= ~g;
        best = std::max(best, std::popcount(g));
    }
    return best;
}
// The largest region (8-connected free squares) next to `own` and to no piece of `other`.
int largest_own_region(uint64_t own, uint64_t other, uint64_t free) {
    // Expand whole rows in parallel, masking file wrap before shifting.
    auto halo=[](uint64_t x) {
        uint64_t row=x|((x&0x7f7f7f7f7f7f7f7fULL)<<1)|((x&0xfefefefefefefefeULL)>>1);
        return row|(row<<8)|(row>>8);
    };
    int best=0;
    for(uint64_t left=free;left;) {
        uint64_t region=left&-left, border;
        for(;;) {
            border=halo(region);
            if((border&free)==region) break;
            region=border&free;
        }
        left&=~region;
        if((border&own) && !(border&other)) best=std::max(best,std::popcount(region));
    }
    return best;
}
bool reached(const St& c, int side, uint8_t o) {
    Raw r(c.p);
    uint64_t own = r.pc[side], other = r.pc[1 - side], fr = r.free();
    switch (o) {
    case O_ALIGN: return most_aligned(own) >= 3;
    case O_GEOLIER: return fewest_liberties(other, fr) == 0;
    case O_TERRITOIRE: return largest_own_region(own, other, fr) >= TERRITORY;
    case O_CIBLES: return c.targets[side] && (c.reached[side] & c.targets[side]) == c.targets[side];
    case O_FRAT2: case O_FRAT3: case O_FRAT4:
        return c.group[side] < frat_size(o) && largest_group(own) >= frat_size(o);
    default: return false;
    }
}
void check_objectives(St& c, int side) {
    c.reached[side] |= c.p.bitboard(uint8_t(side)) & c.targets[side];
    for (int o = 1; o < 256; o <<= 1) {
        if (!(c.obj[side] & o) || (c.obj_done[side] & o) || o == O_DERNIER) continue;
        if (c.blind == side && (c.perm[side] & o)) continue;   // unknown to the searching side
        if (!reached(c, side, uint8_t(o))) continue;
        c.obj_done[side] |= uint8_t(o);
        Raw r(c.p);
        r.sc[side] += uint16_t(obj_bonus(o));
        r.put(c.p);
    }
}
// Fraternité: the groups after an action, the reference for the next one.
void note_groups(St& c) {
    for (int t = 0; t < 2; t++) c.group[t] = uint8_t(largest_group(c.p.bitboard(uint8_t(t))));
}
// The final score difference for `side`, with Dernier mot.
int final_diff(const St& s, int side) {
    int d = s.p.score(uint8_t(side));
    if (s.hunt_won >= 0) {   // Roi: the hunter wins, by at least a point
        int w = s.hunt_won == side ? 1 : -1;
        return w * std::max(1, w * d);
    }
    for (int t = 0; t < 2; t++)
        if ((s.obj[t] & O_DERNIER) && s.last_actor == t && !(s.blind == t && (s.perm[t] & O_DERNIER))) d += (t == side ? 1 : -1) * RULES.bonus;
    return d;
}
// How far `side` is from its objectives not reached, in thousandths of a point (it guides
// the AI, which would only see an objective a few plies away).
// Roi: how close `side` is to enclosing the hunted piece (--king-eval).
int hunt_value(const St& c, int side) {
    if (!c.king_turns[side] || c.king[side] >= 64) return 0;
    int k = c.king[side];
    uint64_t fr = c.p.free_squares();
    int lib = std::popcount(AROUND8[k] & fr);
    if (RULES.king_eval == 0) return lib ? 4000 / lib : 0;   // the fewer free neighbours, the closer the win
    if (RULES.king_eval == 1 || !lib) return 0;
    int eff = lib;
    if (RULES.king_eval == 3 && c.p.current_player() == 1 - side) {   // the hunted side to move: its best escape
        Raw r(c.p);                                                   // (restrictions of movement ignored)
        for (uint64_t b = attacks_bb(Square(k), r.occ()) & fr; b; b &= b - 1) {
            int t = std::countr_zero(b);
            eff = std::max(eff, std::popcount(AROUND8[t] & fr & ~bit(t)));
        }
    }
    static const int BONUS[9] = {0, 1400, 700, 350, 150, 50, 0, 0, 0};
    return BONUS[eff] * std::min<int>(c.king_turns[side], 3) / 3;
}
int progress(const St& c, int side) {
    int hunt = hunt_value(c, side);
    uint8_t todo = c.obj[side] & ~c.obj_done[side];
    if (c.blind == side) todo &= uint8_t(~c.perm[side]);
    if (!todo) return hunt;
    Raw r(c.p);
    uint64_t own = r.pc[side], other = r.pc[1 - side], fr = r.free();
    double p = 0;
    if (todo & O_GEOLIER) { int m = fewest_liberties(other, fr); p += m == 1 ? 0.5 : m == 2 ? 0.25 : 0; }
    for (int o : {O_FRAT2, O_FRAT3, O_FRAT4})
        if (todo & o) {   // a group one piece short, not formed yet
            int g = largest_group(own);
            if (c.group[side] < frat_size(o) && g == frat_size(o) - 1) p += 0.3 * obj_bonus(o) / RULES.bonus;
            if (RULES.seek && c.group[side] < frat_size(o) && g < frat_size(o))   // --seek: every step counts
                p += RULES.seek / 1000.0 * (g - 1) / (frat_size(o) - 1) / RULES.bonus;
        }
    if (todo & O_TERRITOIRE) p += 0.5 * std::min(0.9, largest_own_region(own, other, fr) / double(TERRITORY));
    if (todo & O_CIBLES) {
        uint64_t open = c.targets[side] & ~c.reached[side], att = 0, occ = r.occ();
        for (uint64_t b = own; b; b &= b - 1) att |= attacks_bb(Square(std::countr_zero(b)), occ);
        p += 0.5 * std::popcount(c.reached[side] & c.targets[side]) / 2.0 + 0.2 * std::popcount(open & att & fr);
    }
    return hunt + int(1000 * RULES.bonus * p);
}

// Bookkeeping after an action of `side`.
void after_action(St& c, int side, bool card, bool pass_counts, bool pass) {
    if (c.shield_vs == side) { c.shield_vs = 2; c.shield = 0; }
    if (c.swap_vs == side) c.swap_vs = 2;
    if (c.forced_vs == side) { c.forced_vs = 2; c.forced_sq = 64; }
    c.rest[side] = card;
    c.lastcard[side] = card;
    if (pass) { if (pass_counts) c.passes++; }
    else { c.passes = 0; c.last_actor = int8_t(side); }
    if (c.emb_turns[side]) c.emb_turns[side]--;
    if (c.restr_turns[side] && --c.restr_turns[side] == 0) { c.dirs[side] = 255; c.maxlen[side] = 7; }
    if (c.zone_turns[side] && --c.zone_turns[side] == 0) c.zone[side] = 0;
    if (c.off_turns[side] && --c.off_turns[side] == 0) c.off[side] = 0;
    if (!pass && (c.obj[side] || c.targets[side])) check_objectives(c, side);
    if ((c.obj[0]|c.obj[1]) & (O_FRAT2|O_FRAT3|O_FRAT4)) note_groups(c);
    // Roi: the hunted piece of each hunter, enclosed or not
    for (int t = 0; t < 2 && c.hunt_won < 0; t++) {
        if (!c.king_turns[t]) continue;
        if (c.king[t] >= 64 || !(c.p.bitboard(uint8_t(1 - t)) & bit(c.king[t]))) { c.king_turns[t] = 0; continue; }
        if (!(AROUND8[c.king[t]] & c.p.free_squares())) c.hunt_won = int8_t(t);
        else if (side == 1 - t && --c.king_turns[t] == 0) c.king[t] = 64;
    }
}
// Roi: after a change of the board, the hunted pieces follow their moves (one enemy piece
// moved: it is followed; the hunt ends if the piece cannot be found).
void follow_kings(St& c, const St& before) {
    for (int t = 0; t < 2; t++) {
        if (!c.king_turns[t] || c.king[t] >= 64) continue;
        uint64_t was = before.p.bitboard(uint8_t(1 - t)), now = c.p.bitboard(uint8_t(1 - t));
        if (now & bit(c.king[t])) continue;
        uint64_t gone = was & ~now, came = now & ~was;
        if (gone == bit(c.king[t]) && std::popcount(came) == 1) c.king[t] = uint8_t(std::countr_zero(came));
        else { c.king[t] = 64; c.king_turns[t] = 0; }
    }
}

// ─── the actions ────────────────────────────────────────────────────────────
using Hist = std::vector<St>;

// The network of dev (--eval nnue): its value in [-1, 1] for the side to move, which does
// not see the score; NET_SCALE thousandths of a point per unit.
std::unique_ptr<NNUE_Persp> NET;
constexpr int NET_SCALE = 4000;
thread_local int g_eval = 0;   // the evaluation of the side being searched (0 heuristic, 1 network,
                               // 2 the moves of one side minus the other's, the quickest)
int position_value(const Yolah& y, int side) {
    if (g_eval == 1) {
        thread_local NNUE_Persp::Accumulator acc;
        NET->init(y, acc);
        float v = NET->value(acc, y);
        return int(NET_SCALE * (y.current_player() == side ? v : -v));
    }
    // The heuristic lists the moves of both sides in the engine's MoveList (MAX_NB_MOVES); a
    // card can make more (pieces moved to the open centre early): the mobility instead.
    Raw r(y);
    uint64_t occ = r.occ(), fr = r.free();
    int mob[2] = {0, 0};
    for (int t = 0; t < 2; t++)
        for (uint64_t b = r.pc[t]; b; b &= b - 1) mob[t] += std::popcount(attacks_bb(Square(std::countr_zero(b)), occ) & fr);
    if (g_eval == 2 || std::max(mob[0], mob[1]) >= Yolah::MAX_NB_MOVES) return 100 * (mob[side] - mob[1 - side]);
    return heuristic::evaluation(uint8_t(side), y);
}
// Static value for `side`: the position plus the score (a point = 1000).
inline int stat(const Yolah& y, int side) {
    return position_value(y, side) + 1000 * y.score(uint8_t(side));
}
// The same with the cards still in hand (RULES.reserve each) and the progress towards the
// objectives.
// The cards in hand of side t; those of a hand the searching side does not see count
// RULES.reserve each.
// --seek: the opportunity of card c for side t, from 0 to 1000: 1000 when it can be played with
// its effect now, 500 when one slide of ours prepares it (restrictions of movement ignored).
int opportunity(const St& s, int t, int c) {
    Raw r(s.p);
    uint64_t occ = r.occ(), fr = r.free(), own = r.pc[t], oth = r.pc[1 - t];
    auto at = [](int q, int d, int k) { int f = fl(q) + k * DF[d], g = rk(q) + k * DR[d]; return on(f, g) ? sqr(f, g) : -1; };
    auto reaches = [&](uint64_t target) {   // a slide of ours ends on one of these squares
        for (uint64_t p = own; p; p &= p - 1)
            if (attacks_bb(Square(std::countr_zero(p)), occ) & target) return true;
        return false;
    };
    int best = 0;
    switch (c) {
    case REFOULEMENT:   // a slide in direction d ends right before an enemy piece o, o + d free
        for (uint64_t b = oth; b; b &= b - 1) {
            int o = std::countr_zero(b);
            for (int d = 0; d < 8; d++) {
                int behind = at(o, d, 1), before = at(o, d, -1);
                if (behind < 0 || before < 0 || !(fr & bit(behind)) || !(fr & bit(before))) continue;
                uint64_t ray = 0;
                int k = 2, q;
                while ((q = at(o, d, -k)) >= 0 && (fr & bit(q))) { ray |= bit(q); k++; }
                if (q >= 0 && (own & bit(q))) return 1000;   // our piece on the line: playable now
                if (reaches(ray)) best = 500;                 // one slide puts a piece on the line
            }
        }
        return best;
    case ASPIRATION:    // a slide from a in direction d, an enemy piece right behind a
        for (uint64_t b = oth; b; b &= b - 1) {
            int o = std::countr_zero(b);
            for (int d = 0; d < 8; d++) {
                int a = at(o, d, 1), n = at(o, d, 2);
                if (a < 0 || n < 0 || !(fr & bit(n))) continue;
                if (own & bit(a)) return 1000;
                if ((fr & bit(a)) && reaches(bit(a))) best = 500;
            }
        }
        return best;
    case EXPLOSION: {   // a piece of ours with no piece around it, holes around it
        uint64_t all = r.pc[0] | r.pc[1];
        for (uint64_t b = own; b; b &= b - 1) {
            int x = std::countr_zero(b);
            if (!(AROUND8[x] & all)) best = std::max(best, std::min(1000, 250 * std::popcount(AROUND8[x] & r.hole)));
            for (uint64_t m = attacks_bb(Square(x), occ) & fr; m; m &= m - 1) {   // after one slide of x
                int y = std::countr_zero(m);
                if (AROUND8[y] & (all & ~bit(x))) continue;
                best = std::max(best, std::min(1000, 250 * std::popcount(AROUND8[y] & (r.hole | bit(x)))) / 2);
            }
        }
        return best;
    }
    default: return 0;
    }
}
int hand_value(const St& s, int t) {
    if (!RULES.profiled || s.blind == t) {
        int v = RULES.reserve * hpop(s.hand[t]);
        if (RULES.seek && s.blind != t)
            for (Hand h = s.hand[t]; h; h &= h - 1) v += RULES.seek * opportunity(s, t, hctz(h)) / 1000;
        return v;
    }
    int f = free_count(s), v = 0;
    for (Hand h = s.hand[t]; h; h &= h - 1) {
        int c = hctz(h);
        v += std::max(0, RULES.r0[c] + RULES.slope[c] * (f - 20) / 36);
        if (RULES.seek) v += RULES.seek * opportunity(s, t, c) / 1000;
    }
    return v;
}
inline int stat(const St& s, int side) {
    return stat(s.p, side) + hand_value(s, side) - hand_value(s, 1 - side)
         + progress(s, side) - progress(s, 1 - side);
}

// The cards whose squares are chosen one after the other by mctsgemini, each choice a node of its
// tree (Gen::options): Cibles, Zone interdite (2 or 3 squares) and Abnégation (our piece, then in
// turn a square given and a square taken, until STOP).
constexpr bool is_zone(int c) { return c >= ZONE2_3 && c <= ZONE3_5; }
constexpr bool is_abnegation(int c) { return c >= ABNEGATION2 && c <= ABNEGATION_TOUT; }
constexpr bool by_squares(int c) { return c == CIBLES || is_zone(c) || is_abnegation(c); }
constexpr int squares_of(int c) { return c == ZONE3_3 || c == ZONE3_5 ? 3 : 2; }          // Cibles, Zone interdite
constexpr int trades_of(int c) { return c == ABNEGATION2 ? 2 : c == ABNEGATION3 ? 3 : 8; }   // Abnégation: at most
constexpr int STOP = 64;
struct Picks {
    int n = 0;
    std::array<int8_t, 18> v{};
    void add(int x) { v[size_t(n++)] = int8_t(x); }
};
// k squares of m, each set as likely.
uint64_t random_squares(uint64_t m, int k, std::mt19937_64& rng) {
    uint64_t out = 0;
    while (k--) {
        uint64_t t = m;
        for (int j = int(rng() % uint64_t(std::popcount(m))); j; j--) t &= t - 1;
        out |= t & -t; m ^= t & -t;
    }
    return out;
}
// The squares chosen for Cibles or a Zone interdite, once the slide is made.
void set_squares(St& s, int side, int c, const Picks& p) {
    uint64_t z = 0;
    for (int i = 0; i < p.n; i++) z |= bit(p.v[size_t(i)]);
    const uint64_t own = s.p.bitboard(uint8_t(side));
    if (c == CIBLES) { s.obj[side] |= O_CIBLES; s.targets[side] = z; s.reached[side] = own & z; }
    else { s.zone[1 - side] = z & ~own; s.zone_turns[1 - side] = c == ZONE2_3 || c == ZONE3_3 ? 3 : 5; }
}

struct Gen {
    const St& s;
    const Hist& h;
    int side, opp;
    std::vector<Child>& out;
    uint64_t forbid;   // the shield, Zone interdite and Cadrans against this side
    uint64_t off;      // Cadrans: the inactive squares, where this side's pieces cannot move
    int KE = ME ? ME->ke : RULES.ke, KC = ME ? ME->kc : RULES.kc;   // 0: no limit

    // mctsgemini: the squares chosen for a card by_squares (nullptr: every action of the card, see
    // the limits there). Cibles, Zone interdite: the slides alone, set_squares comes after them.
    const Picks* picks = nullptr;
    int only_copy = 0;   // a Joker: this card copied only (0: every one)
    Gen(const St& s_, const Hist& h_, std::vector<Child>& o) : s(s_), h(h_), out(o) {
        side = s.p.current_player(); opp = 1 - side;
        off = s.off_turns[side] ? s.off[side] : 0;
        forbid = (s.shield_vs == side ? s.shield : 0) | (s.zone_turns[side] ? s.zone[side] : 0) | off;
    }
    bool blocked(uint64_t touched) const { return touched & forbid; }

    // The free squares that the pieces of `who` reach in one slide.
    uint64_t reach(int who) const {
        const Raw r(s.p);
        uint64_t att = 0;
        for (uint64_t bb = r.pc[who]; bb; bb &= bb - 1) att |= attacks_bb(Square(std::countr_zero(bb)), r.occ());
        return att & r.free() & ~forbid;
    }
    bool mobile(const Raw& r) const {   // an ordinary slide exists in r
        bool any = false;
        if (s.dirs[side] == 255 && s.maxlen[side] > 0 && s.forced_vs != side) {
            for (uint64_t b = r.pc[side] & ~off; b && !any; b &= b - 1)
                any = bool(AROUND8[std::countr_zero(b)] & r.free() & ~forbid);
        } else slides(r, [&](int, int, int) { any = true; });
        return any;
    }
    // Abnégation: what piece p can give (its free neighbours) and take (the holes next to our others).
    std::pair<uint64_t, uint64_t> trade(const Raw& r, int p) const {
        uint64_t others = 0;
        for (uint64_t o = r.pc[side] & ~bit(p); o; o &= o - 1) others |= AROUND8[std::countr_zero(o)];
        return {AROUND8[p] & r.free() & ~forbid, others & r.hole & ~AROUND8[p] & ~forbid};
    }
    // The board after the squares given and taken so far.
    Raw traded(const Picks& p) const {
        Raw q(s.p);
        for (int i = 1; i < p.n && p.v[size_t(i)] != STOP; i++) q.hole ^= bit(p.v[size_t(i)]);
        return q;
    }
    // The next choice for card c after p, in increasing order; none: the choice is over. Squares are
    // taken in increasing order, so that a set comes once; a slide must remain after each trade.
    void options(int c, const Picks& p, std::vector<int>& to) const {
        to.clear();
        auto after = [](uint64_t m, int sq) { return m & ~((uint64_t(2) << sq) - 1); };   // the squares above sq
        if (!is_abnegation(c)) {
            const int left = squares_of(c) - p.n;
            uint64_t m = reach(c == CIBLES ? side : opp);
            if (p.n) m = after(m, p.v[size_t(p.n - 1)]);
            if (left > 0) for (; std::popcount(m) >= left; m &= m - 1) to.push_back(std::countr_zero(m));
            return;
        }
        const Raw r(s.p);
        if (!p.n) {
            std::vector<int> first;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                Picks one;
                one.add(std::countr_zero(bb));
                options(c, one, first);
                if (!first.empty()) to.push_back(std::countr_zero(bb));
            }
            return;
        }
        const int trades = (p.n - 1) / 2;
        if (p.v[size_t(p.n - 1)] == STOP || trades == trades_of(c)) return;
        auto [give, take] = trade(r, p.v[0]);
        if (trades) take = after(take, p.v[size_t(2 * trades)]), give = after(give, p.v[size_t(2 * trades - 1)]);
        const Raw q = traded(p);
        auto takes = [&](const Raw& z, auto fn) {   // the squares to take that leave a slide, until fn is true
            for (uint64_t t = take; t; t &= t - 1) {
                Raw y = z; y.hole ^= t & -t;
                if (mobile(y) && fn(std::countr_zero(t))) return true;
            }
            return false;
        };
        if (p.n % 2 == 0) { takes(q, [&](int t) { to.push_back(t); return false; }); return; }
        for (uint64_t g = give; g; g &= g - 1) {
            Raw y = q; y.hole ^= g & -g;
            if (takes(y, [](int) { return true; })) to.push_back(std::countr_zero(g));
        }
        if (trades && !to.empty()) to.push_back(STOP);
    }
    // The squares of Cibles or a Zone interdite in a random game: each set as likely. False if there is none.
    bool random_picks(int c, std::mt19937_64& rng, Picks& p) const {
        const uint64_t m = reach(c == CIBLES ? side : opp);
        if (std::popcount(m) < squares_of(c)) return false;
        for (uint64_t z = random_squares(m, squares_of(c), rng); z; z &= z - 1) p.add(std::countr_zero(z));
        return true;
    }

    // A child from a raw position: `pts` points for side, one ply.
    Child make(const Raw& r, uint8_t card, int pts, int a = -1, int b = -1, int x = -1, int y = -1) {
        Child c;
        c.s = s;
        Raw q = r;
        q.sc[side] += pts;
        q.ply++;
        q.put(c.s.p);
        c.card = card; c.a = a; c.b = b; c.x = x; c.y = y;
        if (card) {
            c.s.hand[side] &= ~hbit(card); c.s.used[side]++;
            c.s.played[side] |= hbit(card);
            c.s.lastid[side] = card;
            if (s.emb_turns[side] && s.emb_kind[side] == 0) { Raw z(c.s.p); z.sc[opp] += 2; z.put(c.s.p); }   // Embargo
            if (s.emb_turns[side] && s.emb_kind[side] == 2) c.s.frozen |= uint8_t(1 << side);
        }
        follow_kings(c.s, s);
        after_action(c.s, side, card != NONE, false, false);
        if (is_counter(card)) c.s.rest[side] = 0;   // a counter asks for no rest
        return c;
    }
    // Sommation: returns the forced square if active and still mobile in r, else -1.
    int active_forced(const Raw& r) const {
        if (s.forced_vs != side || s.forced_sq >= 64) return -1;
        int fs = s.forced_sq;
        if (!(r.pc[side] & bit(fs))) return -1;
        uint64_t occ = r.occ();
        for (int d = 0; d < 8; d++) {
            int f = fl(fs) + DF[d], k = rk(fs) + DR[d];
            if (on(f, k)) {
                int t = sqr(f, k);
                if (!(occ & bit(t)) && !blocked(bit(t))) return fs;
            }
        }
        return -1;
    }
    // Every ordinary slide in r (shield & Sommation respected): fn(a, b, dir).
    template <class F> void slides(const Raw& r, F fn) const {
        uint64_t occ = r.occ();
        int fs = active_forced(r);
        uint64_t pcs = (fs >= 0) ? bit(fs) : r.pc[side];
        for (uint64_t bb = pcs & ~off; bb; bb &= bb - 1) {
            int a = std::countr_zero(bb);
            for (int d = 0; d < 8; d++) {
                if (!(s.dirs[side] >> d & 1)) continue;   // a restriction of movement
                int len = 0;
                for (int f = fl(a) + DF[d], k = rk(a) + DR[d]; on(f, k) && ++len <= s.maxlen[side]; f += DF[d], k += DR[d]) {
                    int t = sqr(f, k);
                    if (occ & bit(t)) break;
                    if (blocked(PATH[a][t])) break;
                    fn(a, t, d);
                }
            }
        }
    }
    // Échange: every slide of a piece of `owner` (not the side to move), the point to the
    // piece's side or to the side that plays; fn(child).
    template <class F> void enemy_slides(int owner, bool to_owner, uint8_t card, F fn) {
        Raw r(s.p);
        uint64_t occ = r.occ();
        for (uint64_t bb = r.pc[owner] & ~off; bb; bb &= bb - 1) {
            int a = std::countr_zero(bb);
            for (int d = 0; d < 8; d++)
                for (int f = fl(a) + DF[d], k = rk(a) + DR[d]; on(f, k); f += DF[d], k += DR[d]) {
                    int t = sqr(f, k);
                    if ((occ & bit(t)) || blocked(PATH[a][t])) break;
                    Raw q = r; q.slide(owner, a, t);
                    if (to_owner) q.sc[owner]++;
                    fn(make(q, card, to_owner ? 0 : 1, a, t));
                }
        }
    }
    void normal() {
        Raw r(s.p);
        slides(r, [&](int a, int b, int) {
            Raw q = r; q.slide(side, a, b);
            out.push_back(make(q, NONE, 1, a, b));
        });
    }
    // The children of a card, the best KC kept (static value for side).
    void keep_best(size_t from) {
        if (KC <= 0 || out.size() - from <= size_t(KC)) return;
        std::vector<std::pair<int, size_t>> v;
        for (size_t i = from; i < out.size(); i++) v.push_back({-stat(out[i].s, side), i});
        std::partial_sort(v.begin(), v.begin() + KC, v.end());
        std::vector<Child> kept;
        for (int i = 0; i < KC; i++) kept.push_back(out[v[i].second]);
        out.resize(from);
        out.insert(out.end(), kept.begin(), kept.end());
    }
    // A card played before the move: effects (raw positions, side to move) of which the best
    // KE are kept, each followed by every ordinary slide.
    void before_move(uint8_t card, std::vector<std::pair<Raw, std::array<int8_t, 2>>>& eff) {
        if (eff.empty()) return;
        if (G_FX != -99) {
            std::erase_if(eff, [](const auto& e) { return e.second[0] != G_FX || e.second[1] != G_FY; });
        } else if (G_LAZY) {
            for (auto& [r, xy] : eff) {
                if (!mobile(r)) continue;
                Child c;
                c.s = s; c.card = card; c.x = xy[0]; c.y = xy[1]; c.lazy = true;
                out.push_back(c);
            }
            return;
        }
        if (KE > 0 && int(eff.size()) > KE) {
            std::vector<std::pair<int, size_t>> v;
            Yolah y;
            for (size_t i = 0; i < eff.size(); i++) { eff[i].first.put(y); v.push_back({-stat(y, side), i}); }
            std::partial_sort(v.begin(), v.begin() + KE, v.end());
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> k;
            for (int i = 0; i < KE; i++) k.push_back(eff[v[i].second]);
            eff = k;
        }
        for (auto& [r, xy] : eff)
            slides(r, [&](int a, int b, int) {
                Raw q = r; q.slide(side, a, b);
                Child c = make(q, card, 1, a, b, xy[0], xy[1]);
                if (card == GIVRE || card == RIPOSTE) c.s.frozen |= uint8_t(1 << opp);
                out.push_back(c);
            });
    }
    // A slide followed by an effect on the raw position (after the slide): fn(q, a, b, d) adds children.
    template <class F> void with_slide(F fn) {
        Raw r(s.p);
        slides(r, [&](int a, int b, int d) { Raw q = r; q.slide(side, a, b); fn(q, a, b, d); });
    }
    // A move instead of the slide: a piece from a to b (b free), touched squares checked.
    void jump(uint8_t card, const Raw& r, int a, int b, uint64_t touched, int pts = 1, int x = -1) {
        int fs = active_forced(r);
        if (fs >= 0 && a != fs) return;
        if (blocked(touched | bit(b)) || (off & bit(a))) return;
        Raw q = r; q.slide(side, a, b);
        out.push_back(make(q, card, pts, a, b, x));
    }

    void card(uint8_t c) {
        Raw r(s.p);
        uint64_t fr = r.free(), occ = r.occ();
        size_t from = out.size();
        auto ahead = [](int sq, int d, int n) { int f = fl(sq) + DF[d] * n, k = rk(sq) + DR[d] * n; return on(f, k) ? sqr(f, k) : -1; };
        switch (c) {
        case SAUT_LIBRE:
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1)
                for (uint64_t t = fr; t; t &= t - 1) jump(c, r, std::countr_zero(bb), std::countr_zero(t), 0);
            break;
        case CAVALIER: {
            const int KF[8] = {1, 2, 2, 1, -1, -2, -2, -1}, KR[8] = {2, 1, -1, -2, -2, -1, 1, 2};
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                for (int i = 0; i < 8; i++) {
                    int f = fl(a) + KF[i], k = rk(a) + KR[i];
                    if (on(f, k) && (fr & bit(sqr(f, k)))) jump(c, r, a, sqr(f, k), 0);
                }
            }
            break;
        }
        case FRANCHISSEMENT:
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                for (int d = 0; d < 8; d++) {
                    int o = ahead(a, d, 1), t = ahead(a, d, 2);
                    if (o >= 0 && t >= 0 && (occ & bit(o)) && (fr & bit(t))) jump(c, r, a, t, bit(o));
                }
            }
            break;
        case ANTIPODES:
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb), t = 63 - a;
                if (fr & bit(t)) jump(c, r, a, t, 0);
            }
            break;
        case FORAGE: {
            int fs = active_forced(r);
            for (uint64_t bb = r.pc[side] & ~off; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                if (fs >= 0 && a != fs) continue;
                for (uint64_t t = AROUND8[a] & r.hole; t; t &= t - 1) {
                    int b = std::countr_zero(t);
                    if (blocked(bit(b))) continue;
                    Raw q = r; q.hole &= ~bit(b); q.slide(side, a, b);
                    out.push_back(make(q, c, 1, a, b));
                }
            }
            break;
        }
        case DOUBLE_PAS: {
            int fs = active_forced(r);
            for (uint64_t bb = r.pc[side] & ~off; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                if (fs >= 0 && a != fs) continue;
                for (uint64_t t1 = AROUND8[a] & fr; t1; t1 &= t1 - 1) {
                    int x = std::countr_zero(t1);
                    for (uint64_t t2 = AROUND8[x] & fr; t2; t2 &= t2 - 1) {
                        int b = std::countr_zero(t2);
                        if (blocked(bit(x) | bit(b))) continue;
                        Raw q = r; q.slide(side, a, x); q.slide(side, x, b);
                        out.push_back(make(q, c, 2, a, b, x));
                    }
                }
            }
            break;
        }
        case SILLAGE:
            with_slide([&](Raw& q, int a, int b, int d) {
                int t = ahead(a, (d + 4) & 7, 1);
                if (t >= 0 && (q.free() & bit(t)) && !blocked(bit(t))) { Raw z = q; z.hole |= bit(t); out.push_back(make(z, c, 1, a, b, t)); }
            });
            break;
        case FLANC:
            with_slide([&](Raw& q, int a, int b, int d) {
                for (int side_d : {(d + 2) & 7, (d + 6) & 7}) {
                    int t = ahead(b, side_d, 1);
                    if (t >= 0 && (q.free() & bit(t)) && !blocked(bit(t))) { Raw z = q; z.hole |= bit(t); out.push_back(make(z, c, 1, a, b, t)); }
                }
            });
            break;
        case ECLIPSE:
            with_slide([&](Raw& q, int a, int b, int) {
                int t = 63 - b;
                if ((q.free() & bit(t)) && !blocked(bit(t))) { Raw z = q; z.hole |= bit(t); out.push_back(make(z, c, 1, a, b, t)); }
            });
            break;
        case METEORES: {
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            uint64_t ok = fr & ~forbid;
            for (uint64_t t1 = ok; t1; t1 &= t1 - 1)
                for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                    int x = std::countr_zero(t1), y = std::countr_zero(t2);
                    Raw q = r; q.hole |= bit(x) | bit(y);
                    eff.push_back({q, {int8_t(x), int8_t(y)}});
                }
            before_move(c, eff);
            break;
        }
        case CAGE: {
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            for (uint64_t bb = r.pc[opp]; bb; bb &= bb - 1) {
                int t = std::countr_zero(bb);
                uint64_t lib = AROUND8[t] & fr;
                if (!lib || std::popcount(lib) > 4 || blocked(lib)) continue;
                Raw q = r; q.hole |= lib;
                eff.push_back({q, {int8_t(t), -1}});
            }
            before_move(c, eff);
            break;
        }
        case SOURCE:
            with_slide([&](Raw& q, int a, int b, int) {
                for (uint64_t t = AROUND8[a] & r.hole; t; t &= t - 1) {
                    int x = std::countr_zero(t);
                    if (blocked(bit(x))) continue;
                    Raw z = q; z.hole &= ~bit(x); out.push_back(make(z, c, 1, a, b, x));
                }
            });
            break;
        case ECLUSE:
            with_slide([&](Raw& q, int a, int b, int d) {
                int fwd = ahead(b, d, 1), back = ahead(a, (d + 4) & 7, 1);
                if (fwd < 0 || back < 0 || !(r.hole & bit(fwd)) || !(q.free() & bit(back))) return;
                if (blocked(bit(fwd) | bit(back))) return;
                Raw z = q; z.hole = (z.hole & ~bit(fwd)) | bit(back);
                out.push_back(make(z, c, 1, a, b, fwd, back));
            });
            break;
        case GLISSEMENT: {
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            for (uint64_t t1 = r.hole & ~forbid; t1; t1 &= t1 - 1)
                for (uint64_t t2 = fr & ~forbid; t2; t2 &= t2 - 1) {
                    int x = std::countr_zero(t1), y = std::countr_zero(t2);
                    Raw q = r; q.hole = (q.hole & ~bit(x)) | bit(y);
                    eff.push_back({q, {int8_t(x), int8_t(y)}});
                }
            before_move(c, eff);
            break;
        }
        case PONT: {
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            uint64_t ok = r.hole & ~forbid;
            for (uint64_t t1 = ok; t1; t1 &= t1 - 1)
                for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                    int x = std::countr_zero(t1), y = std::countr_zero(t2);
                    Raw q = r; q.hole &= ~(bit(x) | bit(y));
                    eff.push_back({q, {int8_t(x), int8_t(y)}});
                }
            before_move(c, eff);
            break;
        }
        case PERMUTATION:
            with_slide([&](Raw& q, int a, int b, int) {
                for (uint64_t t = AROUND8[b] & q.pc[opp]; t; t &= t - 1) {
                    int x = std::countr_zero(t);
                    if (blocked(bit(x) | bit(b))) continue;
                    Raw z = q;
                    z.pc[side] ^= bit(b) | bit(x); z.pc[opp] ^= bit(b) | bit(x);
                    out.push_back(make(z, c, 1, a, b, x));
                }
            });
            break;
        case REFOULEMENT:
            with_slide([&](Raw& q, int a, int b, int d) {
                int o = ahead(b, d, 1), t = ahead(b, d, 2);
                if (o < 0 || t < 0 || !(q.pc[opp] & bit(o)) || !(q.free() & bit(t))) return;
                if (blocked(bit(o) | bit(t))) return;
                Raw z = q; z.slide(opp, o, t);
                out.push_back(make(z, c, 1, a, b, o));
            });
            break;
        case REMPART3: case REMPART4: {
            int maxl = c == REMPART3 ? 3 : 4;
            with_slide([&](Raw& q, int a, int b, int) {
                int len = std::max(std::abs(fl(b) - fl(a)), std::abs(rk(b) - rk(a)));
                if (len < 2 || len > maxl) return;
                Raw z = q; uint64_t walls = PATH[a][b] & ~bit(b);
                z.hole |= walls;
                out.push_back(make(z, c, 1 + std::popcount(walls), a, b));
            });
            break;
        }
        case BELIER: case BELIER_TROU:
            with_slide([&](Raw& q, int a, int b, int) {
                uint64_t qfr = q.free();
                for (int d = 0; d < 8; d++) {
                    int o = ahead(b, d, 1);
                    if (o < 0 || !(q.pc[opp] & bit(o)) || blocked(bit(o))) continue;
                    int t = -1;
                    for (int n = ahead(o, d, 1); n >= 0 && (qfr & bit(n)) && !blocked(bit(n)); n = ahead(n, d, 1)) t = n;
                    if (t < 0) continue;
                    Raw z = q; z.pc[opp] ^= bit(o) | bit(t);
                    if (c == BELIER_TROU) z.hole |= bit(o);
                    out.push_back(make(z, c, 1, a, b, o, t));
                }
            });
            break;
        case PERCEE:
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                for (int d = 0; d < 8; d++) {
                    uint64_t crossed = 0;
                    for (int t = ahead(a, d, 1); t >= 0 && !((r.pc[0] | r.pc[1]) & bit(t)); t = ahead(t, d, 1)) {
                        crossed |= bit(t);
                        uint64_t opened = crossed & r.hole;
                        if (!opened) continue;
                        Raw q = r; q.hole &= ~opened;
                        jump(c, q, a, t, crossed);
                    }
                }
            }
            break;
        case EXPLOSION: {
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int x = std::countr_zero(bb);
                uint64_t around = AROUND8[x];
                if (around & (r.pc[0] | r.pc[1])) continue;
                uint64_t opened = around & r.hole;
                if (!opened || blocked(opened)) continue;
                Raw q = r; q.hole &= ~opened;
                eff.push_back({q, {int8_t(x), -1}});
            }
            before_move(c, eff);
            break;
        }
        case ASPIRATION:
            with_slide([&](Raw& q, int a, int b, int d) {
                int o = ahead(a, (d + 4) & 7, 1);
                if (o < 0 || !(q.pc[opp] & bit(o))) return;
                if (blocked(bit(o) | bit(a))) return;
                Raw z = q; z.hole &= ~bit(a); z.slide(opp, o, a);
                out.push_back(make(z, c, 1, a, b, o));
            });
            break;
        case GIVRE: {
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff{{r, {-1, -1}}};
            before_move(c, eff);
            break;
        }
        case RICOCHET1: case RICOCHET2: {
            int maxb = c == RICOCHET1 ? 1 : 2;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                for (int d : {1, 3, 5, 7}) {
                    int df = DF[d], dr = DR[d], f = fl(a), k = rk(a), bounces = 0;
                    uint64_t path = 0;
                    for (int steps = 0; steps < 30; steps++) {
                        int nf = f + df, nk = k + dr;
                        bool fo = nf < 0 || nf > 7, ko = nk < 0 || nk > 7;
                        if (fo || ko) {
                            if ((fo && ko) || bounces == maxb) break;   // a corner: no bounce
                            bounces++;
                            if (fo) df = -df;
                            if (ko) dr = -dr;
                            nf = f + df; nk = k + dr;
                            if (!on(nf, nk)) break;
                        }
                        int t = sqr(nf, nk);
                        if (!(fr & bit(t))) break;
                        path |= bit(t);
                        f = nf; k = nk;
                        if (bounces > 0) jump(c, r, a, t, path);
                    }
                }
            }
            break;
        }
        case BOUCLIER1: case BOUCLIER2:
            with_slide([&](Raw& q, int a, int b, int) {
                for (uint64_t bb = q.pc[side]; bb; bb &= bb - 1) {
                    int z = std::countr_zero(bb);
                    Child ch = make(q, c, 1, a, b, z);
                    ch.s.shield_vs = uint8_t(opp);
                    ch.s.shield = (c == BOUCLIER1 ? AROUND8[z] : AROUND_R2[z]) | bit(z);
                    out.push_back(ch);
                }
            });
            break;
        case TELEPORT1: case TELEPORT2:
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                uint64_t near = 0;
                for (uint64_t o = r.pc[side] & ~bit(a); o; o &= o - 1) near |= AROUND8[std::countr_zero(o)];
                for (uint64_t t = near & fr; t; t &= t - 1) jump(c, r, a, std::countr_zero(t), 0, c == TELEPORT1 ? 1 : 2);
            }
            break;
        case MACHINE2: case MACHINE4: case ANNULATION: {
            int n = c == MACHINE4 ? 4 : 2;
            if (int(h.size()) < n) break;
            if (c == ANNULATION && !s.lastcard[opp]) break;
            const St& old = h[h.size() - n];
            if (old.p.current_player() != side) break;
            if (forbid) break;   // under a shield: no rewinding (the zone would not hold)
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff{{Raw(old.p), {-1, -1}}};
            before_move(c, eff);
            break;
        }
        case ZUGZWANG1: case ZUGZWANG0: {
            if (active_forced(r) >= 0) break;
            Raw q = r;
            out.push_back(make(q, c, c == ZUGZWANG1 ? 1 : 0));
            break;
        }
        // ─── Nouvelles cartes (31..46) ──────────────────────────────────────
        case ECLAT: {
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            for (uint64_t t = fr & ~forbid; t; t &= t - 1) {
                int x = std::countr_zero(t);
                Raw q = r; q.hole |= bit(x);
                eff.push_back({q, {int8_t(x), -1}});
            }
            before_move(c, eff);
            break;
        }
        case PASSERELLE: {
            // Rouvre 1 trou orthogonalement adjacent a une de vos pieces, puis glissade
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            uint64_t my_orth = 0;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int p = std::countr_zero(bb);
                for (int d : {0, 2, 4, 6}) {
                    int nb = ahead(p, d, 1);
                    if (nb >= 0) my_orth |= bit(nb);
                }
            }
            for (uint64_t t = r.hole & my_orth & ~forbid; t; t &= t - 1) {
                int x = std::countr_zero(t);
                Raw q = r; q.hole &= ~bit(x);
                eff.push_back({q, {int8_t(x), -1}});
            }
            before_move(c, eff);
            break;
        }
        case DECALAGE: {
            // Apres la glissade A->B : un trou (deja present) adjacent a B redevient libre,
            // et une case libre adjacente a B devient un trou.
            with_slide([&](Raw& q, int a, int b, int) {
                uint64_t holes_b = AROUND8[b] & r.hole & ~forbid;
                uint64_t frees_b = AROUND8[b] & q.free() & ~forbid;
                for (uint64_t t1 = holes_b; t1; t1 &= t1 - 1) {
                    int x = std::countr_zero(t1);
                    for (uint64_t t2 = frees_b; t2; t2 &= t2 - 1) {
                        int y = std::countr_zero(t2);
                        Raw z = q; z.hole = (z.hole & ~bit(x)) | bit(y);
                        out.push_back(make(z, c, 1, a, b, x, y));
                    }
                }
            });
            break;
        }
        case SAUT_AXE: {
            // A la place du coup : saute de 2 ou 3 cases orthogonalement (par-dessus tout obstacle)
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                for (int d : {0, 2, 4, 6}) {
                    for (int dist : {2, 3}) {
                        int t = ahead(a, d, dist);
                        if (t >= 0 && (fr & bit(t))) jump(c, r, a, t, 0);
                    }
                }
            }
            break;
        }
        case ENTRAVE: {
            // Avant le coup : choisit une piece adverse ayant >= 3 libertes, ferme 2 de ces cases libres
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            std::array<uint64_t, 64> seen{};   // two pieces can share the pair of squares: once
            for (uint64_t bb = r.pc[opp]; bb; bb &= bb - 1) {
                int e = std::countr_zero(bb);
                uint64_t lib_all = AROUND8[e] & fr;
                if (std::popcount(lib_all) < 3) continue;
                uint64_t lib = lib_all & ~forbid;
                if (std::popcount(lib) < 2) continue;
                for (uint64_t t1 = lib; t1; t1 &= t1 - 1)
                    for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                        int x = std::countr_zero(t1), y = std::countr_zero(t2);
                        if (seen[size_t(x)] & bit(y)) continue;
                        seen[size_t(x)] |= bit(y);
                        Raw q = r; q.hole |= bit(x) | bit(y);
                        eff.push_back({q, {int8_t(x), int8_t(y)}});
                    }
            }
            before_move(c, eff);
            break;
        }
        case CLOISON: {
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            uint64_t my_r2 = 0;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) my_r2 |= AROUND_R2[std::countr_zero(bb)];
            uint64_t ok = fr & ~forbid;
            for (uint64_t t1 = ok; t1; t1 &= t1 - 1) {
                int x = std::countr_zero(t1);
                for (int d : {0, 2}) { // East and North -> each orthogonal pair counted once
                    int y = ahead(x, d, 1);
                    if (y >= 0 && (ok & bit(y)) && ((bit(x) | bit(y)) & my_r2)) {
                        Raw q = r; q.hole |= bit(x) | bit(y);
                        eff.push_back({q, {int8_t(x), int8_t(y)}});
                    }
                }
            }
            before_move(c, eff);
            break;
        }
        case EMPREINTE:
            // Apres la glissade A->B : ferme 1 case libre adjacente a l'arrivee B
            with_slide([&](Raw& q, int a, int b, int) {
                for (uint64_t t = AROUND8[b] & q.free() & ~forbid; t; t &= t - 1) {
                    int x = std::countr_zero(t);
                    Raw z = q; z.hole |= bit(x);
                    out.push_back(make(z, c, 1, a, b, x));
                }
            });
            break;
        case OUVERTURE:
            // Apres la glissade A->B : rouvre 1 trou (deja present avant le tour) adjacent a B
            with_slide([&](Raw& q, int a, int b, int) {
                for (uint64_t t = AROUND8[b] & r.hole & ~forbid; t; t &= t - 1) {
                    int x = std::countr_zero(t);
                    Raw z = q; z.hole &= ~bit(x);
                    out.push_back(make(z, c, 1, a, b, x));
                }
            });
            break;
        case CHOC:
            // Apres la glissade A->B : repousse 1 piece adverse adjacente a B sur une case libre adjacente a elle
            with_slide([&](Raw& q, int a, int b, int) {
                uint64_t qfr = q.free();
                for (uint64_t ob = AROUND8[b] & q.pc[opp]; ob; ob &= ob - 1) {
                    int o = std::countr_zero(ob);
                    if (blocked(bit(o))) continue;
                    for (uint64_t tb = AROUND8[o] & qfr & ~forbid; tb; tb &= tb - 1) {
                        int t = std::countr_zero(tb);
                        Raw z = q; z.slide(opp, o, t);
                        out.push_back(make(z, c, 1, a, b, o, t));
                    }
                }
            });
            break;
        case LEVITATION:
            with_slide([&](Raw& q, int a, int b, int) {
                if (!blocked(bit(a))) {
                    Raw z = q; z.hole &= ~bit(a);
                    out.push_back(make(z, c, 1, a, b));
                }
            });
            break;
        case RIPOSTE: {
            if (!s.lastcard[opp]) break;
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            uint64_t my_adj = 0;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) my_adj |= AROUND8[std::countr_zero(bb)];
            for (uint64_t t = r.hole & my_adj & ~forbid; t; t &= t - 1) {
                int x = std::countr_zero(t);
                Raw q = r; q.hole &= ~bit(x);
                eff.push_back({q, {int8_t(x), -1}});
            }
            if (eff.empty()) eff.push_back({r, {-1, -1}});
            before_move(c, eff);
            break;
        }
        case CONTRE_TERRAIN: {
            if (!s.lastcard[opp] || h.empty()) break;
            uint64_t prev_hole = h.back().p.empty_bitboard();
            uint64_t added = r.hole & ~prev_hole;
            uint64_t removed = prev_hole & fr;
            uint64_t changed = added | removed;
            if (!changed || blocked(changed)) break;
            Raw q = r;
            q.hole = (q.hole & ~added) | removed;
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff{{q, {-1, -1}}};
            before_move(c, eff);
            break;
        }
        case SANCTION: {
            // Uniquement si l'adversaire vient de jouer une carte : glissade normale + 3 pts bonus (total 4 pts),
            // ou +3 pts sur place si aucune glissade legale.
            if (!s.lastcard[opp]) break;
            size_t before_sanction = out.size();
            with_slide([&](Raw& q, int a, int b, int) {
                out.push_back(make(q, c, 4, a, b));
            });
            if (out.size() == before_sanction) {
                Raw q = r;
                out.push_back(make(q, c, 3));
            }
            break;
        }
        case TEMPO: {
            if (active_forced(r) >= 0) break;
            for (uint64_t t = fr & ~forbid; t; t &= t - 1) {
                int x = std::countr_zero(t);
                Raw q = r; q.hole |= bit(x);
                out.push_back(make(q, c, 1, -1, -1, x));
            }
            break;
        }
        case SOMMATION:
            with_slide([&](Raw& q, int a, int b, int) {
                uint64_t qfr = q.free();
                for (uint64_t bb = q.pc[opp]; bb; bb &= bb - 1) {
                    int t = std::countr_zero(bb);
                    if ((AROUND8[t] & qfr) && !blocked(bit(t))) {
                        Child ch = make(q, c, 1, a, b, t);
                        ch.s.forced_vs = uint8_t(opp);
                        ch.s.forced_sq = uint8_t(t);
                        out.push_back(ch);
                    }
                }
            });
            break;
        case SABLIER: {
            if (active_forced(r) >= 0) break;
            uint64_t my_adj = 0;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) my_adj |= AROUND8[std::countr_zero(bb)];
            for (uint64_t t = r.hole & my_adj & ~forbid; t; t &= t - 1) {
                int x = std::countr_zero(t);
                Raw q = r; q.hole &= ~bit(x);
                out.push_back(make(q, c, 1, -1, -1, x));
            }
            break;
        }
        // ── Astra ──
        case TRAVERSEE:   // instead of the move: to a free square of the same rank
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                for (uint64_t t = fr & (255ULL << (8 * rk(a))); t; t &= t - 1) jump(c, r, a, std::countr_zero(t), 0);
            }
            break;
        case PUITS: case IMPACT: case NASSE: case TAQUIN: case REPARATION: {
            // before the move: Puits opens a hole next to one of our pieces, Impact closes a free
            // square next to one, Nasse closes the 1 or 2 last free neighbours of an enemy piece,
            // Taquin moves a hole to a neighbouring free square (both next to our pieces),
            // Réparation (after an enemy card) opens a hole that this card made
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            uint64_t near = 0;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) near |= AROUND8[std::countr_zero(bb)];
            if (c == REPARATION) {
                if (!s.lastcard[opp] || h.empty()) break;
                near = ~h.back().p.empty_bitboard();
            }
            if (c == NASSE) {
                for (uint64_t bb = r.pc[opp]; bb; bb &= bb - 1) {
                    int x = std::countr_zero(bb);
                    uint64_t z = fr & AROUND8[x];
                    if (z && std::popcount(z) <= 2 && !blocked(z)) { Raw q = r; q.hole |= z; eff.push_back({q, {int8_t(x), -1}}); }
                }
            } else
                for (uint64_t v = near & ~forbid & (c == IMPACT ? fr : r.hole); v; v &= v - 1) {
                    int x = std::countr_zero(v);
                    Raw q = r; q.hole ^= bit(x);
                    if (c != TAQUIN) eff.push_back({q, {int8_t(x), -1}});
                    else
                        for (uint64_t t = AROUND8[x] & near & fr & ~forbid; t; t &= t - 1) {
                            int y = std::countr_zero(t);
                            Raw z = q; z.hole |= bit(y);
                            eff.push_back({z, {int8_t(x), int8_t(y)}});
                        }
                }
            before_move(c, eff);
            break;
        }
        case GALERIE:   // after the slide: the two holes B + D and B + 2D are opened
            with_slide([&](Raw& q, int a, int b, int d) {
                int x = ahead(b, d, 1), y = ahead(b, d, 2);
                if (x < 0 || y < 0) return;
                uint64_t m = bit(x) | bit(y);
                if ((m & r.hole) != m || blocked(m)) return;
                Raw z = q; z.hole ^= m;
                out.push_back(make(z, c, 1, a, b, x, y));
            });
            break;
        case ATTENTE_PARITE:   // instead of the move, with an odd number of free squares: nothing, 1 point
            if (std::popcount(fr) % 2 && active_forced(r) < 0) out.push_back(make(r, c, 1));
            break;
        case ATTENTE2:   // instead of the move: nothing, 2 points
            if (active_forced(r) < 0) out.push_back(make(r, c, 2));
            break;
        case ACCELERATION:   // with an even number of free squares: the slide gives 2 points
            if (std::popcount(fr) % 2 == 0)
                with_slide([&](Raw& q, int a, int b, int) { out.push_back(make(q, c, 2, a, b)); });
            break;
        // ── Embargo: the slide, then a penalty if the opponent plays a card in its next turns ──
        case EMBARGO4_PTS: case EMBARGO4_CARTE: case EMBARGO4_TOUR: case EMBARGO2_PTS: case EMBARGO6_PTS: {
            int turns = c == EMBARGO2_PTS ? 2 : c == EMBARGO6_PTS ? 6 : 4;
            int kind = c == EMBARGO4_CARTE ? 1 : c == EMBARGO4_TOUR ? 2 : 0;
            with_slide([&](Raw& q, int a, int b, int) {
                Child ch = make(q, c, 1, a, b);
                ch.s.emb_turns[opp] = uint8_t(turns);
                ch.s.emb_kind[opp] = uint8_t(kind);
                out.push_back(ch);
            });
            break;
        }
        // ── restrictions of movement: the slide, then N turns of restricted slides ──
        case TOUR_ADV: case FOU_ADV: case TOUR_TOUS: case FOU_TOUS: case LENTEUR: {
            uint8_t dirs = c == TOUR_ADV || c == TOUR_TOUS ? 0x55 : c == FOU_ADV || c == FOU_TOUS ? 0xAA : 0xFF;
            uint8_t len = c == LENTEUR ? 2 : 7;
            int turns = c == TOUR_TOUS || c == FOU_TOUS ? 4 : 3;
            bool both = c == TOUR_TOUS || c == FOU_TOUS;
            with_slide([&](Raw& q, int a, int b, int) {
                Child ch = make(q, c, 1, a, b);
                for (int t : {opp, side}) {
                    if (t == side && !both) continue;
                    ch.s.dirs[t] = dirs; ch.s.maxlen[t] = len; ch.s.restr_turns[t] = uint8_t(turns);
                }
                out.push_back(ch);
            });
            break;
        }
        // ── Abnégation: one of our pieces gives k free neighbours (closed) for k holes next to
        // our other pieces (opened), then the slide; the squares are chosen by their own value ──
        case ABNEGATION2: case ABNEGATION3: case ABNEGATION_TOUT: {
            const int kmax = trades_of(c);
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            if (picks) {
                eff.push_back({traded(*picks), {-1, -1}});
                before_move(c, eff);
                break;
            }
            // without a choice (alpha-beta, first MCTS, random games): for a piece and a number of squares, the
            // best ones by our value
            Yolah y;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int pce = std::countr_zero(bb);
                auto [give, take] = trade(r, pce);
                auto ranked = [&](uint64_t m, bool close) {
                    std::vector<std::pair<int, int>> v;
                    for (uint64_t t = m; t; t &= t - 1) {
                        int x = std::countr_zero(t);
                        Raw q = r; q.hole ^= bit(x); q.put(y);
                        v.push_back({-stat(y, side), x});
                    }
                    std::sort(v.begin(), v.end());
                    (void)close;
                    return v;
                };
                auto g = ranked(give, true), t = ranked(take, false);
                int kk = std::min({kmax, int(g.size()), int(t.size())});
                for (int k = 1; k <= kk; k++) {
                    Raw q = r;
                    for (int i = 0; i < k; i++) q.hole = (q.hole | bit(g[i].second)) & ~bit(t[i].second);
                    eff.push_back({q, {int8_t(pce), int8_t(k)}});
                }
            }
            before_move(c, eff);
            break;
        }
        // ── declared objectives: the slide, then the objective is active ──
        case ALIGN_DECL: case GEOLIER_DECL: case TERRITOIRE_DECL: {
            uint8_t o = c == ALIGN_DECL ? O_ALIGN : c == GEOLIER_DECL ? O_GEOLIER : O_TERRITOIRE;
            with_slide([&](Raw& q, int a, int b, int) {
                Child ch = make(q, c, 1, a, b);
                ch.s.obj[side] |= o;
                check_objectives(ch.s, side);
                out.push_back(ch);
            });
            break;
        }
        case CIBLES: {
            // two free squares as targets (among those our pieces reach in one slide, the
            // most open first), then the slide; reached when a piece of ours has stood on both
            if (picks) { with_slide([&](Raw& q, int a, int b, int) { out.push_back(make(q, c, 1, a, b)); }); break; }
            const uint64_t att = reach(side);
            std::vector<std::pair<int, uint64_t>> pairs;
            for (uint64_t t1 = att; t1; t1 &= t1 - 1)
                for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                    int x = std::countr_zero(t1), y2 = std::countr_zero(t2);
                    pairs.push_back({-(std::popcount(AROUND8[x] & fr) + std::popcount(AROUND8[y2] & fr)), bit(x) | bit(y2)});
                }
            std::sort(pairs.begin(), pairs.end());
            if (KE > 0 && int(pairs.size()) > KE) pairs.resize(KE);
            // The move is identical for every target pair. Compute its
            // effects once per slide and retain the original pair-major order.
            if (pairs.empty()) break;
            std::vector<Child> base;
            with_slide([&](Raw& q,int a,int b,int) {
                base.push_back(make(q,c,1,a,b));
            });
            for (const auto& [v,tg]:pairs) for (Child ch:base) {
                ch.x=std::countr_zero(tg);
                ch.y=63-std::countl_zero(tg);
                ch.s.obj[side]|=O_CIBLES;
                ch.s.targets[side]=tg;
                ch.s.reached[side]=0;
                check_objectives(ch.s,side);
                out.push_back(ch);
            }
            break;
        }
        // ── Roi: the slide, then an enemy piece is hunted ──
        case ROI_PROCHE3: case ROI_PROCHE5: case ROI_LOIN3: case ROI_LOIN5: {
            bool near = c == ROI_PROCHE3 || c == ROI_PROCHE5;
            int turns = c == ROI_PROCHE3 || c == ROI_LOIN3 ? 3 : 5;
            with_slide([&](Raw& q, int a, int b, int) {
                uint64_t qfr = q.free();
                for (uint64_t bb = q.pc[opp]; bb; bb &= bb - 1) {
                    int t = std::countr_zero(bb), lib = std::popcount(AROUND8[t] & qfr);
                    if (lib == 0 || (near ? lib > 2 : lib < 3)) continue;
                    Child ch = make(q, c, 1, a, b, t);
                    if (ch.s.hunt_won >= 0) continue;
                    ch.s.king[side] = uint8_t(t);
                    ch.s.king_turns[side] = uint8_t(turns);
                    out.push_back(ch);
                }
            });
            break;
        }
        // ── Zone interdite: Y free squares the opponent can neither stop on nor pass, then the slide ──
        case ZONE2_3: case ZONE2_5: case ZONE3_3: case ZONE3_5: {
            int y = c == ZONE2_3 || c == ZONE2_5 ? 2 : 3;
            int turns = c == ZONE2_3 || c == ZONE3_3 ? 3 : 5;
            // the squares the opponent reaches in one slide, ranked by our value once closed;
            // the zones from the best 6 when every action is made at once (alpha-beta, first MCTS)
            if (picks) { with_slide([&](Raw& q, int a, int b, int) { out.push_back(make(q, c, 1, a, b)); }); break; }
            const uint64_t att = reach(opp);
            std::vector<std::pair<int, int>> one;
            Yolah yy;
            for (uint64_t t = att; t; t &= t - 1) {
                Raw q = r; q.hole |= t & -t; q.put(yy);
                one.push_back({-stat(yy, side), std::countr_zero(t)});
            }
            std::sort(one.begin(), one.end());
            if (one.size() > 6) one.resize(6);
            if (int(one.size()) < y) break;
            std::vector<std::pair<int, uint64_t>> zones;
            int n = int(one.size());
            auto add = [&](uint64_t z) { Raw q = r; q.hole |= z; q.put(yy); zones.push_back({-stat(yy, side), z}); };
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++) {
                    uint64_t z = bit(one[i].second) | bit(one[j].second);
                    if (y == 2) add(z);
                    else for (int k = j + 1; k < n; k++) add(z | bit(one[k].second));
                }
            std::sort(zones.begin(), zones.end());
            if (KE > 0 && int(zones.size()) > KE) zones.resize(KE);
            for (auto& [v, z] : zones)
                with_slide([&](Raw& q, int a, int b, int) {
                    Child ch = make(q, c, 1, a, b, std::countr_zero(z), 63 - std::countl_zero(z));
                    ch.s.zone[opp] = z & ~q.pc[side];   // our piece may stop on one: it is not free any more
                    ch.s.zone_turns[opp] = uint8_t(turns);
                    out.push_back(ch);
                });
            break;
        }
        // ── Joker: the actions of a card of the opponent, the Joker leaves our hand ──
        case JOKER_PAQUET: case JOKER_MAIN: {
            // Joker (paquet): a card the opponent has already played; (main): a card of its hand
            Hand pool = (c == JOKER_PAQUET ? s.played[opp] : s.hand[opp]) & ~JOKERS & allowed(s, side);
            for (Hand hh = pool; hh; hh &= hh - 1) {
                int c2 = hctz(hh);
                if (permanent_objective(c2) || (only_copy && c2 != only_copy)) continue;   // not a card that is played
                size_t i0 = out.size();
                card(uint8_t(c2));
                for (size_t i = i0; i < out.size(); i++) {
                    out[i].s.hand[side] &= ~hbit(c);
                    if (s.hand[side] & hbit(c2)) out[i].s.hand[side] |= hbit(c2);   // our own copy stays
                    out[i].s.played[side] = s.played[side] | hbit(c);
                    out[i].card = c;
                    out[i].copy = uint8_t(c2);
                    out[i].s.lastid[side] = uint8_t(c2);
                }
            }
            break;
        }
        // ── Échange: a slide of an enemy piece, the opponent's next turn a slide of ours ──
        case ECHANGE_PROPRIO: case ECHANGE_JOUEUR: {
            if (active_forced(r) >= 0) break;
            bool owner = c == ECHANGE_PROPRIO;
            enemy_slides(opp, owner, c, [&](Child ch) {
                ch.s.swap_vs = uint8_t(opp);
                ch.s.swap_owner = owner;
                out.push_back(ch);
            });
            break;
        }
        // ── counters by category: after an enemy card (Libération: an effect against us) ──
        case RAPPEL: case MACON: case EBOULEMENT: case ANCRAGE: {
            if (!s.lastcard[opp] || h.empty()) break;
            const Raw prev(h.back().p);   // before the enemy's last action
            uint64_t gone = prev.pc[opp] & ~r.pc[opp], came = r.pc[opp] & ~prev.pc[opp];
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            if (c == RAPPEL) {
                // the enemy piece back to its square (which is free again), its arrival a hole; +1 point
                if (category(s.lastid[opp]) != CAT_MOVE || std::popcount(gone) != 1 || std::popcount(came) != 1) break;
                if (blocked(gone | came)) break;
                Raw q = r;
                q.pc[opp] = (q.pc[opp] & ~came) | gone;
                q.hole = (q.hole & ~gone) | came;
                q.sc[side]++;
                eff.push_back({q, {int8_t(std::countr_zero(gone)), -1}});
            } else if (c == MACON) {
                // the squares the card closed (not the departure of the slide) free again,
                // then a free square next to an enemy piece closed
                uint64_t closed = r.hole & ~prev.hole & ~gone & ~r.pc[0] & ~r.pc[1];
                if (!closed || blocked(closed)) break;
                Raw q0 = r; q0.hole &= ~closed;
                uint64_t near = 0;
                for (uint64_t bb = q0.pc[opp]; bb; bb &= bb - 1) near |= AROUND8[std::countr_zero(bb)];
                for (uint64_t t = near & q0.free() & ~forbid; t; t &= t - 1) {
                    Raw q = q0; q.hole |= t & -t;
                    eff.push_back({q, {int8_t(std::countr_zero(closed)), int8_t(std::countr_zero(t))}});
                }
                if (eff.empty()) eff.push_back({q0, {int8_t(std::countr_zero(closed)), -1}});
            } else if (c == EBOULEMENT) {
                // the holes the card opened (and still free) closed again
                uint64_t opened = prev.hole & ~r.hole & r.free();
                if (!opened || blocked(opened)) break;
                Raw q = r; q.hole |= opened;
                eff.push_back({q, {int8_t(std::countr_zero(opened)), -1}});
            } else {
                // Ancrage: our pieces back where they were (an enemy piece standing there goes to
                // the square ours leaves), those squares free again; +1 point
                if (category(s.lastid[opp]) != CAT_PIECES) break;
                uint64_t was = prev.pc[side], now = r.pc[side];
                if (was == now) break;
                uint64_t back = was & ~now, left = now & ~was;
                if (std::popcount(back) != std::popcount(left) || blocked(back | left)) break;
                Raw q = r;
                uint64_t displaced = q.pc[opp] & back;   // Permutation: the enemy piece on our square
                q.pc[side] = was;
                q.pc[opp] = (q.pc[opp] & ~displaced);
                if (displaced) {   // to the squares ours leave, in order
                    uint64_t l = left;
                    for (uint64_t d = displaced; d && l; d &= d - 1, l &= l - 1) q.pc[opp] |= l & -l;
                }
                q.hole &= ~back;
                q.sc[side]++;
                eff.push_back({q, {int8_t(std::countr_zero(back)), -1}});
            }
            before_move(c, eff);
            break;
        }
        case LIBERATION: {
            // every effect against us lifted (Embargo, restrictions, Zone interdite, Cadrans,
            // Roi, Sommation, Bouclier), then an ordinary slide
            bool any = s.emb_turns[side] || s.restr_turns[side] || s.zone_turns[side] || s.off_turns[side]
                    || s.king_turns[opp] || s.forced_vs == side || s.shield_vs == side;
            if (!any) break;
            St free_s = s;
            free_s.emb_turns[side] = 0; free_s.restr_turns[side] = 0; free_s.dirs[side] = 255; free_s.maxlen[side] = 7;
            free_s.zone_turns[side] = 0; free_s.zone[side] = 0; free_s.off_turns[side] = 0; free_s.off[side] = 0;
            free_s.king_turns[opp] = 0; free_s.king[opp] = 64;
            if (free_s.forced_vs == side) { free_s.forced_vs = 2; free_s.forced_sq = 64; }
            if (free_s.shield_vs == side) { free_s.shield_vs = 2; free_s.shield = 0; }
            std::vector<Child> tmp;
            Gen g(free_s, h, tmp);
            g.normal();
            for (auto& ch : tmp) {
                ch.card = c;
                ch.s.hand[side] &= ~hbit(c); ch.s.used[side]++; ch.s.played[side] |= hbit(c);
                ch.s.lastcard[side] = 1; ch.s.lastid[side] = c;
                out.push_back(ch);
            }
            break;
        }
        case SABOTAGE: {
            // an enemy objective not reached yet is cancelled, then the slide
            uint8_t todo = s.obj[opp] & ~s.obj_done[opp];
            if (s.blind == opp) todo &= uint8_t(~s.perm[opp]);   // its permanent ones are unknown
            if (!todo) break;
            for (int o = 1; o < 256; o <<= 1) {
                if (!(todo & o)) continue;
                with_slide([&](Raw& q, int a, int b, int) {
                    Child ch = make(q, c, 1, a, b);
                    ch.s.obj[opp] &= uint8_t(~o);
                    if (o == O_CIBLES) ch.s.targets[opp] = 0;
                    out.push_back(ch);
                });
            }
            break;
        }
        // ── Cadrans: the slide, then only two quarters active ──
        case CADRANS_TOUS3: case CADRANS_TOUS5: case CADRANS_ADV3: case CADRANS_ADV5: {
            bool both = c == CADRANS_TOUS3 || c == CADRANS_TOUS5;
            int turns = c == CADRANS_TOUS3 || c == CADRANS_ADV3 ? 3 : 5;
            const uint64_t Q[4] = {0x0F0F0F0FULL, 0xF0F0F0F0ULL, 0x0F0F0F0FULL << 32, 0xF0F0F0F0ULL << 32};
            for (int i = 0; i < 4; i++)
                for (int j = i + 1; j < 4; j++) {
                    uint64_t inactive = ~(Q[i] | Q[j]);
                    with_slide([&](Raw& q, int a, int b, int) {
                        Child ch = make(q, c, 1, a, b, std::countr_zero(Q[i]), std::countr_zero(Q[j]));
                        for (int t : {opp, side}) {
                            if (t == side && !both) continue;
                            ch.s.off[t] = inactive; ch.s.off_turns[t] = uint8_t(turns);
                        }
                        out.push_back(ch);
                    });
                }
            break;
        }
        default: break;   // Blindage: never played
        }
        keep_best(from);
        // a Blindage of the opponent (if this side sees its hand): the counter fails
        if (out.size() > from && opp != s.blind)
            if (int bl = blindage_for(c, s.hand[opp])) { out.resize(from); out.push_back(failed(c, bl)); }
    }
    // A counter stopped by Blindage bl: the two cards are spent, the board does not change, and
    // the same side goes on with its turn: another counter or an ordinary action.
    Child failed(uint8_t c, int bl) {
        Child ch;
        ch.s = s; ch.card = c; ch.failed = true;
        ch.s.hand[side] &= ~hbit(c); ch.s.used[side]++; ch.s.played[side] |= hbit(c);
        ch.s.hand[opp] &= ~hbit(bl); ch.s.used[opp]++; ch.s.played[opp] |= hbit(bl);
        ch.s.rest[side] = 1;   // one card a turn, but for the counters
        if (s.emb_turns[side] && s.emb_kind[side] == 0) { Raw z(ch.s.p); z.sc[opp] += 2; z.put(ch.s.p); }   // Embargo
        if (s.emb_turns[side] && s.emb_kind[side] == 2) ch.s.frozen |= uint8_t(1 << side);   // the rest of the turn lost
        return ch;
    }
};

// Every action of the side to move.
void children(const St& s, const Hist& h, bool cards, std::vector<Child>& out) {
    out.clear();
    int side = s.p.current_player();
    if (s.frozen & (1 << side)) {   // Givre: a forced pass, not counted for the end
        Child c; c.s = s;
        c.s.frozen &= uint8_t(~(1 << side));
        c.s.p.play(Move::none());
        after_action(c.s, side, false, false, true);
        out.push_back(c);
        return;
    }
    Gen g(s, h, out);
    if (s.swap_vs == side) {   // Échange: a slide of an enemy piece, no card
        g.enemy_slides(1 - side, s.swap_owner, NONE, [&](Child ch) { out.push_back(ch); });
        if (out.empty()) {
            Child c; c.s = s;
            c.s.p.play(Move::none());
            after_action(c.s, side, false, true, true);
            out.push_back(c);
        }
        return;
    }
    g.normal();
    bool slides = !out.empty();
    if (cards && free_count(s) <= RULES.threshold && side != s.blind)
        for (Hand hand = s.hand[side] & (allowed(s, side) | JOKERS); hand; hand &= hand - 1) g.card(uint8_t(hctz(hand)));
    if (!slides) {
        // No slide: a pass, also with cards (they are optional). It counts for the end unless
        // the side only waited for its rest.
        Child c; c.s = s;
        c.s.p.play(Move::none());
        // Nor does the pass of a side whose slides are restricted for a while.
        bool counts = !((s.rest[side] || (s.emb_turns[side] && s.emb_kind[side] == 1)) && s.hand[side]) && !s.restr_turns[side] && !s.zone_turns[side] && !s.off_turns[side];
        after_action(c.s, side, false, counts, true);
        out.push_back(c);
    }
}
bool terminal(const St& s) { return s.passes >= 2 || s.hunt_won >= 0; }
// The value of a finished game for its side to move.
int terminal_value(const St& s) {
    int diff = final_diff(s, s.p.current_player());
    return diff * 1000 + (diff > 0 ? 200000 : diff < 0 ? -200000 : 0);
}
// The cards whose value is an answer to the opponent's card (--react).
bool reactive(Hand h) {
    for (; h; h &= h - 1) {
        int c = hctz(h);
        if (is_counter(c) || c == MACHINE2 || c == MACHINE4) return true;
    }
    return false;
}

// ─── the MCTS (--mcts N) ────────────────────────────────────────────────────
// Information set MCTS with one tree for the side to move. Every iteration plays one possible
// world (visible hands: the real ones; hidden hands: the opponent's hand drawn from RULES.prior,
// of its public size, its permanent objectives unknown). Every legal action is in the tree (no
// cap, no progressive widening), each split into successive decisions, so that a node has few
// children even when a card has thousands of actions (Météores: the first hole, the second, then
// the slide): the card (and the copy of a Joker), x, y, the square left, the square reached.
// Going down, a decision among the values legal in that world: every value is tried once, then
// UCB, `avail` counting how often each value was legal. A new action ends the descent; then
// ordinary slides at random to the end (the effects in play and the Roi apply). A game is worth
// 1, 0.5 or 0. The action played: the most visited value at each decision of the root.
constexpr int MLEVELS = 5;
struct MAct { int v[MLEVELS]; };
MAct act_of(const Child& c) {
    if (c.failed) return {{c.card * 256, -2, -2, -2, -2}};   // a counter stopped by a Blindage of that world
    int y = c.y, id = c.copy ? c.copy : c.card;
    if (id == ZONE3_3 || id == ZONE3_5) {   // x and y are the first and last squares: the middle one too
        uint64_t z = c.s.zone[c.s.p.current_player()] & ~(bit(c.x) | bit(c.y));
        y += 64 * std::countr_zero(z);
    }
    return {{c.card * 256 + c.copy, c.x, y, c.a, c.b}};
}
struct MNode {
    int v = 0;            // the value of its decision
    uint8_t side = 0;     // the side that decides
    double w = 0;         // the sum of the results for `side`
    int n = 0, avail = 0;
    std::vector<int> kids;
};
double result_black(const St& s) {
    int d = final_diff(s, Yolah::BLACK);
    return d > 0 ? 1.0 : d < 0 ? 0.0 : 0.5;
}
// ── the slides of a guided random game (--ai-a "mctsguide") ──
// A slide a → b is drawn with probability ∝ exp(g · Σ w_i f_i): GUIDE holds w, one line per phase
// (free squares ≥ 40, 28-39, 16-27, < 16), fitted (mode "imitate") on the moves of the alpha-beta
// with the network. A lookup and a few popcounts a slide: the network itself would be too slow.
constexpr int NF = 10;
int guide_phase(int free) { return free >= 40 ? 0 : free >= 28 ? 1 : free >= 16 ? 2 : 3; }
struct SlideFeatures {
    uint64_t own, oth, fr, occ, oth_att[4];
    int libs[4], n = 0;
    SlideFeatures(const Raw& r, int side) : own(r.pc[side]), oth(r.pc[1 - side]), fr(r.free()), occ(r.occ()) {
        for (uint64_t b = oth; b && n < 4; b &= b - 1, n++) {
            int q = std::countr_zero(b);
            oth_att[n] = attacks_bb(Square(q), occ);
            libs[n] = std::popcount(AROUND8[q] & fr);
        }
    }
    void of(int a, int b, float* f) const {
        uint64_t fa = fr & ~bit(b);   // the square left is a hole
        int hit = 0, tight = 0, k = 0;
        for (uint64_t o = oth; o && k < 4; o &= o - 1, k++) {
            hit += (oth_att[k] >> b) & 1;
            if (AROUND8[b] & (o & -o)) tight += libs[k] <= 1 ? 6 : libs[k] == 2 ? 3 : libs[k] == 3 ? 2 : 1;
        }
        f[0] = float(std::popcount(attacks_bb(Square(b), (occ & ~bit(b)) | bit(a)) & fa));   // moves from b
        f[1] = float(std::popcount(attacks_bb(Square(a), occ) & fr));                        // moves from a
        f[2] = float(std::popcount(AROUND8[b] & fa));                  // free neighbours of b
        f[3] = float(std::popcount(AROUND8[a] & fr));                  // free neighbours of a
        f[4] = float(hit);                                             // enemy pieces whose line b cuts
        f[5] = float(std::popcount(AROUND8[b] & oth));                 // enemy pieces touching b
        f[6] = float(tight);                                           // the same, more when they are nearly blocked
        f[7] = float(std::popcount(AROUND8[b] & own & ~bit(a)));       // our pieces touching b
        f[8] = float(std::popcount(AROUND_R2[b] & fa));                // free squares at two steps or fewer of b
        f[9] = float(std::popcount(AROUND8[a] & oth));                 // enemy pieces touching a
    }
};
#include "guide.inc"
// A random game from s with ordinary slides only: the result for Black.
double playout(St s, std::mt19937_64& rng) {
    static const Hist none;
    std::vector<Child> ch;
    std::vector<std::pair<int8_t, int8_t>> mv;
    for (int k = 0; !terminal(s) && k < 200; k++) {
        int side = s.p.current_player();
        Gen g(s, none, ch);
        Raw r(s.p);
        mv.clear();
        if (!(s.frozen & (1 << side)) && s.swap_vs != side)
            g.slides(r, [&](int a, int b, int) { mv.push_back({int8_t(a), int8_t(b)}); });
        if (mv.empty()) { children(s, none, false, ch); s = ch[rng() % ch.size()].s; continue; }
        auto [a, b] = mv[rng() % mv.size()];
        Raw q = r; q.slide(side, a, b);
        s = g.make(q, NONE, 1, a, b).s;
    }
    return result_black(s);
}
// The result for Black that the network expects from s, from 0 to 1: the static value (the network,
// the score, the cards in hand, the objectives; 1000 = a point) through a logistic curve. Its
// temperature falls with the free squares: 2900 at 46, 1900 at 28, 1500 at 10 in the mode calib
// (60 games with 26 cards, depth 2, 3374 positions).
double net_result(const St& s) {
    return 1 / (1 + std::exp(-stat(s, Yolah::BLACK) / (ME->t * (1000 + 38 * free_count(s)))));
}
// The actions of a node of the tree in one world, sorted (the actions sharing the values of the
// decisions taken so far are then a range, its values at the next decision ascending).
struct MEntry {
    std::vector<Child> ch;
    std::vector<MAct> acts;
    std::vector<float> prior;   // with puct: the share of each ordinary slide (GUIDE), 0 for the cards
};
void sort_entry(std::vector<Child>& ch, MEntry& e) {
    std::vector<int> ord(ch.size());
    std::vector<MAct> a(ch.size());
    for (size_t i = 0; i < ch.size(); i++) { a[i] = act_of(ch[i]); ord[i] = int(i); }
    std::sort(ord.begin(), ord.end(), [&](int x, int y) { return std::lexicographical_compare(a[x].v, a[x].v + MLEVELS, a[y].v, a[y].v + MLEVELS); });
    e.ch.clear(); e.acts.clear();
    e.ch.reserve(ch.size()); e.acts.reserve(ch.size());
    for (int i : ord) { e.ch.push_back(ch[i]); e.acts.push_back(a[i]); }
}
void sorted_children(const St& s, const Hist& h, MEntry& e) {
    std::vector<Child> ch;
    G_LAZY = true;
    children(s, h, true, ch);
    G_LAZY = false;
    sort_entry(ch, e);
}
// With puct: e.prior, the probability of each ordinary slide as in a guided game.
void slide_priors(const St& s, MEntry& e) {
    e.prior.assign(e.acts.size(), 0.0f);
    size_t n = 0;
    while (n < e.acts.size() && e.acts[n].v[0] == NONE) n++;   // sorted: the actions without a card first
    if (!n) return;
    if (e.ch[0].a < 0 || s.swap_vs == s.p.current_player()) { std::fill_n(e.prior.begin(), n, 1.0f / float(n)); return; }
    SlideFeatures sf(Raw(s.p), s.p.current_player());
    const float* gw = GUIDE[guide_phase(free_count(s))];
    float top = -1e30f, sum = 0;
    for (size_t i = 0; i < n; i++) {
        float f[NF], z = 0;
        sf.of(e.ch[i].a, e.ch[i].b, f);
        for (int j = 0; j < NF; j++) z += gw[j] * f[j];
        e.prior[i] = z;
        top = std::max(top, z);
    }
    for (size_t i = 0; i < n; i++) sum += e.prior[i] = std::exp(e.prior[i] - top);
    for (size_t i = 0; i < n; i++) e.prior[i] /= sum;
}
// The slides after a lazy effect.
void effect_children(const St& s, const Hist& h, const Child& lz, MEntry& e) {
    std::vector<Child> ch;
    Gen g(s, h, ch);
    G_FX = lz.x; G_FY = lz.y;
    g.card(lz.card);
    G_FX = G_FY = -99;
    std::erase_if(ch, [&](const Child& c) { return c.copy != lz.copy || c.x != lz.x || c.y != lz.y; });
    sort_entry(ch, e);
}
// A random game from s where the cards are played too, so that a hand counts without any judgment
// on its cards. A counter is played half of the times it can be. Of the k other cards of a hand,
// one is played with probability k / (turns left + 1), so that they are spread over the rest of
// the game; the turns left are half of the free squares. The card, then its action, are drawn
// uniformly: no judgment on the cards. The slides are drawn with GUIDE when ME->g > 0.
// h: the game before s (counters, Annulation, Machine); the actions are added to it.
thread_local long CARDS_SEEN[NB_CARDS] = {};   // selftest: how often each card was played in them
double playout_cards(St s, Hist& h, std::mt19937_64& rng) {
    static const Hist none;
    std::vector<Child> ch;
    std::vector<std::pair<int8_t, int8_t>> mv;
    auto draw = [&](uint64_t n) { return size_t(rng() % n); };
    const float guide = ME ? float(ME->g) : 0;
    float w[256];
    auto draw_w = [&](size_t n) {   // an index drawn with probability ∝ exp(w)
        float top = *std::max_element(w, w + n), sum = 0;
        for (size_t i = 0; i < n; i++) sum += w[i] = std::exp(w[i] - top);
        float x = float(rng() >> 40) * 0x1p-24f * sum;
        for (size_t i = 0; i + 1 < n; i++) if ((x -= w[i]) < 0) return i;
        return n - 1;
    };
    for (int k = 0; !terminal(s) && k < 200; k++) {
        int side = s.p.current_player();
        if (guide <= 0 && !s.hand[0] && !s.hand[1]) return playout(s, rng);   // no card left: nothing more to keep
        const Hand can = allowed(s, side), hand = s.hand[side] & (can | JOKERS);
        bool may = hand && !(s.frozen & (1 << side)) && s.swap_vs != side && side != s.blind;
        int pick = 0;
        if (may) {
            int cards[NB_CARDS], n = 0;
            for (Hand hh = hand; hh; hh &= hh - 1) {
                int c = hctz(hh);
                if (is_counter(c)) { if (s.lastcard[1 - side] && !pick && rng() % 2) pick = c; }
                else cards[n++] = c;
            }
            if (!pick && n && draw(uint64_t(free_count(s) / 2 + 1)) < size_t(n)) pick = cards[draw(uint64_t(n))];
        }
        Child c;
        bool done = false;
        if (pick) {
            ch.clear();
            G_LAZY = true;
            { Gen g(s, h, ch); g.card(uint8_t(pick)); }
            G_LAZY = false;
            if (!ch.empty()) {
                c = ch[draw(ch.size())];
                done = true;
                if (c.lazy) {   // the effect chosen, then one of its slides
                    MEntry e;
                    effect_children(s, h, c, e);
                    if (e.ch.empty()) done = false;
                    else c = e.ch[draw(e.ch.size())];
                }
            }
        }
        if (done) CARDS_SEEN[pick]++;
        else {
            Gen g(s, none, ch);
            ch.clear();
            Raw r(s.p);
            mv.clear();
            if (!(s.frozen & (1 << side)) && s.swap_vs != side)
                g.slides(r, [&](int a, int b, int) { mv.push_back({int8_t(a), int8_t(b)}); });
            if (mv.empty()) { children(s, none, false, ch); c = ch[draw(ch.size())]; }
            else {
                size_t at = 0;
                if (guide > 0 && mv.size() > 1 && mv.size() <= 256) {
                    SlideFeatures sf(r, side);
                    const float* gw = GUIDE[guide_phase(free_count(s))];
                    for (size_t i = 0; i < mv.size(); i++) {
                        float f[NF], z = 0;
                        sf.of(mv[i].first, mv[i].second, f);
                        for (int j = 0; j < NF; j++) z += gw[j] * f[j];
                        w[i] = guide * z;
                    }
                    at = draw_w(mv.size());
                } else at = draw(mv.size());
                auto [a, b] = mv[at];
                Raw q = r; q.slide(side, a, b);
                c = g.make(q, NONE, 1, a, b);
            }
        }
        if (!c.failed) h.push_back(s);
        s = c.s;
    }
    return result_black(s);
}
// The action to play from `real`, in RULES.mcts iterations. `pub`: the state as the side to move
// knows it (hidden hands: the opponent blind); the action returned is one of its children, so
// that the game resolves a counter against a real Blindage. The actions of a node visited again
// are kept (key: the node and both hands, which with the actions above it fix the state), up to
// RULES.mcts_mem MB.
Child mcts_search(const St& real, const St& pub, const Hist& game, std::mt19937_64& rng, long& nodes) {
    int side = real.p.current_player(), opp = 1 - side;
    std::vector<Child> root_ch;
    children(pub, game, true, root_ch);
    if (root_ch.size() == 1) return root_ch[0];
    std::vector<int> pool;
    for (Hand h = RULES.prior & ~real.played[opp]; h; h &= h - 1) pool.push_back(hctz(h));
    int m = std::min<int>(hpop(real.hand[opp]), int(pool.size()));
    std::vector<MNode> T(1);
    struct KeyHash {
        size_t operator()(const std::tuple<int, Hand, Hand>& k) const {
            auto [n, a, b] = k;
            return std::hash<uint64_t>()(uint64_t(n) * 0x9E3779B97F4A7C15ULL ^ uint64_t(a) * 31 ^ uint64_t(a >> 64) * 131 ^ uint64_t(b) * 7919 ^ uint64_t(b >> 64));
        }
    };
    std::unordered_map<std::tuple<int, Hand, Hand>, int, KeyHash> cache_of;
    std::vector<MEntry> cache;
    size_t kept = 0, budget = size_t(RULES.mcts_mem) * 1000000 / sizeof(Child);
    MEntry tmp, tmp2;
    std::vector<int> path;
    std::vector<std::array<int, 3>> vals;   // value, range begin, range end
    Hist h;
    const int its = !ME ? RULES.mcts : ME->it ? ME->it : INT_MAX, leaf = ME ? ME->leaf : 0, with_cards = ME && ME->cards;
    const double explore = ME ? ME->c : RULES.mcts_c, puct = ME ? ME->puct : 0;
    std::vector<float> pr;
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ME && ME->ms ? ME->ms : 1 << 30);
    for (int it = 0; it < its; it++) {
        if (ME && ME->ms && it % 32 == 31 && std::chrono::steady_clock::now() >= end) break;
        St s = real;
        s.blind = 2;
        if (RULES.hidden) {   // a possible world: the opponent's hand drawn among the public cards
            Hand dh = 0;
            std::vector<int> p = pool;
            for (int i = 0; i < m; i++) { size_t j = i + rng() % (p.size() - i); std::swap(p[i], p[j]); dh |= hbit(p[i]); }
            s.hand[opp] = dh;
            s.obj[opp] &= uint8_t(~s.perm[opp]); s.perm[opp] = 0;
        }
        h = game;
        path.assign(1, 0);
        int cur = 0;
        bool expanded = false;
        while (!terminal(s) && !expanded) {
            const MEntry* e;
            auto key = std::make_tuple(cur, s.hand[0], s.hand[1]);
            if (auto f = cache_of.find(key); f != cache_of.end()) e = &cache[f->second];
            else {
                sorted_children(s, h, tmp);
                if (puct > 0) slide_priors(s, tmp);
                if (T[cur].n >= 1 && kept + tmp.ch.size() <= budget) {   // visited before: kept
                    kept += tmp.ch.size();
                    cache_of[key] = int(cache.size());
                    cache.push_back(std::move(tmp));
                    tmp = MEntry{};
                    e = &cache.back();
                } else e = &tmp;
            }
            int to_side = s.p.current_player();
            int lo = 0, hi = int(e->acts.size());
            for (int lv = 0; lv < MLEVELS; lv++) {   // one decision a level, within the range left
                if (hi - lo == 1 && e->ch[lo].lazy) {   // an effect chosen: its slides
                    auto k2 = std::make_tuple(cur, s.hand[0], s.hand[1]);
                    if (auto f = cache_of.find(k2); f != cache_of.end()) e = &cache[f->second];
                    else {
                        MEntry& t2 = e == &tmp ? tmp2 : tmp;
                        effect_children(s, h, e->ch[lo], t2);
                        if (kept + t2.ch.size() <= budget) {
                            kept += t2.ch.size();
                            cache_of[k2] = int(cache.size());
                            cache.push_back(std::move(t2));
                            t2 = MEntry{};
                            e = &cache.back();
                        } else e = &t2;
                    }
                    lo = 0; hi = int(e->acts.size());
                    if (!hi) break;   // (cannot happen: a lazy effect has a slide)
                }
                vals.clear();
                for (int i = lo; i < hi;) {
                    int v = e->acts[i].v[lv];
                    int j = int(std::upper_bound(e->acts.begin() + i, e->acts.begin() + hi, v,
                                                 [lv](int x, const MAct& a) { return x < a.v[lv]; }) - e->acts.begin());
                    vals.push_back({v, i, j});
                    i = j;
                }
                // the kids are sorted by value, as vals: a merge
                std::vector<int>& kids = T[cur].kids;
                int nfresh = 0, chosen = -1, chosen_val = 0;
                double best = -1e18;
                size_t k = 0;
                for (size_t q = 0; q < vals.size(); q++) {
                    int v = vals[q][0];
                    while (k < kids.size() && T[kids[k]].v < v) k++;
                    if (k < kids.size() && T[kids[k]].v == v) {
                        MNode& x = T[kids[k]];
                        x.avail++;
                        if (!nfresh && !expanded) {
                            double u = x.w / x.n + explore * std::sqrt(std::log(double(x.avail)) / x.n);
                            if (u > best) { best = u; chosen = int(q); }
                        }
                    } else if (++nfresh == 1 || rng() % nfresh == 0) chosen = int(q), chosen_val = 1;   // a fresh value, uniformly
                }
                if (expanded && !nfresh) chosen = int(rng() % vals.size());   // (below a new node every value is fresh)
                (void)chosen_val;
                if (puct > 0) {
                    // Every value has a prior: without a card, the sum of its slides' (GUIDE); the
                    // choice of the card, half for none and half shared by the cards; then uniform.
                    // The best Q + puct · prior · √N / (1 + n), Q of a value never tried: the node's own
                    // mean. Below a new node, a value drawn with its prior.
                    size_t m = vals.size();
                    pr.assign(m, 1.0f / float(m));
                    bool plain = e->acts[size_t(lo)].v[0] == NONE && e->prior.size() == e->acts.size();
                    if (lv == 0) { if (plain && m > 1) { pr[0] = 0.5f; for (size_t q = 1; q < m; q++) pr[q] = 0.5f / float(m - 1); } }
                    else if (plain && m > 1) {
                        float sum = 0;
                        for (size_t q = 0; q < m; q++) {
                            pr[q] = 0;
                            for (int i = vals[q][1]; i < vals[q][2]; i++) pr[q] += e->prior[size_t(i)];
                            sum += pr[q];
                        }
                        for (float& x : pr) x /= sum;
                    }
                    if (expanded) {
                        float x = float(rng() >> 40) * 0x1p-24f;
                        chosen = int(m) - 1;
                        for (size_t q = 0; q + 1 < m; q++) if ((x -= pr[q]) < 0) { chosen = int(q); break; }
                    } else {
                        const MNode& me = T[cur];
                        double mean = !me.n ? 0.5 : cur && me.side != to_side ? 1 - me.w / me.n : cur ? me.w / me.n : 0.5, root = std::sqrt(double(me.n) + 1);
                        if (!cur) {   // the root has no sum of its own: its kids'
                            double w = 0; int n = 0;
                            for (int x : kids) w += T[x].w, n += T[x].n;
                            if (n) mean = w / n;
                        }
                        best = -1e18;
                        size_t k = 0;
                        for (size_t q = 0; q < m; q++) {
                            int v = vals[q][0];
                            while (k < kids.size() && T[kids[k]].v < v) k++;
                            bool known = k < kids.size() && T[kids[k]].v == v;
                            double n = known ? T[kids[k]].n : 0, u = (known ? T[kids[k]].w / n : mean) + puct * pr[q] * root / (1 + n);
                            if (u > best) { best = u; chosen = int(q); }
                        }
                    }
                }
                int v = vals[chosen][0], nxt = -1;
                auto pos = std::lower_bound(kids.begin(), kids.end(), v, [&](int x, int val) { return T[x].v < val; });
                if (pos != kids.end() && T[*pos].v == v) nxt = *pos;
                else {
                    nxt = int(T.size());
                    size_t at = size_t(pos - kids.begin());
                    T.push_back(MNode{});
                    T[nxt].v = v; T[nxt].side = uint8_t(to_side); T[nxt].avail = 1;
                    T[cur].kids.insert(T[cur].kids.begin() + long(at), nxt);
                    expanded = true;
                }
                lo = vals[chosen][1]; hi = vals[chosen][2];
                cur = nxt;
                path.push_back(cur);
            }
            if (lo >= int(e->ch.size())) break;
            if (!e->ch[lo].failed) h.push_back(s);
            s = e->ch[lo].s;
        }
        double r = terminal(s) ? result_black(s) : leaf == 1 ? net_result(s)
                 : with_cards ? playout_cards(s, h, rng) : playout(s, rng);
        if (leaf == 2 && !terminal(s)) r = (r + net_result(s)) / 2;
        for (size_t k = 1; k < path.size(); k++) { MNode& x = T[path[k]]; x.n++; x.w += x.side == Yolah::BLACK ? r : 1 - r; }
        T[0].n++;
        nodes++;
    }
    // the most visited value at each decision of the root
    MAct best{};
    int cur = 0;
    for (int lv = 0; lv < MLEVELS; lv++) {
        int b = -1;
        for (int x : T[cur].kids) if (b < 0 || T[x].n > T[b].n) b = x;
        if (b < 0) break;
        best.v[lv] = T[b].v;
        cur = b;
    }
    for (const Child& c : root_ch) {   // the same action in the state the side knows
        MAct a = act_of(c);
        if (std::equal(a.v, a.v + MLEVELS, best.v) || (best.v[1] == -2 && c.card * 256 == best.v[0])) return c;
    }
    return root_ch[0];
}
#include "mcts_gemini.inc"

// ─── the AI ─────────────────────────────────────────────────────────────────
struct AI {
    int depth = 3;
    long nodes = 0;
    long ext = 0;          // --react: leaves extended
    std::vector<std::vector<Child>> buf;
    Hist hist;

    struct Timeout {};
    bool timed = false;    // ab with ms: value() throws Timeout after `end`
    std::chrono::steady_clock::time_point end;
    long depths = 0;       // the sum of the depths finished, a move at a time

    // The value of action c, of a state that is the last of hist, for the side that plays it:
    // depth d with it. After a stopped counter, the same side goes on, the board as it was.
    int value_of(const Child& c, int d, int alpha, int beta, int ply) {
        if (!c.failed) return -value(c.s, d - 1, -beta, -alpha, ply);
        const St before = hist.back();
        hist.pop_back();
        const int v = value(c.s, d, alpha, beta, ply);
        hist.push_back(before);
        return v;
    }
    int value(const St& s, int d, int alpha, int beta, int ply) {
        nodes++;
        if (timed && nodes % 32 == 0 && std::chrono::steady_clock::now() >= end) throw Timeout{};
        int side = s.p.current_player();
        if (terminal(s)) return terminal_value(s);
        if (d == 0) {
            // --react: right after an opponent's card, a side holding a reactive card gets one more
            // half-move, every legal action (ordinary slides included), each child valued statically
            if (!RULES.react || !s.lastcard[1 - side] || side == s.blind || !reactive(s.hand[side] & allowed(s, side)))
                return stat(s, side);
            ext++;
            if (int(buf.size()) <= ply) buf.resize(ply + 1);
            auto& ch = buf[ply];
            children(s, hist, true, ch);
            int best = -1000000;
            for (const Child& c : ch) {
                int v = c.failed ? stat(c.s, side) : terminal(c.s) ? -terminal_value(c.s) : -stat(c.s, 1 - side);
                if (v > best) best = v;
                if (v > alpha) alpha = v;
                if (alpha >= beta) break;
            }
            return best;
        }
        if (int(buf.size()) <= ply) buf.resize(ply + 1);
        auto& ch = buf[ply];
        children(s, hist, ME || ply < RULES.card_plies, ch);
        if (d >= 2 && ch.size() > 1) {
            std::vector<std::pair<int, int>> ord;
            for (size_t i = 0; i < ch.size(); i++) ord.push_back({-stat(ch[i].s, side), int(i)});
            std::sort(ord.begin(), ord.end());
            std::vector<Child> sorted;
            for (auto& [v, i] : ord) sorted.push_back(ch[i]);
            ch.swap(sorted);
        }
        int best = -1000000;
        hist.push_back(s);
        for (size_t i = 0; i < buf[ply].size(); i++) {
            Child c = buf[ply][i];
            int v = value_of(c, d, alpha, beta, ply + 1);
            if (v > best) best = v;
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }
        hist.pop_back();
        return best;
    }
    // Hidden hands: the search does not see the opponent's hand; the action chosen is then
    // played in the real game (a counter may meet a Blindage there).
    Child choose(const St& real, const Hist& game, std::mt19937_64& rng) {
        int side = real.p.current_player();
        St s = real;
        if (RULES.hidden) s.blind = uint8_t(1 - side);
        Child c = ME && ME->kind == 0 ? search_timed(s, game, rng)
                : ME && ME->gemini ? mcts_gemini(real, s, game, rng, nodes)
                : ME || RULES.mcts > 0 ? mcts_search(real, s, game, rng, nodes)
                : RULES.hidden && RULES.pimc > 0 && hpop(real.hand[1 - side]) > 0 ? search_pimc(s, game, rng) : search(s, game, rng);
        c.s.blind = 2;
        if (RULES.hidden && (blindage_for(c.card, real.hand[1 - side]) || blindage_for(c.copy, real.hand[1 - side]))) {
            std::vector<Child> out;
            Gen g(real, game, out);
            g.card(c.card);
            for (auto& x : out)
                if (x.failed && x.copy == c.copy) return x;
        }
        return c;
    }
    // Hidden hands, --pimc K: K hands of the opponent's public size drawn from RULES.prior (minus the
    // cards it has played), the same for every action; each action valued in each of them (the
    // opponent playing its cards), the action with the best mean kept. Nothing depends on the real
    // hidden hand but its size.
    static bool same_action(const Child& a, const Child& b) {
        if (a.card != b.card) return false;
        if (b.failed) return true;   // the counter stopped by a Blindage of this hand
        return a.a == b.a && a.b == b.b && a.x == b.x && a.y == b.y && a.copy == b.copy;
    }
    Child search_pimc(const St& s, const Hist& game, std::mt19937_64& rng) {
        hist = game;
        int side = s.p.current_player(), opp = 1 - side;
        std::vector<Child> ch;
        children(s, hist, true, ch);   // our actions, the opponent's hand unseen
        if (ch.size() == 1) return ch[0];
        if (int(ch.size()) > RULES.pimc_top) {   // the best by static value only
            std::vector<std::pair<int, int>> ord;
            for (size_t i = 0; i < ch.size(); i++) ord.push_back({-stat(ch[i].s, side), int(i)});
            std::stable_sort(ord.begin(), ord.end());
            std::vector<Child> top;
            for (int i = 0; i < RULES.pimc_top; i++) top.push_back(ch[ord[i].second]);
            ch.swap(top);
        }
        std::vector<int> pool;
        for (Hand h = RULES.prior & ~s.played[opp]; h; h &= h - 1) pool.push_back(hctz(h));
        int m = std::min<int>(hpop(s.hand[opp]), int(pool.size()));
        std::vector<long> sum(ch.size(), 0);
        std::vector<Child> chk;
        for (int k = 0; k < RULES.pimc; k++) {
            std::vector<int> p = pool;
            Hand h = 0;
            for (int i = 0; i < m; i++) { size_t j = i + rng() % (p.size() - i); std::swap(p[i], p[j]); h |= hbit(p[i]); }
            St sk = s;
            sk.blind = 2;
            sk.hand[opp] = h;
            sk.obj[opp] &= uint8_t(~sk.perm[opp]); sk.perm[opp] = 0;   // its permanent objectives stay unknown
            children(sk, hist, true, chk);   // with this hand, a counter of ours may meet its Blindage
            hist.push_back(sk);
            for (size_t i = 0; i < ch.size(); i++) {
                Child c = ch[i];
                c.s.blind = 2; c.s.hand[opp] = h; c.s.obj[opp] = sk.obj[opp]; c.s.perm[opp] = 0;
                for (const Child& x : chk) if (same_action(ch[i], x)) { c = x; break; }
                sum[i] += value_of(c, depth, -1000000, 1000000, 1);
            }
            hist.pop_back();
        }
        long best = LONG_MIN;
        std::vector<int> bests;
        for (size_t i = 0; i < ch.size(); i++) {
            if (sum[i] > best) { best = sum[i]; bests = {int(i)}; }
            else if (sum[i] == best) bests.push_back(int(i));
        }
        return ch[bests[rng() % bests.size()]];
    }
    // The AI "ab" of a match: at its depth, or the deepest search finished in its time.
    Child search_timed(const St& s, const Hist& game, std::mt19937_64& rng) {
        depth = ME->ms ? 1 : ME->depth;
        timed = false;     // depth 1 is always finished
        end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ME->ms);
        Child best = search(s, game, rng);
        depths += depth;
        if (!ME->ms) return best;
        timed = true;
        try {
            for (depth = 2; depth <= 60 && std::chrono::steady_clock::now() < end; depth++) {
                best = search(s, game, rng);
                depths++;
            }
        } catch (Timeout) {}
        timed = false;
        return best;
    }
    Child search(const St& s, const Hist& game, std::mt19937_64& rng) {
        hist = game;
        std::vector<Child> ch;
        children(s, hist, true, ch);
        if (ch.size() == 1) return ch[0];
        int side = s.p.current_player();
        std::vector<std::pair<int, int>> ord;
        for (size_t i = 0; i < ch.size(); i++) ord.push_back({-stat(ch[i].s, side), int(i)});
        std::sort(ord.begin(), ord.end());
        int best = -1000000, alpha = -1000000;
        std::vector<int> bests;
        hist.push_back(s);
        for (auto& [o, i] : ord) {
            int v = value_of(ch[i], depth, alpha - 1, 1000000, 1);
            if (v > best) { best = v; bests = {i}; }
            else if (v == best) bests.push_back(i);
            if (v > alpha) alpha = v;
        }
        return ch[bests[rng() % bests.size()]];
    }
};

// ─── games ──────────────────────────────────────────────────────────────────
struct Result {
    int diff; int used[2]; int plies;
    int end = 0;           // 0 no move left, 1 Roi, 2 cut at 200 actions
    std::string cards;     // the cards played: "side:card@action", "!" when stopped by a Blindage
    long nodes = 0, ext = 0;
    double ms = 0;
    // a match between two AIs, per colour: moves, time in ms, nodes or iterations, sum of ab's depths
    long moves[2] = {0, 0}, work[2] = {0, 0}, depths[2] = {0, 0};
    double time[2] = {0, 0};
};

std::string describe(const Child& c) {
    std::string s = c.card ? std::string(CARD_NAME[c.card]) + (c.copy ? std::string(" = ") + CARD_NAME[c.copy] : "") + ": " : "";
    if (c.a >= 0) s += sqname(c.a) + "-" + sqname(c.b);
    if (c.x >= 0) s += " (" + sqname(c.x) + (c.y >= 0 ? "," + sqname(c.y) : "") + ")";
    if (c.a < 0 && !c.card) s += "passe";
    if (c.failed) s += "arrete par Blindage";
    return s;
}

// A game from a random opening of `opening` ordinary plies; black and white hands.
// The hands of a game: the permanent objectives leave the hand and are active at once.
void deal(St& s, Hand hb, Hand hw) {
    s.hand[0] = hb; s.hand[1] = hw;
    for (int side = 0; side < 2; side++)
        for (Hand h = s.hand[side]; h; h &= h - 1)
            if (uint8_t o = permanent_objective(hctz(h))) { s.obj[side] |= o; s.perm[side] |= o; s.hand[side] &= ~hbit(hctz(h)); }
    note_groups(s);
}

// ev: the evaluation of each side (-1: RULES.eval).
// salt: the colour of the hands in a duel (0 or 1); with --split-tie 1 the two colours break ties differently.
Result play_game(Hand hb, Hand hw, uint64_t seed, int depth, int opening, bool verbose = false, int ev_b = -1, int ev_w = -1, int salt = 0,
                 const Player* black = nullptr, const Player* white = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed);
    St s;
    Yolah::MoveList ml;
    Hist game;
    if (RULES.open_hist) deal(s, hb, hw);   // the hands dealt first: the opening's plies go into the history
    for (int i = 0; i < opening; i++) {
        s.p.moves(ml);
        if (RULES.open_hist) game.push_back(s);
        s.p.play(ml[rng() % ml.size()]);
    }
    if (!RULES.open_hist) deal(s, hb, hw);
    AI ais[2]; ais[0].depth = ais[1].depth = depth;
    const Player* pl[2] = {black, white};
    Result r;
    int ev[2] = {ev_b < 0 ? RULES.eval : ev_b, ev_w < 0 ? RULES.eval : ev_w};
    // a MCTS that plays to the end never asks the network; the squares that Abnégation and the
    // Zones interdites pick among (first MCTS) are ranked by the moves they leave
    for (int t = 0; t < 2; t++) if (pl[t] && pl[t]->kind == 1 && !pl[t]->leaf) ev[t] = 2;
    std::mt19937_64 tie(seed * 7 + 1 + (RULES.split_tie ? uint64_t(salt) * 0x9E3779B97F4A7C15ULL : 0));
    int n = 0;
    std::string log;
    while (!terminal(s) && n < 200) {
        int who = s.p.current_player();
        g_eval = ev[who];
        ME = pl[who];
        AI& ai = ais[who];
        auto t1 = std::chrono::steady_clock::now();
        Child c = ai.choose(s, game, tie);
        r.moves[who]++;
        r.time[who] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        if (c.card != NONE)
            log += (log.empty() ? "" : ";") + std::to_string(s.p.current_player()) + ":" + std::to_string(c.card) + "@" + std::to_string(n) + (c.failed ? "!" : "");
        if (verbose) printf("%3d %s %s\n", s.p.nb_plies(), s.p.current_player() ? "B" : "N", describe(c).c_str());
        if (!c.failed) game.push_back(s);
        s = c.s;
        n++;
    }
    ME = nullptr;
    r.diff = final_diff(s, Yolah::BLACK);
    // "played" for a permanent objective: reached
    r.used[0] = s.used[0] + std::popcount(s.obj_done[0]) + ((s.obj[0] & O_DERNIER) && s.last_actor == 0);
    r.used[1] = s.used[1] + std::popcount(s.obj_done[1]) + ((s.obj[1] & O_DERNIER) && s.last_actor == 1);
    r.plies = n;
    r.end = s.hunt_won >= 0 ? 1 : terminal(s) ? 0 : 2;
    r.cards = log;
    r.nodes = ais[0].nodes + ais[1].nodes; r.ext = ais[0].ext + ais[1].ext;
    for (int t = 0; t < 2; t++) r.work[t] = ais[t].nodes, r.depths[t] = ais[t].depths;
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

// ─── measures ───────────────────────────────────────────────────────────────
struct Stat {
    double sum = 0, sum2 = 0, wins = 0, wins2 = 0, n = 0, used = 0;
    void add(double gain, double win, double u) {
        sum += gain; sum2 += gain * gain;
        wins += win; wins2 += win * win;
        n++; used += u;
    }
    double mean() const { return sum / n; }
    double ci() const { double m = mean(); return 1.96 * std::sqrt(std::max(0.0, sum2 / n - m * m) / n); }
    double wmean() const { return wins / n; }
    double wci() const { double m = wmean(); return 1.96 * std::sqrt(std::max(0.0, wins2 / n - m * m) / n); }
};

std::string DUMP;   // --dump: a file where each opening of a duel adds "seed gain win used"
std::string GAMES;  // --games: a file where each game adds one line (see duel)
std::string hand_str(Hand h) {
    std::string r;
    for (; h; h &= h - 1) r += (r.empty() ? "" : ",") + std::to_string(hctz(h));
    return r.empty() ? "0" : r;
}

// --games: one line per game, "seed hand_a hand_b colour_of_a result_for_a diff_for_a end plies
// cards nodes extended ms" (result 1 / 0.5 / 0; colour B or W; cards as in Result, "-" if none).
void write_games(Hand a, Hand b, uint64_t seed0, int n, const std::vector<Result>& rb, const std::vector<Result>& rw) {
    if (GAMES.empty()) return;
    FILE* f = fopen(GAMES.c_str(), "a");
    if (!f) return;
    for (int i = 0; i < n; i++)
        for (int col = 0; col < 2; col++) {
            const Result& r = col ? rw[i] : rb[i];
            int d = col ? -r.diff : r.diff;
            fprintf(f, "%llu\t%s\t%s\t%c\t%.1f\t%d\t%d\t%d\t%s\t%ld\t%ld\t%.0f\n", (unsigned long long)(seed0 + i),
                    hand_str(a).c_str(), hand_str(b).c_str(), col ? 'W' : 'B', d > 0 ? 1.0 : d == 0 ? 0.5 : 0.0, d,
                    r.end, r.plies, r.cards.empty() ? "-" : r.cards.c_str(), r.nodes, r.ext, r.ms);
        }
    fclose(f);
}

// Hand a against hand b over n openings, each played with both colours.
// gain = (a's score − b's), averaged over the two games of an opening.
Stat duel(Hand a, Hand b, int n, uint64_t seed0, int depth, int opening) {
    std::vector<Result> rb(n), rw(n);
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; i++) {
        rb[i] = play_game(a, b, seed0 + i, depth, opening, false, -1, -1, 0);
        rw[i] = play_game(b, a, seed0 + i, depth, opening, false, -1, -1, 1);
    }
    write_games(a, b, seed0, n, rb, rw);
    Stat st;
    for (int i = 0; i < n; i++) {
        double g = (rb[i].diff - rw[i].diff) / 2.0;
        double w = ((rb[i].diff > 0) + 0.5 * (rb[i].diff == 0) + (rw[i].diff < 0) + 0.5 * (rw[i].diff == 0)) / 2.0;
        double u = ((rb[i].used[0] > 0) + (rw[i].used[1] > 0)) / 2.0;
        st.add(g, w, u);
    }
    if (!DUMP.empty())
        if (FILE* f = fopen(DUMP.c_str(), "a")) {
            for (int i = 0; i < n; i++) {
                double g = (rb[i].diff - rw[i].diff) / 2.0;
                double w = ((rb[i].diff > 0) + 0.5 * (rb[i].diff == 0) + (rw[i].diff < 0) + 0.5 * (rw[i].diff == 0)) / 2.0;
                double u = ((rb[i].used[0] > 0) + (rw[i].used[1] > 0)) / 2.0;
                fprintf(f, "%llu\t%.1f\t%.2f\t%.1f\n", (unsigned long long)(seed0 + i), g, w, u);
            }
            fclose(f);
        }
    return st;
}

Hand parse_hand(const std::string& s) {
    Hand h = 0;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        std::string tok = s.substr(i, j - i);
        if (!tok.empty()) {
            int c = std::stoi(tok);
            if (c > 0 && c < NB_CARDS) h |= hbit(c);
        }
        i = j + 1;
    }
    return h;
}

#include "draft.inc"

int main(int argc, char** argv) {
    magic::init();
    zobrist::init();
    init_tables();
    std::string mode = argc > 1 ? argv[1] : "help";
    auto opt = [&](const char* name, double def) {
        for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return std::stod(argv[i + 1]);
        return def;
    };
    auto sopt = [&](const char* name, const char* def) {
        for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return std::string(argv[i + 1]);
        return std::string(def);
    };
    int n = int(opt("--n", 200)), depth = int(opt("--depth", 3)), opening = int(opt("--opening", 4));
    uint64_t seed = uint64_t(opt("--seed", 1));
    RULES.threshold = int(opt("--threshold", 64));
    RULES.reserve = int(1000 * opt("--reserve", 0.5));
    for (int c = 0; c < NB_CARDS; c++) RULES.r0[c] = RULES.reserve, RULES.slope[c] = 0;
    // --profile "c:r0:slope,...": the value of these cards in hand, in points
    for (std::string pr = sopt("--profile", ""); !pr.empty();) {
        size_t j = pr.find(','); std::string tok = pr.substr(0, j);
        int c; double r0, sl;
        if (sscanf(tok.c_str(), "%d:%lf:%lf", &c, &r0, &sl) == 3 && c > 0 && c < NB_CARDS)
            RULES.r0[c] = int(1000 * r0), RULES.slope[c] = int(1000 * sl), RULES.profiled = true;
        pr = j == std::string::npos ? "" : pr.substr(j + 1);
    }
    DUMP = sopt("--dump", "");
    RULES.card_plies = int(opt("--card-plies", 2));
    RULES.bonus = int(opt("--bonus", 2));
    RULES.eval = sopt("--eval", "heur") == "nnue";
    RULES.hidden = int(opt("--hidden", 0));
    RULES.king_eval = int(opt("--king-eval", 0));
    RULES.seek = int(1000 * opt("--seek", 0));
    RULES.react = int(opt("--react", 0));
    RULES.pimc = int(opt("--pimc", 0));
    RULES.prior = parse_hand(sopt("--prior", ""));
    RULES.pimc_top = int(opt("--pimc-top", 8));
    RULES.mcts = int(opt("--mcts", 0));
    RULES.mcts_c = opt("--mcts-c", 0.7);
    RULES.mcts_mem = int(opt("--mcts-mem", 512));
    RULES.kc = int(opt("--kc", RULES.mcts ? 0 : 10));   // the MCTS: every action
    RULES.ke = int(opt("--ke", RULES.mcts ? 0 : 8));
    RULES.open_hist = int(opt("--open-hist", 0));
    RULES.split_tie = int(opt("--split-tie", 0));
    GAMES = sopt("--games", "");
    std::string net = sopt("--net", "../../models/nnue_persp_k8_them_g046_qat_ib4f_ref2u_az20_distill.quantized.txt");   // from tmp/deck
    if (RULES.eval || mode == "evalduel" || mode == "match" || mode == "calib" || mode == "imitate" || mode == "decks") NET = std::make_unique<NNUE_Persp>(net);
    omp_set_num_threads(int(opt("--threads", 8)));

    if (mode == "check") {
        // Random games with random hands: 4 pieces a side, disjoint bitboards, an end.
        std::mt19937_64 rng(seed);
        long actions = 0, cards = 0;
        int longest = 0;
        for (int g = 0; g < n; g++) {
            St s;
            Hand hd[2] = {0, 0};
            for (int side = 0; side < 2; side++)
                for (int k = 0; k < 4; k++) hd[side] |= hbit(int(1 + rng() % (NB_CARDS - 1)));
            deal(s, hd[0], hd[1]);
            Hist h;
            std::vector<Child> ch;
            int plies = 0;
            while (!terminal(s)) {
                children(s, h, true, ch);
                Child c = ch[rng() % ch.size()];
                Raw r(c.s.p);
                if (std::popcount(r.pc[0]) != 4 || std::popcount(r.pc[1]) != 4 || (r.pc[0] & r.pc[1]) || (r.hole & (r.pc[0] | r.pc[1]))) {
                    printf("invariant broken by %s\n", describe(c).c_str());
                    return 1;
                }
                actions++; cards += c.card != NONE;
                h.push_back(s); s = c.s;
                if (++plies > 300) { printf("no end after 300 actions\n"); return 1; }
            }
            longest = std::max(longest, plies);
        }
        printf("%d random games: %ld actions, %ld with a card, at most %d actions per game: ok\n", n, actions, cards, longest);
    } else if (mode == "selftest") {
        // Deterministic checks of the pilot's options (heuristic evaluation, small depths).
        RULES.eval = 0; g_eval = 0;
        int fails = 0;
        auto report = [&](const char* name, bool ok, const std::string& info) {
            printf("%-58s %s  %s\n", name, ok ? "ok" : "FAILED", info.c_str());
            fails += !ok;
        };
        // random positions without cards: a random opening of 4 to 24 plies
        auto position = [&](uint64_t sd) {
            std::mt19937_64 rng(sd);
            St s;
            Yolah::MoveList ml;
            int k = 4 + int(rng() % 21);
            for (int i = 0; i < k && !s.p.game_over(); i++) { s.p.moves(ml); s.p.play(ml[rng() % ml.size()]); }
            return s;
        };
        { // 1. hidden hands, --pimc: the decision does not depend on the opponent's hidden card
            Rules keep = RULES;
            RULES.hidden = 1; RULES.pimc = 3; RULES.card_plies = 2; RULES.prior = parse_hand("28,41,98,100,103,105,26");
            int same = 0, total = 0;
            for (uint64_t sd = 1; sd <= 30; sd++) {
                St base = position(sd);
                if (base.p.game_over()) continue;
                int side = base.p.current_player();
                std::string pick[2];
                for (int v = 0; v < 2; v++) {
                    St s = base;
                    s.hand[side] = hbit(sd % 2 ? 11 : 98);            // our card: Cage, or Maçon (a counter)
                    s.hand[1 - side] = hbit(v ? 100 : 98);            // the hidden card: Ancrage or Maçon...
                    if (sd % 2 == 0) s.hand[1 - side] = hbit(v ? 105 : 103);   // ...or two different Blindages
                    s.blind = uint8_t(1 - side);
                    AI ai; ai.depth = 2;
                    std::mt19937_64 tie(sd);
                    pick[v] = describe(ai.search_pimc(s, Hist{}, tie));
                }
                same += pick[0] == pick[1]; total++;
            }
            report("pimc: decision independent of the hidden card", same == total, std::to_string(same) + "/" + std::to_string(total));
            RULES = keep;
        }
        { // 1b. hidden hands, --mcts: the decision does not depend on the opponent's hidden card
            Rules keep = RULES;
            RULES.hidden = 1; RULES.mcts = 400; RULES.kc = RULES.ke = 0; RULES.prior = parse_hand("28,41,98,100,103,105,26,10,11");
            int same = 0, total = 0;
            for (uint64_t sd = 1; sd <= 20; sd++) {
                St base = position(sd);
                if (base.p.game_over()) continue;
                int side = base.p.current_player();
                std::string pick[2];
                for (int v = 0; v < 2; v++) {
                    St s = base;
                    s.hand[side] = hbit(sd % 2 ? 11 : 10);           // our card: Cage or Météores
                    s.hand[1 - side] = hbit(v ? 100 : 28);           // the hidden card: Ancrage or Annulation
                    St pub = s; pub.blind = uint8_t(1 - side);
                    std::mt19937_64 rng(sd);
                    long nodes = 0;
                    pick[v] = describe(mcts_search(s, pub, Hist{}, rng, nodes));
                }
                same += pick[0] == pick[1]; total++;
            }
            report("mcts: decision independent of the hidden card", same == total, std::to_string(same) + "/" + std::to_string(total));
            RULES = keep;
        }
        { // 1c. --mcts: the lazy effects and their slides are exactly the actions of the full generation
            Rules keep = RULES;
            RULES.kc = RULES.ke = 0;
            int ok = 0, total = 0;
            size_t acts = 0;
            for (uint64_t sd = 1; sd <= 40; sd++) {
                St s = position(sd + 100);
                if (s.p.game_over()) continue;
                int side = s.p.current_player();
                const uint8_t cs[] = {METEORES, GLISSEMENT, PONT, CAGE, 0};
                for (uint8_t c : cs) {
                    if (!c) break;
                    St t = s; t.hand[side] = hbit(c);
                    std::vector<Child> full;
                    children(t, Hist{}, true, full);
                    MEntry lazy;
                    sorted_children(t, Hist{}, lazy);
                    auto hs = [](const St& z) { Raw r(z.p); return r.pc[0] * 0x9E3779B97F4A7C15ULL ^ r.pc[1] * 0xC2B2AE3D27D4EB4FULL ^ r.hole * 0x165667B19E3779F9ULL ^ (uint64_t(r.sc[0]) << 48) ^ (uint64_t(r.sc[1]) << 32) ^ z.frozen; };
                    std::vector<std::pair<std::array<int, MLEVELS>, uint64_t>> SA, SB;
                    for (const Child& x : full) SA.push_back({std::to_array(act_of(x).v), hs(x.s)});
                    for (const Child& x : lazy.ch) {
                        if (!x.lazy) { SB.push_back({std::to_array(act_of(x).v), hs(x.s)}); continue; }
                        MEntry e;
                        effect_children(t, Hist{}, x, e);
                        for (const Child& y : e.ch) SB.push_back({std::to_array(act_of(y).v), hs(y.s)});
                    }
                    std::sort(SA.begin(), SA.end()); std::sort(SB.begin(), SB.end());
                    ok += SA == SB; total++; acts += SA.size();
                }
            }
            report("mcts: lazy generation == full generation", ok == total, std::to_string(ok) + "/" + std::to_string(total) + " (" + std::to_string(acts) + " actions)");
            RULES = keep;
        }
        { // 1d. no limit (--kc 0 --ke 0): every card with actions under the limits has at least as many
          // without them, and the MCTS tells all of them apart
            Rules keep = RULES;
            int tried = 0;
            std::string bad;
            for (uint64_t sd = 1; sd <= 5; sd++) {
                St s = position(sd + 100);
                if (s.p.game_over()) continue;
                int side = s.p.current_player();
                for (int c = 1; c <= 115; c++) {
                    if (permanent_objective(c)) continue;
                    St t = s; t.hand[side] = hbit(c);
                    auto count = [&](int kc, int ke) {
                        RULES.kc = kc; RULES.ke = ke;
                        std::vector<Child> ch;
                        children(t, Hist{}, true, ch);
                        size_t n = 0;
                        std::vector<std::array<int, MLEVELS>> acts;
                        for (const Child& x : ch) if (x.card == c) { n++; acts.push_back(std::to_array(act_of(x).v)); }
                        std::sort(acts.begin(), acts.end());
                        bool twice = std::adjacent_find(acts.begin(), acts.end()) != acts.end();
                        return std::make_pair(n, twice);
                    };
                    size_t capped = count(10, 8).first;
                    auto [all, twice] = count(0, 0);
                    if (capped > 0) tried++;
                    if (all < capped || ((c == CIBLES || (c >= ZONE2_3 && c <= ZONE3_5)) && twice)) bad += " " + std::to_string(c);
                }
            }
            report("mcts: no card loses its actions without limits", bad.empty() && tried > 0, std::to_string(tried) + " cases" + (bad.empty() ? "" : ", failed:" + bad));
            RULES = keep;
        }
        { // 1e. the AIs of a match: ab at depth 2 is the alpha-beta of the other modes; a MCTS with a
          // number of iterations plays the same game again
            Rules keep = RULES;
            RULES.card_plies = 99;
            const Player ab = parse_player("ab,d=2"), mc = parse_player("mcts,it=300");
            int same = 0, total = 0;
            for (uint64_t sd = 1; sd <= 6; sd++) {
                Hand h = hbit(sd % 2 ? 36 : 11);
                Result a = play_game(h, h, sd, 2, 4), b = play_game(h, h, sd, 3, 4, false, -1, -1, 0, &ab, &ab);
                same += a.diff == b.diff && a.plies == b.plies && a.cards == b.cards && a.nodes == b.nodes; total++;
                Result c = play_game(h, h, sd, 3, 4, false, -1, -1, 0, &mc, &ab), d = play_game(h, h, sd, 3, 4, false, -1, -1, 0, &mc, &ab);
                same += c.diff == d.diff && c.cards == d.cards && c.work[0] == d.work[0]; total++;
            }
            // the random games with cards: every card can be played in them
            const Player pc = parse_player("mctscards,it=1");
            ME = &pc;
            std::string never;
            for (int c = 1; c <= 115; c++) {
                if (permanent_objective(c) || (c >= 103 && c <= 109)) continue;   // never played (the Blindages: answers)
                long before = CARDS_SEEN[c];
                std::mt19937_64 rng{uint64_t(c)};
                for (int k = 0; k < 400 && CARDS_SEEN[c] == before; k++) {
                    St s = position(uint64_t(k + 1));
                    if (s.p.game_over()) continue;
                    s.hand[0] = hbit(c);
                    // a counter or a Joker needs cards of the other side, of every category
                    if (is_counter(c) || c == JOKER_PAQUET || c == JOKER_MAIN) s.hand[1] = parse_hand("1,10,11,16,32,57,62,68,71,82");
                    Hist h;
                    playout_cards(s, h, rng);
                }
                if (CARDS_SEEN[c] == before) never += " " + std::to_string(c);
            }
            ME = nullptr;
            report("mctscards: the random games play the cards", never.empty(), never.empty() ? "" : "never:" + never);
            report("match: ab as in the other modes, the MCTS repeatable", same == total, std::to_string(same) + "/" + std::to_string(total));
            RULES = keep;
        }
        { // 2. --react: extended leaves in visible hands, none in hidden hands
            Rules keep = RULES;
            RULES.react = 1; RULES.card_plies = 2;
            long ext[2];
            for (int h = 0; h < 2; h++) {
                RULES.hidden = h;
                ext[h] = 0;
                for (uint64_t sd = 1; sd <= 4; sd++) ext[h] += play_game(hbit(10), hbit(28), sd, 2, 4).ext + play_game(hbit(28), hbit(10), sd, 2, 4).ext;
            }
            report("react: visible extends, hidden never", ext[0] > 0 && ext[1] == 0,
                   "visible " + std::to_string(ext[0]) + ", hidden " + std::to_string(ext[1]));
            RULES = keep;
        }
        { // 3. after a card, the next own turn has no card
            bool ok = true;
            int tried = 0;
            for (uint64_t sd = 1; sd <= 20; sd++) {
                St s = position(sd);
                if (s.p.game_over()) continue;
                int side = s.p.current_player();
                s.hand[side] = hbit(1) | hbit(10);
                std::vector<Child> ch, ch2, ch3;
                children(s, Hist{}, true, ch);
                for (const Child& c : ch) {
                    if (c.card == NONE || terminal(c.s)) continue;
                    children(c.s, Hist{s}, true, ch2);
                    for (const Child& c2 : ch2) {
                        if (c2.card != NONE || terminal(c2.s) || c2.s.p.current_player() != side) continue;
                        children(c2.s, Hist{s, c.s}, true, ch3);
                        for (const Child& c3 : ch3) ok &= c3.card == NONE;
                        tried++;
                        break;
                    }
                    break;
                }
            }
            report("rest: no card on the turn after a card", ok && tried > 0, std::to_string(tried) + " positions");
        }
        { // 3b. the counters: no rest, before or after; a counter stopped by a Blindage leaves the turn
            Rules keep = RULES;
            RULES.kc = RULES.ke = 0;
            int ok = 0, tried = 0, again = 0;
            auto has = [](const St& t, const Hist& h, int c) {
                std::vector<Child> v;
                children(t, h, true, v);
                return std::any_of(v.begin(), v.end(), [&](const Child& x) { return x.card == c; });
            };
            auto same = [](const St& a, const St& b) {
                Raw x(a.p), y(b.p);
                return x.pc[0] == y.pc[0] && x.pc[1] == y.pc[1] && x.hole == y.hole && x.ply == y.ply;
            };
            for (uint64_t sd = 1; sd <= 30; sd++) {
                St s = position(sd);
                if (s.p.game_over()) continue;
                const int a = s.p.current_player(), b = 1 - a;
                // a plays Eclat; b, that rests, may answer with Sanction but not play Tempo
                s.hand[a] = hbit(ECLAT) | hbit(BLINDAGE); s.hand[b] = hbit(SANCTION) | hbit(MACON) | hbit(TEMPO);
                s.rest[b] = 1;
                std::vector<Child> v, w, z;
                children(s, Hist{}, true, v);
                auto e = std::find_if(v.begin(), v.end(), [](const Child& x) { return x.card == ECLAT; });
                if (e == v.end()) continue;
                const St s1 = e->s;
                const Hist h{s};
                children(s1, h, true, w);
                if (std::none_of(w.begin(), w.end(), [](const Child& x) { return x.card == MACON; })) continue;
                tried++;
                bool good = has(s1, h, SANCTION) && !has(s1, h, TEMPO);
                for (const Child& f : w) {
                    if (f.card != SANCTION) continue;
                    // stopped: both cards spent, the board and the turn kept, Tempo still not allowed
                    good &= f.failed && same(f.s, s1) && f.s.p.current_player() == b && !f.s.hand[a]
                         && !has(f.s, h, TEMPO) && !has(f.s, h, SANCTION);
                    // Macon next: the same actions as without the Blindage and Sanction
                    St free_s1 = s1; free_s1.hand[a] = 0; free_s1.hand[b] &= ~hbit(SANCTION);
                    children(f.s, h, true, z);
                    std::vector<Child> ref;
                    children(free_s1, h, true, ref);
                    good &= z.size() == ref.size();
                    for (size_t i = 0; i < std::min(z.size(), ref.size()); i++) good &= z[i].card == ref[i].card && same(z[i].s, ref[i].s);
                    for (const Child& m : z) {   // after Macon played, a may answer, and b plays Tempo at its next turn
                        if (m.card != MACON) continue;
                        again++;
                        good &= !m.failed && !m.s.rest[b] && m.s.lastcard[b] && m.s.p.current_player() == a;
                        break;
                    }
                }
                ok += good;
            }
            report("counters: no rest, and the turn kept after a Blindage", ok == tried && again > 0, std::to_string(ok) + "/" + std::to_string(tried));
            // Embargo of cards: Liberation only
            St s;
            s.hand[0] = hbit(LIBERATION) | hbit(TEMPO); s.emb_turns[0] = 3; s.emb_kind[0] = 1;
            const bool lib = has(s, Hist{}, LIBERATION) && !has(s, Hist{}, TEMPO);
            report("Liberation: played under an Embargo of cards", lib, "");
            // Random games with ten cards each: the states kept in the history alternate the sides
            int games = 0, stops = 0, chains = 0;
            bool alternate = true;
            for (uint64_t sd = 1; sd <= 300; sd++) {
                std::mt19937_64 rng(sd);
                St t;
                Hand hb = 0, hw = 0;
                for (int k = 0; k < 10; k++) { hb |= hbit(1 + int(rng() % 115)); hw |= hbit(k < 5 ? 97 + int(rng() % 13) : 1 + int(rng() % 115)); }
                deal(t, hb, hw);
                Hist game;
                bool stopped = false;
                for (int k = 0; !terminal(t) && k < 300; k++) {
                    std::vector<Child> v, cards;
                    children(t, game, true, v);
                    for (const Child& x : v) if (x.card) cards.push_back(x);
                    auto& from = cards.empty() || rng() % 2 ? v : cards;
                    const Child c = from[rng() % from.size()];
                    if (c.failed) alternate &= c.s.p.current_player() == t.p.current_player(), stops++;
                    else { alternate &= c.s.p.current_player() != t.p.current_player(); game.push_back(t); }
                    chains += stopped && c.card;
                    stopped = c.failed;
                    t = c.s;
                }
                games += terminal(t);
            }
            report("counters: random games end, the turns alternate", games == 300 && alternate && stops > 0 && chains > 0,
                   std::to_string(stops) + " stopped, " + std::to_string(chains) + " followed by a counter");
            RULES = keep;
        }
        { // 3c. the cards by_squares: the choices one by one give every set of squares, once, each
          // with a slide; the tree and the random games play them, also through a Joker
            Rules keep = RULES;
            RULES.kc = RULES.ke = 0;
            long sets = 0;
            bool all = true, legal = true, chosen = true;
            const Player mg = parse_player("mctsgemini2,it=300");
            for (int c = 1; c < NB_CARDS; c++) {
                if (!by_squares(c)) continue;
                for (uint64_t sd = 1; sd <= 12; sd++) {
                    St s = position(sd * 17);
                    if (sd % 2) { Raw q(s.p); std::mt19937_64 rng(sd); q.hole |= random_squares(q.free(), 24, rng); q.put(s.p); }
                    if (s.p.game_over()) continue;
                    const int side = s.p.current_player();
                    std::vector<Child> ch;
                    Gen g(s, Hist{}, ch);
                    std::vector<std::array<uint64_t, 3>> seen;   // the piece, the squares given (or chosen), taken
                    auto walk = [&](auto self, const Picks& p) -> void {
                        std::vector<int> to;
                        g.options(c, p, to);
                        if (to.empty()) {
                            std::array<uint64_t, 3> z{};
                            for (int i = 0; i < p.n && p.v[size_t(i)] != STOP; i++)
                                (is_abnegation(c) ? (!i ? z[0] : i % 2 ? z[1] : z[2]) : z[1]) |= bit(p.v[size_t(i)]);
                            seen.push_back(z);
                            legal &= p.n > 0 && g.mobile(g.traded(is_abnegation(c) ? p : Picks{}));
                            return;
                        }
                        for (int v : to) { Picks q = p; q.add(v); self(self, q); }
                    };
                    // the number of sets, counted apart
                    auto binom = [](int n, int k) { double b = 1; for (int i = 0; i < k; i++) b = b * (n - i) / (i + 1); return long(b + 0.5); };
                    const Raw r(s.p);
                    long expect = 0;
                    if (!is_abnegation(c)) expect = binom(std::popcount(g.reach(c == CIBLES ? side : 1 - side)), squares_of(c));
                    else for (uint64_t b = r.pc[side]; b; b &= b - 1) {
                        auto [give, take] = g.trade(r, std::countr_zero(b));
                        for (int k = 1; k <= trades_of(c); k++) expect += binom(std::popcount(give), k) * binom(std::popcount(take), k);
                    }
                    if (expect > 0 && expect < 300000 && g.mobile(r)) {
                        walk(walk, Picks{});
                        std::sort(seen.begin(), seen.end());
                        all &= std::adjacent_find(seen.begin(), seen.end()) == seen.end() && long(seen.size()) <= expect
                            && (is_abnegation(c) || long(seen.size()) == expect);
                        if (is_abnegation(c)) all &= long(seen.size()) >= expect * 9 / 10;   // a few leave no slide
                        sets += long(seen.size());
                    }
                    for (int joker = 0; joker < 2; joker++) {
                        St t = s;
                        t.hand[side] = hbit(joker ? int(JOKER_PAQUET) : c);
                        if (joker) t.played[1 - side] = hbit(c) | hbit(TEMPO);
                        std::mt19937_64 rng(sd);
                        long nodes = 0;
                        ME = &mg;
                        const Child x = mcts_gemini(t, t, Hist{}, rng, nodes);
                        ME = nullptr;
                        if (x.card && x.copy != TEMPO) chosen &= x.s.p.current_player() != side && x.a >= 0 && x.x >= 0;
                    }
                }
            }
            report("cards by squares: every set, once, a slide after it", all && legal && sets > 0, std::to_string(sets) + " sets");
            report("cards by squares: chosen by the MCTS, also by a Joker", chosen, "");
            long never = 0;
            mcts_gem::WorkBuf wb;
            for (int c = 1; c < NB_CARDS; c++) {
                if (!by_squares(c)) continue;
                const long before = CARDS_SEEN[c];
                std::mt19937_64 rng{uint64_t(c)};
                for (int k = 0; k < 300 && CARDS_SEEN[c] == before; k++) {
                    St s = position(uint64_t(k + 1));
                    if (s.p.game_over()) continue;
                    s.hand[0] = hbit(c);
                    wb.h.clear();
                    mcts_gem::playout_gem(s, wb, true, 1.0f, rng, true);
                }
                never += CARDS_SEEN[c] == before;
            }
            report("cards by squares: played in the random games", never == 0, "");
            RULES = keep;
        }
        { // 4. --seek: "playable now" (1000) exactly when the generator has the card
            int agree[2] = {0, 0}, total = 0, ready[2] = {0, 0};
            for (uint64_t sd = 1; sd <= 400; sd++) {
                St s = position(sd * 31);
                if (s.p.game_over()) continue;
                int side = s.p.current_player();
                total++;
                int k = 0;
                for (int c : {int(REFOULEMENT), int(ASPIRATION)}) {
                    St t = s; t.hand[side] = hbit(c);
                    std::vector<Child> out;
                    Gen g(t, Hist{}, out);
                    g.card(uint8_t(c));
                    bool gen = !out.empty(), opp = opportunity(t, side, c) == 1000;
                    agree[k] += gen == opp; ready[k] += gen;
                    k++;
                }
            }
            report("seek: Refoulement ready == generator", agree[0] == total, std::to_string(agree[0]) + "/" + std::to_string(total) + ", playable in " + std::to_string(ready[0]));
            report("seek: Aspiration ready == generator", agree[1] == total, std::to_string(agree[1]) + "/" + std::to_string(total) + ", playable in " + std::to_string(ready[1]));
        }
        { // 5. --king-eval 3 never above 2 (the escape can only add liberties), sometimes below
            Rules keep = RULES;
            int below = 0, above = 0, total = 0;
            for (uint64_t sd = 1; sd <= 300; sd++) {
                St s = position(sd * 17);
                if (s.p.game_over()) continue;
                int hunter = 1 - s.p.current_player();   // the hunted side is to move
                Raw r(s.p);
                for (uint64_t b = r.pc[1 - hunter]; b; b &= b - 1) {
                    St t = s; t.king[hunter] = uint8_t(std::countr_zero(b)); t.king_turns[hunter] = 3;
                    RULES.king_eval = 2; int v2 = hunt_value(t, hunter);
                    RULES.king_eval = 3; int v3 = hunt_value(t, hunter);
                    below += v3 < v2; above += v3 > v2; total++;
                }
            }
            report("king-eval: 3 <= 2, the escape seen", above == 0 && below > 0,
                   std::to_string(below) + " lower of " + std::to_string(total));
            RULES = keep;
        }
        { // 6. mctsgemini: reproducibility (same seed + it=N) and hidden-hand independence
            Rules keep = RULES;
            const Player half = parse_player("mctsgemini,it=300"), mg2 = parse_player("mctsguide,it=300");
            int same = 0, total = 0;
            const Player corrected = parse_player("mctsgemini2,it=300");
            for (uint64_t sd = 1; sd <= 8; sd++) {
                const Player& mg = sd <= 4 ? half : corrected;
                Hand h = parse_hand(sd % 2 ? "10,36,41" : "11,1,73");
                Result a = play_game(h, h, sd, 3, 4, false, -1, -1, 0, &mg, &mg2);
                Result b = play_game(h, h, sd, 3, 4, false, -1, -1, 0, &mg, &mg2);
                same += a.diff == b.diff && a.plies == b.plies && a.cards == b.cards && a.work[0] == b.work[0];
                total++;
            }
            report("mctsgemini: repeatable with same seed and it=N", same == total, std::to_string(same) + "/" + std::to_string(total));
            // Hidden-hand independence
            RULES.hidden = 1; RULES.kc = RULES.ke = 0; RULES.prior = parse_hand("28,41,98,100,103,105,26,10,11");
            ME = &corrected;
            int hsame = 0, htot = 0;
            for (uint64_t sd = 1; sd <= 10; sd++) {
                St base = position(sd);
                if (base.p.game_over()) continue;
                int side = base.p.current_player();
                std::string pick[2];
                for (int v = 0; v < 2; v++) {
                    St s = base;
                    s.hand[side] = hbit(sd % 2 ? 11 : 10);
                    s.hand[1 - side] = hbit(v ? 100 : 28);
                    St pub = s; pub.blind = uint8_t(1 - side);
                    std::mt19937_64 rng(sd);
                    long nodes = 0;
                    pick[v] = describe(mcts_gemini(s, pub, Hist{}, rng, nodes));
                }
                hsame += pick[0] == pick[1]; htot++;
            }
            ME = nullptr;
            report("mctsgemini: decision independent of hidden card", hsame == htot, std::to_string(hsame) + "/" + std::to_string(htot));
            RULES = keep;
        }
        { // 7. mctsgemini: FastGuide == SlideFeatures and legal_card_keys == children across all 115 cards
            Rules keep = RULES;
            RULES.kc = RULES.ke = 0;
            double max_err = 0;
            int g_ok = 0, g_tot = 0;
            std::vector<int> keys;
            std::vector<Child> scratch, full;
            for (uint64_t sd = 1; sd <= 20; sd++) {
                St s = position(sd + 200);
                if (s.p.game_over()) continue;
                int side = s.p.current_player(), opp = 1 - side;
                Raw r(s.p);
                SlideFeatures sf(r, side);
                mcts_gem::FastGuide fg(r, side);
                const float* gw = GUIDE[guide_phase(free_count(s))];
                children(s, Hist{}, false, full);
                for (const Child& c : full) {
                    if (c.a < 0) continue;
                    float f[NF], z = 0;
                    sf.of(c.a, c.b, f);
                    for (int j = 0; j < NF; j++) z += gw[j] * f[j];
                    max_err = std::max(max_err, std::abs(double(z) - double(fg.score(c.a, c.b))));
                }
                // Check all 115 cards (including with active effects / objectives / history)
                St prev = s;
                if (sd % 2 == 0) { s.emb_turns[side] = 2; s.obj[opp] = O_ALIGN | O_GEOLIER; s.played[opp] = parse_hand("1,11,57"); }
                if (sd % 3 == 0) s.rest[side] = 1;
                if (sd % 5 == 0) { s.emb_turns[side] = 2; s.emb_kind[side] = 1; }
                if (sd % 4 == 0) s.hand[opp] = hbit(BLINDAGE);
                Hist hh = {prev, prev, prev, prev};
                for (int c = 1; c < NB_CARDS; c++) {
                    if (permanent_objective(c)) continue;
                    St t = s; t.hand[side] = hbit(c);
                    if (c == JOKER_MAIN) t.hand[opp] |= parse_hand("1,10,11,43,101");
                    if (is_counter(c) || sd % 7 == 0) { t.lastcard[opp] = 1; t.lastid[opp] = 1; }
                    mcts_gem::legal_card_keys(t, hh, keys, scratch);
                    G_LAZY = true;
                    children(t, hh, true, full);
                    G_LAZY = false;
                    std::vector<int> ref;
                    for (const Child& x : full) ref.push_back(x.card * 256 + x.copy);
                    std::sort(ref.begin(), ref.end());
                    ref.erase(std::unique(ref.begin(), ref.end()), ref.end());
                    std::sort(keys.begin(), keys.end());
                    g_ok += keys == ref; g_tot++;
                }
            }
            report("mctsgemini: FastGuide == SlideFeatures", max_err < 1e-4, "max err " + std::to_string(max_err));
            report("mctsgemini: legal_card_keys == children (115 cards)", g_ok == g_tot, std::to_string(g_ok) + "/" + std::to_string(g_tot));
            RULES = keep;
        }
        { // 8. Bug fix test: ENTRAVE: a pair of squares shared by two pieces comes once, SABOTAGE distinguishes multiple objectives
            Rules keep = RULES;
            RULES.kc = RULES.ke = 0;
            // ENTRAVE: two white pieces at d5 (35) and f5 (37) share free neighbours e4, e5, e6
            St s;
            s.p.set_state(bit(0) | bit(7) | bit(56) | bit(63), bit(35) | bit(37) | bit(10) | bit(50), 0, 0, 0, 0);
            s.hand[0] = hbit(ENTRAVE);
            std::vector<Child> raw_lazy, tmp_ch;
            G_LAZY = true;
            { Gen g(s, Hist{}, raw_lazy); g.card(ENTRAVE); }
            G_LAZY = false;
            mcts_gem::WorkBuf wb;
            mcts_gem::GEntry ge;
            mcts_gem::gen_card_entry(s, Hist{}, ENTRAVE * 256, Picks{}, true, wb, ge);
            bool entrave_no_dup = raw_lazy.size() == ge.ch.size();
            bool entrave_unique = true;
            for (size_t i = 1; i < ge.acts.size(); i++)
                if (std::equal(ge.acts[i - 1].v, ge.acts[i - 1].v + MLEVELS, ge.acts[i].v)) entrave_unique = false;
            // Verify lazy expansion produces valid non-lazy slides and advances ply
            mcts_gem::GEntry slides_e;
            mcts_gem::gen_lazy_entry(s, Hist{}, ge.ch[0], true, wb, slides_e);
            bool entrave_advances = !slides_e.ch.empty() && !slides_e.ch[0].lazy && slides_e.ch[0].s.p.nb_plies() == 1;
            report("ENTRAVE: each pair of squares once, then a slide", entrave_no_dup && entrave_unique && entrave_advances,
                   std::to_string(ge.ch.size()) + " pairs");

            // SABOTAGE: opponent has 2 unreached objectives -> act_of_gem distinguishes both (act_of collides)
            St sb;
            sb.hand[0] = hbit(SABOTAGE);
            sb.obj[1] = O_ALIGN | O_GEOLIER;
            std::vector<Child> sab_ch;
            { Gen g(sb, Hist{}, sab_ch); g.card(SABOTAGE); }
            std::vector<std::array<int, MLEVELS>> old_keys, new_keys;
            for (const Child& c : sab_ch) {
                old_keys.push_back(std::to_array(act_of(c).v));
                new_keys.push_back(std::to_array(mcts_gem::act_of_gem(c, sb).v));
            }
            std::sort(old_keys.begin(), old_keys.end());
            std::sort(new_keys.begin(), new_keys.end());
            bool old_collides = std::adjacent_find(old_keys.begin(), old_keys.end()) != old_keys.end();
            bool new_distinct = std::adjacent_find(new_keys.begin(), new_keys.end()) == new_keys.end();
            report("mctsgemini: SABOTAGE distinguishes multiple objectives", old_collides && new_distinct && !sab_ch.empty(),
                   std::to_string(sab_ch.size()) + " actions");
            RULES = keep;
        }
        { // 9. Bug fix test: playout_gem plays LIBERATION & SABOTAGE without lastcard[opp], never plays inapplicable counters
            Rules keep = RULES;
            RULES.kc = RULES.ke = 0;
            mcts_gem::WorkBuf wb;
            std::mt19937_64 rng(42);
            // LIBERATION with active embargo, lastcard[opp] == 0
            long lib_before = CARDS_SEEN[LIBERATION];
            for (int k = 0; k < 40; k++) {
                St s = position(uint64_t(k + 1));
                if (s.p.game_over()) continue;
                int side = s.p.current_player();
                s.hand[side] = hbit(LIBERATION);
                s.emb_turns[side] = 4; s.emb_kind[side] = 0; s.lastcard[1 - side] = 0;
                wb.h.clear();
                mcts_gem::playout_gem(s, wb, true, 1.0f, rng);
            }
            long lib_played = CARDS_SEEN[LIBERATION] - lib_before;
            // SABOTAGE against permanent objective, lastcard[opp] == 0, opponent has no playable cards
            long sab_before = CARDS_SEEN[SABOTAGE];
            for (int k = 0; k < 40; k++) {
                St s = position(uint64_t(k + 50));
                if (s.p.game_over()) continue;
                int side = s.p.current_player();
                s.hand[side] = hbit(SABOTAGE);
                s.obj[1 - side] = O_ALIGN; s.perm[1 - side] = O_ALIGN; s.lastcard[1 - side] = 0;
                wb.h.clear();
                mcts_gem::playout_gem(s, wb, true, 1.0f, rng);
            }
            long sab_played = CARDS_SEEN[SABOTAGE] - sab_before;
            // Inapplicable counter (RAPPEL with no enemy cards): must NEVER be played
            long rap_before = CARDS_SEEN[RAPPEL];
            for (int k = 0; k < 40; k++) {
                St s = position(uint64_t(k + 100));
                if (s.p.game_over()) continue;
                int side = s.p.current_player();
                s.hand[side] = hbit(RAPPEL);
                wb.h.clear();
                mcts_gem::playout_gem(s, wb, true, 1.0f, rng);
            }
            long rap_played = CARDS_SEEN[RAPPEL] - rap_before;
            // Under an Embargo that ends before the game, the corrected playouts keep the card
            // (the last state of wb.h: the one TEMPO was played in)
            int early[2] = {0, 0};
            for (int wait = 0; wait < 2; wait++)
                for (int k = 0; k < 200; k++) {
                    St s;
                    s.hand[0] = hbit(TEMPO);
                    s.emb_turns[0] = 6; s.emb_kind[0] = k % 2 ? 2 : 0;
                    long before = CARDS_SEEN[TEMPO];
                    wb.h.clear();
                    mcts_gem::playout_gem(s, wb, true, 1.0f, rng, wait);
                    early[wait] += CARDS_SEEN[TEMPO] > before && wb.h.back().emb_turns[0];
                }
            // apply_plain_slide == Gen::make equivalence (including with Roi & Fraternite)
            int eq_ok = 0, eq_tot = 0;
            for (uint64_t sd = 1; sd <= 30; sd++) {
                St s = position(sd + 300);
                if (s.p.game_over()) continue;
                if (sd % 3 == 0) { s.obj[0] = O_FRAT3 | O_ALIGN; s.emb_turns[s.p.current_player()] = 2; }
                std::vector<Child> ch;
                children(s, Hist{}, false, ch);
                for (const Child& c : ch) {
                    if (c.a < 0) continue;
                    St t = s;
                    mcts_gem::apply_plain_slide(t, s.p.current_player(), c.a, c.b);
                    Raw ra(c.s.p), rb(t.p);
                    bool same_st = ra.pc[0] == rb.pc[0] && ra.pc[1] == rb.pc[1] && ra.hole == rb.hole
                                && ra.sc[0] == rb.sc[0] && ra.sc[1] == rb.sc[1] && ra.ply == rb.ply
                                && c.s.passes == t.passes && c.s.last_actor == t.last_actor
                                && c.s.obj_done[0] == t.obj_done[0] && c.s.obj_done[1] == t.obj_done[1]
                                && c.s.emb_turns[0] == t.emb_turns[0] && c.s.emb_turns[1] == t.emb_turns[1]
                                && c.s.hunt_won == t.hunt_won;
                    eq_ok += same_st; eq_tot++;
                }
            }
            report("mctsgemini: playout plays LIBERATION/SABOTAGE w/o lastcard", lib_played > 0 && sab_played > 0 && rap_played == 0,
                   "LIB " + std::to_string(lib_played) + ", SAB " + std::to_string(sab_played) + ", RAPPEL(inapp) " + std::to_string(rap_played));
            report("mctsgemini2: playout keeps its card during an Embargo", early[0] > 0 && early[1] == 0,
                   std::to_string(early[1]) + " played in it, " + std::to_string(early[0]) + " by mctsgemini");
            report("mctsgemini: apply_plain_slide == Gen::make", eq_ok == eq_tot && eq_tot > 0,
                   std::to_string(eq_ok) + "/" + std::to_string(eq_tot));
            RULES = keep;
        }
        { // 10. Bug fix test: unbiased tie-breaking at uniform levels (TEMPO: not always square 0)
            Rules keep = RULES;
            RULES.kc = RULES.ke = 0;
            const Player mg = parse_player("mctsgemini,it=12");
            ME = &mg;
            St s;
            s.hand[0] = hbit(TEMPO);   // TEMPO has 56 uniform free squares x
            int high_rank = 0;
            for (uint64_t sd = 1; sd <= 20; sd++) {
                std::mt19937_64 rng(sd * 97 + 3);
                long nodes = 0;
                // Force only TEMPO by blocking slides via frozen? No, just check across seeds:
                // check TEMPO choices when slides are blocked (Cadrans inactive on our pieces)
                St t = s;
                t.off[0] = ~0ULL; t.off_turns[0] = 3; t.off[0] &= ~(bit(10) | bit(50) | bit(55));
                Child c = mcts_gemini(t, t, Hist{}, rng, nodes);
                if (c.card == TEMPO && c.x >= 32) high_rank++;
            }
            ME = nullptr;
            report("mctsgemini: uniform level breaks ties randomly (not a1)", high_rank > 0,
                   std::to_string(high_rank) + "/20 in upper half");
            RULES = keep;
        }
        { // 11. Cadrans: no action of any card changes a square of the inactive quarters
            Rules keep = RULES;
            RULES.kc = RULES.ke = 0;
            const uint64_t W = 0x0F0F0F0F0F0F0F0FULL;   // files a to d
            long outside = 0, all = 0;
            for (uint64_t sd = 1; sd <= 300; sd++) {
                St s = position(sd);
                const int side = s.p.current_player();
                s.off[side] = sd % 2 ? W : ~W;
                s.off_turns[side] = 3;
                const Raw r(s.p);
                for (int c = 1; c < NB_CARDS; c++) {
                    if (c == LIBERATION) continue;       // it lifts the Cadrans
                    s.hand[side] = hbit(c);
                    std::vector<Child> out;
                    Gen g(s, Hist{}, out);
                    g.card(uint8_t(c));
                    for (const Child& x : out) {
                        const Raw q(x.s.p);
                        outside += (((q.hole ^ r.hole) | (q.pc[0] ^ r.pc[0]) | (q.pc[1] ^ r.pc[1])) & s.off[side]) != 0;
                        all++;
                    }
                }
            }
            report("Cadrans: no card acts in the inactive quarters", outside == 0 && all > 0,
                   std::to_string(outside) + "/" + std::to_string(all));
            RULES = keep;
        }
        printf(fails ? "%d FAILED\n" : "all ok\n", fails);
        return fails ? 1 : 0;
    } else if (mode == "evalduel") {
        // No card: the network (Black, then White) against the heuristic, at the same depth.
        std::vector<Result> rb(n), rw(n);
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; i++) {
            rb[i] = play_game(0, 0, seed + i, depth, opening, false, 1, 0);
            rw[i] = play_game(0, 0, seed + i, depth, opening, false, 0, 1);
        }
        Stat st;
        for (int i = 0; i < n; i++) {
            double g = (rb[i].diff - rw[i].diff) / 2.0;
            double w = ((rb[i].diff > 0) + 0.5 * (rb[i].diff == 0) + (rw[i].diff < 0) + 0.5 * (rw[i].diff == 0)) / 2.0;
            st.add(g, w, 0);
        }
        printf("reseau contre heuristique, profondeur %d : gain %+.2f +- %.2f, V %.1f%% +- %.1f%%\n",
               depth, st.mean(), st.ci(), 100 * st.wmean(), 100 * st.wci());
    } else if (mode == "list") {
        for (int c = 1; c < NB_CARDS; c++) printf("%2d %s\n", c, CARD_NAME[c]);
    } else if (mode == "game") {
        Hand hb = parse_hand(sopt("--black", "")), hw = parse_hand(sopt("--white", ""));
        Result r = play_game(hb, hw, seed, depth, opening, true);
        printf("Noirs - Blancs = %d, cartes jouees %d / %d, %d demi-coups\n", r.diff, r.used[0], r.used[1], r.plies);
    } else if (mode == "solo") {
        // Each card alone against no card.
        std::string only = sopt("--cards", "");
        std::vector<int> list;
        if (only.empty()) for (int c = 1; c < NB_CARDS; c++) list.push_back(c);
        else for (Hand h = parse_hand(only); h; h &= h - 1) list.push_back(hctz(h));
        printf("n=%d ouvertures x 2 couleurs, profondeur %d, card-plies %d, seuil %d cases libres, reserve %.2f pt, ouverture %d demi-coups\n",
               n, depth, RULES.card_plies, RULES.threshold, RULES.reserve / 1000.0, opening);
        printf("%-26s %8s %7s %14s %7s\n", "carte", "gain", "+-IC95", "V% +-IC95", "jouee%");
        for (int c : list) {
            auto t0 = std::chrono::steady_clock::now();
            Stat st = duel(hbit(c), 0, n, seed, depth, opening);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("%2d %-23s %+8.2f %7.2f %6.1f%% +-%4.1f%% %6.1f%%   (%.1f s)\n", c, CARD_NAME[c], st.mean(), st.ci(),
                   100 * st.wmean(), 100 * st.wci(), 100 * st.used / st.n, sec);
            fflush(stdout);
        }
    } else if (mode == "duel") {
        auto t0 = std::chrono::steady_clock::now();
        Hand a = parse_hand(sopt("--a", "")), b = parse_hand(sopt("--b", ""));
        Stat st = duel(a, b, n, seed, depth, opening);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("gain %+.2f +- %.2f, V %.1f%% +- %.1f%%, cartes jouees %.1f%%   (%.1f s)\n",
               st.mean(), st.ci(), 100 * st.wmean(), 100 * st.wci(), 100 * st.used / st.n, sec);
    } else if (mode == "count") {
        // The actions of each card (all of them: --kc 0 --ke 0 to remove the caps) over --n
        // positions of random games, with the time children() takes.
        printf("sizeof(St) %zu, sizeof(Child) %zu\n", sizeof(St), sizeof(Child));
        std::mt19937_64 rng(seed);
        std::vector<St> pos;
        for (int i = 0; i < n; i++) {
            St s; Yolah::MoveList ml;
            int k = int(rng() % 40);
            for (int j = 0; j < k && !s.p.game_over(); j++) { s.p.moves(ml); s.p.play(ml[rng() % ml.size()]); }
            if (!s.p.game_over()) pos.push_back(s);
        }
        static const Hist none;
        std::vector<Child> ch;
        for (int c = 0; c <= NB_CARDS - 1; c++) {
            if (c && !std::string(CARD_NAME[c]).size()) continue;
            double tot = 0, mx = 0, us = 0;
            for (St s : pos) {
                deal(s, c ? hbit(c) : Hand(0), 0);
                auto t = std::chrono::steady_clock::now();
                children(s, none, true, ch);
                us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
                tot += ch.size(); mx = std::max(mx, double(ch.size()));
            }
            printf("%3d %-26s %8.0f %8.0f %10.1f\n", c, CARD_NAME[c], tot / pos.size(), mx, us / pos.size());
        }
    } else if (mode == "pairs") {
        // Many duels in one run, the games of all of them shared by the threads:
        // --pairs "k:a-b,k:a-b,..." (k: the pair's number; a, b: one card each, 0 for an empty
        // hand), --n openings each (seed + i, the same for every pair), both colours.
        std::vector<std::tuple<int, Hand, Hand>> pairs;
        std::string spec = sopt("--pairs", "");
        for (size_t i = 0; i < spec.size();) {
            size_t j = spec.find(',', i);
            if (j == std::string::npos) j = spec.size();
            int k, a, b;
            if (sscanf(spec.substr(i, j - i).c_str(), "%d:%d-%d", &k, &a, &b) == 3)
                pairs.push_back({k, a ? hbit(a) : Hand(0), b ? hbit(b) : Hand(0)});
            i = j + 1;
        }
        size_t P = pairs.size();
        std::vector<std::vector<Result>> rb(P, std::vector<Result>(n)), rw(P, std::vector<Result>(n));
        auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic)
        for (long job = 0; job < long(P) * n * 2; job++) {
            size_t p = size_t(job / (2 * n));
            int i = int(job / 2 % n), col = int(job % 2);
            auto [k, a, b] = pairs[p];
            uint64_t sd = seed + uint64_t(i);   // the same openings for every pair
            (void)k;
            if (col == 0) rb[p][i] = play_game(a, b, sd, depth, opening, false, -1, -1, 0);
            else rw[p][i] = play_game(b, a, sd, depth, opening, false, -1, -1, 1);
        }
        for (size_t p = 0; p < P; p++) {
            auto [k, a, b] = pairs[p];
            write_games(a, b, seed, n, rb[p], rw[p]);
            double v = 0;
            for (int i = 0; i < n; i++) v += (rb[p][i].diff > 0) + 0.5 * (rb[p][i].diff == 0) + (rw[p][i].diff < 0) + 0.5 * (rw[p][i].diff == 0);
            printf("pair %d: %s vs %s, V %.1f%%\n", k, hand_str(a).c_str(), hand_str(b).c_str(), 100 * v / (2 * n));
        }
        printf("%zu pairs, %d openings x 2 colours, %.0f s\n", P, n,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else if (mode == "match") {
        // Two AIs, the same cards on both sides: --ai-a SPEC --ai-b SPEC (see Player),
        // --hands "0;11;50,36;..." (0: no card), --n openings per hand, its own ones, both colours.
        // --games: a line per game, "hand seed colour_of_a result_for_a diff_for_a end plies cards",
        // then for A and for B: moves, ms, nodes or iterations, sum of the depths.
        const Player A = parse_player(sopt("--ai-a", "ab")), B = parse_player(sopt("--ai-b", "mcts"));
        std::vector<Hand> hands;
        std::string spec = sopt("--hands", "0");
        for (size_t i = 0; i <= spec.size();) {
            size_t j = std::min(spec.find(';', i), spec.size());
            hands.push_back(parse_hand(spec.substr(i, j - i)));
            i = j + 1;
        }
        long jobs = long(hands.size()) * n * 2;
        std::vector<Result> res(jobs);
#pragma omp parallel for schedule(dynamic)
        for (long job = 0; job < jobs; job++) {
            Hand h = hands[size_t(job / (2 * n))];
            uint64_t sd = seed + uint64_t(job / 2);
            bool w = job % 2;   // A plays White
            res[job] = play_game(h, h, sd, depth, opening, false, 1, 1, int(w), w ? &B : &A, w ? &A : &B);
        }
        FILE* f = GAMES.empty() ? nullptr : fopen(GAMES.c_str(), "a");
        double tot = 0, time[2] = {0, 0}, moves[2] = {0, 0}, work[2] = {0, 0}, depths[2] = {0, 0};
        for (size_t h = 0; h < hands.size(); h++) {
            double v = 0, gain = 0;
            for (int i = 0; i < 2 * n; i++) {
                const Result& r = res[h * size_t(2 * n) + size_t(i)];
                int w = i % 2, d = w ? -r.diff : r.diff;
                double x = d > 0 ? 1 : d == 0 ? 0.5 : 0;
                v += x; gain += d;
                for (int k = 0; k < 2; k++) {
                    int col = k ^ w;
                    time[k] += r.time[col]; moves[k] += double(r.moves[col]); work[k] += double(r.work[col]); depths[k] += double(r.depths[col]);
                }
                if (f) fprintf(f, "%s\t%llu\t%c\t%.1f\t%d\t%d\t%d\t%s\t%ld\t%.0f\t%ld\t%ld\t%ld\t%.0f\t%ld\t%ld\n", hand_str(hands[h]).c_str(),
                               (unsigned long long)(seed + h * uint64_t(n) + uint64_t(i / 2)), w ? 'W' : 'B', x, d, r.end, r.plies, r.cards.empty() ? "-" : r.cards.c_str(),
                               r.moves[w], r.time[w], r.work[w], r.depths[w], r.moves[1 - w], r.time[1 - w], r.work[1 - w], r.depths[1 - w]);
            }
            tot += v;
            printf("%-12s A %5.1f%%, %+.2f points\n", hand_str(hands[h]).c_str(), 100 * v / (2 * n), gain / (2 * n));
        }
        if (f) fclose(f);
        printf("A = %s against B = %s: A %.1f%% of %ld games\n", sopt("--ai-a", "ab").c_str(), sopt("--ai-b", "mcts").c_str(), 100 * tot / double(jobs), jobs);
        for (int k = 0; k < 2; k++)
            printf("%c: %.0f ms a move, %.0f nodes or iterations, mean depth %.1f\n", 'A' + k, time[k] / moves[k], work[k] / moves[k], depths[k] / moves[k]);
    } else if (mode == "calib") {
        // The temperature of net_result: games of ab against itself at --depth, a slide in five at
        // random; --dump gets "free network score rest result" for Black at each position.
        const Player A = parse_player("ab,d=" + std::to_string(depth));
        std::string hs = sopt("--hands", "0");
        FILE* f = fopen(DUMP.c_str(), "w");
        if (!f) { fprintf(stderr, "calib: --dump\n"); return 1; }
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; i++) {
            std::mt19937_64 rng(seed + uint64_t(i));
            St s;
            std::vector<int> cs;
            for (Hand h = parse_hand(hs); h; h &= h - 1) cs.push_back(hctz(h));
            deal(s, cs.empty() ? Hand(0) : hbit(cs[rng() % cs.size()]), cs.empty() ? Hand(0) : hbit(cs[rng() % cs.size()]));
            g_eval = 1; ME = &A;
            AI ai;
            Hist game;
            std::vector<std::array<int, 4>> seen;
            for (int k = 0; !terminal(s) && k < 200; k++) {
                int net = position_value(s.p, Yolah::BLACK), sc = 1000 * s.p.score(uint8_t(Yolah::BLACK));
                seen.push_back({free_count(s), net, sc, stat(s, Yolah::BLACK) - net - sc});
                Child c;
                if (rng() % 5 == 0) { std::vector<Child> ch; children(s, game, false, ch); c = ch[rng() % ch.size()]; }
                else c = ai.choose(s, game, rng);
                c.s.blind = 2;
                if (!c.failed) game.push_back(s);
                s = c.s;
            }
            ME = nullptr;
            double res = result_black(s);
#pragma omp critical
            for (auto& [fr, net, sc, rest] : seen) fprintf(f, "%d\t%d\t%d\t%d\t%.1f\n", fr, net, sc, rest, res);
        }
        fclose(f);
    } else if (mode == "decks") {
        // Random visible hands, the same AI on both sides (--ai SPEC): the games --first k to
        // k + n − 1. Game k draws an opening and two hands of --min to --max cards, each size apart
        // (hands of equal sizes only would give the strengths up to a constant); it is played
        // twice, the hands exchanged. The hands depend on --seed and k only. Lines of --games as in duel.
        // --ban c,d: cards left out, drawn again (the hands without them stay the same).
        // --hand-a 1,2 --hand-b 3,4: these two hands in every game, only the openings change.
        const Player A = parse_player(sopt("--ai", "mctsguide,it=20000"));
        long first = long(opt("--first", 0));
        int lo = int(opt("--min", 2)), hi = int(opt("--max", 5));
        const Hand ban = parse_hand(sopt("--ban", "0"));
        const Hand fixed_a = parse_hand(sopt("--hand-a", "0")), fixed_b = parse_hand(sopt("--hand-b", "0"));
        std::vector<std::array<Hand, 2>> hands(n);
        std::vector<Result> rb(n), rw(n);
        auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; i++) {
            uint64_t sd = seed * 1000003ULL + uint64_t(first + i);
            std::mt19937_64 rng(sd * 31 + 7);
            for (Hand& h : hands[i]) {
                h = 0;
                int k = lo + int(rng() % uint64_t(hi - lo + 1));
                while (hpop(h) < k) h |= hbit(int(1 + rng() % (NB_CARDS - 1))) & ~ban;
            }
            if (fixed_a | fixed_b) hands[i] = {fixed_a, fixed_b};
            rb[i] = play_game(hands[i][0], hands[i][1], sd, depth, opening, false, 1, 1, 0, &A, &A);
            rw[i] = play_game(hands[i][1], hands[i][0], sd, depth, opening, false, 1, 1, 1, &A, &A);
#pragma omp critical
            write_games(hands[i][0], hands[i][1], sd, 1, {rb[i]}, {rw[i]});
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("%d games, %.0f s\n", 2 * n, sec);
    } else if (mode == "draft") {
        // Drafts (draft.inc), then real games between the two hands: the drafts --first k to k + n − 1,
        // a thread each. A choice starts with --draft-games whole games at --it iterations a move (divided by t
        // at the t-th choice), then half the games at twice the iterations, --levels times. --rounds: openings of the real
        // games (--ai), both colours. The rules of a draft are drawn in --credit, --cap (the highest
        // price of a card), --out (the number of cards removed) and --cards (the most cards in a hand), each "x" or "lo-hi".
        // --random-first 1: each player's first card is dealt from a shuffled pack of all the cards, both
        // are seen, and the choices start at the second card, which gets the --draft-games games.
        // --dump: a line per draft; --games: its real games, as in decks; --tell 1: the choices printed.
        const auto prices = drafting::read_prices(sopt("--prices", "cluster/draft_prices.tsv"));
        RULES.kc = RULES.ke = 0;                          // the quick playouts, out of any game: every action of a card
        const Player A = parse_player(sopt("--ai", "mctsgemini2,it=20000"));
        const long first = long(opt("--first", 0));
        const int games = int(opt("--draft-games", 2400)), its = int(opt("--it", 50)), levels = int(opt("--levels", 4)), rounds = int(opt("--rounds", 8));
        const bool tell = opt("--tell", 0), random_first = opt("--random-first", 0);
        // The i-th card dealt, over all the drafts of this seed: pack after pack, so every card comes as often.
        auto dealt = [&](const std::vector<int>& cards, uint64_t i) {
            std::vector<int> pack = cards; std::mt19937_64 rng(seed * 1000003ULL + i / pack.size());
            std::shuffle(pack.begin(), pack.end(), rng);
            return pack[i % pack.size()];
        };
        auto range = [&](const char* name, const char* def) {
            int lo = 0, hi = 0; if (sscanf(sopt(name, def).c_str(), "%d-%d", &lo, &hi) < 2) hi = lo; return std::pair(lo, hi);
        };
        const auto credit = range("--credit", "30"), cap = range("--cap", "99"), out = range("--out", "0"), cards = range("--cards", "5");
        const auto t0 = std::chrono::steady_clock::now(); double sec[2] = {0, 0};
#pragma omp parallel for schedule(dynamic) reduction(+ : sec[:2])
        for (int k = 0; k < n; k++) {
            const uint64_t sd = seed * 1000003ULL + uint64_t(first + k); std::mt19937_64 rng(sd * 31 + 7);
            auto in = [&](std::pair<int, int> r) { return r.first + int(rng() % uint64_t(r.second - r.first + 1)); };
            drafting::Rules r; r.credit = in(credit); const int highest = in(cap);
            for (auto [c, p] : prices) if (p <= highest) r.price[c] = p, r.cards.push_back(c);
            for (int x = in(out); x > 0 && r.cards.size() > 10; x--) r.cards.erase(r.cards.begin() + long(rng() % r.cards.size()));
            if (cards.first < cards.second) r.max_cards = in(cards); else r.max_cards = cards.first;   // (no draw: the drafts at 5 cards stay the same)
            const auto t1 = std::chrono::steady_clock::now();
            drafting::Search search(r, opening, 0.35, rng()); drafting::State e(r);
            std::string order[2], turns;                  // turns: "card:visits:score" of each player's choices, turn by turn
            if (random_first) for (int s = 0; s < 2; s++) {
                const int c = dealt(r.cards, 2 * uint64_t(first + k) + uint64_t(s));
                order[s] = std::to_string(c); e.choose(r, s, c);
                if (tell) printf("%c is dealt %s (%d)\n", 'A' + s, CARD_NAME[c], r.price[c]);
            }
            for (int t = 1; !e.done(); t++) {
                std::string log; const auto a = search.turn(e, std::max(1, games / t), its, levels, log);
                if (tell) printf("\nChoice %d (credit: A %d, B %d), iterations:cards out of the reserve for A/B: %s\n", t, e.left[0], e.left[1], log.c_str());
                int pick[2] = {a[0].draw(search.rng), a[1].draw(search.rng)};
                for (int s = 0; s < 2; s++) {
                    if (e.over[s]) continue;
                    if (tell) printf("   %c:", 'A' + s);
                    int shown = 0; turns += (turns.empty() ? "" : ";") + std::string(1, char('A' + s)) + std::to_string(t) + "[" + log + "]";
                    for (int i : a[s].best_first()) {
                        if (shown++ >= 12) break;
                        char b[64]; snprintf(b, sizeof b, " %d:%d:%.3f", a[s].card[i], a[s].games[i], a[s].score(i)); turns += b;
                        if (tell && shown <= 5) printf(" %s (%d) %.0f %% of %d,", CARD_NAME[a[s].card[i]], r.price[a[s].card[i]], 100 * a[s].score(i), a[s].games[i]);
                    }
                    if (pick[s]) order[s] += (order[s].empty() ? "" : ",") + std::to_string(pick[s]);
                    if (tell) printf("  -> %s\n", pick[s] ? CARD_NAME[pick[s]] : "nothing");
                }
                for (int s = 0; s < 2; s++) e.choose(r, s, pick[s]);
            }
            const auto t2 = std::chrono::steady_clock::now();
            std::vector<Result> rb, rw; const uint64_t s0 = sd * 1000;
            if (e.hand[0] != e.hand[1])                   // the same hands: 50 % by symmetry, nothing to play
                for (int i = 0; i < rounds; i++) {
                    rb.push_back(play_game(e.hand[0], e.hand[1], s0 + uint64_t(i), depth, opening, false, 1, 1, 0, &A, &A));
                    rw.push_back(play_game(e.hand[1], e.hand[0], s0 + uint64_t(i), depth, opening, false, 1, 1, 1, &A, &A));
                }
            sec[0] += std::chrono::duration<double>(t2 - t1).count();
            sec[1] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
#pragma omp critical
            {
                write_games(e.hand[0], e.hand[1], s0, int(rb.size()), rb, rw);
                if (FILE* f = DUMP.empty() ? nullptr : fopen(DUMP.c_str(), "a")) {
                    std::string allowed; for (int c : r.cards) allowed += (allowed.empty() ? "" : ",") + std::to_string(c);
                    fprintf(f, "%llu\t%d\t%d\t%s\t%s\t%d\t%d\t%s\t%s\t%d\n", (unsigned long long)sd, r.credit, highest, order[0].c_str(), order[1].c_str(), e.left[0], e.left[1], turns.c_str(), allowed.c_str(), r.max_cards);
                    fclose(f);
                }
            }
        }
        printf("%d drafts: %.1f s a draft, %.1f s of real games (one thread each), %.0f s in all\n", n, sec[0] / n, sec[1] / n,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else if (mode == "imitate") {
        // The data of GUIDE: games of ab (--depth) against itself without cards, a slide in five at
        // random. --dump: per position "phase chosen", then a line of features per slide, then "".
        const Player A = parse_player("ab,d=" + std::to_string(depth));
        FILE* f = fopen(DUMP.c_str(), "w");
        if (!f) { fprintf(stderr, "imitate: --dump\n"); return 1; }
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; i++) {
            std::mt19937_64 rng(seed + uint64_t(i));
            St s;
            g_eval = 1; ME = &A;
            AI ai;
            Hist game;
            std::string out;
            for (int k = 0; !terminal(s) && k < 200; k++) {
                std::vector<Child> ch;
                children(s, game, false, ch);
                Child c = ch[rng() % ch.size()];
                if (k >= 2 && ch.size() > 1 && rng() % 5) {
                    c = ai.choose(s, game, rng);
                    SlideFeatures sf(Raw(s.p), s.p.current_player());
                    std::string rows;
                    int chosen = -1;
                    for (size_t j = 0; j < ch.size(); j++) {
                        float x[NF];
                        sf.of(ch[j].a, ch[j].b, x);
                        if (ch[j].a == c.a && ch[j].b == c.b) chosen = int(j);
                        for (int q = 0; q < NF; q++) rows += std::to_string(int(x[q])) + (q + 1 < NF ? " " : "\n");
                    }
                    out += std::to_string(guide_phase(free_count(s))) + " " + std::to_string(chosen) + "\n" + rows + "\n";
                }
                c.s.blind = 2;
                s = c.s;
            }
            ME = nullptr;
#pragma omp critical
            fputs(out.c_str(), f);
        }
        fclose(f);
    } else if (mode == "tournament") {
        // Format: --decks "nom1:1,2,3;nom2:4,5,6;..."
        std::string spec = sopt("--decks", "");
        std::vector<std::pair<std::string, Hand>> decks;
        size_t pos = 0;
        while (pos < spec.size()) {
            size_t semi = spec.find(';', pos);
            if (semi == std::string::npos) semi = spec.size();
            std::string item = spec.substr(pos, semi - pos);
            size_t col = item.find(':');
            if (col != std::string::npos)
                decks.push_back({item.substr(0, col), parse_hand(item.substr(col + 1))});
            pos = semi + 1;
        }
        int m = int(decks.size());
        if (m < 2) { printf("tournament: fournir au moins 2 paquets avec --decks \"nom1:a,b,c;nom2:d,e,f\"\n"); return 1; }
        printf("Tournoi (%d paquets, n=%d ouvertures x 2 couleurs, profondeur %d, card-plies %d)\n", m, n, depth, RULES.card_plies);
        std::vector<double> sum_w(m, 0.0), sum_g(m, 0.0);
        for (int i = 0; i < m; i++) {
            for (int j = i + 1; j < m; j++) {
                auto t0 = std::chrono::steady_clock::now();
                Stat st = duel(decks[i].second, decks[j].second, n, seed + uint64_t(i * 100 + j) * 1000ULL, depth, opening);
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double wr = 100.0 * st.wins / st.n;
                sum_w[i] += wr; sum_w[j] += 100.0 - wr;
                sum_g[i] += st.mean(); sum_g[j] -= st.mean();
                printf("%-18s vs %-18s : gain %+6.2f +- %.2f, V %5.1f%%   (%.1f s)\n",
                       decks[i].first.c_str(), decks[j].first.c_str(), st.mean(), st.ci(), wr, sec);
                fflush(stdout);
            }
        }
        std::vector<int> ord(m);
        for (int i = 0; i < m; i++) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return sum_w[a] > sum_w[b]; });
        printf("\nClassement :\n");
        for (int r = 0; r < m; r++) {
            int i = ord[r];
            printf("  %2d. %-18s : V moyen %5.1f%%, gain moyen %+6.2f\n",
                   r + 1, decks[i].first.c_str(), sum_w[i] / (m - 1), sum_g[i] / (m - 1));
        }
    } else {
        printf("deck list | check | game --black 1,10 --white 19 | solo [--cards 1,2] | duel --a 1,2 --b 3 | tournament --decks \"A:1,2,3;B:4,5,6\"\n"
               "options: --n openings, --depth plies, --card-plies plies, --threshold free squares, --reserve pts,\n"
               "  --profile c:r0:slope,..., --opening plies, --seed, --threads, --dump file\n");
    }
}
