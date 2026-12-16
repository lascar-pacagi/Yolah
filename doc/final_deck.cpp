// =============================================================================
//  final_deck.cpp — le prototype du deck builder, commenté : l'IA qui joue avec
//  des cartes, et son usage pour jauger la force des cartes
// =============================================================================
//  La copie commentée de tmp/deck/deck.cpp : le même code, ligne pour ligne
//  (test/final_deck_check.sh le vérifie : les deux fichiers sans commentaires
//  sont identiques, et ils donnent les mêmes parties). La page qui l'explique :
//  doc/deck_ai.html. Les règles des cartes, pour le joueur :
//  app/assets/cards/cartes.json ; la campagne de mesure : tmp/deck/cluster/.
//
//  Chaque joueur choisit des cartes avant la partie ; une carte se joue une
//  fois, à n'importe quel tour, à la place du coup ordinaire ou avec lui. Le
//  programme les fait jouer par une IA alpha-bêta et mesure ce qu'une carte,
//  ou un paquet, rapporte contre un autre.
//
//  Plan de ce fichier :
//    1. les cartes        numéros, noms, catégories, contres et Blindages
//    2. les cases         tables de voisinage, Raw (les bitboards d'une position)
//    3. l'état            St : la position et tout ce que les cartes y ajoutent
//    4. les objectifs     atteints, points, progrès (le guide de l'IA)
//    5. l'évaluation      position_value, stat, hand_value (la réserve)
//    6. les actions       Gen : le coup ordinaire et l'effet de chaque carte
//    7. children          toutes les actions du camp au trait
//    8. l'IA              AI : alpha-bêta, mains cachées
//    9. les parties       deal, play_game
//   10. les mesures       duel (gain, victoires), main : les modes et options
//
//  Compilé contre les sources du moteur (game/, player/heuristic.cpp,
//  nnue/nnue_persp.cpp), qu'il ne modifie pas.
// =============================================================================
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
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

// ── 1. Les cartes ─────────────────────────────────────────────────────────────
// Une main : un bit par carte. Il y a plus de 64 cartes, d'où 128 bits ;
// hctz donne le plus petit numéro de la main, hpop le nombre de cartes.
using Hand = unsigned __int128;
inline Hand hbit(int c) { return Hand(1) << c; }
inline int hctz(Hand h) { uint64_t lo = uint64_t(h); return lo ? std::countr_zero(lo) : 64 + std::countr_zero(uint64_t(h >> 64)); }
inline int hpop(Hand h) { return std::popcount(uint64_t(h)) + std::popcount(uint64_t(h >> 64)); }

// Les numéros des cartes, dans l'ordre de leur création (les mêmes que dans
// app/assets/cards/cartes.json et que les options --cards, --a, --b).
enum Card : uint8_t {
    NONE = 0,
    SAUT_LIBRE, CAVALIER, FRANCHISSEMENT, ANTIPODES, FORAGE, DOUBLE_PAS,
    SILLAGE, FLANC, ECLIPSE, METEORES, CAGE,
    SOURCE, ECLUSE, GLISSEMENT, PONT,
    PERMUTATION, REFOULEMENT, ASPIRATION,
    GIVRE,
    RICOCHET1, RICOCHET2, BOUCLIER1, BOUCLIER2, TELEPORT1, TELEPORT2,
    MACHINE2, MACHINE4, ANNULATION, ZUGZWANG1, ZUGZWANG0,
    // Nouvelles cartes (31 à 46)
    ECLAT, PASSERELLE, DECALAGE, SAUT_AXE, ENTRAVE, CLOISON,
    EMPREINTE, OUVERTURE, CHOC, LEVITATION,
    RIPOSTE, CONTRE_TERRAIN, SANCTION,
    TEMPO, SOMMATION, SABLIER,
    // proposées par Astra (47 à 56)
    TRAVERSEE, PUITS, IMPACT, NASSE, TAQUIN, GALERIE, REPARATION, ATTENTE_PARITE, ATTENTE2, ACCELERATION,
    // Embargo (57 à 61), restrictions de déplacement (62 à 66), Abnégation (67 à 69)
    EMBARGO4_PTS, EMBARGO4_CARTE, EMBARGO4_TOUR, EMBARGO2_PTS, EMBARGO6_PTS,
    TOUR_ADV, FOU_ADV, TOUR_TOUS, FOU_TOUS, LENTEUR,
    ABNEGATION2, ABNEGATION3, ABNEGATION_TOUT,
    // Objectifs (70 à 77) : les permanents sont actifs dès le début, les déclarés se jouent
    ALIGN_PERM, ALIGN_DECL, GEOLIER_PERM, GEOLIER_DECL, DERNIER_MOT, TERRITOIRE_PERM, TERRITOIRE_DECL, CIBLES,
    // Roi (78 à 81) : une pièce adverse à 1-2 ou 3+ voisines libres, 3 ou 5 tours ;
    // Zone interdite (82 à 85) : 2 ou 3 cases, 3 ou 5 tours
    ROI_PROCHE3, ROI_PROCHE5, ROI_LOIN3, ROI_LOIN5,
    ZONE2_3, ZONE2_5, ZONE3_3, ZONE3_5,
    // Fraternité (86 à 88, objectifs permanents) : 2, 3 ou 4 de nos pièces qui se touchent
    FRAT2, FRAT3, FRAT4,
    // Cadrans (89 à 92) : deux quarts du plateau seulement actifs, pour les deux camps ou l'adversaire, 3 ou 5 tours
    CADRANS_TOUS3, CADRANS_TOUS5, CADRANS_ADV3, CADRANS_ADV5,
    // Joker (93, 94) : joué comme une carte du paquet adverse (ou de sa main seulement)
    JOKER_PAQUET, JOKER_MAIN,
    // Échange (95, 96) : on fait glisser une pièce adverse, puis l'adversaire une des nôtres ;
    // le point au camp de la pièce, ou au camp qui joue
    ECHANGE_PROPRIO, ECHANGE_JOUEUR,
    // Contres par catégorie (97 à 102)
    RAPPEL, MACON, EBOULEMENT, ANCRAGE, LIBERATION, SABOTAGE,
    // Blindage (103 à 109, gardé en main) : le premier contre joué contre nous échoue (tout contre,
    // ou seulement celui d'une catégorie : Rappel, Maçon, Éboulement, Ancrage, Libération, Sabotage)
    BLINDAGE, BLINDAGE_DEPL, BLINDAGE_BLOC, BLINDAGE_TROUS, BLINDAGE_PIECES, BLINDAGE_EFFETS, BLINDAGE_OBJ,
    // Rempart (110, 111) : une glissade de 2 à 3 ou 4 cases, les cases traversées deviennent des
    // trous, +1 point chacune ; Bélier (112, 113) : une pièce adverse voisine de l'arrivée poussée
    // jusqu'à la dernière case libre, la case qu'elle quitte libre ou un trou
    REMPART3, REMPART4, BELIER, BELIER_TROU,
    // Percée (114) : à la place de la glissade, une pièce va en ligne à travers trous et cases
    // libres (au moins un trou), jusqu'à une pièce ou au bord ; les trous traversés et l'arrivée
    // redeviennent libres. Explosion (115) : avant le coup, les trous autour d'une de nos pièces
    // sans pièce autour redeviennent libres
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
// L'objectif d'une carte permanente (actif dès le début, jamais joué), 0 sinon.
// Ces cartes quittent la main à la donne (deal) : l'IA n'a jamais à décider
// quand les jouer, et la phase tp ne leur cherche pas de profil.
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

// La catégorie d'une carte, pour les contres Rappel (les déplacements spéciaux) et
// Ancrage (les cartes qui déplacent nos pièces) ; Maçon et Éboulement regardent les
// cases que la carte a changées.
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

// Les contres : les cartes jouées contre une carte ou un effet de l'adversaire.
bool is_counter(int c) {
    return c == ANNULATION || c == RIPOSTE || c == CONTRE_TERRAIN || c == SANCTION || c == REPARATION
        || (c >= RAPPEL && c <= SABOTAGE);
}
// Le Blindage de `hand` qui arrête le contre c (celui de sa catégorie d'abord), 0 sinon.
int blindage_for(int c, Hand hand) {
    if (!is_counter(c)) return 0;
    if (c >= RAPPEL && c <= SABOTAGE && (hand & hbit(BLINDAGE_DEPL + (c - RAPPEL)))) return BLINDAGE_DEPL + (c - RAPPEL);
    return (hand & hbit(BLINDAGE)) ? BLINDAGE : 0;
}

// ── 2. Les cases ─────────────────────────────────────────────────────────────
// Case = rang × 8 + colonne (a1 = 0, h8 = 63) ; DF, DR : les 8 directions (est,
// nord-est, nord, …). AROUND8 : les 8 voisines d'une case, AROUND_R2 : les cases
// à distance 2 au plus.
constexpr uint64_t bit(int sq) { return uint64_t(1) << sq; }
inline int fl(int sq) { return sq & 7; }
inline int rk(int sq) { return sq >> 3; }
inline bool on(int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; }
inline int sqr(int f, int r) { return r * 8 + f; }
const int DF[8] = {1, 1, 0, -1, -1, -1, 0, 1}, DR[8] = {0, 1, 1, 1, 0, -1, -1, -1};
uint64_t AROUND8[64], AROUND_R2[64];
std::string sqname(int sq) { return std::string(1, char('a' + fl(sq))) + char('1' + rk(sq)); }

// Les bitboards d'une position (pièces, trous, scores, demi-coups), pour la modifier
// librement puis la remettre dans un Yolah (set_state). Les effets des cartes se
// calculent sur un Raw : le moteur ne sait faire que des glissades.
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
    // une pièce de `side` de a à b, a devient un trou (ni point ni demi-coup)
    void slide(int side, int a, int b) { pc[side] ^= bit(a) | bit(b); hole |= bit(a); }
};

// ── 3. L'état d'une partie avec cartes ──────────────────────────────────────
// La position du moteur (p) et tout ce que les cartes y ajoutent : les mains, les
// effets en cours (gel, bouclier, embargo, restrictions, zones, cadrans, chasse
// du Roi), les objectifs. Copié à chaque action : l'IA garde chaque enfant en
// entier, sans « défaire » un coup.
struct St {
    Yolah p;
    Hand hand[2] = {0, 0};       // les cartes pas encore jouées (bit = numéro)
    Hand played[2] = {0, 0};     // les cartes déjà jouées, vues de l'adversaire (Joker)
    uint8_t rest[2] = {0, 0};    // après une carte, le tour suivant du camp est ordinaire
    uint8_t frozen = 0;          // un bit par camp : Givre / Riposte, le camp passe son prochain tour
    uint8_t shield_vs = 2;       // Bouclier : le camp qui ne peut pas entrer dans `shield` à son prochain tour
    uint64_t shield = 0;
    uint8_t forced_vs = 2;       // Sommation : le camp obligé de bouger `forced_sq` à son prochain tour
    uint8_t forced_sq = 64;
    uint8_t lastcard[2] = {0, 0};// la dernière action du camp était une carte (Annulation, Riposte, Contre-terrain, Sanction)
    uint8_t lastid[2] = {0, 0};  // cette carte (pour un Joker : la carte copiée)
    uint8_t passes = 0;          // les passes consécutives qui comptent pour la fin de la partie
    uint8_t used[2] = {0, 0};    // les cartes jouées (statistiques)
    // Embargo contre un camp : ses tours restants, la pénalité (0 : 2 points à l'autre camp,
    // 1 : pas de carte, 2 : le tour après une carte est perdu).
    uint8_t emb_turns[2] = {0, 0}, emb_kind[2] = {0, 0};
    // Restriction des glissades d'un camp : directions permises (bit d), longueur maximale, tours restants.
    uint8_t dirs[2] = {255, 255}, maxlen[2] = {7, 7}, restr_turns[2] = {0, 0};
    // Objectifs (bits Obj) actifs et atteints ; Cibles : les cibles et celles atteintes.
    uint8_t obj[2] = {0, 0}, obj_done[2] = {0, 0};
    uint64_t targets[2] = {0, 0}, reached[2] = {0, 0};
    int8_t last_actor = -1;      // le camp de la dernière action qui n'était pas un passe (Dernier mot)
    uint8_t group[2] = {0, 0};   // Fraternité : le plus grand groupe de pièces qui se touchent après la dernière action
    // Roi d'un camp : la pièce adverse chassée (sa case, suivie quand elle bouge), les tours
    // restants de l'adversaire ; enfermée à temps, le camp gagne la partie.
    uint8_t king[2] = {64, 64}, king_turns[2] = {0, 0};
    int8_t hunt_won = -1;
    // Zone interdite contre un camp : les cases où il ne peut ni s'arrêter ni passer, tours restants.
    uint64_t zone[2] = {0, 0};
    uint8_t zone_turns[2] = {0, 0};
    // Cadrans contre un camp : les cases des quarts inactifs (ses pièces n'y bougent pas, ses
    // glissades n'y passent pas), tours restants.
    uint64_t off[2] = {0, 0};
    uint8_t off_turns[2] = {0, 0};
    // Échange : le camp dont le prochain tour est la glissade d'une pièce adverse (2 : aucun) ;
    // le point va au camp de la pièce (swap_owner) ou au camp qui joue.
    uint8_t swap_vs = 2, swap_owner = 0;
    uint8_t perm[2] = {0, 0};    // les objectifs permanents (bits Obj), invisibles pour l'adversaire tant qu'ils ne sont pas atteints
    // Mains cachées (--hidden 1) : dans une recherche, le camp dont le chercheur ne voit pas la
    // main (2 : aucun). Ce camp n'y joue aucune carte, ses Blindages et ses objectifs
    // permanents y sont inconnus : l'IA ne joue que sur ce qu'un joueur saurait.
    uint8_t blind = 2;
};

// Une action et l'état qui en résulte.
struct Child {
    St s;
    uint8_t card = NONE;
    int8_t a = -1, b = -1, x = -1, y = -1;   // pour l'affichage
    uint8_t copy = NONE;                     // Joker : la carte copiée
    bool failed = false;                     // un contre arrêté par un Blindage
};

// Les réglages de l'IA et de la mesure (les options de main). Aucun ne change les
// règles du jeu : une carte se joue à n'importe quel tour, et choisir le moment est
// l'affaire du joueur. Le seuil et la réserve disent seulement quand l'IA ose jouer.
struct Rules {
    int threshold = 64;   // l'IA ne joue de cartes que s'il reste au plus ce nombre de cases libres (64 : toujours)
    int reserve = 500;    // ce que vaut pour l'IA une carte encore en main (1000 = un point)
    // La valeur de la carte c en main, carte par carte (--profile) : max(0, r0 + pente ×
    // (libres − 20) / 36), r0 = reserve et pente = 0 sauf indication. Une pente positive
    // fait garder la carte pour la fin : elle vaut plus tôt dans la partie, moins vers la fin.
    int r0[NB_CARDS], slope[NB_CARDS];
    bool profiled = false;
    int card_plies = 2;   // l'IA ne cherche les cartes que dans les premiers demi-coups de sa recherche
    int bonus = 2;        // les points d'un objectif atteint
    int eval = 0;         // 0 : l'heuristique du minimax, 1 : le réseau du joueur dev
    int hidden = 0;       // 1 : chaque camp cherche sans voir la main adverse
};
Rules RULES;

int free_count(const St& s) { return std::popcount(s.p.free_squares()); }

// Les cases d'une glissade de a (exclue) à b (incluse) ; 0 si b n'est pas sur une ligne de a.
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

// ── 4. Les objectifs ─────────────────────────────────────────────────────────
// Atteints après une action de leur camp, ils donnent aussitôt RULES.bonus points
// (Dernier mot : en fin de partie, au camp de la dernière action). Fraternité :
// atteint quand une action de son camp forme un groupe de 2, 3 ou 4 pièces qui se
// touchent (le groupe du début ne compte pas) ; 1, 2 ou 3 points.
enum Obj : uint8_t { O_ALIGN = 1, O_GEOLIER = 2, O_DERNIER = 4, O_TERRITOIRE = 8, O_CIBLES = 16,
                     O_FRAT2 = 32, O_FRAT3 = 64, O_FRAT4 = 128 };
int obj_bonus(int o) { return o == O_FRAT2 ? 1 : o == O_FRAT3 ? 2 : o == O_FRAT4 ? 3 : RULES.bonus; }
int frat_size(int o) { return o == O_FRAT2 ? 2 : o == O_FRAT3 ? 3 : 4; }
constexpr int TERRITORY = 8;   // Territoire : une région d'au moins ce nombre de cases libres

// Le plus de pièces de `pc` sur une même rangée, colonne ou diagonale.
int most_aligned(uint64_t pc) {
    int rank[8] = {}, file[8] = {}, diag[15] = {}, anti[15] = {}, best = 0;
    for (uint64_t b = pc; b; b &= b - 1) {
        int q = std::countr_zero(b), f = fl(q), r = rk(q);
        best = std::max({best, ++rank[r], ++file[f], ++diag[f - r + 7], ++anti[f + r]});
    }
    return best;
}
// Le moins de voisines libres d'une pièce de `pc`.
int fewest_liberties(uint64_t pc, uint64_t free) {
    int m = 9;
    for (uint64_t b = pc; b; b &= b - 1) m = std::min(m, std::popcount(AROUND8[std::countr_zero(b)] & free));
    return m;
}
// Le plus grand groupe de pièces de `pc` connexes (8 voisines).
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
// La plus grande région (cases libres 8-connexes) voisine de `own` et d'aucune pièce de `other`.
int largest_own_region(uint64_t own, uint64_t other, uint64_t free) {
    int best = 0;
    uint64_t left = free;
    while (left) {
        uint64_t reg = left & -left, grow;
        do {
            grow = reg;
            uint64_t n = 0;
            for (uint64_t b = reg; b; b &= b - 1) n |= AROUND8[std::countr_zero(b)];
            reg |= n & free;
        } while (reg != grow);
        left &= ~reg;
        uint64_t border = 0;
        for (uint64_t b = reg; b; b &= b - 1) border |= AROUND8[std::countr_zero(b)];
        if ((border & own) && !(border & other)) best = std::max(best, std::popcount(reg));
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
// Les objectifs de `side` atteints par son action : leurs points tout de suite.
void check_objectives(St& c, int side) {
    c.reached[side] |= c.p.bitboard(uint8_t(side)) & c.targets[side];
    for (int o = 1; o < 256; o <<= 1) {
        if (!(c.obj[side] & o) || (c.obj_done[side] & o) || o == O_DERNIER) continue;
        if (c.blind == side && (c.perm[side] & o)) continue;   // inconnu du camp qui cherche : pas de points dans sa recherche
        if (!reached(c, side, uint8_t(o))) continue;
        c.obj_done[side] |= uint8_t(o);
        Raw r(c.p);
        r.sc[side] += uint16_t(obj_bonus(o));
        r.put(c.p);
    }
}
// Fraternité : les groupes après une action, la référence pour la suivante.
void note_groups(St& c) {
    for (int t = 0; t < 2; t++) c.group[t] = uint8_t(largest_group(c.p.bitboard(uint8_t(t))));
}
// L'écart final pour `side`, avec Dernier mot et la victoire du Roi.
int final_diff(const St& s, int side) {
    int d = s.p.score(uint8_t(side));
    if (s.hunt_won >= 0) {   // Roi : le chasseur gagne, d'au moins un point
        int w = s.hunt_won == side ? 1 : -1;
        return w * std::max(1, w * d);
    }
    for (int t = 0; t < 2; t++)
        if ((s.obj[t] & O_DERNIER) && s.last_actor == t && !(s.blind == t && (s.perm[t] & O_DERNIER))) d += (t == side ? 1 : -1) * RULES.bonus;
    return d;
}
// Où en est `side` de ses objectifs pas encore atteints, en millièmes de point. Une
// recherche de 3 demi-coups ne voit un objectif que s'il est à 3 demi-coups : ce
// progrès la guide de plus loin (une pièce adverse à une liberté de l'enfermement,
// un groupe à une pièce près, une région presque assez grande, des cibles en vue).
int progress(const St& c, int side) {
    int hunt = 0;
    if (c.king_turns[side] && c.king[side] < 64) {   // Roi : moins la pièce chassée a de voisines libres, plus la victoire est proche
        int lib = std::popcount(AROUND8[c.king[side]] & c.p.free_squares());
        hunt = lib ? 4000 / lib : 0;
    }
    uint8_t todo = c.obj[side] & ~c.obj_done[side];
    if (c.blind == side) todo &= uint8_t(~c.perm[side]);
    if (!todo) return hunt;
    Raw r(c.p);
    uint64_t own = r.pc[side], other = r.pc[1 - side], fr = r.free();
    double p = 0;
    if (todo & O_GEOLIER) { int m = fewest_liberties(other, fr); p += m == 1 ? 0.5 : m == 2 ? 0.25 : 0; }
    for (int o : {O_FRAT2, O_FRAT3, O_FRAT4})
        if (todo & o) {   // un groupe à une pièce près, pas encore formé
            int g = largest_group(own);
            if (c.group[side] < frat_size(o) && g == frat_size(o) - 1) p += 0.3 * obj_bonus(o) / RULES.bonus;
        }
    if (todo & O_TERRITOIRE) p += 0.5 * std::min(0.9, largest_own_region(own, other, fr) / double(TERRITORY));
    if (todo & O_CIBLES) {
        uint64_t open = c.targets[side] & ~c.reached[side], att = 0, occ = r.occ();
        for (uint64_t b = own; b; b &= b - 1) att |= attacks_bb(Square(std::countr_zero(b)), occ);
        p += 0.5 * std::popcount(c.reached[side] & c.targets[side]) / 2.0 + 0.2 * std::popcount(open & att & fr);
    }
    return hunt + int(1000 * RULES.bonus * p);
}

// La comptabilité après une action de `side` : les effets qui expirent, les passes,
// les objectifs, la chasse du Roi.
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
    if (!pass) check_objectives(c, side);
    note_groups(c);
    // Roi : la pièce chassée de chaque chasseur, enfermée ou non
    for (int t = 0; t < 2 && c.hunt_won < 0; t++) {
        if (!c.king_turns[t]) continue;
        if (c.king[t] >= 64 || !(c.p.bitboard(uint8_t(1 - t)) & bit(c.king[t]))) { c.king_turns[t] = 0; continue; }
        if (!(AROUND8[c.king[t]] & c.p.free_squares())) c.hunt_won = int8_t(t);
        else if (side == 1 - t && --c.king_turns[t] == 0) c.king[t] = 64;
    }
}
// Roi : après un changement du plateau, les pièces chassées sont suivies (une seule pièce
// adverse a bougé : on la suit ; la chasse s'arrête si on ne la retrouve pas).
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

// ── 5. L'évaluation ──────────────────────────────────────────────────────────
// Hist : les états avant les actions de la partie et de la recherche (les contres
// regardent l'état d'avant la dernière action adverse).
using Hist = std::vector<St>;

// L'IA vient des joueurs du moteur, qui ignorent les cartes : sa valeur statique
// est celle d'une position sans carte (le réseau ou l'heuristique), plus le score,
// plus ce que valent les cartes encore en main, plus le progrès vers les objectifs.
//
// Le réseau de dev (--eval nnue) : sa valeur dans [-1, 1] pour le camp au trait, sans
// le score ; NET_SCALE millièmes de point par unité (une unité vaut 4 points).
std::unique_ptr<NNUE_Persp> NET;
constexpr int NET_SCALE = 4000;
thread_local int g_eval = 0;   // l'évaluation du camp qui cherche (0 heuristique, 1 réseau)
int position_value(const Yolah& y, int side) {
    if (g_eval == 1) {
        thread_local NNUE_Persp::Accumulator acc;
        NET->init(y, acc);
        float v = NET->value(acc, y);
        return int(NET_SCALE * (y.current_player() == side ? v : -v));
    }
    // L'heuristique liste les coups des deux camps dans la MoveList du moteur
    // (MAX_NB_MOVES = 75) ; une carte peut en créer plus (des pièces au centre encore
    // vide, tôt dans la partie) : alors la mobilité seule, 0,1 point par coup d'écart.
    Raw r(y);
    uint64_t occ = r.occ(), fr = r.free();
    int mob[2] = {0, 0};
    for (int t = 0; t < 2; t++)
        for (uint64_t b = r.pc[t]; b; b &= b - 1) mob[t] += std::popcount(attacks_bb(Square(std::countr_zero(b)), occ) & fr);
    if (std::max(mob[0], mob[1]) >= Yolah::MAX_NB_MOVES) return 100 * (mob[side] - mob[1 - side]);
    return heuristic::evaluation(uint8_t(side), y);
}
// La valeur statique pour `side` : la position plus le score (un point = 1000).
inline int stat(const Yolah& y, int side) {
    return position_value(y, side) + 1000 * y.score(uint8_t(side));
}
// Ce que valent pour l'IA les cartes en main du camp t (la « réserve »). Sans elle,
// une carte en main ne vaudrait rien et l'IA la jouerait au premier coup où elle
// rapporte un peu ; avec elle, elle ne la joue que si l'effet vaut plus que la carte
// gardée. Le profil d'une carte fait baisser cette valeur au fil de la partie : la
// carte part au bon moment. Une main que le chercheur ne voit pas compte
// RULES.reserve par carte.
int hand_value(const St& s, int t) {
    if (!RULES.profiled || s.blind == t) return RULES.reserve * hpop(s.hand[t]);
    int f = free_count(s), v = 0;
    for (Hand h = s.hand[t]; h; h &= h - 1) {
        int c = hctz(h);
        v += std::max(0, RULES.r0[c] + RULES.slope[c] * (f - 20) / 36);
    }
    return v;
}
// La valeur statique d'un état pour `side` : position, score, réserve et progrès,
// les siens moins ceux de l'adversaire.
inline int stat(const St& s, int side) {
    return stat(s.p, side) + hand_value(s, side) - hand_value(s, 1 - side)
         + progress(s, side) - progress(s, 1 - side);
}

// ── 6. Les actions ───────────────────────────────────────────────────────────
// Gen engendre les enfants d'un état : le coup ordinaire (normal) et, pour chaque
// carte de la main, ses actions (card). Une carte peut avoir des milliers d'actions
// (Météores : toute paire de cases libres) ; l'IA ne les cherche pas toutes :
//   - KE : avant le coup, les KE meilleurs effets (valeur statique) sont gardés,
//     chacun suivi de toutes les glissades ;
//   - KC : de toutes les actions d'une carte, les KC meilleures sont gardées.
// Le chercheur voit ainsi les meilleures façons de jouer chaque carte, sans que
// les cartes riches en actions n'écrasent la recherche (KC = 30, KE = 24 donnent les
// mêmes gains, mesuré).
struct Gen {
    const St& s;
    const Hist& h;
    int side, opp;
    std::vector<Child>& out;
    uint64_t forbid;   // le bouclier, la Zone interdite et les Cadrans contre ce camp
    uint64_t off;      // Cadrans : les cases inactives, où les pièces de ce camp ne bougent pas
    int KE = 8, KC = 10;

    Gen(const St& s_, const Hist& h_, std::vector<Child>& o) : s(s_), h(h_), out(o) {
        side = s.p.current_player(); opp = 1 - side;
        off = s.off_turns[side] ? s.off[side] : 0;
        forbid = (s.shield_vs == side ? s.shield : 0) | (s.zone_turns[side] ? s.zone[side] : 0) | off;
    }
    bool blocked(uint64_t touched) const { return touched & forbid; }

    // Un enfant à partir d'une position brute : `pts` points pour side, un demi-coup ;
    // la carte quitte la main, l'Embargo s'applique.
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
        return c;
    }
    // Sommation : la case forcée si elle est active et peut encore bouger dans r, -1 sinon.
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
    // Chaque glissade ordinaire dans r (bouclier, Sommation, restrictions respectés) : fn(a, b, dir).
    template <class F> void slides(const Raw& r, F fn) {
        uint64_t occ = r.occ();
        int fs = active_forced(r);
        uint64_t pcs = (fs >= 0) ? bit(fs) : r.pc[side];
        for (uint64_t bb = pcs & ~off; bb; bb &= bb - 1) {
            int a = std::countr_zero(bb);
            for (int d = 0; d < 8; d++) {
                if (!(s.dirs[side] >> d & 1)) continue;   // une restriction de déplacement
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
    // Échange : chaque glissade d'une pièce de `owner` (pas le camp au trait), le point au
    // camp de la pièce ou au camp qui joue ; fn(enfant).
    template <class F> void enemy_slides(int owner, bool to_owner, uint8_t card, F fn) {
        Raw r(s.p);
        uint64_t occ = r.occ();
        for (uint64_t bb = r.pc[owner]; bb; bb &= bb - 1) {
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
    // Les enfants d'une carte : les KC meilleurs gardés (valeur statique pour side).
    void keep_best(size_t from) {
        if (out.size() - from <= size_t(KC)) return;
        std::vector<std::pair<int, size_t>> v;
        for (size_t i = from; i < out.size(); i++) v.push_back({-stat(out[i].s, side), i});
        std::partial_sort(v.begin(), v.begin() + KC, v.end());
        std::vector<Child> kept;
        for (int i = 0; i < KC; i++) kept.push_back(out[v[i].second]);
        out.resize(from);
        out.insert(out.end(), kept.begin(), kept.end());
    }
    // Une carte jouée avant le coup : des effets (positions brutes, même camp au trait) dont
    // les KE meilleurs sont gardés, chacun suivi de chaque glissade ordinaire.
    void before_move(uint8_t card, std::vector<std::pair<Raw, std::array<int8_t, 2>>>& eff) {
        if (eff.empty()) return;
        if (int(eff.size()) > KE) {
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
    // Une glissade suivie d'un effet sur la position brute (après la glissade) : fn(q, a, b, d) ajoute les enfants.
    template <class F> void with_slide(F fn) {
        Raw r(s.p);
        slides(r, [&](int a, int b, int d) { Raw q = r; q.slide(side, a, b); fn(q, a, b, d); });
    }
    // Un déplacement à la place de la glissade : une pièce de a à b (b libre), cases touchées vérifiées.
    void jump(uint8_t card, const Raw& r, int a, int b, uint64_t touched, int pts = 1, int x = -1) {
        int fs = active_forced(r);
        if (fs >= 0 && a != fs) return;
        if (blocked(touched | bit(b)) || (off & bit(a))) return;
        Raw q = r; q.slide(side, a, b);
        out.push_back(make(q, card, pts, a, b, x));
    }

    // Les actions de la carte c. Les règles de chaque carte, pour le joueur :
    // app/assets/cards/cartes.json ; ici leur traduction en positions.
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
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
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
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                if (fs >= 0 && a != fs) continue;
                for (uint64_t t1 = AROUND8[a] & fr; t1; t1 &= t1 - 1) {
                    int x = std::countr_zero(t1);
                    for (uint64_t t2 = AROUND8[x] & fr & ~bit(x); t2; t2 &= t2 - 1) {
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
                            if ((fo && ko) || bounces == maxb) break;   // un coin : pas de rebond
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
            if (forbid) break;   // sous un bouclier : pas de retour en arrière (la zone ne tiendrait pas)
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
        // ─── Nouvelles cartes (31 à 46) ─────────────────────────────────────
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
            // rouvre un trou orthogonalement voisin d'une de nos pièces, puis la glissade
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
            // après la glissade A→B : un trou (déjà là) voisin de B redevient libre,
            // et une case libre voisine de B devient un trou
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
            // à la place du coup : un saut de 2 ou 3 cases en ligne droite orthogonale (par-dessus tout)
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
            // avant le coup : une pièce adverse à 3 libertés ou plus, deux de ses cases libres fermées
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            for (uint64_t bb = r.pc[opp]; bb; bb &= bb - 1) {
                int e = std::countr_zero(bb);
                uint64_t lib_all = AROUND8[e] & fr;
                if (std::popcount(lib_all) < 3) continue;
                uint64_t lib = lib_all & ~forbid;
                if (std::popcount(lib) < 2) continue;
                for (uint64_t t1 = lib; t1; t1 &= t1 - 1)
                    for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                        int x = std::countr_zero(t1), y = std::countr_zero(t2);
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
                for (int d : {0, 2}) { // est et nord : chaque paire orthogonale comptée une fois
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
            // après la glissade A→B : une case libre voisine de l'arrivée B fermée
            with_slide([&](Raw& q, int a, int b, int) {
                for (uint64_t t = AROUND8[b] & q.free() & ~forbid; t; t &= t - 1) {
                    int x = std::countr_zero(t);
                    Raw z = q; z.hole |= bit(x);
                    out.push_back(make(z, c, 1, a, b, x));
                }
            });
            break;
        case OUVERTURE:
            // après la glissade A→B : un trou (déjà là avant le tour) voisin de B rouvert
            with_slide([&](Raw& q, int a, int b, int) {
                for (uint64_t t = AROUND8[b] & r.hole & ~forbid; t; t &= t - 1) {
                    int x = std::countr_zero(t);
                    Raw z = q; z.hole &= ~bit(x);
                    out.push_back(make(z, c, 1, a, b, x));
                }
            });
            break;
        case CHOC:
            // après la glissade A→B : une pièce adverse voisine de B repoussée sur une case libre voisine d'elle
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
            // seulement si l'adversaire vient de jouer une carte : la glissade et 3 points de plus
            // (4 en tout), ou 3 points sur place sans glissade possible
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
        // ── cartes proposées par Astra ──
        case TRAVERSEE:   // à la place du coup : vers une case libre de la même rangée
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                for (uint64_t t = fr & (255ULL << (8 * rk(a))); t; t &= t - 1) jump(c, r, a, std::countr_zero(t), 0);
            }
            break;
        case PUITS: case IMPACT: case NASSE: case TAQUIN: case REPARATION: {
            // avant le coup : Puits ouvre un trou voisin d'une de nos pièces, Impact ferme une case
            // libre voisine d'une d'elles, Nasse ferme les 1 ou 2 dernières voisines libres d'une
            // pièce adverse, Taquin déplace un trou vers une case libre voisine (toutes deux voisines
            // de nos pièces), Réparation (après une carte adverse) rouvre un trou fait par cette carte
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
        case GALERIE:   // après la glissade : les deux trous B + D et B + 2D rouverts
            with_slide([&](Raw& q, int a, int b, int d) {
                int x = ahead(b, d, 1), y = ahead(b, d, 2);
                if (x < 0 || y < 0) return;
                uint64_t m = bit(x) | bit(y);
                if ((m & r.hole) != m || blocked(m)) return;
                Raw z = q; z.hole ^= m;
                out.push_back(make(z, c, 1, a, b, x, y));
            });
            break;
        case ATTENTE_PARITE:   // à la place du coup, avec un nombre impair de cases libres : rien, 1 point
            if (std::popcount(fr) % 2 && active_forced(r) < 0) out.push_back(make(r, c, 1));
            break;
        case ATTENTE2:   // à la place du coup : rien, 2 points
            if (active_forced(r) < 0) out.push_back(make(r, c, 2));
            break;
        case ACCELERATION:   // avec un nombre pair de cases libres : la glissade rapporte 2 points
            if (std::popcount(fr) % 2 == 0)
                with_slide([&](Raw& q, int a, int b, int) { out.push_back(make(q, c, 2, a, b)); });
            break;
        // ── Embargo : la glissade, puis une pénalité si l'adversaire joue une carte à ses prochains tours ──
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
        // ── restrictions de déplacement : la glissade, puis N tours de glissades restreintes ──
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
        // ── Abnégation : une de nos pièces donne k voisines libres (fermées) contre k trous voisins
        // de nos autres pièces (rouverts), puis la glissade ; cases choisies par leur valeur ──
        case ABNEGATION2: case ABNEGATION3: case ABNEGATION_TOUT: {
            int kmax = c == ABNEGATION2 ? 2 : c == ABNEGATION3 ? 3 : 8;
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            Yolah y;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int pce = std::countr_zero(bb);
                uint64_t others = 0;
                for (uint64_t o = r.pc[side] & ~bit(pce); o; o &= o - 1) others |= AROUND8[std::countr_zero(o)];
                uint64_t give = AROUND8[pce] & fr & ~forbid, take = others & r.hole & ~AROUND8[pce] & ~forbid;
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
        // ── objectifs déclarés : la glissade, puis l'objectif est actif ──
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
            // deux cases libres pour cibles (parmi celles que nos pièces atteignent en une
            // glissade, les plus ouvertes d'abord), puis la glissade ; atteint quand une de nos
            // pièces s'est arrêtée sur chacune
            uint64_t att = 0;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) att |= attacks_bb(Square(std::countr_zero(bb)), occ);
            att &= fr & ~forbid;
            std::vector<std::pair<int, uint64_t>> pairs;
            for (uint64_t t1 = att; t1; t1 &= t1 - 1)
                for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                    int x = std::countr_zero(t1), y2 = std::countr_zero(t2);
                    pairs.push_back({-(std::popcount(AROUND8[x] & fr) + std::popcount(AROUND8[y2] & fr)), bit(x) | bit(y2)});
                }
            std::sort(pairs.begin(), pairs.end());
            if (int(pairs.size()) > KE) pairs.resize(KE);
            for (auto& [v, tg] : pairs)
                with_slide([&](Raw& q, int a, int b, int) {
                    Child ch = make(q, c, 1, a, b, std::countr_zero(tg), 63 - std::countl_zero(tg));
                    ch.s.obj[side] |= O_CIBLES;
                    ch.s.targets[side] = tg;
                    ch.s.reached[side] = 0;
                    check_objectives(ch.s, side);
                    out.push_back(ch);
                });
            break;
        }
        // ── Roi : la glissade, puis une pièce adverse est chassée ──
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
        // ── Zone interdite : Y cases libres où l'adversaire ne peut ni s'arrêter ni passer, puis la glissade ──
        case ZONE2_3: case ZONE2_5: case ZONE3_3: case ZONE3_5: {
            int y = c == ZONE2_3 || c == ZONE2_5 ? 2 : 3;
            int turns = c == ZONE2_3 || c == ZONE3_3 ? 3 : 5;
            // les cases que l'adversaire atteint en une glissade, classées par notre valeur une fois
            // fermées ; les zones formées avec les 6 meilleures
            uint64_t att = 0;
            for (uint64_t bb = r.pc[opp]; bb; bb &= bb - 1) att |= attacks_bb(Square(std::countr_zero(bb)), occ);
            att &= fr & ~forbid;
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
            if (int(zones.size()) > KE) zones.resize(KE);
            for (auto& [v, z] : zones)
                with_slide([&](Raw& q, int a, int b, int) {
                    if (q.pc[side] & z) return;   // notre pièce s'y est arrêtée : ce n'est plus une case libre
                    Child ch = make(q, c, 1, a, b, std::countr_zero(z), 63 - std::countl_zero(z));
                    ch.s.zone[opp] = z;
                    ch.s.zone_turns[opp] = uint8_t(turns);
                    out.push_back(ch);
                });
            break;
        }
        // ── Joker : les actions d'une carte adverse, le Joker quitte notre main ──
        case JOKER_PAQUET: case JOKER_MAIN: {
            // Joker (paquet) : une carte que l'adversaire a déjà jouée ; (main) : une carte de sa main
            Hand pool = (c == JOKER_PAQUET ? s.played[opp] : s.hand[opp]) & ~(hbit(JOKER_PAQUET) | hbit(JOKER_MAIN));
            for (Hand hh = pool; hh; hh &= hh - 1) {
                int c2 = hctz(hh);
                if (permanent_objective(c2)) continue;   // pas une carte qui se joue
                size_t i0 = out.size();
                card(uint8_t(c2));
                for (size_t i = i0; i < out.size(); i++) {
                    out[i].s.hand[side] &= ~hbit(c);
                    if (s.hand[side] & hbit(c2)) out[i].s.hand[side] |= hbit(c2);   // notre propre exemplaire reste
                    out[i].s.played[side] = s.played[side] | hbit(c);
                    out[i].card = c;
                    out[i].copy = uint8_t(c2);
                    out[i].s.lastid[side] = uint8_t(c2);
                }
            }
            break;
        }
        // ── Échange : la glissade d'une pièce adverse, au prochain tour adverse celle d'une des nôtres ──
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
        // ── contres par catégorie : après une carte adverse (Libération : un effet contre nous) ──
        case RAPPEL: case MACON: case EBOULEMENT: case ANCRAGE: {
            if (!s.lastcard[opp] || h.empty()) break;
            const Raw prev(h.back().p);   // avant la dernière action adverse
            uint64_t gone = prev.pc[opp] & ~r.pc[opp], came = r.pc[opp] & ~prev.pc[opp];
            std::vector<std::pair<Raw, std::array<int8_t, 2>>> eff;
            if (c == RAPPEL) {
                // la pièce adverse revient sur sa case (libre à nouveau), son arrivée devient un trou ; +1 point
                if (category(s.lastid[opp]) != CAT_MOVE || std::popcount(gone) != 1 || std::popcount(came) != 1) break;
                if (blocked(gone | came)) break;
                Raw q = r;
                q.pc[opp] = (q.pc[opp] & ~came) | gone;
                q.hole = (q.hole & ~gone) | came;
                q.sc[side]++;
                eff.push_back({q, {int8_t(std::countr_zero(gone)), -1}});
            } else if (c == MACON) {
                // les cases que la carte a fermées (pas le départ de la glissade) rouvertes,
                // puis une case libre voisine d'une pièce adverse fermée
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
                // les trous que la carte a rouverts (et encore libres) refermés
                uint64_t opened = prev.hole & ~r.hole & r.free();
                if (!opened || blocked(opened)) break;
                Raw q = r; q.hole |= opened;
                eff.push_back({q, {int8_t(std::countr_zero(opened)), -1}});
            } else {
                // Ancrage : nos pièces reviennent où elles étaient (une pièce adverse qui s'y trouve va
                // sur la case que la nôtre quitte), ces cases libres à nouveau ; +1 point
                if (category(s.lastid[opp]) != CAT_PIECES) break;
                uint64_t was = prev.pc[side], now = r.pc[side];
                if (was == now) break;
                uint64_t back = was & ~now, left = now & ~was;
                if (std::popcount(back) != std::popcount(left) || blocked(back | left)) break;
                Raw q = r;
                uint64_t displaced = q.pc[opp] & back;   // Permutation : la pièce adverse sur notre case
                q.pc[side] = was;
                q.pc[opp] = (q.pc[opp] & ~displaced);
                if (displaced) {   // sur les cases que les nôtres quittent, dans l'ordre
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
            // tous les effets contre nous levés (Embargo, restrictions, Zone interdite, Cadrans,
            // Roi, Sommation, Bouclier), puis une glissade ordinaire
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
                ch.s.rest[side] = 1; ch.s.lastcard[side] = 1; ch.s.lastid[side] = c;
                out.push_back(ch);
            }
            break;
        }
        case SABOTAGE: {
            // un objectif adverse pas encore atteint est annulé, puis la glissade
            uint8_t todo = s.obj[opp] & ~s.obj_done[opp];
            if (s.blind == opp) todo &= uint8_t(~s.perm[opp]);   // ses objectifs permanents sont inconnus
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
        // ── Cadrans : la glissade, puis deux quarts seulement actifs ──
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
        default: break;   // Blindage : jamais joué
        }
        keep_best(from);
        // un Blindage adverse (si ce camp voit sa main) : le contre échoue
        if (out.size() > from && opp != s.blind)
            if (int bl = blindage_for(c, s.hand[opp])) { out.resize(from); out.push_back(failed(c, bl)); }
    }
    // Un contre arrêté par le Blindage bl : la carte est dépensée, rien d'autre ne se passe
    // (pas de point), le Blindage est dépensé.
    Child failed(uint8_t c, int bl) {
        Child ch = make(Raw(s.p), c, 0);
        ch.s.hand[opp] &= ~hbit(bl); ch.s.used[opp]++; ch.s.played[opp] |= hbit(bl);
        ch.s.lastcard[side] = 0;
        ch.failed = true;
        return ch;
    }
};

// ── 7. children : toutes les actions du camp au trait ────────────────────────
// `cards` : les cartes sont-elles cherchées (l'IA ne les cherche qu'aux premiers
// demi-coups, RULES.card_plies) ? Une carte n'est pas proposée au tour qui suit une
// carte du même camp (rest), sous un Embargo « pas de carte », au-dessus du seuil de
// l'IA, ni au camp dont la main est cachée.
void children(const St& s, const Hist& h, bool cards, std::vector<Child>& out) {
    out.clear();
    int side = s.p.current_player();
    if (s.frozen & (1 << side)) {   // Givre : un passe forcé, qui ne compte pas pour la fin
        Child c; c.s = s;
        c.s.frozen &= uint8_t(~(1 << side));
        c.s.p.play(Move::none());
        after_action(c.s, side, false, false, true);
        out.push_back(c);
        return;
    }
    Gen g(s, h, out);
    if (s.swap_vs == side) {   // Échange : la glissade d'une pièce adverse, pas de carte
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
    bool may = !s.rest[side] && free_count(s) <= RULES.threshold && !(s.emb_turns[side] && s.emb_kind[side] == 1);
    if (cards && may && side != s.blind)
        for (Hand hand = s.hand[side]; hand; hand &= hand - 1) g.card(uint8_t(hctz(hand)));
    if (!slides) {
        // Pas de glissade : un passe, même avec des cartes en main (elles sont facultatives).
        // Il compte pour la fin, sauf si le camp ne faisait qu'attendre son tour de repos.
        Child c; c.s = s;
        c.s.p.play(Move::none());
        // Ni le passe d'un camp dont les glissades sont restreintes pour un temps.
        bool counts = !((s.rest[side] || (s.emb_turns[side] && s.emb_kind[side] == 1)) && s.hand[side]) && !s.restr_turns[side] && !s.zone_turns[side] && !s.off_turns[side];
        after_action(c.s, side, false, counts, true);
        out.push_back(c);
    }
}
// La fin : deux passes qui comptent de suite, ou un Roi enfermé.
bool terminal(const St& s) { return s.passes >= 2 || s.hunt_won >= 0; }

// ── 8. L'IA ──────────────────────────────────────────────────────────────────
// Un alpha-bêta en negamax à profondeur fixe (3 ou 4 demi-coups), sans table ni
// approfondissement : simple, déterministe à graine égale, et assez rapide pour
// jouer des centaines de milliers de parties. Ses choix :
//   - les cartes ne sont cherchées qu'aux RULES.card_plies premiers demi-coups (au-delà,
//     seulement les glissades) : la recherche voit la réponse adverse à une carte ;
//   - aux nœuds de profondeur ≥ 2, les enfants sont triés par valeur statique ;
//   - une partie gagnée vaut 200 points de plus que son écart, pour préférer une
//     victoire courte à un gros score perdu.
// Elle n'a pas été conçue pour les cartes : elle peut jouer une carte trop tôt ou
// trop tard. D'où les mesures avec plusieurs profils de réserve (phase tp).
struct AI {
    int depth = 3;
    long nodes = 0;
    std::vector<std::vector<Child>> buf;
    Hist hist;

    int value(const St& s, int d, int alpha, int beta, int ply) {
        nodes++;
        int side = s.p.current_player();
        if (terminal(s)) {
            int diff = final_diff(s, side);
            return diff * 1000 + (diff > 0 ? 200000 : diff < 0 ? -200000 : 0);
        }
        if (d == 0) return stat(s, side);
        if (int(buf.size()) <= ply) buf.resize(ply + 1);
        auto& ch = buf[ply];
        children(s, hist, ply < RULES.card_plies, ch);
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
            St c = buf[ply][i].s;
            int v = -value(c, d - 1, -beta, -alpha, ply + 1);
            if (v > best) best = v;
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }
        hist.pop_back();
        return best;
    }
    // Mains cachées : la recherche ne voit pas la main adverse ; l'action choisie est
    // ensuite jouée dans la vraie partie (un contre peut y rencontrer un Blindage).
    Child choose(const St& real, const Hist& game, std::mt19937_64& rng) {
        int side = real.p.current_player();
        St s = real;
        if (RULES.hidden) s.blind = uint8_t(1 - side);
        Child c = search(s, game, rng);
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
    // La racine : chaque action avec une fenêtre (−∞, −alpha + 1) qui garde les ex æquo ;
    // parmi les meilleures, une au hasard (graine de la partie), pour que deux parties
    // de la même ouverture ne soient pas toujours la même.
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
            int v = -value(ch[i].s, depth - 1, -1000000, -alpha + 1, 1);
            if (v > best) { best = v; bests = {i}; }
            else if (v == best) bests.push_back(i);
            if (v > alpha) alpha = v;
        }
        return ch[bests[rng() % bests.size()]];
    }
};

// ── 9. Les parties ───────────────────────────────────────────────────────────
// Le résultat d'une partie : Noirs − Blancs, les cartes jouées de chaque camp, la durée.
struct Result { int diff; int used[2]; int plies; };

std::string describe(const Child& c) {
    std::string s = c.card ? std::string(CARD_NAME[c.card]) + (c.copy ? std::string(" = ") + CARD_NAME[c.copy] : "") + ": " : "";
    if (c.a >= 0) s += sqname(c.a) + "-" + sqname(c.b);
    if (c.x >= 0) s += " (" + sqname(c.x) + (c.y >= 0 ? "," + sqname(c.y) : "") + ")";
    if (c.a < 0 && !c.card) s += "passe";
    if (c.failed) s += "arrete par Blindage";
    return s;
}

// Les mains d'une partie : les objectifs permanents quittent la main et sont actifs aussitôt.
void deal(St& s, Hand hb, Hand hw) {
    s.hand[0] = hb; s.hand[1] = hw;
    for (int side = 0; side < 2; side++)
        for (Hand h = s.hand[side]; h; h &= h - 1)
            if (uint8_t o = permanent_objective(hctz(h))) { s.obj[side] |= o; s.perm[side] |= o; s.hand[side] &= ~hbit(hctz(h)); }
    note_groups(s);
}

// Une partie depuis une ouverture de `opening` demi-coups au hasard (sans carte), les
// mains des Noirs et des Blancs données après. ev : l'évaluation de chaque camp
// (-1 : RULES.eval). La graine fixe l'ouverture et les choix entre ex æquo : la même
// graine avec des mains différentes donne la même ouverture, d'où des comparaisons
// appariées.
Result play_game(Hand hb, Hand hw, uint64_t seed, int depth, int opening, bool verbose = false, int ev_b = -1, int ev_w = -1) {
    std::mt19937_64 rng(seed);
    St s;
    Yolah::MoveList ml;
    for (int i = 0; i < opening; i++) {
        s.p.moves(ml);
        s.p.play(ml[rng() % ml.size()]);
    }
    deal(s, hb, hw);
    AI ai; ai.depth = depth;
    int ev[2] = {ev_b < 0 ? RULES.eval : ev_b, ev_w < 0 ? RULES.eval : ev_w};
    Hist game;
    std::mt19937_64 tie(seed * 7 + 1);
    int n = 0;
    while (!terminal(s) && n < 200) {
        g_eval = ev[s.p.current_player()];
        Child c = ai.choose(s, game, tie);
        if (verbose) printf("%3d %s %s\n", s.p.nb_plies(), s.p.current_player() ? "B" : "N", describe(c).c_str());
        game.push_back(s);
        s = c.s;
        n++;
    }
    Result r;
    r.diff = final_diff(s, Yolah::BLACK);
    // « jouée » pour un objectif permanent : atteint
    r.used[0] = s.used[0] + std::popcount(s.obj_done[0]) + ((s.obj[0] & O_DERNIER) && s.last_actor == 0);
    r.used[1] = s.used[1] + std::popcount(s.obj_done[1]) + ((s.obj[1] & O_DERNIER) && s.last_actor == 1);
    r.plies = n;
    return r;
}

// ── 10. Les mesures ──────────────────────────────────────────────────────────
// Moyennes et intervalles à 95 % (1,96 écart-type de la moyenne) du gain et des
// victoires (un nul compte une demi-victoire), et la part des parties où la carte
// a servi.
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

std::string DUMP;   // --dump : un fichier où chaque ouverture d'un duel ajoute « graine gain victoire jouée »

// La main a contre la main b sur n ouvertures, chacune jouée dans les deux couleurs :
// l'avantage des Noirs et celui de l'ouverture s'annulent. gain = (score de a − score
// de b), moyenne des deux parties d'une ouverture. C'est la mesure de tout le
// deck builder : « solo » = une carte contre une main vide.
Stat duel(Hand a, Hand b, int n, uint64_t seed0, int depth, int opening) {
    std::vector<Result> rb(n), rw(n);
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; i++) {
        rb[i] = play_game(a, b, seed0 + i, depth, opening);
        rw[i] = play_game(b, a, seed0 + i, depth, opening);
    }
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
    // --profile "c:r0:pente,..." : la valeur de ces cartes en main, en points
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
    std::string net = sopt("--net", "../../models/nnue_persp_k8_them_g046_qat_ib4f_ref2u_az20_distill.quantized.txt");   // depuis tmp/deck
    if (RULES.eval || mode == "evalduel") NET = std::make_unique<NNUE_Persp>(net);
    omp_set_num_threads(int(opt("--threads", 8)));

    if (mode == "check") {
        // Des parties au hasard avec des mains au hasard : 4 pièces par camp, bitboards disjoints, une fin.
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
    } else if (mode == "evalduel") {
        // Sans carte : le réseau (Noirs, puis Blancs) contre l'heuristique, à la même profondeur.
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
        // Chaque carte seule contre aucune carte : ce qu'elle rapporte, en points et en victoires.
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
    } else if (mode == "tournament") {
        // Format : --decks "nom1:1,2,3;nom2:4,5,6;..." ; chaque paquet contre chaque autre.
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
