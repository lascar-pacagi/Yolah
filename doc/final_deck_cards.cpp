// =============================================================================
//  final_deck_cards.cpp — les règles des cartes, épurées et commentées.
//  Lire d'abord doc/final_deck_mcts.h : le jeu, le glossaire et surtout l'état St,
//  que tout ce fichier modifie. Plan :
//    1. Les noms, les tables, les familles de cartes
//    2. Les objectifs et la fin de partie
//    3. Après une action : le décompte des effets
//    4. Le générateur (Gen) : ses outils, puis chaque carte
//    5. Toutes les actions d'un tour
//    6. Une carte est-elle jouable ? (sans générer ses actions)
//  La règle écrite au-dessus de chaque carte est le texte de la carte
//  (app/assets/cards/cartes.json).
// =============================================================================
#include "final_deck_mcts.h"
#include "magic.h"
#include <algorithm>

namespace final_deck {

// =============================================================================
//  1. LES NOMS, LES TABLES, LES FAMILLES DE CARTES
// =============================================================================
const char* const CARD_NAME[NB_CARDS] = {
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

std::string sqname(int sq) { return std::string(1, char('a' + fl(sq))) + char('1' + rk(sq)); }

std::string describe(const Child& c) {
    std::string s = c.card ? std::string(CARD_NAME[c.card]) + (c.copy ? std::string(" = ") + CARD_NAME[c.copy] : "") + ": " : "";
    if (c.a >= 0) s += sqname(c.a) + "-" + sqname(c.b);
    if (c.x >= 0) s += " (" + sqname(c.x) + (c.y >= 0 ? "," + sqname(c.y) : "") + ")";
    if (c.a < 0 && !c.card) s += "passe";
    if (c.failed) s += "arrêtée par un Blindage";
    return s;
}

uint64_t AROUND8[64], AROUND_R2[64], PATH[64][64];
void init() {
    for (int s = 0; s < 64; s++) {
        for (int df = -2; df <= 2; df++)
            for (int dr = -2; dr <= 2; dr++) {
                const int f = fl(s) + df, r = rk(s) + dr;
                if ((!df && !dr) || !on(f, r)) continue;
                AROUND_R2[s] |= bit(sqr(f, r));
                if (std::abs(df) <= 1 && std::abs(dr) <= 1) AROUND8[s] |= bit(sqr(f, r));
            }
        for (int d = 0; d < 8; d++) {
            uint64_t line = 0;                         // les cases parcourues jusqu'ici dans la direction d
            for (int f = fl(s) + DF[d], r = rk(s) + DR[d]; on(f, r); f += DF[d], r += DR[d]) {
                line |= bit(sqr(f, r));
                PATH[s][sqr(f, r)] = line;
            }
        }
    }
}

// La case à n pas de sq dans la direction d, −1 hors du plateau.
static int ahead(int sq, int d, int n) {
    const int f = fl(sq) + DF[d] * n, r = rk(sq) + DR[d] * n;
    return on(f, r) ? sqr(f, r) : -1;
}

uint8_t permanent_objective(int c) {
    switch (c) {
    case ALIGN_PERM: return O_ALIGN;
    case GEOLIER_PERM: return O_GEOLIER;
    case DERNIER_MOT: return O_DERNIER;
    case TERRITOIRE_PERM: return O_TERRITOIRE;
    case FRAT2: return O_FRAT2;
    case FRAT3: return O_FRAT3;
    case FRAT4: return O_FRAT4;
    default: return 0;
    }
}

// La famille d'une carte, pour deux contres : Rappel répond aux déplacements
// spéciaux, Ancrage aux cartes qui déplacent nos pièces.
enum Cat : uint8_t { CAT_OTHER, CAT_MOVE, CAT_PIECES };
static Cat category(int c) {
    switch (c) {
    case SAUT_LIBRE: case CAVALIER: case FRANCHISSEMENT: case ANTIPODES: case FORAGE: case DOUBLE_PAS:
    case RICOCHET1: case RICOCHET2: case TELEPORT1: case TELEPORT2: case SAUT_AXE: case TRAVERSEE: case PERCEE:
        return CAT_MOVE;
    case PERMUTATION: case REFOULEMENT: case ASPIRATION: case CHOC: case BELIER: case BELIER_TROU:
        return CAT_PIECES;
    default: return CAT_OTHER;
    }
}

bool is_counter(int c) {
    return c == ANNULATION || c == RIPOSTE || c == CONTRE_TERRAIN || c == SANCTION || c == REPARATION
        || (c >= RAPPEL && c <= SABOTAGE);
}
bool is_blindage(int c) { return c >= BLINDAGE && c <= BLINDAGE_OBJ; }

// Les cartes que `side` a le droit de jouer à ce tour, ou de copier avec un Joker :
// après une carte, seulement les contres (le repos) ; sous l'Embargo « interdit »,
// seulement Libération. Le droit seul : la carte peut encore n'avoir aucune action.
Hand allowed(const St& s, int side) {
    static const Hand counters = [] { Hand m = 0; for (int c = 1; c < NB_CARDS; c++) if (is_counter(c)) m |= hbit(c); return m; }();
    Hand m = ~Hand(0);
    if (s.rest[side]) m &= counters;
    if (s.emb_turns[side] && s.emb_kind[side] == 1) m &= hbit(LIBERATION);
    return m;
}

// Les cartes « case par case » (voir final_deck_mcts.h, Picks).
bool is_zone(int c) { return c >= ZONE2_3 && c <= ZONE3_5; }
bool is_abnegation(int c) { return c >= ABNEGATION2 && c <= ABNEGATION_TOUT; }
bool by_squares(int c) { return c == CIBLES || is_zone(c) || is_abnegation(c); }
static int squares_of(int c) { return c == ZONE3_3 || c == ZONE3_5 ? 3 : 2; }                 // Cibles, Zone interdite
static int trades_of(int c) { return c == ABNEGATION2 ? 2 : c == ABNEGATION3 ? 3 : 8; }       // Abnégation ; 8 : une case n'a pas plus de voisines

// Pose les cases choisies p, une fois la glissade faite.
void set_squares(St& s, int side, int c, const Picks& p) {
    uint64_t z = 0;
    for (int i = 0; i < p.n; i++) z |= bit(p.v[size_t(i)]);
    const uint64_t own = s.p.bitboard(uint8_t(side));
    if (c == CIBLES) {
        s.obj[side] |= O_CIBLES; s.targets[side] = z;
        s.reached[side] = own & z;                     // la glissade a pu déjà en visiter une
    } else {
        s.zone[1 - side] = z & ~own;                   // une case où notre pièce vient de s'arrêter n'est plus libre
        s.zone_turns[1 - side] = c == ZONE2_3 || c == ZONE3_3 ? 3 : 5;
    }
}

// Le Blindage de `hand` qui arrête le contre c, NONE s'il n'y en a pas. Celui de sa
// famille d'abord (Rappel → Blindage déplacement, Maçon → blocage… : les deux
// listes sont dans le même ordre), le Blindage général ensuite.
static int blindage_for(int c, Hand hand) {
    if (!is_counter(c)) return NONE;
    if (c >= RAPPEL && c <= SABOTAGE && (hand & hbit(BLINDAGE_DEPL + (c - RAPPEL)))) return BLINDAGE_DEPL + (c - RAPPEL);
    return (hand & hbit(BLINDAGE)) ? BLINDAGE : NONE;
}

// =============================================================================
//  2. LES OBJECTIFS ET LA FIN DE PARTIE
// =============================================================================
//
// Un objectif atteint après une action de son camp donne ses points aussitôt :
// 2 (BONUS), ou 1, 2, 3 pour Fraternité. Deux exceptions :
//   • Dernier mot se compte en fin de partie, pour le camp de la dernière action ;
//   • Fraternité demande qu'une action FORME le groupe : au départ, d4 et e5 se
//     touchent déjà et ne comptent pas.
static int obj_bonus(int o) { return o == O_FRAT2 ? 1 : o == O_FRAT3 ? 2 : o == O_FRAT4 ? 3 : BONUS; }
static int frat_size(int o) { return o == O_FRAT2 ? 2 : o == O_FRAT3 ? 3 : 4; }
constexpr int TERRITORY = 8;       // Territoire : une région d'au moins ce nombre de cases libres

// Alignement : le plus grand nombre de pièces sur une même rangée, colonne ou
// diagonale. f − r est constant sur une diagonale montante, f + r sur l'autre.
static int most_aligned(uint64_t pc) {
    int rank[8] = {}, file[8] = {}, diag[15] = {}, anti[15] = {}, best = 0;
    for (uint64_t b = pc; b; b &= b - 1) {
        const int q = std::countr_zero(b), f = fl(q), r = rk(q);
        best = std::max({best, ++rank[r], ++file[f], ++diag[f - r + 7], ++anti[f + r]});
    }
    return best;
}
// Geôlier : le plus petit nombre de voisines libres d'une pièce de `pc`.
static int fewest_liberties(uint64_t pc, uint64_t free) {
    int m = 9;
    for (uint64_t b = pc; b; b &= b - 1) m = std::min(m, std::popcount(AROUND8[std::countr_zero(b)] & free));
    return m;
}
// Fraternité : la taille du plus grand groupe de pièces qui se touchent. On part
// d'une pièce et on ajoute ses voisines jusqu'à ce que le groupe ne grandisse plus.
static int largest_group(uint64_t pc) {
    int best = 0;
    while (pc) {
        uint64_t g = pc & -pc, before;                 // pc & −pc : une pièce, celle du plus petit bit
        do { before = g; g |= near_of(g) & pc; } while (g != before);
        pc &= ~g;
        best = std::max(best, std::popcount(g));
    }
    return best;
}
// Territoire : la plus grande région de cases libres (reliées par un côté ou un
// coin) qui touche une de nos pièces et aucune pièce adverse. Même méthode.
static int largest_own_region(uint64_t own, uint64_t other, uint64_t free) {
    int best = 0;
    for (uint64_t left = free; left;) {
        uint64_t reg = left & -left, before;
        do { before = reg; reg |= near_of(reg) & free; } while (reg != before);
        left &= ~reg;
        const uint64_t border = near_of(reg);
        if ((border & own) && !(border & other)) best = std::max(best, std::popcount(reg));
    }
    return best;
}
static bool reached(const St& c, int side, uint8_t o) {
    const Raw r(c.p);
    const uint64_t own = r.pc[side], other = r.pc[1 - side], fr = r.free();
    switch (o) {
    case O_ALIGN: return most_aligned(own) >= 3;
    case O_GEOLIER: return fewest_liberties(other, fr) == 0;
    case O_TERRITOIRE: return largest_own_region(own, other, fr) >= TERRITORY;
    case O_CIBLES: return (c.reached[side] & c.targets[side]) == c.targets[side];
    case O_FRAT2: case O_FRAT3: case O_FRAT4:
        return c.group[side] < frat_size(o) && largest_group(own) >= frat_size(o);
    default: return false;
    }
}
// Après une action de `side` : les objectifs qu'elle atteint sont notés et payés.
static void check_objectives(St& c, int side) {
    c.reached[side] |= c.p.bitboard(uint8_t(side)) & c.targets[side];
    for (int o = 1; o < 256; o <<= 1) {                // un bit d'Obj après l'autre
        if (!(c.obj[side] & o) || (c.obj_done[side] & o) || o == O_DERNIER) continue;
        if (!reached(c, side, uint8_t(o))) continue;
        c.obj_done[side] |= uint8_t(o);
        Raw r(c.p);
        r.sc[side] += uint16_t(obj_bonus(o));
        r.put(c.p);
    }
}
// Les groupes de chaque camp, la référence de Fraternité pour l'action suivante.
static void note_groups(St& c) {
    for (int t = 0; t < 2; t++) c.group[t] = uint8_t(largest_group(c.p.bitboard(uint8_t(t))));
}

void deal(St& s, Hand black, Hand white) {
    s.hand[0] = black; s.hand[1] = white;
    for (int side = 0; side < 2; side++)
        for (Hand h = s.hand[side]; h; h &= h - 1)
            if (const uint8_t o = permanent_objective(hctz(h))) { s.obj[side] |= o; s.hand[side] &= ~hbit(hctz(h)); }
    note_groups(s);
}

// La fin : deux passes de suite, ou la pièce visée par un Roi est enfermée.
bool terminal(const St& s) { return s.passes >= 2 || s.hunt_won >= 0; }

int final_diff(const St& s, int side) {
    int d = s.p.score(uint8_t(side));                  // Yolah::score(camp) est déjà une différence
    if (s.hunt_won >= 0) {                             // Roi : le chasseur gagne quel que soit le score, d'au moins 1 point
        const int w = s.hunt_won == side ? 1 : -1;
        return w * std::max(1, w * d);
    }
    for (int t = 0; t < 2; t++)
        if ((s.obj[t] & O_DERNIER) && s.last_actor == t) d += (t == side ? 1 : -1) * BONUS;
    return d;
}

// =============================================================================
//  3. APRÈS UNE ACTION : LE DÉCOMPTE DES EFFETS
// =============================================================================
//
// Toute action finit par after_action. Le plateau est déjà changé ; il reste à
// retirer un tour à chaque effet que `side` subissait, à noter le repos, et à
// regarder si un objectif ou un Roi vient d'aboutir.

// La pièce visée par le Roi de chaque camp est-elle enfermée ? `side` : le camp qui
// vient de jouer.
static void check_kings(St& c, int side) {
    for (int t = 0; t < 2 && c.hunt_won < 0; t++) {
        if (!c.king_turns[t]) continue;
        if (c.king[t] >= 64 || !(c.p.bitboard(uint8_t(1 - t)) & bit(c.king[t]))) { c.king_turns[t] = 0; continue; }
        if (!(AROUND8[c.king[t]] & c.p.free_squares())) c.hunt_won = int8_t(t);
        else if (side == 1 - t && --c.king_turns[t] == 0) c.king[t] = 64;   // un tour adverse de moins ; à 0, elle s'en est sortie
    }
}
// card : l'action était une carte. pass : c'était une passe ; pass_counts : elle
// compte pour la fin de partie.
static void after_action(St& c, int side, bool card, bool pass, bool pass_counts) {
    // Les effets d'un seul tour : `side` vient de jouer ce tour.
    if (c.shield_vs == side) { c.shield_vs = 2; c.shield = 0; }
    if (c.swap_vs == side) c.swap_vs = 2;
    if (c.forced_vs == side) { c.forced_vs = 2; c.forced_sq = 64; }
    c.rest[side] = card;                               // une carte : au prochain tour, un contre ou rien (sauf après un contre, voir make)
    c.lastcard[side] = card;
    if (pass) { if (pass_counts) c.passes++; }
    else { c.passes = 0; c.last_actor = int8_t(side); }
    // Les effets de plusieurs tours : un de moins, et à 0 l'effet disparaît.
    if (c.emb_turns[side]) c.emb_turns[side]--;
    if (c.restr_turns[side] && --c.restr_turns[side] == 0) { c.dirs[side] = 255; c.maxlen[side] = 7; }
    if (c.zone_turns[side] && --c.zone_turns[side] == 0) c.zone[side] = 0;
    if (c.off_turns[side] && --c.off_turns[side] == 0) c.off[side] = 0;
    if (!pass) check_objectives(c, side);
    if ((c.obj[0] | c.obj[1]) & (O_FRAT2 | O_FRAT3 | O_FRAT4)) note_groups(c);   // seule Fraternité s'en sert
    check_kings(c, side);
}

// La pièce visée par un Roi vient peut-être de bouger : on la suit. Si une seule
// pièce adverse a changé de case et que c'est elle, sa nouvelle case est connue.
// Sinon (Machine a tout remis en place…), la chasse s'arrête.
static void follow_kings(St& c, const St& before) {
    for (int t = 0; t < 2; t++) {
        if (!c.king_turns[t] || c.king[t] >= 64) continue;
        const uint64_t was = before.p.bitboard(uint8_t(1 - t)), now = c.p.bitboard(uint8_t(1 - t));
        if (now & bit(c.king[t])) continue;
        const uint64_t gone = was & ~now, came = now & ~was;
        if (gone == bit(c.king[t]) && std::popcount(came) == 1) c.king[t] = uint8_t(std::countr_zero(came));
        else { c.king[t] = 64; c.king_turns[t] = 0; }
    }
}

// La version rapide des playouts : la glissade est jouée par le moteur, dans s, et
// note_groups (le plus lent) est sautée quand personne n'a de Fraternité.
void apply_plain_slide(St& s, int side, int a, int b) {
    s.p.play(Move(Square(a), Square(b)));
    if (s.king_turns[1 - side] && s.king[1 - side] == a) s.king[1 - side] = uint8_t(b);   // la pièce visée bouge
    if (s.shield_vs == side) { s.shield_vs = 2; s.shield = 0; }
    if (s.swap_vs == side) s.swap_vs = 2;
    if (s.forced_vs == side) { s.forced_vs = 2; s.forced_sq = 64; }
    s.rest[side] = 0;
    s.lastcard[side] = 0;
    s.passes = 0;
    s.last_actor = int8_t(side);
    if (s.emb_turns[side]) s.emb_turns[side]--;
    if (s.restr_turns[side] && --s.restr_turns[side] == 0) { s.dirs[side] = 255; s.maxlen[side] = 7; }
    if (s.zone_turns[side] && --s.zone_turns[side] == 0) s.zone[side] = 0;
    if (s.off_turns[side] && --s.off_turns[side] == 0) s.off[side] = 0;
    if (s.obj[side]) check_objectives(s, side);
    if ((s.obj[0] | s.obj[1]) & (O_FRAT2 | O_FRAT3 | O_FRAT4)) note_groups(s);
    if (s.king_turns[0] | s.king_turns[1]) check_kings(s, side);
}

// =============================================================================
//  4. LE GÉNÉRATEUR
// =============================================================================

// Les effets possibles d'une carte jouée AVANT la glissade : pour chacun, le
// plateau une fois l'effet fait, et la ou les cases choisies (x, y ; −1 : aucune).
using Effects = std::vector<std::pair<Raw, std::array<int8_t, 2>>>;

// La mobilité : nos glissades possibles moins celles de l'adversaire. Sert
// seulement à classer les cases d'Abnégation et des Zones interdites.
static int mobility(const Raw& r, int side) {
    int m = 0;
    for (int t = 0; t < 2; t++)
        for (uint64_t b = r.pc[t]; b; b &= b - 1) {
            const int k = std::popcount(attacks_bb(Square(std::countr_zero(b)), r.occ()) & r.free());
            m += t == side ? k : -k;
        }
    return m;
}

// Gen écrit dans `out` les actions du camp au trait de s. Une carte se range dans
// une des trois formes suivantes, chacune avec son outil :
//
//   with_slide    une glissade, PUIS quelque chose (Flanc, Embargo, Roi…)
//   before_move   un effet sur le plateau, PUIS une glissade (Cage, Météores…)
//   jump          un déplacement spécial À LA PLACE de la glissade (Cavalier…)
//
// et quelques cartes n'ont pas de déplacement du tout (Tempo, Zugzwang…).
struct Gen {
    const St& s;
    const Hist& h;
    std::vector<Child>& out;
    const int side, opp;
    // Les cases où ce camp ne peut rien faire, ni s'arrêter, ni passer, ni agir avec
    // une carte : Bouclier, Zone interdite et Cadrans subis. `off` (les Cadrans) en
    // fait partie : là, en plus, ses pièces ne peuvent pas bouger.
    const uint64_t off, forbid;
    // La génération d'un effet (before_move) :
    bool lazy = false;                 // un enfant paresseux par effet, sans ses glissades
    const Child* only = nullptr;       // ou les glissades de ce seul effet
    int only_copy = 0;                 // un Joker : cette seule carte copiée (0 : toutes)
    // Les cases déjà choisies d'une carte « case par case ». nullptr : la carte propose
    // elle-même des cases (voir ABNEGATION2, CIBLES et ZONE2_3, plus bas).
    const Picks* picks = nullptr;

    Gen(const St& s_, const Hist& h_, std::vector<Child>& out_)
        : s(s_), h(h_), out(out_), side(s.p.current_player()), opp(1 - side),
          off(s.off_turns[side] ? s.off[side] : 0),
          forbid((s.shield_vs == side ? s.shield : 0) | (s.zone_turns[side] ? s.zone[side] : 0) | off) {}
    bool blocked(uint64_t touched) const { return touched & forbid; }

    // ── Les outils ──

    // Un enfant à partir du plateau r (déjà changé) : `pts` points pour le camp qui
    // joue, un demi-coup de plus, la carte quitte la main. a, b, x, y : l'action, pour
    // la reconnaître et l'afficher.
    Child make(const Raw& r, uint8_t card, int pts, int a = -1, int b = -1, int x = -1, int y = -1) {
        Child c;
        c.s = s;
        Raw q = r;
        q.sc[side] += uint16_t(pts);
        q.ply++;                                       // le trait change de camp (Yolah : ply & 1)
        if (card && s.emb_turns[side] && s.emb_kind[side] == 0) q.sc[opp] += 2;           // Embargo : 2 points à l'autre
        q.put(c.s.p);
        c.card = card; c.a = int8_t(a); c.b = int8_t(b); c.x = int8_t(x); c.y = int8_t(y);
        if (card) {
            c.s.hand[side] &= ~hbit(card);
            c.s.played[side] |= hbit(card);
            c.s.lastid[side] = card;
            if (s.emb_turns[side] && s.emb_kind[side] == 2) c.s.frozen |= uint8_t(1 << side);   // Embargo : un tour perdu
        }
        follow_kings(c.s, s);
        after_action(c.s, side, card != NONE, false, false);
        if (is_counter(card)) c.s.rest[side] = 0;      // un contre ne demande pas de repos
        return c;
    }

    // Sommation : la pièce que ce camp est obligé de bouger, −1 s'il est libre. Une
    // pièce sommée qui ne peut plus bouger n'oblige à rien.
    int active_forced(const Raw& r) const {
        if (s.forced_vs != side || !(r.pc[side] & bit(s.forced_sq))) return -1;
        return AROUND8[s.forced_sq] & r.free() & ~forbid ? s.forced_sq : -1;
    }

    // Appelle fn(a, b, d) pour chaque glissade ordinaire permise sur le plateau r, d
    // étant la direction. Respecte Sommation, Bouclier, Zone, Cadrans, restrictions.
    template <class F> void slides(const Raw& r, F fn) const {
        const uint64_t occ = r.occ();
        const int fs = active_forced(r);
        const uint64_t pcs = fs >= 0 ? bit(fs) : r.pc[side];
        for (uint64_t bb = pcs & ~off; bb; bb &= bb - 1) {
            const int a = std::countr_zero(bb);
            for (int d = 0; d < 8; d++) {
                if (!(s.dirs[side] >> d & 1)) continue;             // direction interdite (cartes 62 à 65)
                for (int len = 1; len <= s.maxlen[side]; len++) {   // 7, ou 2 (carte 66)
                    const int b = ahead(a, d, len);
                    if (b < 0 || (occ & bit(b)) || blocked(bit(b))) break;
                    fn(a, b, d);
                }
            }
        }
    }

    // Reste-t-il une glissade ordinaire sur le plateau r ?
    bool mobile(const Raw& r) const {
        bool any = false;
        slides(r, [&](int, int, int) { any = true; });
        return any;
    }

    // ── Les cartes « case par case » : Cibles, Zone interdite, Abnégation ──

    // Les cases libres et permises que les pièces de `who` atteignent en une glissade.
    uint64_t reach(int who) const {
        const Raw r(s.p);
        uint64_t att = 0;
        for (uint64_t bb = r.pc[who]; bb; bb &= bb - 1) att |= attacks_bb(Square(std::countr_zero(bb)), r.occ());
        return att & r.free() & ~forbid;               // attacks_bb compte aussi la première case occupée
    }
    // Abnégation : ce que la pièce p peut donner (ses voisines libres), et prendre en
    // échange (les trous autour de nos AUTRES pièces).
    std::pair<uint64_t, uint64_t> trade(const Raw& r, int p) const {
        return {AROUND8[p] & r.free() & ~forbid, near_of(r.pc[side] & ~bit(p)) & r.hole & ~AROUND8[p] & ~forbid};
    }
    // Le plateau après les cases données et prises jusqu'ici (p.v[0] est la pièce).
    Raw traded(const Picks& p) const {
        Raw q(s.p);
        for (int i = 1; i < p.n && p.v[size_t(i)] != STOP; i++) q.hole ^= bit(p.v[size_t(i)]);
        return q;
    }
    // Les choix suivants pour la carte c, après les choix p, du plus petit au plus grand ;
    // aucun : tout est choisi.
    //
    // Les cases se prennent dans l'ordre croissant : {d4, e5} ne vient ainsi qu'une fois,
    // jamais aussi {e5, d4}. Zone de 3 cases parmi {c3, d4, e5, f6} : après d4, il reste
    // e5 (puis f6), mais pas f6, car il manquerait une troisième case.
    void options(int c, const Picks& p, std::vector<int>& to) const {
        to.clear();
        auto after = [](uint64_t m, int sq) { return m & ~((uint64_t(2) << sq) - 1); };   // les cases de m au-dessus de sq
        if (!is_abnegation(c)) {
            const int left = squares_of(c) - p.n;      // les cases encore à choisir
            uint64_t m = reach(c == CIBLES ? side : opp);
            if (p.n) m = after(m, p.v[size_t(p.n - 1)]);
            if (left > 0) for (; std::popcount(m) >= left; m &= m - 1) to.push_back(std::countr_zero(m));
            return;
        }
        // Abnégation : la pièce, puis une case donnée, une case prise, une donnée, une prise…
        // jusqu'à STOP ou au maximum de la carte.
        const Raw r(s.p);
        if (!p.n) {                                    // la pièce : celles qui ont au moins un échange
            std::vector<int> first;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                Picks one;
                one.add(std::countr_zero(bb));
                options(c, one, first);
                if (!first.empty()) to.push_back(std::countr_zero(bb));
            }
            return;
        }
        const int trades = (p.n - 1) / 2;              // les échanges déjà faits
        if (p.v[size_t(p.n - 1)] == STOP || trades == trades_of(c)) return;
        auto [give, take] = trade(r, p.v[0]);
        if (trades) take = after(take, p.v[size_t(2 * trades)]), give = after(give, p.v[size_t(2 * trades - 1)]);
        const Raw q = traded(p);
        // Appelle fn(t) pour chaque trou t à prendre sur le plateau z qui laisse une
        // glissade, jusqu'à ce que fn rende vrai.
        auto takes = [&](const Raw& z, auto fn) {
            for (uint64_t t = take; t; t &= t - 1) {
                Raw y = z; y.hole ^= t & -t;
                if (mobile(y) && fn(std::countr_zero(t))) return true;
            }
            return false;
        };
        if (p.n % 2 == 0) { takes(q, [&](int t) { to.push_back(t); return false; }); return; }   // une case vient d'être donnée : en prendre une
        for (uint64_t g = give; g; g &= g - 1) {       // en donner une, si on peut ensuite en prendre une
            Raw y = q; y.hole ^= g & -g;
            if (takes(y, [](int) { return true; })) to.push_back(std::countr_zero(g));
        }
        if (trades && !to.empty()) to.push_back(STOP); // après un échange, on peut s'arrêter là
    }

    // Les glissades ordinaires, sans carte : 1 point.
    void normal() {
        const Raw r(s.p);
        slides(r, [&](int a, int b, int) {
            Raw q = r; q.slide(side, a, b);
            out.push_back(make(q, NONE, 1, a, b));
        });
    }

    // FORME 1. fn(q, a, b, d) reçoit le plateau q APRÈS chaque glissade a → b, et
    // ajoute lui-même ses enfants : aucun si la carte ne s'applique pas, plusieurs s'il
    // y a un choix.
    template <class F> void with_slide(F fn) {
        const Raw r(s.p);
        slides(r, [&](int a, int b, int d) { Raw q = r; q.slide(side, a, b); fn(q, a, b, d); });
    }

    // FORME 2. Chaque effet, suivi de chaque glissade possible sur SON plateau : Cage
    // peut nous fermer un chemin, Pont nous en ouvrir un.
    //
    // La carte Météores a 1 225 effets et 60 000 actions : l'arbre ne les veut pas
    // toutes. Il appelle d'abord avec lazy = true et reçoit un enfant par effet qui
    // laisse au moins une glissade ; puis, une fois un effet choisi, avec `only`.
    void before_move(uint8_t card, const Effects& eff) {
        for (const auto& [r, xy] : eff) {
            if (only && (xy[0] != only->x || xy[1] != only->y)) continue;
            if (lazy) {
                if (!mobile(r)) continue;
                Child c;
                c.s = s; c.card = card; c.x = xy[0]; c.y = xy[1]; c.lazy = true;
                out.push_back(c);
                continue;
            }
            slides(r, [&](int a, int b, int) {
                Raw q = r; q.slide(side, a, b);
                Child c = make(q, card, 1, a, b, xy[0], xy[1]);
                if (card == GIVRE || card == RIPOSTE) c.s.frozen |= uint8_t(1 << opp);   // l'adversaire perd son tour
                out.push_back(c);
            });
        }
    }

    // FORME 3. Une pièce va de a à b (libre sur le plateau r) ; `touched` : les autres
    // cases concernées par le déplacement, à vérifier aussi.
    void jump(uint8_t card, const Raw& r, int a, int b, uint64_t touched, int pts = 1) {
        const int fs = active_forced(r);
        if (fs >= 0 && a != fs) return;                             // Sommation : une autre pièce doit bouger
        if (blocked(touched | bit(b)) || (off & bit(a))) return;
        Raw q = r; q.slide(side, a, b);
        out.push_back(make(q, card, pts, a, b));
    }

    // Échange : chaque glissade d'une pièce de `owner` jouée par l'AUTRE camp. Le point
    // va au propriétaire (to_owner) ou au camp qui joue. Cadrans : ce camp ne peut pas
    // déplacer une pièce d'un quart inactif, même adverse.
    template <class F> void enemy_slides(int owner, bool to_owner, uint8_t card, F fn) {
        const Raw r(s.p);
        for (uint64_t bb = r.pc[owner] & ~off; bb; bb &= bb - 1) {
            const int a = std::countr_zero(bb);
            for (int d = 0; d < 8; d++)
                for (int len = 1; len <= 7; len++) {
                    const int b = ahead(a, d, len);
                    if (b < 0 || (r.occ() & bit(b)) || blocked(bit(b))) break;
                    Raw q = r; q.slide(owner, a, b);
                    if (to_owner) q.sc[owner]++;
                    fn(make(q, card, to_owner ? 0 : 1, a, b));
                }
        }
    }

    // Un contre arrêté par le Blindage bl : les deux cartes sont dépensées, le plateau ne
    // change pas, et LE MÊME CAMP continue son tour : un autre contre, ou une action
    // ordinaire. Ce n'est donc pas une action complète : ni after_action, ni historique.
    Child failed(uint8_t c, int bl) {
        Child ch;
        ch.s = s; ch.card = c; ch.failed = true;
        ch.s.hand[side] &= ~hbit(c); ch.s.played[side] |= hbit(c);
        ch.s.hand[opp] &= ~hbit(bl); ch.s.played[opp] |= hbit(bl);
        ch.s.rest[side] = 1;                           // une seule carte par tour, sauf les contres
        if (s.emb_turns[side] && s.emb_kind[side] == 0) { Raw z(ch.s.p); z.sc[opp] += 2; z.put(ch.s.p); }   // Embargo : 2 points à l'autre
        if (s.emb_turns[side] && s.emb_kind[side] == 2) ch.s.frozen |= uint8_t(1 << side);                  // Embargo : la fin du tour perdue
        return ch;
    }

    // ── Les cartes ──
    // Notations communes : r le plateau, fr les cases libres, occ les occupées ; a une
    // case de départ, b une arrivée, d une direction ; q et z des plateaux modifiés.
    // `for (uint64_t bb = …; bb; bb &= bb - 1)` parcourt les cases d'un ensemble, et
    // countr_zero(bb) est la case courante.
    void card(uint8_t c) {
        Raw r(s.p);
        uint64_t fr = r.free(), occ = r.occ();
        size_t from = out.size();
        switch (c) {

        // Saut libre (1) : Au lieu de glisser, une de vos pièces saute sur n'importe
        // quelle case libre.
        //
        // 4 pièces × toutes les cases libres : 200 actions en début de partie.
        case SAUT_LIBRE:
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1)
                for (uint64_t t = fr; t; t &= t - 1) jump(c, r, std::countr_zero(bb), std::countr_zero(t), 0);
            break;

        // Cavalier (2) : Sautez en L sur une case libre, deux cases sur un axe, une sur
        // l'autre.
        //
        // KF, KR : les huit sauts du cavalier des échecs, en colonnes et en rangées.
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

        // Franchissement (3) : Sautez par-dessus une pièce ou un trou voisin vers la
        // case libre juste derrière.
        //
        // o : la case sautée, forcément occupée (pièce ou trou) ; t : la suivante dans
        // la même direction, forcément libre. o est une case « touchée » : on ne
        // survole pas une case interdite.
        case FRANCHISSEMENT:
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                for (int d = 0; d < 8; d++) {
                    int o = ahead(a, d, 1), t = ahead(a, d, 2);
                    if (o >= 0 && t >= 0 && (occ & bit(o)) && (fr & bit(t))) jump(c, r, a, t, bit(o));
                }
            }
            break;

        // Antipodes (4) : Sautez sur la case symétrique par rapport au centre du
        // plateau si elle est libre.
        //
        // 63 − a : la case symétrique de a par rapport au centre (a1 = 0 ↔ h8 = 63).
        case ANTIPODES:
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb), t = 63 - a;
                if (fr & bit(t)) jump(c, r, a, t, 0);
            }
            break;

        // Forage (5) : Rouvrez un trou voisin et entrez-y. Votre case de départ devient
        // un trou.
        //
        // Le trou b est rouvert (q.hole &= ~bit(b)), la pièce y entre, et a devient un
        // trou : leur nombre ne change pas.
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

        // Double pas (6) : Faites deux pas d'une case avec la même pièce. Les deux
        // cases quittées deviennent des trous. Marquez 2 points.
        //
        // a → x → b : deux `slide` de suite, donc a et x deviennent des trous. x est
        // noté dans l'action : deux chemins vers la même case b sont deux actions
        // différentes.
        case DOUBLE_PAS: {
            int fs = active_forced(r);
            for (uint64_t bb = r.pc[side] & ~off; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                if (fs >= 0 && a != fs) continue;   // Sommation : seule la pièce sommée peut bouger
                for (uint64_t t1 = AROUND8[a] & fr; t1; t1 &= t1 - 1) {
                    int x = std::countr_zero(t1);   // le premier pas, vers une voisine libre de a
                    // le second. fr est lu AVANT le premier pas : a n'y est pas, on ne peut pas revenir
                    for (uint64_t t2 = AROUND8[x] & fr; t2; t2 &= t2 - 1) {
                        int b = std::countr_zero(t2);
                        if (blocked(bit(x) | bit(b))) continue;
                        Raw q = r; q.slide(side, a, x); q.slide(side, x, b);
                        out.push_back(make(q, c, 2, a, b, x));   // 2 points : deux cases quittées
                    }
                }
            }
            break;
        }

        // Sillage (7) : Après la glissade, fermez la case libre juste derrière votre
        // départ.
        //
        // (d + 4) & 7 : la direction opposée à la glissade ; t : la case juste derrière
        // a.
        case SILLAGE:
            with_slide([&](Raw& q, int a, int b, int d) {
                int t = ahead(a, (d + 4) & 7, 1);
                if (t >= 0 && (q.free() & bit(t)) && !blocked(bit(t))) { Raw z = q; z.hole |= bit(t); out.push_back(make(z, c, 1, a, b, t)); }
            });
            break;

        // Flanc (8) : Glissez, puis fermez la case libre à gauche ou à droite de votre
        // arrivée.
        //
        // (d + 2) & 7 et (d + 6) & 7 : les deux perpendiculaires à la glissade, depuis
        // b.
        case FLANC:
            with_slide([&](Raw& q, int a, int b, int d) {
                for (int side_d : {(d + 2) & 7, (d + 6) & 7}) {
                    int t = ahead(b, side_d, 1);
                    if (t >= 0 && (q.free() & bit(t)) && !blocked(bit(t))) { Raw z = q; z.hole |= bit(t); out.push_back(make(z, c, 1, a, b, t)); }
                }
            });
            break;

        // Éclipse (9) : Glissez, puis fermez la case libre symétrique de votre arrivée
        // par rapport au centre.
        //
        // 63 − b : la case symétrique de l'arrivée.
        case ECLIPSE:
            with_slide([&](Raw& q, int a, int b, int) {
                int t = 63 - b;
                if ((q.free() & bit(t)) && !blocked(bit(t))) { Raw z = q; z.hole |= bit(t); out.push_back(make(z, c, 1, a, b, t)); }
            });
            break;

        // Météores (10) : Fermez deux cases libres de votre choix, puis glissez.
        //
        // Chaque paire {x, y} de cases libres une seule fois : t2 = t1 & (t1 − 1) ne
        // garde que les cases après x. 50 cases libres : 1 225 paires.
        case METEORES: {
            Effects eff;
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

        // Cage (11) : Choisissez une pièce adverse qui a 4 cases libres ou moins autour
        // d'elle. Fermez-les toutes, puis glissez.
        //
        // lib : les voisines libres de la pièce adverse t, de 1 à 4, toutes permises.
        // Le choix noté (x) est la pièce t.
        case CAGE: {
            Effects eff;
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

        // Source (12) : Glissez, puis rouvrez un trou voisin de votre case de départ.
        //
        // r.hole : les trous d'AVANT la glissade.
        case SOURCE:
            with_slide([&](Raw& q, int a, int b, int) {
                for (uint64_t t = AROUND8[a] & r.hole; t; t &= t - 1) {
                    int x = std::countr_zero(t);
                    if (blocked(bit(x))) continue;
                    Raw z = q; z.hole &= ~bit(x); out.push_back(make(z, c, 1, a, b, x));
                }
            });
            break;

        // Écluse (13) : Glissez. Rouvrez le trou juste devant votre arrivée et fermez
        // la case libre juste derrière votre départ.
        //
        // fwd : devant l'arrivée, un trou, qui se rouvre ; back : derrière le départ,
        // une case libre, qui se ferme.
        case ECLUSE:
            with_slide([&](Raw& q, int a, int b, int d) {
                int fwd = ahead(b, d, 1), back = ahead(a, (d + 4) & 7, 1);
                if (fwd < 0 || back < 0 || !(r.hole & bit(fwd)) || !(q.free() & bit(back))) return;
                if (blocked(bit(fwd) | bit(back))) return;
                Raw z = q; z.hole = (z.hole & ~bit(fwd)) | bit(back);
                out.push_back(make(z, c, 1, a, b, fwd, back));
            });
            break;

        // Glissement de mur (14) : Déplacez un trou sur une case libre de votre choix,
        // puis glissez.
        //
        // Chaque trou x × chaque case libre y : avec 20 trous et 36 cases libres, 720
        // effets.
        case GLISSEMENT: {
            Effects eff;
            for (uint64_t t1 = r.hole & ~forbid; t1; t1 &= t1 - 1)
                for (uint64_t t2 = fr & ~forbid; t2; t2 &= t2 - 1) {
                    int x = std::countr_zero(t1), y = std::countr_zero(t2);
                    Raw q = r; q.hole = (q.hole & ~bit(x)) | bit(y);
                    eff.push_back({q, {int8_t(x), int8_t(y)}});
                }
            before_move(c, eff);
            break;
        }

        // Pont (15) : Rouvrez deux trous de votre choix, puis glissez.
        //
        // Chaque paire de trous, une seule fois (comme Météores).
        case PONT: {
            Effects eff;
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

        // Permutation (16) : Glissez, puis échangez votre pièce avec une pièce adverse
        // voisine.
        //
        // b et x changent de camp dans les deux bitboards : les pièces sont échangées.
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

        // Refoulement (17) : Glissez. Poussez la pièce adverse devant vous d'une case.
        // Sa case se ferme.
        //
        // o : la pièce adverse juste devant l'arrivée ; t : la case suivante, libre.
        // z.slide(opp, o, t) la déplace et fait de o un trou, sans point pour personne.
        case REFOULEMENT:
            with_slide([&](Raw& q, int a, int b, int d) {
                int o = ahead(b, d, 1), t = ahead(b, d, 2);
                if (o < 0 || t < 0 || !(q.pc[opp] & bit(o)) || !(q.free() & bit(t))) return;
                if (blocked(bit(o) | bit(t))) return;
                Raw z = q; z.slide(opp, o, t);
                out.push_back(make(z, c, 1, a, b, o));
            });
            break;

        // Rempart (110) : Glissez de 2 ou 3 cases : les cases traversées deviennent des
        // trous, +1 point chacune.
        // Grand rempart (111) : Glissez de 2 à 4 cases : les cases traversées
        // deviennent des trous, +1 point chacune.
        //
        // len : la longueur de la glissade ; walls : les cases traversées, sans
        // l'arrivée. Un point pour la glissade et un par case traversée : 2, 3 ou 4
        // points en tout.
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

        // Bélier (112) : Après votre glissade, une pièce adverse voisine est repoussée
        // en ligne droite, jusqu'à un bord, un trou ou une pièce.
        // Bélier brisant (113) : Comme Bélier, et la case que quitte la pièce adverse
        // devient un trou.
        //
        // Pour chaque pièce adverse o qui touche b, dans la direction d : t avance tant
        // que la case suivante est libre et permise. t = −1 : elle ne peut pas reculer.
        // Pas d'appel à `slide` : la case o ne devient un trou que pour Bélier brisant.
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

        // Percée (114) : Au lieu de glisser, avancez une pièce en ligne droite à
        // travers au moins un trou. Les trous traversés se rouvrent, arrivée comprise.
        //
        // t avance case par case jusqu'à une pièce ou au bord. crossed : les cases
        // traversées, arrivée comprise ; opened : les trous parmi elles. Dès qu'il y en
        // a un, chaque case t est une arrivée possible.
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

        // Explosion (115) : Choisissez une de vos pièces sans aucune pièce voisine.
        // Rouvrez tous les trous autour d'elle, puis glissez.
        //
        // around : les 8 voisines de notre pièce x ; aucune pièce ne doit s'y trouver.
        case EXPLOSION: {
            Effects eff;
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

        // Aspiration (18) : Glissez. Attirez sur votre départ la pièce adverse juste
        // derrière. Sa case se ferme.
        //
        // o : la pièce adverse juste derrière le départ. a vient de devenir un trou :
        // on le rouvre, la pièce o y va, et o devient un trou.
        case ASPIRATION:
            with_slide([&](Raw& q, int a, int b, int d) {
                int o = ahead(a, (d + 4) & 7, 1);
                if (o < 0 || !(q.pc[opp] & bit(o))) return;
                if (blocked(bit(o) | bit(a))) return;
                Raw z = q; z.hole &= ~bit(a); z.slide(opp, o, a);
                out.push_back(make(z, c, 1, a, b, o));
            });
            break;

        // Givre (19) : Glissez. L'adversaire passe son prochain tour.
        //
        // L'effet ne change pas le plateau : un seul « plateau d'après », r lui-même.
        // Le tour perdu par l'adversaire est noté dans before_move (frozen).
        case GIVRE: {
            Effects eff{{r, {-1, -1}}};
            before_move(c, eff);
            break;
        }

        // Ricochet (20) : Glissez en diagonale avec un rebond sur les bords, jamais
        // dans un coin.
        // Ricochet (21) : Glissez en diagonale avec un ou deux rebonds sur les bords,
        // jamais dans un coin.
        //
        // La pièce suit une diagonale case par case. Au bord, la direction s'inverse
        // (df pour un bord latéral, dr pour le haut ou le bas) ; dans un coin, les deux
        // à la fois : on s'arrête. Une arrivée ne compte qu'après un rebond : avant,
        // c'est une glissade ordinaire. 30 : une limite que le nombre de rebonds rend
        // inatteignable.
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

        // Bouclier (22) : Glissez, puis choisissez une de vos pièces. Au prochain tour,
        // l'adversaire ne peut ni entrer ni passer à 1 case d'elle.
        // Bouclier (23) : Glissez, puis choisissez une de vos pièces. Au prochain tour,
        // l'adversaire ne peut ni entrer ni passer à 2 cases ou moins d'elle.
        //
        // z : la pièce protégée. shield : sa case et les cases autour (rayon 1 ou 2),
        // interdites à l'adversaire (shield_vs) ; after_action efface le bouclier après
        // son tour.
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

        // Téléportation (24) : Sautez sur une case libre voisine d'une autre de vos
        // pièces. Marquez 1 point.
        // Téléportation (25) : Sautez sur une case libre voisine d'une autre de vos
        // pièces. Marquez 2 points.
        //
        // near_of : les voisines de nos autres pièces.
        case TELEPORT1: case TELEPORT2:
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                uint64_t near = near_of(r.pc[side] & ~bit(a));
                for (uint64_t t = near & fr; t; t &= t - 1) jump(c, r, a, std::countr_zero(t), 0, c == TELEPORT1 ? 1 : 2);
            }
            break;

        // Machine (26) : Le plateau et le score reviennent à votre tour précédent, sans
        // rendre les cartes jouées. Puis glissez.
        // Machine (27) : Le plateau et le score reviennent deux de vos tours en
        // arrière, sans rendre les cartes jouées. Puis glissez.
        // Annulation (28) : Après une carte adverse, le plateau et le score reviennent
        // à votre tour précédent. Puis glissez.
        //
        // h[h.size() − n] : l'état d'il y a n actions (2 : notre tour précédent ; 4 :
        // celui d'avant). Raw(old.p) ne porte que le plateau et les scores : les mains,
        // les effets en cours et les objectifs restent ceux d'aujourd'hui, puisque
        // `make` part de s. Annulation est la même carte, jouable seulement après une
        // carte adverse.
        case MACHINE2: case MACHINE4: case ANNULATION: {
            int n = c == MACHINE4 ? 4 : 2;
            if (int(h.size()) < n) break;
            if (c == ANNULATION && !s.lastcard[opp]) break;
            const St& old = h[h.size() - n];
            if (old.p.current_player() != side) break;
            if (forbid) break;   // sous un bouclier : pas de retour en arrière (la zone ne tiendrait pas)
            Effects eff{{Raw(old.p), {-1, -1}}};
            before_move(c, eff);
            break;
        }

        // Zugzwang (29) : Passez et marquez 1 point.
        // Zugzwang (30) : Passez sans marquer de point.
        //
        // Une Sommation oblige à bouger : pas de passe possible. L'action compte comme
        // une carte jouée, pas comme une passe : elle ne rapproche pas la fin.
        case ZUGZWANG1: case ZUGZWANG0: {
            if (active_forced(r) >= 0) break;
            Raw q = r;
            out.push_back(make(q, c, c == ZUGZWANG1 ? 1 : 0));
            break;
        }

        // Éclat (31) : Fermez une case libre de votre choix, puis glissez.
        //
        // Un effet par case libre.
        case ECLAT: {
            Effects eff;
            for (uint64_t t = fr & ~forbid; t; t &= t - 1) {
                int x = std::countr_zero(t);
                Raw q = r; q.hole |= bit(x);
                eff.push_back({q, {int8_t(x), -1}});
            }
            before_move(c, eff);
            break;
        }

        // Passerelle (32) : Rouvrez un trou à côté d'une de vos pièces, hors diagonale,
        // puis glissez.
        //
        // d ∈ {0, 2, 4, 6} : les voisines en ligne ou en colonne seulement.
        case PASSERELLE: {
            Effects eff;
            uint64_t my_orth = 0;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                const int p = std::countr_zero(bb);
                for (int d : {0, 2, 4, 6}) if (int nb = ahead(p, d, 1); nb >= 0) my_orth |= bit(nb);
            }
            for (uint64_t t = r.hole & my_orth & ~forbid; t; t &= t - 1) {
                int x = std::countr_zero(t);
                Raw q = r; q.hole &= ~bit(x);
                eff.push_back({q, {int8_t(x), -1}});
            }
            before_move(c, eff);
            break;
        }

        // Décalage (33) : Glissez. Près de l'arrivée, rouvrez un trou et fermez une
        // case libre voisine.
        //
        // x : un trou voisin de b, rouvert ; y : une case libre voisine de b, fermée.
        case DECALAGE: {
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

        // Saut d’axe (34) : Sautez de 2 ou 3 cases sur un axe horizontal ou vertical
        // vers une case libre.
        //
        // Ce qui se trouve entre le départ et l'arrivée n'est pas regardé.
        case SAUT_AXE: {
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

        // Entrave (35) : Fermez deux libertés d'une pièce adverse qui en a au moins
        // trois, puis glissez.
        //
        // lib_all : toutes les libertés de la pièce e (il en faut 3) ; lib : celles
        // qu'on a le droit de fermer (il en faut 2). seen : deux pièces adverses
        // voisines partagent des paires de cases, comptées une seule fois.
        case ENTRAVE: {
            Effects eff;
            std::array<uint64_t, 64> seen{};   // seen[x], bit y : la paire {x, y} est déjà dans eff
            for (uint64_t bb = r.pc[opp]; bb; bb &= bb - 1) {   // chaque pièce adverse e
                int e = std::countr_zero(bb);
                uint64_t lib_all = AROUND8[e] & fr;
                if (std::popcount(lib_all) < 3) continue;
                uint64_t lib = lib_all & ~forbid;
                if (std::popcount(lib) < 2) continue;
                for (uint64_t t1 = lib; t1; t1 &= t1 - 1)
                    // t1 & (t1 − 1) : les cases APRÈS x, donc chaque paire une seule fois
                    for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                        int x = std::countr_zero(t1), y = std::countr_zero(t2);
                        if (seen[size_t(x)] & bit(y)) continue;
                        seen[size_t(x)] |= bit(y);
                        Raw q = r; q.hole |= bit(x) | bit(y);   // fermer une case : en faire un trou
                        eff.push_back({q, {int8_t(x), int8_t(y)}});
                    }
            }
            before_move(c, eff);
            break;
        }

        // Cloison (36) : Fermez deux cases libres côte à côte, dont une à 2 cases au
        // plus d'une de vos pièces, puis glissez.
        //
        // near2 : les cases à 2 cases au plus d'une de nos pièces. Une des deux cases
        // fermées doit en faire partie.
        case CLOISON: {
            Effects eff;
            uint64_t near2 = 0;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) near2 |= AROUND_R2[std::countr_zero(bb)];
            uint64_t ok = fr & ~forbid;
            for (uint64_t t1 = ok; t1; t1 &= t1 - 1) {
                int x = std::countr_zero(t1);
                for (int d : {0, 2}) { // est et nord seulement : chaque paire une fois
                    int y = ahead(x, d, 1);
                    if (y >= 0 && (ok & bit(y)) && ((bit(x) | bit(y)) & near2)) {
                        Raw q = r; q.hole |= bit(x) | bit(y);
                        eff.push_back({q, {int8_t(x), int8_t(y)}});
                    }
                }
            }
            before_move(c, eff);
            break;
        }

        // Empreinte (37) : Après votre glissade, fermez une case libre voisine de votre
        // arrivée.
        //
        // q.free() : les cases libres après la glissade.
        case EMPREINTE:
            with_slide([&](Raw& q, int a, int b, int) {
                for (uint64_t t = AROUND8[b] & q.free() & ~forbid; t; t &= t - 1) {
                    int x = std::countr_zero(t);
                    Raw z = q; z.hole |= bit(x);
                    out.push_back(make(z, c, 1, a, b, x));
                }
            });
            break;

        // Ouverture (38) : Après votre glissade, rouvrez un trou voisin de votre
        // arrivée.
        //
        // r.hole : les trous d'avant la glissade.
        case OUVERTURE:
            with_slide([&](Raw& q, int a, int b, int) {
                for (uint64_t t = AROUND8[b] & r.hole & ~forbid; t; t &= t - 1) {
                    int x = std::countr_zero(t);
                    Raw z = q; z.hole &= ~bit(x);
                    out.push_back(make(z, c, 1, a, b, x));
                }
            });
            break;

        // Choc (39) : Glissez. Décalez une pièce adverse voisine d'une case libre. Son
        // départ se ferme.
        //
        // o : une pièce adverse qui touche b ; t : une case libre à côté d'elle.
        // `slide` fait de o un trou.
        case CHOC:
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

        // Lévitation (40) : Après votre glissade, la case de départ reste libre.
        //
        // Le trou que la glissade vient de faire est rouvert.
        case LEVITATION:
            with_slide([&](Raw& q, int a, int b, int) {
                if (!blocked(bit(a))) {
                    Raw z = q; z.hole &= ~bit(a);
                    out.push_back(make(z, c, 1, a, b));
                }
            });
            break;

        // Riposte (41) : Après une carte adverse, rouvrez un trou voisin d'une de vos
        // pièces, s'il y en a. Glissez, puis l'adversaire passe son tour.
        //
        // Sans trou à rouvrir, l'effet est vide et la carte reste jouable. Le tour
        // perdu par l'adversaire est noté dans before_move.
        case RIPOSTE: {
            if (!s.lastcard[opp]) break;
            Effects eff;
            uint64_t ours = near_of(r.pc[side]);
            for (uint64_t t = r.hole & ours & ~forbid; t; t &= t - 1) {
                int x = std::countr_zero(t);
                Raw q = r; q.hole &= ~bit(x);
                eff.push_back({q, {int8_t(x), -1}});
            }
            if (eff.empty()) eff.push_back({r, {-1, -1}});
            before_move(c, eff);
            break;
        }

        // Contre-terrain (42) : Après une carte adverse, rouvrez tout ce qu'elle a
        // fermé, départ compris, et refermez ce qu'elle a rouvert, si c'est libre. Puis
        // glissez.
        //
        // h.back() : l'état d'avant l'action adverse. added : les trous qu'elle a
        // faits, son départ compris ; removed : ceux qu'elle a rouverts et qui sont
        // encore libres.
        case CONTRE_TERRAIN: {
            if (!s.lastcard[opp] || h.empty()) break;
            uint64_t prev_hole = h.back().p.empty_bitboard();
            uint64_t added = r.hole & ~prev_hole;
            uint64_t removed = prev_hole & fr;
            uint64_t changed = added | removed;
            if (!changed || blocked(changed)) break;
            Raw q = r;
            q.hole = (q.hole & ~added) | removed;
            Effects eff{{q, {-1, -1}}};
            before_move(c, eff);
            break;
        }

        // Sanction (43) : Après une carte adverse, glissez pour 4 points ou prenez 3
        // points si bloqué.
        //
        // Une glissade à 4 points (1 + 3) ; sans aucune glissade, 3 points sur place.
        case SANCTION: {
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

        // Tempo (44) : Au lieu de glisser, fermez une case libre. Marquez 1 point.
        //
        // Pas de déplacement : a = b = −1, seule la case fermée x est choisie.
        case TEMPO: {
            if (active_forced(r) >= 0) break;
            for (uint64_t t = fr & ~forbid; t; t &= t - 1) {
                int x = std::countr_zero(t);
                Raw q = r; q.hole |= bit(x);
                out.push_back(make(q, c, 1, -1, -1, x));
            }
            break;
        }

        // Sommation (45) : Glissez. Désignez une pièce adverse mobile. Elle devra
        // bouger au prochain tour adverse.
        //
        // t : une pièce adverse qui a au moins une voisine libre. forced_vs et
        // forced_sq sont lus par active_forced au tour adverse.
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

        // Sablier (46) : Au lieu de glisser, rouvrez un trou voisin d'une de vos
        // pièces. Marquez 1 point.
        //
        // Comme Tempo, mais on rouvre.
        case SABLIER: {
            if (active_forced(r) >= 0) break;
            uint64_t ours = near_of(r.pc[side]);
            for (uint64_t t = r.hole & ours & ~forbid; t; t &= t - 1) {
                int x = std::countr_zero(t);
                Raw q = r; q.hole &= ~bit(x);
                out.push_back(make(q, c, 1, -1, -1, x));
            }
            break;
        }

        // Traversée (47) : Sautez sur la case libre de votre choix sur la même rangée
        // horizontale.
        //
        // 255 << (8 × rangée) : les 8 cases de la rangée de a.
        case TRAVERSEE:
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int a = std::countr_zero(bb);
                for (uint64_t t = fr & (255ULL << (8 * rk(a))); t; t &= t - 1) jump(c, r, a, std::countr_zero(t), 0);
            }
            break;

        // Puits (48) : Rouvrez un trou voisin d'une de vos pièces, puis glissez.
        // Impact (49) : Fermez une case libre voisine d'une de vos pièces, puis
        // glissez.
        // Nasse (50) : Fermez la dernière liberté ou les deux dernières d'une pièce
        // adverse, puis glissez.
        // Taquin (51) : Déplacez un trou voisin d'une de vos pièces sur une case libre
        // qui touche ce trou et une de vos pièces, puis glissez.
        // Réparation (53) : Rouvrez un trou créé par la dernière carte adverse, puis
        // glissez.
        //
        // near : les voisines de nos pièces, où tout se passe pour Puits, Impact et
        // Taquin. Réparation regarde partout, mais seulement les trous qui n'existaient
        // pas avant la carte adverse. Impact ferme une case libre, les autres rouvrent
        // un trou : dans les deux cas, q.hole ^= bit(x) inverse l'état de la case.
        case PUITS: case IMPACT: case NASSE: case TAQUIN: case REPARATION: {
            Effects eff;
            uint64_t near = near_of(r.pc[side]);
            if (c == REPARATION) {
                if (!s.lastcard[opp] || h.empty()) break;   // un contre : seulement juste après une carte adverse
                // h.back() : le plateau d'avant cette carte. Tout sauf les trous qui existaient déjà
                near = ~h.back().p.empty_bitboard();
            }
            if (c == NASSE) {
                for (uint64_t bb = r.pc[opp]; bb; bb &= bb - 1) {
                    int x = std::countr_zero(bb);   // Nasse : la pièce visée x
                    uint64_t z = fr & AROUND8[x];   // et ses voisines libres, qu'on ferme toutes
                    if (z && std::popcount(z) <= 2 && !blocked(z)) { Raw q = r; q.hole |= z; eff.push_back({q, {int8_t(x), -1}}); }
                }
            } else
                // Les quatre autres : une case v dont on inverse l'état.
                for (uint64_t v = near & ~forbid & (c == IMPACT ? fr : r.hole); v; v &= v - 1) {
                    int x = std::countr_zero(v);
                    Raw q = r; q.hole ^= bit(x);
                    if (c != TAQUIN) eff.push_back({q, {int8_t(x), -1}});   // Puits, Impact, Réparation : c'est tout
                    else
                        // Taquin : le trou x vient d'être rouvert, il se referme en y
                        for (uint64_t t = AROUND8[x] & near & fr & ~forbid; t; t &= t - 1) {
                            int y = std::countr_zero(t);
                            Raw z = q; z.hole |= bit(y);
                            eff.push_back({z, {int8_t(x), int8_t(y)}});
                        }
                }
            before_move(c, eff);
            break;
        }

        // Galerie (52) : Glissez, puis rouvrez les deux trous alignés juste devant
        // votre arrivée.
        //
        // x et y : les deux cases devant l'arrivée ; il faut deux trous (m & r.hole ==
        // m).
        case GALERIE:
            with_slide([&](Raw& q, int a, int b, int d) {
                int x = ahead(b, d, 1), y = ahead(b, d, 2);
                if (x < 0 || y < 0) return;
                uint64_t m = bit(x) | bit(y);
                if ((m & r.hole) != m || blocked(m)) return;
                Raw z = q; z.hole ^= m;
                out.push_back(make(z, c, 1, a, b, x, y));
            });
            break;

        // Attente (54) : S'il reste un nombre impair de cases libres, passez et marquez
        // 1 point.
        //
        // Le nombre de cases libres doit être impair.
        case ATTENTE_PARITE:
            if (std::popcount(fr) % 2 && active_forced(r) < 0) out.push_back(make(r, c, 1));
            break;

        // Attente (55) : Passez votre tour et marquez 2 points.
        case ATTENTE2:
            if (active_forced(r) < 0) out.push_back(make(r, c, 2));
            break;

        // Accélération (56) : Si le nombre de cases libres est pair, votre glissade
        // rapporte 2 points.
        //
        // Le nombre de cases libres doit être pair, avant la glissade.
        case ACCELERATION:
            if (std::popcount(fr) % 2 == 0)
                with_slide([&](Raw& q, int a, int b, int) { out.push_back(make(q, c, 2, a, b)); });
            break;

        // Embargo (57 à 61) : glissez ; pendant 2, 4 ou 6 tours adverses, une carte
        // adverse vous donne 2 points (57, 60, 61), est interdite (58), ou coûte le
        // tour suivant (59).
        //
        // kind : la pénalité (voir St::emb_kind). `make` et `children` l'appliquent.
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

        // Directions (62 à 66) : glissez ; pendant 3 ou 4 tours, l'adversaire (62, 63,
        // 66) ou les deux camps (64, 65) glissent seulement en ligne ou colonne (62,
        // 64), en diagonale (63, 65), ou de deux cases au plus (66).
        //
        // 0x55 = 01010101 en binaire : les directions paires, lignes et colonnes ; 0xAA
        // : les impaires, les diagonales. `slides` lit dirs et maxlen.
        case TOUR_ADV: case FOU_ADV: case TOUR_TOUS: case FOU_TOUS: case LENTEUR: {
            uint8_t dirs = c == TOUR_ADV || c == TOUR_TOUS ? 0x55 : c == FOU_ADV || c == FOU_TOUS ? 0xAA : 0xFF;
            uint8_t len = c == LENTEUR ? 2 : 7;   // 7 : aucune limite, le plateau a 8 cases
            int turns = c == TOUR_TOUS || c == FOU_TOUS ? 4 : 3;
            bool both = c == TOUR_TOUS || c == FOU_TOUS;
            with_slide([&](Raw& q, int a, int b, int) {
                Child ch = make(q, c, 1, a, b);
                for (int t : {opp, side}) {
                    if (t == side && !both) continue;   // nous ne sommes touchés que par les cartes « les deux »
                    // après `make`, qui vient de retirer un tour aux effets de `side` : le nôtre commence entier
                    ch.s.dirs[t] = dirs; ch.s.maxlen[t] = len; ch.s.restr_turns[t] = uint8_t(turns);
                }
                out.push_back(ch);
            });
            break;
        }

        // Abnégation (67 à 69) : fermez jusqu'à 2, 3 ou toutes les cases libres autour
        // d'une de vos pièces, rouvrez autant de trous autour des autres, puis glissez.
        //
        // Deux façons de choisir les cases :
        //   • l'arbre les choisit une par une (options) : toutes les combinaisons sont
        //     possibles, et `picks` contient ici celle qu'il a choisie ;
        //   • sans choix (les parties finies au hasard, et `children`), on ne propose qu'un
        //     effet par pièce et par nombre de cases k : les k cases que la mobilité préfère.
        // Pourquoi pas des cases au hasard dans les parties ? La carte y ferait perdre, la
        // garder en main paraîtrait mauvais, et l'IA la jouerait trop tôt (mesuré :
        // Abnégation (2) contre Cage, 39 % de victoires au lieu de 61 %).
        case ABNEGATION2: case ABNEGATION3: case ABNEGATION_TOUT: {
            const int kmax = trades_of(c);
            Effects eff;
            if (picks) {
                eff.push_back({traded(*picks), {-1, -1}});
                before_move(c, eff);
                break;
            }
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                int pce = std::countr_zero(bb);   // la pièce qui se sacrifie
                const auto [give, take] = trade(r, pce);
                // Les cases de m, la meilleure d'abord. On inverse chaque case seule (libre ↔ trou), et
                // on compte nos glissades moins celles de l'adversaire. Le signe − : sort range du plus petit au plus grand.
                auto ranked = [&](uint64_t m) {
                    std::vector<std::pair<int, int>> v;
                    for (uint64_t t = m; t; t &= t - 1) {
                        int x = std::countr_zero(t);
                        Raw q = r; q.hole ^= bit(x);
                        v.push_back({-mobility(q, side), x});
                    }
                    std::sort(v.begin(), v.end());
                    return v;
                };
                auto g = ranked(give), t = ranked(take);   // g : à fermer, t : à rouvrir
                // on ferme autant qu'on rouvre : la plus courte des deux listes décide
                int kk = std::min({kmax, int(g.size()), int(t.size())});
                for (int k = 1; k <= kk; k++) {
                    Raw q = r;
                    // l'effet k : fermer les k premières de g, rouvrir les k premières de t
                    for (int i = 0; i < k; i++) q.hole = (q.hole | bit(g[i].second)) & ~bit(t[i].second);
                    eff.push_back({q, {int8_t(pce), int8_t(k)}});   // l'action se note « telle pièce, k cases »
                }
            }
            before_move(c, eff);
            break;
        }

        // Objectifs déclarés (71 Alignement, 73 Geôlier, 76 Territoire) : glissez, puis
        // l'objectif est actif ; 2 points quand il est atteint.
        //
        // L'objectif peut être déjà atteint à cet instant : check_objectives le
        // vérifie.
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

        // Cibles (77) : Visez deux cases libres accessibles, puis glissez. Visitez les
        // deux pour 2 points.
        //
        // Avec `picks`, seulement les glissades : les mêmes pour toutes les paires, elles ne
        // sont générées qu'une fois, et set_squares pose les cibles après. Sinon, toutes les
        // paires des cases que nos pièces atteignent, les plus ouvertes d'abord.
        case CIBLES: {
            if (picks) { with_slide([&](Raw& q, int a, int b, int) { out.push_back(make(q, c, 1, a, b)); }); break; }
            const uint64_t att = reach(side);
            std::vector<std::pair<int, uint64_t>> pairs;
            for (uint64_t t1 = att; t1; t1 &= t1 - 1)
                for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                    int x = std::countr_zero(t1), y2 = std::countr_zero(t2);
                    // le nombre de voisines libres des deux cases ; − : les plus ouvertes d'abord
                    pairs.push_back({-(std::popcount(AROUND8[x] & fr) + std::popcount(AROUND8[y2] & fr)), bit(x) | bit(y2)});
                }
            std::sort(pairs.begin(), pairs.end());
            for (auto& [v, tg] : pairs)   // tg : un bitboard des deux cases
                with_slide([&](Raw& q, int a, int b, int) {
                    // la plus petite case de tg, puis la plus grande
                    Child ch = make(q, c, 1, a, b, std::countr_zero(tg), 63 - std::countl_zero(tg));
                    ch.s.obj[side] |= O_CIBLES;
                    ch.s.targets[side] = tg;
                    ch.s.reached[side] = 0;
                    check_objectives(ch.s, side);   // la glissade qu'on vient de faire peut déjà en visiter une
                    out.push_back(ch);
                });
            break;
        }

        // Roi (78 à 81) : glissez et visez une pièce adverse ; si elle perd toutes ses
        // libertés pendant les 3 ou 5 prochains tours adverses, vous gagnez la partie.
        //
        // near : Roi 78 et 79 visent une pièce à 1 ou 2 libertés, 80 et 81 une pièce à
        // 3 ou plus. La suite est dans after_action (décompte, victoire) et
        // follow_kings (la pièce visée bouge). La campagne decks2 exclut 78 et 79.
        case ROI_PROCHE3: case ROI_PROCHE5: case ROI_LOIN3: case ROI_LOIN5: {
            bool near = c == ROI_PROCHE3 || c == ROI_PROCHE5;
            int turns = c == ROI_PROCHE3 || c == ROI_LOIN3 ? 3 : 5;
            with_slide([&](Raw& q, int a, int b, int) {
                uint64_t qfr = q.free();   // les cases libres APRÈS notre glissade : elle a pu en prendre une à la pièce visée
                for (uint64_t bb = q.pc[opp]; bb; bb &= bb - 1) {
                    int t = std::countr_zero(bb), lib = std::popcount(AROUND8[t] & qfr);   // la pièce visée t, et ses libertés
                    if (lib == 0 || (near ? lib > 2 : lib < 3)) continue;   // déjà enfermée, ou pas la bonne sorte de cible
                    Child ch = make(q, c, 1, a, b, t);
                    if (ch.s.hunt_won >= 0) continue;   // un Roi déjà en cours finit la partie avec cette glissade
                    ch.s.king[side] = uint8_t(t);
                    ch.s.king_turns[side] = uint8_t(turns);   // les tours ADVERSES qu'il lui reste pour garder une liberté
                    out.push_back(ch);
                }
            });
            break;
        }

        // Zone interdite (82 à 85) : choisissez 2 ou 3 cases libres, puis glissez ;
        // pendant 3 ou 5 tours, l'adversaire ne peut ni s'y arrêter ni les traverser.
        //
        // Les cases se choisissent parmi celles que l'adversaire atteint. Notre pièce peut
        // s'arrêter sur l'une d'elles : la zone a alors une case de moins.
        //
        // Avec `picks` (l'arbre, les parties finies au hasard), seulement les glissades,
        // comme pour Cibles : toutes les zones sont possibles. Sans lui (`children`), elles
        // seraient trop nombreuses : on ne forme que celles des 6 cases dont la fermeture
        // nous rapporte le plus en mobilité (15 zones de 2 cases, 20 de 3).
        case ZONE2_3: case ZONE2_5: case ZONE3_3: case ZONE3_5: {
            int y = squares_of(c);   // le nombre de cases de la zone
            int turns = c == ZONE2_3 || c == ZONE3_3 ? 3 : 5;
            if (picks) { with_slide([&](Raw& q, int a, int b, int) { out.push_back(make(q, c, 1, a, b)); }); break; }
            const uint64_t att = reach(opp);
            std::vector<std::pair<int, int>> one;   // 1. chaque case atteignable, seule : (− ce qu'elle nous rapporte, la case)
            for (uint64_t t = att; t; t &= t - 1) {
                Raw q = r; q.hole |= t & -t;   // pour l'adversaire, une case interdite est comme un trou : on la note ainsi
                one.push_back({-mobility(q, side), std::countr_zero(t)});
            }
            std::sort(one.begin(), one.end());
            if (one.size() > 6) one.resize(6);   // 2. les six meilleures
            if (int(one.size()) < y) break;   // l'adversaire atteint trop peu de cases : la carte ne se joue pas
            std::vector<std::pair<int, uint64_t>> zones;   // 3. les zones formées avec elles, notées ensemble
            int n = int(one.size());
            auto add = [&](uint64_t z) { Raw q = r; q.hole |= z; zones.push_back({-mobility(q, side), z}); };
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++) {
                    uint64_t z = bit(one[i].second) | bit(one[j].second);
                    if (y == 2) add(z);   // zone de 3 : une troisième case, après les deux premières
                    else for (int k = j + 1; k < n; k++) add(z | bit(one[k].second));
                }
            std::sort(zones.begin(), zones.end());
            for (auto& [v, z] : zones)   // 4. chaque zone, après chaque glissade
                with_slide([&](Raw& q, int a, int b, int) {
                    Child ch = make(q, c, 1, a, b, std::countr_zero(z), 63 - std::countl_zero(z));
                    ch.s.zone[opp] = z & ~q.pc[side];   // notre pièce s'y est arrêtée : ce n'est plus une case libre
                    ch.s.zone_turns[opp] = uint8_t(turns);
                    out.push_back(ch);
                });
            break;
        }

        // Joker (93) : Copiez une carte déjà jouée par l'adversaire et appliquez son
        // effet.
        // Joker (94) : Jouez une copie d'une carte de la main adverse, hors Joker et
        // permanentes.
        //
        // pool : les cartes copiables, sans les Jokers (pendant le repos, les contres
        // seulement : le Joker suit la règle de la carte copiée). On génère les actions de la
        // carte copiée c2 comme si elle était à nous, puis on corrige : c'est le Joker
        // qui quitte la main, et notre propre exemplaire de c2, si nous l'avons, y
        // reste.
        case JOKER_PAQUET: case JOKER_MAIN: {
            Hand pool = (c == JOKER_PAQUET ? s.played[opp] : s.hand[opp]) & ~(hbit(JOKER_PAQUET) | hbit(JOKER_MAIN)) & allowed(s, side);
            for (Hand hh = pool; hh; hh &= hh - 1) {
                int c2 = hctz(hh);
                if (only_copy && c2 != only_copy) continue;
                size_t i0 = out.size();   // les actions ajoutées à partir d'ici sont celles de c2
                card(uint8_t(c2));   // un appel récursif, une seule fois : c2 n'est pas un Joker
                for (size_t i = i0; i < out.size(); i++) {
                    out[i].s.hand[side] &= ~hbit(c);   // le Joker quitte la main
                    if (s.hand[side] & hbit(c2)) out[i].s.hand[side] |= hbit(c2);   // notre propre exemplaire reste
                    out[i].s.played[side] = s.played[side] | hbit(c);
                    out[i].card = c;
                    out[i].copy = uint8_t(c2);
                    out[i].s.lastid[side] = uint8_t(c2);   // un contre répond à la carte copiée, pas au Joker
                }
            }
            break;
        }

        // Échange (95) : Glissez une pièce adverse. À son tour, l'adversaire glisse une
        // des vôtres. Chaque point va au propriétaire de la pièce déplacée.
        // Échange (96) : Glissez une pièce adverse. À son tour, l'adversaire glisse une
        // des vôtres. Chaque point va à celui qui glisse.
        //
        // Après notre action, le prochain tour adverse est aussi un échange : swap_vs,
        // lu par children.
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

        // Rappel (97) : Si la carte adverse vient de déplacer une pièce au lieu de
        // glisser, renvoyez-la et fermez son arrivée. +1 point, puis glissez.
        // Maçon (98) : Rouvrez les cases que la carte adverse vient de fermer. Fermez
        // une case libre à côté d'une pièce adverse, puis glissez.
        // Éboulement (99) : Refermez les trous que la carte adverse vient de rouvrir,
        // s'ils sont encore libres, puis glissez.
        // Ancrage (100) : Remettez à leur place vos pièces déplacées par la carte
        // adverse. +1 point, puis glissez.
        //
        // prev : la position avant la dernière action adverse. gone : la case que sa
        // pièce a quittée ; came : celle où elle est arrivée.
        case RAPPEL: case MACON: case EBOULEMENT: case ANCRAGE: {
            if (!s.lastcard[opp] || h.empty()) break;
            const Raw prev(h.back().p);   // avant la dernière action adverse
            uint64_t gone = prev.pc[opp] & ~r.pc[opp], came = r.pc[opp] & ~prev.pc[opp];
            Effects eff;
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
                uint64_t near = near_of(q0.pc[opp]);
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

        // Libération (101) : Levez les effets adverses en cours qui vous touchent, puis
        // glissez.
        //
        // free_s : l'état sans les effets que nous subissons. On y génère les glissades
        // ordinaires, puis chacune est marquée comme une carte.
        case LIBERATION: {
            // subissons-nous quelque chose ? Le Roi adverse compte : c'est notre pièce qu'il vise.
            bool any = s.emb_turns[side] || s.restr_turns[side] || s.zone_turns[side] || s.off_turns[side]
                    || s.king_turns[opp] || s.forced_vs == side || s.shield_vs == side;
            if (!any) break;
            St free_s = s;   // 1. le même état, tous nos effets levés
            // 255 : les 8 directions permises ; 7 : toutes les longueurs
            free_s.emb_turns[side] = 0; free_s.restr_turns[side] = 0; free_s.dirs[side] = 255; free_s.maxlen[side] = 7;
            free_s.zone_turns[side] = 0; free_s.zone[side] = 0; free_s.off_turns[side] = 0; free_s.off[side] = 0;
            free_s.king_turns[opp] = 0; free_s.king[opp] = 64;
            if (free_s.forced_vs == side) { free_s.forced_vs = 2; free_s.forced_sq = 64; }
            if (free_s.shield_vs == side) { free_s.shield_vs = 2; free_s.shield = 0; }
            std::vector<Child> tmp;
            Gen g(free_s, h, tmp);   // 2. les glissades de cet état : un second générateur, avec ses propres limites
            g.normal();
            for (auto& ch : tmp) {   // 3. ce que `make` fait pour une carte, refait à la main : `normal` a joué sans carte
                ch.card = c;
                ch.s.hand[side] &= ~hbit(c); ch.s.played[side] |= hbit(c);
                // lastcard, lastid : pour les contres adverses ; pas de repos, c'est un contre
                ch.s.lastcard[side] = 1; ch.s.lastid[side] = c;
                out.push_back(ch);
            }
            break;
        }

        // Sabotage (102) : Annulez un objectif adverse connu encore inachevé, puis
        // glissez.
        //
        // todo : ses objectifs actifs pas encore atteints, un par un.
        case SABOTAGE: {
            uint8_t todo = s.obj[opp] & ~s.obj_done[opp];
            if (!todo) break;
            for (int o = 1; o < 256; o <<= 1) {   // un bit d'Obj après l'autre
                if (!(todo & o)) continue;
                with_slide([&](Raw& q, int a, int b, int) {
                    Child ch = make(q, c, 1, a, b);
                    ch.s.obj[opp] &= uint8_t(~o);   // l'objectif disparaît : il ne pourra plus être atteint
                    if (o == O_CIBLES) ch.s.targets[opp] = 0;   // ses deux cases ne servent plus
                    out.push_back(ch);
                });
            }
            break;
        }

        // Cadrans (89 à 92) : glissez, puis choisissez deux quarts du plateau ; pendant
        // 3 ou 5 tours, les deux camps (89, 90) ou l'adversaire (91, 92) ne jouent que
        // là.
        //
        // Q : les quatre quarts (a1-d4, e1-h4, a5-d8, e5-h8) ; 6 paires possibles.
        // inactive : les deux autres quarts, interdits aux camps visés.
        case CADRANS_TOUS3: case CADRANS_TOUS5: case CADRANS_ADV3: case CADRANS_ADV5: {
            bool both = c == CADRANS_TOUS3 || c == CADRANS_TOUS5;
            int turns = c == CADRANS_TOUS3 || c == CADRANS_ADV3 ? 3 : 5;
            // 0x0F : quatre cases d'une rangée, colonnes a à d ; 0xF0 : colonnes e à h. Quatre rangées
            // de suite font un quart ; << 32 le monte de quatre rangées.
            const uint64_t Q[4] = {0x0F0F0F0FULL, 0xF0F0F0F0ULL, 0x0F0F0F0FULL << 32, 0xF0F0F0F0ULL << 32};
            for (int i = 0; i < 4; i++)
                for (int j = i + 1; j < 4; j++) {
                    uint64_t inactive = ~(Q[i] | Q[j]);
                    with_slide([&](Raw& q, int a, int b, int) {
                        // un quart se note par sa première case : a1, e1, a5 ou e5
                        Child ch = make(q, c, 1, a, b, std::countr_zero(Q[i]), std::countr_zero(Q[j]));
                        for (int t : {opp, side}) {
                            if (t == side && !both) continue;   // 89 et 90 seulement nous touchent aussi
                            ch.s.off[t] = inactive; ch.s.off_turns[t] = uint8_t(turns);
                        }
                        out.push_back(ch);
                    });
                }
            break;
        }
        default: break;   // Blindages et objectifs permanents : ils ne se jouent pas
        }
        // La carte est un contre jouable, et l'adversaire a un Blindage : le contre échoue.
        // Toutes ses actions n'en font plus qu'une.
        if (out.size() > from)
            if (int bl = blindage_for(c, s.hand[opp])) { out.resize(from); out.push_back(failed(c, bl)); }
    }
};

// =============================================================================
//  5. TOUTES LES ACTIONS D'UN TOUR
// =============================================================================
void children(const St& s, const Hist& h, bool cards, std::vector<Child>& out) {
    out.clear();
    const int side = s.p.current_player();
    // Une passe. counts : compte-t-elle pour la fin (deux de suite) ?
    auto pass = [&](bool counts) {
        Child c; c.s = s;
        c.s.frozen &= uint8_t(~(1 << side));   // le tour gelé est consommé
        c.s.p.play(Move::none());
        after_action(c.s, side, false, true, counts);
        out.push_back(c);
    };
    // Givre, Riposte, Embargo 59 : le tour est perdu. Cette passe ne compte pas pour la
    // fin de partie.
    if (s.frozen & (1 << side)) { pass(false); return; }
    Gen g(s, h, out);
    // Échange : ce tour est la glissade d'une pièce adverse, sans carte.
    if (s.swap_vs == side) {
        g.enemy_slides(1 - side, s.swap_owner, NONE, [&](const Child& c) { out.push_back(c); });
        if (out.empty()) pass(true);
        return;
    }
    g.normal();
    const bool any_slide = !out.empty();
    const bool no_card = s.emb_turns[side] && s.emb_kind[side] == 1;      // Embargo 58
    // Les cartes permises à ce tour. Un Joker est toujours essayé : c'est la carte copiée
    // qui doit être permise.
    if (cards)
        for (Hand hand = s.hand[side] & (allowed(s, side) | hbit(JOKER_PAQUET) | hbit(JOKER_MAIN)); hand; hand &= hand - 1) g.card(uint8_t(hctz(hand)));
    // Sans glissade, la passe est toujours permise, même avec une carte jouable. Elle
    // compte pour la fin, sauf si le camp est seulement empêché pour un temps : il
    // attend de pouvoir jouer une carte, ou une restriction lui interdit de bouger.
    if (!any_slide) {
        const bool waits = (s.rest[side] || no_card) && s.hand[side];
        pass(!waits && !s.restr_turns[side] && !s.zone_turns[side] && !s.off_turns[side]);
    }
}

void card_children(const St& s, const Hist& h, int card, bool lazy, std::vector<Child>& out, int copy, const Picks* picks) {
    out.clear();
    Gen g(s, h, out);
    g.lazy = lazy;
    g.only_copy = copy;
    g.picks = picks;
    g.card(uint8_t(card));
}

void effect_children(const St& s, const Hist& h, const Child& lz, std::vector<Child>& out) {
    out.clear();
    Gen g(s, h, out);
    g.only = &lz;
    g.only_copy = lz.copy;
    g.card(lz.card);
}

void next_squares(const St& s, int c, const Picks& p, std::vector<int>& to) {
    static const Hist none;
    static thread_local std::vector<Child> unused;
    Gen(s, none, unused).options(c, p, to);
}

bool random_squares(const St& s, int c, std::mt19937_64& rng, Picks& p) {
    static const Hist none;
    static thread_local std::vector<Child> unused;
    const Gen g(s, none, unused);
    uint64_t m = g.reach(c == CIBLES ? g.side : g.opp), chosen = 0;
    if (std::popcount(m) < squares_of(c)) return false;
    for (int k = squares_of(c); k; k--) {              // la j-ième case de m, puis on l'enlève de m
        uint64_t t = m;
        for (int j = int(rng() % uint64_t(std::popcount(m))); j; j--) t &= t - 1;
        chosen |= t & -t; m ^= t & -t;
    }
    for (; chosen; chosen &= chosen - 1) p.add(std::countr_zero(chosen));
    return true;
}

void ordinary_slides(const St& s, std::vector<Slide>& out) {
    out.clear();
    const int side = s.p.current_player();
    if ((s.frozen & (1 << side)) || s.swap_vs == side) return;
    static const Hist none;
    static thread_local std::vector<Child> unused;
    Gen g(s, none, unused);
    const Raw r(s.p);
    if (!s.restr_turns[side] && !g.forbid && s.forced_vs != side) {
        // Le cas courant, aucun effet en cours : les tables magiques du moteur donnent
        // d'un coup toutes les arrivées d'une pièce, dans l'ordre des cases.
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
            const int a = std::countr_zero(bb);
            for (uint64_t t = attacks_bb(Square(a), r.occ()) & r.free(); t; t &= t - 1)
                out.push_back({int8_t(a), int8_t(std::countr_zero(t))});
        }
    } else {
        g.slides(r, [&](int a, int b, int) { out.push_back({int8_t(a), int8_t(b)}); });
    }
}

// =============================================================================
//  6. UNE CARTE EST-ELLE JOUABLE ? (SANS GÉNÉRER SES ACTIONS)
// =============================================================================
//
// La recherche pose cette question pour chaque carte, à chaque nœud. Générer les
// 60 000 actions de Météores pour répondre « oui » serait absurde. La question
// devient : y a-t-il au moins un effet permis, et après lui une glissade ?
//
// Trois raccourcis, avec `steps`, les cases libres et permises voisines d'une de
// nos pièces (les premiers pas des glissades) :
//   • une glissade existe si et seulement si steps n'est pas vide : la première
//     case d'une glissade suffit ;
//   • une carte qui ferme k cases laisse forcément une glissade si steps a plus de
//     k cases ;
//   • une carte qui ne fait que rouvrir des trous n'enlève jamais une glissade.
// Hors de ces cas, on essaie les effets un par un, jusqu'au premier qui convient.
//
// Une règle changée dans Gen::card doit l'être ici aussi : le test compare les deux.
namespace {
struct Playable {
    const St& s;
    const Hist& h;
    const Raw r;
    const int side, opp;
    const uint64_t off, forbid, fr;
    int forced;                        // la pièce sommée, −1 : aucune
    uint64_t steps;                    // les premiers pas possibles
    bool can_slide;

    Playable(const St& s_, const Hist& h_)
        : s(s_), h(h_), r(s.p), side(s.p.current_player()), opp(1 - side),
          off(s.off_turns[side] ? s.off[side] : 0),
          forbid((s.shield_vs == side ? s.shield : 0) | (s.zone_turns[side] ? s.zone[side] : 0) | off),
          fr(r.free()) {
        forced = forced_in(r);
        steps = first_steps(r);
        can_slide = steps != 0;
    }
    int forced_in(const Raw& q) const {
        if (s.forced_vs != side || !(q.pc[side] & bit(s.forced_sq))) return -1;
        return AROUND8[s.forced_sq] & q.free() & ~forbid ? s.forced_sq : -1;
    }
    // Les premiers pas de nos glissades sur le plateau q. `limited` : sauf Libération,
    // qui lève les restrictions.
    uint64_t first_steps(const Raw& q) const {
        const int fs = forced_in(q);
        const uint64_t pcs = (fs >= 0 ? bit(fs) : q.pc[side]) & ~off;
        const uint64_t ok = q.free() & ~forbid;
        if (s.dirs[side] == 255) return near_of(pcs) & ok;
        uint64_t m = 0;
        for (uint64_t bb = pcs; bb; bb &= bb - 1)
            for (int d = 0; d < 8; d++)
                if (s.dirs[side] >> d & 1)
                    if (const int t = ahead(std::countr_zero(bb), d, 1); t >= 0) m |= bit(t) & ok;
        return m;
    }
    bool slide_on(const Raw& q) const { return first_steps(q) != 0; }
    // Reste-t-il une glissade après avoir fermé ces cases ? rouvert ces trous ?
    bool after_closing(uint64_t m) const { Raw q = r; q.hole |= m; return slide_on(q); }
    bool after_opening(uint64_t m) const { Raw q = r; q.hole &= ~m; return slide_on(q); }

    // Une case (ou une paire) de `cells` convient-elle ? f reçoit un bitboard.
    template <class F> static bool any_one(uint64_t cells, F f) {
        for (uint64_t t = cells; t; t &= t - 1) if (f(t & -t)) return true;
        return false;
    }
    template <class F> static bool any_pair(uint64_t cells, F f) {
        for (uint64_t t1 = cells; t1; t1 &= t1 - 1)
            for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) if (f((t1 & -t1) | (t2 & -t2))) return true;
        return false;
    }
    // Le dernier recours : générer (les effets seulement) et regarder s'il y a quelque chose.
    bool by_generating(int c) const {
        static thread_local std::vector<Child> out;
        card_children(s, h, c, true, out);
        return !out.empty();
    }
    bool card(int c) const;
};

bool Playable::card(int c) const {
    const int n_steps = std::popcount(steps);
    const uint64_t ours = near_of(r.pc[side]);         // les voisines de nos pièces
    const bool after_card = s.lastcard[opp] && !h.empty();
    switch (c) {
    // Une glissade suffit.
    case GIVRE: case BOUCLIER1: case BOUCLIER2:
    case EMBARGO4_PTS: case EMBARGO4_CARTE: case EMBARGO4_TOUR: case EMBARGO2_PTS: case EMBARGO6_PTS:
    case TOUR_ADV: case FOU_ADV: case TOUR_TOUS: case FOU_TOUS: case LENTEUR:
    case ALIGN_DECL: case GEOLIER_DECL: case TERRITOIRE_DECL:
    case CADRANS_TOUS3: case CADRANS_TOUS5: case CADRANS_ADV3: case CADRANS_ADV5:
        return can_slide;
    case ACCELERATION: return can_slide && std::popcount(fr) % 2 == 0;   // seulement avec un nombre pair de cases libres
    case SABOTAGE: return can_slide && (s.obj[opp] & ~s.obj_done[opp]);
    case SANCTION: return s.lastcard[opp];             // jouable même sans glissade

    // Rien à glisser.
    case ZUGZWANG1: case ZUGZWANG0: case ATTENTE2: return forced < 0;   // une pièce sommée doit bouger : on ne peut pas passer
    case ATTENTE_PARITE: return forced < 0 && std::popcount(fr) % 2 != 0;
    case TEMPO: return forced < 0 && (fr & ~forbid);
    case SABLIER: return forced < 0 && (r.hole & ours & ~forbid);
    case SAUT_LIBRE: return ((forced >= 0 ? bit(forced) : r.pc[side]) & ~off) && (fr & ~forbid);

    // Fermer des cases, puis glisser.
    case METEORES: {
        const uint64_t ok = fr & ~forbid;
        if (std::popcount(ok) < 2) return false;
        // 2 cases fermées en laissent une si nous avons 3 premiers pas ; sinon on essaie les paires
        return n_steps >= 3 || any_pair(ok, [&](uint64_t m) { return after_closing(m); });
    }
    case ECLAT: case IMPACT: {
        const uint64_t ok = fr & ~forbid & (c == IMPACT ? ours : ~0ULL);   // ~0ULL : tout le plateau (Éclat)
        return ok && (n_steps >= 2 || any_one(ok, [&](uint64_t m) { return after_closing(m); }));
    }
    case ENTRAVE:
        return any_one(r.pc[opp], [&](uint64_t piece) {
            const uint64_t lib = AROUND8[std::countr_zero(piece)] & fr;
            // lib : les libertés de la pièce ; deux d'entre elles, permises, à fermer
            return std::popcount(lib) >= 3 && any_pair(lib & ~forbid, [&](uint64_t m) { return after_closing(m); });
        });
    case CAGE: case NASSE:
        return any_one(r.pc[opp], [&](uint64_t piece) {
            const uint64_t lib = AROUND8[std::countr_zero(piece)] & fr;
            // toutes ses libertés à la fois : une seule interdite, et la carte ne s'applique pas à elle
            return lib && std::popcount(lib) <= (c == CAGE ? 4 : 2) && !(lib & forbid) && after_closing(lib);
        });
    case CLOISON: {
        uint64_t near2 = 0;
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) near2 |= AROUND_R2[std::countr_zero(bb)];
        const uint64_t ok = fr & ~forbid;
        return any_one(ok, [&](uint64_t x) {
            for (int d : {0, 2}) {   // la voisine à droite ou au-dessus : chaque paire côte à côte une seule fois
                const int y = ahead(std::countr_zero(x), d, 1);
                if (y >= 0 && (ok & bit(y)) && ((x | bit(y)) & near2) && after_closing(x | bit(y))) return true;
            }
            return false;
        });
    }

    // Rouvrir des trous, puis glisser.
    case PONT: {
        const uint64_t ok = r.hole & ~forbid;
        if (std::popcount(ok) < 2) return false;
        return can_slide || any_pair(ok, [&](uint64_t m) { return after_opening(m); });
    }
    case PASSERELLE: case PUITS: {
        uint64_t near = ours;
        if (c == PASSERELLE) {                         // en ligne ou en colonne seulement
            near = 0;
            for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1)
                for (int d : {0, 2, 4, 6}) if (const int t = ahead(std::countr_zero(bb), d, 1); t >= 0) near |= bit(t);
        }
        const uint64_t ok = r.hole & near & ~forbid;
        return ok && (can_slide || any_one(ok, [&](uint64_t m) { return after_opening(m); }));
    }
    case EXPLOSION:
        return any_one(r.pc[side], [&](uint64_t piece) {
            const uint64_t around = AROUND8[std::countr_zero(piece)], opened = around & r.hole;
            // aucune pièce autour, au moins un trou, et tous les trous permis
            return !(around & (r.pc[0] | r.pc[1])) && opened && !(opened & forbid) && after_opening(opened);
        });
    case RIPOSTE:                                      // jouable aussi sans trou à rouvrir
        return s.lastcard[opp] && (can_slide || any_one(r.hole & ours & ~forbid, [&](uint64_t m) { return after_opening(m); }));

    // Déplacer un trou, puis glisser.
    case GLISSEMENT: {
        const uint64_t from = r.hole & ~forbid, to = fr & ~forbid;
        if (!from || !to) return false;
        // une case prise par le trou : il reste un premier pas s'il y en avait deux
        return n_steps >= 2 || any_one(from, [&](uint64_t x) {
            return any_one(to, [&](uint64_t y) { Raw q = r; q.hole = (q.hole & ~x) | y; return slide_on(q); });
        });
    }
    case TAQUIN:
        return any_one(r.hole & ours & ~forbid, [&](uint64_t x) {
            return any_one(AROUND8[std::countr_zero(x)] & ours & fr & ~forbid,
                           [&](uint64_t y) { Raw q = r; q.hole = (q.hole & ~x) | y; return slide_on(q); });
        });
    case ABNEGATION2: case ABNEGATION3: case ABNEGATION_TOUT: {
        // Une pièce qui a une voisine à fermer, quand une autre a un trou à rouvrir.
        const bool any = any_one(r.pc[side], [&](uint64_t piece) {
            const uint64_t around = AROUND8[std::countr_zero(piece)], others = near_of(r.pc[side] & ~piece);
            return (around & fr & ~forbid) && (others & r.hole & ~around & ~forbid);
        });
        // Avec un seul échange, une seule case est fermée.
        if (!any || n_steps >= 2) return any;
        std::vector<int> pieces;
        next_squares(s, c, Picks{}, pieces);
        return !pieces.empty();
    }

    // Choisir des cases, puis glisser.
    case CIBLES: case ZONE2_3: case ZONE2_5: case ZONE3_3: case ZONE3_5: {
        if (!can_slide) return false;
        std::vector<int> first;
        next_squares(s, c, Picks{}, first);            // assez de cases à choisir ?
        return !first.empty();
    }

    // Revenir en arrière, puis glisser.
    case MACHINE2: case MACHINE4: case ANNULATION: {
        const size_t n = c == MACHINE4 ? 4 : 2;   // de combien d'actions on revient en arrière
        if (h.size() < n || forbid || (c == ANNULATION && !s.lastcard[opp])) return false;
        const St& old = h[h.size() - n];
        return old.p.current_player() == side && slide_on(Raw(old.p));   // c'était à nous de jouer, et une glissade existait
    }

    // Les contres qui comparent le plateau à celui d'avant la carte adverse
    // (h.back()). Les calculs sont ceux de Gen::card, commentés là-bas.
    case CONTRE_TERRAIN: {
        if (!after_card) return false;
        // les trous d'avant, ceux que la carte a ajoutés, ceux qu'elle a rouverts
        const uint64_t was = h.back().p.empty_bitboard(), added = r.hole & ~was, removed = was & fr;
        if (!(added | removed) || ((added | removed) & forbid)) return false;
        Raw q = r; q.hole = (q.hole & ~added) | removed;
        return slide_on(q);
    }
    case REPARATION: {
        if (!after_card) return false;
        const uint64_t ok = r.hole & ~h.back().p.empty_bitboard() & ~forbid;
        return ok && (can_slide || any_one(ok, [&](uint64_t m) { return after_opening(m); }));
    }
    case RAPPEL: {
        if (!after_card || category(s.lastid[opp]) != CAT_MOVE) return false;
        const Raw prev(h.back().p);
        const uint64_t gone = prev.pc[opp] & ~r.pc[opp], came = r.pc[opp] & ~prev.pc[opp];
        // une pièce, une seule, a bougé
        if (std::popcount(gone) != 1 || std::popcount(came) != 1 || ((gone | came) & forbid)) return false;
        Raw q = r; q.pc[opp] = (q.pc[opp] & ~came) | gone; q.hole = (q.hole & ~gone) | came;
        return slide_on(q);
    }
    case MACON: {
        if (!after_card) return false;
        const Raw prev(h.back().p);
        const uint64_t gone = prev.pc[opp] & ~r.pc[opp];
        const uint64_t closed = r.hole & ~prev.hole & ~gone & ~r.pc[0] & ~r.pc[1];
        if (!closed || (closed & forbid)) return false;
        Raw q0 = r; q0.hole &= ~closed;
        const uint64_t cand = near_of(q0.pc[opp]) & q0.free() & ~forbid;
        if (!cand) return slide_on(q0);   // aucune case à fermer : rouvrir suffit
        return any_one(cand, [&](uint64_t m) { Raw q = q0; q.hole |= m; return slide_on(q); });
    }
    case EBOULEMENT: {
        if (!after_card) return false;
        const uint64_t opened = h.back().p.empty_bitboard() & fr;
        return opened && !(opened & forbid) && after_closing(opened);
    }
    case LIBERATION: {
        const bool any = s.emb_turns[side] || s.restr_turns[side] || s.zone_turns[side] || s.off_turns[side]
                      || s.king_turns[opp] || s.forced_vs == side || s.shield_vs == side;
        return any && (near_of(r.pc[side]) & fr);      // toutes les limites levées : une voisine libre suffit
    }

    // Les autres : Cavalier, Permutation, Ricochet, Roi… Peu d'actions, on les génère.
    default:
        return by_generating(c);
    }
}
}  // namespace

bool card_playable(const St& s, const Hist& h, int c) { return Playable(s, h).card(c); }

void legal_card_keys(const St& s, const Hist& h, std::vector<int>& keys) {
    keys.assign(1, NONE);
    const int side = s.p.current_player(), opp = 1 - side;
    const Hand jokers = hbit(JOKER_PAQUET) | hbit(JOKER_MAIN), can = allowed(s, side);
    const Hand hand = s.hand[side] & (can | jokers);
    if (!hand || (s.frozen & (1 << side)) || s.swap_vs == side) return;
    const Playable p(s, h);
    for (Hand hh = hand; hh; hh &= hh - 1) {
        const int c = hctz(hh);
        if (is_blindage(c)) continue;
        if (c != JOKER_PAQUET && c != JOKER_MAIN) {
            if (p.card(c)) keys.push_back(c * 256);
            continue;
        }
        // Un Joker : une clé par carte adverse qu'il peut copier maintenant.
        const Hand pool = (c == JOKER_PAQUET ? s.played[opp] : s.hand[opp]) & ~jokers & can;
        for (Hand pp = pool; pp; pp &= pp - 1)
            if (!is_blindage(hctz(pp)) && p.card(hctz(pp))) keys.push_back(c * 256 + hctz(pp));
    }
}

}  // namespace final_deck
