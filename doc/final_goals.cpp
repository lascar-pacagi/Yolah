// =============================================================================
//  final_goals.cpp — le solveur exact des puzzles à cibles et à rois, commenté
// =============================================================================
//  Lire d'abord doc/final_goals.h (les objectifs, les murs, les rois, l'idée du
//  camp seul) et, pour les bases, doc/final_solver.h.
//  Plan de ce fichier :
//    1. outils        grow, reach, les rayons
//    2. les règles    les murs (Walls), les rois (Kings)
//    3. la table      lecture, écriture ; l'ordre des coups
//    4. les chemins   chain_ok, legs, solo_wins, lone_wins : un camp joue seul
//    5. les raccourcis  toutes les cibles, les bornes des cibles, les derniers
//                     demi-coups des rois
//    6. la recherche  search, move_value
//    7. la racine     solve
//    8. verify        le verdict d'un puzzle, ses coups clés
// =============================================================================

#include "final_goals.h"
#include "magic.h"
#include "types.h"
#include "zobrist.h"
#include <algorithm>
#include <bit>

namespace final_goals {

// ── 1. Outils ────────────────────────────────────────────────────────────────

namespace {

// b et ses 8 voisines (expliqué dans doc/final_solver.cpp, section 1).
uint64_t grow(uint64_t b) {
    constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
    const uint64_t row = b | ((b << 1) & NOT_A) | ((b >> 1) & NOT_H);
    return row | (row << 8) | (row >> 8);
}

// Les cases de `open` que `pieces` pourront atteindre un jour : une inondation.
uint64_t reach(uint64_t pieces, uint64_t open) {
    uint64_t r = grow(pieces) & open, prev = 0;
    while (r != prev) {
        prev = r;
        r = grow(r) & open;
    }
    return r;
}

// RAY_BEHIND.t[sq][to] : si `to` est sur une des 8 lignes qui partent de sq, les
// cases de cette ligne à partir de `to` en s'éloignant ; sinon rien. Ce sont les
// cases qu'une pièce en sq perd de vue quand `to` se remplit. Exemple : t[a1][a4] =
// {a4, a5, a6, a7, a8}. Calculé une fois au lancement.
struct RayBehind {
    uint64_t t[64][64] = {};
    RayBehind() {
        for (int sq = 0; sq < 64; sq++)
            for (int dr = -1; dr <= 1; dr++)
                for (int df = -1; df <= 1; df++) {
                    if (!dr && !df) continue;        // (dr, df) : une des 8 directions
                    // (r, f) : chaque case `to` de la ligne, jusqu'au bord
                    for (int r = sq / 8 + dr, f = sq % 8 + df; r >= 0 && r < 8 && f >= 0 && f < 8; r += dr, f += df) {
                        uint64_t behind = 0;         // de `to` jusqu'au bord, dans la même direction
                        for (int r2 = r, f2 = f; r2 >= 0 && r2 < 8 && f2 >= 0 && f2 < 8; r2 += dr, f2 += df)
                            behind |= uint64_t(1) << (r2 * 8 + f2);
                        t[sq][r * 8 + f] = behind;
                    }
                }
    }
};
const RayBehind RAY_BEHIND;

// y, avec le trait donné à `side` (les scores ne servent pas ici).
Yolah with_turn(const Yolah& y, int side) {
    Yolah c;
    c.set_state(y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard(), 0, 0, uint16_t(side));
    return c;
}

}  // namespace

// ── 2. Les règles ────────────────────────────────────────────────────────────

// Y a-t-il au moins un mur possible : une cible réservée à un camp, ou une cible
// numérotée ? Sinon le solveur garde les coups ordinaires du jeu, plus rapides.
bool Walls::any() const {
    if (only[0] | only[1]) return true;
    for (uint64_t b = targets; b; b &= b - 1)          // b & (b − 1) retire le bit le plus bas
        if (order[std::countr_zero(b)]) return true;
    return false;
}

uint64_t Walls::closed(uint64_t free, int side) const {
    uint64_t w = only[1 - side] & free;                // les cibles de l'adversaire
    // Le prochain numéro : le plus petit parmi ses cibles numérotées encore libres.
    uint64_t numbered = 0;
    int next = 256;
    for (uint64_t b = eligible(side) & free; b; b &= b - 1) {
        const int s = std::countr_zero(b);
        if (order[s]) {
            numbered |= uint64_t(1) << s;
            next = std::min(next, int(order[s]));
        }
    }
    // Celles d'un numéro plus grand sont fermées en attendant.
    for (uint64_t b = numbered; b; b &= b - 1) {
        const int s = std::countr_zero(b);
        if (order[s] > next) w |= uint64_t(1) << s;
    }
    return w;
}

// Un mur arrête une pièce comme un trou : on fabrique la position où les murs de
// `side` sont des trous, et ses coups y sont exactement ses coups légaux.
void Walls::moves(const Yolah& y, int side, Yolah::MoveList& list) const {
    Yolah c;
    c.set_state(y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard() | closed(y.free_squares(), side), 0, 0, y.nb_plies());
    c.moves(uint8_t(side), list);
}

// Un coup commence par un pas vers une case voisine : sans case voisine libre et
// ouverte, il n'y a pas de coup.
bool Walls::blocked(const Yolah& y, int side) const {
    const uint64_t free = y.free_squares();
    return (grow(y.bitboard(uint8_t(side))) & free & ~closed(free, side)) == 0;
}

// Les rois après le coup m de `side` : un roi joué change de case, et il reste un
// demi-coup de moins avant la limite (`left` négatif : pas de limite, il ne bouge pas).
Kings Kings::after(int side, Move m) const {
    Kings k = *this;
    if (m != Move::none()) {
        const uint64_t from = uint64_t(1) << m.from_sq();
        // La pièce jouée est un roi : sa case de départ sort de l'ensemble, celle
        // d'arrivée y entre (^= inverse ces deux bits).
        if (k.pieces[side] & from) k.pieces[side] ^= from | uint64_t(1) << m.to_sq();
    }
    if (k.left > 0) k.left--;                          // un passe compte aussi
    return k;
}

// Un de ces rois est-il enfermé, c'est-à-dire sans aucune case voisine libre ?
bool Kings::any_shut(uint64_t kings, uint64_t free) {
    for (uint64_t b = kings; b; b &= b - 1)
        if ((shift_all_directions(b & -b) & free) == 0) return true;   // b & −b : un roi à la fois
    return false;
}

bool Kings::ends(uint64_t free, int mover, int& value) const {
    if (any_shut(pieces[1 - mover], free)) { value = 1; return true; }    // l'adversaire d'abord :
    if (any_shut(pieces[mover], free)) { value = -1; return true; }       // un coup double gagne
    value = left == 0 ? at_limit(mover) : 0;
    return left == 0;
}

uint64_t Kings::hash() const {
    auto mix = [](uint64_t x) {                        // la fin de splitmix64 : mélange tous les bits
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    // Trois constantes différentes, pour que les rois de Noir, ceux de Blanc et la
    // limite ne se confondent pas.
    return mix(pieces[0] + 0x9e3779b97f4a7c15ULL) ^ mix(pieces[1] + 0x632be59bd9b4e019ULL) ^ mix(uint64_t(left + 2) * 0x8cb92ba72f3d8dd7ULL);
}

// ── 3. La table et l'ordre ───────────────────────────────────────────────────

Solver::Solver(const Options& o) : options(o), walls(options.walls), walled(walls.any()), table(size_t(1) << o.tt_bits) {}

// L'entrée de cette clé, ou nullptr. La taille de la table est une puissance de 2 :
// key & (taille − 1) garde les bits du bas, le numéro de la case. Deux clés peuvent
// tomber sur la même : la clé entière, gardée dans l'entrée, est donc comparée.
const Solver::Entry* Solver::probe(uint64_t key) const {
    const Entry& e = table[key & (table.size() - 1)];
    return e.valid && e.key == key ? &e : nullptr;
}

// Range ce qu'une recherche dans ]alpha, beta[ a appris : v > alpha est une borne
// inférieure, v < beta une borne supérieure (doc/final_solver.cpp). Les bornes
// d'avant restent vraies : on garde les plus serrées.
void Solver::store(uint64_t key, int alpha, int beta, int value, Move move) {
    Entry e;
    if (const Entry* old = probe(key)) e = *old;
    e.key = key;
    e.valid = true;
    if (value > alpha) e.lower = int8_t(std::max(int(e.lower), value));
    if (value < beta)  e.upper = int8_t(std::min(int(e.upper), value));
    if (move != Move::none()) e.move = move;
    table[key & (table.size() - 1)] = e;
}

// Trie moves[first..[ : d'abord ceux qui laissent le moins de réponses à
// l'adversaire, à égalité ceux qui ont le plus souvent coupé (l'historique, sauf à
// la racine). Les réponses sont comptées sans les murs : ce n'est qu'un ordre, il
// n'a pas besoin d'être exact.
void Solver::sort_moves(const Yolah& y, Yolah::MoveList& moves, int first, bool with_hist) const {
    const int n = int(moves.size());
    if (n - first <= 1) return;
    const uint64_t occ = y.occupied_squares();
    uint64_t atk[64];                                  // les cases vues par chaque pièce adverse
    int sq[64], k = 0, base = 0;                       // où elles sont, combien, et leur total de coups
    for (uint64_t them = y.bitboard(Yolah::other_player(y.current_player())); them; them &= them - 1) {
        sq[k] = std::countr_zero(them);
        atk[k] = attacks_bb(Square(sq[k]), occ) & ~occ;
        base += std::popcount(atk[k]);
        k++;
    }
    // Un seul nombre pour les deux critères : les réponses dans les 32 bits de poids
    // fort, l'historique (soustrait) en dessous.
    int64_t note[Yolah::MAX_NB_MOVES];
    for (int i = first; i < n; i++) {
        const int from = moves[i].from_sq(), to = moves[i].to_sq();
        int lost = 0;                                  // ce que l'adversaire perd derrière `to`
        for (int p = 0; p < k; p++) lost += std::popcount(atk[p] & RAY_BEHIND.t[sq[p]][to]);
        note[i] = (int64_t(base - lost) << 32) - (with_hist ? int64_t(hist[from][to]) : 0);
    }
    for (int i = first + 1; i < n; i++) {              // tri par insertion, la plus petite note d'abord
        const Move m = moves[i];
        const int64_t v = note[i];
        int j = i - 1;
        for (; j >= first && note[j] > v; j--) {
            moves[j + 1] = moves[j];
            note[j + 1] = note[j];
        }
        moves[j + 1] = m;
        note[j + 1] = v;
    }
}

// ── 4. Un camp joue seul : la recherche de chemin ────────────────────────────

namespace {

// Un test rapide avant de chercher : les numéros peuvent-ils s'enchaîner ? Pour chaque
// numéro, dans l'ordre, au moins une de ses cibles doit être à portée depuis une cible
// du numéro d'avant (`from`), ou depuis une autre pièce (`others`), les numéros
// suivants étant encore des murs. C'est une condition NÉCESSAIRE : la vraie partie
// aura moins de cases libres. Si elle manque, inutile de chercher.
//   left   : les cibles qui restent à prendre
//   open   : les cases libres qui ne sont pas des cibles de l'adversaire
//   from   : d'où l'on part (les pièces)
//   first  : en sortie, les cibles du prochain numéro (0 s'il n'y a plus de numéro)
bool chain_ok(const Walls& walls, uint64_t left, uint64_t open, uint64_t from, uint64_t others, uint64_t& first) {
    uint64_t by_num[257] = {};                         // les cibles de chaque numéro
    int nums[64], nn = 0;                              // les numéros présents
    uint64_t later = 0;                                // les cibles numérotées pas encore atteintes : des murs
    for (uint64_t b = left; b; b &= b - 1) {
        const int s = std::countr_zero(b), k = walls.order[s];
        if (!k) continue;
        if (!by_num[k]) nums[nn++] = k;
        by_num[k] |= uint64_t(1) << s;
        later |= uint64_t(1) << s;
    }
    std::sort(nums, nums + nn);
    first = 0;
    for (int i = 0; i < nn; i++) {
        const uint64_t step = by_num[nums[i]];
        later &= ~step;                                // ce numéro s'ouvre
        const uint64_t hit = reach(from, open & ~later) & step;
        if (!hit) return false;                        // aucune de ses cibles n'est à portée
        if (i == 0) first = step;
        from = hit | others;                           // la suite part de l'une d'elles, ou d'une autre pièce
    }
    return true;
}

// Tous les chemins utiles d'une pièce en `v` jusqu'à la cible `dst`, sans prendre
// d'autre cible en route. Pour chacun, l'ensemble des cases où elle s'est posée
// (elles deviendront des trous) est ajouté à `out`.
//   pass : les cases qu'elle peut survoler (libres, pas des murs)
//   land : celles où elle peut s'arrêter (pass, sans les cibles)
//   holes : les cases déjà utilisées par ce chemin
//   seen : toutes les cases que les étapes précédentes voyaient déjà
//
// Pourquoi `seen` : si une étape d'avant voyait déjà la case x, y aller maintenant est
// un détour. Le chemin qui y serait allé directement laisse moins de trous, et tous les
// coups suivants y restent légaux (plus de cases libres). On ne va donc que vers des
// cases NOUVELLES, et on s'arrête dès que dst est en vue. Exemple, a1 → c1 → c3 → a3 :
// a1 voyait déjà a3 (la colonne a), les deux arrêts sont inutiles.
//
// Rend faux si le nombre de pas dépasse `budget`, ou s'il y a plus de `cap` chemins.
bool legs(int v, uint64_t pass, uint64_t land, uint64_t dst, uint64_t holes, uint64_t seen, uint64_t* out, int& n, int cap, int& budget) {
    if (--budget < 0) return false;
    const uint64_t a = attacks_bb(Square(v), ~pass) & pass;   // ce que la pièce voit d'ici
    if (a & dst) {                                     // la cible est en vue : ce chemin est fini
        if (n == cap) return false;
        out[n++] = holes;
        return true;
    }
    for (uint64_t b = a & land & ~seen; b; b &= b - 1) {
        const uint64_t x = b & -b;
        if (!legs(std::countr_zero(b), pass & ~x, land & ~x, dst, holes | x, seen | a, out, n, cap, budget)) return false;
    }
    return true;
}

}  // namespace

// Une seule pièce peut encore bouger, en `at` : peut-elle prendre toutes les cibles de
// `side` ? On avance de cible en cible.
//   stuck_mine, theirs : les pièces bloquées de ce camp et celles de l'adversaire
//   (seulement pour refaire une position si l'on doit passer à lone_wins)
// Rend faux aussi en cas d'abandon (lone_left < 0) : l'appelant doit le tester.
bool Solver::solo_wins(int at, uint64_t free, int side, uint64_t stuck_mine, uint64_t theirs) {
    ++nb_nodes;
    if (--lone_left < 0 || stopped()) return false;
    const uint64_t me = uint64_t(1) << at;
    const uint64_t left = walls.eligible(side) & free;            // ce qu'il reste à prendre
    if (!left) return false;                                      // rien à prendre ne fait pas gagner
    // Les conditions nécessaires d'abord : tout est à portée, et les numéros s'enchaînent.
    const uint64_t open = free & ~walls.only[1 - side];
    if ((reach(me, open) & left) != left) return false;
    uint64_t first;
    if (!chain_ok(walls, left, open, me, 0, first)) return false;
    free = reach(me, free);                                       // le reste du plateau ne compte plus
    const uint64_t shut = walls.closed(free, side), pass = free & ~shut;
    const uint64_t avail = left & ~shut;                          // les cibles permises maintenant
    if (!(left & (left - 1))) return (reach(me, pass) & left) != 0;   // une seule cible : n'importe quel chemin suffit

    // La mémoire : les autres cases libres (hors cibles) des positions déjà jugées.
    const uint64_t others = free & ~walls.targets;
    const SoloKey key{free & walls.targets, at + 64 * side};
    {
        const SoloSets& e = solo_memo[key];
        for (int i = 0; i < e.nb_won; i++) if (!(e.won[i] & ~others)) return true;      // won[i] ⊆ others : gagné
        for (int i = 0; i < e.nb_lost; i++) if (!(others & ~e.lost[i])) return false;   // others ⊆ lost[i] : perdu
    }

    const uint64_t land = pass & ~walls.targets;
    bool win = false;
    for (uint64_t d = avail; d && !win; d &= d - 1) {             // chaque cible possible comme prochaine
        const uint64_t dst = d & -d;
        constexpr int CAP = 512;
        uint64_t ways[CAP];
        int n = 0, budget = 20000;
        if (!legs(at, pass, land, dst, 0, 0, ways, n, CAP, budget)) {
            // Trop de chemins (un grand espace vide) : coup par coup à partir d'ici.
            Yolah y;
            const uint64_t mine = stuck_mine | me;
            y.set_state(side == Yolah::BLACK ? mine : theirs, side == Yolah::BLACK ? theirs : mine, ~(free | mine | theirs), 0, 0, uint16_t(side));
            return lone_wins(y, side, true);
        }
        // Les chemins qui font le moins de trous d'abord ; un chemin dont les trous
        // contiennent ceux d'un autre est battu, on le jette.
        std::sort(ways, ways + n, [](uint64_t a, uint64_t b) { return std::popcount(a) < std::popcount(b); });
        int k = 0;
        for (int i = 0; i < n; i++) {
            bool beaten = false;
            for (int j = 0; j < k && !beaten; j++) beaten = !(ways[j] & ~ways[i]);
            if (!beaten) ways[k++] = ways[i];
        }
        // La suite, depuis cette cible, avec les cases du chemin en moins.
        for (int i = 0; i < k && !win; i++) {
            win = solo_wins(std::countr_zero(dst), free & ~ways[i] & ~dst, side, stuck_mine, theirs);
            if (lone_left < 0 || stopped()) return false;         // abandon : ne rien retenir
        }
    }

    // Retenir la réponse (l'entrée est relue : les appels ont pu agrandir la mémoire).
    // Les ensembles que celui-ci rend inutiles sortent d'abord : un ensemble gagnant qui
    // contient le nouveau, un ensemble perdant contenu dans le nouveau.
    SoloSets& e = solo_memo[key];
    if (win) {
        int k = 0;
        for (int i = 0; i < e.nb_won; i++) if (e.won[i] & ~others) {
            // won[i] a une case que `others` n'a pas
            e.won[k++] = e.won[i];
        }
        e.nb_won = k;
        if (e.nb_won < MAX_WON) e.won[e.nb_won++] = others;
        else { e.won[e.next_won] = others; e.next_won = (e.next_won + 1) % MAX_WON; }
    } else {
        int k = 0;
        for (int i = 0; i < e.nb_lost; i++) if (e.lost[i] & ~others) e.lost[k++] = e.lost[i];
        e.nb_lost = k;
        if (e.nb_lost < MAX_LOST) e.lost[e.nb_lost++] = others;
        else { e.lost[e.next_lost] = others; e.next_lost = (e.next_lost + 1) % MAX_LOST; }
    }
    if (solo_memo.size() > (size_t(1) << 20)) solo_memo.clear();  // une limite à sa taille
    return win;
}

// `side` (au trait dans y) peut-il prendre toutes ses cibles, l'adversaire passant à
// chaque tour ? Coup par coup, avec mémoire. general : ne pas repasser par solo_wins
// (qui vient d'abandonner ici).
bool Solver::lone_wins(const Yolah& y, int side, bool general) {
    ++nb_nodes;
    if (--lone_left < 0 || stopped()) return false;
    const uint64_t free = y.free_squares(), mine = y.bitboard(uint8_t(side));
    const uint64_t left = walls.eligible(side) & free;
    const uint64_t open = free & ~walls.only[1 - side];
    if ((reach(mine, open) & left) != left) return false;         // une cible hors de portée
    // Les pièces qui peuvent encore bouger. Une pièce sans case libre voisine n'en aura
    // plus jamais.
    uint64_t mobile = 0;
    for (uint64_t b = mine; b; b &= b - 1)
        if (grow(b & -b) & free) mobile |= b & -b;
    if (!general && std::popcount(mobile) == 1)
        return solo_wins(std::countr_zero(mobile), free, side, mine & ~mobile, y.bitboard(uint8_t(1 - side)));
    const LoneKey key{mobile, reach(mobile, free), side};
    if (auto it = lone_memo.find(key); it != lone_memo.end()) return it->second;

    bool win = false;
    uint64_t next_step;
    Yolah::MoveList list;
    // Avec plusieurs pièces, la cible suivante peut être prise par n'importe laquelle.
    if (chain_ok(walls, left, open, mobile, std::popcount(mobile) > 1 ? mobile : 0, next_step))
        walls.moves(y, side, list);
    if (list.size() && list[0] != Move::none()) {
        // L'ordre : les coups qui prennent une cible, puis ceux qui se rapprochent le
        // plus du prochain numéro. dist : la distance en pas de roi à travers les cases
        // ouvertes, par vagues successives depuis les cibles de ce numéro.
        int dist[64];
        std::fill(dist, dist + 64, 99);
        if (next_step) {
            const uint64_t pass = free & ~walls.closed(free, side);
            uint64_t ring = next_step, seen = next_step;
            for (int d = 0; ring; d++) {
                for (uint64_t b = ring; b; b &= b - 1) dist[std::countr_zero(b)] = d;
                ring = grow(ring) & pass & ~seen;                 // la vague suivante
                seen |= ring;
            }
        }
        Move moves[Yolah::MAX_NB_MOVES];
        int note[Yolah::MAX_NB_MOVES], n = 0;
        for (Move m : list) {
            moves[n] = m;
            note[n++] = (left >> m.to_sq() & 1) ? -1 : dist[m.to_sq()];
        }
        for (int i = 1; i < n; i++)                               // tri par insertion
            for (int j = i; j > 0 && note[j - 1] > note[j]; j--) {
                std::swap(note[j], note[j - 1]);
                std::swap(moves[j], moves[j - 1]);
            }
        for (int i = 0; i < n && !win; i++) {
            const uint64_t to = uint64_t(1) << moves[i].to_sq();
            if ((left & to) && !(left & ~to)) { win = true; break; }   // c'était la dernière cible
            Yolah c = y;
            c.play(moves[i]);
            win = lone_wins(with_turn(c, side), side);            // l'adversaire passe : encore à nous
            if (lone_left < 0 || stopped()) return false;         // abandon : ne rien retenir
        }
    }
    if (lone_memo.size() > (size_t(1) << 22)) lone_memo.clear();
    lone_memo[key] = win;
    return win;
}

// ── 5. Les raccourcis de chaque objectif ─────────────────────────────────────

// Toutes les cibles (section 3 de l'en-tête). Vrai si `value` répond : la valeur exacte,
// ou une borne qui suffit pour la fenêtre.
bool Solver::all_goal_shortcut(const Yolah& y, int alpha, int beta, int& value) {
    const uint64_t free = y.free_squares();
    const int us = y.current_player(), them = 1 - us;
    // Bloqué POUR TOUJOURS : aucune case libre voisine, pas même un mur qui s'ouvrirait.
    const bool stuck_us = !(grow(y.bitboard(uint8_t(us))) & free), stuck_them = !(grow(y.bitboard(uint8_t(them))) & free);
    if (stuck_us != stuck_them) {
        // Un seul camp joue encore : il gagne s'il peut tout prendre, sinon personne ne
        // gagne. Sans budget : la réponse est la valeur, il la faut.
        const int lone = stuck_them ? us : them;
        value = 0;
        if (!(state.dead >> lone & 1)) {
            lone_left = INT64_MAX;
            value = lone_wins(with_turn(y, lone), lone);
        }
        if (lone != us) value = -value;
        return true;
    }
    // Les deux jouent. Un camp qui ne gagnerait pas seul ne gagnera pas : la valeur est
    // ≤ 0 pour lui. On ne pose la question que si cette borne coupe : pour nous si
    // 0 ≤ alpha, pour l'adversaire si 0 ≥ beta.
    auto cannot_win = [&](int side) {
        if (state.dead >> side & 1) return true;
        lone_left = LONE_NODES;
        const bool win = lone_wins(with_turn(y, side), side);
        return !win && lone_left >= 0;                            // un abandon n'est pas un « non »
    };
    value = 0;
    return (0 <= alpha && cannot_win(us)) || (0 >= beta && cannot_win(them));
}

// Les bornes des trois objectifs à cibles (section 6 de l'en-tête). Vrai si `value`
// répond.
bool Solver::target_bounds(const Yolah& y, const Yolah::MoveList& moves, int alpha, int beta, int& value) const {
    const uint64_t free = y.free_squares();
    const int us = y.current_player(), them = 1 - us;
    const uint64_t r_us = reach(y.bitboard(uint8_t(us)), free & ~walls.only[them]);
    const uint64_t r_them = reach(y.bitboard(uint8_t(them)), free & ~walls.only[us]);
    const uint64_t t_us = r_us & walls.eligible(us), t_them = r_them & walls.eligible(them);   // les cibles à portée
    value = 0;
    if (options.goal == Goal::All) {
        // Un camp peut encore finir s'il n'est pas « mort », et si toutes ses cibles qui
        // restent sont à sa portée. (Aucune ne reste : il aurait déjà gagné, ou il est
        // mort.)
        auto can = [&](int side, uint64_t r) {
            const uint64_t left = walls.eligible(side) & free;
            return !(state.dead >> side & 1) && left && !(left & ~r);
        };
        return !can(us, r_us) && !can(them, r_them);
    }
    if (!(t_us | t_them)) return true;                            // plus rien à prendre : exactement 0
    if (options.goal == Goal::First) {
        // Les murs d'aujourd'hui sont ceux jusqu'à la fin : la première prise termine.
        auto can = [&](int side) {
            return (reach(y.bitboard(uint8_t(side)), free & ~walls.closed(free, side)) & walls.eligible(side)) != 0;
        };
        return (0 <= alpha && !can(us)) || (0 >= beta && !can(them));
    }
    // Collect : au plus nos cibles à portée, au moins l'opposé des siennes.
    value = std::popcount(t_us);
    if (value <= alpha) return true;
    value = -std::popcount(t_them);
    if (value >= beta) return true;
    if (!walled) {
        // Sans murs, un camp bloqué l'est pour toujours : il ne prendra plus rien.
        value = 0;
        if (moves[0] == Move::none()) return 0 <= alpha;          // nous passons : restant ≤ 0
        if (r_them == 0) return 0 >= beta;                        // l'adversaire est bloqué : restant ≥ 0
    }
    return false;
}

// Les rois, un ou deux demi-coups avant la limite, un seul camp ayant des rois : la
// valeur pour le camp au trait (+1 ou −1), ou 0 si ce n'est pas réglé ici.
//
// Le camp qui a des rois est le DÉFENSEUR : à la limite, il gagne. L'autre est
// l'ATTAQUANT : il doit enfermer un roi avant.
int Solver::kings_last_plies(const Yolah& y) const {
    const int us = y.current_player();
    const uint64_t free = y.free_squares(), mine = y.bitboard(uint8_t(us)), theirs = y.bitboard(uint8_t(1 - us));
    const uint64_t k_us = state.kings.pieces[us], k_them = state.kings.pieces[1 - us];
    if ((k_us != 0) == (k_them != 0) || Kings::any_shut(k_us | k_them, free)) return 0;
    // Un des rois est-il enfermé, ou peut-il l'être par UN coup des pièces `by` ? Il faut
    // pour cela qu'il n'ait plus qu'une case voisine libre, et qu'une de ces pièces
    // puisse s'y poser. Une ligne libre se parcourt dans les deux sens : on regarde ce
    // que l'on voit DEPUIS cette case. (by = 0 : seulement « déjà enfermé ».)
    auto shuttable = [](uint64_t kings, uint64_t f, uint64_t by) {
        for (; kings; kings &= kings - 1) {
            const uint64_t a = shift_all_directions(kings & -kings) & f;
            if (!a || (std::has_single_bit(a) && (attacks_bb(Square(std::countr_zero(a)), ~f) & by))) return true;
        }
        return false;
    };
    // Nous attaquons. Un demi-coup : c'est notre dernier coup, il enferme un roi ou non.
    // Deux : le défenseur jouera encore après nous, ce n'est pas réglé ici.
    if (k_them) return state.kings.left == 1 ? (shuttable(k_them, free, mine) ? 1 : -1) : 0;
    // Nous défendons : un coup suffit s'il n'enferme aucun de nos rois et, quand
    // l'attaquant a encore un coup après (left = 2), s'il ne lui en laisse aucun à
    // enfermer. (Un de nos rois peut bouger, donc nous avons un coup : pas de passe.)
    for (uint64_t b = mine; b; b &= b - 1) {
        const uint64_t from = b & -b;
        for (uint64_t a = attacks_bb(Square(std::countr_zero(b)), ~free) & free; a; a &= a - 1) {
            const uint64_t to = a & -a;
            const uint64_t k = k_us & from ? (k_us ^ from) | to : k_us;   // le roi qui a bougé
            if (!shuttable(k, free ^ to, state.kings.left == 2 ? theirs : 0)) return 1;
        }
    }
    return -1;
}

// ── 6. La recherche ──────────────────────────────────────────────────────────
// Le restant de y (clé `key`, état `state`) pour le camp au trait, fail-soft dans
// ]alpha, beta[.
int Solver::search(Yolah& y, uint64_t key, int alpha, int beta) {
    ++nb_nodes;
    if (stopped()) return 0;
    if (walls.over(y)) return 0;                       // les deux camps bloqués : plus rien à gagner

    // 6.1 Les raccourcis qui répondent sans regarder les coups.
    if (options.goal == Goal::Kings && (state.kings.left == 1 || state.kings.left == 2))
        if (const int v = kings_last_plies(y)) return v;
    if (options.goal == Goal::All) {
        int v;
        if (all_goal_shortcut(y, alpha, beta, v)) return stopped() ? 0 : v;
        if (stopped()) return 0;
    }

    // 6.2 La table : ses bornes répondent, ou resserrent la fenêtre.
    const int nb_free = std::popcount(y.free_squares());
    const bool brute = nb_free <= BRUTE_FORCE_FREE;
    Move tt_move = Move::none();
    if (!brute)
        if (const Entry* e = probe(key)) {
            if (e->lower >= beta) return e->lower;
            if (e->upper <= alpha) return e->upper;
            if (e->lower == e->upper) return e->lower;
            alpha = std::max(alpha, int(e->lower));
            beta = std::min(beta, int(e->upper));
            tt_move = e->move;
        }
    const int alpha0 = alpha;

    // 6.3 Les coups, murs compris, et les bornes des cibles.
    Yolah::MoveList moves;
    if (walled) walls.moves(y, y.current_player(), moves);
    else y.moves(moves);
    if (options.goal != Goal::Kings) {
        int v;
        if (target_bounds(y, moves, alpha, beta, v)) return v;
    }

    // 6.4 L'ordre : le coup de la table d'abord, seul ; les autres ne sont triés que
    // s'il n'a pas coupé. Tout près de la fin (brute), aucun tri.
    int sorted_from = brute ? -1 : 0;
    if (!brute && tt_move != Move::none())
        for (size_t i = 0; i < moves.size(); i++)
            if (moves[i] == tt_move) { std::swap(moves[0], moves[i]); sorted_from = 1; break; }
    if (sorted_from == 0) sort_moves(y, moves, 0, true);

    // 6.5 La boucle de l'alpha-bêta.
    int best = -127;
    Move best_move = Move::none();
    for (size_t i = 0; i < moves.size(); i++) {
        if (i == 1 && sorted_from == 1) sort_moves(y, moves, 1, true);
        const Move m = moves[i];
        const int v = move_value(y, key, m, alpha, beta);
        if (stopped()) return 0;                       // v ne vaut rien
        if (v > best) {
            best = v;
            best_move = m;
            if (v > alpha) {
                alpha = v;
                if (v >= beta) {
                    if (m != Move::none()) hist[m.from_sq()][m.to_sq()] += uint32_t(nb_free * nb_free);
                    break;
                }
            }
        }
    }
    if (!brute) store(key, alpha0, beta, best, best_move);
    return best;
}

// Ce que le drapeau « mort » de chaque camp ajoute à la clé (objectif All) : deux
// constantes quelconques, combinées par ou exclusif.
static constexpr uint64_t DEAD_KEY[2] = {0x9e3779b97f4a7c15ULL, 0xc2b2ae3d27d4eb4fULL};

// La valeur du coup m pour le camp au trait : ce qu'il rapporte, ou la fin de la partie,
// ou sinon la recherche de la position suivante. L'état et la position sont remis comme
// avant à la sortie.
int Solver::move_value(Yolah& y, uint64_t key, Move m, int alpha, int beta) {
    const int us = y.current_player(), them = 1 - us;
    const uint64_t to = m != Move::none() ? uint64_t(1) << m.to_sq() : 0;
    const bool hit = options.goal != Goal::Kings && (walls.targets & to);   // le coup prend une cible
    uint64_t child = zobrist::update(key, uint8_t(us), m);                 // la clé du plateau après m
    const State saved = state;
    int gain = 0;
    switch (options.goal) {
    case Goal::Collect:
        gain = hit;
        break;
    case Goal::First:
        if (hit) return 1;                             // gagné, la partie s'arrête
        break;
    case Goal::All:
        if (!hit) break;
        // Sa dernière cible, toutes prises par lui : gagné.
        if (!(state.dead >> us & 1) && !(walls.eligible(us) & y.free_squares() & ~to)) return 1;
        // Une cible à personne : l'adversaire ne pourra plus l'avoir, il est « mort ».
        if (!(walls.only[us] & to) && !(state.dead >> them & 1)) {
            state.dead |= uint8_t(1 << them);
            child ^= DEAD_KEY[them];
        }
        break;
    case Goal::Kings:
        // L'ancien état sort de la clé, le nouveau y entre.
        state.kings = state.kings.after(us, m);
        child ^= saved.kings.hash() ^ state.kings.hash();
        break;
    }
    y.play(m);
    int v;
    if (options.goal != Goal::Kings || !state.kings.ends(y.free_squares(), us, v))
        // v = gain − restant(enfant), donc la fenêtre de l'enfant est ]gain − beta, gain − alpha[
        v = gain - search(y, child, gain - beta, gain - alpha);
    y.undo(m);
    state = saved;
    return v;
}

// ── 7. La racine ─────────────────────────────────────────────────────────────
// La même boucle que search, en gardant le meilleur coup.
Solver::Result Solver::solve(const Yolah& position, const State& start, int alpha, int beta, const std::atomic_bool* stop_flag) {
    stop = stop_flag;
    nb_nodes = 0;
    std::fill(&hist[0][0], &hist[0][0] + 64 * 64, 0u);
    state = State{};
    if (options.goal == Goal::All) state.dead = start.dead;       // chaque objectif ne lit que le sien
    if (options.goal == Goal::Kings) state.kings = start.kings;
    Yolah y = position;
    Result res;
    if (walls.over(y)) { res.complete = true; return res; }       // finie : restant 0
    if (options.goal == Goal::Kings && state.kings.left == 0) {   // déjà à la limite
        res.value = state.kings.at_limit(y.current_player());
        res.complete = true;
        return res;
    }
    // La clé : celle du plateau et du trait, et l'état (section 5 de l'en-tête).
    uint64_t key = zobrist::hash(y);
    for (int side : {0, 1}) if (state.dead >> side & 1) key ^= DEAD_KEY[side];
    if (options.goal == Goal::Kings) key ^= state.kings.hash();

    // La racine : la même boucle que search(), qui retient en plus le coup. Les murs
    // changent la liste des coups ; sans mur, ce sont ceux du jeu.
    Yolah::MoveList moves;
    if (walled) walls.moves(y, y.current_player(), moves);
    else y.moves(moves);
    // Le coup de la table en tête (sorted_from = 1) ; les autres ne sont triés que
    // s'il n'a pas coupé. Sans lui, tout est trié tout de suite.
    int sorted_from = 0;
    if (const Entry* e = probe(key); e && e->move != Move::none())
        for (size_t i = 0; i < moves.size(); i++)
            if (moves[i] == e->move) { std::swap(moves[0], moves[i]); sorted_from = 1; break; }
    if (sorted_from == 0) sort_moves(y, moves, 0, false);
    int best = -127;                                              // moins que toute valeur possible
    bool complete = true;
    for (size_t i = 0; i < moves.size(); i++) {
        if (i == 1 && sorted_from == 1) sort_moves(y, moves, 1, false);
        const int v = move_value(y, key, moves[i], alpha, beta);
        if (stopped()) { complete = false; break; }               // v n'a pas de sens : pas de preuve
        if (v > best) {
            best = v;
            res.move = moves[i];
            if (v > alpha) {
                alpha = v;                                        // la fenêtre se resserre
                if (v >= beta) break;                             // la question a sa réponse
            }
        }
    }
    res.nodes = nb_nodes;
    if (!complete) { res.move = Move::none(); return res; }
    res.value = best;
    res.complete = true;
    return res;
}

// ── 8. Le verdict d'un puzzle ────────────────────────────────────────────────

// Le joueur atteint-il l'objectif depuis y, contre toute défense ? Une question à deux
// réponses (doc/final_points.h, section 6). taken : les cibles déjà prises, joueur −
// adversaire (Collect). ok : faux si la recherche a été arrêtée.
static bool reaches(Solver& solver, const Puzzle& p, const Yolah& y, const State& s, int taken, const std::atomic_bool* stop, bool& ok) {
    // Ce que le joueur doit encore gagner : `need` ou plus. Collect : margin, moins ce
    // qu'il a déjà d'avance. Les autres : +1, la victoire (un nul ne suffit pas).
    const int need = p.goal == Goal::Collect ? p.margin - taken : 1;
    if (y.current_player() == p.human) {
        const Solver::Result r = solver.solve(y, s, need - 1, need, stop);   // restant ≥ need ?
        ok = r.complete;
        return r.value >= need;
    }
    // Vu de l'adversaire : le joueur gagne `need` si l'adversaire a au plus −need, donc
    // s'il n'atteint pas 1 − need.
    const Solver::Result r = solver.solve(y, s, -need, 1 - need, stop);
    ok = r.complete;
    return r.value < 1 - need;
}

// Le verdict : une question pour la position de départ, puis une par coup du joueur.
Check verify(const Puzzle& p, const std::atomic_bool* stop) {
    Check c;                                           // Inconnu tant que rien n'est prouvé
    if (std::popcount(p.start.free_squares()) > MAX_FREE) return c;   // Inconnu, sans essayer
    Options o;
    o.goal = p.goal;
    if (p.goal != Goal::Kings) o.walls = p.walls;
    Solver solver(o);
    const State s0{0, p.kings};                        // au départ : rien de pris, les rois où ils sont
    bool ok = false;
    const bool feasible = reaches(solver, p, p.start, s0, 0, stop, ok);
    if (!ok) return c;                                 // arrêté : Inconnu
    c.verdict = feasible ? Verdict::Feasible : Verdict::Impossible;
    if (!feasible || p.start.current_player() != p.human) return c;

    // Les coups clés : ceux après lesquels l'objectif est encore atteint. (L'application
    // les répartit entre les cœurs pour les cibles, un solveur par thread ; ici, un seul
    // solveur les prouve l'un après l'autre.)
    const int us = p.human, them = 1 - us;
    Yolah::MoveList moves;
    o.walls.moves(p.start, us, moves);
    for (Move m : moves) {
        const uint64_t to = m != Move::none() ? uint64_t(1) << m.to_sq() : 0;
        const bool hit = o.walls.targets & to;         // ce coup prend une cible
        Yolah y = p.start;
        y.play(m);
        State s = s0;
        // Les trois premiers cas sont réglés par le coup lui-même, sans recherche.
        bool key;
        int v;
        if (p.goal == Goal::First && hit) key = true;                                    // il a gagné
        else if (p.goal == Goal::All && hit && !(o.walls.eligible(us) & y.free_squares())) key = true;   // sa dernière
        else if (s.kings = s0.kings.after(us, m); p.goal == Goal::Kings && s.kings.ends(y.free_squares(), us, v)) key = v > 0;
        else {
            // Une cible à personne que nous prenons : l'adversaire ne pourra plus prendre
            // toutes les siennes (le bit `dead` de son camp ; seul l'objectif All le lit).
            if (hit && !(o.walls.only[us] & to)) s.dead |= uint8_t(1 << them);
            key = reaches(solver, p, y, s, hit, stop, ok);
            if (!ok) return c;                         // faisable, coups clés non comptés
        }
        if (key) c.keys.push_back(m);
    }
    c.nb_moves = int(moves.size());
    c.keys_counted = true;
    return c;
}

}  // namespace final_goals
