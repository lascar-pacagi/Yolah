// =============================================================================
//  final_points.cpp — le solveur exact des points, commenté
// =============================================================================
//  Lire d'abord doc/final_points.h (le crédit de coups, la clé, la table par
//  paires, l'ordre, les coups garantis, le verdict).
//  Plan de ce fichier :
//    1. outils        grow, reach, les 8 symétries, le mélange des clés, les rayons
//    2. garantis      les coups qu'un camp jouera quoi que fasse l'autre
//    3. la table      construction, lecture (probe), écriture (store)
//    4. la réduction  les régions privées vers le crédit ; la clé canonique
//    5. l'ordre       la note des coups
//    6. search        l'alpha-bêta sur l'état réduit
//    7. solve         la racine : la valeur, puis un coup qui l'atteint
//    8. verify        le verdict d'un puzzle, ses coups clés
// =============================================================================

#include "final_points.h"
#include "magic.h"
#include <algorithm>
#include <bit>

namespace final_points {

// ── 1. Outils ────────────────────────────────────────────────────────────────

namespace {

// b et ses 8 voisines (expliqué dans doc/final_solver.cpp, section 1).
uint64_t grow(uint64_t b) {
    constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
    const uint64_t row = b | ((b << 1) & NOT_A) | ((b >> 1) & NOT_H);
    return row | (row << 8) | (row >> 8);
}

// Les cases libres que `pieces` pourront atteindre un jour : une inondation.
uint64_t reach(uint64_t pieces, uint64_t free) {
    uint64_t r = grow(pieces) & free, prev = 0;
    while (r != prev) {
        prev = r;
        r = grow(r) & free;
    }
    return r;
}

// Les 8 symétries du plateau se composent de trois gestes simples.
//
// Retourner les rangées (1 ↔ 8) : une rangée est un octet, il suffit d'inverser
// l'ordre des 8 octets.
uint64_t flip_v(uint64_t x) { return __builtin_bswap64(x); }
// Miroir des colonnes (a ↔ h) : dans chaque octet, inverser l'ordre des 8 bits.
// On échange les bits voisins, puis les paires voisines, puis les moitiés.
uint64_t mirror_h(uint64_t x) {
    constexpr uint64_t k1 = 0x5555555555555555ULL, k2 = 0x3333333333333333ULL, k4 = 0x0f0f0f0f0f0f0f0fULL;
    x = ((x >> 1) & k1) | ((x & k1) << 1);
    x = ((x >> 2) & k2) | ((x & k2) << 2);
    return ((x >> 4) & k4) | ((x & k4) << 4);
}
// Transposer (la colonne f, rangée r devient la colonne r, rangée f). On échange
// les deux blocs 4 × 4 hors de la diagonale, puis de même dans chaque bloc avec
// des blocs 2 × 2, puis 1 × 1. « t = masque & (x ^ x décalé) » repère les bits
// qui diffèrent entre les deux blocs, et « x ^= t ^ (t décalé) » les échange.
uint64_t transpose(uint64_t x) {
    constexpr uint64_t k1 = 0x5500550055005500ULL, k2 = 0x3333000033330000ULL, k4 = 0x0f0f0f0f00000000ULL;
    uint64_t t = k4 & (x ^ (x << 28)); x ^= t ^ (t >> 28);
    t = k2 & (x ^ (x << 14)); x ^= t ^ (t >> 14);
    t = k1 & (x ^ (x << 7));  x ^= t ^ (t >> 7);
    return x;
}
// La symétrie numéro t (0 à 7) : les bits de t disent quels gestes faire, dans
// l'ordre transposer (4), miroir (2), retourner (1). t = 0 : ne rien faire.
uint64_t sym(int t, uint64_t x) {
    if (t & 4) x = transpose(x);
    if (t & 2) x = mirror_h(x);
    if (t & 1) x = flip_v(x);
    return x;
}
// La symétrie inverse : chaque geste est son propre inverse, on les refait donc
// dans l'ordre contraire.
uint64_t unsym(int t, uint64_t x) {
    if (t & 1) x = flip_v(x);
    if (t & 2) x = mirror_h(x);
    if (t & 4) x = transpose(x);
    return x;
}
// Les mêmes pour une seule case : un bitboard d'un bit, dont on relit la position.
int sym_sq(int t, int sq) { return std::countr_zero(sym(t, uint64_t(1) << sq)); }
int unsym_sq(int t, int sq) { return std::countr_zero(unsym(t, uint64_t(1) << sq)); }

// Un mélangeur (la fin de splitmix64) : chaque bit de l'entrée change en moyenne
// la moitié des bits de la sortie. Il transforme des bitboards, qui se
// ressemblent beaucoup d'une position à l'autre, en clés bien réparties.
uint64_t mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// RAY_BEHIND.t[sq][to] : si `to` est sur une des 8 lignes qui partent de sq, les
// cases de cette ligne à partir de `to` en s'éloignant ; sinon rien. Une pièce en
// sq qui voyait ces cases les perd toutes quand `to` se remplit. Exemple : une
// pièce en a1 et un coup qui arrive en a4 : elle perd a4, a5, a6, a7, a8. Calculé
// une fois pour toutes au lancement.
struct RayBehind {
    uint64_t t[64][64] = {};
    RayBehind() {
        for (int sq = 0; sq < 64; sq++)
            for (int dr = -1; dr <= 1; dr++)
                for (int df = -1; df <= 1; df++) {   // les 8 directions (dr, df)
                    if (!dr && !df) continue;        // (0, 0) n'est pas une direction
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

// ── 2. Les coups garantis ────────────────────────────────────────────────────
// Le nombre de coups que le DÉFENSEUR est sûr de jouer dans les cases libres f,
// quoi que fasse l'ATTAQUANT (et même s'il ne cherche qu'à le gêner).
//
// L'idée : on réserve à chaque pièce du défenseur une ou deux cases libres
// VOISINES, différentes pour chaque pièce. Aller sur une case voisine ne traverse
// rien : personne ne peut barrer la route, il faut occuper la case elle-même. Et
// l'attaquant n'occupe qu'une case par coup.
//
//   • une PAIRE (deux cases réservées à la même pièce) donne un coup sûr :
//     l'attaquant en prend une, le défenseur va sur l'autre ;
//   • une case SEULE ne donne un coup que si le défenseur y va avant que
//     l'attaquant la prenne : à deux, ils en consomment une chacun par tour, le
//     défenseur en a donc la moitié.
//
// Avec k2 paires et k1 cases seules :
//
//     le défenseur a le trait :  k2 + ⌈k1 / 2⌉   (il se sert le premier)
//     l'attaquant a le trait  :  k2 + ⌊k1 / 2⌋
//
// Exemple : k2 = 1, k1 = 3. Au défenseur de jouer : 1 + 2 = 3 coups sûrs. À
// l'attaquant : 1 + 1 = 2.
//
// Un cas un peu meilleur, à l'attaquant de jouer : pas de paire, et aucune des
// cases seules n'est à portée de son PROCHAIN coup (att_1). Il ne peut en prendre
// aucune tout de suite, le défenseur se sert donc le premier : ⌈k1 / 2⌉. (Avec une
// paire, l'attaquant pourrait y jouer d'abord, forcer la réponse, et menacer une
// case seule au coup d'après : on ne l'applique pas.)
int guaranteed_moves(uint64_t f, uint64_t defender, uint64_t attacker, bool attacker_to_move) {
    const uint64_t occ = ~f;                  // tout ce qui n'est pas libre arrête une pièce
    uint64_t att_1 = 0;                       // les cases que l'attaquant atteint en un coup
    for (uint64_t ps = attacker; ps; ps &= ps - 1) att_1 |= attacks_bb(Square(std::countr_zero(ps)), occ) & f;
    uint64_t nbr[16];                         // pour chaque pièce mobile du défenseur, ses voisines libres
    int np = 0;
    for (uint64_t ps = defender; ps; ps &= ps - 1)
        if (const uint64_t n = grow(ps & -ps) & f) nbr[np++] = n;   // ps & -ps : la pièce seule
    uint64_t used = 0;                        // les cases déjà réservées
    bool taken[16] = {};                      // les pièces déjà servies
    int k2 = 0, k1 = 0, k1_in_att = 0;
    // Les paires : à chaque tour, la pièce qui a le moins de voisines disponibles
    // (mais au moins 2), pour ne pas gâcher les cases des pièces plus à l'étroit.
    for (;;) {
        int best_i = -1, best_c = 999;
        for (int i = 0; i < np; i++) {
            if (taken[i]) continue;
            const int c = std::popcount(nbr[i] & ~used);
            if (c >= 2 && c < best_c) { best_c = c; best_i = i; }
        }
        if (best_i < 0) break;                // plus aucune pièce n'a deux voisines disponibles
        taken[best_i] = true;
        uint64_t avail = nbr[best_i] & ~used;
        const uint64_t s1 = avail & -avail;   // une première case (le bit le plus bas)…
        avail &= avail - 1;                   // …qu'on retire…
        used |= s1 | (avail & -avail);        // …et une deuxième
        k2++;
    }
    // Les pièces restantes : une case seule si possible, de préférence hors de
    // portée du prochain coup de l'attaquant.
    for (int i = 0; i < np; i++) {
        if (taken[i]) continue;
        const uint64_t avail = nbr[i] & ~used;
        if (!avail) continue;
        const uint64_t safe = avail & ~att_1;
        const uint64_t pick = safe ? safe & -safe : avail & -avail;
        used |= pick;
        k1++;
        k1_in_att += (pick & att_1) != 0;
    }
    if (!attacker_to_move) return k2 + (k1 + 1) / 2;
    if (k2 == 0 && k1 > 0 && k1_in_att == 0) return (k1 + 1) / 2;
    return k2 + k1 / 2;
}

}  // namespace

// ── 3. La table ──────────────────────────────────────────────────────────────

Solver::Solver(int tt_bits) {
    const size_t size = size_t(1) << std::max(tt_bits, 1);   // au moins une paire
    table.resize(size);
    // size − 1 garde les bits de poids faible de la clé ; retirer le dernier bit
    // (& ~1) donne toujours un numéro pair, la première entrée d'une paire.
    mask = (size - 1) & ~uint64_t(1);
}

// L'entrée de `key`, dans l'une ou l'autre des deux places ; nul si absente.
const Solver::Entry* Solver::probe(uint64_t key) const {
    const Entry* b = &table[key & mask];
    if (b[0].valid && b[0].key == key) return &b[0];
    if (b[1].valid && b[1].key == key) return &b[1];
    return nullptr;
}

// Range ce qu'une recherche dans ]alpha, beta[ vient d'apprendre. La valeur v
// d'un alpha-bêta fail-soft est une borne inférieure si v > alpha, une borne
// supérieure si v < beta, et donc exacte entre les deux. Les bornes d'avant
// restent vraies : on garde les plus serrées des deux.
// `move` est un coup du plateau (none : aucun, ou le tempo) ; il est tourné dans
// le repère de la clé avec la symétrie `sym` choisie par make_key.
void Solver::store(uint64_t key, int alpha, int beta, int value, Move move, int sym, uint64_t work) {
    Entry e;
    e.key = key;
    e.valid = true;
    if (move != Move::none()) e.move = Move(Square(sym_sq(sym, move.from_sq())), Square(sym_sq(sym, move.to_sq())));
    int lower = -127, upper = 127;
    if (const Entry* old = probe(key)) {
        lower = old->lower;
        upper = old->upper;
        if (e.move == Move::none()) e.move = old->move;   // un ancien coup vaut mieux qu'aucun
    }
    if (value > alpha) lower = std::max(lower, value);
    if (value < beta)  upper = std::min(upper, value);
    e.lower = int8_t(lower);
    e.upper = int8_t(upper);
    e.work = uint32_t(std::min<uint64_t>(work, 0xFFFFFFFFULL));
    Entry* b = &table[key & mask];
    if (b[0].valid && b[0].key == key) { b[0] = e; return; }        // la même position : mise à jour
    if (b[0].valid && e.work < b[0].work) { b[1] = e; return; }     // moins chère que la place 0 : place 1
    if (b[0].valid) b[1] = b[0];                                    // plus chère : l'ancienne descend
    b[0] = e;
}

// ── 4. La réduction et la clé ────────────────────────────────────────────────

// Faut-il s'arrêter (le bouton « Arrêter ») ? Une fois vu, l'arrêt est retenu dans
// `aborted`, que solve() lit à la fin pour dire que la réponse n'est pas une preuve.
bool Solver::stopped() {
    if (stop && stop->load(std::memory_order_relaxed)) aborted = true;
    return aborted;
}

// Fait passer les régions privées des deux camps dans le crédit et les retire des
// cases libres. Rend faux si la recherche a été arrêtée pendant le calcul d'une
// région (une pièce seule dans une grande région peut demander des minutes : il
// faut pouvoir arrêter là aussi).
bool Solver::reduce(State& s) {
    if (!s.free) return true;
    // Un test rapide d'abord : si les deux camps atteignent les mêmes cases, il n'y
    // a aucune région privée. C'est le cas le plus fréquent loin de la fin.
    if (reach(s.mine, s.free) == reach(s.theirs, s.free)) return true;
    // solo::split demande une position : on en fabrique une, le camp au trait en
    // Noir. priv[0] contient alors nos groupes de régions, priv[1] les siens. Une
    // région privée reliée à une région disputée par une pièce qui touche les deux
    // n'y est pas : cette pièce peut partir d'un côté ou de l'autre, la région n'est
    // pas encore une réserve, elle reste donc sur le plateau.
    Yolah y;
    y.set_state(s.mine, s.theirs, ~(s.mine | s.theirs | s.free), 0, 0, 0);
    const solo::Split sp = solo::split(y);
    for (const auto& c : sp.priv[0]) {
        s.credit += solo.value(c.free, c.pieces);
        s.free &= ~c.free;
    }
    for (const auto& c : sp.priv[1]) {
        s.credit -= solo.value(c.free, c.pieces);
        s.free &= ~c.free;
    }
    return !solo.interrupted();
}

// La clé de l'état : la plus petite des clés de ses 8 images. sym_used : la
// symétrie qui la donne, pour tourner le coup de la table.
uint64_t Solver::make_key(const State& s, int& sym_used) {
    // Seulement ce qui compte encore : les pièces mobiles (une voisine libre) et les
    // cases libres que quelqu'un peut atteindre.
    uint64_t f = s.free;
    const uint64_t m = s.mine & grow(f), th = s.theirs & grow(f);
    f &= reach(m, f) | reach(th, f);
    // Le crédit fait partie de l'état. + 1000 : un nombre positif, avant la
    // conversion en entier sans signe.
    const uint64_t c_mix = mix(uint64_t(uint32_t(s.credit + 1000)));
    uint64_t best = ~uint64_t(0);
    sym_used = 0;
    for (int t = 0; t < 8; t++) {
        // Les trois bitboards l'un après l'autre, mélangés à chaque étape : échanger
        // m et th donne une autre clé (mes pièces ne sont pas les siennes).
        const uint64_t k = mix(mix(mix(sym(t, m)) ^ sym(t, th)) ^ sym(t, f)) ^ c_mix;
        if (k < best) { best = k; sym_used = t; }
    }
    return best ? best : 1;
}

// ── 5. L'ordre des coups ─────────────────────────────────────────────────────
// Trie moves[first..n[ par la note 2 × (coups adverses après) − (nos coups
// après), la plus petite d'abord, puis par l'historique. On ne joue aucun coup
// pour cela : on part des cases vues MAINTENANT par chaque pièce, et on retire ce
// que chaque coup leur fait perdre.
void Solver::sort_moves(const State& s, Move* moves, int first, int n) const {
    if (n - first <= 1) return;
    const uint64_t f = s.free, occ = ~f;
    uint64_t atk[16], own_atk[16];       // les cases libres vues par chaque pièce adverse, par chacune des nôtres
    uint8_t sq[16], own_sq[16];          // où sont ces pièces
    int k_opp = 0, base_opp = 0, k_own = 0, base_own = 0;   // combien, et le total de leurs coups
    for (uint64_t th = s.theirs; th; th &= th - 1) {
        const Square p = Square(std::countr_zero(th));   // une pièce adverse après l'autre
        atk[k_opp] = attacks_bb(p, occ) & f;
        sq[k_opp] = uint8_t(p);
        base_opp += std::popcount(atk[k_opp++]);
    }
    for (uint64_t mp = s.mine; mp; mp &= mp - 1) {
        const Square p = Square(std::countr_zero(mp));
        own_atk[k_own] = attacks_bb(p, occ) & f;
        own_sq[k_own] = uint8_t(p);
        base_own += std::popcount(own_atk[k_own++]);
    }
    int64_t keys[Yolah::MAX_NB_MOVES];
    for (int i = first; i < n; i++) {
        const int fr = moves[i].from_sq(), to = moves[i].to_sq();
        // L'adversaire perd les cases cachées derrière `to` (le départ, lui, devient
        // un trou : il était occupé, il ne s'ouvre pas).
        int opp_after = base_opp;
        for (int p = 0; p < k_opp; p++) opp_after -= std::popcount(atk[p] & RAY_BEHIND.t[sq[p]][to]);
        // Nous : la pièce jouée perd toutes ses anciennes cases et en voit de
        // nouvelles depuis `to` ; les autres perdent celles derrière `to`.
        const uint64_t f_after = f & ~(uint64_t(1) << to);
        int own_after = base_own + std::popcount(attacks_bb(Square(to), ~f_after) & f_after);
        for (int p = 0; p < k_own; p++)
            own_after -= std::popcount(own_sq[p] == fr ? own_atk[p] : own_atk[p] & RAY_BEHIND.t[own_sq[p]][to]);
        // Un seul nombre pour les deux critères : la note dans les 32 bits de poids
        // fort, l'historique (à soustraire : beaucoup de coupures = d'abord) dans les
        // 32 autres.
        keys[i] = (int64_t(2 * opp_after - own_after) << 32) - int64_t(hist[fr][to]);
    }
    // Un tri par insertion : quelques dizaines de coups au plus.
    for (int i = first + 1; i < n; i++) {
        const Move mv = moves[i];
        const int64_t kv = keys[i];
        int j = i - 1;
        for (; j >= first && keys[j] > kv; j--) {
            moves[j + 1] = moves[j];
            keys[j + 1] = keys[j];
        }
        moves[j + 1] = mv;
        keys[j + 1] = kv;
    }
}

// ── 6. La recherche ──────────────────────────────────────────────────────────
// Le restant de l'état s pour le camp au trait, fail-soft dans ]alpha, beta[.
int Solver::search(State s, int alpha, int beta) {
    const uint64_t nodes0 = nb_nodes++;
    if (stopped()) return 0;

    // 6.1 La réduction : les régions devenues privées passent dans le crédit, puis
    // les pièces mortes et les cases que personne n'atteint disparaissent.
    if (!reduce(s)) {
        aborted = true;
        return 0;
    }
    uint64_t f = s.free;
    s.mine &= grow(f);
    s.theirs &= grow(f);
    f &= reach(s.mine, f) | reach(s.theirs, f);
    s.free = f;
    if (!f) return s.credit;             // plus rien de disputé : il ne reste que les réserves

    // 6.2 La borne simple : au mieux nous prenons toutes les cases disputées, au
    // pire l'adversaire les prend toutes.
    const int nf = std::popcount(f);
    if (s.credit + nf <= alpha) return s.credit + nf;
    if (s.credit - nf >= beta) return s.credit - nf;

    // 6.3 La table. Ses bornes sont vraies : elles répondent, ou resserrent la
    // fenêtre. Son coup est ramené dans le repère du plateau.
    int sym_t = 0;
    const uint64_t k = make_key(s, sym_t);
    Move tt_move = Move::none();
    if (const Entry* e = probe(k)) {
        if (e->lower >= beta) return e->lower;
        if (e->upper <= alpha) return e->upper;
        if (e->lower == e->upper) return e->lower;
        alpha = std::max(alpha, int(e->lower));
        beta = std::min(beta, int(e->upper));
        if (e->move != Move::none())
            tt_move = Move(Square(unsym_sq(sym_t, e->move.from_sq())), Square(unsym_sq(sym_t, e->move.to_sq())));
    }
    const int alpha0 = alpha;            // la fenêtre de cette recherche, pour store()

    // 6.4 Les coups garantis, seulement si la borne simple est à 8 cases ou moins de
    // la fenêtre (sinon le calcul a peu de chances de servir). Une coupure est
    // rangée dans la table avec un coût de 1 nœud.
    if (nf >= 2) {
        if (s.credit + nf - GUARANTEED_MARGIN <= alpha) {
            // l'adversaire (défenseur) jouera au moins g coups, nous avons le trait
            const int up = s.credit + nf - 2 * guaranteed_moves(f, s.theirs, s.mine, true);
            if (up <= alpha) { store(k, alpha0, beta, up, Move::none(), sym_t, 1); return up; }
        }
        if (s.credit - nf + GUARANTEED_MARGIN >= beta) {
            // nous jouerons au moins g coups, et nous avons le trait
            const int lo = s.credit + 2 * guaranteed_moves(f, s.mine, s.theirs, false) - nf;
            if (lo >= beta) { store(k, alpha0, beta, lo, Move::none(), sym_t, 1); return lo; }
        }
    }

    // 6.5 Les coups du plateau, puis le tempo si notre crédit est positif (il a le
    // numéro n, après tous les autres).
    Move moves[Yolah::MAX_NB_MOVES];
    int n = 0;
    const uint64_t occ = ~f;
    for (uint64_t ps = s.mine; ps; ps &= ps - 1) {
        const int from = std::countr_zero(ps);
        for (uint64_t to = attacks_bb(Square(from), occ) & f; to; to &= to - 1)
            moves[n++] = Move(Square(from), Square(std::countr_zero(to)));
    }
    const int total_moves = n + (s.credit > 0 ? 1 : 0);
    // Le coup de la table en tête ; les autres ne seront triés que s'il ne coupe pas.
    int sorted_from = 0;
    if (tt_move != Move::none())
        for (int i = 0; i < n; i++)
            if (moves[i] == tt_move) { std::swap(moves[0], moves[i]); sorted_from = 1; break; }
    if (sorted_from == 0) sort_moves(s, moves, 0, n);

    // 6.6 La boucle. Dans l'état de l'enfant, les camps sont échangés et le crédit
    // change de signe (il est toujours vu du camp au trait). Tout coup rapporte 1
    // point ; le restant de l'enfant est vu de l'adversaire, d'où 1 − restant, et sa
    // fenêtre est ]1 − beta, 1 − alpha[.
    int best = -127;
    Move best_move = Move::none();
    for (int i = 0; i < total_moves; i++) {
        if (i == 1 && sorted_from == 1) sort_moves(s, moves, 1, n);
        State child;
        if (i < n) {
            const uint64_t fb = uint64_t(1) << moves[i].from_sq(), tb = uint64_t(1) << moves[i].to_sq();
            // la pièce passe de fb à tb ; tb n'est plus libre, fb devient un trou (il
            // n'était pas libre, il n'y a rien à faire)
            child = State{s.theirs, (s.mine & ~fb) | tb, f & ~tb, -s.credit};
        } else {
            child = State{s.theirs, s.mine, f, -(s.credit - 1)};   // le tempo : une réserve de moins, le même plateau
        }
        // (Dans le vrai solveur, le partage entre threads commence ici, au deuxième
        // coup : voir split dans doc/final_ybwc.cpp.)
        const int v = 1 - search(child, 1 - beta, 1 - alpha);
        if (aborted) return 0;           // v ne vaut rien : ne rien en faire
        if (v > best) {
            best = v;
            best_move = i < n ? moves[i] : Move::none();
            if (v > alpha) {
                alpha = v;
                if (v >= beta) {         // l'adversaire évitera cette position : coupure
                    // Une coupure loin de la fin a économisé plus de travail : elle
                    // compte pour le carré du nombre de cases.
                    if (i < n) hist[moves[i].from_sq()][moves[i].to_sq()] += uint32_t(nf * nf);
                    break;
                }
            }
        }
    }
    store(k, alpha0, beta, best, best_move, sym_t, nb_nodes - nodes0);
    return best;
}

// ── 7. La racine ─────────────────────────────────────────────────────────────
Solver::Result Solver::solve(const Yolah& y, int alpha, int beta, bool want_move, const std::atomic_bool* stop_flag) {
    stop = stop_flag;
    aborted = false;
    nb_nodes = 0;
    std::fill(&hist[0][0], &hist[0][0] + 64 * 64, 0u);   // l'historique est neuf à chaque question ; la table reste
    solo.stop = stop_flag;
    solo.resume();                       // efface un éventuel arrêt précédent
    const uint8_t us = y.current_player(), them = Yolah::other_player(us);
    // Au départ, tout est sur le plateau et le crédit est nul : la première
    // réduction s'en charge.
    const State root{y.bitboard(us), y.bitboard(them), y.free_squares(), 0};
    Result res;
    res.value = search(root, alpha, beta);

    // Un coup qui atteint la valeur. La recherche ne le donne pas : le meilleur
    // « coup » de l'état réduit peut être le tempo, qui ne dit pas quel coup jouer
    // dans quelle région. On essaie donc les vrais coups de y, un par un, avec une
    // question à deux réponses : 1 − restant(enfant) ≥ t, c'est-à-dire
    // restant(enfant) ≤ 1 − t, la fenêtre nulle ]1 − t, 2 − t[. La table est pleine :
    // ces questions coûtent peu.
    Yolah::MoveList ml;
    y.moves(ml);
    if (want_move && !aborted && ml.size() && ml[0] != Move::none()) {
        res.move = ml[0];                // sous la fenêtre, on ne sait rien de mieux que le premier coup
        if (res.value > alpha) {
            // Le coup de la table d'abord : c'est souvent lui.
            State r = root;
            reduce(r);
            int st;
            std::vector<Move> order(ml.begin(), ml.end());
            const uint64_t k = make_key(r, st);
            if (const Entry* e = probe(k); e && e->move != Move::none()) {
                const Move m{Square(unsym_sq(st, e->move.from_sq())), Square(unsym_sq(st, e->move.to_sq()))};
                // rotate : m passe en tête, les autres gardent leur ordre
                if (auto it = std::find(order.begin(), order.end(), m); it != order.end()) std::rotate(order.begin(), it, it + 1);
            }
            // Au-dessus de la fenêtre, il suffit d'atteindre beta.
            const int t = std::min(res.value, beta);
            for (Move m : order) {
                Yolah c = y;
                c.play(m);
                const State cs{c.bitboard(them), c.bitboard(us), c.free_squares(), 0};
                const int r_c = search(cs, 1 - t, 2 - t);
                if (aborted) break;
                if (r_c <= 1 - t) { res.move = m; break; }
            }
        }
    }
    solo.stop = nullptr;                 // le drapeau peut disparaître après cet appel
    res.complete = !aborted;
    res.nodes = nb_nodes;
    return res;
}

// ── 8. Le verdict d'un puzzle ────────────────────────────────────────────────

// L'avance finale du joueur `human` depuis y atteint-elle `margin` ? Une seule
// question. `ok` : faux si elle a été arrêtée.
static bool reaches(Solver& solver, const Yolah& y, uint8_t human, int margin, const std::atomic_bool* stop, bool& ok) {
    const uint8_t stm = y.current_player();
    const int current = y.score(stm);    // l'écart actuel, vu du camp au trait (bonus compris)
    // Le joueur au trait : « final ≥ margin ? ». L'adversaire au trait : le joueur
    // atteint margin si l'écart vu de l'adversaire est ≤ −margin, donc si la réponse à
    // « final adverse ≥ 1 − margin ? » est non.
    const int t = stm == human ? margin : 1 - margin;
    // final ≥ t ⇔ restant ≥ t − current : la fenêtre nulle ]t − 1 − current, t − current[.
    const Solver::Result r = solver.solve(y, t - 1 - current, t - current, false, stop);
    ok = r.complete;
    const bool yes = r.value >= t - current;
    return stm == human ? yes : !yes;
}

// Le verdict : « le joueur finit-il avec au moins `margin` points d'avance, quoi que
// fasse l'adversaire ? », puis les coups clés, une question par coup.
Check verify(const Yolah& start, uint8_t human, int margin, const std::atomic_bool* stop) {
    Check c;
    if (std::popcount(start.free_squares()) > MAX_FREE) return c;   // Inconnu, sans essayer
    Solver solver;                       // un seul solveur, donc une seule table, pour toutes les questions
    bool ok = false;
    const bool feasible = reaches(solver, start, human, margin, stop, ok);
    if (!ok) return c;                   // arrêté : Inconnu
    if (!feasible && margin == 1) {      // « gagner » impossible : nul, ou perdu ?
        c.draw = reaches(solver, start, human, 0, stop, ok);
        if (!ok) return c;
    }
    c.verdict = feasible ? Verdict::Feasible : Verdict::Impossible;
    if (!feasible || start.current_player() != human) return c;
    // Les coups clés : ceux après lesquels l'objectif est encore atteint. (Quand c'est
    // l'adversaire qui commence, l'application cherche d'abord sa défense la plus
    // exigeante, puis compte les coups clés du joueur après elle : hardest_defence
    // dans app/yolah_app.cpp.)
    Yolah::MoveList moves;
    start.moves(moves);
    for (Move m : moves) {
        Yolah ch = start;
        ch.play(m);
        const bool key = reaches(solver, ch, human, margin, stop, ok);
        if (!ok) return c;               // faisable, coups clés non comptés
        if (key) c.keys.push_back(m);
    }
    c.nb_moves = int(moves.size());
    c.keys_counted = true;
    return c;
}

}  // namespace final_points
