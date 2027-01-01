// =============================================================================
//  FINAL_BABY — le code (voir doc/final_baby.h pour les idées)
// =============================================================================
//
//  Conventions de bitboard (celles de tout le projet) : la case a1 est le bit
//  0, b1 le bit 1, …, h1 le bit 7, a2 le bit 8, …, h8 le bit 63. Une case est
//  donc « rangée × 8 + colonne », les deux comptées à partir de 0.
#include "final_baby.h"
#include <algorithm>
#include <bit>
#include <map>
#include <tuple>

namespace final_baby {

namespace {

// -----------------------------------------------------------------------------
//  Outils de bitboard
// -----------------------------------------------------------------------------

// Les masques « tout sauf la colonne a » et « tout sauf la colonne h ». Décaler
// un bitboard d'un bit vers la gauche (<< 1) avance chaque case d'une colonne
// vers h, mais une case de la colonne h passerait sur la colonne a de la rangée
// suivante : on l'efface avec NOT_A après le décalage. Même chose dans l'autre
// sens avec NOT_H.
constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;

// Un ensemble de cases et toutes leurs voisines (les 8 directions du roi).
// D'abord la rangée : chaque case, sa voisine de gauche, sa voisine de droite.
// Puis cette bande décalée d'une rangée vers le haut (<< 8) et vers le bas
// (>> 8) : on obtient le carré 3 × 3 autour de chaque case. Les décalages de
// rangée n'ont pas besoin de masque : ce qui sort du plateau disparaît.
inline uint64_t grow(uint64_t b) {
    const uint64_t row = b | ((b << 1) & NOT_A) | ((b >> 1) & NOT_H);
    return row | (row << 8) | (row >> 8);
}

// Les cases libres que des pièces pourront encore atteindre un jour. Un coup
// de dame ne traverse que des cases libres, et deux cases consécutives d'une
// ligne sont voisines : une case est atteignable si on peut y aller de proche
// en proche, par pas de roi, sur des cases libres. On part des cases libres
// voisines des pièces et on grossit jusqu'à ce que plus rien ne change (un
// « remplissage par diffusion »).
inline uint64_t reach(uint64_t pieces, uint64_t free) {
    uint64_t r = grow(pieces) & free, prev = 0;
    while (r != prev) {
        prev = r;
        r = grow(r) & free;
    }
    return r;
}

// Les symétries du plateau. Trois involutions suffisent à engendrer les 8 :
//   flip_v    : la rangée r va en 7 − r ;
//   mirror_h  : la colonne c va en 7 − c ;
//   transpose : (rangée, colonne) → (colonne, rangée), la réflexion par la
//               diagonale a1-h8.

// flip_v. Une rangée est un octet du mot de 64 bits : inverser les rangées, c'est
// inverser l'ordre des octets (une seule instruction, bswap).
inline uint64_t flip_v(uint64_t x) { return __builtin_bswap64(x); }

// mirror_h. Les 8 rangées subissent la même chose en même temps : on en regarde une
// seule. La colonne a est le bit 0, donc sur le plateau >> déplace vers la gauche et
// << vers la droite. Trois échanges, de plus en plus larges :
//
//      départ                                      a b c d e f g h
//      1. les cases voisines (décalage 1, k1)      b a|d c|f e|h g
//      2. les paires voisines (décalage 2, k2)     d c b a|h g f e
//      3. les deux moitiés (décalage 4, k4)        h g f e d c b a
//
// Le masque marque la partie gauche de chaque échange :
//
//              a b c d e f g h
//      k1      # . # . # . # .
//      k2      # # . . # # . .
//      k4      # # # # . . . .
//
// L'étape 1, morceau par morceau (les deux autres se lisent de la même façon) :
//
//      (x >> 1) & k1     b . d . f . h .     les cases de droite vont à gauche
//      (x & k1) << 1     . a . c . e . g     les cases de gauche vont à droite
//      |                 b a d c f e h g     on réunit
inline uint64_t mirror_h(uint64_t x) {
    constexpr uint64_t k1 = 0x5555555555555555ULL, k2 = 0x3333333333333333ULL, k4 = 0x0f0f0f0f0f0f0f0fULL;
    x = ((x >> 1) & k1) | ((x & k1) << 1);
    x = ((x >> 2) & k2) | ((x & k2) << 2);
    return ((x >> 4) & k4) | ((x & k4) << 4);
}

// transpose. La colonne devient la rangée et inversement : g2 va en b7. Trois
// échanges, de plus en plus petits. Dans les dessins, chaque case dit D'OÙ VIENT son
// contenu.
//
// 1. Échanger le bloc 4 × 4 en haut à gauche et celui en bas à droite (les deux
//    autres sont sur la diagonale, ils restent où ils sont) :
//
//      8  a8 b8 c8 d8|e8 f8 g8 h8        8  e4 f4 g4 h4|e8 f8 g8 h8
//      7  a7 b7 c7 d7|e7 f7 g7 h7        7  e3 f3 g3 h3|e7 f7 g7 h7
//      6  a6 b6 c6 d6|e6 f6 g6 h6        6  e2 f2 g2 h2|e6 f6 g6 h6
//      5  a5 b5 c5 d5|e5 f5 g5 h5        5  e1 f1 g1 h1|e5 f5 g5 h5
//         -----------+-----------   →       -----------+-----------
//      4  a4 b4 c4 d4|e4 f4 g4 h4        4  a4 b4 c4 d4|a8 b8 c8 d8
//      3  a3 b3 c3 d3|e3 f3 g3 h3        3  a3 b3 c3 d3|a7 b7 c7 d7
//      2  a2 b2 c2 d2|e2 f2 g2 h2        2  a2 b2 c2 d2|a6 b6 c6 d6
//      1  a1 b1 c1 d1|e1 f1 g1 h1        1  a1 b1 c1 d1|a5 b5 c5 d5
//
// 2. La même chose avec les blocs 2 × 2, dans chaque bloc 4 × 4 (ici, celui du bas à
//    gauche) :
//
//      4  a4 b4|c4 d4        4  c2 d2|c4 d4
//      3  a3 b3|c3 d3        3  c1 d1|c3 d3
//         -----+-----   →       -----+-----
//      2  a2 b2|c2 d2        2  a2 b2|a4 b4
//      1  a1 b1|c1 d1        1  a1 b1|a3 b3
//
// 3. La même chose avec les cases seules, dans chaque bloc 2 × 2 :
//
//      2  a2 b2         2  b1 b2
//      1  a1 b1    →    1  a1 a2
//
// Le trajet de g2 : g2 → c6 → a8 → b7.
//
// Les décalages 28, 14 et 7 sont la distance entre deux cases échangées. Monter d'une
// rangée ajoute 8, aller d'une colonne vers la gauche retire 1 :
//      4 rangées en haut, 4 colonnes à gauche :  4 × 8 − 4 = 28
//      2 rangées en haut, 2 colonnes à gauche :  2 × 8 − 2 = 14
//      1 rangée  en haut, 1 colonne  à gauche :  1 × 8 − 1 =  7
//
// Les masques marquent la case en haut à gauche de chaque échange :
//
//            k4 (28)               k2 (14)               k1 (7)
//      8  # # # # . . . .    8  # # . . # # . .    8  # . # . # . # .
//      7  # # # # . . . .    7  # # . . # # . .    7  . . . . . . . .
//      6  # # # # . . . .    6  . . . . . . . .    6  # . # . # . # .
//      5  # # # # . . . .    5  . . . . . . . .    5  . . . . . . . .
//      4  . . . . . . . .    4  # # . . # # . .    4  # . # . # . # .
//      3  . . . . . . . .    3  # # . . # # . .    3  . . . . . . . .
//      2  . . . . . . . .    2  . . . . . . . .    2  # . # . # . # .
//      1  . . . . . . . .    1  . . . . . . . .    1  . . . . . . . .
//         a b c d e f g h       a b c d e f g h       a b c d e f g h
//
// L'échange lui-même (un « échange delta »). Soient H le bit d'une case marquée par le
// masque, en haut à gauche, et B celui de sa partenaire, en bas à droite :
//      t = k4 & (x ^ (x << 28))   x << 28 amène B sur la case de H : t y vaut H ^ B,
//                                 c'est-à-dire 1 si les deux cases diffèrent
//      x ^= t ^ (t >> 28)         case du haut : H ^ (H ^ B) = B
//                                 case du bas  : B ^ (H ^ B) = H
// Si les deux cases sont pareilles, t vaut 0 et rien ne change ; si elles diffèrent,
// les deux bits s'inversent, ce qui revient à les échanger.
inline uint64_t transpose(uint64_t x) {
    constexpr uint64_t k1 = 0x5500550055005500ULL, k2 = 0x3333000033330000ULL, k4 = 0x0f0f0f0f00000000ULL;
    uint64_t t = k4 & (x ^ (x << 28));   // 1. les blocs 4 × 4
    x ^= t ^ (t >> 28);
    t = k2 & (x ^ (x << 14));            // 2. les blocs 2 × 2
    x ^= t ^ (t >> 14);
    t = k1 & (x ^ (x << 7));             // 3. les cases seules
    x ^= t ^ (t >> 7);
    return x;
}

// La symétrie numéro t (0 à 7) : ses trois bits disent lesquelles des trois
// involutions appliquer (transpose si le bit 2, puis mirror si le bit 1, puis
// flip si le bit 0). t = 0 est l'identité ; t = 3 (mirror puis flip) est le
// demi-tour.
inline uint64_t symmetry(int t, uint64_t x) {
    if (t & 4) x = transpose(x);
    if (t & 2) x = mirror_h(x);
    if (t & 1) x = flip_v(x);
    return x;
}
// L'inverse de symmetry(t) : les mêmes trois étapes dans l'ordre inverse
// (chacune est sa propre inverse).
inline uint64_t unsymmetry(int t, uint64_t x) {
    if (t & 1) x = flip_v(x);
    if (t & 2) x = mirror_h(x);
    if (t & 4) x = transpose(x);
    return x;
}

// Un coup vu dans l'image par la symétrie t, et le retour. La table range les
// coups dans l'image qui donne la clé (la plus petite des 8) : quand la position
// revient sous une autre de ses images, le coup est retrouvé au bon endroit. Une
// case est un bitboard d'un seul bit : on lui applique la symétrie, puis
// countr_zero redonne le numéro de la case.
inline Move to_image(int t, Move m) {
    return Move(Square(std::countr_zero(symmetry(t, uint64_t(1) << m.from_sq()))),
                Square(std::countr_zero(symmetry(t, uint64_t(1) << m.to_sq()))));
}
inline Move from_image(int t, int from, int to) {
    return Move(Square(std::countr_zero(unsymmetry(t, uint64_t(1) << from))),
                Square(std::countr_zero(unsymmetry(t, uint64_t(1) << to))));
}

// Un brassage de 64 bits (la finale de « splitmix64 »). Il sert à fabriquer la clé de
// la table à partir des bitboards. Les bits du bas de la clé choisissent la place
// dans la table, et deux positions voisines ont des bitboards presque identiques :
// sans brassage, elles tomberaient aux mêmes places. Mesuré avec les 2016 plateaux
// de deux cases occupées, à ranger dans 2048 places selon les 11 bits du bas : 67
// places utilisées sans brassage, 1268 avec (un tirage au hasard : environ 1280).
//
// Deux opérations, chacune corrige le défaut de l'autre :
//      x *= constante     un bit n'influence que lui-même et les bits AU-DESSUS
//      x ^= x >> 30       les bits du haut sont mélangés à ceux du bas
// On les alterne. Changeons un seul bit de l'entrée et regardons la sortie. L'idéal :
// chacun des 64 bits de sortie change une fois sur deux, quel que soit le bit
// d'entrée changé. Mesuré après chaque ligne :
//
//      après la ligne         bits changés      chance de changer, selon le bit
//                             (en moyenne)      d'entrée et le bit de sortie
//      1. x ^= x >> 30             1,5               de 0 à 100 %
//      2. x *= 0xbf58…            25,8               de 0 à 100 %
//      3. x ^= x >> 27            33,3               de 0 à 100 %
//      4. x *= 0x94d0…            32,1               de 0 à 100 %
//      5. x ^ (x >> 31)           32,0               de 49 à 51 %
//
// La moyenne est vite bonne, mais certains bits restent prévisibles jusqu'à la
// dernière ligne.
//
// Rien n'est perdu : chaque ligne peut se défaire (x ^= x >> n en partant des bits du
// haut, qui n'ont pas changé ; la multiplication parce que la constante est impaire,
// donc inversible modulo 2^64). Deux entrées différentes donnent toujours deux sorties
// différentes ; une collision n'est possible que lorsque key combine plusieurs
// bitboards en 64 bits.
//
// Les nombres 30, 27, 31 et les deux constantes ne viennent pas d'une formule : David
// Stafford les a trouvés par une recherche sur ordinateur, selon ce critère du « un
// bit sur deux ».
inline uint64_t mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Y a-t-il au moins un coup sur le plateau dans cette liste ? Le générateur de
// coups du projet rend la liste { Move::none() } (un seul « coup nul », le
// passe) quand le joueur est bloqué.
inline bool has_board_moves(const Yolah::MoveList& ml) {
    return !(ml.size() == 1 && ml[0] == Move::none());
}

}  // namespace

// -----------------------------------------------------------------------------
//  Le solveur
// -----------------------------------------------------------------------------

Solver::Solver(int tt_bits) {
    // Une entrée « vide » : clé 0, encadrement [−2, 2] (rien de prouvé : les
    // vraies valeurs sont entre −1 et 1), pas de coup. Une vraie position dont
    // la clé vaudrait 0 serait prise pour vide : une chance sur 2^64.
    table.assign(size_t(1) << tt_bits, Entry{0, -2, 2, 0, 0, 0});
    // L'allocation ne sait rien des cases de deux entrées : c'est un tableau
    // ordinaire de 2^tt_bits entrées, soit 2^(tt_bits − 1) cases. Le regroupement par
    // deux n'existe que dans la façon de calculer l'indice, donc dans mask :
    //      table.size() − 1    tous les indices possibles (8 entrées : 7 = 111)
    //      & ~1                on efface le bit 0 : il ne reste que les pairs (110)
    // probe et store lisent alors l'entrée d'indice pair et la suivante. On ne sort
    // jamais du tableau : sa taille est paire (tt_bits ≥ 1), le plus grand indice
    // pair est donc table.size() − 2, et le suivant est la dernière entrée.
    mask = (table.size() - 1) & ~uint64_t(1);
}

// La position de clé k dans la table : dans l'une des deux places de sa case, ou
// absente (nullptr).
//
// La table est un seul long tableau, dont les entrées vont deux par deux. Avec 8
// entrées (mask = 6, en binaire 110) :
//
//      entrée      0   1 | 2   3 | 4   5 | 6   7
//      case          0   |   1   |   2   |   3
//
// Soit une clé qui finit par …101. k & mask garde …10 et met le dernier bit à 0 : 100,
// soit 4, toujours un indice pair, celui de la première entrée d'une case. b est un
// pointeur sur cette entrée, et les indices se comptent à partir de lui :
//      b[0]  est  table[4]    la première place de la case (la recherche la plus chère)
//      b[1]  est  table[5]    la seconde, juste après (la plus récente)
// Beaucoup de positions partagent la même case : on compare donc la clé entière,
// rangée dans l'entrée, pour savoir si l'une des deux est bien la nôtre.
Solver::Entry* Solver::probe(uint64_t k) {
    Entry* b = &table[k & mask];
    return b[0].key == k ? &b[0]     // la première place
         : b[1].key == k ? &b[1]     // la seconde
         : nullptr;                  // ni l'une ni l'autre : position absente
}

// Ranger ce qu'on sait de la position k. Si elle est déjà dans la case, on met sa
// place à jour (et si c'était la seconde place et qu'elle coûte maintenant plus
// que la première, elles échangent). Sinon il faut évincer quelqu'un : si la
// nouvelle a coûté au moins autant que celle de la première place, elle la prend
// et l'ancienne descend à la seconde (qui perd son occupant) ; sinon elle prend
// la seconde. La première place garde ainsi les recherches les plus chères, la
// seconde suit le travail en cours.
void Solver::store(uint64_t k, int lo, int hi, Move m, uint64_t work) {
    Entry* b = &table[k & mask];
    const Entry e{k, int8_t(lo), int8_t(hi), m == Move::none() ? uint8_t(0) : uint8_t(m.from_sq()),
                  m == Move::none() ? uint8_t(0) : uint8_t(m.to_sq()), uint32_t(std::min<uint64_t>(work, UINT32_MAX))};
    if (b[0].key == k) b[0] = e;
    else if (b[1].key == k) {
        b[1] = e;
        if (b[1].work > b[0].work) std::swap(b[0], b[1]);
    } else if (e.work >= b[0].work) {
        b[1] = b[0];
        b[0] = e;
    } else b[1] = e;
}

// Retire du plateau les régions privées et les verse au crédit.
void Solver::take_private_regions(State& s) {
    const uint64_t free = ~(s.black | s.white | s.holes);
    // Test rapide avant le travail : les cases que Noir peut atteindre et celles
    // que Blanc peut atteindre. Si ce sont exactement les mêmes, aucune case
    // n'est privée (une case privée est atteinte par un seul camp), et on
    // s'arrête là : c'est le cas de presque toutes les positions de l'ouverture.
    const uint64_t rb = reach(s.black, free), rw = reach(s.white, free);
    if ((rb ^ rw) == 0) return;
    // Le découpage en grappes (doc/final_retro.cpp) veut une position de jeu.
    // Le dernier argument de set_state est le numéro du demi-coup : seule sa
    // parité compte ici (qui est au trait), d'où to_move ; les scores ne
    // servent pas (0, 0).
    Yolah y;
    y.set_state(s.black, s.white, s.holes, 0, 0, uint16_t(s.to_move));
    const final_retro::Split sp = final_retro::split(y);
    for (int side = 0; side < 2; side++)
        for (const final_retro::Cluster& c : sp.priv[side]) {
            // La valeur de la grappe : combien de coups ce camp pourra y jouer.
            const int v = regions.value(c.free, c.pieces);
            // Le crédit est compté du point de vue de Noir.
            s.credit += side == Yolah::BLACK ? v : -v;
            // Les cases de la grappe deviennent des trous. Ses pièces restent
            // où elles sont : elles n'ont plus de case libre autour d'elles (les
            // cases voisines étaient celles de la grappe), elles ne jouent donc
            // plus, et la clé les ignorera (pièces « mortes »).
            s.holes |= c.free;
        }
}

// La clé de la table : la position réduite à ce qui compte pour le résultat.
uint64_t Solver::key(const State& s, int* sym_used) const {
    uint64_t free = ~(s.black | s.white | s.holes);
    // Les pièces encore vivantes : celles qui ont au moins une case libre
    // voisine (grow(free) : les cases libres et leurs voisines). Une pièce morte
    // ne jouera plus jamais : elle ne compte pas plus qu'un trou.
    const uint64_t b = s.black & grow(free), w = s.white & grow(free);
    // Les cases libres qu'au moins un camp peut encore atteindre ; les autres
    // ne seront jamais jouées.
    free &= reach(b, free) | reach(w, free);
    // Les trois bitboards de chacune des 8 images, brassés ensemble, puis le
    // camp au trait et le crédit (décalé de 1000 pour être positif, rangé dans
    // les 32 bits du bas, le camp au-dessus). La clé est la plus petite des 8 :
    // deux positions symétriques l'une de l'autre ont la même clé, donc la même
    // entrée de la table.
    // sym_used reçoit la symétrie qui donne la plus petite : le coup rangé dans la
    // table est écrit dans cette image-là (to_image, from_image).
    uint64_t best = ~0ULL;
    for (int t = 0; t < 8; t++) {
        const uint64_t k = mix(mix(mix(symmetry(t, b)) ^ symmetry(t, w)) ^ symmetry(t, free))
                         ^ mix((uint64_t(s.to_move) << 32) ^ uint64_t(uint32_t(s.credit + 1000)));
        if (k < best) {
            best = k;
            if (sym_used) *sym_used = t;
        }
    }
    return best;
}

// Le négamax : la valeur de s pour le camp au trait, sachant qu'on ne
// s'intéresse qu'à la fenêtre ]alpha, beta[. Si la vraie valeur est ≤ alpha,
// le résultat rendu est seulement ≤ alpha (une borne haute) ; si elle est
// ≥ beta, il est seulement ≥ beta (une borne basse) ; entre les deux, il est
// exact.
int Solver::search(State s, int alpha, int beta) {
    // Le compteur avant cette position : à la fin, nodes − nodes0 est le travail
    // de sa recherche, sous-arbre compris.
    const uint64_t nodes0 = nodes++;
    take_private_regions(s);

    // 1. La table. Si la position est connue, son encadrement [lo, hi] peut
    //    suffire : une borne basse ≥ beta coupe, une borne haute ≤ alpha aussi,
    //    un encadrement fermé (lo == hi) est la valeur. Sinon il resserre la
    //    fenêtre. Le coup gardé servira à ordonner les coups ; il est écrit dans
    //    l'image qui donne la clé, on le ramène dans le repère de s.
    int image = 0;
    const uint64_t k = key(s, &image);
    Move tt_move = Move::none();
    if (const Entry* e = probe(k)) {
        if (e->lo >= beta) return e->lo;
        if (e->hi <= alpha) return e->hi;
        if (e->lo == e->hi) return e->lo;
        alpha = std::max<int>(alpha, e->lo);
        beta = std::min<int>(beta, e->hi);
        if (e->from != e->to) tt_move = from_image(image, e->from, e->to);
    }
    // La fenêtre de départ, pour savoir à la fin ce que le résultat prouve.
    const int alpha0 = alpha;

    // 2. Les coups du camp au trait sur le plateau, et peut-il dépenser du
    //    crédit (un crédit positif est à Noir, un crédit négatif à Blanc) ?
    Yolah y;
    y.set_state(s.black, s.white, s.holes, 0, 0, uint16_t(s.to_move));
    Yolah::MoveList ml;
    y.moves(ml);
    const bool board_moves = has_board_moves(ml);
    const bool spend = s.to_move == Yolah::BLACK ? s.credit > 0 : s.credit < 0;

    // 3. Bloqué (ni coup sur le plateau, ni crédit) : la règle du « premier
    //    bloqué » de doc/final_baby.h donne directement la valeur.
    if (!board_moves && !spend) {
        // Blanc bloqué au trait : Noir gagne, donc perte pour Blanc, le camp
        // au trait.
        if (s.to_move == Yolah::WHITE) return -1;
        // Noir bloqué au trait : Blanc peut-il encore jouer (sur le plateau,
        // ou grâce à son crédit) ? Oui : Blanc gagne (perte pour Noir). Non :
        // les deux sont bloqués, scores égaux, nul.
        Yolah::MoveList mw;
        y.moves(Yolah::WHITE, mw);
        const bool white_moves = has_board_moves(mw) || s.credit < 0;
        return white_moves ? -1 : 0;
    }

    // 4. L'ordre des coups. Pour chaque coup, on compte les coups que
    //    l'adversaire aura ensuite (moves_bb rend ses destinations, pièce par
    //    pièce, en quatre bitboards : on compte leurs bits). On essaie d'abord
    //    le coup de la table (compté −1 pour passer en tête), puis les coups
    //    qui laissent le moins de réponses. Ce n'est qu'une suggestion : s'il
    //    passe en tête à tort, la valeur reste exacte.
    Move moves[Yolah::MAX_NB_MOVES];
    int replies[Yolah::MAX_NB_MOVES];
    int n = 0;
    if (board_moves)
        for (Move m : ml) {
            Yolah c = y;
            c.play(m);
            const auto [b0, b1, b2, b3] = c.moves_bb(c.current_player());
            moves[n] = m;
            replies[n] = std::popcount(b0) + std::popcount(b1) + std::popcount(b2) + std::popcount(b3);
            if (m == tt_move) replies[n] = -1;
            n++;
        }
    // Un tri par insertion : peu de coups (au plus quelques dizaines), et il
    // garde l'ordre du générateur entre coups ex aequo (le vrai solveur fait de
    // même : même ordre, mêmes nœuds).
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && replies[j - 1] > replies[j]; j--) {
            std::swap(moves[j], moves[j - 1]);
            std::swap(replies[j], replies[j - 1]);
        }

    // 5. Les coups, puis (i == n) la dépense d'un coup de crédit, en dernier :
    //    jouer sur le plateau garde la réserve pour plus tard, c'est le plus
    //    souvent le meilleur choix.
    int best = -2;
    Move best_move = Move::none();
    for (int i = 0; i <= n; i++) {
        State c = s;
        if (i < n) {
            Yolah yc = y;
            yc.play(moves[i]);
            c.black = yc.bitboard(Yolah::BLACK);
            c.white = yc.bitboard(Yolah::WHITE);
            c.holes = yc.empty_bitboard();   // « empty » dans le code de jeu : les trous
        } else {
            if (!spend) break;
            c.credit += s.to_move == Yolah::BLACK ? -1 : 1;   // le crédit se rapproche de 0
        }
        c.to_move = 1 - s.to_move;
        // Négamax : la valeur pour nous est l'opposée de celle de l'adversaire,
        // et sa fenêtre est la nôtre retournée.
        const int v = -search(c, -beta, -alpha);
        if (v > best) {
            best = v;
            if (i < n) best_move = moves[i];
            if (v > alpha) {
                alpha = v;
                if (v >= beta) break;   // coupure : l'adversaire ne nous laissera pas venir ici
            }
        }
    }

    // 6. Ranger ce qui est prouvé. Si le meilleur résultat dépasse la fenêtre
    //    de départ (best > alpha0), c'est au moins une borne basse ; s'il est
    //    sous beta, c'est une borne haute (aucun coup n'a fait mieux) ; les
    //    deux à la fois : la valeur exacte. On relit la table : la recherche
    //    des enfants a pu évincer cette position de sa case, auquel cas on
    //    repart d'un encadrement vide [−1, 1]. Le coup est rangé dans l'image qui
    //    donne la clé.
    int lo = -1, hi = 1;
    if (const Entry* d = probe(k)) {
        lo = d->lo;
        hi = d->hi;
    }
    if (best > alpha0) lo = std::max(lo, best);
    if (best < beta) hi = std::min(hi, best);
    store(k, lo, hi, best_move == Move::none() ? best_move : to_image(image, best_move), nodes - nodes0);
    return best;
}

int Solver::solve(const Yolah& y) {
    // Au départ, aucune région n'a encore été retirée : crédit 0.
    const State s{y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard(), int(y.current_player()), 0};
    // Deux questions à réponse oui / non, avec la même table, plutôt qu'une seule
    // recherche qui calcule la valeur exacte :
    //   1. « le camp au trait gagne-t-il ? » : la fenêtre ]0, 1[ ne contient aucune
    //      valeur ; le résultat est ≥ 1 (oui, gain) ou ≤ 0 (non) ;
    //   2. seulement si non : « fait-il au moins nul ? » : la fenêtre ]−1, 0[ ;
    //      ≥ 0 : nul (on sait déjà que ce n'est pas un gain), ≤ −1 : perte.
    // Pourquoi c'est plus rapide : dans une fenêtre nulle, chaque nœud coupe dès
    // qu'un coup répond à la question. Pour la question 1, l'adversaire n'a besoin
    // que d'un coup qui tient le nul pour réfuter, il ne cherche pas à gagner ; un
    // gain trouvé coupe aussitôt. L'ancienne fenêtre ]−2, 2[ ne coupait jamais sur
    // un gain (+1 n'atteint jamais 2) : après avoir trouvé un coup gagnant, la
    // recherche examinait encore tous les autres. Mesuré sur 24 positions de Baby
    // Yolah à 20 cases libres : −44 % de nœuds. Le deuxième passage profite de la
    // table remplie par le premier. Poser d'abord la question du nul ne fait pas
    // mieux : dans les positions mesurées, le camp au trait gagne le plus souvent.
    if (search(s, 0, 1) >= 1) return 1;
    return search(s, -1, 0) >= 0 ? 0 : -1;
}

bool Solver::at_least(const Yolah& y, int t) {
    if (t <= -1) return true;    // tout le monde obtient au moins une perte
    if (t > 1) return false;     // personne n'obtient plus qu'un gain
    const State s{y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard(), int(y.current_player()), 0};
    // La fenêtre nulle ]t − 1, t[ : le résultat est ≥ t (oui) ou ≤ t − 1 (non).
    // Juste après solve(), la table connaît déjà la plupart des positions de la
    // preuve : la réponse ne coûte souvent qu'une poignée de nœuds.
    return search(s, t - 1, t) >= t;
}

Move Solver::hint(const Yolah& y) {
    // La position telle que la recherche l'a rangée : régions privées retirées,
    // puis sa clé, et la symétrie t qui donne cette clé (la plus petite image).
    State s{y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard(), int(y.current_player()), 0};
    take_private_regions(s);
    int t = 0;
    const Entry* e = probe(key(s, &t));
    if (!e || e->from == e->to) return Move::none();   // pas d'entrée, ou pas de coup gardé
    // Le coup est écrit dans la plus petite image : on le ramène dans le repère
    // de y. Ce n'est qu'une piste (la recherche a pu s'arrêter sur ce coup pour
    // une autre question que celle qu'on pose) : Policy::choose la vérifie.
    return from_image(t, e->from, e->to);
}

// -----------------------------------------------------------------------------
//  Baby Yolah
// -----------------------------------------------------------------------------

namespace {

// Le bit d'une case donnée par son nom (« b2 » : colonne b, rangée 2).
uint64_t square(const char* name) { return uint64_t(1) << ((name[1] - '1') * 8 + (name[0] - 'a')); }

// Les 4 symétries qui gardent le départ (doc/final_baby.h) : l'identité, le
// demi-tour, la réflexion par la diagonale a1-h8, et leur composée (la
// réflexion par l'autre diagonale). Le demi-tour envoie la case s en 63 − s.
// Écrites case par case : elles ne servent qu'à fabriquer les 304 tâches, une
// fois, la vitesse ne compte pas.
uint64_t half_turn(uint64_t b) {
    uint64_t r = 0;
    for (; b; b &= b - 1) r |= uint64_t(1) << (63 - std::countr_zero(b));
    return r;
}
uint64_t diagonal(uint64_t b) {
    uint64_t r = 0;
    for (; b; b &= b - 1) {
        const int s = std::countr_zero(b);
        r |= uint64_t(1) << ((s % 8) * 8 + s / 8);   // (rangée, colonne) → (colonne, rangée)
    }
    return r;
}
uint64_t start_symmetry(uint64_t b, int k) {
    return k == 0 ? b : k == 1 ? half_turn(b) : k == 2 ? diagonal(b) : half_turn(diagonal(b));
}

// Une classe de positions symétriques : la plus petite des 4 images, comparée
// comme un triplet (noires, blanches, trous). Les deux camps ne sont jamais
// échangés : la règle du nul n'est pas symétrique entre les couleurs.
struct ClassKey {
    uint64_t b, w, h;
    bool operator<(const ClassKey& o) const { return std::tie(b, w, h) < std::tie(o.b, o.w, o.h); }
};
ClassKey class_of(const Yolah& y) {
    ClassKey best{~0ULL, ~0ULL, ~0ULL};
    for (int k = 0; k < 4; k++) {
        const ClassKey c{start_symmetry(y.bitboard(Yolah::BLACK), k), start_symmetry(y.bitboard(Yolah::WHITE), k),
                         start_symmetry(y.empty_bitboard(), k)};
        if (c < best) best = c;
    }
    return best;
}

}  // namespace

Yolah start_position() {
    // La couronne : toutes les cases de la colonne a, de la colonne h, de la
    // rangée 1 et de la rangée 8.
    uint64_t ring = 0;
    for (int i = 0; i < 64; i++) {
        const int file = i % 8, rank = i / 8;
        if (file == 0 || file == 7 || rank == 0 || rank == 7) ring |= uint64_t(1) << i;
    }
    // Les pièces : celles du 8 × 8 (a1 h8 d5 e4 pour Noir, a8 h1 d4 e5 pour
    // Blanc) avec les coins ramenés d'une case vers l'intérieur. Demi-coup 0 :
    // Noir au trait, scores 0.
    Yolah y;
    y.set_state(square("b2") | square("g7") | square("e4") | square("d5"),
                square("b7") | square("g2") | square("d4") | square("e5"), ring, 0, 0, 0);
    return y;
}

Tree build_tree() {
    Tree t;
    const Yolah s = start_position();
    Yolah::MoveList bl;
    s.moves(bl);
    // Le numéro de tâche de chaque classe déjà vue.
    std::map<ClassKey, int> index;
    for (const Move bm : bl) {
        t.black.push_back(bm);
        Yolah a = s;
        a.play(bm);
        Yolah::MoveList wl;
        a.moves(wl);
        t.white.emplace_back(wl.begin(), wl.end());
        t.task.emplace_back();
        for (const Move wm : wl) {
            Yolah b = a;
            b.play(wm);
            // Une classe nouvelle devient une tâche ; une classe déjà vue
            // renvoie à sa tâche. Le premier représentant rencontré est celui
            // qu'on résout : peu importe lequel, ils ont tous la même valeur.
            const ClassKey k = class_of(b);
            auto it = index.find(k);
            if (it == index.end()) {
                it = index.emplace(k, int(t.tasks.size())).first;
                t.tasks.push_back(b);
            }
            t.task.back().push_back(it->second);
        }
    }
    return t;
}

Combined combine(const Tree& t, const std::vector<int>& values) {
    Combined c;
    int best = -2;           // le meilleur coup noir connu (valeur pour Noir)
    bool all_known = true;   // tous les coups noirs sont-ils connus ?
    for (size_t b = 0; b < t.black.size(); b++) {
        // La valeur pour BLANC après ce coup noir : le maximum, sur les
        // réponses dont la tâche est résolue, de l'opposé de la valeur de la
        // tâche (la tâche est donnée pour Noir au trait, après la réponse).
        int w = -2, missing = 0;
        for (int i : t.task[b]) {
            if (values[i] == 2) {
                missing++;
                continue;
            }
            w = std::max(w, -values[i]);
        }
        // Connue si une réponse gagne pour Blanc (Blanc la jouera, les autres
        // n'y changeront rien) ou si toutes les réponses sont connues.
        const bool known = w == 1 || missing == 0;
        c.black_move.push_back(known ? -w : 2);
        if (known) best = std::max(best, -w);
        else all_known = false;
    }
    // Le départ : gagné dès qu'un coup noir gagne ; sinon connu seulement
    // quand tous les coups noirs le sont.
    c.start = best == 1 ? 1 : all_known ? best : 2;
    return c;
}

// -----------------------------------------------------------------------------
//  La politique
// -----------------------------------------------------------------------------
namespace {
// Une empreinte de position pour `seen` (les trois bitboards et le camp au trait).
uint64_t position_hash(const Yolah& y) {
    uint64_t h = y.bitboard(Yolah::BLACK) * 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 29) ^ y.bitboard(Yolah::WHITE)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 31) ^ y.empty_bitboard()) * 0x94d049bb133111ebULL;
    return h ^ (h >> 30) ^ uint64_t(y.current_player());
}
bool blocked(const Yolah& y, int side) {
    Yolah::MoveList l;
    y.moves(uint8_t(side), l);
    return l.size() == 1 && l[0] == Move::none();
}
// Le parcours s'arrête : assez peu de cases libres, ou un camp bloqué (la fin est
// alors décidée : le camp bloqué perd, à moins que l'autre le soit aussi).
bool end(const Yolah& y, int stop) {
    return std::popcount(y.free_squares()) <= stop || blocked(y, Yolah::BLACK) || blocked(y, Yolah::WHITE);
}
}  // namespace

// Un enregistrement de 28 octets, petit-boutiste (l'ordre de la machine x86).
void Policy::write(const Yolah& y, Move m, int t) {
    const uint64_t bb[3] = {y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard()};
    out.write(reinterpret_cast<const char*>(bb), sizeof bb);
    const uint8_t b[4] = {uint8_t(y.current_player()), uint8_t(m.from_sq()), uint8_t(m.to_sq()), uint8_t(int8_t(t))};
    out.write(reinterpret_cast<const char*>(b), 4);
    records++;
}

// Le coup de S en y (S au trait, S obtient au moins t). Les candidats dans un
// ordre qui trouve vite : d'abord le coup de la table (celui que la preuve a
// joué, presque toujours le bon), puis ceux qui laissent le moins de réponses à
// l'adversaire (peu de réponses : un sous-arbre petit, et souvent un bon coup).
// Chacun est vérifié : après lui, l'adversaire n'obtient-il PAS au moins 1 − t ?
// (Il obtient alors au plus −t, donc S au moins t.) Le premier qui passe est
// gardé : on ne cherche pas le « meilleur », seulement un coup qui tient.
Move Policy::choose(const Yolah& y, int t) {
    Yolah::MoveList l;
    y.moves(l);
    std::vector<std::pair<int, Move>> cand;
    const Move h = solver.hint(y);
    for (Move m : l) {
        Yolah c = y;
        c.play(m);
        const auto [b0, b1, b2, b3] = c.moves_bb(c.current_player());   // les réponses, un bitboard par pièce
        cand.push_back({m == h ? -1 : std::popcount(b0) + std::popcount(b1) + std::popcount(b2) + std::popcount(b3), m});
    }
    // stable_sort : à égalité, l'ordre du générateur de coups (le même que le vrai
    // programme, donc le même fichier).
    std::stable_sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first < b.first; });
    for (auto& [r, m] : cand) {
        Yolah c = y;
        c.play(m);
        checks++;
        if (!solver.at_least(c, 1 - t)) return m;
    }
    return Move::none();
}

// Le parcours. side : le camp S ; t : la valeur qu'il vise à partir d'ici.
bool Policy::walk(const Yolah& y, int side, int t) {
    if (end(y, stop)) return true;
    // Une position déjà développée (atteinte par un autre ordre de coups) : son
    // sous-arbre est déjà dans le fichier.
    if (!seen.insert(position_hash(y)).second) return true;
    Yolah::MoveList l;
    y.moves(l);
    if (int(y.current_player()) == side) {   // S joue : un coup
        const Move m = choose(y, t);
        if (m == Move::none()) return false;
        write(y, m, t);
        Yolah c = y;
        c.play(m);
        return walk(c, side, t);
    }
    for (Move m : l) {                        // l'adversaire : toutes ses réponses
        Yolah c = y;
        c.play(m);
        // Déjà développée : rien à écrire, et la question ci-dessous a déjà eu sa réponse.
        if (!end(c, stop) && seen.count(position_hash(c))) continue;
        int nt = t;
        // Une erreur de l'adversaire ? Seulement si S ne vise pas déjà le gain, et
        // assez près de la fin (track_max) pour que la question soit bon marché.
        if (t < 1 && !end(c, stop) && std::popcount(c.free_squares()) <= track_max) {
            tracks++;
            if (solver.at_least(c, t + 1)) {
                nt = t + 1;   // S obtient mieux : il le jouera
                raised++;
            }
        }
        if (!walk(c, side, nt)) return false;
    }
    return true;
}

bool Policy::run(const Yolah& y, int v) {
    if (v == 1) return walk(y, Yolah::BLACK, 1);    // Noir gagne : sa politique
    if (v == -1) return walk(y, Yolah::WHITE, 1);   // Blanc gagne : la sienne
    // Nul : celle de Noir, puis celle de Blanc (le même arbre vu de l'autre camp :
    // `seen` est vidé entre les deux).
    if (!walk(y, Yolah::BLACK, 0)) return false;
    seen.clear();
    return walk(y, Yolah::WHITE, 0);
}

}  // namespace final_baby
