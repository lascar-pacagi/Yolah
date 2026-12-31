// =============================================================================
//  final_deck_mcts.cpp — le joueur de la variante avec cartes, épuré et commenté.
//  Lire d'abord doc/final_deck_mcts.h (le jeu, la recherche en une page, un
//  exemple, le glossaire, l'état St). Plan :
//    1. Le guide : la probabilité d'une glissade
//    2. Les étages d'une action, et les actions rangées d'une carte
//    3. La partie finie au hasard (playout)
//    4. L'arbre : les nœuds et les trois façons de choisir
//    5. Une itération, du haut en bas
//    6. Le coup joué
//  Les règles des cartes sont dans doc/final_deck_cards.cpp.
// =============================================================================
#include "final_deck_mcts.h"
#include "magic.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <tuple>
#include <unordered_map>

namespace final_deck {
namespace {

// =============================================================================
//  1. LE GUIDE : LA PROBABILITÉ D'UNE GLISSADE
// =============================================================================
//
// Une glissade a → b reçoit une NOTE : la somme de 10 nombres simples, chacun
// multiplié par un poids. Sa probabilité vient des notes par un softmax :
//
//      note(a, b) = Σ poids[i] × f[i]            p(a, b) = e^note / Σ e^note
//
//      f0  les glissades possibles depuis l'arrivée b
//      f1  les glissades possibles depuis le départ a   (poids négatif : quitter
//          une bonne case coûte)
//      f2  les voisines libres de b
//      f3  les voisines libres de a
//      f4  les pièces adverses qui pouvaient glisser jusqu'à b : on leur coupe une ligne
//      f5  les pièces adverses qui touchent b
//      f6  les mêmes, comptées plus fort quand elles sont presque enfermées :
//          6 pour une pièce à 1 voisine libre ou moins, 3 pour 2, 2 pour 3, 1 au-delà
//      f7  nos autres pièces qui touchent b   (poids négatif : se gêner entre soi)
//      f8  les cases libres à distance 2 au plus de b
//      f9  les pièces adverses qui touchent a
//
// EXEMPLE. Noir (N) est au trait, 42 cases libres : 1re ligne du tableau.
//
//      8  # . . . . . . #      d5-d7, la meilleure des 35 glissades :
//      7  . . . . . B . .       f0  8 × 0,1753 = 1,40    f5  1 × −0,4523 = −0,45
//      6  # . B . # . . .       f1  6 × −0,2844 = −1,71  f6  1 × 0,9775 = 0,98
//      5  . . B N # . . .       f2  6 × 0,4199 = 2,52    f7  0
//      4  . . . # # . N .       f3  2 × −0,3384 = −0,68  f8  13 × 0,1823 = 2,37
//      3  . . N B N . . #       f4  2 × 0,4884 = 0,98    f9  2 × −0,4929 = −0,99
//      2  . . # . # . . .       note 4,42, probabilité 25 %
//      1  # # . . . # . #
//         a b c d e f g h      g4-g1, la dernière : note −2,73, probabilité 0,02 %
//                               (g4 est une bonne case : la quitter coûte 5,78)
//
// D'OÙ VIENNENT LES POIDS. D'un calcul, pas d'un choix à la main. Le guide imite un bon
// joueur, l'alpha-bêta avec le réseau NNUE, trop lent pour choisir chaque glissade des
// parties au hasard.
//
// 1. On le regarde jouer (`deck imitate`) : 160 parties sans cartes. À chacun de ses
//    coups, 6 103 en tout, on note les 10 nombres de chaque glissade possible, et
//    laquelle il a jouée. Un coup sur cinq est joué au hasard, pour varier les positions,
//    et n'est pas noté.
// 2. Les poids partent de 0 : toutes les notes sont nulles, toutes les glissades ont la
//    même probabilité.
// 3. On compare, pour chaque nombre f, celui de la glissade jouée et la moyenne de toutes
//    les glissades, chacune comptée selon sa probabilité p dans le guide. Sur les
//    1 913 positions à 40 cases libres ou plus, au départ :
//
//                                     jouée     moyenne    écart
//        f8  cases libres autour      13,96     12,50      +1,46   le poids doit monter
//        f1  glissades du départ      10,80     11,91      −1,11   le poids doit descendre
//
//    Le joueur arrive là où il y a de la place, et quitte les cases d'où l'on glisse peu.
// 4. On corrige chaque poids dans le sens de son écart, et on recommence, 1 500 fois :
//
//      poids += pas × (f de la glissade jouée − moyenne des f selon p)
//
//    Les bonnes glissades gagnent en probabilité, donc la moyenne se rapproche de la
//    glissade jouée, l'écart diminue, et les poids finissent par ne plus bouger :
//
//        corrections                     0       1      10     100   1 500
//        moyenne de f8 (jouée 13,96)   12,50   12,59   13,31   13,95   13,96
//        probabilité de la jouée       2,2 %   2,4 %   3,8 %   5,1 %   5,1 %
//
// 5,1 % semble peu, mais il y a 45 glissades en moyenne : c'est plus de deux fois mieux que
// le hasard (2,2 %), et les parties restent variées. Le détail (le pas réglé pour chaque
// poids, un exemple à la main) est dans doc/final_deck_guide.py, la copie commentée de
// tmp/deck/cluster/fit_guide.py.
//
// Vérifié sur une position sur cinq, gardée à part : la glissade jouée est la
// première du guide 23 % du temps au début, 41 % à la fin.
//
// POURQUOI 4 LIGNES. Ce qui compte change avec la partie : 40 cases libres ou plus,
// 28 à 39, 16 à 27, moins de 16. Sur la dernière, arriver au contact d'une pièce
// adverse qui a encore 2 voisines libres ajoute 3 × 0,4117 (f6) et retire
// 1 × 1,7641 (f5), soit −0,53 : sa probabilité est multipliée par e^−0,53 ≈ 0,59.
// Si cette pièce n'a plus qu'UNE voisine libre : 6 × 0,4117 − 1,7641 = +0,71, donc
// × 2,0. Le guide a appris qu'on se colle à une pièce pour l'enfermer, pas avant.
//
// C'est grossier, mais cela ne coûte que quelques popcounts ; le réseau, lui, serait
// bien trop lent pour choisir chaque coup de 20 000 parties.
constexpr int NF = 10;
constexpr float GUIDE[4][NF] = {
    // f0       f1        f2        f3        f4       f5        f6       f7        f8       f9
    {0.1753f, -0.2844f, 0.4199f, -0.3384f, 0.4884f, -0.4523f, 0.9775f, -0.6745f, 0.1823f, -0.4929f},   // 40 cases libres ou plus
    {0.2439f, -0.2505f, 0.2199f, -0.2232f, 0.4108f, -0.1026f, 0.4937f, -0.9896f, 0.1016f, -0.1297f},   // 28 à 39
    {0.3110f, -0.2308f, 0.1570f, -0.1945f, 0.8193f, -0.2819f, 0.3466f, -0.5747f, 0.0302f, -0.1848f},   // 16 à 27
    {0.1923f, -0.1362f, -0.0173f, -0.0534f, 1.0602f, -1.7641f, 0.4117f, -0.5413f, 0.0755f, 0.0501f},   // moins de 16
};
constexpr int guide_phase(int free) { return free >= 40 ? 0 : free >= 28 ? 1 : free >= 16 ? 2 : 3; }

// Le calcul des notes. Aucun des 10 nombres ne dépend de a ET de b à la fois,
// sauf f7 (a ne compte pas parmi « nos autres pièces »). D'où :
//
//      note(a, b) = note_a[a] + note_b[b] − (poids[7] si a touche b)
//
// 50 glissades partent d'au plus 4 cases et arrivent souvent aux mêmes : chaque
// partie n'est calculée qu'une fois, à la première demande.
struct Guide {
    uint64_t own, oth, fr, occ;        // nos pièces, les adverses, les cases libres, les occupées
    uint64_t oth_att[4];               // pour chaque pièce adverse : les cases qu'elle atteint
    int libs[4], n = 0;                // et ses voisines libres ; n : le nombre de pièces adverses
    const float* gw;                   // la ligne de GUIDE de cette phase
    float note_a[64], note_b[64];
    uint64_t a_seen = 0, b_seen = 0;   // les cases dont la note est déjà calculée

    // attacks_bb(case, occupées) (game/magic.h) : les cases qu'une dame atteint, la
    // première case occupée comprise ; & fr ne garde que les arrivées possibles.
    Guide(const Raw& r, int side) : own(r.pc[side]), oth(r.pc[1 - side]), fr(r.free()), occ(r.occ()) {
        gw = GUIDE[guide_phase(std::popcount(fr))];
        for (uint64_t b = oth; b; b &= b - 1, n++) {
            const int q = std::countr_zero(b);
            oth_att[n] = attacks_bb(Square(q), occ);
            libs[n] = std::popcount(AROUND8[q] & fr);
        }
    }
    float note(int a, int b) {
        if (!(a_seen & bit(a))) {
            a_seen |= bit(a);
            const float f1 = float(std::popcount(attacks_bb(Square(a), occ) & fr));
            const float f3 = float(std::popcount(AROUND8[a] & fr));
            const float f9 = float(std::popcount(AROUND8[a] & oth));
            note_a[a] = gw[1] * f1 + gw[3] * f3 + gw[9] * f9;
        }
        if (!(b_seen & bit(b))) {
            b_seen |= bit(b);
            const uint64_t fa = fr & ~bit(b);      // les cases libres une fois b occupée
            int hit = 0, tight = 0, k = 0;
            for (uint64_t o = oth; o; o &= o - 1, k++) {
                hit += (oth_att[k] >> b) & 1;
                if (AROUND8[b] & (o & -o))         // o & −o : le plus petit bit de o, la pièce k
                    tight += libs[k] <= 1 ? 6 : libs[k] == 2 ? 3 : libs[k] == 3 ? 2 : 1;
            }
            const float f0 = float(std::popcount(attacks_bb(Square(b), occ) & fa));
            const float f2 = float(std::popcount(AROUND8[b] & fa));
            const float f5 = float(std::popcount(AROUND8[b] & oth));
            const float f7 = float(std::popcount(AROUND8[b] & own));
            const float f8 = float(std::popcount(AROUND_R2[b] & fa));
            note_b[b] = gw[0] * f0 + gw[2] * f2 + gw[4] * float(hit) + gw[5] * f5 + gw[6] * float(tight)
                      + gw[7] * f7 + gw[8] * f8;
        }
        return note_a[a] + note_b[b] - (((AROUND8[b] >> a) & 1) ? gw[7] : 0.0f);
    }
};

// e^x pour x ≤ 0, approché à 2·10⁻⁴ près (0 sous −16) : 3 fois plus rapide que
// std::exp, et la fonction est appelée pour chaque glissade de chaque playout.
// Principe : e^x = 2^(1,4427 x) = 2^k × 2^f, k entier et 0 ≤ f < 1. 2^f par un
// polynôme ; 2^k en écrivant k dans les bits de l'exposant d'un float.
float fast_expf(float x) {
    if (x < -16.0f) return 0.0f;
    const float t = x * 1.44269504f;               // 1 / ln 2
    const int k = int(std::floor(t));
    const float f = t - float(k);
    const float p = (((0.00961813f * f + 0.05550411f) * f + 0.24022651f) * f + 0.69314718f) * f + 1.0f;
    const uint32_t bits = uint32_t(k + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, 4);
    return scale * p;
}

// Un nombre au hasard dans [0, 1[ (24 bits, la précision d'un float).
float uniform(std::mt19937_64& rng) { return float(rng() >> 40) * 0x1p-24f; }

// Tire un indice avec la probabilité e^w[i] / Σ e^w. On retire d'abord la plus
// grande note à toutes : les rapports ne changent pas, et e^x ne déborde pas.
// w est modifié.
size_t draw_softmax(std::vector<float>& w, std::mt19937_64& rng) {
    float top = w[0];
    for (float x : w) top = std::max(top, x);
    float sum = 0;
    for (float& x : w) sum += (x = fast_expf(x - top));
    float x = uniform(rng) * sum;
    for (size_t i = 0; i + 1 < w.size(); i++) if ((x -= w[i]) < 0) return i;
    return w.size() - 1;
}

// =============================================================================
//  2. LES ÉTAGES D'UNE ACTION, ET LES ACTIONS RANGÉES D'UNE CARTE
// =============================================================================
//
// Une action est une suite de LEVELS = 5 nombres, une décision par étage. L'ordre
// des étages 1 à 4 dépend de la carte :
//
//      étage        0       1        2        3        4
//      glissade
//      ordinaire    0       départ   arrivée  −        −
//      Flanc        carte   départ   arrivée  case x   −      ← la glissade d'abord
//      Météores     carte   case x   case y   départ   arrivée ← l'effet d'abord
//      Tempo        carte   case x   −        −        −      ← pas de glissade
//      Cibles       carte   −        −        départ   arrivée ← les cases AVANT, à part
//
// Cibles, Zone interdite et Abnégation ont trop de combinaisons de cases pour les
// lister. Entre la carte et la glissade, l'arbre y ajoute un nœud par case choisie
// (next_squares) : 2 pour Cibles, jusqu'à 17 pour Abnégation.
//
// « − » vaut −1 : il n'y a rien à décider, l'étage est sauté. On suit l'ordre
// du jeu : ce qui se fait en premier se décide en premier.
constexpr int LEVELS = 5;
struct Act { int choice[LEVELS]; };

// Les cartes dont la glissade (ou le déplacement qui la remplace) se décide avant
// le reste. Les autres : un effet avant la glissade (Cage, Météores…), les cases
// d'abord (Cibles, Zone interdite), la pièce adverse d'abord (Échange), ou rien à
// glisser (Tempo, Zugzwang…).
bool slide_first(int id) {
    switch (id) {
    case NONE:
    case SAUT_LIBRE: case CAVALIER: case FRANCHISSEMENT: case ANTIPODES: case FORAGE: case DOUBLE_PAS:
    case SILLAGE: case FLANC: case ECLIPSE: case SOURCE: case ECLUSE:
    case PERMUTATION: case REFOULEMENT: case ASPIRATION:
    case RICOCHET1: case RICOCHET2: case BOUCLIER1: case BOUCLIER2: case TELEPORT1: case TELEPORT2:
    case DECALAGE: case SAUT_AXE: case EMPREINTE: case OUVERTURE: case CHOC: case LEVITATION:
    case SANCTION: case SOMMATION: case TRAVERSEE: case GALERIE: case ACCELERATION:
    case EMBARGO4_PTS: case EMBARGO4_CARTE: case EMBARGO4_TOUR: case EMBARGO2_PTS: case EMBARGO6_PTS:
    case TOUR_ADV: case FOU_ADV: case TOUR_TOUS: case FOU_TOUS: case LENTEUR:
    case ALIGN_DECL: case GEOLIER_DECL: case TERRITOIRE_DECL:
    case ROI_PROCHE3: case ROI_PROCHE5: case ROI_LOIN3: case ROI_LOIN5:
    case CADRANS_TOUS3: case CADRANS_TOUS5: case CADRANS_ADV3: case CADRANS_ADV5:
    case LIBERATION: case SABOTAGE:
    case REMPART3: case REMPART4: case BELIER: case BELIER_TROU: case PERCEE:
        return true;
    default:
        return false;
    }
}
// La règle appliquée par une action : pour un Joker, celle de la carte copiée.
int rule_of(const Child& c) { return c.copy ? c.copy : c.card; }

// L'action c, jouée depuis `parent`, en 5 étages. Deux actions différentes
// doivent donner deux suites différentes : deux cas demandent un soin.
Act act_of(const Child& c, const St& parent) {
    const int k0 = c.card * 256 + c.copy;
    if (c.failed) return {{k0, -2, -2, -2, -2}};      // contre arrêté par un Blindage : une seule issue
    const int id = rule_of(c);
    int x = c.x, y = c.y;
    if (id == SABOTAGE) {
        // L'objectif annulé n'est dans aucun champ : c'est le bit qui a disparu.
        const int opp = 1 - parent.p.current_player();
        x = std::countr_zero(uint32_t(uint8_t(parent.obj[opp] ^ c.s.obj[opp])));
    }
    if (!c.lazy && slide_first(id)) return {{k0, c.a, c.b, x, y}};
    return {{k0, x, y, c.a, c.b}};
}

// Le guide note les glissades de NOS pièces. Avec Échange, on déplace une pièce
// adverse : il ne s'applique pas.
bool uses_guide(int id) { return id != ECHANGE_PROPRIO && id != ECHANGE_JOUEUR; }

// Le plateau juste avant la glissade d'une carte à effet (l'effet est fait, la
// pièce n'a pas bougé) : on défait la glissade de l'enfant c. C'est là que le
// guide doit la noter : après Cage, les cases fermées comptent.
Raw before_slide(const Child& c, int side) {
    Raw q(c.s.p);
    q.pc[side] ^= bit(c.a) | bit(c.b);
    q.hole &= ~bit(c.a);
    return q;
}

// Les tableaux de travail d'une recherche, alloués une fois puis réutilisés :
// aucune allocation pendant les playouts.
struct Work {
    std::vector<Child> ch, ch2;
    std::vector<Act> act;
    std::vector<int> ord;
    std::vector<Slide> mv;
    std::vector<float> w;
    std::vector<int> keys;
    Hist h;                                   // l'historique de l'itération en cours
    // Pour chaque glissade a × 64 + b : combien d'actions la contiennent, et sa note.
    // `touched` : les cases de ces tableaux à remettre à zéro.
    std::array<int, 4096> ab_cnt{};
    std::array<float, 4096> ab_val{};
    std::vector<int> touched;
};

// Note chaque glissade DIFFÉRENTE des actions ch : wb.touched, ab_val, ab_cnt.
// Avec Flanc, « a1-a4 puis fermer b4 » et « a1-a4 puis fermer … » partagent leur
// glissade : la noter une fois suffit, et il faut savoir combien la partagent.
void rate_slides(const St& s, const std::vector<Child>& ch, bool after_effect, Work& wb) {
    const int side = s.p.current_player();
    Guide g(after_effect ? before_slide(ch[0], side) : Raw(s.p), side);
    wb.touched.clear();
    for (const Child& c : ch) {
        const int ab = c.a * 64 + c.b;
        if (wb.ab_cnt[ab]++ == 0) {
            wb.touched.push_back(ab);
            wb.ab_val[ab] = g.note(c.a, c.b);
        }
    }
}
void forget_slides(Work& wb) { for (int ab : wb.touched) wb.ab_cnt[ab] = 0; }

// Entry : toutes les actions d'une carte dans une position (ou toutes les
// glissades après un effet), triées par étages, avec la probabilité du guide.
//
// Triées : les actions qui partagent les mêmes premières décisions se suivent.
// Descendre d'un étage, c'est alors réduire un intervalle [lo, hi[ :
//
//      Flanc   départ  arrivée  x           après « départ = 0 » : [0, 3[
//        0       0       8      9           puis « arrivée = 8 » : [0, 2[
//        1       0       8     17           puis « x = 17 »      : [1, 2[  l'action 1
//        2       0      16     17
//        3      28      20     19
struct Entry {
    std::vector<Child> ch;          // les actions
    std::vector<Act> acts;          // leurs étages, même ordre
    std::vector<float> prior;       // la probabilité de chacune selon le guide (somme 1), vide sans guide
    int slide_lv = 0;               // l'étage du départ (celui de l'arrivée suit) ; 0 : pas de guide
};

// Range les actions `ch` dans e. after_effect : ce sont les glissades d'un effet.
void build_entry(const St& s, const std::vector<Child>& ch, bool after_effect, Work& wb, Entry& e) {
    e.ch.clear(); e.acts.clear(); e.prior.clear(); e.slide_lv = 0;
    // On trie des indices, pas les actions : un Child pèse plus de 200 octets.
    wb.act.resize(ch.size());
    wb.ord.resize(ch.size());
    for (size_t i = 0; i < ch.size(); i++) { wb.act[i] = act_of(ch[i], s); wb.ord[i] = int(i); }
    std::sort(wb.ord.begin(), wb.ord.end(), [&](int x, int y) {
        return std::lexicographical_compare(wb.act[x].choice, wb.act[x].choice + LEVELS, wb.act[y].choice, wb.act[y].choice + LEVELS);
    });
    e.ch.reserve(ch.size());
    e.acts.reserve(ch.size());
    for (int i : wb.ord) {
        // Une action peut être générée deux fois (Ricochet arrive au même endroit par
        // deux chemins) : un seul exemplaire.
        if (!e.acts.empty() && std::equal(wb.act[i].choice, wb.act[i].choice + LEVELS, e.acts.back().choice)) continue;
        e.ch.push_back(ch[i]);
        e.acts.push_back(wb.act[i]);
    }
    // Le guide, s'il y a une glissade d'une de nos pièces à noter. Toutes les
    // actions d'une entrée ont la même forme : la première suffit pour le savoir.
    const Child& first = e.ch[0];
    const int id = rule_of(first);
    if (first.lazy || first.failed || first.a < 0) return;
    if (s.swap_vs == s.p.current_player() || !uses_guide(id)) return;
    rate_slides(s, e.ch, after_effect, wb);
    float top = -1e30f, sum = 0;
    for (int ab : wb.touched) top = std::max(top, wb.ab_val[ab]);
    for (int ab : wb.touched) {
        const float p = fast_expf(wb.ab_val[ab] - top);
        sum += p;
        wb.ab_val[ab] = p / float(wb.ab_cnt[ab]);     // la part de chaque action qui contient cette glissade
    }
    const float inv = 1.0f / sum;
    e.prior.reserve(e.ch.size());
    for (const Child& c : e.ch) e.prior.push_back(wb.ab_val[c.a * 64 + c.b] * inv);
    e.slide_lv = !after_effect && slide_first(id) ? 1 : 3;
    forget_slides(wb);
}

// =============================================================================
//  3. LA PARTIE FINIE AU HASARD (PLAYOUT)
// =============================================================================
//
// À chaque tour, deux questions : joue-t-on une carte, et laquelle ? Puis quelle
// glissade ?
//
// QUAND JOUER UNE CARTE. Le hasard naïf (« chaque carte a la même chance que
// chaque glissade ») serait mauvais : il les dépenserait toutes dès le début, ou
// jamais. On veut que chaque carte soit jouée une fois, à un moment quelconque de
// la suite. Avec n cartes et T tours possibles, on en joue une avec la
// probabilité n / (T + 1) :
//
//      il reste 9 tours et 1 carte : 1/10 ; puis 1/9 si elle n'est pas jouée,
//      puis 1/8… La carte tombe à chaque tour avec la même chance (1/10), et
//      reste en main une fois sur 10.
//
// T se compte ainsi : un camp joue environ (cases libres − 8) / 2 tours de plus
// (8 : les dernières cases servent rarement toutes), moins n − 1 tours, les repos
// entre deux cartes. Exemple : 38 cases libres et 3 cartes : (38 − 8) / 2 = 15,
// moins 2 = 13 tours ; probabilité 3/14 ≈ 21 % de jouer une carte à ce tour.
//
// LES CONTRES n'attendent pas : ils ne servent que juste après la bonne carte.
// Un contre qui a une cible est joué ou gardé selon ce que les parties d'avant ont
// montré (CounterGames, dans final_deck_mcts.h). Si plusieurs en ont une, on pose la
// question à chacun, dans un ordre tiré au hasard, jusqu'à ce que l'un soit joué. Chances
// apprises : Maçon 0,9, Annulation 0,1. Maçon est joué à 0,9 s'il passe en premier, à
// 0,9 × 0,9 = 0,81 s'il passe après : 0,855 en tout. N'interroger qu'un contre, tiré au
// hasard, le limiterait à 0,45. S'il est arrêté par un Blindage, le tour continue : la boucle
// du playout repasse au même camp.
//
// SOUS UN EMBARGO, jouer une carte coûte 2 points ou un tour : on garde ses
// cartes tant que l'Embargo finira avant la partie, sauf Libération, qui le lève.

}  // namespace

// L'écart entre « joué » et « gardé », comparé à son incertitude. Chaque proportion a une
// variance d'environ share × (1 − share) / nombre de parties ; celles des deux proportions
// s'ajoutent. erfc en tire une chance, par une courbe en cloche : 1/2 si l'écart est
// nul, 0,84 s'il vaut un écart type, 0,98 s'il en vaut deux.
double CounterGames::chance(int side, int card) const {
    double share[2], var = 0;                         // [0] : gardé, [1] : joué
    for (int k = 0; k < 2; k++) {
        const Arm& a = arm[side][card][k];
        share[k] = (a.points + 1) / (a.games + 2);    // une victoire et une défaite de plus : jamais 0 ni 1
        var += share[k] * (1 - share[k]) / (a.games + 3);
    }
    return std::clamp(0.5 * std::erfc((share[0] - share[1]) / std::sqrt(2 * var)), 0.1, 0.9);
}
bool CounterGames::play(int side, int card, std::mt19937_64& rng) {
    const bool yes = double(rng() >> 11) * 0x1p-53 < chance(side, card);   // un nombre au hasard entre 0 et 1
    now.push_back({side, card, yes});
    return yes;
}
void CounterGames::end(double black) {
    for (const Decision& d : now) {
        Arm& a = arm[d.side][d.card][d.played];
        a.games++;
        a.points += d.side == Yolah::BLACK ? black : 1 - black;
    }
    now.clear();
}

namespace {

int turns_left(const St& s) { return std::max(1, (free_count(s) - 8) / 2); }

// La carte que le camp au trait joue à ce tour du playout, NONE le plus souvent.
int playout_card(const St& s, const Hist& h, CounterGames& learnt, std::mt19937_64& rng) {
    const int side = s.p.current_player(), opp = 1 - side;
    // Les cartes permises : pendant le repos, les contres seulement (allowed).
    const Hand jokers = hbit(JOKER_PAQUET) | hbit(JOKER_MAIN), can = allowed(s, side);
    const Hand hand = s.hand[side] & (can | jokers);
    if (!hand || (s.frozen & (1 << side)) || s.swap_vs == side) return NONE;   // rien à jouer, tour gelé, Échange à rendre
    const int left = turns_left(s);
    const bool hold = s.emb_turns[side] && left > int(s.emb_turns[side]);
    int counters[NB_CARDS], nc = 0, others[NB_CARDS], n = 0;
    for (Hand hh = hand; hh; hh &= hh - 1) {
        const int c = hctz(hh);
        if (is_blindage(c) || (hold && c != LIBERATION)) continue;
        if (is_counter(c)) {
            // Libération et Sabotage répondent à un effet ou à un objectif en cours, pas
            // forcément à la dernière action ; les autres seulement à une carte.
            const bool now = c == LIBERATION || c == SABOTAGE || s.lastcard[opp];
            if (now && card_playable(s, h, c)) counters[nc++] = c;
        } else {
            if (c == JOKER_PAQUET && !(s.played[opp] & ~jokers & can)) continue;   // rien à copier
            if (c == JOKER_MAIN && !(s.hand[opp] & ~jokers & can)) continue;
            others[n++] = c;
        }
    }
    while (nc) {
        const size_t i = size_t(rng() % uint64_t(nc));
        const int c = counters[i];
        if (learnt.play(side, c, rng)) return c;
        counters[i] = counters[--nc];                 // gardé : on passe à un autre
    }
    if (n) {
        const int turns = std::max(1, left - (n - 1));
        if (rng() % uint64_t(turns + 1) < uint64_t(n)) return others[rng() % uint64_t(n)];
    }
    return NONE;
}

// Une des actions ch, tirée : la glissade selon le guide, puis une des actions qui
// la contiennent, à chances égales. Sans glissade à noter, toutes à égalité.
size_t draw_child(const St& s, const std::vector<Child>& ch, bool after_effect, Work& wb, std::mt19937_64& rng) {
    if (ch.size() == 1) return 0;
    if (ch[0].failed || ch[0].a < 0 || !uses_guide(rule_of(ch[0]))) return size_t(rng() % ch.size());
    rate_slides(s, ch, after_effect, wb);
    wb.w.clear();
    for (int ab : wb.touched) wb.w.push_back(wb.ab_val[ab]);
    const int ab = wb.touched[draw_softmax(wb.w, rng)];
    int k = int(rng() % uint64_t(wb.ab_cnt[ab]));             // la k-ième action qui contient ab
    forget_slides(wb);
    size_t i = 0;
    while (ch[i].a * 64 + ch[i].b != ab || k-- > 0) i++;
    return i;
}

// Joue la carte `card` au hasard : l'effet à chances égales, la glissade selon le
// guide. Rend faux si elle n'a aucune action ici (le tour sera ordinaire).
bool play_random_card(St& s, int card, Work& wb, std::mt19937_64& rng) {
    int copy = NONE;
    if (card == JOKER_PAQUET || card == JOKER_MAIN) {
        // D'abord la carte copiée, chacune avec la même chance : sinon une carte aux
        // mille actions serait copiée presque toujours.
        legal_card_keys(s, wb.h, wb.keys);
        std::erase_if(wb.keys, [&](int key) { return key / 256 != card; });
        if (wb.keys.empty()) return false;
        copy = wb.keys[rng() % wb.keys.size()] & 255;
    }
    const int id = copy ? copy : card;
    // Cibles et Zone interdite : des cases au hasard, puis la glissade. Abnégation
    // choisit ses cases selon la mobilité (voir ABNEGATION2, final_deck_cards.cpp).
    const bool drawn = by_squares(id) && !is_abnegation(id);
    Picks squares;
    if (drawn && !random_squares(s, id, rng, squares)) return false;
    card_children(s, wb.h, card, true, wb.ch, copy, drawn ? &squares : nullptr);
    if (wb.ch.empty()) return false;
    Child chosen;
    if (wb.ch[0].lazy) {                                      // l'effet, puis une de ses glissades
        const Child effect = wb.ch[rng() % wb.ch.size()];
        effect_children(s, wb.h, effect, wb.ch2);
        chosen = wb.ch2[draw_child(s, wb.ch2, true, wb, rng)];
    } else {
        chosen = wb.ch[draw_child(s, wb.ch, false, wb, rng)];
        if (drawn) set_squares(chosen.s, s.p.current_player(), id, squares);
    }
    if (!chosen.failed) wb.h.push_back(s);                    // un contre arrêté ne termine pas le tour
    s = chosen.s;
    return true;
}

// Le résultat d'une partie finie : 1 si Noir gagne, 0,5 si elle est nulle, 0 sinon.
double result_black(const St& s) {
    const int d = final_diff(s, Yolah::BLACK);
    return d > 0 ? 1.0 : d < 0 ? 0.0 : 0.5;
}

// Joue s jusqu'au bout et rend le résultat. Une partie dure rarement plus de
// 60 actions ; la limite de 200 protège d'une partie sans fin (Machine rouvre des
// cases).
double playout(St s, Work& wb, CounterGames& learnt, std::mt19937_64& rng) {
    for (int k = 0; !terminal(s) && k < 200; k++) {
        const bool cards_left = s.hand[0] | s.hand[1];        // sinon l'historique ne sert plus à personne
        const int card = playout_card(s, wb.h, learnt, rng);
        if (card && play_random_card(s, card, wb, rng)) continue;
        const int side = s.p.current_player();
        const St before = s;
        ordinary_slides(s, wb.mv);
        if (wb.mv.empty()) {
            // Aucune glissade : une passe, un tour gelé, ou un Échange à rendre. children
            // applique la bonne règle.
            static const Hist none;
            children(s, none, false, wb.ch);
            s = wb.ch[rng() % wb.ch.size()].s;
        } else {
            Guide g(Raw(s.p), side);
            wb.w.clear();
            for (auto [a, b] : wb.mv) wb.w.push_back(g.note(a, b));
            const auto [a, b] = wb.mv[draw_softmax(wb.w, rng)];
            apply_plain_slide(s, side, a, b);
        }
        if (cards_left) wb.h.push_back(before);
    }
    const double black = result_black(s);
    learnt.end(black);                                        // les contres de cette partie ont leur résultat
    return black;
}

// =============================================================================
//  4. L'ARBRE : LES NŒUDS ET LES TROIS FAÇONS DE CHOISIR
// =============================================================================
//
// Un nœud est UNE DÉCISION prise (« la carte Cage », « le départ a1 »…), pas une
// position. Une position correspond au nœud de la dernière décision de l'action
// qui y mène (`turn_end`). La racine (nœud 0) est la position réelle.
//
//      0 racine ─┬─ 1 aucune carte ─┬─ 2 départ a1 ─┬─ 3 arrivée a4 ■
//                │                  │               └─ 4 arrivée b2 ■ ─┬─ (le tour
//                │                  └─ 5 départ d5 ─── …               │  de Blanc)
//                └─ 6 Cage ─── 7 pièce d4 ─── 8 départ a1 ─── 9 arrivée a3 ■
//
//      ■ : turn_end, une position est atteinte. Le tour suivant est celui de l'autre
//      camp, sauf après un contre arrêté par un Blindage : le même camp continue.
//
// Tous les nœuds sont dans un seul vecteur ; un enfant pointe vers son frère
// suivant (next_sib), les frères étant triés par `choice`. Un nœud tient ainsi en
// 32 octets, sans allocation séparée.
struct Node {
    int choice = 0;           // le choix qui mène ici : une clé de carte (Cage : 11 × 256) ou une case
    int n = 0;                // les visites
    int first_child = -1, next_sib = -1;
    double w = 0;             // la somme des résultats (1, 0,5, 0) POUR LE CAMP `side`
    uint8_t side = 0;         // le camp qui a pris cette décision
    uint8_t turn_end = 0;     // 1 : dernière décision d'un tour
};

// La clé du cache des actions : (nœud, clé de carte), ou (nœud, −1) pour les
// glissades d'un effet. Le chemin de la racine au nœud fixe la position et les
// mains : un nœud et une carte désignent toujours les mêmes actions.
using CacheKey = std::pair<int, int>;
struct CacheHash {
    size_t operator()(const CacheKey& k) const {
        return std::hash<uint64_t>()(uint64_t(k.first) * 0x9E3779B97F4A7C15ULL ^ uint64_t(k.second) * 0xBF58476D1CE4E5B9ULL);
    }
};

class Search {
public:
    Search(const St& real_, const Hist& game_, std::mt19937_64& rng_) : real(real_), game(game_), rng(rng_) {
        T.reserve(8192);
        T.push_back(Node{});
    }
    void iteration();
    Child best();
    void root_stats(std::vector<RootStat>& out) const;

private:
    const St& real;                  // la position réelle
    const Hist& game;                // les états d'avant
    std::mt19937_64& rng;
    std::vector<Node> T;             // l'arbre
    Work wb;
    CounterGames counters;           // les contres dans les parties de cette recherche
    std::vector<int> decided;        // les premiers choix du tour de la racine, une fois faits (best)

    // Les actions déjà générées, pour ne pas les recalculer à chaque passage. Quand
    // la mémoire est pleine, on recalcule : plus lent, mêmes résultats.
    std::unordered_map<CacheKey, int, CacheHash> cache_of;
    std::vector<Entry> cache;
    size_t kept = 0;                 // le nombre d'actions gardées, et sa limite
    static constexpr size_t LIMIT = size_t(MEMORY_MB) * 1000000 / sizeof(Child);
    Entry tmp, tmp2;                 // les actions non gardées de l'itération en cours

    // Les choix possibles à un étage, triés, chacun une seule fois. Ce sont des noms de choix
    // (une clé de carte, une case), pas des valeurs Q : la valeur Q d'un choix est w / n.
    std::vector<int> choices;
    std::vector<float> prior;        // prior[i] : l'a priori de choices[i]
    // Aux étages 1 à 4 : un choix, et l'intervalle [lo, hi[ des actions qui commencent par lui.
    struct Branch { int choice, lo, hi; };
    std::vector<Branch> branches;

    int child(int parent, int choice) const;
    int step(int parent, int choice, int side, bool& added);
    double mean_of(int node, int side) const;
    int by_puct(int node, int side);
    int by_ucb(int node);
    void card_priors(const St& s);
    int without_prior(int node, bool added);
    Picks choose_squares(const St& s, int id, int side, int& cur, bool& added, std::vector<int>& path, bool root_turn);
    const Entry* card_actions(const St& s, int position, int node, int key, const Picks& squares);
    const Entry* effect_slides(const St& s, int node, const Entry* e, int i);
    int most_visited(int parent) const;
};

// L'enfant de `parent` où mène ce choix, −1 s'il n'est pas dans l'arbre.
int Search::child(int parent, int choice) const {
    for (int x = T[parent].first_child; x >= 0 && T[x].choice <= choice; x = T[x].next_sib)
        if (T[x].choice == choice) return x;
    return -1;
}

// Descend vers l'enfant de ce choix, en l'ajoutant (à sa place parmi ses frères triés) s'il
// n'existe pas ; `added` passe alors à vrai.
int Search::step(int parent, int choice, int side, bool& added) {
    if (int x = child(parent, choice); x >= 0) return x;
    added = true;
    const int id = int(T.size());
    T.push_back(Node{});
    T[id].choice = choice;
    T[id].side = uint8_t(side);
    int prev = -1, cur = T[parent].first_child;
    while (cur >= 0 && T[cur].choice < choice) { prev = cur; cur = T[cur].next_sib; }
    T[id].next_sib = cur;
    (prev < 0 ? T[parent].first_child : T[prev].next_sib) = id;
    return id;
}

// ── 4.1 PUCT : choisir avec un a priori ──────────────────────────────────────
//
//      score(i) = Q(i) + 0,7 × p(i) × √(N + 1) / (1 + n(i))
//
//   Q(i) = w/n de l'enfant du choix i : la proportion de victoires quand on l'a choisi.
//   p(i) : l'a priori (le guide, ou la part des cartes). Σ p = 1.
//   N    : les visites du nœud, n(i) celles de l'enfant.
//
// Le deuxième terme est grand pour un choix peu visité et prometteur ; il baisse
// à chaque visite (1 + n) et remonte doucement quand on visite les autres (√N).
//
// Exemple, N = 99 (√100 = 10) :
//      A : p = 0,50, n = 60, Q = 0,52  →  0,52 + 0,7 × 0,50 × 10 / 61 = 0,577
//      B : p = 0,10, n =  9, Q = 0,55  →  0,55 + 0,7 × 0,10 × 10 / 10 = 0,620  ← choisi
//      C : p = 0,02, n =  0, Q = 0,50  →  0,50 + 0,7 × 0,02 × 10 /  1 = 0,640  ← encore mieux
//
// Pour un choix jamais essayé (C), Q n'existe pas : on prend la moyenne du nœud
// (mean_of), « ni mieux ni pire que le reste ». Une glissade que le guide juge
// mauvaise attend donc que √N ait assez monté : les visites se concentrent sur les
// bonnes sans que les autres soient interdites.
//
// À égalité exacte, on tire au hasard (le réservoir : le k-ième ex æquo remplace
// le choix avec la probabilité 1/k). Sans cela, la case a1 gagnerait toujours.
double Search::mean_of(int node, int side) const {
    double w = 0; int n = 0;
    if (node == 0) {                 // la racine n'a pas de résultat propre : la somme de ses enfants
        for (int x = T[0].first_child; x >= 0; x = T[x].next_sib) { w += T[x].w; n += T[x].n; }
        return n ? w / n : 0.5;
    }
    const Node& me = T[node];
    if (!me.n) return 0.5;
    // w est pour le camp qui a décidé CE nœud ; si c'est maintenant à l'autre de
    // choisir, sa proportion de victoires est le complément.
    return me.side == side ? me.w / me.n : 1.0 - me.w / me.n;
}
// Rend le rang i du choix dans `choices`, avec les a priori `prior`.
//
// i parcourt tous les choix possibles, x les enfants qui existent : un choix jamais essayé
// n'en a pas. Les deux listes sont triées, donc un seul parcours suffit : x avance tant
// qu'il est avant le choix i. Exemple, Cage jamais essayée :
//
//      i   choices[i]         x avant   le while              x après   known
//      0      0  aucune          0      0 < 0 ? non              0      oui
//      1   2560  Météores        0      0 < 2560 ? avance     2560      oui
//      2   2816  Cage         2560      2560 < 2816 ? avance  7424      non : 7424 ≠ 2816
//      3   7424  Zugzwang     7424      7424 < 7424 ? non     7424      oui
int Search::by_puct(int node, int side) {
    const double mean = mean_of(node, side), rootN = std::sqrt(double(T[node].n) + 1.0);
    double best = -1e18;
    int chosen = 0, ties = 0, x = T[node].first_child;
    for (size_t i = 0; i < choices.size(); i++) {
        while (x >= 0 && T[x].choice < choices[i]) x = T[x].next_sib;
        const bool known = x >= 0 && T[x].choice == choices[i];
        const double n = known ? double(T[x].n) : 0.0;
        const double Q = known ? T[x].w / n : mean;
        const double score = Q + PUCT * prior[i] * rootN / (1.0 + n);
        if (score > best + 1e-12) { best = score; ties = 1; chosen = int(i); }
        else if (score >= best - 1e-12 && rng() % uint64_t(++ties) == 0) chosen = int(i);
    }
    return chosen;
}

// ── 4.2 UCB et élargissement progressif : choisir SANS a priori ──────────────
// La case d'un effet (Météores : 50 possibilités à chacun de ses deux étages), ou une
// case de Cibles, d'une Zone interdite ou d'Abnégation. Rend un rang dans `choices`. Le
// joueur n'a pas d'avis dessus : c'est justement ce qu'on veut. Mais essayer les
// 50 cases une fois chacune, à chaque nœud, gaspillerait tout.
//
// Élargissement progressif : après N visites, on ne travaille qu'avec
//      2 × √(N + 1) cases (arrondi au-dessus, au moins 2)
// tirées au hasard parmi toutes. N = 24 : 10 cases ; N = 399 : 40 cases. Tant que
// ce nombre n'est pas atteint, on en essaie une nouvelle. Ensuite, parmi les cases
// connues, celle qui maximise UCB :
//
//      w/n + 0,7 × √(ln N / n)
//
// Exemple, N = 399 (ln N = 5,99) : une case à 55 % en 40 visites, 0,55 + 0,271 =
// 0,821 ; une autre à 45 % en 6 visites, 0,45 + 0,699 = 1,149 : on revoit la
// seconde, dont on ne sait presque rien.
//
// PUCT avec p = 1/50 pour tous explorerait trop peu : 0,7 × 0,02 × √N / (1 + n).
// Le premier choix chanceux garderait presque toutes les visites.
int Search::by_ucb(int node) {
    const Node& me = T[node];
    const int target = std::min(int(choices.size()), std::max(2, int(std::ceil(2.0 * std::sqrt(double(me.n + 1))))));
    int known = 0, unknown = 0, fresh = -1, chosen = 0, ties = 0;
    const double lnN = std::log(double(std::max(2, me.n)));
    // Premier passage : compter les cases connues, et en tirer une nouvelle
    // (réservoir : la k-ième inconnue remplace la précédente avec la probabilité 1/k).
    int x = me.first_child;
    for (size_t i = 0; i < choices.size(); i++) {
        while (x >= 0 && T[x].choice < choices[i]) x = T[x].next_sib;
        if (x >= 0 && T[x].choice == choices[i]) known++;
        else if (++unknown == 1 || rng() % uint64_t(unknown) == 0) fresh = int(i);
    }
    if (known < target && fresh >= 0) return fresh;
    // Second passage : la meilleure des cases connues.
    double best = -1e18;
    x = me.first_child;
    for (size_t i = 0; i < choices.size(); i++) {
        while (x >= 0 && T[x].choice < choices[i]) x = T[x].next_sib;
        if (x < 0 || T[x].choice != choices[i]) continue;
        const double Q = T[x].w / T[x].n;
        const double score = Q + EXPLORE * std::sqrt(lnN / T[x].n);
        if (score > best + 1e-12) { best = score; ties = 1; chosen = int(i); }
        else if (score >= best - 1e-12 && rng() % uint64_t(++ties) == 0) chosen = int(i);
    }
    return chosen;
}

// Le rang choisi dans `choices` sans a priori. Quand un nœud vient d'être ajouté, l'arbre
// ne sait rien de la suite : au hasard.
int Search::without_prior(int node, bool added) {
    if (choices.size() == 1) return 0;
    return added ? int(rng() % choices.size()) : by_ucb(node);
}

// ── 4.3 La part des cartes (étage 0) ─────────────────────────────────────────
// Un a priori est nécessaire pour choisir entre « aucune carte » et chaque carte
// jouable. Il ne dit pas quelle carte est bonne, seulement combien de recherche
// leur donner à toutes :
//
//      part des cartes = nombre de cartes / (tours restants + 1)
//                        jamais moins de 0,15, jamais plus de 0,5
//
// C'est la probabilité qu'un tour soit celui d'une carte, si les cartes sont
// réparties sur la suite de la partie. Elle est partagée également entre les cartes
// jouables (celle d'un Joker, entre les cartes qu'il peut copier) ; le reste va à
// « aucune carte ».
//
//      4 cartes, 52 cases libres : 22 tours, 4/23 = 0,17 → 0,043 par carte
//      4 cartes, 30 cases libres : 11 tours, 4/12 = 0,33 → 0,083 par carte
//      4 cartes, 14 cases libres :  3 tours, 4/4  = 1    → 0,5, 0,125 par carte
//
// Pourquoi une part plus petite au début corrige le joueur : avec la moitié de la
// recherche sur les cartes, « aucune carte » était étudiée trop superficiellement
// et paraissait moins bonne qu'elle n'est ; une carte jouée tout de suite
// l'emportait. Attendre n'a de valeur que si la recherche voit assez loin.
void Search::card_priors(const St& s) {
    int copies[NB_CARDS] = {}, cards = 0;             // copies[c] : le nombre de clés de la carte c
    for (size_t i = 1; i < choices.size(); i++) cards += !copies[choices[i] / 256]++;
    const float part = std::clamp(float(cards) / (float(turns_left(s)) + 1), CARD_SHARE, 0.5f);
    prior.resize(choices.size());
    prior[0] = 1 - part;                              // choices[0] = 0 : aucune carte
    for (size_t i = 1; i < choices.size(); i++) prior[i] = part / float(cards * copies[choices[i] / 256]);
}

// =============================================================================
//  5. UNE ITÉRATION, DU HAUT EN BAS
// =============================================================================

// Les cases d'une carte « case par case », une décision à la fois : à chaque tour de
// boucle, next_squares donne les cases encore possibles, on en choisit une, et l'arbre
// descend d'un nœud. Zone de 2 cases : carte ─► e4 ─► g6, puis la glissade.
Picks Search::choose_squares(const St& s, int id, int side, int& cur, bool& added, std::vector<int>& path, bool root_turn) {
    Picks squares;
    for (next_squares(s, id, squares, choices); !choices.empty(); next_squares(s, id, squares, choices)) {
        const size_t made = size_t(squares.n) + 1;    // les choix déjà faits à ce tour : la carte et les cases
        const int square = root_turn && made < decided.size() ? decided[made] : choices[size_t(without_prior(cur, added))];
        cur = step(cur, square, side, added);
        path.push_back(cur);
        squares.add(square);
    }
    return squares;
}

// Les actions de la carte `key` dans l'état s : prises dans le cache, ou générées.
// `position` : le nœud de l'état s ; `node` : le dernier nœud ajouté au chemin (la
// carte, ou sa dernière case). Les glissades de Cibles et d'une Zone interdite sont les
// mêmes quelles que soient les cases : une entrée par position. Celles d'Abnégation
// dépendent des cases : une entrée par nœud. On ne garde que celles d'un nœud déjà
// visité : la plupart des nœuds ne sont vus qu'une fois.
const Entry* Search::card_actions(const St& s, int position, int node, int key, const Picks& squares) {
    const int card = key / 256, copy = key & 255, id = copy ? copy : card;
    const bool changed = is_abnegation(id);           // la glissade part d'un plateau déjà changé
    const CacheKey k = changed ? CacheKey{node, -1} : CacheKey{position, key};
    if (auto f = cache_of.find(k); f != cache_of.end()) return &cache[f->second];
    if (card == NONE) children(s, wb.h, false, wb.ch);
    else card_children(s, wb.h, card, !changed, wb.ch, copy, by_squares(id) ? &squares : nullptr);
    build_entry(s, wb.ch, changed, wb, tmp);
    if (T[node].n == 0 || kept + tmp.ch.size() > LIMIT) return &tmp;
    kept += tmp.ch.size();
    cache_of[k] = int(cache.size());
    cache.push_back(std::move(tmp));
    tmp = Entry{};
    return &cache.back();
}

// Les glissades après l'effet paresseux i de l'entrée e, au nœud `node` (celui de
// la dernière case de l'effet).
const Entry* Search::effect_slides(const St& s, int node, const Entry* e, int i) {
    const CacheKey k{node, -1};
    if (auto f = cache_of.find(k); f != cache_of.end()) return &cache[f->second];
    Entry& t = e == &tmp ? tmp2 : tmp;                // e sert encore : ne pas l'écraser
    effect_children(s, wb.h, e->ch[i], wb.ch);
    build_entry(s, wb.ch, true, wb, t);
    if (kept + t.ch.size() > LIMIT) return &t;
    kept += t.ch.size();
    cache_of[k] = int(cache.size());
    cache.push_back(std::move(t));
    t = Entry{};
    return &cache.back();
}

void Search::iteration() {
    St s = real;
    // Aucune carte ne regarde plus de 4 actions en arrière (Machine, 4 demi-coups).
    wb.h.assign(game.end() - std::min<long>(4, long(game.size())), game.end());
    std::vector<int> path;                            // les nœuds traversés, sans la racine
    int cur = 0;
    bool added = false;                               // un nœud a-t-il été ajouté ?

    // ── DESCENDRE, un tour complet (une action) à chaque passage ──
    while (!terminal(s) && !added) {
        const int side = s.p.current_player(), position = cur;
        const bool root_turn = position == 0 && !decided.empty();   // best a déjà fixé les premiers choix

        // Étage 0 : quelle carte, ou aucune ?
        legal_card_keys(s, wb.h, choices);
        int key = 0;                                  // aucune carte jouable : pas de choix
        if (root_turn) {
            key = decided[0];
        } else if (choices.size() > 1) {
            card_priors(s);
            key = choices[size_t(by_puct(cur, side))];
        }
        cur = step(cur, key, side, added);
        path.push_back(cur);

        // Cibles, Zone interdite, Abnégation : les cases, une par une.
        const int id = key & 255 ? key & 255 : key / 256;
        Picks squares;
        if (by_squares(id)) squares = choose_squares(s, id, side, cur, added, path, root_turn);

        // Étages 1 à 4 : les cases des autres cartes et la glissade. [lo, hi[ : les actions
        // qui correspondent aux décisions déjà prises.
        const Entry* e = card_actions(s, position, cur, key, squares);
        int lo = 0, hi = int(e->acts.size());
        for (int lv = 1; lv < LEVELS; lv++) {
            // Un effet paresseux est entièrement choisi : ses glissades, maintenant.
            if (hi - lo == 1 && e->ch[lo].lazy) {
                e = effect_slides(s, cur, e, lo);
                lo = 0; hi = int(e->acts.size());
            }
            if (e->acts[lo].choice[lv] == -1 && e->acts[hi - 1].choice[lv] == -1) continue;   // rien à décider ici

            // Les choix possibles à cet étage : les actions étant triées, chaque choix
            // occupe un intervalle.
            branches.clear();
            for (int i = lo, j; i < hi; i = j) {
                for (j = i + 1; j < hi && e->acts[j].choice[lv] == e->acts[i].choice[lv]; j++) {}
                branches.push_back({e->acts[i].choice[lv], i, j});
            }

            int pick = 0;                             // le rang du choix pris dans `branches`
            if (branches.size() > 1) {
                const bool guided = e->slide_lv && (lv == e->slide_lv || lv == e->slide_lv + 1);
                if (guided) {
                    // L'a priori d'un choix : la somme de ses actions (le départ a1 : toutes
                    // les glissades de a1), ramenée à une somme de 1 à cet étage.
                    choices.clear();
                    prior.clear();
                    float sum = 0;
                    for (const Branch& b : branches) {
                        float p = 0;
                        for (int i = b.lo; i < b.hi; i++) p += e->prior[size_t(i)];
                        choices.push_back(b.choice);
                        prior.push_back(p);
                        sum += p;
                    }
                    if (sum > 0) for (float& p : prior) p /= sum;
                    else prior.assign(branches.size(), 1.0f / float(branches.size()));
                }
                // Un nœud vient d'être ajouté : cette action est nouvelle, l'arbre ne sait
                // rien d'elle. On la termine au hasard, comme dans un playout.
                if (added && guided) {
                    float x = uniform(rng);
                    pick = int(branches.size()) - 1;
                    for (size_t i = 0; i + 1 < branches.size(); i++) if ((x -= prior[i]) < 0) { pick = int(i); break; }
                } else if (guided) {
                    pick = by_puct(cur, side);
                } else {
                    choices.clear();
                    for (const Branch& b : branches) choices.push_back(b.choice);
                    pick = without_prior(cur, added);
                }
            }
            cur = step(cur, branches[size_t(pick)].choice, side, added);
            path.push_back(cur);
            lo = branches[size_t(pick)].lo; hi = branches[size_t(pick)].hi;
        }
        assert(hi - lo == 1);                         // toutes les décisions prises : une seule action
        T[cur].turn_end = 1;
        if (!e->ch[lo].failed) wb.h.push_back(s);     // un contre arrêté : le même tour continue
        s = e->ch[lo].s;
        if (squares.n && !is_abnegation(id)) set_squares(s, side, id, squares);
    }

    // ── FINIR LA PARTIE (sauf si la descente a atteint une vraie fin) ──
    const double r = terminal(s) ? result_black(s) : playout(s, wb, counters, rng);

    // ── REMONTER : chaque nœud compte le résultat pour le camp qui l'a décidé ──
    for (int x : path) {
        T[x].n++;
        T[x].w += T[x].side == Yolah::BLACK ? r : 1.0 - r;
    }
    T[0].n++;
}

// =============================================================================
//  6. LE COUP JOUÉ
// =============================================================================
//
// À chaque étage, le choix le plus VISITÉ, pas celui de la meilleure proportion
// de victoires : 3 victoires sur 3 parties ne prouvent rien, alors qu'un choix
// visité 12 000 fois l'a été parce qu'il est resté bon tout du long. À visites
// égales, la meilleure proportion.
int Search::most_visited(int parent) const {
    int best = -1;
    double best_score = -1e18;
    for (int x = T[parent].first_child; x >= 0; x = T[x].next_sib) {
        const double score = double(T[x].n) + 1e-6 * (T[x].w / T[x].n);
        if (score > best_score) { best_score = score; best = x; }
    }
    return best;
}

// Suit les nœuds les plus visités jusqu'à la fin du tour, puis retrouve l'action qui a
// ces étages-là (l'arbre ne garde que des nombres).
//
// Cibles, Zone interdite, Abnégation : un seul tour demande beaucoup de décisions, et
// les dernières n'auraient reçu que quelques visites. Avant chacune, la recherche
// reprend donc, tous les choix déjà faits étant imposés (`decided`), jusqu'à ce que le
// nœud ait reçu un quart des itérations.
Child Search::best() {
    const int key = T[most_visited(0)].choice, card = key / 256, copy = key & 255, id = copy ? copy : card;
    std::vector<Child> actions;
    if (by_squares(id)) {
        const int enough = T[0].n / 4, side = real.p.current_player();
        int cur = most_visited(0);
        auto decide = [&] {
            while (T[cur].n < enough) iteration();
            cur = most_visited(cur);
            return T[cur].choice;
        };
        Picks squares;
        std::vector<int> next;
        decided = {key};
        for (next_squares(real, id, squares, next); !next.empty(); next_squares(real, id, squares, next)) {
            const int square = decide();
            decided.push_back(square);
            squares.add(square);
        }
        const int a = decide(), b = T[most_visited(cur)].choice;       // la glissade
        card_children(real, game, card, false, actions, copy, &squares);
        for (Child c : actions)
            if (c.a == a && c.b == b) {
                c.x = squares.v[0]; c.y = squares.v[1];
                if (!is_abnegation(id)) set_squares(c.s, side, id, squares);
                return c;
            }
    }
    std::vector<int> path;
    int cur = 0;
    do {
        cur = most_visited(cur);
        path.push_back(T[cur].choice);
    } while (!T[cur].turn_end && T[cur].first_child >= 0);
    if (card) card_children(real, game, card, false, actions, copy);
    else children(real, game, false, actions);
    for (const Child& c : actions) {
        const Act a = act_of(c, real);
        size_t pos = 0;
        bool same = true;
        for (int lv = 0; lv < LEVELS && same; lv++) {
            if (a.choice[lv] == -1) continue;         // un étage sauté n'est pas dans l'arbre
            same = pos < path.size() && a.choice[lv] == path[pos];
            pos++;
        }
        if (same && pos == path.size()) return c;
    }
    assert(false);                                    // l'action choisie vient toujours de ces listes
    return actions[0];
}

void Search::root_stats(std::vector<RootStat>& out) const {
    out.clear();
    for (int x = T[0].first_child; x >= 0; x = T[x].next_sib) out.push_back({T[x].choice, T[x].n, T[x].w / T[x].n});
}

}  // namespace

Child choose(const St& s, const Hist& h, std::mt19937_64& rng, int iterations, std::vector<RootStat>* stats) {
    // Un coup forcé : rien à chercher. Deux actions ordinaires suffisent à l'exclure.
    std::vector<Child> actions;
    children(s, h, false, actions);
    if (actions.size() == 1) children(s, h, true, actions);
    if (actions.size() == 1) return actions[0];
    Search search(s, h, rng);
    for (int i = 0; i < iterations; i++) search.iteration();
    if (stats) search.root_stats(*stats);
    return search.best();
}

double random_game(const St& s, std::mt19937_64& rng, CounterGames& counters) {
    static thread_local Work wb;                      // gardé d'un appel à l'autre : pas de nouvelle allocation
    wb.h.clear();                                     // aucune action avant s
    return playout(s, wb, counters, rng);
}

}  // namespace final_deck
