// =============================================================================
//  final_deck_draft.cpp — le draft : comment l'IA achète ses cartes, commenté.
//
//  Avant la partie, deux joueurs, A et B, se font une main. Ce programme joue des
//  drafts entre deux IA identiques, montre leurs choix, puis fait jouer les deux mains
//  l'une contre l'autre.
//
//  À lire avant : doc/final_deck_mcts.h (le jeu, les cartes, l'IA qui joue une partie).
//  Le draft se sert de cette IA comme d'un outil : « joue cette partie jusqu'au bout ».
//
//  ---------------------------------------------------------------------------
//  LES RÈGLES DU DRAFT
//  ---------------------------------------------------------------------------
//    • Chaque joueur a 30 crédits. Chaque carte a un prix. 5 cartes au plus.
//    • À chaque tour, les deux joueurs choisissent EN MÊME TEMPS une carte, ou passent.
//      Puis les deux choix sont montrés, et on recommence.
//    • Passer est définitif. Un joueur s'arrête aussi quand il a 5 cartes, ou plus
//      aucun crédit.
//    • Les deux joueurs peuvent prendre la même carte, chacun son exemplaire. Personne
//      n'a deux fois la même.
//
//  Exemple :            A                      B
//      tour 1    Saut libre (20)       Cavalier (14)      A : 10 crédits, B : 16
//      tour 2    Antipodes (10)        passe              A : 0 crédit, il s'arrête ; B aussi
//
//  ---------------------------------------------------------------------------
//  L'IDÉE EN UNE PAGE
//  ---------------------------------------------------------------------------
//  Aucune carte n'a de note écrite d'avance. Pour savoir ce que vaut une carte MAINTENANT,
//  avec ces deux mains et ces crédits, on la prend et on joue des parties :
//
//      1. A prend la carte à tester, B aussi (chacun la sienne) ;
//      2. le reste du draft est terminé vite, par un petit arbre de choix ;
//      3. les deux mains obtenues jouent DEUX PARTIES entières, couleurs échangées ;
//      4. le résultat est noté pour la carte de A, et le résultat inverse pour celle de B.
//
//  Une centaine de cartes, et un résultat de partie est très bruité : il faut beaucoup de
//  parties, mais surtout sur les cartes qui le méritent. D'où des MANCHES. À chaque
//  manche, deux fois moins de parties, mais jouées deux fois plus sérieusement, et moins
//  de cartes. Au premier tour, avec les 113 cartes et « passer » (114 choix) :
//
//      manche   itérations par coup   parties   choix encore en course
//        1              50             2 400        114
//        2             100             1 200         48
//        3             200               600         20
//        4             400               300          8      les plus prometteurs jouent plus
//
//  Les cartes écartées vont en RÉSERVE, elles ne sont pas perdues : à une paire de parties
//  sur cinq, un joueur en réessaie une. Une carte que l'IA pressée de la manche 1 joue mal
//  peut ainsi revenir quand les parties deviennent meilleures.
//
//  ---------------------------------------------------------------------------
//  DEUX RECHERCHES, À NE PAS CONFONDRE
//  ---------------------------------------------------------------------------
//    • LA BOUCLE DES MANCHES (Search::turn) décide de la carte de ce tour. Elle n'écoute
//      que des parties ENTIÈRES jouées par l'IA. Ses résultats : deux tableaux `Choices`,
//      un par joueur.
//    • L'ARBRE DU DRAFT (Search::grow, iterate) imagine la SUITE du draft, les tours
//      d'après. Il joue des milliers de parties au hasard, bien plus rapides et bien moins
//      justes. Il ne décide de rien pour ce tour : il fournit des mains finies crédibles.
//
//  Qui appelle qui :
//
//      one_draft ─► turn ─► finish ─┬─► grow ─► iterate ─► quick ─► random_game  (au hasard)
//          │         │              └─► pair ─► play ─► choose                   (l'IA, par coup)
//          │         └─► Choices::next, add, end_round
//          ├─► Choices::draw    le choix du tour
//          └─► play             les vraies parties entre les deux mains finies
//
//  ---------------------------------------------------------------------------
//  UN EXEMPLE RÉEL
//  ---------------------------------------------------------------------------
//  Le draft numéro 3, avec 24 cartes à vendre tirées au hasard, et 10 fois moins de
//  parties que les réglages complets (240 au lieu de 2 400) pour que l'exemple se refasse
//  sur un PC. `test/final_deck_draft_check.sh exemple` le refait, en une dizaine de minutes.
//
//  TOUR 1. Chacun a 30 crédits et 25 choix : les 24 cartes, et passer.
//
//      manche   itérations   parties   choix en course
//        1          50          240          25
//        2         100          120          18
//        3         200           60          12
//        4         400           30           8
//
//  À la fin, les meilleures notes des deux tableaux :
//
//      A  Rappel                prix  2   59,8 %    8 parties   ← prise
//         Contre-terrain        prix  3   53,7 %    4
//         Joker (paquet)        prix 11   52,8 %    2
//         Eclipse               prix  2   52,1 %    0
//      B  Explosion             prix 20   74,8 %   18 parties   ← prise
//         Joker (paquet)        prix 11   72,0 %    2
//         Contre-terrain        prix  3   65,5 %    2
//         Cage                  prix 15   59,9 %    2
//
//  Les parties comptées sont celles de la manche 4 ; la note contient aussi ce qui reste
//  des manches d'avant. Le tirage (Choices::draw) hésite entre les cartes qui ont au moins
//  la moitié des parties de la première. Chez B, il en faut 9 : seule Explosion les a. Chez
//  A, il en faut 4 : Rappel en a 8, Contre-terrain 4, et le hasard a pris Rappel.
//
//  LES TOURS SUIVANTS. Tour 2 : 120 parties à la première manche au lieu de 240, tour 3 :
//  80, etc. Chacun voit ce que l'autre a pris, et ses crédits baissent. Au tour 2, A prend
//  Explosion à son tour : les deux joueurs peuvent avoir la même carte.
//
//      tour   A prend                 reste     B prend                    reste
//       1     Rappel (2)               28       Explosion (20)               10
//       2     Explosion (20)            8       Levitation (5)                5
//       3     Contre-terrain (3)        5       Rappel (2)                    3
//       4     Levitation (5)            0       Eclipse (2)                   1
//       5     plus de crédit                    Blindage (blocage) (1)        0
//
//  LES VRAIES PARTIES, à 20 000 itérations par coup : A marque 7 points sur 16.
//
//  UN DÉFAUT VISIBLE ICI. Au tour 5, B prend Blindage (blocage), notée 31,5 %, alors que
//  passer est noté 45,2 % : les deux ont 2 parties dans la dernière manche, et `draw` ne
//  regarde que les parties, pas la note. Avec si peu de parties, un choix de fin de draft
//  tient surtout du hasard. Avec les réglages complets il y en a dix fois plus.
//
//  ---------------------------------------------------------------------------
//  LEXIQUE : ce qui vient de doc/final_deck_mcts.h et du moteur
//  ---------------------------------------------------------------------------
//    Hand                un ensemble de cartes, un bit par carte ; hbit(c) : la carte c seule
//    NONE (0)            aucune carte ; ici, « passer »
//    NB_CARDS            116 : les cartes vont de 1 à 115
//    CARD_NAME[c]        le nom de la carte c
//    St                  l'état d'une partie ; s.p : le plateau (Yolah)
//    Hist                les états d'avant, dont les contres ont besoin
//    s.p.moves(ml)       range dans ml (Yolah::MoveList) les coups ordinaires ; s.p.play en joue un
//    deal(s, n, b)       donne la main n à Noir et b à Blanc
//    choose(s, h, g, it) le coup de l'IA, avec it itérations ; rend un Child, dont .s est
//                        l'état après le coup et .failed dit « contre arrêté, même tour »
//    random_game(s, g)   une partie au hasard : 1 si Noir gagne, 0,5 si nulle, 0 sinon ;
//    terminal(s)         la partie est-elle finie ?
//    final_diff(s, c)    à la fin, les points du camp c moins ceux de l'autre
//    std::mt19937_64     le générateur de hasard ; rng() rend un entier de 64 bits
//
//  Construit et vérifié par test/final_deck_draft_check.sh : les mêmes drafts que
//  `deck draft` (tmp/deck/draft.inc), avec les mêmes nombres.
//
//  Plan : 1. les règles   2. le tableau des choix   3. les parties   4. l'arbre du draft
//         5. un tour de draft   6. le programme
// =============================================================================
#include "final_deck_mcts.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace final_deck;

// =============================================================================
//  1. LES RÈGLES ET L'ÉTAT D'UN DRAFT
// =============================================================================
// Ce qui ne change pas pendant un draft, le même pour les deux joueurs.
struct Rules {
    int credit = 30;
    int max_cards = 5;               // le plus de cartes dans une main
    int price[NB_CARDS] = {};        // price[c] : le prix de la carte c
    std::vector<int> cards;          // les cartes à vendre
};

int size_of(Hand h) {                // le nombre de cartes : h & (h − 1) en enlève une
    int n = 0;
    for (; h; h &= h - 1) n++;
    return n;
}

// Où en est le draft. Partout, l'indice 0 est A et l'indice 1 est B.
struct State {
    Hand hand[2] = {0, 0};           // les cartes déjà prises
    int left[2];                     // les crédits qui restent
    bool over[2] = {false, false};   // ce joueur a-t-il fini ?

    explicit State(const Rules& r) { left[0] = left[1] = r.credit; }

    // Ce que le joueur s peut choisir : les cartes à sa portée qu'il n'a pas, puis NONE,
    // « passer ». Un joueur qui a fini n'a que NONE : on peut toujours demander un choix
    // aux deux, sans cas particulier.
    void options(const Rules& r, int s, std::vector<int>& o) const {
        o.clear();
        if (!over[s])
            for (int c : r.cards)
                if (r.price[c] <= left[s] && !(hand[s] & hbit(c))) o.push_back(c);
        o.push_back(NONE);
    }
    void choose(const Rules& r, int s, int c) {
        if (over[s]) return;
        if (c != NONE) {
            hand[s] |= hbit(c);
            left[s] -= r.price[c];
        }
        over[s] = c == NONE || size_of(hand[s]) == r.max_cards || left[s] <= 0;
    }
    bool done() const { return over[0] && over[1]; }

    // Ce qui distingue deux situations, pour l'arbre. Les crédits n'y sont pas : ils se
    // déduisent des mains. L'ordre des achats non plus : Cage puis Pont, ou Pont puis
    // Cage, c'est la même situation, et ce qu'on a appris sert aux deux.
    using Key = std::tuple<Hand, Hand, bool, bool>;
    Key key() const { return {hand[0], hand[1], over[0], over[1]}; }
};

// =============================================================================
//  2. LE TABLEAU DES CHOIX D'UN JOUEUR
// =============================================================================
//
// `Choices` est un tableau : une ligne par choix possible, « passer » compris. Chaque
// vecteur est une COLONNE, et l'indice i est le numéro de la ligne. card[1], games[1] et
// points[1] parlent donc de la même carte.
//
//      i   card            games   points   old_games   old_points   set_aside
//      0   2  Cavalier       12      7,0       10           6,5          0
//      1   4  Antipodes       4      1,0        5           2,0          1        ← en réserve
//      2   0  passer         12      5,5       11           5,0          0
//
// Il sert à deux endroits, avec des colonnes différentes :
//
//                         la boucle des manches            l'arbre du draft
//      combien ?          2 tableaux (A et B)              2 par situation imaginée
//      games, points      des parties de l'IA              des parties au hasard
//      old_*, set_aside   oui                              jamais utilisées
//      choisir avec       next                             ucb
struct Choices {
    std::vector<int> card;                    // la carte de la ligne ; NONE : passer
    std::vector<int> games;                   // ses parties, dans cette manche
    std::vector<double> points;               // ce qu'elles ont rapporté à CE joueur : 1, 0,5 ou 0 chacune
    std::vector<double> old_games, old_points; // ce qui reste des manches d'avant (end_round)
    std::vector<char> set_aside;              // 1 : en réserve
    int total = 0;                            // la somme de games

    void set(const std::vector<int>& c) {     // un tableau neuf pour les choix c
        card = c;
        total = 0;
        games.assign(c.size(), 0);
        points.assign(c.size(), 0);
        old_games.assign(c.size(), 0);
        old_points.assign(c.size(), 0);
        set_aside.assign(c.size(), 0);
    }
    // k parties de plus pour la ligne i ; mean : leur résultat moyen. Deux parties, une
    // gagnée et une perdue : add(i, 0,5, 2) ajoute 2 parties et 1 point.
    void add(int i, double mean, int k) {
        games[i] += k;
        total += k;
        points[i] += mean * k;
    }

    // ── 2.1 Dans l'arbre du draft ──

    // La ligne à essayer : UCB. Une ligne jamais essayée passe d'abord, sinon
    //
    //      proportion gagnée + c × √(ln(total + 1) / parties de la ligne)
    //
    // Exemple, total = 99, c = 0,35 (ln 100 = 4,61) :
    //      60 parties, 33 points : 0,550 + 0,35 × √(4,61 / 60) = 0,550 + 0,097 = 0,647
    //       9 parties,  5 points : 0,556 + 0,35 × √(4,61 /  9) = 0,556 + 0,250 = 0,806  ← choisie
    // La seconde ne gagne pas vraiment plus, mais on la connaît mal.
    //
    // Le parcours commence à une ligne tirée au hasard (from) et fait le tour du tableau :
    // sans cela, les lignes jamais essayées le seraient toujours dans l'ordre des cartes.
    int ucb(double c, std::mt19937_64& rng) const {
        const size_t m = card.size(), from = rng() % m;
        const double l = std::log(total + 1.0);
        int best = 0;
        double top = -1;
        for (size_t k = 0; k < m; k++) {
            const size_t i = (from + k) % m;
            if (!games[i]) return int(i);
            const double v = points[i] / games[i] + c * std::sqrt(l / games[i]);
            if (v > top) { top = v; best = int(i); }
        }
        return best;
    }

    // ── 2.2 Le choix final, dans les deux cas ──

    // La carte prise, TIRÉE parmi les plus jouées : chaque ligne a une chance
    // proportionnelle à ses parties, sauf celles qui ont moins de la moitié du maximum,
    // qui n'en ont aucune.
    //
    //      parties   120   100   50   30          le maximum est 120, la moitié 60
    //      chance   55 %  45 %    0    0          120 / 220 et 100 / 220
    //
    // Pourquoi tirer au lieu de prendre la première ? Les deux joueurs choisissent en même
    // temps. Un joueur prévisible serait contré : si A prend toujours Cage, B prend
    // toujours la réponse à Cage. Pourquoi le seuil ? Une carte peu jouée ne l'a été que
    // pour la connaître : elle a déçu, on ne veut pas la prendre par accident.
    int draw(std::mt19937_64& rng) const {
        const int most = *std::max_element(games.begin(), games.end());
        if (!most) return card[rng() % card.size()];        // rien de joué : au hasard
        std::vector<double> p;
        for (int x : games) p.push_back(2 * x >= most ? x : 0);
        return card[std::discrete_distribution<int>(p.begin(), p.end())(rng)];   // un indice, avec les poids p
    }

    // ── 2.3 Dans la boucle des manches ──

    // La note d'une ligne : sa proportion de victoires, à laquelle on ajoute une victoire
    // et une défaite imaginaires. Sans elles, une seule partie gagnée donnerait 100 %.
    //
    //       1 partie gagnée           : (1 + 1) / (1 + 2)    = 0,67
    //       4 parties, toutes gagnées : (4 + 1) / (4 + 2)    = 0,83
    //      40 parties, 30 points      : (30 + 1) / (40 + 2)  = 0,74
    double evidence(int i) const { return old_games[i] + games[i] + 2; }
    double score(int i) const { return (old_points[i] + points[i] + 1) / evidence(i); }

    // La ligne de la prochaine paire de parties, prise dans la réserve ou en dehors.
    //
    //   Toutes les manches sauf la dernière : la ligne la moins jouée de la manche. Toutes
    //   reçoivent donc à peu près le même nombre de parties, et leurs notes se comparent.
    //   La dernière (last) : la plus prometteuse, avec une formule du même genre qu'UCB.
    //   Les parties se concentrent sur les bonnes, ce dont `draw` a besoin : il regarde
    //   les parties.
    //   Dans la réserve : toujours la moins jouée.
    //
    // À égalité, la première rencontrée depuis une ligne tirée au hasard.
    int next(bool from_reserve, bool last, double c, std::mt19937_64& rng) const {
        const size_t m = card.size(), from = rng() % m;
        int best = -1;
        double top = 0;
        for (size_t k = 0; k < m; k++) {
            const int i = int((from + k) % m);
            if (bool(set_aside[i]) != from_reserve) continue;
            const double v = last && !from_reserve
                ? score(i) + c * std::sqrt(std::log(total + 2.0) / evidence(i))
                : -games[i];                                 // la plus grande de −games : la moins jouée
            if (best < 0 || v > top) { top = v; best = i; }
        }
        return best;
    }
    bool has_reserve() const { return std::count(set_aside.begin(), set_aside.end(), 1) > 0; }
    int in_race() const { return int(std::count(set_aside.begin(), set_aside.end(), 0)); }

    // Les numéros des lignes, la meilleure note d'abord.
    std::vector<int> best_first() const {
        std::vector<int> o(card.size());
        std::iota(o.begin(), o.end(), 0);                    // 0, 1, 2, …
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return score(a) > score(b); });
        return o;
    }

    // Entre deux manches : les `keep` meilleures lignes restent en course, les autres vont
    // en réserve. Une ligne de la réserve peut en sortir : on reclasse TOUT le tableau.
    //
    // Puis les parties de la manche sont rangées dans old_*, divisées par 4 : la manche
    // suivante joue mieux, ses parties disent plus vrai. Exemple, une ligne :
    //
    //      manche 1 : 40 parties, 26 points               note (26 + 1) / 42 = 0,64
    //      gardé    : 10 parties, 6,5 points
    //      manche 2 : 20 parties, 8 points                note (6,5 + 8 + 1) / 32 = 0,48
    //      gardé    : (10 + 20) / 4 = 7,5 parties, (6,5 + 8) / 4 = 3,6 points
    //
    // À la manche 3, une partie de la manche 1 compte donc pour 1/16, une de la manche 2
    // pour 1/4.
    void end_round(size_t keep) {
        const std::vector<int> o = best_first();
        for (size_t k = 0; k < o.size(); k++) set_aside[o[k]] = k >= keep;
        for (size_t i = 0; i < card.size(); i++) {
            old_games[i] = (old_games[i] + games[i]) / 4;
            old_points[i] = (old_points[i] + points[i]) / 4;
            games[i] = 0;
            points[i] = 0;
        }
        total = 0;
    }
};

// =============================================================================
//  3. LES PARTIES
// =============================================================================
constexpr int OPENING = 4;           // les coups au hasard du début, sans carte

void random_opening(St& s, std::mt19937_64& rng) {
    Yolah::MoveList ml;
    for (int i = 0; i < OPENING; i++) {
        s.p.moves(ml);
        s.p.play(ml[rng() % ml.size()]);
    }
}

// Une partie entière entre deux IA égales ; rend les points de Noir moins ceux de Blanc.
// La même que `play` de final_deck_games.cpp, où chaque ligne est expliquée. `seed` fixe
// l'ouverture ; `salt` (0 ou 1) donne un autre hasard aux recherches de la seconde partie
// d'une paire.
int play(Hand black, Hand white, uint64_t seed, int salt, int iterations) {
    St s;
    std::mt19937_64 rng(seed);
    random_opening(s, rng);
    deal(s, black, white);
    std::mt19937_64 search_rng(seed * 7 + 1 + uint64_t(salt) * 0x9E3779B97F4A7C15ULL);
    Hist h;
    for (int turns = 0; !terminal(s) && turns < 200; turns++) {
        const Child c = choose(s, h, search_rng, iterations);
        if (!c.failed) h.push_back(s);
        s = c.s;
    }
    return final_diff(s, Yolah::BLACK);
}

// Le résultat de A : 1 gagnée, 0,5 nulle, 0 perdue. diff est compté pour Noir.
double result_for_a(int diff, bool a_is_black) {
    if (!a_is_black) diff = -diff;
    return diff > 0 ? 1 : diff == 0 ? 0.5 : 0;
}

// =============================================================================
//  4. L'ARBRE DU DRAFT
// =============================================================================
constexpr double EXPLORE_DRAFT = 0.35;   // le c des formules `ucb` et `next`

struct Search {
    const Rules& rules;
    std::mt19937_64 rng;

    // L'ARBRE. À chaque situation déjà imaginée, deux tableaux : ce que A a essayé là, et
    // ce que B a essayé là. Deux tableaux séparés, et non un tableau de paires (carte de A,
    // carte de B) : les choix sont simultanés, aucun ne connaît celui de l'autre. Et 100 ×
    // 100 paires seraient bien trop nombreuses pour apprendre quelque chose.
    std::map<State::Key, std::array<Choices, 2>> tree;

    Search(const Rules& r, uint64_t seed) : rules(r), rng(seed) {}

    // Le nœud de la situation e. À la première visite (fresh = vrai), on crée un nœud VIDE ;
    // ses tableaux ne sont remplis qu'à la deuxième. La plupart des situations ne sont vues
    // qu'une fois : on n'écrit pas 200 lignes pour elles.
    std::array<Choices, 2>& node(const State& e, bool& fresh) {
        const auto [it, inserted] = tree.try_emplace(e.key());   // it : l'élément de la clé, trouvé ou créé
        fresh = inserted;
        if (!fresh && it->second[0].card.empty()) {
            std::vector<int> o;
            for (int s = 0; s < 2; s++) {
                e.options(rules, s, o);
                it->second[s].set(o);
            }
        }
        return it->second;
    }

    // Le jugement rapide de deux mains finies : UNE partie au hasard, cartes comprises,
    // après une ouverture au hasard. A est à Noir une fois sur deux. Rend le résultat de A.
    // Une telle partie ne vaut presque rien à elle seule : c'est leur nombre qui compte.
    double quick(const State& e) {
        const bool a_is_black = rng() & 1;
        St s;
        random_opening(s, rng);
        deal(s, e.hand[a_is_black ? 0 : 1], e.hand[a_is_black ? 1 : 0]);
        const double black = random_game(s, rng);
        return a_is_black ? black : 1 - black;
    }

    // UNE ITÉRATION de l'arbre, depuis la situation e. Les quatre étapes habituelles :
    //
    //      descendre   aux situations connues, chacun choisit avec son tableau (ucb)
    //      ajouter     la première situation inconnue, créée vide par `node`
    //      finir       les achats au hasard jusqu'au bout, puis une partie (quick)
    //      remonter    le résultat dans tous les tableaux traversés
    //
    // Exemple, un résultat r = 1 (A gagne) :
    //      situation 1 :  A a pris Cage, B Pont       Cage + 1 point, Pont + 0
    //      situation 2 :  A a pris Tempo, B a passé   Tempo + 1 point, passer + 0
    //
    // e est reçu par copie : on le modifie ici sans toucher à celui de l'appelant.
    void iterate(State e) {
        struct Step { std::array<Choices, 2>* tables; int line[2]; };   // les tableaux d'une situation, et la ligne choisie dans chacun
        std::vector<Step> path;
        while (!e.done()) {
            bool fresh;
            std::array<Choices, 2>& tables = node(e, fresh);
            if (fresh) break;
            // Les deux lignes AVANT d'appliquer les choix : ils sont simultanés.
            const int a = tables[0].ucb(EXPLORE_DRAFT, rng);
            const int b = tables[1].ucb(EXPLORE_DRAFT, rng);
            path.push_back({&tables, {a, b}});         // un std::map ne déplace pas ses éléments : le pointeur reste bon
            e.choose(rules, 0, tables[0].card[a]);
            e.choose(rules, 1, tables[1].card[b]);
        }
        std::vector<int> o;
        while (!e.done()) {
            int pick[2];
            for (int s = 0; s < 2; s++) {
                e.options(rules, s, o);
                pick[s] = o[rng() % o.size()];
            }
            for (int s = 0; s < 2; s++) e.choose(rules, s, pick[s]);
        }
        const double r = quick(e);
        for (const Step& p : path) {
            (*p.tables)[0].add(p.line[0], r, 1);
            (*p.tables)[1].add(p.line[1], 1 - r, 1);   // ce que A gagne, B le perd
        }
    }

    // Des itérations depuis e, jusqu'à ce que sa situation en ait reçu `need`. Si elle en a
    // déjà assez, grâce à une partie d'avant, cela ne coûte rien.
    void grow(const State& e, int need) {
        bool fresh;
        while (node(e, fresh)[0].total < need) iterate(e);
    }

    // =========================================================================
    //  5. UN TOUR DE DRAFT
    // =========================================================================

    // Deux parties de l'IA entre les mains de e, même ouverture, couleurs échangées :
    // l'avantage d'une ouverture profite une fois à chacun. Rend le résultat moyen de A :
    // 1, 0,75, 0,5, 0,25 ou 0.
    double pair(const State& e, int iterations) {
        const uint64_t seed = rng();
        const int one = play(e.hand[0], e.hand[1], seed, 0, iterations);      // A à Noir
        const int two = play(e.hand[1], e.hand[0], seed, 1, iterations);      // A à Blanc
        return (result_for_a(one, true) + result_for_a(two, false)) / 2;
    }

    // Termine le draft x, puis juge les deux mains. À chaque tour qui reste, l'arbre
    // reçoit `need` itérations, et chaque joueur prend une carte avec `draw`. Le tirage
    // fait que deux parties de la même carte ne finissent pas toujours avec les mêmes
    // mains : une carte est jugée sur plusieurs suites possibles.
    double finish(State x, int iterations, int need) {
        while (!x.done()) {
            grow(x, need);
            bool fresh;
            const std::array<Choices, 2>& tables = node(x, fresh);
            const int a = tables[0].draw(rng);
            const int b = tables[1].draw(rng);
            x.choose(rules, 0, a);
            x.choose(rules, 1, b);
        }
        return pair(x, iterations);
    }

    // Combien de choix restent en course à la manche k (0 : la première), sur m au départ :
    // on passe de m à 8 en multipliant chaque fois par le même nombre. Avec m = 114 et 4
    // manches, ce nombre est (8 / 114)^(1/3) = 0,41 : 114, 48, 20, 8 (arrondi au-dessus).
    // S'il y a moins de 8 choix, tous restent.
    static size_t kept(size_t m, int k, int rounds) {
        const double ratio = std::min(1.0, 8 / double(m));
        return size_t(std::ceil(double(m) * std::pow(ratio, double(k) / (rounds - 1))));
    }

    // LE TOUR. Rend les deux tableaux, celui de A et celui de B ; one_draft y tire les choix.
    //   games       les parties de la première manche (deux par paire)
    //   iterations  celles de l'IA par coup, à la première manche
    //   rounds      le nombre de manches
    //   log         un résumé : « itérations:en course pour A/pour B » de chaque manche
    std::array<Choices, 2> turn(const State& e, int games, int iterations, int rounds, std::string& log) {
        tree.clear();                                  // les situations du tour précédent ne reviendront plus
        std::array<Choices, 2> choices;
        std::vector<int> o;
        for (int s = 0; s < 2; s++) {
            e.options(rules, s, o);
            choices[s].set(o);
        }
        for (int k = 0; k < rounds; k++) {
            const bool last = k == rounds - 1;
            if (k) {
                iterations *= 2;
                games = std::max(1, games / 2);
                for (Choices& c : choices) c.end_round(kept(c.card.size(), k, rounds));
            }
            log += (k ? " " : "") + std::to_string(iterations) + ':' + std::to_string(choices[0].in_race())
                 + '/' + std::to_string(choices[1].in_race());

            for (int g = 0; g < std::max(1, games / 2); g++) {         // g : le numéro de la paire
                // Une carte pour chaque joueur, les deux dans la même paire : chaque partie
                // renseigne donc sur les deux. La réserve sert à une paire sur 5 pour A, à
                // une autre pour B, jamais aux deux à la fois : une carte réessayée l'est
                // contre une carte encore en course.
                int line[2];
                State x = e;
                for (int s = 0; s < 2; s++) {
                    const bool from_reserve = g % 5 == (s ? 2 : 4) && choices[s].has_reserve();
                    line[s] = choices[s].next(from_reserve, last, EXPLORE_DRAFT, rng);
                    x.choose(rules, s, choices[s].card[line[s]]);
                }
                // La suite du draft est mieux cherchée quand les parties sont meilleures :
                // 100 itérations de l'arbre par tour à la manche 1, 800 à la manche 4.
                const double r = finish(x, iterations, 2 * iterations);
                choices[0].add(line[0], r, 2);
                choices[1].add(line[1], 1 - r, 2);
            }
        }
        return choices;
    }
};

// =============================================================================
//  6. LE PROGRAMME
// =============================================================================
//
//      final_deck_draft --n 32 --threads 32                     32 drafts, réglages complets
//      final_deck_draft --first 3 --seed 300 --out 89 --draft-games 240 --rounds 8
//                                                               l'exemple de l'en-tête
//
// Les options, avec leur valeur par défaut :
//   --n 1  --first 0  --seed 300   les drafts numéro first à first + n − 1 ; un draft ne
//                                  dépend que de la graine et de son numéro
//   --threads 1
//   --draft-games 2400             les parties de la première manche du premier tour
//   --it 50  --levels 4            les itérations de la première manche, le nombre de manches
//   --rounds 8  --play-it 20000    les ouvertures des vraies parties à la fin, et leurs
//                                  itérations par coup
//   --prices FICHIER               une ligne par carte : « carte prix »
//   --credit 30                    les crédits, ou « 15-50 » : tirés pour chaque draft
//   --cap 99                       le prix le plus haut permis, ou un intervalle
//   --out 0                        le nombre de cartes retirées au hasard, ou un intervalle
//   --cards 5                      le plus de cartes dans une main, ou un intervalle
//   --dump FICHIER                 une ligne par draft, pour les programmes de mesure
//
// --credit, --cap, --out et --cards changent les règles d'un draft à l'autre : on vérifie ainsi que
// l'IA ne convient pas seulement à un jeu de prix.
struct Range { int lo, hi; };
Range read_range(const std::string& v) {               // "30" ou "15-50"
    Range r{0, 0};
    if (std::sscanf(v.c_str(), "%d-%d", &r.lo, &r.hi) < 2) r.hi = r.lo;
    return r;
}
int draw_in(Range r, std::mt19937_64& rng) { return r.lo + int(rng() % uint64_t(r.hi - r.lo + 1)); }

struct Settings {
    long n = 1, first = 0, threads = 1;
    uint64_t seed = 300;
    int draft_games = 2400, iterations = 50, levels = 4, rounds = 8, play_iterations = ITERATIONS;
    Range credit{30, 30}, cap{99, 99}, out{0, 0}, cards{5, 5};
    std::string prices = "tmp/deck/cluster/draft_prices.tsv", dump;
};

std::map<int, int> read_prices(const std::string& file) {      // carte → prix
    std::map<int, int> p;
    if (FILE* f = std::fopen(file.c_str(), "r")) {
        for (int card, price; std::fscanf(f, "%d %d", &card, &price) == 2;) p[card] = price;
        std::fclose(f);
    }
    if (p.empty()) { std::fprintf(stderr, "aucun prix dans %s\n", file.c_str()); std::exit(1); }
    return p;
}

const char* name_of(int card) { return card == NONE ? "passer" : CARD_NAME[card]; }

// Joue le draft numéro `number`. text : ce qui sera affiché ; line : la ligne de --dump.
void one_draft(const Settings& o, const std::map<int, int>& prices, long number, std::string& text, std::string& line) {
    const uint64_t sd = o.seed * 1000003ULL + uint64_t(number);        // la graine de ce draft
    std::mt19937_64 rng(sd * 31 + 7);

    // LES RÈGLES de ce draft : le crédit, puis les cartes à vendre.
    Rules rules;
    rules.credit = draw_in(o.credit, rng);
    const int highest = draw_in(o.cap, rng);
    for (const auto& [card, price] : prices)
        if (price <= highest) { rules.price[card] = price; rules.cards.push_back(card); }
    for (int x = draw_in(o.out, rng); x > 0 && rules.cards.size() > 10; x--)            // au moins 10 cartes à vendre
        rules.cards.erase(rules.cards.begin() + long(rng() % rules.cards.size()));
    // (un nombre fixe ne tire rien au hasard : les drafts à 5 cartes restent ceux d'avant)
    rules.max_cards = o.cards.lo < o.cards.hi ? draw_in(o.cards, rng) : o.cards.lo;

    // LE DRAFT. Au tour t, la première manche a t fois moins de parties qu'au tour 1 : il
    // reste moins de crédits, donc moins de cartes à comparer.
    Search search(rules, rng());
    State e(rules);
    char b[160];
    std::string bought[2], turns;                      // les achats de A et de B, et tout le détail, pour --dump
    std::snprintf(b, sizeof b, "Draft %ld : %d crédits, %zu cartes à vendre\n", number, rules.credit, rules.cards.size());
    text += b;
    for (int t = 1; !e.done(); t++) {
        std::string log;
        const std::array<Choices, 2> tables = search.turn(e, std::max(1, o.draft_games / t), o.iterations, o.levels, log);
        const int a = tables[0].draw(search.rng);      // d'abord A, puis B : le même ordre, donc le même hasard, à chaque fois
        const int pick[2] = {a, tables[1].draw(search.rng)};
        std::snprintf(b, sizeof b, "\nTour %d (crédits : A %d, B %d). Manches, itérations:en course A/B : ", t, e.left[0], e.left[1]);
        text += b + log + '\n';
        for (int s = 0; s < 2; s++) {
            if (e.over[s]) continue;
            const Choices& c = tables[s];
            text += std::string("  ") + "AB"[s] + " choisit : " + name_of(pick[s]) + "\n";
            turns += (turns.empty() ? "" : ";") + std::string(1, "AB"[s]) + std::to_string(t) + '[' + log + ']';
            int shown = 0;
            for (int i : c.best_first()) {             // les 12 meilleures notes dans --dump, 5 à l'écran
                if (shown++ == 12) break;
                std::snprintf(b, sizeof b, " %d:%d:%.3f", c.card[i], c.games[i], c.score(i));
                turns += b;
                if (shown > 5) continue;
                std::snprintf(b, sizeof b, "      %-20s prix %2d   note %4.1f %%   %3d parties\n",
                              name_of(c.card[i]), rules.price[c.card[i]], 100 * c.score(i), c.games[i]);
                text += b;
            }
            if (pick[s] != NONE) bought[s] += (bought[s].empty() ? "" : ",") + std::to_string(pick[s]);
        }
        for (int s = 0; s < 2; s++) e.choose(rules, s, pick[s]);
    }

    // LES VRAIES PARTIES entre les deux mains, avec l'IA complète. Elles ne servent plus à
    // choisir, seulement à mesurer. Deux mains égales : 50 % par symétrie, rien à jouer.
    double points = 0;
    const int games = e.hand[0] == e.hand[1] ? 0 : 2 * o.rounds;
    for (int i = 0; i < games / 2; i++) {
        const uint64_t seed = sd * 1000 + uint64_t(i);
        points += result_for_a(play(e.hand[0], e.hand[1], seed, 0, o.play_iterations), true)
                + result_for_a(play(e.hand[1], e.hand[0], seed, 1, o.play_iterations), false);
    }
    std::snprintf(b, sizeof b, "\nVraies parties : A marque %g points sur %d\n\n", points, games);
    text += b;

    // --dump : graine, crédit, plafond, achats de A et de B, crédits restants, détail, cartes à vendre.
    std::string sold;
    for (int c : rules.cards) sold += (sold.empty() ? "" : ",") + std::to_string(c);
    line = std::to_string(sd) + '\t' + std::to_string(rules.credit) + '\t' + std::to_string(highest) + '\t' + bought[0] + '\t' + bought[1]
         + '\t' + std::to_string(e.left[0]) + '\t' + std::to_string(e.left[1]) + '\t' + turns + '\t' + sold
         + '\t' + std::to_string(rules.max_cards) + '\n';
}

int main(int argc, char** argv) {
    Settings o;
    for (int i = 1; i + 1 < argc; i += 2) {            // les options vont par deux : nom, valeur
        const std::string name = argv[i], v = argv[i + 1];
        if (name == "--n") o.n = std::stol(v);
        else if (name == "--first") o.first = std::stol(v);
        else if (name == "--seed") o.seed = std::stoull(v);
        else if (name == "--threads") o.threads = std::stol(v);
        else if (name == "--draft-games") o.draft_games = std::stoi(v);
        else if (name == "--it") o.iterations = std::stoi(v);
        else if (name == "--levels") o.levels = std::stoi(v);
        else if (name == "--rounds") o.rounds = std::stoi(v);
        else if (name == "--play-it") o.play_iterations = std::stoi(v);
        else if (name == "--prices") o.prices = v;
        else if (name == "--credit") o.credit = read_range(v);
        else if (name == "--cap") o.cap = read_range(v);
        else if (name == "--out") o.out = read_range(v);
        else if (name == "--cards") o.cards = read_range(v);
        else if (name == "--dump") o.dump = v;
        else { std::fprintf(stderr, "option inconnue : %s\n", name.c_str()); return 1; }
    }
    magic::init(); zobrist::init(); init();            // les tables du moteur, puis celles des cartes
    const std::map<int, int> prices = read_prices(o.prices);

    // Un draft entier par thread : chacun prend le prochain numéro pas encore joué.
    std::atomic<long> next{0};
    std::mutex output;
    auto work = [&] {
        for (long i; (i = next++) < o.n;) {
            std::string text, line;
            one_draft(o, prices, o.first + i, text, line);
            const std::lock_guard<std::mutex> lock(output);                  // un draft à la fois, sans mélange
            std::fputs(text.c_str(), stdout);
            std::fflush(stdout);
            if (o.dump.empty()) continue;
            if (FILE* f = std::fopen(o.dump.c_str(), "a")) { std::fputs(line.c_str(), f); std::fclose(f); }
        }
    };
    std::vector<std::thread> pool;
    for (long t = 1; t < o.threads; t++) pool.emplace_back(work);
    work();                                            // le thread principal travaille aussi
    for (std::thread& t : pool) t.join();
}
