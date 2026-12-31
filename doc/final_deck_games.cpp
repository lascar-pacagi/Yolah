// =============================================================================
//  final_deck_games.cpp — les parties qui mesurent la force des cartes, commentées.
//
//  Ce programme joue des parties entre deux mains de cartes tirées au hasard et
//  écrit une ligne par partie. C'est la première moitié de la mesure :
//
//      final_deck_games.cpp      deux mains au hasard → qui gagne ?     200 000 parties
//      final_deck_strength.py    200 000 résultats    → la force et le prix de chaque carte
//
//  Le joueur est celui de doc/final_deck_mcts.h, le même des deux côtés.
//
//  UNE PAIRE DE MAINS, DEUX PARTIES. Un exemple, avec les mains A et B :
//
//      A = Cage, Tempo                partie 1 : Noir a A, Blanc a B
//      B = Saut libre, Pont           partie 2 : Noir a B, Blanc a A   (même ouverture)
//
//  Si l'ouverture est bonne pour Noir, A en profite une fois et B une fois : cela
//  s'annule. Il ne reste que la différence entre les mains, et le hasard des
//  recherches. Ce hasard est grand sur une paire. Il s'efface sur 100 000 paires.
//
//  POURQUOI DES MAINS DE TAILLES DIFFÉRENTES (2 à 5 cartes, chacune la sienne).
//  Avec toujours 3 cartes contre 3, ajouter 100 Elo à TOUTES les cartes ne
//  changerait aucun résultat : on saurait que Cage vaut 50 de plus que Tempo, pas ce
//  que vaut Cage. Une main de 4 contre une main de 2 le dit : le 0 devient « une carte
//  qui n'apporte rien ».
//
//  REFAIRE UNE PARTIE. La paire numéro k ne dépend que de la graine et de k : son
//  ouverture, ses mains et ses recherches sont toujours les mêmes. La campagne est
//  donc coupée en 40 tâches de 2 500 paires, jouées sur des machines différentes :
//  la tâche 3 joue les paires 7 500 à 9 999. Une tâche perdue se rejoue seule.
//
//  Construit et vérifié par test/final_deck_measure_check.sh : les mêmes parties que
//  `deck decks` (tmp/deck/deck.cpp), ligne pour ligne.
//
//      final_deck_games --n 2 --it 2000                       deux paires, donc quatre parties
//      final_deck_games --n 2500 --first 7500 --ban 78,79     la tâche 3 de decks2
//
//  Plan : 1. une partie   2. les deux mains   3. une ligne par partie   4. le programme
// =============================================================================
#include "final_deck_mcts.h"
#include "magic.h"
#include "zobrist.h"
#include <atomic>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

using namespace final_deck;

// =============================================================================
//  1. UNE PARTIE
// =============================================================================
constexpr int OPENING = 4;       // les coups au hasard du début : deux de chaque camp
constexpr int LONGEST = 200;     // une sécurité : une partie est bien plus courte

struct Game {
    int diff = 0;                // les points de Noir moins ceux de Blanc
    int turns = 0;               // le nombre de tours joués après l'ouverture
    int end = 0;                 // 0 : fin normale, 1 : par un Roi, 2 : arrêtée à LONGEST
    std::string cards;           // les cartes jouées, "camp:carte@tour" séparées par des ';'
};

// salt distingue les deux parties d'une paire (0 : la première, 1 : la seconde).
Game play(Hand black, Hand white, uint64_t seed, int salt, int iterations) {
    St s;                                              // la position de départ, sans carte

    // L'OUVERTURE : 4 glissades au hasard, sans carte. Elles ne dépendent que de
    // `seed`, la même pour les deux parties de la paire.
    std::mt19937_64 rng(seed);
    Yolah::MoveList ml;
    for (int i = 0; i < OPENING; i++) {
        s.p.moves(ml);
        s.p.play(ml[rng() % ml.size()]);
    }

    // LES MAINS, données après l'ouverture. Les objectifs permanents quittent la main
    // et sont actifs aussitôt.
    deal(s, black, white);

    // LE HASARD DES RECHERCHES. Un seul générateur pour les deux joueurs : ils jouent
    // chacun leur tour, donc il avance toujours dans le même ordre. Le grand nombre
    // (2^64 / nombre d'or) ne sert qu'à donner à la seconde partie une graine
    // éloignée. Sans lui, deux mains égales joueraient deux fois exactement la même
    // partie, et la seconde n'apprendrait rien.
    std::mt19937_64 search_rng(seed * 7 + 1 + uint64_t(salt) * 0x9E3779B97F4A7C15ULL);

    Game g;
    Hist h;                                            // les états d'avant : les contres en ont besoin
    while (!terminal(s) && g.turns < LONGEST) {
        const Child c = choose(s, h, search_rng, iterations);         // LE COUP : toute l'IA est là
        if (c.card != NONE) {
            // Exemple : "0:11@17" — Noir (0) joue la carte 11, Cage, au tour 17. Un '!' à la
            // fin : le contre a été arrêté par un Blindage.
            if (!g.cards.empty()) g.cards += ';';
            g.cards += std::to_string(s.p.current_player()) + ':' + std::to_string(c.card) + '@' + std::to_string(g.turns);
            if (c.failed) g.cards += '!';
        }
        if (!c.failed) h.push_back(s);                                // un contre arrêté par un Blindage : le même tour continue
        s = c.s;                                       // l'état après l'action, déjà calculé
        g.turns++;
    }
    g.diff = final_diff(s, Yolah::BLACK);              // objectifs, Dernier mot et Roi compris
    g.end = s.hunt_won >= 0 ? 1 : terminal(s) ? 0 : 2;
    return g;
}

// =============================================================================
//  2. LES DEUX MAINS
// =============================================================================
constexpr int MIN_CARDS = 2, MAX_CARDS = 5;

// Le nombre de cartes d'une main. h & (h − 1) enlève une carte (le plus petit bit) :
// on compte combien de fois on peut le faire.
int size_of(Hand h) {
    int n = 0;
    for (; h; h &= h - 1) n++;
    return n;
}

// Une main au hasard. Une Hand est un ensemble de bits : tirer deux fois la même carte
// ne change rien au nombre de bits, et la boucle continue jusqu'à avoir k cartes
// DIFFÉRENTES. Une carte de `ban` (retirée du jeu) n'ajoute rien non plus : une autre
// est tirée à sa place. Une main où aucune carte retirée n'est tirée ne change donc
// pas : les campagnes decks (sans `ban`) et decks2 (avec) se comparent.
Hand draw_hand(std::mt19937_64& rng, Hand ban) {
    const int k = MIN_CARDS + int(rng() % uint64_t(MAX_CARDS - MIN_CARDS + 1));
    Hand h = 0;
    while (size_of(h) < k) h |= hbit(int(1 + rng() % (NB_CARDS - 1))) & ~ban;    // une carte de 1 à 115
    return h;
}

// =============================================================================
//  3. UNE LIGNE PAR PARTIE
// =============================================================================
//
// Neuf colonnes séparées par des tabulations. Le résultat et l'écart sont toujours
// donnés POUR LA MAIN A, qu'elle soit à Noir (B, « black ») ou à Blanc (W) :
//
//  graine    main A      main B  A est résultat  écart  fin  tours  cartes jouées
//  77007731  96,106,114  36,63   B     1.0       3      0    55     1:36@13;0:114@32;0:96@44
//  77007731  96,106,114  36,63   W     0.0       -2     0    53     1:114@17;0:36@18;1:96@25
//
// La première se lit : A était à Noir et a gagné de 3 points en 55 tours. Blanc a joué
// Cloison (36) au tour 13, Noir Percée (114) au tour 32 et Échange (96) au tour 44. Son
// Blindage (106) n'apparaît pas : il ne se joue pas. Dans la seconde, avec les
// mêmes mains, A était à Blanc et a perdu de 2 points.
//
// Les deux lignes d'une paire se suivent toujours : le calcul des intervalles compte
// dessus (final_deck_strength.py, `fit`).
std::string cards_of(Hand h) {
    std::string r;
    for (; h; h &= h - 1) r += (r.empty() ? "" : ",") + std::to_string(hctz(h));    // hctz : la plus petite carte
    return r;
}

std::string line(uint64_t seed, Hand a, Hand b, bool a_is_black, const Game& g) {
    const int diff = a_is_black ? g.diff : -g.diff;    // g.diff est compté pour Noir
    const char* result = diff > 0 ? "1.0" : diff == 0 ? "0.5" : "0.0";
    return std::to_string(seed) + '\t' + cards_of(a) + '\t' + cards_of(b) + '\t' + (a_is_black ? 'B' : 'W') + '\t' + result
         + '\t' + std::to_string(diff) + '\t' + std::to_string(g.end) + '\t' + std::to_string(g.turns)
         + '\t' + (g.cards.empty() ? "-" : g.cards) + '\n';
}

// =============================================================================
//  4. LE PROGRAMME
// =============================================================================
int main(int argc, char** argv) {
    long n = 2, first = 0, threads = 1;                // n paires, à partir du numéro first
    int iterations = ITERATIONS;
    uint64_t seed = 77;                                // celle des campagnes decks et decks2
    Hand ban = 0;                                      // les cartes retirées du jeu
    for (int i = 1; i + 1 < argc; i += 2) {            // les options vont par deux : nom, valeur
        const std::string name = argv[i], value = argv[i + 1];
        if (name == "--n") n = std::stol(value);
        else if (name == "--first") first = std::stol(value);
        else if (name == "--it") iterations = std::stoi(value);
        else if (name == "--seed") seed = std::stoull(value);
        else if (name == "--threads") threads = std::stol(value);
        else if (name == "--ban") {                    // "78,79"
            std::stringstream list(value);
            for (std::string c; std::getline(list, c, ',');) ban |= hbit(std::stoi(c));
        }
        else { fprintf(stderr, "option inconnue : %s\n", name.c_str()); return 1; }
    }
    magic::init(); zobrist::init(); init();            // les tables du moteur, puis celles des cartes

    // Chaque thread prend le prochain numéro de paire pas encore joué, jusqu'au
    // dernier : un thread retenu par une longue partie n'en bloque aucun autre. Les
    // paires ne partagent rien, donc le nombre de threads ne change aucun résultat,
    // seulement l'ordre des paires dans le fichier.
    std::atomic<long> next{0};
    std::mutex output;
    auto work = [&] {
        for (long i; (i = next++) < n;) {
            const uint64_t sd = seed * 1000003ULL + uint64_t(first + i);     // la graine de la paire numéro first + i
            std::mt19937_64 rng(sd * 31 + 7);          // pour les mains : un autre hasard que celui de l'ouverture
            const Hand a = draw_hand(rng, ban), b = draw_hand(rng, ban);
            const Game one = play(a, b, sd, 0, iterations);                  // A à Noir
            const Game two = play(b, a, sd, 1, iterations);                  // A à Blanc
            const std::string both = line(sd, a, b, true, one) + line(sd, a, b, false, two);
            const std::lock_guard<std::mutex> lock(output);                  // les deux lignes ensemble, sans mélange
            fputs(both.c_str(), stdout);
            fflush(stdout);                            // une tâche arrêtée garde ce qu'elle a déjà joué
        }
    };
    std::vector<std::thread> pool;
    for (long t = 1; t < threads; t++) pool.emplace_back(work);
    work();                                            // le thread principal travaille aussi
    for (std::thread& t : pool) t.join();
}
