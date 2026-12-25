#ifndef FINAL_POINTS_H
#define FINAL_POINTS_H

// =============================================================================
//  FINAL_POINTS — Version épurée et commentée du solveur exact des POINTS
// =============================================================================
//
//  À QUOI SERT CE FICHIER
//  ----------------------
//  Quand un puzzle de l'application se joue aux points (« gagner », « gagner de
//  N », « au moins l'égalité »), c'est ce solveur qui répond depuis le
//  12 décembre 2026 : au bouton « Vérifier » de l'éditeur, à l'« Indice » du
//  joueur et à l'adversaire « Solveur exact ». Il prouve la même chose que les
//  solveurs de doc/final_solver.h et doc/final_ybwc.h, mais sur un état RÉDUIT :
//  beaucoup de positions que ces deux-là cherchent une par une n'en font plus
//  qu'une ici. Sur le puzzle pascal_15 (32 cases libres, 8 threads), le verdict
//  demandait de 470 à 600 secondes ; il en demande 0,9.
//
//  À LIRE AVANT : doc/final_solver.h (le score « restant », l'alpha-bêta
//  fail-soft, la fenêtre, pourquoi pas de règle du passe) et le début de
//  doc/final_retro.h (les régions privées et leur valeur). Ce fichier explique
//  ce qui est NOUVEAU :
//    1. le CRÉDIT de coups : les régions privées quittent le plateau ;
//    2. la CLÉ canonique : 16 symétries, et rien d'inutile dedans ;
//    3. la TABLE par paires d'entrées ;
//    4. l'ORDRE des coups, qui regarde les deux camps ;
//    5. les COUPS GARANTIS, une borne plus serrée ;
//    6. le VERDICT d'un puzzle par des questions à une seule réponse.
//
//  Le vrai code est dans player/points_solver.{h,cpp} (classe PointsSolver).
//  EndgameSolver lui confie toute la recherche quand l'objectif est Points, que
//  les régions sont activées et que la règle du passe ne l'est pas (option
//  `reduced`) : c'est le cas de l'application. Les autres objectifs des puzzles
//  (cibles, rois) restent dans EndgameSolver.
//
//  Ce que cette copie ne reprend pas : le partage de la recherche entre
//  plusieurs threads. Il est le même que dans doc/final_ybwc.h (« young
//  brothers wait », table sans verrou), et le vrai solveur à UN thread visite
//  EXACTEMENT les mêmes nœuds que celui-ci, dans le même ordre (voir
//  VÉRIFICATION).
//
//  ---------------------------------------------------------------------------
//  1. LE CRÉDIT DE COUPS
//  ---------------------------------------------------------------------------
//  Une région de cases libres que les pièces d'UN SEUL camp touchent est privée
//  pour toujours : l'adversaire ne pourra jamais y entrer. Le camp qui la
//  possède y jouera un nombre de coups connu d'avance (sa VALEUR, calculée par
//  solo::Solver), quand il voudra. C'est une réserve de coups.
//
//  Soit R la réserve du camp au trait et R' celle de l'adversaire. Deux idées :
//
//    • On n'a pas besoin de savoir OÙ sont ces coups, seulement COMBIEN il y en
//      a : les régions privées quittent donc le plateau.
//    • On n'a pas besoin de R et R', seulement de leur différence, le CRÉDIT :
//
//          crédit = R − R'     (vu du camp au trait)
//
//      Pourquoi : si je joue un coup de ma réserve (+1 pour moi), l'adversaire
//      peut répondre par un coup de la sienne (+1 pour lui). On retrouve la même
//      position disputée, le même camp au trait, le même écart : l'échange n'a
//      rien changé. Des réserves égales s'annulent.
//
//  Un état de la recherche est donc : (mes pièces, ses pièces, les cases libres
//  DISPUTÉES, le crédit). Exemple, Noir au trait :
//
//      réserves : Noir 5 coups, Blanc 3 coups      →  crédit = +2
//
//      les deux camps se disputent encore 9 cases  →  on ne cherche que
//                                                     là-dedans
//
//  Le camp dont le crédit est positif a un coup de plus que les autres :
//  « dépenser un coup de réserve », le TEMPO. Il gagne 1 point, le plateau ne
//  bouge pas, et c'est à l'adversaire de jouer :
//
//      restant(état) = max de   1 − restant(après le coup m)      pour chaque coup m du plateau
//                          et   1 − restant(même plateau,         si crédit > 0
//                                           l'autre au trait,
//                                           crédit − 1)
//
//  À quoi sert un tempo ? À attendre : quand le camp qui doit jouer dans la zone
//  disputée y abîme sa position, il vaut mieux faire jouer l'autre d'abord. Si
//  le crédit est négatif ou nul, il n'y a pas de tempo : l'adversaire
//  répondrait par l'un des siens, et on en serait au même point.
//
//  Une fois qu'il n'y a plus de case disputée, il ne reste que les réserves : la
//  valeur est le crédit, sans chercher plus loin.
//
//      restant(aucune case disputée) = crédit
//
//  Plus personne ne passe dans cette recherche : une région disputée touche une
//  pièce de chaque camp, donc chacun y a un coup ; et un camp qui ne touche
//  aucune région disputée n'a plus que des réserves (ou rien), ce qui est le cas
//  précédent.
//
//  ---------------------------------------------------------------------------
//  2. LA CLÉ CANONIQUE
//  ---------------------------------------------------------------------------
//  La table retient les positions déjà résolues. Plus deux positions
//  « semblables » ont la même clé, moins on cherche. Trois simplifications :
//
//    • Les pièces MORTES (sans case libre voisine) ne joueront plus jamais :
//      elles sortent de la clé, comme les cases libres que personne
//      n'atteint. Pour la suite, elles ne valent pas mieux qu'un trou.
//    • Les 8 SYMÉTRIES du plateau (rotations et miroirs) : on calcule la clé des
//      8 images et on garde la plus petite. Deux positions images l'une de
//      l'autre ont donc la même.
//    • Pas de COULEUR : l'état dit « mes pièces » et « ses pièces », pas
//      « noires » et « blanches ». Une position et la même aux couleurs
//      échangées ont le même restant, donc la même clé.
//
//  8 symétries × 2 couleurs = 16 positions pour une seule entrée. (Le solveur de
//  Bébé Yolah, doc/final_baby.h, n'a pas droit à l'échange des couleurs : il
//  cherche qui est bloqué le premier, et là Noir et Blanc ne sont pas
//  équivalents.)
//
//  Un coup rangé dans la table est écrit dans le repère de l'image choisie : on
//  le tourne pour l'écrire (sym_sq), on le tourne dans l'autre sens pour le lire
//  (unsym_sq).
//
//  ---------------------------------------------------------------------------
//  3. LA TABLE PAR PAIRES
//  ---------------------------------------------------------------------------
//  Une clé désigne une PAIRE d'entrées voisines :
//
//      entrée 0 : la position qui a coûté le plus de nœuds à prouver
//      entrée 1 : la dernière arrivée
//
//  Avec une seule entrée par case, une petite position prouvée en 3 nœuds
//  chasserait une preuve de 10 millions de nœuds. Ici, elle va dans l'entrée 1
//  et la grosse preuve reste. Quand une position plus chère que l'entrée 0
//  arrive, elle prend sa place et l'ancienne descend dans l'entrée 1.
//
//  La table est gardée d'une recherche à la suivante : le verdict d'un puzzle,
//  ses coups clés et la mesure de sa difficulté posent des centaines de
//  questions sur des positions voisines, et chacune profite des précédentes.
//
//  ---------------------------------------------------------------------------
//  4. L'ORDRE DES COUPS
//  ---------------------------------------------------------------------------
//  D'abord le coup de la table, seul (il coupe souvent). Sinon, ou ensuite, les
//  autres triés par la note la plus PETITE de :
//
//      2 × (coups de l'adversaire après m) − (nos coups après m)
//
//  Un bon coup gêne l'adversaire et nous laisse de la place ; gêner compte
//  double. Exemple : m1 laisse 6 coups à l'adversaire et 10 à nous (note 2),
//  m2 lui en laisse 5 et nous en laisse 3 (note 7) : m1 passe d'abord. À note
//  égale, le coup qui a le plus souvent coupé ailleurs (l'historique). Le tempo,
//  s'il existe, vient en dernier.
//
//  ---------------------------------------------------------------------------
//  5. LES COUPS GARANTIS
//  ---------------------------------------------------------------------------
//  Borne simple : avec nf cases disputées, le restant est entre crédit − nf (il
//  les prend toutes) et crédit + nf (nous les prenons toutes). C'est très large.
//  Or l'adversaire jouera sûrement quelques coups, quoi que nous fassions. S'il
//  en a g garantis, nous n'aurons au plus que nf − g cases, et :
//
//      restant ≤ crédit + (nf − g) − g = crédit + nf − 2g
//
//  et de même, avec g coups garantis pour nous, restant ≥ crédit − nf + 2g.
//  Le calcul de g est dans guaranteed_moves (final_points.cpp). Il n'est fait
//  que près de la fenêtre, quand il a une chance de couper.
//
//  ---------------------------------------------------------------------------
//  6. LE VERDICT D'UN PUZZLE
//  ---------------------------------------------------------------------------
//  La question la moins chère est celle qui n'a que deux réponses : « le
//  résultat est-il ≥ t ? ». C'est une recherche à FENÊTRE NULLE ]t − 1, t[ : il
//  n'y a aucun entier entre les deux, donc toute valeur trouvée coupe d'un côté
//  ou de l'autre. verify() en pose une d'abord (« l'objectif est-il
//  atteint ? ») et, seulement si un puzzle « gagner » est impossible, une
//  seconde (« au moins le nul ? ») pour dire si la meilleure défense gagne ou
//  annule. Les coups clés sont ensuite prouvés l'un après l'autre avec le MÊME
//  solveur : sa table contient déjà presque tout.
//
//  ---------------------------------------------------------------------------
//  VÉRIFICATION
//  ---------------------------------------------------------------------------
//  test/final_points_check.cpp (construit par test/final_points_check.sh) tire
//  des positions au hasard, souvent avec des régions privées, et compare :
//    • ce solveur à PointsSolver à un thread : mêmes valeurs, mêmes coups, MÊME
//      NOMBRE DE NŒUDS, y compris quand le même solveur enchaîne plusieurs
//      questions ;
//    • ce solveur à un négamax brut sur le vrai jeu (sans crédit, ni table, ni
//      bornes) : mêmes valeurs, et un coup qui atteint bien la valeur ;
//    • verify() au négamax brut (verdict, nul ou perte, coups clés).
//  Toute modification de ce code doit être revérifiée ainsi.
// =============================================================================

#include "game.h"
#include "solo_region.h"
#include <atomic>
#include <cstdint>
#include <vector>

namespace final_points {

class Solver {
public:
    struct Result {
        int  value = 0;             // le RESTANT pour le camp au trait (hors de la fenêtre : une borne)
        Move move = Move::none();   // un coup qui atteint `value` (si demandé, et si le camp peut jouer)
        bool complete = false;      // faux : arrêté par `stop`, le reste ne vaut rien
        uint64_t nodes = 0;         // nœuds visités
    };

    // tt_bits : la table a 2^tt_bits entrées, rangées par paires.
    explicit Solver(int tt_bits = 23);

    // Le restant de `y` pour son camp au trait, dans la fenêtre ]alpha, beta[
    // (−127, 127 : la valeur exacte). want_move : chercher aussi un coup qui
    // l'atteint ; sans lui, la réponse seule, moins chère. stop : drapeau levé par
    // un autre thread pour arrêter (peut être nul).
    Result solve(const Yolah& y, int alpha, int beta, bool want_move, const std::atomic_bool* stop = nullptr);

private:
    // Un état réduit (section 1).
    struct State {
        uint64_t mine, theirs;   // les pièces du camp au trait, celles de l'adversaire
        uint64_t free;           // les cases libres
        int credit;              // la réserve du camp au trait − celle de l'adversaire
    };
    // Une entrée de la table (section 3). Dans le vrai solveur, elle tient en deux
    // mots de 64 bits, lisibles sans verrou par plusieurs threads (doc/final_ybwc.h,
    // section 2) ; le contenu est le même.
    struct Entry {
        uint64_t key = 0;
        int8_t   lower = -127, upper = 127;   // le restant est dans [lower, upper]
        Move     move = Move::none();         // le meilleur coup, dans le repère de la clé
        uint32_t work = 0;                    // les nœuds de la recherche qui l'a écrite
        bool     valid = false;               // faux : entrée vide
    };

    // En dessous de ce nombre de cases d'écart avec la fenêtre, on calcule les coups garantis.
    static constexpr int GUARANTEED_MARGIN = 8;

    std::vector<Entry> table;
    uint64_t mask = 0;                  // clé & mask : la première entrée de la paire (toujours paire)
    solo::Solver solo;                  // la valeur des régions privées, gardée en mémoire
    uint32_t hist[64][64] = {};         // l'historique : les coupures de chaque coup (départ, arrivée)
    uint64_t nb_nodes = 0;
    const std::atomic_bool* stop = nullptr;
    bool aborted = false;               // la recherche a été arrêtée : ses valeurs ne valent rien

    bool stopped();
    bool reduce(State& s);
    static uint64_t make_key(const State& s, int& sym_used);
    const Entry* probe(uint64_t key) const;
    void store(uint64_t key, int alpha, int beta, int value, Move move, int sym, uint64_t work);
    void sort_moves(const State& s, Move* moves, int first, int n) const;
    int  search(State s, int alpha, int beta);
};

// ── Le verdict d'un puzzle aux points (section 6) ───────────────────────────
enum class Verdict { Feasible, Impossible, Unknown };

struct Check {
    Verdict verdict = Verdict::Unknown;
    bool draw = false;              // Impossible, objectif « gagner » : la meilleure défense obtient le nul
    bool keys_counted = false;      // faisable, le joueur a le trait, tous ses coups prouvés
    std::vector<Move> keys;         // ses coups clés (si keys_counted)
    int  nb_moves = 0;              // ses coups légaux (si keys_counted)
};

// Au-delà de ce nombre de cases libres, l'éditeur ne tente pas de preuve.
constexpr int MAX_FREE = 44;

// `start` : la position, bonus compris dans les scores ; `human` : le camp du
// joueur ; `margin` : gagner de `margin` ou plus (1 : gagner ; 0 : au moins le nul).
Check verify(const Yolah& start, uint8_t human, int margin, const std::atomic_bool* stop = nullptr);

}  // namespace final_points

#endif
