#ifndef FINAL_SOLVER_PLAYER_H
#define FINAL_SOLVER_PLAYER_H

// =============================================================================
//  FINAL_SOLVER_PLAYER — Version épurée et commentée de l'adversaire « Solveur exact »
// =============================================================================
//
//  À QUOI SERT CE FICHIER
//  ----------------------
//  Dans un puzzle, l'adversaire du joueur peut être le « Solveur exact ». Les quatre
//  autres copies (final_solver, final_ybwc, final_goals, final_points) expliquent
//  comment on PROUVE la valeur d'une position. Ce fichier (avec
//  doc/final_solver_player.cpp) explique ce qu'un JOUEUR en fait : quel coup jouer.
//
//  Ce n'est pas la même question. Le solveur répond « ce coup garde la meilleure
//  valeur ». Mais souvent plusieurs coups la gardent, et dans une position perdue ils
//  la gardent souvent TOUS : contre un jeu parfait, perdu, c'est perdu. Or le
//  joueur en face ne joue pas parfaitement. Il faut donc choisir, parmi les coups
//  égaux, celui qui lui rend la vie la plus difficile. C'est le cœur du fichier.
//
//  À LIRE AVANT : doc/final_solver.h (la valeur exacte), et pour les puzzles à cibles
//  et à rois doc/final_goals.h (les murs, l'état que le plateau ne dit pas). Pour les
//  points, doc/final_points.h.
//
//  Le vrai code est dans player/solver_player.{h,cpp} (classe SolverPlayer). Son
//  réglage est dans config/solver_player.cfg ; l'application y remplace le temps, et y
//  ajoute l'objectif et les cibles du puzzle. Ce que cette copie change :
//    • les réglages arrivent dans une structure (Config) et non en JSON ;
//    • la preuve se fait avec les deux solveurs commentés, final_points et
//      final_goals, à UN thread. Le vrai joueur passe par EndgameSolver, à 8 threads
//      au plus (doc/final_ybwc.h) : les valeurs sont les mêmes, elles viennent plus vite ;
//    • elle passe toujours par les règles des murs (Walls), même quand il n'y en a pas :
//      les coups sont alors ceux du jeu normal, dans le même ordre ;
//    • les pièces clés s'appellent ici des rois, comme dans doc/final_goals.h
//      (keys_guess est devenu kings_guess).
//
//  ---------------------------------------------------------------------------
//  VUE D'ENSEMBLE : COMMENT UN COUP EST CHOISI
//  ---------------------------------------------------------------------------
//
//      play(position)
//        │
//        ├─ un seul coup légal ? ─────────────────────► on le joue
//        │
//        ├─ 36 cases libres au plus ?
//        │     oui : LA PREUVE, sous l'œil d'un chien de garde (le temps par coup)
//        │       │
//        │       │   exact()      la valeur exacte V de la position, et un coup qui l'atteint
//        │       │   hardest()    parmi TOUS les coups qui atteignent V, le plus gênant
//        │       │                  ├─ move_value()   la valeur d'un coup
//        │       │                  └─ loss_delay()   rois, position perdue : combien de
//        │       │                                    demi-coups ce coup fait-il durer ?
//        │       └─ V prouvée ? ──────────────────────► on joue le coup choisi
//        │
//        │     non, ou pas fini à temps : SANS PREUVE
//        │
//        ├─ arrêté de l'extérieur (partie quittée) ? ──► le premier coup légal
//        ├─ des rois ? ───────────────────────────────► kings_guess(), deux demi-coups
//        ├─ des cibles, et on peut en prendre une ? ───► on la prend
//        ├─ un joueur de secours ? ───────────────────► son coup, s'il est légal ici ;
//        │                                              sinon le coup légal qui nous
//        │                                              laisse le plus de mobilité
//        └─ rien de tout cela ────────────────────────► le premier coup légal
//
//  Le joueur de secours (`fallback`) est n'importe quel autre joueur du projet ; dans
//  l'application, c'est l'IA minimax. Il sert surtout au début des grands puzzles :
//  au-delà de 36 cases libres, on n'essaie même pas la preuve.
//
//  ---------------------------------------------------------------------------
//  1. POURQUOI LA VALEUR EXACTE, ET PAS « GAGNÉ OU PERDU »
//  ---------------------------------------------------------------------------
//  Pour vérifier un puzzle, une question à deux réponses suffit (« l'objectif est-il
//  atteint ? »). L'adversaire, lui, demande la valeur EXACTE : l'écart final avec le
//  meilleur jeu des deux côtés, vu de lui.
//
//  La raison : le puzzle peut dire « gagner de 3 ». L'adversaire ne connaît pas ce 3, et
//  n'en a pas besoin. S'il joue toujours pour le meilleur écart final possible, il
//  empêche « gagner de N » pour tous les N qu'on peut empêcher. Exemple : avec le
//  meilleur jeu, l'écart final est −2 pour lui. Alors « gagner de 1 » et « gagner de 2 »
//  sont faisables quoi qu'il fasse, « gagner de 3 » ne l'est pas, et en gardant −2 il
//  tient la seule promesse qu'il peut tenir.
//
//  ---------------------------------------------------------------------------
//  2. PARMI LES COUPS ÉGAUX, LE PLUS GÊNANT (hardest)
//  ---------------------------------------------------------------------------
//  Pour chaque coup m qui garde la meilleure valeur, on regarde les réponses du joueur
//  d'en face. Une réponse est BONNE si elle garde, pour lui, sa meilleure valeur ; les
//  autres sont des erreurs. Plus la PART d'erreurs est grande, plus il risque d'en
//  commettre une. On classe donc les coups par trois critères, dans cet ordre :
//
//    1. la plus grande part d'erreurs : erreurs / réponses ;
//    2. à égalité, un coup qui prend une cible maintenant ;
//    3. à égalité, le plus de mobilité : nos coups possibles − les siens.
//
//  Les trois tiennent dans une seule note, la plus grande gagne :
//
//      note = 10 000 000 × erreurs / réponses + 1 000 × (cible prise) + (nos coups − les siens)
//
//  Une position a au plus 75 coups : le troisième terme reste entre −75 et 75, et le
//  second vaut 0 ou 1 000. Deux parts différentes sont distantes d'au moins 1 / (75 × 74),
//  soit 1 800 dans cette note. Aucun critère ne peut donc renverser celui d'avant.
//
//  Un exemple réel. Blanc (B) est le solveur, au trait ; Noir (N) est le joueur, qui mène
//  25 à 24. « . » est une case libre, « # » un trou.
//
//      8  # # # # # # . #
//      7  # N # # . # N B        Valeur exacte pour Blanc : −3. Il perdra de 3 points
//      6  . # # # # # # .        contre un jeu parfait.
//      5  # # # # # # # .
//      4  # # B # # # # B        Il a 5 coups. h7-h5 vaut −4 : écarté. Les 4 autres
//      3  B # # N # # # #        valent −3.
//      2  # # # . # # # #
//      1  # # # . # # N #
//         a b c d e f g h
//
//      coup de     erreurs de Noir                          nos coups    note
//      Blanc       (les réponses qui perdent son +3)        − les siens
//      h4-h5       0 sur 5 : il ne peut pas se tromper      3 − 5 = −2          −2
//      h7-h6       0 sur 4 : pareil                         2 − 4 = −2          −2
//      h4-h6       3 sur 4 : seul g7-g8 est bon             2 − 4 = −2   7 499 998  ◄ joué
//      h7-g8       3 sur 4 : seul g7-h6 est bon             2 − 4 = −2   7 499 998
//
//  Pourquoi cette différence ? Tout se joue dans le coin, entre la pièce noire g7 et la
//  pièce blanche h7, qui ont besoin des mêmes cases, g8 et h6 :
//
//      avant                après h4-h5            après h4-h6
//         f g h                f g h                 f g h
//      8  # . #             8  # . #              8  # . #
//      7  # N B             7  # N B              7  # N B
//      6  # # .             6  # # .              6  # # B
//      5  # # .             5  # # B              5  # # .
//      4  # # B             4  # # #              4  # # #
//                           deux cases, g8 et     une seule case, g8 : le
//                           h6 : si Blanc en      premier qui y va bloque
//                           prend une, Noir a     l'autre
//                           l'autre
//
//  Après h4-h5, Noir peut jouer ailleurs, il aura toujours sa case : aucune erreur possible.
//  Après h4-h6, c'est une course, et c'est à Noir de jouer. Comptons les coups qui restent :
//
//      Noir joue                     Noir                       Blanc           écart final
//      g7-g8 tout de suite           g7 1 + b7 1 + d3 2 = 4     h6 1 = 1        29 − 26 = +3
//      autre chose, puis h7-g8       b7 1 + d3 2 = 3            h6 1 + h7 1 = 2 28 − 27 = +1
//
//  (Blanc part de 25 : ses 24 points et le coup h4-h6.) Si le puzzle demande « gagner de
//  2 », un seul coup de Noir le garde. Contre un jeu parfait, les quatre coups de Blanc se
//  valent ; contre un humain, h4-h6 et h7-g8 valent bien mieux. Entre ces deux-là, les
//  notes sont égales : le premier de la liste des coups est joué.
//
//  Pourquoi la part d'erreurs, et pas simplement le moins de bonnes réponses ? À cause des
//  coups forcés. Prenons deux coups égaux :
//
//                   bonnes réponses     erreurs       part
//      coup A       1 sur 1             0             0 %      la réponse est forcée
//      coup B       2 sur 15            13            87 %
//
//  A laisse moins de bonnes réponses que B, mais il ne tend aucun piège. C'est B qu'il
//  faut jouer, et c'est ce que dit la part.
//
//  Un coup qui finit la partie ne laisse aucune réponse. S'il gagne (la dernière cible, un
//  roi enfermé), il est joué tout de suite. Sinon sa part est 0 : plus d'erreur possible.
//
//  Ce que coûte ce choix : une preuve par coup, puis une par réponse de chaque coup
//  gardé, soit souvent plusieurs centaines. Mais elles viennent juste après la grande
//  preuve, avec la même table : presque tout y est déjà.
//
//  ---------------------------------------------------------------------------
//  3. LES ROIS, QUAND C'EST PERDU : TENIR LE PLUS LONGTEMPS (loss_delay)
//  ---------------------------------------------------------------------------
//  Avec des rois, la valeur n'est que +1, 0 ou −1 : dans une position perdue, tous les
//  coups valent −1, même celui qui enferme NOTRE propre roi et finit la partie. La note
//  ci-dessus ne suffit pas : si aucun coup ne laisse d'erreur possible, toutes les parts
//  valent 0, et la mobilité pourrait choisir ce coup-là. L'adversaire se ferait perdre
//  tout seul.
//
//  On garde donc d'abord les coups qui font durer la partie le plus longtemps. Le
//  solveur ne sait pas compter une durée, seulement répondre gagné, nul ou perdu. Mais
//  les puzzles à rois ont une LIMITE de demi-coups, et l'on peut s'en servir comme
//  d'une règle graduée. Après notre coup m, on demande : « avec une limite de L
//  demi-coups, l'adversaire gagne-t-il encore ? »
//
//      L trop petit : nos rois ont tenu jusqu'à la limite → il ne gagne pas (non)
//      L assez grand : il a eu le temps de les enfermer    → il gagne (oui)
//
//      L        1    2    3    4    5    6    7    8
//      réponse  non  non  non  non  oui  oui  oui  oui
//                                   ▲
//                                   le délai de m : 5 demi-coups
//
//  Une fois « oui », c'est « oui » pour tous les L plus grands : on cherche la
//  frontière par DICHOTOMIE, en coupant l'intervalle en deux à chaque question. Ici :
//  L = 4 (non, donc le délai est dans 5..8), L = 6 (oui, 5..6), L = 5 (oui, 5..5) :
//  3 questions au lieu de 8.
//
//  Les coups au plus long délai sont ensuite départagés par la note de la section 2.
//
//  ---------------------------------------------------------------------------
//  4. SANS PREUVE, AVEC DES ROIS (kings_guess)
//  ---------------------------------------------------------------------------
//  Le joueur de secours joue aux points : il ne sait rien des rois, son coup n'aurait
//  aucun sens. On regarde donc nous-mêmes, à deux demi-coups : notre coup, puis la
//  pire réponse. La PLACE d'un camp est le nombre de cases libres autour de son roi le
//  plus menacé (0 à 8 ; un camp sans roi compte 8, il ne craint rien) :
//
//      valeur = place de nos rois − place des siens     (après notre coup et sa réponse)
//
//  Un coup ou une réponse qui finit la partie passe avant tout le reste : ±1 000.
//
//  ---------------------------------------------------------------------------
//  5. LE TEMPS, ET LES DEUX DRAPEAUX D'ARRÊT
//  ---------------------------------------------------------------------------
//  Une preuve dure de quelques microsecondes à des heures, sans qu'on puisse le savoir
//  avant. Un second thread, le CHIEN DE GARDE, dort pendant le temps accordé ; s'il se
//  réveille avant qu'on l'ait prévenu de la fin, il lève le drapeau d'arrêt, que le
//  solveur lit à chaque nœud.
//
//      thread du joueur :  exact ──────────► hardest ──────► done = true, notify
//      chien de garde   :  dort … (temps par coup) …  ┐
//                                                     ├─ réveillé par notify : rien à faire
//                                                     └─ temps écoulé : stop_proof = true
//
//  Trois cas quand le temps manque :
//    • pendant exact() : pas de valeur, donc pas de preuve ; on passe à la suite de
//      play() (rois, cible, joueur de secours) ;
//    • pendant hardest() : la valeur V est prouvée, seul le choix entre coups égaux est
//      incomplet ; on joue le coup trouvé par exact(), qui est bon ;
//    • pendant loss_delay() : on joue un coup qui ne finit pas la partie.
//
//  Deux drapeaux et pas un seul : `stop_proof` arrête la preuve, qu'il soit levé par le
//  chien de garde ou de l'extérieur ; `stop_asked` dit que l'arrêt vient de l'extérieur
//  (la partie est quittée). Dans ce second cas, inutile de faire réfléchir le joueur de
//  secours : personne n'attend plus le coup.
//
//  ---------------------------------------------------------------------------
//  VÉRIFICATION
//  ---------------------------------------------------------------------------
//  test/final_solver_player_check.cpp (construit par
//  test/final_solver_player_check.sh) tire des positions au hasard pour les cinq
//  objectifs, avec et sans murs, numéros, rois et limite, et compare :
//    • ce joueur au vrai SolverPlayer : le MÊME COUP et le même message `info`, avec la
//      preuve, et sans elle (0 case libre autorisée), avec et sans joueur de secours ;
//      les mêmes joueurs enchaînent plusieurs coups (leur table est gardée) ;
//    • le coup à un négamax brut : il atteint bien la meilleure valeur, et aucun coup
//      égal n'a une meilleure note ;
//    • les délais des rois à un calcul brut de la durée.
//  Toute modification de ce code doit être revérifiée ainsi.
// =============================================================================

#include "final_goals.h"
#include "final_points.h"
#include "game.h"
#include "player.h"
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace final_solver_player {

// Les murs, les rois et l'état viennent de doc/final_goals.h.
using final_goals::Kings;
using final_goals::State;
using final_goals::Walls;

// Les cinq objectifs : les points, et les quatre de doc/final_goals.h.
enum class Goal { Points, Collect, First, All, Kings };

struct Config {
    uint64_t microseconds = 5'000'000;   // le temps par coup, preuve et choix compris
    int max_free = 36;                   // au-delà de ce nombre de cases libres : pas de preuve
    int tt_bits = 22;                    // la table du solveur a 2^tt_bits entrées
    Goal goal = Goal::Points;
    Walls walls;                         // Collect, First, All : les cibles et leurs murs
    std::shared_ptr<Player> fallback;    // le joueur de secours (peut être nul)
};

class SolverPlayer {
public:
    explicit SolverPlayer(const Config& config);

    // Ce que le plateau ne dit pas, donné par la partie avant chaque play() : All, les
    // camps qui ne peuvent plus prendre toutes leurs cibles ; Kings, où sont les rois et
    // les demi-coups qui restent.
    void set_state(const State& s) { state = s; }

    // Le coup à jouer dans y (Move::none() : il faut passer).
    Move play(const Yolah& y);

    // Appelée d'un AUTRE thread (la partie est quittée) : que play() rende un coup vite.
    void request_stop();

    // D'où vient le dernier coup (affiché par l'application).
    const std::string& info() const { return last; }

private:
    // La réponse d'un solveur : la valeur finale pour le camp au trait, un coup qui
    // l'atteint ; complete faux : arrêté, le reste ne vaut rien.
    struct Answer {
        int  value = 0;
        Move move = Move::none();
        bool complete = false;
    };

    Config config;
    // Un seul des deux sert, selon l'objectif. Il vit aussi longtemps que le joueur : sa
    // table reste pleine d'un coup à l'autre, et le coup suivant va bien plus vite.
    std::unique_ptr<final_points::Solver> points;
    std::unique_ptr<final_goals::Solver>  goals;
    State state;
    std::atomic_bool stop_proof{false};  // arrête la preuve : le temps, ou request_stop
    std::atomic_bool stop_asked{false};  // request_stop : pas de joueur de secours ensuite
    std::string last;

    bool   hits(Move m) const;
    Answer exact(const Yolah& y, const State& s);
    State  after(const Yolah& y, const State& s, Move m) const;
    bool   ends(const Yolah& y, const State& s, Move m, int& value) const;
    int    move_value(const Yolah& y, const State& s, Move m, bool& ok);
    int    loss_delay(const Yolah& y, Move m, bool& ok);
    int    mobility(const Yolah& y, int side) const;
    Move   hardest(const Yolah& y, const Yolah::MoveList& moves, int best, Move found);
    Move   kings_guess(const Yolah& y, const Yolah::MoveList& moves) const;
};

}  // namespace final_solver_player

#endif
