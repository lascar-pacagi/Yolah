#ifndef FINAL_BABY_H
#define FINAL_BABY_H

// =============================================================================
//  FINAL_BABY — Résoudre Baby Yolah : le solveur « premier bloqué », commenté
// =============================================================================
//
//  À QUOI SERT CE FICHIER
//  ----------------------
//  Ce fichier (avec doc/final_baby.cpp) contient tout ce qu'il faut pour
//  résoudre BABY YOLAH, le Yolah sur un plateau 6 × 6 (nom donné en
//  décembre 2026) : le solveur exact qui donne le RÉSULTAT d'une
//  position (gain, nul ou perte, sans le score), et le découpage du calcul en
//  304 tâches pour le cluster, puis leur recombinaison, et la POLITIQUE (la
//  façon de jouer la valeur, écrite par chaque tâche). Le vrai code est dans :
//    player/normal_play_solver.{h,cpp}   le solveur (classe NormalPlaySolver)
//    player/solo_region.{h,cpp}          la valeur des régions privées
//                                        (commentée dans doc/final_retro.{h,cpp},
//                                        que ce fichier utilise tel quel)
//    test/sixsix_solve_main.cpp          les tâches, leur recombinaison, la politique (Policy)
//    nnue/sixsix_solve.sh                le lancement sur le cluster
//  Le programme test/final_baby_check.cpp vérifie que ce code-ci rend
//  EXACTEMENT ce que rend le vrai : mêmes valeurs, et même nombre de nœuds
//  (donc la même recherche, coup pour coup) ; et pour la politique, le même
//  fichier, octet pour octet.
//
//  La page doc/solving.html (section 11 ; la méthode générale : section 2) raconte le projet en anglais :
//  pourquoi un plus petit plateau, les mesures, l'état du calcul.
//
//  ---------------------------------------------------------------------------
//  BABY YOLAH
//  ---------------------------------------------------------------------------
//  Résoudre le Yolah 8 × 8 est hors de portée (doc/solving.html, sections 5 à
//  8) : l'ouverture est trop large, avec ~33 coups blancs par tour pendant une
//  dizaine de tours avant que le plateau ne se découpe. L'idée :
//  garder le vrai plateau, le vrai code de jeu et les vraies
//  IA, mais poser une COURONNE DE TROUS sur le pourtour (colonnes a et h,
//  rangées 1 et 8) et reproduire la position de départ à l'intérieur :
//
//        a b c d e f g h
//      8 # # # # # # # #      N : pièces noires    B : pièces blanches
//      7 # B . . . . N #      # : trous            . : cases libres
//      6 # . . . . . . #
//      5 # . . N B . . #      Comme au 8 × 8 : une pièce de chaque couleur
//      4 # . . B N . . #      dans chaque coin du carré intérieur, et le carré
//      3 # . . . . . . #      central croisé ; Noir joue en premier.
//      2 # N . . . . B #
//      1 # # # # # # # #
//
//  Il reste 28 cases libres au lieu de 56. Un trou est un trou : aucune règle
//  ne change, et tout programme qui joue au Yolah joue aussi à Baby Yolah.
//
//  ---------------------------------------------------------------------------
//  LE RÉSULTAT NE DÉPEND QUE DE « QUI EST BLOQUÉ LE PREMIER »
//  ---------------------------------------------------------------------------
//  À Yolah, chaque coup rapporte un point à celui qui le joue, et un joueur
//  bloqué passe pendant que l'autre continue. Tant que personne n'a passé :
//    • au trait de Noir, les scores sont ÉGAUX (chacun a joué autant de coups) ;
//    • au trait de Blanc, Noir mène d'UN point (il a joué un coup de plus).
//  Et un joueur bloqué le reste (les cases ne font que disparaître). Donc :
//    • Blanc au trait et bloqué : Noir mène d'un point, Blanc ne marquera plus
//      rien, Noir ne peut qu'augmenter son avance : NOIR GAGNE ;
//    • Noir au trait et bloqué, Blanc aussi : la partie s'arrête, scores
//      égaux : NUL ;
//    • Noir au trait et bloqué, Blanc pas : Blanc jouera au moins un coup de
//      plus que Noir : BLANC GAGNE.
//  Le score exact importe peu : seul compte QUI se retrouve bloqué en premier.
//  C'est (presque) un jeu en « jeu normal » au sens de la théorie des jeux
//  combinatoires : le joueur qui ne peut plus jouer perd, sauf le blocage
//  mutuel au trait de Noir, qui fait nul. Cette règle n'est pas symétrique
//  entre les couleurs : échanger Noir et Blanc ne garde pas les valeurs, seules
//  les 8 symétries du plateau les gardent.
//
//  Valeurs, toujours pour le camp AU TRAIT : +1 gain, 0 nul, −1 perte.
//
//  ---------------------------------------------------------------------------
//  LES RÉGIONS PRIVÉES DEVIENNENT UN « CRÉDIT » DE TEMPS
//  ---------------------------------------------------------------------------
//  Une région de cases libres que seul un camp peut atteindre (doc/final_retro.h)
//  est une réserve de coups : la valeur V de sa grappe est le nombre de coups
//  que ce camp pourra encore y jouer, QUAND il le voudra, sans que l'adversaire
//  ne puisse y toucher. Dans ce jeu où seul compte qui est bloqué le premier,
//  seule la DIFFÉRENCE des réserves importe : si chaque camp a une réserve
//  d'un coup, dès que l'un pioche dans la sienne, l'autre pioche dans la sienne
//  et rien n'a changé. Les régions privées sortent donc du plateau (leurs cases
//  deviennent des trous) et leur valeur s'ajoute à un CRÉDIT signé : réserves
//  de Noir moins réserves de Blanc. Le camp qui a le crédit pour lui peut, à
//  son tour, « dépenser » un coup de crédit au lieu de jouer sur le plateau.
//  Exact, et le plateau qui reste est plus petit : moins de positions
//  différentes, plus de positions identiques dans la table.
//
//  ---------------------------------------------------------------------------
//  LA RECHERCHE : ALPHA-BÊTA SUR TROIS VALEURS, AVEC UNE TABLE
//  ---------------------------------------------------------------------------
//  Un négamax alpha-bêta classique, à ceci près que les valeurs ne sont que
//  −1, 0, +1 : les fenêtres sont minuscules et les coupures nombreuses. La
//  table de transposition garde, pour chaque position rencontrée, un
//  ENCADREMENT de sa valeur [lo, hi] (ce que la recherche a prouvé, selon la
//  fenêtre où elle a eu lieu) et le meilleur coup trouvé (une suggestion pour
//  la prochaine fois). Elle est rangée par CASES DE DEUX ENTRÉES : la première
//  garde la position qui a coûté le plus de nœuds à chercher (la plus chère à
//  refaire), la seconde la plus récente. Sur le cluster, une tâche visite des
//  centaines de positions par entrée de la table : avec une seule entrée par
//  case, écrasée à chaque fois, la recherche coûtait ×1,6 à 2 de nœuds de plus
//  qu'avec une table assez grande ; les deux entrées en récupèrent 10 à 20 %
//  (mesuré à 20 cases libres, tables de 2^14 et 2^16 ; quatre entrées, en
//  remplaçant la moins chère, font moins bien).
//
//  La CLÉ de la table ne retient que ce qui compte pour le résultat :
//    • une pièce sans aucune case libre autour d'elle ne jouera plus jamais :
//      c'est un trou comme un autre ;
//    • une case libre qu'aucune pièce ne peut atteindre ne sera jamais jouée :
//      c'est aussi un trou ;
//    • les 8 symétries du plateau donnent la même valeur : la clé est la plus
//      petite des 8 images.
//  Le crédit et le camp au trait font partie de la clé.
//
//  Ordre des coups : d'abord le coup de la table, puis les coups qui laissent
//  le MOINS de coups à l'adversaire (un adversaire à l'étroit se bloque plus
//  tôt : c'est ce qu'on cherche).
//
//  ---------------------------------------------------------------------------
//  LE CALCUL SUR LE CLUSTER : 304 TÂCHES
//  ---------------------------------------------------------------------------
//  Le départ de Baby Yolah offre 36 coups à Noir, puis 1212 positions après la
//  réponse de Blanc. Le départ garde 4 des 8 symétries du plateau (l'identité,
//  le demi-tour, les deux réflexions diagonales) : deux positions images l'une
//  de l'autre par l'une d'elles ont la même valeur. On n'en garde qu'une par
//  classe : 304 TÂCHES, chacune une position à 26 cases libres, Noir au trait,
//  résolue seule par un cœur du cluster. Puis la recombinaison :
//    • après un coup noir, Blanc choisit sa meilleure réponse : la valeur pour
//      Blanc est le maximum, sur ses réponses, de −(valeur de la tâche) ;
//    • au départ, Noir choisit son meilleur coup : la valeur pour Noir est le
//      maximum, sur ses coups, de −(valeur pour Blanc).
//  Pas besoin d'attendre tout : dès qu'une réponse blanche GAGNE, le coup noir
//  est perdu ; dès qu'un coup noir GAGNE, le départ est gagné pour Noir.
//
//  Mesures locales (2026-12-03, un cœur) : 17 millions de nœuds en médiane à 20
//  cases libres, 230 millions à 22, et environ ×3,6 par case libre entre 14 et
//  22 : de l'ordre de 4 × 10^10 nœuds par tâche à 26 cases libres, quelques
//  heures. Sur le cluster, les tâches sont nettement plus longues : les
//  positions juste après l'ouverture sont les plus dures. Mesuré sur 153 tâches
//  (9 décembre 2026) : 2 × 10^11 nœuds en médiane ; sur 281 tâches (25
//  décembre) : 66 heures en médiane, 218 pour la plus longue.
// =============================================================================

#include "game.h"
#include "final_retro.h"
#include <cstdint>
#include <ostream>
#include <unordered_set>
#include <vector>

namespace final_baby {

// -----------------------------------------------------------------------------
//  Le solveur « premier bloqué »
// -----------------------------------------------------------------------------
class Solver {
public:
    // tt_bits : la table a 2^tt_bits entrées de 16 octets (27 sur le cluster : 2 Go).
    explicit Solver(int tt_bits);
    // La valeur pour le camp au trait de y (+1, 0, −1). y doit être une vraie
    // position de partie dans laquelle personne n'a encore passé.
    int solve(const Yolah& y);
    // Le camp au trait de y obtient-il AU MOINS t (−1, 0 ou +1) ? Une seule
    // question oui / non (une fenêtre nulle), avec la table telle qu'elle est :
    // juste après solve(), les positions de sa preuve y répondent aussitôt.
    bool at_least(const Yolah& y, int t);
    // Le meilleur coup que la table garde pour y, ramené du repère de la table
    // (la plus petite des 8 images) à celui de y ; Move::none() si la table n'en
    // a pas. Seulement une piste : on la vérifie avec at_least.
    Move hint(const Yolah& y);
    // Le nombre de positions visitées (le vrai solveur compte de la même façon).
    uint64_t nodes = 0;

private:
    // Une position telle que la recherche la voit : les pièces noires, les
    // blanches, les trous (y compris les régions privées retirées), le camp au
    // trait (0 Noir, 1 Blanc) et le crédit (réserves de Noir − réserves de Blanc).
    struct State {
        uint64_t black, white, holes;
        int to_move;
        int credit;
    };
    // Une entrée de la table : la clé complète (pour reconnaître la position),
    // l'encadrement prouvé de la valeur [lo, hi], le meilleur coup (from, to ;
    // from == to : pas de coup gardé), et le travail : le nombre de nœuds que sa
    // dernière recherche a coûté (plafonné), qui décide de ce qu'on garde. 16
    // octets en tout.
    struct Entry {
        uint64_t key;
        int8_t lo, hi;
        uint8_t from, to;
        uint32_t work;
    };
    std::vector<Entry> table;
    uint64_t mask;                 // l'indice de la première entrée d'une case : clé & mask (pair)
    final_retro::Solver regions;   // la valeur des grappes privées (avec sa mémoire)

    void take_private_regions(State& s);
    // sym_used : reçoit la symétrie qui donne la clé (celle du repère de la table).
    uint64_t key(const State& s, int* sym_used = nullptr) const;
    int search(State s, int alpha, int beta);
    Entry* probe(uint64_t k);
    void store(uint64_t k, int lo, int hi, Move m, uint64_t work);
};

// -----------------------------------------------------------------------------
//  Baby Yolah : le départ, les tâches, la recombinaison
// -----------------------------------------------------------------------------

// La position de départ : la couronne de trous, les 8 pièces, Noir au trait.
Yolah start_position();

// L'arbre à deux demi-coups et ses tâches.
struct Tree {
    std::vector<Move> black;                // les coups de Noir au départ
    std::vector<std::vector<Move>> white;   // les réponses de Blanc après chacun
    std::vector<std::vector<int>> task;     // la tâche de chaque (coup, réponse)
    std::vector<Yolah> tasks;               // une position par classe, Noir au trait
};
Tree build_tree();

// La recombinaison, à partir des valeurs connues des tâches (values[i] : la
// valeur de la tâche i pour Noir au trait, ou 2 si elle n'est pas encore
// résolue). Pour chaque coup noir, la valeur pour Noir (+1, 0, −1, ou 2 si pas
// encore connue) ; et celle du départ.
struct Combined {
    std::vector<int> black_move;   // une par coup noir
    int start;                     // la valeur du départ pour Noir (2 : pas encore connue)
};
Combined combine(const Tree& t, const std::vector<int>& values);

// -----------------------------------------------------------------------------
//  La politique : la valeur ET la façon de la jouer
// -----------------------------------------------------------------------------
// Une solution faible, c'est la valeur du départ plus une stratégie qui
// l'obtient contre toute défense. Juste après la résolution d'une tâche, tant
// que la table tient encore l'essentiel de la preuve, on parcourt l'arbre pour
// le camp S qui obtient la valeur de la tâche (le gagnant ; les DEUX camps pour
// une partie nulle, chacun tenant le nul) :
//   • aux positions de S, UN coup, qui garde la valeur ;
//   • aux positions de l'adversaire, TOUTES ses réponses : ses erreurs sont
//     dans l'arbre, avec la réponse de S à chacune.
// On s'arrête à `stop` cases libres (16 sur le cluster) : en dessous, un
// solveur trouve le coup en direct, en une fraction de seconde. Les positions
// où un camp est bloqué ne sont pas gardées : la fin y est décidée quoi qu'on
// joue.
//
// Le suivi des erreurs (track_max). Prenons une position nulle : bien jouée des
// deux côtés, personne ne gagne. S la joue en visant le nul (t = 0). Mais
// l'adversaire peut se tromper : après son mauvais coup, S peut GAGNER.
//   • Sans suivi, S ne le remarque pas. Il continue de choisir des coups qui
//     gardent « au moins le nul », et peut laisser passer le gain.
//   • Avec suivi, après chaque réponse de l'adversaire, on pose au solveur la
//     question « S gagne-t-il maintenant ? » (at_least(c, 1)). Si oui, la
//     réponse était une erreur : à partir de là, S vise le gain (t = 1), et tous
//     les coups gardés dans cette branche sont des coups gagnants.
// Quand S vise déjà le gain, il n'y a rien à suivre : il ne peut pas avoir mieux.
//
// Pourquoi pouvoir s'en passer ? La question peut coûter cher. Pour prouver le nul, la
// résolution a seulement montré que S tient au moins le nul après chaque réponse ;
// elle n'a pas cherché s'il pouvait gagner. La table ne connaît donc pas la
// réponse : il faut une nouvelle recherche, d'autant plus longue qu'il reste de
// cases libres (environ ×3,6 par case). On ne pose donc la question que s'il
// reste au plus track_max cases libres. Sur le cluster, track_max vaut 0 (jamais)
// quand la tâche est résolue ; puis un second passage suit toutes les erreurs,
// sans limite, mais seulement dans les tâches que le programme jouera, et pour
// le camp qu'il y joue. Sans suivi, S continue de viser le nul, même si
// l'adversaire vient de se tromper : on y perd peut-être un gain, jamais le nul.
//
// Le fichier : un enregistrement de 28 octets par position de S (les bitboards
// des Noirs, des Blancs et des trous, 3 × 8 octets ; le camp au trait ; les
// cases de départ et d'arrivée du coup ; la valeur que S vise, +1 ou 0).
struct Policy {
    Solver& solver;
    int stop;                  // le parcours s'arrête à ce nombre de cases libres
    int track_max;             // erreurs suivies à au plus ce nombre de cases libres (0 : jamais)
    std::ostream& out;
    uint64_t records = 0, checks = 0, tracks = 0, raised = 0;   // compteurs (le journal)
    std::unordered_set<uint64_t> seen;   // les positions déjà développées (l'arbre a des transpositions)

    // Écrit dans le fichier la ou les politiques de la position y.
    //   y : la position d'une tâche, déjà résolue ; c'est à Noir de jouer.
    //   v : sa valeur, celle que solve(y) vient de rendre, vue de Noir.
    // Selon v, on écrit :
    //   v = +1 (Noir gagne)  : la politique de Noir, comment gagner ;
    //   v = −1 (Blanc gagne) : la politique de Blanc, comment gagner ;
    //   v =  0 (nul)         : les deux, comment Noir tient le nul, puis comment
    //                          Blanc le tient.
    // Pour un gain, le perdant n'a pas de politique : quoi qu'il joue, il perd.
    // Rend true si tout s'est bien passé. Rend false si, à une position du camp S,
    // aucun coup ne garde la valeur promise. C'est impossible si le programme est
    // juste : une position gagnée a toujours au moins un coup qui reste gagnant,
    // une position nulle au moins un coup qui tient le nul. false signale donc une
    // erreur de programmation, pas une situation du jeu.
    bool run(const Yolah& y, int v);

private:
    Move choose(const Yolah& y, int t);
    bool walk(const Yolah& y, int side, int t);
    void write(const Yolah& y, Move m, int t);
};

}  // namespace final_baby

#endif
