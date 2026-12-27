#ifndef FINAL_GOALS_H
#define FINAL_GOALS_H

// =============================================================================
//  FINAL_GOALS — Le solveur exact des puzzles à CIBLES et à ROIS, commenté
// =============================================================================
//
//  À QUOI SERT CE FICHIER
//  ----------------------
//  Un puzzle de l'application ne se joue pas toujours aux points. On peut y poser
//  des CIBLES à prendre, avec des propriétaires et un ordre, ou y désigner des
//  ROIS à enfermer. Ce fichier (avec doc/final_goals.cpp) explique ces règles et
//  le solveur qui prouve ces puzzles jusqu'à la fin de la partie.
//
//  À LIRE AVANT : doc/final_solver.h. Il explique, sur les points, tout ce qui
//  ne change pas ici : la valeur « restante », l'alpha-bêta fail-soft, la fenêtre,
//  la table de transposition. Les autres copies commentées de la même famille :
//    doc/final_ybwc.h     la recherche partagée entre plusieurs threads
//    doc/final_points.h   le solveur des puzzles aux points
//
//  Ce fichier-ci explique ce qui est propre aux autres objectifs :
//    1. les quatre objectifs, et ce que vaut une position ;
//    2. les MURS : à qui est une cible, et dans quel ordre on les prend ;
//    3. l'objectif « toutes les cibles » : chercher un chemin plutôt qu'une partie ;
//    4. les ROIS, et la limite de coups ;
//    5. ce que le plateau ne dit pas, et la clé de la table ;
//    6. les bornes de chaque objectif.
//
//  Le vrai code est dans :
//    game/target_rules.h             les murs (TargetRules ; ici Walls)
//    game/key_rules.h                les rois (KeyState ; ici Kings)
//    player/endgame_solver.{h,cpp}   le solveur (EndgameSolver)
//    app/yolah_app.cpp               puzzle_lead, prove_moves : le verdict
//  Cette copie est à UN thread : avec un thread, le vrai solveur visite EXACTEMENT
//  les mêmes nœuds, dans le même ordre (voir VÉRIFICATION).
//
//  ---------------------------------------------------------------------------
//  1. LES QUATRE OBJECTIFS
//  ---------------------------------------------------------------------------
//  Une cible est une case marquée. Elle est prise par la pièce qui s'y POSE (passer
//  au-dessus ne compte pas), une seule fois : la case est ensuite occupée, puis
//  devient un trou.
//
//    Collect   « plus de cibles » : la valeur est l'écart de cibles prises ;
//    First     « première cible » : le premier qui en prend une gagne, la partie
//              s'arrête là ; personne : 0 ;
//    All       « toutes les cibles » : le premier qui a pris TOUTES les siennes
//              gagne ; personne n'y arrive : 0 ;
//    Kings     « rois » : on gagne en enfermant un roi adverse (section 4).
//
//  La recherche calcule toujours le RESTANT, vu du camp au trait :
//
//      restant(position) = max sur les coups m de  gain(m) − restant(après m)
//
//  Collect : gain = 1 si m prend une cible, 0 sinon. Pour les trois autres, aucun
//  coup ne rapporte de point : la partie se termine d'un coup, et ce coup vaut +1
//  (ou −1, ou 0) sans rien chercher après lui.
//
//  ---------------------------------------------------------------------------
//  2. LES MURS
//  ---------------------------------------------------------------------------
//  Une cible peut avoir un propriétaire et un numéro.
//
//    • Le PROPRIÉTAIRE. Une cible de Noir ne compte que pour Noir. Pour Blanc, c'est
//      un MUR : il ne peut ni s'y poser ni glisser par-dessus, comme si la case
//      était occupée. Une cible à personne est à prendre par les deux camps.
//    • Le NUMÉRO. Chaque camp prend ses cibles numérotées dans l'ordre croissant.
//      Son prochain numéro est le plus petit parmi celles qui restent ; les
//      suivantes sont des murs pour lui en attendant. Plusieurs cibles peuvent
//      avoir le même numéro : on les prend dans l'ordre qu'on veut. Une cible sans
//      numéro n'est jamais fermée par l'ordre.
//
//  Exemple, vu de Noir, trois cibles à lui numérotées 1, 2 et 2 :
//
//      au départ             1 : ouverte     2 : mur       2 : mur
//      Noir a pris la 1      (trou)          2 : ouverte   2 : ouverte
//
//  Tout se lit sur le plateau : une cible encore libre n'a pas été prise. Les murs
//  dépendent donc de la position seule, et la table de transposition marche telle
//  quelle.
//
//  Ce que les murs changent pour le solveur : dans le jeu normal, un camp bloqué
//  l'est pour toujours. Ici, un mur peut S'OUVRIR (quand l'adversaire prend une
//  cible à personne qui venait avant), et un camp bloqué peut rejouer plus tard. Les
//  bornes « ce camp est bloqué pour toujours » ne valent donc plus que sans murs.
//  Une chose reste vraie : les cibles DE L'ADVERSAIRE sont des murs définitifs. Lui
//  seul peut les prendre, et elles deviennent alors des trous.
//
//  ---------------------------------------------------------------------------
//  3. TOUTES LES CIBLES : UN CHEMIN PLUTÔT QU'UNE PARTIE
//  ---------------------------------------------------------------------------
//  C'est l'objectif des puzzles « labyrinthe » : dix cibles ou plus à prendre dans
//  l'ordre. Chercher toutes les parties possibles est hors de portée (plus de
//  300 secondes sur le puzzle france). Mais une question plus simple décide
//  presque tout :
//
//      ce camp pourrait-il prendre toutes ses cibles s'il jouait SEUL,
//      l'adversaire passant à chaque tour ?
//
//  Si la réponse est non, il ne gagnera pas non plus contre un adversaire qui joue :
//  les coups adverses ne font que remplir des cases (et s'ils prenaient une de ses
//  cibles, ce serait perdu aussi). Un camp qui ne peut pas gagner seul ne peut pas
//  gagner du tout : sa valeur est ≤ 0.
//
//  Et jouer seul n'est plus un jeu, c'est une recherche de CHEMIN, bien plus
//  simple : pas d'adversaire, pas d'alternance, il suffit de trouver UNE suite de
//  coups. Deux fonctions la font :
//
//    • lone_wins : le cas général, plusieurs pièces, coup par coup, avec une
//      mémoire des positions déjà jugées ;
//    • solo_wins : une seule pièce peut encore bouger (le cas des labyrinthes). On
//      raisonne de cible en cible : quels sont les chemins d'ici à la prochaine
//      cible, et lesquels remplissent le moins de cases ? Les cases d'un chemin
//      deviennent des trous ; un chemin qui en laisse strictement moins qu'un autre
//      est toujours meilleur, car des cases libres en plus ne gênent jamais une
//      pièce seule. On ne garde que les chemins qu'aucun autre ne bat.
//
//  Le solveur pose la question dans deux situations :
//    • un camp est bloqué pour toujours : l'autre joue vraiment seul, la réponse
//      est la valeur exacte ;
//    • les deux camps jouent : la question est posée avec un budget de 2 000
//      nœuds ; sans réponse, la recherche continue comme d'habitude.
//  Résultats (« Vérifier », i7-12700K, 8 threads) : france, plus de 300 s → 0,7 s ;
//  pascal_17, 11,4 s → 0,6 s.
//
//  ---------------------------------------------------------------------------
//  4. LES ROIS
//  ---------------------------------------------------------------------------
//  Certaines pièces sont des rois. Après chaque coup, on regarde dans cet ordre :
//    1. un roi ADVERSE ne peut plus bouger (aucune case libre voisine) : celui qui
//       vient de jouer gagne ;
//    2. un de SES rois ne peut plus bouger : il perd ;
//    3. la limite est atteinte : les rois ont tenu. Si un seul camp a des rois, il
//       gagne ; si les deux en ont, c'est nul.
//  Quand un même coup enferme un roi de chaque camp, la règle 1 passe d'abord :
//  celui qui a joué gagne.
//
//  La limite compte les coups des DEUX camps (des demi-coups), passes compris.
//  Sans limite, un camp seul à avoir des rois finit toujours par perdre : à la fin
//  de la partie, toutes les pièces sont bloquées. Un puzzle « tiens bon » a donc
//  toujours une limite.
//
//  Le solveur gagne beaucoup de temps sur les deux derniers demi-coups avant la
//  limite, là où se trouvent la plupart des nœuds : quand un seul camp a des rois,
//  la réponse se calcule sans chercher (kings_last_plies). Un roi est enfermé quand
//  sa DERNIÈRE case voisine libre se remplit, et une case ne se remplit que si une
//  pièce vient s'y poser : il suffit de regarder qui peut y aller.
//
//  ---------------------------------------------------------------------------
//  5. CE QUE LE PLATEAU NE DIT PAS
//  ---------------------------------------------------------------------------
//  Une position (pièces, trous, trait) suffit pour Collect et First. Pas pour les
//  deux autres :
//    • All : une cible à personne est devenue un trou. Qui l'avait prise ? Si c'est
//      l'adversaire, ce camp ne pourra plus prendre TOUTES ses cibles. On le note
//      dans deux drapeaux, `dead` (bit 0 : Noir, bit 1 : Blanc).
//    • Kings : quelles pièces sont les rois, et combien de demi-coups restent.
//  C'est l'état (State). Deux positions au même plateau mais aux états différents
//  n'ont pas la même valeur : l'état est donc mélangé à la clé de la table.
//
//  ---------------------------------------------------------------------------
//  6. LES BORNES
//  ---------------------------------------------------------------------------
//  reach(pièces, cases) donne les cases qu'un camp pourra atteindre un jour. Pour un
//  camp, on y laisse les murs qui peuvent s'ouvrir, et on retire seulement les
//  cibles de l'adversaire. De là :
//    • plus aucune cible à portée de personne : restant = 0 exactement ;
//    • Collect : chaque camp prend au plus les cibles à sa portée, donc
//      −(cibles à portée de l'adversaire) ≤ restant ≤ (cibles à notre portée) ;
//    • First : la première cible prise finit la partie, donc aucun mur ne s'ouvre
//      avant. Un camp qui n'atteint aucune cible par des cases ouvertes POUR LUI
//      MAINTENANT ne peut pas gagner ;
//    • All : si aucun des deux camps ne peut encore finir, restant = 0.
//
//  ---------------------------------------------------------------------------
//  VÉRIFICATION
//  ---------------------------------------------------------------------------
//  test/final_goals_check.cpp (construit par test/final_goals_check.sh) tire des
//  positions au hasard (cibles avec ou sans propriétaire et numéro, rois avec ou sans
//  limite, une pièce seule dans un labyrinthe, les deux camps mobiles) et compare :
//    • ce solveur à EndgameSolver à un thread : mêmes valeurs, mêmes coups, MÊME
//      NOMBRE DE NŒUDS, y compris quand le même solveur enchaîne les questions ;
//    • ce solveur à un négamax brut (sans table, ni bornes, ni chemins) qui applique
//      les règles : mêmes valeurs, et un coup qui atteint bien la valeur ;
//    • les règles d'ici (Walls, Kings) à celles de l'application ;
//    • verify() au négamax brut (verdict et coups clés).
//  Toute modification de ce code doit être revérifiée ainsi.
// =============================================================================

#include "game.h"
#include <atomic>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace final_goals {

enum class Goal { Collect, First, All, Kings };

// ── Les murs (section 2) ─────────────────────────────────────────────────────
// Partout, un camp est 0 (Noir) ou 1 (Blanc), et 1 − camp est l'autre. Un ensemble
// de cases est un uint64_t (a1 = bit 0, h8 = bit 63).
struct Walls {
    uint64_t targets = 0;         // toutes les cibles
    uint64_t only[2] = {0, 0};    // celles de Noir, celles de Blanc (les autres : à personne)
    uint8_t  order[64] = {};      // le numéro de la cible de chaque case (0 : sans numéro)

    // Y a-t-il un seul mur possible ? Sinon, les coups sont ceux du jeu normal.
    bool any() const;
    // Les cibles que `side` a le droit de prendre un jour : les siennes et celles à personne.
    uint64_t eligible(int side) const { return targets & ~only[1 - side]; }
    // Les murs de `side` en ce moment, quand les cases libres sont `free`.
    uint64_t closed(uint64_t free, int side) const;
    // Les coups légaux de `side` dans y (un seul, Move::none(), s'il doit passer).
    void moves(const Yolah& y, int side, Yolah::MoveList& list) const;
    // `side` n'a aucun coup (murs compris).
    bool blocked(const Yolah& y, int side) const;
    // La partie est finie : les deux camps sont bloqués.
    bool over(const Yolah& y) const { return blocked(y, 0) && blocked(y, 1); }
};

// ── Les rois (section 4) ─────────────────────────────────────────────────────
struct Kings {
    uint64_t pieces[2] = {0, 0};  // les cases des rois de Noir, de Blanc
    int left = -1;                // les demi-coups avant la limite (−1 : pas de limite)

    // L'état après le coup m de `side` : son roi suit la pièce, un demi-coup de moins.
    Kings after(int side, Move m) const;
    // Un des rois de `kings` n'a plus aucune case libre voisine.
    static bool any_shut(uint64_t kings, uint64_t free);
    // À la limite, pour `side` : +1 (lui seul a des rois), −1 (l'autre seul), 0 (les deux).
    int at_limit(int side) const { return int(pieces[side] != 0) - int(pieces[1 - side] != 0); }
    // Après un coup de `mover` (cet état et les cases libres sont ceux d'APRÈS le
    // coup) : vrai si la partie est finie, avec sa valeur pour `mover`.
    bool ends(uint64_t free, int mover, int& value) const;
    // À mélanger à la clé d'une position.
    uint64_t hash() const;
};

// Ce que le plateau ne dit pas (section 5).
struct State {
    uint8_t dead = 0;             // All : bit `camp` à 1 s'il ne peut plus prendre toutes ses cibles
    Kings   kings;                // Kings
};

struct Options {
    Goal  goal = Goal::Collect;
    Walls walls;                  // les cibles (inutile pour Kings)
    int   tt_bits = 21;           // la table a 2^tt_bits entrées
};

class Solver {
public:
    struct Result {
        int  value = 0;             // le RESTANT pour le camp au trait (hors de la fenêtre : une borne)
        Move move = Move::none();   // le meilleur coup trouvé
        bool complete = false;      // faux : arrêté par `stop`, le reste ne vaut rien
        uint64_t nodes = 0;         // nœuds visités, ceux des recherches de chemin compris
    };

    explicit Solver(const Options& options);

    // Le restant de `y` dans l'état `state`, dans la fenêtre ]alpha, beta[ (−127, 127 :
    // la valeur exacte). stop : drapeau levé par un autre thread pour arrêter.
    Result solve(const Yolah& y, const State& state, int alpha, int beta, const std::atomic_bool* stop = nullptr);

private:
    // La table de transposition, comme dans doc/final_solver.h : des bornes prouvées.
    struct Entry {
        uint64_t key = 0;
        int8_t   lower = -127, upper = 127;
        Move     move = Move::none();
        bool     valid = false;
    };

    // La mémoire de lone_wins : (les pièces mobiles, les cases qu'elles atteignent, le
    // camp) → gagne ou non. Le reste du plateau ne compte pas.
    struct LoneKey {
        uint64_t pieces, free;
        int side;
        bool operator==(const LoneKey& o) const { return pieces == o.pieces && free == o.free && side == o.side; }
    };
    // Les fonctions de hachage de ces deux mémoires : chaque champ est multiplié par une
    // grande constante impaire, pour que des clés voisines tombent loin l'une de l'autre.
    // Une collision ne fait que ralentir : unordered_map compare ensuite les clés entières.
    struct LoneHash {
        size_t operator()(const LoneKey& k) const {
            return size_t((k.pieces * 0x9E3779B97F4A7C15ull) ^ (k.free + uint64_t(k.side)) * 0xC2B2AE3D27D4EB4Full);
        }
    };
    // La mémoire de solo_wins, plus maligne : pour (les cibles encore libres, la case de
    // la pièce, le camp), quelques ensembles de cases libres déjà jugés. Avec PLUS de
    // cases libres qu'un ensemble gagnant, on gagne aussi ; avec MOINS qu'un ensemble
    // perdant, on perd aussi. Une seule réponse sert donc à beaucoup de positions.
    struct SoloKey {
        uint64_t targets;
        int at;                     // la case de la pièce + 64 × le camp
        bool operator==(const SoloKey& o) const { return targets == o.targets && at == o.at; }
    };
    struct SoloHash {
        size_t operator()(const SoloKey& k) const { return size_t((k.targets + uint64_t(k.at)) * 0x9E3779B97F4A7C15ull); }
    };
    static constexpr int MAX_WON = 8, MAX_LOST = 24;   // les ensembles gardés par clé
    struct SoloSets {
        uint64_t won[MAX_WON], lost[MAX_LOST];
        int nb_won = 0, nb_lost = 0;          // combien sont remplis
        int next_won = 0, next_lost = 0;      // une fois plein : le prochain à remplacer
    };

    // En dessous de ce nombre de cases libres : ni table ni tri (doc/final_solver.h).
    static constexpr int BRUTE_FORCE_FREE = 6;
    // Le budget de la question « ce camp gagnerait-il seul ? » quand les deux jouent.
    static constexpr int64_t LONE_NODES = 2000;

    Options options;
    const Walls& walls;             // options.walls
    bool walled;                    // walls.any()
    std::vector<Entry> table;
    std::unordered_map<LoneKey, bool, LoneHash> lone_memo;       // gardées d'une question à l'autre
    std::unordered_map<SoloKey, SoloSets, SoloHash> solo_memo;
    uint32_t hist[64][64] = {};     // l'historique : les coupures de chaque coup
    uint64_t nb_nodes = 0;
    int64_t  lone_left = 0;         // ce qui reste du budget des recherches de chemin (< 0 : abandon)
    State    state;                 // l'état de la position en cours de recherche
    const std::atomic_bool* stop = nullptr;

    bool stopped() const { return stop && stop->load(std::memory_order_relaxed); }
    const Entry* probe(uint64_t key) const;
    void store(uint64_t key, int alpha, int beta, int value, Move move);
    void sort_moves(const Yolah& y, Yolah::MoveList& moves, int first, bool with_hist) const;
    int  search(Yolah& y, uint64_t key, int alpha, int beta);
    int  move_value(Yolah& y, uint64_t key, Move m, int alpha, int beta);
    bool all_goal_shortcut(const Yolah& y, int alpha, int beta, int& value);
    bool target_bounds(const Yolah& y, const Yolah::MoveList& moves, int alpha, int beta, int& value) const;
    int  kings_last_plies(const Yolah& y) const;
    bool lone_wins(const Yolah& y, int side, bool general = false);
    bool solo_wins(int at, uint64_t free, int side, uint64_t stuck_mine, uint64_t theirs);
};

// ── Le verdict d'un puzzle ───────────────────────────────────────────────────
enum class Verdict { Feasible, Impossible, Unknown };

struct Puzzle {
    Yolah start;                    // la position
    int   human = 0;                // le camp du joueur
    Goal  goal = Goal::Collect;
    int   margin = 1;               // Collect : prendre au moins `margin` cibles de plus (0 : autant)
    Walls walls;                    // les cibles
    Kings kings;                    // les rois et la limite
};

struct Check {
    Verdict verdict = Verdict::Unknown;
    bool keys_counted = false;      // faisable, le joueur a le trait, tous ses coups prouvés
    std::vector<Move> keys;         // ses coups clés (si keys_counted)
    int  nb_moves = 0;              // ses coups légaux (si keys_counted)
};

constexpr int MAX_FREE = 44;        // au-delà, l'éditeur ne tente pas de preuve

Check verify(const Puzzle& p, const std::atomic_bool* stop = nullptr);

}  // namespace final_goals

#endif
