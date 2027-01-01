// =============================================================================
//  final_solver_player.cpp — l'adversaire « Solveur exact » des puzzles, commenté
// =============================================================================
//  Lire d'abord doc/final_solver_player.h : le schéma de play(), la note des coups
//  égaux, le délai des rois.
//  Plan de ce fichier :
//    1. construction    un solveur pour les points, ou un pour les cibles et les rois
//    2. la preuve       exact : la valeur d'une position
//    3. un coup         after, ends, move_value : ce qu'il change, ce qu'il vaut
//    4. les rois perdus loss_delay : combien de temps un coup fait tenir
//    5. le choix        hardest : le plus gênant des coups égaux
//    6. sans preuve     kings_guess
//    7. play            tout l'enchaînement, et le chien de garde
//
//  Partout : un camp est 0 (Noir) ou 1 (Blanc), 1 − camp est l'autre ; `us` est le camp
//  au trait ; les valeurs sont vues du camp au trait, donc on change de signe en
//  passant à l'adversaire (négamax, doc/final_solver.h).
// =============================================================================

#include "final_solver_player.h"
#include "types.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace final_solver_player {

// ── 1. Construction ──────────────────────────────────────────────────────────

SolverPlayer::SolverPlayer(const Config& c) : config(c) {
    // Pas de cible dans ces deux objectifs : sans murs, Walls rend les coups du jeu normal.
    if (config.goal == Goal::Points || config.goal == Goal::Kings) config.walls = Walls{};
    if (config.goal == Goal::Points) {
        points = std::make_unique<final_points::Solver>(config.tt_bits);
        return;
    }
    final_goals::Options o;
    o.goal = config.goal == Goal::Collect ? final_goals::Goal::Collect
           : config.goal == Goal::First   ? final_goals::Goal::First
           : config.goal == Goal::All     ? final_goals::Goal::All : final_goals::Goal::Kings;
    o.walls = config.walls;
    o.tt_bits = config.tt_bits;
    goals = std::make_unique<final_goals::Solver>(o);
}

// Lève les deux drapeaux, et prévient le joueur de secours s'il est en train de réfléchir.
void SolverPlayer::request_stop() {
    stop_asked = true;
    stop_proof = true;
    if (config.fallback) config.fallback->request_stop();
}

// Le coup m arrive-t-il sur une cible ? (>> case, & 1 : le bit de cette case.)
bool SolverPlayer::hits(Move m) const {
    return m != Move::none() && (config.walls.targets >> m.to_sq() & 1);
}

// ── 2. La preuve ─────────────────────────────────────────────────────────────

// La valeur exacte de y dans l'état s : la fenêtre ]−127, 127[ contient toutes les
// valeurs possibles, rien ne coupe à la racine et la réponse n'est pas une borne.
//
// Les deux solveurs rendent le RESTANT (ce que le camp au trait gagnera encore, moins ce
// que gagnera l'adversaire). Aux points, on y ajoute l'écart déjà acquis, bonus du puzzle
// compris : c'est l'écart FINAL. Pour les cibles, on garde le restant : les cibles déjà
// prises sont acquises, elles ne changent pas l'ordre des coups.
SolverPlayer::Answer SolverPlayer::exact(const Yolah& y, const State& s) {
    if (points) {
        const auto r = points->solve(y, -127, 127, true, &stop_proof);   // true : on veut aussi un coup
        return {y.score(y.current_player()) + r.value, r.move, r.complete};
    }
    const auto r = goals->solve(y, s, -127, 127, &stop_proof);
    return {r.value, r.move, r.complete};
}

// ── 3. Un coup ───────────────────────────────────────────────────────────────

// L'état après le coup m du camp au trait de y (doc/final_goals.h, section 5) :
//   • Kings : le roi joué change de case, un demi-coup de moins avant la limite ;
//   • All : nous prenons une cible à personne, l'adversaire ne pourra plus prendre
//     toutes les siennes. Une cible à NOUS ne le gêne pas : il n'y avait pas droit.
State SolverPlayer::after(const Yolah& y, const State& s, Move m) const {
    const int us = y.current_player();
    State a = s;
    if (config.goal == Goal::Kings) a.kings = s.kings.after(us, m);
    if (config.goal == Goal::All && hits(m) && !(config.walls.only[us] >> m.to_sq() & 1))
        a.dead |= uint8_t(1 << (1 - us));                  // le bit de l'adversaire
    return a;
}

// Le coup m finit-il la partie sur-le-champ, par la règle de l'objectif ? Si oui, `value`
// est sa valeur pour celui qui le joue.
bool SolverPlayer::ends(const Yolah& y, const State& s, Move m, int& value) const {
    const int us = y.current_player();
    value = 1;
    // First : la première cible prise gagne.
    if (config.goal == Goal::First) return hits(m);
    // All : c'était notre dernière. Il faut que nous les ayons prises toutes nous-mêmes
    // (notre bit `dead` à 0), et qu'il n'en reste aucune de libre à part celle-ci. m
    // n'est pas encore joué : sa case d'arrivée est toujours dans free_squares().
    if (config.goal == Goal::All) {
        const uint64_t to = m != Move::none() ? uint64_t(1) << m.to_sq() : 0;
        const uint64_t left = config.walls.eligible(us) & y.free_squares() & ~to;
        return hits(m) && !(s.dead >> us & 1) && left == 0;
    }
    // Kings : un roi enfermé, ou la limite. Kings::ends écrit la valeur (+1, 0 ou −1).
    if (config.goal == Goal::Kings) {
        Yolah c = y;
        c.play(m);
        return s.kings.after(us, m).ends(c.free_squares(), us, value);
    }
    return false;                                          // Points, Collect : on joue jusqu'au blocage
}

// La valeur du coup m pour le camp au trait, sur la même échelle que exact(y, s) : on
// joue m, et on demande au solveur la valeur de la position obtenue. ok passe à faux si
// la preuve est arrêtée (il n'est jamais remis à vrai : l'appelant le teste après chaque
// appel).
int SolverPlayer::move_value(const Yolah& y, const State& s, Move m, bool& ok) {
    if (int v; ends(y, s, m, v)) return v;
    Yolah c = y;
    c.play(m);
    // Collect : la cible prise compte maintenant. Aux points, rien à ajouter : le point du
    // coup est déjà dans le score de c, et exact() lit ce score.
    const int gain = config.goal == Goal::Collect && hits(m) ? 1 : 0;
    if (config.walls.over(c))                              // plus personne ne peut jouer
        return config.goal == Goal::Points ? c.score(uint8_t(y.current_player())) : gain;
    const Answer r = exact(c, after(y, s, m));
    ok = ok && r.complete;
    return gain - r.value;                                 // r.value est vue de l'adversaire
}

// ── 4. Les rois, quand c'est perdu ───────────────────────────────────────────

// Après le coup perdant m, dans combien de demi-coups l'adversaire enferme-t-il un de nos
// rois, si nous nous défendons au mieux ? 0 : m finit la partie lui-même.
//
// C'est la plus petite limite L avec laquelle l'adversaire gagne encore (l'en-tête,
// section 3), cherchée par dichotomie. Invariant : la réponse est toujours dans [lo, hi].
int SolverPlayer::loss_delay(const Yolah& y, Move m, bool& ok) {
    if (int v; ends(y, state, m, v)) return 0;
    Yolah c = y;
    c.play(m);
    const State a = after(y, state, m);
    // hi : la limite du puzzle, s'il en a une (m perd, donc avec elle l'adversaire gagne).
    // Sans limite : chaque coup remplit une case, et entre deux coups il y a au plus un
    // passe ; 2 × (cases libres) + 2 demi-coups suffisent donc à finir n'importe quelle
    // partie.
    int lo = 1, hi = a.kings.left >= 0 ? a.kings.left : 2 * std::popcount(c.free_squares()) + 2;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        State limited = a;
        limited.kings.left = mid;                          // la même position, avec une autre limite
        const Answer r = exact(c, limited);
        if (!r.complete) { ok = false; return 0; }
        if (r.value > 0) hi = mid;                         // il gagne en mid demi-coups ou moins
        else lo = mid + 1;                                 // nous tenons mid demi-coups : il lui en faut plus
    }
    return lo;
}

// ── 5. Le plus gênant des coups égaux ────────────────────────────────────────

// Le nombre de coups de `side` dans y (1 s'il doit passer : la liste contient alors
// Move::none()).
int SolverPlayer::mobility(const Yolah& y, int side) const {
    Yolah::MoveList list;
    config.walls.moves(y, side, list);
    return int(list.size());
}

// moves : les coups légaux de y ; best : la valeur prouvée de y ; found : le coup trouvé
// par la preuve, qui atteint best. Rend un coup de valeur best. Si le temps manque, rend
// un coup déjà sûr plutôt qu'un choix à moitié fait.
Move SolverPlayer::hardest(const Yolah& y, const Yolah::MoveList& moves, int best, Move found) {
    const int us = y.current_player();
    std::vector<Move> equal;                               // les candidats
    bool ok = true;

    if (config.goal == Goal::Kings && best < 0 && state.kings.pieces[us]) {
        // Perdu, avec des rois à nous : TOUS les coups valent −1. On garde ceux qui font
        // tenir le plus longtemps.
        // `alive` : le coup joué si le temps manque, le premier qui ne finit pas la partie
        // (found pourrait enfermer notre propre roi : il vaut −1 comme les autres).
        Move alive = found;
        for (Move m : moves)
            if (int v; !ends(y, state, m, v)) { alive = m; break; }
        std::vector<int> delay;                            // delay[i] : le délai de moves[i]
        for (Move m : moves) {
            delay.push_back(loss_delay(y, m, ok));
            if (!ok) return alive;
        }
        const int longest = *std::max_element(delay.begin(), delay.end());
        for (size_t i = 0; i < moves.size(); i++)
            if (delay[i] == longest) equal.push_back(moves[i]);
        if (equal.size() < 2) return equal[0];
    } else {
        // Le cas général : les coups qui gardent la meilleure valeur.
        for (Move m : moves) {
            if (move_value(y, state, m, ok) == best) equal.push_back(m);
            if (!ok) return found;
        }
        if (equal.size() < 2) return found;                // un seul : rien à choisir
    }

    Move pick = equal[0];
    long best_note = std::numeric_limits<long>::min();
    for (Move m : equal) {
        int end_value = 0;
        const bool ended = ends(y, state, m, end_value);
        if (ended && end_value > 0) return m;              // il gagne tout de suite : rien de mieux
        Yolah c = y;
        c.play(m);
        // La part d'erreurs parmi les réponses de l'adversaire, en dix-millionièmes (un
        // entier). Une erreur : une réponse qui vaut moins que sa meilleure. On calcule
        // celle-ci ici, comme le maximum sur ses réponses, au lieu de la déduire de
        // `best` : c'est la même boucle, et elle sert aussi aux rois. Si m a fini la partie
        // sans la gagner, il n'y a plus de réponse, donc plus d'erreur possible : 0.
        long share = 0;
        if (!ended && !config.walls.over(c)) {
            const State s = after(y, state, m);
            Yolah::MoveList replies;
            config.walls.moves(c, c.current_player(), replies);
            std::vector<int> values;
            for (Move r : replies) {
                values.push_back(move_value(c, s, r, ok));
                if (!ok) return found;
            }
            const int top = *std::max_element(values.begin(), values.end());
            const auto good = std::count(values.begin(), values.end(), top);
            const long total = long(values.size());        // jamais 0 : passer compte pour une réponse
            share = 10'000'000L * (total - long(good)) / total;
        }
        // La note (l'en-tête, section 2). Comparée avec > : à notes égales, le premier coup
        // de la liste reste.
        const long note = share + 1'000L * hits(m) + (mobility(c, us) - mobility(c, 1 - us));
        if (note > best_note) {
            best_note = note;
            pick = m;
        }
    }
    return pick;
}

// ── 6. Sans preuve, avec des rois ────────────────────────────────────────────

// Notre coup, puis la pire réponse : un minimax de deux demi-coups, dont l'évaluation est
// la place autour des rois (l'en-tête, section 4). Il coûte quelques milliers de
// positions au plus.
Move SolverPlayer::kings_guess(const Yolah& y, const Yolah::MoveList& moves) const {
    // La place d'un camp : les cases libres autour de son roi le plus serré.
    auto room = [](const Kings& k, const Yolah& p, int side) {
        int r = 8;                                         // sans roi : 8, le maximum
        const uint64_t free = p.free_squares();
        for (uint64_t b = k.pieces[side]; b; b &= b - 1)   // b & −b : un roi à la fois
            r = std::min(r, std::popcount(shift_all_directions(b & -b) & free));
        return r;
    };
    const int us = y.current_player(), them = 1 - us;
    Move pick = moves[0];
    int best = std::numeric_limits<int>::min();
    for (Move m : moves) {
        int score, v;
        if (ends(y, state, m, v)) score = 1000 * v;        // ±1000 ou 0 : la partie est finie
        else {
            Yolah c = y;
            c.play(m);
            const State a = after(y, state, m);
            Yolah::MoveList replies;
            config.walls.moves(c, them, replies);
            score = std::numeric_limits<int>::max();
            for (Move r : replies) {                       // l'adversaire prend le minimum
                int s, w;
                if (ends(c, a, r, w)) s = -1000 * w;       // w est vue de lui : on change le signe
                else {
                    Yolah d = c;
                    d.play(r);
                    const Kings k = after(c, a, r).kings;  // où sont les rois après les deux coups
                    s = room(k, d, us) - room(k, d, them);
                }
                score = std::min(score, s);
            }
        }
        if (score > best) {                                // et nous, le maximum
            best = score;
            pick = m;
        }
    }
    return pick;
}

// ── 7. Jouer ─────────────────────────────────────────────────────────────────

Move SolverPlayer::play(const Yolah& y) {
    stop_asked = false;                                    // un nouvel appel : les anciens arrêts sont oubliés
    const int us = y.current_player();
    Yolah::MoveList moves;
    config.walls.moves(y, us, moves);
    if (moves.size() == 0) return Move::none();
    if (moves.size() == 1) { last = "only move"; return moves[0]; }   // un seul coup, ou passer

    // a) La preuve.
    if (std::popcount(y.free_squares()) <= config.max_free) {
        stop_proof = false;
        // Le chien de garde (l'en-tête, section 5). wait_for dort jusqu'à ce que `done`
        // soit vrai, ou jusqu'à la fin du temps ; il rend alors la valeur de done : faux
        // veut dire que le temps est écoulé.
        std::mutex m;                                      // protège done
        std::condition_variable cv;
        bool done = false;
        std::thread watchdog([&] {
            std::unique_lock lock(m);
            if (!cv.wait_for(lock, std::chrono::microseconds(config.microseconds), [&] { return done; })) stop_proof = true;
        });
        const Answer r = exact(y, state);
        // proven : une valeur sûre, et un coup (il n'y en a pas si la limite des rois est
        // déjà atteinte : la partie est finie).
        const bool proven = r.complete && r.move != Move::none();
        Move chosen = r.move;
        if (proven) chosen = hardest(y, moves, r.value, r.move);
        // Fini : on réveille le chien de garde, et on l'attend. Il utilise des variables de
        // cette fonction, il ne doit pas lui survivre.
        {
            std::lock_guard lock(m);
            done = true;
        }
        cv.notify_all();
        watchdog.join();
        if (proven) {
            last = "exact: final lead " + std::to_string(r.value) + (chosen != r.move ? " (hardest of the equal moves)" : "");
            return chosen;
        }
    }

    // b) Pas de preuve. La partie est quittée : n'importe quel coup légal, tout de suite.
    if (stop_asked) { last = "stopped"; return moves[0]; }

    // c) Des rois : le regard à deux demi-coups.
    if (config.goal == Goal::Kings) {
        last = "no proof (key pieces' room)";
        return kings_guess(y, moves);
    }

    // d) Des cibles : en prendre une si l'on peut (First : cela gagne tout de suite). Aux
    //    points, il n'y a pas de cible et la boucle ne trouve rien.
    for (Move m : moves)
        if (hits(m)) { last = "target taken (no proof)"; return m; }

    // e) Le joueur de secours. Il joue le jeu normal, aux points, et ne connaît pas les
    //    murs : son coup peut en traverser un. On ne le prend que s'il est dans la liste.
    if (config.fallback) {
        const Move f = config.fallback->play(y);
        if (std::find(moves.begin(), moves.end(), f) != moves.end()) { last = "fallback"; return f; }
        // Sinon, le coup légal qui nous laisse le plus de coups de plus que l'adversaire.
        Move pick = moves[0];
        int best = std::numeric_limits<int>::min();
        for (Move m : moves) {
            Yolah c = y;
            c.play(m);
            const int lead = mobility(c, us) - mobility(c, 1 - us);
            if (lead > best) { best = lead; pick = m; }
        }
        last = "fallback replaced (a wall)";
        return pick;
    }

    // f) Rien d'autre : un coup légal.
    last = "no proof, first move";
    return moves[0];
}

}  // namespace final_solver_player
