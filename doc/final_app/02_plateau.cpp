// =============================================================================
//  02_PLATEAU — le plateau à l'écran (app/yolah_app.cpp, @@BOARD)
// =============================================================================
//
//  CE QUE MONTRE CE FICHIER
//  ------------------------
//  `BoardView` est le plateau tel qu'on le voit et le touche : où sont les
//  cases, comment on dessine les cases, les trous, les pièces, les indications,
//  comment on anime un coup, et comment la souris choisit un coup (clic sur
//  une pièce puis sur une case, ou glisser-déposer).
//
//  SÉPARER LE MODÈLE ET LA VUE
//  ---------------------------
//  La position (le MODÈLE : `Yolah`, quelles cases sont occupées, quels trous,
//  qui joue) ne sait rien de l'écran. Le plateau (la VUE) ne sait rien des
//  règles, sauf pour demander la liste des coups légaux. Quand un coup est joué,
//  la position change instantanément ; la vue, elle, ANIME le changement sur un
//  tiers de seconde. Cette séparation est la clé de tout le fichier : le modèle
//  dit ce qui est vrai, la vue décide comment et quand le montrer.
//
//  Les parties du plateau propres aux pouvoirs (pièces qui glissent ensemble,
//  pièces qui se transforment, pièces gelées, sol fissuré) sont dans
//  04_pouvoirs.cpp ; elles ont été retirées d'ici pour la lisibilité.
// =============================================================================

class BoardView {
public:
    // -------------------------------------------------------------------------
    //  L'ÉTAT DE LA VUE
    // -------------------------------------------------------------------------
    Box area;                 // le carré des n × n cases montrées, en pixels (calculé par la scène à chaque image)
    bool flipped = false;     // retourné : la rangée 8 en bas (le joueur des Blancs voit ses pièces en bas)
    // BÉBÉ YOLAH se joue sur 6 × 6 cases. Plutôt qu'un second moteur, on garde le
    // plateau 8 × 8 avec un ANNEAU DE TROUS tout autour : les règles, les IA et
    // les réseaux n'ont rien à savoir. Seule la vue change : elle ne montre que
    // les colonnes et les rangées de `lo` à `lo + n − 1`, l'anneau n'est pas
    // dessiné. Le plateau ordinaire : lo = 0, n = 8 ; Bébé Yolah : lo = 1, n = 6.
    int lo = 0, n = 8;
    bool shown(int s) const { return sq_file(s) >= lo && sq_file(s) < lo + n && sq_rank(s) >= lo && sq_rank(s) < lo + n; }
    // Les MURS d'un puzzle à cibles : une cible réservée à un camp est un mur
    // pour l'autre (game/target_rules.h). Donnés par la scène, nuls dans une
    // partie ordinaire : les coups proposés au joueur les respectent.
    const TargetRules* walls = nullptr;
    int selected = -1;        // la pièce choisie par le joueur (clic), −1 : aucune
    int drag_from = -1;       // la pièce qu'on est en train de traîner
    bool dragging = false;    // le bouton est tenu ET la souris a bougé assez pour que ce soit un glisser
    V2 press_pos;             // où le bouton a été enfoncé (pour mesurer ce « assez »)

    // L'animation du dernier coup : une seule à la fois suffit (un coup ne
    // commence qu'après la fin de l'animation du précédent : voir game_logic).
    // `t0` est l'heure de départ, `dur` la durée : l'avancement vaut
    // (maintenant − t0) / dur, entre 0 et 1. Stocker un instant de départ plutôt
    // qu'un compteur d'images rend l'animation indépendante de la vitesse de la
    // machine.
    struct MoveAnim { bool active = false; Move m = Move::none(); int side = BLACK; double t0 = 0, dur = 0.34; float height = 1; } anim;

    // L'heure d'apparition de chaque trou : un trou « s'ouvre » (petite
    // animation de 0,35 s) à partir de cette heure. Une heure dans le futur
    // cache le trou jusque-là — c'est ainsi qu'un météore ou un saut fait
    // apparaître le trou au bon moment sans retarder la règle du jeu.
    std::array<double, 64> hole_since{};
    // La pièce de cette case regarde à gauche (son dernier déplacement allait à
    // gauche) : les figurines se retournent dans le sens de leur marche.
    std::array<bool, 64> face_left{};

    // -------------------------------------------------------------------------
    //  L'IDENTITÉ DES PIÈCES
    // -------------------------------------------------------------------------
    // La position ne connaît que des ENSEMBLES de cases (un bitboard par camp) :
    // pour elle, les 4 pièces noires sont interchangeables. Mais à l'écran, dans
    // un jeu de figurines différentes (les « Généraux », les « Légendes »…),
    // chaque pièce a un visage : celle qui part de a1 doit rester la même en
    // arrivant en c3. `unit[case]` dit quelle pièce (0..3) de son camp se tient
    // sur chaque case ; chaque coup la déplace avec la pièce (on_move).
    std::array<int8_t, 64> unit{}, unit_side{};
    // Quand la position ne correspond plus à ce qu'on sait (nouvelle partie,
    // annulation de plusieurs coups, position modifiée par un pouvoir), on
    // renumérote simplement les pièces dans l'ordre des cases.
    void sync_units(const Yolah& pos) {
        for (int side : {BLACK, WHITE}) {
            uint64_t bb = pos.bitboard(side);
            bool ok = true;
            std::array<bool, 8> seen{};
            for (uint64_t b = bb; b; b &= b - 1) {          // parcourir les bits à 1 : b &= b − 1 efface le plus bas
                int sq = std::countr_zero(b);               // l'indice du bit le plus bas = la case
                int u = unit[sq];
                if (unit_side[sq] != side || u < 0 || u > 7 || seen[u]) { ok = false; break; }
                seen[u] = true;
            }
            if (ok) continue;
            int k = 0;
            for (uint64_t b = bb; b; b &= b - 1) {
                int sq = std::countr_zero(b);
                unit[sq] = int8_t(k++);
                unit_side[sq] = int8_t(side);
            }
        }
    }
    Move last = Move::none();   // le dernier coup (surligné)
    int hover_sq = -1;          // la case sous la souris

    // -------------------------------------------------------------------------
    //  LA GÉOMÉTRIE : case ↔ pixels
    // -------------------------------------------------------------------------
    // Les cases sont numérotées 0..63 (a1 = 0, h1 = 7, a8 = 56). À l'écran, la
    // rangée 8 est en haut : la ligne d'écran est 7 − rangée. Retourné, tout
    // s'inverse. Ces trois petites fonctions sont les SEULES à connaître la
    // disposition : tout le reste du code parle en cases. C'est pourquoi le
    // plateau de Bébé Yolah n'a demandé de changer qu'elles : retourner d'abord
    // (sur 8), puis retirer `lo`, la première colonne montrée.
    float sq() const { return area.w / n; }   // le côté d'une case en pixels
    Box square(int s) const {
        int f = sq_file(s), r = sq_rank(s);          // colonne (a..h = 0..7), rangée (1..8 = 0..7)
        int col = (flipped ? 7 - f : f) - lo, row = (flipped ? r : 7 - r) - lo;
        return {area.x + col * sq(), area.y + row * sq(), sq(), sq()};
    }
    V2 center(int s) const { return square(s).center(); }
    // L'inverse : la case sous un point (−1 : hors du plateau). Le clamp évite
    // une colonne de trop quand le point est exactement sur le bord droit.
    int at(V2 p) const {
        if (!area.contains(p)) return -1;
        int col = std::clamp(int((p.x - area.x) / sq()), 0, n - 1) + lo, row = std::clamp(int((p.y - area.y) / sq()), 0, n - 1) + lo;
        int f = flipped ? 7 - col : col, r = flipped ? row : 7 - row;
        return r * 8 + f;
    }
    // Quelque chose bouge-t-il ? Le coup, ou les pièces déplacées par un pouvoir
    // (`slides` : le tremblement ; `morphing` : l'échange ; 04_pouvoirs.cpp).
    // La logique de partie attend la fin avant le coup suivant.
    bool animating(double now) const { return (anim.active && now < anim.t0 + anim.dur) || (!slides.empty() && now < slides_t0 + slides_dur) || morphing(now); }

    // -------------------------------------------------------------------------
    //  UN COUP VIENT D'ÊTRE JOUÉ (le modèle a déjà changé) : l'animer
    // -------------------------------------------------------------------------
    void on_move(Move m, int side, double now, FxLayer& fx, const Theme& theme, std::mt19937& rng, float power = 0.4f) {
        selected = -1;
        if (m == Move::none()) return;   // une passe : rien ne bouge, le dernier coup adverse reste surligné
        last = m;
        anim = {true, m, side, now, 0.34};
        // Le trou de la case de départ apparaît un tout petit peu après le
        // départ de la pièce : on voit la pièce quitter la case, PUIS la case se
        // briser. Ce décalage de 80 ms rend la cause et l'effet lisibles.
        hole_since[m.from_sq()] = now + 0.08;
        // La figurine se tourne vers où elle va, à l'écran (le plateau peut être
        // retourné : on compare les pixels, pas les colonnes). Un déplacement
        // vertical garde l'orientation d'avant.
        float dx = center(m.to_sq()).x - center(m.from_sq()).x;
        face_left[m.to_sq()] = dx < -1 ? true : dx > 1 ? false : face_left[m.from_sq()];
        unit[m.to_sq()] = unit[m.from_sq()];          // la pièce garde son identité (on la laisse aussi
        unit_side[m.to_sq()] = unit_side[m.from_sq()];// sur la case de départ : une annulation la retrouve)
        // La case qui se brise, à la manière du thème (éclats de bois, trou noir,
        // encre…), d'autant plus fort que le joueur est fort (`power`).
        fx.add(std::make_unique<Shatter>(center(m.from_sq()), sq(), theme, power, rng));
    }

    // -------------------------------------------------------------------------
    //  LA SOURIS : choisir un coup
    // -------------------------------------------------------------------------
    // Deux gestes possibles, comme dans les jeux d'échecs en ligne :
    //   • CLIQUER une de ses pièces (sélection), puis une case d'arrivée ;
    //   • GLISSER une pièce jusqu'à sa case d'arrivée et relâcher.
    // Et un raccourci : cliquer directement une case d'arrivée joue le coup si
    // UNE SEULE pièce peut y aller. Rend le coup choisi, ou rien.
    std::optional<Move> input(const Input& in, const Yolah& pos, bool human_turn, bool blocked) {
        hover_sq = blocked ? -1 : at(in.mouse);   // `blocked` : une fenêtre est par-dessus, le plateau ne voit pas la souris
        if (!human_turn || blocked) {
            if (!human_turn) selected = drag_from = -1, dragging = false;   // l'IA joue : on oublie la sélection
            return std::nullopt;
        }
        const int me = pos.current_player();
        auto own = [&](int s) { return s >= 0 && (pos.bitboard(me) >> s & 1); };
        std::optional<Move> result;
        if (in.pressed && hover_sq >= 0) {           // le bouton vient d'être enfoncé sur une case
            if (own(hover_sq)) {                      // sur une de nos pièces : on la sélectionne (et peut-être la traîne)
                selected = drag_from = hover_sq;
                press_pos = in.mouse;
            } else {
                // Sur une case d'arrivée : le coup de la pièce sélectionnée si elle
                // peut y aller ; sinon le coup de la SEULE pièce qui le peut (aucune
                // ou plusieurs : rien, il faut d'abord choisir la pièce).
                if (selected >= 0 && is_legal(pos, Move{Square(selected), Square(hover_sq)}, walls)) result = Move{Square(selected), Square(hover_sq)};
                else {
                    const auto moves = legal_moves(pos, walls);
                    int found = 0;
                    Move only = Move::none();
                    for (Move m : moves)
                        if (m != Move::none() && m.to_sq() == hover_sq) { found++; only = m; }
                    if (found == 1) result = only;
                    selected = -1;
                }
            }
        }
        // Un glisser commence quand la souris a bougé de plus de 15 % d'une case
        // bouton tenu : en dessous, c'est un clic un peu tremblé, pas un glisser.
        if (in.down && drag_from >= 0 && length(in.mouse - press_pos) > sq() * 0.15f) dragging = true;
        if (in.released && drag_from >= 0) {        // le bouton est relâché : fin du glisser
            if (dragging && hover_sq >= 0 && hover_sq != drag_from) {
                Move m{Square(drag_from), Square(hover_sq)};
                if (is_legal(pos, m, walls)) result = m;    // un coup illégal : la pièce revient simplement à sa place
            }
            dragging = false;
            drag_from = -1;
        }
        return result;
    }

    // -------------------------------------------------------------------------
    //  CE QUE LA SCÈNE DEMANDE DE MONTRER
    // -------------------------------------------------------------------------
    // La position dit où sont les pièces, mais pas à quoi elles ressemblent, ni s'il faut
    // montrer un indice. La scène (scene_game, 01_boucle.cpp) remplit un `Look` à chaque
    // image et le donne à `draw`. Le plateau n'a ainsi rien à savoir des réglages, des
    // puzzles ou de l'analyse : la partie, le tutoriel et l'éditeur s'en servent tous.
    // [0] est pour les Noirs, [1] pour les Blancs. Extrait :
    struct Look {
        const SpriteDef* sprite[2] = {nullptr, nullptr};   // la figurine de chaque camp…
        std::vector<const SpriteDef*> units[2];            // … ou une par pièce, si le jeu de figurines en prévoit plusieurs
        bool halo[2] = {false, false};                     // un halo autour des pièces de ce camp
        std::string hole_style = "pit";                    // l'aspect des trous
        bool coords = true;                                // écrire a…h et 1…8 autour du plateau
        std::optional<Move> hint;                          // la flèche de l'indice (rien : pas d'indice)
        std::string hint_label;                            // le texte à côté (« 62 % »)
        std::vector<Move> pv;                              // la suite de coups prévue par l'analyse, en flèches pâles
        bool human_turn = false;                           // à un humain de jouer : montrer ses coups possibles
        int winner = -1;                                   // le camp qui a gagné : ses pièces font la fête (-1 : personne)
        std::function<void()> under_pieces;                // une fonction de la scène, appelée juste avant de dessiner les pièces
        // … (le camp gelé, les cases et décors d'un puzzle, ce que voit le réseau du joueur intuitif)
    };

    // -------------------------------------------------------------------------
    //  LE DESSIN : l'ordre est la profondeur
    // -------------------------------------------------------------------------
    // Pas de tampon de profondeur en 2D : ce qui est dessiné après recouvre ce
    // qui est dessiné avant. L'ordre ci-dessous EST donc la superposition :
    //   cadre → cases → dernier coup → trous → décors → cibles des puzzles →
    //   sélection et coups légaux → pièces (de haut en bas de l'écran) →
    //   flèches d'analyse → pièce en mouvement → pièce traînée.
    // Les cibles appartiennent aux puzzles, pas au plateau : la scène les donne
    // dans `look.under_pieces`, une fonction que le plateau appelle au bon
    // moment, sous les pièces. Dessinées après le plateau, elles recouvriraient
    // une figurine qui dépasse sur la case du dessus.
    // (Extrait raccourci : le cadre dessiné, les coordonnées, les décors des
    // puzzles et les flèches de l'analyse sont résumés par un commentaire.)
    void draw(TextEngine& text, BoardTextures& textures, const Theme& t, const Yolah& pos, const Look& look, double now, float s) {
        using namespace draw;
        const float q = sq();
        sync_units(pos);
        // La figurine de la pièce d'une case : dans un jeu de figurines, celle de
        // son identité (`unit`), sinon le sprite unique du camp.
        auto piece_sprite = [&](int side, int sq) -> const SpriteDef& {
            const auto& u = look.units[side];
            if (u.empty()) return *look.sprite[side];
            int k = sq >= 0 && unit[sq] >= 0 ? unit[sq] : 0;
            return *u[size_t(k) % u.size()];
        };
        // [Le cadre : une ombre floue dessous, puis le dessin du cadre découpé
        //  en 3 × 3 (les coins gardent leur taille, les bords s'étirent), ou deux
        //  cadres arrondis aux couleurs du thème.]

        // Les 64 cases : UNE seule texture de la taille du plateau, calculée une
        // fois par thème et par taille (motif bois, marbre…, pixel par pixel) et
        // gardée en cache. Dessiner une texture coûte presque rien ; recalculer
        // le bois à chaque image serait beaucoup trop lent. Plateau retourné :
        // la même texture tournée de 180°. Elle est toujours calculée pour 8 × 8
        // cases (`full` pixels de côté) ; `src` en choisit la partie montrée, toute
        // la texture d'ordinaire, les 6 × 6 cases du milieu pour Bébé Yolah.
        const int full = int(std::lround(q * 8));
        SDL_Texture* tex = textures.get(t, full);
        SDL_FRect dst = area.frect(), src{lo * full / 8.0f, lo * full / 8.0f, n * full / 8.0f, n * full / 8.0f};
        SDL_RenderTextureRotated(R, tex, &src, &dst, flipped ? 180.0 : 0.0, nullptr, SDL_FLIP_NONE);

        // Le dernier coup : ses deux cases teintées (une couleur translucide du thème).
        if (last != Move::none()) {
            for (int s2 : {int(last.from_sq()), int(last.to_sq())}) rect(square(s2), t.last_move);
        }
        // Les trous, chacun avec son animation d'ouverture : `k` va de 0 à 1 en
        // 0,35 s depuis son apparition, avec un léger dépassement (ease_out_back :
        // le trou s'ouvre un peu trop grand puis revient, effet « élastique »).
        uint64_t holes = pos.empty_bitboard();
        for (int s2 = 0; s2 < 64; s2++) {
            if (!(holes >> s2 & 1) || !shown(s2)) continue;   // l'anneau de Bébé Yolah n'est pas montré
            float k = ease_out_back(float((now - hole_since[s2]) / 0.35));
            if (now < hole_since[s2]) continue;   // pas encore apparu (heure dans le futur)
            draw_hole(square(s2), t, k, s, look.hole_style, now, s2);
        }
        // (… les décors des puzzles …) Puis ce que la scène pose sur les cases,
        // sous les pièces : les cibles d'un puzzle.
        if (look.under_pieces) look.under_pieces();
        // La sélection et ses coups légaux : un point au milieu de chaque case
        // d'arrivée, un anneau sur celle que la souris survole.
        const int me = pos.current_player();
        int sel = drag_from >= 0 ? drag_from : selected;
        if (sel >= 0 && look.human_turn) {
            rect(square(sel), t.select);
            for (Move m : legal_moves(pos)) {
                if (m == Move::none() || m.from_sq() != sel) continue;
                V2 c = center(m.to_sq());
                if (hover_sq == m.to_sq()) ring(c, q * 0.44f, q * 0.07f, with_alpha(t.legal, 1.6f));
                else circle(c, q * 0.15f, t.legal);
            }
        } else if (look.human_turn && hover_sq >= 0 && (pos.bitboard(me) >> hover_sq & 1)) {
            rect(square(hover_sq), with_alpha(t.select, 0.45f));   // survol d'une de nos pièces : « on peut la prendre »
        }

        // Les pièces. Une pièce bloquée (aucune case libre autour) joue son
        // animation « bloquée » (elle s'agite), le vainqueur sa danse de victoire.
        const uint64_t taken = pos.bitboard(BLACK) | pos.bitboard(WHITE) | pos.empty_bitboard();
        auto blocked = [&](int s2) {
            for (int df = -1; df <= 1; df++)
                for (int dr = -1; dr <= 1; dr++) {
                    int f = sq_file(s2) + df, r = sq_rank(s2) + dr;
                    if ((df || dr) && f >= 0 && f < 8 && r >= 0 && r < 8 && !(taken >> (r * 8 + f) & 1)) return false;
                }
            return true;
        };
        // Les figurines dépassent de leur case vers le haut : celle de la rangée
        // de derrière doit être dessinée AVANT celle de devant, qui la recouvre
        // en partie. On trie donc les pièces par la hauteur de leur case à
        // l'écran — l'« algorithme du peintre » des jeux en 2D isométrique.
        std::vector<std::pair<int, int>> pieces;      // (case, camp)
        for (int side : {BLACK, WHITE}) {
            uint64_t bb = pos.bitboard(side);
            for (int s2 = 0; s2 < 64; s2++)
                if (bb >> s2 & 1) pieces.push_back({s2, side});
        }
        std::sort(pieces.begin(), pieces.end(), [&](auto& x, auto& y) { return center(x.first).y < center(y.first).y; });
        for (auto [s2, side] : pieces) {
            // La pièce en mouvement et la pièce traînée ne sont pas dessinées à
            // leur case : elles le seront à la fin, au-dessus de tout.
            if (anim.active && now < anim.t0 + anim.dur && s2 == anim.m.to_sq()) continue;
            if (dragging && s2 == drag_from) continue;
            const char* st = look.winner == side ? "win" : blocked(s2) ? "blocked" : "idle";
            // `now + s2 * 0.29` : chaque pièce démarre son animation à un instant
            // différent, sinon les quatre figurines respireraient en même temps,
            // comme des robots synchronisés.
            draw_piece(piece_sprite(side, s2), side, center(s2), q * 0.4f, 0, now, 1, look.halo[side], st, now + s2 * 0.29, face_left[s2]);
        }
        // [Les flèches de la variante principale et la flèche d'indice.]

        // La pièce en mouvement : interpolée entre sa case de départ et sa case
        // d'arrivée. `k` = avancement 0 → 1 adouci (ease_in_out_cubic : départ et
        // arrivée lents, milieu rapide, comme un objet réel qui accélère puis
        // freine). Elle se soulève en chemin (sin(π·k) : 0 aux deux bouts, 1 au
        // milieu) : un petit arc plutôt qu'une glissade.
        if (anim.active && now < anim.t0 + anim.dur) {
            float k = ease_in_out_cubic(float((now - anim.t0) / anim.dur));
            V2 a = center(anim.m.from_sq()), b = center(anim.m.to_sq());
            V2 p = a + (b - a) * k;
            float lift = std::sin(k * float(M_PI));
            draw_piece(piece_sprite(anim.side, anim.m.to_sq()), anim.side, p + V2{0, -lift * q * 0.12f * anim.height}, q * 0.4f, lift, now, 1, look.halo[anim.side], "move", now - anim.t0,
                       face_left[anim.m.to_sq()]);
        }
        // La pièce traînée suit la souris, au-dessus de tout, et regarde du côté
        // où on l'emmène.
        if (dragging && drag_from >= 0 && (pos.bitboard(me) >> drag_from & 1))
            draw_piece(piece_sprite(me, drag_from), me, drag_pos, q * 0.4f, 1, now, 1, look.halo[me], "move", now, drag_pos.x < center(drag_from).x - 2);
    }
    V2 drag_pos;   // la position de la souris pendant un glisser (mise par la scène)
};
