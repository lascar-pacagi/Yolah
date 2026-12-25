// =============================================================================
//  04_POUVOIRS — changer les règles en cours de partie (app/yolah_app.cpp, @@POWERS)
// =============================================================================
//
//  CE QUE MONTRE CE FICHIER
//  ------------------------
//  Chaque niveau terminé de la campagne débloque un POUVOIR dans « Jouer » :
//  une action utilisable une fois, contre une IA, pour retourner une situation
//  désespérée. Un seul pouvoir par partie, au choix parmi ceux débloqués. Du
//  plus faible au plus fort :
//      1 Tremblement de terre  les pièces bougent d'1 ou 2 cases, quelques trous d'1, au hasard
//      2 Saut libre            une de ses pièces saute sur n'importe quelle case libre (c'est le coup)
//      3 Météores              deux trous où l'on veut
//      4 Échange               une de ses pièces et une pièce adverse échangent leurs places
//      5 Gel                   l'adversaire passe ses deux prochains tours
//      6 Prison                toutes les cases libres autour d'une pièce adverse deviennent des trous
//  Jamais dans la campagne elle-même ni dans les puzzles (ils deviendraient
//  triviaux).
//
//  TROIS LEÇONS DE PROGRAMMATION DE JEUX
//  -------------------------------------
//  1. AVANT DE CHANGER UNE RÈGLE, LISTER LES INVARIANTS. Le reste du programme
//     suppose des choses vraies en permanence : ici, QUATRE pièces par camp
//     (le générateur de coups en prend exactement quatre, les listes de coups
//     ont une taille fixe, celle de quatre pièces : Yolah::MAX_NB_MOVES). Un pouvoir « renfort » (une 5e pièce) aurait
//     fait déborder les IA : la Prison l'a remplacé. Autres invariants gardés :
//     les camps alternent dans l'historique (le Gel est fait de vraies
//     « passes »), et rien avant un pouvoir ne peut être annulé (`undo_floor`).
//  2. SÉPARER « CE QUI EST VRAI » DE « CE QUI EST MONTRÉ ». Un pouvoir change la
//     position À L'INSTANT (les IA peuvent repartir de là) ; seul l'affichage
//     prend son temps (un météore tombe, PUIS le trou apparaît). Les outils :
//     l'heure d'apparition d'un trou dans le futur (`hole_since`), et l'effet
//     `Delayed` qui démarre un effet plus tard (06_effets.cpp).
//  3. UNE INTERACTION EN PLUSIEURS CLICS = UNE PETITE MACHINE À ÉTATS. Deux
//     entiers suffisent : le pouvoir visé (`power_aim`) et le premier choix
//     (`power_pick`).
// =============================================================================


// -----------------------------------------------------------------------------
//  L'ÉTAT DES POUVOIRS DANS LA PARTIE (membres de App::GameState)
// -----------------------------------------------------------------------------
//     int power_used[2] = {0, 0};   // le pouvoir utilisé par chaque camp (1..6, 0 : aucun) : un seul par partie
//     int power_aim = 0;            // le pouvoir en cours de visée (0 : aucun)
//     int power_free[2] = {0, 0};   // les cases libres quand il l'a utilisé (le prix du pouvoir dans l'Exploit)
//     int power_pick = -1;          // sa première case choisie (saut, météores, échange)
//     int frozen[2] = {0, 0};       // les tours que chaque camp doit encore passer (Gel)
//     size_t undo_floor = 0;        // « Annuler » ne remonte pas avant ce coup
//     double shake_t0 = -10;        // l'heure du dernier tremblement (secousse du plateau)
//     bool forced_pass = false;     // la passe en cours est celle d'un camp gelé (le message n'est pas le même)
// Tout est remis à zéro au début de chaque partie (App::launch).


// -----------------------------------------------------------------------------
//  QUAND UN POUVOIR EST-IL PERMIS ?
// -----------------------------------------------------------------------------
// Trois questions emboîtées, une par fonction : on lit chacune facilement.
bool powers_in_game(const App& a) {   // cette partie autorise-t-elle les pouvoirs ?
    const auto& g = a.game;
    // Ni pendant la campagne, ni dans un puzzle, ni sur le plateau 6 × 6 de Bébé Yolah.
    return !g.campaign && !g.puzzle_mode && !is_baby(g.match.start) && (g.slot[0].human() || g.slot[1].human());
}
// Le pouvoir k est débloqué quand le niveau k de la campagne est terminé. Une
// épreuve secrète (l'armure de foudre, @@THUNDER) les débloque tous d'un coup.
// `powers_level` : une option de test (−1 : sans effet).
bool power_unlocked(const App& a, int k) {
    if (a.powers_level >= 0) return a.powers_level >= k;
    return a.settings.thunder_won() || a.settings.camp_level >= k;
}
// Ce camp a-t-il encore un pouvoir à utiliser dans cette partie ?
bool power_ready(const App& a, int side) {
    const auto& g = a.game;
    return powers_in_game(a) && g.slot[side].human() && g.power_used[side] == 0 && power_unlocked(a, 1) && !g.match.over();
}
// … et peut-il l'utiliser MAINTENANT : à son tour, rien en mouvement (on ne
// change pas la position pendant qu'une pièce vole vers sa case), ni gelé, ni
// sur le point de passer (un camp bloqué passe tout seul après un court délai :
// un pouvoir lancé pendant ce délai changerait la position sous la passe).
bool power_can_act(const App& a, int side) {
    const auto& g = a.game;
    return power_ready(a, side) && g.match.to_move() == side && !g.board.animating(a.time) && !g.over &&
           g.frozen[side] == 0 && !must_pass(g.match.pos, g.match.walls);
}


// -----------------------------------------------------------------------------
//  LA VISÉE : QUELLES CASES SONT PERMISES ?
// -----------------------------------------------------------------------------
// Les cases libres autour d'une case : un bitboard des 8 voisines, filtré par
// les cases libres. Les bitboards (un uint64_t, un bit par case) rendent ces
// calculs d'ensembles très simples : & pour l'intersection, | pour l'union.
uint64_t free_around(const Yolah& y, int sq) {
    uint64_t b = 0;
    for (int df = -1; df <= 1; df++)
        for (int dr = -1; dr <= 1; dr++) {
            const int f = sq_file(sq) + df, r = sq_rank(sq) + dr;
            if ((df || dr) && f >= 0 && f < 8 && r >= 0 && r < 8) b |= uint64_t(1) << (r * 8 + f);
        }
    return b & y.free_squares();
}
// Les cibles valides selon le pouvoir visé et l'étape : la scène les entoure
// d'un anneau, et un clic ailleurs est ignoré. UNE seule fonction pour l'aide
// visuelle ET la vérification : elles ne peuvent pas se contredire.
uint64_t power_targets(const App& a) {
    const auto& g = a.game;
    const Yolah& y = g.match.pos;
    const int me = y.current_player();
    switch (g.power_aim) {
    case 2: return g.power_pick < 0 ? y.bitboard(me) : y.free_squares();      // saut : une de mes pièces, puis une case libre
    case 3: return y.free_squares() & ~(g.power_pick >= 0 ? uint64_t(1) << g.power_pick : 0);   // météores : deux cases libres distinctes
    case 4: return g.power_pick < 0 ? y.bitboard(me) : y.bitboard(1 - me);  // échange : une de mes pièces, puis une adverse
    case 6: {                                                                 // prison : une pièce adverse qui a encore une sortie
        uint64_t t = 0;
        for (uint64_t b = y.bitboard(1 - me); b; b &= b - 1)
            if (free_around(y, std::countr_zero(b))) t |= b & -b;            // b & −b : le bit le plus bas seul
        return t;
    }
    default: return 0;
    }
}
// Un pouvoir choisi dans la barre : le tremblement et le gel agissent tout de
// suite, les autres passent en visée.
void power_start(App& a, int k) {
    auto& g = a.game;
    if (k == 1) power_quake(a);
    else if (k == 5) power_freeze(a);
    else { g.power_aim = k; g.power_pick = -1; g.board.selected = -1; }
}
// Un clic sur le plateau pendant la visée : la machine à états avance.
// (Échap ou un clic droit la remettent à zéro : voir scene_game.)
void power_click(App& a, int sq) {
    auto& g = a.game;
    if (sq < 0 || !(power_targets(a) >> sq & 1)) return;   // pas une cible : on ignore
    switch (g.power_aim) {
    case 2: if (g.power_pick < 0) g.power_pick = sq; else power_leap(a, g.power_pick, sq); break;
    case 3: if (g.power_pick < 0) g.power_pick = sq; else power_meteors(a, g.power_pick, sq); break;
    case 4: if (g.power_pick < 0) g.power_pick = sq; else power_swap(a, g.power_pick, sq); break;
    case 6: power_prison(a, sq); break;
    default: break;
    }
}


// -----------------------------------------------------------------------------
//  MODIFIER LA POSITION, PROPREMENT
// -----------------------------------------------------------------------------
// La nouvelle position garde les scores et le camp au trait : seuls les pièces
// et les trous changent. `token++` : la position a changé, toute recherche
// d'IA ou d'analyse lancée sur l'ancienne sera ignorée (03_ia.cpp).
void power_set_position(App& a, uint64_t black, uint64_t white, uint64_t holes) {
    auto& g = a.game;
    Yolah y = g.match.pos;
    const auto [sb, sw] = y.score();
    y.set_state(black, white, holes, uint16_t(sb), uint16_t(sw), y.nb_plies());
    g.match.pos = y;
    g.token++;
}
// Après chaque pouvoir : il est consommé (plus aucun autre dans la partie), on
// sort de la visée, et l'annulation ne remontera pas au-delà de ce point —
// l'historique des coups ne permet pas de « défaire » un pouvoir.
void power_done(App& a, int k) {
    auto& g = a.game;
    g.power_used[g.match.to_move()] = k;
    // Utilisé tôt, un pouvoir vaut plus cher : le nombre de cases libres de cet
    // instant est gardé pour le calcul de l'Exploit, à la fin de la partie.
    g.power_free[g.match.to_move()] = std::popcount(g.match.pos.free_squares());
    g.power_aim = 0;
    g.power_pick = -1;
    g.board.selected = -1;
    g.undo_floor = g.match.history.size();
    // Son nom, en haut du plateau (au centre, il cacherait l'effet).
    a.notify_at(POWERS[k - 1].name, {g.board.area.center().x, g.board.area.y + g.board.sq() * 0.4f});
}
// Un générateur aléatoire propre aux pouvoirs, initialisé par l'horloge du
// système : le tremblement ne doit pas être le même à chaque lancement.
std::mt19937& power_rng() { static std::mt19937 r{std::random_device{}()}; return r; }
// Une case qui se brise dans un effet de pouvoir : à la manière du thème, MAIS
// sans la partie qui assombrit toute la fenêtre (le trou noir du thème Espace).
// Une case : un clignement ; douze à la fois : un écran noir. Des effets conçus
// seuls doivent être vérifiés ensemble.
std::unique_ptr<Shatter> power_shatter(App& a, int sq, float power) {
    auto e = std::make_unique<Shatter>(a.game.board.center(sq), a.game.board.sq(), a.game_theme(), power, power_rng());
    e->window_fx = false;
    return e;
}


// -----------------------------------------------------------------------------
//  1. LE TREMBLEMENT DE TERRE
// -----------------------------------------------------------------------------
// « Autour de la position actuelle », pas une position au hasard : chaque pièce
// glisse d'1 ou 2 cases vers une case libre (ou reste, 1 fois sur 5), jamais à
// travers un mur ; environ un tiers de min(trous, cases libres) glisse d'une
// case. Les nombres de pièces et de trous ne changent pas. Si le hasard n'a
// rien bougé, on recommence (au plus 20 fois).
// Trois couches d'animation : la SECOUSSE du plateau (scene_game décale sa
// boîte de deux sinus qui s'amortissent en 1 s), les CREVASSES dans le sol
// (dessinées sous les pièces : `ground_fx`), et les pièces qui SAUTENT vers
// leurs nouvelles cases (`set_slides`, après 0,35 s de secousse).
void power_quake(App& a) {
    auto& g = a.game;
    auto& rng = power_rng();
    std::uniform_real_distribution<float> U(0, 1);
    const Yolah& y = g.match.pos;
    uint64_t bb[2] = {y.bitboard(BLACK), y.bitboard(WHITE)}, holes = y.empty_bitboard();
    std::vector<BoardView::Slide> slides;
    std::vector<int> new_holes;
    for (int attempt = 0; attempt < 20 && slides.empty() && new_holes.empty(); attempt++) {
        bb[0] = y.bitboard(BLACK); bb[1] = y.bitboard(WHITE); holes = y.empty_bitboard();
        slides.clear(); new_holes.clear();
        // Les pièces dans un ordre aléatoire (sinon celles des petites cases
        // choisiraient toujours en premier). Chacune voit les cases déjà prises
        // par les pièces déplacées avant elle : deux pièces ne finissent jamais
        // sur la même case.
        std::vector<std::pair<int, int>> pieces;
        for (int side : {BLACK, WHITE})
            for (uint64_t b = bb[side]; b; b &= b - 1) pieces.push_back({std::countr_zero(b), side});
        std::shuffle(pieces.begin(), pieces.end(), rng);
        for (auto [sq, side] : pieces) {
            if (U(rng) < 0.2f) continue;
            const uint64_t taken = bb[0] | bb[1] | holes;
            std::vector<int> cand;
            for (int df = -2; df <= 2; df++)
                for (int dr = -2; dr <= 2; dr++) {
                    const int f = sq_file(sq) + df, r = sq_rank(sq) + dr;
                    if (!(df || dr) || f < 0 || f > 7 || r < 0 || r > 7 || (taken >> (r * 8 + f) & 1)) continue;
                    // 2 cases seulement par-dessus une case libre : jamais à travers un mur
                    if ((std::abs(df) == 2 || std::abs(dr) == 2) && !(free_around(y, sq) & free_around(y, r * 8 + f) & ~taken)) continue;
                    cand.push_back(r * 8 + f);
                }
            if (cand.empty()) continue;
            const int to = cand[rng() % cand.size()];
            bb[side] ^= (uint64_t(1) << sq) | (uint64_t(1) << to);   // XOR des deux bits : la pièce quitte sq, arrive en to
            slides.push_back({sq, to, side, 0.9f + 0.6f * U(rng), (U(rng) - 0.5f) * 0.8f});   // hauteur et courbure d'arc variées
        }
        // Environ un tiers de min(trous, cases libres) glisse vers une case libre voisine : un
        // tiers des trous en début de partie, mais pas en fin de partie (avant : un tiers de 40
        // trous, soit 13 cases rouvertes pour 12 libres ; le perdant récupérait le plateau).
        std::vector<int> hs;
        for (uint64_t b = y.empty_bitboard(); b; b &= b - 1) hs.push_back(std::countr_zero(b));
        std::shuffle(hs.begin(), hs.end(), rng);
        int to_move = int(0.35f * float(std::min(int(hs.size()), std::popcount(y.free_squares()))) + U(rng));
        for (int h : hs) {
            if (to_move <= 0) break;
            const uint64_t taken = bb[0] | bb[1] | holes;
            std::vector<int> cand;
            for (int df = -1; df <= 1; df++)
                for (int dr = -1; dr <= 1; dr++) {
                    const int f = sq_file(h) + df, r = sq_rank(h) + dr;
                    if ((df || dr) && f >= 0 && f < 8 && r >= 0 && r < 8 && !(taken >> (r * 8 + f) & 1)) cand.push_back(r * 8 + f);
                }
            if (cand.empty()) continue;
            const int to = cand[rng() % cand.size()];
            holes ^= (uint64_t(1) << h) | (uint64_t(1) << to);
            new_holes.push_back(to);
            to_move--;
        }
    }
    holes &= ~(bb[0] | bb[1]);   // garde-fou : jamais une pièce sur un trou
    power_set_position(a, bb[0], bb[1], holes);
    const double now = a.time;
    const Theme& th = a.game_theme();
    g.shake_t0 = now;                                     // la secousse
    a.audio.play("power_quake");                          // chaque pouvoir a son bruit, calé sur les instants de son animation
    g.board.set_slides(slides, now + 0.35, 0.75);         // les pièces sautent quand la secousse est lancée
    for (int h : new_holes) g.board.hole_since[h] = now + 0.6;   // les nouveaux trous s'ouvrent après
    // Les crevasses, dans la couche « sol » du plateau (sous les pièces), aux
    // couleurs du thème : un gouffre sombre, une lèvre éclairée.
    g.board.ground_fx.add(std::make_unique<Cracks>(g.board.area, mix(th.hole, hex(0x05060a), 0.6f), mix(th.light, hex(0xffffff), 0.35f), rng));
    for (int i = 0; i < 7; i++)   // des débris, à la manière du thème, échelonnés dans le temps
        a.fx.add(std::make_unique<Delayed>(0.05f + 0.09f * i, power_shatter(a, int(rng() % 64), 0.6f)));
    for (int h : new_holes) a.fx.add(std::make_unique<Delayed>(0.6f, power_shatter(a, h, 0.7f)));
    power_done(a, 1);
}


// -----------------------------------------------------------------------------
//  2. LE SAUT LIBRE
// -----------------------------------------------------------------------------
// C'est un VRAI coup (un point, un trou sur la case de départ), seulement pas
// limité aux lignes droites : on passe par `play_move` comme pour un coup
// normal, puis on remplace son animation par un vrai bond de 1,3 s (le plateau
// le dessine en trois phases : accroupi, vol bras levés, atterrissage écrasé :
// voir BoardView::draw dans l'app, « anim.height > 1.5 »).
void power_leap(App& a, int from, int to) {
    auto& g = a.game;
    const Move m{Square(from), Square(to)};
    const float q = g.board.sq();
    power_done(a, 2);
    a.mute_move = true;                          // pas le petit bruit d'un coup ordinaire au décollage :
    a.play_move(m);
    a.mute_move = false;
    a.audio.play("power_leap");                  // celui du saut, dont l'atterrissage tombe à 1,07 s
    g.board.anim.dur = 1.3;
    g.board.anim.height = 2.2f;                  // le sommet de l'arc : 2,2 cases au-dessus du plateau
    g.board.hole_since[from] = a.time + 0.21;    // la case cède au décollage, pas sous la pièce accroupie
    // La traînée suit EXACTEMENT le même chemin que la pièce (même formule,
    // même début, même durée), sinon l'œil verrait les étincelles à côté.
    a.fx.add(std::make_unique<Delayed>(0.21f, std::make_unique<Trail>(g.board.center(from), g.board.center(to), q, 2.2f, 0, 0.86f, a.game_theme().accent)));
    a.fx.add(std::make_unique<Delayed>(1.07f, std::make_unique<Ripple>(g.board.center(to), q * 0.3f, q * 1.4f, a.game_theme().accent)));
    a.fx.add(std::make_unique<Delayed>(1.07f, power_shatter(a, to, 0.3f)));   // petit : la pièce doit rester visible
    g.undo_floor = g.match.history.size();       // le saut lui-même ne s'annule pas non plus
}


// -----------------------------------------------------------------------------
//  3. LES MÉTÉORES
// -----------------------------------------------------------------------------
// La règle : deux trous, tout de suite. Le spectacle : deux météores qui
// tombent à 0,25 s d'écart, et chaque trou n'apparaît qu'à l'impact (son heure
// d'apparition est mise dans le futur), avec un éclat et une onde.
void power_meteors(App& a, int s1, int s2) {
    auto& g = a.game;
    const Yolah& y = g.match.pos;
    power_set_position(a, y.bitboard(BLACK), y.bitboard(WHITE), y.empty_bitboard() | (uint64_t(1) << s1) | (uint64_t(1) << s2));
    const double now = a.time;
    const float q = g.board.sq();
    const Theme& th = a.game_theme();
    const Rgba fire = mix(hex(0xff8a3a), th.accent, 0.35f);   // un feu teinté par le thème
    a.audio.play("power_meteors");   // ses impacts à 0,5 et 0,75 s, comme ci-dessous
    int i = 0;
    for (int sq : {s1, s2}) {
        const float d = 0.25f * i++;
        g.board.hole_since[sq] = now + d + 0.5;
        a.fx.add(std::make_unique<Delayed>(d, std::make_unique<Meteor>(g.board.center(sq), q, fire)));
        a.fx.add(std::make_unique<Delayed>(d + 0.5f, power_shatter(a, sq, 1.0f)));
        a.fx.add(std::make_unique<Delayed>(d + 0.5f, std::make_unique<Ripple>(g.board.center(sq), q * 0.3f, q * 1.6f, fire)));
    }
    g.shake_t0 = now + 0.4;   // une secousse aux impacts
    power_done(a, 3);
}


// -----------------------------------------------------------------------------
//  4. L'ÉCHANGE (la téléportation)
// -----------------------------------------------------------------------------
// Les deux pièces ne se déplacent pas : chacune se dissout sur place pendant
// que l'autre apparaît, dans une colonne de lumière scintillante (comme un
// téléporteur de science-fiction). Le plateau fait un fondu enchaîné des deux
// figurines (`set_morph`) ; l'effet `Transporter` dessine la colonne.
void power_swap(App& a, int mine, int his) {
    auto& g = a.game;
    const Yolah& y = g.match.pos;
    const int me = y.current_player();
    const uint64_t m = uint64_t(1) << mine, h = uint64_t(1) << his;
    uint64_t bb[2] = {y.bitboard(BLACK), y.bitboard(WHITE)};
    bb[me] = (bb[me] & ~m) | h;                // ma pièce passe de `mine` à `his`
    bb[1 - me] = (bb[1 - me] & ~h) | m;        // la sienne de `his` à `mine`
    power_set_position(a, bb[0], bb[1], y.empty_bitboard());
    const double now = a.time;
    const float q = g.board.sq();
    g.board.set_morph(mine, his, now, 1.6);
    a.audio.play("power_swap");
    const Rgba beam = mix(hex(0x9ad8ff), a.game_theme().accent, 0.3f);
    for (int sq : {mine, his}) {
        a.fx.add(std::make_unique<Transporter>(g.board.center(sq), q, 1.9f, beam, power_rng()));
        a.fx.add(std::make_unique<Delayed>(1.6f, std::make_unique<Ripple>(g.board.center(sq), q * 0.3f, q * 1.0f, beam)));
    }
    power_done(a, 4);
}


// -----------------------------------------------------------------------------
//  5. LE GEL
// -----------------------------------------------------------------------------
// La règle est faite de PASSES ordinaires : pendant deux tours, la logique de
// partie fait passer l'adversaire au lieu de le faire réfléchir (voir l'extrait
// plus bas). L'historique continue d'alterner les camps, comme partout ailleurs
// dans le programme. Le spectacle : un éclair, de la glace qui éclate, puis
// les figurines bleuies et figées dans un bloc de glace (BoardView, `Look::frozen` :
// une teinte par SDL_SetTextureColorMod, une image fixe de l'animation, et par-
// dessus une image de glace générée hors ligne par app/tools/fx/ice_block.py).
void power_freeze(App& a) {
    auto& g = a.game;
    const int me = g.match.to_move();
    g.frozen[1 - me] = 2;
    const float q = g.board.sq();
    for (uint64_t b = g.match.pos.bitboard(1 - me); b; b &= b - 1)
        a.fx.add(std::make_unique<FrostBurst>(g.board.center(std::countr_zero(b)), q, power_rng()));
    a.fx.add(std::make_unique<Flash>(Box{0, 0, float(a.w), float(a.h)}));
    a.audio.play("power_freeze");
    power_done(a, 5);
}
void power_thaw(App& a, int side) {   // le dégel : la glace éclate une dernière fois
    auto& g = a.game;
    const float q = g.board.sq();
    for (uint64_t b = g.match.pos.bitboard(side); b; b &= b - 1)
        a.fx.add(std::make_unique<FrostBurst>(g.board.center(std::countr_zero(b)), q, power_rng()));
    a.notify_at(strf("%s dégèlent.", side_name(side)), g.board.area.center());
}
// Dans game_logic, AVANT la passe ordinaire : le camp gelé passe, après 0,7 s
// (le temps de voir qu'il est gelé). `forced_pass` empêche le message « ne
// peuvent plus bouger » (ils pourraient bouger : ils sont gelés).
//
//     if (g.frozen[side] > 0) {
//         if (g.pass_at < 0) g.pass_at = a.time + 0.7;
//         if (a.time >= g.pass_at) {
//             g.pass_at = -1;
//             g.frozen[side]--;
//             g.forced_pass = true;
//             a.play_move(Move::none());
//             g.forced_pass = false;
//             g.undo_floor = g.match.history.size();
//             if (g.frozen[side] == 0) power_thaw(a, side);
//             else a.notify_at(strf("%s sont gelés : ils passent.", side_name(side)), g.board.area.center());
//         }
//         return;
//     }
//     // Un camp bloqué passe ensuite tout seul, après 0,8 s la première fois (le
//     // temps de lire le message), même s'il lui reste un pouvoir : un pouvoir
//     // s'utilise à un tour où l'on peut encore jouer (power_can_act).
//     if (must_pass(g.match.pos, g.match.walls)) { … a.play_move(Move::none()); … return; }


// -----------------------------------------------------------------------------
//  6. LA PRISON
// -----------------------------------------------------------------------------
// La règle : toutes les cases libres autour de la pièce visée deviennent des
// trous ; elle est enfermée pour le reste de la partie. Le spectacle : une cage
// de lumière qui se referme (cercle de runes, barreaux qui tombent, anneau qui
// ferme), PUIS les trous qui s'ouvrent un à un autour.
void power_prison(App& a, int his) {
    auto& g = a.game;
    const Yolah& y = g.match.pos;
    const uint64_t ring = free_around(y, his);
    power_set_position(a, y.bitboard(BLACK), y.bitboard(WHITE), y.empty_bitboard() | ring);
    const double now = a.time;
    const float q = g.board.sq();
    const Theme& th = a.game_theme();
    a.fx.add(std::make_unique<Cage>(g.board.center(his), q, mix(hex(0xffd75a), th.accent, 0.35f)));
    a.audio.play("power_prison");   // la porte quand les barreaux se plantent, le verrou quand les trous s'ouvrent
    int i = 0;
    for (uint64_t b = ring; b; b &= b - 1, i++) {
        const int sq = std::countr_zero(b);
        const float d = 0.9f + 0.08f * i;      // une fois la cage fermée, l'un après l'autre
        g.board.hole_since[sq] = now + d;
        a.fx.add(std::make_unique<Delayed>(d, power_shatter(a, sq, 0.8f)));
    }
    power_done(a, 6);
}


// -----------------------------------------------------------------------------
//  LA CAGE : la profondeur sans tampon de profondeur
// -----------------------------------------------------------------------------
// La cage entoure la pièce : les barreaux de DERRIÈRE doivent être cachés par
// la pièce, ceux de DEVANT la cacher. En 2D, on dessine en deux fois : les
// barreaux dont l'angle les place derrière (sin < 0, plus haut à l'écran), puis
// la lueur, puis ceux de devant. La pièce, déjà dessinée par le plateau, se
// trouve ainsi entre les deux. Chaque barreau tombe à son tour (départ décalé
// de 0,05 s) et lance une étincelle à l'impact. `at` place un point de
// l'anneau sur une ELLIPSE : le plateau est vu un peu d'en haut, un cercle au
// sol paraît aplati (facteur 0,45).
struct Cage : Effect {
    V2 c; float q, t = 0, dur = 1.8f; Rgba col;
    static constexpr int BARS = 8;
    Cage(V2 c, float q, Rgba col) : c(c), q(q), col(col) {}
    bool update(float dt) override { t += dt; return t < dur; }
    V2 at(float a, float r, float h) const { return c + V2{std::cos(a) * r, std::sin(a) * r * 0.45f - h + q * 0.22f}; }
    void draw(TextEngine&) override {
        const float fade = 1 - clamp01((t - 1.3f) / 0.5f);
        const float r = q * 0.52f, top_h = q * 1.0f;
        // le cercle de runes, qui se resserre au sol (de 2,4 fois à 1 fois le rayon)
        const float rk = ease_out_cubic(clamp01(t / 0.45f)), rr = r * (2.4f - 1.4f * rk);
        for (int i = 0; i < 24; i++) {
            const float a0 = i * 6.2832f / 24 + t * 1.5f, a1 = a0 + 0.17f;
            draw::line(at(a0, rr, 0), at(a1, rr, 0), q * 0.035f, with_alpha(col, 0.85f * rk * fade));
            if (i % 3 == 0) draw::line(at(a0, rr * 0.88f, 0), at(a0, rr * 1.12f, 0), q * 0.025f, with_alpha(hex(0xffffff), 0.7f * rk * fade));
        }
        auto bar = [&](int i) {
            const float a = i * 6.2832f / BARS - 1.5708f;
            const float start = 0.3f + 0.05f * i, k = ease_in_out_cubic(clamp01((t - start) / 0.28f));
            if (k <= 0) return;
            const float drop = (1 - k) * q * 2.5f;   // il tombe de 2,5 cases
            const V2 bot = at(a, r, -0.0f) - V2{0, drop}, topp = at(a, r, top_h) - V2{0, drop};
            draw::line(bot, topp, q * 0.11f, with_alpha(col, 0.35f * fade));                // un halo large…
            draw::line(bot, topp, q * 0.05f, with_alpha(hex(0xfff6d8), 0.95f * fade));      // … et un cœur clair : une barre lumineuse
            if (k >= 1 && t < start + 0.45f) {       // l'étincelle de l'impact
                const float sk = (t - start - 0.28f) / 0.17f;
                draw::circle(bot, q * 0.16f * (1 - sk), with_alpha(hex(0xffffff), 0.8f * (1 - sk)), with_alpha(col, 0), q * 0.08f);
            }
        };
        for (int i = 0; i < BARS; i++) if (std::sin(i * 6.2832f / BARS - 1.5708f) < 0) bar(i);    // derrière
        const float ck = clamp01((t - 0.75f) / 0.2f);   // l'anneau du haut, quand les barreaux sont plantés
        if (ck > 0)
            for (int i = 0; i < 32; i++) {
                const float a0 = i * 6.2832f / 32, a1 = a0 + 6.2832f / 32;
                draw::line(at(a0, r, top_h), at(a1, r, top_h), q * 0.05f, with_alpha(hex(0xfff6d8), ck * fade));
            }
        draw::circle(c, q * 0.6f, with_alpha(col, 0.3f * ck * fade), with_alpha(col, 0), q * 0.3f);
        for (int i = 0; i < BARS; i++) if (std::sin(i * 6.2832f / BARS - 1.5708f) >= 0) bar(i);   // devant
    }
};
