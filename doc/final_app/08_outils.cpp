// =============================================================================
//  08_OUTILS — les petites briques utilisées partout
//             (app/yolah_app.cpp, @@UTIL, @@ENGINE, @@DRAW, @@TEXT, @@UI)
// =============================================================================
//
//  CE QUE MONTRE CE FICHIER
//  ------------------------
//  Les autres fichiers emploient sans les expliquer une dizaine de types et de
//  fonctions très simples. Les voici. Ce fichier se CONSULTE quand un nom est inconnu ;
//  la seule partie à lire en entier est la 6, sur les boutons.
//
//      1. V2, Box, Rgba        un point, un rectangle, une couleur
//      2. ease_…, now_seconds  le temps et les animations
//      3. BLACK, sq_file…      les cases et les coups légaux
//      4. Match                une partie : la position et son historique
//      5. draw::, TextEngine   dessiner une forme, écrire un texte
//      6. Ui                   un bouton (à lire en entier)
//      7. Lexique              les autres noms, une ligne chacun
//
//  LE REPÈRE DE L'ÉCRAN
//  --------------------
//  L'origine est en haut à gauche, et y augmente vers le BAS (comme on lit une page, et à
//  l'inverse des mathématiques). L'unité est le pixel.
//
//      (0, 0) ───────► x
//        │      ┌────────────┐
//        │      │ Box        │ h
//        ▼      └────────────┘
//        y            w
// =============================================================================


// -----------------------------------------------------------------------------
//  1. UN POINT, UN RECTANGLE, UNE COULEUR
// -----------------------------------------------------------------------------
// Un point de l'écran, ou un déplacement (« 10 pixels vers la droite »).
struct V2 {
    float x = 0, y = 0;
};
// Ces fonctions permettent d'écrire `centre + direction * 3.0f` au lieu de calculer x puis y.
inline V2 operator+(V2 a, V2 b) { return {a.x + b.x, a.y + b.y}; }
inline V2 operator-(V2 a, V2 b) { return {a.x - b.x, a.y - b.y}; }
inline V2 operator*(V2 a, float k) { return {a.x * k, a.y * k}; }
inline float dot(V2 a, V2 b) { return a.x * b.x + a.y * b.y; }
inline float length(V2 a) { return std::sqrt(dot(a, a)); }   // Pythagore : √(x² + y²)
inline V2 normalized(V2 a) {   // la même direction, de longueur 1 (un vecteur nul reste nul : pas de division par 0)
    float l = length(a);
    return l > 1e-6f ? a * (1.0f / l) : V2{0, 0};
}
inline V2 perp(V2 a) { return {-a.y, a.x}; }   // tourné d'un quart de tour : l'épaisseur d'un trait

// Un rectangle droit. (x, y) est son coin en HAUT à gauche.
struct Box {
    float x = 0, y = 0, w = 0, h = 0;
    // Le point p est-il dedans ? C'est ainsi qu'on sait si la souris est sur un bouton.
    // `>=` d'un côté, `<` de l'autre : un point sur le bord commun de deux boutons voisins
    // n'appartient qu'à un seul.
    bool contains(V2 p) const { return p.x >= x && p.x < x + w && p.y >= y && p.y < y + h; }
    V2 center() const { return {x + w * 0.5f, y + h * 0.5f}; }
    // Le même rectangle rétréci de d pixels de chaque côté (agrandi si d est négatif).
    Box inset(float d) const { return {x + d, y + d, w - 2 * d, h - 2 * d}; }
    float right() const { return x + w; }
    float bottom() const { return y + h; }
    SDL_FRect frect() const { return {x, y, w, h}; }   // le même, dans le type de SDL
};

// Une couleur : rouge, vert, bleu, de 0 à 255, et `a` (alpha) l'opacité : 0 invisible,
// 255 opaque.
struct Rgba {
    uint8_t r = 0, g = 0, b = 0, a = 255;
};
// hex(0xf2b45a) : la couleur écrite comme sur le Web, deux chiffres hexadécimaux par
// composante. `rgb >> 16` amène le rouge (f2) dans les 8 bits du bas, `uint8_t` ne garde
// que ces 8 bits ; de même le vert (b4) avec `>> 8`, et le bleu (5a) y est déjà.
constexpr Rgba hex(uint32_t rgb, uint8_t a = 255) {
    return {uint8_t(rgb >> 16), uint8_t(rgb >> 8), uint8_t(rgb), a};
}
// Ramène t entre 0 et 1.
inline float clamp01(float t) { return t < 0 ? 0 : (t > 1 ? 1 : t); }
// « Interpolation linéaire » : a si t = 0, b si t = 1, le milieu si t = 0,5.
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
// Le mélange de deux couleurs, composante par composante (+ 0.5f : pour arrondir au plus
// proche, car convertir en entier coupe la partie décimale).
inline Rgba mix(Rgba a, Rgba b, float t) {
    t = clamp01(t);
    return {uint8_t(lerpf(a.r, b.r, t) + 0.5f), uint8_t(lerpf(a.g, b.g, t) + 0.5f),
            uint8_t(lerpf(a.b, b.b, t) + 0.5f), uint8_t(lerpf(a.a, b.a, t) + 0.5f)};
}
// La même couleur, k fois moins opaque : with_alpha(c, 0.5f) est à moitié transparente.
inline Rgba with_alpha(Rgba c, float k) { return {c.r, c.g, c.b, uint8_t(clamp01(k * c.a / 255.0f) * 255.0f + 0.5f)}; }
// Plus claire (k > 0 : vers le blanc) ou plus sombre (k < 0 : vers le noir).
inline Rgba shade(Rgba c, float k) {
    return k >= 0 ? mix(c, Rgba{255, 255, 255, c.a}, k) : mix(c, Rgba{0, 0, 0, c.a}, -k);
}


// -----------------------------------------------------------------------------
//  2. LE TEMPS ET LES ANIMATIONS
// -----------------------------------------------------------------------------
// Les secondes écoulées depuis le démarrage de SDL (qui les donne en nanosecondes).
inline double now_seconds() { return SDL_GetTicksNS() * 1e-9; }

// Une animation avance de t = 0 (début) à t = 1 (fin). À vitesse constante, elle paraît
// mécanique : dans la réalité, un objet accélère et freine. Ces fonctions déforment t :
// elles partent de 0, arrivent à 1, mais pas tout droit.
//
//      t                     0     0,25   0,5    0,75   1
//      ease_out_cubic        0     0,58   0,88   0,98   1     part vite, puis freine
//      ease_in_out_cubic     0     0,06   0,50   0,94   1     démarre et finit en douceur
//      ease_out_back         0     0,82   1,09   1,06   1     dépasse le but, puis y revient
//
// Usage :  position = départ + (arrivée − départ) × ease_out_cubic(temps écoulé / durée)
inline float ease_out_cubic(float t) { t = clamp01(t); return 1 - std::pow(1 - t, 3.0f); }
inline float ease_in_out_cubic(float t) {
    t = clamp01(t);
    return t < 0.5f ? 4 * t * t * t : 1 - std::pow(-2 * t + 2, 3.0f) / 2;
}
inline float ease_out_back(float t) {
    t = clamp01(t);
    const float c1 = 1.70158f, c3 = c1 + 1;   // la valeur classique : un dépassement de 10 %
    return 1 + c3 * std::pow(t - 1, 3.0f) + c1 * std::pow(t - 1, 2.0f);
}


// -----------------------------------------------------------------------------
//  3. LES CASES ET LES COUPS
// -----------------------------------------------------------------------------
// Le moteur (`Yolah`, game/game.h) numérote les cases de 0 (a1) à 63 (h8), ligne par
// ligne : a1 = 0, b1 = 1, … h1 = 7, a2 = 8… La colonne est donc le reste de la division
// par 8 (les 3 bits du bas : `& 7`), la rangée le quotient (`>> 3`).
// Exemple : c4 = 26 ; 26 & 7 = 2 (la colonne c), 26 >> 3 = 3 (la 4e rangée).
constexpr int BLACK = Yolah::BLACK, WHITE = Yolah::WHITE;
inline int sq_file(int s) { return s & 7; }
inline int sq_rank(int s) { return s >> 3; }

// Les coups légaux du camp qui doit jouer. S'il ne peut plus bouger, la liste ne contient
// que Move::none(), la « passe » : jouer ce coup, c'est donner la main à l'adversaire.
// `walls` : seulement dans certains puzzles, des cases interdites à un camp (sinon nullptr).
std::vector<Move> legal_moves(const Yolah& y, const TargetRules* walls = nullptr) {
    Yolah::MoveList ml;
    if (walls) walls->moves(y, ml);
    else y.moves(ml);
    return {ml.begin(), ml.end()};
}
bool must_pass(const Yolah& y, const TargetRules* walls = nullptr) {
    auto v = legal_moves(y, walls);
    return v.size() == 1 && v[0] == Move::none();
}
bool is_legal(const Yolah& y, Move m, const TargetRules* walls = nullptr) {
    for (Move x : legal_moves(y, walls))
        if (x == m) return true;
    return false;
}


// -----------------------------------------------------------------------------
//  4. UNE PARTIE
// -----------------------------------------------------------------------------
// `Yolah` ne connaît que la position présente. `Match` y ajoute le départ et la liste des
// coups : de quoi annuler, et afficher la partie jouée. Rien sur l'écran ici : c'est ce
// qui est VRAI (le plateau dessiné est BoardView, 02_plateau.cpp).
class Match {
public:
    Yolah start, pos;                     // la position de départ, la position actuelle
    std::vector<Move> history;            // les coups joués, dans l'ordre (passes comprises)
    const TargetRules* walls = nullptr;   // les cases interdites d'un puzzle (nullptr : aucune)
    bool stopped = false;                 // arrêtée avant la fin (un puzzle dont l'issue est déjà certaine)

    void reset(const Yolah& s = Yolah()) {   // une nouvelle partie ; Yolah() est le départ normal
        start = pos = s;
        history.clear();
        stopped = false;
    }
    void play(Move m) {
        pos.play(m);
        history.push_back(m);
    }
    bool undo() {                         // annule le dernier coup ; false s'il n'y en a pas
        stopped = false;
        if (history.empty()) return false;
        pos.undo(history.back());
        history.pop_back();
        return true;
    }
    bool over() const { return stopped || (walls ? walls->over(pos) : pos.game_over()); }
    int to_move() const { return pos.current_player(); }   // BLACK ou WHITE
    int score(int side) const {
        auto [b, w] = pos.score();
        return side == BLACK ? b : w;
    }
    int winner() const {                  // BLACK, WHITE, ou -1 pour une égalité
        int b = score(BLACK), w = score(WHITE);
        return b > w ? BLACK : (w > b ? WHITE : -1);
    }
    // Le camp qui a joué history[i]. Les camps alternent toujours (une passe compte pour
    // un coup) : la parité suffit.
    int side_of(size_t i) const { return (start.nb_plies() + i) % 2 == 0 ? BLACK : WHITE; }
    // …
};


// -----------------------------------------------------------------------------
//  5. DESSINER ET ÉCRIRE
// -----------------------------------------------------------------------------
// SDL sait dessiner des triangles et des images, pas des ronds ni des rectangles à coins
// arrondis. Le groupe `draw::` construit ces formes avec des triangles. Il suffit de
// savoir ce que fait chacune (le code est dans @@DRAW) :
//
//      draw::rect(boîte, couleur)                       un rectangle plein
//      draw::round_box(boîte, rayon, couleur)           les coins arrondis ; avec deux
//                                                       couleurs : un dégradé de haut en bas
//      draw::round_frame(boîte, rayon, épaisseur, c.)   seulement le contour
//      draw::shadow(boîte, rayon, flou, couleur)        une ombre floue, à dessiner AVANT la forme
//      draw::circle(centre, rayon, couleur)             un disque
//      draw::ring(centre, rayon, épaisseur, couleur)    un anneau
//      draw::line(a, b, épaisseur, couleur)             un trait
//      draw::clip(&boîte)                               désormais, rien ne se dessine hors de la
//                                                       boîte (une liste qui défile) ;
//                                                       draw::clip(nullptr) : fin de la limite
//
// Le texte : `a.text` est un TextEngine (@@TEXT). SDL ne sait pas écrire ; chaque lettre
// est une petite image, préparée une fois, puis copiée à l'écran.
//
//      a.text.draw(police, taille, "texte", position, couleur, alignement)
//      a.text.width(police, taille, "texte")            sa largeur en pixels, sans l'écrire
//      a.text.line_height(police, taille)               la hauteur d'une ligne
//      a.text.wrap(police, taille, "texte", largeur)    coupé en lignes de cette largeur au plus
//
// Les polices (Font) et l'alignement (Align) :
enum class Font { Regular, Bold, Black, Title, Mono };
enum class Align { Left, Center, Right };
// Le code est écrit avec les textes FRANÇAIS. En anglais, TextEngine cherche la traduction
// du texte au moment de l'écrire (fonction `tr`, fichier app/assets/i18n/en.json).
// `strf("%d coups", n)` fabrique un texte avec des valeurs, comme printf.


// -----------------------------------------------------------------------------
//  6. UN BOUTON : L'INTERFACE EN « MODE IMMÉDIAT »
// -----------------------------------------------------------------------------
// Dans beaucoup de bibliothèques, un bouton est un OBJET : on le crée, on lui attache une
// fonction à appeler au clic, on le cache, on le détruit. Ici, un bouton n'existe pas : à
// chaque image, la scène appelle une fonction qui le dessine ET répond « vient-on de
// cliquer dessus ? » :
//
//      if (a.ui.button("g_undo", boite, "Annuler")) a.undo_move();
//
// Tout est dans cette ligne : l'endroit, le texte, l'action. Pour faire disparaître le
// bouton, il suffit de ne pas appeler la fonction.
//
// Ce qui se passe quand on clique (60 images par seconde) :
//
//      image     souris             in.down   in.released   button(…) rend
//      1         ailleurs           .         .             false
//      2         sur le bouton      .         .             false   (il s'éclaircit)
//      3 à 8     bouton enfoncé     X         .             false   (il s'enfonce)
//      9         bouton relâché     .         X             TRUE    → la scène agit
//      10        toujours dessus    .         .             false
//
// Il réagit au RELÂCHEMENT : on peut appuyer, changer d'avis, et lâcher ailleurs.

// Les couleurs de l'interface, les mêmes pour tous les plateaux (extrait).
namespace pal {
const Rgba panel = hex(0x1a202b, 235), panel_border = hex(0xffffff, 22), text = hex(0xeef2f7), dim = hex(0x9aa6b6),
           faint = hex(0x5c6878), accent = hex(0xf2b45a), accent2 = hex(0x5ee7ff), good = hex(0x4ade80), bad = hex(0xff6b6b),
           button = hex(0x2a3342), button_hi = hex(0x3a4659);
}

// L'allure d'un bouton : normal ; l'action principale de l'écran (orange) ; discret
// (« Retour ») ; dangereux (rouge : « Supprimer »).
enum class Style { Normal, Primary, Ghost, Danger };

class Ui {
public:
    Ui(TextEngine& t, Input& in) : text(t), in(in) {}
    TextEngine& text;         // pour écrire sur les boutons
    Input& in;                // pour savoir où est la souris (des RÉFÉRENCES : ce sont App::text et App::in)
    float s = 1;              // l'échelle de l'interface, recopiée de App::s à chaque image
    float dt = 0;             // le temps depuis l'image précédente, de même
    bool hovering = false;    // la souris est sur quelque chose de cliquable : SDL_AppIterate montre la main
    std::string focus;        // le champ de texte où l'on écrit ("" : aucun)
    bool blocked = false;     // une fenêtre est ouverte par-dessus : le reste ignore la souris
    // … (l'édition d'un champ de texte)

    // Une valeur qui GLISSE vers 0 ou 1 au lieu d'y sauter : k = anim("mon_id", survolé)
    // vaut 0, puis monte vite vers 1 quand la souris arrive, et redescend quand elle part.
    // À chaque image, on fait une partie du chemin restant (speed × dt : environ un quart à
    // 60 images/s), d'où un mouvement qui ralentit à l'arrivée. `min(1, …)` : jamais plus
    // que le chemin restant, même après une image très longue.
    // C'est la seule mémoire de l'interface, d'où l'identifiant : la valeur est rangée
    // sous ce nom dans `anims_`, et retrouvée à l'image suivante.
    float anim(const std::string& id, bool target, float speed = 14) {
        float& v = anims_[id];                // créée à 0 la première fois
        v += ((target ? 1.0f : 0.0f) - v) * std::min(1.0f, speed * dt);
        return v;
    }
    bool hover(Box b) const { return !blocked && b.contains(in.mouse); }

    bool button(const std::string& id, Box b, const std::string& label, Style st = Style::Normal, bool enabled = true, float font = 20) {
        bool h = enabled && hover(b);         // survolé ? (jamais s'il est désactivé)
        if (h) hovering = true;
        // k : de 0 (souris ailleurs) à 1 (dessus) ; pr : de 0 à 1 quand il est enfoncé (deux
        // fois plus rapide : l'effet doit suivre le doigt).
        float k = anim(id, h), pr = anim(id + "#p", h && in.down, 30);
        // Les couleurs du haut et du bas (un léger dégradé), plus claires quand k monte.
        Rgba top, bottom, fg = pal::text;
        switch (st) {
        case Style::Primary: top = shade(pal::accent, 0.15f + 0.1f * k); bottom = shade(pal::accent, -0.2f + 0.1f * k); fg = hex(0x1a1206); break;
        case Style::Ghost: top = with_alpha(hex(0xffffff), 0.04f + 0.08f * k); bottom = top; break;
        case Style::Danger: top = shade(pal::bad, -0.2f + 0.1f * k); bottom = shade(pal::bad, -0.45f + 0.1f * k); break;
        default: top = mix(pal::button, pal::button_hi, k); bottom = shade(mix(pal::button, pal::button_hi, k), -0.15f); break;
        }
        if (!enabled) { top = with_alpha(top, 0.4f); bottom = with_alpha(bottom, 0.4f); fg = with_alpha(fg, 0.45f); }   // désactivé : pâle
        // Le bouton dessiné (bb) se soulève d'un pixel quand on le survole, descend de deux
        // quand on appuie. La zone sensible (b), elle, ne bouge pas : sinon le bouton
        // pourrait s'échapper de sous la souris, revenir, et trembler.
        Box bb = b;
        bb.y += 2 * s * pr - s * k;
        draw::shadow({bb.x, bb.y + 3 * s, bb.w, bb.h}, 10 * s, 10 * s, hex(0x000000, 70));
        draw::round_box(bb, 10 * s, top, bottom);
        if (st != Style::Primary) draw::round_frame(bb, 10 * s, 1, with_alpha(hex(0xffffff), 0.06f + 0.1f * k));
        float fs = font * s;
        // Le texte, centré (0,42 et non 0,5 : à l'œil, les lettres paraissent alors au milieu).
        text.draw(Font::Bold, fs, label, {bb.center().x, bb.center().y - text.line_height(Font::Bold, fs) * 0.42f}, fg, Align::Center);
        return h && in.released;              // cliqué : relâché cette image, la souris dessus
    }

    // Les autres éléments suivent le même modèle (dessiner, puis répondre) :
    //      ui.toggle(id, boîte, "Son", valeur)            un interrupteur ; change `valeur`
    //      ui.segmented(id, boîte, {"1 s", "2 s"}, i)     un choix parmi plusieurs ; rend le nouveau i
    //      ui.tabs(id, boîte, {"Coups", "IA"}, i)         des onglets, de même
    //      ui.panel(boîte)                                le fond d'un panneau (ne répond rien)
    // …
private:
    std::unordered_map<std::string, float> anims_;   // identifiant → valeur entre 0 et 1
};


// -----------------------------------------------------------------------------
//  7. LEXIQUE : LES AUTRES NOMS
// -----------------------------------------------------------------------------
// La fiche d'une IA, lue dans app/assets/ai_roster.json. Ce n'est qu'une DESCRIPTION : le
// programme qui joue (Player) et son réseau sont créés au premier coup, par AiAgent
// (03_ia.cpp). Extrait :
struct AiSpec {
    std::string id, name, family, sprite, description, config_file;
    int elo = 0;
    double time_factor = 1;               // multiplie le temps par coup choisi par le joueur
    double random_moves = 0;              // la part de coups joués au hasard (les IA faibles)
    json config;                          // les réglages du programme, donnés à Player::create
    bool available = false;               // ses fichiers sont-ils là ? sinon…
    std::string reason;                   // … ce qui manque
    // …
};

// Les autres types (dans app/yolah_app.cpp, chercher « struct Nom ») :
//
//      Theme             un plateau : ses couleurs, les dessins de ses cases, son fond, la
//                        façon dont une case se brise. Lu dans app/assets/themes/*.json
//      BoardTextures     les images des cases, calculées une fois par plateau et par taille ;
//                        `get(…)` les rend, en les calculant si besoin
//      SpriteDef         l'apparence d'une pièce : une figurine, ou une pierre dessinée
//      PieceSet          un jeu de figurines : laquelle pour chaque IA
//      Art               un dessin animé de app/assets/art (07_chargement.cpp)
//      Settings          les réglages et la progression du joueur, dans settings.json
//      Analyzer          le moteur d'analyse : analyse(position, jeton, durée) le lance dans un
//                        fil, snapshot() rend son dernier avis (valeur, meilleur coup)
//      Audio             play("move") : joue un son ; SDL le lit dans son propre fil
//      Puzzle            une position de départ, un camp, un objectif, une apparence
//      Level             une liste ordonnée de puzzles
//      draw::Batch       des centaines de petites formes envoyées à la carte graphique en un
//                        seul appel : `flush()` envoie (06_effets.cpp)
//
// Les effets (tous des `Effect`, 06_effets.cpp) :
//
//      Shatter           la case quittée se brise       FloatText    le « +1 » qui s'envole
//      Ripple            une onde à l'arrivée           Confetti     les confettis
//      Flash             un éclair blanc                Fireworks    un feu d'artifice
//      Banner            un titre qui se déploie        Glitter      des paillettes
//      LightRays         des rayons tournants           Cracks       le sol fissuré
//      Trail             une traînée                    FrostBurst   un éclat de givre
//      Transporter       le rayon de l'échange
//
// Les fonctions de App et de l'application :
//
//      a.notify("…")                 affiche un petit message en bas de la fenêtre
//      a.notify_at("…", point)       le même, à un endroit donné (au milieu du plateau)
//      a.theme(), a.game_theme()     le plateau choisi ; celui de la partie (un puzzle a le sien)
//      a.save_settings()             écrit settings.json
//      a.launch(…)                   prépare une partie (joueurs, départ) et affiche Game
//      a.undo_move()                 annule ; contre une IA, jusqu'au tour de l'humain
//      a.leave_game()                arrête les IA et l'analyse quand on quitte la partie
//      a.push_file, a.take_files     dépose / récupère les fichiers choisis ou déposés
//      side_name(camp)               « Noirs » ou « Blancs »
//      is_baby(départ)               la partie se joue-t-elle sur le petit plateau 6 × 6 ?
//      tr("…"), trf("… {}", x)       la traduction ; avec des valeurs à la place des {}
//      load_themes, load_sprites…    lisent les fichiers de app/assets
//      draw_piece, draw_hole…        dessinent une pièce, un trou, une étoile…
//
// Pour la boucle (01) :
//
//      init_paths()                  cherche où sont app/assets et le dossier des réglages
//      g.match.has_passed(camp)      ce camp a-t-il déjà passé dans cette partie ?
//      scene_themes, scene_puzzles…  les autres écrans, une fonction chacun
//      file_browser, draw_course     le navigateur de fichiers ; le cours « Comprendre cette IA »
//      draw_game_over                la carte de fin de partie
//      leave_puzzle                  revient à la liste des puzzles (ou à l'éditeur)
//      editor_dirty, editor_save     le puzzle de l'éditeur a-t-il changé ? l'enregistrer
//      audio.close(), stuck()        ferme le son ; « le serveur de son ne répond-il plus ? »
//
// Pour les pouvoirs, la campagne et les effets (04 à 06) :
//
//      BoardView::Slide              une pièce qui glisse d'une case à une autre (un pouvoir)
//      with_options(fiche, options)  la fiche d'une IA avec les réglages du joueur
//      game_config(fiche, secondes)  la configuration finale donnée au programme joueur
//      load_levels                   lit les niveaux de puzzles
//      draw_star, draw_shield_icon, draw_sword_icon    les badges de la campagne
//      thunder_celebrate             une fête particulière
//      batch.quad(…)                 ajoute un quadrilatère au Batch
//
// Pour le chargement (07) :
//
//      ArtAnim                       une animation d'une planche : nom, vitesse, images
//      art_dir(), load_art(…)        le dossier des dessins ; lit la description d'un dessin
//      art.update_texture()          envoie ses pixels à la carte graphique
//      a.active_set(plateau)         le jeu de figurines à employer sur ce plateau
//      a.board_units(…)              les figurines des deux camps sur le plateau
