// =============================================================================
//  01_BOUCLE — la boucle de jeu de l'application (app/yolah_app.cpp, @@MAIN)
// =============================================================================
//
//  Ce fichier commence par une VUE D'ENSEMBLE de l'application (parties 1 à 7) : les
//  composants, qui parle à qui, ce qui se passe quand on joue un coup. Le code vient
//  après : l'entrée (souris, clavier), une image, la fin du programme. Les autres
//  fichiers du dossier détaillent chacun un composant (partie 7).
//
//
//  1. L'IDÉE GÉNÉRALE
//  ------------------
//  Un programme graphique est un dessin animé : 60 fois par seconde, il efface la
//  fenêtre et la redessine en entier. Un de ces dessins s'appelle une IMAGE (« frame »
//  en anglais). Pour chacune, il fait toujours la même chose :
//
//        ┌──► lire ce que le joueur a fait ──► faire avancer ──► dessiner ──► afficher ──┐
//        └───────────────────────────────────────────────────────────────────────────────┘
//
//  C'est la BOUCLE. Il n'y a pas de « attendre que le joueur clique » : la boucle tourne
//  sans arrêt, et à chaque tour elle regarde s'il a cliqué.
//
//
//  2. LA CARTE DES COMPOSANTS
//  --------------------------
//  Une flèche va de celui qui appelle à celui qui est appelé :
//
//    ┌──────────────────────────────────────────────────────────────────────────────┐
//    │ SDL3 (bibliothèque) : la fenêtre, les événements, la carte graphique, le son │
//    └──────────────────────────────────────┬───────────────────────────────────────┘
//                                           │ appelle nos fonctions SDL_App…
//    ┌──────────────────────────────────────▼───────────────────────────────────────┐
//    │ LA BOUCLE : SDL_AppInit, SDL_AppEvent, SDL_AppIterate, SDL_AppQuit           │
//    │ (ce fichier)                                                                 │
//    └──────────────────────────────────────┬───────────────────────────────────────┘
//                                           │ à chaque image, appelle UNE scène
//    ┌──────────────────────────────────────▼───────────────────────────────────────┐
//    │ LES SCÈNES, une fonction par écran : scene_menu, scene_setup, scene_game…    │
//    └────────┬──────────────────────┬────────────────────────┬─────────────────────┘
//             │ dessinent avec       │ montrent et modifient  │ font réfléchir
//    ┌────────▼──────────┐  ┌────────▼───────────┐  ┌─────────▼──────────┐
//    │ LES OUTILS        │  │ LA PARTIE          │  │ LES IA             │
//    │ Ui      boutons   │  │ Match  position et │  │ AiAgent   un coup  │
//    │ TextEngine texte  │  │        coups joués │  │ Analyzer  la barre │
//    │ BoardView plateau │  │                    │  │   et l'indice      │
//    │ FxLayer  effets   │  │                    │  │ (dans d'autres     │
//    │ Audio    sons     │  │                    │  │  fils : partie 6)  │
//    └───────────────────┘  └────────┬───────────┘  └─────────┬──────────┘
//                                    │                        │
//    ┌───────────────────────────────▼────────────────────────▼─────────────────────┐
//    │ LE MOTEUR, hors de l'application : Yolah (game/) les règles,                 │
//    │                                    Player (player/) les programmes joueurs   │
//    └──────────────────────────────────────────────────────────────────────────────┘
//
//  SDL est à la fois en haut (elle appelle notre boucle) et derrière les outils (ils
//  l'appellent pour dessiner et jouer les sons). Le moteur, lui, ne sait rien de la
//  fenêtre : il sert aussi aux tournois sans affichage.
//
//
//  3. `App` : TOUT L'ÉTAT DU PROGRAMME DANS UNE STRUCTURE
//  -----------------------------------------------------
//  Il n'y a qu'un objet `App`. SDL_AppInit le crée et donne son adresse à SDL, qui nous la
//  rend à chaque appel (le paramètre `appstate`). Toutes les scènes le reçoivent. Dans le
//  code, `a` désigne toujours cet objet : un pointeur dans ce fichier (`a->game`), une
//  référence dans les scènes (`a.game`). Sa définition est juste après cette vue
//  d'ensemble (« struct App { »). L'essentiel de son contenu :
//
//    App
//    ├── window, renderer      la fenêtre et le « pinceau » de SDL
//    ├── w, h, s               la taille de la fenêtre, et l'échelle de l'interface
//    ├── time, dt              l'heure de cette image, le temps depuis la précédente
//    ├── in        Input       ce que le joueur a fait depuis l'image précédente
//    ├── ui        Ui          les boutons et autres réglages à cliquer
//    ├── text      TextEngine  l'écriture
//    ├── fx, celebration       FxLayer : les effets en cours (confettis, éclats…)
//    ├── audio     Audio       les sons
//    ├── themes, sprites, roster   les plateaux, les figurines, la liste des IA
//    ├── settings  Settings    les réglages et records, enregistrés sur le disque
//    ├── scene     Scene       L'ÉCRAN AFFICHÉ : Menu, Setup, Game…
//    │
//    ├── game      GameState   LA PARTIE EN COURS
//    │   ├── match     Match       la position de départ, les coups joués, la position
//    │   │   └── pos       Yolah       pièces, trous, scores, qui joue (game/game.h)
//    │   ├── slot[2]   Slot        qui joue les Noirs, qui joue les Blancs
//    │   │   └── agent     AiAgent     l'IA de ce camp (vide pour un humain)
//    │   │       └── player    Player      le programme qui cherche (player/player.h)
//    │   ├── board     BoardView   le plateau à l'écran : sélection, animations
//    │   ├── analyzer  Analyzer    l'analyse : la barre d'évaluation, l'indice
//    │   └── token                 le numéro de la position (partie 5)
//    │
//    └── tuto, editor…         l'état des autres écrans
//
//  `match` et `board` sont deux choses différentes : `match` est ce qui est VRAI (la case
//  est un trou), `board` est ce qu'on MONTRE (la case est en train de se briser).
//
//
//  4. LA BOUCLE, AVEC SDL3
//  -----------------------
//  On n'écrit pas la boucle soi-même. Avec `#define SDL_MAIN_USE_CALLBACKS`, il n'y a ni
//  `main()` ni `while` : on fournit quatre fonctions, et c'est SDL qui les appelle.
//
//         SDL_AppInit         une fois : crée la fenêtre et `App`, lit les données
//              │
//              ▼
//    ┌──► SDL_AppEvent        pour chaque événement depuis l'image précédente (souris,
//    │         │              clavier ; souvent aucun) : le note dans a->in, rien d'autre
//    │         ▼
//    │    SDL_AppIterate      UNE IMAGE :
//    │         │                1. mesurer le temps écoulé (dt)
//    │         │                2. récupérer le travail des autres fils
//    │         │                3. effacer
//    │         │                4. appeler la scène : elle lit a->in, fait avancer la
//    │         │                   partie et dessine
//    │         │                5. dessiner ce qui est par-dessus (messages, effets…)
//    │         │                6. afficher
//    │         │                7. effacer de a->in ce qui ne vaut que pour une image
//    └─────────┤              et on recommence, 60 fois par seconde
//              │
//              ▼ fenêtre fermée
//         SDL_AppQuit         une fois : enregistre et arrête tout
//
//  Avantage de laisser la boucle à SDL : le même code marche sur les plateformes où le
//  système, et non le programme, rythme les images (navigateur, mobile).
//
//  LES ÉCRANS. La variable `a->scene` dit quelle fonction dessine l'image. Changer
//  d'écran, c'est changer cette variable (App::go) ; l'image suivante appellera l'autre
//  fonction. Les chemins :
//
//        Menu ──► Setup (choix des joueurs) ──► Game (la partie)
//          ├────► Campaign (la campagne) ─────► Game
//          ├────► Puzzles ────────────────────► Game
//          ├────► Editor (éditeur de puzzles) ► Game (pour essayer le puzzle)
//          ├────► Tutorial (apprendre à jouer)
//          └────► Themes (l'apparence)
//
//  La même scène Game sert donc à tout : une partie, la campagne, un puzzle.
//
//
//  5. UN COUP SUIVI DE BOUT EN BOUT
//  --------------------------------
//  Le joueur a les Noirs, une IA a les Blancs. Il a choisi une pièce et clique sur sa case
//  d'arrivée. Les numéros d'images sont un exemple, à 60 images par seconde :
//
//    image 1    SDL_AppEvent   le clic est noté : a->in.pressed = true
//               scene_game     board.input lit a->in, reconnaît la case : c'est un coup
//                              App::play_move(coup) :
//                                match.play     la position change TOUT DE SUITE
//                                board.on_move  l'animation démarre (0,34 s)
//                                audio, fx      le son, le « +1 »
//                                token++        la position a un nouveau numéro
//                              board.draw       dessine la pièce au début de son trajet
//
//    images     game_logic     une animation est en cours : on attend
//    2 à 21     board.draw     la pièce un peu plus loin à chaque image
//
//    image 22   game_logic     au tour de l'IA : agent->think(position, token)
//                              lance la recherche DANS UN AUTRE FIL et revient aussitôt
//
//    images     game_logic     agent->poll(token) : « as-tu fini ? » Pas encore.
//    23 à 82    board.draw     la fenêtre continue de vivre (figurines, souris, boutons)
//
//    image 83   game_logic     agent->poll(token) : fini, voici le coup
//                              App::play_move(coup) : la même fonction que pour l'humain
//
//  (game_logic est la fonction que scene_game appelle en premier à chaque image : elle
//  fait avancer la partie : tour des IA, passes, fin de partie.)
//
//  À quoi sert `token` ? Si le joueur annule son coup pendant que l'IA réfléchit, la
//  réponse qui arrive concerne une ancienne position. Son numéro n'est plus le bon : elle
//  est ignorée.
//
//
//  6. LES FILS
//  -----------
//  Une image doit être prête en 16 millièmes de seconde. Tout ce qui est plus long se fait
//  dans un autre FIL (« thread ») : un second déroulement du programme, en parallèle.
//
//    fil principal   │image│image│image│image│image│image│image│image│image│   la boucle
//                          │ think                       ▲ poll : fini
//    fil de l'IA           └────── cherche un coup ──────┘
//    fil d'analyse   ─── évalue la position affichée (si on le demande) ───
//    fils de dessin  ─── décompressent les images des figurines ───
//    fil du son      ─── SDL y demande les échantillons à jouer ───
//
//  La règle : SEUL LE FIL PRINCIPAL dessine et modifie la partie. Les autres calculent, puis
//  déposent leur résultat ; le fil principal passe le prendre à une image suivante. Il ne
//  reste jamais bloqué à les attendre : la fenêtre se figerait.
//
//
//  7. OÙ LIRE LA SUITE
//  -------------------
//    01_boucle.cpp      `App`, l'entrée, le démarrage, une image, la scène de la partie, la fin
//                       (la suite de ce fichier)
//    02_plateau.cpp     BoardView : dessiner le plateau, reconnaître un coup à la souris
//    03_ia.cpp          AiAgent : think, poll, abandonner une recherche
//    04_pouvoirs.cpp    changer les règles en cours de partie
//    05_campagne.cpp    la progression, ce qui est enregistré
//    06_effets.cpp      FxLayer : confettis, éclats, célébrations
//    07_chargement.cpp  les fils de dessin, et la carte graphique
//    08_outils.cpp      un nom inconnu (V2, Box, Match, draw::, Ui…) ? il est là
//
//  Les règles du jeu sont dans game/game.h, l'exemple d'une IA complète dans
//  doc/final_dev.{h,cpp}.
//
//
//  DEUX IDÉES CLÉS DE CE FICHIER
//  -----------------------------
//  1. L'ENTRÉE EST UN ÉTAT, PAS UNE SUITE D'ÉVÉNEMENTS. SDL_AppEvent ne fait
//     qu'enregistrer dans une petite structure (`Input`) ce qui s'est passé
//     depuis l'image précédente : « le bouton est enfoncé », « il vient de
//     l'être », « la touche Échap a été pressée ». Les scènes lisent ensuite
//     cet état pendant leur dessin. C'est le principe de l'interface en « mode
//     immédiat » (section @@UI) : un bouton est dessiné ET testé au même
//     endroit du code, pendant l'image.
//  2. TOUT DÉPEND DU TEMPS RÉEL ÉCOULÉ. Chaque image mesure `dt`, le temps
//     depuis la précédente, et toutes les animations avancent en fonction du
//     temps (pas du nombre d'images) : sur une machine lente les animations
//     sautent des images mais gardent la même durée.
//
//  Retiré de cette version : les outils de test (capture automatique au bout
//  de N images, clics scriptés `--clicks`, horloge fixe `--fixed-dt`), décrits
//  dans la doc HTML (section « Screenshots and tests »).
// =============================================================================


// -----------------------------------------------------------------------------
//  `App` : TOUT L'ÉTAT DU PROGRAMME
// -----------------------------------------------------------------------------
// La vraie définition est dans app/yolah_app.cpp (chercher « struct App { », section
// @@APP). Elle fait 1000 lignes, car chaque écran y range son état. En voici
// l'essentiel : les mêmes noms, dans le même ordre ; « … » marque ce qui est retiré.
//
// Les types de ses membres sont définis ailleurs :
//      Input                  plus bas dans ce fichier
//      BoardView              02_plateau.cpp
//      AiAgent                03_ia.cpp
//      FxLayer                06_effets.cpp
//      Match, Ui, TextEngine  08_outils.cpp (et les petits types V2, Box, Rgba)
//      les autres             app/yolah_app.cpp (chercher « struct Theme », « struct AiSpec »…)

// Les écrans. `App::scene` contient l'un d'eux : celui qu'on affiche.
// (Studio est un ancien éditeur de dessins : aucun menu n'y mène plus.)
enum class Scene { Menu, Setup, Game, Themes, Tutorial, Puzzles, Editor, Studio, Campaign };

// Un des deux camps d'une partie : un humain ou une IA.
struct Slot {
    std::string who = "human";            // "human", ou l'identifiant de l'IA ("dev", "resnet"…)
    const AiSpec* spec = nullptr;         // la fiche de l'IA (nom, Elo, réglages) ; nullptr pour un humain
    std::unique_ptr<AiAgent> agent;       // celui qui la fait réfléchir dans un autre fil (vide pour un humain)
    double last_seconds = 0;              // la durée de son dernier coup
    std::string error;                    // ce qui n'a pas marché (réseau introuvable…)
    // … (de quoi calculer l'Exploit)
    bool human() const { return spec == nullptr; }
};

struct App {
    // --- La fenêtre et le temps -------------------------------------------------
    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;     // le « pinceau » : tout dessin passe par lui
    int w = 1600, h = 900;                // la taille de la fenêtre, en pixels (relue à chaque image)
    float s = 1;                          // l'échelle : 1 pour une fenêtre de 1600 × 900, 2 pour une deux fois plus grande
    double time = 0, dt = 0;              // l'heure de cette image ; le temps depuis la précédente (secondes)
    std::mt19937 rng{12345};              // le hasard des effets (éclats, confettis)

    // --- Les outils, que toutes les scènes utilisent ----------------------------
    TextEngine text;                      // écrire
    Input in;                             // ce que le joueur vient de faire
    Ui ui{text, in};                      // les boutons : il leur faut le texte (se dessiner) et l'entrée (savoir s'ils sont cliqués)
    BoardTextures board_textures;         // les cases du plateau, calculées une fois puis gardées
    FxLayer fx;                           // les effets en cours
    FxLayer celebration;                  // les fêtes de victoire, dessinées par-dessus tout
    Audio audio;

    // --- Les données lues dans app/assets au démarrage --------------------------
    std::vector<Theme> themes;            // les plateaux (bois, espace…)
    std::vector<SpriteDef> sprites;       // les figurines
    std::vector<PieceSet> piece_sets;     // les jeux de figurines (une par IA)
    std::vector<AiSpec> roster;           // les IA proposées, de la plus faible à la plus forte
    Settings settings;                    // les réglages et records (settings.json, enregistré)
    // Ce qu'on affiche en plus sur la partie en cours : barre d'évaluation, indice,
    // variante, et ce que « voit » le réseau du joueur intuitif.
    struct View { bool eval = true, hint = false, pv = false, intent = false, matters = false; } view;

    // --- L'écran affiché --------------------------------------------------------
    Scene scene = Scene::Menu;
    double scene_t0 = 0;                  // depuis quand (pour l'apparition en fondu)
    double last_input = 0;                // la dernière action du joueur (sans action, moins d'images par seconde)
    std::string toast;                    // le petit message affiché un instant (« ils passent »…)
    double toast_t = -10;                 // depuis quand
    // …

    // --- La partie en cours -----------------------------------------------------
    // `struct GameState { … } game;` définit un type ET déclare un membre de ce type :
    // `a->game` est la partie. Un puzzle ou un combat de la campagne est aussi une partie.
    struct GameState {
        Match match;                      // ce qui est VRAI : la position, les coups joués
        Slot slot[2];                     // qui joue : slot[BLACK] et slot[WHITE]
        BoardView board;                  // ce qu'on MONTRE : sélection, animations
        Analyzer analyzer;                // le moteur qui donne l'évaluation et l'indice (dans son propre fil)
        uint64_t token = 1;               // le numéro de la position : il change à chaque coup
        uint64_t analysed = 0;            // le numéro de la position analysée (pas la peine de recommencer)
        double pass_at = -1;              // l'heure à laquelle un camp bloqué passera (-1 : personne ne passe)
        bool paused = false;              // IA contre IA, pas à pas
        bool step_asked = false;          // en pause : « Suivant » demande un seul coup (ou une passe)
        bool over = false;                // la fin a été traitée (son, records, carte de fin)
        // Les parties particulières : la même scène, avec ces variantes.
        bool campaign = false;            // un combat de la campagne (05_campagne.cpp)
        bool puzzle_mode = false;         // un puzzle…
        Puzzle puzzle;                    // … et lequel
        int power_used[2] = {0, 0};       // le pouvoir utilisé par chaque camp (04_pouvoirs.cpp)
        // …
    } game;

    // --- L'état des autres écrans, sur le même modèle ---------------------------
    //      struct TutorialState { … } tuto;     struct EditorState { … } editor;
    //      struct PuzzlesState { … } puzzles_ui;  …
    // …

    // --- Changer d'écran --------------------------------------------------------
    // Rien n'est dessiné ici : on change `scene`, et l'image suivante appellera la
    // fonction du nouvel écran.
    void go(Scene sc) {
        if (scene == Scene::Game && sc != Scene::Game) leave_game();   // on quitte une partie : les IA s'arrêtent
        // …
        scene = sc;
        scene_t0 = time;
        fx.clear();                       // les effets de l'ancien écran n'ont plus de sens
        // …
    }

    // --- Jouer un coup ----------------------------------------------------------
    // Le point de passage unique : un coup choisi à la souris, trouvé par une IA, ou une
    // passe (Move::none()) arrive toujours ici.
    void play_move(Move m) {
        auto& g = game;
        const int side = g.match.to_move();
        // …
        g.match.play(m);                  // 1. la position change, tout de suite
        // La force avec laquelle la case quittée se brise : celle du joueur.
        const Slot& sl = g.slot[side];
        float power = sl.human() ? 0.6f : std::clamp((sl.spec->elo - 600) / 3000.0f, 0.0f, 1.0f);
        g.board.on_move(m, side, time, fx, game_theme(), rng, power);   // 2. le plateau lance l'animation
        if (m != Move::none()) {
            if (!mute_move) audio.play("move");                         // 3. le son, et le « +1 » qui s'envole
            float q = g.board.sq();       // la taille d'une case, en pixels
            V2 c = g.board.center(m.to_sq());
            fx.add(std::make_unique<FloatText>(c + V2{0, -q * 0.3f}, "+1", side == BLACK ? hex(0xb6c2d6) : hex(0xffffff), q * 0.32f));
            fx.add(std::make_unique<Ripple>(c, q * 0.35f, q * 0.62f, game_theme().accent));
        }
        // … (sinon : le message « ils passent »)
        g.token++;                        // 4. nouvelle position, nouveau numéro : les réponses en retard seront ignorées
        // …
    }
    // … (lancer une partie, annuler un coup, enregistrer les réglages…)
};


// -----------------------------------------------------------------------------
//  L'ÉTAT DE L'ENTRÉE
// -----------------------------------------------------------------------------
// `Input` n'est PAS un type de SDL : c'est une structure de l'application. SDL ne
// donne que des événements, un par un (« bouton gauche enfoncé en 412, 300 »), de
// type SDL_Event, en appelant SDL_AppEvent (plus bas). Cette fonction les traduit et
// les note dans `Input`, que tout le reste du code lit pendant l'image :
//
//      SDL  ──SDL_Event──►  SDL_AppEvent  ──écrit──►  a->in (Input)  ──lu par──►  scènes, boutons
//
// Tout ce qui commence par SDL_ vient de SDL (SDL_Event, SDL_Keycode…) ; `Input`,
// `pressed`, `down`, `released` sont des noms choisis ici.
//
// L'application redessine la fenêtre 60 fois par seconde. À chaque image, le code
// demande où en est la souris. Or un clic, même rapide, dure plusieurs images : un
// dixième de seconde, c'est 6 images. Une seule information ne suffit donc pas, il
// en faut trois. Voici un clic qui dure 4 images :
//
//      image           1   2   3   4   5   6   7
//      le doigt            |appuie.......|lève
//      `pressed`       .   X   .   .   .   .   .     vient d'être enfoncé
//      `down`          .   X   X   X   X   .   .     est enfoncé
//      `released`      .   .   .   .   .   X   .     vient d'être relâché
//
//   • `down` est un ÉTAT : il reste vrai tant que le bouton est tenu. La position
//     de la souris est aussi un état.
//   • `pressed` et `released` sont des FRONTS (le mot vient de l'électronique : le
//     moment où un signal change). Ils ne sont vrais que pendant une image, celle
//     où le changement arrive ; la fin de l'image les remet à faux. Les touches
//     pressées (`keys`), le texte tapé et la molette suivent la même règle.
//
// À quoi sert chacun ?
//   • Un bouton à l'écran regarde `released` : un clic, une action, au moment où le
//     doigt se lève au-dessus du bouton. S'il regardait `down`, le clic ci-dessus
//     déclencherait l'action 4 fois. (Pourquoi pas `pressed` ? Pour pouvoir changer
//     d'avis : on appuie, on glisse hors du bouton, on relâche, rien ne se passe.)
//   • Déplacer une pièce à la souris utilise les trois : `pressed` la saisit,
//     `down` la fait suivre la souris à chaque image, `released` la pose. Avec
//     `pressed` seul, elle bougerait pendant une image, puis s'arrêterait.
struct Input {
    V2 mouse{-1, -1};
    bool down = false;       // bouton gauche tenu
    bool pressed = false;    // enfoncé pendant cette image (front montant)
    bool released = false;   // relâché pendant cette image (front descendant)
    bool rdown = false, rpressed = false;   // bouton droit : tenu, enfoncé cette image
    float wheel = 0;         // crans de molette cette image (somme : plusieurs événements possibles)
    // Fichiers reçus cette image : déposés sur la fenêtre (« drop ») ou choisis
    // dans le navigateur de fichiers de l'application (le « but » : App::choose_image).
    std::vector<std::pair<std::string, std::string>> files;   // (but, chemin)
    std::vector<SDL_Keycode> keys;   // touches pressées cette image (sans les répétitions automatiques)
    std::string text;                // caractères tapés cette image (UTF-8 : « é » fait 2 octets)
    int clicks = 1;                  // 1 clic simple, 2 double, 3 triple (SDL les compte)
    // Les touches d'édition des champs de texte, AVEC les répétitions (tenir
    // ← déplace le curseur en continu) et les modificateurs : ← → Début Fin
    // Retour arrière Suppr, et avec Ctrl (ou ⌘) : A C X V Z Y.
    struct EditKey { SDL_Keycode key; SDL_Keymod mod; };
    std::vector<EditKey> edit_keys;
    bool key(SDL_Keycode k) const { return std::find(keys.begin(), keys.end(), k) != keys.end(); }
    // « Manger » une touche : la scène qui l'a traitée la retire, pour qu'un
    // autre code de la même image ne la traite pas une seconde fois (Échap qui
    // ferme une fenêtre ne doit pas AUSSI quitter la scène).
    void eat(SDL_Keycode k) { keys.erase(std::remove(keys.begin(), keys.end(), k), keys.end()); }
};


// -----------------------------------------------------------------------------
//  LE DÉMARRAGE
// -----------------------------------------------------------------------------
// SDL appelle cette fonction une seule fois. Elle crée `App`, ouvre la fenêtre, lit les
// données, et rend SDL_APP_CONTINUE : « tout va bien, commence la boucle ».
// Extrait : les options de la ligne de commande et les tests sont retirés.
SDL_AppResult SDL_AppInit(void** appstate, int argc, char* argv[]) {
    // `appstate` est l'adresse d'une case où SDL garde UN pointeur pour nous. On y met notre
    // App : SDL la rendra à SDL_AppEvent, SDL_AppIterate et SDL_AppQuit.
    App* a = new App();
    *appstate = a;
    // …

    // La fenêtre et le « pinceau ». HIGH_PIXEL_DENSITY : sur un écran Retina, dessiner avec
    // tous les pixels de l'écran, et non une image agrandie.
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_Log("SDL_Init: %s", SDL_GetError());
        return SDL_APP_FAILURE;           // SDL n'entre pas dans la boucle et appelle SDL_AppQuit
    }
    if (!SDL_CreateWindowAndRenderer("Yolah", a->w, a->h, SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY, &a->window, &a->renderer)) {
        SDL_Log("SDL_CreateWindowAndRenderer: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }
    // VSync : SDL_RenderPresent attend que l'écran soit prêt à changer d'image. C'est
    // l'ÉCRAN qui donne le rythme de la boucle (60 fois par seconde le plus souvent).
    SDL_SetRenderVSync(a->renderer, 1);
    SDL_SetRenderDrawBlendMode(a->renderer, SDL_BLENDMODE_BLEND);   // les couleurs transparentes se mélangent au fond
    draw::R = a->renderer;                // les fonctions draw:: (08_outils.cpp) dessinent avec ce pinceau

    // Les données : d'abord où elles sont, puis chacune.
    init_paths();                         // trouve app/assets, et le dossier des réglages
    // …
    magic::init();                        // les tables du moteur de jeu : déplacements des pièces…
    zobrist::init();                      // … et numéros des positions, pour les tables des IA
    // … (les polices ; sans elles, un message d'erreur et l'application s'arrête)
    a->themes = load_themes(g_paths.assets / "themes");
    a->sprites = load_sprites(g_paths.assets / "sprites" / "sprites.json");
    a->piece_sets = load_piece_sets(g_paths.assets / "sprites" / "sets.json");
    a->roster = load_roster(g_paths.assets / "ai_roster.json");   // les fiches des IA, pas leurs réseaux (chargés au premier coup)
    // … (la description des dessins, le moteur d'analyse, les réglages du joueur, le son)

    a->time = now_seconds();
    a->scene_t0 = a->time - 10;           // « l'écran est affiché depuis longtemps » : pas de fondu au premier
    // … (attendre un instant les figurines du plateau choisi : 07_chargement.cpp)
    return SDL_APP_CONTINUE;
}


// -----------------------------------------------------------------------------
//  LES ÉVÉNEMENTS : ENREGISTRER, NE RIEN DÉCIDER
// -----------------------------------------------------------------------------
// SDL appelle cette fonction pour chaque événement, entre deux images. Elle ne
// fait que mettre à jour `a->in` : aucune logique de jeu ici. Ainsi l'ordre
// des événements dans une image n'a pas d'importance pour les scènes, et tout
// le code qui réagit à l'entrée est au même endroit que le dessin.
SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* e) {
    App* a = static_cast<App*>(appstate);
    // Les coordonnées de la souris en PIXELS DE RENDU. Sur un écran haute
    // densité (Retina, 4K à 200 %), la fenêtre fait 1600 « points » mais
    // 3200 pixels : sans cette conversion, les clics tomberaient à côté.
    SDL_ConvertEventToRenderCoordinates(a->renderer, e);
    // L'heure de la dernière action : sert au « mode repos » (moins d'images
    // par seconde quand rien ne bouge, voir la fin de SDL_AppIterate).
    a->last_input = now_seconds();
    switch (e->type) {
    case SDL_EVENT_QUIT: return SDL_APP_SUCCESS;   // fermeture de la fenêtre : SDL appellera SDL_AppQuit
    case SDL_EVENT_MOUSE_MOTION: a->in.mouse = {e->motion.x, e->motion.y}; break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        // On recopie aussi la position : un clic peut arriver sans mouvement
        // préalable (écran tactile, première image).
        if (e->button.button == SDL_BUTTON_LEFT) { a->in.down = true; a->in.pressed = true; a->in.clicks = e->button.clicks; a->in.mouse = {e->button.x, e->button.y}; }
        if (e->button.button == SDL_BUTTON_RIGHT) { a->in.rdown = true; a->in.rpressed = true; a->in.mouse = {e->button.x, e->button.y}; }
        break;
    case SDL_EVENT_MOUSE_BUTTON_UP:
        if (e->button.button == SDL_BUTTON_LEFT) { a->in.down = false; a->in.released = true; a->in.mouse = {e->button.x, e->button.y}; }
        if (e->button.button == SDL_BUTTON_RIGHT) a->in.rdown = false;
        break;
    case SDL_EVENT_DROP_FILE:   // un fichier déposé sur la fenêtre (un événement par fichier)
        if (e->drop.data) a->push_file("drop", e->drop.data);
        break;
    case SDL_EVENT_MOUSE_WHEEL: a->in.wheel += e->wheel.y; break;   // += : plusieurs crans dans la même image
    case SDL_EVENT_KEY_DOWN:
        // Les touches « d'action » sans répétition (Échap, U pour annuler… : tenir
        // la touche ne doit pas annuler dix coups), les touches d'édition avec.
        if (!e->key.repeat) a->in.keys.push_back(e->key.key);
        {
            const SDL_Keycode k = e->key.key;
            const bool ctrl = e->key.mod & (SDL_KMOD_CTRL | SDL_KMOD_GUI);   // GUI : la touche ⌘ du Mac
            if (k == SDLK_LEFT || k == SDLK_RIGHT || k == SDLK_HOME || k == SDLK_END || k == SDLK_DELETE || k == SDLK_BACKSPACE
                || (ctrl && (k == SDLK_A || k == SDLK_C || k == SDLK_X || k == SDLK_V || k == SDLK_Z || k == SDLK_Y)))
                a->in.edit_keys.push_back({k, e->key.mod});
        }
        break;
    // Le TEXTE tapé arrive à part des touches : « é » sur un clavier français,
    // « 好 » par une méthode de saisie, ne correspondent à aucune touche seule.
    // SDL ne l'envoie que si la saisie de texte est active (voir plus bas).
    case SDL_EVENT_TEXT_INPUT: {
        // Un piège du clavier « US-International » : le ç s'y tape avec la touche
        // morte ' puis c. Windows donne bien « ç », mais Linux compose « ć » (un c
        // avec un accent aigu, une lettre polonaise). L'application est écrite en
        // français, qui n'a pas de ć : on le remplace par ç, et Ć par Ç. Les deux
        // lettres occupent deux octets chacune en UTF-8, d'où le 2 de `replace`.
        std::string s = e->text.text;
        for (auto [from, to] : {std::pair<const char*, const char*>{"ć", "ç"}, {"Ć", "Ç"}})
            for (size_t k; (k = s.find(from)) != std::string::npos;) s.replace(k, 2, to);
        a->in.text += s;
        break;
    }
    default: break;
    }
    return SDL_APP_CONTINUE;
}


// -----------------------------------------------------------------------------
//  UNE IMAGE
// -----------------------------------------------------------------------------
// L'ordre est celui de toute boucle de jeu :
//   1. le TEMPS : combien s'est-il écoulé depuis l'image précédente ;
//   2. les tâches de fond à récupérer (fils terminés, dessins chargés) ;
//   3. EFFACER l'image ;
//   4. la SCÈNE courante : sa logique et son dessin (menu, partie, éditeur…) ;
//   5. les COUCHES au-dessus de la scène, dans l'ordre de profondeur ;
//   6. AFFICHER (SDL_RenderPresent) ;
//   7. remettre à zéro les fronts de l'entrée.
SDL_AppResult SDL_AppIterate(void* appstate) {
    App* a = static_cast<App*>(appstate);

    // 1. Le temps. `dt` est borné à 0,1 s : après une pause (fenêtre déplacée,
    //    machine en veille, point d'arrêt du débogueur), un `dt` de plusieurs
    //    secondes ferait sauter toutes les animations à leur fin d'un coup.
    double t = now_seconds();
    a->dt = std::min(0.1, t - a->time);
    a->time = t;

    // L'échelle de l'interface. Toute l'interface est pensée pour une fenêtre de
    // DESIGN_W × DESIGN_H (1600 × 900) ; `s` est le facteur qui l'adapte à la
    // taille réelle, sans déformer (le plus petit des deux rapports). Chaque
    // longueur du code s'écrit `30 * s` plutôt que `30` : l'interface grandit
    // et rapetisse avec la fenêtre.
    SDL_GetRenderOutputSize(a->renderer, &a->w, &a->h);
    a->s = std::min(a->w / DESIGN_W, a->h / DESIGN_H);
    a->ui.s = a->s;
    a->ui.dt = float(a->dt);
    a->ui.hovering = false;   // la scène le remet à vrai si la souris survole un élément cliquable (curseur « main »)

    // 2. Les tâches de fond. Les fils d'IA abandonnés (partie quittée pendant
    //    qu'une IA réfléchit) sont « enterrés » dans le Graveyard et rejoints ici
    //    quand ils ont fini (03_ia.cpp). Les dessins du plateau choisi sont
    //    demandés, et ceux qui sont décodés sont envoyés à la carte graphique
    //    pendant ~4 ms (07_chargement.cpp). Les fichiers choisis dans le
    //    navigateur de fichiers, ou déposés sur la fenêtre, sont récupérés.
    g_graveyard.reap();
    a->prefetch_board();
    const bool arts_done = pump_arts(0.004);
    a->in.files = a->take_files();
    // Les noms des cases commencent à a1. Bébé Yolah (le plateau 6 × 6, dessiné
    // au milieu d'un 8 × 8 : 02_plateau.cpp) les décale d'une case pour que son
    // coin s'appelle a1 lui aussi : sa scène met 1 ici à chaque image, et on
    // remet 0 pour toutes les autres.
    g_view_lo = 0;

    // 3. Effacer. Une scène qui serait sortie entre draw::clip(&boîte) et
    //    draw::clip(nullptr) (un clic qui change de scène au milieu du dessin)
    //    laisserait un rectangle de découpe actif : on le retire d'abord.
    SDL_SetRenderClipRect(a->renderer, nullptr);
    SDL_SetRenderDrawColor(a->renderer, 0, 0, 0, 255);
    SDL_RenderClear(a->renderer);

    // Une fenêtre au-dessus de la scène (le « cours » d'une IA, le navigateur de
    // fichiers) doit recevoir les clics À LA PLACE de la scène. Technique : on
    // met de côté l'entrée, on dessine la scène avec une entrée VIDE (souris
    // très loin, aucun clic, aucune touche), puis on rend l'entrée et on dessine
    // la fenêtre, qui seule la voit. Aucune scène n'a à savoir qu'une fenêtre
    // est ouverte.
    Input saved_in;
    const bool course_open = !a->course.empty();
    if (course_open) {
        saved_in = a->in;
        a->in.mouse = {-1e6f, -1e6f};
        a->in.pressed = a->in.released = a->in.down = a->in.rpressed = a->in.rdown = false;
        a->in.wheel = 0;
        a->in.keys.clear();
        a->in.text.clear();
    }
    Input saved_browser;
    const bool browser_open = a->browser.open && !course_open;
    if (browser_open) {
        saved_browser = a->in;
        a->in.mouse = {-1e6f, -1e6f};
        a->in.pressed = a->in.released = a->in.down = a->in.rpressed = a->in.rdown = false;
        a->in.wheel = 0;
        a->in.keys.clear();
        a->in.text.clear();
        a->in.edit_keys.clear();
    }

    // 4. La scène. Une « scène » est un écran de l'application (une fonction
    //    qui fait à la fois sa logique et son dessin). Changer de scène =
    //    changer la valeur de `a->scene` (App::go), pris en compte à l'image
    //    suivante.
    switch (a->scene) {
    case Scene::Menu: scene_menu(*a); break;
    case Scene::Setup: scene_setup(*a); break;
    case Scene::Game: scene_game(*a); break;
    case Scene::Themes: scene_themes(*a); break;
    case Scene::Tutorial: scene_tutorial(*a); break;
    case Scene::Puzzles: scene_puzzles(*a); break;
    case Scene::Editor: scene_editor(*a); break;
    case Scene::Studio: scene_studio(*a); break;
    case Scene::Campaign: scene_campaign(*a); break;
    }

    // 5. Les couches au-dessus, de la plus basse à la plus haute : l'ordre de
    //    dessin EST la profondeur (ce qui est dessiné après recouvre).
    if (browser_open) {                // le navigateur de fichiers, avec sa vraie entrée
        a->in = saved_browser;
        a->ui.hovering = false;
        a->ui.blocked = false;
        file_browser(*a);
    }
    if (a->scene != Scene::Game && a->scene != Scene::Tutorial) {   // les effets des autres scènes (la partie et le tutoriel
                                                                     // dessinent les leurs, entre le plateau et le panneau)
        a->fx.update(float(a->dt));
        a->fx.draw(a->text);
    }
    a->celebration.update(float(a->dt));   // les célébrations de victoire : au-dessus de tout, panneaux compris
    a->celebration.draw(a->text);
    if (course_open) {                 // le cours d'une IA, avec sa vraie entrée
        a->in = saved_in;
        a->ui.hovering = false;
        draw_course(*a);
    }
    // Un message posé sur le plateau (« les Blancs passent ») disparaît dès que
    // la partie est finie : les scores prennent sa place.
    if (a->toast_at.x >= 0 && ((a->scene == Scene::Game && a->game.match.over())
                               || (a->scene == Scene::Tutorial && a->tuto.match.over())))
        a->toast.clear();
    // Le « toast » : un message bref qui apparaît, reste ~3 s et s'efface. Son
    // opacité est une fonction du temps écoulé depuis son arrivée : montée en
    // 0,2 s (tk × 5), descente sur la dernière demi-seconde ((4 − tk) × 2). Pas
    // de minuterie à gérer : seule l'heure de départ est stockée.
    float tk = float(a->time - a->toast_t);
    if (tk < 4.0f && !a->toast.empty()) {
        float al = clamp01(std::min(tk * 5, (4.0f - tk) * 2));
        float s = a->s, fs = a->toast_size * s;
        // Un message long (l'indice d'un puzzle nomme tous les bons coups) passe
        // sur plusieurs lignes : `wrap` le coupe à 60 % de la largeur de la
        // fenêtre au plus, et la boîte prend la largeur de sa ligne la plus longue.
        const std::vector<std::string> lines = a->text.wrap(Font::Bold, fs, a->toast, std::min(a->w * 0.6f, 900 * s));
        float tw = 0;
        for (const auto& l : lines) tw = std::max(tw, a->text.width(Font::Bold, fs, l));
        const float lh = a->text.line_height(Font::Bold, fs);
        float w = tw + 2.8f * fs, h = 2.7f * fs + (lines.size() - 1) * lh;
        V2 c = a->toast_at.x >= 0 ? a->toast_at : V2{a->w * 0.5f, a->h - 67 * s};
        Box b{c.x - w / 2, c.y - h / 2 + (1 - al) * 20 * s, w, h};   // il monte un peu en apparaissant
        const float r = std::min(h / 2, 1.35f * fs);   // une ligne : une pilule ; plusieurs : les mêmes coins, pas un ballon
        draw::shadow({b.x, b.y + 6 * s, b.w, b.h}, r, 20 * s, hex(0x000000, uint8_t(120 * al)));
        draw::round_box(b, r, with_alpha(hex(0x10151d), 0.95f * al));
        draw::round_frame(b, r, 1, with_alpha(pal::accent, 0.6f * al));
        for (size_t i = 0; i < lines.size(); i++)
            a->text.draw(Font::Bold, fs, lines[i], {b.center().x, b.center().y - lines.size() * lh / 2 + i * lh + lh * 0.05f}, with_alpha(pal::text, al), Align::Center);
    }
    // Un fondu au noir de 0,25 s après chaque changement de scène : un
    // rectangle noir sur toute la fenêtre dont l'opacité décroît. C'est le
    // moyen le plus simple de rendre une transition douce.
    float fade = 1 - clamp01(float(a->time - a->scene_t0) / 0.25f);
    if (fade > 0) draw::rect({0, 0, float(a->w), float(a->h)}, hex(0x000000, uint8_t(255 * fade)));

    // Le curseur : une main au-dessus de ce qui se clique (indiqué par la scène).
    SDL_SetCursor(a->ui.hovering ? a->cursor_hand : a->cursor_arrow);
    // La saisie de texte n'est active QUE quand un champ a le focus : sinon,
    // sur certaines plateformes, un clavier virtuel ou une fenêtre de méthode
    // de saisie apparaîtrait en permanence.
    if (!a->ui.focus.empty() != SDL_TextInputActive(a->window)) {
        if (!a->ui.focus.empty()) SDL_StartTextInput(a->window);
        else SDL_StopTextInput(a->window);
    }

    // Le « mode repos » : dans les écrans sans partie, si rien ne bouge (pas
    // d'effet en cours, aucune action depuis une seconde), on dessine 30 images
    // par seconde au lieu de 60. L'œil ne voit pas la différence sur des
    // figurines qui s'animent à 8–20 images/s, mais le processeur et le GPU
    // travaillent deux fois moins (ventilateurs, batterie).
    const bool calm = arts_done && (a->scene == Scene::Menu || a->scene == Scene::Setup || a->scene == Scene::Themes || a->scene == Scene::Puzzles)
                      && a->course.empty() && a->fx.empty() && a->time - a->last_input > 1.0 && a->time - a->scene_t0 > 0.5;
    if (calm) {
        // On attend le temps qu'il reste pour faire 1/30 s, moins 12 ms : la
        // présentation elle-même attend le prochain rafraîchissement de l'écran
        // (~1/60 s), il ne faut pas ajouter les deux attentes.
        const double left = 1.0 / 30 - (now_seconds() - a->time) - 0.012;
        if (left > 0) SDL_Delay(Uint32(left * 1000));
    }

    // 6. Afficher : l'image dessinée « en coulisse » (double tampon) devient
    //    visible d'un coup, jamais à moitié dessinée.
    // Fenêtre réduite, ou cachée derrière une autre : 10 images/s, pour que la
    // partie continue. (L'affichage n'attend peut-être plus l'écran : sans cette
    // pause, la boucle tournerait à plein régime.)
    if (a->frames_left < 0 && (SDL_GetWindowFlags(a->window) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN | SDL_WINDOW_OCCLUDED))) SDL_Delay(100);
    SDL_RenderPresent(a->renderer);

    // 7. Les fronts ne valent que pour UNE image : on les remet à zéro. Les
    //    états durables (souris, bouton tenu) restent.
    a->in.pressed = a->in.released = a->in.rpressed = false;
    a->in.wheel = 0;
    a->in.files.clear();
    a->in.keys.clear();
    a->in.text.clear();
    a->in.edit_keys.clear();
    return SDL_APP_CONTINUE;
}


// -----------------------------------------------------------------------------
//  UNE SCÈNE COMPLÈTE : LA PARTIE
// -----------------------------------------------------------------------------
// Le `switch` ci-dessus appelle une fonction par écran. Voici la plus importante, réduite
// à l'essentiel : c'est ici que la souris, les règles, les IA et le dessin se rencontrent.
//
//      scene_game, à chaque image
//        ├─ 1. les touches (Échap, F, U…)
//        ├─ 2. game_logic : la partie avance SEULE (fin, passe, coup de l'IA)
//        ├─ 3. où est le plateau dans la fenêtre
//        ├─ 4. la souris : board.input rend un coup, ou rien
//        ├─ 5. dessiner : fond, plateau, effets, panneau et ses boutons
//        └─ 6. la carte de fin
//
// Dans une scène, `a` est une référence (App&) : on écrit a.game. `auto& g = a.game` donne
// un nom court à la partie ; le `&` compte : sans lui, `g` serait une COPIE, et les
// changements seraient perdus.

// Ce qui avance sans le joueur. La fonction est appelée à chaque image et ne fait souvent
// RIEN : elle regarde où en est la partie, fait au plus une chose, et sort (`return`).
void game_logic(App& a) {
    auto& g = a.game;
    const bool anim = g.board.animating(a.time);   // une pièce est-elle en train de bouger ?
    // … (les fins particulières des puzzles)

    // La partie est finie. `g.over` retient qu'on l'a déjà traité : sans lui, la musique de
    // fin repartirait 60 fois par seconde. On attend la fin de l'animation du dernier coup.
    if (g.match.over()) {
        if (!g.over && !anim) {
            g.over = true;
            g.over_t = a.time;
            // … (le son, l'Exploit, la campagne, les records, la fête)
        }
        return;
    }
    if (anim) return;                     // on ne joue pas pendant qu'une pièce bouge
    if (g.paused && !g.step_asked) return;   // pas à pas : on attend « Suivant » (play_move remet step_asked à false)

    const int side = g.match.to_move();
    Slot& sl = g.slot[side];              // qui doit jouer : un humain ou une IA
    // … (le camp gelé par un pouvoir : 04_pouvoirs.cpp)

    // Ce camp ne peut plus bouger : il passe, tout seul. On ne peut pas « attendre » 0,8 s
    // (la fenêtre se figerait) : on note l'HEURE du passage, et on regarde à chaque image si
    // elle est arrivée. Un camp bloqué le reste, donc les passes suivantes sont immédiates.
    if (must_pass(g.match.pos, g.match.walls)) {
        // …
        if (g.pass_at < 0) g.pass_at = a.time + (g.match.has_passed(side) || silent ? 0.0 : 0.8);
        if (a.time >= g.pass_at) {
            g.pass_at = -1;
            a.play_move(Move::none());
        }
        return;
    }
    // À une IA de jouer : lancer sa réflexion, ou demander si elle a fini. Ce bloc est
    // détaillé à la fin de 03_ia.cpp.
    if (!sl.human()) {
        // … think, puis poll à chaque image, puis a.play_move(m)
    }
    // Reste le cas d'un humain : rien à faire ici, c'est board.input (plus bas) qui
    // attend son coup.
}

void scene_game(App& a) {
    auto& g = a.game;
    const float s = a.s;                  // l'échelle : toutes les longueurs sont multipliées par s
    // …

    // 1. Les touches. `a.go` change d'écran ; on sort aussitôt, car la partie est quittée.
    if (a.in.key(SDLK_ESCAPE)) {
        if (g.puzzle_mode) leave_puzzle(a);
        else a.go(g.campaign ? Scene::Campaign : Scene::Menu);
        return;
    }
    if (a.in.key(SDLK_F)) g.board.flipped = !g.board.flipped;   // F : retourner le plateau
    if ((a.in.key(SDLK_U) || a.in.key(SDLK_BACKSPACE)) && !g.campaign) a.undo_move();
    // …

    // 2. La partie avance.
    game_logic(a);
    // … (l'analyse : relancée quand la position a changé et qu'on affiche la barre ou l'indice)

    // 3. La place de chaque chose, recalculée à chaque image depuis la taille de la fenêtre :
    //    c'est ce qui permet de la redimensionner. Le panneau prend 450 à droite, le plateau
    //    le plus grand carré qui tient dans le reste.
    const float margin = 34 * s, panel_w = 450 * s, bar_w = 26 * s, frame = 26 * s, gap = 22 * s;
    const float left_w = a.w - panel_w - 3 * margin;
    float B = std::min(a.h - 2 * margin - 2 * frame - 10 * s, left_w - bar_w - gap - 2 * frame);
    B = std::floor(B / 24) * 24;          // 24 = 3 × 8 : un nombre entier de pixels par case, en 8 × 8 comme en 6 × 6
    // … (bx, by : le coin du plateau, centré dans la place qui reste)
    g.board.area = {std::floor(bx), std::floor(by), B, B};
    Box panel{a.w - margin - panel_w, margin, panel_w, a.h - 2 * margin};
    // … (le fond, la barre d'évaluation)

    // 4. La souris. `human_turn` : c'est à un humain, et il peut bouger. `modal` : la carte de
    //    fin est affichée, le plateau ne doit plus réagir.
    const int side = g.match.to_move();
    bool human_turn = !g.match.over() && g.slot[side].human() && !must_pass(g.match.pos, g.match.walls);
    bool modal = g.over && a.time > g.over_t + 0.3;
    // …
    auto mv = g.board.input(a.in, g.match.pos, human_turn && !g.board.animating(a.time) && !g.power_aim, modal);
    // `mv` est un std::optional<Move> : un coup, ou rien (presque toujours rien).
    // `if (mv)` : y a-t-il un coup ? `*mv` : ce coup.
    if (mv) a.play_move(*mv);

    // 5. Dessiner. `Look` rassemble ce que le plateau doit montrer en plus de la position :
    //    figurines, flèche de l'indice, coordonnées… (02_plateau.cpp)
    BoardView::Look look;
    // …
    look.coords = a.settings.show_coords;
    look.human_turn = human_turn;
    // …
    g.board.draw(a.text, a.board_textures, a.game_theme(), g.match.pos, look, a.time, s);
    a.fx.update(float(a.ui.dt));          // les effets avancent, puis se dessinent, AU-DESSUS du plateau
    a.fx.draw(a.text);

    // Le panneau de droite : les joueurs, les onglets, les boutons. Un bouton se dessine et
    // répond dans la même ligne (08_outils.cpp, partie 6).
    a.ui.blocked = modal;                 // sous la carte de fin, ces boutons ne réagissent pas
    a.ui.panel(panel);
    // …
    if (a.ui.button("g_undo", bbox(1), "Annuler", Style::Normal, g.match.history.size() > g.undo_floor && !g.campaign, 16)) a.undo_move();
    if (a.ui.button("g_flip", bbox(2), "Retourner", Style::Normal, true, 16)) g.board.flipped = !g.board.flipped;
    // …

    // 6. La partie finie, un court instant après : la carte avec le résultat, par-dessus.
    if (g.over && a.time > g.over_t + 0.3) draw_game_over(a, g.board.area.inset(-26 * s));
    a.ui.blocked = false;                 // les autres écrans ne doivent pas hériter du blocage
}


// -----------------------------------------------------------------------------
//  LA FIN
// -----------------------------------------------------------------------------
// L'ordre compte : sauvegarder d'abord (rien ne peut plus échouer après), puis
// arrêter tout ce qui tourne dans d'autres fils AVANT de détruire les données
// qu'ils utilisent. Un fil qui survivrait à l'objet qu'il lit planterait le
// programme à la fermeture — le genre de bogue qui n'arrive « qu'une fois sur
// cent ».
void SDL_AppQuit(void* appstate, SDL_AppResult result) {
    App* a = static_cast<App*>(appstate);
    if (!a) return;
    if (a->screenshot.empty()) a->save_settings();       // réglages, campagne, records (les tests n'y touchent pas)
    // La fenêtre fermée en plein travail : le puzzle ouvert dans l'éditeur, le
    // dessin ou le thème de l'Atelier sont enregistrés aussi (comme le ferait
    // le bouton « Retour »), sinon ils seraient perdus sans avertissement.
    if (a->screenshot.empty() && a->scene == Scene::Editor && !a->editor.p.id.empty() && editor_dirty(*a)) editor_save(*a);
    if (a->screenshot.empty() && a->scene == Scene::Studio) {
        if (a->studio.modified) studio_save(*a);
        if (a->studio.theme_modified) studio_theme_save(*a);
    }
    // Tout est enregistré : on quitte tout de suite. Arrêter le reste dans
    // l'ordre pouvait prendre une vingtaine de secondes : la recherche d'une IA
    // ou de l'indice qui finit son étape, un vieux fil d'IA attendu, et surtout
    // un serveur de son qui répond mal (celui de WSL, au bout d'un moment) :
    // fermer le flux ou le son de SDL attendait. std::_Exit termine le
    // processus sans rien détruire ; le système libère la mémoire, les fils et
    // la fenêtre. On vide d'abord les tampons d'écriture (cout, cerr, stdio).
    // Les captures d'écran (tests) gardent l'arrêt complet ci-dessous, qui
    // vérifie à chaque essai que tout s'arrête bien dans l'ordre.
    if (a->screenshot.empty()) { std::cout.flush(); std::cerr.flush(); std::fflush(nullptr); std::_Exit(result == SDL_APP_FAILURE); }
    a->audio.close();                                    // le son d'abord : son fil lit nos échantillons
    // Le son démarre dans un fil à lui (Audio::open) : un serveur de son qui ne
    // répond pas fait attendre SDL 30 s avant d'abandonner, et la fenêtre ne doit
    // pas l'attendre. Si ce fil attend encore à la fermeture, on ne peut ni
    // l'attendre (30 s) ni arrêter SDL sous ses pieds : on note qu'il est coincé…
    const bool audio_stuck = a->audio.stuck();
    a->leave_game();                                     // les IA de la partie arrêtent de chercher
    for (auto& sl : a->game.slot) sl.agent.reset();
    a->course_net.reset();                               // le réseau des plateaux du cours sur les ResNets (« Comprendre cette IA »)
    stop_art_stream();                                   // les fils de chargement des dessins
    g_graveyard.join_all();                              // attendre les fils d'IA abandonnés (on leur a demandé
                                                         // de s'arrêter : c'est l'affaire d'une fraction de seconde)
    AiAgent::clear_pool();                               // les joueurs gardés en réserve (réseaux chargés)
    // Puis les ressources de la carte graphique, tant que le moteur de rendu
    // existe encore (SDL le détruit après cette fonction) : les textures des
    // glyphes, des plateaux, des images de sprites.
    a->text.clear();
    a->board_textures.clear();
    for (auto& sp : a->sprites)
        if (sp.texture) SDL_DestroyTexture(sp.texture);
    // … et on quitte tout de suite, tout étant enregistré : std::_Exit termine le
    // processus sans rien détruire de plus (ni destructeurs, ni SDL_Quit).
    if (audio_stuck) { std::fflush(nullptr); std::_Exit(0); }
    delete a;
}
