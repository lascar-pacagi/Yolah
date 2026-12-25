// =============================================================================
//  01_BOUCLE — la boucle de jeu de l'application (app/yolah_app.cpp, @@MAIN)
// =============================================================================
//
//  CE QUE MONTRE CE FICHIER
//  ------------------------
//  Tout jeu vidéo est une BOUCLE : lire ce que le joueur a fait (événements),
//  faire avancer le monde d'un petit pas de temps (logique), dessiner l'image,
//  l'afficher, recommencer — 30 à 60 fois par seconde. Ce fichier montre cette
//  boucle telle que l'application Yolah l'écrit avec SDL3.
//
//  SDL3 « POSSÈDE » LA BOUCLE
//  --------------------------
//  Avec SDL3 et `#define SDL_MAIN_USE_CALLBACKS`, on n'écrit pas `main()` ni la
//  boucle `while (running) { ... }` : on fournit quatre fonctions que SDL
//  appelle lui-même.
//      SDL_AppInit     une fois au début : fenêtre, moteur de rendu, données ;
//      SDL_AppEvent    pour CHAQUE événement (souris, clavier, fermeture…) ;
//      SDL_AppIterate  une fois par image : logique + dessin + affichage ;
//      SDL_AppQuit     une fois à la fin : sauvegarde, arrêt des fils.
//  Avantage : le même code marche sur les plateformes où le système, et non le
//  programme, rythme les images (navigateur, mobile).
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
//  L'ÉTAT DE L'ENTRÉE
// -----------------------------------------------------------------------------
// Une image voit l'entrée sous deux formes :
//   • des ÉTATS durables : la position de la souris, le bouton tenu (`down`) ;
//   • des FRONTS d'une seule image : le bouton vient d'être enfoncé
//     (`pressed`) ou relâché (`released`), les touches pressées (`keys`), le
//     texte tapé. Ils sont remis à zéro à la fin de chaque image.
// Pourquoi les deux ? Un bouton réagit au front (un clic = une action, même si
// le bouton reste enfoncé dix images), un glisser-déposer lit l'état (la pièce
// suit la souris tant que le bouton est tenu).
struct Input {
    V2 mouse{-1, -1};
    bool down = false;       // bouton gauche tenu
    bool pressed = false;    // enfoncé pendant cette image (front montant)
    bool released = false;   // relâché pendant cette image (front descendant)
    bool rdown = false, rpressed = false;   // bouton droit : tenu, enfoncé cette image
    float wheel = 0;         // crans de molette cette image (somme : plusieurs événements possibles)
    // Fichiers reçus cette image : déposés sur la fenêtre (« drop ») ou choisis
    // dans une boîte de dialogue (le « but » passé à App::choose_file).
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
    //    pendant ~4 ms (07_chargement.cpp). Les
    //    fichiers choisis dans une boîte de dialogue (qui répond depuis un autre
    //    fil) sont récupérés.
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
