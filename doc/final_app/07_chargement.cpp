// =============================================================================
//  07_CHARGEMENT — charger ce qui se voit, un peu en avance (app/yolah_app.cpp, @@ART, @@MAIN)
// =============================================================================
//
//  LE PROBLÈME
//  -----------
//  L'application a environ 445 dessins (les planches d'animation des
//  figurines, les cases et cadres des plateaux : 200 Mo de PNG). Décompressés
//  et envoyés à la carte graphique avec leurs niveaux réduits, ils prennent
//  4,5 Go. Or un plateau ne montre qu'UN jeu de figurines : environ 350 Mo.
//
//  LES QUATRE IDÉES
//  ----------------
//  1. NE CHARGER QUE CE QUI SE VOIT. Au démarrage, on lit seulement la
//     DESCRIPTION de chaque dessin (son .json : taille, animations, ancre…).
//     Les pixels d'une planche sont demandés la première fois qu'on veut la
//     dessiner (`Art::ready`).
//  2. DEMANDER UN PEU EN AVANCE. Dès qu'un plateau est choisi, on demande tout
//     son jeu de figurines (`prefetch_arts`) ; dans la liste des plateaux, dès
//     que la souris s'arrête sur l'un d'eux. Le plus souvent, les planches
//     sont là avant qu'on en ait besoin.
//  3. DÉCODER DANS D'AUTRES FILS, ENVOYER DEPUIS LE FIL PRINCIPAL, AVEC UN
//     BUDGET. Décompresser un PNG est un calcul pur : n'importe quel fil peut
//     le faire. Mais le moteur de rendu de SDL ne s'utilise que depuis le fil
//     principal : il y consacre ~4 ms par image (une image dure 16 ms à
//     60 images/s). Une grosse planche (jusqu'à 60 ms d'un coup sous WSL) part
//     en bandes d'environ 1,5 Mo : assez gros pour un transfert efficace
//     (beaucoup de petits envois coûtent cher aussi), assez petit pour garder
//     l'image fluide.
//  4. RENDRE LA PLACE. Au-delà de 768 Mo, les planches qui n'ont pas servi
//     depuis longtemps sont retirées de la carte graphique, la plus ancienne
//     d'abord. C'est un CACHE : si on en a de nouveau besoin, on les recharge.
//
//  LE TRAJET D'UNE PLANCHE
//  -----------------------
//
//     fil principal            fils de décodage             fil principal
//     -------------            ----------------             -------------
//     request_art  --queue-->  decode_art     --ready-->    pump_arts
//     (demander)               (PNG + niveaux)              (carte graphique)
//          ^                                                     |
//          |                                                     v
//          +------------- drop_textures  <-- (cache plein) --  Art::tex
//
//  Et une règle de sûreté : on ne dessine jamais une planche incomplète. Tant
//  qu'elle n'est pas là, la figurine n'apparaît pas ; elle arrive ensuite en
//  fondu. Un fichier illisible est marqué `failed`, et la figurine est dessinée
//  sous sa forme simple.
// =============================================================================


// -----------------------------------------------------------------------------
//  0. UNE PLANCHE EN MÉMOIRE
// -----------------------------------------------------------------------------
// Un `Art` est un dessin animé de app/assets/art. Ses images sont rangées dans UN seul
// PNG, la « planche » : une ligne par animation, une colonne par image.
//
//      idle      □ □ □ □ □ □ …     (au repos)
//      move      □ □ □ …           (pendant un déplacement)
//      blocked   □ □ □ □ …         (ne peut plus bouger)
//      win       □ □ □ □ □ …       (la partie est gagnée)
//
// Afficher une image de l'animation, c'est copier à l'écran le bon carré de la planche.
// Extrait de la structure :
struct Art {
    std::string id, name = "Nouveau dessin", kind = "piece";   // kind : pièce, case, trou, cadre ou décor
    int size = 32;                        // le côté d'une image, en pixels
    std::vector<ArtAnim> anims;           // les animations : nom, images par seconde, en boucle ou non
    SDL_Texture* tex = nullptr;           // la planche sur la carte graphique (nullptr : pas chargée)
    std::vector<SDL_Texture*> levels;   // la même, réduite de moitié 1, 2, … fois : pour dessiner petit sans scintiller
    bool lazy = false;                    // figurine rendue : ses pixels restent sur le disque, lus seulement au besoin
    size_t bytes = 0;                     // sa taille sur la carte graphique, pour respecter le budget
    double used = 0, shown_at = 0; // quand elle a été dessinée la dernière fois ; quand elle est arrivée
    bool loading = false, failed = false; // demandée, pas encore là ; illisible
    bool wanted = false;                  // on a voulu la dessiner avant son arrivée : elle apparaîtra en fondu
    bool ready();                         // peut-on la dessiner ? Sinon, la demande (plus bas)
    float fade() const;                   // son opacité, de 0 à 1
    void drop_textures();                 // la retire de la carte graphique
    // …
};
// `find_art("fig_human")` retrouve un Art par son nom dans la table de tous les dessins.


// -----------------------------------------------------------------------------
//  1. L'ÉTAT PARTAGÉ : deux files, un verrou
// -----------------------------------------------------------------------------
constexpr size_t ART_BUDGET = size_t(768) << 20;   // 768 Mo sur la carte graphique : deux jeux de figurines
constexpr double ART_KEEP = 5;                     // on ne retire jamais une planche dessinée il y a moins de 5 s

// `queue` va du fil principal aux fils de décodage, `ready` en revient. Le
// verrou `m` ne protège que ces deux files et `stop` ; il n'est tenu que le
// temps de déposer ou de prendre un élément. `waiting` et `bytes` ne sont lus
// et écrits que par le fil principal : ils n'ont pas besoin de verrou.
struct ArtStream {
    std::mutex m;
    std::condition_variable cv;      // réveille un fil de décodage quand il y a du travail
    std::deque<std::string> queue;   // à décoder : ce qui se dessine maintenant devant, ce qui pourrait servir derrière
    std::deque<std::pair<std::string, std::unique_ptr<Art>>> ready;   // décodées, en attente de leur texture (nullptr : illisible)
    bool stop = false;               // arrêter (fermeture de l'application)
    int waiting = 0;                 // demandées, pas encore sur la carte graphique (fil principal)
    size_t bytes = 0;                // la place prise sur la carte graphique (fil principal)
    std::vector<std::jthread> pool;
} g_art_stream;

// Les captures d'écran des tests : chaque planche est chargée sur-le-champ.
// L'image obtenue ne doit pas dépendre de la vitesse de la machine.
bool g_art_sync = false;


// -----------------------------------------------------------------------------
//  2. DEMANDER UNE PLANCHE (fil principal)
// -----------------------------------------------------------------------------
// Le décodage lui-même, dans n'importe quel fil. Le résultat est un `Art` à
// part, que personne d'autre ne connaît : aucun verrou n'est nécessaire
// pendant ce long calcul. `build_levels` lit le PNG et calcule aussi les
// niveaux réduits (½, ¼…) : une figurine dessinée petite utilise une version
// réduite, plus nette et plus rapide.
std::unique_ptr<Art> decode_art(const std::string& id) {
    auto art = std::make_unique<Art>();
    int w, h, n;
    // stbi_info ne lit que l'en-tête du PNG : un fichier absent ou qui n'est pas une image est vu tout de suite
    if (!load_art(id, *art, true) || !stbi_info((art_dir() / (id + ".png")).string().c_str(), &w, &h, &n)) return nullptr;
    art->build_levels();
    return art;
}

// Les textures d'une planche sont prêtes : on les donne au dessin de la table.
// Entre la demande et maintenant, le dessin a pu disparaître de la table ou être
// remplacé : on le RECHERCHE par son nom au lieu de garder un pointeur, qui
// pourrait ne plus être valable.
void place_art(const std::string& id, std::vector<SDL_Texture*> made, size_t bytes) {
    Art* art = find_art(id);
    if (!art || !art->lazy || art->tex) {
        for (SDL_Texture* t : made) SDL_DestroyTexture(t);
        return;
    }
    art->tex = made[0];                                    // la pleine taille
    art->levels.assign(made.begin() + 1, made.end());      // ½, ¼…
    art->dirty = false;
    art->loading = false;
    art->bytes = bytes;
    art->used = art->shown_at = now_seconds();             // `used` : pour le cache ; `shown_at` : pour le fondu
    g_art_stream.bytes += bytes;
}

// urgent : la planche est en train d'être dessinée ; sinon, elle est demandée
// en avance. On peut appeler cette fonction à chaque image : une planche déjà
// là, déjà demandée ou illisible ne coûte qu'un test.
void request_art(Art& art, bool urgent) {
    if (!art.lazy || art.tex || art.failed) return;
    auto& st = g_art_stream;
    if (g_art_sync) {   // les tests : tout de suite, dans ce fil
        auto d = decode_art(art.id);
        if (!d) { art.failed = true; return; }
        size_t bytes = 0;
        for (auto& L : d->pending) bytes += L.px.size() * sizeof(Pixel);
        d->update_texture();
        std::vector<SDL_Texture*> made{d->tex};
        made.insert(made.end(), d->levels.begin(), d->levels.end());
        place_art(art.id, made, bytes);
        art.shown_at = 0;   // pas de fondu
        return;
    }
    if (art.loading) {   // déjà demandée
        if (!urgent || art.wanted) return;
        // Elle l'était en avance, on en a besoin maintenant : elle passe devant
        // les autres. Si elle n'est plus dans la file, un fil la décode déjà.
        std::lock_guard lock(st.m);
        if (auto it = std::find(st.queue.begin(), st.queue.end(), art.id); it != st.queue.end()) {
            st.queue.erase(it);
            st.queue.push_front(art.id);
        }
        art.wanted = true;
        return;
    }
    art.loading = true;
    art.wanted = urgent;
    st.waiting++;
    // Les fils de décodage sont créés à la première demande, puis restent. La
    // moitié des cœurs : l'interface et les IA gardent les autres.
    if (st.pool.empty()) {
        const unsigned nt = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
        for (unsigned t = 0; t < nt; t++)
            st.pool.emplace_back([&st] {
                std::unique_lock lock(st.m);
                for (;;) {
                    // Dormir jusqu'à ce qu'il y ait du travail (ou l'arrêt). `wait`
                    // relâche le verrou pendant le sommeil et le reprend au réveil.
                    st.cv.wait(lock, [&] { return st.stop || !st.queue.empty(); });
                    if (st.stop) return;
                    const std::string id = std::move(st.queue.front());
                    st.queue.pop_front();
                    lock.unlock();               // le long calcul se fait HORS du verrou
                    auto art = decode_art(id);
                    lock.lock();
                    st.ready.push_back({id, std::move(art)});
                }
            });
    }
    {
        std::lock_guard lock(st.m);
        if (urgent) st.queue.push_front(art.id);
        else st.queue.push_back(art.id);
    }
    st.cv.notify_one();
}

// Appelée par tous les dessins : « puis-je te dessiner maintenant ? ». Si la
// réponse est non, la question vaut demande. Elle note aussi l'heure du dernier
// usage, dont le cache se sert.
bool Art::ready() {
    if (!lazy) return true;                  // un des rares petits dessins en pixels : tout est déjà en mémoire
    if (!tex) request_art(*this, true);
    if (!tex) return false;                  // (avec g_art_sync, elle est déjà là)
    used = now_seconds();
    return true;
}
// L'opacité, de 0 à 1 en 0,2 s après l'arrivée. Seulement si on l'a attendue
// (`wanted`) : une planche arrivée en avance est dessinée normalement.
float Art::fade() const {
    return lazy && wanted ? float(std::clamp((now_seconds() - shown_at) / 0.2, 0.0, 1.0)) : 1.0f;
}


// -----------------------------------------------------------------------------
//  3. AU DÉMARRAGE : les descriptions
// -----------------------------------------------------------------------------
// Tous les .json, et les pixels des rares petits dessins en pixels (ils ne
// pèsent presque rien). Les fils se partagent le travail grâce à un compteur atomique :
// `fetch_add` rend l'ancienne valeur, donc chaque fil prend le dessin suivant,
// sans verrou et sans que deux fils prennent le même. Les `jthread` sont
// rejoints à la sortie du bloc : ensuite, tout est lu.
void load_arts() {
    std::vector<std::string> ids;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(art_dir(), ec))
        if (e.path().extension() == ".json") ids.push_back(e.path().stem().string());
    std::vector<std::unique_ptr<Art>> arts(ids.size());
    std::vector<char> ok(ids.size(), 0);     // pas vector<bool> : deux fils écriraient dans le même octet
    std::atomic<size_t> next{0};
    const unsigned nt = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
    {
        std::vector<std::jthread> pool;
        for (unsigned t = 0; t < nt; t++)
            pool.emplace_back([&] {
                for (size_t i; (i = next.fetch_add(1)) < ids.size();) {
                    arts[i] = std::make_unique<Art>();
                    ok[i] = load_art(ids[i], *arts[i], true);   // true : pour une planche, la description seulement
                }
            });
    }
    for (size_t i = 0; i < ids.size(); i++)
        if (ok[i]) g_arts[ids[i]] = std::move(arts[i]);
}


// -----------------------------------------------------------------------------
//  4. À CHAQUE IMAGE : envoyer à la carte graphique, puis rendre la place
// -----------------------------------------------------------------------------
// Appelée au début de chaque image (01_boucle.cpp) avec budget = 0,004 s. Une
// planche peut être envoyée sur plusieurs images : son état (quelle planche,
// quel niveau, quelle ligne) est gardé d'une image à l'autre dans des variables
// `static`. Rend true quand plus rien n'est en route.
bool pump_arts(double budget) {
    auto& st = g_art_stream;
    static std::pair<std::string, std::unique_ptr<Art>> cur;   // la planche en cours d'envoi
    static size_t level = 0, bytes = 0;                        // son niveau (0 : pleine taille, puis ½, ¼…), sa taille
    static int row = 0;                                        // la prochaine ligne à envoyer
    static std::vector<SDL_Texture*> made;                     // ses textures déjà créées
    const double t0 = now_seconds();
    while (st.waiting > 0 && now_seconds() - t0 < budget) {
        if (!cur.second) {   // prendre la planche suivante
            {
                std::lock_guard lock(st.m);
                if (st.ready.empty()) break;                   // rien de prêt : on rend la main à l'image
                cur = std::move(st.ready.front());
                st.ready.pop_front();
            }
            if (!cur.second) {   // illisible : on ne la demandera plus
                if (Art* art = find_art(cur.first)) { art->failed = true; art->loading = false; }
                st.waiting--;
                continue;
            }
            level = bytes = 0;
            row = 0;
            made.clear();
        }
        Art& art = *cur.second;
        const Art::Level& L = art.pending[level];
        if (row == 0) {   // un nouveau niveau : sa texture, vide
            SDL_Texture* t = SDL_CreateTexture(draw::R, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, L.w, L.h);
            SDL_SetTextureBlendMode(t, SDL_BLENDMODE_BLEND);
            SDL_SetTextureScaleMode(t, SDL_SCALEMODE_LINEAR);
            made.push_back(t);
            bytes += L.px.size() * sizeof(Pixel);
        }
        // Une bande d'environ 1,5 Mo (au moins 16 lignes) : SDL_UpdateTexture
        // avec un rectangle ne met à jour que ces lignes.
        const int band = std::max(16, int((1536 * 1024) / (size_t(L.w) * sizeof(Pixel))));
        const int n = std::min(band, L.h - row);
        const SDL_Rect r{0, row, L.w, n};
        SDL_UpdateTexture(made.back(), &r, L.px.data() + size_t(row) * L.w, L.w * int(sizeof(Pixel)));
        row += n;
        if (row < L.h) continue;                      // le niveau n'est pas fini
        row = 0;
        if (++level < art.pending.size()) continue;   // niveau suivant
        place_art(cur.first, std::move(made), bytes);   // complète : on peut la dessiner
        made.clear();
        cur = decltype(cur){};                        // détruit l'Art décodé : ses pixels en mémoire sont libérés
        st.waiting--;
#ifdef __GLIBC__
        if (st.waiting == 0) malloc_trim(0);   // glibc garde la mémoire libérée pour lui ; malloc_trim la rend au système
#endif
    }
    // Le cache est plein : retirer les planches les moins récemment dessinées,
    // jusqu'à repasser sous le budget. Celles des 5 dernières secondes restent
    // toujours : si l'écran montre plus que le budget, on dépasse le budget
    // plutôt que de recharger sans fin ce qui est affiché.
    if (st.bytes > ART_BUDGET) {
        std::vector<Art*> old;
        for (auto& [id, art] : g_arts)
            if (art->lazy && art->tex && t0 - art->used > ART_KEEP) old.push_back(art.get());
        std::sort(old.begin(), old.end(), [](Art* x, Art* y) { return x->used < y->used; });
        for (Art* art : old) {
            if (st.bytes <= ART_BUDGET) break;
            art->drop_textures();
        }
    }
    return st.waiting == 0;
}
// Retire une planche de la carte graphique. Sa description reste dans la table :
// le prochain dessin la redemandera.
void Art::drop_textures() {
    if (tex) SDL_DestroyTexture(tex);
    for (SDL_Texture* l : levels) SDL_DestroyTexture(l);
    tex = nullptr;
    levels.clear();
    dirty = true;
    g_art_stream.bytes -= bytes;
    bytes = 0;
}
// À la fermeture : demander l'arrêt, réveiller les fils qui dorment, puis les
// rejoindre (clear() détruit les jthread, qui attendent la fin de leur fil).
// `stop` est écrit sous le verrou : sinon un fil pourrait tester la condition
// juste avant, s'endormir juste après, et ne jamais être réveillé.
void stop_art_stream() {
    {
        std::lock_guard lock(g_art_stream.m);
        g_art_stream.stop = true;
    }
    g_art_stream.cv.notify_all();
    g_art_stream.pool.clear();
}


// -----------------------------------------------------------------------------
//  5. UN PEU EN AVANCE : le jeu de figurines du plateau (méthodes de App)
// -----------------------------------------------------------------------------
    // Tout ce que le plateau du thème t peut montrer : ses cases, ses trous, son
    // cadre, et les pièces du joueur et de chaque IA, dans les deux couleurs.
    void prefetch_arts(const Theme& t) const {
        if (g_art_sync) return;
        auto want = [](const std::string& id) { if (Art* art = id.empty() ? nullptr : find_art(id)) request_art(*art, false); };
        for (const std::string* id : {&t.tile_light, &t.tile_dark, &t.hole_art, &t.frame_art}) want(*id);
        auto units = [&](const std::string& who) {
            for (int side : {BLACK, WHITE})
                for (const SpriteDef* sp : board_units(t, side, who)) {
                    const Art* art = sp->art.empty() ? nullptr : find_art(sp->art);
                    // les Blancs ont leur propre planche quand il y en a une
                    if (art) want(side == WHITE && !art->white.empty() ? art->white : sp->art);
                }
        };
        units("human");
        for (auto& ai_ : roster) units(ai_.id);
    }
    // À chaque image, mais ne fait quelque chose que si le plateau, le jeu de
    // pièces ou l'armure change, ou si une partie commence : `key` résume tout cela.
    std::string prefetched;
    void prefetch_board() {
        const bool playing = scene == Scene::Game;
        const Theme& t = playing ? game_theme() : theme();
        const std::string key = t.id + "/" + active_set(t).id + "/" + std::to_string(armor_level) + (playing ? "/game" : "");
        if (key == prefetched) return;
        prefetched = key;
        prefetch_arts(t);
    }


// -----------------------------------------------------------------------------
//  AU DÉMARRAGE (extrait de SDL_AppInit)
// -----------------------------------------------------------------------------
//
//     load_arts();                 // les descriptions
//     …                            // les réglages : on connaît le plateau choisi
//     a->prefetch_board();         // son jeu de figurines
//     // avant la première image, au plus 2 s : les autres arriveront en fondu
//     while (!pump_arts(0.05) && now_seconds() - art_t0 < 2) SDL_Delay(1);
//
// Mesuré sans fenêtre, sur un Mac à 18 cœurs : un jeu complet arrive en 0,1 à
// 0,4 s quand on change de plateau ; l'envoi prend au plus 6 ms par image ; en
// changeant sans arrêt de plateau, on monte à 1,8 Go, puis on redescend vers
// 770 Mo.
