// =============================================================================
//  07_CHARGEMENT — charger sans faire attendre (app/yolah_app.cpp, @@ART, @@MAIN)
// =============================================================================
//
//  LE PROBLÈME
//  -----------
//  L'application a environ 365 dessins (les planches d'animation des
//  figurines, les cases et cadres des thèmes : 200 Mo de PNG). Tout charger au
//  démarrage prenait 4,3 s d'écran « Chargement… ». Or le joueur ne voit
//  d'abord que le menu, le thème par défaut et les figurines des IA.
//
//  LES TROIS IDÉES
//  ---------------
//  1. CHARGER D'ABORD CE QUI EST VU D'ABORD. Avant le menu : 48 dessins
//     seulement (0,35 s). Le reste ensuite, EN ARRIÈRE-PLAN, dans l'ordre où le
//     joueur peut l'atteindre : les thèmes du haut de la liste avant ceux du
//     bas (il faut plus de temps pour descendre jusqu'à eux).
//  2. DÉCODER DANS D'AUTRES FILS, ENVOYER À LA CARTE GRAPHIQUE DANS LE FIL
//     PRINCIPAL. Décompresser un PNG est un calcul pur : n'importe quel fil peut
//     le faire. Mais le moteur de rendu de SDL ne s'utilise que depuis le fil
//     principal : les planches décodées attendent dans une FILE, et le fil
//     principal en envoie quelques-unes à chaque image.
//  3. UN BUDGET PAR IMAGE, ET DES ENVOIS NI TROP GROS NI TROP PETITS. Une image
//     dure 16 ms à 60 images/s. Le chargement n'en prend que ~4 ms par image.
//     Une grosse planche (jusqu'à 60 ms d'un coup sous WSL) est envoyée en
//     bandes d'environ 1,5 Mo, sur plusieurs images : assez gros pour un
//     transfert efficace (beaucoup de petits envois coûtent cher aussi), assez
//     petit pour garder l'image fluide.
//  Et une règle de sûreté : un dessin pas encore arrivé est simplement ABSENT
//  (`find_art` rend nullptr) et sa figurine est dessinée sous sa forme simple.
//  Un repli pour chaque ressource rend le chargement progressif sans danger.
// =============================================================================


// -----------------------------------------------------------------------------
//  1. LE PREMIER LOT : tous les cœurs, et on attend
// -----------------------------------------------------------------------------
// Les dessins indispensables avant le menu. Les fils décodent en parallèle
// (chacun prend le dessin suivant grâce à un compteur atomique : pas de
// verrou, pas de travail fait deux fois) ; quand ils ont tous fini (les
// `jthread` sont rejoints à la sortie du bloc), le fil principal envoie les
// textures et range les dessins dans la table `g_arts`.
void load_arts(const std::vector<std::string>& ids) {
    std::vector<std::unique_ptr<Art>> arts(ids.size());
    std::vector<char> ok(ids.size(), 0);
    std::atomic<size_t> next{0};
    const unsigned nt = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    {
        std::vector<std::jthread> pool;
        for (unsigned t = 0; t < nt; t++)
            pool.emplace_back([&] {
                for (size_t i; (i = next.fetch_add(1)) < ids.size();) {   // « prendre le suivant » : fetch_add rend l'ancienne valeur
                    arts[i] = std::make_unique<Art>();
                    ok[i] = load_art(ids[i], *arts[i], true);
                    // les niveaux réduits (½, ¼…) sont calculés ici aussi : la figurine
                    // dessinée petite utilise une version réduite, plus nette et plus rapide
                    if (ok[i] && arts[i]->lazy) arts[i]->build_levels();
                }
            });
    }
    for (size_t i = 0; i < ids.size(); i++)
        if (ok[i]) {
            if (arts[i]->lazy) arts[i]->update_texture();   // sur la carte graphique ; les pixels en mémoire sont libérés
            g_arts[ids[i]] = std::move(arts[i]);
        }
}


// -----------------------------------------------------------------------------
//  2. LE FLUX D'ARRIÈRE-PLAN : une file entre des fils
// -----------------------------------------------------------------------------
// Les fils de décodage DÉPOSENT les planches décodées dans `ready` ; le fil
// principal les RETIRE. Le verrou ne protège que ces deux gestes (quelques
// instructions) : le décodage lui-même se fait hors verrou.
struct ArtStream {
    std::vector<std::string> ids;    // par ordre de priorité
    std::atomic<size_t> next{0};     // le prochain à décoder (partagé par les fils)
    std::atomic<bool> stop{false};   // arrêter (fermeture de l'application)
    std::mutex m;
    std::deque<std::pair<std::string, std::unique_ptr<Art>>> ready;   // décodés, en attente de leur texture
    size_t placed = 0;               // rangés dans g_arts (fil principal seulement)
    std::vector<std::jthread> pool;
} g_art_stream;

void start_art_stream(std::vector<std::string> ids) {
    auto& st = g_art_stream;
    st.ids = std::move(ids);
    // La moitié des cœurs : l'interface et les IA gardent les autres. Charger
    // en arrière-plan ne doit pas ralentir le premier plan.
    const unsigned nt = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
    for (unsigned t = 0; t < nt; t++)
        st.pool.emplace_back([&st] {
            for (size_t i; !st.stop && (i = st.next.fetch_add(1)) < st.ids.size();) {
                auto art = std::make_unique<Art>();
                if (!load_art(st.ids[i], *art, true)) art.reset();   // un dessin illisible : on le déposera vide (compté quand même)
                else if (art->lazy) art->build_levels();
                std::lock_guard lock(st.m);
                st.ready.push_back({st.ids[i], std::move(art)});
            }
        });
}
// À la fermeture : demander l'arrêt, puis rejoindre les fils (clear() détruit
// les jthread, qui attendent la fin de leur fil). Un fil finit le dessin en
// cours puis voit `stop`.
void stop_art_stream() {
    g_art_stream.stop = true;
    g_art_stream.pool.clear();
}


// -----------------------------------------------------------------------------
//  3. L'ENVOI À LA CARTE GRAPHIQUE : un budget par image, par bandes
// -----------------------------------------------------------------------------
// Appelé au début de chaque image (01_boucle.cpp) avec budget = 0,004 s. Une
// planche peut être envoyée sur plusieurs images : son état (quelle planche,
// quel niveau réduit, quelle ligne) est gardé d'une image à l'autre dans des
// variables `static`. Une planche n'est rangée dans `g_arts` qu'une fois
// COMPLÈTE : on ne dessine jamais une texture à moitié remplie.
bool pump_arts(double budget) {
    auto& st = g_art_stream;
    static std::pair<std::string, std::unique_ptr<Art>> cur;   // la planche en cours d'envoi
    static size_t level = 0;                                   // son niveau (0 : pleine taille, puis ½, ¼…)
    static int row = 0;                                        // la prochaine ligne à envoyer
    static std::vector<SDL_Texture*> made;                     // ses textures déjà créées
    if (st.placed >= st.ids.size()) return true;               // tout est là
    const double t0 = now_seconds();
    while (now_seconds() - t0 < budget) {
        if (!cur.second) {   // prendre la planche suivante dans la file
            {
                std::lock_guard lock(st.m);
                if (st.ready.empty()) break;                   // rien de prêt : on rend la main à l'image
                cur = std::move(st.ready.front());
                st.ready.pop_front();
            }
            if (!cur.second || !cur.second->lazy) {   // illisible, ou petit dessin de l'atelier (sa texture à son premier dessin)
                if (cur.second && !g_arts.count(cur.first)) g_arts[cur.first] = std::move(cur.second);
                cur = {};
                st.placed++;
                continue;
            }
            level = 0;
            row = 0;
            made.clear();
        }
        Art& art = *cur.second;
        const Art::Level& L = art.pending[level];
        if (row == 0) {   // un nouveau niveau : sa texture vide
            SDL_Texture* t = SDL_CreateTexture(draw::R, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, L.w, L.h);
            SDL_SetTextureBlendMode(t, SDL_BLENDMODE_BLEND);
            SDL_SetTextureScaleMode(t, art.smooth ? SDL_SCALEMODE_LINEAR : SDL_SCALEMODE_NEAREST);   // pixel art : sans lissage
            made.push_back(t);
        }
        // Une bande d'environ 1,5 Mo (au moins 16 lignes) : SDL_UpdateTexture
        // avec un rectangle ne met à jour que ces lignes.
        const int band = std::max(16, int((1536 * 1024) / (size_t(L.w) * sizeof(Pixel))));
        const int n = std::min(band, L.h - row);
        const SDL_Rect r{0, row, L.w, n};
        SDL_UpdateTexture(made.back(), &r, L.px.data() + size_t(row) * L.w, L.w * int(sizeof(Pixel)));
        row += n;
        if (row < L.h) continue;               // le niveau n'est pas fini
        row = 0;
        if (++level < art.pending.size()) continue;   // niveau suivant
        // Complète : ses textures, ses pixels en mémoire libérés, et dans la table.
        art.tex = made[0];
        art.levels.assign(made.begin() + 1, made.end());
        art.pending.clear();
        art.pending.shrink_to_fit();
        art.dirty = false;
        if (!g_arts.count(cur.first)) g_arts[cur.first] = std::move(cur.second);
        else for (SDL_Texture* t : made) SDL_DestroyTexture(t);   // (l'atelier l'a créé entre-temps : on garde le sien)
        cur = {};
        st.placed++;
    }
    if (st.placed >= st.ids.size()) {   // le dernier : on rejoint les fils, on rend la mémoire au système
        st.pool.clear();
#ifdef __GLIBC__
        malloc_trim(0);    // glibc garde la mémoire libérée pour lui ; malloc_trim la rend
#endif
        return true;
    }
    return false;
}


// -----------------------------------------------------------------------------
//  L'ORDRE DE PRIORITÉ
// -----------------------------------------------------------------------------
// Rend (premier lot, reste). Le premier lot : les petits dessins de l'atelier
// (pas des planches rendues : l'atelier et ses sprites en ont besoin), les
// figurines des IA, celle du joueur et ses armures, le thème par défaut. Le
// reste : thème après thème dans l'ordre de leur liste, puis les gros plans de
// la campagne, puis tout le reste. La variante blanche d'une planche (« _blanc »)
// la suit toujours. Un ensemble `taken` évite les doublons : chaque dessin
// apparaît une seule fois, à sa place la plus prioritaire.
std::pair<std::vector<std::string>, std::vector<std::string>> art_priorities(const App& a) {
    std::vector<std::string> all;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(art_dir(), ec))
        if (e.path().extension() == ".json") all.push_back(e.path().stem().string());
    std::sort(all.begin(), all.end());
    const std::set<std::string> exists(all.begin(), all.end());
    std::set<std::string> taken;
    std::vector<std::string> first, rest;
    auto add = [&](std::vector<std::string>& v, const std::string& id) {
        if (id.empty() || !exists.count(id) || taken.count(id)) return;
        taken.insert(id);
        v.push_back(id);
        if (exists.count(id + "_blanc") && !taken.count(id + "_blanc")) { taken.insert(id + "_blanc"); v.push_back(id + "_blanc"); }
    };
    auto sprite_art = [&](const std::string& sid) -> std::string {   // le dessin d'un sprite (vide : un sprite dessiné par code)
        for (auto& sp : a.sprites) if (sp.id == sid) return sp.art;
        return "";
    };
    auto theme_arts = [&](std::vector<std::string>& v, const Theme& t) {   // tout ce qu'un thème affiche
        for (const std::string* id : {&t.tile_light, &t.tile_dark, &t.hole_art, &t.frame_art}) add(v, *id);
        const PieceSet* ps = a.piece_set(t.piece_set.empty() ? "classique" : t.piece_set);
        if (!ps) return;
        if (ps->players) for (auto& ai : a.roster) add(v, sprite_art(ai.sprite));
        for (auto& id : ps->black) add(v, sprite_art(id));
        for (auto& id : ps->white) add(v, sprite_art(id));
        for (auto& [who, id] : ps->cast) add(v, sprite_art(id));
        add(v, sprite_art(ps->human));
    };
    // le premier lot
    for (auto& id : all)
        if (!load_json(art_dir() / (id + ".json")).value("smooth", false)) add(first, id);   // les petits dessins de l'atelier
    for (auto& ai : a.roster) add(first, sprite_art(ai.sprite));                             // les figurines des IA (le menu les montre)
    for (auto& id : all)
        if (id.rfind("fig_human", 0) == 0 && id.find("_hd") == std::string::npos) add(first, id);   // le joueur et ses armures
    for (auto& t : a.themes)
        if (t.id == Settings{}.theme) theme_arts(first, t);                                  // le thème par défaut
    // le reste, par ordre d'accès
    for (auto& t : a.themes) theme_arts(rest, t);
    for (auto& id : all)
        if (id.rfind("fig_human", 0) == 0) add(rest, id);                                    // les gros plans de la campagne
    for (auto& id : all) add(rest, id);                                                      // tout le reste
    return {first, rest};
}


// -----------------------------------------------------------------------------
//  AU DÉMARRAGE (extrait de SDL_AppInit)
// -----------------------------------------------------------------------------
// La liste des IA est lue AVANT les dessins (elle sert à l'ordre de priorité).
//
//     a->roster = load_roster(g_paths.assets / "ai_roster.json");
//     {
//         auto [first, rest] = art_priorities(*a);
//         load_arts(first);                    // 0,35 s : puis le menu s'affiche
//         start_art_stream(std::move(rest));   // les 317 autres arrivent en ~20 s, sans saccade
//     }
//
// Mesuré : 4,3 s → 0,35 s avant le menu ; pendant le flux, une seule image
// lente (59 ms) en 12 s, le menu à 40-50 images/s.
