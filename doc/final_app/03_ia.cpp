// =============================================================================
//  03_IA — une IA qui réfléchit sans figer la fenêtre (app/yolah_app.cpp, @@AI)
// =============================================================================
//
//  LE PROBLÈME
//  -----------
//  Une IA réfléchit de 0,1 à 10 secondes par coup. Si on appelait
//  `player->play(position)` dans SDL_AppIterate, la boucle de jeu (01_boucle.cpp)
//  s'arrêterait pendant tout ce temps : plus d'image, plus d'animation, la
//  fenêtre « ne répond plus ». La recherche doit donc tourner dans un AUTRE FIL
//  (thread), pendant que le fil principal continue de dessiner 60 images par
//  seconde.
//
//  LE SCHÉMA : DEMANDER, PUIS DEMANDER « C'EST PRÊT ? » À CHAQUE IMAGE
//  ------------------------------------------------------------------
//    image n     : think(position, jeton)  → lance un fil qui cherche le coup
//    images n+1… : poll(jeton)             → « pas encore » (la fenêtre vit)
//    image n+k   : poll(jeton)             → « voici le coup » → on le joue
//  Le fil principal ne BLOQUE jamais : il interroge (« polling »). Le résultat
//  passe d'un fil à l'autre par un drapeau atomique `done` : le fil de
//  recherche écrit le coup PUIS met `done` à vrai ; le fil principal lit `done`
//  PUIS le coup. Les opérations atomiques (ordre séquentiel par défaut)
//  garantissent qu'il voit bien le coup écrit avant.
//
//  LE JETON
//  --------
//  Chaque position de la partie a un numéro (`GameState::token`, incrémenté à
//  chaque coup, annulation, pouvoir). Une recherche lancée sur la position 41
//  dont le résultat arrive alors que le joueur a annulé un coup (position 42)
//  ne doit SURTOUT PAS être jouée : `poll` ne rend un coup que si son jeton est
//  celui demandé. C'est le moyen standard d'ignorer les réponses périmées.
//
//  ABANDONNER UNE RECHERCHE
//  ------------------------
//  On ne peut pas tuer un fil en C++ sans risquer de laisser de la mémoire ou un
//  verrou dans un état incohérent. Quand une recherche devient inutile (partie
//  quittée, coup annulé), on lui DEMANDE de s'arrêter (Player::request_stop :
//  chaque joueur de l'app a un drapeau d'arrêt que sa boucle de recherche
//  consulte), et on confie le fil à un « cimetière » (Graveyard) qui le
//  rejoindra (join) quand il aura fini, une fraction de seconde plus tard.
//  C'est l'arrêt COOPÉRATIF : le fil s'arrête lui-même, proprement, au prochain
//  point où il regarde son drapeau.
// =============================================================================


// -----------------------------------------------------------------------------
//  LE CIMETIÈRE DES FILS
// -----------------------------------------------------------------------------
// Un `std::thread` doit être rejoint (`join`) ou détaché avant d'être détruit,
// sinon le programme s'arrête (std::terminate). `join` attend la fin du fil :
// impossible dans le fil principal sans figer la fenêtre. Le cimetière garde
// les fils abandonnés avec leur drapeau `done`, et `reap` (appelé à chaque
// image) rejoint ceux qui ont fini — à ce moment `join` est instantané.
struct Graveyard {
    std::vector<std::pair<std::shared_ptr<std::atomic<bool>>, std::thread>> threads;
    void bury(std::shared_ptr<std::atomic<bool>> done, std::thread t) {
        if (t.joinable()) threads.emplace_back(std::move(done), std::move(t));
    }
    void reap() {
        for (size_t i = 0; i < threads.size();) {
            if (threads[i].first->load()) {   // fini : le rejoindre ne bloque pas
                threads[i].second.join();
                threads.erase(threads.begin() + i);
            } else {
                i++;
            }
        }
    }
    void join_all() {   // à la fermeture : là, on peut attendre
        for (auto& [d, t] : threads) t.join();
        threads.clear();
    }
};
Graveyard g_graveyard;


// -----------------------------------------------------------------------------
//  L'AGENT : une IA de la partie
// -----------------------------------------------------------------------------
class AiAgent {
public:
    // LA RÉSERVE DE JOUEURS. Créer un joueur peut coûter cher : un joueur à
    // réseau (MCTS ResNet) lit 140 Mo de poids, les envoie sur le GPU, « chauffe »
    // le réseau sur plusieurs tailles de lots (cuDNN y choisit ses algorithmes),
    // et le tout premier démarre CUDA (sous WSL, l'affichage partage le GPU et
    // gèle pendant ce temps). Plutôt que de le recréer à chaque partie, on le
    // GARDE : à la fin d'une partie, l'agent rend son joueur à une réserve
    // (`give_back`) ; une nouvelle partie avec la même configuration le reprend
    // (`take`). Le joueur est ainsi créé une fois par session.
    explicit AiAgent(json cfg, double random_moves = 0) : sh_(take(std::move(cfg))), random_moves_(random_moves) {}
    ~AiAgent() {
        cancel();
        if (ins_) g_graveyard.bury(ins_->done, std::move(ins_thread_));   // l'avis du réseau en cours (plus bas)
        give_back(sh_);
    }
    // À la fermeture, une fois les fils rejoints : libérer les joueurs de la
    // réserve. Une variable statique serait détruite après main, quand CUDA est
    // déjà arrêté, et libérer un réseau du GPU à ce moment ferait planter.
    static void clear_pool() { pool().clear(); }

    // LE PRÉCHARGEMENT : créer le joueur AVANT d'en avoir besoin, en arrière-
    // plan, et le mettre dans la réserve. La campagne s'en sert pour le prochain
    // adversaire, pendant que le joueur lit la carte de fin de partie : la partie
    // suivante démarre alors sans attendre. Le fil de chargement tient le verrou
    // du joueur pendant sa création : si la partie commence avant la fin, sa
    // première recherche attend simplement sur ce verrou.
    static void preload(const json& cfg) {
        const std::string key = cfg.dump();
        for (auto& p : pool())
            if (p->cfg.dump() == key) return;   // déjà là
        auto sh = std::make_shared<Shared>();
        sh->cfg = cfg;
        give_back(sh);
        auto done = std::make_shared<std::atomic<bool>>(false);
        g_graveyard.bury(done, std::thread([sh, done] {
            {
                std::lock_guard lock(sh->m);
                try {
                    if (!sh->player) {
                        sh->player = Player::create(sh->cfg);
                        { std::lock_guard il(sh->info_m); sh->info = sh->player->info(); }
                    }
                } catch (const std::exception&) {}   // la partie réessaiera (et dira pourquoi)
            }
            done->store(true);
        }));
    }

    // Lancer la recherche d'un coup sur `pos`, numérotée `token`. `dead` et `keys`
    // ne servent qu'au solveur exact, dans deux objectifs des puzzles dont l'état
    // ne se lit pas sur le plateau : quels camps ne peuvent plus prendre toutes
    // leurs cibles, où sont les rois et combien de tours il reste.
    void think(const Yolah& pos, uint64_t token, uint8_t dead = 0, KeyState keys = {}) {
        cancel();                                   // une seule recherche à la fois
        auto job = std::make_shared<Job>();
        job->token = token;
        job_ = job;
        auto sh = sh_;
        // Les IA faibles jouent parfois un coup au hasard (réglage « coups au
        // hasard ») : le tirage est fait ICI, dans le fil principal, avec le
        // générateur de l'agent (un générateur aléatoire n'est pas sûr entre fils).
        const bool random = random_moves_ > 0 && std::uniform_real_distribution<double>(0, 1)(rng_) < random_moves_;
        const uint32_t seed = rng_();
        // Le fil reçoit des COPIES de tout ce qu'il utilise (la position, les
        // pointeurs partagés `sh` et `job`) : rien ne lui sera retiré sous les
        // pieds si la partie est quittée pendant qu'il cherche.
        thread_ = std::thread([sh, job, pos, random, seed, dead, keys] {
            std::lock_guard lock(sh->m);            // un joueur n'est utilisé que par une recherche à la fois
            if (random) {   // un coup au hasard, après une courte pause (comme s'il réfléchissait)
                auto mv = legal_moves(pos);
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                job->move = mv[seed % mv.size()];
                job->seconds = 0.3;
                job->done->store(true);
                return;
            }
            try {
                if (!sh->player) {                  // créé à la première recherche (ou déjà là : réserve, préchargement)
                    sh->player = Player::create(sh->cfg);
                    { std::lock_guard il(sh->info_m); sh->info = sh->player->info(); }
                }
                if (auto* sp = dynamic_cast<SolverPlayer*>(sh->player.get())) sp->set_state(dead, keys);
                const double t0 = now_seconds();
                // `running` dit à cancel() quel joueur arrêter. Une annulation
                // arrivée AVANT est vue ici : play() remet à zéro le drapeau
                // d'arrêt du joueur en commençant, elle serait perdue.
                sh->running = sh->player.get();
                if (!job->cancelled->load()) job->move = sh->player->play(pos);
                sh->running = nullptr;
                job->seconds = now_seconds() - t0;
            } catch (const std::exception& e) {
                job->error = e.what();              // une erreur (réseau introuvable…) : montrée au joueur, pas un plantage
            }
            job->done->store(true);                 // EN DERNIER : tout ce qui précède est visible du fil principal
        });
    }
    // Le coup de la recherche `token`, si elle est finie (sinon false : on
    // redemandera à l'image suivante).
    bool poll(uint64_t token, Move& move, double& seconds, std::string& error) {
        if (!job_ || job_->token != token || !job_->done->load()) return false;
        if (thread_.joinable()) thread_.join();      // le fil a fini : join est immédiat
        move = job_->move;
        seconds = job_->seconds;
        error = job_->error;
        job_.reset();
        return true;
    }
    bool thinking(uint64_t token) const { return job_ && job_->token == token; }
    // Abandonner la recherche en cours : demander l'arrêt au joueur (il rend vite
    // son meilleur coup du moment, que personne ne lira), confier le fil au
    // cimetière. Sans cette demande, un MCTS réglé sur 10 s continuerait 10 s à
    // occuper tous les cœurs après qu'on a quitté la partie.
    void cancel() {
        if (!job_) return;
        job_->cancelled->store(true);
        if (Player* p = sh_->running.load()) p->request_stop();
        g_graveyard.bury(job_->done, std::move(thread_));
        job_.reset();
    }

    // La description du joueur (une ligne, dans le panneau). Le verrou `info_m`
    // n'est PAS celui des recherches (`m`), tenu pendant toute la réflexion : le
    // fil principal qui l'attendrait figerait la fenêtre. Un second verrou, tenu
    // le temps d'une copie, protège seulement ce texte.
    std::string info() const { std::lock_guard il(sh_->info_m); return sh_->info; }

    // L'AVIS DU RÉSEAU. Le ResNet intuitif peut montrer sur le plateau ce que son
    // réseau pense : ses coups préférés, les cases qui comptent (`map`). Même
    // schéma que think / poll : on demande avec un jeton (rien si c'est déjà fait
    // ou en cours), et on interroge à chaque image. Le calcul prend le verrou `m`
    // du joueur : le réseau, chargé une seule fois, sert aux deux. Les plateaux
    // du cours sur les ResNets s'en servent aussi (App::course_net).
    void request_insight(const Yolah& pos, uint64_t token, bool map) {
        if (ins_ && ins_->token == token && (ins_->map || !map)) return;
        if (ins_) g_graveyard.bury(ins_->done, std::move(ins_thread_));
        auto job = std::make_shared<InsightJob>();
        job->token = token;
        job->map = map;
        ins_ = job;
        auto sh = sh_;
        ins_thread_ = std::thread([sh, job, pos, map] {
            std::lock_guard lock(sh->m);
            try {
                if (!sh->player) {
                    sh->player = Player::create(sh->cfg);
                    { std::lock_guard il(sh->info_m); sh->info = sh->player->info(); }
                }
                if (auto* pp = dynamic_cast<PolicyPlayer*>(sh->player.get())) job->in = pp->insight(pos, map);
            } catch (const std::exception&) {}
            job->done->store(true);
        });
    }
    // L'avis demandé avec ce jeton, ou nullptr s'il n'est pas prêt (vide si le
    // joueur n'est pas un PolicyPlayer).
    const PolicyPlayer::Insight* insight(uint64_t token) {
        if (!ins_ || ins_->token != token || !ins_->done->load()) return nullptr;
        if (ins_thread_.joinable()) ins_thread_.join();
        return &ins_->in;
    }

private:
    struct InsightJob {                          // une demande d'avis : comme Job, avec son résultat
        std::shared_ptr<std::atomic<bool>> done = std::make_shared<std::atomic<bool>>(false);
        uint64_t token = 0;
        bool map = false;
        PolicyPlayer::Insight in;
    };
    std::shared_ptr<InsightJob> ins_;
    std::thread ins_thread_;
    // Ce que l'agent partage avec ses fils : le joueur, sa configuration, son
    // verrou. Tenu par un shared_ptr : il vit tant que l'agent OU un fil encore
    // en cours s'en sert.
    struct Shared {
        std::mutex m;
        json cfg;
        std::unique_ptr<Player> player;
        std::mutex info_m;                       // pour `info` seul : écrit par le fil de recherche, lu par l'interface
        std::string info;
        std::atomic<Player*> running{nullptr};   // le joueur dans play(), pour l'arrêter (atomique : écrit par le fil de recherche, lu par le fil principal)
    };
    // Une recherche : son jeton, son résultat, son drapeau de fin.
    struct Job {
        std::shared_ptr<std::atomic<bool>> done = std::make_shared<std::atomic<bool>>(false);
        std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
        uint64_t token = 0;
        Move move = Move::none();
        double seconds = 0;
        std::string error;
    };
    std::shared_ptr<Shared> sh_;
    std::shared_ptr<Job> job_;
    std::thread thread_;
    double random_moves_ = 0;
    std::mt19937 rng_{std::random_device{}()};

    // La réserve : les joueurs hors partie, du plus ancien au plus récent. Au plus
    // POOL_MAX (les réseaux et les tables de transposition prennent de la
    // mémoire) : au-delà, le plus ancien s'en va (libéré quand sa dernière
    // recherche se termine, grâce au shared_ptr). Utilisée par le seul fil
    // principal : pas de verrou.
    static constexpr size_t POOL_MAX = 6;
    static std::vector<std::shared_ptr<Shared>>& pool() { static std::vector<std::shared_ptr<Shared>> p; return p; }
    static std::shared_ptr<Shared> take(json cfg) {
        const std::string key = cfg.dump();          // la configuration complète sert de clé (temps par coup compris)
        auto& p = pool();
        for (size_t i = 0; i < p.size(); i++)
            if (p[i]->cfg.dump() == key) {
                auto sh = p[i];
                p.erase(p.begin() + long(i));
                return sh;
            }
        auto sh = std::make_shared<Shared>();
        sh->cfg = std::move(cfg);
        return sh;
    }
    static void give_back(std::shared_ptr<Shared> sh) {
        if (!sh) return;
        auto& p = pool();
        p.push_back(std::move(sh));
        if (p.size() > POOL_MAX) p.erase(p.begin());
    }
};


// -----------------------------------------------------------------------------
//  DANS LA LOGIQUE DE LA PARTIE (extrait de game_logic, appelé à chaque image)
// -----------------------------------------------------------------------------
// À l'IA de jouer : si elle ne réfléchit pas encore à CETTE position, on lance
// la recherche ; sinon on demande si elle a fini. Le coup reçu est vérifié (une
// IA défaillante ne doit pas pouvoir casser la partie) avant d'être joué.
//
//     if (!sl.human() && !g.paused) {
//         if (!sl.agent->thinking(g.token)) {
//             sl.agent->think(g.match.pos, g.token);   // (un puzzle donne aussi l'état de ses cibles et de ses rois)
//             g.think_t0 = a.time;                     // pour afficher « réfléchit… 1,2 s »
//         }
//         Move m = Move::none();
//         double secs = 0;
//         std::string err;
//         if (sl.agent->poll(g.token, m, secs, err)) {
//             sl.last_seconds = secs;
//             if (!err.empty()) {                       // erreur : la partie se met en pause, avec le message
//                 sl.error = err;
//                 g.paused = true;
//                 a.notify(sl.spec->name + tr(" : erreur (") + err + ")");
//             } else if (!is_legal(g.match.pos, m, g.match.walls)) {   // coup illégal : idem
//                 g.paused = true;
//                 a.notify(sl.spec->name + tr(" a proposé un coup illégal : ") + move_name(m));
//             } else {
//                 a.play_move(m);                       // le modèle change, le plateau anime (02_plateau.cpp)
//             }
//         }
//     }
