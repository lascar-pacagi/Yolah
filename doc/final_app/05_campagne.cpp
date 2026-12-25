// =============================================================================
//  05_CAMPAGNE — une progression, des récompenses, une sauvegarde
//               (app/yolah_app.cpp, @@SCENE_CAMPAIGN)
// =============================================================================
//
//  CE QUE MONTRE CE FICHIER
//  ------------------------
//  La campagne est un SYSTÈME DE PROGRESSION : un chemin fixé à travers le jeu,
//  une récompense à chaque étape, la progression gardée d'une session à
//  l'autre. Six niveaux ; dans chacun, le joueur bat toutes les IA, de la plus
//  faible à la plus forte, à 2 s par coup, sans indice ni retour en arrière
//  (une partie perdue se rejoue). L'avantage de départ diminue de niveau en
//  niveau.
//
//  TROIS IDÉES
//  -----------
//  1. LA DIFFICULTÉ SE MESURE. Combien vaut une pièce adverse enfermée ? deux
//     points d'avance ? On ne le devine pas : un match rapide (Minimax à la
//     place du joueur contre MCTS ResNet, 4 parties par niveau) a donné les
//     écarts moyens +23, +19, +10, +1, −1,2, −2 pour les niveaux 1 à 6. La pente
//     est régulière, sauf une marche entre les niveaux 3 et 4 : une pièce
//     enfermée vaut bien plus que quelques points, car elle perd TOUS ses coups
//     futurs. Le ressenti du concepteur (« c'est dur ») dépend de son propre
//     niveau ; une mesure ne ment pas.
//  2. UN ÉTAT MINIMAL, TOUT LE RESTE CALCULÉ. Trois valeurs sont sauvegardées :
//     le niveau, les IA déjà battues dans ce niveau, les étoiles du dernier.
//     L'armure, les badges, le prochain adversaire en sont DÉDUITS
//     (`campaign_look`, `campaign_next`). Deux valeurs sauvegardées qui disent
//     la même chose finissent toujours par se contredire.
//  3. LES RÉCOMPENSES SE VOIENT. Chaque niveau change l'armure de la figurine
//     du joueur (bronze, argent, or, bouclier, épée, armure étincelante), chaque
//     IA battue ajoute un badge qui scintille, et chaque niveau débloque un
//     pouvoir pour les parties normales (04_pouvoirs.cpp).
// =============================================================================


// -----------------------------------------------------------------------------
//  LES NIVEAUX : une table de données, pas du code
// -----------------------------------------------------------------------------
// Chaque niveau est une ligne : la couleur du joueur, les pièces de l'IA
// enfermées au départ, les points d'avance du joueur. Changer l'équilibre du
// jeu = changer un nombre ici, sans toucher à la logique.
struct CampLevel { int side, ai_shut, bonus; };
static constexpr CampLevel CAMP_LEVELS[NB_CAMP_LEVELS] = {
    {WHITE, 3, 0},    // 1 : Blancs, l'IA a 3 pièces enfermées          (écart moyen mesuré +23)
    {WHITE, 2, 0},    // 2 : Blancs, 2 pièces enfermées                   (+19)
    {WHITE, 1, 1},    // 3 : Blancs avec 1 point, 1 pièce enfermée        (+10)
    {BLACK, 0, 3},    // 4 : Noirs avec 3 points d'avance                 (+1)
    {BLACK, 0, 1},    // 5 : Noirs avec 1 point                           (−1,2)
    {BLACK, 0, 0}};   // 6 : Noirs sans handicap                          (−2)
// (Les Noirs jouent en premier et gagnent 47 % des parties entre joueurs de
// même force, contre 20 % aux Blancs : jouer les Blancs est déjà un handicap,
// d'où les trois premiers niveaux AVEC les Blancs mais avec un gros avantage.)


// -----------------------------------------------------------------------------
//  L'ÉTAT SAUVEGARDÉ (membres de Settings, écrits dans settings.json)
// -----------------------------------------------------------------------------
//     int camp_level = 0;                     // 0..5 : le niveau en cours ; 6 : campagne finie
//     std::vector<std::string> camp_beaten;   // les IA battues DANS CE NIVEAU
//     int camp_stars = 0;                     // les étoiles du dernier niveau (gardées une fois la campagne finie)
// En JSON : "campaign": {"level": 2, "beaten": ["random", "beginner"], "stars": 0}.
// À la lecture, chaque valeur est bornée (std::clamp) : un fichier modifié à la
// main ou venu d'une ancienne version ne doit pas pouvoir faire planter le jeu.


// -----------------------------------------------------------------------------
//  QUI AFFRONTER ?
// -----------------------------------------------------------------------------
// Les IA de la campagne : celles du roster (déjà rangées de la plus faible à la
// plus forte), sauf le solveur réservé aux puzzles, le joueur parfait réservé à
// Bébé Yolah et celles qui ne peuvent pas tourner sur cette machine (un réseau
// absent, une bibliothèque manquante…).
std::vector<const AiSpec*> campaign_ais() const {
    std::vector<const AiSpec*> v;
    for (auto& ai : roster)
        if (!ai.puzzles_only && !ai.baby_only && ai.available) v.push_back(&ai);
    return v;
}
bool camp_beaten(const std::string& id) const {
    return std::find(settings.camp_beaten.begin(), settings.camp_beaten.end(), id) != settings.camp_beaten.end();
}
// Le prochain adversaire : la première IA pas encore battue dans ce niveau.
// Déduit de l'état, jamais stocké.
const AiSpec* campaign_next() const {
    if (settings.camp_level >= NB_CAMP_LEVELS) return nullptr;
    for (const AiSpec* ai : campaign_ais())
        if (!camp_beaten(ai->id)) return ai;
    return nullptr;
}


// -----------------------------------------------------------------------------
//  JOUER UNE PARTIE DE CAMPAGNE
// -----------------------------------------------------------------------------
// La ligne du niveau devient une position de départ (handicap_position : les
// pièces enfermées dans leur coin, entourées de trous ; les points de bonus
// comme scores de départ) et deux joueurs (« human » et l'id de l'IA, selon la
// couleur). Le temps par coup est fixe (CAMPAIGN_SECONDS = 2 s) : tout le
// monde joue la même campagne. Les réglages personnels des IA sont ignorés
// (dans App::launch, `g.campaign` choisit les options par défaut).
void start_campaign_game() {
    const AiSpec* ai_ = campaign_next();
    if (!ai_) { go(Scene::Campaign); return; }
    game.puzzle_mode = false;
    game.campaign = true;
    game.camp_event = 0;
    const CampLevel& L = CAMP_LEVELS[std::min(settings.camp_level, NB_CAMP_LEVELS - 1)];
    const int shut[2] = {L.side == BLACK ? 0 : L.ai_shut, L.side == WHITE ? 0 : L.ai_shut};   // les pièces enfermées : celles de l'IA
    const int bonus[2] = {L.side == BLACK ? L.bonus : 0, L.side == WHITE ? L.bonus : 0};      // les points : ceux du joueur
    const std::string ai_id = ai_->id;
    launch(handicap_position(shut[BLACK], shut[WHITE], bonus[BLACK], bonus[WHITE]),
           L.side == BLACK ? "human" : ai_id, L.side == WHITE ? "human" : ai_id, CAMPAIGN_SECONDS);
}
// Une partie gagnée (appelé par game_logic à la fin de la partie) : l'IA est
// battue dans ce niveau ; si toutes le sont, on passe au niveau suivant et la
// liste repart de zéro. `camp_event` dit à la célébration et à la carte de fin
// ce qui vient d'arriver (1 : un niveau terminé, 2 : la campagne entière). On
// sauvegarde TOUT DE SUITE : si le jeu plante ou est fermé brutalement juste
// après, la victoire n'est pas perdue.
void campaign_won(const std::string& id) {
    auto& st = settings;
    if (st.camp_level >= NB_CAMP_LEVELS) return;
    if (!camp_beaten(id)) st.camp_beaten.push_back(id);
    if (st.camp_level == NB_CAMP_LEVELS - 1) st.camp_stars = int(st.camp_beaten.size());
    bool all = true;
    for (const AiSpec* ai_ : campaign_ais()) all = all && camp_beaten(ai_->id);
    if (all) {
        st.camp_level++;
        st.camp_beaten.clear();
        game.camp_event = st.camp_level >= NB_CAMP_LEVELS ? 2 : 1;
    }
    save_settings();
    campaign_look();
}
// Recommencer : l'état revient à zéro, et tout ce qui en est déduit suit.
void reset_campaign() {
    settings.camp_level = 0;
    settings.camp_beaten.clear();
    settings.camp_stars = 0;
    save_settings();
    campaign_look();
}


// -----------------------------------------------------------------------------
//  PRÉCHARGER LE PROCHAIN ADVERSAIRE
// -----------------------------------------------------------------------------
// Pendant que le joueur lit la carte de fin de partie (ou regarde la page de
// la campagne), on crée en arrière-plan le joueur du prochain adversaire, avec
// EXACTEMENT la configuration de sa future partie (la clé de la réserve de
// joueurs : 03_ia.cpp). « Suivant » lance alors la partie sans attendre le
// chargement d'un réseau. Une fois par adversaire et par session.
std::string preloaded_ai;
void preload_campaign_next() {
    const AiSpec* n = campaign_next();
    if (!n || n->id == preloaded_ai) return;
    preloaded_ai = n->id;
    AiAgent::preload(game_config(with_options(*n, json::object()), CAMPAIGN_SECONDS));
}


// -----------------------------------------------------------------------------
//  CE QUI SE DÉDUIT DE L'ÉTAT : l'armure et les badges
// -----------------------------------------------------------------------------
// L'armure = le niveau atteint (fig_human_a1 … a6 ; App::sprite remplace
// partout « fig_human » par l'armure : AUCUNE scène n'a à connaître la
// campagne). Les badges sur le socle = les IA battues du niveau en cours (remis
// à zéro à chaque niveau), ou les étoiles du dernier une fois la campagne
// finie ; leur forme dit ce que le niveau rapporte (g_human_badge : étoiles de
// bronze, d'argent, d'or, boucliers, épées, étoiles éblouissantes). Les
// variables globales g_human_* sont lues par draw_piece, qui dessine les
// figurines partout dans l'app sans connaître l'App.
void App::campaign_look() {
    // Une septième armure existe hors de la campagne : la gagner (thunder_won)
    // l'emporte sur toutes les autres, pour toujours. Son socle est serti de
    // diamants : pas d'étoiles de campagne dessus.
    armor_level = settings.thunder_won() ? ARMOR_LEVELS : std::min(settings.camp_level, NB_CAMP_LEVELS);
    const int lv = settings.camp_level;
    g_human_stars = settings.thunder_won() ? 0 : lv >= NB_CAMP_LEVELS ? settings.camp_stars : int(settings.camp_beaten.size());
    g_human_badge = std::min(lv, NB_CAMP_LEVELS - 1);
    // la plaque du socle : le meilleur Exploit pur (sans aide, sans pouvoir, sans avantage de
    // départ), en or, sinon, tant qu'il n'y en a pas, le meilleur de tous, en argent
    g_human_exploit_pure = settings.best_pure > 0;
    g_human_exploit = g_human_exploit_pure ? settings.best_pure : settings.best_exploit;
    // la médaille des puzzles : le nombre de puzzles des niveaux finis sans aucun
    // indice (médaille d'or, level_medal == 3). Un `set` : un puzzle rangé dans deux
    // niveaux ne compte qu'une fois. Les niveaux sont lus ici si aucune scène ne l'a
    // encore fait.
    const std::vector<Level> lv_all = levels.empty() ? load_levels() : levels;
    std::set<std::string> counted;
    for (const Level& l : lv_all)
        if (level_medal(*this, l) == 3) counted.insert(l.puzzles.begin(), l.puzzles.end());
    g_human_puzzles = int(counted.size());
}


// -----------------------------------------------------------------------------
//  DES BADGES QUI SCINTILLENT
// -----------------------------------------------------------------------------
// Les badges se rangent en arc le long du bord avant du socle (un demi-cercle
// aplati en ellipse : le socle est vu d'en haut). Chaque badge a son propre
// rythme : un sinus du temps, avec une vitesse et une phase qui dépendent de
// son numéro (sinon tous battraient ensemble). Et de temps en temps, un éclat
// blanc : sin^12 (ou sin^6 pour les étoiles éblouissantes). Élever un sinus à
// une forte puissance le transforme en impulsions brèves et rares : presque
// toujours ~0, un pic étroit à chaque sommet. C'est l'astuce classique pour
// des scintillements sans aucune variable d'état.
void draw_base_stars(V2 c, float size, int n, float alpha, double time) {
    for (int i = 0; i < n; i++) {
        float th = float(M_PI) * (n == 1 ? 0.5f : 0.14f + 0.72f * i / (n - 1));   // de 25° à 155° : la moitié avant
        V2 sc = c + V2{std::cos(th) * size * 0.255f, std::sin(th) * size * 0.128f + size * 0.04f};
        float ph = float(time * (1.3 + 0.17 * i) + i * 1.9);
        float tw = 0.5f + 0.5f * std::sin(ph);
        draw_camp_badge(g_human_badge, sc, size * 0.019f * (0.9f + 0.2f * tw), alpha);   // il « respire » : ±10 % de taille
        const bool dazzling = g_human_badge == 5;
        float glint = std::pow(std::max(0.0f, std::sin(ph * 0.5f + 0.7f)), dazzling ? 6.0f : 12.0f);
        if (glint > 0.02f) {   // la croix blanche de l'éclat
            float L = size * (dazzling ? 0.075f : 0.05f) * glint, wd = size * 0.0035f;
            Rgba wc = hex(0xfffbe8, uint8_t(255 * alpha * glint));
            draw::line(sc - V2{L, 0}, sc + V2{L, 0}, wd, wc);
            draw::line(sc - V2{0, L}, sc + V2{0, L}, wd, wc);
        }
    }
}
// Le badge d'un niveau : une étoile, un bouclier (niveau 4), une épée (niveau
// 5), dans la couleur de ce que le niveau rapporte. Les polices n'ont pas ces
// symboles : ils sont dessinés avec des polygones et des segments.
constexpr uint32_t CAMP_BADGE_COLORS[6] = {0xcd8a48, 0xdfe4ec, 0xffd45a, 0xffd45a, 0xffd45a, 0xfff4c2};
void draw_camp_badge(int level, V2 c, float r, float alpha = 1) {
    const uint32_t col = CAMP_BADGE_COLORS[std::clamp(level, 0, 5)];
    if (level == 3) draw_shield_icon(c, r * 1.1f, alpha);
    else if (level == 4) draw_sword_icon(c, r * 1.1f, alpha, col);
    else draw_star(c, r, alpha, col);
}
