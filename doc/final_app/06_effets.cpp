// =============================================================================
//  06_EFFETS — particules, effets différés, célébrations (app/yolah_app.cpp, @@FX)
// =============================================================================
//
//  CE QUE MONTRE CE FICHIER
//  ------------------------
//  Tous les effets visuels de l'application (une case qui se brise, des
//  confettis, un météore, une onde, un titre qui apparaît…) suivent le même
//  modèle, très simple :
//      • un effet est un objet qui sait AVANCER d'un pas de temps (`update`,
//        qui rend false quand il a fini) et SE DESSINER (`draw`) ;
//      • une COUCHE (`FxLayer`) est une liste d'effets : à chaque image, elle
//        les fait avancer, retire ceux qui ont fini, dessine les autres.
//  Qui crée un effet l'ajoute à une couche et l'oublie : il vivra sa vie et
//  disparaîtra seul. Pas de liste de minuteries à gérer, pas d'état global.
//
//  Les PARTICULES (confettis, étincelles, débris) sont des effets qui portent
//  un tableau de petits objets, chacun avec une position, une vitesse, une
//  durée de vie ; `update` applique la physique (vitesse += gravité × dt,
//  position += vitesse × dt), `draw` les dessine tous. Pour des centaines de
//  particules, on les envoie à la carte graphique en UN seul appel (`Batch`).
// =============================================================================


// -----------------------------------------------------------------------------
//  LE MODÈLE : un effet, une couche
// -----------------------------------------------------------------------------
struct Effect {
    virtual ~Effect() = default;
    virtual bool update(float dt) = 0;          // avancer de dt secondes ; false : fini, à retirer
    virtual void draw(TextEngine& text) = 0;    // se dessiner (le texte pour les titres)
};
class FxLayer {
public:
    void add(std::unique_ptr<Effect> e) { list_.push_back(std::move(e)); }
    void update(float dt) {
        for (size_t i = 0; i < list_.size();)
            if (!list_[i]->update(dt)) list_.erase(list_.begin() + i);   // fini : retiré (et détruit : unique_ptr)
            else i++;
    }
    void draw(TextEngine& text) {
        for (auto& e : list_) e->draw(text);    // dans l'ordre d'ajout : le dernier ajouté est dessus
    }
    void clear() { list_.clear(); }
    bool empty() const { return list_.empty(); }
private:
    std::vector<std::unique_ptr<Effect>> list_;
};
// L'application a plusieurs couches, à des profondeurs différentes :
//   • `board.ground_fx` : DANS le sol du plateau, sous les pièces (les crevasses) ;
//   • `fx`              : sur le plateau, au-dessus des pièces (cases brisées, météores…) ;
//   • `celebration`     : au-dessus de TOUT, panneaux compris (confettis, titres).
// La couche de célébration est vidée à chaque changement de scène : un effet ne
// doit jamais survivre au moment qu'il célèbre.


// -----------------------------------------------------------------------------
//  L'EFFET DIFFÉRÉ : composer des séquences sans « ligne du temps »
// -----------------------------------------------------------------------------
// Beaucoup d'animations sont des SÉQUENCES : un météore tombe, PUIS le sol se
// brise, PUIS une onde s'étend. Plutôt qu'un système de chronologie, une
// enveloppe de 10 lignes : elle attend `wait` secondes sans rien dessiner,
// puis laisse vivre l'effet qu'elle contient. Les séquences s'écrivent alors
// comme une liste d'ajouts avec des délais (voir power_meteors, 04_pouvoirs.cpp).
// C'est le motif « décorateur » : un objet qui enveloppe un autre objet de
// même interface pour en changer le comportement.
struct Delayed : Effect {
    float wait; std::unique_ptr<Effect> e;
    Delayed(float wait, std::unique_ptr<Effect> e) : wait(wait), e(std::move(e)) {}
    bool update(float dt) override {
        if (wait > 0) { wait -= dt; return true; }
        return e->update(dt);
    }
    void draw(TextEngine& text) override { if (wait <= 0) e->draw(text); }
};


// -----------------------------------------------------------------------------
//  UN EFFET SANS PARTICULES : l'onde
// -----------------------------------------------------------------------------
// Un anneau qui grandit et s'efface. Tout est fonction de k = t / dur : le rayon
// passe de r0 à r1, l'épaisseur et l'opacité diminuent. `ease_out_cubic` :
// rapide au début, lent à la fin, comme une vraie onde qui perd son énergie.
struct Ripple : Effect {
    V2 c; float r0, r1, t = 0, dur = 0.45f; Rgba col;
    Ripple(V2 c, float r0, float r1, Rgba col) : c(c), r0(r0), r1(r1), col(col) {}
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override {
        float k = ease_out_cubic(t / dur);
        draw::ring(c, lerpf(r0, r1, k), std::max(1.5f, r0 * 0.12f * (1 - k)), with_alpha(col, 1 - k));
    }
};


// -----------------------------------------------------------------------------
//  UN EFFET À PARTICULES : les confettis
// -----------------------------------------------------------------------------
// Chaque confetti est un petit rectangle qui tombe en tournant et en se
// balançant. Les valeurs de départ sont tirées au hasard (position, vitesse,
// angle, vitesse de rotation, taille, couleur) : c'est le hasard qui donne
// l'air naturel. Les derniers partent plus haut, pour que la pluie dure.
struct Confetti : Effect {
    struct P { V2 p, v; float a, va, size; Rgba c; };   // position, vitesse, angle, vitesse angulaire, taille, couleur
    std::vector<P> ps; float t = 0, dur = 4.0f, floor_y;
    Confetti(Box area, std::mt19937& rng, int count = 160, float duration = 4.0f, bool gold = false) : dur(duration), floor_y(area.bottom()) {
        std::uniform_real_distribution<float> U(0, 1);
        const Rgba cols[] = {hex(0xf2b45a), hex(0x5ee7ff), hex(0xff6b8b), hex(0x7cf29a), hex(0xb28dff), hex(0xffffff)};
        const Rgba foil[] = {hex(0xffd75a), hex(0xf0c040), hex(0xfff2b0), hex(0xd8dde6), hex(0xffffff), hex(0xe0a830)};   // « gold » : des feuilles d'or et d'argent
        const float spread = 0.5f + 0.35f * std::max(0.0f, duration - 4.0f);
        for (int i = 0; i < count; i++)
            ps.push_back({{area.x + U(rng) * area.w, area.y - U(rng) * area.h * spread},   // au-dessus de la fenêtre, plus ou moins haut
                          {(U(rng) - 0.5f) * 120, 120 + U(rng) * 220}, U(rng) * 6.28f, (U(rng) - 0.5f) * 10,
                          area.h * (0.006f + 0.006f * U(rng)) * (gold ? 1.25f : 1.0f), gold ? foil[i % 6] : cols[i % 6]});
    }
    bool update(float dt) override {
        t += dt;
        for (auto& p : ps) {
            p.p = p.p + p.v * dt;                         // la position avance de vitesse × dt
            p.a += p.va * dt;                             // il tourne
            p.v.x += std::sin(t * 2 + p.a) * 40 * dt;     // et se balance : une force latérale qui oscille
        }
        return t < dur;
    }
    void draw(TextEngine&) override {
        float fade = clamp01((dur - t) / 0.8f);           // s'efface sur la dernière 0,8 s
        // UN seul envoi à la carte graphique pour tous les confettis : chaque
        // appel de dessin a un coût fixe ; 500 appels par image faisaient
        // saccader l'application lors des grandes célébrations. Le `Batch`
        // accumule les triangles et les envoie d'un coup (SDL_RenderGeometry).
        draw::Batch b;
        for (auto& p : ps) {
            // Un rectangle tourné de l'angle a, aplati de moitié dans un sens : le
            // confetti qui pivote dans l'espace montre sa tranche puis sa face.
            V2 d{std::cos(p.a) * p.size, std::sin(p.a) * p.size * 0.5f};
            V2 n = perp(normalized(d)) * (p.size * 0.6f);
            b.quad(p.p + d + n, p.p - d + n, p.p - d - n, p.p + d - n, with_alpha(p.c, fade));
        }
        b.flush();
    }
};


// -----------------------------------------------------------------------------
//  UN MOUVEMENT ACCÉLÉRÉ : le météore
// -----------------------------------------------------------------------------
// Le météore part d'en haut à droite et tombe sur sa case. Sa position suit
// k² (k = t / dur) au lieu de k : il part lentement et ACCÉLÈRE, comme un
// objet qui tombe (en physique, la distance parcourue en chute libre croît
// comme le carré du temps). Sa traînée : 9 disques de plus en plus petits et
// transparents, alignés derrière la tête — pas de particules à suivre.
struct Meteor : Effect {
    V2 from, to; float t = 0, dur, size; Rgba col;
    Meteor(V2 to, float q, Rgba col, float dur = 0.5f) : from(to + V2{q * 3.0f, -q * 5.0f}), to(to), dur(dur), size(q), col(col) {}
    bool update(float dt) override { t += dt; return t < dur; }
    void draw(TextEngine&) override {
        const float k = t / dur, e = k * k;
        const V2 p = from + (to - from) * e, d = normalized(to - from);
        for (int i = 8; i >= 0; i--) {
            const V2 c = p - d * (size * 0.22f * i);
            draw::circle(c, size * (0.2f - 0.016f * i), with_alpha(col, 0.6f * (1 - i / 9.0f)), with_alpha(col, 0), size * 0.1f);
        }
        draw::circle(p, size * 0.3f, with_alpha(col, 0.5f), with_alpha(col, 0), size * 0.25f);   // le halo
        draw::circle(p, size * 0.13f, hex(0xfff8e0));                                              // le cœur brûlant
    }
};


// -----------------------------------------------------------------------------
//  LES CÉLÉBRATIONS : des paliers bien distincts
// -----------------------------------------------------------------------------
// Une victoire est célébrée d'autant plus fort que l'IA battue était forte, et
// d'autant moins que le pouvoir utilisé était puissant. Le score (0 à 1) est
// découpé en CINQ PALIERS qui se voient vraiment différents, plutôt qu'en une
// échelle continue : un joueur remarque qu'un nouvel effet apparaît (des
// rayons, des scintillements), pas qu'il y a 20 % de confettis en plus.
//     palier 0 : une petite gerbe de confettis ;
//     palier 1 : + une pluie, « Victoire » ;
//     palier 2 : + de l'or, quelques feux d'artifice, « Belle victoire ! » ;
//     palier 3 : + un éclair, des rayons de lumière, beaucoup de feux, « Victoire éclatante ! » ;
//     palier 4 : + des scintillements partout, plus de tout, « Victoire légendaire ! ».
// (Membre d'App ; la campagne a sa propre version, campaign_celebrate, qui
// tient compte du niveau et des niveaux terminés.)
void celebrate(const AiSpec* beaten) {
    if (game.thunder_event) { thunder_celebrate(); return; }   // l'épreuve secrète réussie : la plus grande de toutes
    if (game.campaign) { campaign_celebrate(beaten); return; }
    const Box W{0, 0, float(w), float(h)};
    // Le facteur du pouvoir : 1 sans pouvoir, puis de moins en moins.
    static constexpr float POWER_FACTOR[7] = {1.0f, 0.8f, 0.68f, 0.58f, 0.48f, 0.38f, 0.28f};
    int win = game.match.winner(), used = win >= 0 ? game.power_used[win] : 0;
    // La force de l'IA, ramenée à 0..1 : Elo 400 → 0, Elo 3600 → 1.
    float score = beaten ? std::clamp((beaten->elo - 400) / 3200.0f, 0.0f, 1.0f) : 0.3f;
    score *= POWER_FACTOR[std::clamp(used, 0, 6)];
    const int tier = score < 0.2f ? 0 : score < 0.45f ? 1 : score < 0.7f ? 2 : score < 0.9f ? 3 : 4;
    static const char* const TITLES[5] = {"", "Victoire", "Belle victoire !", "Victoire éclatante !", "Victoire légendaire !"};
    const std::string sub = used ? trf("avec le pouvoir « {} »", tr(POWERS_NAMES[used - 1]))
                                 : beaten ? trf("contre {}", tr(beaten->name)) : std::string();
    const V2 top{w * 0.5f, h * 0.22f};
    switch (tier) {
    case 0:
        celebration.add(std::make_unique<Confetti>(Box{0, h * 0.5f, float(w), h * 0.5f}, rng, 70, 2.5f, false));
        break;
    case 1:
        celebration.add(std::make_unique<Confetti>(W, rng, 180, 4.0f, false));
        break;
    case 2:
        celebration.add(std::make_unique<Confetti>(W, rng, 300, 5.0f, false));
        celebration.add(std::make_unique<Confetti>(W, rng, 120, 5.0f, true));
        celebration.add(std::make_unique<Fireworks>(W, rng, 4, 4.5f));
        break;
    case 3:
        celebration.add(std::make_unique<Flash>(W));
        celebration.add(std::make_unique<LightRays>(top, w * 0.6f, 6.0f, hex(0xffd75a)));
        celebration.add(std::make_unique<Confetti>(W, rng, 420, 6.5f, true));
        celebration.add(std::make_unique<Fireworks>(W, rng, 11, 6.0f));
        break;
    default:
        celebration.add(std::make_unique<Flash>(W));
        celebration.add(std::make_unique<LightRays>(top, w * 0.9f, 8.5f, hex(0xffd75a), 20));
        celebration.add(std::make_unique<Glitter>(W, rng, 160, 8.5f));
        celebration.add(std::make_unique<Confetti>(W, rng, 380, 8.0f, true));
        celebration.add(std::make_unique<Confetti>(W, rng, 300, 8.0f, false));
        celebration.add(std::make_unique<Fireworks>(W, rng, 18, 8.0f));
        break;
    }
    if (tier >= 1) {   // le titre : plus grand et plus long à chaque palier
        auto b = std::make_unique<Banner>(tr(TITLES[tier]), tier >= 2 ? sub : std::string(), top, float(48 + 14 * tier) * s, w * 0.8f, hex(0xffd75a));
        b->dur = 2.5f + 1.2f * tier;
        celebration.add(std::move(b));
    }
}
// L'ordre des ajouts est l'ordre de dessin : l'éclair d'abord (il illumine le
// fond), les rayons, puis les confettis et les feux par-dessus, le titre en
// dernier, au-dessus de tout.
