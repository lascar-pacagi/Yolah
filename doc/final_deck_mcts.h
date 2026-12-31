#ifndef FINAL_DECK_MCTS_H
#define FINAL_DECK_MCTS_H

// =============================================================================
//  FINAL_DECK_MCTS — Version épurée et commentée de l'IA qui joue avec des cartes
// =============================================================================
//
//  À QUOI SERT CE FICHIER
//  ----------------------
//  Dans la variante « deck builder » de Yolah, chaque joueur a une main de
//  cartes (des pouvoirs : Saut libre, Cage, Embargo…) qu'il joue une seule fois
//  chacune pendant la partie. L'IA décrite ici joue cette variante. C'est elle
//  qui mesure la force des 115 cartes : 200 000 parties contre elle-même, avec
//  des mains tirées au hasard (campagne decks2, tmp/deck/cluster/).
//
//  C'est un MCTS (recherche arborescente Monte-Carlo) SANS réseau : chaque
//  position nouvelle est jugée en finissant la partie au hasard, un hasard qui
//  préfère les bonnes glissades. Dans tmp/deck elle s'appelle « mctsgemini2 ».
//
//  Trois fichiers, à lire dans cet ordre :
//    doc/final_deck_mcts.h     ce fichier : l'idée, un exemple suivi de bout en
//                              bout, le glossaire, les réglages, puis l'état
//                              d'une partie avec cartes (St)
//    doc/final_deck_mcts.cpp   le joueur : le guide des glissades, la partie
//                              finie au hasard, l'arbre, le choix du coup
//    doc/final_deck_cards.cpp  les règles des cartes : ce que chacune change sur
//                              le plateau. À consulter carte par carte ; le
//                              joueur n'en utilise que les fonctions déclarées
//                              à la fin de ce fichier
//
//  Et trois autres pour la mesure de la force des cartes :
//    doc/final_deck_games.cpp    les parties entre deux mains tirées au hasard
//    doc/final_deck_strength.py  de leurs résultats à la force et au prix d'une carte
//    doc/final_deck_guide.py     d'où viennent les poids du guide
//
//  Dans le dépôt, le même code se trouve dans tmp/deck/deck.cpp (les cartes) et
//  tmp/deck/mcts_gemini.inc (le joueur), mêlé aux IA précédentes, aux options
//  d'expériences et aux mains cachées, retirées ici.
//
//  Équivalence exacte : à graine égale, ce code joue les mêmes coups que le vrai
//  joueur et consomme les mêmes nombres au hasard. test/final_deck_mcts_check.sh
//  le vérifie (voir VÉRIFICATION, plus bas).
//
//  ---------------------------------------------------------------------------
//  LE JEU, AVEC DES CARTES
//  ---------------------------------------------------------------------------
//  Sans carte (règles complètes au début de doc/final_dev.h) : plateau 8 × 8,
//  4 pièces par camp, Noir commence. Une pièce glisse comme une dame d'échecs
//  jusqu'à une case libre, sans rien sauter ; sa case de départ devient un TROU.
//  Chaque glissade rapporte 1 point. Un camp sans glissade passe ; deux passes de
//  suite finissent la partie, et le plus de points gagne.
//
//  Avec des cartes, à son tour, un camp choisit :
//    • une glissade ordinaire ;
//    • ou UNE carte de sa main, qui remplace la glissade (Saut libre) ou
//      l'accompagne (Cage : fermer des cases, PUIS glisser).
//  Et quelques règles autour :
//    • Une carte jouée quitte la main pour toujours.
//    • Repos : le tour qui suit une carte se joue sans carte, sauf un contre.
//    • Contres (Maçon, Sanction, Rappel…) : ils répondent à une carte adverse et
//      ne se jouent que juste après elle (Libération et Sabotage : tant que l'effet
//      ou l'objectif visé est là). Ils échappent au repos dans les deux sens : on
//      peut en jouer un juste après une carte, et jouer une carte juste après. On
//      peut donc contrer un contre.
//    • Blindages : ils ne se jouent pas. Tant qu'un Blindage est en main, le
//      premier contre adverse échoue : les deux cartes sont dépensées, et le camp
//      qui a joué le contre CONTINUE son tour, avec un autre contre ou une action
//      ordinaire.
//      Exemple : Noir joue Cage ; Blanc répond par Contre-terrain, le Blindage de
//      Noir l'arrête ; Blanc joue aussitôt Sanction, qui réussit.
//    • Objectifs permanents (Dernier mot, Alignement…) : ils ne se jouent pas non
//      plus. Ils sont actifs dès le début et rapportent des points quand ils sont
//      atteints.
//    • Une partie peut finir plus tôt : une pièce visée par un Roi et enfermée à
//      temps donne la victoire.
//  Les deux mains sont visibles : chaque IA voit les cartes de l'autre.
//
//  ---------------------------------------------------------------------------
//  POURQUOI CE JOUEUR-LÀ
//  ---------------------------------------------------------------------------
//  Son rôle est de MESURER les cartes. Il ne doit donc avoir aucun avis sur
//  elles : si on lui disait « Cage est forte », on mesurerait notre avis.
//    • Pas de réseau aux feuilles. Le réseau de Yolah n'a jamais vu de cartes :
//      il jugerait une main de 5 cartes comme une main vide.
//    • Les parties sont donc jouées JUSQU'AU BOUT, cartes comprises. Une carte
//      vaut ce que valent les parties finies après l'avoir jouée.
//    • Dans ces parties au hasard, les cartes, et les cases où elles
//      s'appliquent, sont tirées à chances égales. Trois exceptions : les
//      GLISSADES, qu'une formule simple (le guide) choisit plutôt bonnes, car des
//      glissades trop mauvaises feraient des parties sans rapport avec le jeu ;
//      les CONTRES, joués plus ou moins souvent selon ce qu'ils ont rapporté dans
//      les parties d'avant (CounterGames) ; et les cases d'Abnégation, celles que la
//      mobilité préfère. Au hasard, la carte y ferait perdre, et l'IA la jouerait trop
//      tôt pour s'en débarrasser.
//      Dans l'ARBRE, en revanche, toutes ses cases sont possibles.
//
//  ---------------------------------------------------------------------------
//  LA RECHERCHE EN UNE PAGE
//  ---------------------------------------------------------------------------
//  Pour choisir UN coup, le joueur répète 20 000 fois une ITÉRATION
//  (Search::iteration) :
//
//    1. DESCENDRE dans l'arbre depuis la position réelle, en choisissant à
//       chaque nœud la suite la plus prometteuse (formules PUCT et UCB) ;
//    2. AJOUTER à l'arbre le premier coup qui n'y est pas encore ;
//    3. FINIR LA PARTIE au hasard à partir de là (playout) : 1 si Noir gagne,
//       0,5 si la partie est nulle, 0 si Blanc gagne ;
//    4. REMONTER ce résultat dans tous les nœuds traversés.
//
//  À la fin, il joue le coup le plus visité.
//
//  La difficulté propre aux cartes : UN tour peut avoir des dizaines de milliers
//  d'actions. Météores ferme deux cases au choix, puis glisse : avec 50 cases
//  libres, 1 225 paires × une cinquantaine de glissades. Avec 20 000 itérations,
//  on ne peut même pas essayer chaque action une fois. La réponse tient en deux
//  idées :
//
//    • UNE ACTION SE DÉCIDE PAR ÉTAGES. Au lieu d'un nœud à 60 000 enfants, une
//      suite de petits choix, chacun un nœud de l'arbre :
//
//          position ─► quelle carte ? ─► case x ─► case y ─► départ ─► arrivée
//                      (étage 0)         (étages 1 à 4, l'ordre dépend de la carte)
//
//      Les parties qui ferment d5 comptent alors pour d5, quelles que soient
//      l'autre case et la glissade. Et une carte aux 60 000 actions ne pèse pas
//      plus lourd, au moment de choisir une carte, qu'une carte qui en a deux.
//
//      Trois familles choisissent même leurs cases sans aucune liste : Cibles, Zone
//      interdite et Abnégation (« case par case »). Une zone de 3 cases parmi 40
//      a 9 880 possibilités ; l'arbre choisit la première case, puis la deuxième,
//      puis la troisième (Picks, next_squares).
//
//    • RIEN N'EST GÉNÉRÉ D'AVANCE. On cherche seulement si chaque carte est
//      jouable (legal_card_keys, rapide) ; ses actions ne sont calculées que si
//      elle est choisie, et les glissades qui suivent un effet que si cet effet
//      est choisi (la génération « paresseuse », Child::lazy).
//
//  ---------------------------------------------------------------------------
//  UN EXEMPLE, SUIVI DE BOUT EN BOUT
//  ---------------------------------------------------------------------------
//  Noir (N) est au trait, après 4 glissades. Il a Météores, Cage et Zugzwang ;
//  Blanc (B) a Tempo et Maçon.
//
//      8  # . . N . . . #        # : un trou        52 cases libres
//      7  . . . . . . . .
//      6  . . . . . . . .        Actions possibles :
//      5  B . . N B . . .          aucune carte        48
//      4  N . . B N . . B          Météores        59 212
//      3  . . . . . . . .          Cage                40
//      2  . . . . . . . .          Zugzwang             1
//      1  # . . . . . . #
//         a b c d e f g h
//
//  (Cage ferme toutes les cases libres autour d'une pièce adverse qui en a 4 ou
//  moins, puis on glisse. Ici : la pièce a5, avec a6, b6, b5 et b4.)
//
//  LA PREMIÈRE ITÉRATION.
//    Étage 0, quelle carte ? L'arbre est vide : seuls les a priori comptent, 0,85
//    pour « aucune carte » et 0,05 pour chacune des trois. Choix : aucune carte.
//    Ce nœud n'existait pas, on l'ajoute. L'action est donc nouvelle, et la suite
//    est tirée au hasard selon le guide :
//    Étage 1, le départ : d8 0,46 ; a4 0,23 ; e4 0,17 ; d5 0,14. Tiré : d8.
//    Étage 2, l'arrivée depuis d8 : f6 0,30 ; g5 0,21 ; b6 0,14 ; e7 0,12 ; …
//    Tiré : e7. Les 3 nœuds sont ajoutés.
//    La partie est finie au hasard depuis cette position : Blanc gagne. Les 3 nœuds
//    et la racine reçoivent une visite, et aucune victoire pour Noir.
//
//  APRÈS 1 000 ITÉRATIONS, à l'étage 0 (Q : la proportion de victoires de Noir) :
//      aucune carte 947 visites, Q 0,647     Météores 49, Q 0,643
//      Cage           3 visites, Q 0,333     Zugzwang  1, perdue
//    Cage a gagné 1 partie sur 3 : elle paraît mauvaise, mais 3 parties ne disent
//    presque rien. Tant qu'elle n'est pas revue, le terme d'exploration de PUCT monte.
//
//  APRÈS 20 000 ITÉRATIONS :
//                      visites      Q    PUCT = Q + 0,7 × p × √20 001 / (1 + visites)
//      Cage              8 814   0,663   0,663 + 0,7 × 0,05 × 141,4 /  8 815 = 0,663
//      Météores          7 495   0,663   0,663 + 0,7 × 0,05 × 141,4 /  7 496 = 0,663
//      aucune carte      3 587   0,640   0,640 + 0,7 × 0,85 × 141,4 /  3 588 = 0,663
//      Zugzwang            104   0,615   0,615 + 0,7 × 0,05 × 141,4 /    105 = 0,663
//    Les quatre scores sont presque égaux : c'est ainsi que PUCT répartit les
//    visites. Dès qu'un choix passe devant, il est visité et son score redescend.
//    Un choix à peine meilleur finit avec bien plus de visites.
//
//  LE COUP JOUÉ : à chaque étage, la valeur la plus visitée.
//      carte       Cage    8 814
//      pièce visée a5      8 814   (le seul choix)
//      départ      e4      3 430   (d8 3 084, a4 1 894, d5 406)
//      arrivée     f4      1 643   (c2 655, h7 209, e2 199, …)
//    Noir joue « Cage : e4-f4 (a5) ». La pièce a5 est enfermée.
//
//  L'ARBRE CONTINUE dessous avec le tour de Blanc : aucune carte 891 visites,
//  Maçon 730 (il rouvre les cases fermées : la réponse directe à Cage), Tempo 21.
//  Total 1 642, une de moins que f4 : la visite qui a créé f4 s'est arrêtée là.
//  20 000 itérations ont créé 37 864 nœuds, et gardé en mémoire 221 193 actions.
//
//  `test/final_deck_mcts_check.sh exemple` refait cette recherche.
//
//  ---------------------------------------------------------------------------
//  GLOSSAIRE
//  ---------------------------------------------------------------------------
//    • Case : un entier de 0 à 63 (a1 = 0, b1 = 1, …, h8 = 63). Un ensemble de
//      cases est un `uint64_t`, un bit par case (un « bitboard »).
//    • side / opp : le camp au trait et son adversaire (0 Noir, 1 Blanc).
//    • Action : tout ce qu'un camp fait en un tour, par exemple « Cage sur d5,
//      puis glissade a1-a4 ».
//    • Enfant (`Child`) : une action et la position qu'elle donne.
//    • Effet : ce que fait la carte AVANT la glissade (Cage : les cases fermées).
//    • Étage (lv, « level ») : une des 5 décisions qui forment une action (plus une
//      par case, pour les cartes « case par case »). Un
//      nœud de l'arbre correspond à une décision prise, pas à une position.
//    • Clé d'une carte : carte × 256 + carte copiée (par un Joker, 0 sinon).
//      0 : aucune carte, une glissade ordinaire.
//    • Itération : une descente, une partie finie au hasard, une remontée.
//    • Playout : la partie finie au hasard.
//    • Guide : la formule qui donne une probabilité à chaque glissade (section 1
//      du .cpp). La somme sur les glissades possibles fait 1.
//    • N, n, w : N les visites d'un nœud, n celles d'un de ses enfants, w la
//      somme des résultats des parties passées par cet enfant, pour le camp qui
//      décide. w / n est donc sa proportion de victoires.
//    • PUCT : w/n + 0,7 · p · √(N + 1) / (1 + n). Le choix quand on a un a priori
//      p sur chaque possibilité (les glissades, grâce au guide ; les cartes).
//    • UCB : w/n + 0,7 · √(ln N / n). Le choix quand on n'a aucun a priori (la case
//      d'un effet).
//    • Contre, Blindage, objectif permanent, repos : voir LE JEU, plus haut.
//    • Elo : échelle des écarts de force. +100 Elo ≈ 64 % des points, +200 ≈ 76 %.
//
//  ---------------------------------------------------------------------------
//  RÉGLAGES (ceux de la campagne decks2)
//  ---------------------------------------------------------------------------
//    ITERATIONS    20 000   itérations par coup
//    PUCT             0,7   la part de l'exploration dans PUCT
//    EXPLORE          0,7   la même dans UCB
//    CARD_SHARE      0,15   la plus petite part de la recherche donnée aux cartes
//    MEMORY_MB        128   mémoire des actions gardées d'une itération à l'autre
//
//  CARD_SHARE est le seul réglage qui change vraiment la force. Avant lui, les
//  cartes recevaient la MOITIÉ de la recherche à chaque tour, dès le début : le
//  joueur les dépensait trop tôt (au 9e demi-coup, en médiane, au lieu du 18e).
//  Mesures (phase ai2 : 1 000 parties par match, 20 000 itérations par coup,
//  mêmes mains des deux côtés), contre l'ancien joueur :
//    part minimale 0,05 : 66,3 %     0,15 : 66,8 % (+121 Elo)
//                  0,3  : 62,7 %     0,5  : 49,5 % (l'ancien réglage)
//  Et directement, 0,05 contre 0,15 : 51,7 % ± 2,7, pas de différence mesurable.
//
//  ---------------------------------------------------------------------------
//  CE QUE CE JOUEUR NE FAIT PAS
//  ---------------------------------------------------------------------------
//    • Il ne garde pas son arbre d'un coup à l'autre : chaque coup repart de zéro.
//    • Il cherche avec un seul thread. La campagne joue une partie par thread.
//    • Les mesures citées plus haut (phase ai2, campagne decks2) datent d'avant les
//      règles actuelles des contres et des Blindages, et d'avant le choix « case par
//      case » : la force de ces cartes-là est à mesurer de nouveau.
//    • Un ARBRE, pas un graphe : deux ordres de coups qui mènent à la même
//      position ont chacun leurs nœuds (doc/final_mcts.h les réunit).
//
//  ---------------------------------------------------------------------------
//  VÉRIFICATION
//  ---------------------------------------------------------------------------
//  test/final_deck_mcts_check.sh compile ce code et le vrai (tmp/deck/deck.cpp)
//  dans le même programme et compare, sur des parties avec des mains au hasard :
//    • les actions : mêmes enfants, dans le même ordre, tous les champs égaux ;
//    • les cartes jouables : même liste ;
//    • le coup choisi, et le nombre au hasard qui suit ;
//    • des parties entières.
//  Toute modification de ces trois fichiers demande de le relancer.
// =============================================================================
#include "game.h"
#include <array>
#include <bit>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace final_deck {

// ── Les cartes ───────────────────────────────────────────────────────────────
// Une main : un bit par carte. Il y a plus de 64 cartes, d'où 128 bits.
using Hand = unsigned __int128;
inline Hand hbit(int c) { return Hand(1) << c; }                       // la main qui ne contient que c
inline int hctz(Hand h) {                                              // le plus petit numéro de la main
    const uint64_t low = uint64_t(h);
    return low ? std::countr_zero(low) : 64 + std::countr_zero(uint64_t(h >> 64));
}
// Parcourir une main : for (Hand h = main; h; h &= h - 1) { int c = hctz(h); … }
// h & (h − 1) efface le plus petit bit. Les bitboards se parcourent de même.

// Les numéros des cartes, ceux de app/assets/cards/cartes.json. Une carte à
// variantes a un numéro par variante (Cadrans : 89 à 92).
enum Card : uint8_t {
    NONE = 0,
    SAUT_LIBRE, CAVALIER, FRANCHISSEMENT, ANTIPODES, FORAGE, DOUBLE_PAS,
    SILLAGE, FLANC, ECLIPSE, METEORES, CAGE,
    SOURCE, ECLUSE, GLISSEMENT, PONT,
    PERMUTATION, REFOULEMENT, ASPIRATION,
    GIVRE,
    RICOCHET1, RICOCHET2, BOUCLIER1, BOUCLIER2, TELEPORT1, TELEPORT2,
    MACHINE2, MACHINE4, ANNULATION, ZUGZWANG1, ZUGZWANG0,
    ECLAT, PASSERELLE, DECALAGE, SAUT_AXE, ENTRAVE, CLOISON,
    EMPREINTE, OUVERTURE, CHOC, LEVITATION,
    RIPOSTE, CONTRE_TERRAIN, SANCTION,
    TEMPO, SOMMATION, SABLIER,
    TRAVERSEE, PUITS, IMPACT, NASSE, TAQUIN, GALERIE, REPARATION, ATTENTE_PARITE, ATTENTE2, ACCELERATION,
    // Embargo (57 à 61), restrictions de déplacement (62 à 66), Abnégation (67 à 69)
    EMBARGO4_PTS, EMBARGO4_CARTE, EMBARGO4_TOUR, EMBARGO2_PTS, EMBARGO6_PTS,
    TOUR_ADV, FOU_ADV, TOUR_TOUS, FOU_TOUS, LENTEUR,
    ABNEGATION2, ABNEGATION3, ABNEGATION_TOUT,
    // Objectifs (70 à 77) : les permanents sont actifs dès le début, les déclarés se jouent
    ALIGN_PERM, ALIGN_DECL, GEOLIER_PERM, GEOLIER_DECL, DERNIER_MOT, TERRITOIRE_PERM, TERRITOIRE_DECL, CIBLES,
    // Roi (78 à 81) : une pièce adverse à 1-2 ou 3+ voisines libres, 3 ou 5 tours ;
    // Zone interdite (82 à 85) : 2 ou 3 cases, 3 ou 5 tours
    ROI_PROCHE3, ROI_PROCHE5, ROI_LOIN3, ROI_LOIN5,
    ZONE2_3, ZONE2_5, ZONE3_3, ZONE3_5,
    // Fraternité (86 à 88, objectifs permanents) : 2, 3 ou 4 de nos pièces qui se touchent
    FRAT2, FRAT3, FRAT4,
    // Cadrans (89 à 92) : deux quarts du plateau seulement actifs, pour les deux camps ou l'adversaire, 3 ou 5 tours
    CADRANS_TOUS3, CADRANS_TOUS5, CADRANS_ADV3, CADRANS_ADV5,
    // Joker (93, 94) : copie une carte déjà jouée par l'adversaire, ou une carte de sa main
    JOKER_PAQUET, JOKER_MAIN,
    // Échange (95, 96) : on fait glisser une pièce adverse, puis l'adversaire une des nôtres ;
    // le point au camp de la pièce, ou au camp qui joue
    ECHANGE_PROPRIO, ECHANGE_JOUEUR,
    // Contres par catégorie (97 à 102)
    RAPPEL, MACON, EBOULEMENT, ANCRAGE, LIBERATION, SABOTAGE,
    // Blindage (103 à 109, gardé en main) : le premier contre joué contre nous échoue (tout contre,
    // ou seulement celui d'une catégorie : Rappel, Maçon, Éboulement, Ancrage, Libération, Sabotage)
    BLINDAGE, BLINDAGE_DEPL, BLINDAGE_BLOC, BLINDAGE_TROUS, BLINDAGE_PIECES, BLINDAGE_EFFETS, BLINDAGE_OBJ,
    // Rempart (110, 111) : une glissade de 2 à 3 ou 4 cases, les cases traversées deviennent des
    // trous, +1 point chacune ; Bélier (112, 113) : une pièce adverse voisine de l'arrivée poussée
    // jusqu'à la dernière case libre, la case qu'elle quitte libre ou un trou
    REMPART3, REMPART4, BELIER, BELIER_TROU,
    // Percée (114) : à la place de la glissade, une pièce va en ligne à travers trous et cases
    // libres (au moins un trou), jusqu'à une pièce ou au bord ; les trous traversés et l'arrivée
    // redeviennent libres. Explosion (115) : avant le coup, les trous autour d'une de nos pièces
    // sans pièce autour redeviennent libres
    PERCEE, EXPLOSION,
    NB_CARDS
};
// Les noms, pour l'affichage. CARD_NAME[c] pour la carte c.
extern const char* const CARD_NAME[NB_CARDS];

// ── Les cases ────────────────────────────────────────────────────────────────
constexpr uint64_t bit(int sq) { return uint64_t(1) << sq; }
constexpr int fl(int sq) { return sq & 7; }                            // la colonne, 0 (a) à 7 (h)
constexpr int rk(int sq) { return sq >> 3; }                           // la rangée, 0 à 7
constexpr bool on(int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; }   // sur le plateau ?
constexpr int sqr(int f, int r) { return r * 8 + f; }
std::string sqname(int sq);                                            // 0 → "a1"

// Les 8 directions : 0 est, 1 nord-est, 2 nord, 3 nord-ouest, 4 ouest,
// 5 sud-ouest, 6 sud, 7 sud-est. Les paires sont les lignes et colonnes, les
// impaires les diagonales ; (d + 4) & 7 est la direction opposée à d.
constexpr int DF[8] = {1, 1, 0, -1, -1, -1, 0, 1}, DR[8] = {0, 1, 1, 1, 0, -1, -1, -1};

// Des tables calculées une fois par init() :
extern uint64_t AROUND8[64];      // les 8 voisines d'une case (moins au bord)
extern uint64_t AROUND_R2[64];    // les cases à distance 2 au plus (24 au centre)
extern uint64_t PATH[64][64];     // les cases d'une glissade de a (exclue) à b (incluse) ;
                                  // 0 si a et b ne sont pas sur une même ligne
void init();                      // à appeler après magic::init()

// La réunion des voisines de toutes les pièces d'un bitboard.
inline uint64_t near_of(uint64_t pieces) {
    uint64_t m = 0;
    for (uint64_t b = pieces; b; b &= b - 1) m |= AROUND8[std::countr_zero(b)];
    return m;
}

// ── Raw : un plateau qu'on peut modifier librement ───────────────────────────
// La classe Yolah du moteur ne sait jouer que des glissades. Une carte, elle,
// ouvre des trous, en ferme, déplace une pièce adverse… Les effets se calculent
// donc sur un Raw, les simples bitboards de la position, que `put` remet ensuite
// dans un Yolah.
struct Raw {
    uint64_t pc[2], hole;         // les pièces de chaque camp, les trous
    uint16_t sc[2], ply;          // les scores, le nombre de demi-coups joués
    explicit Raw(const Yolah& y) {
        pc[0] = y.bitboard(Yolah::BLACK); pc[1] = y.bitboard(Yolah::WHITE); hole = y.empty_bitboard();
        auto [b, w] = y.score(); sc[0] = b; sc[1] = w; ply = y.nb_plies();
    }
    uint64_t occ() const { return pc[0] | pc[1] | hole; }              // ce qui bloque une glissade
    uint64_t free() const { return ~occ(); }
    void put(Yolah& y) const { y.set_state(pc[0], pc[1], hole, sc[0], sc[1], ply); }
    // La pièce de `side` va de a à b, et a devient un trou. Ni point ni demi-coup :
    // Gen::make les compte.
    void slide(int side, int a, int b) { pc[side] ^= bit(a) | bit(b); hole |= bit(a); }
};

// ── St : l'état d'une partie avec cartes ─────────────────────────────────────
// La position du moteur (p) et tout ce que les cartes y ajoutent. Un tableau
// [2] a une valeur par camp : hand[0] est la main de Noir. L'état est copié à
// chaque action, on ne « défait » jamais un coup.
//
// Les effets qui durent sont notés CONTRE le camp qui les subit, avec ses tours
// restants : Embargo joué par Noir → emb_turns[1] = 4. after_action les décompte.
struct St {
    Yolah p;
    Hand hand[2] = {0, 0};        // les cartes pas encore jouées
    Hand played[2] = {0, 0};      // les cartes déjà jouées (le Joker les copie)
    uint8_t rest[2] = {0, 0};     // repos : 1 si ce camp vient de jouer une carte autre qu'un contre
    // La dernière action de ce camp était-elle une carte (les contres), et laquelle
    // (pour un Joker : la carte copiée) ?
    uint8_t lastcard[2] = {0, 0}, lastid[2] = {0, 0};
    uint8_t passes = 0;           // les passes de suite qui comptent pour la fin (2 : fini)
    int8_t last_actor = -1;       // le camp de la dernière action qui n'était pas une passe (Dernier mot)

    // ── effets d'un seul tour ── (la valeur 2 veut dire : personne)
    uint8_t frozen = 0;           // Givre, Riposte : un bit par camp, il passe son prochain tour
    uint8_t shield_vs = 2;        // Bouclier : le camp qui ne peut ni entrer dans `shield` ni le traverser
    uint64_t shield = 0;
    uint8_t forced_vs = 2;        // Sommation : le camp obligé de bouger la pièce posée en forced_sq
    uint8_t forced_sq = 64;
    uint8_t swap_vs = 2;          // Échange : le camp dont le prochain tour est la glissade d'une pièce adverse ;
    uint8_t swap_owner = 0;       // son point va au propriétaire de la pièce (1) ou au camp qui joue (0)

    // ── effets de plusieurs tours ──
    // Embargo : ce qui arrive à ce camp s'il joue une carte. 0 : 2 points à l'autre camp ;
    // 1 : interdit de jouer une carte ; 2 : il perd son tour suivant.
    uint8_t emb_turns[2] = {0, 0}, emb_kind[2] = {0, 0};
    // Restriction des glissades : directions permises (bit d), longueur maximale.
    uint8_t dirs[2] = {255, 255}, maxlen[2] = {7, 7}, restr_turns[2] = {0, 0};
    uint64_t zone[2] = {0, 0};    // Zone interdite : les cases où ce camp ne peut ni s'arrêter ni passer
    uint8_t zone_turns[2] = {0, 0};
    uint64_t off[2] = {0, 0};     // Cadrans : les cases des quarts inactifs pour ce camp
    uint8_t off_turns[2] = {0, 0};

    // ── objectifs et Roi ── (ici, notés POUR le camp qui les poursuit)
    uint8_t obj[2] = {0, 0}, obj_done[2] = {0, 0};      // objectifs actifs et atteints (bits Obj)
    uint64_t targets[2] = {0, 0}, reached[2] = {0, 0};  // Cibles : les deux cases, celles déjà visitées
    uint8_t group[2] = {0, 0};    // Fraternité : le plus grand groupe après la dernière action
    uint8_t king[2] = {64, 64};   // Roi : la case de la pièce adverse visée (64 : aucune), suivie quand elle bouge
    uint8_t king_turns[2] = {0, 0};                     // les tours qu'il reste à l'adversaire pour s'en sortir
    int8_t hunt_won = -1;         // le camp qui a enfermé la pièce visée : il gagne (−1 : personne)
};
inline int free_count(const St& s) { return std::popcount(s.p.free_squares()); }

// L'historique : les états d'avant chaque action, le plus récent en dernier (sauf un
// contre arrêté par un Blindage, qui ne termine pas le tour). Les
// contres et Machine en ont besoin (« ce que la carte adverse vient de fermer »
// est la différence entre l'état et le précédent).
using Hist = std::vector<St>;

// ── Child : une action et l'état qui en résulte ──────────────────────────────
struct Child {
    St s;                                    // l'état après l'action
    uint8_t card = NONE;                     // la carte jouée, NONE pour un tour ordinaire
    int8_t a = -1, b = -1;                   // le déplacement a → b (−1 : pas de déplacement)
    int8_t x = -1, y = -1;                   // la ou les cases choisies pour l'effet (−1 : aucune)
    uint8_t copy = NONE;                     // Joker : la carte copiée
    bool failed = false;                     // un contre arrêté par un Blindage : s est au même camp, qui continue
    bool lazy = false;                       // un effet dont les glissades ne sont pas encore générées :
                                             // s est alors l'état d'AVANT l'action
};

// ── Picks : les cases d'une carte « case par case », dans l'ordre des choix ──
//   Cibles, Zone interdite : 2 ou 3 cases, de la plus petite à la plus grande.
//   Abnégation : la pièce, puis une case donnée, une prise, une donnée, une prise…,
//   et STOP si l'on s'arrête avant le maximum de la carte.
// Exemple, Abnégation avec la pièce d4 : {d4, c4, f5, STOP} ferme c4, rouvre f5.
constexpr int STOP = 64;                     // pas une case : 0 à 63
struct Picks {
    int n = 0;
    std::array<int8_t, 18> v{};              // au plus la pièce et 8 échanges de 2 cases
    void add(int x) { v[size_t(n++)] = int8_t(x); }
};

// ── Les objectifs (Obj : un bit par objectif) ────────────────────────────────
enum Obj : uint8_t { O_ALIGN = 1, O_GEOLIER = 2, O_DERNIER = 4, O_TERRITOIRE = 8, O_CIBLES = 16,
                     O_FRAT2 = 32, O_FRAT3 = 64, O_FRAT4 = 128 };
constexpr int BONUS = 2;          // les points d'un objectif atteint (Fraternité : 1, 2 ou 3)

// ── Ce que les règles offrent au joueur (final_deck_cards.cpp) ───────────────
bool is_counter(int c);                      // c est-elle un contre ?
bool is_blindage(int c);
uint8_t permanent_objective(int c);          // le bit Obj d'une carte permanente, 0 pour les autres
Hand allowed(const St& s, int side);         // les cartes permises à ce tour : repos, Embargo « interdit »
bool by_squares(int c);                      // Cibles, Zone interdite, Abnégation : « case par case »
bool is_abnegation(int c);

// Donne les mains. Les cartes à objectif permanent quittent la main aussitôt et
// deviennent des objectifs actifs.
void deal(St& s, Hand black, Hand white);

// TOUTES les actions du camp au trait, glissades et cartes (ou, avec cards =
// false, sans les cartes). Jamais vide : au pire, une passe. Une réserve : pour
// Zone interdite et Abnégation, seulement les cases que la mobilité préfère. Le
// joueur ne s'en sert qu'avec cards = false, ou pour savoir si un coup est forcé.
void children(const St& s, const Hist& h, bool cards, std::vector<Child>& out);

// Les actions d'UNE carte. lazy = true : pour une carte à effet puis glissade, un
// enfant paresseux par effet, sans ses glissades. copy : pour un Joker, la seule carte
// copiée (0 : toutes). picks : les cases déjà choisies d'une carte « case par case » ;
// pour Cibles et Zone interdite, set_squares les pose ensuite.
void card_children(const St& s, const Hist& h, int card, bool lazy, std::vector<Child>& out,
                   int copy = 0, const Picks* picks = nullptr);

// Les choix suivants d'une carte « case par case » après p (vide : tout est choisi).
void next_squares(const St& s, int c, const Picks& p, std::vector<int>& to);
// Les cases de Cibles ou d'une Zone interdite tirées au hasard ; faux s'il en manque.
bool random_squares(const St& s, int c, std::mt19937_64& rng, Picks& p);
// Pose dans s, la glissade faite, les cases de Cibles ou d'une Zone interdite.
void set_squares(St& s, int side, int c, const Picks& p);

// Les glissades qui suivent l'effet paresseux lz.
void effect_children(const St& s, const Hist& h, const Child& lz, std::vector<Child>& out);

// Les glissades ordinaires permises, sans calculer les états : des paires (a, b).
using Slide = std::pair<int8_t, int8_t>;
void ordinary_slides(const St& s, std::vector<Slide>& out);

// Joue une glissade ordinaire directement dans s, sans copie. Même résultat que
// l'enfant correspondant de children().
void apply_plain_slide(St& s, int side, int a, int b);

// Les clés jouables : 0 (aucune carte) d'abord, puis carte × 256 + copie pour
// chaque carte qui a au moins une action, sans générer ses actions.
void legal_card_keys(const St& s, const Hist& h, std::vector<int>& keys);
// La même question pour une carte de la main du camp au trait (pas un Joker).
bool card_playable(const St& s, const Hist& h, int c);

bool terminal(const St& s);                  // la partie est-elle finie ?
int final_diff(const St& s, int side);       // les points de side moins ceux de l'autre, à la fin
std::string describe(const Child& c);        // "Cage: a1-a4 (d5)"

// ── Le joueur (final_deck_mcts.cpp) ──────────────────────────────────────────
constexpr int ITERATIONS = 20000;
constexpr double PUCT = 0.7, EXPLORE = 0.7;
constexpr float CARD_SHARE = 0.15f;
constexpr int MEMORY_MB = 128;

// ── CounterGames : quand jouer un contre, appris pendant la recherche ──
//
// Dans les parties finies au hasard, un contre n'est utilisable que juste après la bonne
// carte. Faut-il alors le jouer, ou le garder pour une meilleure occasion ? Aucun chiffre
// fixe n'est juste : cela dépend du contre, de la position et des deux mains. On compte
// donc, pour chaque camp et chaque contre, ce qu'ont donné les parties où il a été JOUÉ
// quand il pouvait l'être, et celles où il a été GARDÉ :
//
//      Maçon, Blanc    parties    points      proportion
//        joué           13 196     4 370      (4 370 + 1) / 13 198 = 0,331
//        gardé           3 755     1 206      (1 206 + 1) /  3 757 = 0,321
//
// (Ce sont les vraies valeurs de l'exemple de l'en-tête, après 20 000 itérations.)
//
// La chance de le jouer compare l'écart à son incertitude. L'écart est ici de 0,010, et
// son incertitude (l'écart type) de 0,0087 : on le joue 87 fois sur 100. Avec 10 fois moins
// de parties, le même écart ne donnerait que 63 fois sur 100.
//
// C'est une règle pour choisir, pas la vraie probabilité que « joué » soit meilleur : le
// calcul suppose des parties indépendantes et toujours jouées de la même façon, alors
// qu'une partie peut compter plusieurs fois et que l'arbre change pendant la recherche.
//
// On la garde entre 1/10 et 9/10 : les deux possibilités restent essayées, au cas où la
// suite de la recherche changerait l'avis. Sans aucune partie, elle vaut 1/2.
//
// Une partie où le même contre a eu trois occasions compte trois fois, une par décision.
// Le tableau repart de zéro à chaque coup de la vraie partie.
struct CounterGames {
    struct Arm { double games = 0, points = 0; };     // points : 1 par victoire de ce camp, 0,5 par partie nulle
    Arm arm[2][NB_CARDS][2];                          // [camp][contre][0 : gardé, 1 : joué]
    struct Decision { int side, card; bool played; };
    std::vector<Decision> now;                        // les décisions de la partie en cours, dont le résultat manque encore

    double chance(int side, int card) const;          // la chance de jouer ce contre
    bool play(int side, int card, std::mt19937_64& rng);   // tire la décision, et la note
    void end(double black);                           // la partie est finie : son résultat pour Noir (1, 0,5 ou 0)
};

// Ce que la recherche a pensé d'un choix de la racine (pour l'affichage).
struct RootStat { int key, visits; double value; };

// Le coup joué dans l'état s. h : les états d'avant, depuis la fin de
// l'ouverture. rng : le hasard de la partie ; même graine, même coup.
// stats, s'il est donné, reçoit les visites et la valeur de chaque carte.
Child choose(const St& s, const Hist& h, std::mt19937_64& rng, int iterations = ITERATIONS,
             std::vector<RootStat>* stats = nullptr);

// Une partie finie au hasard depuis s, cartes comprises : 1 si Noir gagne, 0,5 si elle
// est nulle, 0 si Blanc gagne. Le draft (final_deck_draft.cpp) s'en sert seule, sans
// recherche ; `choose` en joue une par itération. counters : ce que les parties d'avant
// ont appris sur les contres ; la partie y ajoute son résultat.
double random_game(const St& s, std::mt19937_64& rng, CounterGames& counters);

}  // namespace final_deck
#endif
