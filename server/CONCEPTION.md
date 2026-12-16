# Serveur de jeu en ligne Yolah : conception

Version 2, décembre 2026 : la version 1 relue par Astra (architecture, montée en
charge, exploitation) et Gemini (sécurité, protocole, conformité), leurs remarques
intégrées. Rien n'est encore écrit ni mesuré : les valeurs de réglage (limites,
délais) sont des points de départ à valider en préproduction et en essai de charge.

Gravité utilisée dans les listes de contrôle : **bloquant** (avant le jalon indiqué),
**important** (avant l'ouverture au public), **amélioration** (quand le besoin apparaît).

## 1. Objectifs

- Jouer en ligne entre applications Yolah : comptes, recherche d'adversaire, parties
  à la pendule, classement, historique.
- **Tous les modes de jeu** de l'application : le Yolah normal, Baby Yolah, les
  handicaps (pièces enfermées, points d'avance) et, quand il existera, le deck builder
  (section 18). Une partie est décrite par un **réglage** ; ajouter un mode ne change ni
  le protocole ni le stockage.
- **Plus tard (version 2), une application mobile** (Android, puis iOS) faite pour
  jouer sur le serveur : la même base de code, sans les grandes IA ni la stratégie
  parfaite de Baby Yolah ; premières pistes en section 20, à étudier après le premier
  déploiement.
- **Une base de puzzles** sur le serveur, où le développeur dépose facilement de
  nouveaux puzzles depuis l'éditeur de l'application ou en ligne de commande ;
  l'application les télécharge (section 19).
- **Le serveur est l'arbitre** : il vérifie chaque coup, tient les pendules, joue les
  passes obligatoires, décide du résultat et met à jour le classement. Un client
  modifié ne peut ni jouer un coup illégal, ni changer un score, ni gagner du temps.
- **Léger** : aucune IA sur le serveur.
- **Sécurisé** dès la première version (section 10).
- **Facile à corriger** : un push teste et construit ; une promotion déploie
  exactement l'image testée (section 11).
- **Facile à déménager** : aucun service propre à un hébergeur (section 12).
- **Prêt à grandir** : une seule machine au début, mais des contrats internes
  (commande, propriété d'une partie, persistance, notification) qui permettent
  d'ajouter des machines sans réécrire les parties, les règles ni le classement
  (section 13). Aucune capacité n'est promise avant un essai de charge.

Pas dans la première version : IA en ligne, discussion, tournois, spectateurs,
analyse, correspondance, connexion Google/Apple, mobiles, anti-triche automatique,
deck builder (prévu dans la conception, ouvert quand ses règles seront fixées).

## 2. Décisions (les questions ouvertes de la version 1)

| Question | Décision | Origine |
|---|---|---|
| Comptes invités | **Non** au lancement ; invitations privées pour la bêta. Peut-être plus tard, en non classé seulement | les deux |
| Nulle par accord | **Non** : nulle seulement à égalité de points ; pas de messages d'offre | les deux |
| Cadences | **Une seule file 5+3** au départ (réunir les joueurs, pas de compensation réseau). 3+2 et 10+5 quand l'attente le permet ; pas de bullet avant une compensation éprouvée ; pas de correspondance | Astra (Gemini : 3+2, 5+3, 10+5) |
| Baby Yolah | Dans les règles et les tests dès le début (une variante = une position de départ) ; ouvert d'abord en défi direct non classé, file séparée plus tard | les deux |
| Handicaps | Pièces enfermées (0 à 3 par camp) et points d'avance, en **défi** entre deux joueurs, non classés au début (section 18.2) | développeur |
| Deck builder | Prévu dès maintenant dans le réglage, le protocole (actions) et le stockage ; ouvert quand ses règles et ses prix seront fixés (section 18.3) | développeur |
| Puzzles | Base sur le serveur, dépôt par l'éditeur ou un outil en ligne de commande, résolus dans l'application (section 19) | développeur |
| Connexion | **Email vérifié + mot de passe** seulement ; table de comptes extensible | les deux |
| Plateformes | **Linux puis Windows** au lancement, macOS ensuite ; **application mobile** légère (Android puis iOS) pour jouer sur le serveur en **version 2**, après le premier déploiement (pistes en section 20) | les deux, complété par le développeur |
| Nom | « Yolah en ligne », sur un sous-domaine `play.` du domaine Yolah (HTTP et WSS au même endroit) | Astra |
| Dépôt | `server/` dans le dépôt Yolah (tests C++ ↔ Go, protocole synchronisé). Secrets seulement dans l'environnement protégé de production ; si le dépôt est public, la configuration de production et les seuils anti-triche dans un petit dépôt privé | les deux |
| Production | **Promotion manuelle** du digest testé ; automatique seulement après des exercices de retour arrière réussis | les deux |
| Âge minimal | **Aucun** : ni discussion ni publicité, données minimales, base légale = exécution du contrat (le seuil de 15 ans en France, 13 à 16 dans l'UE, ne vise que les traitements fondés sur le consentement). Si le service est distribué aux États-Unis : 13 ans dans les CGU (COPPA). À faire valider | décision du développeur (Gemini proposait 16 ans) |

## 3. Vue d'ensemble

```
 application Yolah (SDL3)                          serveur (une machine au début)
 ┌──────────────────────┐   HTTPS (comptes)      ┌───────────────────────────────────┐
 │ thread réseau :      │ ─────────────────────▶ │ Caddy : TLS, en-têtes, tailles     │
 │  client WebSocket    │   WSS (jeu)            │   │ (seuls ports publiés : 80, 443) │
 │  + TLS vérifié       │ ◀────────────────────▶ │   ▼                               │
 └──────────────────────┘                        │ yolah-server (Go, un binaire)     │
                                                 │  session → router → games         │
                                                 │  lobby, api, rules, rating        │
                                                 │  (/metrics sur un port interne)   │
                                                 │   │ réseau Docker interne         │
                                                 │   ▼                               │
                                                 │ PostgreSQL 17                     │
                                                 └───────────────────────────────────┘
    pg_dump | restic --stdin ──▶ stockage S3 d'un autre hébergeur (clé sans droit d'effacer)
```

Conteneurs décrits par `compose.yaml` ; la même description sert en local, dans la
préproduction éphémère de l'intégration continue et en production.

## 4. Choix techniques

| Sujet | Choix |
|---|---|
| Serveur | **Go** : binaire statique, goroutines, bibliothèque standard (HTTP, TLS, crypto), sûr en mémoire |
| Temps réel | **WebSocket**, `github.com/coder/websocket`, compression désactivée au début |
| Messages | **JSON** versionné ; le client ignore les champs inconnus (évolutions additives) |
| Base | **PostgreSQL 17**, `fsync=on`, `synchronous_commit=on` ; `pgx` (pool borné, réserve pour l'exploitation) + `sqlc` (SQL écrit à la main, code typé) |
| Migrations | `goose`, fichiers SQL dans le dépôt, **exécutées une fois par le déploiement** sous verrou, jamais au démarrage des serveurs (section 11.3) |
| Frontal | **Caddy** (Let's Encrypt automatique) ; `stream_close_delay` pour ne pas couper les WebSocket à chaque rechargement de configuration |
| Classement | **Glicko-2**, adapté à une mise à jour par partie (section 9) |
| Mots de passe | **argon2id** au format PHC (section 10.3) |
| Sauvegardes | `pg_dump` en flux vers **restic**, stockage S3 hors hébergeur (section 12.2) |
| Client (app) | **IXWebSocket** derrière une interface remplaçable, à valider sur chaque système (certificats, nom d'hôte, veille, reconnexion) |

Le cœur des parties est un **noyau de transition déterministe** : (état, commande,
instant) → (nouvel état, événements). Pas d'entrée-sortie, horloge injectée : il se
teste sans réseau ni base, et se rejoue à l'identique.

## 5. Les règles sur le serveur

`rules` réécrit en Go ce qu'il faut de `game/game.cpp` : position (trois bitboards,
scores, demi-coup), coups légaux, jouer, passe, fin, résultat ; et la construction de
la position de départ d'un réglage (section 18 : Baby Yolah, `handicap_position` de
l'application). Deux points du moteur à respecter exactement :

- **Le passe compte un demi-coup** : `Yolah::play(Move::none())` incrémente `ply`.
  Après une glissade, si le camp suivant est bloqué et pas l'autre, le serveur joue
  ce passe lui-même : une glissade peut donc produire deux événements. La fin
  (`game_over`) se teste avant tout passe. Les 56 coups au plus d'une partie sont les
  glissades ; les passes s'y ajoutent.
- **Baby Yolah utilise les cases b2 à g7 du plateau 8 × 8** (couronne de trous
  `0xff818181818181ff`, Noirs b2 g7 e4 d5, Blancs b7 g2 d4 e5), affichées a1 à f6 par
  l'application. **Le réseau parle toujours en coordonnées 8 × 8** ; la conversion est
  un affichage. Chaque partie enregistre sa variante et sa **version des règles**.

**Vérification différentielle** : `server/tools/rules_dump.cpp` (lié au moteur) écrit
des parties au hasard, avec une graine : à chaque demi-coup la position, la liste triée
des coups légaux, les scores, les passes, la fin, pour les deux départs. Un test Go
rejoue tout avec `rules` et exige l'identité. Un fichier fixe de quelques Mo tourne
dans l'intégration continue ; une version longue (millions de parties) après tout
changement de règles.

## 6. Le serveur, module par module

Un binaire, des paquets séparés dès le début, déployés ensemble :

- `rules`, `rating` : sans dépendance.
- `games` : **un acteur (goroutine) par partie**, seul à décider pour elle ; il applique
  le noyau de transition et passe par `Store` et `Notifier`.
- `router` : achemine une commande vers l'acteur propriétaire de la partie.
- `session` : une connexion WebSocket = une session ; authentifie, limite, une boucle
  d'écriture par socket avec file bornée et délai d'écriture (un client trop lent est
  déconnecté puis se resynchronise).
- `lobby` : files d'attente et appariement.
- `api` : HTTP (comptes, profils, historique, signalements, puzzles).
- `puzzles` : catalogue, dépôt et validation, statistiques (section 19).
- `cmd/yolah-server` : configuration, démarrage, arrêt propre.

### 6.1 Les contrats internes

| Contrat | Garantie |
|---|---|
| `Router.Submit(cmd)` | atteint l'acteur propriétaire, ou renvoie une erreur réessayable avec le même `command_id` |
| `Store.Apply(game, gen, rev, transition)` | vérifie propriétaire, génération, révision attendue et statut, puis écrit événements, état, reçu de commande et éventuel résultat **dans une seule transaction** |
| `Store.Load(game)` | relit sur le primaire un état cohérent (révision, résultat), même si la réponse d'une écriture a été perdue |
| `Notifier.Publish(game, rev)` | après validation seulement ; les destinataires tolèrent pertes et doublons (ils comparent les révisions et se resynchronisent) |

Première version : un routeur local, un `Notifier` en mémoire, une seule instance
active. Ce sont ces contrats, et non le simple remplacement d'un « bus », qui
permettront plusieurs machines (section 13).

## 7. Le protocole

### 7.1 HTTP (sous `/api/v1/`)

| Requête | Rôle |
|---|---|
| `POST /accounts` | inscription ; **même réponse** que l'email existe ou non (« vérifiez votre boîte mail ») ; si l'email existe, l'adresse reçoit une alerte discrète |
| `POST /accounts/verify`, `POST /accounts/verify/resend` | vérification de l'email |
| `POST /sessions` | connexion → jeton |
| `GET /sessions`, `DELETE /sessions/{id}`, `DELETE /sessions` | appareils connectés ; déconnecter un appareil ou tous |
| `POST /password/forgot`, `POST /password/reset` | réinitialisation (révoque toutes les sessions) |
| `POST /accounts/me/email`, `POST /accounts/me/password` | changements, avec le mot de passe actuel |
| `DELETE /accounts/me` | suppression (mot de passe actuel requis ; anonymisation, section 10.7) |
| `GET /accounts/me/export` | export des données |
| `GET /users/{pseudo}`, `GET /users/{pseudo}/games?before=…` | profil public, historique par pages |
| `GET /games/{id}` | une partie terminée ; une partie en cours seulement pour ses deux joueurs |
| `GET /puzzles?since=…` | le catalogue des puzzles publiés, par changements depuis un curseur (section 19) |
| `GET /puzzles/{id}` | un puzzle (sa dernière version publiée) |
| `POST /puzzles/{id}/attempts` | le résultat d'une tentative (statistiques) |
| `PUT /admin/puzzles/{id}`, `POST /admin/puzzles/{id}/publish`, `.../retire` | dépôt et publication (administrateur seulement, section 19.2) |
| `POST /reports` | signalement (motif dans une liste fixe, 5 par jour et par joueur) |
| `GET /status` | version, `min_proto` |

Corps JSON lus avec une taille maximale et un typage strict (champs inconnus refusés).

### 7.2 WebSocket (`wss://play.…/ws`)

- Le premier message doit être `hello`, **dans les 5 s** ; tout autre message avant, ou
  un second `hello`, ferme la connexion. Le jeton n'apparaît jamais dans l'URL ni dans
  les journaux.
- Maintien de connexion par les **trames ping/pong du protocole WebSocket**, envoyées
  par le serveur (toutes les 10 s en partie, 30 s sinon) ; pas de ping applicatif en
  double. Le serveur en tire aussi la mesure du délai aller-retour.
- Chaque message client porte un `id` de requête ; la réponse (succès ou erreur) le
  rappelle. Les mutations de partie portent en plus un **`command_id`** (UUID stable à
  travers les reconnexions) et la **révision attendue `rev`**.

Client → serveur :

| `t` | Champs | Rôle |
|---|---|---|
| `hello` | `token`, `proto`, `app`, `platform` | authentifie ; `PROTO_TOO_OLD` avec `min_proto` si l'application est trop ancienne |
| `seek` / `cancel_seek` | `pool` (`"standard-5+3"`), `ticket` | une seule recherche par compte ; une seconde renvoie `ALREADY_SEEKING` |
| `ready` | `game` | accusé de préparation après `game_found` ; la partie démarre quand les deux sont prêts |
| `act` | `game`, `command_id`, `rev`, `action` | une action ; aujourd'hui `{"slide": "c2:c5"}`, avec le deck builder aussi `{"card": 10, "squares": [...], "slide": "c2:c5"}` (section 18.3) |
| `challenge` | `to` (pseudo, ou rien pour un lien), `setup`, `tc`, `rated` | un défi : n'importe quel réglage (variante, handicap, plus tard paquets) |
| `challenge_accept`, `challenge_decline`, `challenge_cancel` | `challenge` | |
| `resign` | `game`, `command_id`, `rev` | abandon |
| `abort` | `game`, `command_id`, `rev` | annulation, seulement avant la première glissade de chaque camp |
| `claim_win` | `game`, `command_id` | après le délai de grâce d'un adversaire déconnecté (section 8.3) |
| `take_control` | `game` | cet appareil devient celui qui joue (section 7.4) |
| `resync` | `game` | l'état complet, partie en cours ou terminée |

Serveur → client :

| `t` | Contenu |
|---|---|
| `welcome` | utilisateur, classement, `proto` utilisé, partie en cours éventuelle |
| `game_found` | partie, adversaire, cadence ; attend `ready` |
| `challenge_received` | un défi reçu : auteur, réglage, cadence |
| `game_start` | le réglage, la position de départ (8 × 8) calculée par le serveur, version des règles, pendules ; avec le deck builder, **sa propre main seulement** et le nombre de cartes adverses |
| `event` | `rev`, `ply`, `kind` (`move`, `pass`, plus tard `card`), action, pendules après transition, camp actif ; envoyé à toutes les sessions des deux joueurs |
| `ack` | `id`, `command_id`, `rev` : la commande est **validée en base** |
| `state` | la partie entière (réponse à `resync`) |
| `opponent_status` | connecté / déconnecté, `grace_ms` restant |
| `paused`, `resumed` | arrêt planifié du serveur, reprise |
| `game_end` | résultat (`black`, `white`, `draw`, `void`), raison, score, variations de classement |
| `server_notice` | « le serveur redémarre », maintenance |
| `error` | `id`, code (`ILLEGAL_MOVE`, `STALE_REV`, `NOT_YOUR_TURN`, `GAME_ENDED`, `RATE_LIMIT`, …), message |

### 7.3 Le traitement d'une commande

L'acteur de la partie traite ses commandes **une à une** :

1. vérifier que l'auteur est un des deux joueurs, sur l'appareil qui a la main, et que
   c'est son tour pour un `act` ;
2. chercher le **reçu** de ce `command_id` : même contenu → renvoyer le résultat déjà
   enregistré (idempotence) ; contenu différent sous la même clé → refus ;
3. si `rev` n'est pas la révision courante → `STALE_REV` avec l'état courant ;
4. calculer la transition sur une copie (glissade, passe automatique éventuel, fin,
   pendules, classement) ;
5. `Store.Apply` : tout dans une transaction ;
6. **après le COMMIT seulement** : remplacer l'état en mémoire, envoyer `ack` et les
   `event`. Si le résultat du COMMIT est inconnu, relire le reçu avant de réessayer.

Aucun appel réseau vers un client pendant une transaction. Le client garde une
commande tant qu'il n'a pas son `ack` ; sans réponse en ~3 s, il envoie `resync`.

### 7.4 Les cas limites

| Cas | Comportement |
|---|---|
| Coup envoyé deux fois | le reçu renvoie le même résultat, sans erreur |
| Réponse perdue | le coup est en base ; `resync` donne l'état qui fait foi |
| Deux appareils du même compte | **une seule partie en cours par compte** ; tous les appareils reçoivent les événements, **un seul a la main** (le dernier qui a envoyé `take_control` ou `hello` avec la partie) ; l'ancien reçoit `error CONTROL_LOST` s'il joue. La présence compte les sessions par compte, une déconnexion n'efface jamais une session plus récente |
| Deux recherches simultanées du même compte | la seconde est refusée (contrainte en base) |
| Réclamation pendant une reconnexion | la reconnexion annule le délai de grâce ; une réclamation arrivée ensuite est refusée (`OPPONENT_RECONNECTED`) |
| Abandons simultanés | le premier traité termine la partie ; le second reçoit `GAME_ENDED` ; la transaction finale a une garde `status = 'active'` : jamais deux mises à jour du classement |
| Coup et chute du drapeau au même instant | section 8.2 |

## 8. Les pendules

### 8.1 Principes
- **Le temps déclaré par le client n'est jamais utilisé.**
- Durées mesurées avec l'**horloge monotone** de Go dans le processus ; l'heure UTC sert
  à l'audit et à la reprise (une lecture monotone ne passe pas d'une machine à l'autre).
- Le tour d'un joueur commence quand la transition précédente est **validée en base**
  et mise dans les files de sortie ; il ne dépend jamais d'un accusé du client.
- Une commande est horodatée à son **entrée** dans le serveur, complète et authentifiée.

### 8.2 Le décompte
- Si le temps écoulé atteint le solde : défaite au temps, avant tout incrément.
- Sinon, sur une glissade légale : solde = solde − temps écoulé + incrément.
- Un passe automatique ne coûte ni ne rapporte de temps ; si l'adversaire passe, le
  même joueur reprend la main.
- Un coup illégal ne change ni le début ni la durée du tour.
- **Course avec le minuteur** : avant de déclarer la chute, l'acteur traite les
  commandes arrivées avant l'échéance ; un réveil tardif du minuteur ne prolonge rien ;
  à égalité exacte, le temps l'emporte.
- Les messages donnent les soldes, le camp actif et la révision ; le client anime une
  estimation et attend le verdict du serveur.

### 8.3 Pas de compensation réseau au lancement
La 5+3 démarre **sans compensation** : le trajet réseau est en partie décompté au
joueur. C'est un désavantage réel pour les connexions lentes, à signaler ; une seule
région proche des joueurs, l'incrément et l'affichage du délai réseau le limitent.
Plus tard, avant d'ouvrir des cadences rapides : un crédit borné **par coup et par
partie**, fondé sur l'aller-retour mesuré par le serveur (médiane des derniers
ping/pong), par exemple au plus min(aller-retour médian + 50 ms, 300 ms) par coup et
500 ms à 1 s par partie ; crédit restant connu au début du tour, persisté, aucun
crédit nouveau à la reconnexion. À valider en comparant les résultats selon la latence.

### 8.4 Trois incidents différents

| Incident | Politique |
|---|---|
| **Un client disparaît** | sa pendule continue. Pendant le tour adverse, après un délai de grâce (min(60 s, max(15 s, ¼ du temps initial))), l'adversaire peut réclamer la victoire ; la grâce cumulée sur une partie est plafonnée (90 s), sinon le joueur perd au temps normalement. Reconnexion avec attente croissante et aléatoire |
| **Arrêt planifié** (livraison) | fermer les nouvelles parties, traiter les commandes admises, **figer les deux soldes**, écrire `paused` et la révision, prévenir (`paused`), fermer les sockets. Reprise commune quand les deux joueurs sont revenus ; si l'un manque à l'expiration du délai annoncé, partie annulée sans classement (pendant la bêta ; surveiller les abus) |
| **Panne** (processus tué, base perdue) | aucun verdict pendant l'incertitude ; reprise sous une nouvelle génération (section 13), depuis la dernière révision et le **dernier point d'horloge sûr** ; rien n'est débité après ce point. Si une partie classée ne peut être reconstituée avec certitude : neutralisée, incident tracé |

Un journal des coups ne dit pas quand la machine est tombée : l'acteur enregistre
**périodiquement les soldes** des tours longs (par exemple toutes les 10 s, écritures
groupées, conditionnées à la même révision et génération), et surveille l'âge de ce
point.

## 9. Classement

- Glicko-2 défini par périodes ; on l'adapte à **une mise à jour par partie**, avec
  l'inactivité, la volatilité, τ et les arrondis **documentés et versionnés** (chaque
  résultat garde la version de l'algorithme). Test du calcul de référence de l'article,
  puis de l'adaptation.
- **Un seul groupe de classement** au début (la file 5+3) ; départ 1500, RD 350, note
  provisoire (« 1500? ») tant que RD > 110.
- À la fin d'une partie classée, dans **la même transaction** que le résultat : les
  deux notes verrouillées dans un ordre stable, calculées à partir des deux anciennes,
  le détail par joueur enregistré. Une partie annulée ne change rien.
- Contre l'abus du classement : pas d'appariement classé automatique entre deux comptes
  de même IP (ils peuvent jouer en non classé), au plus 3 parties classées comptées par
  24 h entre les deux mêmes joueurs, délai d'attente après des annulations répétées
  (plus de 3 par heure), domaines d'emails jetables refusés.

## 10. Sécurité

### 10.1 Machine et réseau
- **Pare-feu de l'hébergeur** (en amont de la machine) : 80, 443 et SSH seulement.
  `ufw` ne suffit pas : **Docker contourne ufw** pour les ports publiés. Seul Caddy
  publie des ports ; PostgreSQL, `/metrics` (port interne dédié) et l'administration
  n'en publient aucun (ou sur `127.0.0.1`).
- SSH par clé seulement, pas de root, `fail2ban` ; mises à jour de sécurité
  automatiques.
- Serveur en conteneur `distroless`, sans privilèges, système de fichiers en lecture
  seule ; limites `mem_limit`, `cpus`, `pids_limit`.
- Si Cloudflare est ajouté devant : n'ouvrir 80/443 qu'à ses plages d'adresses.
- L'adresse IP du client ne se lit dans `X-Forwarded-For` **que si la requête vient de
  Caddy** (réseau Docker interne), Caddy remplaçant l'en-tête au lieu de le compléter.
- **2FA obligatoire sur tous les comptes d'infrastructure** : GitHub, hébergeur,
  stockage S3, registrar (avec DNSSEC et verrou de transfert), service d'emails.

### 10.2 TLS
- Serveur : TLS seulement, HSTS, enregistrement DNS CAA (Let's Encrypt).
- Client : TLS 1.2 au moins, **vérification stricte du certificat et du nom d'hôte**,
  magasin de certificats du système (ou bundle Mozilla à jour) ; un test automatisé
  prouve que l'application refuse un certificat auto-signé, expiré ou d'un autre nom.

### 10.3 Comptes
- **argon2id** : au moins m = 19 MiB, t = 2, p = 1 (OWASP), sel de 16 octets, format PHC
  (paramètres relevables, re-hachage à la connexion), mesuré sur la machine.
  **Calculs simultanés bornés** (sémaphore de 2 à 4 sur 2 vCPU, attente 1 à 2 s puis
  `503` + `Retry-After`) : sinon 100 connexions simultanées épuisent la mémoire.
  **Hachage factice** quand le compte n'existe pas (pas d'énumération par le temps de
  réponse).
- Mots de passe : **15 caractères au moins** (repère NIST quand le mot de passe est le
  seul facteur), jusqu'à 128, espaces permis ; liste locale des mots de passe compromis
  les plus courants.
- **Tous les jetons** (session, vérification, réinitialisation) : 256 bits de
  `crypto/rand`, préfixe reconnaissable (`ylh_`), **seul leur SHA-256 est stocké**.
  Vérification et réinitialisation : usage unique, 1 h.
- Sessions : expiration après 30 jours d'inactivité **et 180 jours au plus** ;
  `last_used_at` mis à jour au plus toutes les 15 min ; colonne `client_type` (`app`,
  plus tard `web`).
- Réinitialisation ou changement du mot de passe : **toutes les sessions révoquées dans
  la même transaction**, WebSocket fermées.
- Comptes non vérifiés supprimés après 7 jours (pas de squat de pseudos).
- Pseudos : 3 à 20 caractères `[A-Za-z0-9_-]`, forme canonique unique (minuscules,
  substitutions simples 0→o, 1→i, 3→e, sans `_` ni `-`) contrôlée contre les mots
  réservés (`admin`, `yolah`, `support`, `deleted`…) et injurieux ; renommage forcé par
  l'administrateur ; signalement d'un pseudo.
- Emails : 254 octets au plus, aucun caractère de contrôle ; envoi par l'API HTTP du
  prestataire ; SPF, DKIM et DMARC (`p=quarantine` puis `p=reject`) dès le premier jour.
- Pas de 2FA pour les joueurs en première version (ni argent ni objets à voler).
- Futur site web : cookie `HttpOnly; Secure; SameSite=Lax`, protection CSRF, contrôle
  de l'en-tête `Origin` sur `/ws` ; jamais de jeton dans `localStorage`.

### 10.4 Débits et tailles (valeurs de départ)

| Limite | Valeur | Où |
|---|---|---|
| Requête HTTP | 16 Ko | Caddy et Go (`MaxBytesReader`) |
| Message WebSocket entrant | 4 Ko (`SetReadLimit`) ; limite distincte, plus grande, côté client pour `state` | Go, client |
| Connexion (`POST /sessions`) | 20/min par IP (rafale 10) **et** 5 échecs / 15 min par compte, attente croissante | Go |
| Inscription | 3/h et 10/jour par IP | Go |
| Emails (vérification, oubli) | 3/h par adresse et par IP | Go |
| Messages WebSocket | 5/s (rafale 15) ; `seek` 1/s ; fermeture au-delà de 30 en rafale | Go (`session`) |
| Connexions WebSocket | 10 par IP, 5 par compte, 5 000 au total ; `hello` sous 5 s | Go |

Toute entrée est vérifiée ; un coup illégal est refusé, jamais « corrigé ». Requêtes
SQL toutes paramétrées.

### 10.5 Secrets, dépendances, journaux
- Aucun secret dans le dépôt : fichier de variables sur la machine (600) ; secrets de
  GitHub dans l'environnement protégé de production seulement.
- `govulncheck`, Dependabot (Go et GitHub Actions), `trivy` sur l'image ; images de
  base épinglées par digest ; images reconstruites chaque semaine.
- Journaux JSON sans mots de passe, jetons (même dans `hello`), emails en clair ;
  rotation Docker (`max-size 10m`, `max-file 3`), conservation 14 jours ; Caddy ne
  journalise ni `Authorization` ni cookies.
- Métriques sans donnée personnelle ni identifiant de partie dans les étiquettes.

### 10.6 Triche
L'application contient des IA bien plus fortes que les humains ; aucun site
n'empêche de les consulter, on détecte après coup. La première version **enregistre de
quoi détecter plus tard** sans changer le serveur :
- par coup : demi-coup, coup, temps mesuré par le serveur, soldes après le coup,
  crédit réseau (0 au début) ;
- par partie : version et plateforme de l'application, déconnexions, aller-retour
  moyen ;
- par compte : statut (`active`, `flagged`, `restricted`, `banned`), motif, date ;
  table `moderation_log` (journal d'audit) et table des signalements.

Analyse future hors ligne (autre machine, joueur dev) : accord avec l'IA sur les
positions non triviales seulement, perte moyenne, régularité des temps de réflexion
rapportée à la difficulté, progression anormale. **Jamais de sanction sur une seule
partie** (au moins 5 à 10, seuils prudents), **toujours une validation humaine** (RGPD,
art. 22), notification et procédure de recours, parties conservées pour réexamen. Pas
d'inspection des processus du client (inefficace et intrusif).

### 10.7 RGPD, boutiques, mentions légales
- **Suppression d'un compte = anonymisation**, comme lichess : dans une transaction,
  email, hash, sessions et jetons effacés, pseudo remplacé par un identifiant non
  réutilisable (« Compte supprimé »), `deleted_at` ; les parties et les classements des
  adversaires restent cohérents. Réappliquer les suppressions après une restauration
  de sauvegarde.
- Bases légales : exécution du contrat (compte, jeu, classement, emails de service) ;
  intérêt légitime (journaux de sécurité, limites, anti-triche). Aucun email marketing.
- Conservation : comptes non vérifiés 7 jours ; anonymisation après 2 à 3 ans
  d'inactivité ; journaux 14 jours ; sauvegardes 30 jours.
- Prestataires dans l'UE avec accord de sous-traitance : machine, stockage S3
  (régions UE), emails.
- **Avant l'ouverture** : mentions légales (LCEN : éditeur, contact, hébergeur), CGU
  courtes (interdiction de l'aide d'une IA en partie, anti-arrangement, modération),
  politique de confidentialité. À faire valider.
- Pas d'âge minimal tant qu'il n'y a ni discussion ni publicité et que rien n'est fondé
  sur le consentement ; à revoir si l'une de ces conditions change (une discussion
  entre joueurs, en particulier) ou si le service est distribué aux États-Unis (COPPA :
  13 ans).
- Mobiles (plus tard) : Apple exige la suppression dans l'application, « Se connecter
  avec Apple » ou une option équivalente si d'autres connexions tierces existent, les
  étiquettes de confidentialité ; Google exige aussi une page web de suppression et le
  formulaire Data Safety.

## 11. Corriger et déployer

### 11.1 Intégration continue (chaque pull request et chaque push)
`permissions: contents: read` par défaut ; actions épinglées par **SHA de commit** ;
jamais `pull_request_target` ; aucun secret de production.
1. `gofmt`, `go vet`, `staticcheck` ;
2. tests unitaires avec le détecteur de courses (`-race`), vérification différentielle
   des règles, Glicko-2 ;
3. tests d'intégration contre un vrai PostgreSQL : parties complètes, et les cas
   limites de la section 7.4, l'arrêt planifié et la reprise, des arrêts provoqués avant
   et après COMMIT, pendant un passe et à la fin (aucun double effet) ;
4. compatibilité du protocole courant et précédent ; migrations ; **ancien binaire sur
   le nouveau schéma** ;
5. `govulncheck`, construction de l'image, `trivy`.

### 11.2 Livraison
- Sur `main` : l'image est construite **une fois**, publiée sur `ghcr.io` (droit
  `packages: write` dans ce seul job), attestée (`actions/attest-build-provenance`),
  puis testée dans une **préproduction éphémère** créée par l'intégration continue
  (base isolée, comptes fictifs, emails capturés) : pas de préproduction sur la machine
  de production.
- La production reçoit **exactement le même digest**, sur déclenchement manuel depuis
  une branche protégée (les approbations d'environnement de GitHub dépendent du forfait
  et de la visibilité du dépôt : en solo, un `workflow_dispatch` protégé suffit).
- Clé SSH dédiée : dans `authorized_keys`,
  `command="/usr/local/bin/deploy.sh",restrict` ; `deploy.sh` appartient à root (0755),
  valide l'argument (`^sha256:[0-9a-f]{64}$`), ne tire que
  `ghcr.io/<compte>/yolah-server@<digest>`. Empreinte d'hôte vérifiée
  (`StrictHostKeyChecking=yes`). Le service de jeu n'a ni shell ni accès au socket
  Docker.

### 11.3 Une livraison, pas à pas
1. télécharger l'image ;
2. migrer (ajouts compatibles seulement), une fois, sous verrou, rôle SQL dédié, délai
   de verrou court ;
3. fermer les nouvelles parties, mettre les parties en cours en pause (section 8.4) ;
4. arrêter le seul service de jeu (Caddy et PostgreSQL ne sont pas recréés), démarrer
   le nouveau, recharger les parties ;
5. jouer une partie synthétique ; rouvrir ;
6. en cas d'échec : revenir au digest précédent.

**Migrations en deux temps** : version N ajoute le champ facultatif, garde l'ancien,
écrit les deux ; remplissage par lots reprenables ; version N+1 lit le nouveau ;
l'ancien champ n'est supprimé que quand aucune version de repli autorisée ne s'en sert.
Jamais d'inversion automatique d'une migration destructrice.

### 11.4 Surveillance
- Trois sondes : vivant, prêt à accueillir des parties, version publique ; une sonde
  extérieure qui ouvre une WSS et fait `hello` + `resync` avec un compte technique.
- Alertes : pas de sauvegarde récente, disque, attente SQL, files saturées, latence p99,
  retard des minuteurs, échec de reprise, reconnexions massives. Une fiche courte par
  alerte (diagnostic, action sûre, retour à la normale).

## 12. Sauvegardes et déménagement

### 12.1 Objectifs à décider avant le classé
La **perte de données maximale acceptable** et le **délai de reprise**. Une sauvegarde
quotidienne expose à près d'un jour de perte : suffisant pour la bêta, à revoir avant
le classé (sauvegardes physiques et archivage continu du WAL, par exemple pgBackRest,
avec restauration à un instant choisi ; plus tard, réplication synchrone si chaque
coup confirmé doit survivre à la perte de la machine).

### 12.2 Sauvegardes
- `pg_dump -Fc | restic backup --stdin` (aucun fichier en clair), plus les rôles, la
  configuration et la procédure de récupération des secrets.
- Sur la machine, une clé S3 **sans droit d'effacer** (ou Object Lock) ; le nettoyage
  (`restic forget --prune`) depuis une autre machine avec une autre clé ; phrase de
  passe restic hors de la machine (gestionnaire de mots de passe) ; une copie hors ligne.
- `restic check --read-data` et **une vraie restauration** dans un environnement isolé
  (sans emails ni clients) : version, comptes, relecture des parties, résultats,
  classements. Chronométrée avant l'ouverture, puis chaque mois ; un déménagement
  complet de test chaque trimestre.

### 12.3 Déménager
Nouvelle machine (`provision.sh` : Docker, pare-feu, utilisateur de déploiement,
mises à jour), certificat prêt, TTL du DNS baissé à l'avance ; **fermer les écritures
sur l'ancienne machine**, dernier dump, vérification du dernier état, bascule du DNS,
ancienne machine en maintenance (ou relais). Jamais deux bases en écriture en même
temps. Durée à mesurer lors de l'exercice, pas promise d'avance.

## 13. Grandir

### 13.1 Propriété d'une partie
Sur une machine : un registre local, une instance active. À plusieurs :
- le propriétaire d'une partie est **attribué en base** à sa création ;
- chaque instance a un identifiant de démarrage, un **bail** renouvelé selon l'heure du
  primaire, et chaque reprise d'une partie incrémente sa **génération** ;
- une reprise verrouille la ligne, vérifie l'expiration du bail, change le propriétaire
  et la génération ; chaque écriture (coup, temps, fin) vérifie génération et bail
  sous le même verrou ; zéro ligne modifiée = l'ancien acteur s'arrête et relit ;
- si le primaire est perdu, aucune décision définitive ;
- ajouter ou retirer une machine ne déplace jamais d'elle-même une partie en cours.

### 13.2 Connexions
Une socket reste liée à sa passerelle ; après reconnexion, n'importe quelle passerelle
authentifie et route vers le propriétaire (pas d'affinité de répartiteur nécessaire).
Entre machines, NATS par exemple (requête/réponse vers le propriétaire, notifications
aux passerelles abonnées) : NATS peut perdre une notification, d'où la détection des
trous par révision et un échange périodique des révisions. Un service séparé pour les
WebSocket (comme lila-ws chez lichess) seulement si la mémoire des sockets, les
reconnexions ou les livraisons le justifient.

### 13.3 Appariement
Première version : une file et un apparieur unique ; une transaction crée les deux
réservations, les deux sièges et la partie en attente ; `game_found`, puis `ready` des
deux ; une rencontre incomplète expire sans classement, le joueur présent reprend sa
place. Plus tard : tickets SQL expirables, plusieurs apparieurs avec
`FOR UPDATE SKIP LOCKED`, verrouillage des comptes dans l'ordre de leurs UUID.

### 13.4 Identifiants
UUID v4 pour tout (des identifiants courts de 8 caractères base62 entreraient en
collision : environ 20 % de risque d'au moins une collision à dix millions de parties,
calcul « des anniversaires ») ; un alias court lisible reste possible, unique avec
réessai. Autorisation vérifiée à chaque ressource.

### 13.5 Charge : mesurer, ne pas promettre
Ordre de grandeur du scénario « 10 000 parties, un coup toutes les 5 s par partie » :
2 000 glissades/s, 20 000 connexions, ~2 000 transactions/s, 4 000 notifications/s ;
sur 2 cœurs, au plus 1 ms de CPU par glissade pour **tout** (TLS, JSON, SQL…). Rien de
cela n'est mesuré. **Essai de charge** reproductible depuis une autre machine : clients
Go jouant des coups légaux, par paliers (sockets inactives, parties actives, écritures,
clients lents, sauvegarde concurrente, reconnexion de tous) ; mesurer p50/p95/p99 de
« réception → décision → COMMIT → envoi », attente du pool SQL, WAL/s, mémoire par
connexion, CPU, descripteurs, erreurs de pendule ; limiter les admissions avant la
saturation. Ensuite seulement : PostgreSQL sur sa machine quand les disques dominent,
passerelles séparées quand les sockets dominent, réplique asynchrone pour l'historique,
partitionnement quand le volume l'impose.

## 14. Côté application
- Un thread réseau (comme les threads d'IA) ; l'interface ne bloque jamais.
- Un coup est montré « en attente » jusqu'à son `ack`.
- Jeton dans le trousseau du système : libsecret (Linux, sinon fichier créé en 0600),
  Gestionnaire d'identifiants ou DPAPI (Windows), Keychain (macOS) ; jetons séparés par
  serveur (production, préproduction, local).
- Écrans : connexion / inscription (CGU), salon (file 5+3), partie
  en ligne (pendules, état de la connexion, délai réseau, abandon), profil, historique,
  appareils connectés, suppression du compte. Textes français avec leur entrée dans
  `en.json`.

## 15. Coûts de départ (estimations, à confirmer par devis datés)

| Poste | Ordre de grandeur |
|---|---|
| Machine 2 vCPU / 4 Go (machine d'essai) | ~5 €/mois |
| Stockage S3 des sauvegardes | quelques €/mois au plus au début |
| Domaine | ~10 €/an |
| Emails transactionnels | offre gratuite aux premiers volumes |
| GitHub Actions, ghcr.io, surveillance externe | gratuits à ce volume (selon forfait ; les machines macOS de GitHub Actions, pour construire l'application iOS, consomment plus vite les minutes gratuites) |
| Boutiques (application mobile) | Google Play : 25 $ une fois ; Apple : 99 $ par an |

Trafic, IPv4, conservation et coût d'une restauration à chiffrer au lancement.

## 16. Jalons

1. **Fondations** : protocole, pendules, invariants et scénarios de panne écrits ;
   règles en Go + vérification différentielle ; squelette (Compose, PostgreSQL, goose,
   intégration continue).
2. **Première partie privée** : deux clients réels, sur invitation, comptes de test, une
   partie 5+3 complète, chronométrée, enregistrée, rejouable ; la reconnexion.
3. **Résistance** : arrêts provoqués (avant et après COMMIT, pendant un passe, à la
   fin), zéro double effet, reprise des pendules ; arrêt planifié ; bêta privée
   déployée ; restauration ailleurs réussie **avant d'accepter de vraies données**.
4. **Comptes** : inscription par email, sessions, appariement simple, historique,
   surveillance ; suppression, export, signalements.
5. **Avant le public** : liste de contrôle de la section 17, essai de charge, relecture
   de sécurité humaine.
6. **Classé** : seulement après les tests du calcul, de la transaction finale et les
   exercices de panne.
7. **Puzzles** : dépôt depuis l'éditeur et en ligne de commande, catalogue,
   téléchargement par l'application, statistiques (indépendant des jalons 2 à 6, peut
   venir tôt : pas de temps réel).
8. **Défis** : Baby Yolah et handicaps entre deux joueurs, non classés.
9. **Deck builder** : quand ses règles et ses prix seront fixés (section 18.3).
Version 2, après le premier déploiement : **l'application mobile** (section 20, à
étudier alors).

Reporté : autres cadences, variantes en file, mobiles, connexions tierces,
correspondance, services séparés, haute disponibilité.

## 17. Liste de contrôle avant l'ouverture au public

Bloquant :
- [ ] argon2id (paramètres OWASP, PHC, hachage factice, sémaphore) ;
- [ ] tous les jetons hachés ; sessions révoquées et sockets fermées au changement de
      mot de passe ;
- [ ] pare-feu de l'hébergeur, aucun port publié hors Caddy, `/metrics` interne ;
- [ ] WebSocket : `hello` sous 5 s, `SetReadLimit`, plafonds de connexions,
      `X-Forwarded-For` de Caddy seulement ;
- [ ] pendules : aucun temps déclaré par le client, horloge monotone, course
      coup/minuteur testée ;
- [ ] commandes idempotentes, `ack` après COMMIT, une seule fin de partie ;
- [ ] sauvegardes : flux chiffré, clé sans effacement, phrase hors machine,
      restauration complète réussie sur une machine vierge ;
- [ ] GitHub Actions : droits minimaux, actions épinglées, préproduction éphémère,
      promotion manuelle du digest, clé de déploiement restreinte, 2FA partout ;
- [ ] TLS du client vérifié par un test ;
- [ ] suppression par anonymisation, mentions légales, CGU, politique de
      confidentialité, prestataires UE, SPF/DKIM/DMARC.

Important :
- [ ] expiration absolue des sessions, liste et révocation des appareils, purge des
      comptes non vérifiés ;
- [ ] protections du classement (même IP, paires répétées, annulations, emails
      jetables) ;
- [ ] tous les cas limites de la section 7.4 en tests d'intégration ;
- [ ] données anti-triche enregistrées, signalements, `moderation_log` ;
- [ ] jeton client dans le trousseau du système ;
- [ ] modération des pseudos ;
- [ ] `trivy`, images épinglées, attestation, rotation des journaux.

## 18. Les modes de jeu

### 18.1 Le réglage d'une partie
Une partie est décrite par un **réglage** (`setup`), choisi par la file ou par le défi,
enregistré avec la partie :

```json
{"variant": "standard",                 // "standard" ou "baby"
 "handicap": {"black": 0, "white": 2},  // pièces enfermées dans leur coin, 0 à 3
 "bonus": {"black": 0, "white": 0},     // points au départ, 0 à 20
 "decks": null}                         // deck builder (18.3)
```

Le **serveur calcule la position de départ** à partir du réglage ; le client ne
l'envoie jamais. Le réglage est validé : Baby Yolah sans handicap (ses coins sont dans
la couronne de trous, comme dans l'application) ; bornes des handicaps et des points.
La construction des positions (Baby Yolah, `handicap_position`) est vérifiée contre
l'application par le test différentiel de la section 5.

Les autres modes de l'application (pouvoirs, Exploit), s'ils passent un jour en ligne,
suivent le même chemin : un champ du réglage, sa validation, ses règles en Go et leur
test différentiel.

### 18.2 Où se joue chaque mode

| Mode | File d'attente | Défi | Classé |
|---|---|---|---|
| Normal | oui (5+3) | oui | oui (file) ; non ou au choix (défi) |
| Baby Yolah | plus tard, file à part | oui | plus tard, classement à part |
| Handicaps | non | oui | non au début ; plus tard peut-être, avec une espérance de score corrigée par le handicap (l'application en a déjà une estimation pour ses IA) |
| Deck builder | plus tard, par budget | oui | plus tard, classement à part |

Un **défi** vise un pseudo ou crée un lien à partager ; il expire après quelques
minutes ; une seule partie en cours par compte reste la règle.

### 18.3 Le deck builder (prévu, ouvert plus tard)
Le serveur arbitre s'y prête bien : il connaît les deux mains, **n'envoie à chaque
joueur que la sienne** et le nombre de cartes adverses, et ne révèle une carte que quand
elle est jouée. Ce qu'il faut, et que la conception prévoit dès maintenant :
- dans le réglage, `decks` : la liste de cartes de chaque camp et le budget ; le serveur
  vérifie le budget avec la **table des prix versionnée** (`card_set_version`), qui
  vient de la campagne de calibration (`tmp/deck/`) ;
- dans le protocole, l'**action** générale (`act`) plutôt qu'un simple coup : une
  glissade, ou une carte avec ses cases et sa glissade ;
- les règles des cartes en Go, vérifiées contre l'implémentation C++ de l'application
  par le même test différentiel que les règles (actions légales et états, à chaque
  demi-coup, sur des parties au hasard avec des mains au hasard) ;
- les paquets enregistrés par joueur (table `decks`) ;
- une file et un classement par budget.

Les cartes à effets durables (Embargo, Cadrans, Roi…) ajoutent à l'état de la partie ;
l'état est un JSON versionné (Annexe A), le stockage ne change pas.

## 19. Les puzzles

### 19.1 Le principe
Les puzzles sont **résolus dans l'application**, contre l'IA locale qu'ils désignent
(le solveur exact, dev…) : le serveur n'a pas d'IA. Il **distribue** les puzzles et
**collecte** les résultats. L'application garde ses puzzles intégrés et ajoute ceux du
serveur ; elle les met en cache et les joue hors ligne.

Le format est **le fichier JSON de l'éditeur de l'application**, tel quel
(`app/assets/puzzles/<id>.json` : plateau, camp au trait, joueur, adversaire, but,
marge, cibles, thème, textes…). Un puzzle a un identifiant stable, des **versions**, un
statut (brouillon, publié, retiré) et peut appartenir à une **collection** ordonnée
(une série comme « pascal », un niveau).

### 19.2 Déposer un puzzle
Deux chemins, la même API d'administration (`PUT /admin/puzzles/{id}`, puis
`publish`) :
1. **depuis l'éditeur de l'application** : un bouton « Publier sur le serveur », visible
   seulement d'un compte administrateur ;
2. **en ligne de commande**, pour les lots : `yolahctl puzzles push fichiers.json…`
   (`--collection pascal`, `--publish`), avec un jeton d'administration personnel.

Le serveur **valide** chaque dépôt : taille, schéma, bornes (les constantes de
l'éditeur : points, marge, cibles…), plateau légal (pièces, trous, camp au trait),
références à des thèmes et images **qui existent dans l'application** (d'où la
`min_app_version` du puzzle). Le **verdict de « Vérifier »** (faisable, coups clés)
est calculé par l'éditeur, qui a le solveur exact ; il est **obligatoire** pour publier
et enregistré avec le puzzle. (Un vérificateur sur une machine à part, comme
`--verify-puzzle` de l'application, pourra le recalculer plus tard.)

Publier, corriger (nouvelle version) ou retirer un puzzle est immédiat, sans
livraison du serveur. Toute action d'administration va dans `moderation_log`. Le compte
administrateur exige une 2FA (TOTP), seul compte qui en a besoin.

### 19.3 Le catalogue
`GET /puzzles?since=<curseur>` renvoie les puzzles publiés, modifiés ou retirés depuis
le curseur, et le nouveau curseur (une séquence incrémentée à chaque changement) ;
`ETag` et cache HTTP. L'application ne télécharge que ce qui a changé, et ignore les
puzzles dont la `min_app_version` dépasse la sienne. À grande échelle, le catalogue,
public et rarement modifié, se sert depuis un CDN.

### 19.4 Les résultats
Une tentative envoie le puzzle, sa version, les coups joués, réussi ou non, la durée.
Le serveur **rejoue les coups avec `rules`** et vérifie qu'ils sont légaux et que le but
est atteint (`valid`) ; il ne peut pas vérifier que les coups de l'adversaire sont ceux
de l'IA locale. Les résultats servent donc d'abord aux **statistiques** (taux de
réussite, difficulté réelle d'un puzzle, ordre des collections) et à la progression du
joueur, **pas à un classement compétitif** ; un classement des puzzles (comme lichess)
viendra seulement si l'on accepte cette limite. Limite de débit : 60 tentatives par
heure et par compte.

## 20. L'application mobile (version 2)

Mise de côté jusqu'après le premier déploiement : ces pistes seront reprises et
étudiées à ce moment-là. Rien de la première version n'en dépend, sinon ce qui est déjà
prévu pour toutes les plateformes (champ `platform`, versions minimales, suppression du
compte).

### 20.1 Le but et le contenu
L'application mobile sert à **jouer sur le serveur** (file, défis, tous les modes de la
section 18) et aux **puzzles** ; ce n'est pas le laboratoire d'IA de l'application de
bureau. Même code C++/SDL3 (SDL3 vise Android et iOS), construit avec un **profil
mobile** (option CMake `YOLAH_MOBILE`) :

| Embarqué | Pas embarqué |
|---|---|
| le moteur et les règles ; le client réseau | libtorch, les joueurs ResNet (MCTS ResNet, ResNet intuitif, AlphaZero) |
| **le joueur dev** (minimax NNUE, réseau quantifié de ~5 Mo), sur un ou deux threads, avec des niveaux de force par budget de nœuds : jouer hors ligne, et adversaire des puzzles | la stratégie parfaite de Baby Yolah (« Joueur parfait ») et ses tables |
| **le solveur exact** de fin de partie (du code seul, sans données), adversaire des puzzles qui le désignent (vitesse à mesurer sur téléphone) | les autres IA du roster, l'éditeur de puzzles, les outils d'analyse et les visualisations de réseaux |

Sur mobile, **seuls les puzzles dont l'adversaire est dev ou le solveur exact** sont
proposés ; les autres sont masqués. Le champ `opponent` du fichier de l'éditeur suffit :
l'application mobile filtre le catalogue (section 19.3).

### 20.2 Ce qu'il faut adapter dans l'application
- **Interface tactile** : l'interface actuelle suppose une souris ; les descriptions au
  survol n'existent pas au doigt (appui long à la place), cibles plus grandes, format
  portrait, zones sûres (encoche, barre de gestes), textes lisibles sur petit écran.
  C'est le gros du travail.
- **Poids des ressources** : 354 Mo aujourd'hui (illustrations 236 Mo, cartes 105 Mo).
  Version mobile : images réduites à la taille d'affichage et compressées, seulement
  les thèmes utiles ; objectif sous 150 Mo pour le premier téléchargement, le reste
  téléchargé à la demande (packs de ressources des boutiques, ou depuis le serveur et
  son CDN).
- **Cycle de vie** : une application en arrière-plan perd sa connexion (iOS la
  suspend en quelques secondes, Android en mode économie d'énergie). La pendule
  continue (section 8.4) : l'application prévient avant de quitter une partie en cours,
  et se reconnecte dès son retour au premier plan (`SDL_EVENT_WILL_ENTER_FOREGROUND`).
- **Jeton** dans le trousseau du système : Keychain (iOS,
  `kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`), Android Keystore (et
  `allowBackup` désactivé pour ce fichier).
- **TLS** : vérification stricte avec le magasin de certificats du système ou un
  bundle Mozilla embarqué et à jour ; le test de refus d'un certificat invalide
  (section 10.2) tourne aussi sur les deux systèmes. Pas d'épinglage de certificat
  (le renouvellement de Let's Encrypt le casserait).

### 20.3 Ce que le mobile demande au serveur
- **Plusieurs versions en circulation** : les boutiques retardent les mises à jour ;
  le serveur accepte le protocole courant et le précédent (section 7.2), et `GET
  /status` donne une version minimale **par plateforme** pour demander une mise à jour
  sans couper les autres.
- **Notifications** (plus tard : défi reçu, adversaire trouvé, et le jeu par
  correspondance s'il vient) : un module `push` du serveur, qui écrit directement à
  FCM (Android) et APNs (iOS), et une table des jetons d'appareil ; aucune donnée
  personnelle dans le texte des notifications. Pas nécessaire pour jouer en file.
- **Suppression du compte** : dans l'application (Apple, Google), et une **page web**
  publique (Google) — déjà prévues (section 10.7).
- Boutiques : étiquettes de confidentialité (Apple), formulaire Data Safety (Google),
  classification d'âge (basse : ni discussion, ni achat, ni publicité).

### 20.4 Construire et publier
- **Android d'abord** : se construit sous Linux (NDK), se teste en dehors de la boutique
  (APK envoyé aux testeurs), puis test fermé sur Google Play.
- **iOS ensuite** : la construction et la signature demandent macOS ; une machine
  macOS de GitHub Actions s'en charge (pas besoin d'un Mac à soi), avec envoi sur
  TestFlight pour les tests.
- Les deux dans l'intégration continue : construction à chaque push, publication sur
  validation manuelle ; clés de signature dans les secrets de l'environnement protégé.

## Annexe A. Schéma SQL de départ

Esquisse (Astra, complétée), non exécutée : à intégrer avec goose et à tester. Durées
en millisecondes, instants en UTC.

```sql
CREATE TABLE users (
  id uuid PRIMARY KEY,
  handle text,                      -- NULL une fois le compte anonymisé
  handle_canonical text,
  email text, password_hash text,   -- PHC argon2id
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','flagged','restricted','banned')),
  status_reason text, status_updated_at timestamptz,
  verified_at timestamptz, deleted_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (handle IS NULL OR handle ~ '^[A-Za-z0-9_-]{3,20}$'),
  CHECK (deleted_at IS NOT NULL OR (handle IS NOT NULL AND email IS NOT NULL AND password_hash IS NOT NULL))
);
CREATE UNIQUE INDEX users_handle ON users(handle_canonical);
CREATE UNIQUE INDEX users_email ON users(lower(email));

CREATE TABLE sessions (
  id uuid PRIMARY KEY, token_hash bytea UNIQUE NOT NULL,
  user_id uuid NOT NULL REFERENCES users, client_type text NOT NULL DEFAULT 'app',
  device text, created_at timestamptz NOT NULL DEFAULT now(),
  last_used_at timestamptz NOT NULL DEFAULT now(),
  expires_at timestamptz NOT NULL,  -- 180 jours au plus après la création
  revoked_at timestamptz
);
CREATE INDEX sessions_user ON sessions(user_id);

CREATE TABLE account_tokens (
  token_hash bytea PRIMARY KEY, user_id uuid NOT NULL REFERENCES users,
  purpose text NOT NULL CHECK (purpose IN ('verify','reset','email_change')),
  expires_at timestamptz NOT NULL, consumed_at timestamptz
);

CREATE TABLE games (
  id uuid PRIMARY KEY, variant text NOT NULL, rules_version integer NOT NULL,
  rated boolean NOT NULL, pool text NOT NULL,
  base_ms bigint NOT NULL CHECK (base_ms > 0), inc_ms bigint NOT NULL CHECK (inc_ms >= 0),
  status text NOT NULL CHECK (status IN ('waiting','active','paused','finished','aborted')),
  rev bigint NOT NULL DEFAULT 0, ply integer NOT NULL DEFAULT 0,
  setup jsonb NOT NULL,                                    -- le réglage (section 18)
  initial_state jsonb NOT NULL, state jsonb NOT NULL,     -- bitboards en hexadécimal
  black_ms bigint NOT NULL, white_ms bigint NOT NULL,
  running_side smallint CHECK (running_side IN (0,1)),
  clock_at timestamptz,                                    -- dernier point d'horloge sûr
  owner_id uuid, epoch bigint NOT NULL DEFAULT 1, lease_until timestamptz,
  app_versions jsonb, disconnects jsonb, avg_rtt_ms jsonb, -- anti-triche, par camp
  created_at timestamptz NOT NULL DEFAULT now(), finished_at timestamptz,
  result text CHECK (result IN ('black','white','draw','void')), reason text,
  CHECK ((status = 'active') = (running_side IS NOT NULL)),
  CHECK ((status IN ('finished','aborted')) = (finished_at IS NOT NULL)),
  CHECK ((finished_at IS NOT NULL) = (result IS NOT NULL))
);
CREATE INDEX games_resume ON games(status, lease_until) WHERE finished_at IS NULL;

CREATE TABLE seats (
  game_id uuid REFERENCES games, side smallint CHECK (side IN (0,1)),
  user_id uuid NOT NULL REFERENCES users, seated_at timestamptz NOT NULL DEFAULT now(),
  released_at timestamptz, PRIMARY KEY (game_id, side), UNIQUE (game_id, user_id)
);
CREATE UNIQUE INDEX one_live_game ON seats(user_id) WHERE released_at IS NULL;
CREATE INDEX seats_history ON seats(user_id, seated_at DESC, game_id DESC);

CREATE TABLE seeks (
  user_id uuid PRIMARY KEY REFERENCES users, ticket uuid UNIQUE NOT NULL,
  pool text NOT NULL, queued_at timestamptz NOT NULL DEFAULT now(),
  expires_at timestamptz NOT NULL
);
CREATE INDEX seeks_order ON seeks(pool, queued_at);

CREATE TABLE game_events (
  game_id uuid REFERENCES games, rev bigint CHECK (rev > 0),
  kind text NOT NULL CHECK (kind IN ('start','move','pass','pause','resume','end')),
  ply integer NOT NULL, side smallint CHECK (side IN (0,1)), payload jsonb NOT NULL,
  black_ms bigint NOT NULL, white_ms bigint NOT NULL,
  think_ms bigint,                  -- mesuré par le serveur
  credit_ms bigint NOT NULL DEFAULT 0,
  recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  PRIMARY KEY (game_id, rev)
);
CREATE UNIQUE INDEX game_one_ply ON game_events(game_id, ply) WHERE kind IN ('move','pass');
CREATE UNIQUE INDEX game_one_end ON game_events(game_id) WHERE kind = 'end';

CREATE TABLE command_receipts (
  game_id uuid, user_id uuid, command_id uuid, request_hash bytea NOT NULL,
  last_rev bigint NOT NULL, reply jsonb NOT NULL,
  PRIMARY KEY (game_id, user_id, command_id),
  FOREIGN KEY (game_id, user_id) REFERENCES seats(game_id, user_id)
);

CREATE TABLE ratings (
  user_id uuid REFERENCES users, pool text, mu double precision NOT NULL,
  rd double precision NOT NULL CHECK (rd > 0), volatility double precision NOT NULL CHECK (volatility > 0),
  last_rated_at timestamptz, PRIMARY KEY (user_id, pool)
);
CREATE TABLE rating_changes (
  game_id uuid, user_id uuid, pool text NOT NULL, algorithm text NOT NULL,
  before_rating jsonb NOT NULL, after_rating jsonb NOT NULL,
  PRIMARY KEY (game_id, user_id),
  FOREIGN KEY (game_id, user_id) REFERENCES seats(game_id, user_id)
);

CREATE TABLE puzzles (
  id text PRIMARY KEY,                -- l'identifiant de l'éditeur (pascal_12)
  version integer NOT NULL, status text NOT NULL CHECK (status IN ('draft','published','retired')),
  collection text, position_in_collection integer,
  content jsonb NOT NULL,             -- le fichier de l'éditeur, tel quel
  content_hash bytea NOT NULL, verdict jsonb NOT NULL,   -- le verdict de « Vérifier »
  min_app_version text NOT NULL, rules_version integer NOT NULL,
  published_at timestamptz, updated_at timestamptz NOT NULL DEFAULT now(),
  change_seq bigint NOT NULL          -- curseur du catalogue (séquence)
);
CREATE INDEX puzzles_changes ON puzzles(change_seq);
CREATE TABLE puzzle_versions (        -- l'historique de chaque puzzle
  id text REFERENCES puzzles, version integer, content jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (id, version)
);
CREATE TABLE puzzle_attempts (
  puzzle_id text, puzzle_version integer, user_id uuid REFERENCES users,
  solved boolean NOT NULL, moves jsonb NOT NULL, duration_ms bigint, valid boolean,
  created_at timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (puzzle_id, puzzle_version) REFERENCES puzzle_versions(id, version)
);
CREATE INDEX puzzle_attempts_user ON puzzle_attempts(user_id, created_at DESC);

CREATE TABLE decks (                  -- deck builder (plus tard) : les paquets enregistrés
  id uuid PRIMARY KEY, user_id uuid NOT NULL REFERENCES users, name text NOT NULL,
  card_set_version integer NOT NULL, cards integer[] NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE push_tokens (            -- application mobile (plus tard) : notifications
  session_id uuid PRIMARY KEY REFERENCES sessions, platform text NOT NULL CHECK (platform IN ('android','ios')),
  token text NOT NULL, updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE reports (
  id uuid PRIMARY KEY, reporter_id uuid NOT NULL REFERENCES users,
  target_id uuid NOT NULL REFERENCES users, game_id uuid REFERENCES games,
  reason text NOT NULL CHECK (reason IN ('cheating','offensive_name','abuse','other')),
  created_at timestamptz NOT NULL DEFAULT now(), handled_at timestamptz
);
CREATE TABLE moderation_log (
  id bigserial PRIMARY KEY, target_id uuid NOT NULL REFERENCES users,
  action text NOT NULL, reason text, by_admin uuid REFERENCES users,
  created_at timestamptz NOT NULL DEFAULT now()
);
```

## Annexe B. Ce que les relectures ont changé

| Sujet | Version 1 | Version 2 |
|---|---|---|
| Pendules | compensation fondée sur le temps déclaré par le client | aucun temps déclaré ; pas de compensation au lancement ; plus tard un crédit borné par l'aller-retour mesuré |
| Persistance | enregistrer chaque coup ; Redis possible | une transaction par commande (événements, état, reçu, résultat, classement), `ack` après COMMIT, commandes idempotentes |
| Plusieurs machines | « remplacer le bus en mémoire par NATS » | contrats `Router` / `Store` / `Notifier`, propriété attribuée en base avec bail et génération |
| Incidents | un seul cas « redémarrage » | déconnexion, arrêt planifié (pendules figées), panne (dernier point d'horloge sûr) |
| Migrations | au démarrage | une fois, par le déploiement, en deux temps |
| Préproduction | sur la machine de production possible | éphémère dans l'intégration continue |
| Sécurité | — | Docker contourne ufw, sémaphore argon2id, jetons tous hachés, révocation, énumération, `X-Forwarded-For`, TLS client testé, sauvegardes sans droit d'effacer, pipeline verrouillé |
| Mots de passe | 10 caractères | 15 (NIST) |
| Identifiants | 8 caractères base62 | UUID v4 |
| Capacités et coûts | paliers chiffrés | protocole d'essai de charge ; coûts à confirmer |
| Déménagement | « moins d'une heure » | écritures fermées avant la bascule, durée mesurée |
| Questions ouvertes | 9 | tranchées (section 2) |
| Âge minimal | 15 ans | aucun (pas de discussion, base contractuelle) ; 13 ans si distribution aux États-Unis |
