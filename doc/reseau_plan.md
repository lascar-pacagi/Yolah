# Yolah en réseau : plan retenu (9 décembre 2026)

Synthèse des propositions de Claude, Gemini et GPT. Base commune : **WebRTC via libdatachannel comme transport unique**, et un protocole de partie validé chez chaque joueur. De Gemini : les codes d'invitation compacts, la sécurité des pièces jointes, le tirage engagé puis révélé pour les pouvoirs. De GPT : l'ordre de travail, la reprise avec journal et accusés de réception, un protocole d'IA séparé du protocole de partie.

## 1. Connexion : un seul transport, trois façons de se trouver

| Mode | Pour qui | V1 ? |
|---|---|---|
| **Local découvert** (mDNS : l'hôte s'annonce, l'invité clique « Rejoindre ») | même maison, même Wi-Fi | oui |
| **Invitation manuelle** : code `YOLAH1-O-…` puis `YOLAH1-A-…` (Copier/Coller, ou fichier) | Internet, sans aucun serveur à nous | oui |
| **Lien en un clic** via un service de rendez-vous | Internet, confort maximal | plus tard, en option |

- **Pas de chiffrement séparé (Noise) pour le local** : libdatachannel fonctionne aussi en local. Le même transport chiffré partout évite une deuxième pile à écrire, tester et sécuriser.
- **Code compact d'environ 140 caractères** : identifiant et mot de passe de session, empreinte DTLS (32 octets) et 2 à 4 candidats ICE, sérialisés en binaire puis en Base64url. Attendre la fin de la collecte des candidats avant de fabriquer le code.
- **Le service de rendez-vous contredit le « sans serveur »**, d'où son report. Le jour où on le veut : passer par des relais publics existants avec des messages chiffrés, sans rien héberger nous-mêmes.
- **STUN** : un service public gratuit et sans état, réglable, utilisé par défaut.
- **TURN** : un champ dans les réglages dès la V1, mais vide. Pas de relais fourni par nous, puisqu'il coûte de l'argent et sert de serveur. Il ne sert que pour les réseaux d'entreprise et certains réseaux mobiles.
- **L'état réel toujours affiché** : « En attente », « Connexion directe », « Via relais », « Échec : il faudrait un relais ».

## 2. Sécurité : simple et vraie

- **Chiffrement DTLS imposé par WebRTC.** L'empreinte du certificat voyage dans le code : reçu par un canal de confiance, il authentifie le pair.
- **V1 : un code de vérification à l'écran** (SAS), dérivé des deux empreintes : 4 mots ou 6 chiffres, à comparer à voix haute. Il couvre aussi le mode local, où l'annonce sur le réseau ne prouve rien.
- **Plus tard :**
  - un carnet d'amis (TOFU : on retient la clé, alerte si elle change) ;
  - une reprise liée au pair déjà vérifié ;
  - un code court protégé par un échange de clé à mot de passe (PAKE), seulement avec le rendez-vous.
- **Transparence** : signaler une fois que la connexion directe révèle l'adresse réseau à l'autre joueur.

## 3. Chat et fichiers : un périmètre réduit

- **V1** : chat texte (affiché en texte brut), envoi de puzzles Yolah (format d'export existant, bouton « Importer » via `puzzle_import`), images PNG et JPEG.
- **V1.1** : sons courts en WAV ou OGG, jamais joués automatiquement, avec une durée maximale et un limiteur de volume.
- **Pas prévu** : fichiers quelconques, messages vocaux, Opus.

Règles des pièces jointes :
- **Rien n'est décodé ni écrit avant acceptation** : on reçoit d'abord une offre avec le nom, le type, la taille et une empreinte SHA-256.
- **Limites par type** : texte 4 Ko, image 5 Mo, son 5 Mo, puzzle 10 Mo.
- **Images contrôlées avant décodage** : signature du format, liste blanche, dimensions lues d'abord, 4096×4096 au maximum.
- **Toute image envoyée ou reçue est réencodée en PNG** par notre décodeur. Ça supprime les métadonnées EXIF (dont la position GPS) et neutralise un fichier piégé, plus simplement qu'un processus isolé.
- **Enregistrement uniquement sur choix explicite** : nom nettoyé, jamais dans `assets/`, aucune ouverture automatique.
- **Trois canaux** : `game.v1`, `chat.v1`, `files.v1`. Les fichiers partent en morceaux de 16 Kio, avec un frein quand le tampon d'envoi se remplit : un gros envoi ne ralentit jamais les coups.

## 4. Synchronisation de la partie

- **Un journal d'événements ordonné par l'hôte**, validé par chaque client (camp au trait, légalité du coup, passes forcées).
- **Messages** :
  - `hello` : version, capacités ;
  - `start` : identifiant de partie, version des règles, couleurs, position initiale, variante ;
  - `move` : identifiant de commande, dernier événement connu, origine, destination, empreinte de la position attendue ;
  - la passe est un événement explicite.
- **Empreinte de position définie octet par octet** : les 4 bitboards, les 2 scores, le trait et la variante, puis un SHA-256 tronqué.
- **Accusés de réception** : un coup reçu deux fois n'est appliqué qu'une fois.
- **Reprise sur le dernier événement commun.** Si les historiques divergent, on affiche une désynchronisation et on n'accepte plus de coups. Un instantané reçu seul n'écrase jamais la partie locale.
- **Retour arrière** avec l'accord des deux joueurs : un événement de plus dans le journal, numérotation monotone.
- **Test obligatoire** : une coupure après l'application d'un coup chez l'hôte et avant son accusé chez l'invité. Le coup doit n'apparaître qu'une fois.
- **Variantes** :
  - V1 : le 8×8, puis Baby Yolah 6×6 (`start` porte la position et la variante) ;
  - puzzles à deux ensuite (cibles et pièces clés dans `start`, `KeyState` existe déjà) ;
  - pouvoirs en V2, avec un tirage engagé puis révélé (commit-reveal, chacun engage une valeur secrète) pour l'aléa du Tremblement de terre ;
  - pendule : cadence amicale, l'hôte arbitre du temps ; pas en V1.

## 5. IA extérieures

- **Protocole moteur distinct**, en JSON Lines sur stdin/stdout :
  - `hello` ;
  - `position` : variante, plateau, trait, état des cibles ou pièces clés ;
  - `go` : le temps ;
  - `stop` ;
  - `bestmove` : avec un identifiant de recherche, pour ignorer une réponse tardive ;
  - `quit` ;
  - stderr est réservé aux diagnostics.
- **Une IA extérieure est un joueur comme les autres** dans le catalogue (`ai_roster`) : partie, puzzle, tournoi. Seul un exécutable choisi par l'utilisateur est lancé.
- **Une IA distante passe par un petit adaptateur** qui parle le protocole de partie, sans accès au chat ni aux fichiers.
- **Le serveur WebSocket existant** (`server/server.py`, `player/client_player.cpp`) reste pour les tournois, comme référence.

## Ordre de réalisation

1. **Protocole moteur et IA extérieure** : aucun réseau, et ça fige la représentation des positions et des coups que le réseau réutilisera. Quelques jours.
2. **Module réseau à part** (`app/net/`, libdatachannel) et **jeu en local de bout en bout** : découverte, code de vérification, partie 8×8 et 6×6, chat texte, reprise après coupure. Les fonctions de rappel réseau remplissent une file bornée, que la boucle SDL vide à chaque image ; une génération de session permet d'ignorer les rappels tardifs.
3. **Internet par invitation manuelle**, avec STUN et le champ TURN. Tests sur deux vraies connexions, dont une en partage 4G, et sur un réseau qui bloque l'UDP.
4. **Pièces jointes** : puzzles et images, puis les sons.
5. **Plus tard, si le besoin se confirme** : le lien en un clic, les amis de confiance, les pouvoirs, la pendule.

Coût à valider tôt : libdatachannel (avec OpenSSL ou mbedTLS) à compiler pour Linux, Windows et macOS.
