# doc/final_app — l'application Yolah, épurée et commentée

L'application (`app/yolah_app.cpp`, environ 17 100 lignes, un seul fichier
découpé en sections repérées par des balises `@@NOM`) est reprise ici section
par section, avec des commentaires en français qui expliquent **chaque**
choix : ce que fait le code, pourquoi il est écrit ainsi, et la technique de
programmation de jeux qu'il illustre. C'est un support d'apprentissage : on peut
lire les fichiers dans l'ordre, chacun s'appuie sur les précédents ; le dernier,
`08_outils.cpp`, se consulte à tout moment quand un nom est inconnu.

Le code est celui de l'application (mêmes noms, mêmes structures), sans ce qui
ne sert qu'aux tests (captures d'écran automatiques, clics scriptés, options de
la ligne de commande) ; quand un morceau est raccourci, un commentaire le dit.
Ces fichiers ne se compilent pas seuls : la référence reste `app/yolah_app.cpp`.

| Fichier | Section de l'app | Ce qu'on y apprend |
|---|---|---|
| `01_boucle.cpp` | `@@MAIN` | **la vue d'ensemble de l'application, avec des schémas (à lire en premier)**, puis `App`, la boucle de jeu SDL3 (démarrage, événements, une image, les couches) et la scène de la partie |
| `02_plateau.cpp` | `@@BOARD` | dessiner un plateau, saisir un coup, animer une pièce |
| `03_ia.cpp` | `@@AI` | une IA dans un fil, sans figer la fenêtre ; la réserve de joueurs |
| `04_pouvoirs.cpp` | `@@POWERS` | une règle qui change en cours de partie, des animations en séquence |
| `05_campagne.cpp` | `@@SCENE_CAMPAIGN` | progression, récompenses, sauvegarde |
| `06_effets.cpp` | `@@FX` | particules, effets différés, célébrations |
| `07_chargement.cpp` | `@@ART` | charger ce qui se voit, un peu en avance : files entre fils, budget par image, cache |
| `08_outils.cpp` | `@@UTIL`, `@@ENGINE`, `@@UI`… | les petites briques utilisées partout (point, rectangle, couleur, partie, bouton) : à consulter quand un nom est inconnu |

La documentation HTML de l'application (`doc/yolah_app.html`, en anglais)
présente les mêmes sujets de plus haut ; ces fichiers en sont le détail ligne
à ligne.
