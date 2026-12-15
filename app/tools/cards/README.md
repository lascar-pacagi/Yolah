# Card illustrations

The art of the 115 deck-builder cards (`tmp/deck`), in `app/assets/cards/`:
- `encadrees/<illustration>.png`, 1024 × 1536: the 106 distinct illustrations in their frame, with no name, cost or rule (the text is drawn by the app);
- `cartes.json`: for each card, its id (`deck.cpp`), its illustration, its category style, its cost (provisional until the campaign's prices) and its French and English name, category and rule (one to three lines);
- `styles.json`: the colour and SVG icon of each category.

## Rebuilding

The scripts run in a working folder that holds `cartes.json` and `styles.json`. They need Blender 4.3.2 (Cycles), Node.js 18+, ImageMagick 6, gdk-pixbuf-thumbnailer and the Lato font.

    "$BLENDER" -t 8 -b --factory-startup --python-exit-code 1 -P yolah.py -- 100              # originaux/ and scenes/
    "$BLENDER" -t 8 -b --factory-startup --python-exit-code 1 -P yolah.py -- 30 belier       # a quick test render in test/
    node cadre.js fr                                                                      # encadrees/, cadres/, maquettes/
    node cadre.js en                                                                      # en/maquettes/
    "$BLENDER" -b --factory-startup -P verifier_scenes.py                                 # checks camera, discs and arcs; writes mesures-scenes.json

The first argument after `--` is the render percentage; at 100, a list of illustration names can follow. `node cadre.js fr <key>` re-exports one card.

Then copy `encadrees/*.png`, `cartes.json` and `styles.json` back into `app/assets/cards/`.
