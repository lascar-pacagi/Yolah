#!/usr/bin/env python3
"""build_deck_cards.py: doc/deck_cards.html, the 115 cards of the deck builder, each with an example
to follow and to play (page in French).

    python3 doc/build_deck_cards.py      (from the repository root; needs Pillow, and Emscripten in ~/emsdk)

One file with everything inside: the rules (doc/final_deck_cards.cpp compiled to WebAssembly with
doc/src/deck_cards/engine.cpp), the illustrations and texts of app/assets/cards, the prices of
tmp/deck/cluster/draft_prices.tsv, and the examples of doc/src/deck_cards/scenes.js. Run it again
after any change of these, then `node test/deck_cards_check.mjs`, which plays every example.
"""
import base64
import io
import json
from pathlib import Path

from PIL import Image

from wasm import compiled

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'doc/src/deck_cards'
CARDS = ROOT / 'app/assets/cards'
IMAGE_WIDTH = 360

CATEGORIES = [('deplacement', 'Déplacement'), ('blocage', 'Blocage'), ('trous', 'Trous'), ('pieces', 'Pièces'),
              ('duree', 'Effets durables'), ('temps', 'Temps'), ('objectifs', 'Objectifs'), ('contres', 'Contres')]
# The five cards without a "style" of their own in cartes.json.
OWN_STYLE = {'saut-libre': 'deplacement', 'meteores': 'trous', 'cage': 'blocage', 'annulation': 'contres', 'blindage': 'contres'}
# What tells apart the cards that have the same name.
LABELS = {
    20: '1 rebond', 21: '1 ou 2 rebonds', 22: 'à 1 case', 23: 'à 2 cases', 24: '1 point', 25: '2 points', 26: '1 tour', 27: '2 tours',
    29: '1 point', 30: 'sans point', 54: '1 point si impair', 55: '2 points',
    57: '2 points, 4 tours', 58: 'interdit, 4 tours', 59: 'tour perdu, 4 tours', 60: '2 points, 2 tours', 61: '2 points, 6 tours',
    62: 'adversaire, 3 tours', 63: 'adversaire, 3 tours', 64: 'les deux, 4 tours', 65: 'les deux, 4 tours', 66: 'adversaire, 3 tours',
    67: '2 cases', 68: '3 cases', 69: 'sans limite', 70: 'permanent', 71: 'à déclarer', 72: 'permanent', 73: 'à déclarer',
    74: 'permanent', 75: 'permanent', 76: 'à déclarer', 77: 'à déclarer',
    78: '1-2 libertés, 3 tours', 79: '1-2 libertés, 5 tours', 80: '3 libertés, 3 tours', 81: '3 libertés, 5 tours',
    82: '2 cases, 3 tours', 83: '2 cases, 5 tours', 84: '3 cases, 3 tours', 85: '3 cases, 5 tours',
    86: '2 pièces', 87: '3 pièces', 88: '4 pièces', 89: 'les deux, 3 tours', 90: 'les deux, 5 tours', 91: 'adversaire, 3 tours', 92: 'adversaire, 5 tours',
    93: 'carte déjà jouée', 94: 'carte en main', 95: 'point au propriétaire', 96: 'point au joueur', 103: 'tous les contres',
    104: 'contre Rappel', 105: 'contre Maçon', 106: 'contre Éboulement', 107: 'contre Ancrage', 108: 'contre Libération', 109: 'contre Sabotage',
    110: '2 ou 3 cases', 111: '2 à 4 cases',
}
# Families whose cards have different names.
KIN = {64: 'Tour', 65: 'Fou', 110: 'Rempart', 111: 'Rempart', 112: 'Bélier', 113: 'Bélier', **{i: 'Blindage' for i in range(103, 110)}}


def image(name):
    picture = Image.open(CARDS / 'encadrees' / f'{name}.png')
    picture = picture.resize((IMAGE_WIDTH, IMAGE_WIDTH * 3 // 2), Image.LANCZOS)
    out = io.BytesIO()
    picture.save(out, 'WEBP', quality=80, method=6)
    return 'data:image/webp;base64,' + base64.b64encode(out.getvalue()).decode()


def data():
    texts = json.loads((CARDS / 'cartes.json').read_text())
    styles = json.loads((CARDS / 'styles.json').read_text())
    prices = {}
    for line in (ROOT / 'tmp/deck/cluster/draft_prices.tsv').read_text().splitlines():
        number, price = line.split()
        prices[int(number)] = int(price)
    cards = []
    for key, c in texts.items():
        name = c['fr']['nom']
        cards.append({'id': c['id'], 'name': 'Blindage' if 103 <= c['id'] <= 109 else name, 'rule': ' '.join(c['fr']['regle']), 'cat': c.get('style') or OWN_STYLE[key],
                      'image': c['illustration'], 'price': prices.get(c['id']), 'label': LABELS.get(c['id']), 'kin': KIN.get(c['id'], name)})
    cards.sort(key=lambda c: c['id'])
    assert [c['id'] for c in cards] == list(range(1, 116))
    categories = [{'key': k, 'name': n, **styles[k]} for k, n in CATEGORIES]
    order = [k for k, _ in CATEGORIES]
    cards.sort(key=lambda c: (order.index(c['cat']), c['id']))     # the order of the gallery, and of the arrows
    images = {name: image(name) for name in sorted({c['image'] for c in cards})}
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(',', ':'))
    return f'const CATEGORIES={dump(categories)};\nconst CARDS={dump(cards)};\nconst IMAGES={dump(images)};'


def main():
    page = (SRC / 'page.html').read_text()
    parts = {'STYLE': (SRC / 'style.css').read_text(), 'ENGINE': compiled(SRC / 'engine.cpp', 'DeckEngine'), 'DATA': data(), 'SCENES': (SRC / 'scenes.js').read_text(),
             'GAME': (SRC / 'game.js').read_text(), 'BOARD': (SRC / 'board.js').read_text(), 'APP': (SRC / 'app.js').read_text()}
    for name, text in parts.items():
        assert '</script' not in text, name
        page = page.replace(f'@@{name}@@', text)
    out = ROOT / 'doc/deck_cards.html'
    out.write_text(page)
    print(f'{out.relative_to(ROOT)}: {out.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
