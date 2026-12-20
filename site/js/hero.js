// The board of the home page, in 3D: the initial position, and the example game of the book.
import * as T from './vendor/three.min.js';
import { Yolah, BOOK_GAME, BLACK, WHITE } from './yolah.js';
import { t, points } from './lang.js';

const host = document.querySelector('[data-hero-board]');
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const X = sq => (sq & 7) - 3.5, Z = sq => 3.5 - (sq >> 3);
const TOP = 0.11;   // height of the top of the squares

function canvasTexture(size, draw) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  draw(c.getContext('2d'), size);
  const t = new T.CanvasTexture(c);
  t.colorSpace = T.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

// A slab of marble: a base colour, soft clouds and a few veins.
function marble(base, cloud, vein, seed) {
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  return canvasTexture(256, (g, n) => {
    g.fillStyle = base;
    g.fillRect(0, 0, n, n);
    for (let i = 0; i < 26; i++) {
      const x = rnd() * n, y = rnd() * n, r = 30 + rnd() * 80;
      const f = g.createRadialGradient(x, y, 0, x, y, r);
      f.addColorStop(0, cloud); f.addColorStop(1, 'transparent');
      g.globalAlpha = 0.25; g.fillStyle = f; g.fillRect(0, 0, n, n);
    }
    g.strokeStyle = vein;
    for (let i = 0; i < 5; i++) {
      let x = rnd() * n, y = rnd() * n, a = rnd() * 6.3;
      g.globalAlpha = 0.18 + rnd() * 0.35; g.lineWidth = 0.6 + rnd() * 1.6;
      g.beginPath(); g.moveTo(x, y);
      for (let k = 0; k < 22; k++) { a += (rnd() - 0.5) * 0.9; x += Math.cos(a) * 14; y += Math.sin(a) * 14; g.lineTo(x, y); }
      g.stroke();
    }
  });
}

function build() {
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  host.prepend(renderer.domElement);

  const scene = new T.Scene();
  scene.environment = new T.PMREMGenerator(renderer).fromScene(new T.RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.38;
  const camera = new T.PerspectiveCamera(33, 1, 0.1, 100);
  camera.position.set(-4.6, 9.6, 12.4);

  const sun = new T.DirectionalLight(0xfff0d8, 2.6);
  sun.position.set(-5, 9, 4);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -6, right: 6, top: 6, bottom: -6 });
  sun.shadow.radius = 5;
  sun.shadow.bias = -0.0004;
  const rim = new T.DirectionalLight(0x5aa9ff, 1.6);
  rim.position.set(6, 3, -8);
  scene.add(sun, rim);

  // The frame: dark metal, a golden edge, the void under the squares.
  const gold = new T.MeshPhysicalMaterial({ color: 0xd9a441, metalness: 1, roughness: 0.24 });
  const steel = new T.MeshPhysicalMaterial({ color: 0x10182a, metalness: 0.7, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.2 });
  const floor = new T.Mesh(new T.PlaneGeometry(8.2, 8.2), new T.MeshBasicMaterial({ color: 0x010206 }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.32;
  scene.add(floor);
  const bar = (w, h, d, x, y, z, m) => {
    const b = new T.Mesh(new T.RoundedBoxGeometry(w, h, d, 4, 0.05), m);
    b.position.set(x, y, z);
    b.castShadow = b.receiveShadow = true;
    scene.add(b);
  };
  for (const k of [-1, 1]) {
    bar(9.34, 0.56, 0.56, 0, -0.14, k * 4.39, steel); bar(0.56, 0.56, 9.34, k * 4.39, -0.14, 0, steel);
    bar(8.34, 0.1, 0.08, 0, 0.12, k * 4.12, gold); bar(0.08, 0.1, 8.34, k * 4.12, 0.12, 0, gold);
  }

  // The names of the files and ranks, on the frame.
  for (let i = 0; i < 8; i++)
    for (const [text, x, z] of [['abcdefgh'[i], i - 3.5, 4.39], [String(i + 1), -4.39, 3.5 - i]]) {
      const tag = new T.Mesh(new T.PlaneGeometry(0.34, 0.34), new T.MeshBasicMaterial({
        transparent: true, opacity: 0.75,
        map: canvasTexture(64, (g, n) => {
          g.fillStyle = '#e9c98a'; g.font = '700 44px Helvetica, Arial, sans-serif';
          g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, n / 2, n / 2 + 2);
        }) }));
      tag.rotation.x = -Math.PI / 2;
      tag.position.set(x, 0.145, z);
      scene.add(tag);
    }

  // The squares.
  const slab = new T.RoundedBoxGeometry(0.965, 0.22, 0.965, 3, 0.035);
  const lights = [3, 17, 29].map(k => marble('#d9dde6', '#ffffff', '#7f8aa3', k));
  const darks = [5, 23, 41].map(k => marble('#1b2c4d', '#35558c', '#86b4ff', k));
  const tiles = [];
  for (let sq = 0; sq < 64; sq++) {
    const light = ((sq & 7) + (sq >> 3)) % 2 === 1;
    const t = new T.Mesh(slab, new T.MeshPhysicalMaterial({
      map: (light ? lights : darks)[(sq * 7 + (sq >> 3)) % 3], roughness: 0.3, clearcoat: 0.8, clearcoatRoughness: 0.12 }));
    t.castShadow = t.receiveShadow = true;
    scene.add(t);
    t.position.set(X(sq), 0, Z(sq));
    tiles.push(t);
  }

  // A hole: its square, blackened.
  const burnt = new T.MeshStandardMaterial({ color: 0x030303, roughness: 1, envMapIntensity: 0 });
  const marbles = tiles.map(t => t.material);

  // The stones.
  const stone = new T.SphereGeometry(0.37, 48, 32);
  stone.scale(1, 0.46, 1);
  const black = new T.MeshPhysicalMaterial({ color: 0x07080b, roughness: 0.2, clearcoat: 1, clearcoatRoughness: 0.06 });
  const white = new T.MeshPhysicalMaterial({ color: 0xf6f1e6, roughness: 0.26, clearcoat: 1, clearcoatRoughness: 0.1 });

  const controls = new T.OrbitControls(camera, renderer.domElement);
  Object.assign(controls, { enableZoom: false, enablePan: false, enableDamping: true, minPolarAngle: 0.25, maxPolarAngle: 1.25 });
  controls.target.set(0.6, -1.3, 0.1);
  renderer.domElement.style.touchAction = 'pan-y';   // on a phone, a vertical swipe scrolls the page

  // ── The game ──
  const score = host.querySelector('[data-score]'), playButton = host.querySelector('[data-play]'), resetButton = host.querySelector('[data-reset]');
  let y, stones, ply = 0, playing = false, next = 0, flights = [], holes = [];
  function reset() {
    stones?.forEach(s => s && scene.remove(s));
    y = new Yolah();
    ply = 0; playing = false; flights = []; holes = [];
    stones = Array(64).fill(null);
    for (let sq = 0; sq < 64; sq++) {
      tiles[sq].material = marbles[sq];
      if (y.cells[sq] !== BLACK && y.cells[sq] !== WHITE) continue;
      const s = stones[sq] = new T.Mesh(stone, y.cells[sq] === BLACK ? black : white);
      s.position.set(X(sq), TOP + 0.17, Z(sq));
      s.castShadow = s.receiveShadow = true;
      scene.add(s);
    }
    label();
  }
  function label() {
    const end = ply === BOOK_GAME.length;
    score.textContent = ply === 0 ? t('Initial position', 'Position initiale')
      : points(y.score[BLACK], y.score[WHITE]) + (end ? t('. White wins.', '. Les Blancs gagnent.') : '');
    playButton.textContent = playing ? 'Pause' : end ? t('Watch again', 'Revoir') : ply ? t('Resume', 'Reprendre') : t('Watch a game', 'Voir une partie');
    resetButton.hidden = ply === 0;
  }
  function step(now) {
    const [from, to] = BOOK_GAME[ply++];
    y.play(from, to);
    const s = stones[from];
    stones[from] = null; stones[to] = s;
    flights.push({ s, from, to, t0: now, d: still ? 1 : 650 });
    holes.push({ sq: from, t0: now + (still ? 0 : 260) });   // blackened once the stone has left
    if (ply === BOOK_GAME.length) playing = false;
    label();
  }
  playButton.onclick = () => {
    if (ply === BOOK_GAME.length) reset();
    playing = !playing;
    next = 0;
    label();
  };
  resetButton.onclick = reset;

  function animate(now) {
    if (playing && now > next) { step(now); next = now + 1050; }
    flights = flights.filter(f => {
      const t = Math.min(1, (now - f.t0) / f.d), e = t * t * (3 - 2 * t);
      f.s.position.set(X(f.from) + (X(f.to) - X(f.from)) * e, TOP + 0.17 + Math.sin(Math.PI * e) * 0.35, Z(f.from) + (Z(f.to) - Z(f.from)) * e);
      return t < 1;
    });
    holes = holes.filter(h => {
      if (now < h.t0) return true;
      tiles[h.sq].material = burnt;
      return false;
    });
    controls.update();
    renderer.render(scene, camera);
  }

  function resize() {
    const w = renderer.domElement.clientWidth, h = renderer.domElement.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(renderer.domElement);
  resize();
  reset();
  // Nothing is drawn while the board is out of sight.
  new IntersectionObserver(([e]) => renderer.setAnimationLoop(e.isIntersecting ? animate : null)).observe(host);
  host.classList.add('ready');
}

try {
  build();
} catch (e) {   // no WebGL: the flat board
  console.warn(e);
  host.classList.add('flat', 'ready');
  const { flatHero } = await import('./boards.js');
  flatHero(host);
}
