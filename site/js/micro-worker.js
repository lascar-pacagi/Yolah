// The opponent of the boards (player/micro_player.cpp, made into micro.mjs and micro.wasm by
// site/micro/build.sh), away from the page, which stays fluid while it thinks.
// Asked { id, moves: [[from, to], ...], ms, depth }, answers { id, move: [from, to] },
// or { id, move: null } if the program cannot be loaded.
import load from './micro.mjs';
const ready = load().catch(() => null);
onmessage = async ({ data: { id, moves, ms, depth } }) => {
  const m = await ready;
  if (!m) return postMessage({ id, move: null });
  m._start();
  for (const [from, to] of moves) m._play(from, to);
  const best = m._think(ms, depth);
  postMessage({ id, move: [best & 63, best >> 6] });
};
