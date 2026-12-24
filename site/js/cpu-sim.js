// A small out-of-order processor (Tomasulo's algorithm, with a reorder buffer) that runs a few RISC-V instructions.
// simulate() returns the state of every part of the machine at each cycle; js/cpu.js shows it.

export const SIZE = { width: 2, queue: 4, rob: 12, rs: 8, alu: 2, line: 8, hit: 2, miss: 10 };

// The program: t[0] + t[1] + t[2] + t[3], written after the array, then the mean.
export const CODE = 0x1000, DATA = 0x2000, END = 0x2010, RESULT = 0x2020;
export const PROGRAM = [
  { op: 'addi', rd: 5, rs1: 0, imm: 0 },
  { op: 'lw', rd: 6, rs1: 10, imm: 0 },
  { op: 'add', rd: 5, rs1: 5, rs2: 6 },
  { op: 'addi', rd: 10, rs1: 10, imm: 4 },
  { op: 'bne', rs1: 10, rs2: 11, imm: -12 },
  { op: 'sw', rs1: 12, rs2: 5, imm: 0 },
  { op: 'srai', rd: 7, rs1: 5, imm: 2 },
].map((x, i) => ({ ...x, pc: CODE + 4 * i }));
export const VALUES = [1000, 20, 300, 4];
export const at = pc => PROGRAM[(pc - CODE) / 4];
export const text = i => {
  const x = n => typeof n === 'number' ? `x${n}` : n;   // a renamed register comes with its name
  if (i.op === 'lw') return `lw ${x(i.rd)}, ${i.imm}(${x(i.rs1)})`;
  if (i.op === 'sw') return `sw ${x(i.rs2)}, ${i.imm}(${x(i.rs1)})`;
  if (i.op === 'bne') return `bne ${x(i.rs1)}, ${x(i.rs2)}, loop`;
  return `${i.op} ${x(i.rd)}, ${x(i.rs1)}, ${i.op === 'add' ? x(i.rs2) : i.imm}`;
};
// The 32 bits of an instruction (RV32I), as fields: [name, value, number of bits], from bit 31 down to bit 0.
export function fields(i) {
  const f = (name, v, n) => [name, v & (2 ** n - 1), n], imm = i.imm;
  if (i.op === 'add') return [f('funct7', 0, 7), f('rs2', i.rs2, 5), f('rs1', i.rs1, 5), f('funct3', 0, 3), f('rd', i.rd, 5), f('opcode', 0x33, 7)];
  if (i.op === 'addi') return [f('imm', imm, 12), f('rs1', i.rs1, 5), f('funct3', 0, 3), f('rd', i.rd, 5), f('opcode', 0x13, 7)];
  if (i.op === 'srai') return [f('funct7', 0x20, 7), f('shamt', imm, 5), f('rs1', i.rs1, 5), f('funct3', 5, 3), f('rd', i.rd, 5), f('opcode', 0x13, 7)];
  if (i.op === 'lw') return [f('imm', imm, 12), f('rs1', i.rs1, 5), f('funct3', 2, 3), f('rd', i.rd, 5), f('opcode', 0x03, 7)];
  if (i.op === 'sw') return [f('imm', imm >> 5, 7), f('rs2', i.rs2, 5), f('rs1', i.rs1, 5), f('funct3', 2, 3), f('imm', imm, 5), f('opcode', 0x23, 7)];
  return [f('imm', (imm >> 12 & 1) << 6 | (imm >> 5 & 63), 7), f('rs2', i.rs2, 5), f('rs1', i.rs1, 5), f('funct3', 1, 3), f('imm', (imm >> 1 & 15) << 1 | (imm >> 11 & 1), 5), f('opcode', 0x63, 7)];
}
export const encode = i => fields(i).reduce((w, [, v, n]) => w * 2 ** n + v, 0);
// The 4 bytes of a word, in the order of the addresses (little-endian).
export const bytes = w => [0, 8, 16, 24].map(s => w >>> s & 255);
export function memory() {
  const m = new Map();
  const word = (a, w) => bytes(w).forEach((b, k) => m.set(a + k, b));
  PROGRAM.forEach(i => word(i.pc, encode(i)));
  VALUES.forEach((v, k) => word(DATA + 4 * k, v));
  return m;
}
const lineOf = a => a - a % SIZE.line;

// options: ooo (out-of-order issue), predict (branch prediction), cache (data cache; without it, each access goes to the RAM),
// code (instruction cache; without it, the lines read are forgotten at each jump), miss (cycles to reach the RAM), after (a previous run, whose caches are found as it left them)
export function simulate({ ooo = true, predict = true, cache = true, code = true, miss = SIZE.miss, after = null } = {}) {
  const mem = memory(), read = a => [3, 2, 1, 0].reduce((w, k) => w * 256 + (mem.get(a + k) ?? 0), 0);
  const all = [], states = [];
  let regs = { 0: 0, 5: 0, 6: 0, 7: 0, 10: DATA, 11: END, 12: RESULT }, rat = {};
  let pc = CODE, queue = [], rob = [], rs = [], flying = [], buffer = [];
  const icache = [...(code && after?.states.at(-1).icache) || []], dcache = [...after?.states.at(-1).dcache ?? []], coming = new Map();   // the lines on their way: address -> cycle
  let codeComing = [], counter = 2, blocked = null, restart = 0;
  const n = { instructions: 0, branches: 0, branchMisses: 0, loads: 0, loadMisses: 0, pending: 0, pendingCycles: 0 };
  let finished = 0;
  const jump = to => { pc = to; if (!code) { icache.length = 0; codeComing = []; } };

  for (let c = 1; c < 2000; c++) {
    const events = [], tell = (kind, more = {}) => events.push({ kind, ...more });

    // the lines that arrive
    for (const [line, when] of coming) if (when === c) { coming.delete(line); dcache.push(line); tell('line', { line }); }
    for (const l of codeComing) if (l.ready === c) { icache.push(l.line); tell('codeLine', l); }
    codeComing = codeComing.filter(l => l.ready > c);

    // 1. the results: each unit announces (tag, value) to everybody
    const bus = [];
    let flush = null;
    for (const i of flying.filter(x => x.done === c).sort((a, b) => a.id - b.id)) {
      flying.splice(flying.indexOf(i), 1);
      i.ready = c;
      if (i.op === 'lw') i.value = read(i.address);
      if (i.rd) {
        const woken = [];
        for (const s of rs) for (const [q, v] of [['qj', 'vj'], ['qk', 'vk']]) if (s[q] === i.id) { s[q] = null; s[v] = i.value; woken.push(s.i); }
        bus.push({ i, woken });
        if (i.missed || i.merged) tell('data', { i, woken });
      }
      if (i.op === 'bne') {
        if (i.taken !== i.guess) flush ??= i;
        else tell('good', { i });
        if (blocked === i) { blocked = null; jump(i.next); restart = c; }
      }
    }
    if (flush) {
      const gone = all.filter(x => x.id > flush.id && !x.killed && !x.out);
      gone.forEach(x => { x.killed = c; });
      queue = []; rob = rob.filter(x => x.id <= flush.id); rs = rs.filter(s => s.i.id <= flush.id); flying = flying.filter(x => x.id <= flush.id);
      rat = {}; for (const x of rob) if (x.rd) rat[x.rd] = x.id;
      jump(flush.next); restart = c + 1;
      tell('flush', { i: flush, gone });
    }

    // 2. the exit, in the order of the program
    const out = [];
    while (out.length < SIZE.width && rob[0]?.ready < c) {
      const i = rob.shift();
      i.out = c; out.push(i); n.instructions++;
      if (i.rd) { regs = { ...regs, [i.rd]: i.value }; if (rat[i.rd] === i.id) { rat = { ...rat }; delete rat[i.rd]; } }
      if (i.op === 'lw') { n.loads++; if (i.missed) n.loadMisses++; }
      if (i.op === 'bne') { n.branches++; if (i.taken !== i.guess) n.branchMisses++; counter = Math.max(0, Math.min(3, counter + (i.taken ? 1 : -1))); }
      if (i.op === 'sw') { buffer.push({ i, address: i.address, value: i.value }); tell('store', { i }); }
    }
    if (out.length) tell('out', { list: out });
    // the oldest store goes to the data cache, once its line is there
    if (buffer.length && !out.some(i => i === buffer[0].i)) {
      const s = buffer[0], line = lineOf(s.address);
      if (!cache) s.written ??= c + miss;
      if (cache ? dcache.includes(line) : s.written === c) { bytes(s.value).forEach((b, k) => mem.set(s.address + k, b)); buffer.shift(); tell('written', { i: s.i, address: s.address, value: s.value }); finished = c; }
      else if (cache && !coming.has(line)) { coming.set(line, c + miss); tell('storeMiss', { i: s.i, line }); }
    }

    // 3. to the units: the oldest instructions whose data are ready
    const started = [];
    let alu = 0, load = 0;
    for (const s of [...rs].sort((a, b) => a.i.id - b.i.id)) {
      const { i } = s, isLoad = i.op === 'lw';
      const can = s.since < c && s.qj === null && s.qk === null && (isLoad ? load < 1 && !rob.some(x => x.op === 'sw' && x.id < i.id && !x.ready) : alu < SIZE.alu);
      if (!can) { if (ooo) continue; break; }
      isLoad ? load++ : alu++;
      rs.splice(rs.indexOf(s), 1);
      i.start = c; i.done = c + 1; started.push(i); flying.push(i);
      if (i.op === 'add') i.value = s.vj + s.vk;
      if (i.op === 'addi') i.value = s.vj + i.imm;
      if (i.op === 'srai') i.value = s.vj >> i.imm;
      if (i.op === 'bne') { i.taken = s.vj !== s.vk; i.next = i.taken ? i.pc + i.imm : i.pc + 4; }
      if (i.op === 'sw') { i.address = s.vj + i.imm; i.value = s.vk; }
      if (isLoad) {
        i.address = s.vj + i.imm;
        const line = lineOf(i.address);
        if (!cache) { i.done = c + miss; i.missed = true; }
        else if (dcache.includes(line)) { i.done = c + SIZE.hit; tell('hit', { i, line }); }
        else if (coming.has(line)) { i.done = Math.max(coming.get(line), c + SIZE.hit); i.merged = true; tell('merge', { i, line }); }
        else { i.done = c + miss; i.missed = true; coming.set(line, i.done); tell('miss', { i, line }); }
      }
      const passed = rs.map(x => x.i).filter(x => x.id < i.id);
      if (passed.length) tell('ahead', { i, passed });
      if (rob.some(x => x.op === 'bne' && x.id < i.id && !x.ready)) tell('speculative', { i });
    }

    // 4. renaming: a place in the reorder buffer, a reservation station
    const named = [];
    while (named.length < SIZE.width && queue[0]?.decoded < c) {
      if (rob.length === SIZE.rob) { tell('full', { i: queue[0] }); break; }
      if (rs.length === SIZE.rs) break;
      const i = queue.shift(), s = { i, since: c, vj: null, vk: null, qj: null, qk: null };
      const operand = (r, v, q) => {
        const p = r === undefined ? undefined : rob.find(x => x.id === rat[r]);
        if (r === undefined) return;
        if (!p) s[v] = regs[r]; else if (p.ready) s[v] = p.value; else s[q] = p.id;
      };
      i.from = [rat[i.rs1], rat[i.rs2]];   // the instructions that produce its operands; nothing: the value is in the register
      operand(i.rs1, 'vj', 'qj'); operand(i.rs2, 'vk', 'qk');
      if (i.rd) { if (rat[i.rd] !== undefined) tell('renamed', { i, before: all[rat[i.rd]] }); rat = { ...rat, [i.rd]: i.id }; }
      i.named = c; rob.push(i); rs.push(s); named.push(i);
    }

    // 5. decoding, 6. reading
    for (const i of queue) if (i.fetched === c - 1) i.decoded = c;
    const fetched = [];
    if (restart <= c && !blocked && at(pc)) {
      const line = lineOf(pc);
      if (!icache.includes(line)) {
        if (!codeComing.some(l => l.line === line)) {   // the line, and the following ones with it
          for (let k = 0; at(line + k * SIZE.line); k++) codeComing.push({ line: line + k * SIZE.line, ready: c + miss + k });
          tell('codeMiss', { line });
        }
      }
      else while (fetched.length < SIZE.width && queue.length < SIZE.queue && at(pc) && lineOf(pc) === line) {
        const i = { ...at(pc), id: all.length, fetched: c };
        all.push(i); queue.push(i); fetched.push(i);
        pc += 4;
        if (i.op === 'bne') {
          if (!predict) { blocked = i; i.guess = undefined; i.stalled = true; break; }
          i.guess = counter >= 2;
          tell('bet', { i });
          if (i.guess) { jump(i.pc + i.imm); break; }
        }
      }
    }

    const waiting = [...coming].filter(([line, when]) => when > c && all.some(i => i.missed && lineOf(i.address) === line)).map(([line]) => line);   // the lines that loads are waiting for
    if (rob.length || queue.length || out.length) { n.pending += waiting.length; if (waiting.length) n.pendingCycles++; }
    states.push({
      cycle: c, pc, fetched, queue: [...queue], rat: { ...rat }, regs: { ...regs }, rob: [...rob], rs: rs.map(s => ({ ...s })), flying: flying.map(i => ({ i, start: i.start, done: i.done })),
      started, bus, out, buffer: buffer.map(b => ({ ...b })), icache: [...icache], dcache: [...dcache], coming: new Map(coming), codeComing: [...codeComing], waiting, counter, events, n: { ...n },
      gone: flush ? all.filter(x => x.killed === c) : [],
    });
    if (!at(pc) && !queue.length && !rob.length && !buffer.length && !blocked) break;
  }
  for (const i of all) if (i.stalled) i.guess = i.taken;
  const last = Math.max(...all.map(i => i.out ?? 0));
  return { all, states, cycles: last, drained: finished, n: { ...n, branchMisses: predict ? n.branchMisses : 0, cycles: last }, regs, mem, read };
}
// Where the instruction i is at cycle c: '' (not there), L reading, D decoding, W waiting for its data, E computing, M memory, F finished, S exit, X cancelled.
export function stage(i, c) {
  if (c < i.fetched || c > (i.killed ?? i.out)) return '';
  if (c === i.killed) return 'X';
  if (c === i.out) return 'S';
  if (c === i.fetched) return 'L';
  if (i.named === undefined || c < i.named) return 'D';
  if (i.start === undefined || c < i.start) return 'W';
  if (c < i.done) return i.op === 'lw' ? 'M' : 'E';
  return 'F';
}
