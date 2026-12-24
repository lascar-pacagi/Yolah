// "To go further" of section 2.4.3: what happens inside the processor. One can stop after each level, and open only some of the boxes.
// The states of the machine are computed by js/cpu-sim.js; nothing here is staged.
import { t } from './lang.js';
import { SIZE, CODE, DATA, RESULT, PROGRAM, at, text, fields, encode, bytes, memory, simulate, stage } from './cpu-sim.js';

const node = (tag, parent, content = '', cls = '') => {
  const e = document.createElement(tag);
  if (content !== '') e.textContent = content;
  if (cls) e.className = cls;
  parent?.append(e);
  return e;
};
// The text of the page; in French, no line break before : ; ? ! %
const T = (en, fr) => t(en, fr.replace(/ ([:;?!%»])/g, '\u00a0$1').replace(/« /g, '«\u00a0'));
function rich(parent, s) {   // `a`b`c`: b in code
  s.split('`').forEach((x, i) => { if (x) i % 2 ? node('code', parent, x) : parent.append(x); });
  return parent;
}
const say = (parent, en, fr, cls = '') => rich(node('p', parent, '', cls), T(en, fr));
const hex = (n, digits = 4) => '0x' + n.toString(16).padStart(digits, '0');
const byte = b => b.toString(16).padStart(2, '0');
const decimal = (x, digits = 2) => x.toLocaleString(t('en-US', 'fr-FR'), { minimumFractionDigits: digits, maximumFractionDigits: digits });
const isAddress = v => v >= CODE && v < 0x3000;
const show = v => v === null || v === undefined ? '' : isAddress(v) ? hex(v) : String(v);
const lines = (from, count) => [...Array(count).keys()].map(k => from + k * SIZE.line);
function table(parent, head) {
  const e = node('table', node('div', parent, '', 'cpu-scroll'));
  const tr = node('tr', node('thead', e));
  head.forEach(h => { node('th', tr, h).scope = 'col'; });
  const body = node('tbody', e);
  // rows: [class, cells], always the same number of them
  return rows => body.replaceChildren(...rows.map(([cls, ...cells]) => {
    const r = node('tr', null, '', cls);
    head.forEach((_, k) => rich(node('td', r), String(cells[k] ?? '') || '\u00a0'));
    return r;
  }));
}
const pad = (rows, n) => [...rows, ...Array(Math.max(0, n - rows.length)).fill([''])];
// A level: closed at first, built when it is opened.
function level(parent, en, fr, build) {
  const d = node('details', parent, '', 'cpu-level');
  node('summary', d, T(en, fr));
  d.addEventListener('toggle', () => { if (d.open && d.children.length === 1) build(node('div', d, '', 'cpu-inside')); });
  return d;
}

/* ---------- 1. The essential ---------- */
function essential(box) {
  const flow = node('div', box, '', 'cpu-flow');
  const card = (en, fr, text_en, text_fr, cls) => { const c = node('div', flow, '', 'cpu-card ' + cls); node('h5', c, T(en, fr)); say(c, text_en, text_fr); };
  card('1. Reading', '1. La lecture', 'The front-end reads the instructions in the order of the program and decodes them. At a branch, it does not wait: it bets on what comes next.',
    'Le front-end lit les instructions dans l’ordre du programme et les décode. À un branchement, il n’attend pas : il parie sur la suite.', 'front');
  card('2. Execution', '2. L’exécution', 'Each instruction leaves as soon as its data are ready, sometimes before older ones: this is out-of-order execution.',
    'Chaque instruction part dès que ses données sont prêtes, parfois avant de plus anciennes : c’est l’exécution dans le désordre.', 'engine');
  card('3. Exit', '3. La sortie', 'The results become final in the order of the program. If a bet was wrong, everything read after it is cancelled.',
    'Les résultats deviennent définitifs dans l’ordre du programme. Si un pari était mauvais, tout ce qui a été lu après est annulé.', 'exit');
  card('The memory', 'La mémoire', 'It holds the instructions and the data. It is slow, so the caches keep what was used recently close to the processor.',
    'Elle contient les instructions et les données. Elle est lente, donc les caches gardent près du processeur ce qui a servi récemment.', 'ram');
  say(box, 'Several instructions are thus in progress at the same time. The processor loses time for three main reasons:', 'Plusieurs instructions sont donc en cours en même temps. Le processeur perd du temps pour trois raisons principales :');
  const ul = node('ul', box);
  for (const [en, fr] of [
    ['a piece of data is not in the cache: we must wait for the memory (`L1-dcache-load-misses`, `LLC-load-misses`);', 'une donnée n’est pas dans le cache : il faut attendre la mémoire (`L1-dcache-load-misses`, `LLC-load-misses`) ;'],
    ['a bet on a branch was wrong: the work done since then is lost (`branch-misses`);', 'un pari sur un branchement était mauvais : le travail fait depuis est perdu (`branch-misses`) ;'],
    ['an instruction needs the result of another one: they cannot be executed at the same time.', 'une instruction a besoin du résultat d’une autre : elles ne peuvent pas s’exécuter en même temps.'],
  ]) rich(node('li', ul), T(en, fr));
  say(box, 'The IPC sums it all up: it is the number of instructions that exit per cycle, on average.', 'L’IPC résume le tout : c’est le nombre d’instructions qui sortent par cycle, en moyenne.');
}

/* ---------- 2. The program ---------- */
const MEANING = [
  ['x5 = 0: the sum', 'x5 = 0 : la somme'], ['loop: read an integer at the address x10', 'loop : lire un entier à l’adresse x10'], ['add it to the sum', 'l’ajouter à la somme'],
  ['go to the next integer, 4 bytes further', 'passer à l’entier suivant, 4 octets plus loin'], ['if this is not the end, back to loop', 'si ce n’est pas la fin, retour à loop'], ['write the sum in memory', 'écrire la somme en mémoire'], ['x7 = x5 / 4: the mean (shifting by 2 bits divides by 4)', 'x7 = x5 / 4 : la moyenne (décaler de 2 bits divise par 4)'],
];
function program(box) {
  say(box, 'We follow a tiny program that adds the four integers of an array, writes the sum in memory, then computes the mean:', 'Nous suivons un tout petit programme qui additionne les quatre entiers d’un tableau, écrit la somme en mémoire, puis calcule la moyenne :');
  node('code', node('pre', box, '', 'code'), 'int t[4] = {1000, 20, 300, 4};\nint sum = 0;\nfor (int i = 0; i < 4; i++) sum += t[i];\n*result = sum;\nint mean = sum >> 2;   // sum / 4');
  say(box, 'Here it is in RISC-V assembly, an instruction set that is simple and really used. An instruction names at most three registers: the one it writes, then those it reads. `add x5, x5, x6` means x5 = x5 + x6.',
    'Le voici en assembleur RISC-V, un jeu d’instructions simple et réellement utilisé. Une instruction nomme au plus trois registres : celui qu’elle écrit, puis ceux qu’elle lit. `add x5, x5, x6` signifie x5 = x5 + x6.');
  say(box, 'At the beginning, x10 holds the address of the array (`0x2000`), x11 the address of its end (`0x2010`), and x12 the address where to write the sum (`0x2020`).',
    'Au départ, x10 contient l’adresse du tableau (`0x2000`), x11 celle de sa fin (`0x2010`), et x12 celle où écrire la somme (`0x2020`).');
  table(box, [t('Address', 'Adresse'), 'Instruction', t('Role', 'Rôle')])(PROGRAM.map((i, k) => ['', '`' + hex(i.pc) + '`', '`' + text(i) + '`', T(...MEANING[k])]));
}

/* ---------- 3. The memory, byte by byte ---------- */
const FIELD = {
  opcode: ['the kind of instruction', 'le type d’instruction'], funct3: ['which instruction of this kind', 'laquelle, dans ce type'], funct7: ['which instruction of this kind', 'laquelle, dans ce type'],
  rd: ['the register written', 'le registre écrit'], rs1: ['first register read', 'premier registre lu'], rs2: ['second register read', 'second registre lu'], imm: ['a constant', 'une constante'], shamt: ['number of bits of the shift', 'nombre de bits du décalage'],
};
function memoryBytes(box) {
  say(box, 'The memory is a long row of bytes, and each byte has an address. An integer takes four bytes, and so does an instruction. Click a word to look at it.',
    'La mémoire est une longue suite d’octets, et chaque octet a une adresse. Un entier occupe quatre octets, une instruction aussi. Cliquez sur un mot pour le regarder.');
  const mem = memory(), dump = node('div', box, '', 'cpu-dump'), words = new Map();
  const zone = (en, fr, from, count) => {
    node('p', dump, T(en, fr), 'cpu-dump-title');
    for (const line of lines(from, count)) {
      const row = node('div', dump, '', 'cpu-dump-row');
      node('span', row, hex(line), 'address');
      for (const a of [line, line + 4].filter(a => mem.has(a))) {
        const b = node('button', row);
        b.type = 'button'; b.onclick = () => look(a);
        for (let k = 0; k < 4; k++) node('span', b, byte(mem.get(a + k)));
        words.set(a, b);
      }
    }
  };
  zone('The program', 'Le programme', CODE, 4);
  zone('The array t', 'Le tableau t', DATA, 2);
  const out = node('div', box, '', 'cpu-word');
  out.setAttribute('role', 'status');
  function look(a) {
    for (const [x, b] of words) b.setAttribute('aria-pressed', x === a);
    out.replaceChildren();
    const w = [3, 2, 1, 0].reduce((s, k) => s * 256 + mem.get(a + k), 0), order = [0, 1, 2, 3].map(k => mem.get(a + k));
    const big = [...order].reverse();
    const e = table(out, ['', ...order.map((_, k) => hex(a + k))]);
    e([['cur', T('little-endian (here)', 'petit-boutiste (ici)'), ...order.map(byte)], ['', T('big-endian', 'gros-boutiste'), ...big.map(byte)]]);
    say(out, `The word is \`${hex(w, 8)}\`. In little-endian order, the least significant byte, \`${byte(order[0])}\`, comes first in memory: the bytes read backwards. This is the order of x86, ARM and RISC-V machines in everyday use.`,
      `Le mot vaut \`${hex(w, 8)}\`. En petit-boutiste (little-endian), l’octet de poids faible, \`${byte(order[0])}\`, est le premier en mémoire : les octets se lisent à l’envers. C’est l’ordre des machines x86, ARM et RISC-V courantes.`);
    if (a >= DATA) return say(out, `As a decimal integer: ${w}.`, `En décimal, cet entier est ${w}.`);
    const i = at(a);
    const binary = w.toString(2).padStart(32, '0').match(/.{4}/g).join(' ');   // one group per hexadecimal digit
  say(out, `In binary, \`${hex(w, 8)}\` is \`${binary}\`: each hexadecimal digit gives four bits.`, `En binaire, \`${hex(w, 8)}\` s’écrit \`${binary}\` : chaque chiffre hexadécimal donne quatre bits.`);
  say(out, `These 32 bits, cut up by the decoder, give the instruction \`${text(i)}\`:`, `Ces 32 bits, découpés par le décodeur, donnent l’instruction \`${text(i)}\` :`);
    table(out, [t('Field', 'Champ'), 'Bits', t('Meaning', 'Signification')])(fields(i).map(([name, v, n]) => ['', name, '`' + v.toString(2).padStart(n, '0') + '`',
      T(...FIELD[name]) + (name.startsWith('r') ? ` (x${v})` : name === 'imm' && (i.op === 'addi' || i.op === 'lw') || name === 'shamt' ? ` (${v})` : name === 'imm' && i.op === 'bne' ? T(` (part of ${i.imm})`, ` (un morceau de ${i.imm})`) : '')]));
  }
  look(DATA);
}

/* ---------- 4. The execution of the program ---------- */
const run = simulate();
// The instructions are named after their turn of the loop: lw 2 is the lw of the second turn.
run.all.reduce((turn, i) => { if (i.op === 'lw') turn++; i.turn = i.op === 'sw' || i.op === 'srai' ? 0 : turn; return turn; }, 0);
const NAME = i => i.turn ? `${i.op} ${i.turn}` : i.op;
// The new name of each result: p1, p2, p3...
run.all.filter(i => i.rd && i.named).forEach((i, k) => { i.p = k + 1; });
const P = i => `p${i.p}`;
const names = list => list.map(NAME).join(', ');
const RUN = { L: 'read', D: 'read', W: 'wait', E: 'run', M: 'run', F: 'done', S: 'done', X: 'dead' };

// The story, in five chapters; each step: [chapter, cycle, boxes concerned, instructions concerned, title, text].
const CHAPTERS = [
  ['Fetching the program', 'Aller chercher le programme', 'The processor fetches the program from memory and starts reading its instructions.', 'Le processeur va chercher le programme en mémoire et commence à lire ses instructions.'],
  ['Waiting for the first integer', 'Attendre le premier entier', `The first integer is not in the cache: it takes ${SIZE.miss} cycles to come from memory.`, `Le premier entier n’est pas dans le cache : il met ${SIZE.miss} cycles à venir de la mémoire.`],
  ['Getting ahead', 'Prendre de l’avance', 'Meanwhile, the processor does not remain idle: it bets that the loop goes on, and starts the following turns.', 'Pendant ce temps, le processeur ne reste pas inactif : il parie que la boucle continue, et commence les tours suivants.'],
  ['Using the integers', 'Utiliser les entiers', 'The integers arrive. The additions are done one after the other, and the results exit in the order of the program.', 'Les entiers arrivent. Les additions se font l’une après l’autre, et les résultats sortent dans l’ordre du programme.'],
  ['Leaving the loop', 'Sortir de la boucle', 'After the fourth turn, the loop is over, but the processor had bet on a fifth one: it cancels it, then writes the sum.', 'Après le quatrième tour, la boucle est finie, mais le processeur avait parié sur un cinquième : il l’annule, puis écrit la somme.'],
];
const STEPS = [
  [0, 1, ['ram', 'icache'], [], ['The program is still in memory', 'Le programme est encore en mémoire'],
    [`The instruction cache is empty: we must ask the memory for the program. This takes ${SIZE.miss} cycles.`, `Le cache d’instructions est vide : il faut demander le programme à la mémoire. Cela prend ${SIZE.miss} cycles.`]],
  [0, 11, ['ram', 'icache', 'fetch'], ['addi', 'lw 1'], ['The first two instructions are read', 'Les deux premières instructions sont lues'],
    ['The beginning of the program has arrived in the instruction cache. The processor reads two instructions per cycle: here `addi`, then the `lw` of turn 1.', 'Le début du programme est arrivé dans le cache d’instructions. Le processeur lit deux instructions par cycle : ici `addi`, puis le `lw` du tour 1.']],
  [0, 12, ['icache', 'fetch', 'decode'], ['addi', 'lw 1', 'add 1', 'addi 1'], ['As on an assembly line', 'Comme sur une chaîne de montage'],
    ['`addi` and `lw 1` move on to decoding. The reading is free again: without waiting for them to be finished, the processor reads the next two instructions, `add 1` and `addi 1`. This is pipelining.', '`addi` et `lw 1` passent au décodage. La lecture est de nouveau libre : sans attendre qu’elles soient terminées, le processeur lit les deux instructions suivantes, `add 1` et `addi 1`. C’est le pipeline.']],
  [0, 13, ['fetch', 'decode', 'rename', 'stations', 'rob'], ['addi', 'lw 1', 'add 1', 'addi 1', 'bne 1'], ['Everyone moves forward', 'Tout le monde avance'],
    ['`addi` and `lw 1` are renamed: the result of `addi` is called p1 instead of x5, and that of `lw 1` is called p2 instead of x6. They take a place both in a reservation station and in the reorder buffer. Behind them, `add 1` and `addi 1` are decoded, and `bne 1` is read.', '`addi` et `lw 1` sont renommées : le résultat de `addi` s’appelle p1 au lieu de x5, et celui de `lw 1` s’appelle p2 au lieu de x6. Elles prennent une place à la fois dans une station de réservation et dans le tampon de réordonnancement. Derrière elles, `add 1` et `addi 1` sont décodées, et `bne 1` est lue.']],
  [0, 14, ['predictor', 'fetch', 'decode'], ['bne 1', 'lw 2'], ['A bet on what comes next', 'Un pari sur la suite'],
    ['The `bne` of turn 1 has been read, but we do not know yet whether the loop goes on. The predictor bets that it does: without waiting, the processor reads the `lw` of turn 2.', 'Le `bne` du tour 1 est lu, mais on ne sait pas encore si la boucle continue. Le prédicteur parie que oui : sans attendre, le processeur lit le `lw` du tour 2.']],
  [1, 14, ['units', 'dcache', 'ram'], ['lw 1'], ['The first integer is not there', 'Le premier entier n’est pas là'],
    [`During the same cycle, the \`lw\` of turn 1 asks for \`t[0]\`, at the address \`0x2000\`. It is not in the data cache: this is a cache miss, and it costs ${SIZE.miss} cycles.`, `Pendant le même cycle, le \`lw\` du tour 1 demande \`t[0]\`, à l’adresse \`0x2000\`. Il n’est pas dans le cache de données : c’est un défaut de cache, et il coûte ${SIZE.miss} cycles.`]],
  [1, 15, ['stations', 'units'], ['add 1', 'addi 1'], ['The add waits, the addi does not', 'Le add attend, pas le addi'],
    ['The `add` needs the integer, p2: it waits in a reservation station. The `addi` comes after it in the program, but it does not need this integer: it leaves first. This is out-of-order execution.', 'Le `add` a besoin de l’entier, p2 : il attend dans une station de réservation. Le `addi` vient après lui dans le programme, mais il n’a pas besoin de cet entier : il part avant. C’est l’exécution dans le désordre.']],
  [2, 16, ['rename', 'rob'], ['lw 1', 'lw 2', 'add 1'], ['Turn 2 starts', 'Le tour 2 commence'],
    ['The `lw` of turn 2 must also write x6, although that of turn 1 has not finished. Thanks to renaming, its result has another name, p5, and `add 1` is still waiting for p2: the turns do not mix.', 'Le `lw` du tour 2 doit lui aussi écrire dans x6, alors que celui du tour 1 n’a pas fini. Grâce au renommage, son résultat porte un autre nom, p5, et `add 1` attend toujours p2 : les tours ne se mélangent pas.']],
  [2, 17, ['units', 'dcache'], ['lw 2'], ['One trip for two integers', 'Un seul trajet pour deux entiers'],
    ['The `lw` of turn 2 asks for `t[1]`, at the address `0x2004`. It is right next to `t[0]`, in the same line, which is already on its way: there is nothing more to ask for.', 'Le `lw` du tour 2 demande `t[1]`, à l’adresse `0x2004`. Il est juste à côté de `t[0]`, dans la même ligne, qui est déjà en route : il n’y a rien de plus à demander.']],
  [2, 20, ['units', 'dcache', 'ram'], ['lw 1', 'lw 3'], ['Two lines on their way', 'Deux lignes en route'],
    ['The `lw` of turn 3 asks for `t[2]`, at the address `0x2008`, which is in another line: second cache miss. The wait of `lw 1` and that of `lw 3` overlap instead of adding up. This is memory-level parallelism (MLP).', 'Le `lw` du tour 3 demande `t[2]`, à l’adresse `0x2008`, qui est dans une autre ligne : deuxième défaut de cache. L’attente de `lw 1` et celle de `lw 3` se recouvrent au lieu de s’ajouter. C’est le parallélisme au niveau de la mémoire (MLP).']],
  [2, 22, ['rob', 'decode'], ['lw 1', 'lw 4'], ['No more room', 'Il n’y a plus de place'],
    [`The \`lw\` of turn 1, the oldest one, is still waiting and nothing can exit before it. The reorder buffer, with its ${SIZE.rob} places, is full: the \`lw\` of turn 4 cannot enter.`, `Le \`lw\` du tour 1, le plus ancien, attend toujours et rien ne peut sortir avant lui. Le tampon de réordonnancement, avec ses ${SIZE.rob} places, est plein : le \`lw\` du tour 4 ne peut pas entrer.`]],
  [3, 24, ['ram', 'dcache', 'units', 'bus', 'stations'], ['lw 1', 'lw 2', 'add 1', 'add 2'], ['The first line arrives', 'La première ligne arrive'],
    ['It brings `t[0]`, which is 1000, and `t[1]`, which is 20: `lw 1` and `lw 2` are finished. The bus announces their results, p2 and p5. The `add` of turn 1 leaves at once. That of turn 2 now has its integer, but it needs the sum of turn 1: it still has to wait.', 'Elle apporte `t[0]`, qui vaut 1000, et `t[1]`, qui vaut 20 : `lw 1` et `lw 2` sont terminées. Le bus annonce leurs résultats, p2 et p5. Le `add` du tour 1 part aussitôt. Celui du tour 2 a maintenant son entier, mais il lui faut la somme du tour 1 : il attend encore.']],
  [3, 26, ['rob', 'registers'], ['add 1', 'addi 1'], ['The results exit in order', 'Les résultats sortent dans l’ordre'],
    ['The `add` of turn 1 exits: x5 is now 1000, for good. The `addi` exits with it: it had been finished for ten cycles, but it had to wait for its turn.', 'Le `add` du tour 1 sort : x5 vaut maintenant 1000, définitivement. Le `addi` sort avec lui : il était fini depuis dix cycles, mais il devait attendre son tour.']],
  [4, 29, ['units', 'predictor', 'decode', 'rob'], ['bne 4', 'lw 5', 'add 5', 'addi 5', 'bne 5', 'lw 6'], ['One bet too many', 'Le pari de trop'],
    ['The `bne` of turn 4 is computed: x10 has reached the end of the array, the loop is over. But the predictor had bet on another turn: the 5 instructions read since then are cancelled. None of them could exit before `bne 4`: nothing of what they did is visible to the program. (This is not entirely true: `lw 5` has asked for `t[4]`, which does not exist, and the line `0x2010`, just after the array, will still arrive in the data cache. The Spectre and Meltdown attacks exploit this kind of trace.)', 'Le `bne` du tour 4 est calculé : x10 a atteint la fin du tableau, la boucle est finie. Or le prédicteur avait parié sur un tour de plus : les 5 instructions lues depuis sont annulées. Aucune ne pouvait sortir avant `bne 4` : rien de ce qu’elles ont fait n’est visible pour le programme. (Ce n’est pas tout à fait vrai : `lw 5` a demandé `t[4]`, qui n’existe pas, et la ligne `0x2010`, juste après le tableau, arrivera quand même dans le cache de données. Les attaques Spectre et Meltdown exploitent ce genre de trace.)']],
  [4, 30, ['fetch', 'units', 'bus', 'stations'], ['lw 3', 'lw 4', 'add 3', 'add 4', 'sw'], ['Back on the right path', 'Retour sur le bon chemin'],
    ['The processor reads the instruction that really follows the loop, `sw`. At the same time, `lw 3` and `lw 4` receive the last two integers, 300 and 4: `add 3` and `add 4` can be done, one after the other.', 'Le processeur lit l’instruction qui suit vraiment la boucle, `sw`. Au même moment, `lw 3` et `lw 4` reçoivent les deux derniers entiers, 300 et 4 : `add 3` et `add 4` peuvent se faire, l’une après l’autre.']],
  [4, 35, ['rob', 'store'], ['bne 4', 'sw'], ['The sum goes to the store buffer', 'La somme va dans le tampon d’écriture'],
    [`\`bne 4\` and \`sw\` exit. Writing the sum, ${run.regs[5]}, is going to take time: the line of the address \`${hex(RESULT)}\` is not in the data cache, and we must ask the memory for it. The sum waits in the store buffer.`, `\`bne 4\` et \`sw\` sortent. Écrire la somme, ${run.regs[5]}, va prendre du temps : la ligne de l’adresse \`${hex(RESULT)}\` n’est pas dans le cache de données, il faut la demander à la mémoire. La somme attend dans le tampon d’écriture.`]],
  [4, 36, ['rob', 'registers', 'store'], ['sw', 'srai'], ['The program does not wait for the memory', 'Le programme n’attend pas la mémoire'],
    [`Thanks to the store buffer, \`sw\` no longer blocks the reorder buffer: \`srai\` exits right away, and the mean, x7, is ${run.regs[7]}. Without this buffer, it would have waited for the sum to be written, ${run.drained - run.cycles} cycles later. The program is over: ${run.n.instructions} instructions in ${run.cycles} cycles.`, `Grâce au tampon d’écriture, \`sw\` ne bloque plus le tampon de réordonnancement : \`srai\` sort aussitôt, et la moyenne, x7, vaut ${run.regs[7]}. Sans ce tampon, elle aurait attendu que la somme soit écrite, ${run.drained - run.cycles} cycles plus tard. Le programme est terminé : ${run.n.instructions} instructions en ${run.cycles} cycles.`]],
  [4, 46, ['store', 'dcache'], [], ['The sum is written', 'La somme est écrite'],
    [`The line of the address \`${hex(RESULT)}\` has arrived. The four bytes of the sum, \`${bytes(run.regs[5]).map(byte).join(' ')}\`, are written in the data cache.`, `La ligne de l’adresse \`${hex(RESULT)}\` est arrivée. Les quatre octets de la somme, \`${bytes(run.regs[5]).map(byte).join(' ')}\`, sont écrits dans le cache de données.`]],
];
const COUNTER = [['strongly not taken', 'fortement non pris'], ['weakly not taken', 'faiblement non pris'], ['weakly taken', 'faiblement pris'], ['strongly taken', 'fortement pris']];

// The zones, and in each zone the boxes: [title, summary(s), columns, rows(s), explanations]
const instruction = i => '`' + text(i) + '`';
const lineState = (here, when, c) => here ? T('present', 'présente') : when ? T(`arrives in ${when - c}`, `arrive dans ${when - c}`) : T('absent', 'absente');
const ZONES = [
  { id: 'front', title: ['Front-end: reading the instructions, in the predicted order', 'Front-end : la lecture des instructions, dans l’ordre prédit'],
    boxes: [
      { id: 'icache', title: ['Instruction cache', 'Cache d’instructions'],
        sum: s => s.codeComing.length ? T('waiting for the memory', 'attend la mémoire') : T(`${s.icache.length} lines present`, `${s.icache.length} lignes présentes`),
        head: [t('Line', 'Ligne'), t('Content', 'Contenu'), t('State', 'État')],
        rows: s => lines(CODE, 4).map(l => [s.icache.includes(l) ? 'done' : '', '`' + hex(l) + '`', [l, l + 4].filter(at).map(a => instruction(at(a))).join(' · '), lineState(s.icache.includes(l), s.codeComing.find(x => x.line === l)?.ready, s.cycle)]),
        how: [[`A small and fast memory that keeps the last instructions read. It works by lines, that is to say by blocks of neighbouring bytes: ${SIZE.line} bytes here, 64 bytes in a PC processor. The loop fits entirely in it: from the second turn on, it costs nothing to read.`,
          `Une petite mémoire rapide qui garde les dernières instructions lues. Elle fonctionne par lignes, c’est-à-dire par blocs d’octets voisins : ${SIZE.line} octets ici, 64 octets dans un processeur de PC. La boucle y tient entièrement : à partir du deuxième tour, sa lecture ne coûte plus rien.`]] },
      { id: 'fetch', title: ['Reading (PC)', 'Lecture (PC)'], sum: s => at(s.pc) ? 'PC = ' + hex(s.pc) : T('end of the program', 'fin du programme'),
        head: ['', t('Read during this cycle', 'Lue pendant ce cycle')], rows: s => pad(s.fetched.map(i => ['read', NAME(i), instruction(i)]), SIZE.width),
        how: [[`The program counter (PC) holds the address of the next instruction to read. At each cycle, we read up to ${SIZE.width} instructions of the same line.`, `Le compteur de programme (PC) contient l’adresse de la prochaine instruction à lire. À chaque cycle, on lit jusqu’à ${SIZE.width} instructions d’une même ligne.`]] },
      { id: 'predictor', title: ['Branch predictor', 'Prédicteur de branchement'], sum: s => T(s.counter > 1 ? 'bets: taken' : 'bets: not taken', s.counter > 1 ? 'parie : pris' : 'parie : non pris'),
        head: [t('2-bit counter', 'Compteur 2 bits'), t('Meaning', 'Signification')], rows: s => COUNTER.map((c, k) => [k === s.counter ? 'cur' : '', String(k), T(...c)]),
        how: [['When `bne` is read, its condition is not computed yet. The predictor looks at what the branch did before: the counter goes up when the branch is taken, down otherwise, and we bet “taken” from 2 on. A single surprise is therefore not enough to change a well-established bet.',
          'Quand on lit `bne`, sa condition n’est pas encore calculée. Le prédicteur regarde ce que le branchement a fait avant : le compteur monte quand le branchement est pris, descend sinon, et on parie « pris » à partir de 2. Une seule surprise ne suffit donc pas à changer un pari bien établi.'],
        ['For a loop, the bet is good at each turn, except the last one. Real predictors also use the history of the previous branches, which lets them recognize long patterns. Even without a history, one can bet: a branch that goes backwards is probably that of a loop, so some processors bet by default that it is taken. But a truly random branch, taken half of the time, is mispredicted half of the time.',
          'Pour une boucle, le pari est bon à chaque tour, sauf au dernier. Les vrais prédicteurs utilisent aussi l’historique des branchements précédents, ce qui leur permet de reconnaître de longs motifs. Même sans historique, on peut parier : un branchement qui revient en arrière est sans doute celui d’une boucle, donc certains processeurs parient par défaut qu’il est pris. En revanche, un branchement vraiment aléatoire, pris une fois sur deux, est mal prédit une fois sur deux.']] },
      { id: 'decode', title: ['Decoding', 'Décodage'], sum: s => T(`${s.queue.length} in the queue`, `${s.queue.length} dans la file`),
        head: ['', 'Instruction', t('Reads', 'Lit'), t('Writes', 'Écrit')], rows: s => pad(s.queue.map(i => ['read', NAME(i), instruction(i), [i.rs1, i.rs2].filter(r => r !== undefined).map(r => 'x' + r).join(', '), i.rd ? 'x' + i.rd : t('nothing', 'rien')]), SIZE.queue),
        how: [['The decoder cuts up the 32 bits of the instruction to know what to do, which registers to read and which one to write. The instructions then wait in a queue. On x86, the instructions have variable lengths, and each one is translated into one or several simpler micro-operations.',
          'Le décodeur découpe les 32 bits de l’instruction pour savoir quoi faire, quels registres lire et lequel écrire. Les instructions attendent ensuite dans une file. Sur x86, les instructions sont de longueur variable, et chacune est traduite en une ou plusieurs micro-opérations plus simples.']] },
    ] },
  { id: 'engine', title: ['Engine: the execution, out of order', 'Moteur : l’exécution, dans le désordre'],
    boxes: [
      { id: 'rename', title: ['Renaming', 'Renommage'], sum: s => { const k = Object.keys(s.rat).length; return T(`${k} register${k === 1 ? '' : 's'} renamed`, `${k} registre${k > 1 ? 's' : ''} renommé${k > 1 ? 's' : ''}`); },
        head: [t('Register', 'Registre'), t('Where is its value?', 'Où est sa valeur ?')], rows: s => [5, 6, 7, 10].map(r => {
          const i = s.rat[r] === undefined ? null : run.all[s.rat[r]];
          return [i ? i.ready <= s.cycle ? 'done' : 'wait' : '', 'x' + r, i ? T(`${P(i)}, produced by ${NAME(i)}`, `${P(i)}, produite par ${NAME(i)}`) : T('in the register', 'dans le registre')];
        }),
        how: [['Each turn of the loop writes x6 again. If there were only one x6, the second turn would have to wait for the first one to be finished with it. Renaming removes this false dependency: each result gets a new name, p1, p2, p3…, and the table says which one is the latest value of each register. An instruction that reads x6 thus knows which result it needs. A register that is not in the table already holds its final value: it keeps its name.',
          'Chaque tour de boucle réécrit x6. S’il n’y avait qu’un seul x6, le deuxième tour devrait attendre que le premier n’en ait plus besoin. Le renommage supprime cette fausse dépendance : chaque résultat reçoit un nouveau nom, p1, p2, p3…, et la table indique lequel est la dernière valeur de chaque registre. Une instruction qui lit x6 sait ainsi de quel résultat elle a besoin. Un registre absent de la table contient déjà sa valeur définitive : il garde son nom.'],
        ['Real dependencies remain: `add` really needs the value read by `lw`.', 'Les vraies dépendances restent : `add` a vraiment besoin de la valeur lue par `lw`.']] },
      { id: 'stations', title: ['Reservation stations', 'Stations de réservation'], sum: s => T(`${s.rs.length} waiting`, `${s.rs.length} en attente`),
        head: ['', 'Instruction', t('Operand 1', 'Opérande 1'), t('Operand 2', 'Opérande 2')], rows: s => pad(s.rs.map(r => {
          const op = (v, q) => q !== null ? T(`waits for ${P(run.all[q])}`, `attend ${P(run.all[q])}`) : show(v);
          return [r.qj === null && r.qk === null ? '' : 'wait', NAME(r.i), instruction(r.i), op(r.vj, r.qj), r.i.imm !== undefined && r.i.rd ? String(r.i.imm) : op(r.vk, r.qk)];
        }), SIZE.rs),
        how: [['This is the heart of Tomasulo’s algorithm (1967). Each station holds an instruction and its operands. An operand is either a value, or the name (p1, p2…) of the result to wait for. As soon as both values are there, the instruction can leave for a unit, whatever the order of the program.',
          'C’est le cœur de l’algorithme de Tomasulo (1967). Chaque station contient une instruction et ses opérandes. Un opérande est soit une valeur, soit le nom (p1, p2…) du résultat à attendre. Dès que les deux valeurs sont là, l’instruction peut partir vers une unité, quel que soit l’ordre du programme.']] },
      { id: 'units', title: ['Computing units', 'Unités de calcul'], sum: s => T(`${s.flying.length} in progress`, `${s.flying.length} en cours`),
        head: [t('Unit', 'Unité'), '', 'Instruction', t('Finishes in', 'Finit dans')], rows: s => {
          const row = (name, f) => f ? ['run', name, NAME(f.i), instruction(f.i), `${f.done - s.cycle} cycle${f.done - s.cycle > 1 ? 's' : ''}`] : ['', name];
          const a = s.flying.filter(f => f.i.op !== 'lw'), m = s.flying.filter(f => f.i.op === 'lw');
          return [row(t('Arithmetic 1', 'Arithmétique 1'), a[0]), row(t('Arithmetic 2', 'Arithmétique 2'), a[1]), ...[0, 1, 2, 3].map(k => row(t('Memory', 'Mémoire'), m[k]))];
        },
        how: [[`The arithmetic units compute in one cycle. The memory unit starts one read per cycle, and several reads can be in progress at the same time: ${SIZE.hit} cycles if the line is in the cache, ${SIZE.miss} otherwise.`,
          `Les unités arithmétiques calculent en un cycle. L’unité mémoire commence une lecture par cycle, et plusieurs lectures peuvent être en cours en même temps : ${SIZE.hit} cycles si la ligne est dans le cache, ${SIZE.miss} sinon.`]] },
      { id: 'bus', title: ['Result bus', 'Bus de résultats'], sum: s => s.bus.length ? T(`announced: ${names(s.bus.map(b => b.i))}`, `annonce : ${names(s.bus.map(b => b.i))}`) : T('silent', 'silencieux'),
        head: ['', t('Value', 'Valeur'), t('Was awaited by', 'Était attendue par')], rows: s => pad(s.bus.map(b => ['done', NAME(b.i), `${P(b.i)} = ${show(b.i.value)}`, b.woken.length ? names([...new Set(b.woken)]) : t('nobody', 'personne')]), 4),
        how: [['When a result is ready, its name and its value are sent on the bus (CDB, Common Data Bus). All the stations listen: those that were waiting for this name take the value.', 'Quand un résultat est prêt, son nom et sa valeur sont envoyés sur le bus (CDB, Common Data Bus). Toutes les stations écoutent : celles qui attendaient ce nom prennent la valeur.']] },
    ] },
  { id: 'exit', title: ['Exit: the results, in order', 'Sortie : les résultats, dans l’ordre'],
    boxes: [
      { id: 'rob', title: ['Reorder buffer (ROB)', 'Tampon de réordonnancement (ROB)'], sum: s => T(`${s.rob.length} of ${SIZE.rob} places`, `${s.rob.length} places sur ${SIZE.rob}`),
        head: ['', 'Instruction', t('Writes', 'Écrit'), t('Value', 'Valeur'), t('State', 'État')], rows: s => pad(s.rob.map(i => {
          const k = stage(i, s.cycle), ready = i.ready <= s.cycle;
          return [RUN[k], NAME(i), instruction(i), i.rd ? 'x' + i.rd : i.op === 'sw' ? t('the memory', 'la mémoire') : t('nothing', 'rien'), ready && (i.rd || i.op === 'sw') ? show(i.value) : '',
            ready || k === 'F' ? T('finished', 'terminée') : k === 'W' ? T('waiting', 'attend') : T('in progress', 'en cours')];
        }), SIZE.rob),
        how: [[`The instructions enter it in the order of the program and exit in the same order, at most ${SIZE.width} per cycle, once they are finished. Until an instruction has exited, its result is only a draft: it can still be cancelled.`,
          `Les instructions y entrent dans l’ordre du programme et en sortent dans le même ordre, au plus ${SIZE.width} par cycle, une fois terminées. Tant qu’une instruction n’est pas sortie, son résultat n’est qu’un brouillon : on peut encore l’annuler.`],
        [`This is what makes betting possible: when a branch was badly predicted, we erase everything that follows it in the buffer. Its size also limits how far the processor can look ahead: ${SIZE.rob} instructions here, 224 in an Intel Skylake, 512 in a Golden Cove.`,
          `C’est ce qui permet de parier : quand un branchement a été mal prédit, on efface tout ce qui le suit dans le tampon. Sa taille limite aussi l’avance que le processeur peut prendre : ${SIZE.rob} instructions ici, 224 dans un Skylake d’Intel, 512 dans un Golden Cove.`]] },
      { id: 'registers', title: ['Registers', 'Registres'], sum: s => `x5 = ${s.regs[5]}`,
        head: [t('Register', 'Registre'), t('Final value', 'Valeur définitive')], rows: s => [5, 6, 7, 10, 11, 12].map(r => [s.out.some(i => i.rd === r) ? 'done' : '', 'x' + r, show(s.regs[r])]),
        how: [['They are only modified at the exit. At any time, they hold exactly what they would hold if the instructions had been executed one by one.', 'Ils ne sont modifiés qu’à la sortie. À tout moment, ils contiennent exactement ce qu’ils contiendraient si les instructions avaient été exécutées une par une.']] },
    ] },
  { id: 'memory', title: ['The data: reading and writing', 'Les données : lecture et écriture'],
    boxes: [
      { id: 'dcache', title: ['Data cache', 'Cache de données'], sum: s => T(`${s.dcache.length} line${s.dcache.length === 1 ? '' : 's'} present`, `${s.dcache.length} ligne${s.dcache.length > 1 ? 's' : ''} présente${s.dcache.length > 1 ? 's' : ''}`),
        head: [t('Line', 'Ligne'), t('Bytes', 'Octets'), t('State', 'État')], rows: s => [DATA, DATA + 8, DATA + 16, RESULT].map(l => {
          const here = s.dcache.includes(l), written = s.events.some(e => e.kind === 'written') || s.cycle > run.drained;
          const word = a => a === RESULT && written ? bytes(run.regs[5]) : [0, 1, 2, 3].map(k => first0.get(a + k) ?? 0);
          return [here ? 'done' : '', '`' + hex(l) + '`', here ? [l, l + 4].map(a => word(a).map(byte).join(' ')).join('  ') : '', lineState(here, s.coming.get(l), s.cycle)];
        }),
        how: [[`Like the instruction cache, it works by lines of ${SIZE.line} bytes: reading \`t[0]\` also brings \`t[1]\`. This is why going through an array in order is so efficient.`,
          `Comme le cache d’instructions, il fonctionne par lignes de ${SIZE.line} octets : lire \`t[0]\` fait aussi venir \`t[1]\`. C’est pour cela que parcourir un tableau dans l’ordre est si efficace.`],
        ['The line `0x2010` comes from a bad bet: a cancelled instruction had asked for it. The registers forget everything, but the cache keeps a trace.', 'La ligne `0x2010` vient d’un mauvais pari : une instruction annulée l’avait demandée. Les registres oublient tout, mais le cache garde une trace.']] },
      { id: 'store', title: ['Store buffer', 'Tampon d’écriture'], sum: s => s.buffer.length ? T('1 write waiting', '1 écriture en attente') : T('empty', 'vide'),
        head: ['', t('Address', 'Adresse'), t('Value', 'Valeur')], rows: s => pad(s.buffer.map(b => ['wait', NAME(b.i), hex(b.address), String(b.value)]), 1),
        how: [['A write cannot be cancelled once it is in memory. It therefore waits for the exit of its instruction, then goes through this buffer.', 'Une écriture ne peut plus être annulée une fois en mémoire. Elle attend donc la sortie de son instruction, puis passe par ce tampon.']] },
    ] },
  { id: 'ram', title: ['The memory, for the instructions and the data', 'La mémoire, pour les instructions et les données'],
    boxes: [
      { id: 'ram', title: ['RAM, and the L2 and L3 caches', 'RAM, et caches L2 et L3'], sum: s => { const k = s.coming.size + s.codeComing.length; return k ? T('asked for: ', 'demandé : ') + [...s.codeComing.map(x => x.line), ...s.coming.keys()].map(l => hex(l)).join(' ') : T('nothing on its way', 'rien en route'); },
        head: [t('On a PC (Skylake)', 'Sur un PC (Skylake)'), t('Size', 'Taille'), t('Latency', 'Latence')],
        rows: () => [['', 'L1', t('32 KB', '32 Ko'), '4 cycles'], ['', 'L2', t('256 KB', '256 Ko'), '12 cycles'], ['', 'L3', t('8 MB', '8 Mo'), '42 cycles'], ['', 'RAM', t('several GB', 'plusieurs Go'), T('about 250 cycles', 'environ 250 cycles')]],
        how: [[`Our machine goes directly from the cache to the memory, in ${SIZE.miss} cycles, so that the example remains short. A real processor has several levels of cache: the bigger they are, the slower they are. LLC, in the counters of perf, stands for the last of these levels.`,
          `Notre machine passe directement du cache à la mémoire, en ${SIZE.miss} cycles, pour que l’exemple reste court. Un vrai processeur a plusieurs niveaux de cache : plus ils sont grands, plus ils sont lents. LLC, dans les compteurs de perf, désigne le dernier de ces niveaux.`]] },
    ] },
];
const first0 = memory();   // the memory before the execution

// id: [what it does], [the same in a few words, for the diagram]
const ROLE = {
  icache: [['keeps a copy of the instructions already read, so as not to go back to memory at each turn.', 'garde une copie des instructions déjà lues, pour ne pas retourner en mémoire à chaque tour.'], ['copy of the program', 'copie du programme']],
  fetch: [['reads the instructions, in the predicted order. At a conditional branch such as `bne`, the next instruction is not known yet: the reading follows the bet of the predictor, which may be wrong.', 'lit les instructions, dans l’ordre prédit. À un branchement conditionnel comme `bne`, on ne connaît pas encore l’instruction suivante : la lecture suit le pari du prédicteur, qui peut être mauvais.'], ['in the predicted order', 'dans l’ordre prédit']],
  predictor: [['at each `bne`, bets on what comes next: does the loop go on or not?', 'à chaque `bne`, parie sur la suite : la boucle continue-t-elle ou non ?'], ['bets at the branches', 'parie aux branchements']],
  decode: [['finds out what the instruction does, and with which registers.', 'trouve ce que fait l’instruction, et avec quels registres.'], ['what must be done?', 'que faut-il faire ?']],
  rename: [['gives a new name to each result (p1, p2, p3…), so as to keep the values of the different turns apart, although they all use the same x6.', 'donne un nouveau nom à chaque résultat (p1, p2, p3…), pour séparer les valeurs des différents tours, qui utilisent pourtant tous le même x6.'], ['keeps the turns apart', 'sépare les tours']],
  stations: [['the instructions wait there for their data: the `add` waits for the integer read by the `lw`.', 'les instructions y attendent leurs données : le `add` y attend l’entier lu par le `lw`.'], ['waiting for the data', 'attente des données']],
  units: [['do the work: computing, or reading an integer.', 'font le travail : calculer, ou lire un entier.'], ['do the work', 'font le travail']],
  bus: [['announces each result to the instructions that are waiting for it.', 'annonce chaque résultat aux instructions qui l’attendent.']],
  rob: [['remembers the order of the program: the instructions exit in this order, even if they were executed in another one.', 'retient l’ordre du programme : les instructions en sortent dans cet ordre, même si elles ont été exécutées dans un autre.'], ['puts everything back in order', 'remet tout dans l’ordre']],
  registers: [['hold the final results, such as the sum in x5.', 'contiennent les résultats définitifs, comme la somme dans x5.'], ['final results', 'résultats définitifs']],
  dcache: [['keeps a copy of the integers read recently, and of their neighbours, to avoid the cost of another trip to memory: a program often reads the same data again, or those right next to them.', 'garde une copie des entiers lus récemment, et de leurs voisins, pour éviter le coût d’un nouveau trajet jusqu’à la mémoire : un programme relit souvent les mêmes données, ou celles juste à côté.'], ['copy of the integers', 'copie des entiers']],
  store: [['keeps the sum until it is written in memory. This can take a long time, especially if we must go as far as the RAM, but the following instructions do not need to wait for it. For a read, we have no choice: the `add` can do nothing without its integer.', 'garde la somme le temps de l’écrire en mémoire. Cela peut être long, surtout s’il faut aller jusqu’à la RAM, mais les instructions suivantes n’ont pas besoin d’attendre. Pour une lecture, on n’a pas le choix : le `add` ne peut rien faire sans son entier.'], ['before writing', 'avant l’écriture']],
  ram: [['the RAM is the main memory: it holds the whole program and all the integers, but it is slow. L2 and L3 are two intermediate caches, bigger than the instruction and data caches, but slower.', 'la RAM est la mémoire principale : elle contient tout le programme et tous les entiers, mais elle est lente. L2 et L3 sont deux caches intermédiaires, plus grands que les caches d’instructions et de données, mais moins rapides.'], ['far and slow', 'loin et lent']],
};
function legend(parent, list) {
  const p = node('p', parent, '', 'cpu-legend');
  for (const [cls, en, fr] of list) { const s = node('span', p); node('i', s, '', 'swatch ' + cls); s.append(t(en, fr)); }
}
const STATES = [['read', 'being read', 'en lecture'], ['wait', 'waiting for its data', 'attend ses données'], ['run', 'in progress', 'en cours'], ['done', 'finished', 'terminée'], ['dead', 'cancelled', 'annulée']];
const svg = (tag, attrs, parent, content) => {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (content !== undefined) e.textContent = content;
  parent?.append(e);
  return e;
};
// The diagram: [x, y, width, height] of each box, and the wires between them; on a phone, from top to bottom.
const WIDE = {
  size: [900, 446],
  boxes: { predictor: [325, 8, 165, 58], icache: [130, 100, 165, 72], fetch: [325, 100, 165, 72], decode: [520, 100, 165, 72], rename: [715, 100, 160, 72],
    stations: [520, 214, 355, 72], units: [325, 214, 165, 72], dcache: [130, 214, 165, 84], bus: [520, 306, 170, 26], rob: [520, 352, 355, 72], registers: [325, 352, 165, 72], store: [130, 352, 165, 72], ram: [8, 100, 84, 324] },
  wires: ['M92 136H126', 'M295 136H321', 'M407 66V96', 'M490 136H516', 'M685 136H711', 'M795 172V210', 'M520 250H494', 'M875 136H890V388H879', 'M407 286V319H516', 'M605 306V290', 'M605 332V348', 'M520 388H494', 'M700 424V438H212V428', 'M212 352V302'],
  both: ['M299 250H321', 'M96 250H126'],
};
const TALL = {
  size: [360, 914],
  boxes: { icache: [22, 8, 150, 72], predictor: [188, 8, 150, 72], fetch: [22, 104, 316, 60], decode: [22, 190, 150, 72], rename: [188, 190, 150, 72], stations: [22, 288, 316, 72], units: [22, 386, 316, 72], bus: [95, 482, 170, 26],
    rob: [22, 532, 316, 72], store: [22, 630, 150, 60], registers: [188, 630, 150, 60], dcache: [22, 716, 316, 84], ram: [22, 826, 316, 60] },
  wires: ['M97 80V100', 'M263 80V100', 'M97 164V186', 'M172 226H184', 'M263 262V284', 'M180 360V382', 'M180 458V478', 'M180 508V528', 'M95 495H60V364', 'M97 604V626', 'M263 604V626', 'M97 690V712', 'M22 856H8V44H18'],
  both: ['M342 422H352V746H342', 'M180 804V822'],
};
const CHIP = 46;
let diagrams = 0;
class Diagram {
  constructor(host, choose) {
    this.tip = `cpu-tip-${diagrams++}`;
    this.host = node('div', host, '', 'cpu-diagram');
    this.choose = choose;
    this.small = matchMedia('(max-width: 640px)');
    this.small.addEventListener('change', () => { this.build(); this.draw(this.state, this.active, this.focus); this.select(this.chosen); });
    this.build();
  }
  build() {
    const L = this.small.matches ? TALL : WIDE;
    this.host.replaceChildren();
    const root = svg('svg', { viewBox: `0 0 ${L.size.join(' ')}`, role: 'group', 'aria-label': T('Diagram of the processor', 'Schéma du processeur') }, this.host);
    const tip = svg('marker', { id: this.tip, viewBox: '0 0 8 8', refX: 6, refY: 4, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, svg('defs', {}, root));
    svg('path', { d: 'M0 0 8 4 0 8z', class: 'tip' }, tip);
    for (const d of L.wires) svg('path', { d, class: 'wire', 'marker-end': `url(#${this.tip})` }, root);
    for (const d of L.both) svg('path', { d, class: 'wire', 'marker-end': `url(#${this.tip})`, 'marker-start': `url(#${this.tip})` }, root);
    this.boxes = {};
    for (const z of ZONES) for (const b of z.boxes) {
      const [x, y, w, h] = L.boxes[b.id], g = svg('g', { class: 'node ' + z.id, role: 'button', tabindex: 0, transform: `translate(${x} ${y})` }, root);
      svg('rect', { width: w, height: h, rx: 5, class: 'body' }, g);
      svg('text', { x: w / 2, y: 17, class: 'name' }, g, T(...(NICK[b.id] ?? b.title)));
      g.addEventListener('click', () => this.choose(b.id));
      g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); this.choose(b.id); } });
      this.boxes[b.id] = { b, g, w, h, live: svg('g', {}, g) };
    }
  }
  select(id) {
    this.chosen = id;
    for (const [k, { g }] of Object.entries(this.boxes)) { g.classList.toggle('chosen', k === id); g.setAttribute('aria-pressed', k === id); }
  }
  // s: the state of the machine, or nothing for the diagram alone; active: the boxes concerned; focus: the instructions concerned
  draw(s, active, focus = []) {
    this.state = s; this.active = active; this.focus = focus;
    for (const [id, { b, g, w, h, live }] of Object.entries(this.boxes)) {
      live.replaceChildren();
      const words = s ? b.sum(s) : ROLE[id][1] ? T(...ROLE[id][1]) : '';
      g.setAttribute('aria-label', words ? `${T(...b.title)}${T(': ', ' : ')}${words}` : T(...b.title));
      g.classList.toggle('off', !!active && !active.includes(id));
      if (id === 'bus') { g.classList.toggle('busy', !!s?.bus.length); continue; }
      const facts = s && FACTS[id]?.(s);
      if (facts?.length) { facts.forEach((x, k) => svg('text', { x: w / 2, y: 31 + (h <= 60 || facts.length > 3 && h < 80 ? 12 : 14) * k, class: 'fact' }, live, x)); continue; }
      const list = s && CHIPS[id]?.(s);
      if (!list) {   // a few words; in the narrow box of the memory, one under the other
        (w < 100 ? words.split(' ') : [words]).forEach((x, k) => svg('text', { x: w / 2, y: (w < 100 ? h / 2 : (h + 26) / 2) + 16 * k, class: 'sum' }, live, x));
        continue;
      }
      const per = Math.floor((w - 8) / (CHIP + 3)), rows = Math.ceil(list.length / per);
      list.sort((a, c) => a.id - c.id).forEach((i, k) => {
        const inRow = Math.min(per, list.length), x0 = (w - inRow * (CHIP + 3) + 3) / 2;
        const c = svg('g', { class: 'c ' + (RUN[stage(i, s.cycle)] ?? 'done') + (focus.includes(NAME(i)) ? ' focus' : ''), transform: `translate(${x0 + (k % per) * (CHIP + 3)} ${(rows > 1 ? 25 : 34) + 22 * Math.floor(k / per)})` }, live);
        svg('rect', { width: CHIP, height: 19, rx: 3 }, c);
        svg('text', { x: CHIP / 2, y: 13.5 }, c, NAME(i));
        svg('title', {}, c, `${NAME(i)} ${text(i)}`);
      });
    }
  }
}
const NICK = { rob: ['Reorder buffer (ROB)', 'Tampon de réordonnancement (ROB)'], predictor: ['Predictor', 'Prédicteur'], ram: ['L2, L3, RAM', 'L2, L3, RAM'] };
// the lines of memory present or asked for, and what each register stands for
const inCycles = n => T(`in ${n} cycle${n > 1 ? 's' : ''}`, `dans ${n} cycle${n > 1 ? 's' : ''}`);
const cached = (here, when, s) => [...new Set([...here, ...when.keys()])].sort((a, b) => a - b).map(l => `${hex(l)}${T(': ', ' : ')}${when.has(l) ? inCycles(when.get(l) - s.cycle) : T('present', 'présente')}`);
const codeWhen = s => new Map(s.codeComing.map(x => [x.line, x.ready]));
const FACTS = {
  registers: s => [[5, 6], [7], [10]].map(l => l.map(r => `x${r} = ${show(s.regs[r])}`).join(', ')),
  icache: s => cached(s.icache, codeWhen(s), s), dcache: s => cached(s.dcache, s.coming, s),
  rename: s => Object.entries(s.rat).map(([r, id]) => `x${r} → ${P(run.all[id])}`),
};
// the instructions that are in each box
const CHIPS = {
  fetch: s => s.fetched, decode: s => [...s.gone.filter(i => !i.named), ...s.queue.filter(i => i.fetched < s.cycle)], stations: s => s.rs.map(x => x.i), units: s => s.flying.map(f => f.i),
  rob: s => [...s.gone.filter(i => i.named), ...s.rob], store: s => s.buffer.length ? s.buffer.map(b => b.i) : null,
};
// The program unrolled: one row per instruction read, as written, then renamed.
function renamed(i) {
  const reg = (r, k) => i.from[k] === undefined ? `x${r}` : P(run.all[i.from[k]]);
  return text({ ...i, rd: i.rd && P(i), rs1: reg(i.rs1, 0), rs2: i.rs2 && reg(i.rs2, 1) });
}
function result(i, s) {
  const c = s.cycle, k = stage(i, c);
  if (i.killed <= c) return T('cancelled', 'annulée');
  if (i.out <= c || k === 'F') return (i.op === 'bne' ? T(i.taken ? 'taken' : 'not taken', i.taken ? 'pris' : 'non pris') : i.op === 'sw' ? `${i.value} → ${hex(i.address)}` : `${P(i)} = ${show(i.value)}`) + (i.out <= c ? ' ✓' : '');
  if (k === 'M') return T(`reads ${hex(i.address)}`, `lit ${hex(i.address)}`);
  if (k === 'W') {
    const { qj, qk } = s.rs.find(x => x.i === i), awaited = [...new Set([qj, qk])].filter(q => q !== null).map(q => P(run.all[q])).join(', ');
    return awaited ? T(`waits for ${awaited}`, `attend ${awaited}`) : T('ready', 'prête');
  }
  return T(...{ L: ['read', 'lue'], D: ['decoded', 'décodée'], E: ['computes', 'calcule'] }[k]);
}
function unrolled(host) {
  node('h5', host, T('The program, unrolled', 'Le programme déroulé'));
  const e = node('table', node('div', host, '', 'cpu-scroll'), '', 'cpu-lines cpu-unrolled'), head = node('tr', node('thead', e)), body = node('tbody', e);
  for (const h of [t('Name', 'Nom'), 'Instruction', t('Renamed', 'Renommée'), t('Result', 'Résultat')]) node('th', head, h).scope = 'col';
  const rows = run.all.map(i => { const r = node('tr', body); return [i, r, [0, 1, 2, 3].map(() => node('td', r))]; });
  return (s, focus) => {
    const c = s.cycle;
    for (const [i, r, [name, code, after, value]] of rows) {
      const here = i.fetched <= c;
      r.className = !here ? '' : (i.op === 'lw' || i.op === 'sw' ? 'turn ' : '') + (i.killed <= c ? 'dead' : i.out <= c ? 'done' : RUN[stage(i, c)]) + (focus.includes(NAME(i)) ? ' focus' : '');
      name.textContent = here ? NAME(i) : '\u00a0';
      code.textContent = here ? text(i) : '';
      after.textContent = i.named <= c ? renamed(i) : '';
      value.textContent = here ? result(i, s) : '';
    }
  };
}
// The RAM: the program, then the data; the lines of the caches are framed, with what becomes of them.
function ramTable(host) {
  node('h5', host, T('The RAM', 'La RAM'));
  const e = node('table', node('div', host, '', 'cpu-scroll'), '', 'cpu-lines cpu-ram'), head = node('tr', node('thead', e)), states = [], words = [];
  for (const h of [t('Address', 'Adresse'), t('Content', 'Contenu'), t('Copy in a cache', 'Copie en cache')]) node('th', head, h).scope = 'col';
  const part = (en, fr, list) => {
    const body = node('tbody', e), title = node('th', node('tr', body), T(en, fr), 'part');
    title.colSpan = 3;
    list.forEach(([a, content], k) => {
      const r = node('tr', body);
      words.push([a, r]); node('td', r, hex(a)); node('td', r, content);
      if (a % SIZE.line === 0) {
        const d = node('td', r);
        r.classList.add('line'); d.rowSpan = list[k + 1]?.[0] === a + 4 ? 2 : 1; states.push([a, d]);
      }
    });
  };
  part('The program', 'Le programme', PROGRAM.map((i, k) => [i.pc, (k === 1 ? 'loop: ' : '') + text(i)]));
  part('The data', 'Les données', [...[0, 1, 2, 3].map(k => [DATA + 4 * k, `t[${k}] = ${first0.get(DATA + 4 * k) + 256 * first0.get(DATA + 4 * k + 1)}`]), [DATA + 16, T('(after t)', '(après t)')], [RESULT, T('(place of the sum)', '(place de la somme)')]]);
  return s => {
    const when = new Map([...codeWhen(s), ...s.coming]), here = [...s.icache, ...s.dcache];
    for (const [a, r] of words) r.classList.toggle('now', s.fetched.some(i => i.pc === a));
    for (const [a, d] of states) {
      d.className = when.has(a) ? 'coming' : here.includes(a) ? 'present' : '';
      d.textContent = when.has(a) ? inCycles(when.get(a) - s.cycle) : here.includes(a) ? T('present', 'présente') : '';
    }
  };
}
// The registers: their value, and the name of the latest result to be copied there.
function registerTable(host) {
  node('h5', host, T('The registers', 'Les registres'), 'cpu-registers');
  const e = node('table', node('div', host, '', 'cpu-scroll'), '', 'cpu-lines'), head = node('tr', node('thead', e)), body = node('tbody', e);
  for (const h of [t('Register', 'Registre'), t('Value', 'Valeur'), t('Renamed as', 'Renommé en')]) node('th', head, h).scope = 'col';
  const rows = [0, 5, 6, 7, 10, 11, 12].map(r => { const tr = node('tr', body); node('td', tr, 'x' + r); return [r, tr, node('td', tr), node('td', tr)]; });
  return s => {
    for (const [r, tr, value, next] of rows) {
      const i = run.all[s.rat[r]];
      tr.className = s.out.some(x => x.rd === r) ? 'done' : '';
      value.textContent = show(s.regs[r]);
      next.textContent = !i ? '' : i.ready <= s.cycle ? `${P(i)} = ${show(i.value)}` : P(i);
    }
  };
}
function machine(box, stepper) {
  const part = (en, fr) => node('h5', box, T(en, fr), 'cpu-part');
  // a. the story in short
  part('1. What is going to happen', '1. Ce qui va se passer');
  say(box, 'Our program reads four integers and adds them. We could imagine that the processor finishes each instruction before starting the next one. In fact, it does several things at once, and here is what happens:',
    'Notre programme lit quatre entiers et les additionne. On pourrait imaginer que le processeur termine chaque instruction avant de commencer la suivante. En fait, il fait plusieurs choses à la fois, et voici ce qui se passe :');
  const story = node('ol', box);
  for (const [en, fr, text_en, text_fr] of CHAPTERS) { const li = node('li', story); node('b', li, T(en, fr) + T('. ', '. ')); rich(li, T(text_en, text_fr)); }

  // b. the components
  part('2. The components', '2. Les composants');
  say(box, 'Each component has a simple role. Click one of them if you want to know more.', 'Chaque composant a un rôle simple. Cliquez sur l’un d’eux si vous voulez en savoir plus.');
  const parts = node('div', box, '', 'cpu-parts');
  for (const z of ZONES) {
    const group = node('div', parts, '', 'cpu-group ' + z.id);
    node('p', group, T(...z.title), 'zone');
    for (const b of z.boxes) {
      const d = node('details', group), h = node('summary', d);
      node('b', h, T(...b.title)); h.append(T(': ', ' : ')); rich(h, T(...ROLE[b.id][0]));
      b.how.forEach(p => say(d, ...p));
    }
  }

  // c. the diagram alone
  part('3. The architecture', '3. L’architecture');
  say(box, 'Here is how the components are connected. An instruction is read, decoded, renamed, then takes a place both in a reservation station and in the reorder buffer. When its data are ready, it leaves for a unit; its result goes through the bus, and it exits through the reorder buffer. The `lw` also go through the data cache, and the `sw` through the store buffer.',
    'Voici comment les composants sont reliés. Une instruction est lue, décodée, renommée, puis prend une place à la fois dans une station de réservation et dans le tampon de réordonnancement. Quand ses données sont prêtes, elle part vers une unité ; son résultat passe par le bus, et elle sort par le tampon de réordonnancement. Les `lw` passent en plus par le cache de données, et les `sw` par le tampon d’écriture.');
  const colors = node('p', box, '', 'cpu-colors');
  for (const [cls, en, fr] of [['front', 'Blue: reading the instructions', 'Bleu : la lecture des instructions'], ['engine', 'Orange: execution', 'Orange : l’exécution'], ['exit', 'Green: exit', 'Vert : la sortie'], ['memory', 'Purple: the data', 'Violet : les données'], ['ram', 'Grey: the memory, for the instructions and the data', 'Gris : la mémoire, pour les instructions et les données']]) node('span', colors, T(en, fr), cls);
  const boxOf = id => ZONES.flatMap(z => z.boxes).find(b => b.id === id);
  const plain = new Diagram(box, id => {
    plain.select(id);
    role.replaceChildren(); node('b', role, T(...boxOf(id).title)); role.append(T(': ', ' : ')); rich(role, T(...ROLE[id][0]));
  });
  plain.draw(null);
  const role = say(box, 'Click a box to recall its role.', 'Cliquez sur une boîte pour rappeler son rôle.', 'cpu-role');
  role.setAttribute('role', 'status');

  // d. the program in the machine
  part('4. Let us follow the program', '4. Suivons le programme');
  say(box, 'We stop at the cycles that matter. In the diagram, only the boxes concerned by the step are lit up. A thick frame around an instruction, in the diagram as in the unrolled program, only means that the text of the step speaks of it; its colour says what state it is in.',
    'Nous nous arrêtons aux cycles importants. Dans le schéma, seules les boîtes concernées par l’étape sont éclairées. Un cadre épais autour d’une instruction, dans le schéma comme dans le programme déroulé, signifie seulement que le texte de l’étape parle d’elle ; sa couleur indique son état.');
  say(box, 'Below the diagram, the program is unrolled: each instruction read has its own line and its own name, such as `lw 2` for the `lw` of turn 2. The `addi` without a number is the one before the loop. In the “Renamed” column, each result has a new name, p1, p2, p3…, instead of that of its register. The registers whose value is already final keep their name. Next to it are the RAM, with the program and the data, then the registers, with their current value and, if they are renamed, the name of the latest result to be copied there.',
    'Sous le schéma, le programme est déroulé : chaque instruction lue a sa ligne et son nom, par exemple `lw 2` pour le `lw` du tour 2. Le `addi` sans numéro est celui d’avant la boucle. Dans la colonne « Renommée », chaque résultat porte un nouveau nom, p1, p2, p3…, à la place de celui de son registre. Les registres dont la valeur est déjà définitive gardent leur nom. À côté se trouvent la RAM, avec le programme et les données, puis les registres, avec leur valeur actuelle et, s’ils sont renommés, le nom du dernier résultat qui doit y être copié.');
  say(box, 'The “Result” column says where each instruction is:', 'La colonne « Résultat » dit où en est chaque instruction :');
  const terms = node('ul', box);
  for (const [name, nom, en, fr] of [
    ['read, then decoded', 'lue, puis décodée', 'it is still in the front-end;', 'elle est encore dans le front-end ;'],
    ['waiting', 'en attente', 'it is in a reservation station, and the column says which result it is waiting for;', 'elle est dans une station de réservation, et la colonne indique le résultat qu’elle attend ;'],
    ['ready', 'prête', 'it has all its data, and is about to leave for a unit;', 'elle a toutes ses données, et va partir vers une unité ;'],
    ['in progress', 'en cours', 'a unit is computing its result, or reading it from memory;', 'une unité calcule son résultat, ou le lit en mémoire ;'],
    ['finished', 'terminée', 'the column shows its result, which can still be cancelled;', 'la colonne affiche son résultat, qui peut encore être annulé ;'],
    ['exited (✓)', 'sortie (✓)', 'its result is final;', 'son résultat est définitif ;'],
    ['cancelled', 'annulée', 'it came from a bad bet.', 'elle venait d’un mauvais pari.'],
  ]) { const li = node('li', terms); node('b', li, T(name, nom)); li.append(T(': ', ' : ') + T(en, fr)); }
  const steps = stepper(box, STEPS.length, 'summary', draw);
  const status = node('div', box, '', 'cpu-status');
  status.setAttribute('role', 'status');
  const diagram = new Diagram(box, choose);
  legend(box, [...STATES, ['framed', 'the text speaks of it', 'le texte en parle']]);
  const hint = say(box, 'Click a box to see what it contains at this step.', 'Cliquez sur une boîte pour voir ce qu’elle contient à cette étape.', 'cpu-hint'), panels = node('div', box, '', 'cpu-panels');
  const views = ZONES.flatMap(z => z.boxes.map(b => {
    const e = node('section', panels, '', 'cpu-panel ' + z.id), h = node('h5', e, T(...b.title));
    e.hidden = true;
    const sum = node('span', h, '', 'sum'), rows = table(e, b.head);
    return { b, e, sum, rows };
  }));
  const scene = node('div', box, '', 'cpu-scene'), listing = unrolled(node('div', scene)), side = node('div', scene), ram = ramTable(side), registers = registerTable(side);
  let chosen = null;
  function choose(id) {
    chosen = chosen === id ? null : id;
    for (const { b, e } of views) e.hidden = b.id !== chosen;
    hint.hidden = !!chosen;
    diagram.select(chosen);
  }
  function draw() {
    const [chapter, cycle, active, focus, title, words] = STEPS[steps.at], s = run.states[cycle - 1];
    status.replaceChildren();
    node('p', status, T(`Step ${steps.at + 1} of ${STEPS.length}, cycle ${cycle}. `, `Étape ${steps.at + 1} sur ${STEPS.length}, cycle ${cycle}. `) + T(CHAPTERS[chapter][0], CHAPTERS[chapter][1]), 'chapter');
    node('p', status, T(...title), 'title');
    say(status, ...words);
    listing(s, focus); ram(s); registers(s);
    diagram.draw(s, active, focus);
    for (const { b, sum, rows } of views) { sum.textContent = b.sum(s); rows(b.rows(s)); }
  }
  steps.go(0);
}

/* ---------- 5. All the cycles at a glance ---------- */
const STAGE = {
  L: ['read', 'it is read', 'elle est lue'], D: ['read', 'it is decoded, then waits for a place in the engine', 'elle est décodée, puis attend une place dans le moteur'], W: ['wait', 'it waits for its data or for a unit', 'elle attend ses données ou une unité'],
  E: ['run', 'it is being computed', 'elle est en calcul'], M: ['run', 'it reads the memory', 'elle lit la mémoire'], F: ['done', 'it is finished and waits for its turn to exit', 'elle est terminée et attend son tour pour sortir'], S: ['exit', 'it exits', 'elle sort'], X: ['dead', 'it is cancelled', 'elle est annulée'],
};
const LETTER = t({ L: 'R', D: 'D', W: 'w', E: 'E', M: 'M', F: '·', S: 'X', X: '×' }, { L: 'L', D: 'D', W: 'a', E: 'C', M: 'M', F: '·', S: 'S', X: '×' });
function pipeline(box) {
  say(box, `Each row is an instruction, preceded by its turn; each column is a cycle. The first ${SIZE.miss} cycles, when the first instruction is fetched from memory, are not shown. Click a square to know what it means.`,
    `Chaque ligne est une instruction, précédée de son tour ; chaque colonne est un cycle. Les ${SIZE.miss} premiers cycles, où l’on attend la première instruction, ne sont pas montrés. Cliquez sur une case pour savoir ce qu’elle signifie.`);
  const from = SIZE.miss + 1, count = run.cycles - from + 1;
  const e = node('table', node('div', box, '', 'cpu-scroll'), '', 'cpu-pipe'), head = node('tr', node('thead', e)), body = node('tbody', e);
  node('th', head, '');
  for (let c = from; c < from + count; c++) node('th', head, c % 5 ? '' : String(c));
  const status = node('p', null, '', 'cpu-pipe-status');
  let current = null;
  for (const i of run.all) {
    const r = node('tr', body);
    node('th', r, (i.turn ? `${i.turn}. ` : '') + text(i)).scope = 'row';
    for (let c = from; c < from + count; c++) {
      const k = stage(i, c), d = node('td', r, k ? LETTER[k] : '', k ? STAGE[k][0] : '');
      if (k) d.onclick = () => { current?.classList.remove('cur'); (current = d).classList.add('cur'); status.replaceChildren(); rich(status, T(`Cycle ${c}, \`${text(i)}\`${i.turn ? ` of turn ${i.turn}` : ''}: ${STAGE[k][1]}.`, `Cycle ${c}, \`${text(i)}\`${i.turn ? ` du tour ${i.turn}` : ''} : ${STAGE[k][2]}.`)); };
    }
  }
  box.append(status);
  status.setAttribute('role', 'status');
  legend(box, Object.entries(STAGE).map(([k, [cls]]) => [cls, `${LETTER[k]} ${{ L: 'reading', D: 'decoding', W: 'waiting', E: 'computing', M: 'memory', F: 'finished', S: 'exit', X: 'cancelled' }[k]}`, `${LETTER[k]} ${{ L: 'lecture', D: 'décodage', W: 'attente', E: 'calcul', M: 'mémoire', F: 'terminée', S: 'sortie', X: 'annulée' }[k]}`]));
  say(box, 'The instructions are read (R) in the predicted order and exit (X) in the order of the program. Between the two, the order is free: an instruction can be computed (E) before another one placed above it.',
    'Les instructions sont lues (L) dans l’ordre prédit et sortent (S) dans l’ordre du programme. Entre les deux, l’ordre est libre : une instruction peut être calculée (C) avant une autre placée au-dessus d’elle.');
}

/* ---------- 6. What if we remove a mechanism? ---------- */
function without(box) {
  const { instructions } = run.n, ipc = decimal(instructions / run.cycles);
  say(box, `The same program, on the same machine, from which we remove one mechanism at a time. The IPC (Instructions Per Cycle) is the number of instructions that exit per cycle, on average: ${instructions} instructions in ${run.cycles} cycles give ${instructions} / ${run.cycles} ≈ ${ipc}.`,
    `Le même programme, sur la même machine, à laquelle on enlève un seul mécanisme à la fois. L’IPC (Instructions Per Cycle) est le nombre d’instructions qui sortent par cycle, en moyenne : ${instructions} instructions en ${run.cycles} cycles donnent ${instructions} / ${run.cycles} ≈ ${ipc}.`);
  const bars = (box, runs) => {   // [run, what it is]: a bar as long as its cycles
    const longest = Math.max(...runs.map(([r]) => r.cycles)), list = node('div', box, '', 'cpu-bars');
    for (const [r, en, fr] of runs) {
      rich(node('span', list, '', 'what'), T(en, fr));
      const words = `${r.cycles} cycles, IPC ${decimal(r.n.instructions / r.cycles)}`, bar = node('span', node('span', list, '', 'track'), words, 'bar');
      bar.style.width = `${100 * r.cycles / longest}%`;
    }
  };
  const bare = simulate({ cache: false });
  bars(box, [
    [run, 'the whole machine', 'la machine complète'], [bare, 'no data cache: each `lw` goes to the RAM', 'sans cache de données : chaque `lw` va jusqu’à la RAM'],
    [simulate({ predict: false }), 'no prediction: we wait for each branch', 'sans prédiction : on attend chaque branchement'], [simulate({ ooo: false }), 'no out-of-order execution', 'sans exécution dans le désordre'],
  ]);
  say(box, `Without the data cache, we lose only ${bare.cycles - run.cycles} cycles: thanks to the out-of-order execution, a \`lw\` leaves for the RAM without waiting for the return of the previous one, and most of the waiting overlaps. But these gaps are those of our tiny machine, where the RAM is ${SIZE.miss} cycles away. On a PC, it is about 250 cycles away, and the cache matters much more.`,
    `Sans le cache de données, on ne perd que ${bare.cycles - run.cycles} cycles : grâce à l’exécution dans le désordre, un \`lw\` part vers la RAM sans attendre le retour du précédent, et les attentes se recouvrent en grande partie. Mais ces écarts sont ceux de notre toute petite machine, où la RAM est à ${SIZE.miss} cycles. Sur un PC, elle est à environ 250 cycles, et le cache compte beaucoup plus.`);
  level(box, 'And with a slower RAM?', 'Et avec une RAM plus lente ?', inside => {
    const miss = 100, none = { miss, cache: false, code: false }, first = simulate({ miss }), second = simulate({ miss, after: first }), bare1 = simulate(none), bare2 = simulate({ ...none, after: bare1 });
    say(inside, `Let us put the RAM ${miss} cycles away, and run the program twice in a row: with the two caches, that of the instructions and that of the data, then without any cache.`,
      `Mettons la RAM à ${miss} cycles, et exécutons le programme deux fois de suite : avec les deux caches, celui d’instructions et celui de données, puis sans aucun cache.`);
    bars(inside, [
      [first, 'with the caches, first time', 'avec les caches, première fois'], [second, 'with the caches, second time', 'avec les caches, deuxième fois'],
      [bare1, 'without any cache, first time', 'sans aucun cache, première fois'], [bare2, 'without any cache, second time', 'sans aucun cache, deuxième fois'],
    ]);
    const times = decimal(bare2.cycles / second.cycles, 0);
    say(inside, `With the caches, we must go to the RAM the first time, but the second time, the instructions and the integers are already there: ${second.cycles} cycles are enough. Without any cache, nothing is kept: at each turn of the loop, the processor goes back to the RAM to fetch the same instructions. The second time costs as much as the first one, ${bare2.cycles} cycles, that is about ${times} times as many as with the caches.`,
      `Avec les caches, il faut aller en RAM la première fois, mais la deuxième fois, les instructions et les entiers sont déjà là : ${second.cycles} cycles suffisent. Sans aucun cache, rien n’est gardé : à chaque tour de boucle, le processeur retourne en RAM chercher les mêmes instructions. La deuxième fois coûte autant que la première, ${bare2.cycles} cycles, soit environ ${times} fois plus qu’avec les caches.`);
  });
}

/* ---------- 7. Back to the counters ---------- */
function counters(box) {
  const { n } = run, share = decimal(100 * 274551866 * 17 / 17675748046, 0);
  say(box, 'If we ran perf on our machine, here is what it would display:', 'Si on lançait perf sur notre machine, voici ce qu’il afficherait :');
  const w = 6, line = (v, name, more = '') => `${String(v).padStart(w)}  ${name.padEnd(30)}${more}`.trimEnd();
  node('code', node('pre', box, '', 'code'), [
    line(n.cycles, 'cycles'), line(n.instructions, 'instructions', `# ${decimal(n.instructions / n.cycles)} IPC`), line(n.branches, 'branches'), line(n.branchMisses, 'branch-misses', `# ${decimal(100 * n.branchMisses / n.branches, 0)}%`),
    line(n.loads, 'L1-dcache-loads'), line(n.loadMisses, 'L1-dcache-load-misses', `# ${decimal(100 * n.loadMisses / n.loads, 0)}%`), line(n.pending, 'l1d_pend_miss.pending'), line(n.pendingCycles, 'l1d_pend_miss.pending_cycles', `# MLP ${decimal(n.pending / n.pendingCycles)}`),
  ].join('\n'));
  say(box, 'Let us take these numbers one after the other.', 'Prenons ces nombres l’un après l’autre.');
  const point = (title, en, fr) => { const e = node('p', box); node('strong', e, title); return rich(e, T(en, fr)); };
  const dead = run.all.filter(i => i.killed).length;
  point('IPC', `: ${n.instructions} instructions exit: the first \`addi\`, the 4 turns of 4 instructions, \`sw\` and \`srai\`. The ${dead} cancelled instructions do not count. They take ${n.cycles} cycles, hence an IPC of ${n.instructions} / ${n.cycles} ≈ ${decimal(n.instructions / n.cycles)}: about one instruction every two cycles. Our machine can make ${SIZE.width} exit per cycle: it is far from its maximum, because it spends a good part of its time waiting for the RAM.`,
    ` : ${n.instructions} instructions sortent : le premier \`addi\`, les 4 tours de 4 instructions, \`sw\` et \`srai\`. Les ${dead} instructions annulées ne comptent pas. Il faut ${n.cycles} cycles, d’où un IPC de ${n.instructions} / ${n.cycles} ≈ ${decimal(n.instructions / n.cycles)} : environ une instruction tous les deux cycles. Notre machine peut en faire sortir ${SIZE.width} par cycle : elle est loin de son maximum, car elle passe une bonne partie de son temps à attendre la RAM.`);
  point('branch-misses', `: the program has ${n.branches} branches, the \`bne\` of each turn. The predictor bets each time that the loop goes on. It is right for the first 3 turns and wrong for the last one: ${n.branchMisses} bad bet out of ${n.branches}, that is ${decimal(100 * n.branchMisses / n.branches, 0)}%.`,
    ` : le programme a ${n.branches} branchements, le \`bne\` de chaque tour. Le prédicteur parie à chaque fois que la boucle continue. Il a raison pour les 3 premiers tours et tort pour le dernier : ${n.branchMisses} mauvais pari sur ${n.branches}, soit ${decimal(100 * n.branchMisses / n.branches, 0)} %.`);
  point('L1-dcache-load-misses', `: the program reads the memory ${n.loads} times, with the \`lw\` of each turn. A cache line holds two integers of the array. \`lw 1\` and \`lw 3\` each ask for a new line: these are the ${n.loadMisses} misses. \`lw 2\` and \`lw 4\` want the second integer of a line already requested: they ask the RAM for nothing. This gives ${n.loadMisses} misses for ${n.loads} reads, that is ${decimal(100 * n.loadMisses / n.loads, 0)}%. There was, however, a third request to the RAM: that of \`lw 5\`, launched on the bad bet. As \`lw 5\` is cancelled, our machine does not count it here.`,
    ` : le programme lit la mémoire ${n.loads} fois, avec le \`lw\` de chaque tour. Une ligne de cache contient deux entiers du tableau. \`lw 1\` et \`lw 3\` demandent chacun une nouvelle ligne : ce sont les ${n.loadMisses} défauts. \`lw 2\` et \`lw 4\` veulent le deuxième entier d’une ligne déjà demandée : ils ne demandent rien à la RAM. Cela fait ${n.loadMisses} défauts pour ${n.loads} lectures, soit ${decimal(100 * n.loadMisses / n.loads, 0)} %. Il y a pourtant eu une troisième demande à la RAM : celle de \`lw 5\`, lancé sur le mauvais pari. Comme \`lw 5\` est annulé, notre machine ne le compte pas ici.`);
  point('MLP', ` (Memory Level Parallelism): when the processor waits for the RAM, how many requests is it waiting for at the same time, on average? Let us take our three requests again, those of \`lw 1\`, \`lw 3\` and \`lw 5\`: although cancelled, \`lw 5\` counts here, because its request has already left. Each line takes ${SIZE.miss} cycles to arrive. In this figure, a column is a cycle, and an orange square is a cycle during which a line is awaited:`,
    ` (Memory Level Parallelism, parallélisme au niveau de la mémoire) : quand le processeur attend la RAM, combien de demandes attend-il en même temps, en moyenne ? Reprenons nos trois demandes, celles de \`lw 1\`, \`lw 3\` et \`lw 5\` : même annulé, \`lw 5\` compte ici, car sa demande est déjà partie. Chaque ligne met ${SIZE.miss} cycles à arriver. Dans cette figure, une colonne est un cycle, et une case orange est un cycle pendant lequel on attend une ligne :`);
  const waits = run.states.filter(s => s.cycle <= run.cycles && s.waiting.length), table = node('table', node('div', box, '', 'cpu-scroll'), '', 'cpu-pipe cpu-waits');
  const head = node('tr', node('thead', table)), body = node('tbody', table), squares = [];
  node('th', head, 'cycle');
  for (const s of waits) node('th', head, String(s.cycle));
  for (const line of new Set(waits.flatMap(s => s.waiting))) {
    const i = run.all.find(x => x.missed && x.address - x.address % SIZE.line === line), r = node('tr', body);
    node('th', r, T(`lw ${i.turn} waits for ${hex(line)}`, `lw ${i.turn} attend ${hex(line)}`)).scope = 'row';
    let k = 0;
    for (const s of waits) s.waiting.includes(line) ? node('td', r, String(++k), 'run') : node('td', r);
    squares.push(k);
  }
  const mlp = decimal(n.pending / n.pendingCycles), twice = waits.filter(s => s.waiting.length > 1).length, list = node('ul', box);
  const item = (en, fr) => rich(node('li', list), T(en, fr));
  item(`\`l1d_pend_miss.pending\` counts the orange squares: ${squares.join(' + ')} = ${n.pending}. The last request has only ${squares.at(-1)}, because the program ends at cycle ${run.cycles}, before its line arrives.`, `\`l1d_pend_miss.pending\` compte les cases orange : ${squares.join(' + ')} = ${n.pending}. La dernière demande n’en a que ${squares.at(-1)}, car le programme se termine au cycle ${run.cycles}, avant l’arrivée de sa ligne.`);
  item(`\`l1d_pend_miss.pending_cycles\` counts the columns that have at least one orange square: from cycle ${waits[0].cycle} to cycle ${waits.at(-1).cycle}, that is ${n.pendingCycles} cycles.`,
    `\`l1d_pend_miss.pending_cycles\` compte les colonnes qui ont au moins une case orange : du cycle ${waits[0].cycle} au cycle ${waits.at(-1).cycle}, soit ${n.pendingCycles} cycles.`);
  item(`The MLP is the average number of orange squares per column: ${n.pending} / ${n.pendingCycles} ≈ ${mlp}. If the requests were made one after the other, it would be 1. Here, ${twice} columns have two orange squares: two requests are waiting at the same time.`,
    `Le MLP est le nombre moyen de cases orange par colonne : ${n.pending} / ${n.pendingCycles} ≈ ${mlp}. Si les demandes se faisaient l’une après l’autre, il vaudrait 1. Ici, ${twice} colonnes ont deux cases orange : deux demandes attendent en même temps.`);
  say(box, 'We can now read Listing 32 again. A misprediction costs about 17 cycles on a PC processor. With its 274,551,866 `branch-misses`, our implementation of Yolah would thus lose about ' + share + '% of its cycles because of bad bets: this is what we tackle first.',
    'Nous pouvons maintenant relire le listing 32. Une mauvaise prédiction coûte environ 17 cycles sur un processeur de PC. Avec ses 274\u00a0551\u00a0866 `branch-misses`, notre implémentation de Yolah perdrait donc environ ' + share + ' % de ses cycles à cause de mauvais paris : c’est ce que nous améliorons en premier.');
}

export function processor(box, stepper) {
  say(box, 'We start with the essential, then we go into more detail, level after level. You can stop wherever you like, and open only what interests you.', 'On commence par l’essentiel, puis on approfondit, niveau après niveau. Vous pouvez vous arrêter où vous voulez, et n’ouvrir que ce qui vous intéresse.');
  node('h4', box, T('The essential', 'L’essentiel'));
  essential(node('div', box));
  node('h4', box, T('Going deeper', 'Pour approfondir'));
  level(box, 'A small program in assembly', 'Un petit programme en assembleur', program);
  level(box, 'The memory, byte by byte', 'La mémoire, octet par octet', memoryBytes);
  level(box, 'The execution of the program', 'L’exécution du programme', b => machine(b, stepper));
  level(box, 'All the cycles at a glance', 'Tous les cycles d’un coup d’œil', pipeline);
  level(box, 'What if we remove a mechanism?', 'Et si on enlève un mécanisme ?', without);
  level(box, 'Back to the counters of perf', 'Retour aux compteurs de perf', counters);
}
