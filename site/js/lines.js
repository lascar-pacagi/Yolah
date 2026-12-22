// The lines of the listings that the text speaks of ("on lines 43 to 53") are links: the lines are marked,
// and a button, or the Back button of the browser, returns to the sentence.
import { t } from './lang.js';

const LINES = /\b(?:lines?|lignes?)\s+((\d+)(?:\s*(?:-|to|and|à|et)\s*(\d+))?)/gi;
const THEN_LISTING = /^\s*(?:of|from|du)\s+listing\s*$/i;
const HASH = /^#([\w-]+):(\d+)(?:-(\d+))?$/;
const listing = id => document.getElementById(id)?.querySelectorAll('pre.num .l') ?? [];
const link = (id, from, to) => `#${id}:${from}${to ? '-' + to : ''}`;

// The links. Without "of listing X", the text speaks of the last listing that was presented:
// a listing is presented when it appears, or the first time that a paragraph (not an item of a list) names it.
let current = null;
const presented = new Set();
const present = id => { if (listing(id).length && !presented.has(id)) { presented.add(id); current = id; } };
function texts(root, visit) {
  for (const n of [...root.childNodes]) {
    if (n.nodeType === Node.TEXT_NODE) visit(n);
    else if (n.nodeType !== Node.ELEMENT_NODE || n.matches('pre, table, aside, nav, script')) continue;
    else if (n.matches('figure.listing')) present(n.id);
    else if (n.matches('figure')) continue;
    else if (n.matches('a[href^="#lst-"]')) { if (!n.closest('li')) present(n.hash.slice(1)); }
    else if (!n.matches('a, code')) texts(n, visit);
  }
}
const text = document.querySelector('.text');
if (text) texts(text, n => {
  for (const m of [...n.data.matchAll(LINES)].reverse()) {   // from the last one: the text node is cut
    const next = n.nextSibling, last = THEN_LISTING.test(n.data.slice(m.index + m[0].length));
    const id = last && next?.matches?.('a[href^="#lst-"]') ? next.hash.slice(1) : current;
    const from = +m[2], to = m[3] ? +m[3] : 0;
    if (!id || Math.max(from, to) > listing(id).length) continue;
    const range = document.createRange(), a = document.createElement('a'), at = m.index + m[0].length - m[1].length;
    range.setStart(n, at); range.setEnd(n, at + m[1].length);
    a.href = link(id, from, to); a.className = 'line';
    range.surroundContents(a);
  }
});

// To the lines, and back.
const back = document.createElement('button');
back.type = 'button'; back.className = 'back-to-text'; back.hidden = true;
back.textContent = t('↩ Back to the text', '↩ Revenir au texte');
back.onclick = () => history.back();
document.body.append(back);
let origin = null;   // the link that was followed
const seen = new IntersectionObserver(entries => { back.hidden = entries.at(-1).isIntersecting; });

function mark() {
  document.querySelectorAll('.l.here').forEach(l => l.classList.remove('here'));
  const m = location.hash.match(HASH);
  const lines = m ? [...listing(m[1])].slice(m[2] - 1, m[3] ?? m[2]) : [];
  lines.forEach(l => l.classList.add('here'));
  return lines;
}
function show() {
  const lines = mark();
  if (!lines.length) return;
  const top = lines[0].getBoundingClientRect().top, bottom = lines.at(-1).getBoundingClientRect().bottom;
  if (top >= 0 && bottom <= innerHeight) return;
  scrollBy({ top: top - Math.max(innerHeight * .15, (innerHeight - bottom + top) / 2), behavior: 'instant' });
}
document.addEventListener('click', e => {
  const a = e.target.closest?.('a.line');
  if (!a || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  history.replaceState({ y: scrollY }, '');
  history.pushState(null, '', a.hash);
  seen.disconnect();
  origin?.classList.remove('from');
  origin = a;
  show();
  seen.observe(a);
});
addEventListener('popstate', e => {
  mark();
  seen.disconnect();
  back.hidden = true;
  if (e.state?.y === undefined) return;
  scrollTo({ top: e.state.y, behavior: 'instant' });
  origin?.classList.add('from');
  origin?.focus({ preventScroll: true });
});
// once the additions are in place
export const showLines = show;
