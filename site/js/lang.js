// The language of the page: t(English, French).
const fr = document.documentElement.lang.startsWith('fr');
export const t = (english, french) => fr ? french : english;
// The line under a board: who leads, who won.
export const points = (b, w) => t(`Black ${b}, White ${w}`, `Noirs ${b}, Blancs ${w}`);
