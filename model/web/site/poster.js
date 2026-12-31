// Draws a piece as a concert poster: time turns clockwise from the top, low notes are near the centre,
// and the harder a note is played, the thicker its arc. Notes are [start, length, pitch, velocity].
const GROUNDS = { Beethoven: '#ff4a1c', Bach: '#e0a100', Mozart: '#ff74b1', Chopin: '#4b91ff', Debussy: '#14b184', Liszt: '#a684ff' };
const TURN = 2 * Math.PI * .97;
// The pitch drawn on the edge: near the highest note of the piece, so that every wheel fills its poster.
export const reach = notes => notes.reduce((top, n) => Math.max(top, n[2] - 4), 72);
export const FEATURED = Object.keys(GROUNDS);
export const surname = name => name.split(',')[0].replaceAll('_', ' ');
export const ground = last => GROUNDS[last] ?? Object.values(GROUNDS)[[...last].reduce((n, c) => n + c.charCodeAt(0), 0) % FEATURED.length];

export function arcs(g, notes, { x, y, r, total = 30, now = 0, ink = '#111', played = '#fff', inner = .13, top = 104 }) {
  const angle = t => t / total * TURN - Math.PI / 2;
  for (const [start, length, pitch, velocity] of notes) {
    const on = now > start, sounding = on && now < start + length;
    g.beginPath();
    g.arc(x, y, r * (inner + (1 - inner) * (pitch - 24) / (top - 24)), angle(start), angle(start + Math.min(Math.max(length, .16), 4)));
    g.strokeStyle = on ? played : ink;
    g.lineWidth = r * (.008 + .032 * (velocity / 127) ** 1.5) * (sounding ? 1.7 : 1);
    g.stroke();
  }
}
// Before the first piece: five rings, like the five lines of a staff. They fill up while the model downloads.
export function rings(g, { x, y, r, part = 1 }) {
  g.strokeStyle = '#111'; g.lineWidth = r * .02;
  for (let i = 0; i < 5; i++) for (const [alpha, to] of [[.22, 1], [1, part]]) {
    if (!to) continue;
    g.globalAlpha = alpha; g.beginPath(); g.arc(x, y, r * (.4 + i * .14), -Math.PI / 2, -Math.PI / 2 + to * 2 * Math.PI); g.stroke();
  }
  g.globalAlpha = 1;
}
// The moment of the piece under a point of the poster, from 0 to 1.
export const moment = (dx, dy) => Math.min(((Math.atan2(dy, dx) + Math.PI / 2 + 2 * Math.PI) % (2 * Math.PI)) / TURN, 1);
export function fit(canvas) {
  const d = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight, g = canvas.getContext('2d');
  if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(h * d); }
  g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
  return { g, w, h };
}
