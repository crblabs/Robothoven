// The two style judges, in a background thread: same rules as judge/score.py and judge/net.py.
import { DUR0, NOTE0, ONSET0, SEG, load } from './engine.js';

const VIEW = 20000, MAX_NOTES = 384, UNKNOWN = 4, HIDDEN_LEVEL = 6, LONGEST = 1200;
export const CLASSES = ['Bach', 'Beethoven', 'Brahms', 'Chopin', 'Debussy', 'Fauré', 'Haydn', 'Joplin', 'Liszt', 'Mendelssohn', 'Mozart',
  'Prokofiev', 'Rachmaninoff', 'Satie', 'Scarlatti', 'Schubert', 'Schumann', 'Scriabin', 'Tchaikovsky', 'other'];
const clip = (x, low, high) => Math.min(Math.max(x, low), high);
const rint = x => { const n = Math.floor(x), d = x - n; return d > .5 || (d === .5 && n % 2) ? n + 1 : n; };        // as numpy: halves go to the even side

// The start, the middle and the end: 20 s each when the piece is long enough. Notes: [start, length, pitch, velocity] in seconds.
export function views(notes) {
  const n = notes.map(([s, d, p, v]) => [s * 1000, d * 1000, p, v]), room = Math.max(n.at(-1)[0] - VIEW, 0);
  return [...new Set([0, room / 2, room])].map(from => n.filter(x => x[0] >= from && x[0] < from + VIEW)).filter(v => v.length >= 16);
}
export function tokens(view, loud) {
  const first = view[0][0], rows = view.map(([s, d, p, v]) => [rint((s - first) / 10), clip(rint(d / 10), 1, 500), p, Math.min(Math.floor(v / 11), 11)])
    .sort((a, b) => a[0] - b[0] || a[2] - b[2]).slice(0, MAX_NOTES), out = [UNKNOWN];
  let part = 0;
  for (const [step, length, pitch, level] of rows) {
    for (; part < Math.floor(step / 500); part++) out.push(SEG);
    out.push(NOTE0 + (pitch - 21) * 12 + (loud ? level : HIDDEN_LEVEL), ONSET0 + step % 500, DUR0 + length - 1);
  }
  return out;
}
const softmax = x => { const top = Math.max(...x), e = x.map(v => Math.exp(v - top)), sum = e.reduce((a, b) => a + b); return e.map(v => v / sum); };

export async function loadJudge(wasm, info, blob) {
  const tensors = {}, parts = {}; let size = 0;
  for (const [name, t] of Object.entries(info.tensors)) {            // 8 bits to float32
    const n = t.shape.reduce((a, b) => a * b, 1), rows = t.shape[0], out = new Float32Array(n);
    if (t.bits === 32) out.set(new Float32Array(blob, t.at, n));
    else {
      const scale = new Float32Array(blob, t.at, rows), small = new Int8Array(blob, t.at + rows * 4, n), cols = n / rows;
      for (let i = 0; i < n; i++) out[i] = small[i] * scale[i / cols | 0];
    }
    parts[name] = out;
    if (name.startsWith('body.')) { tensors[name.slice(5)] = { offset: size, data: out }; size += Math.ceil(n / 4) * 4; }
  }
  const weights = new Float32Array(size);
  for (const t of Object.values(tensors)) { weights.set(t.data, t.offset); delete t.data; }
  const { trace } = await load(wasm, { config: info.config, tensors }, weights, LONGEST), { layers, dim } = info.config;
  const share = softmax([...parts.mix]), norm = parts['norm.weight'], pool = parts['pool.weight'], bias = parts['pool.bias'][0];
  const head = parts['head.weight'], shift = parts['head.bias'];
  return list => {                                                   // tokens of one passage -> raw scores
    const kept = [], look = [];
    const unit = (x, from) => { let s = 0; for (let i = 0; i < dim; i++) s += x[from + i] ** 2; return 1 / Math.sqrt(s / dim + 1e-5); };
    list.forEach((token, pos) => {
      const all = trace(token, pos), h = new Float32Array(dim);
      for (let l = 0; l < layers; l++) { const k = share[l] * unit(all, l * dim); for (let i = 0; i < dim; i++) h[i] += k * all[l * dim + i]; }
      const k = unit(h, 0); let s = bias;
      for (let i = 0; i < dim; i++) { h[i] *= k * norm[i]; s += h[i] * pool[i]; }
      kept.push(h); look.push(s);
    });
    const attention = softmax(look), both = new Float32Array(2 * dim);
    kept.forEach((h, t) => { for (let i = 0; i < dim; i++) { both[i] += h[i] * attention[t]; both[dim + i] += h[i] / kept.length; } });
    return [...shift].map((b, o) => { let s = b; for (let i = 0; i < 2 * dim; i++) s += head[o * 2 * dim + i] * both[i]; return s; });
  };
}
// real: does it sound like a real recording? parts: the same for each view. who: one probability per class.
export function judge({ composer, real }, notes) {
  const mean = lists => lists[0].map((_, i) => lists.reduce((s, l) => s + l[i], 0) / lists.length), v = notes.length < 16 ? [] : views(notes);
  if (!v.length) return null;
  const ask = (j, loud) => v.map(view => softmax(j.run(tokens(view, loud)).map(x => x / j.temperature))), parts = ask(real, true).map(p => p[1]);
  return { real: parts.reduce((a, b) => a + b) / parts.length, parts, who: mean(ask(composer, false)) };
}
