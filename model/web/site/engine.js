// Runs the model in the page: same rules as generate.py, one token at a time.
export const NOTE0 = 64, ONSET0 = 1120, DUR0 = 1620, VOCAB = 2120, SEG = 3, CONTEXT = 2048;

function widen(half) {                      // float16 to float32
  const out = new Float32Array(half.length), bits = new Uint32Array(out.buffer);
  for (let i = 0; i < half.length; i++) {
    const h = half[i], e = h >> 10 & 31, m = h & 1023, s = (h & 32768) << 16;
    if (e) bits[i] = s | (e + 112) << 23 | m << 13;
    else out[i] = (s ? -1 : 1) * m * 2 ** -24;
  }
  return out;
}

export const loadModel = async (wasm, info, blob) => (await load(wasm, info, widen(new Uint16Array(blob)))).step;
// weights: float32, at the offsets of info.tensors. `context` is the longest passage, in tokens.
export async function load(wasm, info, weights, context = CONTEXT) {
  const { layers, dim, heads, hidden, norm, ffn, position, mixer, qk_norm } = info.config, hd = dim / heads;
  if (norm !== 'rms' || ffn !== 'swiglu' || position !== 'rope' || mixer !== 'attention' || !qk_norm) throw Error('variante non prise en charge');
  const cacheSize = layers * context * dim, scratch = 7 * dim + 2 * hidden + context + 8, base = 131072;
  const sizes = [weights.length, context * hd, cacheSize, cacheSize, scratch, VOCAB, layers * 8, layers * dim];
  let at = base; const place = sizes.map(n => { const here = at; at += Math.ceil(n / 4) * 16; return here; });
  const memory = new WebAssembly.Memory({ initial: Math.ceil(at / 65536) + 1 });
  const { exports } = (await WebAssembly.instantiate(wasm, { env: { memory } })).instance ?? {};
  const [W, CS, K, V, TMP, OUT, PTR, ALL] = place, f32 = new Float32Array(memory.buffer), u32 = new Uint32Array(memory.buffer);
  f32.set(weights, W / 4);
  for (let p = 0; p < context; p++) for (let i = 0; i < hd / 2; i++) {
    const angle = p * 10000 ** (-i / (hd / 2));
    f32[CS / 4 + p * hd + i] = Math.cos(angle); f32[CS / 4 + p * hd + hd / 2 + i] = Math.sin(angle);
  }
  const ptr = name => { if (!info.tensors[name]) throw Error('poids manquant : ' + name); return W + info.tensors[name].offset * 4; };
  const parts = ['norm1', 'mixer.qkv', 'mixer.q_norm', 'mixer.k_norm', 'mixer.down', 'norm2', 'ffn.up', 'ffn.down'];
  for (let l = 0; l < layers; l++) parts.forEach((p, i) => u32[PTR / 4 + l * 8 + i] = ptr(`blocks.${l}.${p}.weight`));
  const embed = ptr('embed.weight'), last = ptr('norm.weight');
  const run = (token, pos, all) => exports.step(token, pos, layers, dim, heads, hidden, VOCAB, context, embed, last, PTR, CS, K, V, TMP, OUT, all);
  return {
    step: (token, pos) => { run(token, pos, 0); return f32.subarray(OUT / 4, OUT / 4 + VOCAB); },       // scores of the next token
    trace: (token, pos) => { run(token, pos, ALL); return f32.subarray(ALL / 4, ALL / 4 + layers * dim); },   // output of every block
  };
}

export function random(seed) {              // mulberry32
  return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}

function sample(logits, from, to, seg, rng, temperature, topP) {
  const c = [];
  let top = -Infinity, sum = 0;
  for (let i = from; i < to; i++) { c.push([i, logits[i]]); top = Math.max(top, logits[i]); }
  if (seg) { c.push([SEG, logits[SEG]]); top = Math.max(top, logits[SEG]); }
  for (const x of c) sum += x[1] = Math.exp((x[1] - top) / temperature);
  c.sort((a, b) => b[1] - a[1]);
  let kept = 0, n = 0;
  while (n < c.length && kept < topP * sum) kept += c[n++][1];
  let r = rng() * kept;
  for (let i = 0; i < n; i++) if ((r -= c[i][1]) <= 0) return c[i][0];
  return c[n - 1][0];
}

// Calls onNote([start, length, pitch, velocity]) as soon as each note is complete.
export function* compose(step, composer, seed, { seconds = 30, temperature = 1.05, topP = .95 } = {}) {
  const rng = random(seed);
  step(1, 0);
  let logits = step(composer, 1), last = composer, seg = 0, onset = 0, silent = 0, note = null;
  for (let pos = 2; pos < CONTEXT; pos++) {
    const x = last >= NOTE0 && last < ONSET0 ? sample(logits, ONSET0 + onset, DUR0, false, rng, temperature, topP)   // time never goes back
      : last >= ONSET0 && last < DUR0 ? sample(logits, DUR0, VOCAB, false, rng, temperature, topP)
        : sample(logits, NOTE0, ONSET0, silent < 1, rng, temperature, topP);                                         // at most one empty segment
    if (x === SEG) { seg++; onset = 0; silent += last === SEG; }
    else if (x < ONSET0) note = x - NOTE0;
    else if (x < DUR0) { onset = x - ONSET0; silent = 0; }
    else yield [seg * 5 + onset / 100, (x - DUR0 + 1) / 100, Math.floor(note / 12) + 21, note % 12 * 11 + 5];
    last = x;
    if (seg * 5 + onset / 100 >= seconds) return;
    logits = step(x, pos);
  }
}
