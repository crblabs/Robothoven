// node web/test.mjs: the browser engine must give the same scores as model.py.
import { readFileSync } from 'node:fs';
import { compose, loadModel } from './site/engine.js';
const read = f => readFileSync(new URL(f, import.meta.url)), bin = read('site/model.bin');
const info = JSON.parse(read('site/model.json')), ref = JSON.parse(read('reference.json'));
const step = await loadModel(read('site/engine.wasm'), info, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length));
let worst = 0, stride = ref.logits.length === ref.tokens.length ? 1 : 25;
ref.tokens.forEach((t, i) => { const l = step(t, i); if (i % stride === 0) ref.logits[i / stride].forEach((x, j) => worst = Math.max(worst, Math.abs(x - l[j]))); });
console.log('largest score difference', worst.toFixed(5));
if (!(worst < .01)) process.exit(1);
for (const temperature of [.95, 1.05]) for (const seed of [1, 2]) {
  const t = performance.now(), notes = [...compose(step, info.composers['Beethoven,_Ludwig_van'] ?? 4, seed, { temperature })];
  console.log(`audace ${temperature}, seed ${seed}: ${notes.length} notes, last at ${notes.at(-1)?.[0]} s, ${((performance.now() - t) / 1000).toFixed(1)} s`);
}
