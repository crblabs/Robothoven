// Background thread: downloads the two judges at the first piece, then scores each piece.
import { CLASSES, judge, loadJudge } from './judge.js';
const get = async url => { const r = await fetch(url); if (!r.ok) throw Error(`${url}: ${r.status}`); return r; };
let ready;
const start = async () => {
  const [wasm, info, blob] = await Promise.all([get('engine.wasm').then(r => r.arrayBuffer()), get('judge.json').then(r => r.json()), get('judge.bin').then(r => r.arrayBuffer())]);
  const one = async name => ({ temperature: info[name].temperature, run: await loadJudge(wasm, info[name], blob) });
  return { composer: await one('composer'), real: await one('real') };
};
onmessage = async ({ data: { seed, notes } }) => {
  try {
    ready ??= start();
    const found = judge(await ready, notes);
    postMessage({ seed, real: found?.real ?? null, parts: found?.parts, styles: found?.who.map((p, i) => [CLASSES[i], p]) });
  } catch (e) { ready = undefined; postMessage({ seed, error: e.message }); }
};
