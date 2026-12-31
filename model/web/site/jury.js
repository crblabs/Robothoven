// Background thread: downloads the two judges at the first piece, then gives an opinion on each piece.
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
    const found = judge(await ready, notes), best = found ? Math.max(...found.who) : 0;
    postMessage({ seed, real: found?.real ?? null, best, name: found && CLASSES[found.who.indexOf(best)] });
  } catch (e) { ready = undefined; postMessage({ seed, error: e.message }); }
};
