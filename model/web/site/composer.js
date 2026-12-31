// Background thread: downloads the model once, then composes on request.
import { compose, loadModel } from './engine.js';

const get = async url => { const r = await fetch(url); if (!r.ok) throw Error(`${url} : ${r.status}`); return r; };
async function download(url, size) {
  const reader = (await get(url)).body.getReader(), out = new Uint8Array(size);
  let at = 0, shown = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, at); at += value.length;
    if (at - shown > size / 50) { shown = at; postMessage({ progress: at / size }); }
  }
  if (at !== size) throw Error('téléchargement incomplet');
  return out.buffer;
}
const model = (async () => {
  const [info, wasm] = await Promise.all([get('model.json').then(r => r.json()), get('engine.wasm').then(r => r.arrayBuffer())]);
  const values = Object.values(info.tensors).reduce((n, t) => n + t.shape.reduce((a, b) => a * b), 0);
  const step = await loadModel(wasm, info, await download('model.bin', values * 2));
  postMessage({ ready: info.composers, model: info.checkpoint });
  return step;
})();
model.catch(e => postMessage({ error: e.message }));

onmessage = async ({ data }) => {
  try {
    const step = await model;
    let notes = [], sent = performance.now();
    for (const note of compose(step, data.composer, data.seed, data)) {
      if (note[0] < 30) notes.push(note);
      if (notes.length && performance.now() - sent > 150) { postMessage({ notes }); notes = []; sent = performance.now(); }
    }
    if (notes.length) postMessage({ notes });
    postMessage({ done: true });
  } catch (e) { postMessage({ error: e.message }); }
};
