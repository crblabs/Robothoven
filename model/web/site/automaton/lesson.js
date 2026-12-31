// The lesson. One entry per step: `t` title, `s` sentence, `pic` drawing, `slide` slider label, `v` slider start.
// `algos` are only shown on demand. The first one is Robothoven's choice.
const AX = 'https://arxiv.org/abs/', EN = 'https://en.wikipedia.org/wiki/';
const wiki = page => ['Wikipedia', EN + page], paper = (year, id) => [`Paper (${year})`, AX + id];
const NORM = wiki('Normalization_(machine_learning)'), ATT = wiki('Attention_(machine_learning)'), GRAD = wiki('Stochastic_gradient_descent'), TR = wiki('Transformer_(deep_learning)'), RES = wiki('Residual_neural_network');
const STEPS = [
  { c: '#cfc6b2', t: 'Turn the note into numbers', s: 'A machine can only calculate. So each note becomes a list of numbers.', tech: 'embedding', pic: 'numbers', slide: 'Note', v: .5,
    algos: [{ n: 'Embedding', idea: 'One list of numbers per note, learned during training. Robothoven uses 256 numbers.', good: 'Notes that behave alike end up close together.', bad: 'At the start, the lists mean nothing.', links: [wiki('Word_embedding')] }] },
  { c: '#e3bf62', t: 'Listen to the notes before', s: 'To guess what comes next, each note looks back at the earlier ones and picks those that matter.', tech: 'attention', pic: 'listen', slide: 'Note', v: .8,
    algos: [{ n: 'Multi-head', idea: 'Several ears listen at once, and each can follow something different.', good: 'Hears the whole past.', bad: 'Slow to compute when the piece gets long.', links: [paper(2017, '1706.03762'), ATT] },
      { n: 'Sliding window', kind: 'window', idea: 'Listen only to the most recent notes.', good: 'Fast, even on a long piece.', bad: 'Forgets the opening theme.', links: [paper(2020, '2004.05150'), ATT] },
      { n: 'GQA', kind: 'gqa', idea: 'The ears share one set of index cards about the past.', good: 'Needs less memory.', bad: 'Very slightly less accurate.', links: [paper(2023, '2305.13245'), TR] }] },
  { c: '#8fb8d4', t: 'Know the order', s: 'Listening alone does not say which note came first. So each note is also told its place.', tech: 'position', pic: 'order', slide: 'Move', v: 0,
    algos: [{ n: 'RoPE', idea: 'Each note turns like a clock hand. The angle between two hands gives their distance.', good: 'A motif is recognised anywhere in the piece.', bad: 'Less reliable on pieces longer than those it learned from.', links: [paper(2021, '2104.09864'), TR] },
      { n: 'Learned position', kind: 'learned', idea: 'One badge for each place, learned by heart.', good: 'Very simple.', bad: 'Lost beyond the last place it learned.', links: [paper(2017, '1706.03762'), TR] },
      { n: 'ALiBi', kind: 'alibi', idea: 'The further away a note is, the less it is heard.', good: 'Nothing to learn.', bad: 'An old theme becomes hard to find again.', links: [paper(2021, '2108.12409'), TR] }] },
  { c: '#dd8f7c', t: 'Set the volume', s: 'After many calculations, the numbers become huge or tiny. They are brought back to a good size before each one.', tech: 'normalisation', pic: 'volume', slide: 'Volume', v: .9,
    algos: [{ n: 'RMSNorm', idea: 'Bring the numbers back to a fixed size.', good: 'Simple and fast.', bad: 'Makes the machine more stable, not smarter.', links: [paper(2019, '1910.07467'), NORM] },
      { n: 'LayerNorm', kind: 'layernorm', idea: 'Centre the numbers around zero, then bring them back to a fixed size.', good: 'Very stable.', bad: 'One more calculation for almost the same result.', links: [paper(2016, '1607.06450'), NORM] },
      { n: 'QK-norm', kind: 'qknorm', idea: 'Set the volume inside the listening step as well. Robothoven uses it on top of RMSNorm.', good: 'The listening does not get stuck on a single note.', bad: 'A note can no longer insist by shouting louder.', links: [paper(2020, '2010.04245'), NORM] }] },
  { c: '#dba6ba', t: 'Think', s: 'After listening, each note does its own calculation. Gates let some numbers through and block others.', tech: 'neural network', pic: 'think', slide: 'Change', v: .3,
    algos: [{ n: 'SwiGLU', idea: 'One calculation gives the number, another decides whether the gate opens.', good: 'More flexible.', bad: 'One more calculation to do.', links: [paper(2020, '2002.05202'), wiki('Swish_function')] },
      { n: 'GELU', kind: 'gelu', idea: 'A single rule decides what gets through.', good: 'Simpler.', bad: 'Slightly less accurate on large models.', links: [paper(2016, '1606.08415'), wiki('Activation_function')] },
      { n: 'Experts', kind: 'experts', idea: 'Many specialists, but only a few work on each note.', good: 'A big machine for little calculation.', bad: 'Every specialist has to stay in memory.', links: [paper(2017, '1701.06538'), wiki('Mixture_of_experts')] }] },
  { c: '#b0a4d6', t: 'Do it again, 8 times', s: 'Listening, then thinking: that is one layer. Robothoven stacks 8 of them, and each adds its own touch.', tech: 'layers', pic: 'repeat', slide: 'Layers', v: .45,
    algos: [{ n: 'With a direct path', idea: 'Each layer adds its touch to the note without replacing it.', good: 'Many layers can be stacked.', bad: 'All the layers write in the same place.', links: [paper(2015, '1512.03385'), RES] },
      { n: 'Without a direct path', kind: 'none', idea: 'Each layer replaces everything with its own version.', good: 'Shows what the direct path is for.', bad: 'The message gets lost along the way.', links: [paper(2015, '1512.03385'), RES] }] },
  { c: '#8fc2a2', t: 'Choose the note', s: 'The machine gives each note a chance, then draws one at random. That is what the “Boldness” setting in The Composer changes.', tech: 'temperature', pic: 'choose', slide: 'Boldness', v: .4, draw: true,
    algos: [{ n: 'Temperature', idea: 'Widen or flatten the gaps between the notes.', good: 'A single knob, and you hear it right away.', bad: 'Too low, it repeats itself. Too high, it plays wrong notes.', links: [wiki('Softmax_function')] },
      { n: 'Top-p', kind: 'topp', slide: 'Keep', idea: 'Throw out the most unlikely notes before the draw. Robothoven uses both.', good: 'Avoids absurd notes.', bad: 'Can also rule out a lovely surprise.', links: [paper(2019, '1904.09751'), wiki('Top-p_sampling')] }] },
  { c: '#dfa56b', t: 'Learn from mistakes', s: 'At first, it plays at random. It is shown real pieces, it guesses, it is corrected. Thousands of times.', tech: 'training', pic: 'learn', slide: 'Tries', v: .1,
    algos: [{ n: 'AdamW', kind: 'adamw', idea: 'Each setting gets a correction made to its own measure.', good: 'Almost always works.', bad: 'Needs more memory.', links: [paper(2017, '1711.05101'), GRAD] },
      { n: 'SGD', kind: 'sgd', idea: 'The same rule for every setting.', good: 'The simplest.', bad: 'Slow for this kind of machine.', links: [GRAD] },
      { n: 'Muon', kind: 'muon', idea: 'Look at all the settings together, and move equally in every direction.', good: 'Often learns faster.', bad: 'More complicated, and not suited to every setting.', links: [paper(2025, '2502.16982'), GRAD] }] },
];
{
  const $ = i => document.getElementById(i), LAST = STEPS.length + 1;
  let at = 0, algo = null, v = 0;
  const play = tune => { const A = play.a ||= new AudioContext(); A.resume(); play.g?.gain.setTargetAtTime(0, A.currentTime, .03); const m = play.g = A.createGain(); m.gain.value = .5; m.connect(A.destination);
    tune.forEach((p, i) => [[1, .5], [2, .18], [3, .07]].forEach(([k, g]) => { const t = A.currentTime + .08 + i * .36, o = A.createOscillator(), e = A.createGain(); o.frequency.value = 440 * 2 ** ((p - 69) / 12) * k; e.gain.setValueAtTime(0, t); e.gain.linearRampToValueAtTime(g, t + .008); e.gain.exponentialRampToValueAtTime(.001, t + 1.2 / k); o.connect(e).connect(m); o.start(t); o.stop(t + 1.3); })); };
  const frame = (label, extra = '') => `<div class="pic"><svg id="svg" viewBox="0 0 360 200" aria-hidden="true"></svg><p id="say" aria-live="polite"></p>${label ? `<label>${label}<input type="range" id="slide" min="0" max="1" step=".01" value="${v}"></label>` : ''}${extra}</div>`;
  function paint(name) { const [svg, say] = PIC[name](v, algo?.kind); $('svg').innerHTML = svg; $('say').textContent = say; const b = $('slide')?.parentNode; if (b) { b.hidden = name === 'learn' && !!algo; b.firstChild.textContent = algo?.slide || STEPS[at - 1].slide; } }
  function card(s) {
    const a = algo || s.algos[0];
    $('algo').innerHTML = (s.algos.length > 1 ? `<div class="opts">${s.algos.map((x, i) => `<button id="a-${i}" data-a="${i}" aria-pressed="${x === a}">${x.n}</button>`).join('')}</div>` : '') + `<h2>${a.n}</h2><p>${a.idea}</p><ul class="pros"><li>${a.good}</li><li class="no">${a.bad}</li></ul><div class="links">${a.links.map(([t, u]) => `<a href="${u}">${t}</a>`).join('')}</div>`;
  }
  function draw() {
    document.documentElement.scrollTop = 0; algo = null;
    $('map').innerHTML = STEPS.map((s, i) => `<button id="m-${i + 1}" data-go="${i + 1}" style="--c:${s.c}" class="${i + 1 <= at ? 'done' : ''}" aria-label="Step ${i + 1}: ${s.t}" ${i + 1 === at ? 'aria-current="step"' : ''}><i></i></button>`).join('');
    $('back').hidden = !at; $('next').textContent = !at ? 'Start' : at === LAST ? 'Listen to Robothoven' : at === LAST - 1 ? 'See the whole machine' : 'Next';
    const m = $('screen');
    if (!at) { m.innerHTML = `<div class="step"><div><h1>How does an AI write music?</h1><p>It guesses the next note. Then it does it again.</p><p>Follow a note through the machine, in 8 small steps.</p></div>${frame('', '<button id="hear">Listen</button>').replace('class="pic"', 'class="pic" style="--c:#e3bf62"')}</div><p class="foot"><a href="/privacy">Privacy</a> · <a href="https://github.com/crblabs/Robothoven">Code on GitHub</a></p>`; paint('intro'); return; }
    if (at === LAST) {
      const b = (i, t, n) => `<a href="#step-${i}" style="--c:${STEPS[i - 1].c}"><b>${t}</b><span>${n}</span></a>`;
      m.innerHTML = `<div class="step"><div><h1>This is the whole machine</h1><p>This assembly is called a Transformer. It is Robothoven's architecture: a note goes in at the top, the next one comes out at the bottom.</p><p>Swap a block and you change the algorithm. The machine stays the same.</p></div><div class="stack">${b(1, 'Numbers', 'Embedding')}<div class="loop"><b>8 times in a row</b>${b(4, 'Volume', 'RMSNorm')}${b(2, 'Listen', 'Multi-head, QK-norm')}${b(3, 'Order, while listening', 'RoPE')}${b(4, 'Volume', 'RMSNorm')}${b(5, 'Think', 'SwiGLU')}</div>${b(4, 'Volume', 'RMSNorm')}${b(7, 'Choose', 'Temperature, top-p')}</div></div>`; return;
    }
    const s = STEPS[at - 1]; v = s.v;
    m.innerHTML = `<div class="step"><div><h1>${s.t}</h1><p>${s.s}</p><p class="tech">The technical word: ${s.tech}</p></div>${frame(s.slide, s.draw ? '<button id="draw">Draw a note</button>' : '').replace('class="pic"', `class="pic" style="--c:${s.c}"`)}</div><details id="more"><summary>${s.algos.length > 1 ? 'See the possible algorithms' : 'Learn more'}</summary><div id="algo"></div></details>`;
    paint(s.pic); card(s);
    $('more').addEventListener('toggle', () => { algo = $('more').open ? s.algos[0] : null; paint(s.pic); card(s); });
  }
  const go = n => { location.hash = n ? n === LAST ? 'machine' : 'step-' + n : 'start'; };
  const route = () => { const h = location.hash.slice(1), n = +h.replace('step-', ''); at = h === 'machine' ? LAST : n > 0 && n < LAST ? n : 0; draw(); };
  document.addEventListener('click', e => {
    const t = e.target.closest('button'); if (!t) return; const s = STEPS[at - 1];
    if (t.id === 'next') at === LAST ? location.href = '/composer' : go(at + 1);
    else if (t.id === 'back') go(at - 1);
    else if (t.dataset.go) go(+t.dataset.go);
    else if (t.id === 'hear') play(TUNE);
    else if (t.dataset.a) { algo = s.algos[+t.dataset.a]; card(s); paint(s.pic); $(t.id).focus({ preventScroll: true }); }
    else if (t.id === 'draw') { let r = Math.random() * PIC.p.reduce((a, b) => a + b), i = 0; while (i < 6 && (r -= PIC.p[i]) > 0) i++; if (!PIC.p[i]) i = 0; play([...TUNE, [60, 62, 64, 65, 67, 69, 71][i]]); $('say').textContent = `It drew ${['C', 'D', 'E', 'F', 'G', 'A', 'B'][i]}.${i ? '' : ' Just like Beethoven.'}`; }
  });
  document.addEventListener('input', e => { if (e.target.id === 'slide') { v = +e.target.value; paint(STEPS[at - 1].pic); } });
  // The previous version kept a list of experiments here. This one stores nothing, so clear it.
  try { localStorage.removeItem('robothoven-esquisses'); } catch {}
  addEventListener('hashchange', route); route();
}
