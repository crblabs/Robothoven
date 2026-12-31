// Moving drawings, 360 x 200. PIC[name](v, kind) returns [svg, sentence]; v is the slider, from 0 to 1.
// Everything follows the same eight notes: the start of the Ode to Joy.
const TUNE = [64, 64, 65, 67, 67, 65, 64, 62], NAMES = ['E', 'E', 'F', 'G', 'G', 'F', 'E', 'D'];
const K = '#1d2430', RED = '#8c1c2b', GREEN = '#2c6b4f', GREY = '#8b909a', PALE = '#ddd8cb';
const X = i => 28 + i * 43.5, up = p => (p - 60) * 7;
const text = (x, y, s, c = K, a = 'middle') => `<text x="${x}" y="${y}" text-anchor="${a}" style="fill:${c}">${s}</text>`;
const box = (x, y, w, h, c, r = 4) => `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(0, h).toFixed(1)}" rx="${r}" fill="${c}"/>`;
const bar = (x1, y1, x2, y2, c, w = 3) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="${w}" stroke-linecap="round"/>`;
const probs = a => { const m = Math.max(...a), e = a.map(x => Math.exp(x - m)), s = e.reduce((x, y) => x + y); return e.map(x => x / s); };
const signed = (vals, x0, mid, c, step = 19, max = 62) => bar(x0 - 3, mid, x0 + vals.length * step - 4, mid, PALE, 2) + vals.map((v, i) => { const h = Math.min(max, Math.abs(v) * 26), over = Math.abs(v) * 26 > max; return box(x0 + i * step, v > 0 ? mid - h : mid, step - 5, h, over ? RED : c, 3); }).join('');
const notes = (y, color) => TUNE.map((p, i) => box(X(i) - 15, y - up(p), 30, 11, color(i), 5)).join('');
const RAW = [.9, -.4, 1.3, .5, -.8, 1.6, .2, .7];

const PIC = {
  intro() {
    const x = i => 26 + i * 38.5;
    return [TUNE.map((n, i) => box(x(i) - 14, 120 - up(n), 28, 11, K, 5) + text(x(i), 160, NAMES[i], GREY)).join('') + box(x(8) - 15, 84, 30, 34, '#e3bf62', 7) + `<text x="${x(8)}" y="109" text-anchor="middle" style="fill:${RED};font-size:22px">?</text>`, 'Ode to Joy. Guess what comes next: that is exactly what the machine does.'];
  },

  numbers(v) {
    const i = Math.round(v * 4), p = [60, 62, 64, 65, 67][i], n = ['C', 'D', 'E', 'F', 'G'][i];
    const vals = Array.from({ length: 12 }, (_, k) => 1.9 * Math.sin((p - 60) * (.12 + .045 * k) + k * 1.9));
    return [box(18, 88, 62, 24, K, 8) + `<text x="49" y="105" text-anchor="middle" style="fill:#fffdf8;font-size:16px">${n}</text>` + text(100, 107, '→') + signed(vals, 122, 100, '#b98a1e', 19, 80), `This is what ${n} looks like to the machine. Neighbouring notes get similar lists.`];
  },

  listen(v, kind) {
    const now = 2 + Math.round(v * 5), y = i => 158 - up(TUNE[i]);
    const w = probs(TUNE.slice(0, now).map((p, j) => kind === 'window' && now - j > 2 ? -99 : -Math.abs(p - TUNE[now]) * .8 - (now - j) * .05));
    const s = w.map((a, j) => a > .02 ? `<path d="M${X(now)} ${y(now) - 4}Q${(X(now) + X(j)) / 2} ${y(now) - 34 - (now - j) * 15} ${X(j)} ${y(j) - 4}" fill="none" stroke="${RED}" stroke-width="${(1.5 + a * 13).toFixed(1)}" stroke-linecap="round" opacity=".75"/>` : '').join('');
    return [s + notes(158, i => i === now ? RED : i < now ? K : PALE) + TUNE.map((p, i) => text(X(i), 190, NAMES[i], i <= now ? K : GREY)).join(''),
      { window: 'It only hears the last 2 notes. The beginning is forgotten.', gqa: 'Same listening, with less to keep in memory.' }[kind] || 'The thicker the line, the more that note counts.'];
  },

  order(v, kind) {
    const shift = Math.round(v * 8), y = 118; let s = notes(76, i => i === 2 || i === 5 ? RED : K);
    for (let i = 0; i < 8; i++) {
      const n = i + shift, on = i === 2 || i === 5;
      if (kind === 'learned') s += n < 8 ? box(X(i) - 16, y - 16, 32, 32, '#8fb8d4', 8) + text(X(i), y + 5, n + 1) : `<rect x="${X(i) - 15}" y="${y - 15}" width="30" height="30" rx="8" fill="none" stroke="${RED}" stroke-width="2.5" stroke-dasharray="4 4"/>` + text(X(i), y + 5, '?', RED);
      else if (kind === 'alibi') { const h = 44 * .7 ** (7 - i); s += box(X(i) - 12, y + 18 - h, 24, h, '#8fb8d4', 5); }
      else { const a = n * .5 - Math.PI / 2; s += `<circle cx="${X(i)}" cy="${y}" r="17" fill="none" stroke="${on ? RED : GREY}" stroke-width="3"/>` + bar(X(i), y, X(i) + 12 * Math.cos(a), y + 12 * Math.sin(a), on ? RED : K, 4); }
      s += text(X(i), 164, n + 1, GREY);
    }
    return [s + text(180, 188, 'place in the piece', GREY), kind === 'learned' ? (shift ? 'Past the places it has learned, the machine is lost.' : 'One badge per place, learned by heart.') : kind === 'alibi' ? 'The last note hears its neighbours well, and the oldest ones barely.' : 'Move the passage: every hand turns, but the gap between the two red ones stays the same.'];
  },

  volume(v, kind) {
    if (kind === 'qknorm') {
      const p = probs([.4, .9, .2, 1, .6, .8].map(a => a * (1 + v * 11))), q = probs([.4, .9, .2, 1, .6, .8].map(a => a * 2.2));
      return [text(85, 24, 'Without') + text(272, 24, 'With') + p.map((a, i) => box(18 + i * 24, 180 - a * 135, 18, a * 135, a > .6 ? RED : GREY)).join('') + q.map((a, i) => box(204 + i * 24, 180 - a * 135, 18, a * 135, GREEN)).join(''), Math.max(...p) > .6 ? 'Without it, the listening gets stuck on a single note.' : 'All good here. Turn up the volume.'];
    }
    const x = RAW.map(a => a * 10 ** (v * 2 - 1)), m = kind === 'layernorm' ? x.reduce((a, b) => a + b) / 8 : 0, c = x.map(a => a - m), r = Math.sqrt(c.reduce((s, b) => s + b * b, 0) / 8);
    return [text(85, 24, 'Before') + text(272, 24, 'After') + signed(x, 14, 108, GREY) + text(180, 112, '→') + signed(c.map(a => a / r), 204, 108, GREEN), v > .75 ? 'On the left, it overflows. On the right, the level is good.' : v < .3 ? 'On the left, too quiet to hear. On the right, the level is good.' : 'Move the volume: on the right, nothing changes.'];
  },

  think(v, kind) {
    if (kind === 'experts') {
      const a = Math.round(v * 3); let s = `<circle cx="34" cy="100" r="14" fill="${RED}"/>`;
      for (let i = 0; i < 4; i++) { const on = i === a || i === (a + 2) % 4, y = 10 + i * 47; s += bar(52, 100, 148, y + 19, on ? RED : PALE, on ? 5 : 2) + box(152, y, 180, 38, on ? '#dba6ba' : PALE, 8) + text(242, y + 24, on ? 'awake' : 'asleep', on ? K : GREY); }
      return [s, 'Each note wakes two specialists. The others sleep.'];
    }
    const x = RAW.map(a => kind === 'gelu' ? a + v * 2 - 1 : a), open = i => kind === 'gelu' ? x[i] > 0 : Math.sin(i * 2.3 + v * 6) > -.2, h = a => Math.min(44, Math.abs(a) * 22);
    const row = (y, c, show) => x.map((a, i) => show(i) ? box(76 + i * 35, a > 0 ? y - h(a) : y, 20, h(a), c) : '').join('') + bar(68, y, 346, y, PALE, 2);
    return [text(8, 48, 'Before', K, 'start') + text(8, 107, 'Gates', K, 'start') + text(8, 172, 'After', K, 'start') + row(48, GREY, () => true) + row(168, GREEN, open)
      + x.map((_, i) => `<circle cx="${86 + i * 35}" cy="102" r="10" fill="${open(i) ? 'none' : RED}" stroke="${open(i) ? GREEN : RED}" stroke-width="3"/>`).join(''), kind === 'gelu' ? 'One rule: above zero, it passes. Below zero, it is blocked.' : 'Red: the gate is closed and the number is blocked. Green: it passes.'];
  },

  repeat(v, kind) {
    const n = 1 + Math.round(v * 7), w = 322 / 8; let s = '';
    for (let i = 0; i < 8; i++) {
      const x = 20 + i * w, on = i < n;
      if (!on) { s += box(x, 176, w - 5, 4, PALE, 2); continue; }
      if (kind === 'none') s += box(x, 180 - 90 * .68 ** i, w - 5, 90 * .68 ** i, K, 3);
      else { s += box(x, 90, w - 5, 90, K, 3); for (let j = 0; j <= i; j++) s += box(x, 82 - j * 8, w - 5, 6, ['#dd8f7c', '#8fb8d4', '#e3bf62', '#8fc2a2', '#dba6ba', '#b0a4d6', '#dfa56b', '#8c1c2b'][j], 2); }
    }
    return [s + text(20, 195, `${n} layer${n > 1 ? 's' : ''}`, K, 'start'), kind === 'none' ? 'Without the direct path, the original note (in black) fades along the way.' : 'The original note (in black) stays intact. Each layer adds an idea.'];
  },

  choose(v, kind) {
    const names = ['C', 'D', 'E', 'F', 'G', 'A', 'B'], t = kind === 'topp' ? 1.05 : .25 + v * 2, p = probs([2.4, 1.5, 1.3, .3, .1, -.8, -1].map(a => a / t)), cut = kind === 'topp' ? .5 + v * .49 : 2; let sum = 0;
    PIC.p = p.map(a => { const keep = sum < cut; sum += a; return keep ? a : 0; });
    return [p.map((a, i) => box(20 + i * 47, 168 - a * 150, 36, Math.max(3, a * 150), PIC.p[i] ? K : PALE, 5) + text(38 + i * 47, 188, names[i], PIC.p[i] ? K : GREY)).join(''),
      kind === 'topp' ? PIC.p.every(Boolean) ? 'No note is ruled out. Turn the setting down.' : 'The pale notes are too unlikely: they are never played.' : t < .6 ? 'Careful: it almost always plays C.' : t > 1.6 ? 'Bold: anything can happen, even a wrong note.' : 'C is the most likely, but it can still surprise you.'];
  },

  learn(v, kind) {
    if (kind) {
      const raw = [1, .45, .2, .08].map(a => a ** (.4 + v)), h = { sgd: raw, adamw: raw.map(a => a ** .45), muon: raw.map(() => .8) }[kind];
      return [text(180, 24, 'Size of the correction, for 4 settings') + h.map((a, i) => box(44 + i * 74, 184 - a * 140, 50, a * 140, '#b8762f', 6)).join(''), { sgd: 'The small ones barely move.', adamw: 'The small ones move too.', muon: 'Every direction moves by the same amount.' }[kind]];
    }
    const x = 28 + 170 * (1 - .02 ** v), f = x => 165 - 130 * ((x - 205) / 185) ** 2; let d = '';
    for (let a = 20; a <= 345; a += 5) d += (d ? 'L' : 'M') + a + ' ' + f(a).toFixed(1);
    return [`<path d="${d}" fill="none" stroke="${K}" stroke-width="5" stroke-linecap="round"/><circle cx="${x}" cy="${f(x) - 14}" r="12" fill="${RED}"/>` + text(14, 190, 'many mistakes', GREY, 'start') + text(205, 190, 'few mistakes', GREY), v < .15 ? 'At first, it plays nonsense.' : v < .7 ? 'With each mistake, it corrects itself a little and rolls down.' : 'At the bottom, it makes far fewer mistakes: it has learned.'];
  },
};
