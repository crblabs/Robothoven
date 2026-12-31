// Receives the likes of the page. Everything else is served as static files, without this code.
// A vote holds the piece, its settings and random numbers made by the page: `id` is new for each piece and lets
// the visitor change or remove the vote, `session` is new at each visit, `device` stays on the device and is
// sent only by visitors who agreed, `judged` says whether the scores of the judge were shown before the vote. No name, address or browser details are stored.
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' } });
const uuid = /^[0-9a-f-]{36}$/;
const whole = (x, low, high) => Number.isInteger(x) && x >= low && x <= high;
async function same(a, b) {                 // compares hashes, so the time taken says nothing about the key
  const hash = async t => new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(t)));
  const [x, y] = await Promise.all([hash(a), hash(b)]);
  return x.every((v, i) => v === y[i]);
}

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    const owner = !!env.KEY && await same((request.headers.get('Authorization') ?? '').replace(/^Bearer /, ''), env.KEY);
    if (pathname === '/api/votes' && request.method === 'GET') {
      if (!owner) return json({ error: 'forbidden' }, 403);
      const { results } = await env.DB.prepare('SELECT * FROM votes ORDER BY created').all();
      return json(results.map(v => ({ ...v, notes: JSON.parse(v.notes) })));
    }
    const forget = pathname === '/api/forget';
    if (!(forget || pathname === '/api/vote') || request.method !== 'POST') return json({ error: 'not found' }, 404);
    if (request.headers.get('Sec-Fetch-Site') === 'cross-site') return json({ error: 'forbidden' }, 403);
    // The address is only a counter key for one minute. It is never stored.
    if (env.LIMIT && !(await env.LIMIT.limit({ key: request.headers.get('CF-Connecting-IP') ?? '' })).success) return json({ error: 'too many votes' }, 429);
    const text = await request.text();
    let v; try { v = text.length < 40000 && JSON.parse(text); } catch {}
    if (forget) {                              // right to erasure: every vote linked to this device
      if (!v || !uuid.test(v.device)) return json({ error: 'bad request' }, 400);
      const done = await env.DB.prepare('DELETE FROM votes WHERE device = ? RETURNING id').bind(v.device).all();
      return json({ ok: true, erased: done.results.length });
    }
    if (!v || !uuid.test(v.id)) return json({ error: 'bad request' }, 400);
    if (v.vote === 0) { await env.DB.prepare('DELETE FROM votes WHERE id = ?').bind(v.id).run(); return json({ ok: true }); }
    const good = (v.session == null || uuid.test(v.session)) && (v.device == null || uuid.test(v.device)) && (v.judged == null || typeof v.judged === 'boolean') && (v.vote === 1 || v.vote === -1) && typeof v.model === 'string' && /^[\w./-]{1,80}$/.test(v.model) && whole(v.composer, 4, 63)
      && whole(v.seed, 0, 1e9) && v.temperature >= .5 && v.temperature <= 1.5 && Array.isArray(v.notes) && whole(v.notes.length, 1, 700)
      && v.notes.every(n => Array.isArray(n) && n.length === 4 && whole(n[0], 0, 3000) && whole(n[1], 1, 500) && whole(n[2], 21, 108) && whole(n[3], 1, 127));
    if (!good) return json({ error: 'bad request' }, 400);
    const { n } = await env.DB.prepare('SELECT count(*) n FROM votes WHERE owner = 0').first();
    if (!owner && n >= 20000) return json({ error: 'full' }, 507);
    await env.DB.prepare(`INSERT INTO votes (id, vote, owner, model, composer, seed, temperature, notes, created, session, device, judged) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT (id) DO UPDATE SET vote = excluded.vote, session = excluded.session, device = excluded.device`).bind(v.id, v.vote, +owner, v.model, v.composer, v.seed, v.temperature, JSON.stringify(v.notes), new Date().toISOString().slice(0, 16), v.session ?? null, v.device ?? null, v.judged == null ? null : +v.judged).run();
    return json({ ok: true, owner });
  },
  // Once a day: after 12 months, a vote keeps no visit or device number.
  async scheduled(event, env) {
    await env.DB.prepare("UPDATE votes SET session = NULL, device = NULL WHERE created < strftime('%Y-%m-%dT%H:%M', 'now', '-12 months') AND (session IS NOT NULL OR device IS NOT NULL)").run();
  },
};
