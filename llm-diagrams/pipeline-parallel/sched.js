/* Pipeline schedules for the pipeline parallel explainer. Plain script: window.PPS (module.exports under Node, for tests).
   An op runs one micro-batch through one stage (or one chunk of a stage). Units: a whole stage's forward pass of one
   micro-batch takes 1; its backward pass takes 2, or B = 1 (input gradient) + W = 1 (weight gradient) when it is split.
   Op fields: k ('F' | 'B' | 'W' | 'D' = decode forward), mb (micro-batch or request batch), vs (virtual stage), t (decode token), g (GPU), dur. */
(() => {
'use strict';
const range = n => [...Array(n).keys()];
const key = (k, mb, vs, t = 0) => `${k}|${mb}|${vs}|${t}`;
const idOf = o => key(o.k, o.mb, o.vs, o.t || 0);

// what an op has to wait for. P = number of virtual stages (p · v)
function deps(o, P) {
  if (o.k === 'F') return o.vs > 0 ? [key('F', o.mb, o.vs - 1)] : [];
  if (o.k === 'B') return o.vs < P - 1 ? [key('F', o.mb, o.vs), key('B', o.mb, o.vs + 1)] : [key('F', o.mb, o.vs)];
  if (o.k === 'W') return [key('B', o.mb, o.vs)];
  if (o.k === 'D') return o.vs > 0 ? [key('D', o.mb, o.vs - 1, o.t)] : o.t > 0 ? [key('D', o.mb, P - 1, o.t - 1)] : [];
  return [];
}

/* Run fixed per-GPU op orders as soon as dependencies allow. Throws on a deadlock (a bad order). */
function runLists(lists, P) {
  const done = new Map(), idx = lists.map(() => 0), free = lists.map(() => 0);
  let left = lists.reduce((a, l) => a + l.length, 0);
  while (left) {
    let moved = false;
    lists.forEach((l, g) => {
      while (idx[g] < l.length) {
        const o = l[idx[g]], ds = deps(o, P);
        if (!ds.every(d => done.has(d))) break;
        o.start = Math.max(free[g], ...ds.map(d => done.get(d).end)); o.end = o.start + o.dur;
        free[g] = o.end; done.set(idOf(o), o); idx[g]++; left--; moved = true;
      }
    });
    if (!moved) throw new Error('pipeline schedule deadlock');
  }
  return lists;
}

/* Greedy run for the split backward: whenever a GPU is free it runs a ready B first (it is on the critical path),
   else a ready F if it holds fewer than `limit[g]` micro-batches, else a deferred W. */
function runGreedy(pending, P, limit) {
  const n = pending.length, done = new Map(), free = Array(n).fill(0), out = pending.map(() => []), held = Array(n).fill(0);
  const rank = { B: 0, F: 1, W: 2 };
  let left = pending.reduce((a, l) => a + l.length, 0), t = 0;
  while (left) {
    for (let g = 0; g < n; g++) {
      if (free[g] > t || !pending[g].length) continue;
      const now = pending[g].filter(o => (o.k !== 'F' || held[g] < limit[g]) && deps(o, P).every(d => done.has(d) && done.get(d).end <= t + 1e-9))
        .sort((a, b) => rank[a.k] - rank[b.k] || a.mb - b.mb);
      if (!now.length) continue;
      const o = now[0];
      o.start = t; o.end = t + o.dur; free[g] = o.end; done.set(idOf(o), o);
      if (o.k === 'F') held[g]++; if (o.k === 'W') held[g]--;
      pending[g].splice(pending[g].indexOf(o), 1); out[g].push(o); left--;
    }
    const next = free.filter(f => f > t + 1e-9);
    if (left && !next.length) throw new Error('greedy schedule stuck');
    t = Math.min(...next);
  }
  return out;
}

/* Build a schedule. kind: 'fwd' (inference, m micro-batches), 'decode' (m request batches in flight, n tokens each),
   'gpipe', '1f1b', 'inter' (interleaved 1F1B, v chunks per GPU), 'zb' (split backward, greedy; o.extra = micro-batches a GPU
   may hold beyond 1F1B's p - s).
   o.slow = per-GPU duration factors (default all 1); o.unit scales every duration (1/m: time counted per whole batch). Returns { ops: [per GPU], span, busy[g], bubble, peak[g], P }. */
function build(kind, p, m, o = {}) {
  const v = kind === 'inter' ? (o.v || 2) : 1, P = p * v, slow = o.slow || Array(p).fill(1), u = o.unit || 1;
  const op = (k, mb, vs, dur, t) => ({ k, mb, vs, t: t || 0, g: vs % p, dur: dur * u * slow[vs % p] });
  let ops;
  if (kind === 'fwd') ops = runLists(range(p).map(s => range(m).map(i => op('F', i, s, 1))), P);
  else if (kind === 'decode') {
    const n = o.n || 4;
    ops = runLists(range(p).map(s => range(n).flatMap(t => range(m).map(i => op('D', i, s, 1, t)))), P);
  } else if (kind === 'gpipe') ops = runLists(range(p).map(s => [...range(m).map(i => op('F', i, s, 1)), ...range(m).map(i => op('B', i, s, 2))]), P);
  else if (kind === '1f1b') ops = runLists(range(p).map(s => {
    const warm = Math.min(p - s - 1, m), l = range(warm).map(i => op('F', i, s, 1));
    for (let i = 0; i < m - warm; i++) l.push(op('F', warm + i, s, 1), op('B', i, s, 2));
    for (let i = m - warm; i < m; i++) l.push(op('B', i, s, 2));
    return l;
  }), P);
  else if (kind === 'inter') {
    if (m % p) throw new Error('interleaved needs m to be a multiple of p');
    const total = m * v, grp = p * v, mbOf = k => Math.floor(k / grp) * p + k % p, chunk = k => Math.floor((k % grp) / p);
    ops = runLists(range(p).map(s => {
      const warm = Math.min((p - s - 1) * 2 + (v - 1) * p, total);
      const Fk = k => op('F', mbOf(k), chunk(k) * p + s, 1 / v), Bk = k => op('B', mbOf(k), (v - 1 - chunk(k)) * p + s, 2 / v);
      const l = range(warm).map(Fk);
      for (let i = 0; i < total - warm; i++) l.push(Fk(warm + i), Bk(i));
      for (let i = total - warm; i < total; i++) l.push(Bk(i));
      return l;
    }), P);
  } else if (kind === 'zb') {
    ops = runGreedy(range(p).map(s => range(m).flatMap(i => [op('F', i, s, 1), op('B', i, s, 1), op('W', i, s, 1)])), P, range(p).map(s => p - s + (o.extra || 0)));
  } else throw new Error('unknown schedule ' + kind);
  const span = Math.max(...ops.flat().map(x => x.end)), busy = ops.map(l => l.reduce((a, x) => a + x.dur, 0));
  // activations a GPU keeps for the backward pass: from a forward's start to the end of that chunk's last backward op
  const peak = ops.map(l => {
    if (kind === 'fwd' || kind === 'decode') return 0;
    const ev = [];
    l.forEach(x => { if (x.k === 'F') ev.push([x.start, 1 / v]); if ((x.k === 'B' && kind !== 'zb') || x.k === 'W') ev.push([x.end, -1 / v]); });
    ev.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let cur = 0, mx = 0; ev.forEach(([, d]) => { cur += d; mx = Math.max(mx, cur); }); return Math.round(mx * 1000) / 1000;
  });
  const idle = busy.reduce((a, b) => a + (span - b), 0) / (p * span);
  return { ops, span, busy, bubble: idle, peak, P, v };
}

const api = { build, deps, range };
if (typeof module !== 'undefined' && module.exports) module.exports = api; else window.PPS = api;
})();
