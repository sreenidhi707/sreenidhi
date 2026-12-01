/* Context parallel vs sequence parallel explainer: figures, simulations and projections. Plain script, no build. */
(() => {
'use strict';

// ------------------------------------------------------------------ helpers
const NS = 'http://www.w3.org/2000/svg';
const $ = (q, r = document) => r.querySelector(q);
const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const k in attrs) {
    if (k === 'class') e.className = attrs[k];
    else if (k === 'html') e.innerHTML = attrs[k];
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), attrs[k]);
    else e.setAttribute(k, attrs[k]);
  }
  kids.flat().forEach(c => e.append(c));
  return e;
};
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  kids.flat().forEach(c => e.append(c));
  return e;
};
const RC = i => `var(--r${i % 8})`, RT = i => `var(--rt${i % 8})`;
const rect = (x, y, w, hh, fill, extra = {}) => s('rect', Object.assign({ x, y, width: w, height: hh, rx: 3, class: 'cell', style: `fill:${fill};${extra.style || ''}` }, extra.attrs || {}));
const text = (x, y, str, o = {}) => {
  const t = s('text', { x, y, 'text-anchor': o.anchor || 'start', class: o.cls || '', style: `font-size:${o.size || 11}px;${o.fill ? 'fill:' + o.fill + ';' : ''}${o.weight ? 'font-weight:' + o.weight + ';' : ''}` });
  t.textContent = str; return t;
};
const svgRoot = (host, w, hh) => { const el = s('svg', { viewBox: `0 0 ${w} ${hh}`, role: 'img' }); host.innerHTML = ''; host.append(el); return el; };
const pct = (v, d = 0) => (v * 100).toFixed(d) + '%';
const fmtN = v => v >= 1e6 ? +(v / 1e6).toFixed(v >= 1e7 ? 0 : 1) + 'M' : v >= 1e3 ? +(v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + 'K' : String(Math.round(v));
const fmtTok = v => v >= 1048576 ? (v / 1048576) + 'M' : v >= 1024 ? (v / 1024) + 'K' : String(v);
const frac = d => d === 1 ? 'all' : '1/' + d;

function seg(host, opts, val, cb) {
  if (typeof host === 'string') host = $(host);
  host.classList.add('seg'); host.innerHTML = '';
  opts.forEach(o => {
    const [v, l] = Array.isArray(o) ? o : [o, o];
    const b = h('button', { type: 'button', 'aria-pressed': String(v === val) }, String(l));
    if (v === val) b.classList.add('on');
    b.onclick = () => {
      [...host.children].forEach(c => { c.classList.remove('on'); c.setAttribute('aria-pressed', 'false'); });
      b.classList.add('on'); b.setAttribute('aria-pressed', 'true'); cb(v);
    };
    host.append(b);
  });
}
function slider(id, fmt, cb) {
  const el = $('#' + id), out = $('#' + id + '-o');
  const up = () => { if (out) out.textContent = fmt(+el.value); cb(+el.value); };
  el.addEventListener('input', up); if (out) out.textContent = fmt(+el.value);
  return () => +el.value;
}
function stepper(prefix, n, render) {
  let i = 0;
  const dots = $(`#${prefix}-dots`), prev = $(`#${prefix}-prev`), next = $(`#${prefix}-next`), lab = $(`#${prefix}-n`);
  dots.innerHTML = '';
  for (let k = 0; k < n; k++) dots.append(h('i', { onclick: () => set(k) }));
  function set(k) {
    i = Math.max(0, Math.min(n - 1, k));
    [...dots.children].forEach((d, j) => d.classList.toggle('on', j <= i));
    prev.disabled = i === 0; next.textContent = i === n - 1 ? 'Restart ↺' : 'Next →';
    lab.textContent = `step ${i + 1} of ${n}`; render(i);
  }
  prev.onclick = () => set(i - 1);
  next.onclick = () => set(i === n - 1 ? 0 : i + 1);
  set(0);
  return { refresh: () => set(i), set };
}
const stat = (k, v, sub, cls = '') => h('div', { class: 'stat ' + cls }, h('div', { class: 'k', html: k }), h('div', { class: 'v', html: v }), sub ? h('div', { class: 's', html: sub }) : '');
const barRow = (label, f, color, val) => h('div', { class: 'bar-row' }, h('span', {}, label), h('div', { class: 'trk' }, h('i', { style: `width:${Math.max(0, Math.min(1, f)) * 100}%;background:${color}` })), h('span', { class: 'val' }, val));

// ------------------------------------------------------------------ line chart
const redraw = [];
function niceStep(raw) { const p = Math.pow(10, Math.floor(Math.log10(raw))); const f = raw / p; return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p; }
function lineChart(host, o) {
  host.innerHTML = '';
  const W = Math.max(300, host.clientWidth || 600), H = o.h || 280, m = { l: 48, r: o.r ?? 92, t: 12, b: 36 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const xs = o.series[0].pts.map(p => p[0]);
  const tx = o.xLog ? Math.log : v => v, ty = o.yLog ? Math.log : v => v;
  const x0 = xs[0], x1 = xs[xs.length - 1];
  const all = o.series.flatMap(q => q.pts.map(p => p[1]));
  const ymin = o.yMin ?? 0, ymax = o.yMax ?? Math.max(...all) * 1.08;
  const X = v => m.l + (tx(v) - tx(x0)) / (tx(x1) - tx(x0)) * iw;
  const Y = v => m.t + ih - (ty(Math.min(Math.max(v, ymin), ymax)) - ty(ymin)) / (ty(ymax) - ty(ymin)) * ih;
  host.append(h('div', { class: 'legend' }, o.series.map(q => h('span', {}, h('i', { class: 'ln', style: `background:${q.color}` }), q.name))));
  const el = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' }); host.append(el);
  let yt = o.yTicks;
  if (!yt) { yt = []; const st = niceStep((ymax - ymin) / 5); for (let v = Math.ceil(ymin / st) * st; v <= ymax + 1e-9; v += st) yt.push(v); }
  (o.bands || []).forEach(b => {
    el.append(s('rect', { x: m.l, y: Y(b.y1), width: iw, height: Y(b.y0) - Y(b.y1), style: 'fill:var(--band)' }));
    el.append(text(m.l + 6, Y(b.y1) - 4, b.label, { cls: 'lab', size: 10.5 }));
  });
  yt.forEach(v => {
    el.append(s('line', { x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v), style: 'stroke:var(--grid);stroke-width:1' }));
    el.append(text(m.l - 7, Y(v) + 3.5, o.yFmt ? o.yFmt(v) : String(+v.toPrecision(3)), { anchor: 'end', cls: 'lab', size: 10.5 }));
  });
  el.append(s('line', { x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, style: 'stroke:var(--axis);stroke-width:1' }));
  (o.xTicks || xs).forEach(v => el.append(text(X(v), m.t + ih + 15, o.xFmt ? o.xFmt(v) : String(v), { anchor: 'middle', cls: 'lab', size: 10.5 })));
  if (o.xLabel) el.append(text(m.l + iw / 2, H - 4, o.xLabel, { anchor: 'middle', cls: 'lab', size: 11 }));
  (o.vlines || []).forEach(v => { if (v.x > x0 && v.x < x1) { el.append(s('line', { x1: X(v.x), x2: X(v.x), y1: m.t, y2: m.t + ih, style: `stroke:${v.color || 'var(--faint)'};stroke-width:1.2;stroke-dasharray:3 4` })); el.append(text(X(v.x) + 4, m.t + 10, v.label, { cls: 'lab', size: 10 })); } });
  o.series.forEach(q => {
    const d = q.pts.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join('');
    el.append(s('path', { d, style: `fill:none;stroke:${q.color};stroke-width:2;stroke-linejoin:round;stroke-linecap:round;${q.dash ? 'stroke-dasharray:5 4;' : ''}` }));
  });
  // direct end labels, nudged apart
  const ends = o.series.map(q => ({ q, y: Y(q.pts[q.pts.length - 1][1]) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
  ends.forEach(e => {
    el.append(s('circle', { cx: m.l + iw, cy: Y(e.q.pts[e.q.pts.length - 1][1]), r: 3.5, style: `fill:${e.q.color};stroke:var(--panel);stroke-width:1.5` }));
    el.append(text(m.l + iw + 8, e.y + 3.5, e.q.short || e.q.name, { size: 10.5, cls: 'lab' }));
  });
  // hover layer
  const cross = s('line', { y1: m.t, y2: m.t + ih, style: 'stroke:var(--faint);stroke-width:1;display:none' }); el.append(cross);
  const dots = o.series.map(q => { const c = s('circle', { r: 4.5, style: `fill:${q.color};stroke:var(--panel);stroke-width:2;display:none` }); el.append(c); return c; });
  const tip = h('div', { class: 'tip' }); host.append(tip);
  const hit = s('rect', { x: m.l, y: m.t, width: iw, height: ih, style: 'fill:transparent;cursor:crosshair' }); el.append(hit);
  const move = ev => {
    const bb = el.getBoundingClientRect(), px = (ev.clientX - bb.left) * W / bb.width;
    let bi = 0, bd = 1e9; xs.forEach((v, i) => { const d = Math.abs(X(v) - px); if (d < bd) { bd = d; bi = i; } });
    const cx = X(xs[bi]);
    cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.style.display = '';
    o.series.forEach((q, i) => { dots[i].setAttribute('cx', cx); dots[i].setAttribute('cy', Y(q.pts[bi][1])); dots[i].style.display = ''; });
    tip.innerHTML = `<b>${o.tipX ? o.tipX(xs[bi]) : xs[bi]}</b>` + o.series.map(q => `<div><i style="background:${q.color}"></i>${q.name}<em>${(o.tipY || o.yFmt || String)(q.pts[bi][1])}</em></div>`).join('');
    tip.style.display = 'block';
    const sx = cx * bb.width / W, tw = tip.offsetWidth;
    tip.style.left = Math.max(0, Math.min(host.clientWidth - tw, sx + (sx + tw + 16 > host.clientWidth ? -tw - 12 : 12))) + 'px';
    tip.style.top = (el.offsetTop + 14) + 'px';
  };
  hit.addEventListener('pointermove', move);
  hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.style.display = 'none'; dots.forEach(d => d.style.display = 'none'); });
}

// ------------------------------------------------------------------ 3 · ownership map
(() => {
  const SCHEMES = {
    tp_mha: { name: 'TP · multi-head', rows: 8, tok: () => 'split', att: (t, hd) => hd >> 1, kv: (t, hd) => hd >> 1, attCap: 'Attention: who computes (token, head)?',
      note: '<b>Tensor parallel, ordinary multi-head attention.</b> Horizontal stripes everywhere: the split is by head, never by token. Every GPU touches every token (the four-band cells in the top row mean each GPU does a quarter of that token\'s weight math). The KV cache splits the same way as the heads, so each GPU stores a quarter of it.' },
    tp_mla: { name: 'TP · latent (MLA)', rows: 1, tok: () => 'split', att: (t, hd) => hd >> 1, kv: () => 'rep', attCap: 'Attention: who computes (token, head)?',
      note: '<b>Tensor parallel on a latent-attention model.</b> Heads are still split, but the cache is one latent per token with no head dimension. Each GPU needs the whole latent to rebuild its heads\' keys and values, so the cache is a full copy on all four GPUs. This is the picture DCP was built to fix.' },
    sp: { name: 'Ulysses SP', rows: 8, tok: t => t >> 2, att: (t, hd) => hd >> 1, kv: (t, hd) => hd >> 1, attCap: 'Attention (after the all-to-all): who computes (token, head)?',
      note: '<b>Ulysses sequence parallel.</b> Per-token layers are split by token: vertical blocks, one contiguous quarter of the sequence each. Attention is split by head: horizontal stripes. An all-to-all converts between the two layouts on the way in and out of attention. The cache inherits the head split.' },
    ring: { name: 'Ring CP (training)', rows: 8, tok: t => t >> 2, att: t => t >> 2, kv: t => t >> 2, attCap: 'Attention: who computes (query token, head)?',
      note: '<b>Ring-attention style context parallel.</b> Vertical blocks in every panel. Each GPU keeps the queries for its chunk; the key/value chunks (bottom panel shows their home GPU) are passed around the ring so each query chunk meets all of them. Nothing is ever converted to a head split.' },
    pcp: { name: 'PCP (prefill)', rows: 1, tok: t => t % 4, att: t => t % 4, kv: () => 'rep', attCap: 'Attention and indexer: who computes (query token, head)?',
      note: '<b>Prefill context parallel</b> (shown with tp = 1, pcp = 4). Vertical stripes one token wide: the round-robin deal. Each GPU owns every fourth query token for all heads. The cache is a full copy on every GPU, which is what lets the unchanged attention kernel run and why PCP does not save KV memory.' },
    dcp: { name: 'DCP (decode)', rows: 1, tok: () => 'split', att: t => t % 4, kv: t => t % 4, attCap: 'Decode attention: who scores (cached token, head)?',
      note: '<b>Decode context parallel</b> (tp = 4, dcp = 4). Per-token layers are still tensor-parallel. The cache is dealt out round-robin by token, and because of that, attention is split by <em>cached token</em> too: each GPU scores its quarter of the cache for all eight heads, including heads that TP assigned to other GPUs. Compare with "TP · latent (MLA)" to see exactly what changed.' },
  };
  let cur = 'tp_mha';
  const X0 = 46, CW = 43, NT = 16;
  function cell(g, x, y, w, hh, kind, lab) {
    if (kind === 'split') { for (let r = 0; r < 4; r++) g.append(s('rect', { x, y: y + r * hh / 4, width: w, height: hh / 4, style: `fill:${RC(r)}` })); }
    else if (kind === 'rep') { g.append(rect(x, y, w, hh, 'var(--neutral-f)', { style: 'stroke:var(--neutral-s);stroke-width:1' })); g.append(text(x + w / 2, y + hh / 2 + 3.5, '×4', { anchor: 'middle', size: 10, cls: 'lab' })); }
    else { g.append(rect(x, y, w, hh, RC(kind))); if (lab) g.append(text(x + w / 2, y + hh / 2 + 3.5, String(kind), { anchor: 'middle', size: 10, fill: RT(kind) })); }
  }
  function render() {
    const sc = SCHEMES[cur], kvH = sc.rows === 8 ? 8 * 17 : 30, H = 300 + kvH;
    const el = svgRoot($('#map-svg'), 740, H);
    el.append(text(X0, 14, 'Per-token layers (projections, norms, MLP / MoE): who processes token t?', { cls: 'cap', size: 12 }));
    for (let t = 0; t < NT; t++) { el.append(text(X0 + t * CW + CW / 2 - 1, 30, 't' + t, { anchor: 'middle', cls: 'lab', size: 9.5 })); cell(el, X0 + t * CW, 35, CW - 2, 26, sc.tok(t), true); }
    el.append(text(X0, 88, sc.attCap, { cls: 'cap', size: 12 }));
    for (let hd = 0; hd < 8; hd++) { el.append(text(X0 - 6, 96 + hd * 17 + 11, 'h' + hd, { anchor: 'end', cls: 'lab', size: 9.5 })); for (let t = 0; t < NT; t++) cell(el, X0 + t * CW, 96 + hd * 17, CW - 2, 15, sc.att(t, hd), true); }
    const ky = 262;
    el.append(text(X0, ky, 'KV cache: who stores token t?' + (sc.rows === 1 ? '  (one latent per token, no head dimension)' : '  (one row per head)'), { cls: 'cap', size: 12 }));
    if (sc.rows === 8) for (let hd = 0; hd < 8; hd++) { el.append(text(X0 - 6, ky + 8 + hd * 17 + 11, 'h' + hd, { anchor: 'end', cls: 'lab', size: 9.5 })); for (let t = 0; t < NT; t++) cell(el, X0 + t * CW, ky + 8 + hd * 17, CW - 2, 15, sc.kv(t, hd), true); }
    else for (let t = 0; t < NT; t++) cell(el, X0 + t * CW, ky + 8, CW - 2, 26, sc.kv(t, 0), true);
    $('#map-note').innerHTML = sc.note;
  }
  seg('#map-seg', Object.keys(SCHEMES).map(k => [k, SCHEMES[k].name]), cur, v => { cur = v; render(); });
  const lg = $('#map-legend');
  for (let r = 0; r < 4; r++) lg.append(h('span', {}, h('i', { style: `background:${RC(r)}` }), 'GPU ' + r));
  lg.append(h('span', {}, h('i', { style: `background:linear-gradient(${[0, 1, 2, 3].map(r => `${RC(r)} ${r * 25}% ${(r + 1) * 25}%`).join(',')})` }), 'all four GPUs, each doing a quarter of the weight math'));
  lg.append(h('span', {}, h('i', { style: 'background:var(--neutral-f);border:1px solid var(--neutral-s)' }), '×4 = full copy on every GPU'));
  render();
})();

// ------------------------------------------------------------------ 4a · Megatron SP
(() => {
  let mode = 'tp';
  const stages = [['LayerNorm', 0], ['Attention', 1], ['Dropout + add', 0], ['LayerNorm', 0], ['MLP', 1], ['Dropout + add', 0]];
  function render() {
    const el = svgRoot($('#msp-svg'), 760, 262), sx = i => 96 + i * 114, TW = 64, TH = 36;
    stages.forEach(([name, tp], i) => {
      el.append(text(sx(i) + TW / 2, 250, name, { anchor: 'middle', size: 11, cls: 'cap' }));
      el.append(text(sx(i) + TW / 2, 20, tp ? 'tensor-parallel' : 'not tensor-parallel', { anchor: 'middle', size: 9.5, cls: 'lab' }));
      for (let r = 0; r < 4; r++) {
        const y = 34 + r * 50;
        el.append(s('rect', { x: sx(i), y, width: TW, height: TH, rx: 3, style: 'fill:none;stroke:var(--neutral-s);stroke-dasharray:2 3' }));
        if (tp) el.append(rect(sx(i) + r * TW / 4, y, TW / 4, TH, RC(r)));
        else if (mode === 'tp') el.append(rect(sx(i), y, TW, TH, RC(r)));
        else el.append(rect(sx(i), y + r * TH / 4, TW, TH / 4, RC(r)));
      }
      if (i < stages.length - 1) {
        const nextTp = stages[i + 1][1];
        const lab = mode === 'tp' ? (tp ? 'all-reduce' : '') : (tp ? 'reduce-scatter' : nextTp ? 'all-gather' : '');
        if (lab) { const cx = sx(i) + TW + 25; el.append(s('line', { x1: cx, x2: cx, y1: 30, y2: 226, style: 'stroke:var(--accent);stroke-width:1.5;stroke-dasharray:4 4' })); const t = text(cx + 4, 130, lab, { size: 10, fill: 'var(--accent)', anchor: 'middle' }); t.setAttribute('transform', `rotate(-90 ${cx + 4} 130)`); t.setAttribute('dy', '-8'); el.append(t); }
      }
    });
    for (let r = 0; r < 4; r++) el.append(text(8, 34 + r * 50 + 22, 'GPU ' + r, { size: 11 }));
    $('#msp-note').innerHTML = mode === 'tp'
      ? 'Each dashed square is a full activation tensor, sequence (vertical) × hidden (horizontal). In the tensor-parallel blocks a GPU works on a vertical sliver: all tokens, a quarter of the hidden features. In between, <b>every GPU holds the whole square</b>. Four GPUs, four identical copies.'
      : 'With sequence parallel the in-between regions keep a horizontal sliver: <b>a quarter of the tokens, all hidden features</b>. The all-reduce has been pulled apart into a reduce-scatter on the way out of a TP block and an all-gather on the way into the next. Activation memory in those regions drops to a quarter. Attention still sees every token.';
  }
  seg('#msp-seg', [['tp', 'TP only'], ['sp', 'TP + sequence parallel']], mode, v => { mode = v; render(); });
  render();
})();

// ------------------------------------------------------------------ 4b · Ulysses
(() => {
  const el = svgRoot($('#uly-svg'), 740, 200), X0 = 46, CW = 43, cells = [];
  for (let t = 0; t < 16; t++) el.append(text(X0 + t * CW + CW / 2 - 1, 14, 't' + t, { anchor: 'middle', cls: 'lab', size: 9.5 }));
  for (let hd = 0; hd < 8; hd++) {
    el.append(text(X0 - 6, 22 + hd * 21 + 13, 'h' + hd, { anchor: 'end', cls: 'lab', size: 9.5 }));
    for (let t = 0; t < 16; t++) { const r = rect(X0 + t * CW, 22 + hd * 21, CW - 2, 19, RC(0)); cells.push({ r, t, hd }); el.append(r); }
  }
  const notes = [
    '<b>Before attention.</b> Each GPU owns a contiguous quarter of the sequence and has just computed Q, K and V for all eight heads of its own tokens, using its own full copy of the weights. No GPU can run attention yet: it is missing three quarters of the keys.',
    '<b>All-to-all.</b> Every GPU keeps the two heads it is responsible for and sends the other six away, receiving those same two heads for everyone else\'s tokens. The stripes turn from vertical to horizontal. Each GPU sends and receives about three quarters of what it held.',
    '<b>Attention.</b> Each GPU now has two complete heads over all 16 tokens, so the ordinary attention kernel runs unchanged. Any KV cache written here is head-sharded: a quarter of the cache per GPU.',
    '<b>All-to-all back.</b> The attention outputs are swapped back so each GPU again holds all heads for its own quarter of the tokens.',
    '<b>Rest of the layer.</b> Output projection, norms and the MLP / MoE run on each GPU\'s own tokens with no further communication until the next layer\'s attention.',
  ];
  stepper('uly', 5, i => {
    const byHead = i === 1 || i === 2;
    cells.forEach(c => { c.r.style.fill = RC(byHead ? c.hd >> 1 : c.t >> 2); c.r.style.stroke = i === 2 ? 'var(--ink)' : 'none'; c.r.style.strokeWidth = i === 2 ? .8 : 0; });
    $('#uly-note').innerHTML = notes[i];
  });
})();

// ------------------------------------------------------------------ 6a · causal balance
(() => {
  let split = 'contig', P = 2; const N = 24;
  const owner = q => split === 'rr' ? q % P : Math.min(P - 1, Math.floor(q * P / N));
  function render() {
    const C = 11, el = svgRoot($('#bal-svg'), 320, 312), cnt = Array(P).fill(0);
    el.append(text(36, 12, 'key token →', { cls: 'lab', size: 10.5 }));
    const ql = text(12, 170, 'query token →', { cls: 'lab', size: 10.5, anchor: 'middle' }); ql.setAttribute('transform', 'rotate(-90 12 170)'); el.append(ql);
    for (let q = 0; q < N; q++) { const r = owner(q); cnt[r] += q + 1; for (let k = 0; k <= q; k++) el.append(s('rect', { x: 30 + k * (C + 1), y: 20 + q * (C + 1), width: C, height: C, rx: 2, class: 'cell', style: `fill:${RC(r)}` })); }
    const tot = N * (N + 1) / 2, mx = Math.max(...cnt);
    const bars = $('#bal-bars'); bars.innerHTML = '';
    cnt.forEach((c, r) => bars.append(barRow('rank ' + r, c / mx, RC(r), `${c} pairs · ${pct(c / tot)}`)));
    const st = $('#bal-stats'); st.innerHTML = '';
    const sp = tot / mx;
    st.append(stat('Busiest rank\'s share', pct(mx / tot), `ideal would be ${pct(1 / P)}`, mx / tot > 1.15 / P ? 'bad' : 'good'));
    st.append(stat('Effective speedup', sp.toFixed(2) + '×', `out of a possible ${P}× (step ends when the busiest rank ends)`, sp < P * .9 ? 'bad' : 'good'));
  }
  seg('#bal-split', [['contig', 'Contiguous chunks'], ['rr', 'Round-robin (PCP)']], split, v => { split = v; render(); });
  seg('#bal-p', [2, 3, 4], P, v => { P = v; render(); });
  render();
})();

// ------------------------------------------------------------------ 6b · PCP walk-through
(() => {
  let P = 2, merge = 1, st; const N = 10, X0 = 150, CW = 34;
  const notes = () => [
    `<b>A ${N}-token prompt is scheduled.</b> Without PCP, all of these tokens would run on every GPU. For PCP to see the whole prompt in one step, chunked prefill should be off and <code>--max-num-batched-tokens</code> at least as large as the prompt.`,
    `<b>Round-robin split.</b> Token i goes to rank i mod ${P}.` + (N % P ? ` ${N} does not divide by ${P}, so the sequence is padded to ${Math.ceil(N / P) * P} so every rank gets the same count (dashed cells).` : ' Every rank gets the same count.') + ` Each rank now holds ${Math.ceil(N / P)} tokens' hidden states instead of ${N}.`,
    '<b>Per-layer, part 1: local cache entries.</b> Each rank runs the layer\'s input projections on its own tokens and produces the KV cache entries for them.',
    '<b>Per-layer, part 2: all-gather the KV.</b> The entries are exchanged so that every rank holds every token\'s entry (received ones are shown paler). This is the communication PCP adds to attention, and it is why PCP does not reduce KV memory.',
    `<b>Per-layer, part 3: attention, indexer, compressor.</b> Each rank's ${Math.ceil(N / P)} local queries attend to the complete KV with the unchanged kernel. A rank scores about ${Math.round(N * (N + 1) / 2 / P)} (query, key) pairs instead of ${N * (N + 1) / 2}: this is where the sequence-length cost falls to 1/${P}.`,
    merge ? '<b>Per-layer, part 4: MoE with merge = 1.</b> Each rank routes its local tokens. The routed rows (hidden state, top-k expert ids and weights) are gathered to the full sequence inside the fused MoE, the experts (sharded across all tp × pcp GPUs) run, and the output is reduce-scattered back. The shared expert runs locally. One gather and one reduce-scatter per MoE layer; this is what TBO tries to hide.'
          : '<b>Per-layer, part 4: MoE with merge = 0.</b> Each rank runs the whole MoE on its own tokens with its own full copy of the expert weights. No extra communication, but expert memory is not shared across PCP ranks.',
    '<b>After the last layer.</b> The 1/pcp hidden states are all-gathered back to the full sequence, the original token order is restored (padding dropped), and the LM head runs. Parts 1 to 4 repeated for every layer before this point.',
    '<b>Decode.</b> Every rank already has the full KV, so decode runs exactly as it would without PCP, on every PCP rank. No tokens are split, nothing is saved, and the GPUs that were added for PCP contribute nothing extra to decode.',
  ];
  function render(i) {
    const pad = Math.ceil(N / P) * P, rowH = 70, H = 62 + P * rowH;
    const el = svgRoot($('#pw-svg'), 740, H);
    el.append(text(8, 30, 'prompt', { size: 11.5, weight: 600 }));
    for (let t = 0; t < N; t++) { el.append(rect(X0 + t * CW, 14, CW - 3, 24, i === 0 ? 'var(--neutral-f)' : RC(t % P), { style: i === 0 ? 'stroke:var(--neutral-s)' : '' })); el.append(text(X0 + t * CW + (CW - 3) / 2, 30, String(t), { anchor: 'middle', size: 10.5, fill: i === 0 ? 'var(--ink)' : RT(t % P) })); }
    for (let r = 0; r < P; r++) {
      const y = 56 + r * rowH;
      el.append(text(8, y + 28, 'pcp rank ' + r, { size: 11.5, weight: 600 }));
      el.append(text(X0 - 8, y + 17, i === 7 ? 'new token' : 'hidden', { anchor: 'end', cls: 'lab', size: 10 }));
      el.append(text(X0 - 8, y + 47, 'KV cache', { anchor: 'end', cls: 'lab', size: 10 }));
      for (let t = 0; t < pad; t++) {
        const isPad = t >= N, mine = t % P === r;
        let on = false, fill = RC(r), op = 1, lab = isPad ? 'pad' : String(t);
        if (i >= 1 && i <= 5) on = mine; else if (i === 6) { on = !isPad; fill = RC(t % P); op = mine ? 1 : .55; }
        const x = X0 + t * CW;
        if (i === 7) { if (t === 0) { el.append(rect(X0 + N * CW, y, CW - 3, 24, 'var(--accent)')); el.append(text(X0 + N * CW + (CW - 3) / 2, y + 16, String(N), { anchor: 'middle', size: 10.5, fill: '#fff' })); } }
        else if (on) { el.append(rect(x, y, CW - 3, 24, fill, { style: `opacity:${isPad ? .35 : op};${isPad ? 'stroke:var(--ink);stroke-dasharray:3 2;' : ''}` })); el.append(text(x + (CW - 3) / 2, y + 16, lab, { anchor: 'middle', size: isPad ? 8.5 : 10.5, fill: isPad ? 'var(--ink)' : RT(fill === RC(r) ? r : t % P) })); }
        else if (!isPad) el.append(s('rect', { x, y, width: CW - 3, height: 24, rx: 3, style: 'fill:var(--empty-f)' }));
        if (!isPad) {
          const has = i >= 3 || (i === 2 && mine);
          if (has) { el.append(rect(x, y + 30, CW - 3, 24, RC(t % P), { style: `opacity:${mine ? 1 : .5}` })); el.append(text(x + (CW - 3) / 2, y + 46, String(t), { anchor: 'middle', size: 10.5, fill: RT(t % P) })); }
          else el.append(s('rect', { x, y: y + 30, width: CW - 3, height: 24, rx: 3, style: 'fill:var(--empty-f)' }));
        }
      }
      if (i === 4) el.append(s('rect', { x: X0 - 4, y: y - 4, width: N * CW + 6, height: 62, rx: 6, style: 'fill:none;stroke:var(--accent);stroke-width:1.5;stroke-dasharray:5 4' }));
    }
    $('#pw-note').innerHTML = notes()[i];
  }
  st = stepper('pw', 8, render);
  seg('#pw-p', [2, 3, 4], P, v => { P = v; st.refresh(); });
  seg('#pw-merge', [[1, '= 1 (shard experts)'], [0, '= 0 (local MoE)']], merge, v => { merge = v; st.refresh(); });
})();

// ------------------------------------------------------------------ 6c · PCP projections
const N0 = 32768;
const CFG = [
  { tp: 8, pcp: 1, name: 'tp8 (baseline)', short: 'tp8', color: RC(0) },
  { tp: 4, pcp: 2, name: 'tp4 · pcp2', short: 'tp4·pcp2', color: RC(1) },
  { tp: 2, pcp: 4, name: 'tp2 · pcp4', short: 'tp2·pcp4', color: RC(2) },
  { tp: 1, pcp: 8, name: 'tp1 · pcp8', short: 'tp1·pcp8', color: RC(3) },
];
const PM = { U: .82, q: .35, x: .03 };
const pcpTime = (N, c) => { const n = N / N0; return ((1 - PM.U) * (8 / c.tp) + PM.U * (1 - PM.q) + PM.U * PM.q * n) * n / c.pcp + PM.x * n * Math.log2(c.pcp); };
const NS_ = []; for (let e = 12; e <= 17.01; e += .5) NS_.push(Math.round(Math.pow(2, e)));
function renderPcp() {
  const base = CFG[0], at = N => CFG.map(c => pcpTime(N, c));
  const t32 = at(N0), red = t32.map(v => 1 - v / t32[0]);
  const st = $('#pp-stats'); st.innerHTML = '';
  CFG.slice(1).forEach((c, i) => st.append(stat(`${c.name} at 32K`, (red[i + 1] >= 0 ? '−' : '+') + pct(Math.abs(red[i + 1])), `prefill time vs tp8 · ${red[i + 1] > 0 ? '+' + pct(1 / (1 - red[i + 1]) - 1) + ' prefill throughput' : 'slower'}`, red[i + 1] > 0 ? 'good' : 'bad')));
  st.append(stat('Inside the reported band?', red[1] >= .35 && red[1] <= .43 ? 'Yes' : 'No', 'tp4 · pcp2 reported 35–43% on 8× MI300X-class'));
  lineChart($('#pp-c1'), {
    series: CFG.map(c => ({ name: c.name, short: c.short, color: c.color, pts: NS_.map(N => [N, pcpTime(N, c)]) })),
    xLog: true, yLog: true, yMin: .01, yMax: 12, yTicks: [.01, .03, .1, .3, 1, 3, 10], xTicks: [4096, 8192, 16384, 32768, 65536, 131072],
    xFmt: fmtTok, xLabel: 'prompt tokens', tipX: v => fmtN(v) + ' prompt tokens', tipY: v => v.toFixed(3) + '×', yFmt: v => v + '×',
  });
  lineChart($('#pp-c2'), {
    series: CFG.slice(1).map(c => ({ name: c.name, short: c.short, color: c.color, pts: NS_.map(N => [N, (1 - pcpTime(N, c) / pcpTime(N, base)) * 100]) })),
    xLog: true, yMin: 0, yMax: 100, yTicks: [0, 25, 50, 75, 100], xTicks: [4096, 8192, 16384, 32768, 65536, 131072],
    xFmt: fmtTok, xLabel: 'prompt tokens', tipX: v => fmtN(v) + ' prompt tokens', yFmt: v => Math.round(v) + '%', tipY: v => v.toFixed(1) + '%',
    bands: [{ y0: 35, y1: 43, label: 'reported, tp4 · pcp2' }],
  });
  renderE2E();
}
const PE = { N: N0, t: 8, d: 30, b: 16, s: .25 };
function renderE2E() {
  const pre = c => PE.t * pcpTime(PE.N, c), tpot = c => PE.d * ((1 - PE.s) + PE.s * 8 / c.tp) / 1000;
  const per = (c, out) => pre(c) + out * tpot(c) / PE.b;
  const outs = []; for (let o = 0; o <= 4096; o += 128) outs.push(o);
  const st = $('#pe-stats'); st.innerHTML = '';
  st.append(stat('tp8 prefill at this prompt', pre(CFG[0]).toFixed(1) + ' s', `decode step ${PE.d} ms`));
  const vl = [];
  CFG.slice(1).forEach(c => {
    const dT = pre(CFG[0]) - pre(c), dD = (tpot(c) - tpot(CFG[0])) / PE.b, be = dD > 0 ? dT / dD : Infinity;
    st.append(stat(c.name, dT <= 0 ? 'never ahead' : be === Infinity ? 'always ahead' : 'ahead below ' + fmtN(be) + ' out', `prefill ${pre(c).toFixed(1)} s · decode step ${(tpot(c) * 1000).toFixed(1)} ms (+${pct(tpot(c) / tpot(CFG[0]) - 1)})`, dT > 0 ? 'good' : 'bad'));
    if (be < 4096 && dT > 0) vl.push({ x: be, label: c.short + ' break-even', color: c.color });
  });
  lineChart($('#pe-c'), {
    series: CFG.map(c => ({ name: c.name, short: c.short, color: c.color, pts: outs.map(o => [o, per(c, o)]) })),
    xTicks: [0, 512, 1024, 2048, 3072, 4096], xLabel: 'output tokens per request', yFmt: v => +v.toFixed(1) + ' s', tipX: v => v + ' output tokens', tipY: v => v.toFixed(2) + ' s', vlines: vl, h: 300,
  });
}
slider('pp-u', v => v + '%', v => { PM.U = v / 100; renderPcp(); });
slider('pp-q', v => v + '%', v => { PM.q = v / 100; renderPcp(); });
slider('pp-x', v => v + '%', v => { PM.x = v / 100; renderPcp(); });
slider('pe-b', v => v + ' seq', v => { PE.b = v; renderE2E(); });
slider('pe-s', v => v + '%', v => { PE.s = v / 100; renderE2E(); });
$('#pe-n').onchange = e => { PE.N = +e.target.value; renderE2E(); };
$('#pe-t').oninput = e => { PE.t = Math.max(.1, +e.target.value || .1); renderE2E(); };
$('#pe-d').oninput = e => { PE.d = Math.max(1, +e.target.value || 1); renderE2E(); };
redraw.push(renderPcp);

// ------------------------------------------------------------------ 7a · KV layout lab
(() => {
  let W = 4, S = 1, N = 24; const MAX = 48, X0 = 60, CW = 14;
  const rk = i => Math.floor(i / S) % W, slot = i => Math.floor(i / (S * W)) * S + i % S;
  function render() {
    const H = 62 + W * 26 + 6, el = svgRoot($('#kl-svg'), 740, H), note = $('#kl-note');
    el.append(text(8, 26, 'sequence', { size: 10.5, cls: 'lab' }));
    const cnt = Array(W).fill(0);
    const base = () => {
      const c = Array(W).fill(0); for (let i = 0; i < N; i++) c[rk(i)]++;
      note.innerHTML = `<p><b>${N} cached tokens</b>, dcp = ${W}, interleave = ${S}. Rows per rank: ${c.map((v, r) => `rank ${r}: ${v}`).join(' · ')}. The next token (i = ${N}) will go to <b>rank ${rk(N)}</b>, slot ${slot(N)}.</p><p>${W === 1 ? 'With dcp = 1 there is nothing to split: this is the baseline where every TP rank holds this whole row.' : S === 1 ? 'Token-level round-robin: any two ranks differ by at most one row, whatever the sequence length.' : `Runs of ${S}: ranks can differ by up to ${S} rows. Requires the KV block size to be a multiple of ${S}, and cannot be combined with speculative decode.`}</p>`;
    };
    const hi = i => {
      el.querySelectorAll('[data-i]').forEach(e => e.style.opacity = +e.dataset.i === i ? 1 : .3);
      note.innerHTML = `<p><b>Token ${i}</b> → rank <code>(${i} // ${S}) % ${W}</code> = <b>${rk(i)}</b>, local slot <code>(${i} // ${S * W}) · ${S} + ${i} % ${S}</code> = <b>${slot(i)}</b>.</p><p>On every other rank this token's slot mapping is −1: the write is dropped there.</p>`;
    };
    const lo = () => { el.querySelectorAll('[data-i]').forEach(e => e.style.opacity = 1); base(); };
    for (let i = 0; i < N; i++) {
      const r = rk(i), mk = (x, y) => { const g = s('g', { 'data-i': i, style: 'cursor:pointer' }); g.append(rect(x, y, CW - 1.5, 20, RC(r))); g.append(text(x + (CW - 1.5) / 2, y + 13.5, String(i), { anchor: 'middle', size: 7.5, fill: RT(r) })); g.addEventListener('pointerenter', () => hi(i)); g.addEventListener('pointerleave', lo); el.append(g); };
      mk(X0 + i * CW, 12); mk(X0 + slot(i) * CW, 56 + r * 26); cnt[r]++;
    }
    el.append(s('rect', { x: X0 + N * CW, y: 12, width: CW - 1.5, height: 20, rx: 3, style: 'fill:none;stroke:var(--accent);stroke-dasharray:3 2' }));
    for (let r = 0; r < W; r++) el.append(text(8, 56 + r * 26 + 14, 'rank ' + r, { size: 10.5 }));
    el.append(text(X0, 48, 'local slots on each rank →', { cls: 'lab', size: 9.5 }));
    base();
    $('#kl-add').disabled = N >= MAX;
  }
  seg('#kl-w', [1, 2, 4, 8], W, v => { W = v; render(); });
  seg('#kl-s', [1, 2, 4], S, v => { S = v; render(); });
  $('#kl-add').onclick = () => { if (N < MAX) { N++; render(); } };
  $('#kl-reset').onclick = () => { N = 24; render(); };
  render();
})();

// ------------------------------------------------------------------ 7b · DCP decode walk-through
(() => {
  let qrep = 0, st; const R = 4, CWd = 175, GAP = 9;
  const notes = () => [
    '<b>At rest.</b> Twelve tokens are cached. Rank r stores tokens r, r + 4, r + 8: a quarter of the cache each. Under TP each rank owns two of the eight heads. A new token arrives to be decoded.',
    qrep ? '<b>Query projection, with QREP.</b> At load time each rank received the query-projection weights for the whole group\'s heads, so it computes Q for all eight heads itself (its own two solid, the other six paler). No communication. The cost was paid once in memory: about 6% of the KV pool on DeepSeek-R1.'
         : '<b>Query projection.</b> Tensor-parallel as usual: each rank computes Q only for its own two heads. But the tokens those heads need to look at are spread over all four ranks.',
    qrep ? '<b>All-gather Q: skipped.</b> With query replication every rank already has all eight heads\' Q.'
         : '<b>All-gather Q.</b> Every rank sends its two heads\' Q to the group. Now each rank holds Q for all eight heads. This is one collective per layer per decode step, which is what query replication removes.',
    '<b>Local attention.</b> Each rank runs attention for <em>all eight heads</em> over <em>its own three cached tokens</em>. For each head it gets a partial output (a softmax over only its tokens) and that softmax\'s log-sum-exp. No rank has a correct answer for any head yet.',
    '<b>LSE merge.</b> For each head, the four partial outputs are weighted by exp(lse<sub>r</sub> − LSE) and summed, and the result is delivered to the rank that owns that head under TP. The four-colour cells show each final head being built from all four ranks\' contributions. Depending on <code>comm_backend</code> this is two collectives, one, or a single mailbox kernel.',
    '<b>Back to ordinary TP.</b> Each rank holds exact attention output for its own two heads, the same values a single-GPU run would produce up to floating-point summation order. The output projection and its all-reduce continue unchanged, and the new token\'s cache entry is written only on rank 12 mod 4 = 0.',
  ];
  function render(i) {
    const el = svgRoot($('#dw-svg'), 740, 272);
    for (let r = 0; r < R; r++) {
      const x = 4 + r * (CWd + GAP);
      el.append(s('rect', { x, y: 4, width: CWd, height: 240, rx: 10, style: 'fill:var(--bg);stroke:var(--line)' }));
      el.append(text(x + 10, 22, `TP rank ${r} · DCP rank ${r}`, { size: 11, weight: 600 }));
      el.append(text(x + 10, 42, 'Q, by head', { cls: 'lab', size: 9.5 }));
      for (let hd = 0; hd < 8; hd++) {
        const own = hd >> 1 === r, cx = x + 10 + hd * 20;
        let fill = 'var(--empty-f)', op = 1, tf = 'var(--muted)';
        if (i >= 1 && own) { fill = RC(r); tf = RT(r); }
        else if (i >= 1 && qrep) { fill = RC(r); op = .5; tf = RT(r); }
        else if (i >= 2 && !qrep) { fill = RC(hd >> 1); tf = RT(hd >> 1); }
        el.append(rect(cx, 47, 18, 18, fill, { style: `opacity:${op}` })); el.append(text(cx + 9, 60, 'h' + hd, { anchor: 'middle', size: 8, fill: tf }));
      }
      el.append(text(x + 10, 86, 'local KV shard (tokens)', { cls: 'lab', size: 9.5 }));
      for (let k = 0; k < 3; k++) { const t = r + k * 4, cx = x + 10 + k * 34; el.append(rect(cx, 91, 31, 20, RC(r), { style: i === 3 ? 'stroke:var(--ink);stroke-width:1.5' : '' })); el.append(text(cx + 15.5, 105, String(t), { anchor: 'middle', size: 10, fill: RT(r) })); }
      if (r === 0 && i === 5) { el.append(rect(x + 10 + 3 * 34, 91, 31, 20, 'var(--accent)')); el.append(text(x + 10 + 3 * 34 + 15.5, 105, '12', { anchor: 'middle', size: 10, fill: '#fff' })); }
      el.append(text(x + 10, 132, 'partial out + LSE, per head', { cls: 'lab', size: 9.5 }));
      for (let hd = 0; hd < 8; hd++) { const cx = x + 10 + hd * 20; el.append(rect(cx, 137, 18, 18, i >= 3 ? RC(r) : 'var(--empty-f)')); el.append(text(cx + 9, 150, 'h' + hd, { anchor: 'middle', size: 8, fill: i >= 3 ? RT(r) : 'var(--muted)' })); }
      el.append(text(x + 10, 188, 'merged output, my heads', { cls: 'lab', size: 9.5 }));
      for (let k = 0; k < 2; k++) {
        const cx = x + 10 + k * 46;
        if (i >= 4) for (let q = 0; q < 4; q++) el.append(s('rect', { x: cx + q * 10.5, y: 193, width: 10.5, height: 22, style: `fill:${RC(q)}` }));
        else el.append(s('rect', { x: cx, y: 193, width: 42, height: 22, rx: 3, style: 'fill:var(--empty-f)' }));
        el.append(text(cx + 21, 229, 'h' + (r * 2 + k), { anchor: 'middle', size: 9.5, cls: 'lab' }));
      }
      if (i === 5) el.append(text(x + 106, 208, '→ o_proj', { size: 10, fill: 'var(--accent)' }));
    }
    const band = (y, lab) => { el.append(s('line', { x1: 14, x2: 726, y1: y, y2: y, style: 'stroke:var(--accent);stroke-width:2;stroke-dasharray:6 4' })); const w = lab.length * 6.4 + 16; el.append(s('rect', { x: 370 - w / 2, y: y - 9, width: w, height: 18, rx: 9, style: 'fill:var(--accent)' })); el.append(text(370, y + 3.5, lab, { anchor: 'middle', size: 10.5, fill: '#fff', weight: 600 })); };
    if (i === 2 && !qrep) band(74, 'all-gather Q across the DCP group');
    if (i === 4) band(169, 'exchange LSE + partial outputs, combine');
    el.append(text(4, 264, 'KV cells are always present; other rows fill in as the step proceeds.', { cls: 'lab', size: 10 }));
    $('#dw-note').innerHTML = notes()[i];
  }
  st = stepper('dw', 6, render);
  seg('#dw-q', [[0, 'off (original path)'], [1, 'on (default)']], qrep, v => { qrep = v; st.refresh(); });
})();

// ------------------------------------------------------------------ 7c · LSE merge
(() => {
  let W = 4, seed = 7, spread = 1.8; const N = 16, D = 3;
  const rng = a => () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const lse = a => { const m = Math.max(...a); return m + Math.log(a.reduce((q, v) => q + Math.exp(v - m), 0)); };
  const vec = v => '[' + v.map(x => (x >= 0 ? ' ' : '') + x.toFixed(4)).join(', ') + ']';
  function render() {
    const r = rng(seed), g = () => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
    const raw = Array.from({ length: N }, g), vals = Array.from({ length: N }, () => Array.from({ length: D }, g));
    const sc = raw.map(v => v * spread);
    const L = lse(sc), p = sc.map(v => Math.exp(v - L));
    const ref = Array.from({ length: D }, (_, d) => p.reduce((q, pj, j) => q + pj * vals[j][d], 0));
    const parts = [];
    for (let k = 0; k < W; k++) {
      const idx = []; for (let j = 0; j < N; j++) if (j % W === k) idx.push(j);
      const l = lse(idx.map(j => sc[j]));
      const out = Array.from({ length: D }, (_, d) => idx.reduce((q, j) => q + Math.exp(sc[j] - l) * vals[j][d], 0));
      parts.push({ idx, l, out });
    }
    const LL = lse(parts.map(q => q.l)), w = parts.map(q => Math.exp(q.l - LL));
    const merged = Array.from({ length: D }, (_, d) => parts.reduce((q, pt, k) => q + w[k] * pt.out[d], 0));
    const naive = Array.from({ length: D }, (_, d) => parts.reduce((q, pt) => q + pt.out[d], 0) / W);
    const err = a => Math.max(...a.map((v, d) => Math.abs(v - ref[d])));
    // bars
    const el = svgRoot($('#lse-svg'), 740, 170), X0 = 30, BW = 43, mx = Math.max(...p), BH = 112;
    el.append(s('line', { x1: X0, x2: X0 + N * BW, y1: 140, y2: 140, style: 'stroke:var(--axis)' }));
    p.forEach((pj, j) => {
      const hh = Math.max(1.5, pj / mx * BH), x = X0 + j * BW + 4;
      const b = s('path', { d: `M${x} 140 V${140 - hh + 3} q0 -3 3 -3 H${x + BW - 11} q3 0 3 3 V140 Z`, style: `fill:${RC(j % W)}` }); el.append(b);
      const ttl = s('title'); ttl.textContent = `token ${j} · rank ${j % W} · score ${sc[j].toFixed(3)} · p = ${(pj * 100).toFixed(2)}%`; b.append(ttl);
      if (pj > .03) el.append(text(x + (BW - 8) / 2, 140 - hh - 4, (pj * 100).toFixed(0) + '%', { anchor: 'middle', size: 9.5, cls: 'lab' }));
      el.append(text(x + (BW - 8) / 2, 153, 't' + j, { anchor: 'middle', size: 9.5, cls: 'lab' }));
      el.append(text(x + (BW - 8) / 2, 165, 'r' + (j % W), { anchor: 'middle', size: 8.5, cls: 'lab' }));
    });
    const tb = $('#lse-tbl'); tb.innerHTML = '<tr><th>Rank</th><th>Tokens it stores</th><th class="num">lse<sub>r</sub></th><th class="num">w<sub>r</sub> = exp(lse<sub>r</sub> − LSE)</th><th class="num">Sum of global p over its tokens</th><th class="num">Local output out<sub>r</sub></th></tr>';
    parts.forEach((pt, k) => tb.append(h('tr', { html: `<td><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${RC(k)};margin-right:6px"></span>rank ${k}</td><td class="mono">${pt.idx.join(', ')}</td><td class="num">${pt.l.toFixed(4)}</td><td class="num">${(w[k] * 100).toFixed(3)}%</td><td class="num">${(pt.idx.reduce((q, j) => q + p[j], 0) * 100).toFixed(3)}%</td><td class="num">${vec(pt.out)}</td>` })));
    const st = $('#lse-stats'); st.innerHTML = '';
    st.append(stat('One GPU, whole cache', `<span class="mono" style="font-size:14px">${vec(ref)}</span>`, 'reference output'));
    st.append(stat(`${W} ranks, LSE merge`, `<span class="mono" style="font-size:14px">${vec(merged)}</span>`, `max difference ${err(merged).toExponential(1)} (floating-point rounding only)`, 'good'));
    st.append(stat('Wrong way: plain average', `<span class="mono" style="font-size:14px">${vec(naive)}</span>`, `max error ${err(naive).toFixed(3)}: partial softmaxes cannot simply be averaged`, W > 1 ? 'bad' : ''));
  }
  seg('#lse-w', [1, 2, 4, 8], W, v => { W = v; render(); });
  slider('lse-t', v => (v / 10).toFixed(1), v => { spread = v / 10; render(); });
  $('#lse-roll').onclick = () => { seed = (seed * 31 + 17) % 100003; render(); };
  render();
})();

// ------------------------------------------------------------------ 7d · knobs calculator
(() => {
  const M = { r1: { heads: 128, rank: 512, v: 128, layers: 61, name: 'DeepSeek-R1' }, glm: { heads: 64, rank: 512, v: 256, layers: null, name: 'GLM-5.2' } };
  let model = 'r1', tp = 8, dcp = 8, back = 'auto';
  const kernelW = g => [16, 32, 64, 128].find(v => v >= g);
  function render() {
    const m = M[model], q = $('#kn-q').checked, pbm = $('#kn-p').checked;
    if (dcp > tp) dcp = tp;
    seg('#kn-dcp', [2, 4, 8].filter(v => v <= tp), dcp, v => { dcp = v; render(); });
    const own = m.heads / tp, G = own * dcp, kw = kernelW(G);
    const be = { auto: 1, a2a: 1, ag_rs: 2, mailbox: 0 }[back];
    const coll = (q ? 0 : 1) + be, collOld = 3;
    const pay = G * (pbm ? m.v : m.rank), payOld = G * m.rank;
    const st = $('#kn-stats'); st.innerHTML = '';
    st.append(stat('Heads each rank attends with', `${G}`, `${own} of its own × dcp ${dcp}` + (kw ? (kw !== G ? ` · padded to ${kw} for the kernel` : ' · native kernel width') : ' · wider than 128: folded-kernel fallback')));
    st.append(stat('Collective launches per layer, per step', String(coll), `original path: ${collOld}` + (m.layers ? ` · ${coll * m.layers} vs ${collOld * m.layers} per decode step over ${m.layers} layers` : ''), coll < collOld ? 'good' : ''));
    st.append(stat('Merge payload per decoded token, per layer', fmtN(pay) + ' values', `${G} heads × ${pbm ? m.v + ' (v_head_dim)' : m.rank + ' (kv_lora_rank)'} · ${(payOld / pay).toFixed(0)}× ${pbm ? 'smaller than' : 'the same as'} merging before the projection`, pbm ? 'good' : ''));
    const bars = $('#kn-bars'); bars.innerHTML = '';
    bars.append(barRow('launches, old', 1, 'var(--neutral-s)', collOld + ' / layer'));
    bars.append(barRow('launches, now', coll / collOld, RC(0), coll + ' / layer'));
    bars.append(barRow('payload, old', 1, 'var(--neutral-s)', fmtN(payOld) + ' values'));
    bars.append(barRow('payload, now', pay / payOld, RC(0), fmtN(pay) + ' values'));
  }
  seg('#kn-tp', [4, 8], tp, v => { tp = v; render(); });
  seg('#kn-b', [['auto', 'auto (a2a)'], ['ag_rs', 'ag_rs'], ['a2a', 'a2a'], ['mailbox', 'mailbox']], back, v => { back = v; render(); });
  $('#kn-m').onchange = e => { model = e.target.value; render(); };
  $('#kn-q').onchange = render; $('#kn-p').onchange = render;
  render();
})();

// ------------------------------------------------------------------ 7e · capacity
const CAP = { g: 192, w: 86, u: .9, bytes: 1, L: 32768 };
function renderCap() {
  const perTok = 576 * 61 * CAP.bytes, free = Math.max(0, CAP.g * CAP.u - CAP.w), q = $('#cap-q').checked;
  const pool = d => free * 1e9 / (perTok / d) * (q && d > 1 ? .94 : 1);
  const st = $('#cap-stats'); st.innerHTML = '';
  const seqGB = CAP.L * perTok / 1e9;
  st.append(stat('KV per token, all 61 layers', (perTok / 1024).toFixed(1) + ' KiB', `576 values × 61 layers × ${CAP.bytes} byte${CAP.bytes > 1 ? 's' : ''}`));
  st.append(stat(`One ${fmtTok(CAP.L)}-token sequence`, seqGB.toFixed(2) + ' GB', `on every GPU without DCP · ${(seqGB / 8).toFixed(2)} GB per GPU with dcp 8`));
  st.append(stat('Free for KV per GPU', free.toFixed(0) + ' GB', `${CAP.g} GB × ${pct(CAP.u)} − ${CAP.w} GB weights`));
  st.append(stat('Sequences that fit, dcp 1', fmtN(Math.floor(pool(1) / CAP.L)), `pool of ${fmtN(pool(1))} tokens`));
  st.append(stat('Sequences that fit, dcp 8', fmtN(Math.floor(pool(8) / CAP.L)), `pool of ${fmtN(pool(8))} tokens · ${(pool(8) / pool(1)).toFixed(1)}× more`, 'good'));
  const Ls = []; for (let e = 12; e <= 20.01; e += .5) Ls.push(Math.round(Math.pow(2, e)));
  const ser = [1, 2, 4, 8].map((d, i) => ({ name: d === 1 ? 'dcp 1 (TP only)' : 'dcp ' + d, short: 'dcp ' + d, color: RC(i), pts: Ls.map(L => [L, Math.max(.5, pool(d) / L)]) }));
  lineChart($('#cap-c'), {
    series: ser, xLog: true, yLog: true, yMin: .5, yMax: 20000, yTicks: [1, 10, 100, 1000, 10000], xTicks: [4096, 16384, 65536, 262144, 1048576], xFmt: fmtTok, xLabel: 'context tokens per sequence',
    yFmt: v => fmtN(v), tipX: v => fmtN(v) + ' tokens per sequence', tipY: v => v < 1 ? 'does not fit' : fmtN(Math.floor(v)) + ' sequences', vlines: [{ x: CAP.L, label: 'selected' }], h: 300, r: 64,
  });
}
slider('cap-u', v => v + '%', v => { CAP.u = v / 100; renderCap(); });
seg('#cap-d', [[1, 'fp8'], [2, 'bf16']], 1, v => { CAP.bytes = v; renderCap(); });
$('#cap-g').onchange = e => { CAP.g = +e.target.value; renderCap(); };
$('#cap-l').onchange = e => { CAP.L = +e.target.value; renderCap(); };
$('#cap-w').oninput = e => { CAP.w = Math.max(0, +e.target.value || 0); renderCap(); };
$('#cap-q').onchange = renderCap;
redraw.push(renderCap);

// ------------------------------------------------------------------ 8 · world builder
(() => {
  let tp = 4, pcp = 2, dcp = 1, merge = 1;
  function render() {
    const world = tp * pcp, msgs = $('#wb-msgs'), gp = $('#wb-gpus'); msgs.innerHTML = ''; gp.innerHTML = '';
    const msg = (c, t) => msgs.append(h('div', { class: 'msg ' + c, html: t }));
    let valid = true;
    if (world > 8) { msg('err', `tp × pcp = ${world} GPUs. The guide's limit is tp × pcp ≤ 8 (single node).`); valid = false; }
    if (tp % dcp) { msg('err', `tp % dcp must be 0: ${tp} TP ranks cannot be grouped into DCP groups of ${dcp}.`); valid = false; }
    if (valid) {
      msg('ok', `World size ${world}: ${pcp > 1 ? `${pcp} PCP groups × ${tp} TP rank${tp > 1 ? 's' : ''}` : `${tp} TP rank${tp > 1 ? 's' : ''}`}` + (dcp > 1 ? `, each TP group split into ${tp / dcp} DCP group${tp / dcp > 1 ? 's' : ''} of ${dcp}.` : '.'));
      if (world < 8) msg('warn', `${8 - world} of 8 GPUs unused. DCP never adds GPUs; only tp and pcp set the world size.`);
      if (pcp > 1) msg('ok', `PCP on: each GPU prefills 1/${pcp} of the prompt tokens. DeepSeek-V4 only. KV stays full on every rank; decode is not split.`);
      if (pcp > 1 && tp === 1 && merge) msg('ok', 'Eligible for prefill TBO (<code>--enable-tbo</code>): requires merge = 1 and tp = 1.');
      if (pcp > 1 && tp > 1) msg('warn', 'TBO not available with tp &gt; 1 under PCP (may hang).');
      if (pcp > 1 && !merge) msg('warn', `Merge = 0: MoE expert weights are replicated across the ${pcp} PCP groups (${pcp}× the expert memory per GPU of merge = 1).`);
      if (dcp > 1) msg('ok', `DCP on: each GPU stores 1/${dcp} of the KV cache and attends with ${dcp}× its own head count. MLA models only.`);
      if (pcp > 1 && dcp > 1) msg('warn', 'PCP + DCP together: "combined use not validated" in the guide. They also target different models today (DeepSeek-V4 vs MLA V3-family).');
      if (pcp === 1 && dcp === 1) msg('ok', 'Plain tensor parallel: the baseline both guides compare against.');
    }
    $('#wb-cli').textContent = (pcp > 1 && !merge ? 'ATOM_PCP_MOE_MERGE=0 \\\n' : '') + `python -m atom.entrypoints.openai_server --model <model> \\\n    -tp ${tp}` + (pcp > 1 ? ` -pcp ${pcp}` : '') + (dcp > 1 ? ` -dcp ${dcp}` : '') + ' --kv_cache_dtype fp8';
    for (let g = 0; g < 8; g++) {
      const on = valid && g < world, tr = g % tp, pr = Math.floor(g / tp), dg = Math.floor(tr / dcp), dr = tr % dcp;
      const meter = (lab, f, col, txt) => h('div', { class: 'm' }, h('span', {}, lab), h('div', { class: 'trk' }, h('i', { style: `width:${f * 100}%;background:${col}` })), h('em', {}, txt));
      const moe = tp * (merge ? pcp : 1);
      gp.append(h('div', { class: 'gpu' + (on ? '' : ' off') }, h('div', { class: 'gh' }, h('span', {}, 'GPU ' + g), h('span', { style: 'color:var(--muted);font-weight:400' }, on ? '' : 'unused')),
        on ? [h('div', { class: 'ranks' }, `tp ${tr}` + (pcp > 1 ? ` · pcp ${pr}` : '') + (dcp > 1 ? ` · dcp ${dg}.${dr}` : '')),
          meter('dense wts', 1 / tp, RC(0), frac(tp)), meter('MoE wts', 1 / moe, RC(6), frac(moe)), meter('KV cache', 1 / dcp, RC(2), frac(dcp)), meter('prefill tok', 1 / pcp, RC(1), frac(pcp))] : h('div', { class: 'ranks' }, '—')));
    }
  }
  seg('#wb-tp', [1, 2, 4, 8], tp, v => { tp = v; render(); });
  seg('#wb-pcp', [1, 2, 4, 8], pcp, v => { pcp = v; render(); });
  seg('#wb-dcp', [1, 2, 4, 8], dcp, v => { dcp = v; render(); });
  seg('#wb-m', [[1, '1'], [0, '0']], merge, v => { merge = v; render(); });
  render();
})();

// ------------------------------------------------------------------ 9 · chooser
(() => {
  const opts = [
    ['Long prompts, short answers (RAG, document Q&A), DeepSeek-V4', '<b>Prefill context parallel.</b> Prefill dominates the request and TTFT is what users feel. Start with <code>-tp 4 -pcp 2</code>, turn chunked prefill off and raise <code>--max-num-batched-tokens</code> above the prompt length. On MI355X-class hardware also try <code>-tp 1 -pcp 8 --enable-tbo</code>.'],
    ['Long generations (reasoning, code), any prompt length', '<b>Plain TP (plus EP for MoE).</b> Decode dominates. PCP does not split decode and trades away TP ranks that decode would have used, so the guide says not to enable it here. DCP only helps if you are also out of KV memory.'],
    ['Many concurrent long conversations on an MLA model, KV memory is the limit', '<b>Decode context parallel.</b> <code>-tp 8 -dcp 8</code> makes the KV pool roughly 8× larger without adding hardware. You pay a merge per layer per decode step, so check TPOT at your real batch size; the defaults (QREP, project-before-merge, a2a or mailbox) exist to keep that small.'],
    ['Short contexts, plenty of free KV memory', '<b>Neither.</b> The guide lists this as the case to avoid for DCP: it adds per-step decode communication that buys nothing when memory is not the constraint. PCP has nothing to split either.'],
    ['Long prompts on an ordinary multi-head attention model', '<b>Ulysses sequence parallel (<code>-sp</code>)</b> is the token-splitting option that fits: it needs real heads divisible by the rank count, and it also divides the KV cache by head. In ATOM it is narrowly validated (MiniMax-M3 at SP4, <code>-tp 1</code> only). PCP is not available for these models today, and DCP does not apply because TP already splits a multi-head cache.'],
    ['Training on very long sequences', '<b>Megatron sequence parallel and context parallel</b> (or Ulysses). These are the training-side relatives: SP to stop TP replicating activations, CP / ring attention when one GPU cannot hold a whole sequence\'s activations even once. They are not ATOM serving flags.'],
  ];
  const host = $('#pick'), note = $('#pick-note');
  opts.forEach(([q, a], i) => { const b = h('button', { type: 'button' }, q); b.onclick = () => { [...host.children].forEach(c => c.classList.remove('on')); b.classList.add('on'); note.innerHTML = a; }; host.append(b); if (!i) b.click(); });
})();

// ------------------------------------------------------------------ chrome
renderPcp(); renderCap();
let rz; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => redraw.forEach(f => f()), 150); });
$('#theme').onclick = () => {
  const root = document.documentElement, dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
};
const links = [...document.querySelectorAll('#toc a')], byId = Object.fromEntries(links.map(a => [a.getAttribute('href').slice(1), a]));
const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { links.forEach(a => a.classList.remove('on')); byId[e.target.id]?.classList.add('on'); } }), { rootMargin: '-15% 0px -75% 0px' });
Object.keys(byId).forEach(id => { const t = document.getElementById(id); if (t) io.observe(t); });
})();
