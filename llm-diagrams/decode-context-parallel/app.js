/* Decode context parallel explainer: figures, animations, simulations. Plain script, no build.
   One small model is used everywhere: hidden size 512, 8 query heads of 64, on 4 chips. Only the KV side changes between tabs. */
(() => {
'use strict';
const NS = 'http://www.w3.org/2000/svg';
const $ = (q, r = document) => r.querySelector(q);
const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const k in attrs) { if (k === 'class') e.className = attrs[k]; else if (k === 'html') e.innerHTML = attrs[k]; else if (k.startsWith('on')) e.addEventListener(k.slice(2), attrs[k]); else e.setAttribute(k, attrs[k]); }
  kids.flat().forEach(c => e.append(c)); return e;
};
const s = (tag, attrs = {}, ...kids) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); kids.flat().forEach(c => e.append(c)); return e; };
const RC = i => `var(--r${i % 8})`, RT = i => `var(--rt${i % 8})`;
const rect = (x, y, w, hh, fill, style = '') => s('rect', { x, y, width: w, height: hh, rx: 3, class: 'cell', style: `fill:${fill};${style}` });
const text = (x, y, str, o = {}) => { const t = s('text', { x, y, 'text-anchor': o.anchor || 'start', class: o.cls || '', style: `font-size:${o.size || 11}px;${o.fill ? 'fill:' + o.fill + ';' : ''}${o.weight ? 'font-weight:' + o.weight + ';' : ''}` }); t.textContent = str; return t; };
const svgRoot = (host, w, hh) => { const el = s('svg', { viewBox: `0 0 ${w} ${hh}`, role: 'img' }); host.innerHTML = ''; host.append(el); return el; };
const fmtN = v => v >= 1e3 ? +(v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + 'K' : String(Math.round(v));
function seg(host, opts, val, cb) {
  if (typeof host === 'string') host = $(host);
  host.classList.add('seg'); host.innerHTML = '';
  opts.forEach(o => { const [v, l] = Array.isArray(o) ? o : [o, o]; const b = h('button', { type: 'button', 'aria-pressed': String(v === val) }, String(l)); if (v === val) b.classList.add('on');
    b.onclick = () => { [...host.children].forEach(c => { c.classList.remove('on'); c.setAttribute('aria-pressed', 'false'); }); b.classList.add('on'); b.setAttribute('aria-pressed', 'true'); cb(v); }; host.append(b); });
}
function slider(id, fmt, cb) { const el = $('#' + id), out = $('#' + id + '-o'); el.addEventListener('input', () => { out.textContent = fmt(+el.value); cb(+el.value); }); out.textContent = fmt(+el.value); }
function stepper(prefix, n, render, auto) {
  let i = 0, timer = null;
  const dots = $(`#${prefix}-dots`), prev = $(`#${prefix}-prev`), next = $(`#${prefix}-next`), lab = $(`#${prefix}-n`), play = $(`#${prefix}-play`);
  for (let k = 0; k < n; k++) dots.append(h('i', { onclick: () => { stop(); set(k); } }));
  function set(k) { i = Math.max(0, Math.min(n - 1, k)); [...dots.children].forEach((d, j) => d.classList.toggle('on', j <= i)); prev.disabled = i === 0; next.textContent = i === n - 1 ? 'Restart ↺' : 'Next →'; lab.textContent = `step ${i + 1} of ${n}`; render(i); }
  function stop() { if (timer) { clearInterval(timer); timer = null; if (play) play.textContent = '▶ Auto-play'; } }
  prev.onclick = () => { stop(); set(i - 1); };
  next.onclick = () => { stop(); set(i === n - 1 ? 0 : i + 1); };
  if (play) play.onclick = () => { if (timer) return stop(); play.textContent = '❚❚ Pause'; if (i === n - 1) set(0); timer = setInterval(() => { if (i === n - 1) stop(); else set(i + 1); }, auto || 2200); };
  set(0);
  return { refresh: () => set(i) };
}
const stat = (k, v, sub, cls = '') => h('div', { class: 'stat ' + cls }, h('div', { class: 'k', html: k }), h('div', { class: 'v', html: v }), sub ? h('div', { class: 's', html: sub }) : '');
const barRow = (label, f, color, val) => h('div', { class: 'bar-row' }, h('span', {}, label), h('div', { class: 'trk' }, h('i', { style: `width:${Math.max(0, Math.min(1, f)) * 100}%;background:${color}` })), h('span', { class: 'val' }, val));

// ------------------------------------------------------------------ the model, shared by every figure (and by canvas.js)
const TP = 4, H = 8, LAYERS = 32;
const ARCH = {
  mha: { tab: 'MHA', kv: 8, hd: 64, dcp: 4, name: 'Multi-head attention', what: '8 KV heads: every query head has its own K and V.' },
  gqa: { tab: 'GQA', kv: 2, hd: 64, dcp: 2, name: 'Grouped-query attention', what: '2 KV heads: query heads 0–3 share one, 4–7 share the other.' },
  mqa: { tab: 'MQA', kv: 1, hd: 64, dcp: 4, name: 'Multi-query attention', what: '1 KV head, shared by all 8 query heads.' },
  mla: { tab: 'MLA', kv: 1, hd: 128, dcp: 4, name: 'Multi-head latent attention', what: 'No K or V is stored at all: one latent vector of 128 numbers per token, shared by all 8 query heads.' },
};
let arch = 'mha'; const subs = [];
const cur = () => ARCH[arch];
/* What chip r stores when the 4 TP chips are grouped by d: KV heads k0..k1, and only tokens t with t mod d = r mod d. */
const stores = (a, d, r) => { const h0 = Math.floor(r / d) * d * 2, h1 = h0 + d * 2 - 1; return { k0: Math.floor(h0 * a.kv / H), k1: Math.floor(h1 * a.kv / H), tok: t => t % d === r % d }; };
const copiesOf = (a, d) => { const q = stores(a, d, 0); return TP * (q.k1 - q.k0 + 1) / d / a.kv; };
const numsPerToken = (a, d) => { const q = stores(a, d, 0); return (a === ARCH.mla ? 128 : (q.k1 - q.k0 + 1) * 64 * 2) / d; };   // numbers one chip stores, per token, per layer
const bytesPerToken = (a, d) => numsPerToken(a, d) * 2 * LAYERS;                                                             // 16-bit values
const tabHosts = [...document.querySelectorAll('.arch-tabs')];
const syncTabs = () => tabHosts.forEach(t => [...t.children].forEach((b, i) => { const on = Object.keys(ARCH)[i] === arch; b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); }));
tabHosts.forEach(t => seg(t, Object.keys(ARCH).map(k => [k, ARCH[k].tab]), arch, v => { arch = v; syncTabs(); subs.forEach(f => f()); }));
const onArch = f => { subs.push(f); f(); };
window.DCPX = { TP, H, ARCH, cur, stores, copiesOf, onArch, get arch() { return arch; } };

// ------------------------------------------------------------------ 1 · who stores what
(() => {
  let on = 0; const NT = 12, CH = 12, HW = 12;
  function panel(el, x, y, a, fill, title, sub, col) {
    const cw = a === ARCH.mla ? 24 : HW;
    el.append(text(x, y - 22, title, { size: 12, weight: 700, fill: col }));
    el.append(text(x, y - 8, sub, { size: 10, cls: 'lab' }));
    for (let t = 0; t < NT; t++) for (let k = 0; k < a.kv; k++) {
      const f = fill(t, k), cx = x + k * cw, cy = y + t * CH;
      if (!f.length) el.append(rect(cx, cy, cw - 1.5, CH - 1.5, 'var(--empty-f)'));
      else f.forEach((c, i) => el.append(s('rect', { x: cx + i * (cw - 1.5) / f.length, y: cy, width: (cw - 1.5) / f.length, height: CH - 1.5, style: `fill:${RC(c)}` })));
    }
    el.append(s('rect', { x: x - 2.5, y: y - 2.5, width: a.kv * cw + 3.5, height: NT * CH + 3.5, rx: 4, style: 'fill:none;stroke:var(--ink);stroke-width:1' }));
  }
  function render() {
    const a = cur(), d = on ? a.dcp : 1, el = svgRoot($('#hd-svg'), 740, 214), Y = 46, all = [0, 1, 2, 3];
    seg('#hd-d', [[0, 'TP 4 only'], [1, 'TP 4 + DCP ' + a.dcp]], on, v => { on = v; render(); });
    const has = (r, t, k) => { const q = stores(a, d, r); return k >= q.k0 && k <= q.k1 && q.tok(t); };
    const W = a === ARCH.mla ? 128 : a.kv * 64;
    for (let t = 0; t < NT; t += 1) el.append(text(34, Y + t * CH + 9, 't' + t, { size: 8.5, cls: 'lab', anchor: 'end' }));
    panel(el, 42, Y, a, (t, k) => all.filter(r => has(r, t, k)), a === ARCH.mla ? 'the cache' : 'the K cache', `L × ${W}`);
    all.forEach(r => panel(el, 206 + r * 136, Y, a, (t, k) => has(r, t, k) ? [r] : [], 'chip ' + r + ' stores', (() => { const q = stores(a, d, r); const w = a === ARCH.mla ? 128 : (q.k1 - q.k0 + 1) * 64; return `${d > 1 ? 'L/' + d : 'L'} × ${w}`; })(), RC(r)));
    el.append(text(42, 208, a === ARCH.mla ? 'one column = the shared latent' : `rows = tokens, columns = KV heads (64 wide each)`, { size: 10, cls: 'lab' }));
    const st = $('#hd-stats'), c = copiesOf(a, d); st.innerHTML = '';
    st.append(stat('Times each cached number is stored', c + '×', c > 1 ? 'the rest is duplicates' : 'no waste', c > 1 ? 'bad' : 'good'));
    st.append(stat('One chip keeps, per token, per layer', String(numsPerToken(a, d)), arch === 'mla' ? 'numbers (latent)' : 'numbers (K and V together)'));
    st.append(stat('If nothing were copied', String(numsPerToken(a, 1) / copiesOf(a, 1)), 'numbers per chip'));
    $('#hd-note').innerHTML = `<b>${a.name}.</b> ${a.what} ` + ({
      mha: on ? 'With DCP forced on, each chip holds <b>all 8 heads but a quarter of the tokens</b>, instead of 2 heads and all the tokens. Count the coloured cells: 24 either way. The tile changed shape, not size, so there is nothing to gain.' : 'Eight heads over four chips is two each. Every chip stores its own two columns and nobody stores anybody else\'s. <b>This is the healthy case.</b> Now click GQA or MQA.',
      gqa: on ? 'Chips 0 and 1 split the tokens of KV head 0 between them; chips 2 and 3 do the same for KV head 1. The copies are gone.' : 'Two columns cannot be dealt to four chips. Chips 0 and 1 both need column 0, so <b>both store all of it</b>. Same for chips 2 and 3 with column 1.',
      mqa: on ? 'The single column is dealt out row by row: chip 0 takes tokens 0, 4, 8, chip 1 takes 1, 5, 9, and so on. Stored exactly once.' : 'There is one column and every chip\'s query heads need it. <b>All four chips store the identical cache.</b> Cutting by head is impossible, so now switch DCP on and cut by token.',
      mla: on ? 'Same cure as MQA: the rows of the shared latent are dealt across the four chips.' : 'Same disease as MQA: one shared thing that every head reads, so <b>all four chips keep a full copy</b>.',
    })[arch];
  }
  onArch(render);
})();

// ------------------------------------------------------------------ 2 · bytes per chip, all types side by side
(() => {
  const host = $('#cmp-bars'), max = numsPerToken(ARCH.mha, 1);
  Object.values(ARCH).forEach(a => {
    const c = copiesOf(a, 1), n1 = numsPerToken(a, 1), n2 = numsPerToken(a, a.dcp);
    host.append(barRow(a.tab, n1 / max, c > 1 ? 'var(--bad)' : 'var(--ok)', c > 1 ? `${n1} (${c} copies)` : `${n1} (no copies)`));
    if (a !== ARCH.mha) host.append(barRow('+ DCP ' + a.dcp, n2 / max, 'var(--ok)', `${n2} (no copies)`));
  });
})();

// ------------------------------------------------------------------ 3 · memory fill simulation
(() => {
  let L = 65536, G = 40, n = 0, timer = null;
  const per = d => L * bytesPerToken(cur(), d) / 1e9, cap = d => Math.floor(G / per(d));
  function draw() {
    const d = cur().dcp;
    [[1, 0], [d, 1]].forEach(([dd, i]) => {
      const c = cap(dd), live = Math.min(n, c), wait = n - live;
      $(`#sim-f${i}`).style.height = (live * per(dd) / G * 100) + '%'; $(`#sim-f${i}`).style.background = wait > 0 ? 'var(--bad)' : RC(2);
      $(`#sim-c${i}`).textContent = `${(live * per(dd)).toFixed(1)} / ${G} GB`;
      $(`#sim-n${i}`).innerHTML = `per conversation: ${per(dd).toFixed(2)} GB on this chip<br>decoding now: <b class="good">${live}</b> of ${n} arrived<br>` + (wait > 0 ? `<b class="bad">${wait} waiting or evicted</b> (full at ${c})` : `room for ${c - live} more`);
    });
    $('#sim-h1').textContent = 'TP 4 + DCP ' + d;
    $('#sim-note').innerHTML = arch === 'mha' ? 'With MHA the two tanks fill at the same speed. Nothing was duplicated, so DCP has nothing to free up. Try MQA.' : `With ${cur().tab}, plain TP fills up ${copiesOf(cur(), 1)}× sooner, because ${copiesOf(cur(), 1) === 2 ? 'half' : 'three quarters'} of what the chips store is duplicates.`;
  }
  const stop = () => { clearInterval(timer); timer = null; $('#sim-play').textContent = '▶ Play'; };
  const end = () => Math.ceil(cap(cur().dcp) * 1.1);
  $('#sim-play').onclick = () => { if (timer) return stop(); if (n >= end()) n = 0; $('#sim-play').textContent = '❚❚ Pause'; timer = setInterval(() => { n++; draw(); if (n >= end()) stop(); }, Math.max(15, 5000 / cap(cur().dcp))); };
  $('#sim-reset').onclick = () => { stop(); n = 0; draw(); };
  $('#sim-l').onchange = e => { L = +e.target.value; draw(); };
  slider('sim-g', v => v + ' GB', v => { G = v; draw(); });
  onArch(() => { stop(); n = 0; draw(); });
})();

// ------------------------------------------------------------------ 4a · dealing animation
(() => {
  let k = 0, timer = null; const N = 16, X0 = 70, CW = 38;
  function draw() {
    const el = svgRoot($('#deal-svg'), 740, 190);
    el.append(text(8, 26, 'tokens', { size: 10.5, cls: 'lab' }));
    for (let i = 0; i < N; i++) { const dealt = i < k; el.append(rect(X0 + i * CW, 10, CW - 4, 24, dealt ? 'var(--empty-f)' : 'var(--neutral-f)', dealt ? '' : 'stroke:var(--neutral-s)')); el.append(text(X0 + i * CW + (CW - 4) / 2, 26, String(i), { anchor: 'middle', size: 10.5, cls: dealt ? 'lab' : '' })); }
    for (let r = 0; r < 4; r++) {
      el.append(text(8, 72 + r * 32, 'chip ' + r, { size: 11, weight: 600 }));
      for (let j = 0; j < 4; j++) { const i = j * 4 + r, on = i < k; el.append(rect(X0 + j * CW, 56 + r * 32, CW - 4, 24, on ? RC(r) : 'var(--empty-f)', i === k - 1 ? 'stroke:var(--ink);stroke-width:2' : '')); if (on) el.append(text(X0 + j * CW + (CW - 4) / 2, 72 + r * 32, String(i), { anchor: 'middle', size: 10.5, fill: RT(r) })); }
      el.append(text(X0 + 4 * CW + 10, 72 + r * 32, `${Math.max(0, Math.ceil((k - r) / 4))} tokens`, { size: 10.5, cls: 'lab' }));
    }
    el.append(text(X0 + 4 * CW + 110, 104, 'Without DCP each of these four chips', { size: 11, cls: 'lab' })); el.append(text(X0 + 4 * CW + 110, 119, `would hold all ${k} tokens.`, { size: 11, cls: 'lab' }));
    $('#deal-n').textContent = k < N ? `token ${k} → chip ${k % 4}` : 'each chip holds a quarter';
  }
  const stop = () => { clearInterval(timer); timer = null; $('#deal-play').textContent = '▶ Deal'; };
  $('#deal-play').onclick = () => { if (timer) return stop(); if (k >= N) k = 0; $('#deal-play').textContent = '❚❚ Pause'; timer = setInterval(() => { k++; draw(); if (k >= N) stop(); }, 320); };
  $('#deal-reset').onclick = () => { stop(); k = 0; draw(); };
  draw();
})();

// ------------------------------------------------------------------ 4b · decode step
(() => {
  const held = { mha: 'K, V of the 8 heads, tokens:', gqa: 'shared K, V, tokens:', mqa: 'shared K, V, tokens:', mla: 'shared latent, tokens:' };
  const notes = (d, a) => [
    `<b>Before the step.</b> Twelve tokens are cached and dealt out, ${12 / d} per chip${d < 4 ? ' within each pair' : ''}. Each chip owns two query heads (one coloured block). A new token arrives.`,
    '<b>Ask the questions.</b> Tensor parallel as usual: each chip computes the queries for its own two heads. So far nothing differs from running without DCP.',
    `<b>Share the questions.</b> A chip's heads also need notes held by its group-mates, so the ${d} chips of a group send each other their queries. Now each holds all ${2 * d}. One <em>all-gather</em> inside the group.`,
    `<b>Look up locally.</b> Each chip answers all ${2 * d} questions using only the tokens it stores. The answers are pale because they are partial. Each comes with one extra number saying how strongly those tokens matched.`,
    `<b>Combine.</b> Every answer travels back to the chip that owns the head (follow the colours). There the ${d} partial answers are blended, weighted by how strongly each chip's tokens matched.`,
    `<b>Carry on as normal.</b> Each chip holds the exact attention output for its own two heads, just as it would without DCP. The new token's notes are kept by one chip per group: token 12 goes to position 12 mod ${d} = 0.` + (a === 'mha' ? ' With MHA that chip needs the K and V of all 8 heads, so they have to be collected there first.' : ''),
  ];
  function render(i) {
    const a = cur(), D = a.dcp, el = svgRoot($('#ds-svg'), 740, 250), CWd = 175;
    for (let r = 0; r < 4; r++) {
      const x = 4 + r * 184, g0 = Math.floor(r / D) * D, inG = g => g >= g0 && g < g0 + D;
      el.append(s('rect', { x, y: 4, width: CWd, height: 222, rx: 10, style: `fill:var(--bg);stroke:${RC(r)}` }));
      el.append(text(x + 10, 22, 'chip ' + r, { size: 12, weight: 600 }));
      if (D < 4) el.append(text(x + CWd - 10, 22, 'group ' + g0 / D, { size: 10, cls: 'lab', anchor: 'end' }));
      el.append(text(x + 10, 42, 'questions (queries) held', { cls: 'lab', size: 9.5 }));
      for (let g = 0; g < 4; g++) { const on = i >= 1 && g === r || i >= 2 && inG(g); el.append(rect(x + 10 + g * 39, 47, 36, 18, on ? RC(g) : 'var(--empty-f)')); el.append(text(x + 10 + g * 39 + 18, 60, `h${g * 2}–${g * 2 + 1}`, { anchor: 'middle', size: 8, fill: on ? RT(g) : 'var(--muted)' })); }
      el.append(text(x + 10, 94, held[arch], { cls: 'lab', size: 9.5 }));
      const mine = []; for (let t = 0; t < 12; t++) if (t % D === r % D) mine.push(t); if (i === 5 && r % D === 0) mine.push(12);
      const tw = D === 4 ? 34 : 22;
      mine.forEach((t, k) => { el.append(rect(x + 10 + k * tw, 98, tw - 3, 20, t === 12 ? 'var(--accent)' : RC(r), i === 3 ? 'stroke:var(--ink);stroke-width:1.5' : '')); el.append(text(x + 10 + (tw - 3) / 2 + k * tw, 112, String(t), { anchor: 'middle', size: 10, fill: t === 12 ? '#fff' : RT(r) })); });
      el.append(text(x + 10, 136, 'partial answers', { cls: 'lab', size: 9.5 }));
      for (let g = 0; g < 4; g++) el.append(rect(x + 10 + g * 39, 141, 36, 18, i >= 3 && inG(g) ? RC(g) : 'var(--empty-f)', i >= 3 && inG(g) ? 'opacity:.45' : ''));
      el.append(text(x + 10, 191, 'final answer for my heads', { cls: 'lab', size: 9.5 }));
      el.append(rect(x + 10, 196, 48, 22, i >= 4 ? RC(r) : 'var(--empty-f)'));
      el.append(text(x + 66, 211, `h${r * 2}–${r * 2 + 1}`, { size: 9.5, cls: 'lab' }));
    }
    const band = (y, lab) => { for (let g = 0; g < 4 / D; g++) { const x1 = 8 + g * D * 184, x2 = x1 + D * 184 - 17, m = (x1 + x2) / 2, w = lab.length * 6.4 + 16; el.append(s('line', { x1, x2, y1: y, y2: y, style: 'stroke:var(--accent);stroke-width:2;stroke-dasharray:6 4' })); el.append(s('rect', { x: m - w / 2, y: y - 9, width: w, height: 18, rx: 9, style: 'fill:var(--accent)' })); el.append(text(m, y + 3.5, lab, { anchor: 'middle', size: 10.5, fill: '#fff', weight: 600 })); } };
    if (i === 2) band(76, 'all-gather the queries');
    if (i === 4) band(171, 'send home and blend');
    if (i === 5) el.append(text(8, 244, 'then: output projection → all-reduce across all 4 chips → feed-forward / MoE', { size: 10.5, fill: 'var(--accent)' }));
    $('#ds-note').innerHTML = notes(D, arch)[i];
  }
  const st = stepper('ds', 6, render, 2600);
  subs.push(() => st.refresh());
})();

// ------------------------------------------------------------------ 6 · LSE merge
(() => {
  let seed = 11; const N = 16, W = 4, D = 3;
  const rng = a => () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const lse = a => { const m = Math.max(...a); return m + Math.log(a.reduce((q, v) => q + Math.exp(v - m), 0)); };
  const vec = v => '[' + v.map(x => x.toFixed(3)).join(', ') + ']';
  function render() {
    const r = rng(seed), g = () => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
    const sc = Array.from({ length: N }, () => g() * 1.8), vals = Array.from({ length: N }, () => Array.from({ length: D }, g));
    const L = lse(sc), p = sc.map(v => Math.exp(v - L)), ref = Array.from({ length: D }, (_, d) => p.reduce((q, pj, j) => q + pj * vals[j][d], 0));
    const parts = [0, 1, 2, 3].map(k => { const idx = []; for (let j = k; j < N; j += W) idx.push(j); const l = lse(idx.map(j => sc[j])); return { l, out: Array.from({ length: D }, (_, d) => idx.reduce((q, j) => q + Math.exp(sc[j] - l) * vals[j][d], 0)) }; });
    const LL = lse(parts.map(q => q.l)), w = parts.map(q => Math.exp(q.l - LL));
    const merged = Array.from({ length: D }, (_, d) => parts.reduce((q, pt, k) => q + w[k] * pt.out[d], 0)), naive = Array.from({ length: D }, (_, d) => parts.reduce((q, pt) => q + pt.out[d], 0) / W);
    const err = a => Math.max(...a.map((v, d) => Math.abs(v - ref[d])));
    const el = svgRoot($('#lse-svg'), 740, 160), X0 = 30, BW = 43, mx = Math.max(...p);
    el.append(s('line', { x1: X0, x2: X0 + N * BW, y1: 130, y2: 130, style: 'stroke:var(--axis)' }));
    p.forEach((pj, j) => { const hh = Math.max(1.5, pj / mx * 104), x = X0 + j * BW + 4; el.append(s('path', { d: `M${x} 130 V${130 - hh + 3} q0 -3 3 -3 H${x + BW - 11} q3 0 3 3 V130 Z`, style: `fill:${RC(j % W)}` })); if (pj > .03) el.append(text(x + (BW - 8) / 2, 130 - hh - 4, (pj * 100).toFixed(0) + '%', { anchor: 'middle', size: 9.5, cls: 'lab' })); el.append(text(x + (BW - 8) / 2, 143, 't' + j, { anchor: 'middle', size: 9.5, cls: 'lab' })); el.append(text(x + (BW - 8) / 2, 155, 'chip ' + (j % W), { anchor: 'middle', size: 8, cls: 'lab' })); });
    const bars = $('#lse-bars'); bars.innerHTML = ''; w.forEach((v, k) => bars.append(barRow('chip ' + k, v, RC(k), (v * 100).toFixed(1) + '% of the say')));
    const st = $('#lse-stats'); st.innerHTML = '';
    st.append(stat('One chip with everything', `<span class="mono" style="font-size:14px">${vec(ref)}</span>`, 'the correct answer'));
    st.append(stat('Four chips, weighted blend', `<span class="mono" style="font-size:14px">${vec(merged)}</span>`, `differs by ${err(merged).toExponential(1)}: rounding only`, 'good'));
    st.append(stat('Four chips, plain average', `<span class="mono" style="font-size:14px">${vec(naive)}</span>`, `off by ${err(naive).toFixed(3)}: wrong`, 'bad'));
  }
  $('#lse-roll').onclick = () => { seed = (seed * 31 + 17) % 100003; render(); };
  render();
})();

// ------------------------------------------------------------------ 7 · throughput vs interactivity
const PF = { L: 65536, G: 40, o: .08 };
function renderPerf() {
  const host = $('#pf-c'), a = cur(), D = a.dcp; host.innerHTML = '';
  const cap = d => Math.max(1, Math.floor(PF.G / (PF.L * bytesPerToken(a, d) / 1e9)));
  const step = (B, d) => (1.2 + .02 * B) * (d > 1 ? 1 + PF.o : 1);                       // ms
  const curve = d => { const pts = []; for (let B = 1; B <= cap(d); B++) pts.push({ B, x: 1000 / step(B, d), y: B / step(B, d) * 1000 / TP }); return pts; };
  const ser = [{ name: 'TP 4 only', color: 'var(--r0)', pts: curve(1) }, { name: 'TP 4 + DCP ' + D, color: 'var(--r1)', pts: curve(D) }];
  const end = ser.map(q => q.pts[q.pts.length - 1]);
  const st = $('#pf-stats'); st.innerHTML = '';
  st.append(stat('Largest decode batch, TP only', String(cap(1)), `peak ${fmtN(end[0].y)} tok/s per chip at ${Math.round(end[0].x)} tok/s per user`));
  st.append(stat('Largest decode batch, DCP ' + D, String(cap(D)), `peak ${fmtN(end[1].y)} tok/s per chip at ${Math.round(end[1].x)} tok/s per user`, cap(D) > cap(1) ? 'good' : 'bad'));
  st.append(stat('Peak throughput per chip', (end[1].y / end[0].y).toFixed(2) + '×', 'with DCP, against without', end[1].y > end[0].y ? 'good' : 'bad'));
  st.append(stat('Same batch, cost of DCP', '−' + (PF.o / (1 + PF.o) * 100).toFixed(1) + '%', 'throughput and speed per user', 'bad'));
  $('#pf-note').innerHTML = arch === 'mha' ? '<b>MHA: DCP only costs.</b> Both curves stop at the same batch size and the DCP one sits lower everywhere.' : `<b>${a.tab}: DCP extends the curve.</b> Slightly worse where both fit, but it carries on to a batch ${(cap(D) / cap(1)).toFixed(0)}× larger.`;
  const W = Math.max(320, host.clientWidth || 640), HH = 320, m = { l: 54, r: 20, t: 14, b: 40 }, iw = W - m.l - m.r, ih = HH - m.t - m.b;
  const xmax = 900, ymax = Math.max(...end.map(e => e.y)) * 1.15, X = v => m.l + v / xmax * iw, Y = v => m.t + ih - v / ymax * ih;
  host.append(h('div', { class: 'legend' }, ser.map(q => h('span', {}, h('i', { class: 'ln', style: `background:${q.color}` }), q.name)), h('span', {}, h('i', { style: 'background:var(--bad);border-radius:50%' }), 'KV memory full: curve cannot continue')));
  const el = s('svg', { viewBox: `0 0 ${W} ${HH}`, role: 'img' }); host.append(el);
  const stp = ymax > 8000 ? 2000 : ymax > 4000 ? 1000 : ymax > 1500 ? 500 : 200;
  for (let v = 0; v <= ymax; v += stp) { el.append(s('line', { x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v), style: 'stroke:var(--grid)' })); el.append(text(m.l - 7, Y(v) + 3.5, fmtN(v), { anchor: 'end', cls: 'lab', size: 10.5 })); }
  for (let v = 0; v <= xmax; v += 100) el.append(text(X(v), m.t + ih + 15, String(v), { anchor: 'middle', cls: 'lab', size: 10.5 }));
  el.append(s('line', { x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, style: 'stroke:var(--axis)' }));
  el.append(text(m.l + iw / 2, HH - 4, 'speed for each user (tok/s)  ·  bigger batch ←', { anchor: 'middle', cls: 'lab', size: 11 }));
  const yl = text(13, m.t + ih / 2, 'throughput per chip (tok/s)', { anchor: 'middle', cls: 'lab', size: 11 }); yl.setAttribute('transform', `rotate(-90 13 ${m.t + ih / 2})`); el.append(yl);
  const tip = h('div', { class: 'tip' }); host.append(tip);
  ser.forEach((q, qi) => {
    el.append(s('path', { d: q.pts.map((p, i) => (i ? 'L' : 'M') + X(p.x).toFixed(1) + ' ' + Y(p.y).toFixed(1)).join(''), style: `fill:none;stroke:${q.color};stroke-width:2;stroke-linejoin:round` }));
    const e = end[qi], same = Math.abs(Y(end[0].y) - Y(end[1].y)) < 20 && Math.abs(X(end[0].x) - X(end[1].x)) < 60;
    el.append(s('circle', { cx: X(e.x), cy: Y(e.y), r: 5.5, style: 'fill:var(--bad);stroke:var(--panel);stroke-width:2' }));
    el.append(same && qi ? text(X(e.x) - 9, Y(e.y) + 4, `${q.name}: full at batch ${e.B}`, { size: 10.5, cls: 'lab', anchor: 'end' }) : text(X(e.x) + 9, Y(e.y) - 8, `${q.name}: full at batch ${e.B}`, { size: 10.5, cls: 'lab' }));
    const stride = Math.max(1, Math.round(q.pts.length / 40));
    q.pts.forEach((p, i) => { if (i % stride && i !== q.pts.length - 1) return; const c = s('circle', { cx: X(p.x), cy: Y(p.y), r: 9, style: 'fill:transparent;cursor:crosshair' });
      c.addEventListener('pointerenter', () => { tip.innerHTML = `<b>${q.name}</b><div>decode batch<em>${p.B}</em></div><div>per user<em>${Math.round(p.x)} tok/s</em></div><div>per chip<em>${Math.round(p.y)} tok/s</em></div>`; tip.style.display = 'block'; const bb = el.getBoundingClientRect(), sx = X(p.x) * bb.width / W, sy = Y(p.y) * bb.height / HH; tip.style.left = Math.min(host.clientWidth - tip.offsetWidth, sx + 12) + 'px'; tip.style.top = (el.offsetTop + sy - 10) + 'px'; });
      c.addEventListener('pointerleave', () => tip.style.display = 'none'); el.append(c); });
  });
}
$('#pf-l').onchange = e => { PF.L = +e.target.value; renderPerf(); };
slider('pf-g', v => v + ' GB', v => { PF.G = v; renderPerf(); });
slider('pf-o', v => v + '%', v => { PF.o = v / 100; renderPerf(); });
onArch(renderPerf);

// ------------------------------------------------------------------ 8 · chip map, with vLLM's rules
(() => {
  let d = 1;
  const rule = a => {   // vLLM config/model.py, pcp = 1
    if (d === 1) return ['ok', 'Plain tensor parallel. Always allowed.'];
    if (a === ARCH.mla) return ['ok', `Allowed: TP ${TP} is divisible by DCP ${d}, and MLA is exempt from the KV-head checks.`];
    if (TP <= a.kv) return ['err', `vLLM refuses this: TP (${TP}) must be greater than the number of KV heads (${a.kv}). With ${a.kv} KV heads on ${TP} chips nothing is copied, so there is nothing to fix.`];
    if (d > TP / a.kv) return ['err', `vLLM refuses this: the largest DCP is TP ÷ KV heads = ${TP} ÷ ${a.kv} = ${TP / a.kv}.`];
    return ['ok', `Allowed: TP ${TP} > ${a.kv} KV head${a.kv > 1 ? 's' : ''}, and DCP ${d} ≤ ${TP} ÷ ${a.kv} = ${TP / a.kv}.`];
  };
  function render() {
    const a = cur(), host = $('#rm-cards'); host.innerHTML = '';
    for (let r = 0; r < TP; r++) {
      const grp = Math.floor(r / d), q = stores(a, d, r), g0 = grp * d;
      const heads = h('div', { class: 'hs' }); for (let i = 0; i < H; i++) { const o = i >> 1, inG = o >= g0 && o < g0 + d; heads.append(h('i', { style: o === r ? `background:${RC(r)}` : inG ? `background:${RC(o)};opacity:.4` : '' })); }
      const strip = h('div', { class: 'strip' }); for (let i = 0; i < 16; i++) strip.append(h('i', { style: q.tok(i) ? `background:${RC(r)}` : '' }));
      host.append(h('div', { class: 'rc' }, h('span', { class: 'grp', style: `background:${d > 1 ? RC(grp + 4) : 'var(--neutral-s)'}` }, d > 1 ? 'group ' + grp : 'no DCP'), h('b', {}, 'chip ' + r),
        h('div', { class: 'l' }, d > 1 ? `Query heads: owns 2, works on ${2 * d}` : 'Query heads: owns 2'), heads,
        h('div', { class: 'l' }, a === ARCH.mla ? 'Stores the shared latent for:' : q.k0 === q.k1 ? `Stores KV head ${q.k0} for:` : `Stores KV heads ${q.k0}–${q.k1} for:`), strip, h('div', { class: 'l' }, d > 1 ? `1 token in ${d}` : 'every token')));
    }
    const st = $('#rm-stats'), c = copiesOf(a, d); st.innerHTML = '';
    st.append(stat('DCP groups', d > 1 ? `${TP / d} × ${d} chips` : 'none', `TP ${TP} ÷ DCP ${d}`));
    st.append(stat('Copies of each cached token', c + '×', c === 1 ? 'stored exactly once' : 'still duplicated', c === 1 ? 'good' : 'bad'));
    st.append(stat('One chip keeps, per token', String(numsPerToken(a, d)), 'numbers per layer'));
    const [k, m] = rule(a); $('#rm-msg').innerHTML = `<div class="msg ${k}">${m}</div>`;
  }
  onArch(() => { d = arch === 'mha' ? 1 : cur().dcp; seg('#rm-d', [1, 2, 4], d, v => { d = v; render(); }); render(); });
})();

// ------------------------------------------------------------------ 9 · layer timeline
(() => {
  let dcp = 1, k = -1, timer = null;
  const all = D => [
    ['local', 'Q / K / V projections', 'Each chip multiplies by its own slice of the weights.', 0],
    ['dcp', arch === 'mha' ? 'Gather queries, new k and v' : 'All-gather queries', `Inside each group of ${D}, chips exchange queries so each holds the group's ${2 * D} heads.` + (arch === 'mha' ? ' With MHA, the new k and v of all 8 heads must also be collected on the one chip that stores it.' : ''), 1],
    ['local', 'Attention over own cache rows', 'Each chip scores its queries against the cache rows it stores and forms weighted sums.', 0],
    ['dcp', 'Merge partial outputs', `Inside each group of ${D}, partial outputs are blended and each chip receives its own heads' result.`, 1],
    ['tp', 'Output projection → all-reduce', 'Each chip applies its slice of the output projection; the 4 partial results are summed across all 4 chips.', 0],
    ['local', 'Router: pick 2 of 8 experts', 'Every chip computes the same routing decision from the same hidden state.', 0],
    ['local', 'Run the experts this chip owns', 'Each chip holds 2 whole experts and runs the chosen ones it owns.', 0],
    ['tp', 'All-reduce expert outputs', 'The 4 chips\' partial MoE outputs are summed across all 4 chips. Layer done.', 0],
  ];
  const COL = { local: 'var(--neutral-s)', tp: 'var(--ink)', dcp: 'var(--accent)' };
  const list = () => all(cur().dcp).filter(r => dcp || !r[3]);
  function render() {
    const D = cur().dcp, rows = list(), RH = 30, el = svgRoot($('#tl-svg'), 740, 24 + rows.length * RH), X0 = 268, CW = 114;
    for (let c = 0; c < 4; c++) el.append(text(X0 + c * CW + CW / 2 - 3, 14, 'chip ' + c, { anchor: 'middle', size: 10.5, cls: 'lab' }));
    rows.forEach((r, i) => {
      const y = 22 + i * RH, on = k === i, g = s('g', { style: `opacity:${k < 0 || on ? 1 : .3};transition:opacity .3s` });
      g.append(text(8, y + 18, r[1], { size: 11, weight: on ? 700 : 500 }));
      const span = r[0] === 'local' ? 1 : r[0] === 'dcp' ? D : 4;
      for (let c = 0; c < 4; c += span) g.append(rect(X0 + c * CW, y + 5, span * CW - 6, 18, COL[r[0]]));
      el.append(g);
    });
    $('#tl-note').innerHTML = k < 0 ? `<b>${rows.length} phases, ${rows.filter(r => r[0] !== 'local').length} of them need chip-to-chip traffic.</b> ${dcp ? 'DCP adds the two orange ones, both in the attention half.' : 'Without DCP there are two, both spanning all 4 chips.'} The MoE half is the same either way.` : `<b>${rows[k][1]}.</b> ${rows[k][2]}`;
    $('#tl-n').textContent = k < 0 ? '' : `phase ${k + 1} of ${rows.length}`;
  }
  const stop = () => { clearInterval(timer); timer = null; $('#tl-play').textContent = '▶ Play'; };
  $('#tl-play').onclick = () => { if (timer) return stop(); k = -1; $('#tl-play').textContent = '❚❚ Pause'; timer = setInterval(() => { k++; if (k >= list().length) { k = -1; stop(); } render(); }, 1500); };
  seg('#tl-d', [[0, 'off'], [1, 'on']], dcp, v => { dcp = v; stop(); k = -1; render(); });
  onArch(() => { stop(); k = -1; render(); });
})();

// ------------------------------------------------------------------ chrome
let rz; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(renderPerf, 150); });
$('#theme').onclick = () => { const root = document.documentElement, dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; root.dataset.theme = dark ? 'light' : 'dark'; };
const links = [...document.querySelectorAll('#toc a')], byId = Object.fromEntries(links.map(a => [a.getAttribute('href').slice(1), a]));
const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { links.forEach(a => a.classList.remove('on')); byId[e.target.id]?.classList.add('on'); } }), { rootMargin: '-15% 0px -75% 0px' });
Object.keys(byId).forEach(id => { const t = document.getElementById(id); if (t) io.observe(t); });
})();
