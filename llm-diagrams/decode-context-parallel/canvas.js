/* Global matrix canvas: every matrix product of one layer for one new token.
   One row per chip, one column per step. Input left, weight above, output where they meet.
   Collectives are vertical links between the chips that take part. Model definition comes from app.js (DCPX). */
(() => {
'use strict';
const { TP, H, ARCH, cur, stores, copiesOf, onArch } = window.DCPX;
const NS = 'http://www.w3.org/2000/svg';
const $ = q => document.querySelector(q);
const s = (tag, attrs = {}, ...kids) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); kids.flat().forEach(c => e.append(c)); return e; };
const RC = i => `var(--r${i % 8})`;
const txt = (x, y, str, o = {}) => { const t = s('text', { x, y, 'text-anchor': o.anchor || 'start', style: `pointer-events:none;font-size:${o.size || 12}px;font-family:${o.sans ? 'var(--sans)' : 'var(--mono)'};${o.fill ? 'fill:' + o.fill + ';' : o.muted ? 'fill:var(--muted);' : ''}${o.weight ? 'font-weight:' + o.weight + ';' : ''}` }); t.textContent = str; return t; };

// ---------------------------------------------------------------- layout
const LH = 300, LG = 84, Y0 = 96, HP = 12, D512 = H * HP, NT = 12;           // lane height / gap, first lane, px per head, px for 512, cached tokens drawn
const COLS = { proj: [120, 470], cache: [750, 280], attn: [1200, 370], out: [1760, 270], moe: [2200, 660] };
const BUS = { kv: 670, gather: 1115, merge: 1665, sum: 2115, end: 2945 };
const WW = 3060, WH = Y0 + TP * LH + (TP - 1) * LG + 20;
const ly = r => Y0 + r * (LH + LG);

const wrap = $('#gv-wrap'), view = $('#gv'), svg = s('svg', { style: 'width:100%;height:100%;display:block' }), world = s('g');
svg.append(s('defs', {}, s('marker', { id: 'gv-arr', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, s('path', { d: 'M0 0 L10 5 L0 10 z', style: 'fill:var(--muted)' }))), world);
view.append(svg);
let T = { x: 0, y: 0, k: 1 }, dcp = 0, sel = null, touched = false, anim = 0;
const apply = () => world.setAttribute('transform', `translate(${T.x} ${T.y}) scale(${T.k})`);
const boxT = (x, y, w, h) => { const vw = view.clientWidth, vh = view.clientHeight, k = Math.min(vw / w, vh / h) * .97; return { k, x: (vw - w * k) / 2 - x * k, y: (vh - h * k) / 2 - y * k }; };
function fit() { cancelAnimationFrame(anim); T = boxT(0, 0, WW, WH); touched = false; apply(); }
function fly(to) {
  cancelAnimationFrame(anim); touched = true;
  if (matchMedia('(prefers-reduced-motion: reduce)').matches || document.hidden) { T = to; return apply(); }
  const a = { ...T }, t0 = performance.now();
  const tick = now => { const u = Math.min(1, (now - t0) / 450), e = 1 - (1 - u) ** 3; for (const p of ['x', 'y', 'k']) T[p] = a[p] + (to[p] - a[p]) * e; apply(); if (u < 1) anim = requestAnimationFrame(tick); };
  anim = requestAnimationFrame(tick);
}
function zoom(f, cx, cy) { cancelAnimationFrame(anim); touched = true; const k = Math.max(.12, Math.min(4, T.k * f)); f = k / T.k; T.x = cx - (cx - T.x) * f; T.y = cy - (cy - T.y) * f; T.k = k; apply(); }

// ---------------------------------------------------------------- drawing primitives
const E = 'e', N = 'n';
function mat(x, y, w, h, rc, cc, fill, o = {}) {
  const gp = 1.2, cw = (w - (cc - 1) * gp) / cc, ch = (h - (rc - 1) * gp) / rc;
  for (let i = Math.min(o.sheets || 1, 4) - 1; i >= 1; i--) world.append(s('rect', { x: x + i * 5, y: y - i * 5, width: w, height: h, rx: 2, style: `fill:${o.ghost};fill-opacity:.35;stroke:var(--ink);stroke-width:.8` }));
  world.append(s('rect', { x, y, width: w, height: h, style: 'fill:var(--panel)' }));
  for (let r = 0; r < rc; r++) for (let c = 0; c < cc; c++) { const f = fill(r, c);
    world.append(s('rect', { x: x + c * (cw + gp), y: y + r * (ch + gp), width: cw, height: ch, rx: 1, style: `fill:${f === N ? 'var(--neutral-f)' : f === E ? 'var(--empty-f)' : RC(f)};${o.pale ? 'fill-opacity:.5' : ''}` })); }
  world.append(s('rect', { x: x - 1.5, y: y - 1.5, width: w + 3, height: h + 3, rx: 3, style: 'fill:none;stroke:var(--ink);stroke-width:1.2' }));
  return { x, y, w, h, r: x + w, b: y + h, cx: x + w / 2, cy: y + h / 2 };
}
const above = (m, name, dims, up = 0) => { world.append(txt(m.x, m.y - 20 - up, name, { weight: 700, size: 13 })); world.append(txt(m.x, m.y - 7 - up, dims, { muted: 1, size: 11 })); };
const below = (m, name, dims) => { world.append(txt(m.x, m.b + 16, name, { weight: 700, size: 13 })); world.append(txt(m.x, m.b + 30, dims, { muted: 1, size: 11 })); };
/* the contracted dimension: top edge of the left operand, left edge of the operand above */
function contract(a, bs, label) {
  const ln = (x1, y1, x2, y2) => world.append(s('line', { x1, y1, x2, y2, style: 'stroke:var(--accent);stroke-width:3;stroke-linecap:round' }));
  ln(a.x, a.y - 5, a.r, a.y - 5); bs.forEach(b => ln(b.x - 5, b.y, b.x - 5, b.b));
  world.append(txt(bs[0].x - 10, bs[0].y + 11, label, { anchor: 'end', size: 11, fill: 'var(--accent)', weight: 700 }));
}
function arrow(pts, o = {}) {
  world.append(s('path', { d: pts.map((p, i) => (i ? 'L' : 'M') + p[0] + ' ' + p[1]).join(' '), ...(o.plain ? {} : { 'marker-end': 'url(#gv-arr)' }), style: `fill:none;stroke:var(--muted);stroke-width:1.6;stroke-linejoin:round;${o.dash ? 'stroke-dasharray:5 4;' : ''}${o.faint ? 'opacity:.4;' : ''}` }));
  if (o.label) world.append(txt(o.lx, o.ly, o.label, { size: 11.5, muted: 1, sans: 1, anchor: o.anchor }));
}
/* a collective: link chips a..b at x, with a node on each chip's line and a label in the first gap */
function bus(id, x, a, b, yOf, lines, dcpOwned) {
  const col = dcpOwned ? 'var(--accent)' : 'var(--ink)', fg = dcpOwned ? '#fff' : 'var(--panel)';
  world.append(s('line', { x1: x, x2: x, y1: yOf(a), y2: yOf(b), style: `stroke:${col};stroke-width:5;stroke-linecap:round` }));
  for (let r = a; r <= b; r++) world.append(s('circle', { cx: x, cy: yOf(r), r: 7.5, style: `fill:${col};stroke:var(--panel);stroke-width:2` }));
  const w = Math.max(...lines.map(l => l.length)) * 7.4 + 22, h = lines.length * 17 + 12, cy = ly(a) + LH + LG / 2;
  world.append(s('rect', { x: x - w / 2, y: cy - h / 2, width: w, height: h, rx: 10, 'data-id': id, style: `fill:${col};cursor:pointer` }));
  lines.forEach((l, i) => world.append(txt(x, cy - h / 2 + 20 + i * 17, l, { anchor: 'middle', size: 12.5, weight: i ? 500 : 700, fill: fg })));
}
const note = (id, r, str, fill) => world.append(txt(COLS[id][0] + 22, ly(r) + LH - 13, str, { size: 12, sans: 1, muted: !fill, fill, weight: fill ? 600 : 0 }));

// ---------------------------------------------------------------- shapes for the current tab and mode
function shapes() {
  const a = cur(), D = dcp ? a.dcp : 1, mla = a === ARCH.mla, q0 = stores(a, D, 0), kvH = q0.k1 - q0.k0 + 1;
  return { a, D, mla, kvH, nH: 2 * D, hd: a.hd, Q: H * a.hd, myQ: 2 * a.hd, KV: mla ? 128 : a.kv * 64, myKV: mla ? 128 : (stores(a, 1, 0).k1 + 1) * 64, stKV: mla ? 128 : kvH * 64, L: D > 1 ? 'L/' + D : 'L', copies: copiesOf(a, 1) };
}

// ---------------------------------------------------------------- the scene
function build() {
  world.innerHTML = '';
  const S = shapes(), { a, D, mla } = S, KW = mla ? 24 : a.kv * HP, own = h => h >> 1;
  // headings and cards
  const head = (id, t, sub) => { world.append(txt(COLS[id][0] + 2, 46, t, { size: 34, weight: 700, sans: 1 })); world.append(txt(COLS[id][0] + 2, 74, sub, { size: 17, muted: 1, sans: 1 })); };
  head('proj', '1  Make Q, K, V', 'x times three weights');
  head('cache', '2  KV cache', 'past tokens, ' + (D > 1 ? 'cut by token' : S.copies > 1 ? 'copied!' : 'cut by head'));
  head('attn', '3  Attention', 'q·Kᵀ, softmax, then ·V');
  head('out', '4  Output', 'cut on the input side');
  head('moe', '5  MoE feed-forward', 'whole experts per chip');
  for (let r = 0; r < TP; r++) {
    for (const id in COLS) world.append(s('rect', { x: COLS[id][0], y: ly(r), width: COLS[id][1], height: LH, rx: 14, 'data-id': id, class: 'gv-stage' + (sel === id ? ' sel' : '') }));
    world.append(s('circle', { cx: 32, cy: ly(r) + LH / 2 - 7, r: 11, style: `fill:${RC(r)}` }));
    world.append(txt(20, ly(r) + LH / 2 + 28, 'chip ' + r, { size: 22, weight: 700, sans: 1 }));
  }
  const qY = r => ly(r) + 252, outY = {}, aY = r => ly(r) + 169;

  for (let r = 0; r < TP; r++) {
    const y = ly(r), g0 = Math.floor(r / D) * D, st = stores(a, D, r), tp = stores(a, 1, r);
    // ---- 1 projections: one x, three weights
    const px = COLS.proj[0] + 22, ry = y + 162, wy = y + 58, QW = mla ? D512 * 1.6 : D512;
    const x = mat(px, ry, D512, 14, 1, 1, () => N);
    const wq = mat(x.r + 10, wy, QW, D512, 1, H, (_, c) => own(c) === r ? r : E), q = mat(wq.x, ry, QW, 14, 1, H, (_, c) => own(c) === r ? r : E);
    const kf = (_, c) => c >= tp.k0 && c <= tp.k1 ? r : E, pitch = Math.max(KW, 78) + 16;
    const wk = mat(wq.r + 16, wy, KW, D512, 1, a.kv, kf), k = mat(wk.x, ry, KW, 14, 1, a.kv, kf), ws = [wq, wk];
    let last = k;
    above(wq, 'W_Q', `512 × ${S.Q}`); above(wk, mla ? 'W_C' : 'W_K', `512 × ${S.KV}`);
    if (!mla) { const wv = mat(wk.x + pitch, wy, KW, D512, 1, a.kv, kf); last = mat(wv.x, ry, KW, 14, 1, a.kv, kf); above(wv, 'W_V', `512 × ${S.KV}`); below(last, 'v', `1 × ${S.myKV}`); ws.push(wv); }
    below(x, 'x: new token', '1 × 512'); below(q, 'q', `1 × ${S.myQ}`); below(k, mla ? 'c' : 'k', `1 × ${S.myKV}`);
    contract(x, ws, '512');
    note('proj', r, S.copies > 1 ? (S.copies === 2 ? `K and V slices also on chip ${r ^ 1}` : `the ${mla ? 'latent' : 'K and V'} weights are on every chip`) : 'every slice lives on one chip only');

    // ---- 2 cache
    const cx = COLS.cache[0] + 24, cy = y + 40, has = (t, c) => c >= st.k0 && c <= st.k1 && st.tok(t) ? r : E;
    const K = mat(cx, cy, KW, 120, NT, a.kv, has), fresh = X => mat(X, cy + 125, KW, 10, 1, a.kv, (_, c) => has(NT, c)); fresh(cx); world.append(txt(cx - 5, cy + 133, 'new', { size: 9.5, weight: 700, anchor: 'end', sans: 1 })); above(K, mla ? 'latent c' : 'K', `${S.L} × ${S.stKV}`);
    if (!mla) { const V = mat(cx + Math.max(KW, 78) + 36, cy, KW, 120, NT, a.kv, has); fresh(V.x); above(V, 'V', `${S.L} × ${S.stKV}`); }
    world.append(txt(cx, cy + 152, mla ? 'rows: tokens  ·  one shared latent' : 'rows: tokens  ·  columns: KV heads', { size: 10.5, muted: 1, sans: 1 }));
    if (D > 1) note('cache', r, `past tokens ${r % D}, ${r % D + D}, ${r % D + 2 * D}${D < 4 ? ', …' : ''}${r % D ? '' : ' + the new one'}`, 'var(--ok)');
    else note('cache', r, S.copies > 1 ? (S.copies === 2 ? `identical copy on chip ${r ^ 1}` : 'identical copy on all 4 chips') : 'nobody else stores these', S.copies > 1 ? 'var(--bad)' : 'var(--ok)');

    // k, v → cache (token 12 goes to position 12 mod D = 0 of its group)
    const keep = r % D === 0, ky = ry + 7, gatherKV = D > 1 && a.kv > TP;
    arrow([[last.r + 5, ky], [COLS.cache[0] - 4, ky]], { dash: !keep, faint: !keep, label: gatherKV ? '' : keep ? 'append row' : 'not kept', lx: COLS.proj[0] + COLS.proj[1] + 14, ly: ky - 8 });

    // ---- q → attention (runs under the cache)
    arrow([[q.r - 5, q.b + 4], [q.r - 5, qY(r)], [COLS.attn[0] + 18, qY(r)]], { plain: 1 });
    world.append(txt(COLS.cache[0] + 24, qY(r) - 7, 'q passes by', { size: 10.5, muted: 1, sans: 1 }));
    // ---- cache → attention
    arrow([[COLS.cache[0] + COLS.cache[1] + 3, y + 110], [COLS.attn[0] - 4, y + 110]], { dash: 1, label: mla ? 'c' : 'K, V', lx: COLS.cache[0] + COLS.cache[1] + 14, ly: y + 102 });

    // ---- 3 attention: q · Kᵀ → S → softmax · V → out, as one chain
    const n = NT / D + (keep ? 1 : 0), LP = 10 * n, yS = y + 64 + Math.max(10 * (NT / D + 1), 40) + 10, rowH = S.nH * 13, ax = COLS.attn[0] + 50, rowOwner = i => own(g0 * 2 + i), sh = S.kvH, up = (Math.min(sh, 4) - 1) * 5;
    const qa = mat(ax, yS, 40, rowH, S.nH, 1, rowOwner), kt = mat(qa.r + 20, yS - 50, LP, 40, 1, n, () => r, { sheets: sh, ghost: RC(r) });
    const sc = mat(kt.x, yS, LP, rowH, S.nH, n, rowOwner, { pale: D > 1 }), vx = sc.r + 46 + up;
    const vv = mat(vx, yS - 10 - LP, 40, LP, n, 1, () => r, { sheets: sh, ghost: RC(r) }), o = mat(vx, yS, 40, rowH, S.nH, 1, rowOwner, { pale: D > 1 });
    above(kt, mla ? 'cᵀ' : 'Kᵀ', `${S.hd} × ${S.L}`, up); above(vv, mla ? 'c' : 'V', `${S.L} × ${S.hd}`, up);
    below(qa, 'q', `${S.nH} × ${S.hd}`); below(sc, D > 2 ? 'S' : 'softmax(S)', `${S.nH} × ${S.L}`); below(o, D > 1 ? 'partial' : 'out', `${S.nH} × ${S.hd}`);
    contract(qa, [kt], String(S.hd)); contract(sc, [vv], S.L);
    arrow([[COLS.attn[0] + 18, qY(r)], [COLS.attn[0] + 18, qa.cy], [qa.x - 5, qa.cy]]);
    let oR = o.r;
    if (D > 1) { const l = mat(o.r + 12, yS, 8, rowH, S.nH, 1, rowOwner); oR = l.r; world.append(txt(l.r + 5, yS + 10, 'lse', { size: 11, muted: 1 })); }
    note('attn', r, sh > 1 ? `one K and V per head: ${sh} separate products` : mla ? `one latent, shared by these ${S.nH} heads` : `one K and V, shared by these ${S.nH} heads`);
    outY[r] = o.cy;

    // ---- 4 output projection
    const ox = COLS.out[0] + 24, mine = i => own(i) === r ? r : E;
    const av = mat(ox, ry, D512, 14, 1, H, (_, c) => mine(c)), wo = mat(av.r + 14, wy, D512, D512, H, 1, i => mine(i)), pt = mat(wo.x, ry, D512, 14, 1, 1, () => r, { pale: 1 });
    above(wo, 'W_O', `${S.Q} × 512`); below(av, 'a (my heads)', `1 × ${S.myQ}`); below(pt, 'partial sum', '1 × 512'); contract(av, [wo], String(S.Q));
    note('out', r, 'my rows of W_O only');
    arrow(D > 1 ? [[oR + 5, o.cy], [BUS.merge, o.cy]] : [[oR + 5, o.cy], [BUS.merge, o.cy], [BUS.merge, aY(r)], [av.x - 5, aY(r)]], { plain: D > 1 });
    if (D > 1) arrow([[BUS.merge, aY(r)], [av.x - 5, aY(r)]]);
    else world.append(txt(BUS.merge - 6, o.cy + 18, 'no traffic', { size: 11.5, muted: 1, sans: 1, anchor: 'end' }));

    // ---- 5 MoE: router, then a chain x′ · W_up → h · W_down
    const mx = COLS.moe[0] + 24, my = y + 198, x2 = mat(mx, my, D512, 14, 1, 1, () => N), wg = mat(x2.r + 14, my - 10 - D512, 26, D512, 1, 1, () => N), gs = mat(wg.x, my, 26, 14, 1, 1, () => N);
    above(wg, 'W_g', '512 × 8'); below(x2, 'x′', '1 × 512'); below(gs, 'scores', '1 × 8'); contract(x2, [wg], '512');
    arrow([[pt.r + 5, aY(r)], [BUS.sum, aY(r)], [BUS.sum, my + 7], [x2.x - 5, my + 7]]);
    const x3 = mat(mx + 246, my, D512, 14, 1, 1, () => N), wu = mat(x3.r + 14, my - 10 - D512, 120, D512, 1, 1, () => r, { sheets: 2, ghost: RC(r) }), hh = mat(wu.x, my, 120, 14, 1, 1, () => r);
    const wd = mat(hh.r + 20, my - 10 - 120, D512, 120, 1, 1, () => r, { sheets: 2, ghost: RC(r) }), p2 = mat(wd.x, my, D512, 14, 1, 1, () => r, { pale: 1 });
    above(wu, 'W_up', '512 × 2048', 5); above(wd, 'W_down', '2048 × 512', 5); below(x3, 'x′', '1 × 512'); below(hh, 'h', '1 × 2048'); below(p2, 'partial sum', '1 × 512'); contract(x3, [wu], '512'); contract(hh, [wd], '');
    arrow([[gs.r + 5, my + 7], [x3.x - 5, my + 7]], { label: 'pick 2 of 8', lx: gs.r + 12, ly: my - 2 });
    note('moe', r, `holds experts ${2 * r} and ${2 * r + 1} of 8, uncut`);
    arrow([[p2.r + 5, my + 7], [BUS.end + 90, my + 7]]);
  }

  // ---- collectives
  for (let g = 0; D > 1 && g < TP; g += D) {
    const e = g + D - 1;
    if (a.kv > TP) bus('gather', BUS.kv, g, e, r => ly(r) + 169, ['GATHER k, v', 'to one chip'], 1);
    bus('gather', BUS.gather, g, e, qY, ['ALL-GATHER q', `each sends 2 × ${S.hd}`], 1);
    for (let r = g; r <= e; r++) world.append(s('line', { x1: BUS.merge, x2: BUS.merge, y1: Math.min(outY[r], aY(r)), y2: Math.max(outY[r], aY(r)), style: 'stroke:var(--accent);stroke-width:5' }));
    bus('merge', BUS.merge, g, e, aY, ['ALL-GATHER lse', 'REDUCE-SCATTER out', `${S.nH} × ${S.hd} → 2 × ${S.hd}`], 1);
  }
  bus('out', BUS.sum, 0, TP - 1, aY, ['ALL-REDUCE', '1 × 512'], 0);
  bus('moe', BUS.end, 0, TP - 1, r => ly(r) + 205, ['ALL-REDUCE', '1 × 512'], 0);
  detail(S);
}

// ---------------------------------------------------------------- text for each block: [title, product, cut, one chip holds, collective]
function info(S) {
  const { a, D, mla } = S, on = D > 1, none = 'None';
  const cutKV = mla ? 'Not cut: the latent has no head dimension, so every chip has the whole weight' : S.copies === 1 ? `Output dim of W_K, W_V: ${S.KV} → 4 × 128 (2 KV heads each)` : `Output dim ${S.KV} is only ${a.kv} KV head${a.kv > 1 ? 's' : ''} × 64, so each slice is <b>copied</b> onto ${S.copies} chips`;
  const out = {
    proj: ['1 · Make Q, K, V', `x[1×512] · W_Q[512×${S.Q}]; ` + (mla ? 'x · W_C[512×128]' : `x · W_K, W_V[512×${S.KV}]`), `Output dim of W_Q: ${S.Q} → 4 × ${S.myQ} (2 heads each). ${cutKV}`, `q [1×${S.myQ}], ` + (mla ? 'c [1×128]' : `k and v [1×${S.myKV}] each`), on && a.kv > TP ? 'Gather the 8 heads\' k and v onto the one chip that stores this token' : none],
    cache: ['2 · KV cache', mla ? 'c [L×128]' : `K, V [L×${S.KV}]`, on ? `<b>Token dim</b>: L → ${D} × L/${D}, dealt out one by one` : S.copies > 1 ? `Cannot be cut ${TP} ways: stored <b>${S.copies} times over</b>` : '<b>Head dim</b>: 512 → 4 × 128', mla ? `c [${S.L}×128]` : `K and V [${S.L}×${S.stKV}] each`, none + ' (storage)'],
    gather: ['Share the queries', `q [2×${S.hd}] → [${S.nH}×${S.hd}]`, 'Head dim is put back together inside the group', `q for all ${S.nH} heads of the group`, `<b>All-gather</b>, groups of ${D}`],
    attn: ['3 · Attention', `q[${S.nH}×${S.hd}] · ${mla ? 'c' : 'K'}ᵀ[${S.hd}×${S.L}] = S[${S.nH}×${S.L}]; softmax(S) · ${mla ? 'c' : 'V'}[${S.L}×${S.hd}]` + (S.kvH > 1 ? `, where each of the ${S.nH} rows uses its own head's K and V` : ''), on ? `${D}× more heads, ${D}× fewer tokens than without DCP: same amount of maths` : 'Head dim: 2 of the 8 heads', `out [${S.nH}×${S.hd}]` + (on ? ` (partial) and lse [${S.nH}×1]` : ', final'), none],
    merge: ['Merge the partial answers', `out = Σ<sub>chips</sub> exp(lse<sub>chip</sub> − LSE) · out<sub>chip</sub>`, `Head dim is cut again: ${S.nH} → 2 heads per chip`, `out [2×${S.hd}], identical to the no-DCP result`, `<b>All-gather</b> lse [${S.nH}×1] + <b>reduce-scatter</b> out, groups of ${D}`],
    out: ['4 · Output projection', `a[1×${S.Q}] · W_O[${S.Q}×512]`, `<b>Input</b> dim ${S.Q} → 4 × ${S.myQ}. That is the dimension being summed, so each chip gets only part of the sum`, 'partial sum [1×512]', '<b>All-reduce</b> [1×512], all 4 chips'],
    moe: ['5 · MoE feed-forward', 'x′[1×512] · W_g[512×8]; then x′ · W_up[512×2048] · W_down[2048×512] (activation omitted)', '<b>Expert</b> axis: 8 → 4 × 2 whole experts. The router is not cut', 'partial sum [1×512] from the chosen experts it owns', '<b>All-reduce</b> [1×512], all 4 chips'],
  };
  if (!on) { delete out.gather; delete out.merge; }
  return out;
}
const LAB = ['Matrix product', 'Which dimension is cut', 'One chip holds', 'Collective'];
function detail(S) {
  const inf = info(S), ids = Object.keys(inf), tb = $('#gv-tbl'), mode = `${S.a.tab}, TP 4${S.D > 1 ? ' + DCP ' + S.D : ' only'}`;
  if (sel && !inf[sel]) sel = null;
  tb.innerHTML = sel ? `<tr><th colspan="2">${inf[sel][0]}  ·  ${mode}</th></tr>` + LAB.map((l, i) => `<tr><td>${l}</td><td>${inf[sel][i + 1]}</td></tr>`).join('')
    : '<tr><td style="font-weight:400;color:var(--muted);white-space:normal">Click any block or collective for its shapes, or use “Next block” to walk through them in order.</td></tr>';
  $('#gv-sum-t').textContent = mode;
  $('#gv-sum').innerHTML = `<tr><th>Step</th>${LAB.map(l => `<th>${l}</th>`).join('')}</tr>` + ids.map(id => `<tr${id === 'gather' || id === 'merge' ? ' class="dcp-row"' : ''}><td>${inf[id][0]}</td>${inf[id].slice(1).map(v => `<td>${v}</td>`).join('')}</tr>`).join('');
  const i = ids.indexOf(sel); $('#gv-prev').disabled = i <= 0; $('#gv-step').textContent = i < 0 ? '' : `${i + 1} of ${ids.length}`;
  $('#gv-warn').innerHTML = S.a === ARCH.mha && S.D > 1 ? '<div class="note"><b>What-if.</b> MHA does not need DCP and vLLM refuses to turn it on. It is drawn here because the mechanism is easiest to follow on MHA: compare the coloured area in column 2 with “TP 4 only”. Same amount stored, more traffic.</div>' : S.mla ? '<div class="note"><b>MLA shapes.</b> W_Q and W_O are drawn already multiplied by MLA\'s “up-projections”, so queries meet the 128-wide latent directly. Its separate positional part is left out.</div>' : '';
}
const focus = id => { const right = k => COLS[k][0] + COLS[k][1], X = id === 'gather' ? [COLS.cache[0], right('attn')] : id === 'merge' ? [COLS.attn[0], right('out')] : [COLS[id][0], id === 'moe' ? BUS.end + 80 : id === 'out' ? BUS.sum + 80 : right(id)]; fly(boxT(X[0] - 20, 0, X[1] - X[0] + 40, Y0 + LH + LG + 12)); };
const go = d => { const ids = Object.keys(info(shapes())), i = ids.indexOf(sel); sel = ids[i < 0 ? 0 : (i + d + ids.length) % ids.length]; build(); focus(sel); };

// ---------------------------------------------------------------- interaction
let drag = null;
view.addEventListener('pointerdown', e => { cancelAnimationFrame(anim); drag = { x: e.clientX, y: e.clientY, tx: T.x, ty: T.y, moved: false }; view.setPointerCapture(e.pointerId); view.classList.add('dragging'); });
view.addEventListener('pointermove', e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = touched = true; if (drag.moved) { T.x = drag.tx + dx; T.y = drag.ty + dy; apply(); } });
const endDrag = () => { drag = null; view.classList.remove('dragging'); };
view.addEventListener('pointercancel', endDrag);
view.addEventListener('pointerup', e => { if (!drag) return; const moved = drag.moved; endDrag();
  if (!moved) { const hit = document.elementsFromPoint(e.clientX, e.clientY).find(n => n.dataset && n.dataset.id); sel = hit ? (sel === hit.dataset.id ? null : hit.dataset.id) : null; build(); } });
view.addEventListener('wheel', e => { e.preventDefault(); const bb = view.getBoundingClientRect(); zoom(Math.exp(-e.deltaY * (e.ctrlKey ? .01 : .0018)), e.clientX - bb.left, e.clientY - bb.top); }, { passive: false });
const mid = f => zoom(f, view.clientWidth / 2, view.clientHeight / 2);
$('#gv-in').onclick = () => mid(1.3); $('#gv-out').onclick = () => mid(1 / 1.3); $('#gv-fit').onclick = fit;
$('#gv-next').onclick = () => go(1); $('#gv-prev').onclick = () => go(-1);
const setFull = on => { wrap.classList.toggle('full', on); $('#gv-full').textContent = on ? 'Exit full screen' : 'Full screen'; requestAnimationFrame(fit); };
$('#gv-full').onclick = () => setFull(!wrap.classList.contains('full'));
window.addEventListener('keydown', e => { if (e.key === 'Escape' && wrap.classList.contains('full')) setFull(false); });
const modeHost = $('#gv-mode'); modeHost.classList.add('seg');
function modes() { modeHost.innerHTML = ''; [[0, 'TP 4 only'], [1, 'TP 4 + DCP ' + cur().dcp]].forEach(([v, l]) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = l; b.setAttribute('aria-pressed', String(v === dcp)); if (v === dcp) b.classList.add('on'); b.onclick = () => { dcp = v; modes(); build(); }; modeHost.append(b); }); }
const lg = $('#gv-legend');
for (let r = 0; r < TP; r++) lg.insertAdjacentHTML('beforeend', `<span><i style="background:${RC(r)}"></i>chip ${r}</span>`);
lg.insertAdjacentHTML('beforeend', '<span><i style="background:var(--neutral-f);border:1px solid var(--neutral-s)"></i>same on every chip</span><span><i style="background:var(--empty-f);border:1px solid var(--neutral-s)"></i>not on this chip</span><span><i style="background:var(--accent);height:4px;width:16px;border-radius:2px"></i>dimension summed away</span><span><i style="background:var(--accent);border-radius:6px;width:20px"></i>traffic added by DCP</span><span><i style="background:var(--ink);border-radius:6px;width:20px"></i>traffic there anyway</span>');
onArch(() => { modes(); build(); });
fit();
let rz; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { if (!touched) fit(); }, 150); });
})();
