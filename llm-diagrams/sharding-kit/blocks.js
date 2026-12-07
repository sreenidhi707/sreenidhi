/* Shared blocks for the sharding explainers. Needs mx.js. Exposes window.MXB.
   ctx         label helpers, GPU dimming, partial sums and the all-reduce bus
   attention   one MHA attention block under TP 4, drawn on one token band (+ its texts)
   route       deterministic top-2 routing for the MoE pages; expertChain draws one whole expert
   stepCanvas  the stage-by-stage pan / zoom canvas with step tables
   chrome      theme toggle and table-of-contents highlight */
(() => {
'use strict';
const { s, h, txt, line, mat, stack, cuts, contract, arrow, pill, canvas, seg, GPU } = MX;
const $ = q => document.querySelector(q);
const TP = 4, D = 512, NH = 8, HD = 64, FS = .3125, TR = 10, PG = 54, SO = 6, LIFT = 60, SUB = '₀₁₂₃₄₅₆₇₈₉';
const dotRect = (p, x, y, g, sz = 9) => p.append(s('rect', { x, y, width: sz, height: sz, rx: 2, style: `fill:${GPU(g)}` }));
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const badge = (p, cx, bottom, lines) => { const fs = 12, H = lines.length * (fs + 4.5) + 11; return pill(p, cx, bottom - H / 2, lines, { size: fs }); };
function gpuLabels(p, m, axis, dimG = () => false) {
  for (let g = 0; g < TP; g++) {
    const cx = axis === 'col' ? m.x + (g + .5) * m.w / TP : m.cx, cy = axis === 'col' ? m.cy : m.y + (g + .5) * m.h / TP, o = { anchor: 'middle', size: 10.5, weight: 700, halo: 1, op: dimG(g) ? .3 : 1 };
    if (axis === 'col' && m.w / TP < 64) { txt(p, cx, cy - 2, 'GPU', o); txt(p, cx, cy + 11, String(g), o); }
    else txt(p, cx, cy + 4, 'GPU ' + g, o);
  }
}

// =================================================================== drawing context
function ctx(fg, o = {}) {
  const tp = o.tp ?? 1, G = tp ? (o.G ?? -1) : -1, sel = o.sel, T = o.T || 8, TH = T * TR;
  const on8 = c => tp ? c >> 1 : 'n', on16 = c => tp ? c >> 2 : 'n', dimG = g => tp && G >= 0 && g !== G;
  const loc = part => !tp ? null : G < 0 ? `per GPU: ${part}` : `GPU ${G}: ${part}`;
  const lab = (x, y, name, dims, local, g = G) => {
    txt(fg, x, y, name, { weight: 700, size: 13 }); txt(fg, x, y + 14, dims, { muted: 1, size: 11 });
    if (local) { let xx = x; if (g != null && g >= 0) { dotRect(fg, x, y + 19.5, g); xx += 13; } txt(fg, xx, y + 28, local, { size: 11, weight: 600 }); }
  };
  const below = (m, name, dims, local, g) => lab(m.x, m.b + 17, name, dims, local, g);
  const above = (m, name, dims, local, up = 0, g) => lab(m.x, m.y - 10 - up - (local ? 28 : 14), name, dims, local, g);
  const W8 = (x, y, w, hh, rows, cols, fill, dim, id) => mat(fg, { x, y, w, h: hh, rows, cols, fill, dim, id });
  // one partial sum per GPU, fanned out below the weight that made them
  const partials = (wm, id, name, by) => {
    if (!tp) { const m = W8(wm.x, by, D * FS, TH, T, 8, () => 'n', null, id); below(m, name, 'T × 512'); return [m]; }
    return [0, 1, 2, 3].map(g => {
      const m = mat(fg, { x: wm.x, y: by + g * (TH + PG), w: D * FS, h: TH, rows: T, cols: 8, fill: () => g, pale: true, dim: () => dimG(g), id });
      dotRect(fg, m.x, m.b + 8, g); txt(fg, m.x + 13, m.b + 17, `${name}${SUB[g]} on GPU ${g}`, { weight: 700, size: 12.5, op: dimG(g) ? .35 : 1 });
      txt(fg, m.x, m.b + 31, 'T × 512, partial sum', { muted: 1, size: 11, op: dimG(g) ? .35 : 1 });
      return m;
    });
  };
  // the all-reduce: a vertical bus through the 4 partials, then an arrow to the result at P[0]'s height
  const reduce = (P, id, res, payload, lines) => {
    if (!tp) { arrow(fg, [[P[0].r + 5, P[0].cy], [res.x - 6, P[0].cy]]); txt(fg, P[0].r + 12, P[0].cy - 8, 'no communication', { size: 11, muted: 1, sans: 1 }); return null; }
    const bx = P[0].r + 52;
    P.forEach((m, g) => line(fg, m.r + 3, m.cy, bx, m.cy, `stroke:var(--ink);stroke-width:2.2;${dimG(g) ? 'opacity:.3' : ''}`));
    line(fg, bx, P[0].cy, bx, P[3].cy, 'stroke:var(--ink);stroke-width:5;stroke-linecap:round');
    P.forEach(m => fg.append(s('circle', { cx: bx, cy: m.cy, r: 7.5, style: 'fill:var(--ink);stroke:var(--panel);stroke-width:2' })));
    arrow(fg, [[bx, P[0].cy], [res.x - 6, P[0].cy]], { ink: 1, w: 2.4 });
    const pb = pill(fg, bx + 112, (P[1].cy + P[2].cy) / 2, lines || ['ALL-REDUCE (sum)', `4 × (${payload}) → ${payload}`, 'result on every GPU'], { id });
    line(fg, bx, pb.y + pb.h / 2, pb.x, pb.y + pb.h / 2, 'stroke:var(--ink);stroke-width:2');
    if (sel === id && !reduced()) P.forEach((m, g) => {
      const path = `M${m.r + 3} ${m.cy} H${bx} V${P[0].cy} H${res.x - 6}`;
      fg.append(s('circle', { r: 5, style: `fill:${GPU(g)};stroke:var(--panel);stroke-width:1.5` }, s('animateMotion', { dur: '1.8s', repeatCount: 'indefinite', path })));
    });
    return pb;
  };
  return { fg, tp, G, sel, T, TH, on8, on16, dimG, loc, lab, below, above, W8, partials, reduce };
}

// =================================================================== attention under TP 4 (stages qkv, core, o, ar1)
function attention(X, o = {}) {
  const { fg, tp, G, TH, T, on8, dimG, loc, below, above, W8, partials, reduce } = X, BY = o.BY, x0 = o.x0 ?? 80;
  // 1 · Q, K, V: column cut
  const xh = W8(x0, BY, D * FS, TH, T, 8, () => 'n', null, 'qkv');
  below(xh, 'x̂ = RMSNorm(x)', 'T × 512', tp ? 'same on every GPU' : null, null);
  for (let r = 0; r < T; r++) txt(fg, xh.x - 7, xh.cell(r, 0).y + 8, 't' + r, { anchor: 'end', size: 9, muted: 1 });
  txt(fg, xh.x - 7, BY - 8, 'tokens', { anchor: 'end', size: 9.5, muted: 1, sans: 1 });
  let px = xh.r + 34; const ws = [], outs = [];
  [['W_Q', 'Q'], ['W_K', 'K'], ['W_V', 'V']].forEach(([wn, on]) => {
    const w = W8(px, BY - 16 - D * FS, D * FS, D * FS, 8, 8, (r, c) => on8(c), (r, c) => dimG(c >> 1), 'qkv');
    const out = W8(px, BY, D * FS, TH, T, 8, (r, c) => on8(c), (r, c) => dimG(c >> 1), 'qkv');
    if (tp) { cuts(fg, w, 'col', TP, { extT: 4, extB: 16 + TH + 1 }); gpuLabels(fg, w, 'col', dimG); }
    for (let c = 0; c < NH; c++) txt(fg, w.x + (c + .5) * w.w / 8, BY - 4.5, 'h' + c, { anchor: 'middle', size: 8.5, muted: 1, op: dimG(c >> 1) ? .35 : 1 });
    above(w, wn, '512 × 512', loc('512 × 128'));
    below(out, on, 'T × 512', loc('T × 128'));
    ws.push(w); outs.push(out); px = w.r + 24;
  });
  contract(fg, xh, ws, '512');
  if (tp) badge(fg, (ws[0].x + ws[2].r) / 2, ws[0].y - 56, ['✂ COLUMN CUT', 'output columns 512 → 4 × 128 = 2 heads per GPU']);

  // 2 · attention per head: the head axis is a batch axis, drawn as stacked sheets
  const hd = HD * FS, order = tp && G >= 0 ? [2 * G, 2 * G + 1, ...[...Array(NH).keys()].filter(k => k >> 1 !== G)] : [...Array(NH).keys()];
  const sheet = k => tp ? k >> 1 : 'n', dimH = k => dimG(k >> 1);
  const SK = (x, y, w, hh, rows, cols, fill) => stack(fg, { x, y, w, h: hh, rows, cols, order, sheet, fill, dim: dimH, id: 'core', off: SO });
  const qs = SK(ws[2].r + 120, BY, hd, TH, T, 1, k => sheet(k));
  const ss = SK(qs.r + 150, BY, TH, TH, T, T, (k, r, c) => c > r ? 'e' : sheet(k));
  const kt = SK(ss.x, BY - LIFT - hd, TH, hd, 1, T, k => sheet(k));
  const os = SK(ss.r + 150, BY, hd, TH, T, 1, k => sheet(k));
  const vs = SK(os.x, BY - LIFT - TH, hd, TH, T, 1, k => sheet(k));
  contract(fg, qs, [kt], '64', { at: 'corner' }); contract(fg, ss, [vs], 'T', { at: 'corner' });
  below(qs, 'Q heads', '8 × T × 64', loc('2 × T × 64'));
  below(ss, 'S = Q·Kᵀ → P', '8 × T × T', loc('2 × T × T'));
  below(os, 'O = P·V', '8 × T × 64', loc('2 × T × 64'));
  above(kt, 'Kᵀ heads', '8 × 64 × T', loc('2 × 64 × T'), kt.depth);
  above(vs, 'V heads', '8 × T × 64', loc('2 × T × 64'), vs.depth);
  txt(fg, ss.r - 4, ss.y + 9, 'causal', { anchor: 'end', size: 8.5, muted: 1, sans: 1 }); txt(fg, ss.r - 4, ss.y + 20, 'mask', { anchor: 'end', size: 8.5, muted: 1, sans: 1 });
  txt(fg, qs.x, qs.top - 8, tp ? (G >= 0 ? `heads ${2 * G}, ${2 * G + 1} in front` : 'h0 in front … h7 at back') : '8 heads, h0 in front', { size: 9.5, muted: 1, sans: 1 });
  const lane = [BY + TH + 64, BY + TH + 78, BY + TH + 92], kx = ss.x - 24, vx = os.x - 24;
  arrow(fg, [[outs[0].r - 10, outs[0].b + 3], [outs[0].r - 10, lane[0]], [qs.x - 28, lane[0]], [qs.x - 28, qs.cy], [qs.x - 5, qs.cy]]);
  arrow(fg, [[outs[1].r - 10, outs[1].b + 3], [outs[1].r - 10, lane[1]], [kx, lane[1]], [kx, kt.cy], [kt.x - 10, kt.cy]]);
  arrow(fg, [[outs[2].r - 10, outs[2].b + 3], [outs[2].r - 10, lane[2]], [vx, lane[2]], [vx, vs.cy], [vs.x - 10, vs.cy]]);
  txt(fg, outs[2].r + 6, lane[2] + 18, 'Q, K, V reshaped: T × 512 → 8 heads × T × 64 (K transposed)', { size: 11, muted: 1, sans: 1 });

  // 3 · output projection: row cut
  const A = W8(os.right + 88, BY, D * FS, TH, T, 8, (r, c) => on8(c), (r, c) => dimG(c >> 1), 'o');
  arrow(fg, [[os.right + 8, os.cy + 14], [A.x - 6, os.cy + 14]]);
  txt(fg, os.right + 10, os.cy + 6, 'merge heads', { size: 10.5, muted: 1, sans: 1 });
  if (tp) cuts(fg, A, 'col', TP, { ext: 6 });
  below(A, 'A', 'T × 512', loc('T × 128'));
  const wo = W8(A.r + 34, BY - 16 - D * FS, D * FS, D * FS, 8, 8, r => on8(r), r => dimG(r >> 1), 'o');
  if (tp) { cuts(fg, wo, 'row', TP, { extL: 8 }); gpuLabels(fg, wo, 'row', dimG); }
  for (let r = 0; r < NH; r++) txt(fg, wo.r + 5, wo.y + (r + .5) * wo.h / 8 + 3, 'h' + r, { size: 8.5, muted: 1, op: dimG(r >> 1) ? .35 : 1 });
  above(wo, 'W_O', '512 × 512', loc('128 × 512'));
  contract(fg, A, [wo], '512');
  if (tp) badge(fg, wo.cx, wo.y - 56, ['✂ ROW CUT', 'input rows 512 → 4 × 128']);

  // 4 · all-reduce, then the residual add
  const P1 = partials(wo, 'o', tp ? 'Y' : 'Y = A · W_O', BY);
  const hres = W8(wo.r + 150, BY, D * FS, TH, T, 8, () => 'n', null, 'ar1');
  below(hres, 'h = x + Y', 'T × 512', tp ? 'same on every GPU' : null, null);
  const pb1 = reduce(P1, 'ar1', hres, 'T × 512');
  const lanesBot = BY + TH + 126, bot = tp ? P1[3].b + 52 : BY + TH + 62;
  return {
    xh, ws, outs, qs, ss, kt, os, vs, A, wo, P1, hres, pb1, bottom: Math.max(bot, lanesBot), right: Math.max(hres.r, pb1 ? pb1.r : 0),
    boxes: {
      qkv: [xh.x - 56, ws[2].r + 36, ws[0].y - 178, lanesBot],
      core: [ws[2].r + 48, os.right + 44, vs.top - 132, lanesBot],
      o: [os.right + 56, wo.r + 34, wo.y - 178, bot],
      ar1: [wo.r + 44, Math.max(hres.r, pb1 ? pb1.r : 0) + 26, BY - 116, bot],
    },
  };
}
const attnTitles = tp => ({
  qkv: ['1  Q, K, V projections', tp ? 'column cut: 2 heads per GPU' : 'one GPU holds every weight'],
  core: ['2  Attention per head', tp ? 'heads are independent: stays local' : '8 heads, one GPU'],
  o: ['3  Output projection', tp ? 'row cut: each GPU makes a partial sum' : 'merge heads, then W_O'],
  ar1: ['4  All-reduce', tp ? 'add the 4 partial sums' : 'nothing to add up'],
});
function attnInfo(tp) {
  const none = 'None';
  if (!tp) return {
    qkv: ['1 · Q, K, V projections', 'x̂[T×512] · W_Q, W_K, W_V[512×512] = Q, K, V[T×512]', 'Nothing', 'All three weights, all 8 heads', none],
    core: ['2 · Attention per head', 'for each of 8 heads: Q_h[T×64] · K_hᵀ[64×T] = S[T×T]; P = softmax(S/8); P · V_h[T×64] = O_h[T×64]', 'Nothing', 'All 8 heads', none],
    o: ['3 · Output projection', 'A[T×512] · W_O[512×512] = Y[T×512]', 'Nothing', 'All of W_O', none],
    ar1: ['4 · Residual add', 'h = x + Y', 'Nothing', 'h [T×512]', none],
  };
  return {
    qkv: ['1 · Q, K, V projections', 'x̂[T×512] · W_Q, W_K, W_V[512×512] = Q, K, V[T×512]', '<b>Columns</b> (output dimension) of each weight: 512 → 4 × 128, along head boundaries. x̂ is not cut.', 'x̂ [T×512] whole; W_Q, W_K, W_V slices [512×128]; Q, K, V [T×128] = heads 2g and 2g+1, finished', none],
    core: ['2 · Attention per head', 'per head: Q_h[T×64] · K_hᵀ[64×T] = S[T×T]; P = softmax(S/8) with the causal mask; P[T×T] · V_h[T×64] = O_h[T×64]', '<b>Head</b> axis, which is a batch axis here: 8 → 4 × 2. Nothing inside a head is cut.', 'S, P [2×T×T]; O [2×T×64]; its 2 heads\' KV cache [L×128]', none],
    o: ['3 · Output projection', 'A[T×512] · W_O[512×512] = Y[T×512]', '<b>Rows</b> (input dimension) of W_O: 512 → 4 × 128, the same cut as A\'s columns. This is the summed dimension.', 'A [T×128]; W_O rows [128×512]; partial sum Y<sub>g</sub> [T×512]', 'None yet: the partials are added in step 4'],
    ar1: ['4 · All-reduce', 'Y = Y₀ + Y₁ + Y₂ + Y₃; then h = x + Y', 'Nothing: every GPU now holds all of Y', 'Y and h [T×512], identical on all 4', '<b>All-reduce</b> (sum) of T×512, all 4 GPUs. Ring: each GPU sends 1.5 × T × 512 numbers'],
  };
}
const ATTN_CAP = {
  qkv: 'Every GPU has the whole input <code>x̂</code> (grey). <code>W_Q</code>, <code>W_K</code> and <code>W_V</code> are each cut into 4 slices of 128 columns, which is 2 heads. GPU <em>g</em> multiplies <code>x̂</code> by its slices and gets <code>Q</code>, <code>K</code> and <code>V</code> for its own 2 heads, finished. Nothing is sent.',
  core: 'A head\'s attention only uses that head\'s 64 columns of <code>Q</code>, <code>K</code> and <code>V</code>. The 8 heads form a batch axis (the stacked sheets), so the cut falls between heads, never inside one. GPU <em>g</em> runs heads 2<em>g</em> and 2<em>g</em>+1 from start to finish: scores <code>Q · Kᵀ</code>, causal mask, softmax, then <code>P · V</code>. Nothing is sent.',
  o: 'Merging the heads gives <code>A</code> (<code>T × 512</code>), with GPU <em>g</em> holding columns 128<em>g</em> to 128<em>g</em>+127. <code>W_O</code> is cut by rows at the same places, so each GPU already has the input it needs. But those rows are the <b>summed</b> dimension: each GPU\'s <code>T × 512</code> output contains only 128 of the 512 products behind every number.',
  ar1: 'The 4 partial sums are added with an <b>all-reduce</b>, after which every GPU holds the whole <code>Y</code>. This is the only communication in the attention block: <code>T × 512</code> numbers. The residual add and the next RMSNorm then run on every GPU.',
};
const LEGEND_BASE = '<span><i style="background:var(--neutral-f);border:1px solid var(--neutral-s)"></i>same on every GPU</span><span><i class="pale" style="background:var(--r0)"></i>partial sum</span><span><i style="background:var(--empty-f);border:1px solid var(--neutral-s)"></i>empty / masked</span><span><i class="cut"></i>cut line</span><span><i class="k"></i>summed dimension</span><span><i class="pill"></i>communication</span>';
const legendHTML = () => [0, 1, 2, 3].map(g => `<span><i style="background:${GPU(g)}"></i>GPU ${g}</span>`).join('') + LEGEND_BASE;

// =================================================================== MoE: routing and one whole expert
const owner = e => e >> 1;                           // 8 experts on 4 GPUs: E0, E1 on GPU 0; E2, E3 on GPU 1; …
function rng(seed) { let a = seed >>> 0; return () => { a = a + 0x6D2B79F5 >>> 0; let t = a; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
/* nTok tokens pick 2 of 8 experts. mode: 'bal' (every expert gets the same count), 'rand' (uniform popularity), 'skew' (two hot experts on GPU 0).
   Returns tok[t] = { prob[8], top[2], gate[2] } and byE[e] = [{ t, slot }] sorted by token. */
function route(nTok, mode, seed, E = 8, k = 2) {
  const R = rng(seed * 7919 + (mode === 'skew' ? 3 : mode === 'bal' ? 5 : 1)), pop = mode === 'skew' ? [6, 4, 1, 1, .8, .8, .6, .5] : Array(E).fill(1);
  const tok = [];
  for (let t = 0; t < nTok; t++) {
    let lg = pop.map(p => Math.log(p) - Math.log(-Math.log(R() * .998 + .001)));
    if (mode === 'bal') { const a = t % E, b = (t + 3) % E; lg = lg.map((v, e) => e === a ? 3 + R() : e === b ? 2.2 + R() * .6 : v * .4); }
    const mx = Math.max(...lg), ex = lg.map(v => Math.exp(v - mx)), sum = ex.reduce((x, y) => x + y), prob = ex.map(v => v / sum);
    const top = [...prob.keys()].sort((x, y) => prob[y] - prob[x]).slice(0, k), gs = top.reduce((x, e) => x + prob[e], 0);
    tok.push({ t, prob, top, gate: top.map(e => prob[e] / gs) });
  }
  const byE = [...Array(E)].map(() => []);
  tok.forEach(x => x.top.forEach((e, slot) => byE[e].push({ t: x.t, slot })));
  return { tok, byE, E, k };
}
/* One whole expert as a chain: rows for this expert | W_up on top of H | W_down on top of Y. Nothing in it is cut.
   o: x, by (band top), e, g (owner GPU), rows [{ tag: fill token, label }], FE (expert width), id */
function expertChain(L, o) {
  const { fg, below, above } = L, n = o.rows.length, hh = Math.max(n, 1) * TR, FE = o.FE || 1024, w5 = D * FS, wf = FE * FS, g = o.g;
  const ghost = (x, w) => { fg.append(s('rect', { x, y: o.by, width: w, height: hh, rx: 3, 'data-id': o.id, style: 'fill:none;stroke:var(--neutral-s);stroke-width:1.2;stroke-dasharray:4 3;cursor:pointer' })); return { x, y: o.by, w, h: hh, r: x + w, b: o.by + hh, cx: x + w / 2, cy: o.by + hh / 2 }; };
  const block = (x, w) => n ? mat(fg, { x, y: o.by, w, h: hh, rows: n, cols: 8, fill: () => g, id: o.id }) : ghost(x, w);
  const Xe = block(o.x, w5);
  o.rows.forEach((rw, i) => {
    const c = Xe.cell(i, 0);
    fg.append(s('rect', { x: o.x - 13, y: c.y, width: 9, height: c.h, rx: 1.5, style: `fill:${MX.color(rw.tag)}` }));
    txt(fg, o.x - 16, c.y + c.h - 1.5, rw.label, { anchor: 'end', size: 8.5, muted: 1 });
  });
  const wu = mat(fg, { x: Xe.r + 30, y: o.by - 16 - w5, w: wf, h: w5, rows: 8, cols: 8, fill: () => g, id: o.id });
  const He = block(wu.x, wf);
  const wd = mat(fg, { x: He.r + 30, y: o.by - 16 - wf, w: w5, h: wf, rows: 8, cols: 8, fill: () => g, id: o.id });
  const Ye = block(wd.x, w5);
  contract(fg, Xe, [wu], '512'); contract(fg, He, [wd], String(FE));
  above(wu, `W_up · E${o.e}`, `512 × ${FE}`, `whole expert, on GPU ${g}`, 0, g);
  above(wd, `W_down · E${o.e}`, `${FE} × 512`, `whole, GPU ${g}`, 0, g);
  below(Xe, `rows for E${o.e}`, `${n} × 512`);
  below(He, 'H = GELU(X · W_up)', `${n} × ${FE}`);
  below(Ye, `Y for E${o.e}`, `${n} × 512`);
  if (!n) txt(fg, Xe.x + 6, Xe.cy + 4, 'no tokens', { size: 9.5, muted: 1, sans: 1 });
  return { Xe, wu, He, wd, Ye, n, r: Ye.r };
}

// =================================================================== the stepped canvas
/* cfg: p (id prefix), order, st (state, st.sel = selected stage), controls [{ key, label, opts, refit }], extraBar (html),
   draw(fg, st) -> { boxes: { id: [x0, x1, y0, y1] }, WW, WH, focus?: { id: box to zoom to instead } }, titles(st), info(st) -> { id: [title, product, cut, holds, comm] },
   cap(st, id), intro(st), mode(st), legend (html), sum / sumTitle (selectors of the summary table and its heading) */
function stepCanvas(cfg) {
  const P = cfg.p, wrap = $(`#${P}-wrap`), st = cfg.st, ORDER = cfg.order, LAB = cfg.lab || ['Matrix product', 'Which dimension is cut', 'One GPU holds', 'Communication'];
  wrap.innerHTML = `<div class="gv-bar">${cfg.controls.map(c => `<span class="ctl">${c.label} <span id="${P}-c-${c.key}"></span></span>`).join('')}${cfg.extraBar || ''}</div>
    <div class="gv-bar"><button class="btn" id="${P}-prev">← Back</button><button class="btn primary" id="${P}-next">Next step →</button><button class="btn" id="${P}-play">▶ Play</button><span class="step-n" id="${P}-step"></span>
      <button class="btn" id="${P}-out" aria-label="Zoom out">−</button><button class="btn" id="${P}-in" aria-label="Zoom in">+</button><button class="btn" id="${P}-fit">${cfg.fitLabel || 'Whole layer'}</button><button class="btn" id="${P}-full">Full screen</button><span class="hint">Drag to pan · scroll to zoom · click a stage</span></div>
    <div class="legend" id="${P}-legend">${cfg.legend || legendHTML()}</div>
    <div class="gv" id="${P}"></div>
    <div class="note stepcap" id="${P}-cap"></div>
    <div class="tbl-wrap"><table id="${P}-tbl"></table></div>`;
  const view = $(`#${P}`);
  let boxes = {}, geom = {}, timer = null;
  const C = canvas(view, { onPick: id => { stop(); st.sel = id && id !== st.sel ? id : null; build(); if (st.sel) focus(); } });
  function build() {
    const W = C.world; W.innerHTML = '';
    const bg = s('g'), fg = s('g'); W.append(bg, fg);
    const r = cfg.draw(fg, st); boxes = r.boxes; geom = r;
    const TT = cfg.titles(st);
    for (const id of ORDER) {
      const b = boxes[id]; if (!b) continue; const [x0, x1, y0, y1] = b;
      bg.append(s('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: 18, 'data-id': id, class: 'gv-stage' + (st.sel === id ? ' sel' : '') }));
      txt(bg, x0 + 20, y0 + 38, TT[id][0], { size: 24, weight: 700, sans: 1 });
      txt(bg, x0 + 20, y0 + 63, TT[id][1], { size: 15, muted: 1, sans: 1 });
    }
    C.size(r.WW, r.WH);
    detail();
  }
  function detail() {
    const inf = cfg.info(st), mode = cfg.mode(st), sel = st.sel && inf[st.sel] ? st.sel : null;
    $(`#${P}-tbl`).innerHTML = sel ? `<tr><th colspan="2">${inf[sel][0]}  ·  ${mode}</th></tr>` + LAB.map((l, i) => `<tr><td>${l}</td><td>${inf[sel][i + 1]}</td></tr>`).join('')
      : '<tr><td style="font-weight:400;color:var(--muted);white-space:normal">Click any stage for its shapes, or use “Next step” to walk through it in order.</td></tr>';
    $(`#${P}-cap`).innerHTML = sel ? `<b>${inf[sel][0]}.</b> ${cfg.cap(st, sel)}` : cfg.intro(st);
    if (cfg.sumTitle) $(cfg.sumTitle).textContent = mode;
    if (cfg.sum) $(cfg.sum).innerHTML = `<tr><th>Step</th>${LAB.map(l => `<th>${l}</th>`).join('')}</tr>` + ORDER.map(id => `<tr${id === sel ? ' class="on"' : ''}><td>${inf[id][0]}</td>${inf[id].slice(1).map(v => `<td>${v}</td>`).join('')}</tr>`).join('');
    const i = ORDER.indexOf(sel);
    $(`#${P}-prev`).disabled = i <= 0; $(`#${P}-step`).textContent = i < 0 ? '' : `step ${i + 1} of ${ORDER.length}`;
    $(`#${P}-next`).textContent = i === ORDER.length - 1 ? 'Restart ↺' : 'Next step →';
  }
  // a stage that runs through every GPU row is zoomed to the chosen GPU's row when one is picked under Show
  const focus = () => {
    let b = (geom.focus && geom.focus[st.sel]) || boxes[st.sel]; if (!b) return;   // draw() may return a zoom region per stage
    if (geom.lanes && st.gpu >= 0 && (geom.laneStages || []).includes(st.sel)) { const [y0, y1] = geom.lanes[st.gpu]; b = [b[0], b[1], y0, y1]; }
    C.fly({ x: b[0] - 16, y: b[2] - 16, w: b[1] - b[0] + 32, h: b[3] - b[2] + 32 });
  };
  const go = d => { const i = ORDER.indexOf(st.sel); st.sel = ORDER[i < 0 ? 0 : (i + d + ORDER.length) % ORDER.length]; build(); focus(); };
  function stop() { if (timer) { clearInterval(timer); timer = null; $(`#${P}-play`).textContent = '▶ Play'; } }
  $(`#${P}-next`).onclick = () => { stop(); go(1); };
  $(`#${P}-prev`).onclick = () => { stop(); go(-1); };
  $(`#${P}-play`).onclick = () => {
    if (timer) return stop();
    $(`#${P}-play`).textContent = '❚❚ Pause';
    if (ORDER.indexOf(st.sel) === ORDER.length - 1) st.sel = null;
    go(1); timer = setInterval(() => { if (ORDER.indexOf(st.sel) === ORDER.length - 1) stop(); else go(1); }, cfg.interval || 4200);
  };
  $(`#${P}-in`).onclick = () => C.zoomBy(1.3); $(`#${P}-out`).onclick = () => C.zoomBy(1 / 1.3);
  $(`#${P}-fit`).onclick = () => { stop(); st.sel = null; build(); C.fit(); };
  const setFull = on => { wrap.classList.toggle('full', on); $(`#${P}-full`).textContent = on ? 'Exit full screen' : 'Full screen'; requestAnimationFrame(() => st.sel ? focus() : C.fit()); };
  $(`#${P}-full`).onclick = () => setFull(!wrap.classList.contains('full'));
  window.addEventListener('keydown', e => { if (e.key === 'Escape' && wrap.classList.contains('full')) setFull(false); });
  const rebuild = () => { build(); if (st.sel) focus(); else C.fit(); };
  // deep link: #step=<stage> (and #gpu=<n>) open the canvas on that stage
  const hp = new URLSearchParams(location.hash.slice(1));
  if (hp.has('gpu') && 'gpu' in st) st.gpu = +hp.get('gpu');
  if (ORDER.includes(hp.get('step'))) st.sel = hp.get('step');
  cfg.controls.forEach(c => seg($(`#${P}-c-${c.key}`), c.opts, st[c.key], v => { st[c.key] = v; c.refit ? rebuild() : build(); }));
  build(); C.fit();
  if (hp.get('full') === P || hp.get('full') === '1') setFull(true);
  else if (st.sel) { focus(); if (hp.has('step')) requestAnimationFrame(() => wrap.scrollIntoView()); }
  return { build, rebuild, C, st };
}

/* Routing state shared by every figure on an MoE page. Call bind() once the page's .rt-tabs hosts and .rt-roll buttons exist. */
function routing(nTok, init = 'rand') {
  const subs = [], hosts = [], opts = [['bal', 'Balanced'], ['rand', 'Random'], ['skew', 'Skewed']];
  const o = { mode: init, seed: 1, nTok, r: route(nTok, init, 1), on: f => { subs.push(f); } };
  const sync = () => hosts.forEach(t => [...t.children].forEach((b, i) => { const on = opts[i][0] === o.mode; b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); }));
  const fire = () => { o.r = route(nTok, o.mode, o.seed); sync(); subs.forEach(f => f(o.r)); };
  o.bind = () => {
    document.querySelectorAll('.rt-tabs').forEach(t => { if (hosts.includes(t)) return; hosts.push(t); seg(t, opts, o.mode, v => { o.mode = v; fire(); }); });
    document.querySelectorAll('.rt-roll').forEach(b => { b.onclick = () => { o.seed++; if (o.mode === 'bal') o.mode = 'rand'; fire(); }; });
  };
  return o;
}

function chrome() {
  $('#theme').onclick = () => { const root = document.documentElement, dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; root.dataset.theme = dark ? 'light' : 'dark'; };
  const links = [...document.querySelectorAll('#toc a')], byId = Object.fromEntries(links.map(a => [a.getAttribute('href').slice(1), a]));
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { links.forEach(a => a.classList.remove('on')); byId[e.target.id]?.classList.add('on'); } }), { rootMargin: '-15% 0px -75% 0px' });
  document.querySelectorAll('main section[id]').forEach(sec => io.observe(sec));
}

window.MXB = { TP, D, NH, HD, FS, TR, PG, SUB, dotRect, reduced, badge, gpuLabels, ctx, attention, attnTitles, attnInfo, ATTN_CAP, legendHTML, owner, route, expertChain, stepCanvas, routing, chrome };
})();
