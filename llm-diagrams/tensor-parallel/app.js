/* Tensor parallel explainer: figures. Plain script, uses window.MX (mx.js) and window.MXB (blocks.js) from ../sharding-kit/.
   One small layer everywhere: d = 512, 8 heads of 64 (MHA), f = 2048, on 4 GPUs; T tokens, 8 drawn. */
(() => {
'use strict';
const { s, h, txt, line, mat, outline, stack, cuts, contract, arrow, pill, canvas, seg, GPU } = MX;
const $ = q => document.querySelector(q);
const TP = 4, D = 512, NH = 8, HD = 64, F = 2048, T = 8;
const fmt = v => Math.round(v).toLocaleString('en-US');
const compact = v => v >= 1e9 ? +(v / 1e9).toFixed(v >= 1e10 ? 0 : 1) + 'G' : v >= 1e6 ? +(v / 1e6).toFixed(v >= 1e7 ? 0 : 1) + 'M' : v >= 1e3 ? +(v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + 'K' : String(Math.round(v));
const bytes = b => b >= 1e9 ? +(b / 1e9).toFixed(1) + ' GB' : b >= 1e6 ? +(b / 1e6).toFixed(1) + ' MB' : b >= 1e3 ? +(b / 1e3).toFixed(1) + ' KB' : Math.round(b) + ' B';
const svgRoot = (host, w, hh) => { const el = s('svg', { viewBox: `0 0 ${w} ${hh}`, role: 'img' }); host.innerHTML = ''; host.append(el); return el; };
const chip = g => `<i style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${GPU(g)};vertical-align:-1px;margin-right:4px"></i>`;
const SUB = '₀₁₂₃₄₅₆₇';
const stat = (k, v, sub) => h('div', { class: 'stat' }, h('div', { class: 'k', html: k }), h('div', { class: 'v', html: v }), sub ? h('div', { class: 's', html: sub }) : null);
const dotRect = (p, x, y, g, sz = 9) => p.append(s('rect', { x, y, width: sz, height: sz, rx: 2, style: `fill:${GPU(g)}` }));
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const badge = (p, cx, bottom, lines) => { const fs = 12, H = lines.length * (fs + 4.5) + 11; return pill(p, cx, bottom - H / 2, lines, { size: fs }); };
const gpuLabels = (p, m, axis, dimG = () => false) => {
  for (let g = 0; g < TP; g++) {
    const cx = axis === 'col' ? m.x + (g + .5) * m.w / TP : m.cx, cy = axis === 'col' ? m.cy : m.y + (g + .5) * m.h / TP, o = { anchor: 'middle', size: 10.5, weight: 700, halo: 1, op: dimG(g) ? .3 : 1 };
    if (axis === 'col' && m.w / TP < 64) { txt(p, cx, cy - 2, 'GPU', o); txt(p, cx, cy + 11, String(g), o); }
    else txt(p, cx, cy + 4, 'GPU ' + g, o);
  }
};
const bracket = (p, x0, x1, y) => p.append(s('path', { d: `M${x0} ${y} v7 H${x1} v-7`, style: 'fill:none;stroke:var(--muted);stroke-width:1.4' }));

// =================================================================== 1 · one product, cut three ways
(() => {
  const host = $('#pr-svg'), note = $('#pr-note');
  let mode = 'col', fi = 5, fj = 11;
  const own = c => c >> 2;                                   // 16 blocks of 32 → GPU
  seg($('#pr-mode'), [['one', '1 GPU'], ['col', 'Column cut'], ['row', 'Row cut']], mode, v => { mode = v; draw(); });
  function draw() {
    const S = svgRoot(host, 940, 660), one = mode === 'one', col = mode === 'col', row = mode === 'row', gj = own(fj), BY = 290;
    // ---- the whole product
    const xm = mat(S, { x: 60, y: BY, w: 160, h: 80, rows: T, cols: 16, tag: 'x', fill: (r, c) => row ? own(c) : 'n', dim: r => r !== fi, dimOp: .4 });
    const wm = mat(S, { x: 250, y: BY - 18 - 160, w: 160, h: 160, rows: 16, cols: 16, tag: 'w', fill: (r, c) => one ? 'n' : col ? own(c) : own(r), dim: (r, c) => c !== fj, dimOp: .4 });
    const ym = mat(S, { x: 250, y: BY, w: 160, h: 80, rows: T, cols: 16, tag: 'y', fill: (r, c) => col ? own(c) : 'n', dim: (r, c) => r !== fi || c !== fj, dimOp: .4 });
    if (col) { cuts(S, wm, 'col', 4, { extT: 4, extB: 18 + 80 + 1 }); gpuLabels(S, wm, 'col'); }
    if (row) { cuts(S, wm, 'row', 4); cuts(S, xm, 'col', 4, { ext: 6 }); gpuLabels(S, wm, 'row'); }
    contract(S, xm, [wm], '512');
    for (let r = 0; r < T; r++) txt(S, 52, xm.cell(r, 0).y + 8, 't' + r, { anchor: 'end', size: 9, muted: 1 });
    outline(S, xm, fi, 0, fi, 15); outline(S, wm, 0, fj, 15, fj); outline(S, ym, fi, fj, fi, fj);
    txt(S, wm.x, wm.y - 24, 'W', { weight: 700, size: 13 }); txt(S, wm.x, wm.y - 10, '512 × 512', { muted: 1, size: 11 });
    if (!one) badge(S, wm.cx, wm.y - 36, col ? ['✂ COLUMN CUT', '512 cols → 4 × 128'] : ['✂ ROW CUT', '512 rows → 4 × 128']);
    const lab = (m, a, b, c) => { txt(S, m.x, m.b + 17, a, { weight: 700, size: 13 }); txt(S, m.x, m.b + 31, b, { muted: 1, size: 11 }); if (c) txt(S, m.x, m.b + 45, c, { size: 11, weight: 600 }); };
    lab(xm, 'x', 'T × 512', one ? null : col ? 'every GPU: all of x' : 'GPU g: 128 of its cols');
    lab(ym, 'y = x · W', 'T × 512', one ? null : col ? 'GPU g: 128 finished cols' : 'y = P₀ + P₁ + P₂ + P₃');

    // ---- one output number as its 512 products
    const sx = 470, sw = 440, sy = 112, segW = (sw - 15 * 2) / 16;
    txt(S, sx, 58, 'Every number in the outlined block of y is 512 products added:', { sans: 1, size: 13.5, weight: 600 });
    txt(S, sx, 82, `y[${fi}, j] = x[${fi},0]·W[0,j] + … + x[${fi},511]·W[511,j]`, { size: 12.5 });
    for (let k = 0; k < 16; k++) S.append(s('rect', { x: sx + k * (segW + 2), y: sy, width: segW, height: 28, rx: 2, style: `fill:${MX.color(one ? 'n' : col ? gj : own(k))}` }));
    S.append(s('rect', { x: sx - 2, y: sy - 2, width: sw + 4, height: 32, rx: 4, style: 'fill:none;stroke:var(--ink);stroke-width:1.2' }));
    [0, 128, 256, 384, 511].forEach((k, i) => txt(S, sx + (i === 4 ? sw : i * sw / 4), sy + 44, 'k=' + k, { anchor: i === 0 ? 'start' : i === 4 ? 'end' : 'middle', size: 10, muted: 1 }));
    const by = sy + 54;
    if (row) {
      for (let g = 0; g < 4; g++) { const x0 = sx + g * sw / 4 + 3, x1 = sx + (g + 1) * sw / 4 - 3; bracket(S, x0, x1, by); dotRect(S, (x0 + x1) / 2 - 34, by + 17, g); txt(S, (x0 + x1) / 2 - 21, by + 26, `GPU ${g} → p${SUB[g]}`, { size: 11.5, weight: 600 }); }
      txt(S, sx, by + 66, `y[${fi}, j] = p₀ + p₁ + p₂ + p₃`, { size: 15, weight: 700 });
      txt(S, sx, by + 90, 'Four numbers held by four GPUs must be added:', { sans: 1, size: 13 });
      txt(S, sx, by + 108, 'this is what the all-reduce does, for all T × 512 at once.', { sans: 1, size: 13 });
    } else {
      bracket(S, sx + 3, sx + sw - 3, by);
      if (col) { dotRect(S, sx + sw / 2 - 90, by + 17, gj); txt(S, sx + sw / 2 - 77, by + 26, `GPU ${gj}: all 512 products`, { size: 11.5, weight: 600 }); }
      else txt(S, sx + sw / 2, by + 26, 'one GPU: all 512 products', { anchor: 'middle', size: 11.5, weight: 600 });
      txt(S, sx, by + 66, one ? `y[${fi}, j] is finished` : `y[${fi}, j] is finished on GPU ${gj}`, { size: 15, weight: 700 });
      txt(S, sx, by + 90, one ? 'Nothing to share: the baseline.' : `Column j of W lives only on GPU ${gj}, and every GPU has`, { sans: 1, size: 13 });
      if (col) txt(S, sx, by + 108, `row ${fi} of x. No other GPU is involved.`, { sans: 1, size: 13 });
    }

    // ---- what each GPU computes
    const py = 440;
    for (let g = 0; g < 4; g++) {
      const px = 10 + g * 232, idle = one && g > 0;
      S.append(s('rect', { x: px, y: py, width: 220, height: 212, rx: 12, style: `fill:var(--bg);stroke:${idle ? 'var(--line)' : GPU(g)};stroke-width:${idle ? 1 : 1.8}` }));
      dotRect(S, px + 14, py + 14, g, 11); txt(S, px + 31, py + 24, 'GPU ' + g, { size: 13, weight: 700, sans: 1 });
      if (idle) { txt(S, px + 110, py + 112, 'idle', { anchor: 'middle', size: 13, muted: 1, sans: 1 }); continue; }
      const BYl = py + 128, f = one ? 'n' : g;
      let xl, wl, yl, lines, status;
      if (one || col) {
        xl = mat(S, { x: px + 16, y: BYl, w: 82, h: 40, rows: T, cols: 16, gap: .6, fill: () => 'n' });
        wl = mat(S, { x: xl.r + 10, y: BYl - 8 - 82, w: one ? 82 : 20.5, h: 82, rows: 16, cols: one ? 16 : 4, gap: .6, fill: () => f });
        yl = mat(S, { x: wl.x, y: BYl, w: wl.w, h: 40, rows: T, cols: wl.C, gap: .6, fill: () => f });
        lines = one ? ['x T×512 · W 512×512', '= y T×512, finished'] : ['x T×512 · W 512×128', '= T×128, finished'];
        const mine = one || g === gj, lc = one ? fj : fj - 4 * g;
        if (mine) { outline(S, xl, fi, 0, fi, 15, { w: 1.6, pad: 1 }); outline(S, wl, 0, lc, 15, lc, { w: 1.6, pad: 1 }); outline(S, yl, fi, lc, fi, lc, { w: 1.6, pad: 1 }); }
        status = one ? null : mine ? ['makes the', 'outlined', 'number alone'] : ['no part of', 'the outlined', 'number'];
        if (status) status.forEach((l, i) => txt(S, px + 138, py + 62 + i * 14, l, { size: 10.5, sans: 1, muted: !mine, weight: mine ? 600 : 400 }));
      } else {
        xl = mat(S, { x: px + 16, y: BYl, w: 20.5, h: 40, rows: T, cols: 4, gap: .6, fill: () => g });
        wl = mat(S, { x: xl.r + 10, y: BYl - 8 - 20.5, w: 82, h: 20.5, rows: 4, cols: 16, gap: .6, fill: () => g });
        yl = mat(S, { x: wl.x, y: BYl, w: 82, h: 40, rows: T, cols: 16, gap: .6, fill: () => g, pale: true });
        outline(S, xl, fi, 0, fi, 3, { w: 1.6, pad: 1 }); outline(S, wl, 0, fj, 3, fj, { w: 1.6, pad: 1 }); outline(S, yl, fi, fj, fi, fj, { w: 1.6, pad: 1 });
        lines = ['x T×128 · W 128×512', `= P${SUB[g]} T×512, partial`];
        [`adds 128 of the 512`, `products: p${SUB[g]}`].forEach((l, i) => txt(S, px + 66, py + 50 + i * 14, l, { size: 10.5, sans: 1, weight: 600 }));
      }
      contract(S, xl, [wl]);
      lines.forEach((l, i) => txt(S, px + 16, py + 186 + i * 14, l, { size: 10.5 }));
    }
    note.innerHTML = one
      ? 'One GPU stores all of <code>W</code> (<code>512 × 512</code>) and makes all of <code>y</code>. This is the baseline that the two cuts divide by 4.'
      : col ? `${chip(gj)}GPU ${gj} holds columns ${128 * gj}–${128 * gj + 127} of <code>W</code>, so it makes the outlined numbers alone. Each GPU makes <code>T × 128</code> finished columns of <code>y</code>; laid side by side they are <code>y</code>. <b>No communication.</b> (If a later step needed all of <code>y</code> on every GPU, that would take an all-gather.)`
      : 'Each GPU holds 128 of the 512 rows of <code>W</code>, so it makes 128 of the 512 products behind <b>every</b> output number. Its result <code>P<sub>g</sub></code> is a full <code>T × 512</code> matrix of partial sums, and <code>y = P₀ + P₁ + P₂ + P₃</code>. <b>Needs an all-reduce</b> of <code>T × 512</code>.';
  }
  host.addEventListener('pointermove', e => {
    const d = e.target.dataset; if (!d || !d.m) return;
    const r = +d.r, c = +d.c, nfi = d.m === 'w' ? fi : r, nfj = d.m === 'x' ? fj : c;
    if (nfi !== fi || nfj !== fj) { fi = nfi; fj = nfj; draw(); }
  });
  draw();
})();

// =================================================================== 2 · the whole layer on one canvas (attention block comes from the kit)
(() => {
  const { FS } = MXB;
  const ffnTitles = (tp, sw) => ({
    up: [sw ? '5  FFN gate and up' : '5  FFN up', tp ? 'column cut: 512 hidden units per GPU' : 'one GPU holds every weight'],
    down: ['6  FFN down', tp ? 'row cut: partial sums' : 'back to 512'],
    ar2: ['7  All-reduce', tp ? 'add the 4 partial sums' : 'nothing to add up'],
  });
  const ffnInfo = (tp, sw) => {
    const none = 'None';
    if (!tp) return {
      up: [sw ? '5 · FFN gate and up' : '5 · FFN up', sw ? 'x̂₂ · W_gate, W_up[512×2048] = G, U[T×2048]; H = silu(G) ⊙ U' : 'x̂₂[T×512] · W_up[512×2048] = H[T×2048]; GELU', 'Nothing', 'All of ' + (sw ? 'W_gate and W_up' : 'W_up'), none],
      down: ['6 · FFN down', 'H[T×2048] · W_down[2048×512] = Y₂[T×512]', 'Nothing', 'All of W_down', none],
      ar2: ['7 · Residual add', 'out = h + Y₂', 'Nothing', 'out [T×512]', none],
    };
    return {
      up: sw ? ['5 · FFN gate and up', 'x̂₂ · W_gate[512×2048] = G; x̂₂ · W_up[512×2048] = U; H = silu(G) ⊙ U [T×2048]', '<b>Columns</b> of W_gate and W_up: 2048 → 4 × 512, cut at the same places so G[:, j] and U[:, j] are on the same GPU', 'x̂₂ whole; W_gate, W_up [512×512] each; G, U, H [T×512], finished', none]
        : ['5 · FFN up', 'x̂₂[T×512] · W_up[512×2048] = H[T×2048]; then GELU', '<b>Columns</b> of W_up: 2048 → 4 × 512', 'x̂₂ whole; W_up [512×512]; H [T×512], finished, so GELU runs locally', none],
      down: ['6 · FFN down', 'H[T×2048] · W_down[2048×512] = Y₂[T×512]', '<b>Rows</b> of W_down: 2048 → 4 × 512, the same cut as H\'s columns', 'H [T×512]; W_down rows [512×512]; partial sum Y₂,<sub>g</sub> [T×512]', 'None yet: added in step 7'],
      ar2: ['7 · All-reduce', 'Y₂ = Y₂,₀ + … + Y₂,₃; then out = h + Y₂', 'Nothing: every GPU now holds the layer\'s output', 'out [T×512], identical on all 4', '<b>All-reduce</b> (sum) of T×512, all 4 GPUs'],
    };
  };
  const CAP = {
    up: 'Same pattern as Q, K, V: the weight is cut into 4 slices of 512 columns. Each GPU computes 512 of the 2048 hidden units, finished, so the activation runs on its own columns straight away.',
    upSw: 'Same pattern as Q, K, V. <code>W_gate</code> and <code>W_up</code> are cut at the same places, so <code>G[:, j]</code> and <code>U[:, j]</code> are on the same GPU and <code>silu(G) ⊙ U</code> needs no communication.',
    down: '<code>W_down</code> is cut by rows to match <code>H</code>\'s columns. Each GPU multiplies its <code>T × 512</code> slice of <code>H</code> by its <code>512 × 512</code> slice of <code>W_down</code> and gets a full <code>T × 512</code> output of partial sums.',
    ar2: 'The second <b>all-reduce</b> of <code>T × 512</code>. Afterwards every GPU has the layer\'s output, and the next layer starts from the same state as this one: <code>x</code> on every GPU.',
  };
  MXB.stepCanvas({
    p: 'lc', order: ['qkv', 'core', 'o', 'ar1', 'up', 'down', 'ar2'], st: { tp: 1, gpu: -1, ffn: 'gelu', sel: null },
    controls: [
      { key: 'tp', label: 'Sharding', opts: [[0, '1 GPU'], [1, 'TP 4']], refit: 1 },
      { key: 'gpu', label: 'Show', opts: [[-1, 'All GPUs'], [0, 'GPU 0'], [1, 'GPU 1'], [2, 'GPU 2'], [3, 'GPU 3']] },
      { key: 'ffn', label: 'Feed-forward', opts: [['gelu', 'GELU MLP'], ['swiglu', 'SwiGLU']], refit: 1 },
    ],
    draw(fg, st) {
      const tp = st.tp, sw = st.ffn === 'swiglu', X = MXB.ctx(fg, { tp, G: st.gpu, sel: st.sel, T });
      const { on16, dimG, loc, below, above, W8, partials, reduce, TH } = X;
      const at = MXB.attention(X, { BY: 400 });

      // ---------------- 5 · FFN up (column cut) + activation, on a second band below attention
      const bot1 = at.bottom, B2 = bot1 + 70 + 178 + 16 + F * FS;
      const xh2 = W8(170, B2, D * FS, TH, T, 8, () => 'n', null, 'up');
      const turnX = at.right + 60, gapY = bot1 + 36;
      arrow(fg, [[at.hres.r + 6, at.hres.cy], [turnX, at.hres.cy], [turnX, gapY], [36, gapY], [36, xh2.cy], [xh2.x - 6, xh2.cy]], { w: 2 });
      txt(fg, turnX - 10, gapY - 10, 'h goes on to the feed-forward block', { anchor: 'end', size: 13, muted: 1, sans: 1 });
      txt(fg, 46, xh2.cy - 8, 'RMSNorm', { size: 11, muted: 1, sans: 1 });
      below(xh2, 'x̂₂ = RMSNorm(h)', 'T × 512', tp ? 'same on every GPU' : null, null);
      let fx = xh2.r + 34; const ups = [];
      const upW = () => {
        const w = W8(fx, B2 - 16 - D * FS, F * FS, D * FS, 8, 16, (r, c) => on16(c), (r, c) => dimG(c >> 2), 'up');
        const o = W8(fx, B2, F * FS, TH, T, 16, (r, c) => on16(c), (r, c) => dimG(c >> 2), 'up');
        if (tp) { cuts(fg, w, 'col', TP, { extT: 4, extB: 16 + TH + 1 }); gpuLabels(fg, w, 'col', dimG); }
        ups.push(w); fx = w.r + 24; return [w, o];
      };
      let Hin;
      if (!sw) {
        const [w, o] = upW(); above(w, 'W_up', '512 × 2048', loc('512 × 512')); below(o, 'H = GELU(x̂₂ · W_up)', 'T × 2048', loc('T × 512, GELU applied locally')); Hin = o;
      } else {
        const [wg, Gm] = upW(), [wu, U] = upW();
        above(wg, 'W_gate', '512 × 2048', loc('512 × 512')); above(wu, 'W_up', '512 × 2048', loc('512 × 512'));
        below(Gm, 'G = x̂₂ · W_gate', 'T × 2048', loc('T × 512')); below(U, 'U = x̂₂ · W_up', 'T × 2048', loc('T × 512'));
        Hin = W8(U.r + 110, B2, F * FS, TH, T, 16, (r, c) => on16(c), (r, c) => dimG(c >> 2), 'up');
        if (tp) cuts(fg, Hin, 'col', TP, { ext: 6 });
        arrow(fg, [[U.r + 6, Hin.cy - 14], [Hin.x - 6, Hin.cy - 14]]); txt(fg, U.r + 10, Hin.cy - 22, 'silu(G) ⊙ U', { size: 10.5, muted: 1, sans: 1 });
        const ly = B2 + TH + 64; arrow(fg, [[Gm.r - 10, Gm.b + 3], [Gm.r - 10, ly], [Hin.x - 40, ly], [Hin.x - 40, Hin.cy + 14], [Hin.x - 6, Hin.cy + 14]]);
        below(Hin, 'H = silu(G) ⊙ U', 'T × 2048', loc('T × 512'));
      }
      contract(fg, xh2, ups, '512');
      if (tp) badge(fg, (ups[0].x + ups[ups.length - 1].r) / 2, ups[0].y - 56, ['✂ COLUMN CUT', `output columns 2048 → 4 × 512${sw ? ', same places in both' : ''}`]);

      // ---------------- 6 · FFN down (row cut), 7 · all-reduce
      const wd = W8(Hin.r + 56, B2 - 16 - F * FS, D * FS, F * FS, 16, 8, r => on16(r), r => dimG(r >> 2), 'down');
      if (tp) { cuts(fg, wd, 'row', TP, { extL: 8 }); gpuLabels(fg, wd, 'row', dimG); }
      above(wd, 'W_down', '2048 × 512', loc('512 × 512'));
      contract(fg, Hin, [wd], '2048');
      if (tp) badge(fg, wd.cx, wd.y - 56, ['✂ ROW CUT', 'input rows 2048 → 4 × 512']);
      const P2 = partials(wd, 'down', tp ? 'Y₂,' : 'Y₂ = H · W_down', B2);
      const out = W8(wd.r + 150, B2, D * FS, TH, T, 8, () => 'n', null, 'ar2');
      below(out, 'out = h + Y₂', 'T × 512', tp ? 'same on every GPU' : null, null);
      arrow(fg, [[out.r + 6, out.cy], [out.r + 60, out.cy]]); txt(fg, out.r + 66, out.cy + 4, 'next layer', { size: 11.5, muted: 1, sans: 1 });
      const pb2 = reduce(P2, 'ar2', out, 'T × 512');
      const bot2 = tp ? P2[3].b + 52 : B2 + TH + 62;
      const boxes = {
        ...at.boxes,
        up: [xh2.x - 56, Hin.r + 16, ups[0].y - 178, sw ? B2 + TH + 126 : B2 + TH + 62],
        down: [Hin.r + 24, wd.r + 34, wd.y - 178, bot2],
        ar2: [wd.r + 44, Math.max(out.r + 140, pb2 ? pb2.r : 0) + 20, B2 - 116, bot2],
      };
      return { boxes, WW: Math.max(boxes.ar2[1], turnX + 30) + 30, WH: bot2 + 30 };
    },
    titles: st => ({ ...MXB.attnTitles(st.tp), ...ffnTitles(st.tp, st.ffn === 'swiglu') }),
    info: st => ({ ...MXB.attnInfo(st.tp), ...ffnInfo(st.tp, st.ffn === 'swiglu') }),
    cap: (st, id) => !st.tp ? 'On one GPU nothing is cut and nothing is sent. Switch to TP 4 to see how this step is split.' : MXB.ATTN_CAP[id] || (id === 'up' && st.ffn === 'swiglu' ? CAP.upSw : CAP[id]),
    intro: st => st.tp ? 'The whole layer. Each block follows the same pattern: <b>column cut</b> → work that stays on each GPU → <b>row cut</b> → <b>all-reduce</b>. Two all-reduces per layer, and nothing else crosses between GPUs.' : 'One GPU holds every weight in full and nothing is sent. This is the baseline that TP divides up: switch to TP 4.',
    mode: st => `${st.tp ? 'TP 4' : '1 GPU'}, ${st.ffn === 'swiglu' ? 'SwiGLU' : 'GELU MLP'}`,
    sum: '#lc-sum', sumTitle: '#lc-sum-t',
  });
})();


// =================================================================== 3 · ring all-reduce
(() => {
  const host = $('#ar-svg'), N = 4, BW = 380, BH = 150, POS = [[30, 40], [530, 40], [530, 290], [30, 290]];
  // states[k] = { c: contributions[g][chunk] (sorted GPU lists), sends: [{from, to, chunk}] }
  const states = [{ c: [...Array(N).keys()].map(g => [...Array(N).keys()].map(() => [g])), sends: [] }];
  for (let ph = 0; ph < 2; ph++) for (let s0 = 0; s0 < N - 1; s0++) {
    const prev = states[states.length - 1].c, c = prev.map(r => r.map(x => x.slice())), sends = [];
    for (let g = 0; g < N; g++) {
      const to = (g + 1) % N, ch = ph === 0 ? (g - s0 + N) % N : (g + 1 - s0 + N) % N;
      c[to][ch] = ph === 0 ? [...new Set([...prev[to][ch], ...prev[g][ch]])].sort() : prev[g][ch].slice();
      sends.push({ from: g, to, chunk: ch });
    }
    states.push({ c, sends, phase: ph, step: s0 + 1 });
  }
  const cx = (g, ch) => POS[g][0] + 15 + ch * 90, cy = g => POS[g][1] + 46;
  let k = 0, timer = null;
  const dots = $('#ar-dots'), prev = $('#ar-prev'), next = $('#ar-next'), play = $('#ar-play'), lab = $('#ar-n');
  states.forEach((_, i) => dots.append(h('i', { onclick: () => { stop(); set(i); } })));
  function draw() {
    const S = svgRoot(host, 940, 470), stt = states[k], sendFrom = new Set(stt.sends.map(x => x.from + ':' + x.chunk)), sendTo = new Set(stt.sends.map(x => x.to + ':' + x.chunk));
    // faint ring
    const ringA = [[[410, 115], [530, 115]], [[720, 190], [720, 290]], [[530, 365], [410, 365]], [[220, 290], [220, 190]]];
    ringA.forEach(([a, b]) => arrow(S, [a, b], { dash: 1, op: .35 }));
    for (let g = 0; g < N; g++) {
      const [bx, by] = POS[g];
      S.append(s('rect', { x: bx, y: by, width: BW, height: BH, rx: 14, style: `fill:var(--bg);stroke:${GPU(g)};stroke-width:1.8` }));
      dotRect(S, bx + 15, by + 15, g, 11); txt(S, bx + 32, by + 25, 'GPU ' + g, { size: 13, weight: 700, sans: 1 });
      txt(S, bx + BW - 15, by + 25, k === 0 ? `its partial sum, T × 512` : k === 6 ? 'the full sum, T × 512' : 'T × 512 buffer', { anchor: 'end', size: 11, muted: 1 });
      for (let ch = 0; ch < N; ch++) {
        const x = cx(g, ch), y = cy(g), got = stt.c[g][ch], done = got.length === N;
        for (let j = 0; j < N; j++) S.append(s('rect', { x: x + j * 20.5, y, width: 18.5, height: 58, rx: 2, style: `fill:${got.includes(j) ? GPU(j) : 'var(--empty-f)'};${got.includes(j) && !done ? 'fill-opacity:.55' : ''}` }));
        S.append(s('rect', { x: x - 2, y: y - 2, width: 84, height: 62, rx: 4, style: `fill:none;stroke:var(--ink);stroke-width:${done ? 3 : 1}` }));
        if (done) txt(S, x + 40, y + 34, 'Σ', { anchor: 'middle', size: 18, weight: 700, halo: 1 });
        if (sendFrom.has(g + ':' + ch)) S.append(s('rect', { x: x - 6, y: y - 6, width: 92, height: 70, rx: 6, style: 'fill:none;stroke:var(--accent);stroke-width:2.2;stroke-dasharray:5 3' }));
        if (sendTo.has(g + ':' + ch)) S.append(s('rect', { x: x - 6, y: y - 6, width: 92, height: 70, rx: 6, style: 'fill:none;stroke:var(--accent);stroke-width:2.6' }));
        txt(S, x + 40, y + 76, `cols ${ch * 128}–${ch * 128 + 127}`, { anchor: 'middle', size: 10, muted: 1 });
        txt(S, x + 40, y + 90, done ? 'finished' : `${got.length} of 4 added`, { anchor: 'middle', size: 10, weight: done ? 700 : 400, muted: !done });
      }
    }
    stt.sends.forEach(({ from, chunk }) => {
      const [a, b] = ringA[from];
      arrow(S, [a, b], { ink: 1, w: 3 });
      const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
      pill(S, mx, my, [`chunk ${chunk}`, 'T × 128'], { size: 11, fill: 'var(--accent)', ink: '#fff' });
    });
    const T_ = +$('#ar-t').value, per = T_ * 128;
    $('#ar-note').innerHTML = k === 0 ? 'Start: each GPU holds its own partial sum, full size <code>T × 512</code>, viewed as 4 column chunks of <code>T × 128</code>. Every chunk holds 1 of the 4 contributions it needs.'
      : stt.phase === 0 ? `<b>Reduce-scatter, step ${stt.step} of 3.</b> At the same time, each GPU sends one chunk (dashed) to the next GPU round the ring, which adds it into its own copy (solid). ${stt.step === 3 ? 'Now each GPU holds <b>one finished chunk</b>: GPU g has chunk g+1.' : ''}`
      : `<b>All-gather, step ${stt.step} of 3.</b> Each GPU passes a finished chunk on; the receiver replaces its copy. ${stt.step === 3 ? '<b>Done</b>: all 4 GPUs hold the whole sum.' : ''}`;
    const sh = $('#ar-stats'); sh.innerHTML = '';
    sh.append(stat('Sent by each GPU so far', fmt(k * per), `${k} × T × 128 numbers · ${bytes(k * per * 2)} in bf16`));
    sh.append(stat('Whole ring all-reduce, per GPU', fmt(6 * per), `6 steps × T × 128 = 1.5 × T × 512 · ${bytes(6 * per * 2)}`));
    sh.append(stat('Naive: send your partial to the other 3', fmt(3 * T_ * 512), `1 step, but 2 × the data · ${bytes(3 * T_ * 512 * 2)}`));
  }
  function set(i) { k = Math.max(0, Math.min(states.length - 1, i)); [...dots.children].forEach((d, j) => d.classList.toggle('on', j <= k)); prev.disabled = k === 0; next.textContent = k === states.length - 1 ? 'Restart ↺' : 'Next →'; lab.textContent = `step ${k} of ${states.length - 1}`; draw(); }
  function stop() { if (timer) { clearInterval(timer); timer = null; play.textContent = '▶ Auto-play'; } }
  prev.onclick = () => { stop(); set(k - 1); };
  next.onclick = () => { stop(); set(k === states.length - 1 ? 0 : k + 1); };
  play.onclick = () => { if (timer) return stop(); play.textContent = '❚❚ Pause'; if (k === states.length - 1) set(0); timer = setInterval(() => { if (k === states.length - 1) stop(); else set(k + 1); }, 2000); };
  $('#ar-t').onchange = draw;
  set(0);
})();

// =================================================================== 4 · which order of cuts
(() => {
  let c1 = 'col', c2 = 'row';
  const AR = m => 1.5 * m, HALF = m => .75 * m;            // ring all-reduce; reduce-scatter and all-gather each move (N-1)/N
  const COMBOS = [['col', 'row'], ['col', 'col'], ['row', 'row'], ['row', 'col']];
  const NAME = { col: 'column', row: 'row' };
  function plan(a, b) {
    const n = [], t = (name, wd, dist) => n.push({ k: 't', name, wd, dist }), op = (kind, l1, l2) => n.push({ k: kind, l1, l2 });
    const coll = (name, m, cost) => n.push({ k: 'coll', l1: name, l2: `T × ${m}`, cost });
    t('x̂', 512, 'rep');
    if (a === 'row') { op('free', 'take my', '128 cols'); t('x̂ slice', 512, 'col'); }
    op('gemm', '· W_up', NAME[a] + ' cut');
    t('H', 2048, a === 'col' ? 'col' : 'part');
    if (a === 'row') { if (b === 'row') coll('REDUCE-SCATTER', 2048, HALF(2048)); else coll('ALL-REDUCE', 2048, AR(2048)); t('H', 2048, b === 'row' ? 'col' : 'rep'); }
    op('act', 'GELU', a === 'row' && b === 'col' ? 'on all 2048, ×4' : 'local');
    if (a === 'col' && b === 'col') { coll('ALL-GATHER', 2048, HALF(2048)); t('H', 2048, 'rep'); }
    op('gemm', '· W_down', NAME[b] + ' cut');
    t('Y₂', 512, b === 'col' ? 'col' : 'part');
    if (b === 'col') coll('ALL-GATHER', 512, HALF(512)); else coll('ALL-REDUCE', 512, AR(512));
    t('Y₂', 512, 'rep');
    return n;
  }
  const cost = (a, b) => plan(a, b).filter(x => x.k === 'coll').reduce((acc, x) => acc + x.cost, 0);
  const ncoll = (a, b) => plan(a, b).filter(x => x.k === 'coll').length;
  const VERDICT = {
    'col,row': '<b>Megatron\'s choice.</b> <code>H</code> comes out split by columns with finished numbers, GELU runs locally, and that split is exactly the input a row cut needs. One all-reduce of <code>T × 512</code> at the very end.',
    'col,col': 'Works, but a column cut of <code>W_down</code> needs all of <code>H</code> on every GPU, so <code>H</code> (<code>T × 2048</code>, 4 times the size of the output) must be gathered first. The output then comes out split by columns and needs gathering too.',
    'row,row': 'Works, but <code>W_up</code>\'s output is partial sums, and GELU cannot run on partial sums. A reduce-scatter of the 2048-wide <code>H</code> has to come first, and the final all-reduce is still needed.',
    'row,col': 'The worst of the four: an all-reduce of the 2048-wide <code>H</code>, GELU repeated on every GPU over all 2048 columns, then a gather of the output.',
  };
  seg($('#cc-1'), [['col', 'Column cut'], ['row', 'Row cut']], c1, v => { c1 = v; draw(); });
  seg($('#cc-2'), [['col', 'Column cut'], ['row', 'Row cut']], c2, v => { c2 = v; draw(); });
  function icon(S, x, cyc, wd, dist) {
    const w = wd === 2048 ? 74 : 40, hh = 32, y = cyc - hh / 2, cols = wd === 2048 ? 8 : 4;
    if (dist === 'part') stack(S, { x, y, w, h: hh, rows: 4, cols, order: [0, 1, 2, 3], sheet: g => g, fill: () => 0, pale: true, off: 3.5, gap: .8 });
    else mat(S, { x, y, w, h: hh, rows: 4, cols, gap: .8, fill: (r, c) => dist === 'rep' ? 'n' : Math.floor(c * 4 / cols) });
    return w + (dist === 'part' ? 10.5 : 0);
  }
  function draw() {
    const nodes = plan(c1, c2), CY = 70, GAP = 22;
    const widths = nodes.map(nd => nd.k === 't' ? (nd.wd === 2048 ? 74 : 40) + (nd.dist === 'part' ? 10.5 : 0) : Math.max(nd.l1.length, nd.l2.length) * 6.6 + 22);
    const total = widths.reduce((a, b) => a + b, 0) + GAP * (nodes.length - 1), VW = Math.max(940, total + 40);
    const S = svgRoot($('#cc-svg'), VW, 160);
    let x = (VW - total) / 2;
    nodes.forEach((nd, i) => {
      const w = widths[i];
      if (nd.k === 't') {
        icon(S, x, CY, nd.wd, nd.dist);
        txt(S, x, CY + 36, nd.name, { size: 12, weight: 700 });
        txt(S, x, CY + 50, `T×${nd.wd}`, { size: 10, muted: 1 });
        txt(S, x, CY + 63, nd.dist === 'rep' ? 'same on all' : nd.dist === 'col' ? 'split by col' : 'partial sums', { size: 10, sans: 1, weight: 600, fill: nd.dist === 'part' ? 'var(--bad)' : 'var(--ink)' });
      } else {
        const style = nd.k === 'coll' ? 'fill:var(--ink)' : nd.k === 'gemm' ? 'fill:var(--panel);stroke:var(--ink);stroke-width:1.5' : nd.k === 'free' ? 'fill:var(--panel);stroke:var(--muted);stroke-width:1.2;stroke-dasharray:4 3' : 'fill:var(--bg2);stroke:var(--line)';
        S.append(s('rect', { x, y: CY - 21, width: w, height: 42, rx: nd.k === 'coll' ? 12 : 8, style }));
        const fc = nd.k === 'coll' ? 'var(--panel)' : 'var(--ink)';
        txt(S, x + w / 2, CY - 4, nd.l1, { anchor: 'middle', size: 11, weight: 700, fill: fc });
        txt(S, x + w / 2, CY + 11, nd.l2, { anchor: 'middle', size: 10.5, fill: fc });
        if (nd.k === 'coll') txt(S, x + w / 2, CY + 38, `${fmt(nd.cost)} per token`, { anchor: 'middle', size: 10, muted: 1 });
      }
      if (i < nodes.length - 1) arrow(S, [[x + w + 3, CY], [x + w + GAP - 3, CY]]);
      x += w + GAP;
    });
    txt(S, 20, 22, `W_up: ${NAME[c1]} cut  ·  W_down: ${NAME[c2]} cut`, { size: 13, weight: 700, sans: 1 });
    const key = c1 + ',' + c2;
    $('#cc-note').innerHTML = `${VERDICT[key]} Each GPU sends <b>${fmt(cost(c1, c2))} numbers per token</b> in ${ncoll(c1, c2)} collective${ncoll(c1, c2) > 1 ? 's' : ''}.`;
    const max = Math.max(...COMBOS.map(([a, b]) => cost(a, b))), bars = $('#cc-bars'); bars.innerHTML = '';
    COMBOS.forEach(([a, b]) => {
      const on = a === c1 && b === c2, v = cost(a, b);
      bars.append(h('div', { class: 'bar-row' + (on ? ' on' : ''), title: `W_up ${NAME[a]} cut, W_down ${NAME[b]} cut: ${fmt(v)} numbers per token per GPU` },
        h('span', {}, `${NAME[a]} → ${NAME[b]}`),
        h('div', { class: 'trk' }, h('i', { style: `width:${v / max * 100}%;background:${on ? 'var(--accent)' : 'var(--neutral-s)'}` })),
        h('span', { class: 'val' }, `${fmt(v)} · ${ncoll(a, b)} collective${ncoll(a, b) > 1 ? 's' : ''}`)));
    });
  }
  draw();
})();

// =================================================================== 5 · cost per GPU at different TP sizes
(() => {
  const NS = [1, 2, 4, 8];
  function draw() {
    const T_ = +$('#cs-t').value, W = 4 * D * D + 2 * D * F;
    const rows = [
      ['Heads per GPU', n => String(NH / n)],
      ['Weight numbers held', n => compact(W / n)],
      ['Matrix work, multiply-adds', n => compact((T_ * W + 2 * T_ * T_ * D) / n)],
      ['All-reduces', n => n === 1 ? '0' : '2'],
      ['Numbers sent', n => n === 1 ? '0' : compact(2 * 2 * (n - 1) / n * T_ * D)],
      ['Numbers sent per 1,000 multiply-adds', n => n === 1 ? '0' : (1000 * 2 * 2 * (n - 1) / n * T_ * D / ((T_ * W + 2 * T_ * T_ * D) / n)).toFixed(2)],
    ];
    $('#cs-tbl').innerHTML = `<tr><th>Per GPU, per layer</th>${NS.map(n => `<th class="num">${n === 1 ? '1 GPU' : 'TP ' + n}</th>`).join('')}</tr>` +
      rows.map(([l, f]) => `<tr><td>${l}</td>${NS.map(n => `<td class="num">${f(n)}</td>`).join('')}</tr>`).join('');
  }
  $('#cs-t').onchange = draw; draw();
})();

// =================================================================== page chrome
MXB.chrome();
})();
