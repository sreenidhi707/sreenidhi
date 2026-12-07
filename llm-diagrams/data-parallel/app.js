/* Data parallel and ZeRO explainer: figures. Plain script, uses window.MX (mx.js) and window.MXB (blocks.js) from ../sharding-kit/.
   Model: the part 1 layer (d = 512, 8 heads of 64, FFN 2048); the pictures follow W_up [512 × 2048]. Batch: 4 sequences × 256 tokens,
   T = 1,024 rows, one sequence per GPU, 4 GPUs. Mixed-precision Adam: 2 + 2 + 12 bytes per weight. */
(() => {
'use strict';
const { s, h, txt, line, mat, cuts, contract, arrow, pill, seg, GPU } = MX;
const $ = q => document.querySelector(q);
const P = 4, D = 512, F = 2048, T = 1024, TG = T / P, NL = 8, SUB = MXB.SUB;
const LW = 4 * D * D + 2 * D * F;                        // 3,145,728 weights in the layer
const fmt = v => Math.round(v).toLocaleString('en-US');
const compact = v => v >= 1e9 ? +(v / 1e9).toFixed(v >= 1e10 ? 0 : 1) + 'G' : v >= 1e6 ? +(v / 1e6).toFixed(v >= 1e8 ? 0 : 1) + 'M' : v >= 1e3 ? +(v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + 'K' : String(Math.round(v));
const num = v => +v.toFixed(2);
const bytes = b => { const [k, u] = [[1e12, 'TB'], [1e9, 'GB'], [1e6, 'MB'], [1e3, 'KB']].find(([q]) => b >= q) || [1, 'B']; const v = b / k; return `${v >= 100 ? Math.round(v) : +v.toFixed(1)} ${u}`; };
const params = v => v >= 1e12 ? +(v / 1e12).toFixed(v >= 1e13 ? 0 : 1) + 'T' : v >= 1e9 ? +(v / 1e9).toFixed(v >= 1e11 ? 0 : 1) + 'B' : Math.round(v / 1e6) + 'M';
const sum = a => a.reduce((x, y) => x + y, 0);
const svgRoot = (host, w, hh) => { const el = s('svg', { viewBox: `0 0 ${w} ${hh}`, role: 'img' }); host.innerHTML = ''; host.append(el); return el; };
const chip = g => `<i style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${GPU(g)};vertical-align:-1px;margin-right:4px"></i>`;
const stat = (k, v, sub) => h('div', { class: 'stat' }, h('div', { class: 'k', html: k }), h('div', { class: 'v', html: v }), sub ? h('div', { class: 's', html: sub }) : null);
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const ZN = ['DP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3'], STAGES = ZN.map((n, z) => [z, n]);
const perW = (z, n) => [z >= 3 ? 2 / n : 2, z >= 2 ? 2 / n : 2, z >= 1 ? 12 / n : 12];   // bytes per weight per GPU: weights, gradients, Adam
const GPU_LEG = [0, 1, 2, 3].map(g => `<span><i style="background:${GPU(g)}"></i>GPU ${g}</span>`).join('');
const L_SAME = '<span><i style="background:var(--neutral-f);border:1px solid var(--neutral-s)"></i>same full copy on every GPU</span>';
const L_PART = '<span><i class="pale" style="background:var(--r0)"></i>partial sum</span>';
const L_GHOST = '<span><i class="ghost"></i>not on this GPU</span>';
const L_CUT = '<span><i class="cut"></i>cut line</span>', L_K = '<span><i class="k"></i>summed dimension</span>', L_PILL = '<span><i class="pill"></i>communication</span>';

// a matrix with some blocks missing (fill → null). ghost: dashed frame, because only part of it is on this GPU
function part(p, o) {
  const m = mat(p, { ...o, frameOp: o.ghost ? 0 : null });
  if (o.ghost) p.append(s('rect', { x: o.x - 1.5, y: o.y - 1.5, width: o.w + 3, height: o.h + 3, rx: 3, style: 'fill:none;stroke:var(--neutral-s);stroke-width:1.2;stroke-dasharray:4 3;pointer-events:none' }));
  return m;
}
// one partial sum per GPU, as pale sheets: order = GPUs front to back
function partials(p, o) {
  const off = o.off ?? 5, dimG = o.dimG || (() => false);
  for (let d = o.order.length - 1; d >= 1; d--) {
    const g = o.order[d];
    p.append(s('rect', { x: o.x + d * off, y: o.y - d * off, width: o.w, height: o.h, rx: 2, style: `fill:${GPU(g)};fill-opacity:${dimG(g) ? .08 : .4};stroke:var(--ink);stroke-width:.8;stroke-opacity:${dimG(g) ? .2 : .6}` }));
  }
  const g0 = o.order[0];
  return mat(p, { ...o, fill: () => g0, pale: true, dim: dimG(g0) ? () => true : null });
}

// =================================================================== 1 · the three products of W_up
(() => {
  const host = $('#pr-svg'), note = $('#pr-note');
  let dp = 1, focus = -1;
  seg($('#pr-mode'), [[0, '1 GPU'], [1, 'DP 4']], dp, v => { dp = v; focus = -1; draw(); });
  const K = .09, Y0 = 280;
  function draw() {
    $('#pr-leg').innerHTML = (dp ? GPU_LEG + L_SAME + L_PART + L_CUT : '<span><i style="background:var(--neutral-f);border:1px solid var(--neutral-s)"></i>one GPU holds all of it</span>') + L_K + (dp ? L_PILL : '');
    const S = svgRoot(host, 1024, 462), L = MXB.ctx(S, { tp: dp, G: focus });
    const own = g => dp ? g : 'n', dimRow = r => focus >= 0 && (r >> 1) !== focus, dimCol = (r, c) => focus >= 0 && (c >> 1) !== focus;
    const head = (x, n, name, formula) => { txt(S, x, 24, `${n} · ${name}`, { weight: 700, size: 14, sans: 1 }); txt(S, x, 43, formula, { size: 12.5, muted: 1 }); };
    const quiet = (m, str) => txt(S, m.x, m.b + 68, str, { size: 11, muted: 1, sans: 1 });

    // 1 · forward
    const X = mat(S, { x: 76, y: Y0, w: D * K, h: T * K, rows: 8, cols: 4, fill: r => own(r >> 1), dim: dimRow, tag: 'r' });
    const W = mat(S, { x: X.r + 40, y: Y0 - 14 - D * K, w: F * K, h: D * K, rows: 4, cols: 16, fill: () => 'n', tag: 'w' });
    const Y = mat(S, { x: W.x, y: Y0, w: F * K, h: T * K, rows: 8, cols: 16, fill: r => own(r >> 1), dim: dimRow, tag: 'r' });
    contract(S, X, [W], '512');
    head(X.x - 50, 1, 'Forward', 'Y = X · W_up');
    for (let g = 0; g < P; g++) txt(S, X.x - 8, X.y + (g + .5) * X.h / P + 4, dp ? 'GPU ' + g : 'seq ' + (g + 1), { anchor: 'end', size: 10.5, weight: dp ? 700 : 400, muted: !dp, op: focus >= 0 && focus !== g ? .3 : 1 });
    L.below(X, 'X', '1,024 × 512', null, -1);
    L.above(W, 'W_up', '512 × 2048', dp ? 'whole, on every GPU' : null, 0, -1);
    L.below(Y, 'Y = X · W_up', '1,024 × 2048', L.loc('256 × 2048'));
    if (dp) {
      cuts(S, X, 'row', P, { ext: 8 }); cuts(S, Y, 'row', P, { ext: 8 });
      pill(S, W.cx, 118, ['✂ BATCH CUT', 'rows: 1,024 tokens → 4 × 256'], { size: 12 });
      quiet(Y, 'nothing sent');
    }

    // 2 · input gradient
    const dY = mat(S, { x: Y.r + 40, y: Y0, w: F * K, h: T * K, rows: 8, cols: 16, fill: r => own(r >> 1), dim: dimRow, tag: 'r' });
    const WT = mat(S, { x: dY.r + 24, y: Y0 - 14 - F * K, w: D * K, h: F * K, rows: 16, cols: 4, fill: () => 'n', tag: 'w' });
    const dX = mat(S, { x: WT.x, y: Y0, w: D * K, h: T * K, rows: 8, cols: 4, fill: r => own(r >> 1), dim: dimRow, tag: 'r' });
    contract(S, dY, [WT], '2048');
    head(dY.x, 2, 'Input gradient', 'dX = dY · W_upᵀ');
    L.below(dY, 'dY, from the layer above', '1,024 × 2048', L.loc('256 × 2048'));
    L.above(WT, 'W_upᵀ', '2048 × 512', null, 0, -1);
    L.below(dX, 'dX', '1,024 × 512', null, -1);
    if (dp) { cuts(S, dY, 'row', P, { ext: 8 }); cuts(S, dX, 'row', P, { ext: 8 }); quiet(dY, 'nothing sent'); }

    // 3 · weight gradient: the sum runs over the tokens, which are what was cut
    const XT = mat(S, { x: dX.r + 40, y: Y0, w: T * K, h: D * K, rows: 4, cols: 8, fill: (r, c) => own(c >> 1), dim: dimCol, tag: 'c' });
    const dYc = mat(S, { x: XT.r + 30, y: Y0 - 26 - T * K, w: F * K, h: T * K, rows: 8, cols: 16, fill: r => own(r >> 1), dim: dimRow, tag: 'r' });
    head(XT.x, 3, 'Weight gradient', 'dW = Xᵀ · dY');
    const dW = dp
      ? partials(S, { x: dYc.x, y: Y0, w: F * K, h: D * K, rows: 4, cols: 16, off: 5, tag: 'p', order: focus >= 0 ? [focus, ...[0, 1, 2, 3].filter(g => g !== focus)] : [0, 1, 2, 3], dimG: g => focus >= 0 && g !== focus })
      : mat(S, { x: dYc.x, y: Y0, w: F * K, h: D * K, rows: 4, cols: 16, fill: () => 'n', tag: 'w' });
    contract(S, XT, [dYc], '1,024');
    if (dp) txt(S, dYc.x - 11, dYc.y + 26, 'the cut one', { anchor: 'end', size: 10.5, fill: 'var(--k)', weight: 700, halo: 1 });
    L.below(XT, 'Xᵀ', '512 × 1,024', null, -1);
    L.above(dYc, 'dY', '1,024 × 2048', null, 0, -1);
    L.below(dW, dp ? 'dW₀ … dW₃: partial sums' : 'dW = Xᵀ · dY', dp ? '512 × 2048, one per GPU' : '512 × 2048', null, -1);
    if (dp) {
      cuts(S, XT, 'col', P, { ext: 3 }); cuts(S, dYc, 'row', P, { ext: 8 });
      pill(S, dW.cx, 416, ['ALL-REDUCE (sum) of dW', '4 × (512 × 2048) → 512 × 2048', 'the same total on every GPU'], { size: 12 });
    } else quiet(dW, 'complete: there is no other GPU');

    const g = focus;
    note.innerHTML = (dp
      ? '<p>DP gives each GPU 256 of the 1,024 rows, one whole sequence, and a whole copy of <code>W_up</code>. <b>Forward</b> and <b>input gradient</b>: a GPU\'s rows of the result depend only on its own rows of the input, so they come out finished, with nothing sent. <b>Weight gradient</b>: <code>dW = Xᵀ · dY</code> sums over the 1,024 tokens, and the tokens are what was cut. Each GPU can only sum over its own 256, so it ends up with a full-size <code>512 × 2048</code> partial sum. The 4 partial sums are added with an <b>all-reduce</b> of 1.0M numbers, every training step.</p>'
      : '<p>On one GPU all three products are whole. The weight gradient adds up all 1,024 tokens: <code>dW = Σ<sub>t</sub> x<sub>t</sub>ᵀ · dy<sub>t</sub></code>, one outer product per token. That sum over the tokens is the part DP has to finish with communication. Switch to <b>DP 4</b>.</p>')
      + (dp && g >= 0 ? `<p>${chip(g)}<b>GPU ${g}</b>, sequence ${g + 1}: <code>X${SUB[g]} [256 × 512] · W_up [512 × 2048] = Y${SUB[g]} [256 × 2048]</code>; <code>dY${SUB[g]} [256 × 2048] · W_upᵀ [2048 × 512] = dX${SUB[g]} [256 × 512]</code>; <code>X${SUB[g]}ᵀ [512 × 256] · dY${SUB[g]} [256 × 2048] = dW${SUB[g]} [512 × 2048]</code>, the sum over its own 256 tokens only.</p>` : '');
  }
  host.addEventListener('pointermove', e => {
    const d = e.target.dataset; if (!dp || !d || !d.m) return;
    const g = d.m === 'r' ? +d.r >> 1 : d.m === 'c' ? +d.c >> 1 : d.m === 'p' ? focus : -1;
    if (g !== focus) { focus = g; draw(); }
  });
  host.addEventListener('pointerleave', () => { if (focus !== -1) { focus = -1; draw(); } });
  draw();
})();

// =================================================================== 2 · what each GPU keeps: 6 matrices × 5 kinds of state × 4 GPUs
(() => {
  const host = $('#km-svg'), note = $('#km-note');
  let z = 0, hov = null;                                  // hov = [g, state, matrix]
  seg($('#km-mode'), STAGES, z, v => { z = v; hov = null; draw(); });
  $('#km-leg').innerHTML = GPU_LEG + L_SAME + L_GHOST + '<span>hover a matrix for its shapes</span>';
  const ST = [['w', 'Weights', 'bf16, 2 bytes', 2], ['g', 'Gradients', 'bf16, 2 bytes', 2], ['p', 'Master weights', 'fp32, 4 bytes', 4], ['m', 'Adam m', 'fp32, 4 bytes', 4], ['v', 'Adam v', 'fp32, 4 bytes', 4]];
  const MATS = [['Q', 'W_Q', D, D, 4, 4, 0, 0], ['K', 'W_K', D, D, 4, 4, 18, 0], ['V', 'W_V', D, D, 4, 4, 36, 0], ['O', 'W_O', D, D, 4, 4, 54, 0], ['up', 'W_up', D, F, 4, 16, 72, 0], ['down', 'W_down', F, D, 16, 4, 140, 0]];
  const cutK = k => k === 'w' ? z >= 3 : k === 'g' ? z >= 2 : z >= 1;
  const colOwner = (w, c) => w === 'up' ? c >> 2 : c;      // every matrix is cut by columns (output features) into 4
  const X0 = 110, PITCH = 178, TOP = 64, RP = 92;
  function draw() {
    const S = svgRoot(host, 1000, 424), pw = perW(z, P);
    ST.forEach(([k, name, sub], i) => { const x = X0 + i * PITCH; txt(S, x, 22, name, { weight: 700, size: 13, sans: 1 }); txt(S, x, 38, sub + (cutK(k) ? ' · cut in 4' : ' · whole'), { size: 10.5, muted: 1, fill: cutK(k) ? 'var(--ink)' : null }); });
    for (let g = 0; g < P; g++) {
      const y = TOP + g * RP;
      S.append(s('rect', { x: 14, y: y + 3, width: 11, height: 11, rx: 3, style: `fill:${GPU(g)}` }));
      txt(S, 31, y + 13, 'GPU ' + g, { weight: 700, size: 13, sans: 1 });
      txt(S, 14, y + 32, bytes(LW * sum(pw)), { size: 11.5, weight: 600 });
      txt(S, 14, y + 46, 'this layer', { size: 10, muted: 1, sans: 1 });
      ST.forEach(([k, , , B], i) => {
        const x = X0 + i * PITCH, sh = cutK(k);
        MATS.forEach(([w, , a, b, R, C, dx, dy]) => {
          const m = part(S, { x: x + dx, y: y + dy, w: b / 32, h: a / 32, rows: R, cols: C, gap: .8, stroke: .8, ghost: sh, tag: `${g}|${k}|${w}`, fill: (r, c) => !sh ? 'n' : colOwner(w, c) === g ? g : null });
          if (hov && hov[1] === k && hov[2] === w) MX.outline(S, m, 0, 0, R - 1, C - 1, { w: 1.8, color: 'var(--accent)' });
        });
        txt(S, x, y + 34, bytes(LW * B / (sh ? P : 1)), { size: 10.5, muted: 1 });
      });
    }
    const sh = $('#km-stats'); sh.innerHTML = '';
    sh.append(stat('Per GPU, this layer', bytes(LW * sum(pw)), `${num(sum(pw))} bytes per weight`));
    sh.append(stat('Compared with DP', z ? `${(16 / sum(pw)).toFixed(1)}× less` : '1×', z ? 'on every GPU' : 'the baseline'));
    sh.append(stat('Weights + gradients', bytes(LW * (pw[0] + pw[1])), 'bf16'));
    sh.append(stat('Adam: master weights, m, v', bytes(LW * pw[2]), 'fp32'));
    const base = [
      `Plain DP keeps all five kinds of state for all six matrices on every GPU: <b>${bytes(LW * 16)}</b> for this layer, the same on all 4. Three quarters of it is Adam's fp32 state, which only the optimizer step ever reads.`,
      `ZeRO-1 cuts the <b>Adam state</b> by columns. GPU <em>g</em> keeps the master weights, <code>m</code> and <code>v</code> for its quarter of the columns of every matrix, which is all its share of the update needs. ${bytes(LW * 16)} → <b>${bytes(LW * sum(pw))}</b>. The bf16 weights and the gradient buffer are still whole on every GPU.`,
      `ZeRO-2 also cuts the <b>gradients</b>. After the reduce-scatter, a GPU keeps only the summed gradient of its own columns and frees the rest while the backward pass runs: <b>${bytes(LW * sum(pw))}</b>.`,
      `ZeRO-3 (FSDP) cuts the <b>bf16 weights</b> too, so every GPU holds a quarter of everything: <b>${bytes(LW * sum(pw))}</b>, exactly ¼ of DP. The price is that before a layer can run, the other three quarters of its weights are gathered from the other GPUs, and freed again afterwards.`,
    ][z];
    let extra = '';
    if (hov) {
      const [gh, k, w] = hov, M = MATS.find(q => q[0] === w), [, nm, a, b] = M, S_ = ST.find(q => q[0] === k), B = S_[3], q = b / P, sn = k === 'm' || k === 'v' ? S_[1] : S_[1].toLowerCase();
      extra = cutK(k)
        ? `<p><b>${nm}, ${sn}</b> (${S_[2]}), <code>${a} × ${b}</code> in all, cut by columns: ${[0, 1, 2, 3].map(gg => `${chip(gg)}${gg === gh ? '<b>' : ''}GPU ${gg}: columns ${gg * q}–${(gg + 1) * q - 1}${gg === gh ? '</b>' : ''}`).join('; ')}. Each piece is <code>${a} × ${q}</code>, ${bytes(a * q * B)}.</p>`
        : `<p><b>${nm}, ${sn}</b> (${S_[2]}): the whole <code>${a} × ${b}</code>, ${bytes(a * b * B)}, on each of the 4 GPUs.</p>`;
    }
    note.innerHTML = `<p>${base}</p>${extra}`;
  }
  host.addEventListener('pointermove', e => {
    const d = e.target.dataset; if (!d || !d.m) return;
    const nh = d.m.split('|');
    if (!hov || hov.join('|') !== d.m) { hov = [+nh[0], nh[1], nh[2]]; draw(); }
  });
  host.addEventListener('pointerleave', () => { if (hov) { hov = null; draw(); } });
  draw();
})();

// =================================================================== 3 · one training step on a canvas: each column a GPU, time runs down
(() => {
  const K3 = 1 / 16, CP = 250, CX = g => 70 + g * CP, WW = CX(P) + 30;
  const wW = F * K3, hW = D * K3, wX = D * K3, hX = TG * K3;     // W_up 128 × 32; X_g 32 × 16
  const ORD = z => z === 0 ? ['fwd', 'dx', 'dw', 'sync', 'adam'] : z === 3 ? ['agf', 'fwd', 'agb', 'dx', 'dw', 'sync', 'adam'] : ['fwd', 'dx', 'dw', 'sync', 'adam', 'agw'];
  const hz = +new URLSearchParams(location.hash.slice(1)).get('z');   // deep link: #z=<stage>&step=<id>
  const st = { z: hz >= 0 && hz <= 3 ? hz : 0, sel: null }, order = ORD(st.z);
  const qOwn = c => c >> 2;                                 // W_up block column (of 16) → the GPU whose quarter it is
  const gathered = (r, c) => qOwn(c);
  // labels to the right of a matrix (the sync, optimizer and gather steps keep the space below for arrows)
  const labR = (fg, m, name, dims, third, dx = 10) => {
    txt(fg, m.r + dx, m.y + 12, name, { weight: 700, size: 12.5 }); txt(fg, m.r + dx, m.y + 26, dims, { muted: 1, size: 11 });
    if (third) txt(fg, m.r + dx, m.y + 40, third, { muted: 1, size: 11, sans: 1 });
  };
  /* A collective from one row of matrices (src[g]) to the next (dst[g]). kind 'rs': piece q of every src is summed on GPU q;
     'ag': GPU g's piece g goes to every GPU. Dots (one per piece) run while the step is selected. */
  function bus(fg, src, dst, kind, lines, id, live, delay = 0) {
    const yB = (src[0].b + dst[0].y) / 2, qx = (m, q) => m.x + (q + .5) * m.w / P, xs = [];
    for (let g = 0; g < P; g++) {
      const sx = kind === 'ag' ? qx(src[g], g) : src[g].cx, dx = kind === 'rs' ? qx(dst[g], g) : dst[g].cx;
      line(fg, sx, src[g].b + 3, sx, yB, 'stroke:var(--ink);stroke-width:2');
      arrow(fg, [[dx, yB], [dx, dst[g].y - 5]], { ink: 1, w: 2 });
      xs.push([sx, dx]);
    }
    const all = xs.flat();
    line(fg, Math.min(...all), yB, Math.max(...all), yB, 'stroke:var(--ink);stroke-width:4.5;stroke-linecap:round');
    all.forEach(x => fg.append(s('circle', { cx: x, cy: yB, r: 5, style: 'fill:var(--ink);stroke:var(--panel);stroke-width:1.5' })));
    pill(fg, (Math.max(...xs[0]) + Math.min(...xs[1])) / 2, yB, lines, { size: 11.5, id });
    if (live && !reduced()) for (let g = 0; g < P; g++) for (let q = 0; q < P; q++) {
      const [x0, x1] = kind === 'rs' ? [qx(src[g], q), qx(dst[q], q)] : [qx(src[g], g), qx(dst[q], g)];
      fg.append(s('circle', { r: 4.5, style: `fill:${GPU(g)};stroke:var(--panel);stroke-width:1.5` },
        s('animateMotion', { dur: '2.8s', begin: `${(delay + g * .1).toFixed(2)}s`, repeatCount: 'indefinite', path: `M${x0} ${src[g].cy} V${yB} H${x1} V${dst[q].cy}` })));
    }
  }
  function agPanel(fg, top, z, live, id, what) {
    const ys = top + 4, yd = ys + hW + 96, src = [], dst = [];
    for (let g = 0; g < P; g++) {
      const x = CX(g), mine = (r, c) => qOwn(c) === g;
      src.push(part(fg, { x, y: ys, w: wW, h: hW, rows: 4, cols: 16, id, ghost: z === 3, fill: (r, c) => mine(r, c) ? g : z === 3 ? null : 'n', dim: z === 3 ? null : (r, c) => !mine(r, c), dimOp: .5 }));
      labR(fg, src[g], z === 3 ? 'W_up stored' : 'W_up', z === 3 ? '512 × 512' : `quarter ${g} new`, z === 3 ? `quarter ${g}` : 'rest: old');
      dst.push(mat(fg, { x, y: yd, w: wW, h: hW, rows: 4, cols: 16, fill: gathered, id }));
      labR(fg, dst[g], 'W_up, whole', '512 × 2048', what);
    }
    bus(fg, src, dst, 'ag', ['ALL-GATHER of W_up', 'GPU g sends quarter g'], id, live);
    return yd + hW + 20;
  }
  const PANEL = {
    agf: (fg, L, top, z, live) => agPanel(fg, top, z, live, 'agf', 'for the forward'),
    agb: (fg, L, top, z, live) => agPanel(fg, top, z, live, 'agb', 'for the backward'),
    agw: (fg, L, top, z, live) => agPanel(fg, top, z, live, 'agw', 'on every GPU'),
    fwd(fg, L, top, z) {
      const yb = top + 100;
      for (let g = 0; g < P; g++) {
        const x = CX(g);
        const Xg = mat(fg, { x, y: yb, w: wX, h: hX, rows: 2, cols: 4, fill: () => g, id: 'fwd' });
        const Wm = mat(fg, { x: x + 72, y: yb - 12 - hW, w: wW, h: hW, rows: 4, cols: 16, fill: z === 3 ? gathered : () => 'n', id: 'fwd' });
        const Yg = mat(fg, { x: x + 72, y: yb, w: wW, h: hX, rows: 2, cols: 16, fill: () => g, id: 'fwd' });
        contract(fg, Xg, [Wm], '512');
        L.below(Xg, `X${SUB[g]}`, '256 × 512');
        L.below(Yg, `Y${SUB[g]} = X${SUB[g]} · W_up`, '256 × 2048');
        L.above(Wm, 'W_up', '512 × 2048', z === 3 ? 'gathered, for now' : 'whole, as always', 0, -1);
      }
      return yb + hX + 48;
    },
    dx(fg, L, top, z) {
      const yb = top + 196;
      for (let g = 0; g < P; g++) {
        const x = CX(g);
        const dYg = mat(fg, { x, y: yb, w: wW, h: hX, rows: 2, cols: 16, fill: () => g, id: 'dx' });
        const WT = mat(fg, { x: x + 152, y: yb - 12 - wW, w: hW, h: wW, rows: 16, cols: 4, fill: z === 3 ? r => r >> 2 : () => 'n', id: 'dx' });
        const dXg = mat(fg, { x: x + 152, y: yb, w: wX, h: hX, rows: 2, cols: 4, fill: () => g, id: 'dx' });
        contract(fg, dYg, [WT], '2048');
        L.below(dYg, `dY${SUB[g]}`, '256 × 2048');
        L.below(dXg, `dX${SUB[g]}`, '256 × 512');
        L.above(WT, 'W_upᵀ', '2048 × 512', z === 3 ? 'gathered again' : 'whole', 0, -1);
      }
      return yb + hX + 48;
    },
    dw(fg, L, top, z) {
      const yb = top + 64;
      for (let g = 0; g < P; g++) {
        const x = CX(g);
        const XT = mat(fg, { x, y: yb, w: hX, h: wX, rows: 4, cols: 2, fill: () => g, id: 'dw' });
        const dYt = mat(fg, { x: x + 72, y: yb - 12 - hX, w: wW, h: hX, rows: 2, cols: 16, fill: () => g, id: 'dw' });
        const dWg = mat(fg, { x: x + 72, y: yb, w: wW, h: hW, rows: 4, cols: 16, fill: () => g, pale: true, id: 'dw' });
        contract(fg, XT, [dYt], '256');
        L.below(XT, `X${SUB[g]}ᵀ`, '512 × 256');
        L.above(dYt, `dY${SUB[g]}`, '256 × 2048', null, 0, -1);
        L.below(dWg, `dW${SUB[g]}: partial sum`, '512 × 2048', z === 1 ? 'kept in a full buffer' : z >= 2 ? 'sent in buckets' : null, -1);
      }
      return yb + hW + 60;
    },
    sync(fg, L, top, z, live) {
      const ys = top + 4, yM = ys + hW + 96, src = [], mid = [];
      for (let g = 0; g < P; g++) {
        const x = CX(g);
        src.push(mat(fg, { x, y: ys, w: wW, h: hW, rows: 4, cols: 16, fill: () => g, pale: true, id: 'sync' }));
        labR(fg, src[g], `dW${SUB[g]} partial`, '512 × 2048');
        mid.push(part(fg, { x, y: yM, w: wW, h: hW, rows: 4, cols: 16, id: 'sync', ghost: z >= 2, fill: (r, c) => qOwn(c) === g ? g : z <= 1 ? 'e' : null }));
        labR(fg, mid[g], `dW, quarter ${g}`, '512 × 512', z === 1 ? 'summed; full buffer' : z >= 2 ? 'summed; rest freed' : 'summed');
      }
      bus(fg, src, mid, 'rs', ['REDUCE-SCATTER (sum)', z ? 'GPU g keeps quarter g' : 'first half of all-reduce'], 'sync', live);
      if (z) return yM + hW + 20;
      const yF = yM + hW + 96, fin = [];
      for (let g = 0; g < P; g++) { fin.push(mat(fg, { x: CX(g), y: yF, w: wW, h: hW, rows: 4, cols: 16, fill: gathered, id: 'sync' })); labR(fg, fin[g], 'dW, summed', '512 × 2048', 'on every GPU'); }
      bus(fg, mid, fin, 'ag', ['ALL-GATHER', 'second half of all-reduce'], 'sync', live, 1.4);
      return yF + hW + 20;
    },
    adam(fg, L, top, z) {
      const y1 = top + 4, y2 = y1 + hW + 44, y3 = y2 + hW + 40;
      for (let g = 0; g < P; g++) {
        const x = CX(g), mine = (r, c) => qOwn(c) === g;
        const dW = part(fg, { x, y: y1, w: wW, h: hW, rows: 4, cols: 16, id: 'adam', ghost: z >= 2, fill: z === 0 ? gathered : (r, c) => mine(r, c) ? g : z === 1 ? 'e' : null });
        labR(fg, dW, z ? `dW, quarter ${g}` : 'dW, summed', z ? '512 × 512' : '512 × 2048');
        for (let d = 2; d >= 1; d--) fg.append(s('rect', { x: x + d * 5, y: y2 - d * 5, width: wW, height: hW, rx: 2, style: `fill:var(--panel);stroke:var(--ink);stroke-width:.8;stroke-opacity:.6${z ? ';stroke-dasharray:3 2' : ''}` }));
        const A = part(fg, { x, y: y2, w: wW, h: hW, rows: 4, cols: 16, id: 'adam', ghost: z >= 1, fill: z === 0 ? () => 'n' : (r, c) => mine(r, c) ? g : null });
        labR(fg, A, 'Adam state', z ? '3 × 512 × 512' : '3 × 512 × 2048', 'fp32: W, m, v', 22);
        const Wn = part(fg, { x, y: y3, w: wW, h: hW, rows: 4, cols: 16, id: 'adam', ghost: z === 3,
          fill: z === 0 ? () => 'n' : (r, c) => mine(r, c) ? g : z === 3 ? null : 'n', dim: z === 1 || z === 2 ? (r, c) => !mine(r, c) : null, dimOp: .5 });
        labR(fg, Wn, 'W_up, new', z ? `quarter ${g} new` : '512 × 2048', z === 0 ? 'bf16' : z === 3 ? 'bf16, ¼ only' : 'rest: old');
        arrow(fg, [[x + 64, y1 + hW + 4], [x + 64, y2 - 16]], { ink: 1, w: 1.8 });
        arrow(fg, [[x + 64, y2 + hW + 4], [x + 64, y3 - 6]], { ink: 1, w: 1.8 });
      }
      return y3 + hW + 20;
    },
  };
  const TIT = {
    agf: () => ['All-gather W_up', 'ZeRO-3: assemble the weight before the forward pass'],
    fwd: z => ['Forward', z === 3 ? 'Y = X · W on each GPU, then free the gathered W' : 'Y = X · W on each GPU, nothing sent'],
    agb: () => ['All-gather W_up again', 'it was freed after the forward pass'],
    dx: () => ['Input gradient', 'dX = dY · Wᵀ, nothing sent'],
    dw: () => ['Weight gradient', 'dW = Xᵀ · dY: a partial sum on each GPU'],
    sync: z => z ? ['Reduce-scatter dW', 'each GPU keeps the sum of its quarter'] : ['All-reduce dW', 'reduce-scatter, then all-gather'],
    adam: z => ['Optimizer step', z ? 'Adam on this GPU\'s quarter only' : 'Adam on all of W, the same on every GPU'],
    agw: () => ['All-gather W_up', 'every GPU gets the new weights back'],
  };
  const AGC = '<b>All-gather</b> of 512 × 2048 bf16. Ring: each GPU sends ¾ × 1.0M = 786K numbers';
  const INFO = (id, z, n) => ({
    agf: [`${n} · All-gather W_up`, 'W_up = [W₀ | W₁ | W₂ | W₃], quarters of 512 columns', 'Stored by columns, 2048 → 4 × 512; gathered whole for this layer only', 'its quarter [512×512] always; the whole W_up [512×2048] until the forward pass is past this layer', AGC],
    fwd: [`${n} · Forward`, 'X_g[256×512] · W_up[512×2048] = Y_g[256×2048]', '<b>Rows</b> of X and Y: 1,024 tokens → 4 × 256, one sequence per GPU. W_up is not cut' + (z === 3 ? ': it was just gathered' : ''), `its rows of X and Y; ${z === 3 ? 'the gathered' : 'its own full copy of'} W_up`, 'None'],
    agb: [`${n} · All-gather W_up again`, 'W_up = [W₀ | W₁ | W₂ | W₃]', 'As in step 1', 'its quarter, plus the whole W_up until the backward pass is past this layer', AGC + ', a second time'],
    dx: [`${n} · Input gradient`, 'dY_g[256×2048] · W_upᵀ[2048×512] = dX_g[256×512]', '<b>Rows</b> (tokens), as in the forward pass', `its rows of dY and dX; ${z === 3 ? 'the gathered' : 'its full'} W_up`, 'None: dX_g goes down to the layer below, on the same GPU'],
    dw: [`${n} · Weight gradient`, 'X_gᵀ[512×256] · dY_g[256×2048] = dW_g[512×2048]', '<b>The summed dimension</b>: tokens, 1,024 → 4 × 256. Each GPU sums over its own 256', 'dW_g [512×2048], a partial sum' + (z === 1 ? ', in a full-size buffer' : z >= 2 ? ', sent in buckets as it is made' : ''), 'None yet'],
    sync: z === 0
      ? [`${n} · All-reduce dW`, 'dW = dW₀ + dW₁ + dW₂ + dW₃', 'Nothing after it: every GPU holds all of dW', 'dW [512×2048], the same on all 4', '<b>All-reduce</b> = reduce-scatter + all-gather of 512 × 2048. Ring: each GPU sends 2 × ¾ × 1.0M = 1.6M numbers']
      : [`${n} · Reduce-scatter dW`, 'GPU g gets columns 512g to 512g + 511 of dW₀ + dW₁ + dW₂ + dW₃', '<b>Columns</b> of dW: 2048 → 4 × 512', 'dW columns [512×512], summed' + (z === 1 ? '; the full-size buffer stays allocated' : ''), '<b>Reduce-scatter</b> of 512 × 2048. Ring: each GPU sends ¾ × 1.0M = 786K numbers'],
    adam: [`${n} · Optimizer step`, 'm ← β₁m + (1 − β₁)·dW;  v ← β₂v + (1 − β₂)·dW²;  W ← W − lr · m̂ / (√v̂ + ε), number by number',
      z ? '<b>Columns</b>: GPU g updates its 512 columns only' : 'Nothing: all 1.0M weights, the same update on every GPU',
      z ? 'master W, m, v: 3 × 512 × 512 in fp32 = 3.1 MB' : 'master W, m, v: 3 × 512 × 2048 in fp32 = 12.6 MB', 'None'],
    agw: [`${n} · All-gather W_up`, 'W_up = [W₀ | W₁ | W₂ | W₃], the new bf16 columns', 'Nothing after it: every GPU holds all of W_up again', 'W_up [512×2048] in bf16', AGC],
  })[id];
  const CAP = {
    agf: () => 'Under ZeRO-3 a GPU stores only its quarter of <code>W_up</code>, columns 512<em>g</em> to 512<em>g</em> + 511. Before the layer can run, every GPU sends its quarter to the other three, an <b>all-gather</b>, so each one briefly holds the whole matrix. Colour shows where each quarter came from. In a real model this happens one layer at a time, and the gather for the next layer runs while this one computes.',
    fwd: z => z === 3
      ? 'The product is exactly the one from section 1: GPU <em>g</em> multiplies its own 256 rows by the whole, freshly gathered <code>W_up</code>. Once the layer is done, the three borrowed quarters are freed, so only one or two layers are ever whole at once.'
      : 'Each GPU multiplies its own 256 rows (one sequence) by its own full copy of <code>W_up</code>. The rows of the result are finished, so nothing is sent. Every layer works like this, so the whole forward pass runs without any communication.',
    agb: () => 'The backward pass needs <code>W_up</code> again, for <code>dX = dY · Wᵀ</code>, and ZeRO-3 freed it after the forward pass. So it is gathered a second time. This second gather is why ZeRO-3 sends 1.5 times as much as DP. Keeping the gathered weights from the forward pass avoids it, at the cost of memory (section 5).',
    dx: () => 'The gradient arriving from the layer above, <code>dY</code>, has the same rows as <code>Y</code>: each GPU has its own 256. Multiplying by <code>W_upᵀ</code> gives those rows of <code>dX</code>, finished, and the GPU passes them down to the layer below. Nothing is sent: the input gradients run the forward pass in reverse, inside each GPU.',
    dw: z => 'Here the batch cut catches up with DP. <code>dW = Xᵀ · dY</code> sums over the tokens, the <b style="color:var(--k)">purple</b> dimension, and each GPU only has 256 of the 1,024. So each GPU gets a full-size <code>512 × 2048</code> matrix that is only a partial sum, the contribution of its own sequence.'
      + (z === 1 ? ' Under ZeRO-1 it goes into a full-size gradient buffer, as in DP.' : z >= 2 ? ' ZeRO-2 and ZeRO-3 reduce-scatter the gradients in buckets while the backward pass is still running, and free each bucket\'s other three quarters as soon as it is sent.' : ''),
    sync: z => z === 0
      ? 'The 4 partial sums are added with an <b>all-reduce</b>, drawn as its two halves. <b>Reduce-scatter</b>: piece <em>q</em> of every GPU\'s partial sum travels to GPU <em>q</em> and is added there, so GPU <em>q</em> holds quarter <em>q</em> of the total. <b>All-gather</b>: each GPU sends its summed quarter to the other three. Now every GPU has the whole <code>dW</code>. Each dot is one quarter in flight, coloured by the GPU that sent it.'
      : 'Only the first half of the all-reduce, the <b>reduce-scatter</b>. Piece <em>q</em> of every GPU\'s partial sum goes to GPU <em>q</em> and is added there. GPU <em>g</em> ends up with the summed gradient of its own 512 columns, exactly the part its optimizer state covers.' + (z === 1 ? ' ZeRO-1 keeps the full-size buffer allocated; ZeRO-2 and ZeRO-3 free the rest.' : ''),
    adam: z => z === 0
      ? 'Every GPU now runs Adam on all 1.0M weights of <code>W_up</code>, with its own full copies of the fp32 master weights, <code>m</code> and <code>v</code>. All 4 start from the same numbers and apply the same update, so they end with identical weights without sending anything. But they also do the same work 4 times, and keep 4 copies of 12.6 MB of fp32 state.'
      : 'Each GPU runs Adam on its own 512 columns only, with its quarter of the fp32 master weights, <code>m</code> and <code>v</code>. Adam treats every weight on its own, so this needs nothing from the other GPUs: a quarter of the work, and a quarter of the 12.6 MB of state.' + (z <= 2 ? ' The bf16 copy of the other three quarters is now out of date.' : ' The new bf16 quarter is all this GPU stores until the next forward pass gathers it.'),
    agw: () => 'The second half of the all-reduce comes back, moved: instead of summed gradients, each GPU sends its <b>new weights</b> to the others. They are the same size, 512 × 2048 in bf16, so ZeRO-1 and ZeRO-2 send exactly as much as DP. Every GPU now holds the whole updated <code>W_up</code>, ready for the next step.',
  };

  MXB.stepCanvas({
    p: 'ts', order, st, fitLabel: 'Whole step', interval: 4600,
    controls: [{ key: 'z', label: 'Sharding', opts: STAGES, refit: 1 }],
    legend: GPU_LEG + '<span>(quarters: the GPU that owns them)</span>' + L_SAME + L_PART + L_GHOST + '<span><i style="background:var(--empty-f);border:1px solid var(--neutral-s)"></i>buffer space, unused</span>' + L_K + L_PILL,
    draw(fg, st) {
      const z = st.z; order.length = 0; order.push(...ORD(z));
      if (st.sel && !order.includes(st.sel)) st.sel = null;
      const L = MXB.ctx(fg, { tp: 0 }), boxes = {};
      let y = 20;
      for (const id of order) {
        const y0 = y;
        for (let g = 0; g < P; g++) {
          fg.append(s('rect', { x: CX(g), y: y0 + 82, width: 11, height: 11, rx: 3, style: `fill:${GPU(g)}` }));
          txt(fg, CX(g) + 17, y0 + 92, 'GPU ' + g, { weight: 700, size: 13, sans: 1 });
        }
        const bottom = PANEL[id](fg, L, y0 + 112, z, st.sel === id);
        boxes[id] = [20, WW, y0, bottom + 20];
        y = bottom + 56;
      }
      return { boxes, WW: WW + 20, WH: y };
    },
    titles: st => Object.fromEntries(order.map((id, i) => { const [a, b] = TIT[id](st.z); return [id, [`${i + 1}  ${a}`, b]]; })),
    info: st => Object.fromEntries(order.map((id, i) => [id, INFO(id, st.z, i + 1)])),
    cap: (st, id) => CAP[id](st.z),
    intro: st => [
      'DP: every GPU holds a full copy of <code>W_up</code> and works on its own sequence. Five steps, and one collective: the all-reduce of the weight gradient. Use <b>Next step</b>, or switch to a ZeRO stage.',
      'ZeRO-1: the same products as DP, but the all-reduce is split in two around the optimizer step. Each GPU updates a quarter of the weights with its quarter of the Adam state, then the new weights are all-gathered.',
      'ZeRO-2: the same steps as ZeRO-1. The difference is memory: the gradients are reduce-scattered in buckets during the backward pass, and each GPU keeps only its quarter.',
      'ZeRO-3: each GPU stores only a quarter of <code>W_up</code>. It is gathered whole before the forward pass and again before the backward pass, and the gradient is reduce-scattered.',
    ][st.z],
    mode: st => `${ZN[st.z]}, one training step of W_up`,
    sum: '#ts-sum', sumTitle: '#ts-sum-t',
  });
})();

// =================================================================== 4 · memory at scale
(() => {
  const st = { psi: 7.5e9, n: 64 }, CAPB = 80e9;
  seg($('#ms-psi'), [[1.5e9, '1.5B'], [7.5e9, '7.5B'], [70e9, '70B'], [405e9, '405B']], st.psi, v => { st.psi = v; draw(); });
  seg($('#ms-n'), [4, 16, 64, 256, 1024].map(v => [v, String(v)]), st.n, v => { st.n = v; draw(); });
  const SEGC = ['color-mix(in srgb, var(--ink) 72%, var(--panel))', 'color-mix(in srgb, var(--ink) 42%, var(--panel))', 'color-mix(in srgb, var(--ink) 22%, var(--panel))'];
  const NAMES = ['weights', 'gradients', 'Adam state'];
  function draw() {
    const { psi, n } = st, rows = [0, 1, 2, 3].map(z => perW(z, n).map(b => b * psi)), mx = Math.max(sum(rows[0]), CAPB) * 1.02;
    const bars = $('#ms-bars'); bars.innerHTML = '';
    rows.forEach((r, z) => {
      const tot = sum(r), trk = h('div', { class: 'trk stk' });
      r.forEach((v, i) => trk.append(h('i', { class: i === 2 ? 'so' : null, style: `width:${Math.max(.4, v / mx * 100)}%;background:${SEGC[i]}`, title: `${ZN[z]}, ${NAMES[i]}: ${bytes(v)} per GPU` })));
      trk.append(h('b', { class: 'capl', style: `left:${CAPB / mx * 100}%`, title: '80 GB: one GPU' }));
      bars.append(h('div', { class: 'bar-row' }, h('span', {}, ZN[z]), trk, h('span', { class: 'val' }, `${bytes(tot)} ${tot <= CAPB ? '✓ fits' : '✗ too big'}`)));
    });
    const sh = $('#ms-stats'); sh.innerHTML = '';
    [0, 1, 2, 3].forEach(z => sh.append(stat(ZN[z], params(CAPB / sum(perW(z, n))), `${num(sum(perW(z, n)))} bytes per weight per GPU`)));
    const paper = psi === 7.5e9 && n === 64;
    $('#ms-note').innerHTML = (paper ? 'This is the ZeRO paper\'s own example: 7.5B weights on 64 GPUs need 120, 31.4, 16.6 and 1.9 GB per GPU. ' : '')
      + `Plain DP needs 16 bytes per weight on every GPU however many GPUs there are, so adding GPUs never fits a bigger model: with 80 GB the limit is 5B weights. ZeRO-1 and ZeRO-2 shrink towards 4 and 2 bytes per weight as <code>N</code> grows, because the weights (and, under ZeRO-1, the gradients) stay whole on every GPU. Only ZeRO-3 keeps dividing: ${params(psi)} weights on ${n} GPUs leave ${bytes(16 * psi / n)} per GPU.`;
  }
  draw();
})();

// =================================================================== 5 · hiding the communication: one GPU, compute row and network row
(() => {
  const st = { mode: 'z3', c: 1 };
  const MODES = [['dp', 'DP'], ['z12', 'ZeRO-1 / 2'], ['z3', 'ZeRO-3'], ['z3k', 'ZeRO-3, keep weights']];
  seg($('#cm-mode'), MODES, st.mode, v => { st.mode = v; draw(); });
  seg($('#cm-c'), [[.25, '¼'], [.5, '½'], [1, '1'], [2, '2']], st.c, v => { st.c = v; draw(); });
  $('#cm-leg').innerHTML = '<span><i class="f"></i>forward (F)</span><span><i class="b"></i>backward (B)</span><span><i class="ag"></i>AG: all-gather weights</span><span><i class="rs"></i>RS: reduce-scatter gradients</span><span><i class="ar"></i>AR: all-reduce gradients</span><span><i class="hatch"></i>GPU waiting</span><span>number = layer; hover a box to follow its layer</span>';
  /* compute lane: F1..F8 (1 each), B8..B1 (2 each). network lane: one collective at a time, in the order issued.
     ZeRO-3 gathers each layer one layer ahead (when the previous layer starts) and, in the backward pass, again when the layer above starts. */
  function sim(mode, c) {
    const ops = {}, lanes = { c: [], n: [] }, z3 = mode === 'z3' || mode === 'z3k';
    const add = (lane, id, dur, deps, kind, l, lab) => { const o = { lane, id, dur, deps, kind, l, lab: lab || id }; ops[id] = o; lanes[lane].push(o); };
    for (let l = 1; l <= NL; l++) add('c', 'F' + l, 1, z3 ? [['A' + l, 'end']] : [], 'F', l);
    for (let l = NL; l >= 1; l--) add('c', 'B' + l, 2, mode === 'z3' ? [['G' + l, 'end']] : [], 'B', l);
    if (mode === 'dp') for (let l = NL; l >= 1; l--) add('n', 'R' + l, 2 * c, [['B' + l, 'end']], 'AR', l, 'AR' + l);
    else {
      if (z3) for (let l = 1; l <= NL; l++) add('n', 'A' + l, c, l > 1 ? [['F' + (l - 1), 'start']] : [], 'AG', l, 'AG' + l);
      const rs = l => add('n', 'R' + l, c, [['B' + l, 'end']], 'RS', l, 'RS' + l);
      if (mode === 'z3') {
        add('n', 'G' + NL, c, [['F' + NL, 'end']], 'AG', NL, 'AG' + NL);
        for (let l = NL - 1; l >= 1; l--) { add('n', 'G' + l, c, [['B' + (l + 1), 'start']], 'AG', l, 'AG' + l); rs(l + 1); }
        rs(1);
      } else for (let l = NL; l >= 1; l--) rs(l);
      if (mode === 'z12') add('n', 'W', NL * c, [['R1', 'end']], 'AG', 0, 'AG: the new weights, all 8 layers');
    }
    const free = { c: 0, n: 0 }, idx = { c: 0, n: 0 };
    let left = Object.keys(ops).length;
    while (left) {
      let moved = false;
      for (const ln of ['c', 'n']) while (idx[ln] < lanes[ln].length) {
        const o = lanes[ln][idx[ln]];
        if (!o.deps.every(([d]) => ops[d].start != null)) break;
        o.start = Math.max(free[ln], ...o.deps.map(([d, w]) => w === 'start' ? ops[d].start : ops[d].end)); o.end = o.start + o.dur;
        free[ln] = o.end; idx[ln]++; left--; moved = true;
      }
      if (!moved) throw new Error('communication schedule stuck');
    }
    return { lanes, span: Math.max(free.c, free.n) };
  }
  function draw() {
    const { mode, c } = st, r = sim(mode, c), span = r.span, W = 940, L = 112, R = 16, PW = W - L - R, RH = 36, RG = 12, TOP = 8;
    const HH = TOP + 2 * (RH + RG) + 40, S = svgRoot($('#cm-svg'), W, HH), X = t => L + t / span * PW;
    S.append(s('defs', {}, s('pattern', { id: 'cm-hatch', width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, s('rect', { width: 6, height: 6, style: 'fill:var(--empty-f)' }), s('rect', { width: 2, height: 6, style: 'fill:var(--neutral-s)' }))));
    [['GPU compute', 'c'], ['network', 'n']].forEach(([name, ln], i) => {
      const y = TOP + i * (RH + RG);
      txt(S, L - 12, y + RH / 2 + 4.5, name, { anchor: 'end', size: 12.5, weight: 600, sans: 1 });
      S.append(s('rect', { x: L, y, width: PW, height: RH, rx: 3, style: ln === 'c' ? 'fill:url(#cm-hatch)' : 'fill:var(--empty-f)' }));
    });
    const step = [.5, 1, 2, 5, 10].find(k => span / k <= 16), ay = TOP + 2 * (RH + RG) - 2;
    line(S, L, ay, L + PW, ay, 'stroke:var(--axis);stroke-width:1');
    for (let t = 0; t <= span + 1e-9; t += step) { line(S, X(t), ay, X(t), ay + 4, 'stroke:var(--axis)'); txt(S, X(t), ay + 16, String(num(t)), { anchor: 'middle', size: 10, muted: 1 }); }
    txt(S, L + PW, ay + 32, 'time: 1 = one layer\'s forward pass on this GPU', { anchor: 'end', size: 10.5, muted: 1, sans: 1 });
    const FILL = { F: 'color-mix(in srgb, var(--r0) 38%, var(--panel))', B: 'var(--r0)', AG: 'color-mix(in srgb, var(--ink) 12%, var(--panel))', RS: 'color-mix(in srgb, var(--ink) 38%, var(--panel))', AR: 'var(--ink)' };
    const INK = { F: 'var(--ink)', B: 'var(--rt0)', AG: 'var(--ink)', RS: 'var(--ink)', AR: 'var(--panel)' };
    const NAME = { F: 'forward', B: 'backward', AG: 'all-gather of the weights', RS: 'reduce-scatter of the gradients', AR: 'all-reduce of the gradients' };
    const bx = s('g'); S.append(bx);
    ['c', 'n'].forEach((ln, i) => r.lanes[ln].forEach(o => {
      const x0 = X(o.start) + .6, w = Math.max(1, X(o.end) - X(o.start) - 1.2), y = TOP + i * (RH + RG) + 2, hh = RH - 4;
      const gg = s('g', { class: 'tl-box', 'data-l': o.l });
      gg.append(s('rect', { x: x0, y, width: w, height: hh, rx: 3, style: `fill:${FILL[o.kind]};stroke:${o.lane === 'c' ? 'var(--r0)' : 'var(--ink)'};stroke-width:1` }));
      const lab = o.lab.length > 6 && w < o.lab.length * 6.6 + 6 ? 'AG all' : o.lab;
      if (w >= lab.length * 6.6 + 4) txt(gg, x0 + w / 2, y + hh / 2 + 4, lab, { anchor: 'middle', size: 10.5, weight: 600, fill: INK[o.kind] });
      gg.append(s('title', {}, `${o.l ? `layer ${o.l}` : 'all layers'}: ${NAME[o.kind]}, t = ${num(o.start)} to ${num(o.end)}`));
      bx.append(gg);
    }));
    const boxes = () => [...S.querySelectorAll('.tl-box')];
    S.addEventListener('pointerover', e => { const gEl = e.target.closest && e.target.closest('.tl-box'); if (!gEl) return; const l = gEl.dataset.l; boxes().forEach(b => b.style.opacity = b.dataset.l === l ? 1 : .22); });
    S.addEventListener('pointerleave', () => boxes().forEach(b => b.style.opacity = ''));

    const exp = span - 3 * NL, sh = $('#cm-stats'); sh.innerHTML = '';
    sh.append(stat('Step time', num(span), 'compute alone: 24 (8 forward + 8 backward of 2)'));
    sh.append(stat('GPU waiting on the network', num(exp), `${Math.round(100 * exp / span)}% of the step`));
    sh.append(stat('Numbers sent per GPU', { dp: '1.5 Ψ', z12: '1.5 Ψ', z3: '2.25 Ψ', z3k: '1.5 Ψ' }[mode],
      { dp: 'all-reduce of every gradient: 2 × ¾ Ψ', z12: 'reduce-scatter ¾ Ψ + all-gather ¾ Ψ', z3: '2 all-gathers + 1 reduce-scatter: 3 × ¾ Ψ', z3k: '1 all-gather + 1 reduce-scatter' }[mode]));
    sh.append(stat('Weights in memory at the peak', { dp: '8 of 8 layers', z12: '8 of 8 layers', z3: '≈ 3.5 of 8', z3k: '8 of 8 layers' }[mode],
      { dp: 'a full copy, always', z12: 'a full copy, always', z3: 'its quarter of all 8, plus the layer running and the next', z3k: 'all gathered by the end of the forward pass' }[mode]));
    $('#cm-note').innerHTML = {
      dp: `Each layer's gradients are all-reduced as soon as the backward pass has made them, while the GPU moves on to the layer below. Only the last one, for layer 1, has nothing left to hide behind. ${c < 1 ? 'With a fast network almost all of it is hidden.' : c === 1 ? 'At c = 1 an all-reduce, twice the size of a gather, takes exactly as long as a layer\'s backward pass, so the network just keeps up.' : 'At c = 2 the all-reduces take longer than the backward passes and queue up behind each other: the GPU finishes early and waits.'}`,
      z12: 'The reduce-scatters hide behind the backward pass like DP\'s all-reduces, and each is half the size. The all-gather of the new weights has to wait for the optimizer step, so here it sits at the end, exposed. Frameworks can hide it as well, by gathering each layer during the next step\'s forward pass, just before it is needed.',
      z3: `Every layer is gathered twice: before its forward pass (prefetched while the previous layer runs) and before its backward pass. In this simple schedule the first gather and the turn from forward to backward are exposed. ${c < 1 ? 'With a fast network almost everything else is hidden.' : c === 1 ? 'At c = 1 a gather plus a reduce-scatter take exactly as long as a layer\'s backward pass, so the network just keeps up.' : 'At c = 2 the network, carrying 1.5 times DP\'s traffic, becomes the bottleneck: each layer\'s backward pass waits for its gather.'}`,
      z3k: 'The weights gathered for the forward pass stay until the backward pass has used them, so the second all-gather disappears. The traffic is the same as DP\'s, but during the step the weights take as much memory as in DP. Llama 3\'s FSDP setup made this choice: it sharded the optimizer states and gradients, and did not reshard the weights after the forward pass.',
    }[mode];
  }
  draw();
})();

// =================================================================== 6 · ZeRO-3 or TP
(() => {
  const dpN = 2 * .75 * LW, z3N = 3 * .75 * LW, tpOf = t => 4 * 1.5 * t * D;
  function draw() {
    const T_ = +$('#vt-t').value, tp = tpOf(T_);
    const rows = [
      ['Weights stored', '3.1M: the whole layer', '786K: a quarter of each matrix, by columns; the whole layer while it runs', '786K: a quarter of each matrix, by columns or rows'],
      ['Gradients and Adam state', 'whole', 'a quarter', 'a quarter'],
      ['Tokens it computes', `${fmt(T_ / 4)}: its own sequences, whole matrices`, `${fmt(T_ / 4)}: its own sequences, whole matrices`, `all ${fmt(T_)}, with quarter-width matrices`],
      ['What it sends', 'dW: 1 all-reduce', 'W: 2 all-gathers; dW: 1 reduce-scatter', 'activations: 4 all-reduces of T × 512'],
      ['Numbers sent', compact(dpN), compact(z3N), `${compact(tp)} (4 × 1.5 × T × 512)`],
      ['Grows with', 'the model', 'the model', 'the tokens'],
      ['Hidden behind compute?', 'yes, during the backward pass', 'mostly: gather the next layer while this one runs', 'hardly: each all-reduce result is needed straight away'],
    ];
    $('#vt-tbl').innerHTML = '<tr><th>Per GPU, one layer, one step</th><th>DP</th><th>ZeRO-3</th><th>TP 4</th></tr>' + rows.map(([a, b, c, d]) => `<tr><td>${a}</td><td>${b}</td><td>${c}</td><td>${d}</td></tr>`).join('');
    const vals = [['DP', dpN, 'all-reduce of dW'], ['ZeRO-3', z3N, '2 all-gathers of W + reduce-scatter of dW'], ['TP 4', tp, '4 all-reduces of T × 512']], mx = Math.max(...vals.map(v => v[1]));
    const bars = $('#vt-bars'); bars.innerHTML = '';
    vals.forEach(([l, v, sub]) => bars.append(h('div', { class: 'bar-row' }, h('span', { title: sub }, l), h('div', { class: 'trk' }, h('i', { style: `width:${Math.max(.6, v / mx * 100)}%;background:var(--blue)` })), h('span', { class: 'val' }, `${compact(v)} numbers`))));
    const least = vals.reduce((a, b) => b[1] < a[1] ? b : a)[0];
    $('#vt-note').innerHTML = `TP sends less than ZeRO-3 below ${fmt(z3N / (6 * D))} tokens per step, and less than DP below ${fmt(dpN / (6 * D))}. With ${fmt(T_)} tokens, <b>${least}</b> sends the least. Training batches are usually far larger than this page's 1,024 tokens. That is one reason TP is kept inside a server, where its all-reduces are cheap, while data parallel copies span servers.`;
  }
  $('#vt-t').onchange = draw; draw();
})();

MXB.chrome();
})();
