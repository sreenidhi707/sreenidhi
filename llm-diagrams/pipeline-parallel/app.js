/* Pipeline parallel explainer: figures. Plain script, uses window.MX (mx.js), window.MXB (blocks.js) from ../sharding-kit/
   and window.PPS (sched.js). Model: 8 layers of the part 1 layer (d = 512, 8 heads of 64, FFN 2048) plus an embedding and
   an LM head for a vocabulary of 8,192; 4 GPUs with 2 layers each. */
(() => {
'use strict';
const { s, h, txt, line, mat, stack, cuts, contract, arrow, pill, seg, GPU } = MX;
const $ = q => document.querySelector(q);
const P = 4, NL = 8, D = 512, F = 2048, V = 8192, T = 8, SUB = MXB.SUB;
const LW = 4 * D * D + 2 * D * F, EW = V * D;           // 3,145,728 weights per layer; 4,194,304 in E (and in W_head)
const SLOW = 1 + EW / (2 * LW);                          // GPU 3's stage with the LM head: 1.67 × the others
const fmt = v => Math.round(v).toLocaleString('en-US');
const compact = v => v >= 1e9 ? +(v / 1e9).toFixed(v >= 1e10 ? 0 : 1) + 'G' : v >= 1e6 ? +(v / 1e6).toFixed(v >= 1e8 ? 0 : 1) + 'M' : v >= 1e3 ? +(v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + 'K' : String(Math.round(v));
const num = v => +v.toFixed(2);
const svgRoot = (host, w, hh) => { const el = s('svg', { viewBox: `0 0 ${w} ${hh}`, role: 'img' }); host.innerHTML = ''; host.append(el); return el; };
const chip = g => `<i style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${GPU(g)};vertical-align:-1px;margin-right:4px"></i>`;
const stat = (k, v, sub) => h('div', { class: 'stat' }, h('div', { class: 'k', html: k }), h('div', { class: 'v', html: v }), sub ? h('div', { class: 's', html: sub }) : null);
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const show = (sel, on) => $(sel).classList.toggle('hide', !on);

// =================================================================== 1 · what PP cuts: the 48 matrices of the 8 layers
(() => {
  const host = $('#pm-svg'), cards = $('#pm-gpus'), note = $('#pm-note');
  const MODES = [['one', '1 GPU'], ['tp', 'TP 4'], ['pp', 'PP 4'], ['ppi', 'PP 4, interleaved'], ['tpp', 'TP 2 × PP 2']];
  const SHAPE = { Q: [D, D], K: [D, D], V: [D, D], O: [D, D], up: [D, F], down: [F, D] };
  const AXIS = { Q: 'col', K: 'col', V: 'col', O: 'row', up: 'col', down: 'row' };
  const NAME = { Q: 'W_Q', K: 'W_K', V: 'W_V', O: 'W_O', up: 'W_up', down: 'W_down' };
  let mode = 'pp', focus = -1, hov = null;
  const tpN = () => mode === 'tp' ? 4 : mode === 'tpp' ? 2 : 1;
  // owner of block (r, c) of weight w in layer L (0-based). Blocks: Q, K, V, O 4×4; up 4×16; down 16×4
  function own(L, w, r, c) {
    if (mode === 'one') return 'n';
    if (mode === 'pp') return L >> 1;
    if (mode === 'ppi') return L % 4;
    const i = AXIS[w] === 'col' ? (w === 'up' ? c >> 2 : c) : (w === 'down' ? r >> 2 : r);   // 0..3 across the cut axis
    return mode === 'tp' ? i : (L < 4 ? 0 : 2) + (i >> 1);
  }
  const layersOf = g => [...Array(NL).keys()].filter(L => mode === 'pp' ? L >> 1 === g : mode === 'ppi' ? L % 4 === g : mode === 'tpp' ? (L < 4) === (g < 2) : true);
  const range = ls => ls.length === 2 && ls[1] === ls[0] + 1 ? `layers ${ls[0] + 1}–${ls[1] + 1}` : ls.length === 4 && ls[3] === ls[0] + 3 ? `layers ${ls[0] + 1}–${ls[3] + 1}` : ls.length === NL ? 'all 8 layers' : 'layers ' + ls.map(L => L + 1).join(' and ');
  seg($('#pm-mode'), MODES, mode, v => { mode = v; focus = -1; hov = null; drawCards(); paint(); });

  function paint() { drawSvg(); drawNote(); [...cards.children].forEach((c, g) => { c.style.borderColor = focus === g ? GPU(g) : ''; }); }
  function drawSvg() {
    const S = svgRoot(host, 940, 262), X0 = 116, PITCH = 102, dimF = (L, w) => (r, c) => focus >= 0 && own(L, w, r, c) !== focus;
    txt(S, 104, 80, 'W_Q W_K W_V W_O', { anchor: 'end', size: 9.5, muted: 1 }); txt(S, 104, 112, 'W_up', { anchor: 'end', size: 10.5, muted: 1 });
    txt(S, 104, 174, 'W_down', { anchor: 'end', size: 10.5, muted: 1 });
    txt(S, 104, 196, '[in × out]', { anchor: 'end', size: 9, muted: 1, sans: 1 });
    const n = tpN();
    for (let L = 0; L < NL; L++) {
      const x = X0 + L * PITCH;
      txt(S, x, 44, 'Layer ' + (L + 1), { weight: 700, size: 12.5, sans: 1 });
      ['Q', 'K', 'V', 'O'].forEach((w, j) => {
        const m = mat(S, { x: x + j * 24, y: 66, w: 20, h: 20, rows: 4, cols: 4, gap: .8, tag: `${L}|${w}`, fill: (r, c) => own(L, w, r, c), dim: dimF(L, w), dimOp: .12, stroke: .8 });
        txt(S, m.cx, 60, w, { anchor: 'middle', size: 8.5, muted: 1 });
        if (n > 1) cuts(S, m, AXIS[w], n, { ext: 3, w: 1.3 });
        if (hov && hov[0] === L && hov[1] === w) MX.outline(S, m, 0, 0, 3, 3, { w: 1.8, color: 'var(--accent)' });
      });
      const up = mat(S, { x, y: 98, w: 80, h: 20, rows: 4, cols: 16, gap: .8, tag: `${L}|up`, fill: (r, c) => own(L, 'up', r, c), dim: dimF(L, 'up'), dimOp: .12, stroke: .8 });
      const dn = mat(S, { x, y: 130, w: 20, h: 80, rows: 16, cols: 4, gap: .8, tag: `${L}|down`, fill: (r, c) => own(L, 'down', r, c), dim: dimF(L, 'down'), dimOp: .12, stroke: .8 });
      if (n > 1) { cuts(S, up, 'col', n, { ext: 3, w: 1.3 }); cuts(S, dn, 'row', n, { ext: 3, w: 1.3 }); }
      if (hov && hov[0] === L && hov[1] === 'up') MX.outline(S, up, 0, 0, 3, 15, { w: 1.8, color: 'var(--accent)' });
      if (hov && hov[0] === L && hov[1] === 'down') MX.outline(S, dn, 0, 0, 15, 3, { w: 1.8, color: 'var(--accent)' });
    }
    // cuts between layers
    const between = mode === 'pp' ? [2, 4, 6] : mode === 'ppi' ? [1, 2, 3, 4, 5, 6, 7] : mode === 'tpp' ? [4] : [];
    between.forEach(b => {
      const xb = X0 + b * PITCH - 5;
      line(S, xb, 30, xb, 218, 'stroke:var(--ink);stroke-width:2.4;stroke-dasharray:6 4');
      txt(S, xb, 24, '✂', { anchor: 'middle', size: 13 });
    });
    // who holds what, under the columns
    const brk = (L0, L1, label, g, y = 232) => {
      const x0 = X0 + L0 * PITCH, x1 = X0 + L1 * PITCH + 92;
      S.append(s('path', { d: `M${x0} ${y - 7} v7 H${x1} v-7`, style: 'fill:none;stroke:var(--muted);stroke-width:1.4' }));
      const cx = (x0 + x1) / 2;
      if (g != null) S.append(s('rect', { x: cx - label.length * 3.3 - 15, y: y + 9, width: 10, height: 10, rx: 2.5, style: `fill:${GPU(g)}` }));
      txt(S, cx + (g != null ? 6 : 0), y + 18, label, { anchor: 'middle', size: 11.5, weight: 600 });
    };
    if (mode === 'one') brk(0, 7, 'one GPU holds every matrix');
    if (mode === 'tp') brk(0, 7, 'every GPU holds a quarter of every matrix, in every layer');
    if (mode === 'pp') for (let g = 0; g < P; g++) brk(2 * g, 2 * g + 1, `GPU ${g}`, g);
    if (mode === 'ppi') for (let L = 0; L < NL; L++) brk(L, L, `GPU ${L % 4}`, L % 4);
    if (mode === 'tpp') { brk(0, 3, 'GPUs 0 and 1: half of each matrix'); brk(4, 7, 'GPUs 2 and 3: half of each matrix'); }
  }

  // what one GPU holds, and whom it talks to
  function holds(g) {
    let wts = 0;
    for (let L = 0; L < NL; L++) for (const w of Object.keys(SHAPE)) {
      const [rr, cc] = w === 'up' ? [4, 16] : w === 'down' ? [16, 4] : [4, 4];
      let k = 0; for (let r = 0; r < rr; r++) for (let c = 0; c < cc; c++) if (own(L, w, r, c) === g || own(L, w, r, c) === 'n') k++;
      wts += k / (rr * cc) * SHAPE[w][0] * SHAPE[w][1];
    }
    const voc = mode === 'one' ? 2 * EW : mode === 'tp' ? EW / 2 : mode === 'tpp' ? EW / 2 : (g === 0 || g === P - 1) ? EW : 0;
    return { wts, voc };
  }
  function drawCards() {
    cards.innerHTML = '';
    for (let g = 0; g < P; g++) {
      const off = mode === 'one' && g > 0, hd = holds(g), ls = layersOf(g), n = tpN();
      const ranks = off ? 'not used' : mode === 'one' ? 'all 8 layers, whole' : mode === 'tp' ? 'a quarter of every matrix, all 8 layers' : mode === 'tpp' ? `${range(ls)}, half of each matrix` : `${range(ls)}, whole`;
      const kv = mode === 'one' ? 'all 8 layers × 8 heads' : mode === 'tp' ? '8 layers × 2 heads' : mode === 'tpp' ? '4 layers × 4 heads' : `${ls.length} layers × 8 heads`;
      const talk = off ? '' : mode === 'one' ? 'Talks to nobody.'
        : mode === 'tp' ? 'Per forward pass: <b>16 all-reduces</b> of T × 512 with all 3 others.'
        : mode === 'pp' ? (g < P - 1 ? `Per forward pass: <b>1 send</b> of T × 512 to GPU ${g + 1}.` : 'Per forward pass: receives 1 from GPU 2; sends nothing on.')
        : mode === 'ppi' ? (g < P - 1 ? `Per forward pass: <b>2 sends</b> of T × 512, both to GPU ${g + 1}.` : 'Per forward pass: <b>1 send</b> of T × 512, back round to GPU 0.')
        : `Per forward pass: <b>8 all-reduces</b> of T × 512 with GPU ${g ^ 1}${g < 2 ? `, then <b>1 send</b> to GPU ${g + 2}` : ''}.`;
      const bar = (label, frac, val) => `<div class="m"><span>${label}</span><div class="trk"><i style="width:${Math.min(100, frac * 100)}%;background:${off ? 'var(--neutral-s)' : mode === 'one' ? 'var(--neutral-s)' : GPU(g)}"></i></div><em>${val}</em></div>`;
      const card = h('div', { class: 'gpu' + (off ? ' off' : ''), html:
        `<div class="gh"><span>${chip(g)}GPU ${g}</span><span>${off ? '' : compact(hd.wts + hd.voc)}</span></div><div class="ranks">${ranks}</div>` +
        (off ? '' : bar('layers', hd.wts / (NL * LW), compact(hd.wts)) + bar('E + head', hd.voc / (2 * EW), hd.voc ? compact(hd.voc) : '0') + `<div class="ranks" style="margin:6px 0 0">KV cache: ${kv}</div><div class="talk">${talk}</div>`) });
      if (!off && mode !== 'one') { card.onmouseenter = () => { focus = g; hov = null; paint(); }; card.onmouseleave = () => { focus = -1; paint(); }; }
      cards.append(card);
    }
  }
  function drawNote() {
    const base = {
      one: 'One GPU holds all 48 matrices of the 8 layers, 25.2M numbers, plus the embedding and the LM head (4.2M each). This is the baseline that both cuts divide by 4.',
      tp: 'TP cuts <b>inside</b> every matrix: W_Q, W_K, W_V and W_up by columns, W_O and W_down by rows, as in part 1. Every GPU works on every layer, so after each row cut the 4 partial sums must be added: <b>2 all-reduces per layer, 16 per forward pass</b>. The embedding and LM head are usually split by vocabulary.',
      pp: 'PP cuts <b>between</b> layers: GPU <em>g</em> holds layers 2<em>g</em>+1 and 2<em>g</em>+2, every matrix whole. The only thing that crosses a cut is the residual stream <code>x</code> (<code>T × 512</code>), sent once to the next GPU: <b>3 point-to-point sends per forward pass</b>. The embedding goes with the first stage and the LM head with the last, so GPUs 0 and 3 hold more.',
      ppi: 'Interleaved: GPU <em>g</em> holds layers <em>g</em>+1 and <em>g</em>+5, two chunks of one layer each. A micro-batch goes round the 4 GPUs twice, so a forward pass needs <b>7 sends</b> instead of 3. In return the pipeline fills twice as fast (section 4).',
      tpp: 'Both at once: layers 1–4 on GPUs 0 and 1, cut by TP 2 inside every matrix; layers 5–8 on GPUs 2 and 3. Each GPU all-reduces with <b>one</b> partner, 8 times, and one send of <code>T × 512</code> crosses between the pairs. This is the usual layout for large models: TP inside a server, PP across servers.',
    }[mode];
    let extra = '';
    if (hov) {
      const [L, w] = hov, [a, b] = SHAPE[w], n = tpN(), ax = AXIS[w], sz = (ax === 'col' ? b : a) / n;
      const who = mode === 'one' ? 'GPU 0 holds all of it.' : n === 1 ? `${chip(own(L, w, 0, 0))}GPU ${own(L, w, 0, 0)} holds all of it.`
        : [...Array(n).keys()].map(i => { const g = mode === 'tp' ? i : (L < 4 ? 0 : 2) + i; return `${chip(g)}GPU ${g}: ${ax === 'col' ? 'columns' : 'rows'} ${i * sz}–${(i + 1) * sz - 1}, <code>${ax === 'col' ? `${a} × ${sz}` : `${sz} × ${b}`}</code>`; }).join('; ') + '.';
      extra = `<p><b>${NAME[w]} of layer ${L + 1}</b>, <code>${a} × ${b}</code>: ${who}</p>`;
    }
    note.innerHTML = `<p>${base}</p>${extra}`;
  }
  host.addEventListener('pointermove', e => {
    const d = e.target.dataset; if (!d || !d.m) return;
    const [L, w] = d.m.split('|'), g = own(+L, w, +d.r, +d.c), nh = [+L, w];
    const nf = g === 'n' ? -1 : g;
    if (nf !== focus || !hov || hov[0] !== nh[0] || hov[1] !== nh[1]) { focus = nf; hov = nh; paint(); }
  });
  host.addEventListener('pointerleave', () => { focus = -1; hov = null; paint(); });
  drawCards(); paint();
})();

// =================================================================== 2 · the whole model on one canvas
(() => {
  const S2 = .15625, TR = MXB.TR, TH = T * TR, w5 = D * S2, w15 = 3 * D * S2, wf = F * S2, WH_W = 300;
  const XIN = 260, UP = 470, DOWN = 150, CORR = 150, by = g => 30 + UP + g * (UP + DOWN + CORR);
  const ORDER = ['embed', 'l1', 'l2', 'p01', 'l3', 'l4', 'p12', 'l5', 'l6', 'p23', 'l7', 'l8', 'head'];
  const gOf = id => id[0] === 'l' ? (+id.slice(1) - 1) >> 1 : id[0] === 'p' ? +id[1] : id === 'embed' ? 0 : P - 1;
  const ACT = id => id[0] === 'p' ? [+id[1], +id[2]] : [gOf(id)];
  const nOf = id => ORDER.indexOf(id) + 1;
  const st = { pp: 1, sel: null };

  // one whole layer as a chain of products; inp = its input x (T × 512). Returns the output x.
  function layer(lg, L, inp, x, b, n, f) {
    const id = 'l' + n, M = (xx, y, w, hh, rows, cols) => mat(lg, { x: xx, y, w, h: hh, rows, cols, fill: () => f, id });
    const top = hh => b - 12 - hh;
    txt(lg, x, b - 380, `Layer ${n}`, { size: 16, weight: 700, sans: 1 });
    const wq = M(x, top(w5), w15, w5, 4, 12), q = M(x, b, w15, TH, T, 12);
    contract(lg, inp, [wq], '512');
    ['Q', 'K', 'V'].forEach((nm, i) => txt(lg, x + (i + .5) * w15 / 3, b - 4, nm, { anchor: 'middle', size: 9, muted: 1 }));
    L.above(wq, 'W_Q | W_K | W_V', '512 × 1536'); L.below(q, 'Q | K | V', 'T × 1536');
    const core = stack(lg, { x: q.r + 50, y: b, w: TH, h: TH, rows: T, cols: T, order: [0, 1, 2, 3, 4, 5, 6, 7], sheet: () => f, fill: (k, r, c) => c > r ? 'e' : f, off: 4, id });
    arrow(lg, [[q.r + 4, q.cy], [core.x - 6, q.cy]]);
    L.below(core, 'attention, 8 heads', 'softmax(Q·Kᵀ/8)·V');
    const A = M(core.right + 50, b, w5, TH, T, 4);
    arrow(lg, [[core.right + 4, A.cy], [A.x - 6, A.cy]]);
    L.below(A, 'A', 'T × 512');
    const wo = M(A.r + 30, top(w5), w5, w5, 4, 4), o = M(wo.x, b, w5, TH, T, 4);
    contract(lg, A, [wo], '512'); L.above(wo, 'W_O', '512 × 512'); L.below(o, 'h = x + A·W_O', 'T × 512');
    const wu = M(o.r + 30, top(w5), wf, w5, 4, 16), hd = M(wu.x, b, wf, TH, T, 16);
    contract(lg, o, [wu], '512'); L.above(wu, 'W_up', '512 × 2048'); L.below(hd, 'H = GELU(ĥ · W_up)', 'T × 2048');
    const wd = M(hd.r + 30, top(wf), w5, wf, 16, 4), y = M(wd.x, b, w5, TH, T, 4);
    contract(lg, hd, [wd], '2048'); L.above(wd, 'W_down', '2048 × 512'); L.below(y, `x${SUB[n]}`, 'T × 512');
    return y;
  }

  MXB.stepCanvas({
    p: 'pc', order: ORDER, st, fitLabel: 'Whole model', interval: 4200,
    lab: ['Matrix products', 'Which dimension is cut', 'The GPU holds', 'Working', 'Communication'],
    controls: [{ key: 'pp', label: 'Sharding', opts: [[0, '1 GPU'], [1, 'PP 4']], refit: 1 }],
    legend: [0, 1, 2, 3].map(g => `<span><i style="background:${GPU(g)}"></i>GPU ${g}</span>`).join('') + '<span><i style="background:var(--neutral-f);border:1px solid var(--neutral-s)"></i>one GPU (1 GPU view)</span><span><i style="background:var(--empty-f);border:1px solid var(--neutral-s)"></i>masked</span><span><i class="k"></i>summed dimension</span><span><i class="pill"></i>communication</span>',
    draw(fg, st) {
      const pp = st.pp, act = st.sel ? ACT(st.sel) : null, idle = g => pp && act && !act.includes(g), out = [], xins = [], mid = [];
      let WW = 0;
      for (let g = 0; g < P; g++) {
        const b = by(g), f = pp ? g : 'n', lg = s('g', { style: idle(g) ? 'opacity:.22' : null }); fg.append(lg);
        const L = MXB.ctx(lg, { tp: 0, T });
        lg.append(s('circle', { cx: 46, cy: b + 64, r: 12, style: `fill:${pp ? GPU(g) : 'var(--neutral-s)'}` }));
        txt(lg, 28, b + 104, pp ? 'GPU ' + g : 'GPU 0', { size: 22, weight: 700, sans: 1 });
        txt(lg, 28, b + 126, `layers ${2 * g + 1}, ${2 * g + 2}`, { size: 13, muted: 1, sans: 1 });
        if (idle(g)) txt(fg, 116, b + 104, 'idle', { size: 18, weight: 700, sans: 1, fill: 'var(--muted)' });
        let xin;
        if (g === 0) {
          const ids = mat(lg, { x: XIN - 46, y: b, w: 12, h: TH, rows: T, cols: 1, fill: () => 'n', id: 'embed' });
          for (let r = 0; r < T; r++) txt(lg, ids.x - 6, ids.cell(r, 0).y + 8, 't' + r, { anchor: 'end', size: 9, muted: 1 });
          const E = mat(lg, { x: XIN, y: b - 12 - 150, w: w5, h: 150, rows: 8, cols: 4, fill: () => f, id: 'embed' });
          L.above(E, 'E (embedding)', '8,192 × 512', 'not to scale', 0, null);
          xin = mat(lg, { x: XIN, y: b, w: w5, h: TH, rows: T, cols: 4, fill: () => f, id: 'embed' });
          arrow(lg, [[ids.r + 3, ids.cy], [xin.x - 5, ids.cy]], { head: false, dash: 1 });
          L.below(ids, 'ids', 'T'); L.below(xin, 'x₀ = E[ids]', 'T × 512');
        } else {
          xin = mat(lg, { x: XIN, y: b, w: w5, h: TH, rows: T, cols: 4, fill: () => f, id: 'l' + (2 * g + 1) });
          L.below(xin, pp ? `x${SUB[2 * g]} from GPU ${g - 1}` : `x${SUB[2 * g]}`, pp ? 'T × 512, received' : 'T × 512, already here');
        }
        xins.push(xin);
        const y1 = layer(lg, L, xin, xin.r + 64, b, 2 * g + 1, f), y2 = layer(lg, L, y1, y1.r + 64, b, 2 * g + 2, f);
        mid.push(y1); out.push(y2);
        if (g === P - 1) {
          const wh = mat(lg, { x: y2.r + 50, y: b - 12 - w5, w: WH_W, h: w5, rows: 4, cols: 15, fill: () => f, id: 'head' });
          const lo = mat(lg, { x: wh.x, y: b, w: WH_W, h: TH, rows: T, cols: 15, fill: () => f, id: 'head' });
          contract(lg, y2, [wh], '512');
          L.above(wh, 'W_head (LM head)', '512 × 8,192, not to scale'); L.below(lo, 'logits = RMSNorm(x₈) · W_head', 'T × 8,192');
          const nx = mat(lg, { x: lo.r + 54, y: b, w: 12, h: TH, rows: T, cols: 1, fill: () => 'n', id: 'head' });
          arrow(lg, [[lo.r + 4, lo.cy], [nx.x - 6, lo.cy]]);
          L.below(nx, 'next', 'token ids');
          txt(lg, nx.r + 10, nx.cy + 4, pp ? '→ back to GPU 0 (decode)' : '→ next decode step', { size: 11, muted: 1, sans: 1 });
          WW = nx.r + 200;
        }
      }
      // the hand-offs: wrap from the end of one row to the start of the next, like a line of text
      const XR = out[0].r + 70, PX = XR - 360, yc = g => by(g) + DOWN + 106;
      for (let g = 0; g < P - 1; g++) {
        const nxt = xins[g + 1], live = !act || act.includes(g) || !pp;
        arrow(fg, [[out[g].r + 4, out[g].cy], [XR, out[g].cy], [XR, yc(g)], [20, yc(g)], [20, nxt.cy], [nxt.x - 6, nxt.cy]], pp ? { ink: 1, w: 2.2, op: live ? 1 : .25 } : { dash: 1, w: 1.8 });
        pill(fg, PX, yc(g), pp ? [`SEND  GPU ${g} → GPU ${g + 1}`, `x${SUB[2 * g + 2]}: T × 512, point-to-point`] : ['NO SEND', `x${SUB[2 * g + 2]} stays in GPU 0's memory`], { id: 'p' + g + (g + 1), fill: pp ? 'var(--ink)' : 'var(--muted)', op: live ? 1 : .3 });
      }
      // rows in flight on a send step: one dot per token
      if (pp && st.sel && st.sel[0] === 'p' && !reduced()) {
        const g = +st.sel[1], o = out[g], nxt = xins[g + 1];
        for (let i = 0; i < T; i++) {
          const ry = o.cell(i, 0).y + 5, ny = nxt.cell(i, 0).y + 5;
          fg.append(s('circle', { r: 4.5, style: `fill:${GPU(g)};stroke:var(--panel);stroke-width:1.5` },
            s('animateMotion', { dur: '3.2s', begin: `${(i * .12).toFixed(2)}s`, repeatCount: 'indefinite', path: `M${o.r + 3} ${ry} H${XR - 8 + i} V${yc(g) - 4 + i} H${24 + i} V${ny} H${nxt.x - 4}` })));
        }
      }
      const y0 = g => by(g) - UP, y1 = g => by(g) + DOWN, boxes = {}, focus = {};
      boxes.embed = [10, xins[0].r + 22, by(0) - 262, y1(0)];
      for (let g = 0; g < P; g++) {
        boxes['l' + (2 * g + 1)] = [g ? 10 : xins[0].r + 30, mid[g].r + 22, y0(g), y1(g)];
        boxes['l' + (2 * g + 2)] = [mid[g].r + 30, g < P - 1 ? XR + 40 : out[g].r + 30, y0(g), y1(g)];
        if (g < P - 1) { boxes[`p${g}${g + 1}`] = [XR - 720, XR + 40, y1(g) + 14, y0(g + 1) - 14]; focus[`p${g}${g + 1}`] = [XR - 860, XR + 60, by(g) - 60, y0(g + 1) + 30]; }
      }
      boxes.head = [out[P - 1].r + 38, WW - 20, by(P - 1) - 262, y1(P - 1)];
      return { boxes, focus, WW, WH: y1(P - 1) + 30 };
    },
    titles: st => {
      const pp = st.pp, o = {};
      ORDER.forEach(id => {
        const g = gOf(id), n = nOf(id);
        if (id === 'embed') o[id] = [`${n}  Embedding`, 'T rows of E'];
        else if (id === 'head') o[id] = [`${n}  LM head`, pp ? 'GPU 3: logits for the next token' : 'logits for the next token'];
        else if (id[0] === 'p') o[id] = pp ? [`${n}  Send to GPU ${g + 1}`, 'T × 512, point-to-point'] : [`${n}  Next layers`, 'same GPU: nothing is sent'];
        else { const L = +id.slice(1); o[id] = pp ? [`${n}  GPU ${g}: layer ${L}`, L % 2 ? 'every matrix whole, nothing cut' : (g < P - 1 ? 'then hand x on' : 'then the LM head')] : [`${n}  Layer ${L}`, 'the one GPU, in turn']; }
      });
      return o;
    },
    info: st => {
      const pp = st.pp, o = {}, prod = 'x̂[T×512] · W_Q|W_K|W_V[512×1536]; per head: softmax(Q_h·K_hᵀ/8) · V_h; A[T×512] · W_O[512×512]; ĥ[T×512] · W_up[512×2048], GELU; H[T×2048] · W_down[2048×512]';
      const others = g => [0, 1, 2, 3].filter(k => k !== g).join(', ');
      ORDER.forEach(id => {
        const g = gOf(id), n = nOf(id);
        if (id === 'embed') o[id] = [`${n} · Embedding`, 'x₀[t] = E[ids[t]]: one row of E per token, the same as one-hot(ids)[T×8192] · E[8192×512]', pp ? 'E goes with the first stage' : 'Nothing', 'E [8192×512] = 4.2M numbers', pp ? 'GPU 0; GPUs 1, 2, 3 idle' : 'GPU 0', 'None: the token ids come from the scheduler'];
        else if (id === 'head') o[id] = [`${n} · LM head`, 'RMSNorm(x₈)[T×512] · W_head[512×8192] = logits[T×8192]; pick the next tokens', pp ? 'W_head goes with the last stage' : 'Nothing', 'W_head [512×8192] = 4.2M numbers', pp ? 'GPU 3; GPUs 0, 1, 2 idle' : 'GPU 0', pp ? 'In decode, the T new token ids go back to GPU 0: T numbers' : 'None'];
        else if (id[0] === 'p') o[id] = [`${n} · ${pp ? `Send to GPU ${g + 1}` : 'Next layers'}`, 'None: a copy', pp ? `The cut between layer ${2 * g + 2} and layer ${2 * g + 3}` : 'Nothing', `x${SUB[2 * g + 2]} [T×512], the residual stream; nothing else`,
          pp ? `the link from GPU ${g} to GPU ${g + 1}` : '—', pp ? `<b>Point-to-point</b>: GPU ${g} sends T × 512 numbers to GPU ${g + 1}, 1 KB per token in bf16` : 'None: it is already in memory'];
        else { const L = +id.slice(1); o[id] = [`${n} · ${pp ? `GPU ${g}: layer` : 'Layer'} ${L}`, prod,
          pp ? '<b>Layers</b>: 8 → 4 × 2. Nothing inside a layer is cut: every matrix and every head is whole.' : 'Nothing',
          pp ? `layers ${2 * g + 1}, ${2 * g + 2}: 6.3M numbers${g === 0 ? ' (+ E, 4.2M)' : g === P - 1 ? ' (+ W_head, 4.2M)' : ''}; their KV cache, all 8 heads` : 'all 8 layers: 25.2M numbers, + E and W_head',
          pp ? `GPU ${g} only; GPUs ${others(g)} idle` : 'GPU 0', 'None']; }
      });
      return o;
    },
    cap: (st, id) => {
      const pp = st.pp, g = gOf(id);
      if (id[0] === 'l') {
        const L = +id.slice(1);
        if (!pp) return `The one GPU runs layer ${L}. The picture is the same as under PP; only the colour (who holds it) differs.`;
        return L % 2
          ? `GPU ${g} runs layer ${L} exactly as a single GPU would: every product is whole, so every number it makes is finished. Its input is <code>x${SUB[L - 1]}</code>${g ? `, received from GPU ${g - 1}` : ''}. Meanwhile the other three GPUs have nothing to do.`
          : `Layer ${L} follows on the same GPU: its input <code>x${SUB[L - 1]}</code> is already in memory. Its output <code>x${SUB[L]}</code> is a <code>T × 512</code> matrix like every layer's input${g < P - 1 ? `, and it is all that GPU ${g + 1} needs` : ', ready for the LM head'}.`;
      }
      if (id[0] === 'p') return pp
        ? `The only communication in the forward pass: GPU ${g} sends <code>x${SUB[2 * g + 2]}</code>, <code>T × 512</code> numbers, to GPU ${g + 1}. It is a point-to-point copy between two neighbours, not a collective. No weights move, and the KV cache stays where it is. One dot is one token's row.`
        : 'On one GPU the activations simply stay in memory for the next layers.';
      if (id === 'embed') return `${pp ? 'GPU 0' : 'The GPU'} turns the <code>T</code> token ids into <code>x₀</code> by picking one row of the embedding table per token. Written as a product it is a one-hot <code>T × 8192</code> matrix times <code>E</code>, so <code>E</code> sits on top like any weight.${pp ? ' The table belongs to the first stage.' : ''}`;
      return `${pp ? 'GPU 3' : 'The GPU'} normalises <code>x₈</code> and multiplies it by the LM head, <code>512 × 8192</code>, to get a score for every word of the vocabulary.${pp ? ' This extra matrix makes the last stage the slowest, by about 1.67 times here (see section 3). In decode, the chosen tokens go back to GPU 0 as the next input: a handful of numbers.' : ''}`;
    },
    intro: st => st.pp
      ? 'The whole model on 4 GPUs. Each row is one GPU with its 2 layers; the rows are joined by 3 point-to-point sends of <code>T × 512</code>. There is no all-reduce, and no matrix is cut. Step through it and watch the idle rows.'
      : 'The same model on one GPU, drawn in the same rows. Switch to <b>PP 4</b> to deal the rows out to 4 GPUs: the products stay exactly the same.',
    mode: st => st.pp ? 'PP 4, one forward pass' : '1 GPU, one forward pass',
    sum: '#pc-sum', sumTitle: '#pc-sum-t',
  });
})();

// =================================================================== 3 · 4 · timelines
/* res: PPS.build(...). o: { id, decode, unit } */
function timeline(host, res, o) {
  const p = res.ops.length, span = res.span, L = 92, R = 16, W = 940, PW = W - L - R, RH = 34, RG = 10, TOP = 8;
  const HH = TOP + p * (RH + RG) + 40, S = svgRoot(host, W, HH), X = t => L + t / span * PW, id = o.id;
  const defs = s('defs', {},
    s('pattern', { id: `${id}-hatch`, width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, s('rect', { width: 6, height: 6, style: 'fill:var(--empty-f)' }), s('rect', { width: 2, height: 6, style: 'fill:var(--neutral-s)' })),
    ...[0, 1, 2, 3].map(g => s('pattern', { id: `${id}-w${g}`, width: 5, height: 5, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, s('rect', { width: 5, height: 5, style: 'fill:var(--panel)' }), s('rect', { width: 2.2, height: 5, style: `fill:${GPU(g)}` }))),
    s('clipPath', { id: `${id}-clip` }, s('rect', { x: 0, y: 0, width: W, height: HH })));
  S.append(defs);
  const rowY = g => TOP + g * (RH + RG);
  for (let g = 0; g < p; g++) {
    const y = rowY(g);
    S.append(s('rect', { x: L - 76, y: y + RH / 2 - 5, width: 10, height: 10, rx: 2.5, style: `fill:${GPU(g)}` }));
    txt(S, L - 62, y + RH / 2 + 4.5, 'GPU ' + g, { size: 12.5, weight: 600, sans: 1 });
    S.append(s('rect', { x: L, y, width: PW, height: RH, rx: 3, style: `fill:url(#${id}-hatch)` }));
  }
  // time axis
  const step = [.05, .1, .2, .25, .5, 1, 2, 5, 10, 20].find(k => span / k <= 16), ay = TOP + p * (RH + RG) - 2;
  line(S, L, ay, L + PW, ay, 'stroke:var(--axis);stroke-width:1');
  for (let t = 0; t <= span + 1e-9; t += step) { line(S, X(t), ay, X(t), ay + 4, 'stroke:var(--axis)'); txt(S, X(t), ay + 16, String(num(t)), { anchor: 'middle', size: 10, muted: 1 }); }
  txt(S, L + PW, ay + 32, o.unit || 'time, in units of one stage’s forward pass for one micro-batch', { anchor: 'end', size: 10.5, muted: 1, sans: 1 });
  const bx = s('g'); S.append(bx);
  res.ops.forEach((l, g) => l.forEach(op => {
    const x0 = X(op.start) + .6, w = Math.max(1, X(op.end) - X(op.start) - 1.2), y = rowY(g) + 2, hh = RH - 4;
    const fill = op.k === 'B' ? GPU(g) : op.k === 'W' ? `url(#${id}-w${g})` : `color-mix(in srgb, ${GPU(g)} 38%, var(--panel))`;
    const gg = s('g', { class: 'tl-box', 'data-mb': op.mb });
    gg.append(s('rect', { x: x0, y, width: w, height: hh, rx: 3, style: `fill:${fill};stroke:${GPU(g)};stroke-width:1` }));
    const lab = op.k === 'D' ? 'ABCD'[op.mb] + (op.t + 1) : String(op.mb + 1) + (op.vs >= p ? '′' : '');
    if (w >= lab.length * 6.5 + 3) txt(gg, x0 + w / 2, y + hh / 2 + 4, lab, { anchor: 'middle', size: w < 16 ? 9 : 10.5, weight: 600, fill: op.k === 'B' ? `var(--rt${g})` : 'var(--ink)', halo: op.k === 'W' });
    gg.append(s('title', {}, `${op.k === 'D' ? `request batch ${'ABCD'[op.mb]}, token ${op.t + 1}` : `micro-batch ${op.mb + 1}`}${op.vs >= p ? ' (second chunk)' : ''}: ${({ F: 'forward', B: 'backward', W: 'weight gradient', D: 'forward' })[op.k]} on GPU ${g}, t = ${num(op.start)} to ${num(op.end)}`));
    bx.append(gg);
  }));
  // hover: pick out one micro-batch across all GPUs
  const boxes = () => [...S.querySelectorAll('.tl-box')];
  S.addEventListener('pointerover', e => { const gEl = e.target.closest && e.target.closest('.tl-box'); if (!gEl) return; const mb = gEl.dataset.mb; boxes().forEach(b => b.style.opacity = b.dataset.mb === mb ? 1 : .22); });
  S.addEventListener('pointerleave', () => boxes().forEach(b => b.style.opacity = ''));
  let raf = 0;
  return {
    play() {
      cancelAnimationFrame(raf);
      if (reduced()) return;
      const ghost = bx.cloneNode(true); ghost.style.opacity = .14; ghost.querySelectorAll('.tl-box').forEach(n => n.classList.remove('tl-box')); S.insertBefore(ghost, bx);
      const clip = S.querySelector(`#${id}-clip rect`), cur = line(S, L, TOP - 4, L, ay, 'stroke:var(--accent);stroke-width:2');
      bx.setAttribute('clip-path', `url(#${id}-clip)`);
      const dur = Math.min(9000, Math.max(3500, span * 260)), t0 = performance.now();
      const tick = now => {
        const u = Math.min(1, (now - t0) / dur), xx = L + u * PW;
        clip.setAttribute('width', xx); cur.setAttribute('x1', xx); cur.setAttribute('x2', xx);
        if (u < 1) raf = requestAnimationFrame(tick); else { ghost.remove(); cur.remove(); bx.removeAttribute('clip-path'); clip.setAttribute('width', W); }
      };
      raf = requestAnimationFrame(tick);
    },
  };
}
const LEG_F = '<span><i class="fw"></i>forward</span>', LEG_B = '<span><i style="background:var(--ink)"></i>backward</span>', LEG_W = '<span><i class="wg"></i>W: weight gradient</span>';
const LEG_BUB = '<span><i class="hatch"></i>bubble: GPU idle</span><span>colour = GPU</span>';

// ---- 3 · inference: prefill micro-batches, decode batches in flight
(() => {
  const st = { work: 'fwd', m: 4, b: 1, slow: 0 };
  let tl = null;
  seg($('#bb-work'), [['fwd', 'Prefill: micro-batches'], ['decode', 'Decode: request batches']], st.work, v => { st.work = v; draw(); });
  seg($('#bb-m'), [1, 2, 4, 8, 16].map(v => [v, String(v)]), st.m, v => { st.m = v; draw(); });
  seg($('#bb-b'), [1, 2, 3, 4].map(v => [v, String(v)]), st.b, v => { st.b = v; draw(); });
  seg($('#bb-slow'), [[0, 'Equal'], [1, 'GPU 3 × 1.67 (LM head)']], st.slow, v => { st.slow = v; draw(); });
  $('#bb-play').onclick = () => tl && tl.play();
  function draw() {
    const dec = st.work === 'decode', slow = st.slow ? [1, 1, 1, SLOW] : [1, 1, 1, 1], sum = slow.reduce((a, b) => a + b), mx = Math.max(...slow);
    show('#bb-m-c', !dec); show('#bb-b-c', dec);
    const res = PPS.build(dec ? 'decode' : 'fwd', P, dec ? st.b : st.m, { slow, n: 4, unit: dec ? 1 : 1 / st.m });
    tl = timeline($('#bb-svg'), res, { id: 'bb', unit: dec ? 'time: 1 = one forward step of one request batch through a GPU’s 2 layers' : 'time: 1 = a GPU’s 2 layers over the whole batch; a micro-batch box takes 1/m of that' });
    $('#bb-leg').innerHTML = (dec ? '<span><i class="fw"></i>forward step: A1 = request batch A, token 1</span>' : '<span><i class="fw"></i>forward through the GPU’s 2 layers; number = micro-batch</span>') + LEG_BUB + '<span>hover a box to follow it</span>';
    const sh = $('#bb-stats'); sh.innerHTML = '';
    const busy = `${Math.round(100 * (1 - res.bubble))}%`;
    if (!dec) {
      const m = st.m;
      sh.append(stat('Time for the whole batch', `${num(res.span)}`, `one GPU running all 8 layers: ${num(sum)}`));
      sh.append(stat('Speed-up over one GPU', `${(sum / res.span).toFixed(2)}×`, 'the most 4 GPUs can give is 4×'));
      sh.append(stat('Each GPU busy', busy, st.slow ? 'the slowest stage sets the pace' : `bubble (p − 1)/(m + p − 1) = 3/${m + 3}`));
      sh.append(stat('Micro-batch', m === 1 ? 'T' : `T/${m}`, m === 1 ? 'the whole batch at once' : `tokens; each box takes 1/${m} of a whole-batch stage`));
      $('#bb-note').innerHTML = m === 1
        ? 'One micro-batch: a relay. Each GPU works for 1 unit and waits for 3, so the 4 GPUs together are no faster than one. Raise <b>m</b>: the boxes stack up into a staircase, and only the triangles at the start and end stay idle.'
        : `The batch is cut into ${m} micro-batches of <code>T/${m}</code> tokens. Each box is a ${`T/${m} × 512`} matrix going through one GPU's 2 layers; the hand-offs are ${m} times smaller too. The fill (top-left triangle) and drain (bottom-right) always cost <code>p − 1 = 3</code> boxes of idle time per GPU. The more micro-batches, the shorter each box, so that idle time shrinks.${st.slow ? ' With the LM head, GPU 3 takes 1.67 units per micro-batch: the GPUs before it finish early and wait, so the slowest stage sets the pace for everyone.' : ''} Smaller micro-batches have a limit, though: below a few hundred tokens each, a GPU runs its matrix products less efficiently.`;
    } else {
      const b = st.b, cyc = Math.max(sum, b * mx), rate = b * sum / cyc;
      sh.append(stat('Time per token, per request', `${num(sum)}`, 'each token goes through all 4 stages'));
      sh.append(stat('Request batches served at once', String(b), `each GPU keeps its 2 layers’ KV cache for all ${b}`));
      sh.append(stat('Each GPU busy', busy, `over these 4 tokens; steady state ${Math.round(100 * b * sum / cyc / P)}%`));
      sh.append(stat('Tokens per unit time, vs one batch', `${rate.toFixed(2)}×`, b < P ? 'add batches until every GPU is busy' : st.slow ? 'capped by the slow stage' : 'every GPU busy'));
      $('#bb-note').innerHTML = b === 1
        ? 'One batch of requests, 4 decode steps. Token 2 (<b>A2</b>) cannot start on GPU 0 until token 1 has left GPU 3 and been sampled, so the batch circles the 4 GPUs and only one is ever busy. Add request batches: B, C and D fill the gaps.'
        : `${b} batches of requests take turns: while GPU 3 finishes batch A's token, GPU 0 already runs batch ${'ABCD'[b - 1]}. ${b < P ? (st.slow ? `With ${b} of ${P} slots filled, the GPUs still spend much of each round waiting.` : `With ${b} of ${P} slots filled, each GPU still idles ${P - b} out of every ${P} units.`) : st.slow ? 'With 4 batches GPU 3 never rests, and the other GPUs wait for it: the slow stage sets the pace.' : 'With 4 batches every GPU is busy once the pipeline is full.'} Every request still waits ${num(sum)} units per token: PP multiplies how many requests are served, not how fast each one goes.${st.slow && b < P ? ' With the LM head, GPU 3 needs 1.67 units per step, so a token takes 4.67 units instead of 4.' : ''}`;
    }
  }
  draw();
})();

// ---- 4 · training schedules
(() => {
  const st = { kind: '1f1b', m: 8, x: 0 };
  let tl = null;
  const KINDS = [['gpipe', 'GPipe'], ['1f1b', '1F1B'], ['inter', 'Interleaved 1F1B'], ['zb', 'Split backward']];
  seg($('#tr-kind'), KINDS, st.kind, v => { st.kind = v; draw(); });
  seg($('#tr-m'), [4, 8, 16].map(v => [v, String(v)]), st.m, v => { st.m = v; draw(); });
  seg($('#tr-x'), [0, 1, 2, 3].map(v => [v, '+' + v]), st.x, v => { st.x = v; draw(); });
  $('#tr-play').onclick = () => tl && tl.play();
  function draw() {
    const { kind, m } = st, res = PPS.build(kind, P, m, { extra: st.x, unit: 1 / m }), ideal = 3, ref = PPS.build('1f1b', P, m, { unit: 1 / m });
    show('#tr-x-c', kind === 'zb');
    tl = timeline($('#tr-svg'), res, { id: 'tr', unit: 'time: 1 = a GPU’s forward pass over the whole batch (backward = 2); a micro-batch takes 1/m' + (kind === 'inter' ? ', a chunk half that' : '') });
    $('#tr-leg').innerHTML = LEG_F + (kind === 'zb' ? '<span><i style="background:var(--ink)"></i>B: input gradient</span>' + LEG_W : LEG_B) + LEG_BUB + (kind === 'inter' ? '<span>3′ = micro-batch 3 in the GPU’s second chunk (layers 5–8)</span>' : '<span>number = micro-batch</span>');
    const sh = $('#tr-stats'); sh.innerHTML = '';
    const form = { gpipe: '(p − 1)/(m + p − 1)', '1f1b': '(p − 1)/(m + p − 1), as GPipe', inter: '(p − 1)/(v·m + p − 1), v = 2', zb: `idle per GPU: ${num(res.span - ideal)}, against ${num(ref.span - ideal)} for 1F1B` }[kind];
    sh.append(stat('Time for the step', `${num(res.span)}`, 'with no bubble: 3 (forward 1 + backward 2); one GPU: 12'));
    sh.append(stat('Bubble', `${(res.bubble * 100).toFixed(1)}%`, form));
    sh.append(stat('Activations held, GPU 0', `${num(res.peak[0])}`, 'micro-batches’ worth at the peak'));
    sh.append(stat('Cut crossings per micro-batch', kind === 'inter' ? '7 + 7' : '3 + 3', kind === 'inter' ? 'forward + backward: twice as many sends' : 'forward + backward'));
    const bars = $('#tr-mem'); bars.innerHTML = '';
    const scale = Math.max(m, ...res.peak);
    res.peak.forEach((v, g) => bars.append(h('div', { class: 'bar-row' }, h('span', { html: `${chip(g)}GPU ${g}` }),
      h('div', { class: 'trk' }, h('i', { style: `width:${v / scale * 100}%;background:${GPU(g)}` })), h('span', { class: 'val' }, `${num(v)} micro-batch${v === 1 ? '' : 'es'}`))));
    $('#tr-note').innerHTML = {
      gpipe: `All ${m} forwards run first, then all ${m} backwards. The bubble is the same as for inference, <code>3/(m + 3)</code>, on each side of the turn. At the turn every GPU still holds the activations of all ${m} micro-batches, so memory grows with <code>m</code>, and that caps how far <code>m</code> can go.`,
      '1f1b': `Same total time as GPipe, very different memory. After a warm-up of <code>p − 1 − g</code> forwards, GPU <em>g</em> alternates one forward and one backward, so each backward frees a micro-batch's activations just before the next forward needs memory. GPU 0 holds at most 4 micro-batches, GPU 3 one, whatever <code>m</code> is.`,
      inter: 'Each GPU now runs two half-size chunks: layers <em>g</em>+1 (plain numbers) and <em>g</em>+5 (marked ′). Each box is half as long, so the pipeline fills and drains in half the time and the bubble roughly halves. The costs are twice as many sends, and a little more activation memory on the early GPUs.',
      zb: `The backward pass is split in two. <b>B</b> (solid) computes the gradient for the layer's input, which the previous GPU is waiting for, so it runs as soon as it can. <b>W</b> (striped) computes the gradient for the weights, which nothing downstream needs, so it waits for idle time. ${st.x ? `Here each GPU may hold ${st.x} more micro-batch${st.x > 1 ? 'es' : ''} than under 1F1B, so more W passes can be held back to fill the drain at the end.` : 'With the same memory as 1F1B the bubble already shrinks. Give each GPU more memory (<b>Extra memory</b>) to see it shrink further.'} This schedule comes from a simple rule: a free GPU runs a ready B first, then a ready F if it is under its memory limit, then a waiting W. Qi et al. place the W passes more carefully. In their accounting, ZB-H1 keeps 1F1B's peak memory and leaves a third of 1F1B's bubble when F, B and W take equal time. ZB-H2 removes nearly all of the bubble with about twice the memory.`,
    }[kind];
  }
  draw();
})();

// =================================================================== 5 · PP or TP
(() => {
  function draw() {
    const T_ = +$('#vt-t').value, x = T_ * D;
    const rows = [
      ['Layer weights held', '6.3M: a quarter of each of the 48 matrices', '6.3M: 12 whole matrices (2 layers)'],
      ['Embedding and LM head', '2.1M: a quarter of each, split by vocabulary', 'GPU 0: E, 4.2M. GPU 3: W_head, 4.2M. GPUs 1, 2: none'],
      ['Matrix products', '6 per layer, each a quarter as wide, in all 8 layers', '6 per layer, full size, in 2 layers'],
      ['KV cache', 'all 8 layers, 2 of the 8 heads', '2 of the 8 layers, all 8 heads'],
      ['Communication', '16 all-reduces of T × 512, all 4 GPUs in each', 'one send of T × 512 to the next GPU'],
      ['Numbers sent', `${compact(24 * x)} (16 × 1.5 × T × 512)`, `${compact(x)} (T × 512)`],
      ['Waits on the network', '16 times per pass, inside every layer', '3 hand-offs per pass, between stages'],
      ['Links needed', 'fast links among all 4 GPUs: one server', 'a link to the next GPU: works between servers'],
      ['One batch on its own', 'about a quarter of the compute time, plus 16 all-reduces', 'the full compute time (one GPU at a time), plus 3 sends'],
      ['Idle time', 'none: every GPU works on every layer', 'the bubble, (p − 1)/(m + p − 1), unless many micro-batches are in flight'],
      ['Needs', 'matrices that split evenly: heads and widths divisible by 4', 'enough micro-batches or requests in flight, and stages of equal work'],
    ];
    $('#vt-tbl').innerHTML = '<tr><th>Per GPU, T tokens</th><th>TP 4</th><th>PP 4</th></tr>' + rows.map(([a, b, c]) => `<tr><td>${a}</td><td>${b}</td><td>${c}</td></tr>`).join('');
    const vals = [['TP 4', 24 * x, '16 all-reduces with 3 others'], ['TP 2 × PP 2', 9 * x, '8 all-reduces with 1 other + 1 send'], ['PP 4', x, '1 send to the next GPU']], mx = vals[0][1];
    const bars = $('#vt-bars'); bars.innerHTML = '';
    vals.forEach(([l, v, sub]) => bars.append(h('div', { class: 'bar-row' }, h('span', { title: sub }, l), h('div', { class: 'trk' }, h('i', { style: `width:${Math.max(.6, v / mx * 100)}%;background:var(--blue)` })), h('span', { class: 'val' }, `${compact(v)} · ${fmt(v / x)} × T×512`))));
  }
  $('#vt-t').onchange = draw; draw();
})();

MXB.chrome();
})();
