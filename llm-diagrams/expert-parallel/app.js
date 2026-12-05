/* Expert parallel explainer: figures. Plain script, uses window.MX (mx.js) and window.MXB (blocks.js) from ../sharding-kit/.
   One MoE layer everywhere: d = 512, 8 experts of 512 → 1024 → 512, top-2; 4 GPUs with 2 whole experts each; 16 tokens, 4 per GPU. */
(() => {
'use strict';
const { s, h, txt, line, mat, outline, contract, arrow, pill, seg, GPU } = MX;
const { FS, TR, owner } = MXB;
const $ = q => document.querySelector(q);
const N = 4, NT = 16, TL = 4, E = 8, D = 512, FE = 1024;
const fmt = v => Math.round(v).toLocaleString('en-US');
const compact = v => v >= 1e9 ? +(v / 1e9).toFixed(v >= 1e10 ? 0 : 1) + 'G' : v >= 1e6 ? +(v / 1e6).toFixed(v >= 1e7 ? 0 : 1) + 'M' : v >= 1e3 ? +(v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + 'K' : String(Math.round(v));
const bytes = b => b >= 1e9 ? +(b / 1e9).toFixed(1) + ' GB' : b >= 1e6 ? +(b / 1e6).toFixed(1) + ' MB' : b >= 1e3 ? +(b / 1e3).toFixed(1) + ' KB' : Math.round(b) + ' B';
const svgRoot = (host, w, hh) => { const el = s('svg', { viewBox: `0 0 ${w} ${hh}`, role: 'img' }); host.innerHTML = ''; host.append(el); return el; };
const chip = g => `<i style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${GPU(g)};vertical-align:-1px;margin-right:4px"></i>`;
const stat = (k, v, sub) => h('div', { class: 'stat' }, h('div', { class: 'k', html: k }), h('div', { class: 'v', html: v }), sub ? h('div', { class: 's', html: sub }) : null);
const home = t => Math.floor(t / TL);
const RT = MXB.routing(NT, 'rand');
// send[g][h] = rows that start on GPU g (the token's home) and go to GPU h (the expert's owner)
const sendMatrix = r => { const m = [...Array(N)].map(() => Array(N).fill(0)); r.tok.forEach(tk => tk.top.forEach(e => m[home(tk.t)][owner(e)]++)); return m; };
const remoteRows = r => { const m = sendMatrix(r); let n = 0; m.forEach((row, g) => row.forEach((v, hh) => { if (g !== hh) n += v; })); return n; };

// =================================================================== 1 · the router as a matrix
(() => {
  const host = $('#rt-svg'), note = $('#rt-note');
  let ft = 5;
  function draw() {
    const r = RT.r, S = svgRoot(host, 940, 450), BY = 224, tk = r.tok[ft];
    const X = mat(S, { x: 110, y: BY, w: D * FS, h: NT * TR, rows: NT, cols: 8, tag: 'x', fill: i => home(i), dim: i => i !== ft, dimOp: .55 });
    const W = mat(S, { x: 310, y: BY - 16 - D * FS, w: 96, h: D * FS, rows: 8, cols: 8, fill: () => 'n' });
    const Sm = mat(S, { x: 310, y: BY, w: 96, h: NT * TR, rows: NT, cols: E, tag: 's', fill: (i, e) => r.tok[i].top.includes(e) ? owner(e) : 'n', dim: (i, e) => !r.tok[i].top.includes(e), dimOp: .4 });
    contract(S, X, [W], '512');
    outline(S, X, ft, 0, ft, 7); outline(S, Sm, ft, 0, ft, E - 1);
    for (let i = 0; i < NT; i++) txt(S, X.x - 6, X.cell(i, 0).y + 8, 't' + i, { anchor: 'end', size: 9, muted: 1 });
    for (let g = 0; g < N; g++) { const y = X.cell(g * TL, 0).y; MXB.dotRect(S, 22, y + 14, g); txt(S, 35, y + 23, 'GPU ' + g, { size: 11, weight: 600 }); }
    for (let e = 0; e < E; e++) { txt(S, W.x + (e + .5) * 12, BY - 4.5, String(e), { anchor: 'middle', size: 8.5, muted: 1 }); txt(S, W.x + (e + .5) * 12, Sm.b + 15, String(r.byE[e].length), { anchor: 'middle', size: 10, weight: 700 }); }
    txt(S, W.x - 6, Sm.b + 15, 'rows', { anchor: 'end', size: 9.5, muted: 1, sans: 1 });
    txt(S, W.x, W.y - 24, 'W_g (router)', { weight: 700, size: 13 }); txt(S, W.x, W.y - 10, '512 × 8', { muted: 1, size: 11 });
    txt(S, X.x, X.b + 34, 'x̂', { weight: 700, size: 13 }); txt(S, X.x, X.b + 48, '16 × 512, 4 tokens per GPU', { muted: 1, size: 11 });
    txt(S, Sm.x, Sm.b + 34, 'S = x̂ · W_g', { weight: 700, size: 13 }); txt(S, Sm.x, Sm.b + 48, '16 × 8, top 2 coloured', { muted: 1, size: 11 });
    // the hovered token's scores
    const px = 470, base = 190, bw = 44, gap = 14, mx = Math.max(...tk.prob);
    txt(S, px, 50, `t${ft} lives on GPU ${home(ft)}`, { size: 15, weight: 700, sans: 1 });
    txt(S, px, 72, 'Its row of S after the softmax: a probability for each expert', { size: 12.5, muted: 1, sans: 1 });
    tk.prob.forEach((p, e) => {
      const on = tk.top.includes(e), hh = Math.max(2, p / mx * 90), x = px + e * (bw + gap);
      S.append(s('rect', { x, y: base - hh, width: bw, height: hh, rx: 3, style: `fill:${on ? GPU(owner(e)) : 'var(--neutral-f)'};stroke:${on ? 'none' : 'var(--neutral-s)'}` }));
      txt(S, x + bw / 2, base - hh - 5, (p * 100).toFixed(0) + '%', { anchor: 'middle', size: 10.5, weight: on ? 700 : 400, muted: !on });
      txt(S, x + bw / 2, base + 15, 'E' + e, { anchor: 'middle', size: 10.5, weight: 600 });
      txt(S, x + bw / 2, base + 28, 'GPU ' + owner(e), { anchor: 'middle', size: 9, muted: 1 });
    });
    const [a, b] = tk.top, [p1, p2] = tk.gate, dest = [...new Set(tk.top.map(owner))];
    txt(S, px, 250, `Top 2: E${a} on GPU ${owner(a)}, E${b} on GPU ${owner(b)}`, { size: 13.5, weight: 700 });
    txt(S, px, 272, `Gates, rescaled to add to 1: p₁ = ${p1.toFixed(2)}, p₂ = ${p2.toFixed(2)}`, { size: 12.5 });
    txt(S, px, 296, `y[t${ft}] = ${p1.toFixed(2)} · E${a}(x̂[t${ft}]) + ${p2.toFixed(2)} · E${b}(x̂[t${ft}])`, { size: 12.5 });
    const stays = dest.filter(g => g === home(ft)).length, goes = dest.filter(g => g !== home(ft));
    txt(S, px, 326, goes.length ? `Its row is sent to GPU ${goes.join(' and GPU ')}${stays ? ', and also used at home' : ''}.` : 'Both experts are on its own GPU: nothing is sent.', { size: 13, sans: 1 });
    txt(S, px, 346, `Active weights per token: 2 experts × 2 × 512 × 1024 = 2.1M numbers.`, { size: 12, muted: 1, sans: 1 });
    const recv = [0, 1, 2, 3].map(g => r.byE[2 * g].length + r.byE[2 * g + 1].length);
    note.innerHTML = `The 16 tokens make <b>32 (token, expert) rows</b>. By expert owner: ${recv.map((n, g) => `${chip(g)}GPU ${g} gets <b>${n}</b>`).join(', ')}. <b>${32 - remoteRows(r)}</b> of the 32 stay on their own GPU; the other <b>${remoteRows(r)}</b> must travel.`;
  }
  host.addEventListener('pointermove', e => { const d = e.target.dataset; if (!d || !d.m) return; const i = +d.r; if (i !== ft) { ft = i; draw(); } });
  RT.on(draw); draw();
})();

// =================================================================== 2 · the MoE layer on one canvas
(() => {
  const w5 = D * FS, wf = FE * FS, INK = 'stroke:var(--ink);stroke-width:2.2';
  const st = { gpu: -1, sel: null };
  const api = MXB.stepCanvas({
    p: 'mc', order: ['route', 'dispatch', 'experts', 'combine', 'sum'], st, fitLabel: 'Whole MoE layer', interval: 5000,
    controls: [{ key: 'gpu', label: 'Show', opts: [[-1, 'All GPUs'], [0, 'GPU 0'], [1, 'GPU 1'], [2, 'GPU 2'], [3, 'GPU 3']], refit: 1 }],
    extraBar: '<span class="ctl">Routing <span class="rt-tabs"></span></span><button class="btn rt-roll">Re-roll</button>',
    legend: [0, 1, 2, 3].map(g => `<span><i style="background:${GPU(g)}"></i>GPU ${g}</span>`).join('') + '<span><i style="background:var(--neutral-f);border:1px solid var(--neutral-s)"></i>copy on every GPU</span><span><i style="background:var(--r2);width:6px"></i>row tag: where the row came from</span><span><i class="k"></i>summed dimension</span><span><i class="pill"></i>communication</span>',
    draw(fg, st) {
      const r = RT.r, G = st.gpu, maxN = Math.max(4, ...r.byE.map(a => a.length));
      const ABOVE = 16 + wf + 60, BELOW = Math.max(maxN * TR + 50, TL * TR * 2 + 104) + 44, LH = ABOVE + BELOW + 40, Y0 = 130;
      const by = g => Y0 + g * LH + ABOVE;
      const XG = 190, WG = XG + w5 + 34, BUSD = WG + 96 + 120, CA = BUSD + 170, CB = CA + 700 + 120, BUSC = CB + 700 + 110, R1X = BUSC + 170, YX = R1X + w5 + 110;
      const geo = [];
      for (let g = 0; g < N; g++) {
        const lg = s('g', { style: G >= 0 && g !== G ? 'opacity:.18' : null }); fg.append(lg);
        const L = MXB.ctx(lg, { tp: 1, G: -1, T: TL }), b = by(g), toks = [0, 1, 2, 3].map(i => r.tok[TL * g + i]);
        lg.append(s('circle', { cx: 46, cy: b + 18, r: 12, style: `fill:${GPU(g)}` }));
        txt(lg, 28, b + 60, 'GPU ' + g, { size: 22, weight: 700, sans: 1 });
        // 1 · router on this GPU's own tokens
        const xg = mat(lg, { x: XG, y: b, w: w5, h: TL * TR, rows: TL, cols: 8, fill: () => g, id: 'route' });
        toks.forEach((tk, i) => txt(lg, XG - 6, xg.cell(i, 0).y + 8, 't' + tk.t, { anchor: 'end', size: 9, muted: 1 }));
        const wg = mat(lg, { x: WG, y: b - 16 - w5, w: 96, h: w5, rows: 8, cols: 8, fill: () => 'n', id: 'route' });
        for (let e = 0; e < E; e++) txt(lg, WG + (e + .5) * 12, b - 4.5, String(e), { anchor: 'middle', size: 8.5, muted: 1 });
        const sg = mat(lg, { x: WG, y: b, w: 96, h: TL * TR, rows: TL, cols: E, fill: (i, e) => toks[i].top.includes(e) ? owner(e) : 'n', dim: (i, e) => !toks[i].top.includes(e), dimOp: .4, id: 'route' });
        contract(lg, xg, [wg], '512');
        L.below(xg, 'x̂: my 4 tokens', '4 × 512', 'only on this GPU', g);
        L.above(wg, 'W_g', '512 × 8', 'copy on every GPU', 0, null);
        L.below(sg, 'S = x̂ · W_g', '4 × 8', 'top 2 per row', null);
        line(lg, sg.r + 3, sg.cy, BUSD, sg.cy, INK);
        // 3 · the two whole experts this GPU holds
        const mk = (e, x) => MXB.expertChain(L, { x, by: b, e, g, id: 'experts', rows: r.byE[e].map(a => ({ tag: home(a.t), label: 't' + a.t })) });
        const cA = mk(2 * g, CA), cB = mk(2 * g + 1, CB);
        const corrD = b + maxN * TR + 60, corrC = corrD + 14;
        arrow(lg, [[BUSD, cA.Xe.cy], [CA - 30, cA.Xe.cy]], { ink: 1, w: 2 });
        arrow(lg, [[BUSD, corrD], [CB - 44, corrD], [CB - 44, cB.Xe.cy], [CB - 30, cB.Xe.cy]], { ink: 1, w: 2 });
        lg.append(s('path', { d: `M${cA.Ye.r - 10} ${cA.Ye.b + 3} V${corrC} H${BUSC}`, style: 'fill:none;' + INK }));
        line(lg, cB.Ye.r + 3, cB.Ye.cy, BUSC, cB.Ye.cy, INK);
        // 5 · back home: each token's two expert rows, then the weighted sum
        const tagRows = (m, slot) => toks.forEach((tk, i) => { const c = m.cell(i, 0), e = tk.top[slot]; lg.append(s('rect', { x: m.x - 13, y: c.y, width: 9, height: c.h, rx: 1.5, style: `fill:${GPU(owner(e))}` })); txt(lg, m.x - 16, c.y + c.h - 1.5, 'E' + e, { anchor: 'end', size: 8.5, muted: 1 }); });
        const r1 = mat(lg, { x: R1X, y: b, w: w5, h: TL * TR, rows: TL, cols: 8, fill: () => g, id: 'sum' });
        const r2 = mat(lg, { x: R1X, y: b + TL * TR + 56, w: w5, h: TL * TR, rows: TL, cols: 8, fill: () => g, id: 'sum' });
        tagRows(r1, 0); tagRows(r2, 1);
        L.below(r1, 'R₁: from 1st experts', '4 × 512'); L.below(r2, 'R₂: from 2nd experts', '4 × 512');
        arrow(lg, [[BUSC, r1.cy], [R1X - 34, r1.cy]], { ink: 1, w: 2 }); arrow(lg, [[BUSC, r2.cy], [R1X - 34, r2.cy]], { ink: 1, w: 2 });
        const yg = mat(lg, { x: YX, y: b, w: w5, h: TL * TR, rows: TL, cols: 8, fill: () => g, id: 'sum' });
        toks.forEach((tk, i) => txt(lg, yg.r + 6, yg.cell(i, 0).y + 8, `t${tk.t}`, { size: 9, muted: 1 }));
        arrow(lg, [[r1.r + 4, yg.y + 12], [YX - 6, yg.y + 12]]); txt(lg, r1.r + 10, yg.y + 6, '× p₁', { size: 11, muted: 1 });
        arrow(lg, [[r2.r + 4, r2.cy], [YX - 44, r2.cy], [YX - 44, yg.y + 30], [YX - 6, yg.y + 30]]); txt(lg, r2.r + 10, r2.cy - 6, '× p₂', { size: 11, muted: 1 });
        L.below(yg, 'y = p₁·R₁ + p₂·R₂', '4 × 512', 'MoE output, my tokens', g);
        geo.push({ b, sg, cA, cB, r1, r2, corrD, corrC });
      }
      // the two all-to-all buses
      const bar = 'stroke:var(--ink);stroke-width:5;stroke-linecap:round', node = (x, y) => fg.append(s('circle', { cx: x, cy: y, r: 6, style: 'fill:var(--ink);stroke:var(--panel);stroke-width:2' }));
      line(fg, BUSD, geo[0].sg.cy, BUSD, geo[3].corrD, bar); geo.forEach(q => [q.sg.cy, q.cA.Xe.cy, q.corrD].forEach(y => node(BUSD, y)));
      line(fg, BUSC, geo[0].r1.cy, BUSC, Math.max(geo[3].r2.cy, geo[3].corrC), bar); geo.forEach(q => [q.corrC, q.cB.Ye.cy, q.r1.cy, q.r2.cy].forEach(y => node(BUSC, y)));
      const mid = by(1) + BELOW + 20, nRem = remoteRows(r);
      pill(fg, BUSD + 20, mid, ['ALL-TO-ALL', 'dispatch', `${nRem} rows move`], { id: 'dispatch' });
      pill(fg, BUSC + 30, mid, ['ALL-TO-ALL', 'combine', 'rows go home'], { id: 'combine' });
      // rows in flight, one dot per (token, expert) pair
      if ((st.sel === 'dispatch' || st.sel === 'combine') && !MXB.reduced()) r.tok.forEach(tk => tk.top.forEach((e, slot) => {
        const g = home(tk.t), hh = owner(e), i = tk.t % TL;
        if (G >= 0 && g !== G && hh !== G) return;
        const ch = e & 1 ? geo[hh].cB : geo[hh].cA, idx = r.byE[e].findIndex(a => a.t === tk.t), ry = ch.Xe.cell(idx, 0).y + 5, sy = geo[g].sg.cell(i, 0).y + 5;
        const homeM = slot ? geo[g].r2 : geo[g].r1, hy = homeM.cell(i, 0).y + 5;
        const path = st.sel === 'dispatch'
          ? (e & 1 ? `M${geo[g].sg.r + 3} ${sy} H${BUSD} V${geo[hh].corrD} H${CB - 44} V${ry} H${CB - 16}` : `M${geo[g].sg.r + 3} ${sy} H${BUSD} V${ry} H${CA - 16}`)
          : (e & 1 ? `M${ch.Ye.r - 4} ${ry} H${BUSC} V${hy} H${R1X - 16}` : `M${ch.Ye.r - 10} ${ry} V${geo[hh].corrC} H${BUSC} V${hy} H${R1X - 16}`);
        fg.append(s('circle', { r: 4.5, style: `fill:${GPU(g)};stroke:var(--panel);stroke-width:1.5` }, s('animateMotion', { dur: '2.8s', begin: `${((tk.t * 2 + slot) * .07).toFixed(2)}s`, repeatCount: 'indefinite', path })));
      }));
      const top = Y0 - 115, bot = by(3) + BELOW + 6;
      return {
        boxes: { route: [XG - 52, WG + 96 + 34, top, bot], dispatch: [WG + 96 + 44, CA - 44, top, bot], experts: [CA - 36, CB + 700 + 34, top, bot], combine: [CB + 744, R1X - 44, top, bot], sum: [R1X - 36, YX + w5 + 50, top, bot] },
        WW: YX + w5 + 80, WH: bot + 30,
        lanes: [0, 1, 2, 3].map(g => [by(g) - ABOVE + 2, by(g) + BELOW - 24]), laneStages: ['route', 'experts', 'sum'],
      };
    },
    titles: () => ({
      route: ['1  Router', 'my tokens, my copy of W_g'], dispatch: ['2  All-to-all', 'rows go to their experts'], experts: ['3  Experts', 'whole experts: nothing is cut'],
      combine: ['4  All-to-all', 'rows go back home'], sum: ['5  Weighted sum', 'p₁ · R₁ + p₂ · R₂'],
    }),
    info: () => {
      const r = RT.r, m = sendMatrix(r), nRem = remoteRows(r), recv = [0, 1, 2, 3].map(g => r.byE[2 * g].length + r.byE[2 * g + 1].length);
      return {
        route: ['1 · Router', 'x̂_g[4×512] · W_g[512×8] = S_g[4×8]; softmax; keep the top 2 of each row', '<b>Tokens</b> (rows): 16 → 4 × 4, left that way by data-parallel attention. W_g is not cut: every GPU has a copy.', 'its 4 tokens [4×512]; W_g [512×8]; S_g [4×8]', 'None'],
        dispatch: ['2 · All-to-all dispatch', 'for each (token, expert) pair, copy the row x̂[t] [1×512] to the GPU holding the expert', '<b>Rows</b> are regrouped by expert: 32 (token, expert) rows → 8 groups', `rows for its 2 experts: ${recv.map((n, g) => `GPU ${g}: ${n}`).join(', ')}`, `<b>All-to-all</b>: ${nRem} of 32 rows cross GPUs = ${fmt(nRem * D)} numbers. Rows from GPU g to GPU h: [${m.map(row => row.join(' ')).join(' | ')}]`],
        experts: ['3 · Expert FFNs', 'for each of its experts e: X_e[n_e×512] · W_up,e[512×1024] → GELU → · W_down,e[1024×512] = Y_e[n_e×512]', '<b>Expert</b> axis: 8 → 4 × 2 whole experts. Nothing inside an expert is cut, so every output number is finished.', 'W_up and W_down of 2 experts: 2 × (512×1024 + 1024×512) = 2.1M numbers', 'None'],
        combine: ['4 · All-to-all combine', 'copy each output row Y_e[t] [1×512] back to its token\'s GPU', 'The reverse regrouping: by token again', 'R₁ and R₂ [4×512]: both expert outputs of each of its tokens', `<b>All-to-all</b>: the same ${nRem} rows in the other direction (the send matrix, transposed)`],
        sum: ['5 · Weighted sum', 'y[t] = p₁ · R₁[t] + p₂ · R₂[t]', 'Tokens, as at the start', 'y [4×512] for its own tokens, finished', 'None'],
      };
    },
    cap: (st, id) => ({
      route: 'Each GPU holds a copy of the tiny router <code>W_g</code> (<code>512 × 8</code>) and scores its own 4 tokens. The coloured cells of <code>S</code> are each token\'s top 2 experts, in the colour of the GPU that holds the expert: that is where the token\'s row must go. Nothing is sent.',
      dispatch: 'Every (token, expert) pair becomes one row of 512 numbers, copied to the GPU holding that expert. All GPUs send and receive at the same time, in uneven amounts: an <b>all-to-all</b>. Rows whose expert is on their own GPU stay put.',
      experts: 'Each GPU stacks the rows it received for each of its experts and runs the expert whole: <code>X_e · W_up</code>, GELU, <code>· W_down</code>. No weight is cut, so nothing needs adding up across GPUs. The row tags show each row\'s home GPU: every expert serves tokens from everywhere. Different heights are different loads.',
      combine: 'Each output row goes back to its token\'s GPU: the same all-to-all, in reverse. Each GPU ends with two rows per token, <code>R₁</code> from its first expert and <code>R₂</code> from its second; the tags say which expert made them.',
      sum: 'The gates computed in step 1 weight the two rows: <code>y = p₁ · R₁ + p₂ · R₂</code>. The MoE output for each GPU\'s own tokens is finished, and the residual add and the next layer carry on with the tokens split as they started.',
    })[id],
    intro: () => 'The whole MoE layer. Two all-to-alls bracket the experts: tokens travel to the experts, and the results travel back. No weight is cut, and there is no all-reduce. Tip: pick a GPU under <b>Show</b> and the steps zoom into that GPU’s row.',
    mode: () => `EP 4, ${({ bal: 'balanced', rand: 'random', skew: 'skewed' })[RT.mode]} routing`,
    sum: '#mc-sum', sumTitle: '#mc-sum-t',
  });
  RT.on(() => api.rebuild());
})();

// =================================================================== 3 · the all-to-all as a 4 × 4 matrix
(() => {
  let dir = 'd';
  seg($('#a2a-dir'), [['d', 'Dispatch'], ['c', 'Combine']], dir, v => { dir = v; draw(); });
  function draw() {
    const r = RT.r, m0 = sendMatrix(r), m = dir === 'd' ? m0 : m0.map((row, g) => row.map((_, hh) => m0[hh][g])), mx = Math.max(...m.flat());
    const sends = m.map((row, g) => row.reduce((a, v, hh) => a + (hh === g ? 0 : v), 0)), recvs = [0, 1, 2, 3].map(hh => m.reduce((a, row, g) => a + (g === hh ? 0 : row[hh]), 0));
    $('#a2a-tbl').innerHTML = `<tr><th></th>${[0, 1, 2, 3].map(hh => `<th class="num">to GPU ${hh}</th>`).join('')}<th class="num">sends</th></tr>` +
      m.map((row, g) => `<tr><td>${chip(g)}from GPU ${g}</td>${row.map((v, hh) => `<td class="cellv" style="background:${g === hh ? 'var(--bg2)' : `color-mix(in srgb, var(--blue) ${Math.round(v / mx * 55)}%, transparent)`};${g === hh ? 'outline:2px dashed var(--neutral-s);outline-offset:-4px' : ''}" title="${v} rows from GPU ${g} to GPU ${hh}${g === hh ? ' (stay home, not sent)' : ''}">${v}${g === hh ? '<div style="font:10px var(--sans);color:var(--muted)">stays</div>' : ''}</td>`).join('')}<td class="num">${sends[g]}</td></tr>`).join('') +
      `<tr><td>receives</td>${recvs.map(v => `<td class="num">${v}</td>`).join('')}<td class="num">${sends.reduce((a, b) => a + b, 0)}</td></tr>`;
    const tot = sends.reduce((a, b) => a + b, 0), sh = $('#a2a-stats'); sh.innerHTML = '';
    sh.append(stat('Rows that cross GPUs', `${tot} of 32`, `${32 - tot} stay home`));
    sh.append(stat('Most sent by one GPU', String(Math.max(...sends)), `rows of 512 numbers · ${fmt(Math.max(...sends) * D)} numbers`));
    sh.append(stat('Most received by one GPU', String(Math.max(...recvs)), `GPU ${recvs.indexOf(Math.max(...recvs))}`));
    $('#a2a-note').innerHTML = dir === 'd'
      ? 'Read across a row: where one GPU\'s tokens go. Read down a column: where one GPU\'s expert inputs come from. Uneven columns mean some GPUs receive more than others, and the all-to-all is only done when the largest transfer is.'
      : 'The combine matrix is the dispatch matrix <b>transposed</b>: every row that went from GPU g to GPU h now comes back from h to g. So the GPU that received the most in dispatch sends the most here.';
  }
  RT.on(draw); draw();
})();

// =================================================================== 4 · load imbalance with a capacity limit
(() => {
  const cf = $('#lb-cf'), out = $('#lb-cf-o');
  function row(label, kept, dropped, cap, scale, color, val) {
    const trk = h('div', { class: 'trk', style: 'position:relative;overflow:visible' },
      h('i', { style: `position:absolute;left:0;top:0;bottom:0;width:${kept / scale * 100}%;background:${color};border-radius:0 4px 4px 0` }),
      dropped ? h('i', { style: `position:absolute;top:0;bottom:0;left:${kept / scale * 100}%;width:${dropped / scale * 100}%;background:repeating-linear-gradient(135deg, var(--bad) 0 3px, transparent 3px 6px);border-radius:0 4px 4px 0` }) : null,
      cap != null ? h('span', { style: `position:absolute;top:-4px;bottom:-4px;left:${cap / scale * 100}%;border-left:2px dashed var(--ink)` }) : null);
    return h('div', { class: 'bar-row' }, h('span', { html: label }), trk, h('span', { class: 'val' }, val));
  }
  function draw() {
    const r = RT.r, f = +cf.value, cap = Math.ceil(f * 32 / E), n = r.byE.map(a => a.length), kept = n.map(v => Math.min(v, cap)), drop = n.map((v, e) => v - kept[e]);
    const perG = [0, 1, 2, 3].map(g => kept[2 * g] + kept[2 * g + 1]), scale = Math.max(cap, ...n, ...perG) + 1;
    out.textContent = f.toFixed(2) + ` → ${cap} rows`;
    const be = $('#lb-e'); be.innerHTML = '';
    n.forEach((v, e) => be.append(row(`E${e} · GPU ${owner(e)}`, kept[e], drop[e], cap, scale, GPU(owner(e)), drop[e] ? `${v} rows, ${drop[e]} dropped` : `${v} row${v === 1 ? '' : 's'}`)));
    const bg = $('#lb-g'); bg.innerHTML = '';
    perG.forEach((v, g) => bg.append(row(`GPU ${g}`, v, 0, 8, scale, GPU(g), `${v} rows`)));
    const dropped = drop.reduce((a, b) => a + b, 0), busiest = Math.max(...perG), sh = $('#lb-stats'); sh.innerHTML = '';
    sh.append(stat('Busiest GPU', `${busiest} rows`, `a perfect split is 8 (dashed line)`));
    sh.append(stat('Step time vs perfect balance', `${(busiest / 8).toFixed(2)}×`, 'the others wait for the busiest'));
    sh.append(stat('Rows dropped by the capacity', `${dropped} of 32`, dropped ? 'those tokens skip that expert' : 'nothing dropped at this capacity'));
  }
  cf.addEventListener('input', draw); RT.on(draw); draw();
})();

// =================================================================== 5 · EP or TP for the experts
(() => {
  function draw() {
    const T = +$('#vs-t').value, W = 2 * 2 * D * FE;
    const rows = [
      ['Tokens on each GPU before the experts', `${fmt(4 * T)}: all of them`, `${fmt(T)}: its own`],
      ['Expert weights held', `${compact(W)}: a quarter of each of the 8 experts`, `${compact(W)}: 2 whole experts`],
      ['Expert products', '8 experts × 2, each [n × 512]·[512 × 256] and [n × 256]·[256 × 512]', '2 experts × 2, each [n × 512]·[512 × 1024] and [n × 1024]·[1024 × 512]'],
      ['Rows through the experts', `${fmt(8 * T)}, each a quarter as wide`, `about ${fmt(2 * T)} (depends on routing)`],
      ['Multiply-adds', compact(T * W), compact(T * W) + ' (on average)'],
      ['Communication', 'one all-reduce of 4T × 512', 'two all-to-alls of about 1.5T rows each'],
      ['Numbers sent', compact(1.5 * 4 * T * D), compact(2 * 1.5 * T * D)],
      ['With N GPUs (T per GPU)', 'all-reduce of N·T × 512: grows with N', 'about 2 × 2T (N−1)/N rows: nearly flat'],
      ['Hurt by uneven routing', 'No: every GPU does a quarter of every expert', 'Yes: the busiest GPU sets the pace'],
    ];
    $('#vs-tbl').innerHTML = '<tr><th>Per GPU, one MoE layer</th><th>TP inside every expert</th><th>EP: whole experts</th></tr>' + rows.map(([a, b, c]) => `<tr><td>${a}</td><td>${b}</td><td>${c}</td></tr>`).join('');
  }
  $('#vs-t').onchange = draw; draw();
})();

RT.bind();
MXB.chrome();
})();
