/* TEP explainer: figures. Plain script, uses window.MX (mx.js) and window.MXB (blocks.js) from ../sharding-kit/.
   One layer: MHA attention (512, 8 heads of 64) tensor parallel, then an MoE of 8 experts 512 → 1024 → 512, top-2, expert parallel; 4 GPUs; T tokens, 8 drawn. */
(() => {
'use strict';
const { s, h, txt, line, mat, outline, contract, arrow, pill, GPU } = MX;
const { FS, TR, owner } = MXB;
const $ = q => document.querySelector(q);
const N = 4, T = 8, E = 8, D = 512, FE = 1024;
const fmt = v => Math.round(v).toLocaleString('en-US');
const compact = v => v >= 1e9 ? +(v / 1e9).toFixed(v >= 1e10 ? 0 : 1) + 'G' : v >= 1e6 ? +(v / 1e6).toFixed(v >= 1e7 ? 0 : 1) + 'M' : v >= 1e3 ? +(v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + 'K' : String(Math.round(v));
const svgRoot = (host, w, hh) => { const el = s('svg', { viewBox: `0 0 ${w} ${hh}`, role: 'img' }); host.innerHTML = ''; host.append(el); return el; };
const chip = g => `<i style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${GPU(g)};vertical-align:-1px;margin-right:4px"></i>`;
const RT = MXB.routing(T, 'rand');
const usesGPU = (tk, g) => tk.top.some(e => owner(e) === g);

// =================================================================== 1 · the whole layer
(() => {
  const w5 = D * FS, wf = FE * FS, TH = T * TR;
  const st = { gpu: -1, sel: null };
  const moeTitles = {
    route: ['5  Router', 'the same scores on every GPU'], experts: ['6  Experts', 'pick my rows, run whole experts'],
    scatter: ['7  Scatter-add', 'one sparse partial sum per GPU'], ar2: ['8  All-reduce', 'add the 4 partial sums'],
  };
  const api = MXB.stepCanvas({
    p: 'tc', order: ['qkv', 'core', 'o', 'ar1', 'route', 'experts', 'scatter', 'ar2'], st, interval: 4600,
    controls: [{ key: 'gpu', label: 'Show', opts: [[-1, 'All GPUs'], [0, 'GPU 0'], [1, 'GPU 1'], [2, 'GPU 2'], [3, 'GPU 3']], refit: 1 }],
    extraBar: '<span class="ctl">Routing <span class="rt-tabs"></span></span><button class="btn rt-roll">Re-roll</button>',
    draw(fg, st) {
      const r = RT.r, G = st.gpu, X = MXB.ctx(fg, { tp: 1, G, sel: st.sel, T });
      const { W8, below, above } = X;
      const at = MXB.attention(X, { BY: 400 });

      // ---------------- 5 · router on the token band every GPU holds
      const bot1 = at.bottom, B2 = bot1 + 50 + 178 + 16 + w5;
      const xh2 = W8(170, B2, w5, TH, T, 8, () => 'n', null, 'route');
      const turnX = at.right + 60, gapY = bot1 + 30;
      arrow(fg, [[at.hres.r + 6, at.hres.cy], [turnX, at.hres.cy], [turnX, gapY], [36, gapY], [36, xh2.cy], [xh2.x - 6, xh2.cy]], { w: 2 });
      txt(fg, turnX - 10, gapY - 10, 'h goes on to the MoE block, on every GPU', { anchor: 'end', size: 13, muted: 1, sans: 1 });
      txt(fg, 46, xh2.cy - 8, 'RMSNorm', { size: 11, muted: 1, sans: 1 });
      below(xh2, 'x̂₂ = RMSNorm(h)', 'T × 512', 'same on every GPU', null);
      const wg = mat(fg, { x: xh2.r + 34, y: B2 - 16 - w5, w: 96, h: w5, rows: 8, cols: 8, fill: () => 'n', id: 'route' });
      for (let e = 0; e < E; e++) txt(fg, wg.x + (e + .5) * 12, B2 - 4.5, String(e), { anchor: 'middle', size: 8.5, muted: 1 });
      const S = mat(fg, { x: wg.x, y: B2, w: 96, h: TH, rows: T, cols: E, fill: (t, e) => r.tok[t].top.includes(e) ? owner(e) : 'n', dim: (t, e) => !r.tok[t].top.includes(e), dimOp: .4, id: 'route' });
      contract(fg, xh2, [wg], '512');
      above(wg, 'W_g', '512 × 8', 'copy on every GPU', 0, null);
      below(S, 'S = x̂₂ · W_g', 'T × 8', 'top 2 per row', null);
      for (let t = 0; t < T; t++) txt(fg, S.r + 5, S.cell(t, 0).y + 8, 't' + t, { size: 9, muted: 1 });
      ['Every GPU computes this same S.', 'No communication: they all agree', 'on the routing without talking.'].forEach((l, i) => txt(fg, S.r + 40, S.y + 14 + i * 17, l, { size: 13, sans: 1, muted: 1 }));

      // ---------------- 6, 7 · one row per GPU: two whole experts, then a sparse partial sum
      const maxN = Math.max(3, ...r.byE.map(a => a.length));
      const ABOVE = 16 + wf + 60, BELOW = Math.max(maxN * TR, TH) + 50 + 44, LH = ABOVE + BELOW + 40;
      const by0 = B2 + TH + 62 + 60 + 90 + ABOVE, by = g => by0 + g * LH;
      const SX = xh2.r - 10, CA = 440, CB = CA + 700 + 120, PX = CB + 700 + 130;
      const P = [], lanes = [];
      for (let g = 0; g < N; g++) {
        const lg = s('g', { style: G >= 0 && g !== G ? 'opacity:.18' : null }); fg.append(lg);
        const L = MXB.ctx(lg, { tp: 1, G: -1, T }), b = by(g);
        lg.append(s('circle', { cx: 46, cy: b + 18, r: 12, style: `fill:${GPU(g)}` }));
        txt(lg, 28, b + 60, 'GPU ' + g, { size: 22, weight: 700, sans: 1 });
        const mk = (e, x) => MXB.expertChain(L, { x, by: b, e, g, id: 'experts', rows: r.byE[e].map(a => ({ tag: 'n', label: 't' + a.t })) });
        const cA = mk(2 * g, CA), cB = mk(2 * g + 1, CB);
        const corrD = b + maxN * TR + 60, corrC = corrD + 14, pick = { dash: 1 };
        arrow(lg, [[SX, cA.Xe.cy], [CA - 30, cA.Xe.cy]], pick);
        arrow(lg, [[SX, corrD], [CB - 44, corrD], [CB - 44, cB.Xe.cy], [CB - 30, cB.Xe.cy]], pick);
        const pg = mat(lg, { x: PX, y: b, w: w5, h: TH, rows: T, cols: 8, fill: t => usesGPU(r.tok[t], g) ? g : 'e', pale: true, id: 'scatter' });
        for (let t = 0; t < T; t++) txt(lg, PX - 6, pg.cell(t, 0).y + 8, 't' + t, { anchor: 'end', size: 9, muted: !usesGPU(r.tok[t], g), weight: usesGPU(r.tok[t], g) ? 700 : 400 });
        arrow(lg, [[cA.Ye.r - 10, cA.Ye.b + 3], [cA.Ye.r - 10, corrC], [PX - 44, corrC], [PX - 44, pg.cy + 16], [PX - 26, pg.cy + 16]]);
        arrow(lg, [[cB.Ye.r + 4, cB.Ye.cy], [PX - 26, cB.Ye.cy]]);
        txt(lg, cB.Ye.r + 10, cB.Ye.cy - 7, '× gate', { size: 10.5, muted: 1, sans: 1 });
        const used = r.tok.filter(tk => usesGPU(tk, g)).length;
        L.below(pg, `P${MXB.SUB[g]}: GPU ${g}'s share`, 'T × 512, partial sum', `${T - used} of ${T} rows zero`, g);
        P.push(pg); lanes.push([b - ABOVE + 2, b + BELOW - 24]);
      }
      line(fg, SX, xh2.b + 50, SX, by(3) + maxN * TR + 60, 'stroke:var(--muted);stroke-width:1.6;stroke-dasharray:5 4');
      txt(fg, SX + 8, xh2.b + 90, 'each GPU picks the rows for its', { size: 12, muted: 1, sans: 1 });
      txt(fg, SX + 8, xh2.b + 106, 'experts from its own copy of x̂₂', { size: 12, muted: 1, sans: 1 });

      // ---------------- 8 · all-reduce of the sparse partial sums
      const out = W8(PX + w5 + 150, P[0].y, w5, TH, T, 8, () => 'n', null, 'ar2');
      below(out, 'out = h + Y', 'T × 512', 'same on every GPU', null);
      arrow(fg, [[out.r + 6, out.cy], [out.r + 60, out.cy]]); txt(fg, out.r + 66, out.cy + 4, 'next layer', { size: 11.5, muted: 1, sans: 1 });
      const pb = X.reduce(P, 'ar2', out, 'T × 512', ['ALL-REDUCE (sum)', '4 × (T × 512) → T × 512', 'zeros are sent too']);
      const top = by(0) - ABOVE - 80, bot = by(3) + BELOW - 10;
      const boxes = {
        ...at.boxes,
        route: [xh2.x - 56, S.r + 320, wg.y - 178, B2 + TH + 62],
        experts: [CA - 50, CB + 734, top, bot],
        scatter: [PX - 64, PX + w5 + 34, top, bot],
        ar2: [PX + w5 + 44, Math.max(out.r + 140, pb.r) + 20, top, bot],
      };
      return { boxes, WW: Math.max(boxes.ar2[1], at.boxes.ar1[1], turnX + 30) + 30, WH: bot + 30, lanes, laneStages: ['experts', 'scatter'] };
    },
    titles: () => ({ ...MXB.attnTitles(1), ...moeTitles }),
    info: () => {
      const r = RT.r, rows = [0, 1, 2, 3].map(g => r.byE[2 * g].length + r.byE[2 * g + 1].length), zeros = [0, 1, 2, 3].map(g => T - r.tok.filter(tk => usesGPU(tk, g)).length);
      return {
        ...MXB.attnInfo(1),
        route: ['5 · Router', 'x̂₂[T×512] · W_g[512×8] = S[T×8]; softmax; keep the top 2 of each row', 'Nothing: after the attention all-reduce every GPU has all T tokens and all of W_g', 'S [T×8], identical on all 4', 'None (each GPU repeats this small product)'],
        experts: ['6 · Experts', 'pick rows: X_e = x̂₂[tokens routed to e]; X_e[n_e×512] · W_up,e[512×1024] → GELU → · W_down,e[1024×512] = Y_e[n_e×512]', '<b>Expert</b> axis: 8 → 4 × 2 whole experts. The rows are picked from local memory, not sent.', `its 2 experts; rows for them: ${rows.map((n, g) => `GPU ${g}: ${n}`).join(', ')}`, 'None: every GPU already has every row'],
        scatter: ['7 · Scatter-add', 'P_g = zeros[T×512]; for each of its experts e and token t routed to e: P_g[t] += p_{t,e} · Y_e[t]', 'Nothing new', `P_g [T×512], zero in the rows of tokens that use none of its experts (${zeros.map((n, g) => `GPU ${g}: ${n}`).join(', ')} of ${T})`, 'None yet'],
        ar2: ['8 · All-reduce', 'Y = P₀ + P₁ + P₂ + P₃; then out = h + Y', 'Nothing: every GPU now holds the layer\'s output', 'out [T×512], identical on all 4', '<b>All-reduce</b> (sum) of T×512, the same collective as attention\'s, zero rows included'],
      };
    },
    cap: (st, id) => MXB.ATTN_CAP[id] || ({
      route: 'The attention all-reduce left every GPU with all <code>T</code> tokens, so every GPU scores all of them with its own copy of <code>W_g</code> and gets the same <code>S</code>. The coloured cells say which GPU holds each chosen expert. No GPU needs to tell another anything.',
      experts: 'Each GPU takes the rows routed to its two experts straight from its own copy of <code>x̂₂</code> (the dashed lines: no traffic) and runs each expert whole. This is where EP would need an all-to-all dispatch; TEP does not.',
      scatter: 'Each GPU multiplies its expert outputs by their gates and adds them into a <code>T × 512</code> buffer of zeros, at the rows of their tokens. Like a row-cut output in part 1, it is full size but only part of the answer. Most rows stay zero.',
      ar2: 'One <b>all-reduce</b> adds the four sparse partial sums, so every GPU gets the MoE output for every token. It is the same <code>T × 512</code> all-reduce as attention\'s: TEP needs two per layer and no all-to-all. It also sends the zero rows.',
    })[id],
    intro: () => 'The whole TEP layer. Attention is part 1 unchanged. The MoE then needs no all-to-all: every GPU already holds every token, picks out the rows for its own experts, and an all-reduce adds the results. Tip: pick a GPU under <b>Show</b> to zoom steps 6 and 7 into its row.',
    mode: () => `TEP 4, ${({ bal: 'balanced', rand: 'random', skew: 'skewed' })[RT.mode]} routing`,
    sum: '#tc-sum', sumTitle: '#tc-sum-t',
  });
  RT.on(() => api.rebuild());
})();

// =================================================================== 2 · the MoE output as a sum of sparse partial sums
(() => {
  const host = $('#sp-svg'), note = $('#sp-note');
  let ft = 3;
  function draw() {
    const r = RT.r, S = svgRoot(host, 940, 250), w = 140, hh = 80, y0 = 70, gap = 44, tk = r.tok[ft];
    const pm = [0, 1, 2, 3].map(g => {
      const x = 30 + g * (w + gap);
      const m = mat(S, { x, y: y0, w, h: hh, rows: T, cols: 8, tag: 'p', fill: t => usesGPU(r.tok[t], g) ? g : 'e', pale: true, dim: t => t !== ft && usesGPU(r.tok[t], g), dimOp: .25 });
      MXB.dotRect(S, x, y0 - 24, g); txt(S, x + 13, y0 - 15, `P${MXB.SUB[g]} from GPU ${g}`, { size: 12, weight: 700 });
      const used = r.tok.filter(t2 => usesGPU(t2, g)).length;
      txt(S, x, y0 + hh + 18, `${used} of ${T} rows used`, { size: 10.5, muted: 1 });
      txt(S, x + w + gap / 2, y0 + hh / 2 + 6, g < 3 ? '+' : '=', { anchor: 'middle', size: 22, weight: 700 });
      outline(S, m, ft, 0, ft, 7, { w: 1.8 });
      return m;
    });
    const Y = mat(S, { x: 30 + 4 * (w + gap), y: y0, w, h: hh, rows: T, cols: 8, tag: 'p', fill: () => 'n' });
    txt(S, Y.x, y0 - 15, 'Y, on every GPU', { size: 12, weight: 700 }); outline(S, Y, ft, 0, ft, 7, { w: 1.8 });
    for (let t = 0; t < T; t++) txt(S, 24, pm[0].cell(t, 0).y + 8, 't' + t, { anchor: 'end', size: 9, muted: 1 });
    const [a, b] = tk.top, [p1, p2] = tk.gate, gs = [...new Set(tk.top.map(owner))];
    txt(S, 30, 205, `Row t${ft}: Y[t${ft}] = ${p1.toFixed(2)} · E${a}(x̂[t${ft}])  +  ${p2.toFixed(2)} · E${b}(x̂[t${ft}])`, { size: 13, weight: 700 });
    txt(S, 30, 228, gs.length === 1 ? `Both experts are on GPU ${gs[0]}: it adds both terms itself, and the other 3 GPUs send zeros for this row.` : `GPU ${owner(a)} adds the first term and GPU ${owner(b)} the second; the other 2 GPUs send zeros for this row.`, { size: 12.5, sans: 1 });
    const nz = [0, 1, 2, 3].reduce((acc, g) => acc + r.tok.filter(t2 => usesGPU(t2, g)).length, 0);
    note.innerHTML = `Across the four partial sums, <b>${nz} of ${4 * T}</b> rows hold something; the other <b>${4 * T - nz}</b> are zeros that the all-reduce still carries. With top-2 of 8 experts and 2 experts per GPU, a token uses a given GPU with probability 13/28, so on average a bit over half of every GPU's rows are zero. An all-to-all would move only the useful rows, but TEP already has all the tokens on every GPU, and one all-reduce is simpler and well optimised.`;
  }
  host.addEventListener('pointermove', e => { const d = e.target.dataset; if (!d || !d.m) return; const t = +d.r; if (t !== ft) { ft = t; draw(); } });
  RT.on(draw); draw();
})();

// =================================================================== 3 · TEP, DEP or plain TP
(() => {
  function draw() {
    const T_ = +$('#cm-t').value, attnW = 4 * D * D, expW = 2 * 2 * D * FE;
    const tp = 2 * 1.5 * T_ * D, dep = 2 * (T_ / N) * 2 * .75 * D;
    const rows = [
      ['Attention', 'tensor parallel: 2 heads', 'tensor parallel: 2 heads', 'data parallel: all 8 heads, its own requests'],
      ['MoE', 'every expert cut into 4', '2 whole experts', '2 whole experts'],
      ['Tokens on each GPU', `${fmt(T_)}: all`, `${fmt(T_)}: all`, `${fmt(T_ / N)}: its own`],
      ['Attention weights held', compact(attnW / N), compact(attnW / N), compact(attnW) + ' (a full copy)'],
      ['Expert weights held', compact(expW), compact(expW), compact(expW)],
      ['KV cache per GPU', '2 of 8 heads, every request', '2 of 8 heads, every request', 'all 8 heads, its own requests'],
      ['Expert products', '8 experts × [n × 512]·[512 × 256] …', '2 experts × [n × 512]·[512 × 1024] …', '2 experts × [n × 512]·[512 × 1024] …'],
      ['Collectives per layer', '2 all-reduces', '2 all-reduces', '2 all-to-alls'],
      ['Numbers sent', compact(tp), compact(tp), compact(dep)],
      ['Repeated on every GPU', 'norms, residual adds, router', 'norms, residual adds, router', 'nothing'],
      ['Hurt by uneven routing', 'no', 'yes: busiest GPU sets the pace', 'yes, plus uneven requests per GPU'],
    ];
    $('#cm-tbl').innerHTML = '<tr><th>Per GPU, one layer</th><th>TP</th><th>TEP</th><th>DEP</th></tr>' + rows.map(rw => `<tr><td>${rw[0]}</td>${rw.slice(1).map((v, i) => `<td${i === 1 ? ' style="background:var(--accent-soft)"' : ''}>${v}</td>`).join('')}</tr>`).join('');
    const bars = $('#cm-bars'); bars.innerHTML = '';
    [['TP', tp], ['TEP', tp], ['DEP', dep]].forEach(([l, v]) => bars.append(h('div', { class: 'bar-row' + (l === 'TEP' ? ' on' : '') },
      h('span', {}, l), h('div', { class: 'trk' }, h('i', { style: `width:${v / tp * 100}%;background:${l === 'TEP' ? 'var(--accent)' : 'var(--neutral-s)'}` })), h('span', { class: 'val' }, `${compact(v)} numbers`))));
  }
  $('#cm-t').onchange = draw; draw();
})();

RT.bind();
MXB.chrome();
})();
