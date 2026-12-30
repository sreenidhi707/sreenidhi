/* Kimi K3.1 inference explorer: interactive labs (router, KDA, Attention Residuals, compute & memory, parameters).
   Simulated scores and toy memories are labelled as such; every model number comes from model.js / graph.js. */
(function () {
  'use strict';
  const M = window.KK31, G = window.KK31_GRAPH, C = M.C, P = M.P, F = M.fmt, K = M.cost, HW = M.HW;
  const $ = s => document.querySelector(s);
  const $$ = s => Array.from(document.querySelectorAll(s));
  const reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const dur = ms => (reduce ? 0 : ms);
  const TT = {
    show(html, ev) { const e = $('#tt'); if (!e) return; e.innerHTML = html; e.style.display = 'block'; this.move(ev); },
    move(ev) {
      const e = $('#tt'); if (!e) return;
      e.style.left = Math.max(4, Math.min(window.innerWidth - e.offsetWidth - 10, ev.clientX + 14)) + 'px';
      e.style.top = Math.max(4, Math.min(window.innerHeight - e.offsetHeight - 10, ev.clientY + 14)) + 'px';
    },
    hide() { const e = $('#tt'); if (e) e.style.display = 'none'; },
  };
  const logTicks = (a, b) => { const t = []; for (let e = Math.ceil(Math.log10(a)); e <= Math.floor(Math.log10(b)); e++) t.push(Math.pow(10, e)); return t; };
  const ctxOf = (B, S, L) => ({ B, S, L, T: B * S, K: Math.min(C.idxTopk, L), mode: S === 1 ? 'decode' : 'prefill' });
  const tile = (v, k, d) => '<div class="stat"><div class="v">' + v + '</div><div class="k">' + k + '</div>' + (d ? '<div class="d">' + d + '</div>' : '') + '</div>';
  const logspace = (a, b, n) => d3.range(0, n + 1).map(i => Math.exp(Math.log(a) + i / n * (Math.log(b) - Math.log(a))));
  const fmtL = v => (v >= 1048576 ? v / 1048576 + 'M' : v >= 1024 ? v / 1024 + 'K' : String(v));
  const pct = (x, d) => (x * 100).toFixed(d == null ? 1 : d) + '%';
  const TITLES = { dw1: 'Dense FFN gate_proj (layer 0)', dw3: 'Dense FFN up_proj (layer 0)', dact: 'Dense SiTU-GLU (layer 0)', dw2: 'Dense FFN down_proj (layer 0)' };
  const titleOf = id => (G.info[id] && G.info[id].title) || TITLES[id] || id;
  const segInit = (sel, fn) => $$(sel + ' button').forEach(b => {
    b.onclick = () => { $$(sel + ' button').forEach(x => x.classList.toggle('on', x === b)); fn(b.dataset.v); };
  });

  function lazy(id, build) {
    let api = null;
    return {
      show(c, s) {
        const root = $('#view-' + id);
        if (!root) return;
        if (!api) api = build(root, c, s) || {};
        if (api.update) api.update(c, s);
        if (api.enter) api.enter();
      },
      update(c, s) { if (api && api.update) api.update(c, s); },
    };
  }
  function chart(sel, W, H, m) {
    const svg = d3.select(sel);
    return { svg, W, H, m, gx: svg.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (H - m.b) + ')'), gy: svg.append('g').attr('class', 'axis').attr('transform', 'translate(' + m.l + ',0)'), body: svg.append('g') };
  }
  function axisLabels(ch, xl, yl) {
    ch.svg.append('text').attr('x', (ch.W + ch.m.l) / 2).attr('y', ch.H - 5).attr('text-anchor', 'middle').text(xl);
    ch.svg.append('text').attr('transform', 'translate(13,' + (ch.H / 2) + ') rotate(-90)').attr('text-anchor', 'middle').text(yl);
  }
  // draw (or redraw) a line path that animates its stroke on first draw
  function pathLine(g, pts, colr, o) {
    o = o || {};
    const p = g.append('path').attr('d', d3.line()(pts)).style('fill', 'none').style('stroke', colr).style('stroke-width', o.w || 2.5)
      .style('stroke-dasharray', o.dash || null).style('opacity', o.op || 1);
    return p;
  }
  function vline(ch, x, colr, op) {
    return ch.body.append('line').attr('x1', x).attr('x2', x).attr('y1', ch.m.t).attr('y2', ch.H - ch.m.b).style('stroke', colr || 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', op || 0.5);
  }
  // hover readout for log-x line charts: fns = [[name, f, colour, unit]]
  function hoverLog(ch, x, fns, xname, xfmt) {
    ch.svg.selectAll('.hov').remove();
    const ov = ch.svg.append('rect').attr('class', 'hov').attr('x', ch.m.l).attr('y', ch.m.t).attr('width', ch.W - ch.m.l - ch.m.r).attr('height', ch.H - ch.m.t - ch.m.b).style('fill', 'transparent');
    const cur = ch.svg.append('line').attr('class', 'hov').attr('y1', ch.m.t).attr('y2', ch.H - ch.m.b).style('stroke', 'var(--faint)').style('opacity', 0).style('pointer-events', 'none');
    ov.on('mousemove', ev => {
      const [mx] = d3.pointer(ev, ch.svg.node());
      const v = x.invert(mx);
      cur.attr('x1', mx).attr('x2', mx).style('opacity', 0.8);
      TT.show('<b>' + xname + ' = ' + (xfmt ? xfmt(v) : F.int(v)) + '</b>' + fns().map(f => '<br><span style="color:' + f[2] + '">■</span> ' + f[0] + ': <b class="mono">' + F.si(f[1](v), f[3]) + '</b>').join(''), ev);
    }).on('mouseleave', () => { cur.style('opacity', 0); TT.hide(); });
    return ov;
  }
  // a small play/pause/step controller
  function stepper(opts) {
    const s = { i: opts.start == null ? -1 : opts.start, playing: false, timer: null };
    const btn = $(opts.play);
    function go(i, anim) { s.i = Math.max(opts.min == null ? -1 : opts.min, Math.min(opts.max(), i)); opts.render(s.i, anim !== false); }
    function pause() { s.playing = false; clearTimeout(s.timer); if (btn) btn.textContent = '▶ Play'; }
    function play() {
      s.playing = true; if (btn) btn.textContent = '❚❚ Pause';
      if (s.i >= opts.max()) go(opts.min == null ? -1 : opts.min, false);
      const tick = () => {
        if (!s.playing) return;
        if (s.i >= opts.max()) { pause(); return; }
        go(s.i + 1);
        s.timer = setTimeout(tick, opts.delay ? opts.delay(s.i) : 1600);
      };
      s.timer = setTimeout(tick, opts.first || 300);
    }
    if (btn) btn.onclick = () => (s.playing ? pause() : play());
    if (opts.next) $(opts.next).onclick = () => { pause(); go(s.i + 1); };
    if (opts.prev) $(opts.prev).onclick = () => { pause(); go(s.i - 1); };
    if (opts.reset) $(opts.reset).onclick = () => { pause(); go(opts.min == null ? -1 : opts.min); };
    return { s, go, play, pause };
  }

  // =====================================================================================
  // Router lab
  // =====================================================================================
  function buildRouter(root) {
    root.innerHTML = `<div class="lab">
      <h1>Router lab</h1>
      <p class="lede">Every MoE layer of Kimi K3.1 (layers 1–92) picks 16 of its 896 routed experts for each token. The router is one linear layer W<sub>g</sub> [7168 × 896] evaluated in fp32 on the full-width hidden vector, a <b>sigmoid</b> per expert, a frozen balancing bias that only influences <i>which</i> experts win, a top-16 over all 896 experts (no expert groups), and weights taken from the unbiased scores, renormalized to sum to 1 (routed_scaling_factor = 1.0). The affinities below are <b>simulated</b> (random scores plus a few popular experts); the steps are the real ones.</p>
      <div class="card">
        <div class="card-h">
          <div><h2>Route one token</h2><p class="sub">896 experts as a 28 × 32 grid, one cell each. Colour shows the quantity of the current step (viridis: dark = low, yellow = high). Hover a cell for its numbers.</p></div>
          <div class="btns"><button class="btn" id="rl-new">New token</button><button class="btn" id="rl-prev" title="Previous step">◀</button><button class="btn primary" id="rl-play">▶ Play</button><button class="btn" id="rl-next" title="Next step">▶|</button></div>
        </div>
        <div class="narr" id="rl-narr"></div>
        <svg class="chart" id="rl-grid" viewBox="0 0 900 548"></svg>
        <div class="inline-ctl">
          <label>router confidence (logit spread) <input type="range" id="rl-sharp" min="40" max="200" value="100"></label><span class="pill" id="rl-sharpv"></span>
          <label>popular-expert boost <input type="range" id="rl-skew" min="0" max="250" value="120"></label><span class="pill" id="rl-skewv"></span>
        </div>
        <div class="row2">
          <div><h3 id="rl-wh">Scores of the chosen experts</h3><svg class="chart" id="rl-w" viewBox="0 0 440 250"></svg></div>
          <div><h3>What this step computes</h3><div class="math" id="rl-math"></div></div>
        </div>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>Load over a batch: what the bias is for</h2><p class="sub">Route T simulated tokens and count how many land on each expert (n<sub>i</sub>). The mean is 16T / 896. Without a bias, the popular experts are swamped and many others sit idle; the busiest expert sets the pace of the whole layer. The bias was set while pre-training K3 by <b>Quantile Balancing</b> and is frozen at inference. Here a <b>simplified stand-in</b> fits it on 2,048 separate simulated tokens: for each expert, the bias is the 16/896-quantile of the margin it would need to enter the top-16, refined three times.</p></div>
          <div class="seg" id="lb-mode"><button data-v="0">no bias</button><button data-v="1" class="on">with balancing bias</button></div>
        </div>
        <div class="inline-ctl">
          <label>tokens T <input type="range" id="lb-T" min="6" max="14" step="1" value="11"></label><span class="pill" id="lb-Tv"></span>
          <label class="chk"><input type="checkbox" id="lb-sort"> sort experts by load</label>
        </div>
        <svg class="chart" id="lb-hist" viewBox="0 0 900 290"></svg>
        <div class="stats" id="lb-stats"></div>
      </div>
      <div class="card">
        <h2>Why the experts work in a 3,584-wide latent</h2>
        <p class="sub">K3.1’s “Stable LatentMoE” projects the token from 7,168 down to a 3,584-wide latent once (W<sub>down</sub>, bf16), sends only the latent to the 16 experts, combines their outputs in the latent, normalizes, and projects back up once. Below: the same 16 experts if they worked on the full 7,168-wide vector (a hypothetical design, for comparison).</p>
        <svg class="chart" id="lt-svg" viewBox="0 0 900 330"></svg>
        <p class="small muted">Dispatch and combine bytes assume 2-byte (bf16) activations; an FP8 dispatch halves both columns. Expert bytes use MXFP4 storage, 4.25 bits per weight (4-bit values + one E8M0 scale per 32). The latent projections cost 2 × 3584 × 7168 = 51.4M bf16 weights per layer, paid once per token, not per expert. Full-width numbers are derived, not published.</p>
      </div>
    </div>`;

    const NE = C.experts, TK = C.topk, COLS = 32;
    const st = { skew: 1.2, sharp: 1.0, seed: 1, stage: 0, lbExp: 11, lbMode: 1, sort: false };
    // ---- simulation
    function popularity() {
      const r = M.mulberry32(4242);
      st.pop = new Float64Array(NE);
      for (let i = 0; i < NE; i++) st.pop[i] = 0.25 * M.gauss(r);
      // a few popular experts
      for (let j = 0; j < 14; j++) st.pop[Math.floor(r() * NE)] += st.skew * (0.6 + 0.6 * r());
    }
    function logitsInto(r, out) { for (let i = 0; i < NE; i++) out[i] = -2.6 + st.sharp * (st.pop[i] + M.gauss(r)); return out; }
    // index list of the k largest entries of a (by value)
    function topIdx(a, k) {
      const idx = [], val = [];
      for (let i = 0; i < a.length; i++) {
        const v = a[i];
        if (idx.length < k) { let j = idx.length; idx.push(i); val.push(v); while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; } val[j] = v; idx[j] = i; }
        else if (v > val[k - 1]) { let j = k - 1; while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; } val[j] = v; idx[j] = i; }
      }
      return { idx, val };
    }
    function fitBias() {
      // simplified quantile balancing on separate calibration tokens
      const N = 2048, r = M.mulberry32(9001), q = TK / NE;
      const S = []; const lg = new Float64Array(NE);
      for (let t = 0; t < N; t++) { logitsInto(r, lg); S.push(Float64Array.from(lg, M.sigmoid)); }
      const e = new Float64Array(NE), sb = new Float64Array(NE), th = new Float64Array(N);
      const cols = Array.from({ length: NE }, () => new Float64Array(N));
      for (let it = 0; it < 4; it++) {
        for (let t = 0; t < N; t++) {
          const s = S[t];
          for (let i = 0; i < NE; i++) sb[i] = s[i] + e[i];
          th[t] = topIdx(sb, TK).val[TK - 1];
        }
        for (let i = 0; i < NE; i++) { const col = cols[i]; for (let t = 0; t < N; t++) col[t] = th[t] - S[t][i]; col.sort(); }
        // expert i wins token t when s_i(t) + e_i ≥ θ_t, so the q-quantile of θ_t − s_i(t) gives it a share q of the tokens
        for (let i = 0; i < NE; i++) { const tgt = d3.quantileSorted(cols[i], q); e[i] = it === 0 ? tgt : 0.5 * e[i] + 0.5 * tgt; }
      }
      // centre the bias (only differences matter for selection)
      const m = d3.mean(e);
      st.bias = Float64Array.from(e, v => v - m);
    }
    function token() {
      const r = M.mulberry32(1000 + st.seed * 7919);
      st.lg = logitsInto(r, new Float64Array(NE));
      st.s = Float64Array.from(st.lg, M.sigmoid);
      st.sb = Float64Array.from(st.s, (v, i) => v + st.bias[i]);
      const top = topIdx(st.sb, TK), plain = topIdx(st.s, TK);
      st.idx = top.idx;
      st.raw = st.idx.map(i => st.s[i]);
      st.sum = d3.sum(st.raw);
      st.w = st.raw.map(v => v / st.sum);
      st.sel = new Map(st.idx.map((i, k) => [i, k]));
      st.plain = new Set(plain.idx);
      st.gained = st.idx.filter(i => !st.plain.has(i));
      st.lost = plain.idx.filter(i => !st.sel.has(i));
    }

    // ---- grid
    const pitchX = 28, pitchY = 15, cw = 26, chh = 13, x0 = 2, y0 = 30;
    const cx = i => x0 + (i % COLS) * pitchX, cy = i => y0 + Math.floor(i / COLS) * pitchY;
    const svg = d3.select('#rl-grid');
    svg.append('text').attr('x', x0).attr('y', 18).text('expert 0 → 895, 32 per row, 28 rows');
    const legendT = svg.append('text').attr('x', 896).attr('y', 18).attr('text-anchor', 'end').attr('class', 'mono');
    const gCells = svg.append('g'), gMarks = svg.append('g'), gLines = svg.append('g'), gTop = svg.append('g');
    const cells = gCells.selectAll('rect').data(d3.range(NE)).join('rect')
      .attr('x', cx).attr('y', cy).attr('width', cw).attr('height', chh).attr('rx', 2.5).style('fill', 'var(--bg2)')
      .on('mousemove', (ev, i) => {
        const k = st.sel.get(i);
        TT.show('<b>expert ' + i + '</b><br>logit ' + st.lg[i].toFixed(3) + '<br>s = σ(logit) = ' + st.s[i].toFixed(4) + '<br>bias e = ' + (st.bias[i] >= 0 ? '+' : '') + st.bias[i].toFixed(4) +
          '<br>s + e = ' + st.sb[i].toFixed(4) + (k != null ? '<br><b style="color:var(--accent)">selected, rank ' + (k + 1) + '</b> · weight ' + st.w[k].toFixed(4) : '') +
          (st.lost.includes(i) ? '<br><span style="color:var(--comm-s)">would win without the bias</span>' : ''), ev);
      }).on('mouseleave', () => TT.hide());
    const ranks = gTop.selectAll('text').data(d3.range(TK)).join('text')
      .attr('text-anchor', 'middle').style('font', '700 9.5px var(--mono)').style('fill', '#fff').style('pointer-events', 'none');
    const gridBottom = y0 + 28 * pitchY;   // 450

    // ---- weights chart
    const W = 440, H = 250, m = { l: 44, r: 10, t: 24, b: 38 };
    const wsvg = d3.select('#rl-w');
    const wx = d3.scaleBand().domain(d3.range(TK)).range([m.l, W - m.r]).padding(0.22);
    const wy = d3.scaleLinear().range([H - m.b, m.t]);
    const wAxis = wsvg.append('g').attr('class', 'axis').attr('transform', 'translate(' + m.l + ',0)');
    wsvg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', H - m.b).attr('y2', H - m.b).style('stroke', 'var(--line)');
    const wBars = wsvg.append('g').selectAll('rect').data(d3.range(TK)).join('rect').attr('x', k => wx(k)).attr('width', wx.bandwidth()).attr('rx', 2)
      .attr('y', H - m.b).attr('height', 0).style('fill', 'var(--route-s)')
      .on('mousemove', (ev, k) => TT.show('<b>rank ' + (k + 1) + ' · expert ' + st.idx[k] + '</b><br>s = ' + st.raw[k].toFixed(4) + '<br>s + e = ' + st.sb[st.idx[k]].toFixed(4) + '<br>weight w = ' + st.w[k].toFixed(4), ev)).on('mouseleave', () => TT.hide());
    const wTick = wsvg.append('g').selectAll('line').data(d3.range(TK)).join('line').attr('x1', k => wx(k) - 2).attr('x2', k => wx(k) + wx.bandwidth() + 2).style('stroke', 'var(--ink)').style('stroke-width', 1.5).style('opacity', 0);
    const wLab = wsvg.append('g').selectAll('text').data(d3.range(TK)).join('text').attr('x', k => wx(k) + wx.bandwidth() / 2).attr('y', H - m.b + 13).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '8.5px');
    wsvg.append('text').attr('x', (W + m.l) / 2).attr('y', H - 4).attr('text-anchor', 'middle').text('chosen experts, by rank (number = expert id)');
    const wCap = wsvg.append('text').attr('x', m.l).attr('y', 12).attr('class', 'lbl');

    function setBars(kind, t) {
      const vals = kind === 'none' ? null : kind === 'w' ? st.w : st.raw;
      wy.domain([0, kind === 'w' ? Math.max(0.12, d3.max(st.w)) * 1.15 : 1]).nice();
      wAxis.transition(t).call(d3.axisLeft(wy).ticks(5));
      wBars.transition(t).attr('y', k => wy(vals ? vals[k] : 0)).attr('height', k => wy(0) - wy(vals ? vals[k] : 0))
        .style('fill', kind === 'w' ? 'var(--accent)' : 'var(--route-s)');
      wTick.transition(t).attr('y1', k => wy(Math.max(0, st.sb[st.idx[k]]))).attr('y2', k => wy(Math.max(0, st.sb[st.idx[k]]))).style('opacity', kind === 's' ? 0.9 : 0);
      wLab.text(k => (vals ? st.idx[k] : ''));
      wCap.text(kind === 'none' ? 'appears once the top-16 are chosen (step 4)' : kind === 's' ? 'bars: sigmoid scores s · ticks: s + e used for ranking · Σ s = ' + st.sum.toFixed(3)
        : 'weights w = s / Σ s · Σ w = ' + d3.sum(st.w).toFixed(3));
      $('#rl-wh').textContent = kind === 'w' ? 'Mixing weights of the 16 chosen experts' : 'Scores of the 16 chosen experts';
    }

    const TOTAL = 6;
    function render(animate) {
      const sg = st.stage;
      const t = d3.transition().duration(animate ? dur(650) : 0);
      const vals = sg === 0 ? st.lg : sg === 1 ? st.s : st.sb;
      const ext = d3.extent(vals);
      const col = d3.scaleSequential(d3.interpolateViridis).domain(ext);
      legendT.text(['colour = logit', 'colour = s = σ(logit)', 'colour = s + e (biased score)', 'colour = s + e · ringed = top-16', 'colour = s + e · ringed = top-16', 'ringed = the 16 experts this token visits'][sg] + ' · range ' + ext[0].toFixed(2) + ' … ' + ext[1].toFixed(2));
      cells.style('stroke', i => (sg >= 3 && st.sel.has(i) ? 'var(--accent)' : 'none')).style('stroke-width', 2.5);
      cells.transition(t).style('fill', i => col(vals[i])).style('opacity', i => (sg >= 3 && !st.sel.has(i) ? (st.lost.includes(i) ? 0.7 : 0.25) : 1));
      ranks.attr('x', k => cx(st.idx[k]) + cw / 2).attr('y', k => cy(st.idx[k]) + chh - 3).text(k => (sg >= 3 ? k + 1 : ''));
      // bias markers: experts whose selection the bias changed
      gMarks.selectAll('*').remove();
      if (sg >= 2 && sg <= 4) {
        st.lost.forEach(i => gMarks.append('rect').attr('x', cx(i) - 1.5).attr('y', cy(i) - 1.5).attr('width', cw + 3).attr('height', chh + 3).attr('rx', 3)
          .style('fill', 'none').style('stroke', 'var(--comm-s)').style('stroke-width', 1.6).style('stroke-dasharray', '3 2').style('pointer-events', 'none'));
        if (sg === 2) st.gained.forEach(i => gMarks.append('rect').attr('x', cx(i) - 1.5).attr('y', cy(i) - 1.5).attr('width', cw + 3).attr('height', chh + 3).attr('rx', 3)
          .style('fill', 'none').style('stroke', 'var(--blue)').style('stroke-width', 1.6).style('stroke-dasharray', '3 2').style('pointer-events', 'none'));
      }
      gLines.selectAll('*').remove();
      if (sg >= 5) {
        const tx = 300, ty = 500;
        st.idx.forEach((i, k) => {
          const x1 = cx(i) + cw / 2, y1 = cy(i) + chh;
          const p = gLines.append('path').attr('d', 'M' + tx + ',' + (ty - 14) + ' C' + tx + ',' + (ty - 60) + ' ' + x1 + ',' + (y1 + 60) + ' ' + x1 + ',' + y1)
            .style('fill', 'none').style('stroke', 'var(--accent)').style('stroke-width', 1 + 10 * st.w[k]).style('opacity', 0.8).style('pointer-events', 'none');
          const len = p.node().getTotalLength();
          p.attr('stroke-dasharray', len).attr('stroke-dashoffset', len).transition().delay(dur(k * 50)).duration(dur(700)).attr('stroke-dashoffset', 0);
        });
        gLines.append('circle').attr('cx', tx).attr('cy', ty).attr('r', 14).style('fill', 'var(--accent)');
        gLines.append('text').attr('x', tx - 22).attr('y', ty - 2).attr('text-anchor', 'end').attr('class', 'lbl').text('latent z = W_down · x');
        gLines.append('text').attr('x', tx - 22).attr('y', ty + 13).attr('text-anchor', 'end').attr('class', 'mono').text('[3584] bf16, sent to 16 experts');
        gLines.append('path').attr('d', 'M' + (tx + 15) + ',' + ty + ' L620,' + ty).style('stroke', 'var(--gemm-s)').style('stroke-width', 3).style('fill', 'none');
        gLines.append('rect').attr('x', 620).attr('y', ty - 17).attr('width', 276).attr('height', 34).attr('rx', 7).style('fill', 'var(--gemm-f)').style('stroke', 'var(--gemm-s)');
        gLines.append('text').attr('x', 758).attr('y', ty - 2).attr('text-anchor', 'middle').attr('class', 'lbl').text('2 shared experts (fused, 6,144 wide)');
        gLines.append('text').attr('x', 758).attr('y', ty + 11).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '10px').text('full-width x [7168] · weight 1, no gate');
      }
      const tw = d3.transition().duration(animate ? dur(700) : 0);
      setBars(sg < 3 ? 'none' : sg === 3 ? 's' : 'w', tw);
      $('#rl-narr').innerHTML = '<b class="stepn">' + (sg + 1) + ' / ' + TOTAL + '</b>' + narration(sg);
      $('#rl-math').innerHTML = mathFor(sg);
    }
    function narration(sg) {
      const i0 = st.idx[0];
      switch (sg) {
        case 0: return '<b>Logits.</b> One GEMM on the full-width hidden vector: logits = x · W<sub>g</sub>, [7168] → [896], in fp32. Bright cells are experts this token has a high affinity for; the 14 popular experts tend to be bright for every token.';
        case 1: return '<b>Sigmoid.</b> Each logit goes through its own sigmoid, s = σ(logit) ∈ (0, 1). Unlike a softmax, the experts do not compete here: one expert’s score does not push another’s down, and the 896 scores do not sum to 1 (here Σ s = ' + d3.sum(st.s).toFixed(1) + ').';
        case 2: return '<b>Add the balancing bias.</b> s<sub>b</sub> = s + e, with e = e_score_correction_bias [896], fp32, frozen. Popular experts carry a negative bias, rarely chosen experts a positive one. ' +
          (st.lost.length ? 'For this token the bias swaps ' + st.lost.length + ' expert' + (st.lost.length > 1 ? 's' : '') + ' out (red dashes: ' + st.lost.join(', ') + ') for ' + st.gained.join(', ') + ' (blue dashes).' : 'For this token it does not change the winners.') + ' The bias changes <i>selection only</i>.';
        case 3: return '<b>Top-16 over all 896.</b> The 16 largest s + e win, numbered by rank. K3.1 has no expert groups (n_group = 1), so any 16 experts can be chosen together. Bars below: the sigmoid scores s of the winners, with s + e as ticks.';
        case 4: return '<b>Weights.</b> The weights use the <i>unbiased</i> scores: w = s[idx] / Σ s[idx], times routed_scaling_factor = 1.0, so they sum to exactly 1. Expert ' + i0 + ' (rank 1) gets ' + st.w[0].toFixed(3) + '; the smallest weight is ' + d3.min(st.w).toFixed(3) + '.';
        default: return '<b>Dispatch.</b> The token is first projected into the 3,584-wide latent (routed_expert_down_proj); the latent, not x, travels to the 16 experts (line width = weight). Their outputs are combined in the latent with these weights, normalized, projected back to 7,168 and added to the output of the two shared experts, which every token uses with weight 1.';
      }
    }
    function mathFor(sg) {
      const i0 = st.idx[0];
      return [
        'logits[i] = Σ<sub>c</sub> x[c] · W<sub>g</sub>[c, i] &nbsp;(7,168 MACs × 896)<br>expert ' + i0 + ': logit = ' + st.lg[i0].toFixed(4) + '<br>FLOPs: 2 × 7168 × 896 = ' + F.si(2 * C.d * NE, 'FLOP'),
        's[i] = 1 / (1 + e<sup>−logit[i]</sup>)<br>expert ' + i0 + ': s = ' + st.s[i0].toFixed(4) + '<br>mean s over 896 = ' + d3.mean(st.s).toFixed(4),
        's<sub>b</sub>[i] = s[i] + e[i]<br>expert ' + i0 + ': ' + st.s[i0].toFixed(4) + ' + (' + st.bias[i0].toFixed(4) + ') = ' + st.sb[i0].toFixed(4) + '<br>bias range here: ' + d3.min(st.bias).toFixed(3) + ' … +' + d3.max(st.bias).toFixed(3) + ' (simulated)',
        'idx = top-16(s<sub>b</sub>)<br>= [' + st.idx.join(', ') + ']<br>experts changed by the bias: ' + (st.gained.length ? st.gained.join(', ') : 'none'),
        'w<sub>k</sub> = s[idx<sub>k</sub>] / (Σ<sub>j</sub> s[idx<sub>j</sub>] + 10<sup>−20</sup>) × 1.0<br>Σ s[idx] = ' + st.sum.toFixed(4) + '<br>w = [' + st.w.slice(0, 6).map(v => v.toFixed(3)).join(', ') + ', …] · Σ w = ' + d3.sum(st.w).toFixed(3),
        'z = W<sub>down</sub> x &nbsp;[3584]<br>u = Σ<sub>k</sub> w<sub>k</sub> · E<sub>idx k</sub>(z) &nbsp;[3584]<br>y = W<sub>up</sub> RMSNorm(u) + Shared(x) &nbsp;[7168]<br>16 × 33.0M = 528M expert weights out of 29.6B in the layer',
      ][sg];
    }
    const ctl = stepper({ play: '#rl-play', next: '#rl-next', prev: '#rl-prev', min: 0, start: 0, max: () => TOTAL - 1, render: (i, a) => { st.stage = i; render(a); }, delay: () => 2700, first: 1500 });
    $('#rl-new').onclick = () => { ctl.pause(); st.seed++; token(); ctl.go(0); ctl.play(); };
    let slTimer = 0;
    const labels = () => { $('#rl-skewv').textContent = '+' + st.skew.toFixed(2); $('#rl-sharpv').textContent = '× ' + st.sharp.toFixed(2); };
    const onSlide = () => {
      st.skew = +$('#rl-skew').value / 100; st.sharp = +$('#rl-sharp').value / 100; labels();
      clearTimeout(slTimer);
      slTimer = setTimeout(() => { popularity(); fitBias(); token(); render(true); runLB(); }, 200);
    };
    $('#rl-skew').oninput = onSlide; $('#rl-sharp').oninput = onSlide;
    labels();

    // ---- load histogram
    const HW_ = 900, HH = 290, hm = { l: 50, r: 10, t: 18, b: 40 };
    const hsvg = d3.select('#lb-hist');
    const hx = d3.scaleLinear().domain([0, NE]).range([hm.l, HW_ - hm.r]);
    const bw = (HW_ - hm.r - hm.l) / NE;
    const hy = d3.scaleLinear().range([HH - hm.b, hm.t]);
    const hAxis = hsvg.append('g').attr('class', 'axis').attr('transform', 'translate(' + hm.l + ',0)');
    const hxAxis = hsvg.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (HH - hm.b) + ')');
    const hxLab = hsvg.append('text').attr('x', (HW_ + hm.l) / 2).attr('y', HH - 4).attr('text-anchor', 'middle');
    hsvg.append('text').attr('transform', 'translate(13,' + (HH / 2) + ') rotate(-90)').attr('text-anchor', 'middle').text('tokens per expert n_i');
    const hBars = hsvg.append('g').selectAll('rect').data(d3.range(NE)).join('rect').attr('width', Math.max(0.6, bw - 0.15))
      .attr('x', i => hx(i)).attr('y', HH - hm.b).attr('height', 0).style('fill', 'var(--route-s)')
      .on('mousemove', (ev, i) => TT.show('<b>expert ' + i + '</b><br>n<sub>i</sub> = ' + st.load[i] + ' tokens (' + (st.load[i] / st.mean).toFixed(2) + '× mean)<br>without bias: ' + st.loads[0][i] + ' · with bias: ' + st.loads[1][i] + '<br>bias e = ' + st.bias[i].toFixed(4), ev)).on('mouseleave', () => TT.hide());
    const meanLine = hsvg.append('line').style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4');
    const meanLbl = hsvg.append('text').attr('class', 'lbl').attr('text-anchor', 'end');
    function computeLoads() {
      const T = Math.pow(2, st.lbExp), r = M.mulberry32(555);
      const L0 = new Float64Array(NE), L1 = new Float64Array(NE), lg = new Float64Array(NE), s = new Float64Array(NE), sb = new Float64Array(NE);
      for (let t = 0; t < T; t++) {
        logitsInto(r, lg);
        for (let i = 0; i < NE; i++) { s[i] = M.sigmoid(lg[i]); sb[i] = s[i] + st.bias[i]; }
        for (const i of topIdx(s, TK).idx) L0[i]++;
        for (const i of topIdx(sb, TK).idx) L1[i]++;
      }
      st.loads = [L0, L1]; st.T = T; st.mean = T * TK / NE;
    }
    function drawLB(animate) {
      const T = st.T, load = st.loads[st.lbMode], mean = st.mean;
      st.load = load;
      $('#lb-Tv').textContent = 'T = ' + F.int(T) + ' tokens → ' + F.int(T * TK) + ' expert slots';
      const order = d3.range(NE);
      if (st.sort) order.sort((a, b) => load[b] - load[a]);
      const pos = new Int32Array(NE); order.forEach((i, k) => { pos[i] = k; });
      const mx = Math.max(d3.max(st.loads[0]), d3.max(st.loads[1]));
      hy.domain([0, Math.max(mx, mean * 1.5) * 1.05]);
      const t = d3.transition().duration(animate ? dur(800) : 0);
      hAxis.transition(t).call(d3.axisLeft(hy).ticks(5));
      hxAxis.call(d3.axisBottom(hx).tickValues(d3.range(0, NE + 1, 128)).tickFormat(d => (st.sort ? '#' + d : d)));
      hxLab.text(st.sort ? 'experts sorted by load (busiest first)' : 'expert index');
      hBars.transition(t).attr('x', i => hx(pos[i])).attr('y', i => hy(load[i])).attr('height', i => hy(0) - hy(load[i]))
        .style('fill', st.lbMode ? 'var(--mm-s)' : 'var(--route-s)');
      meanLine.transition(t).attr('x1', hm.l).attr('x2', HW_ - hm.r).attr('y1', hy(mean)).attr('y2', hy(mean));
      meanLbl.transition(t).attr('x', HW_ - hm.r).attr('y', hy(mean) - 6).text('mean 16T / 896 = ' + mean.toFixed(1));
      const S = L => {
        const m = d3.max(L), sd = Math.sqrt(d3.mean(L, v => (v - mean) * (v - mean)));
        return { m, r: m / mean, idle: L.filter(v => v === 0).length, cv: sd / mean };
      };
      const a = S(st.loads[0]), b = S(st.loads[1]);
      $('#lb-stats').innerHTML =
        tile(a.r.toFixed(2) + '× → ' + b.r.toFixed(2) + '×', 'busiest expert vs. mean', 'no bias → with bias. The slowest expert sets the pace of the layer.') +
        tile(F.int(a.idle) + ' → ' + F.int(b.idle), 'idle experts', 'experts that received no token in this batch') +
        tile(pct(a.cv) + ' → ' + pct(b.cv), 'coefficient of variation', 'spread of n<sub>i</sub> around the mean (pure chance alone gives ' + pct(1 / Math.sqrt(mean)) + ')') +
        tile(F.int(a.m) + ' → ' + F.int(b.m), 'tokens on the busiest expert', 'out of ' + F.int(T) + ' tokens; simulated scores');
    }
    function runLB() { computeLoads(); drawLB(true); }
    $('#lb-T').oninput = e => { st.lbExp = +e.target.value; runLB(); };
    segInit('#lb-mode', v => { st.lbMode = +v; drawLB(true); });
    $('#lb-sort').onchange = e => { st.sort = e.target.checked; drawLB(true); };

    // ---- latent comparison
    const lt = d3.select('#lt-svg');
    const act = 2;
    const rowsL = [
      ['Dispatch per token (16 copies of the vector)', C.topk * C.latent * act, C.topk * C.d * act, 'B'],
      ['Combine per token (16 expert outputs)', C.topk * C.latent * act, C.topk * C.d * act, 'B'],
      ['One expert, MXFP4', P.expertBytes, 3 * C.d * C.ffExpert * P.q4BytesPerParam, 'B'],
      ['All routed experts, 92 layers, MXFP4', P.q4Params * P.q4BytesPerParam, 2 * P.q4Params * P.q4BytesPerParam, 'B'],
      ['Expert FLOPs per token per layer (16 experts)', 2 * C.topk * P.expert, 2 * C.topk * 3 * C.d * C.ffExpert, 'FLOP'],
    ];
    const ltx = d3.scaleLinear().domain([0, 1]).range([0, 520]);
    const ltBars = [];
    rowsL.forEach((r, i) => {
      const y = 22 + i * 62;
      lt.append('text').attr('x', 0).attr('y', y).attr('class', 'lbl').text(r[0]);
      [[r[1], 'var(--mm-s)', 'K3.1 latent (3,584)'], [r[2], 'var(--faint)', 'full width (7,168), hypothetical']].forEach((d, j) => {
        const yy = y + 8 + j * 19;
        const b = lt.append('rect').attr('x', 0).attr('y', yy).attr('height', 15).attr('rx', 3).attr('width', 0).style('fill', d[1]).datum(d[0] / r[2])
          .on('mousemove', ev => TT.show('<b>' + r[0] + '</b><br>' + d[2] + ': ' + F.si(d[0], r[3]) + '<br>' + (j ? 'ratio to K3.1: ' + (r[2] / r[1]).toFixed(2) + '×' : ''), ev)).on('mouseleave', () => TT.hide());
        ltBars.push(b);
        lt.append('text').attr('x', ltx(d[0] / r[2]) + 8).attr('y', yy + 12).attr('class', 'mono').style('font-size', '10.5px').text(F.si(d[0], r[3]) + ' · ' + d[2]);
      });
    });
    function growLT() { ltBars.forEach((b, i) => b.attr('width', 0).transition().delay(dur(i * 90)).duration(dur(800)).ease(d3.easeCubicOut).attr('width', ltx(b.datum()))); }

    popularity(); fitBias(); token(); ctl.go(0, false); computeLoads(); drawLB(false);
    let entered = false;
    return { enter() { growLT(); if (!entered) { entered = true; ctl.play(); } } };
  }

  // =====================================================================================
  // KDA lab
  // =====================================================================================
  function buildKda(root) {
    const stB = F.si(C.stateBytesLayer, 'B'), xover = C.stateBytesLayer / C.dsaBytesTokLayer;
    root.innerHTML = `<div class="lab">
      <h1>Kimi Delta Attention lab</h1>
      <p class="lede">69 of K3.1’s 93 layers have no KV cache. Each of their 96 heads keeps a 128 × 128 matrix S, a memory that maps keys to values, and rewrites it with every token: decay, recall, error, write, read. What makes it <b>KDA</b> is the decay: every one of the 128 key channels has its own retention α, chosen per token, where Gated DeltaNet has one scalar α per head. Below, the same update on a toy 8 × 8 memory.</p>
      <div class="card">
        <div class="card-h">
          <div><h2>One head, two memory horizons</h2><p class="sub">A toy recall task. Token 0 stores a <b>fact</b> under key A (channels 0–1). Then eleven <b>local</b> tokens B…G write recent context into channels 2–7, cycling, so B, C … come back with new values. Local context should fade fast; the fact should survive. The last token asks the memory for A. Rows of S are key channels, columns value channels; blue positive, red negative.</p></div>
          <div class="btns"><div class="seg" id="kd-mode"><button data-v="kda" class="on">KDA · α per channel</button><button data-v="gdn">Gated DeltaNet · one α</button></div>
            <button class="btn" id="kd-reset">↺</button><button class="btn" id="kd-prev">◀</button><button class="btn primary" id="kd-play">▶ Play</button><button class="btn" id="kd-next">▶|</button></div>
        </div>
        <div class="narr" id="kd-narr"></div>
        <svg class="chart" id="kd-svg" viewBox="0 0 900 430"></svg>
        <div class="inline-ctl">
          <label>fade rate the local context needs, α<sub>local</sub> <input type="range" id="kd-alpha" min="20" max="100" value="55"></label><span class="pill" id="kd-alphav"></span>
          <span class="small muted">The gate values are set by hand for this demo. In K3.1 they come from each token: α = exp(−5 · σ(e<sup>A</sup> · (f<sub>b</sub>(f<sub>a</sub>(x)) + dt_bias))).</span>
        </div>
        <div class="row2">
          <div><h3>What the memory returns for each key now</h3><svg class="chart" id="kd-ret" viewBox="0 0 440 250"></svg></div>
          <div><h3>What this step computes</h3><div class="math" id="kd-math"></div></div>
        </div>
        <h3>One horizon per head versus one per channel</h3>
        <p class="sub small">Final state of the toy, swept over α<sub>local</sub>. Gated DeltaNet must use the same α for the fact rows, so making local context fade also erases the fact. KDA keeps α ≈ 1 on channels 0–1 and α<sub>local</sub> on 2–7, and gets both. Hover for values.</p>
        <svg class="chart" id="kd-trade" viewBox="0 0 900 250"></svg>
      </div>
      <div class="card">
        <div class="card-h"><div><h2>The decay gate, and why K3.1 bounds it</h2><p class="sub">Retention α = e<sup>g</sup> as a function of the gate input z (the per-channel output of f<sub>b</sub>(f<sub>a</sub>(x)) plus dt_bias), for two values of the per-head scale A. K3.1: g = −5 · σ(e<sup>A</sup> z), so α never drops below e<sup>−5</sup> = 0.0067. Kimi Linear: g = −e<sup>A</sup> · softplus(z), unbounded below. Log scale; hover for values.</p></div>
          <div class="seg" id="kd-gscale"><button data-v="log" class="on">log α</button><button data-v="lin">linear α</button></div></div>
        <div class="row2">
          <svg class="chart" id="kd-gate" viewBox="0 0 560 330"></svg>
          <div>
            <svg class="chart" id="kd-tile" viewBox="0 0 560 210"></svg>
            <p class="small">The chunked prefill kernel multiplies cumulative decays inside each 16-token tile. With g ≥ −5 per token the product over a tile is at least e<sup>−80</sup> ≈ 1.8 × 10<sup>−35</sup>, which bf16 can still represent (smallest normal 2<sup>−126</sup> ≈ 1.2 × 10<sup>−38</sup>, i.e. e<sup>−87.3</sup>). So every tile, including the diagonal ones, runs as a bf16 Tensor-Core matmul. Kimi Linear’s unbounded gate can underflow there and needed a separate position-pair path for the diagonal tiles.</p>
            <p class="small muted">e<sup>−80</sup> and the bf16 limit are my arithmetic; the bound and the Tensor-Core claim are from the K3 report, and K3.1 keeps the same setting. The worst Kimi Linear tile drawn uses z = 8, A = 1 (≈ −21.7 per token).</p>
          </div>
        </div>
      </div>
      <div class="row2">
        <div class="card"><h2>Memory that does not grow</h2><p class="sub">Per sequence, one layer. A KDA layer keeps ${stB} (6.29 MB fp32 state + 221 kB bf16 conv state) whatever the context; a Gated DSA layer stores 1,408 B per token (512 + 64 latent values and a 128-dim index key, bf16). Equal at L ≈ ${F.int(xover)}. The dot follows the toolbar L.</p><svg class="chart" id="kd-mem" viewBox="0 0 560 330"></svg></div>
        <div class="card"><h2>Work per token</h2><p class="sub" id="kd-flsub"></p><svg class="chart" id="kd-fl" viewBox="0 0 560 330"></svg></div>
      </div>
    </div>`;

    // ---------------- toy memory
    const D = 8, NAMES = ['A', 'B', 'C', 'D', 'E', 'F', 'G'];
    const SCRIPT = [0, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5];        // key ids per token, then the query token
    const NT = SCRIPT.length, FACT_A = 0.999;
    const keyVec = id => {
      if (id === 0) { const n = Math.hypot(1, 0.6); return [1 / n, 0.6 / n, 0, 0, 0, 0, 0, 0]; }
      const v = new Array(D).fill(0); v[id + 1] = 1; return v;
    };
    const rng = M.mulberry32(77);
    const vals = SCRIPT.map(() => d3.range(D).map(() => Math.round((rng() * 2 - 1) * 100) / 100));
    const STEPS = [];
    for (let t = 0; t < NT; t++) for (let s = 0; s < 5; s++) STEPS.push([t, s]);
    STEPS.push([NT, 0], [NT, 4]);
    const st = { mode: 'kda', alpha: 0.55 };
    const alphaVec = (mode, a) => d3.range(D).map(i => (i < 2 ? (mode === 'kda' ? FACT_A : a) : a));
    const zeros = () => d3.range(D).map(() => new Array(D).fill(0));
    const recall = (S, k) => d3.range(D).map(j => d3.sum(d3.range(D), i => S[i][j] * k[i]));
    const dot = (a, b) => d3.sum(a, (x, i) => x * b[i]);
    function simulate(n, mode, a) {
      const av = alphaVec(mode, a);
      let S = zeros();
      const out = { tok: -1, sg: -1, k: null, v: null, vhat: null, delta: null, o: null, av, latest: {} };
      for (let i = 0; i <= n && i < STEPS.length; i++) {
        const [t, sg] = STEPS[i];
        const id = t < NT ? SCRIPT[t] : 0;
        const k = keyVec(id), v = t < NT ? vals[t] : null;
        if (sg === 0) { S = S.map((r, ri) => r.map(x => x * av[ri])); out.k = k; out.v = v; out.vhat = out.delta = out.o = null; }
        if (sg === 1) out.vhat = recall(S, k);
        if (sg === 2) out.delta = out.vhat.map((x, j) => v[j] - x);
        if (sg === 3) { S = S.map((r, ri) => r.map((x, j) => x + k[ri] * out.delta[j])); out.latest[id] = { v, t }; }
        if (sg === 4) out.o = recall(S, k);
        out.tok = t; out.sg = sg;
      }
      out.S = S;
      return out;
    }
    // share of the latest stored value that the memory still returns under each key
    function retention(R, id) {
      const L = R.latest[id];
      if (!L) return null;
      return dot(recall(R.S, keyVec(id)), L.v) / dot(L.v, L.v);
    }
    const col = d3.scaleSequential(d3.interpolateRdBu).domain([-1.1, 1.1]).clamp(true);
    const svg = d3.select('#kd-svg');
    const TW = 64, tx0 = 40, cellW = 34, cellH = 26, sx = 196, sy = 128, vx = 540, ax0 = 44, akx = 148;
    const chips = svg.append('g').selectAll('g').data(d3.range(NT + 1)).join('g').attr('transform', t => 'translate(' + (tx0 + t * TW) + ',6)');
    chips.append('rect').attr('width', TW - 8).attr('height', 46).attr('rx', 8).style('stroke-width', 2);
    chips.append('text').attr('x', (TW - 8) / 2).attr('y', 21).attr('text-anchor', 'middle').attr('class', 'lbl').style('font-size', '14px').text(t => (t < NT ? NAMES[SCRIPT[t]] : 'A ?'));
    chips.append('text').attr('x', (TW - 8) / 2).attr('y', 37).attr('text-anchor', 'middle').style('font-size', '9.5px').text(t => (t === 0 ? 'fact' : t < NT ? 'local ' + t : 'query'));
    svg.append('text').attr('x', sx + D * cellW / 2).attr('y', sy - 30).attr('text-anchor', 'middle').attr('class', 'lbl').text('memory S');
    svg.append('text').attr('x', sx + D * cellW / 2).attr('y', sy - 16).attr('text-anchor', 'middle').style('font-size', '10px').text('rows: key channels · columns: value channels');
    svg.append('text').attr('x', akx + 16).attr('y', sy - 16).attr('text-anchor', 'middle').attr('class', 'lbl').text('key k');
    svg.append('text').attr('x', ax0 + 30).attr('y', sy - 16).attr('text-anchor', 'middle').attr('class', 'lbl').text('decay α');
    // fact / local brackets
    [[0, 2, 'fact'], [2, 8, 'local']].forEach(d => {
      const y1 = sy + d[0] * cellH, y2 = sy + d[1] * cellH - 3;
      svg.append('path').attr('d', 'M14,' + y1 + ' L8,' + y1 + ' L8,' + y2 + ' L14,' + y2).style('fill', 'none').style('stroke', 'var(--faint)');
      svg.append('text').attr('transform', 'translate(4,' + (y1 + y2) / 2 + ') rotate(-90)').attr('text-anchor', 'middle').style('font-size', '10px').text(d[2]);
    });
    const aBg = svg.append('g').selectAll('rect').data(d3.range(D)).join('rect').attr('x', ax0).attr('y', i => sy + i * cellH + 4).attr('width', 60).attr('height', cellH - 10).attr('rx', 3).style('fill', 'var(--bg2)');
    const aBar = svg.append('g').selectAll('rect').data(d3.range(D)).join('rect').attr('x', ax0).attr('y', i => sy + i * cellH + 4).attr('height', cellH - 10).attr('rx', 3).attr('width', 0).style('fill', 'var(--mem-s)');
    const aTxt = svg.append('g').selectAll('text').data(d3.range(D)).join('text').attr('x', ax0 + 64).attr('y', i => sy + i * cellH + 16).attr('class', 'mono').style('font-size', '10px');
    void aBg;
    const sFrame = svg.append('rect').attr('x', sx - 4).attr('y', sy - 4).attr('width', D * cellW + 8).attr('height', D * cellH + 8).attr('rx', 6).style('fill', 'none').style('stroke', 'var(--line)').style('stroke-width', 2);
    const sCells = svg.append('g').selectAll('rect').data(d3.cross(d3.range(D), d3.range(D))).join('rect')
      .attr('x', d => sx + d[1] * cellW).attr('y', d => sy + d[0] * cellH).attr('width', cellW - 2).attr('height', cellH - 2).attr('rx', 3).style('fill', col(0))
      .on('mousemove', (ev, d) => TT.show('S[' + d[0] + ', ' + d[1] + '] = ' + cur.S[d[0]][d[1]].toFixed(3) + '<br>key channel ' + d[0] + (d[0] < 2 ? ' (fact)' : ' (local)') + ' · α = ' + cur.av[d[0]].toFixed(3), ev)).on('mouseleave', () => TT.hide());
    const kCells = svg.append('g').selectAll('rect').data(d3.range(D)).join('rect')
      .attr('x', akx).attr('y', i => sy + i * cellH).attr('width', cellW - 2).attr('height', cellH - 2).attr('rx', 3).style('fill', col(0));
    const ROWS = [['v', 'value v to store'], ['vhat', 'recall v̂ = Sᵀk'], ['delta', 'error δ = β(v − v̂), β = 1'], ['o', 'read o = Sᵀq (q = k)']];
    const rowG = svg.append('g').selectAll('g').data(ROWS).join('g').attr('transform', (d, i) => 'translate(' + vx + ',' + (sy + 8 + i * 54) + ')');
    rowG.append('text').attr('x', 0).attr('y', -6).attr('class', 'lbl').text(d => d[1]);
    rowG.each(function () {
      d3.select(this).selectAll('rect').data(d3.range(D)).join('rect').attr('x', j => j * cellW).attr('y', 0).attr('width', cellW - 2).attr('height', cellH - 2).attr('rx', 3).style('fill', 'var(--bg2)');
    });
    const opLbl = svg.append('text').attr('x', sx + D * cellW / 2).attr('y', sy + D * cellH + 32).attr('text-anchor', 'middle').attr('class', 'mono lbl').style('font-size', '13px');
    const lg = svg.append('g').attr('transform', 'translate(' + vx + ',' + (sy + D * cellH + 22) + ')');
    d3.range(21).forEach(i => lg.append('rect').attr('x', i * 10).attr('y', 0).attr('width', 10).attr('height', 10).style('fill', col(-1 + i / 10)));
    lg.append('text').attr('x', 0).attr('y', 24).text('−1'); lg.append('text').attr('x', 105).attr('y', 24).attr('text-anchor', 'middle').text('0'); lg.append('text').attr('x', 210).attr('y', 24).attr('text-anchor', 'end').text('+1');

    // retention bars: KDA and GDN side by side
    const RW = 440, RH = 250, rm = { l: 44, r: 10, t: 26, b: 40 };
    const rsvg = d3.select('#kd-ret');
    const rx = d3.scaleBand().domain(d3.range(7)).range([rm.l, RW - rm.r]).padding(0.22);
    const ry = d3.scaleLinear().domain([0, 1.05]).range([RH - rm.b, rm.t]).clamp(true);
    rsvg.append('g').attr('class', 'axis').attr('transform', 'translate(' + rm.l + ',0)').call(d3.axisLeft(ry).ticks(5).tickFormat(d3.format('.0%')));
    rsvg.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (RH - rm.b) + ')').call(d3.axisBottom(rx).tickFormat(i => 'key ' + NAMES[i]));
    rsvg.append('text').attr('transform', 'translate(12,' + (RH / 2) + ') rotate(-90)').attr('text-anchor', 'middle').text('share of the stored value returned');
    [['var(--mem-s)', 'KDA'], ['var(--faint)', 'Gated DeltaNet']].forEach((d, i) => {
      rsvg.append('rect').attr('x', rm.l + 8 + i * 70).attr('y', 6).attr('width', 10).attr('height', 10).attr('rx', 2).style('fill', d[0]);
      rsvg.append('text').attr('x', rm.l + 22 + i * 70).attr('y', 15).text(d[1]);
    });
    const ageTxt = rsvg.append('text').attr('x', RW - rm.r).attr('y', 15).attr('text-anchor', 'end').style('font-size', '10px');
    const rK = rsvg.append('g').selectAll('rect').data(d3.range(7)).join('rect').attr('x', i => rx(i)).attr('width', rx.bandwidth() / 2).attr('rx', 2).style('fill', 'var(--mem-s)').attr('y', ry(0)).attr('height', 0);
    const rG = rsvg.append('g').selectAll('rect').data(d3.range(7)).join('rect').attr('x', i => rx(i) + rx.bandwidth() / 2).attr('width', rx.bandwidth() / 2).attr('rx', 2).style('fill', 'var(--faint)').attr('y', ry(0)).attr('height', 0);
    const rAge = rsvg.append('g').selectAll('text').data(d3.range(7)).join('text').attr('x', i => rx(i) + rx.bandwidth() / 2).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '9px');
    [rK, rG].forEach((sel, which) => sel.on('mousemove', (ev, i) => {
      const R = which ? curG : curK, r = retention(R, i), L = R.latest[i];
      TT.show('<b>key ' + NAMES[i] + ' · ' + (which ? 'Gated DeltaNet' : 'KDA') + '</b><br>' + (L ? 'stored at token ' + L.t + '<br>returns ' + pct(r) + ' of that value' : 'not written yet'), ev);
    }).on('mouseleave', () => TT.hide()));

    let cur = simulate(-1, 'kda', st.alpha), curK = cur, curG = cur;
    const nm = v => Math.hypot.apply(null, v);
    const f2 = v => '[' + v.slice(0, 4).map(x => x.toFixed(2)).join(', ') + ', …]';
    function render(n, animate) {
      curK = simulate(n, 'kda', st.alpha); curG = simulate(n, 'gdn', st.alpha);
      const R = cur = st.mode === 'kda' ? curK : curG;
      const t = d3.transition().duration(animate ? dur(550) : 0);
      chips.select('rect').style('fill', i => (i < R.tok || (i === R.tok && R.sg >= 3) ? (i === 0 ? 'var(--mem-s)' : i === NT ? 'var(--accent)' : 'var(--route-s)') : 'var(--bg2)'))
        .style('fill-opacity', i => (i === R.tok ? 0.85 : 0.35)).style('stroke', i => (i === R.tok ? 'var(--accent)' : 'var(--line)'));
      aBar.transition(t).attr('width', i => 60 * R.av[i]).style('opacity', R.sg === 0 ? 1 : 0.55);
      aTxt.text(i => (R.av[i] > 0.99 ? '≈ 1' : R.av[i].toFixed(2)));
      sCells.transition(t).style('fill', d => col(R.S[d[0]][d[1]]));
      sFrame.style('stroke', R.sg === 0 || R.sg === 3 ? 'var(--accent)' : 'var(--line)');
      kCells.transition(t).style('fill', i => (R.k ? col(R.k[i]) : col(0)));
      rowG.each(function (d) {
        const v = R[d[0]];
        d3.select(this).style('opacity', v ? 1 : 0.25).selectAll('rect').transition(t).style('fill', j => (v ? col(v[j]) : 'var(--bg2)'));
      });
      opLbl.text(R.sg < 0 ? 'S₀ = 0' : ['S ← Diag(α) · S', 'v̂ = Sᵀ k', 'δ = β · (v − v̂)', 'S ← S + k ⊗ δ', 'o = Sᵀ q'][R.sg]);
      const rk = d3.range(7).map(i => retention(curK, i)), rg = d3.range(7).map(i => retention(curG, i));
      rK.transition(t).attr('y', i => ry(Math.max(0, rk[i] || 0))).attr('height', i => ry(0) - ry(Math.max(0, rk[i] || 0)));
      rG.transition(t).attr('y', i => ry(Math.max(0, rg[i] || 0))).attr('height', i => ry(0) - ry(Math.max(0, rg[i] || 0)));
      const age = i => (curK.latest[i] ? Math.max(0, R.tok - curK.latest[i].t) : null);
      rAge.transition(t).attr('y', i => ry(Math.max(rk[i] || 0, rg[i] || 0)) - 4).text(i => (age(i) == null ? '' : 'age ' + age(i)));
      ageTxt.text('age = tokens since written');
      $('#kd-narr').innerHTML = narr(R, rk, rg);
      $('#kd-math').innerHTML = mathOf(R);
    }
    function narr(R, rk, rg) {
      if (R.tok < 0) return 'Press <b>Play</b>. The memory starts at zero. Each token runs the five steps of the delta rule; the last token only decays and reads. Switch between <b>KDA</b> and <b>Gated DeltaNet</b> at any time: the bars below always show both.';
      const name = R.tok < NT ? NAMES[SCRIPT[R.tok]] : 'A';
      const head = '<b class="stepn">token ' + R.tok + ' · key ' + name + ' · step ' + (R.sg + 1) + '/5</b>';
      const kda = st.mode === 'kda';
      if (R.tok === NT && R.sg === 4) {
        return head + '<b>Recall the fact.</b> The query asks for A. ' + (kda ? 'KDA returns ' + pct(rk[0], 0) + ' of the value stored ' + NT + ' tokens ago, because channels 0–1 decayed by only ≈ 1 per token, while the old local items have faded.'
          : 'Gated DeltaNet returns ' + pct(rg[0], 0) + ': its single α = ' + st.alpha.toFixed(2) + ' was applied to the fact rows too, ' + (NT + 1) + ' times. Raise α to 1 and the fact survives, but then stale local items never fade.');
      }
      switch (R.sg) {
        case 0: return head + '<b>Decay.</b> Every row i of S is multiplied by its own α<sub>i</sub>. ' + (kda ? 'KDA: the fact rows 0–1 keep ≈ 1, the local rows 2–7 use α<sub>local</sub> = ' + st.alpha.toFixed(2) + '.' : 'Gated DeltaNet: one scalar α = ' + st.alpha.toFixed(2) + ' for all eight rows, fact included.');
        case 1: return head + '<b>Recall.</b> Ask the memory what it already holds for key ' + name + ': v̂ = S<sup>T</sup>k. ' + (curK.latest[SCRIPT[R.tok]] && R.tok > 0 ? 'Key ' + name + ' was written before, so v̂ is its old value, faded by the decays since.' : 'Key ' + name + ' is new, so v̂ is zero.');
        case 2: return head + '<b>Error.</b> δ = β · (v − v̂): the part of the new value the memory does not return yet (β = σ(b) is 1 here). Subtracting v̂ is what lets the delta rule <i>replace</i> an old value instead of piling a new one on top.';
        case 3: return head + '<b>Write.</b> S ← S + k ⊗ δ, a rank-1 update that touches only the rows where k is non-zero. The memory now returns exactly v for key ' + name + '.';
        default: return head + '<b>Read.</b> The token’s query reads the updated memory: o = S<sup>T</sup>q (here q = k). The layer passes this read-out on; it never looks at past tokens directly.';
      }
    }
    function mathOf(R) {
      if (R.tok < 0 || !R.k) return 'S<sub>0</sub> = 0 &nbsp;(8 × 8 toy; K3.1: 128 × 128 per head, 96 heads, fp32)';
      return 'α = [' + R.av.map(a => (a > 0.99 ? '1' : a.toFixed(2))).join(', ') + ']<br>k = ' + f2(R.k) + (R.v ? '<br>v = ' + f2(R.v) : '') +
        (R.vhat ? '<br>v̂ = S<sup>T</sup>k = ' + f2(R.vhat) : '') + (R.delta ? '<br>δ = v − v̂ = ' + f2(R.delta) + ' · ‖δ‖ = ' + nm(R.delta).toFixed(2) : '') +
        (R.o ? '<br>o = S<sup>T</sup>q = ' + f2(R.o) : '') +
        '<br><span class="muted">S<sub>t</sub> = (I − β k kᵀ) Diag(α<sub>t</sub>) S<sub>t−1</sub> + β k vᵀ</span>';
    }
    const ctl = stepper({ play: '#kd-play', next: '#kd-next', prev: '#kd-prev', reset: '#kd-reset', max: () => STEPS.length - 1, render, delay: i => (STEPS[i] && (STEPS[i][0] === NT || STEPS[i][0] === 0) ? 2300 : 1000), first: 200 });
    segInit('#kd-mode', v => { st.mode = v; render(ctl.s.i, true); trade(); });

    // tradeoff sweep
    const tr = chart('#kd-trade', 900, 250, { l: 56, r: 200, t: 14, b: 38 });
    axisLabels(tr, 'α_local: the per-token retention of the local rows (and, for Gated DeltaNet, of every row)', 'share returned');
    const tx = d3.scaleLinear().domain([0.2, 1]).range([tr.m.l, tr.W - tr.m.r]);
    const ty = d3.scaleLinear().domain([0, 1.05]).range([tr.H - tr.m.b, tr.m.t]);
    tr.gx.call(d3.axisBottom(tx).ticks(8));
    tr.gy.call(d3.axisLeft(ty).ticks(5).tickFormat(d3.format('.0%')));
    const As = d3.range(0.2, 1.0001, 0.01);
    const endN = STEPS.length - 1;
    const factK = a => retention(simulate(endN, 'kda', a), 0), factG = a => retention(simulate(endN, 'gdn', a), 0);
    const stale = a => { const R = simulate(endN, 'kda', a); return d3.mean([1, 2, 6], i => retention(R, i)); };
    const series = [['fact A, KDA', factK, 'var(--mem-s)', null], ['fact A, Gated DeltaNet', factG, 'var(--comm-s)', '7 4'], ['stale local B, C, G (both)', stale, 'var(--route-s)', '2 3']];
    const sv = series.map(s => As.map(a => s[1](a)));
    series.forEach((s, k) => {
      pathLine(tr.body, As.map((a, i) => [tx(a), ty(sv[k][i])]), s[2], { dash: s[3] });
      const yEnd = ty(sv[k][sv[k].length - 1]);
      tr.body.append('text').attr('x', tr.W - tr.m.r + 8).attr('y', [yEnd - 4, yEnd + 14, yEnd + 30][k]).attr('class', 'lbl').style('fill', s[2]).style('font-size', '11px').text(s[0]);
    });
    tr.body.append('text').attr('x', tx(0.22)).attr('y', ty(0.18)).style('font-size', '10.5px').text('want: fact high, stale low');
    const trCur = tr.body.append('line').attr('y1', tr.m.t).attr('y2', tr.H - tr.m.b).style('stroke', 'var(--blue)').style('stroke-width', 1.5);
    const trDots = tr.body.append('g');
    hoverLog(tr, tx, () => series.map(s => [s[0], a => s[1](Math.max(0.2, Math.min(1, a))) * 100, s[2], '%']), 'α_local', v => v.toFixed(2));
    function trade() {
      trCur.attr('x1', tx(st.alpha)).attr('x2', tx(st.alpha));
      trDots.selectAll('*').remove();
      series.forEach(s => trDots.append('circle').attr('cx', tx(st.alpha)).attr('cy', ty(s[1](st.alpha))).attr('r', 4.5).style('fill', s[2]));
    }
    const onA = () => { st.alpha = +$('#kd-alpha').value / 100; $('#kd-alphav').textContent = 'α = ' + st.alpha.toFixed(2); render(ctl.s.i, false); trade(); };
    $('#kd-alpha').oninput = onA;
    onA();

    // ---------------- decay gate
    const gt = chart('#kd-gate', 560, 330, { l: 58, r: 14, t: 16, b: 42 });
    axisLabels(gt, 'gate input z', 'retention α = e^g per token');
    const gx = d3.scaleLinear().domain([-8, 8]).range([gt.m.l, gt.W - gt.m.r]);
    gt.gx.call(d3.axisBottom(gx).ticks(8));
    const Zs = d3.range(-8, 8.001, 0.1);
    const GATES = [['K3.1, A = 0', z => Math.exp(M.kdaLogDecay(z, 0)), 'var(--mem-s)', null], ['K3.1, A = 1', z => Math.exp(M.kdaLogDecay(z, 1)), 'var(--blue)', null],
      ['Kimi Linear, A = 0', z => Math.exp(M.klLogDecay(z, 0)), 'var(--comm-s)', '7 4'], ['Kimi Linear, A = 1', z => Math.exp(M.klLogDecay(z, 1)), 'var(--route-s)', '7 4']];
    let gscale = 'log';
    function gateDraw() {
      const y = gscale === 'log' ? d3.scaleLog().domain([1e-6, 1.2]).range([gt.H - gt.m.b, gt.m.t]).clamp(true) : d3.scaleLinear().domain([0, 1.02]).range([gt.H - gt.m.b, gt.m.t]);
      gt.gy.transition().duration(dur(500)).call(gscale === 'log' ? d3.axisLeft(y).tickValues([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]).tickFormat(d3.format('.0e')) : d3.axisLeft(y).ticks(5));
      gt.body.selectAll('*').remove();
      const fl = Math.exp(C.gateLow);
      gt.body.append('rect').attr('x', gt.m.l).attr('width', gt.W - gt.m.r - gt.m.l).attr('y', y(fl)).attr('height', Math.max(0, gt.H - gt.m.b - y(fl))).style('fill', 'var(--mem-s)').style('opacity', 0.07);
      gt.body.append('line').attr('x1', gt.m.l).attr('x2', gt.W - gt.m.r).attr('y1', y(fl)).attr('y2', y(fl)).style('stroke', 'var(--mem-s)').style('stroke-dasharray', '5 4');
      gt.body.append('text').attr('x', gt.m.l + 6).attr('y', y(fl) - 5).attr('class', 'lbl').style('font-size', '11px').text('K3.1 floor: α > e⁻⁵ = 0.0067');
      GATES.forEach((g, k) => {
        const p = pathLine(gt.body, Zs.map(z => [gx(z), y(Math.max(1e-6, g[1](z)))]), g[2], { dash: g[3] });
        if (!reduce && !g[3]) { const len = p.node().getTotalLength(); p.attr('stroke-dasharray', len).attr('stroke-dashoffset', len).transition().duration(900).attr('stroke-dashoffset', 0); }
        void k;
      });
      // legend
      GATES.forEach((g, k) => {
        const lx = gt.m.l + 10 + (k % 2) * 150, ly = (gscale === 'log' ? gt.H - gt.m.b - 40 : gt.m.t + 120) + Math.floor(k / 2) * 16;
        gt.body.append('line').attr('x1', lx).attr('x2', lx + 22).attr('y1', ly - 4).attr('y2', ly - 4).style('stroke', g[2]).style('stroke-width', 2.5).style('stroke-dasharray', g[3]);
        gt.body.append('text').attr('x', lx + 28).attr('y', ly).text(g[0]);
      });
    }
    hoverLog(gt, gx, () => GATES.map(g => [g[0], g[1], g[2], '']), 'z', v => v.toFixed(2));
    segInit('#kd-gscale', v => { gscale = v; gateDraw(); });
    gateDraw();
    // cumulative decay over a 16-token tile, in ln units
    const tl = d3.select('#kd-tile');
    const lnX = d3.scaleLinear().domain([0, -360]).range([20, 540]);
    tl.append('g').attr('class', 'axis').attr('transform', 'translate(0,150)').call(d3.axisBottom(lnX).tickValues([0, -40, -80, -120, -160, -200, -240, -280, -320, -360]));
    tl.append('text').attr('x', 280).attr('y', 186).attr('text-anchor', 'middle').text('Σ g over a 16-token tile = ln of the cumulative decay');
    const bf = Math.log(Math.pow(2, -126)), klMin = 16 * M.klLogDecay(8, 1);
    tl.append('rect').attr('x', lnX(bf)).attr('y', 20).attr('width', lnX(-360) - lnX(bf)).attr('height', 128).style('fill', 'var(--comm-s)').style('opacity', 0.1);
    tl.append('line').attr('x1', lnX(bf)).attr('x2', lnX(bf)).attr('y1', 14).attr('y2', 150).style('stroke', 'var(--comm-s)').style('stroke-dasharray', '4 3');
    tl.append('text').attr('x', lnX(bf) + 6).attr('y', 28).style('font-size', '10.5px').text('below bf16’s smallest normal (−87.3)');
    const tBars = [['K3 / K3.1 worst case: 16 × (−5) = −80', 16 * C.gateLow, 'var(--mem-s)'], ['Kimi Linear, z = 8, A = 1: ' + klMin.toFixed(0), klMin, 'var(--comm-s)']];
    const tRects = tBars.map((b, i) => {
      tl.append('text').attr('x', 22).attr('y', 56 + i * 48).attr('class', 'lbl').style('font-size', '11px').text(b[0]);
      return tl.append('rect').attr('x', lnX(0)).attr('y', 62 + i * 48).attr('height', 16).attr('rx', 3).attr('width', 0).style('fill', b[2]).datum(b[1]);
    });
    function growTile() { tRects.forEach((r, i) => r.attr('width', 0).transition().delay(dur(i * 300)).duration(dur(900)).attr('width', lnX(r.datum()) - lnX(0))); }

    // ---------------- memory and FLOPs vs L
    const mem = chart('#kd-mem', 560, 330, { l: 64, r: 16, t: 16, b: 42 });
    const fl = chart('#kd-fl', 560, 330, { l: 64, r: 16, t: 16, b: 42 });
    axisLabels(mem, 'context length L (tokens, log)', 'bytes per sequence, one layer (log)');
    axisLabels(fl, 'context length L (tokens, log)', 'core FLOPs per token, one layer (log)');
    const Lmin = 64, Ls = logspace(Lmin, C.maxPos, 60);
    const tickL = [64, 1024, 16384, 262144, 1048576];
    const xm = d3.scaleLog().domain([Lmin, C.maxPos]).range([mem.m.l, mem.W - mem.m.r]);
    const xf = d3.scaleLog().domain([Lmin, C.maxPos]).range([fl.m.l, fl.W - fl.m.r]);
    const kvL = L => L * C.dsaBytesTokLayer, stL = () => C.stateBytesLayer;
    hoverLog(mem, xm, () => [['DSA layer, latents + index keys', kvL, 'var(--mm-s)', 'B'], ['KDA layer, state + conv', stL, 'var(--mem-s)', 'B']], 'L');
    let flMode = 'decode';
    const coreAt = (kind, L) => (flMode === 'decode' ? G.coreFlops(kind, ctxOf(1, 1, L)) : G.coreFlops(kind, ctxOf(1, L, L)) / L);
    hoverLog(fl, xf, () => [['DSA core (indexer + attention)', L => coreAt('dsa', L), 'var(--mm-s)', 'FLOP'], ['KDA delta-rule core', L => coreAt('kda', L), 'var(--mem-s)', 'FLOP']], 'L');
    function lab(ch, x, y, L, txt, colr, dy, anchor) { ch.body.append('text').attr('x', x(L)).attr('y', y + dy).attr('text-anchor', anchor || 'start').attr('class', 'lbl').style('font-size', '11px').style('fill', colr).text(txt); }
    function charts(c) {
      const Lc = Math.max(Lmin, c.L);
      {
        const y = d3.scaleLog().domain([kvL(Lmin) * 0.5, kvL(C.maxPos) * 3]).range([mem.H - mem.m.b, mem.m.t]);
        mem.gx.call(d3.axisBottom(xm).tickValues(tickL).tickFormat(fmtL));
        mem.gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
        mem.body.selectAll('*').remove();
        pathLine(mem.body, Ls.map(L => [xm(L), y(kvL(L))]), 'var(--mm-s)');
        pathLine(mem.body, Ls.map(L => [xm(L), y(stL())]), 'var(--mem-s)');
        lab(mem, xm, y(kvL(300000)), 300000, 'DSA: 1,408 B × L', 'var(--mm-s)', -10, 'end');
        lab(mem, xm, y(stL()), 80, 'KDA: ' + F.si(stL(), 'B') + ', constant', 'var(--mem-s)', -9);
        vline(mem, xm(xover));
        mem.body.append('text').attr('x', xm(xover) + 6).attr('y', mem.H - mem.m.b - 8).style('font-size', '10.5px').text('equal at L ≈ ' + F.int(xover));
        mem.body.append('circle').attr('cx', xm(Lc)).attr('cy', y(kvL(Lc))).attr('r', 5).style('fill', 'var(--mm-s)');
        mem.body.append('text').attr('x', Math.min(xm(Lc) + 8, mem.W - 222)).attr('y', y(kvL(Lc)) + 18).attr('class', 'mono lbl').style('font-size', '11px')
          .text('L = ' + F.int(c.L) + ': ' + F.si(kvL(c.L), 'B') + (kvL(c.L) > stL() ? ' (' + (kvL(c.L) / stL()).toFixed(1) + '× KDA)' : ''));
      }
      {
        flMode = c.mode;
        $('#kd-flsub').innerHTML = (c.mode === 'decode' ? 'One decode step (S = 1). The DSA core attends to at most 2,048 tokens, so past that point only the indexer’s cheap scan of all L tokens still grows; the KDA core does the five small matrix operations of the delta rule per head, ' + F.si(G.coreFlops('kda', ctxOf(1, 1, 1)), 'FLOP') + ' whatever L is.'
          : 'Prefill of L tokens, averaged per prompt token. In the DSA core only the indexer’s scan grows with L past 2,048 tokens; the KDA core stays constant per token.') + ' Phase follows the toolbar.';
        const mla = L => coreAt('dsa', L), kda = L => coreAt('kda', L);
        const y = d3.scaleLog().domain([Math.min(kda(Lmin), mla(Lmin)) * 0.4, mla(C.maxPos) * 3]).range([fl.H - fl.m.b, fl.m.t]);
        fl.gx.call(d3.axisBottom(xf).tickValues(tickL).tickFormat(fmtL));
        fl.gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, '')));
        fl.body.selectAll('*').remove();
        pathLine(fl.body, Ls.map(L => [xf(L), y(mla(L))]), 'var(--mm-s)');
        pathLine(fl.body, Ls.map(L => [xf(L), y(kda(L))]), 'var(--mem-s)');
        lab(fl, xf, y(mla(300000)), 300000, 'DSA core: indexer + attention', 'var(--mm-s)', -10, 'end');
        lab(fl, xf, y(kda(80)), 80, 'KDA core: ' + F.si(kda(80), 'FLOP') + ', constant', 'var(--mem-s)', 18);
        // crossover by bisection
        let lo = Lmin, hi = C.maxPos;
        if (mla(lo) < kda(lo) && mla(hi) > kda(hi)) {
          for (let i = 0; i < 50; i++) { const md = Math.sqrt(lo * hi); if (mla(md) < kda(md)) lo = md; else hi = md; }
          vline(fl, xf(lo));
          fl.body.append('text').attr('x', xf(lo) + 6).attr('y', fl.H - fl.m.b - 8).style('font-size', '10.5px').text('equal at L ≈ ' + F.int(lo));
        }
        fl.body.append('circle').attr('cx', xf(Lc)).attr('cy', y(mla(Lc))).attr('r', 5).style('fill', 'var(--mm-s)');
        fl.body.append('text').attr('x', Math.min(xf(Lc) + 8, fl.W - 178)).attr('y', y(mla(Lc)) + 18).attr('class', 'mono lbl').style('font-size', '11px').text('L = ' + F.int(c.L) + ': ' + F.si(mla(c.L), 'FLOP'));
      }
    }
    ctl.go(-1, false);
    let entered = false;
    return { update(c) { charts(c); }, enter() { growTile(); if (!entered) { entered = true; setTimeout(ctl.play, 500); } } };
  }

  // =====================================================================================
  // Attention Residuals lab
  // =====================================================================================
  function buildAttnRes(root) {
    const NB = C.arBlocks, BS = C.arBlock, NL = C.layers, NJ = 2 * NL + 1;   // 186 sublayer calls + the output
    const naive = C.arSrcTotal * C.d * 2, arFlops = 7 * C.arSrcTotal * C.d, transient = C.arSources * C.d * 2;
    root.innerHTML = `<div class="lab">
      <h1>Attention Residuals lab</h1>
      <p class="lede">A standard Transformer has a <b>residual stream</b>: every sublayer (attention or FFN) reads one running sum h and adds its output to it, h ← h + f(h). Kimi K3.1 has no such stream. Instead, before each of its 186 sublayers it runs a tiny <b>attention over depth</b>: a learned query vector w<sub>l</sub> (one per sublayer, the same for every token) scores a short list of earlier results with a softmax, and the sublayer’s input is their weighted mix. This is Block Attention Residuals (AttnRes).</p>
      <div class="card">
        <div class="card-h">
          <div><h2>What a sublayer can see</h2><p class="sub">The 93 layers are cut into 8 depth blocks of 12 layers (boundaries at layers 0, 12, …, 84; the last block has 9). Inside the current block, outputs are summed into a partial sum p. At each boundary p is frozen as a new block source b<sub>n</sub> and p restarts at 0. The sources of a call are the token embedding b<sub>0</sub>, every finished block, and p. Drag the slider or click the timeline.</p></div>
          <div class="btns"><button class="btn" id="ar-reset">↺</button><button class="btn" id="ar-prev">◀</button><button class="btn primary" id="ar-play">▶ Play</button><button class="btn" id="ar-next">▶|</button></div>
        </div>
        <div class="narr" id="ar-narr"></div>
        <svg class="chart" id="ar-svg" viewBox="0 0 900 360"></svg>
        <div class="inline-ctl"><label>sublayer <input type="range" id="ar-j" min="0" max="${NJ - 1}" value="49" style="width:420px"></label><span class="pill" id="ar-jv"></span></div>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>The softmax over sources, and what it replaces</h2><p class="sub">α<sub>i</sub> = softmax<sub>i</sub>( w<sub>l</sub> · RMSNorm(v<sub>i</sub>) ), input = Σ α<sub>i</sub> v<sub>i</sub>. Keys are the sources after an RMSNorm without gain, values are the raw sources. The sources partition everything computed so far, so giving each of them weight 1 with no normalization is exactly the standard residual stream. The pseudo-queries and sublayer outputs here are <b>simulated</b> (deterministic random vectors in 64 dimensions); in K3.1 the queries are learned and start at zero, i.e. uniform attention.</p></div>
          <div class="seg" id="ar-mode"><button data-v="ar" class="on">AttnRes (softmax)</button><button data-v="res">standard residual (all weights 1)</button></div>
        </div>
        <div class="inline-ctl"><label>pseudo-query scale ‖w‖ <input type="range" id="ar-sharp" min="0" max="400" value="150"></label><span class="pill" id="ar-sharpv"></span><span class="small muted">0 = how training starts: uniform α</span></div>
        <div class="row2">
          <div><h3 id="ar-ah">Weights on the sources</h3><svg class="chart" id="ar-alpha" viewBox="0 0 440 260"></svg></div>
          <div><h3>Size of the sublayer input through depth (simulated)</h3><svg class="chart" id="ar-norm" viewBox="0 0 440 260"></svg></div>
        </div>
        <p class="small" id="ar-normtxt"></p>
      </div>
      <div class="card">
        <h2>What it costs at inference</h2>
        <p class="sub">Sources read by each AttnRes call, layer by layer (the pre-mixer call of layer 0 is skipped: there is nothing to choose from yet). Hover for counts.</p>
        <svg class="chart" id="ar-cost" viewBox="0 0 900 230"></svg>
        <div class="stats" id="ar-stats" style="margin-top:12px"></div>
      </div>
      <div class="row2">
        <div class="card"><h2>Prefill activation memory</h2><p class="sub">During prefill every token carries its block sources through the whole stack: N·T·d values (N = 8 blocks). At 128K tokens that is ≈ 15 GB in bf16 for one sequence, the paper’s example. Sharding the block sources by sequence across 8 tensor-parallel ranks and prefilling in 16K-token chunks brings it under 0.3 GB per GPU. The dot follows the toolbar B and L.</p><svg class="chart" id="ar-pre" viewBox="0 0 560 330"></svg></div>
        <div class="card"><h2>Why it is cheap</h2>
          <ul class="small">
            <li><b>No cache.</b> AttnRes mixes over depth within one token. Nothing is kept between decode steps: no KV, no state.</li>
            <li><b>Tiny weights.</b> Two 7,168-dim query vectors (proj and norm gain, folded into one) per layer: ${F.int(P.ar)} parameters in all.</li>
            <li><b>Two-phase schedule.</b> All layers of a block share the same finished sources, so one batched pass scores them against every layer’s query at once; each layer then merges its own partial sum by online softmax. Per-layer I/O ≈ (N/S + 5)·d instead of 3d for a plain residual.</li>
            <li><b>Fused in Moonshot’s K3 serving stack.</b> At decode the inter-block pass runs on a side stream; the intra-block merge, the partial-sum update and the next RMSNorm are fused into the tensor-parallel all-reduce.</li>
            <li><b>Measured:</b> less than <b>2%</b> end-to-end inference latency overhead (AttnRes paper). <b>Benefit:</b> at Kimi Linear 48B scale, Block AttnRes matched a baseline trained with <b>1.25×</b> more compute; about 8 blocks recover most of the gain.</li>
          </ul>
          <p class="small muted">The 14.4 MB and 50 MFLOP per token are my estimates (1,002 sources × 7,168 × 2 B; about 7·n·d FLOPs per call). Real kernels read far less thanks to the two-phase schedule.</p>
        </div>
      </div>
    </div>`;

    // ---- structure of sublayer j
    function info(j) {
      if (j >= NJ - 1) return { kind: 'out', l: NL, nb: NB, n: C.arSources, pFrom: 84, pTo: NL - 1, pHalf: false };
      const l = j >> 1, ffn = j & 1;
      if (!ffn) {
        if (l === 0) return { kind: 'mix', l, nb: 0, n: 0, skip: true };
        const nb = Math.ceil(l / BS), last = BS * Math.floor((l - 1) / BS);
        return { kind: 'mix', l, nb, n: C.srcPreAttn(l), pFrom: last, pTo: l - 1, pHalf: false };
      }
      const nb = Math.floor(l / BS) + 1;
      return { kind: 'ffn', l, nb, n: C.srcPreMlp(l), pFrom: BS * Math.floor(l / BS), pTo: l - 1, pHalf: true };
    }
    const srcName = i => (i === 0 ? 'b₀' : 'b' + '₀₁₂₃₄₅₆₇'[i]);
    const blockRange = i => (i === 0 ? 'embedding' : 'Σ layers ' + (i - 1) * BS + '–' + (i * BS - 1));
    function pDesc(I) {
      if (I.skip) return 'p = embedding';
      const full = I.pTo >= I.pFrom ? 'layers ' + I.pFrom + (I.pTo > I.pFrom ? '–' + I.pTo : '') : '';
      return 'p = ' + (full || '') + (I.pHalf ? (full ? ' + ' : '') + 'mixer of layer ' + I.l : '') || 'p';
    }

    // ---- simulated vectors (toy width 64)
    const d = 64, rr = M.mulberry32(31337);
    const shared = d3.range(d).map(() => M.gauss(rr)); const sn = Math.hypot.apply(null, shared); shared.forEach((v, i) => { shared[i] = v / sn; });
    const rnd = s => d3.range(d).map(() => M.gauss(rr) * s);
    const emb = rnd(1 / Math.sqrt(d)).map((v, i) => v + 0.3 * shared[i]);
    const outs = d3.range(2 * NL).map(() => rnd(1 / Math.sqrt(d)).map((v, i) => v + 0.35 * shared[i]));
    const queries = d3.range(NJ).map(() => rnd(1 / Math.sqrt(d)));
    const add = (a, b) => a.map((x, i) => x + b[i]);
    const norm = v => Math.hypot.apply(null, v);
    const rms = v => { const r = Math.sqrt(d3.mean(v, x => x * x)) || 1; return v.map(x => x / r); };
    const st = { j: 49, mode: 'ar', sharp: 1.5 };
    // sources (vectors) at call j: blocks b0..b(nb-1) + p
    function sources(j) {
      const I = info(j);
      if (I.skip) return { I, vecs: [emb], names: ['p'] };
      const vecs = [], names = [];
      for (let b = 0; b < I.nb; b++) {
        if (b === 0) vecs.push(emb);
        else { let s = new Array(d).fill(0); for (let s2 = (b - 1) * BS * 2; s2 < b * BS * 2; s2++) s = add(s, outs[s2]); vecs.push(s); }
        names.push(srcName(b));
      }
      let p = new Array(d).fill(0);
      const endSub = I.kind === 'out' ? 2 * NL : I.kind === 'ffn' ? 2 * I.l + 1 : 2 * I.l;
      for (let s2 = I.pFrom * 2; s2 < endSub; s2++) p = add(p, outs[s2]);
      vecs.push(p); names.push('p');
      return { I, vecs, names };
    }
    function alphas(j, sharp) {
      const S = sources(j);
      if (S.I.skip) return { S, a: [1] };
      const w = queries[j].map(x => x * sharp);                       // score spread ≈ sharp
      const sc = S.vecs.map(v => d3.sum(rms(v), (x, i) => x * w[i]));
      const mx = d3.max(sc), e = sc.map(x => Math.exp(x - mx)), z = d3.sum(e);
      return { S, a: e.map(x => x / z), sc };
    }
    function inputNorms(sharp) {
      const resid = [], ar = [];
      let h = emb.slice();
      for (let j = 0; j < NJ; j++) {
        resid.push(norm(h));
        const A = alphas(j, sharp);
        let x = new Array(d).fill(0);
        A.S.vecs.forEach((v, i) => { x = add(x, v.map(t => t * A.a[i])); });
        ar.push(norm(x));
        if (j < 2 * NL) h = add(h, outs[j]);
      }
      return { resid, ar };
    }

    // ---- timeline svg
    const svg = d3.select('#ar-svg');
    const chipW = 88, chipP = 97, chipX = i => 18 + i * chipP, chipY = 30;
    const tlX0 = 26, tlX1 = 852, lw = (tlX1 - tlX0) / NL, tlY = 232, tickH = 26;
    const subX = j => (j >= NJ - 1 ? 872 : tlX0 + (j >> 1) * lw + (j & 1) * lw / 2);
    svg.append('text').attr('x', 18).attr('y', 18).attr('class', 'lbl').text('depth sources for the selected call');
    const chips = svg.append('g').selectAll('g').data(d3.range(NB + 1)).join('g').attr('transform', i => 'translate(' + chipX(i) + ',' + chipY + ')');
    chips.append('rect').attr('width', chipW).attr('height', 44).attr('rx', 8).style('stroke-width', 1.6);
    chips.append('text').attr('class', 'cn lbl').attr('x', chipW / 2).attr('y', 18).attr('text-anchor', 'middle').style('font-size', '13px').text(i => (i === NB ? 'p' : srcName(i)));
    chips.append('text').attr('class', 'cd').attr('x', chipW / 2).attr('y', 34).attr('text-anchor', 'middle').style('font-size', '9.5px').text(i => (i === NB ? 'partial sum' : blockRange(i)));
    chips.on('mousemove', (ev, i) => {
      const A = alphas(st.j, st.sharp), I = A.S.I;
      const k = i === NB ? A.a.length - 1 : i;
      const on = i === NB ? true : i < I.nb;
      TT.show('<b>' + (i === NB ? 'p · partial sum' : srcName(i) + ' · ' + blockRange(i)) + '</b><br>' + (I.skip ? 'no AttnRes call here' : on ? 'source of this call · α = ' + A.a[k].toFixed(3) : 'not finished yet at this depth'), ev);
    }).on('mouseleave', () => TT.hide());
    const arcs = svg.append('g');
    // block bands
    const bands = svg.append('g');
    for (let b = 0; b < NB; b++) {
      const l0 = b * BS, l1 = Math.min(NL, (b + 1) * BS);
      bands.append('rect').attr('x', tlX0 + l0 * lw).attr('y', tlY - 20).attr('width', (l1 - l0) * lw - 1).attr('height', tickH + 48).attr('rx', 4)
        .style('fill', b % 2 ? 'var(--bg2)' : 'var(--bg)').style('stroke', 'var(--line)');
      bands.append('text').attr('x', tlX0 + (l0 + l1) / 2 * lw).attr('y', tlY - 7).attr('text-anchor', 'middle').style('font-size', '9.5px')
        .text(b < NB - 1 ? 'layers ' + l0 + '–' + (l1 - 1) + ' → b' + '₀₁₂₃₄₅₆₇₈'[b + 1] : 'layers 84–92 → p');
      bands.append('line').attr('x1', tlX0 + l0 * lw).attr('x2', tlX0 + l0 * lw).attr('y1', tlY - 26).attr('y2', tlY + tickH + 30).style('stroke', 'var(--ink)').style('opacity', 0.5);
    }
    const ticks = svg.append('g').selectAll('rect').data(d3.range(NJ)).join('rect')
      .attr('x', j => subX(j)).attr('y', tlY + 4).attr('width', j => (j >= NJ - 1 ? 10 : lw / 2 - 0.8)).attr('height', tickH).attr('rx', 1)
      .style('fill', j => (j >= NJ - 1 ? 'var(--route-s)' : j & 1 ? (j === 1 ? 'var(--gemm-s)' : 'var(--op-s)') : C.isMla(j >> 1) ? 'var(--mm-s)' : 'var(--mem-s)'))
      .style('cursor', 'pointer')
      .on('click', (ev, j) => { ctl.pause(); ctl.go(j); })
      .on('mousemove', (ev, j) => { const I = info(j); TT.show('<b>' + (I.kind === 'out' ? 'output AttnRes (before the final norm)' : 'layer ' + I.l + ', before the ' + (I.kind === 'mix' ? (C.isMla(I.l) ? 'DSA mixer' : 'KDA mixer') : (I.l === 0 ? 'dense FFN' : 'MoE FFN'))) + '</b><br>' + (I.skip ? 'no AttnRes call (no blocks yet)' : I.n + ' sources'), ev); })
      .on('mouseleave', () => TT.hide());
    svg.append('text').attr('x', 872).attr('y', tlY + tickH + 18).attr('text-anchor', 'middle').style('font-size', '9.5px').text('out');
    const cursor = svg.append('path').style('fill', 'var(--accent)');
    // legend + accumulator
    const leg = svg.append('g').attr('transform', 'translate(26,' + (tlY + tickH + 44) + ')');
    [['var(--mem-s)', 'KDA mixer'], ['var(--mm-s)', 'DSA mixer'], ['var(--op-s)', 'MoE FFN'], ['var(--gemm-s)', 'dense FFN (layer 0)'], ['var(--route-s)', 'output call']].forEach((dd, i) => {
      leg.append('rect').attr('x', i * 140).attr('y', -9).attr('width', 10).attr('height', 10).attr('rx', 2).style('fill', dd[0]);
      leg.append('text').attr('x', i * 140 + 15).attr('y', 0).text(dd[1]);
    });
    const pBar = svg.append('rect').attr('y', tlY + tickH + 6).attr('height', 4).attr('rx', 2).style('fill', 'var(--accent)');
    const fly = svg.append('rect').attr('width', chipW).attr('height', 44).attr('rx', 8).style('fill', 'var(--accent)').style('opacity', 0).style('pointer-events', 'none');

    function renderTimeline(j, animate) {
      const A = alphas(j, st.sharp), I = A.S.I;
      const t = d3.transition().duration(animate ? dur(450) : 0);
      chips.select('rect').transition(t).style('fill', i => ((i === NB || i < I.nb) && !I.skip ? (i === NB ? 'var(--accent-soft)' : 'var(--route-f)') : (i === NB && I.skip ? 'var(--accent-soft)' : 'var(--bg2)')))
        .style('stroke', i => ((i === NB || i < I.nb) && !I.skip ? (i === NB ? 'var(--accent)' : 'var(--route-s)') : 'var(--line)'))
        .style('opacity', i => (i === NB || i < I.nb ? 1 : 0.45));
      chips.select('text.cd').text(i => (i === NB ? (I.skip ? 'embedding (layer 0)' : pDesc(I).replace('p = ', '')) : blockRange(i)));
      ticks.style('opacity', jj => (jj <= j ? 1 : 0.3)).style('stroke', jj => (jj === j ? 'var(--accent)' : 'none')).style('stroke-width', 2);
      const xs = subX(j) + (j >= NJ - 1 ? 5 : lw / 4);
      cursor.transition(t).attr('d', 'M' + xs + ',' + (tlY + 2) + ' l-6,-9 l12,0 z');
      // p accumulator under the current block
      const pl0 = I.skip ? 0 : I.pFrom, plEnd = I.kind === 'out' ? NL : I.l + (I.kind === 'ffn' ? 0.5 : 0);
      pBar.transition(t).attr('x', tlX0 + pl0 * lw).attr('width', Math.max(0, (plEnd - pl0) * lw));
      arcs.selectAll('*').remove();
      if (!I.skip) {
        const srcIdx = d3.range(I.nb).concat([NB]);
        srcIdx.forEach((si, k) => {
          const x1 = chipX(si) + chipW / 2, y1 = chipY + 44, w = st.mode === 'ar' ? 1 + 12 * A.a[k] : 2.5;
          const p = arcs.append('path').attr('d', 'M' + x1 + ',' + y1 + ' C' + x1 + ',' + (y1 + 80) + ' ' + xs + ',' + (tlY - 90) + ' ' + xs + ',' + (tlY - 6))
            .style('fill', 'none').style('stroke', si === NB ? 'var(--accent)' : 'var(--route-s)').style('stroke-width', w).style('opacity', 0.75);
          if (animate && !reduce) { const len = p.node().getTotalLength(); p.attr('stroke-dasharray', len).attr('stroke-dashoffset', len).transition().delay(k * 15).duration(260).attr('stroke-dashoffset', 0); }
        });
      }
      // a boundary was just crossed: animate p flying into its block slot
      if (animate && !reduce && I.kind === 'ffn' && I.l % BS === 0) {
        const b = I.l / BS;
        fly.interrupt().attr('x', chipX(NB)).attr('y', chipY).style('opacity', 0.55).transition().duration(700).ease(d3.easeCubicInOut).attr('x', chipX(b)).style('opacity', 0);
      }
      $('#ar-jv').textContent = I.kind === 'out' ? 'output · 9 sources' : 'layer ' + I.l + ' · before the ' + (I.kind === 'mix' ? 'mixer' : 'FFN') + ' · ' + (I.skip ? 'no call' : I.n + ' sources');
      $('#ar-narr').innerHTML = narr(I, A);
    }
    function narr(I, A) {
      if (I.skip) return '<b class="stepn">layer 0 · mixer</b>The first sublayer has nothing to choose from: no block has been finished, so its input is simply the embedding. Then layer 0 is a block boundary: the embedding is pushed as b<sub>0</sub> and p restarts at 0.';
      const top = A.a.indexOf(d3.max(A.a)), nm = top === A.a.length - 1 ? 'p' : srcName(top);
      const head = '<b class="stepn">' + (I.kind === 'out' ? 'output' : 'layer ' + I.l + ' · ' + (I.kind === 'mix' ? 'before the mixer' : 'before the FFN')) + '</b>';
      const cnt = I.kind === 'mix' ? '1 + ⌈' + I.l + '/12⌉ = ' + I.n : I.kind === 'ffn' ? '2 + ⌊' + I.l + '/12⌋ = ' + I.n : '8 blocks + p = 9';
      const bnd = I.kind === 'mix' && I.l % BS === 0 ? ' This layer is a block boundary: right after this call, p (the sum of layers ' + (I.l - BS) + '–' + (I.l - 1) + ') becomes b' + '₀₁₂₃₄₅₆₇'[I.l / BS] + ' and p restarts at 0.' : '';
      return head + 'This call mixes <b>' + I.n + '</b> sources (' + cnt + '): ' + A.S.names.join(', ') + ', where ' + pDesc(I) + '. ' +
        (st.mode === 'ar' ? 'Its query puts the most weight on ' + nm + ' (α = ' + A.a[top].toFixed(2) + ', simulated).' : 'As a plain residual it would just add them all with weight 1.') + bnd;
    }

    // ---- alpha bars
    const AW = 440, AH = 260, am = { l: 44, r: 10, t: 26, b: 40 };
    const asvg = d3.select('#ar-alpha');
    const ay = d3.scaleLinear().domain([0, 1.05]).range([AH - am.b, am.t]);
    asvg.append('g').attr('class', 'axis').attr('transform', 'translate(' + am.l + ',0)').call(d3.axisLeft(ay).ticks(5));
    const axG = asvg.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (AH - am.b) + ')');
    asvg.append('text').attr('transform', 'translate(12,' + (AH / 2) + ') rotate(-90)').attr('text-anchor', 'middle').text('weight on the source');
    const aCap = asvg.append('text').attr('x', am.l).attr('y', 12).attr('class', 'lbl');
    const aG = asvg.append('g');
    function renderAlpha(j, animate) {
      const A = alphas(j, st.sharp), n = A.a.length;
      const ax = d3.scaleBand().domain(d3.range(9)).range([am.l, AW - am.r]).padding(0.2);
      const vals = A.S.I.skip ? [1] : st.mode === 'ar' ? A.a : A.a.map(() => 1);
      axG.call(d3.axisBottom(ax).tickFormat(i => (i < n ? A.S.names[i] : '')));
      const t = d3.transition().duration(animate ? dur(600) : 0);
      const bars = aG.selectAll('rect').data(d3.range(9));
      bars.join('rect').attr('x', i => ax(i)).attr('width', ax.bandwidth()).attr('rx', 3)
        .style('fill', i => (i === n - 1 ? 'var(--accent)' : 'var(--route-s)'))
        .on('mousemove', (ev, i) => { if (i < n) TT.show('<b>' + A.S.names[i] + '</b><br>' + (st.mode === 'ar' ? 'α = ' + A.a[i].toFixed(4) + (A.sc ? '<br>score w·RMSNorm(v) = ' + A.sc[i].toFixed(3) : '') : 'weight 1 (standard residual)') + '<br>‖v‖ = ' + norm(A.S.vecs[i]).toFixed(2) + ' (simulated)', ev); })
        .on('mouseleave', () => TT.hide())
        .transition(t).attr('y', i => ay(i < n ? vals[i] : 0)).attr('height', i => ay(0) - ay(i < n ? vals[i] : 0));
      const txt = aG.selectAll('text').data(d3.range(9));
      txt.join('text').attr('x', i => ax(i) + ax.bandwidth() / 2).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '9.5px')
        .transition(t).attr('y', i => ay(i < n ? vals[i] : 0) - 4).text(i => (i < n ? vals[i].toFixed(2) : ''));
      aCap.text(A.S.I.skip ? 'no call at layer 0 (input = embedding)' : st.mode === 'ar' ? 'softmax: Σ α = 1, a weighted average of ' + n + ' sources' : 'plain residual: Σ weights = ' + n + ', a plain sum');
      $('#ar-ah').textContent = st.mode === 'ar' ? 'Weights α on the ' + n + ' sources (simulated)' : 'Standard residual: weight 1 on each of the ' + n + ' sources';
    }

    // ---- norms through depth
    const nc = chart('#ar-norm', 440, 260, { l: 46, r: 12, t: 16, b: 40 });
    axisLabels(nc, 'sublayer (2 per layer)', '‖input‖ (toy units)');
    const nx = d3.scaleLinear().domain([0, NJ - 1]).range([nc.m.l, nc.W - nc.m.r]);
    nc.gx.call(d3.axisBottom(nx).tickValues([0, 24, 48, 72, 96, 120, 144, 168, 186]));
    let norms = null;
    function renderNorms(j) {
      const ny = d3.scaleLinear().domain([0, d3.max(norms.resid) * 1.08]).range([nc.H - nc.m.b, nc.m.t]);
      nc.gy.call(d3.axisLeft(ny).ticks(5));
      nc.body.selectAll('*').remove();
      for (let b = 1; b < NB; b++) nc.body.append('line').attr('x1', nx(2 * b * BS)).attr('x2', nx(2 * b * BS)).attr('y1', nc.m.t).attr('y2', nc.H - nc.m.b).style('stroke', 'var(--line)');
      pathLine(nc.body, norms.resid.map((v, i) => [nx(i), ny(v)]), 'var(--faint)', { dash: '6 4', op: st.mode === 'res' ? 1 : 0.7 });
      pathLine(nc.body, norms.ar.map((v, i) => [nx(i), ny(v)]), 'var(--accent)', { op: st.mode === 'ar' ? 1 : 0.7 });
      nc.body.append('text').attr('x', nx(100)).attr('y', ny(norms.resid[100]) - 10).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--muted)').text('standard residual');
      nc.body.append('text').attr('x', nx(150)).attr('y', ny(d3.max(norms.ar.slice(120))) - 8).attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--accent)').text('AttnRes');
      const v = st.mode === 'ar' ? norms.ar[j] : norms.resid[j];
      nc.body.append('circle').attr('cx', nx(j)).attr('cy', ny(v)).attr('r', 5).style('fill', st.mode === 'ar' ? 'var(--accent)' : 'var(--ink)');
      $('#ar-normtxt').innerHTML = 'With a plain residual stream every sublayer output stays in the sum forever, so the input keeps growing with depth (here to ' + norms.resid[NJ - 1].toFixed(1) +
        ' toy units by the output), and each new sublayer’s contribution is an ever smaller share of it. AttnRes inputs are weighted averages of a few sources, so they stay near the size of one block sum (at most ' + d3.max(norms.ar).toFixed(1) + ' here). Faint lines: the 12-layer block boundaries. Simulated with random sublayer outputs of similar size; the trend, not the numbers, is the point.';
    }
    hoverLog(nc, nx, () => [['standard residual', j => norms.resid[Math.round(Math.max(0, Math.min(NJ - 1, j)))], 'var(--faint)', ''], ['AttnRes', j => norms.ar[Math.round(Math.max(0, Math.min(NJ - 1, j)))], 'var(--accent)', '']], 'sublayer', v => String(Math.round(v)));

    function renderAll(j, animate) { st.j = j; $('#ar-j').value = j; renderTimeline(j, animate); renderAlpha(j, animate); renderNorms(j); }
    const ctl = stepper({ play: '#ar-play', next: '#ar-next', prev: '#ar-prev', min: 0, start: 49, max: () => NJ - 1, render: renderAll, delay: i => (i % (2 * BS) === 1 ? 1500 : 420), first: 200 });
    $('#ar-reset').onclick = () => { ctl.pause(); ctl.go(0); };
    $('#ar-play').onclick = () => { if (ctl.s.playing) ctl.pause(); else { if (ctl.s.i >= NJ - 1) ctl.go(0, false); ctl.play(); } };
    $('#ar-j').oninput = e => { ctl.pause(); ctl.go(+e.target.value, false); };
    segInit('#ar-mode', v => { st.mode = v; renderAll(st.j, true); });
    const onSharp = () => { st.sharp = +$('#ar-sharp').value / 100; $('#ar-sharpv').textContent = '‖w‖ = ' + st.sharp.toFixed(2); norms = inputNorms(st.sharp); renderAll(st.j, false); };
    $('#ar-sharp').oninput = onSharp;

    // ---- cost bars
    const cc = chart('#ar-cost', 900, 230, { l: 46, r: 12, t: 16, b: 40 });
    axisLabels(cc, 'layer', 'sources read');
    const cx = d3.scaleBand().domain(d3.range(NL + 1)).range([cc.m.l, cc.W - cc.m.r]).padding(0.12);
    const cy = d3.scaleLinear().domain([0, 2 * C.arSources]).range([cc.H - cc.m.b, cc.m.t]);
    cc.gx.call(d3.axisBottom(cx).tickValues([0, 12, 24, 36, 48, 60, 72, 84, NL]).tickFormat(l => (l === NL ? 'out' : l)));
    cc.gy.call(d3.axisLeft(cy).ticks(6));
    const costRows = d3.range(NL).map(l => ({ l, a: C.srcPreAttn(l), m: C.srcPreMlp(l) })).concat([{ l: NL, a: C.arSources, m: 0 }]);
    const cA = cc.body.selectAll('rect.a').data(costRows).join('rect').attr('class', 'a').attr('x', r => cx(r.l)).attr('width', cx.bandwidth()).attr('y', cy(0)).attr('height', 0).style('fill', r => (r.l === NL ? 'var(--route-s)' : 'var(--accent)'));
    const cM = cc.body.selectAll('rect.m').data(costRows).join('rect').attr('class', 'm').attr('x', r => cx(r.l)).attr('width', cx.bandwidth()).attr('y', cy(0)).attr('height', 0).style('fill', 'var(--route-s)').style('opacity', 0.55);
    [cA, cM].forEach(s => s.on('mousemove', (ev, r) => TT.show(r.l === NL ? '<b>output AttnRes</b><br>9 sources' : '<b>layer ' + r.l + '</b><br>before the mixer: ' + r.a + (r.l === 0 ? ' (skipped)' : '') + '<br>before the FFN: ' + r.m + '<br>total: ' + (r.a + r.m), ev)).on('mouseleave', () => TT.hide()));
    [['var(--accent)', 'before the mixer'], ['var(--route-s)', 'before the FFN (lighter) · output call']].forEach((dd, i) => {
      cc.svg.append('rect').attr('x', cc.m.l + 10 + i * 160).attr('y', cc.m.t).attr('width', 10).attr('height', 10).attr('rx', 2).style('fill', dd[0]).style('opacity', i ? 0.7 : 1);
      cc.svg.append('text').attr('x', cc.m.l + 25 + i * 160).attr('y', cc.m.t + 9).text(dd[1]);
    });
    cc.svg.append('text').attr('x', cc.W - cc.m.r).attr('y', cc.m.t + 9).attr('text-anchor', 'end').attr('class', 'lbl').text('Σ = ' + F.int(C.arSrcTotal) + ' source vectors per token');
    function growCost() {
      cA.attr('y', cy(0)).attr('height', 0).transition().delay(r => dur(r.l * 12)).duration(dur(500)).attr('y', r => cy(r.a)).attr('height', r => cy(0) - cy(r.a));
      cM.attr('y', cy(0)).attr('height', 0).transition().delay(r => dur(r.l * 12)).duration(dur(500)).attr('y', r => cy(r.a + r.m)).attr('height', r => cy(r.a) - cy(r.a + r.m));
    }
    $('#ar-stats').innerHTML =
      tile(F.int(C.arSrcTotal), 'source vectors read per token', C.arCalls - 1 + ' calls + the output call, ' + C.arSrcAvg.toFixed(2) + ' sources per call on average') +
      tile('≈ ' + F.si(naive, 'B'), 'naive reads per token (estimate)', F.int(C.arSrcTotal) + ' × 7,168 × 2 B in bf16') +
      tile('≈ ' + F.si(arFlops, 'FLOP'), 'per token (estimate)', 'about 7·n·d per call; under 0.03% of the ≈ 208 GFLOP of weight GEMMs') +
      tile('0 B', 'cross-token cache', 'per-token transient: at most 9 × 7,168 values = ' + F.si(transient, 'B') + ' in bf16') +
      tile('&lt; 2%', 'inference latency overhead', 'end to end, AttnRes paper') +
      tile('1.25×', 'compute-equivalent gain', 'Block AttnRes vs. baseline, Kimi Linear 48B scale');

    // ---- prefill activation memory
    const pc = chart('#ar-pre', 560, 330, { l: 64, r: 16, t: 16, b: 42 });
    axisLabels(pc, 'prompt length L (tokens, log)', 'block-source activations (log)');
    const px = d3.scaleLog().domain([1024, C.maxPos]).range([pc.m.l, pc.W - pc.m.r]);
    const PLs = logspace(1024, C.maxPos, 60);
    const actB = (B, L) => B * NB * L * C.d * 2;
    const PS = [['one GPU, no sharding', (B, L) => actB(B, L), 'var(--comm-s)'], ['sequence-sharded, TP8 (per GPU)', (B, L) => actB(B, L) / 8, 'var(--route-s)'], ['TP8 + 16K-token chunks (per GPU)', (B, L) => actB(B, Math.min(L, 16384)) / 8, 'var(--mm-s)']];
    let lastB = 1;
    hoverLog(pc, px, () => PS.map(s => [s[0], L => s[1](lastB, L), s[2], 'B']), 'L');
    function pre(c) {
      lastB = c.B;
      const y = d3.scaleLog().domain([actB(c.B, 16384) / 8 * 0.3, actB(c.B, C.maxPos) * 3]).range([pc.H - pc.m.b, pc.m.t]);
      pc.gx.call(d3.axisBottom(px).tickValues([1024, 16384, 131072, 1048576]).tickFormat(fmtL));
      pc.gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
      pc.body.selectAll('*').remove();
      [[HW.mem, 'one B300: 288 GB']].forEach(dd => {
        if (dd[0] > y.domain()[1]) return;
        pc.body.append('line').attr('x1', pc.m.l).attr('x2', pc.W - pc.m.r).attr('y1', y(dd[0])).attr('y2', y(dd[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.45);
        pc.body.append('text').attr('x', pc.m.l + 6).attr('y', y(dd[0]) - 4).style('font-size', '10.5px').text(dd[1]);
      });
      vline(pc, px(131072), 'var(--faint)', 0.6);
      pc.body.append('text').attr('x', px(131072) - 4).attr('y', pc.H - pc.m.b - 8).attr('text-anchor', 'end').style('font-size', '10.5px').text('128K: ' + F.si(actB(1, 131072), 'B') + ' per sequence');
      const Lc = Math.max(1024, c.L);
      PS.forEach((s, k) => {
        pathLine(pc.body, PLs.map(L => [px(L), y(s[1](c.B, L))]), s[2]);
        pc.body.append('text').attr('x', px(1200)).attr('y', y(s[1](c.B, 1200)) + [-8, -8, 15][k]).attr('class', 'lbl').style('font-size', '11px').style('fill', s[2]).text(s[0]);
        pc.body.append('circle').attr('cx', px(Lc)).attr('cy', y(s[1](c.B, Lc))).attr('r', 4.5).style('fill', s[2]);
      });
      pc.body.append('text').attr('x', Math.min(px(Lc) + 8, pc.W - 170)).attr('y', y(PS[0][1](c.B, Lc)) + 16).attr('class', 'mono lbl').style('font-size', '11px').text('B = ' + F.int(c.B) + ', L = ' + F.int(c.L) + ': ' + F.si(PS[0][1](c.B, c.L), 'B'));
    }

    norms = inputNorms(st.sharp);
    $('#ar-sharpv').textContent = '‖w‖ = ' + st.sharp.toFixed(2);
    ctl.go(49, false);
    let entered = false;
    return { update(c) { pre(c); }, enter() { growCost(); if (!entered) { entered = true; setTimeout(() => { ctl.go(0, false); ctl.play(); }, 600); } } };
  }

  // =====================================================================================
  // Compute & memory lab
  // =====================================================================================
  const EXP_IDS = ['e1', 'e3', 'e2'];
  const sumW = (ids, c) => d3.sum(ids, id => G.cost[id](c).w);
  // decode bytes per step, by part
  function byteParts(B, L) {
    const c = ctxOf(B, 1, L);
    return [
      ['KDA projections (bf16)', C.kdaLayers * sumW(G.OPS.kda, c), 'var(--mem-s)'],
      ['DSA projections + indexer (bf16)', C.mlaLayers * sumW(G.OPS.dsa.concat(G.OPS.idx), c), 'var(--mm-s)'],
      ['shared experts (bf16)', C.moeLayers * sumW(['s1', 's3', 's2'], c), 'var(--gemm-s)'],
      ['latent down/up + norm (bf16)', C.moeLayers * sumW(['ld', 'lu', 'lnorm'], c), 'var(--g16-s)'],
      ['routers (bf16 + fp32 bias)', C.moeLayers * sumW(['R'], c), 'var(--op-s)'],
      ['dense FFN, layer 0 (bf16)', sumW(G.OPS.dense, c), 'var(--stack-s)'],
      ['LM head (bf16)', G.cost.head(c).w, 'var(--faint)'],
      ['AttnRes + norms', C.layers * sumW(G.OPS.skel, c) + G.cost.arout(c).w + G.cost.fn(c).w, 'var(--line)'],
      ['MXFP4 routed experts touched', C.moeLayers * sumW(EXP_IDS, c), 'var(--route-s)'],
      ['cache: index keys + chosen rows read, KDA state read & written', M.readK31(B, L) + 2 * M.stateBytes(B), 'var(--comm-s)'],
    ];
  }
  function stepTime(c, gpus) {
    const mc = G.modelCost(c).total;
    let ef = 0; EXP_IDS.forEach(id => { ef += G.cost[id](c).flops; }); ef *= C.moeLayers;
    const tc = ((mc.flops - ef) / HW.bf16 + ef / HW.fp8) / gpus, tm = (mc.w + mc.a) / (HW.hbm * gpus);
    return { t: Math.max(tc, tm), tc, tm, mc };
  }

  function buildMemory(root) {
    root.innerHTML = `<div class="lab">
      <h1>Compute &amp; memory</h1>
      <p class="lede">What one forward step of Kimi K3.1 costs at the toolbar settings (phase, batch B, context L), from the same per-operation formulas the diagrams use. Numbers are idealized: perfect overlap, no communication, uniform expert routing. Hardware: B300 spec peaks (bf16 2.25 PFLOP/s dense, fp8 4.5, HBM 8 TB/s, 288 GB), the GPU of vLLM’s default 8 × B300 recipe.</p>
      <div class="stats" id="mm-stats"></div>
      <div class="row2" style="margin-top:18px">
        <div class="card"><h2>Cache versus context</h2><p class="sub">Total inference cache for the toolbar batch B. K3.1’s hybrid (latents and index keys in 24 DSA layers + 69 fixed KDA states), Kimi K3 without the index keys, and the hypothetical “all 93 layers MLA” (derived). Sparse attention reads less of the cache; it does not make it smaller.</p><svg class="chart" id="mm-kv" viewBox="0 0 560 340"></svg></div>
        <div class="card"><h2>FLOPs per generated token</h2><p class="sub">One decode step for one sequence. Weight GEMMs (≈ 2 × 104B used parameters) and the KDA recurrence cost the same at any context; attention is capped at 2,048 tokens, so only the indexers’ scan still grows with L. The dashed line is Kimi K3’s full attention.</p><svg class="chart" id="mm-fl" viewBox="0 0 560 340"></svg></div>
      </div>
      <div class="card">
        <h2>Bytes moved per decode step versus batch</h2>
        <p class="sub">Every decode step must stream every bf16 non-expert weight once, whatever the batch: about 112 GB, of which the KDA projections alone are ≈ 61 GB. Expert weights are MXFP4 and only the touched experts are read: 16 per layer at B = 1 (≈ 25.8 GB), all 896 at large batch (1.45 TB). So at small batch the bf16 parts dominate. The cache line uses the toolbar L.</p>
        <svg class="chart" id="mm-by" viewBox="0 0 900 330"></svg>
        <h3 id="mm-bbh"></h3>
        <svg class="chart" id="mm-bb" viewBox="0 0 900 70"></svg>
        <div class="legend-grid small" id="mm-bbl" style="margin-top:6px"></div>
      </div>
      <div class="card">
        <div class="card-h"><div><h2>Cost of one layer, operation by operation</h2><p class="sub" id="mm-tsub"></p></div>
          <div class="seg" id="mm-kind"><button data-v="kda" class="on">KDA layer</button><button data-v="dsa">DSA layer</button><button data-v="kda0">Layer 0</button></div></div>
        <div class="tablewrap"><table class="ops" id="mm-table"></table></div>
      </div>
    </div>`;
    let kind = 'kda', lastC = null;
    segInit('#mm-kind', v => { kind = v; if (lastC) table(lastC); });
    const kv = chart('#mm-kv', 560, 340, { l: 64, r: 16, t: 16, b: 42 });
    const fl = chart('#mm-fl', 560, 340, { l: 64, r: 16, t: 16, b: 42 });
    const by = chart('#mm-by', 900, 330, { l: 64, r: 230, t: 16, b: 42 });
    axisLabels(kv, 'context length L (tokens, log)', 'cache for B sequences (log)');
    axisLabels(fl, 'context length L (tokens, log)', 'FLOPs per generated token (log)');
    axisLabels(by, 'batch B (sequences decoded together, log)', 'bytes read per decode step (log)');
    const tickL = [1024, 16384, 262144, 1048576];

    function kvChart(c) {
      const { W, H, m, gx, gy, body } = kv;
      const x = d3.scaleLog().domain([1024, C.maxPos]).range([m.l, W - m.r]);
      const Ls = logspace(1024, C.maxPos, 50);
      const S = [
        ['all 93 layers MLA', L => c.B * L * C.allMlaBytesTok, 'var(--faint)', '6 4'],
        ['K3.1: latents + index keys + KDA state', L => M.cacheBytes(c.B, L), 'var(--mem-s)', null],
        ['Kimi K3: no index keys', L => c.B * L * C.k3KvBytesTok + M.stateBytes(c.B), 'var(--blue)', '2 3'],
      ];
      const y = d3.scaleLog().domain([M.stateBytes(c.B) * 0.02, S[0][1](C.maxPos) * 3]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues(tickL).tickFormat(fmtL));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
      body.selectAll('*').remove();
      const free = 8 * HW.mem - P.bytes;
      [[8 * HW.mem, '8 × B300 HBM: ' + F.si(8 * HW.mem, 'B')], [free, 'left after the 1.56 TB of weights']].forEach(d => {
        if (d[0] < y.domain()[0] || d[0] > y.domain()[1]) return;
        body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(d[0])).attr('y2', y(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.45);
        body.append('text').attr('x', m.l + 6).attr('y', y(d[0]) + (d[0] === free ? 13 : -4)).style('font-size', '10.5px').text(d[1]);
      });
      const Lc = Math.max(1024, c.L);
      S.forEach((s, k) => {
        pathLine(body, Ls.map(L => [x(L), y(s[1](L))]), s[2], { dash: s[3] });
        const ly = H - m.b - 26 - 14 * (S.length - 1 - k);      // legend in the clear space under the curves
        body.append('line').attr('x1', W - m.r - 26).attr('x2', W - m.r - 4).attr('y1', ly - 4).attr('y2', ly - 4).style('stroke', s[2]).style('stroke-width', 2.5).style('stroke-dasharray', s[3]);
        body.append('text').attr('x', W - m.r - 32).attr('y', ly).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '11px').style('fill', s[2]).text(s[0]);
        body.append('circle').attr('cx', x(Lc)).attr('cy', y(s[1](Lc))).attr('r', 4).style('fill', s[2]);
      });
      body.append('text').attr('x', W - m.r - 4).attr('y', H - m.b - 8).attr('text-anchor', 'end').attr('class', 'mono lbl').style('font-size', '11px').text('K3.1: ' + F.si(M.cacheBytes(c.B, c.L), 'B') + ' at L = ' + F.int(c.L));
      vline(kv, x(Lc), 'var(--blue)', 0.4);
      hoverLog(kv, x, () => S.map(s => [s[0], s[1], s[2], 'B']), 'L');
    }
    const one = L => ctxOf(1, 1, L);
    const mlaCore = L => C.mlaLayers * G.coreFlops('dsa', one(L)), kdaCore = C.kdaLayers * G.coreFlops('kda', one(1));
    const tot = L => G.modelCost(one(L)).total.flops, gem = L => tot(L) - mlaCore(L) - kdaCore;
    function flChart(c) {
      const { W, H, m, gx, gy, body } = fl;
      const x = d3.scaleLog().domain([1024, C.maxPos]).range([m.l, W - m.r]);
      const Ls = logspace(1024, C.maxPos, 50);
      const y = d3.scaleLog().domain([kdaCore * 0.4, M.base.core(C.maxPos) * 3]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues(tickL).tickFormat(fmtL));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, '')));
      body.selectAll('*').remove();
      const S = [['weight GEMMs and the rest', gem, 'var(--gemm-s)', null], ['DSA cores (24 layers)', mlaCore, 'var(--mm-s)', null], ['KDA cores (69 layers)', () => kdaCore, 'var(--mem-s)', null], ['total', tot, 'var(--ink)', null], ['Kimi K3: full attention (24 layers)', M.base.core, 'var(--comm-s)', '6 4']];
      S.forEach((s, k) => {
        pathLine(body, Ls.map(L => [x(L), y(s[1](L))]), s[2], { dash: s[3], w: k === 3 ? 1.8 : 2.5 });
        if (k === 4) body.append('text').attr('x', x(700000)).attr('y', y(s[1](700000)) - 10).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '11px').style('fill', s[2]).text(s[0]);
        if (k < 3) body.append('text').attr('x', x(1200)).attr('y', y(s[1](1200)) + (k === 1 ? 16 : -8)).attr('class', 'lbl').style('font-size', '11px').style('fill', s[2]).text(s[0] + (k === 2 ? ': ' + F.si(kdaCore, 'FLOP') : ''));
      });
      let lo = 1024, hi = C.maxPos;
      for (let i = 0; i < 50; i++) { const md = Math.sqrt(lo * hi); if (mlaCore(md) < gem(md)) lo = md; else hi = md; }
      vline(fl, x(lo));
      body.append('text').attr('x', x(lo) - 6).attr('y', H - m.b - 8).attr('text-anchor', 'end').style('font-size', '10.5px').text('DSA cores = GEMMs at L ≈ ' + F.int(lo));
      body.append('text').attr('x', W - m.r).attr('y', y(kdaCore) - 12).attr('text-anchor', 'end').attr('class', 'mono').style('font-size', '10.5px')
        .text('1M: ' + F.si(mlaCore(C.maxPos), 'FLOP') + ' DSA cores vs ' + F.si(gem(C.maxPos), 'FLOP') + ' GEMMs');
      const Lc = Math.max(1024, c.L);
      body.append('circle').attr('cx', x(Lc)).attr('cy', y(tot(Lc))).attr('r', 5).style('fill', 'var(--ink)');
      body.append('text').attr('x', Math.min(x(Lc) - 4, W - 90)).attr('y', y(tot(Lc)) - 14).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(tot(Lc), 'FLOP'));
      hoverLog(fl, x, () => S.map(s => [s[0], s[1], s[2], 'FLOP']), 'L');
    }
    function byChart(c) {
      const { W, H, m, gx, gy, body } = by;
      const Bs = logspace(1, 4096, 48), x = d3.scaleLog().domain([1, 4096]).range([m.l, W - m.r]);
      const grp = (B, L) => { const p = byteParts(B, L); return { bf: d3.sum(p.slice(0, 8), d => d[1]), ex: p[8][1], ca: p[9][1] }; };
      const S = [['bf16 + fp32 non-expert weights', B => grp(B, c.L).bf, 'var(--gemm-s)', null], ['MXFP4 expert weights touched', B => grp(B, c.L).ex, 'var(--route-s)', null],
        ['cache traffic at L = ' + F.int(c.L), B => grp(B, c.L).ca, 'var(--comm-s)', '6 4'], ['total', B => { const g = grp(B, c.L); return g.bf + g.ex + g.ca; }, 'var(--ink)', null]];
      const y = d3.scaleLog().domain([Math.min(grp(1, c.L).ca, 1e9) * 0.5, S[3][1](4096) * 2.5]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues([1, 4, 16, 64, 256, 1024, 4096]).tickFormat(d3.format('d')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
      body.selectAll('*').remove();
      S.forEach((s, k) => {
        pathLine(body, Bs.map(B => [x(B), y(s[1](B))]), s[2], { dash: s[3], w: k === 3 ? 1.8 : 2.5 });
        body.append('text').attr('x', W - m.r + 8).attr('y', y(s[1](4096)) + [4, 4, 4, -10][k] + (k === 1 ? 12 : 0)).attr('class', 'lbl').style('font-size', '11px').style('fill', s[2]).text(s[0] + ' ' + F.si(s[1](4096), 'B'));
      });
      const Bc = Math.min(4096, c.B);
      S.slice(0, 3).forEach(s => body.append('circle').attr('cx', x(Bc)).attr('cy', y(s[1](Bc))).attr('r', 4.5).style('fill', s[2]));
      vline(by, x(Bc), 'var(--blue)', 0.5);
      hoverLog(by, x, () => S.map(s => [s[0], s[1], s[2], 'B']), 'B');
      // stacked bar for the toolbar B
      const parts = byteParts(c.B, c.L), total = d3.sum(parts, d => d[1]);
      $('#mm-bbh').textContent = 'At B = ' + F.int(c.B) + ', L = ' + F.int(c.L) + ': ' + F.si(total, 'B') + ' per decode step, ' + pct(d3.sum(parts.slice(0, 8), d => d[1]) / total) + ' of it bf16/fp32 non-expert weights';
      const bx = d3.scaleLinear().domain([0, total]).range([0, 900]);
      let acc = 0;
      const segs = parts.map(p => { const s = { p, x0: acc }; acc += p[1]; return s; });
      const bb = d3.select('#mm-bb');
      bb.selectAll('rect').data(segs).join('rect').attr('y', 4).attr('height', 34).style('fill', s => s.p[2]).style('stroke', 'var(--panel)')
        .on('mousemove', (ev, s) => TT.show('<b>' + s.p[0] + '</b><br>' + F.si(s.p[1], 'B') + ' · ' + pct(s.p[1] / total), ev)).on('mouseleave', () => TT.hide())
        .transition().duration(dur(600)).attr('x', s => bx(s.x0)).attr('width', s => Math.max(0, bx(s.p[1]) - 0.5));
      bb.selectAll('text').data(segs).join('text').attr('y', 56).attr('class', 'mono').style('font-size', '10px')
        .attr('x', s => bx(s.x0) + 2).text(s => (bx(s.p[1]) > 60 ? pct(s.p[1] / total, 0) : ''));
      $('#mm-bbl').innerHTML = parts.map(p => '<div class="row"><span class="sw" style="background:' + p[2] + ';border-color:' + p[2] + '"></span>' + p[0] + ' · <b class="mono">' + F.si(p[1], 'B') + '</b></div>').join('');
    }
    function stats(c) {
      const o = one(c.L), perTok = tot(c.L), att = mlaCore(c.L);
      const dec = stepTime(ctxOf(c.B, 1, c.L), 8);
      const pre = G.modelCost(ctxOf(c.B, c.L, c.L)).total;
      const kvB = M.kvBytes(c.B, c.L), stB = M.stateBytes(c.B), fit = P.bytes + kvB + stB <= 8 * HW.mem;
      void o;
      $('#mm-stats').innerHTML =
        tile(F.si(P.bytes, 'B'), 'weights (checkpoint)', 'MXFP4 experts ' + F.si(P.q4Params * P.q4BytesPerParam, 'B') + ' + bf16 ' + F.si(2 * P.bf16Params, 'B') + ' + fp32 ' + F.si(4 * P.fp32Params, 'B')) +
        tile(F.si(kvB + stB, 'B'), 'cache at B = ' + F.int(c.B) + ', L = ' + F.int(c.L), F.si(kvB, 'B') + ' latents + index keys (33,792 B × B·L) + ' + F.si(stB, 'B') + ' KDA state') +
        tile(F.si(perTok, 'FLOP'), 'per generated token at L = ' + F.int(c.L), F.si(perTok - att - kdaCore, 'FLOP') + ' GEMMs etc. + ' + F.si(att, 'FLOP') + ' indexers + attention + ' + F.si(kdaCore, 'FLOP') + ' KDA') +
        tile(F.si(dec.mc.w, 'B'), 'weights read per decode step', 'B = ' + F.int(c.B) + ': all non-expert weights + ' + K.uniqExperts(c.B).toFixed(1) + ' experts per layer') +
        tile(F.si(pre.flops, 'FLOP'), 'to prefill B × L tokens', F.si(pre.flops / (c.B * c.L), 'FLOP') + ' per prompt token') +
        tile(F.time(dec.t), 'decode step, 8 × B300 lower bound', (dec.tm >= dec.tc ? 'memory-bound' : 'compute-bound') + ' · ' + F.int(c.B / dec.t) + ' tok/s ideal · ' + (fit ? 'weights + cache fit in 2.30 TB HBM' : '<b>weights + cache exceed 2.30 TB HBM</b>'));
    }
    function table(c) {
      const ids = G.layerOps(kind, c);
      const rows = ids.map(id => ({ id, k: G.cost[id](c) })).filter(r => r.k.flops || r.k.w || r.k.a);
      const tm = r => { const fp = EXP_IDS.includes(r.id) ? HW.fp8 : HW.bf16; return { tc: r.k.flops / fp, tb: (r.k.w + r.k.a) / HW.hbm }; };
      const totK = K.sum(rows.map(r => r.k)), maxF = d3.max(rows, r => r.k.flops) || 1;
      $('#mm-tsub').innerHTML = { kda: 'KDA layer with latent MoE (× 68)', dsa: 'Gated DSA layer with latent MoE (× 24)', kda0: 'Layer 0: KDA + dense FFN (× 1)' }[kind] + ', ' +
        (c.mode === 'prefill' ? 'prefill of B = ' + F.int(c.B) + ' × ' + F.int(c.L) + ' tokens' : 'one decode step, B = ' + F.int(c.B) + ', L = ' + F.int(c.L)) +
        '. Times are roofline lower bounds on one B300: bf16 peak for every op, except the MXFP4 expert GEMMs, timed at the fp8 peak (4.5 PFLOP/s, MXFP8 activations).';
      let h = '<tr><th>operation</th><th class="num">FLOPs</th><th>share</th><th class="num">weights</th><th class="num">activations</th><th class="num">FLOP/B</th><th>bound</th><th class="num">≥ time</th></tr>';
      let tsum = 0;
      rows.forEach(r => {
        const b = r.k.w + r.k.a, t = tm(r); tsum += Math.max(t.tc, t.tb);
        h += '<tr><td>' + titleOf(r.id) + (EXP_IDS.includes(r.id) ? ' <span class="pill">fp8 peak</span>' : '') + '</td><td class="num">' + F.si(r.k.flops, '') + '</td><td class="barc"><i style="width:' + (r.k.flops / maxF * 100) + '%"></i></td><td class="num">' + F.si(r.k.w, 'B') + '</td><td class="num">' + F.si(r.k.a, 'B') +
          '</td><td class="num">' + (b ? (r.k.flops / b).toFixed(1) : '–') + '</td><td class="' + (!b ? 'muted">fused' : t.tb >= t.tc ? 'bound-m">memory' : 'bound-c">compute') + '</td><td class="num">' + F.time(Math.max(t.tc, t.tb)) + '</td></tr>';
      });
      const tb = totK.w + totK.a;
      h += '<tr class="tot"><td>Layer total</td><td class="num">' + F.si(totK.flops, '') + '</td><td></td><td class="num">' + F.si(totK.w, 'B') + '</td><td class="num">' + F.si(totK.a, 'B') + '</td><td class="num">' + (totK.flops / tb).toFixed(1) + '</td><td></td><td class="num">' + F.time(tsum) + '</td></tr>';
      $('#mm-table').innerHTML = h;
    }
    return { update(c) { lastC = c; stats(c); kvChart(c); flChart(c); byChart(c); table(c); } };
  }

  // =====================================================================================
  // Parameters lab
  // =====================================================================================
  function buildParams(root) {
    root.innerHTML = `<div class="lab">
      <h1>Where the 2.78 trillion parameters live</h1>
      <p class="lede">Each rectangle’s area is a share of Kimi K3.1’s ${F.int(P.total)} parameters (exact counts from the checkpoint’s tensor shapes; MXFP4 values counted as parameters, their scales not). <b>Used per token</b> shows what one text token touches: every mixer, the shared experts, routers and head, but only 16 of the 896 routed experts per layer, ${F.int(P.active)} (104.4B) in all; like the K3 report, it leaves out the input embedding (a lookup) and the vision tower. <b>Bytes</b> sizes each block by its storage: MXFP4 at 4.25 bits, bf16, fp32.</p>
      <div class="card">
        <div class="card-h"><div class="seg" id="pa-mode"><button data-v="stored" class="on">Stored</button><button data-v="active">Used per token</button><button data-v="bytes">Bytes</button></div></div>
        <div id="pa-scale" style="margin:14px 0 10px"></div>
        <svg class="chart" id="pa-tree" viewBox="0 0 1100 560"></svg>
        <div class="legend-grid small" id="pa-legend" style="margin-top:10px"></div>
      </div>
      <div class="card"><h2>Parameter budget</h2><p class="sub">Exact counts. The rows sum to the totals shown.</p><div class="tablewrap" style="max-height:none"><table class="ops" id="pa-table"></table></div></div>
    </div>`;
    const nK = C.kdaLayers, nM = C.mlaLayers, nE = C.moeLayers, n = C.layers;
    const kdaFp32 = P.conv + P.dtBias + P.aLog + P.oNorm;
    // [id, name, type, stored, active, bytes]
    const leaf = (id, name, type, stored, active, bytes) => ({ id, name, type, stored, active, bytes });
    const bf = x => 2 * x;
    const groups = [
      { id: 'moe', name: 'Latent MoE × 92', children: [
        leaf('routed', 'Routed experts 896 × 92', 'routed', nE * P.routed, nE * C.topk * P.expert, nE * P.routed * P.q4BytesPerParam),
        leaf('shared', 'Shared experts × 92', 'shared', nE * P.sharedFfn, nE * P.sharedFfn, bf(nE * P.sharedFfn)),
        leaf('latent', 'Latent down/up + norm × 92', 'latent', nE * P.latent, nE * P.latent, bf(nE * P.latent)),
        leaf('router', 'Routers + bias × 92', 'router', nE * P.router, nE * P.router, bf(nE * P.gateW) + 4 * nE * C.experts)] },
      { id: 'kda', name: 'KDA attention × 69', children: [
        leaf('kdap', 'q, k, v, g, o projections × 69', 'kda', nK * 5 * P.kq, nK * 5 * P.kq, bf(nK * 5 * P.kq)),
        leaf('kdas', 'gates, β, conv, small × 69', 'kda', nK * (P.fa + P.fb + P.kb + kdaFp32), nK * (P.fa + P.fb + P.kb + kdaFp32), bf(nK * (P.fa + P.fb + P.kb)) + 4 * nK * kdaFp32)] },
      { id: 'dsa', name: 'Gated DSA attention × 24', children: [leaf('dsa', 'MLA projections + norms × 24', 'dsa', nM * P.mla, nM * P.mla, bf(nM * P.mla)), leaf('idx', 'Indexers × 24 (new in K3.1)', 'idx', nM * P.indexer, nM * P.indexer, bf(nM * P.indexer))] },
      { id: 'io', name: 'Embedding & LM head', children: [leaf('emb', 'Embedding (lookup)', 'io', P.embed, 0, bf(P.embed)), leaf('head', 'LM head', 'io', P.head, P.head, bf(P.head))] },
      { id: 'dense', name: 'Dense FFN (layer 0)', children: [leaf('dense', 'Dense FFN, layer 0', 'dense', P.dense, P.dense, bf(P.dense))] },
      { id: 'vis', name: 'Vision', children: [leaf('vision', 'MoonViT-V2 encoder', 'vision', P.vision, 0, bf(P.vision)), leaf('proj', 'Projector', 'vision', P.projector, 0, bf(P.projector))] },
      { id: 'small', name: 'AttnRes & norms', children: [leaf('ar', 'AttnRes queries', 'small', P.ar, P.ar, bf(P.ar)), leaf('norms', 'Layer norms + final norm', 'small', n * P.layerNorms + P.finalNorm, n * P.layerNorms + P.finalNorm, bf(n * P.layerNorms + P.finalNorm))] },
    ];
    const flat = groups.flatMap(g => g.children);
    const COL = { routed: 'var(--route-s)', shared: 'var(--gemm-s)', latent: 'var(--g16-s)', router: 'var(--op-s)', kda: 'var(--mem-s)', mla: 'var(--mm-s)', idx: 'var(--accent)', io: 'var(--stack-s)', dense: 'var(--blue)', vision: 'var(--comm-s)', small: 'var(--faint)' };
    const NAMES = { routed: 'routed experts (MXFP4)', shared: 'shared experts', latent: 'latent projections', router: 'routers', kda: 'KDA attention', mla: 'MLA attention', idx: 'sparse-attention indexers', io: 'embedding, LM head', dense: 'dense FFN (layer 0)', vision: 'vision encoder + projector', small: 'AttnRes, norms' };
    const tot = { stored: d3.sum(flat, d => d.stored), active: d3.sum(flat, d => d.active), bytes: d3.sum(flat, d => d.bytes) };
    const fmtV = (v, mode) => (mode === 'bytes' ? F.si(v, 'B') : F.params(v));
    let mode = 'stored';
    const TW = 1100, TH = 560, svg = d3.select('#pa-tree');
    const gP = svg.append('g'), gL = svg.append('g');
    function render() {
      const rootH = d3.hierarchy({ children: groups.map(g => ({ id: g.id, name: g.name, children: g.children })) }).sum(d => (d.children ? 0 : Math.max(0, d[mode]))).sort((a, b) => b.value - a.value);
      d3.treemap().size([TW, TH]).paddingOuter(3).paddingTop(d => (d.depth === 1 ? 20 : 3)).paddingInner(2).round(true)(rootH);
      const total = rootH.value, t = d3.transition().duration(dur(900)).ease(d3.easeCubicInOut);
      const par = gP.selectAll('g').data(rootH.children || [], d => d.data.id);
      const pe = par.enter().append('g');
      pe.append('rect').attr('rx', 6).style('fill', 'var(--bg2)').style('stroke', 'var(--line)');
      pe.append('text').attr('class', 'lbl').style('font-size', '12px');
      par.exit().transition(t).style('opacity', 0).remove();
      const pall = pe.merge(par).style('opacity', 1);
      pall.select('rect').transition(t).attr('x', d => d.x0).attr('y', d => d.y0).attr('width', d => Math.max(0, d.x1 - d.x0)).attr('height', d => Math.max(0, d.y1 - d.y0));
      pall.select('text').attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 14)
        .text(d => { const w = d.x1 - d.x0, s = d.data.name + ' · ' + fmtV(d.value, mode) + ' (' + pct(d.value / total) + ')'; return w > s.length * 6.6 ? s : w > 70 ? fmtV(d.value, mode) : ''; });
      const leaves = gL.selectAll('g').data(rootH.leaves(), d => d.data.id);
      const le = leaves.enter().append('g');
      le.append('rect').attr('rx', 4).style('stroke', 'var(--panel)').attr('x', d => d.x0).attr('y', d => d.y0).attr('width', 0).attr('height', 0);
      le.append('text').attr('class', 'n lbl').style('font-size', '11.5px');
      le.append('text').attr('class', 'v mono').style('font-size', '10.5px');
      leaves.exit().transition(t).style('opacity', 0).remove();
      const all = le.merge(leaves).style('opacity', 1);
      all.on('mousemove', (ev, d) => TT.show('<b>' + d.data.name + '</b><br>stored ' + F.int(d.data.stored) + '<br>used per token ' + F.int(d.data.active) + '<br>bytes ' + F.si(d.data.bytes, 'B') + '<br>' + pct(d.value / total, 2) + ' of the ' + { stored: 'stored', active: 'used', bytes: 'byte' }[mode] + ' total', ev)).on('mouseleave', () => TT.hide());
      all.select('rect').style('fill', d => COL[d.data.type]).style('fill-opacity', 0.8)
        .transition(t).attr('x', d => d.x0).attr('y', d => d.y0).attr('width', d => Math.max(0, d.x1 - d.x0)).attr('height', d => Math.max(0, d.y1 - d.y0));
      const show = d => d.x1 - d.x0 > 110 && d.y1 - d.y0 > 36;
      all.select('text.n').attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 16).text(d => (show(d) ? d.data.name : ''));
      all.select('text.v').attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 30).text(d => (show(d) ? fmtV(d.value, mode) + ' · ' + pct(d.value / total) : ''));
      const ratio = tot.active / tot.stored;
      $('#pa-scale').innerHTML = '<div class="small" style="display:grid;grid-template-columns:200px 1fr;gap:6px 10px;align-items:center">' +
        '<span>stored <b class="mono">' + F.params(tot.stored) + '</b></span><div style="height:14px;border-radius:7px;background:var(--stack-s);opacity:.7"></div>' +
        '<span>used per token <b class="mono">' + F.params(tot.active) + '</b></span><div style="height:14px;border-radius:7px;width:' + (ratio * 100).toFixed(2) + '%;min-width:3px;background:var(--accent)"></div>' +
        '<span>bytes <b class="mono">' + F.si(tot.bytes, 'B') + '</b></span><div class="muted">MXFP4 ' + F.si(P.q4Params * P.q4BytesPerParam, 'B') + ' · bf16 ' + F.si(2 * P.bf16Params, 'B') + ' · fp32 ' + F.si(4 * P.fp32Params, 'B') + '</div></div>' +
        '<p class="small muted">Bars to scale: a token touches ' + pct(ratio, 2) + ' of the parameters. The treemap always fills the box with the ' + { stored: 'stored', active: 'used-per-token', bytes: 'byte' }[mode] + ' total.</p>';
    }
    $('#pa-legend').innerHTML = Object.keys(COL).map(k => '<div class="row"><span class="sw" style="background:' + COL[k] + ';border-color:' + COL[k] + ';opacity:.8"></span>' + NAMES[k] + '</div>').join('');
    let h = '<tr><th>block</th><th class="num">stored</th><th class="num">% stored</th><th class="num">used per token</th><th class="num">% used</th><th class="num">bytes</th><th class="num">% bytes</th></tr>';
    flat.forEach(d => {
      h += '<tr><td>' + d.name + '</td><td class="num">' + F.int(d.stored) + '</td><td class="num">' + pct(d.stored / tot.stored, 2) + '</td><td class="num">' + F.int(d.active) + '</td><td class="num">' + pct(d.active / tot.active, 2) +
        '</td><td class="num">' + F.int(d.bytes) + '</td><td class="num">' + pct(d.bytes / tot.bytes, 2) + '</td></tr>';
    });
    h += '<tr class="tot"><td>Total</td><td class="num">' + F.int(tot.stored) + '</td><td class="num">100%</td><td class="num">' + F.int(tot.active) + '</td><td class="num">100%</td><td class="num">' + F.int(tot.bytes) + '</td><td class="num">100%</td></tr>';
    $('#pa-table').innerHTML = h;
    if (tot.stored !== P.total || tot.active !== P.active || Math.abs(tot.bytes - P.bytes) > 1) console.warn('K3.1 params lab: totals differ', tot, P.total, P.active, P.bytes);
    segInit('#pa-mode', v => { mode = v; render(); });
    render();
    return {};
  }

  window.KK31_LABS = {
    util: { $, $$, TT, dur, reduce, chart, axisLabels, pathLine, vline, hoverLog, logspace, logTicks, lazy, tile, fmtL, pct, segInit, ctxOf },
    router: lazy('router', buildRouter),
    kdalab: lazy('kdalab', buildKda),
    attnres: lazy('attnres', buildAttnRes),
    memory: lazy('memory', buildMemory),
    params: lazy('params', buildParams),
  };
})();
