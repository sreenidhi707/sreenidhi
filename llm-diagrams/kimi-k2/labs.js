/* Kimi K2 inference explorer: interactive labs (router, K2 vs V3 design choices, attention, compute & memory, parameters). */
(function () {
  'use strict';
  const M = window.KK2, G = window.KK2_GRAPH, C = M.C, P = M.P, F = M.fmt, K = M.cost, HW = M.HW;
  const $ = s => document.querySelector(s);
  const reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const dur = ms => (reduce ? 0 : ms);
  const TT = {
    show(html, ev) { const e = $('#tt'); e.innerHTML = html; e.style.display = 'block'; this.move(ev); },
    move(ev) {
      const e = $('#tt');
      e.style.left = Math.min(window.innerWidth - e.offsetWidth - 10, ev.clientX + 14) + 'px';
      e.style.top = Math.min(window.innerHeight - e.offsetHeight - 10, ev.clientY + 14) + 'px';
    },
    hide() { $('#tt').style.display = 'none'; },
  };
  const logTicks = (a, b) => { const t = []; for (let e = Math.ceil(Math.log10(a)); e <= Math.floor(Math.log10(b)); e++) t.push(Math.pow(10, e)); return t; };
  const ctxOf = (B, S, L, variant) => ({ B, S, L, T: B * S, variant: variant || 'absorbed' });
  const tile = (v, k, d) => '<div class="stat"><div class="v">' + v + '</div><div class="k">' + k + '</div>' + (d ? '<div class="d">' + d + '</div>' : '') + '</div>';
  const logspace = (a, b, n) => d3.range(0, n + 1).map(i => Math.exp(Math.log(a) + i / n * (Math.log(b) - Math.log(a))));
  const pm = x => (x >= 1e12 ? (x / 1e12).toFixed(3) + 'T' : x >= 1e9 ? (x / 1e9).toFixed(2) + 'B' : (x / 1e6).toFixed(1) + 'M');
  const halo = sel => sel.style('paint-order', 'stroke').style('stroke', 'var(--panel)').style('stroke-width', 4).style('stroke-linejoin', 'round');
  // top-k indices of a typed array, best first
  function topk(arr, k) {
    const iv = [], vv = [];
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (vv.length === k && v <= vv[k - 1]) continue;
      let j = vv.length;
      while (j > 0 && vv[j - 1] < v) j--;
      vv.splice(j, 0, v); iv.splice(j, 0, i);
      if (vv.length > k) { vv.pop(); iv.pop(); }
    }
    return iv;
  }

  function lazy(id, build) {
    let api = null;
    return {
      show(c, s) { if (!api) api = build($('#view-' + id), c, s); if (api.update) api.update(c, s); if (api.enter) api.enter(); },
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
  // a transparent rectangle over the plot area that reports the x value under the pointer while dragging
  function dragOverlay(ch, x, onX, tip) {
    const r = ch.svg.append('rect').attr('x', ch.m.l).attr('y', ch.m.t).attr('width', ch.W - ch.m.l - ch.m.r).attr('height', ch.H - ch.m.t - ch.m.b)
      .style('fill', 'transparent').style('cursor', 'ew-resize').style('touch-action', 'none')
      .call(d3.drag().on('start drag', ev => onX(x.invert(Math.max(ch.m.l, Math.min(ch.W - ch.m.r, ev.x))))));
    if (tip) r.on('mousemove', ev => TT.show(tip(x.invert(d3.pointer(ev)[0])), ev)).on('mouseleave', () => TT.hide());
    return r;
  }

  // =====================================================================================
  // Router lab
  // =====================================================================================
  function buildRouter(root) {
    root.innerHTML = `<div class="lab">
      <h1>Router lab</h1>
      <p class="lede">How one MoE layer picks 8 of its 384 experts for a token, and how a frozen bias keeps the experts evenly loaded. The affinities are simulated (random scores plus a few popular experts), but every step follows <code>MoEGate.forward</code> in the <code>modeling_deepseek.py</code> that ships with Kimi K2. Unlike DeepSeek-V3 there are no expert groups: all 384 experts compete in a single top-8.</p>
      <div class="card">
        <div class="card-h">
          <div><h2>Route one token</h2><p class="sub">The 384 experts sit on a 24 × 16 grid (expert id = row start + column). A cell’s colour is the score used at the current step (viridis: dark = low, yellow = high). On the right, the 12 best candidates by that score; watch them re-sort when the bias is added. Hover a cell or a row for its numbers.</p></div>
          <div class="btns"><button class="btn" id="rl-new">New token</button><button class="btn" id="rl-prev" title="Previous step">◀</button><button class="btn primary" id="rl-play">▶ Play</button><button class="btn" id="rl-next" title="Next step">▶|</button></div>
        </div>
        <div class="narr" id="rl-narr"></div>
        <svg class="chart" id="rl-grid" viewBox="0 0 900 470"></svg>
        <div class="inline-ctl">
          <label class="chk"><input type="checkbox" id="rl-bias" checked> use the load-balancing bias e</label>
          <label>expert popularity skew <input type="range" id="rl-skew" min="0" max="150" value="70"></label><span class="pill" id="rl-skewv"></span>
        </div>
        <div class="row2">
          <div><h3>Mixing weights of the chosen experts</h3><svg class="chart" id="rl-w" viewBox="0 0 440 240"></svg></div>
          <div><h3>What this step computes</h3><div class="math" id="rl-math"></div></div>
        </div>
      </div>
      <div class="card">
        <h2>Load balance over a batch</h2>
        <p class="sub">Route T simulated tokens and count how many land on each expert (n<sub>i</sub>). Without the bias, popular experts are overloaded and others sit idle. The bias used here was learned with the auxiliary-loss-free update rule, e<sub>i</sub> ← e<sub>i</sub> − γ · sign(load<sub>i</sub> − mean load), on separate simulated tokens; the mixing weights still come from the unbiased scores. Experts above 1.5× the mean load are drawn in orange.</p>
        <div class="inline-ctl">
          <label>tokens T <input type="range" id="lb-T" min="6" max="14" step="1" value="11"></label><span class="pill" id="lb-Tv"></span>
          <label class="chk"><input type="checkbox" id="lb-bias" checked> with bias e</label>
        </div>
        <svg class="chart" id="lb-hist" viewBox="0 0 900 270"></svg>
        <div class="stats" id="lb-stats"></div>
      </div>
    </div>`;

    const NE = C.experts, COLS = 24, NTOP = 12, TOTAL = 6;
    const st = { skew: 0.7, seed: 1, stage: 0, playing: false, timer: null, useBias: true, lbBias: true, lbExp: 11 };
    const sig = x => 1 / (1 + Math.exp(-x));
    function scoresFrom(r) {
      const lg = new Float64Array(NE), s = new Float64Array(NE);
      for (let i = 0; i < NE; i++) { lg[i] = st.pop[i] + M.gauss(r) - 1; s[i] = sig(lg[i]); }
      return { lg, s };
    }
    // MoEGate.forward with n_group = topk_group = 1: bias for selection, unbiased scores for the weights
    function routeTok(s, e) {
      const sb = new Float64Array(NE);
      for (let i = 0; i < NE; i++) sb[i] = s[i] + (e ? e[i] : 0);
      const idx = topk(sb, C.topk);
      const raw = idx.map(i => s[i]), sum = d3.sum(raw), norm = raw.map(v => v / (sum + 1e-20));
      return { sb, idx, raw, sum, norm, w: norm.map(v => v * C.routeScale) };
    }
    function learnBias() {
      const r = M.mulberry32(99), toks = [];
      for (let t = 0; t < NE; t++) toks.push(scoresFrom(r).s);
      const e = new Float64Array(NE), mean = toks.length * C.topk / NE;
      for (let it = 0; it < 90; it++) {
        const load = new Float64Array(NE);
        for (const s of toks) for (const i of routeTok(s, e).idx) load[i]++;
        const g = 0.012 * (1 - it / 90) + 0.001;
        for (let i = 0; i < NE; i++) e[i] -= g * Math.sign(load[i] - mean);
      }
      return e;
    }
    function sim() {
      const r = M.mulberry32(4242);
      st.pop = new Float64Array(NE);
      for (let i = 0; i < NE; i++) st.pop[i] = M.gauss(r) * st.skew;
      st.e = learnBias();
    }
    function token() {
      const r = M.mulberry32(1000 + st.seed * 7919);
      const { lg, s } = scoresFrom(r);
      st.lg = lg; st.s = s;
      st.res = routeTok(s, st.useBias ? st.e : null);
      st.resNo = routeTok(s, null);
    }

    // ---- grid drawing
    const cell = 19, pitch = 22, gx0 = 44, gy0 = 40;
    const cx = i => gx0 + (i % COLS) * pitch;
    const cy = i => gy0 + Math.floor(i / COLS) * pitch;
    const svg = d3.select('#rl-grid');
    const gFrame = svg.append('g'), gCells = svg.append('g'), gLines = svg.append('g'), gTop = svg.append('g'), gRank = svg.append('g');
    gFrame.append('text').attr('x', gx0).attr('y', 24).style('font-size', '11px').text('one pool of 384 experts · expert id = row start + column (0–23)');
    d3.range(NE / COLS).forEach(r => gFrame.append('text').attr('x', gx0 - 6).attr('y', gy0 + r * pitch + 13).attr('text-anchor', 'end').attr('class', 'mono').style('font-size', '9.5px').text(r * COLS));
    const cells = gCells.selectAll('rect').data(d3.range(NE)).join('rect')
      .attr('x', cx).attr('y', cy).attr('width', cell).attr('height', cell).attr('rx', 3)
      .style('fill', 'var(--bg2)')
      .on('mousemove', (ev, i) => TT.show(cellTip(i), ev)).on('mouseleave', () => TT.hide());
    const ranks = gTop.selectAll('text').data(d3.range(C.topk)).join('text')
      .attr('text-anchor', 'middle').style('font', '700 10.5px var(--mono)').style('fill', '#fff')
      .style('stroke', '#111').style('stroke-width', 2.5).style('paint-order', 'stroke').style('pointer-events', 'none');

    // ---- ranking panel (12 best candidates by the current score)
    const RX = 600, RY = 44, RP = 25, BW = 128;
    const ry = r => RY + r * RP + (r >= C.topk ? 16 : 0);
    const rankTitle = gRank.append('text').attr('x', RX).attr('y', 24).attr('class', 'lbl').style('font-size', '11.5px');
    const cutY = RY + C.topk * RP + 4;
    gRank.append('line').attr('x1', RX - 4).attr('x2', 828).attr('y1', cutY).attr('y2', cutY).style('stroke', 'var(--accent)').style('stroke-dasharray', '5 4');
    const cutLbl = gRank.append('text').attr('x', 892).attr('y', cutY + 4).attr('text-anchor', 'end').style('font-size', '10.5px').style('fill', 'var(--accent)');
    const gRows = gRank.append('g');
    const rankNote = gRank.append('text').attr('x', RX).attr('y', ry(NTOP) + 4).style('font-size', '11px');
    const rankNote2 = gRank.append('text').attr('x', RX).attr('y', ry(NTOP) + 19).attr('class', 'mono').style('font-size', '10.5px');
    function rankRender(vals, sg, col, t) {
      const sel = new Set(st.res.idx);
      const top = topk(vals, NTOP);
      const vmin = d3.min(vals), vmax = d3.max(vals);
      const bw = v => Math.max(2, BW * (v - vmin) / Math.max(1e-9, vmax - vmin));
      const rows = gRows.selectAll('g.rk').data(top.map((i, r) => ({ i, r })), d => d.i);
      rows.exit().interrupt().transition(t).style('opacity', 0).remove();
      const ent = rows.enter().append('g').attr('class', 'rk').style('opacity', 0).attr('transform', d => 'translate(0,' + ry(d.r) + ')');
      ent.append('text').attr('class', 'rn mono').attr('x', RX).attr('y', 13).style('font-size', '10.5px');
      ent.append('text').attr('class', 'rid mono').attr('x', RX + 28).attr('y', 13).style('font-size', '11px');
      ent.append('rect').attr('x', RX + 100).attr('y', 3).attr('height', 13).attr('rx', 3).attr('width', 0);
      ent.append('text').attr('class', 'rv mono').attr('x', RX + 106).attr('y', 13).style('font-size', '10.5px');
      ent.on('mousemove', (ev, d) => TT.show(cellTip(d.i), ev)).on('mouseleave', () => TT.hide());
      const all = ent.merge(rows);
      all.interrupt().transition(t).style('opacity', 1).attr('transform', d => 'translate(0,' + ry(d.r) + ')');
      all.select('.rn').text(d => '#' + (d.r + 1));
      all.select('.rid').text(d => 'expert ' + d.i)
        .style('fill', d => (sg >= 3 && sel.has(d.i) ? 'var(--accent)' : 'var(--ink)')).style('font-weight', d => (sg >= 3 && sel.has(d.i) ? 700 : 400));
      all.select('rect').transition(t).attr('width', d => bw(vals[d.i])).style('fill', d => col(vals[d.i]));
      all.select('.rv').transition(t).attr('x', d => RX + 106 + bw(vals[d.i])).text(d => vals[d.i].toFixed(3));
    }
    function biasDiff() {
      const no = new Set(st.resNo.idx), yes = new Set(st.res.idx);
      return { ins: st.res.idx.filter(i => !no.has(i)), outs: st.resNo.idx.filter(i => !yes.has(i)) };
    }

    function cellTip(i) {
      const R = st.res, k = R.idx.indexOf(i);
      return '<b>expert ' + i + '</b> (row ' + Math.floor(i / COLS) + ', column ' + (i % COLS) + ')<br>logit ' + st.lg[i].toFixed(3) + ' · s = σ(logit) ' + st.s[i].toFixed(3) +
        '<br>bias e ' + (st.useBias ? (st.e[i] >= 0 ? '+' : '') + st.e[i].toFixed(3) : 'off') + ' · s<sub>b</sub> ' + R.sb[i].toFixed(3) +
        (k >= 0 ? '<br><b style="color:var(--accent)">selected #' + (k + 1) + '</b>, weight ' + R.w[k].toFixed(3) : '');
    }

    // ---- weights chart
    const W = 440, H = 240, m = { l: 40, r: 10, t: 22, b: 36 };
    const wsvg = d3.select('#rl-w');
    const wx = d3.scaleBand().domain(d3.range(C.topk)).range([m.l, W - m.r]).padding(0.25);
    const wy = d3.scaleLinear().range([H - m.b, m.t]);
    const wAxis = wsvg.append('g').attr('class', 'axis').attr('transform', 'translate(' + m.l + ',0)');
    const wBars = wsvg.append('g').selectAll('rect').data(d3.range(C.topk)).join('rect').attr('x', k => wx(k)).attr('width', wx.bandwidth()).attr('rx', 3)
      .attr('y', H - m.b).attr('height', 0).style('fill', 'var(--accent)');
    const wVal = wsvg.append('g').selectAll('text').data(d3.range(C.topk)).join('text').attr('x', k => wx(k) + wx.bandwidth() / 2).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '10px');
    const wLab = wsvg.append('g').selectAll('text').data(d3.range(C.topk)).join('text').attr('x', k => wx(k) + wx.bandwidth() / 2).attr('y', H - m.b + 15).attr('text-anchor', 'middle').attr('class', 'mono');
    const wCap = wsvg.append('text').attr('x', m.l).attr('y', 12).attr('class', 'lbl');
    function setWeights(vals, caption, t) {
      wy.domain([0, Math.max(1, d3.max(st.res.raw))]);
      wAxis.call(d3.axisLeft(wy).ticks(5));
      wBars.transition(t).attr('y', k => wy(vals ? vals[k] : 0)).attr('height', k => wy(0) - wy(vals ? vals[k] : 0));
      wVal.transition(t).attr('y', k => wy(vals ? vals[k] : 0) - 4).text(k => (vals ? vals[k].toFixed(3) : ''));
      wLab.text(k => (vals ? '#' + st.res.idx[k] : ''));
      wCap.text(caption);
    }

    const narr = $('#rl-narr'), math = $('#rl-math');
    const FINAL = '× 2.827 → final weights (sum 2.827)';
    function render(animate) {
      const R = st.res, sg = st.stage;
      const t = d3.transition().duration(animate ? dur(650) : 0);
      const vals = sg === 0 ? st.lg : sg === 1 ? st.s : R.sb;
      const col = d3.scaleSequential(d3.interpolateViridis).domain(d3.extent(vals));
      const sel = new Map(R.idx.map((i, k) => [i, k]));
      cells.style('stroke', i => (sg >= 3 && sel.has(i) ? 'var(--accent)' : 'none')).style('stroke-width', 3);
      cells.transition(t).style('fill', i => col(vals[i])).style('opacity', i => (sg >= 3 && !sel.has(i) ? 0.4 : 1));
      ranks.attr('x', k => cx(R.idx[k]) + cell / 2).attr('y', k => cy(R.idx[k]) + cell / 2 + 4).text(k => (sg >= 3 ? k + 1 : ''));
      rankRender(vals, sg, col, t);
      rankTitle.text('12 best candidates by ' + (sg === 0 ? 'logit' : sg === 1 ? 's = σ(logit)' : st.useBias ? 's_b = s + e' : 's_b = s (bias off)'));
      cutLbl.text(sg <= 1 ? 'top-8 before bias' : 'top-8 cut');
      const bd = biasDiff();
      rankNote.text(sg >= 2 && st.useBias ? (bd.ins.length ? 'the bias changed ' + bd.ins.length + ' of the 8 winners' : 'the bias did not change the winners') : '');
      rankNote2.text(sg >= 2 && st.useBias && bd.ins.length ? 'in: ' + bd.ins.join(', ') + ' · out: ' + bd.outs.join(', ') : '');
      // dispatch lines
      gLines.selectAll('*').remove();
      if (sg >= 5) {
        const tx = 300, ty = 442;
        const ends = R.idx.map(i => [cx(i) + cell / 2, cy(i) + cell]);
        ends.push([685, 420]);
        ends.forEach(([x1, y1], k) => {
          const p = gLines.append('path').attr('d', 'M' + tx + ',' + (ty - 12) + ' C' + tx + ',' + (ty - 60) + ' ' + x1 + ',' + (y1 + 50) + ' ' + x1 + ',' + y1)
            .style('fill', 'none').style('stroke', k < 8 ? 'var(--accent)' : 'var(--mem-s)').style('stroke-width', 2).style('opacity', 0.85);
          const len = p.node().getTotalLength();
          p.attr('stroke-dasharray', len).attr('stroke-dashoffset', len).transition().delay(dur(k * 70)).duration(dur(700)).attr('stroke-dashoffset', 0);
        });
        gLines.append('circle').attr('cx', tx).attr('cy', ty).attr('r', 12).style('fill', 'var(--accent)');
        gLines.append('text').attr('x', tx + 18).attr('y', ty + 4).attr('class', 'lbl').text('token x [7168]');
        gLines.append('rect').attr('x', 620).attr('y', 420).attr('width', 130).attr('height', 28).attr('rx', 6).style('fill', 'var(--mem-f)').style('stroke', 'var(--mem-s)');
        gLines.append('text').attr('x', 685).attr('y', 438).attr('text-anchor', 'middle').attr('class', 'lbl').text('shared expert');
      }
      // weights chart
      const tw = d3.transition().duration(animate ? dur(700) : 0);
      if (sg < 3) setWeights(null, 'chosen at step 4', tw);
      else if (sg === 3) setWeights(R.raw, 'raw sigmoid scores s (sum ' + R.sum.toFixed(3) + ')', tw);
      else {
        setWeights(R.raw, 'raw sigmoid scores s (sum ' + R.sum.toFixed(3) + ')', d3.transition().duration(0));
        if (animate && !reduce) {
          setTimeout(() => { if (st.stage >= 4) setWeights(R.norm, '÷ sum → normalized (sum 1)', d3.transition().duration(700)); }, 700);
          setTimeout(() => { if (st.stage >= 4) setWeights(R.w, FINAL, d3.transition().duration(700)); }, 1700);
        } else setWeights(R.w, FINAL, d3.transition().duration(0));
      }
      narr.innerHTML = '<b class="stepn">' + (sg + 1) + ' / ' + TOTAL + '</b>' + narration(sg);
      math.innerHTML = mathFor(sg);
    }
    function narration(sg) {
      const R = st.res, e = st.e;
      switch (sg) {
        case 0: return '<b>Logits.</b> The router GEMM gives one logit per expert: logits = h · W<sub>g</sub> → [384], computed in fp32. Bright cells are experts this token has a high affinity for.';
        case 1: return '<b>Sigmoid.</b> s = σ(logits) lies in (0, 1). Unlike a softmax, each expert’s affinity is independent of the others. σ is monotonic, so the ranking on the right does not move. These raw scores will become the mixing weights.';
        case 2: return st.useBias
          ? '<b>Add the bias.</b> s<sub>b</sub> = s + e. The bias was learned to push traffic away from popular experts (here it ranges from ' + d3.min(e).toFixed(3) + ' to +' + d3.max(e).toFixed(3) + '; in layer 1 of the real K2-Thinking checkpoint it spans −0.487 to +0.191). It reorders the candidates but never changes the weights.'
          : '<b>Bias switched off.</b> s<sub>b</sub> = s, so popular experts win more often. Turn the bias back on below to compare.';
        case 3: {
          const bd = biasDiff();
          return '<b>Top-8 of all 384.</b> The 8 highest s<sub>b</sub>: experts ' + R.idx.join(', ') + ' (numbered by rank). There is no group step: DeepSeek-V3 first scores 8 groups of 32 experts and masks all but the best 4 groups; Kimi K2 sets n_group = 1, so every expert is eligible.' +
            (st.useBias ? (bd.ins.length ? ' Without the bias, ' + bd.ins.length + ' of these 8 would be different experts.' : ' For this token the bias did not change the winners.') : '');
        }
        case 4: return '<b>Mixing weights.</b> Take the raw s of the 8 winners (sum ' + R.sum.toFixed(3) + '), divide by their sum and multiply by routed_scaling_factor = 2.827 (DeepSeek-V3: 2.5). Final weights: ' + R.w.map(v => v.toFixed(3)).join(', ') + '.';
        default: return '<b>Dispatch.</b> The token’s hidden vector goes to its 8 routed experts and to the shared expert. Their outputs come back weighted by w (the shared expert with weight 1) and are summed.';
      }
    }
    function mathFor(sg) {
      const R = st.res, i0 = R.idx[0];
      const rows = [
        'logits[i] = Σ<sub>c</sub> h[c] · W<sub>g</sub>[c, i] &nbsp;(7168 MACs × 384 experts, fp32)<br>expert ' + i0 + ': logit = ' + st.lg[i0].toFixed(4),
        's[i] = 1 / (1 + e<sup>−logit[i]</sup>)<br>expert ' + i0 + ': s = ' + st.s[i0].toFixed(4),
        's<sub>b</sub>[i] = s[i] + e[i]<br>expert ' + i0 + ': ' + st.s[i0].toFixed(4) + ' + (' + (st.useBias ? st.e[i0].toFixed(4) : '0') + ') = ' + R.sb[i0].toFixed(4),
        'idx = top-8(s<sub>b</sub>) over all 384 = [' + R.idx.join(', ') + ']<br>n_group = topk_group = 1: the group mask keeps every expert',
        'w = 2.827 · s[idx] / (Σ s[idx] + 10<sup>−20</sup>)<br>= 2.827 · [' + R.raw.map(v => v.toFixed(3)).join(', ') + '] / ' + R.sum.toFixed(3) + '<br>Σ w = ' + d3.sum(R.w).toFixed(3),
        'y = Σ<sub>k</sub> w<sub>k</sub> · E<sub>idx k</sub>(x) &nbsp;+&nbsp; E<sub>shared</sub>(x)',
      ];
      return rows[sg];
    }
    function go(sg, animate) { st.stage = Math.max(0, Math.min(TOTAL - 1, sg)); render(animate !== false); }
    function play() {
      st.playing = true; $('#rl-play').textContent = '❚❚ Pause';
      clearTimeout(st.timer);
      const tick = () => {
        if (!st.playing) return;
        if (st.stage >= TOTAL - 1) { pause(); return; }
        go(st.stage + 1);
        st.timer = setTimeout(tick, dur(st.stage === 4 ? 3400 : 2500) || 1200);
      };
      st.timer = setTimeout(tick, 1200);
    }
    function pause() { st.playing = false; clearTimeout(st.timer); $('#rl-play').textContent = '▶ Play'; }
    $('#rl-play').onclick = () => { if (st.playing) pause(); else { if (st.stage >= TOTAL - 1) go(0); play(); } };
    $('#rl-next').onclick = () => { pause(); go(st.stage + 1); };
    $('#rl-prev').onclick = () => { pause(); go(st.stage - 1); };
    $('#rl-new').onclick = () => { pause(); st.seed++; token(); go(0); play(); };
    $('#rl-bias').onchange = e => { st.useBias = e.target.checked; token(); render(true); };
    let skewTimer = 0;
    $('#rl-skew').oninput = e => {
      st.skew = +e.target.value / 100;
      $('#rl-skewv').textContent = 'σ = ' + st.skew.toFixed(2);
      clearTimeout(skewTimer);
      skewTimer = setTimeout(() => { sim(); token(); render(true); runLB(); }, 160);
    };
    $('#rl-skewv').textContent = 'σ = ' + st.skew.toFixed(2);

    // ---- load-balance histogram
    const HW_ = 900, HH = 270, hm = { l: 46, r: 10, t: 16, b: 30 };
    const hsvg = d3.select('#lb-hist');
    const hx = d3.scaleBand().domain(d3.range(NE)).range([hm.l, HW_ - hm.r]).paddingInner(0.15);
    const hy = d3.scaleLinear().range([HH - hm.b, hm.t]);
    const hAxis = hsvg.append('g').attr('class', 'axis').attr('transform', 'translate(' + hm.l + ',0)');
    hsvg.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (HH - hm.b) + ')')
      .call(d3.axisBottom(hx).tickValues(d3.range(0, NE, 48)).tickFormat(d => 'expert ' + d));
    const hBars = hsvg.append('g').selectAll('rect').data(d3.range(NE)).join('rect').attr('x', i => hx(i)).attr('width', hx.bandwidth())
      .attr('y', HH - hm.b).attr('height', 0).style('fill', 'var(--route-s)').style('opacity', 0.85)
      .on('mousemove', (ev, i) => TT.show('<b>expert ' + i + '</b><br>n<sub>i</sub> = ' + st.load[i] + ' tokens (mean ' + (st.lbMean).toFixed(1) + ')', ev)).on('mouseleave', () => TT.hide());
    const meanLine = hsvg.append('line').style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4');
    const meanLbl = hsvg.append('text').attr('class', 'lbl').attr('text-anchor', 'end');
    function runLB() {
      const T = Math.pow(2, st.lbExp);
      $('#lb-Tv').textContent = 'T = ' + F.int(T) + ' tokens → ' + F.int(T * 8) + ' expert slots';
      const r = M.mulberry32(555), load = new Float64Array(NE);
      for (let t = 0; t < T; t++) for (const i of routeTok(scoresFrom(r).s, st.lbBias ? st.e : null).idx) load[i]++;
      st.load = load;
      const mean = T * C.topk / NE, mx = d3.max(load);
      st.lbMean = mean;
      hy.domain([0, Math.max(mx, mean * 1.5) * 1.05]);
      hAxis.transition().duration(dur(500)).call(d3.axisLeft(hy).ticks(5));
      hBars.style('fill', i => (load[i] > 1.5 * mean ? 'var(--accent)' : 'var(--route-s)'))
        .transition().duration(dur(700)).attr('y', i => hy(load[i])).attr('height', i => hy(0) - hy(load[i]));
      meanLine.transition().duration(dur(700)).attr('x1', hm.l).attr('x2', HW_ - hm.r).attr('y1', hy(mean)).attr('y2', hy(mean));
      meanLbl.transition().duration(dur(700)).attr('x', HW_ - hm.r).attr('y', hy(mean) - 5).text('mean 8T / 384 = ' + (mean >= 10 ? F.int(mean) : mean.toFixed(1)));
      const sd = Math.sqrt(d3.mean(load, v => (v - mean) * (v - mean)));
      const idle = load.filter(v => v === 0).length;
      $('#lb-stats').innerHTML = tile((mx / mean).toFixed(2) + '×', 'busiest expert vs. mean', 'the slowest expert sets the pace of the whole layer') +
        tile(F.int(idle), 'idle experts', 'experts that received no token') +
        tile((sd / mean * 100).toFixed(1) + '%', 'coefficient of variation', 'spread of n<sub>i</sub> around the mean') +
        tile(F.int(mx), 'tokens on the busiest expert', 'out of ' + F.int(T) + ' tokens');
    }
    $('#lb-T').oninput = e => { st.lbExp = +e.target.value; runLB(); };
    $('#lb-bias').onchange = e => { st.lbBias = e.target.checked; runLB(); };

    sim(); token(); go(0, false); runLB();
    let entered = false;
    return { enter() { if (!entered) { entered = true; play(); } } };
  }

  // =====================================================================================
  // K2 vs V3 lab: heads, sparsity, INT4
  // =====================================================================================
  function buildDesign(root) {
    root.innerHTML = `<div class="lab">
      <h1>K2 vs V3: three design choices</h1>
      <p class="lede">Kimi K2 keeps DeepSeek-V3’s architecture and changes a few numbers. The tech report (arXiv 2507.20534, §2.3) argues for two of them, fewer attention heads and more experts; the K2-Thinking release adds a third, INT4 routed experts. Curves are computed from the model shapes used everywhere on this page. Figures quoted from the report or a README are marked as such.</p>

      <div class="card">
        <div class="card-h">
          <div><h2>1 · 64 attention heads instead of 128</h2>
            <p class="sub">Whole-model FLOPs per token for Kimi K2 (64 heads, orange) and for the same model with DeepSeek-V3’s 128 heads (blue), keeping the 384 experts, as in the report’s comparison. Dashed: the weight GEMMs alone. Drag across either chart or use the slider.</p></div>
          <div class="btns"><div class="seg" id="da-phase"><button data-v="decode" class="on">Decode</button><button data-v="prefill">Prefill</button></div>
            <div class="seg" id="da-kernel"><button data-v="absorbed" class="on">Absorbed</button><button data-v="materialised">Materialised</button></div></div>
        </div>
        <div class="inline-ctl"><label>context L <input type="range" id="da-L" min="0" max="1000" value="875" style="width:300px"></label><span class="pill" id="da-Lv"></span></div>
        <div class="row2"><svg class="chart" id="da-fl" viewBox="0 0 560 330"></svg><svg class="chart" id="da-inc" viewBox="0 0 560 330"></svg></div>
        <div class="stats" id="da-stats" style="margin-top:14px"></div>
        <div class="row2" style="margin-top:14px"><div><h3>Why the KV cache does not change</h3><svg class="chart" id="da-kv" viewBox="0 0 560 210"></svg></div><div id="da-text"></div></div>
      </div>

      <div class="card">
        <div class="card-h">
          <div><h2>2 · Sparsity 48: 384 experts, 8 active</h2>
            <p class="sub">Sparsity = total routed experts / active routed experts. The report’s scaling runs kept 8 active experts plus 1 shared expert and varied the total. Pick a sparsity: the pool below holds that many K2-sized experts and routes a batch of 16 tokens through it (uniform random routing).</p></div>
          <div class="btns"><div class="seg" id="db-sp"><button data-v="64">8 · 64 experts</button><button data-v="128">16 · 128</button><button data-v="256">32 · 256 (V3)</button><button data-v="384" class="on">48 · 384 (K2)</button></div>
            <button class="btn" id="db-route">↺ Route 16 tokens</button></div>
        </div>
        <div class="narr" id="db-narr"></div>
        <div class="row2"><svg class="chart" id="db-pool" viewBox="0 0 560 300"></svg><svg class="chart" id="db-fl" viewBox="0 0 560 300"></svg></div>
        <div class="inline-ctl"><label>tokens per decode step T <input type="range" id="db-T" min="0" max="16" step="0.25" value="10" style="width:260px"></label><span class="pill" id="db-Tv"></span></div>
        <div class="row2"><svg class="chart" id="db-par" viewBox="0 0 560 300"></svg><svg class="chart" id="db-rows" viewBox="0 0 560 300"></svg></div>
        <div class="stats" id="db-stats" style="margin-top:14px"></div>
      </div>

      <div class="card">
        <div class="card-h">
          <div><h2>3 · FP8 weights (Instruct-0905) vs INT4 routed experts (Thinking)</h2>
            <p class="sub">A decode step reads every weight it uses at least once: attention, the dense layer, the shared experts, the LM head, and every routed expert that at least one token in the batch picked. Lines: weight bytes read per decode step for B sequences (one token each), assuming uniform routing. Drag across the chart or use the sliders.</p></div>
          <div class="btns"><button class="btn" id="dc-pack">▶ Pack INT4</button></div>
        </div>
        <div class="inline-ctl"><label>batch B <input type="range" id="dc-B" min="0" max="12" step="0.25" value="0" style="width:240px"></label><span class="pill" id="dc-Bv"></span>
          <label>context per sequence <input type="range" id="dc-L" min="0" max="1000" value="625" style="width:200px"></label><span class="pill" id="dc-Lv"></span></div>
        <div class="row2"><svg class="chart" id="dc-by" viewBox="0 0 560 330"></svg><svg class="chart" id="dc-mem" viewBox="0 0 560 330"></svg></div>
        <div class="stats" id="dc-stats" style="margin-top:14px"></div>
        <div class="row2" style="margin-top:14px"><div><h3>How K2-Thinking stores 32 weights of one expert row</h3><svg class="chart" id="dc-pk" viewBox="0 0 560 210"></svg></div><div id="dc-text"></div></div>
      </div>
    </div>`;

    // ------------------------------------------------------------- 1 · heads
    const LMIN = 1024, LMAX = C.maxPos;
    const da = { phase: 'decode', kernel: 'absorbed', L: 131072 };
    const fromV = v => Math.round(Math.exp(Math.log(LMIN) + v / 1000 * (Math.log(LMAX) - Math.log(LMIN))));
    const toV = L => Math.round((Math.log(L) - Math.log(LMIN)) / (Math.log(LMAX) - Math.log(LMIN)) * 1000);
    const fl = (H, L, k, ph) => M.tokenFlops(H, L, k || da.kernel, ph || da.phase);
    const attnParams = H => P.wq_a + H * C.qkDim * C.qRank + P.wkv_a + H * (C.nope + C.vDim) * C.kvRank + C.d * H * C.vDim + P.attnNorms;
    const REG = [['decode', 'absorbed'], ['decode', 'materialised'], ['prefill', 'absorbed'], ['prefill', 'materialised']];
    const inc = (L, k, ph) => (fl(128, L, k, ph).total / fl(64, L, k, ph).total - 1) * 100;
    const Ls = logspace(LMIN, LMAX, 60);
    const fa = chart('#da-fl', 560, 330, { l: 58, r: 16, t: 18, b: 40 });
    const fi = chart('#da-inc', 560, 330, { l: 58, r: 16, t: 18, b: 40 });
    axisLabels(fa, 'context L (tokens, log)', 'FLOPs per token (log)');
    axisLabels(fi, 'context L (tokens, log)', '128 heads vs 64: extra FLOPs');
    const Lx = d3.scaleLog().domain([LMIN, LMAX]).range([fa.m.l, fa.W - fa.m.r]);
    const fy = d3.scaleLog().domain([40e9, 8000e9]).range([fa.H - fa.m.b, fa.m.t]);
    const iy = d3.scaleLinear().domain([0, 110]).range([fi.H - fi.m.b, fi.m.t]);
    const LTICKS = [1024, 4096, 16384, 65536, 262144];
    fa.gx.call(d3.axisBottom(Lx).tickValues(LTICKS).tickFormat(d3.format('~s')));
    fi.gx.call(d3.axisBottom(Lx).tickValues(LTICKS).tickFormat(d3.format('~s')));
    fa.gy.call(d3.axisLeft(fy).tickValues([50e9, 100e9, 200e9, 500e9, 1e12, 2e12, 5e12]).tickFormat(v => F.si(v, '').trim()));
    fi.gy.call(d3.axisLeft(iy).tickValues([0, 20, 40, 60, 80, 100]).tickFormat(v => '+' + v + '%'));
    const regName = (ph, k) => ph + ' · ' + k;
    const tipL = L => {
      const a = fl(64, L), b = fl(128, L);
      return '<b>L = ' + F.int(L) + '</b> (' + regName(da.phase, da.kernel) + ')<br>64 heads: ' + F.si(a.total, 'FLOP') + ' per token<br>128 heads: ' + F.si(b.total, 'FLOP') + ' (+' + ((b.total / a.total - 1) * 100).toFixed(0) + '%)';
    };
    const setDaL = L => { da.L = Math.max(LMIN, Math.min(LMAX, Math.round(L))); $('#da-L').value = toV(da.L); daDraw(); };
    dragOverlay(fa, Lx, setDaL, tipL);
    dragOverlay(fi, Lx, setDaL, tipL);
    function daDraw() {
      $('#da-Lv').textContent = 'L = ' + F.int(da.L) + (da.phase === 'prefill' ? ' (prompt; mean context L/2)' : '');
      // chart 1: FLOPs per token
      const b = fa.body;
      b.selectAll('*').remove();
      const line = f => d3.line().x(L => Lx(L)).y(L => fy(f(L)))(Ls);
      [[128, 'var(--blue)', '128 heads'], [64, 'var(--accent)', '64 heads (Kimi K2)']].forEach(([H, col, name]) => {
        b.append('path').attr('d', line(L => fl(H, L).linear)).style('fill', 'none').style('stroke', col).style('stroke-width', 1.5).style('stroke-dasharray', '5 4').style('opacity', 0.8);
        b.append('path').attr('d', line(L => fl(H, L).total)).style('fill', 'none').style('stroke', col).style('stroke-width', 2.5);
        halo(b.append('text').attr('x', Lx(LMAX) - 4).attr('y', fy(fl(H, LMAX).total) + (H === 128 ? -8 : 16)).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '11px').style('fill', col).text(name));
      });
      halo(b.append('text').attr('x', Lx(LMIN) + 6).attr('y', fa.m.t + 10).style('font-size', '10.5px')
        .text('dashed: weight GEMMs, ' + F.si(fl(64, LMIN).linear, 'FLOP') + ' vs ' + F.si(fl(128, LMIN).linear, 'FLOP')));
      const x = Lx(da.L);
      b.append('line').attr('x1', x).attr('x2', x).attr('y1', fa.m.t).attr('y2', fa.H - fa.m.b).style('stroke', 'var(--ink)').style('stroke-dasharray', '3 3').style('opacity', 0.6);
      [[64, 'var(--accent)'], [128, 'var(--blue)']].forEach(([H, col]) => {
        const v = fl(H, da.L).total, right = x > fa.W - 150;
        b.append('circle').attr('cx', x).attr('cy', fy(v)).attr('r', 5).style('fill', col);
        halo(b.append('text').attr('x', x + (right ? -8 : 8)).attr('y', fy(v) + (H === 128 ? -6 : 14)).attr('text-anchor', right ? 'end' : 'start').attr('class', 'mono lbl').style('font-size', '11px').text(F.si(v, 'FLOP')));
      });
      // chart 2: % increase, four regimes
      const c = fi.body;
      c.selectAll('*').remove();
      REG.forEach(([ph, k]) => {
        const on = ph === da.phase && k === da.kernel;
        c.append('path').attr('d', d3.line().x(L => Lx(L)).y(L => iy(inc(L, k, ph)))(Ls)).style('fill', 'none')
          .style('stroke', on ? 'var(--accent)' : 'var(--faint)').style('stroke-width', on ? 2.6 : 1.2).style('opacity', on ? 1 : 0.8);
      });
      halo(c.append('text').attr('x', fi.m.l + 8).attr('y', fi.m.t + 10).style('font-size', '10.5px').text('thick: ' + regName(da.phase, da.kernel) + ' · thin: the other three regimes'));
      const rx = Lx(131072), ryy = iy(83);
      c.append('path').attr('d', d3.symbol(d3.symbolDiamond, 110)()).attr('transform', 'translate(' + rx + ',' + ryy + ')').style('fill', 'var(--ink)');
      halo(c.append('text').attr('x', rx - 10).attr('y', ryy + 22).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '11px').text('report: +83% at 128K'));
      const vi = inc(da.L);
      c.append('line').attr('x1', x).attr('x2', x).attr('y1', fi.m.t).attr('y2', fi.H - fi.m.b).style('stroke', 'var(--ink)').style('stroke-dasharray', '3 3').style('opacity', 0.6);
      c.append('circle').attr('cx', x).attr('cy', iy(vi)).attr('r', 5).style('fill', 'var(--accent)');
      halo(c.append('text').attr('x', x + (x > fi.W - 120 ? -8 : 8)).attr('y', iy(vi) - 8).attr('text-anchor', x > fi.W - 120 ? 'end' : 'start').attr('class', 'mono lbl').style('font-size', '11px').text('+' + vi.toFixed(1) + '%'));
      // stats
      const a = fl(64, da.L), bb = fl(128, da.L);
      const at128 = REG.map(([ph, k]) => inc(131072, k, ph));
      $('#da-stats').innerHTML =
        tile(F.si(a.total, 'FLOP'), '64 heads (Kimi K2), per token at L = ' + F.int(da.L), F.si(a.linear, 'FLOP') + ' weight GEMMs + ' + F.si(a.core, 'FLOP') + ' attention core') +
        tile(F.si(bb.total, 'FLOP'), '128 heads, everything else K2', '+' + ((bb.total / a.total - 1) * 100).toFixed(1) + '% · attention core ' + F.si(bb.core, 'FLOP')) +
        tile('+83%', 'report: inference FLOPs at 128K, 64 → 128 heads', 'no formula given; the four regimes here give +' + d3.min(at128).toFixed(0) + '% to +' + d3.max(at128).toFixed(0) + '% at 128K') +
        tile('0.5–1.2%', 'report: lower validation loss from 2× heads', 'iso-token scaling runs, heads = layers vs 2 × layers (Fig. 6)') +
        tile(pm(P.attn) + ' vs ' + pm(attnParams(128)), 'MLA weights per layer','W<sub>UQ</sub>, W<sub>UKV</sub> and W<sub>O</sub> grow with the head count') +
        tile(F.int(C.cacheBytesTok) + ' B', 'KV cache per token, either head count', '576 values × 61 layers in bf16');
    }
    // why the cache does not change
    const kvRows = [['MLA, 64 heads (Kimi K2)', C.cacheVals, 'var(--accent)'], ['MLA, 128 heads (DeepSeek-V3)', C.cacheVals, 'var(--blue)'],
      ['ordinary MHA, 64 heads', 64 * (C.qkDim + C.vDim), 'var(--comm-s)'], ['ordinary MHA, 128 heads', 128 * (C.qkDim + C.vDim), 'var(--comm-s)']];
    const kv = d3.select('#da-kv'), kx = d3.scaleLinear().domain([0, 128 * (C.qkDim + C.vDim)]).range([0, 330]);
    const kvBars = kvRows.map((r, i) => {
      const y = 14 + i * 50;
      kv.append('text').attr('x', 0).attr('y', y).attr('class', 'lbl').style('font-size', '11px').text(r[0]);
      const bar = kv.append('rect').attr('x', 0).attr('y', y + 7).attr('height', 22).attr('rx', 4).attr('width', 0).style('fill', r[2]);
      kv.append('text').attr('x', Math.max(3, kx(r[1])) + 8).attr('y', y + 23).attr('class', 'mono').style('font-size', '11px').text(F.int(r[1]) + ' values per token per layer');
      return [bar, r[1]];
    });
    const growKv = () => kvBars.forEach(([bar, v], i) => bar.attr('width', 0).transition().delay(dur(i * 180)).duration(dur(800)).attr('width', Math.max(3, kx(v))));
    {
      const fpb = H => 2 * H * (C.cacheVals + C.kvRank) / C.cacheBytesTokLayer;      // absorbed decode: FLOPs per cache byte
      const tRow = H => Math.max(2 * H * (C.cacheVals + C.kvRank) / HW.bf16, C.cacheBytesTokLayer / HW.hbm);
      $('#da-text').innerHTML =
        '<p>MLA caches one 512-dim latent and one 64-dim RoPE key per token, shared by every head. The heads appear only after the up-projections W<sub>UK</sub> and W<sub>UV</sub>, which are weights, so the cache holds 576 values per token per layer whether the model has 64 heads or 128. An ordinary multi-head cache would double, from 20,480 to 40,960 values.</p>' +
        '<p>What the head count changes is the work per cached byte. In absorbed decode every cached row is read once and used by every head: 64 heads do ' + fpb(64).toFixed(0) + ' FLOPs per byte of cache, 128 heads would do ' + fpb(128).toFixed(0) + '. One H200 reaches its bf16 ridge at ' + HW.ridgeBf16.toFixed(0) + ' FLOPs per byte, so with 64 heads decode attention is limited by reading the cache, while with 128 heads it would become compute-bound and take about ' + ((tRow(128) / tRow(64) - 1) * 100).toFixed(0) + '% longer per step at the roofline (derived here, not from the report).</p>' +
        '<p>The report weighs the FLOP cost against the gain: with sparsity 48 already in place, doubling the heads lowered validation loss by only 0.5–1.2%, so K2 kept 64. Fewer heads also leave less attention compute to overlap with the expert all-to-all, one reason K2 trained with a small expert-parallel degree (EP = 16).</p>';
    }
    document.querySelectorAll('#da-phase button').forEach(btn => { btn.onclick = () => { da.phase = btn.dataset.v; document.querySelectorAll('#da-phase button').forEach(x => x.classList.toggle('on', x === btn)); daDraw(); }; });
    document.querySelectorAll('#da-kernel button').forEach(btn => { btn.onclick = () => { da.kernel = btn.dataset.v; document.querySelectorAll('#da-kernel button').forEach(x => x.classList.toggle('on', x === btn)); daDraw(); }; });
    $('#da-L').oninput = e => { da.L = fromV(+e.target.value); daDraw(); };

    // ------------------------------------------------------------- 2 · sparsity
    const SP = [{ E: 64, s: 8, f: 1.69 }, { E: 128, s: 16, f: 1.39 }, { E: 256, s: 32, f: 1.15 }, { E: 384, s: 48, f: 1.0 }];
    const db = { E: 384, T: 1024, counts: null, timer: null };
    const ridgeRows = HW.ridgeFp8 / 2;     // FP8 weights: 2 FLOPs per row per weight byte
    const rowsPer = (T, E) => T * C.topk / K.uniqExperts(T, E);
    function tStar(E) {                     // tokens per step at which experts get ridgeRows rows on average
      let lo = 1, hi = 1e7;
      for (let k = 0; k < 60; k++) { const mid = Math.sqrt(lo * hi); if (rowsPer(mid, E) < ridgeRows) lo = mid; else hi = mid; }
      return hi;
    }
    // expert pool
    const pool = d3.select('#db-pool');
    const pTitle = pool.append('text').attr('x', 24).attr('y', 22).attr('class', 'lbl').style('font-size', '12px');
    const pCells = pool.append('g');
    pool.append('rect').attr('class', 'shr').attr('x', 24).attr('y', 258).attr('width', 13).attr('height', 13).attr('rx', 2.5).style('fill', 'var(--mem-s)');
    pool.append('text').attr('x', 44).attr('y', 269).style('font-size', '11px').text('+ 1 shared expert, used by every token');
    const pInfo = pool.append('text').attr('x', 24).attr('y', 292).attr('class', 'mono').style('font-size', '10.5px');
    const PX = i => 24 + (i % 32) * 16, PY = i => 36 + Math.floor(i / 32) * 16;
    function poolLayout(prevE) {
      const sel = pCells.selectAll('rect:not(.gone)').data(d3.range(db.E), i => i);
      sel.exit().classed('gone', true).interrupt().transition().duration(dur(350)).style('opacity', 0).remove();
      sel.enter().append('rect').attr('width', 13).attr('height', 13).attr('rx', 2.5).attr('x', PX).attr('y', PY)
        .style('fill', 'var(--route-s)').style('opacity', 0)
        .on('mousemove', (ev, i) => TT.show('<b>expert ' + i + '</b><br>tokens in this batch: ' + (db.counts && db.counts[i] ? db.counts[i] : 0), ev)).on('mouseleave', () => TT.hide())
        .transition().delay(i => dur(Math.max(0, i - (prevE || 0)) * 2)).duration(dur(300)).style('opacity', 0.18);
      pTitle.text(db.E + ' routed experts · 8 active per token · sparsity ' + db.E / 8);
    }
    function paintPool(cur) {
      const cs = new Set(cur || []);
      pCells.selectAll('rect:not(.gone)').interrupt()
        .style('fill', i => (db.counts && db.counts[i] ? 'var(--accent)' : 'var(--route-s)'))
        .style('opacity', i => (!db.counts || !db.counts[i] ? 0.18 : Math.min(1, 0.3 + 0.25 * db.counts[i])))
        .style('stroke', i => (cs.has(i) ? 'var(--ink)' : 'none')).style('stroke-width', 2);
    }
    function sample8(r, E) {
      const out = new Set();
      while (out.size < C.topk) out.add(Math.floor(r() * E));
      return Array.from(out);
    }
    function routeBatch() {
      clearTimeout(db.timer);
      db.counts = new Uint16Array(db.E);
      const r = M.mulberry32(77 + db.E);
      let tok = 0;
      const finish = () => {
        const used = db.counts.filter(v => v > 0).length;
        pInfo.text('16 tokens × 8 = 128 slots → ' + used + ' experts used, ' + (db.E - used) + ' idle · mean ' + (128 / db.E).toFixed(2) + ' rows per expert');
        paintPool([]);
      };
      if (reduce) { for (; tok < 16; tok++) sample8(r, db.E).forEach(i => db.counts[i]++); finish(); return; }
      const step = () => {
        if (tok >= 16) { finish(); return; }
        const picks = sample8(r, db.E);
        picks.forEach(i => db.counts[i]++);
        tok++;
        pInfo.text('token ' + tok + ' of 16 → experts ' + picks.slice().sort((a, b) => a - b).join(', '));
        paintPool(picks);
        db.timer = setTimeout(step, 260);
      };
      pInfo.text('');
      paintPool([]);
      db.timer = setTimeout(step, 350);
    }
    // report bars
    const fb = chart('#db-fl', 560, 300, { l: 52, r: 14, t: 34, b: 40 });
    axisLabels(fb, 'sparsity (total / active routed experts)', 'training FLOPs at equal loss');
    const fbx = d3.scaleBand().domain(SP.map(d => d.s)).range([fb.m.l, fb.W - fb.m.r]).padding(0.3);
    const fby = d3.scaleLinear().domain([0, 1.9]).range([fb.H - fb.m.b, fb.m.t]);
    fb.gx.call(d3.axisBottom(fbx).tickFormat(s => s + ' (' + s * 8 + ' experts)'));
    fb.gy.call(d3.axisLeft(fby).tickValues([0, 0.5, 1, 1.5]).tickFormat(v => v + '×'));
    fb.svg.append('text').attr('x', fb.m.l).attr('y', 14).attr('class', 'lbl').style('font-size', '11.5px').text('Report §2.3: FLOPs to reach validation loss 1.5, relative to sparsity 48');
    const fbBars = fb.body.selectAll('rect').data(SP).join('rect').attr('x', d => fbx(d.s)).attr('width', fbx.bandwidth()).attr('rx', 4).attr('y', fby(0)).attr('height', 0);
    const fbLbl = fb.body.selectAll('text').data(SP).join('text').attr('x', d => fbx(d.s) + fbx.bandwidth() / 2).attr('text-anchor', 'middle').attr('class', 'mono lbl').style('font-size', '12px');
    // stored vs active
    const pa = chart('#db-par', 560, 300, { l: 52, r: 14, t: 34, b: 40 });
    axisLabels(pa, 'routed experts per MoE layer', 'parameters');
    const pax = d3.scaleBand().domain(SP.map(d => d.E)).range([pa.m.l, pa.W - pa.m.r]).padding(0.25);
    const pay = d3.scaleLinear().domain([0, 1.15e12]).range([pa.H - pa.m.b, pa.m.t]);
    pa.gx.call(d3.axisBottom(pax).tickFormat(E => E + (E === 256 ? ' (V3)' : E === 384 ? ' (K2)' : '')));
    pa.gy.call(d3.axisLeft(pay).tickValues([0, 0.25e12, 0.5e12, 0.75e12, 1e12]).tickFormat(v => F.si(v, '').trim()));
    pa.svg.append('text').attr('x', pa.m.l).attr('y', 14).attr('class', 'lbl').style('font-size', '11.5px').text('K2 shapes with E experts: stored (grey) vs used per token (orange)');
    const paData = SP.map(d => Object.assign({ p: M.paramsFor(d.E) }, d));
    const bwP = pax.bandwidth() / 2 - 2;
    const paS = pa.body.selectAll('rect.s').data(paData).join('rect').attr('class', 's').attr('x', d => pax(d.E)).attr('width', bwP).attr('rx', 3).attr('y', pay(0)).attr('height', 0).style('fill', 'var(--stack-s)');
    const paA = pa.body.selectAll('rect.a').data(paData).join('rect').attr('class', 'a').attr('x', d => pax(d.E) + bwP + 4).attr('width', bwP).attr('rx', 3).attr('y', pay(0)).attr('height', 0).style('fill', 'var(--accent)');
    const paSL = pa.body.selectAll('text.s').data(paData).join('text').attr('class', 's mono').attr('x', d => pax(d.E) + bwP / 2).attr('text-anchor', 'middle').style('font-size', '10.5px').text(d => pm(d.p.total));
    const paAL = pa.body.selectAll('text.a').data(paData).join('text').attr('class', 'a mono').attr('x', d => pax(d.E) + bwP * 1.5 + 4).attr('text-anchor', 'middle').style('font-size', '10.5px').text(d => pm(d.p.active));
    function growSparsity() {
      const t = d3.transition().duration(dur(800)).ease(d3.easeCubicOut);
      fbBars.transition(t).attr('y', d => fby(d.f)).attr('height', d => fby(0) - fby(d.f));
      fbLbl.transition(t).attr('y', d => fby(d.f) - 6).text(d => d.f.toFixed(2) + '×');
      paS.transition(t).attr('y', d => pay(d.p.total)).attr('height', d => pay(0) - pay(d.p.total));
      paA.transition(t).attr('y', d => pay(d.p.active)).attr('height', d => Math.max(1, pay(0) - pay(d.p.active)));
      paSL.transition(t).attr('y', d => pay(d.p.total) - 5);
      paAL.transition(t).attr('y', d => pay(d.p.active) - 5);
    }
    // rows per expert
    const ro = chart('#db-rows', 560, 300, { l: 52, r: 14, t: 34, b: 40 });
    axisLabels(ro, 'tokens T in the decode step (log)', 'rows per touched expert (log)');
    const rox = d3.scaleLog().domain([1, 65536]).range([ro.m.l, ro.W - ro.m.r]);
    const roy = d3.scaleLog().domain([1, 1e4]).range([ro.H - ro.m.b, ro.m.t]);
    ro.gx.call(d3.axisBottom(rox).tickValues([1, 16, 256, 4096, 65536]).tickFormat(d3.format('~s')));
    ro.gy.call(d3.axisLeft(roy).tickValues([1, 10, 100, 1000, 10000]).tickFormat(d3.format('~s')));
    ro.svg.append('text').attr('x', ro.m.l).attr('y', 14).attr('class', 'lbl').style('font-size', '11.5px').text('Rows each touched expert multiplies per weight read (uniform routing)');
    const Ts = logspace(1, 65536, 64);
    const fromTV = v => Math.max(1, Math.round(Math.pow(2, v)));
    dragOverlay(ro, rox, T => { db.T = Math.max(1, Math.round(T)); $('#db-T').value = Math.log2(db.T); dbDraw(); },
      T => '<b>T = ' + F.int(T) + '</b><br>' + SP.map(d => d.E + ' experts: ' + rowsPer(T, d.E).toFixed(1) + ' rows').join('<br>'));
    function dbDraw() {
      const cur = SP.find(d => d.E === db.E);
      $('#db-Tv').textContent = 'T = ' + F.int(db.T);
      fbBars.style('fill', d => (d.E === db.E ? 'var(--accent)' : 'var(--faint)')).style('opacity', d => (d.E === db.E ? 1 : 0.55));
      paS.style('opacity', d => (d.E === db.E ? 1 : 0.45)); paA.style('opacity', d => (d.E === db.E ? 1 : 0.45));
      const b = ro.body;
      b.selectAll('*').remove();
      b.append('rect').attr('x', ro.m.l).attr('width', ro.W - ro.m.r - ro.m.l).attr('y', ro.m.t).attr('height', roy(ridgeRows) - ro.m.t).style('fill', 'var(--mm-s)').style('opacity', 0.1);
      b.append('line').attr('x1', ro.m.l).attr('x2', ro.W - ro.m.r).attr('y1', roy(ridgeRows)).attr('y2', roy(ridgeRows)).style('stroke', 'var(--mm-s)').style('stroke-dasharray', '5 4');
      halo(b.append('text').attr('x', ro.m.l + 6).attr('y', roy(ridgeRows) - 6).style('font-size', '10.5px').text('≈ ' + Math.round(ridgeRows) + ' rows: compute-bound on an H200 (FP8)'));
      SP.forEach(d => {
        const on = d.E === db.E;
        b.append('path').attr('d', d3.line().x(T => rox(T)).y(T => roy(rowsPer(T, d.E)))(Ts)).style('fill', 'none')
          .style('stroke', on ? 'var(--accent)' : 'var(--faint)').style('stroke-width', on ? 2.6 : 1.3);
        halo(b.append('text').attr('x', ro.W - ro.m.r - 2).attr('y', roy(rowsPer(65536, d.E)) + 4).attr('text-anchor', 'end').style('font-size', '10.5px')
          .style('fill', on ? 'var(--accent)' : 'var(--muted)').text(d.E + ' experts'));
      });
      const x = rox(db.T), r = rowsPer(db.T, db.E);
      b.append('line').attr('x1', x).attr('x2', x).attr('y1', ro.m.t).attr('y2', ro.H - ro.m.b).style('stroke', 'var(--ink)').style('stroke-dasharray', '3 3').style('opacity', 0.6);
      b.append('circle').attr('cx', x).attr('cy', roy(r)).attr('r', 5).style('fill', 'var(--accent)');
      halo(b.append('text').attr('x', x + (x > ro.W - 130 ? -8 : 8)).attr('y', roy(r) - 8).attr('text-anchor', x > ro.W - 130 ? 'end' : 'start').attr('class', 'mono lbl').style('font-size', '11px').text(r.toFixed(1) + ' rows'));
      // narration + stats
      const p = M.paramsFor(db.E), p48 = M.paramsFor(384);
      const N = {
        384: '<b>Sparsity 48, Kimi K2.</b> At a fixed number of active parameters, the report found that more experts kept lowering the loss: to reach validation loss 1.5, sparsity 48 needs 1.15× fewer training FLOPs than sparsity 32 (DeepSeek-V3’s setting), 1.39× fewer than 16 and 1.69× fewer than 8. Moonshot stopped at 48 as a balance against infrastructure complexity. The price: 1.03T parameters to store for 32.9B used per token, and each expert sees 1.5× fewer tokens per step than with 256 experts.',
        256: '<b>Sparsity 32, DeepSeek-V3’s setting.</b> 256 experts per layer: ' + pm(p.total) + ' parameters stored in K2’s shapes, ' + pm(p48.total - p.total) + ' fewer than K2, with the same ≈32.8B used per token. The report: reaching the same loss takes 1.15× the training FLOPs of sparsity 48.',
        128: '<b>Sparsity 16.</b> 128 experts per layer: ' + pm(p.total) + ' stored. The report: 1.39× the training FLOPs of sparsity 48 for the same loss. Each expert gets 3× the rows of K2’s at the same batch, so expert GEMMs saturate the GPU sooner.',
        64: '<b>Sparsity 8.</b> 64 experts per layer: ' + pm(p.total) + ' stored, close to a dense model of the active size. The report: 1.69× the training FLOPs of sparsity 48 for the same loss.',
      };
      $('#db-narr').innerHTML = N[db.E];
      $('#db-stats').innerHTML =
        tile(pm(p.total), 'stored parameters with ' + db.E + ' experts', 'K2 shapes otherwise: 61 layers, 64 heads') +
        tile(pm(p.active), 'used per token', '8 routed + 1 shared expert per MoE layer, whatever E is') +
        tile(F.si(C.moeLayers * db.E * P.expertBytes.fp8, 'B'), 'routed expert weights to hold (FP8)', db.E + ' × 60 layers × 44.1 MB') +
        tile(r.toFixed(1), 'rows per touched expert at T = ' + F.int(db.T), 'mean over all experts 8T / ' + db.E + ' = ' + (8 * db.T / db.E).toFixed(1)) +
        tile(F.int(tStar(db.E)), 'tokens per step for ≈ ' + Math.round(ridgeRows) + ' rows per expert', 'sparsity 48: ' + F.int(tStar(384)) + ' · sparsity 32: ' + F.int(tStar(256))) +
        tile(cur.f.toFixed(2) + '×', 'training FLOPs at equal loss vs sparsity 48', 'report §2.3, validation loss 1.5');
    }
    document.querySelectorAll('#db-sp button').forEach(btn => {
      btn.onclick = () => {
        const prev = db.E;
        db.E = +btn.dataset.v;
        document.querySelectorAll('#db-sp button').forEach(x => x.classList.toggle('on', x === btn));
        db.counts = null; clearTimeout(db.timer); pInfo.text('');
        poolLayout(prev); dbDraw();
        setTimeout(routeBatch, dur(500));
      };
    });
    $('#db-route').onclick = routeBatch;
    $('#db-T').oninput = e => { db.T = fromTV(+e.target.value); dbDraw(); };

    // ------------------------------------------------------------- 3 · FP8 vs INT4
    const dc = { B: 1, L: 32768, packed: false };
    const FMT = [['bf16', 'BF16 everywhere (reference, not released)', 'var(--faint)'], ['fp8', 'FP8 · Instruct-0905', 'var(--blue)'], ['int4', 'INT4 experts · Thinking', 'var(--accent)']];
    const ckpt = { bf16: P.bf16Bytes, fp8: P.bytes, int4: P.int4Bytes };
    const REC = { fp8: 16, int4: 8 };
    const by = chart('#dc-by', 560, 330, { l: 58, r: 16, t: 18, b: 40 });
    axisLabels(by, 'batch B, sequences in a decode step (log)', 'weight bytes read per step (log)');
    const bx = d3.scaleLog().domain([1, 4096]).range([by.m.l, by.W - by.m.r]);
    const byy = d3.scaleLog().domain([10e9, 3000e9]).range([by.H - by.m.b, by.m.t]);
    by.gx.call(d3.axisBottom(bx).tickValues([1, 4, 16, 64, 256, 1024, 4096]).tickFormat(d3.format('~s')));
    by.gy.call(d3.axisLeft(byy).tickValues([10e9, 20e9, 50e9, 100e9, 200e9, 500e9, 1e12, 2e12]).tickFormat(v => F.si(v, 'B').replace(' ', '')));
    const Bs = logspace(1, 4096, 72);
    dragOverlay(by, bx, B => { dc.B = Math.max(1, Math.round(B)); $('#dc-B').value = Math.log2(dc.B); dcDraw(); },
      B => '<b>B = ' + F.int(B) + '</b> · ' + K.uniqExperts(B).toFixed(0) + ' of 384 experts per layer<br>' + FMT.map(f => f[1] + ': ' + F.si(K.stepWeightBytes(f[0], B), 'B')).join('<br>'));
    const mem = chart('#dc-mem', 560, 330, { l: 16, r: 16, t: 18, b: 40 });
    mem.svg.append('text').attr('x', (mem.W) / 2).attr('y', mem.H - 5).attr('text-anchor', 'middle').text('memory: weights + KV cache (bf16) · grid lines every 141 GB = one H200');
    const Ckv = (B, L) => B * L * C.cacheBytesTok;
    function dcDraw() {
      $('#dc-Bv').textContent = 'B = ' + F.int(dc.B);
      $('#dc-Lv').textContent = 'L = ' + F.int(dc.L);
      // bytes per step
      const b = by.body;
      b.selectAll('*').remove();
      FMT.forEach(([k, name, col]) => {
        b.append('path').attr('d', d3.line().x(B => bx(B)).y(B => byy(K.stepWeightBytes(k, B)))(Bs)).style('fill', 'none').style('stroke', col)
          .style('stroke-width', k === 'bf16' ? 1.6 : 2.6).style('stroke-dasharray', k === 'bf16' ? '6 4' : null);
        halo(b.append('text').attr('x', by.W - by.m.r - 2).attr('y', byy(K.stepWeightBytes(k, 4096)) + (k === 'int4' ? 16 : -7)).attr('text-anchor', 'end')
          .attr('class', 'lbl').style('font-size', '11px').style('fill', col).text(name));
      });
      const x = bx(dc.B);
      b.append('line').attr('x1', x).attr('x2', x).attr('y1', by.m.t).attr('y2', by.H - by.m.b).style('stroke', 'var(--ink)').style('stroke-dasharray', '3 3').style('opacity', 0.6);
      FMT.forEach(([k, , col]) => b.append('circle').attr('cx', x).attr('cy', byy(K.stepWeightBytes(k, dc.B))).attr('r', 4.5).style('fill', col));
      const vF = K.stepWeightBytes('fp8', dc.B), vI = K.stepWeightBytes('int4', dc.B), vB = K.stepWeightBytes('bf16', dc.B);
      halo(b.append('text').attr('x', x + (x > by.W - 170 ? -8 : 8)).attr('y', Math.min(byy(vF), byy(vI)) - 10).attr('text-anchor', x > by.W - 170 ? 'end' : 'start').attr('class', 'mono lbl').style('font-size', '11px')
        .text('FP8 / INT4 = ' + (vF / vI).toFixed(2) + '×'));
      // memory bars
      const m2 = mem.body;
      m2.selectAll('*').remove();
      const kvB = Ckv(dc.B, dc.L);
      const rows = FMT.map(([k, name, col]) => ({ k, name, col, w: ckpt[k], tot: ckpt[k] + kvB }));
      const xmax = Math.max(2.4e12, d3.max(rows, r => r.tot) * 1.06);
      const mx = d3.scaleLinear().domain([0, xmax]).range([mem.m.l, mem.W - mem.m.r]);
      const nG = Math.floor(xmax / HW.mem);
      if (nG <= 60) for (let g = 1; g <= nG; g++) m2.append('line').attr('x1', mx(g * HW.mem)).attr('x2', mx(g * HW.mem)).attr('y1', mem.m.t).attr('y2', mem.H - mem.m.b).style('stroke', 'var(--line)').style('stroke-width', g % 8 === 0 ? 2 : 1);
      mem.gx.call(d3.axisBottom(mx).ticks(5).tickFormat(v => F.si(v, 'B').replace(' ', '')));
      rows.forEach((r, i) => {
        const y = 34 + i * 84;
        m2.append('text').attr('x', mem.m.l).attr('y', y - 8).attr('class', 'lbl').style('font-size', '11.5px').style('fill', r.k === 'bf16' ? 'var(--muted)' : 'var(--ink)').text(r.name + ' · ' + F.si(r.w, 'B'));
        if (REC[r.k]) {
          const rx = mx(REC[r.k] * HW.mem);
          m2.append('rect').attr('x', mem.m.l).attr('y', y - 2).attr('width', rx - mem.m.l).attr('height', 34).attr('rx', 5).style('fill', 'none').style('stroke', r.col).style('stroke-dasharray', '4 3').style('opacity', 0.7);
          halo(m2.append('text').attr('x', rx - 4).attr('y', y + 46).attr('text-anchor', 'end').style('font-size', '10.5px').style('fill', r.col).text('recommended minimum: ' + REC[r.k] + ' × H200'));
        }
        m2.append('rect').attr('x', mem.m.l).attr('y', y + 3).attr('height', 24).attr('rx', 3).attr('width', Math.max(1, mx(r.w) - mem.m.l)).style('fill', r.col).style('opacity', r.k === 'bf16' ? 0.45 : 0.85);
        m2.append('rect').attr('x', mx(r.w)).attr('y', y + 3).attr('height', 24).attr('rx', 3).attr('width', Math.max(0, mx(r.tot) - mx(r.w))).style('fill', 'var(--mem-s)').style('opacity', 0.8);
        const n = Math.ceil(r.tot / HW.mem);
        halo(m2.append('text').attr('x', Math.min(mx(r.tot) + 6, mem.W - mem.m.r - 4)).attr('y', y + 20).attr('text-anchor', mx(r.tot) > mem.W - 120 ? 'end' : 'start').attr('class', 'mono lbl').style('font-size', '11px').text('≥ ' + n + ' × H200'));
      });
      m2.append('rect').attr('x', mem.m.l).attr('y', mem.H - mem.m.b - 16).attr('width', 12).attr('height', 10).style('fill', 'var(--mem-s)');
      halo(m2.append('text').attr('x', mem.m.l + 16).attr('y', mem.H - mem.m.b - 7).style('font-size', '10.5px').text('KV cache for B × L = ' + F.int(dc.B * dc.L) + ' tokens: ' + F.si(kvB, 'B')));
      // stats
      const tF = vF / (REC.fp8 * HW.hbm), tI8 = vI / (REC.int4 * HW.hbm), tI16 = vI / (16 * HW.hbm);
      $('#dc-stats').innerHTML =
        tile(F.si(vF, 'B'), 'FP8 weights read per step', 'B = ' + F.int(dc.B) + ': ' + K.uniqExperts(dc.B).toFixed(1) + ' of 384 experts per layer touched') +
        tile(F.si(vI, 'B'), 'INT4-expert weights read per step', 'attention, shared experts, dense FFN and head in bf16') +
        tile((vF / vI).toFixed(2) + '×', 'FP8 / INT4 bytes', 'all-bf16 / INT4: ' + (vB / vI).toFixed(2) + '×') +
        tile(F.time(tF), 'FP8 on 16 × H200, lower bound', 'weight bytes ÷ (16 × 4.8 TB/s), ignoring KV reads and communication') +
        tile(F.time(tI8), 'INT4 on 8 × H200, lower bound', 'on 16 × H200: ' + F.time(tI16)) +
        tile(F.si(P.bytes, 'B') + ' vs ' + F.si(P.int4Bytes, 'B'), 'checkpoint sizes', '4.5 bits per routed weight in INT4 incl. scales');
    }
    {
      const x1 = K.stepWeightBytes('fp8', 1), i1 = K.stepWeightBytes('int4', 1), b1 = K.stepWeightBytes('bf16', 1);
      const r32 = K.stepWeightBytes('fp8', 32) / K.stepWeightBytes('int4', 32);
      const expF = C.moeLayers * C.topk * P.expertBytes.fp8, expI = C.moeLayers * C.topk * P.expertBytes.int4;
      $('#dc-text').innerHTML =
        '<p>At B = 1 the two checkpoints read almost the same bytes per step (' + F.si(x1, 'B') + ' vs ' + F.si(i1, 'B') + '). INT4 shrinks the 8 routed experts per layer from ' + F.si(expF, 'B') + ' to ' + F.si(expI, 'B') + ', but K2-Thinking stores attention, the shared experts and the dense FFN in bf16 rather than FP8, which adds most of that back. The saving grows as a step touches more experts: at B = 32 about ' + K.uniqExperts(32).toFixed(0) + ' of the 384 experts per layer are hit and INT4 reads ' + r32.toFixed(2) + '× fewer bytes; once every expert is hit it is the checkpoint ratio, ' + (P.bytes / P.int4Bytes).toFixed(2) + '×.</p>' +
        '<p>Against an all-bf16 copy of the model, INT4 experts read ' + (b1 / i1).toFixed(2) + '× fewer bytes even at B = 1. That would match the README’s “about 2× generation speed in low-latency mode” if bf16 is the baseline; the README does not say (inferred).</p>' +
        '<p>Format: each routed matrix becomes <code>weight_packed</code> I32 [out, in/8], eight signed 4-bit values per word stored as q + 8, and <code>weight_scale</code> BF16 [out, in/32], one scale per 32 inputs (symmetric, no zero point). The FP8 checkpoint keeps one fp32 <code>weight_scale_inv</code> per 128 × 128 block instead.</p>';
    }
    // INT4 packing figure
    const pk = d3.select('#dc-pk');
    const rq = M.mulberry32(5), Q = d3.range(32).map(() => Math.max(-8, Math.min(7, Math.round(M.gauss(rq) * 2.6))));
    const P0 = i => [20 + i * 16, 44], P1 = i => { const w = i >> 3, k = i & 7; return [20 + w * 132 + (7 - k) * 15, 128]; };
    pk.append('path').attr('d', 'M20,30 v-6 h' + (31 * 16 + 14) + ' v6').style('fill', 'none').style('stroke', 'var(--muted)');
    pk.append('text').attr('x', 20 + 31 * 8 + 7).attr('y', 18).attr('text-anchor', 'middle').style('font-size', '11px').text('32 input values of one output row = one group → one bf16 weight_scale');
    d3.range(4).forEach(w => {
      pk.append('rect').attr('x', 17 + w * 132).attr('y', 124).attr('width', 8 * 15 + 3).attr('height', 21).attr('rx', 4).style('fill', 'none').style('stroke', 'var(--gemm-s)').style('stroke-width', 1.5);
      pk.append('text').attr('class', 'wlab mono').attr('x', 17 + w * 132 + 61).attr('y', 162).attr('text-anchor', 'middle').style('font-size', '10.5px').text('weight_packed[o, ' + w + ']');
      pk.append('text').attr('class', 'whex mono').attr('x', 17 + w * 132 + 61).attr('y', 176).attr('text-anchor', 'middle').style('font-size', '10.5px').style('opacity', 0);
    });
    pk.append('text').attr('x', 20).attr('y', 202).attr('class', 'mono').style('font-size', '10.5px').text('W[o, i] = (((packed[o, ⌊i/8⌋] >> 4·(i mod 8)) & 0xF) − 8) × scale[o, ⌊i/32⌋]');
    const qcol = q => (q < 0 ? 'var(--blue)' : 'var(--accent)');
    const pkCells = pk.append('g').selectAll('g').data(d3.range(32)).join('g').attr('transform', i => 'translate(' + P0(i) + ')');
    pkCells.append('rect').attr('width', 14).attr('height', 17).attr('rx', 2.5).style('fill', i => qcol(Q[i])).style('opacity', i => 0.25 + 0.75 * Math.abs(Q[i]) / 8);
    const pkTxt = pkCells.append('text').attr('x', 7).attr('y', 12.5).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '9px').style('fill', 'var(--ink)').text(i => Q[i]);
    pkCells.on('mousemove', (ev, i) => TT.show('<b>input i = ' + i + '</b><br>q = ' + Q[i] + ' → stored nibble ' + (Q[i] + 8) + ' (0x' + (Q[i] + 8).toString(16) + ')<br>word ' + (i >> 3) + ', bits ' + 4 * (i & 7) + '–' + (4 * (i & 7) + 3), ev)).on('mouseleave', () => TT.hide());
    const hexOf = w => '0x' + d3.range(7, -1, -1).map(k => (Q[w * 8 + k] + 8).toString(16)).join('').toUpperCase();
    function setPacked(on) {
      dc.packed = on;
      $('#dc-pack').textContent = on ? '◀ Unpack' : '▶ Pack INT4';
      pkCells.interrupt().transition().delay(i => dur(i * 35)).duration(dur(600)).ease(d3.easeCubicInOut).attr('transform', i => 'translate(' + (on ? P1(i) : P0(i)) + ')');
      pkTxt.transition().delay(i => dur(i * 35 + 300)).text(i => (on ? (Q[i] + 8).toString(16).toUpperCase() : Q[i]));
      pk.selectAll('text.whex').transition().delay(dur(on ? 1500 : 0)).duration(dur(300)).style('opacity', on ? 1 : 0).text((d, w) => hexOf(w));
    }
    $('#dc-pack').onclick = () => setPacked(!dc.packed);
    $('#dc-B').oninput = e => { dc.B = Math.max(1, Math.round(Math.pow(2, +e.target.value))); dcDraw(); };
    $('#dc-L').oninput = e => { dc.L = Math.round(Math.exp(Math.log(1024) + +e.target.value / 1000 * (Math.log(LMAX) - Math.log(1024)))); dcDraw(); };

    // ------------------------------------------------------------- boot
    poolLayout(0);
    daDraw(); dbDraw(); dcDraw();
    let entered = false;
    return {
      update() { daDraw(); dbDraw(); dcDraw(); },
      enter() {
        growKv(); growSparsity();
        if (!entered) { entered = true; setTimeout(routeBatch, dur(600)); setTimeout(() => setPacked(true), dur(1400) || 0); }
      },
    };
  }

  // =====================================================================================
  // Attention lab
  // =====================================================================================
  function buildAttention(root) {
    root.innerHTML = `<div class="lab">
      <h1>Attention lab</h1>
      <p class="lede">Multi-head Latent Attention from four angles: what it caches, how prefill differs from decode, why the up-projections can be folded away, and how positions are encoded. Charts follow the context length in the toolbar.</p>
      <div class="card">
        <h2>What each token leaves behind</h2>
        <p class="sub">Per token and per layer, the cache must hold everything later tokens will need. MLA keeps a 512-dim latent and one shared 64-dim RoPE key, exactly as in DeepSeek-V3: halving the heads did not shrink it. Ordinary multi-head attention with the same 64 heads would keep every head’s key and value.</p>
        <svg class="chart" id="at-cache" viewBox="0 0 900 230"></svg>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>Prefill versus decode</h2><p class="sub">Rows are queries, columns are keys. Prefill handles the whole prompt in one step under a causal mask. Each decode step adds one query row that reads every cached row, and the cache grows by one row.</p></div>
          <div class="btns"><button class="btn" id="pd-reset">↺ Reset</button><button class="btn" id="pd-step">Step ▶|</button><button class="btn primary" id="pd-play">▶ Play</button></div>
        </div>
        <div class="narr" id="pd-narr"></div>
        <svg class="chart" id="pd-svg" viewBox="0 0 900 470"></svg>
      </div>
      <div class="card">
        <h2>Absorbed or materialised: which costs less?</h2>
        <p class="sub">FLOPs of the attention core in one layer for a step that processes S new tokens against L keys, for one sequence. Absorbed attention pays per query-key pair (576 + 512 multiply-adds per head). Materialised attention pays less per pair (192 + 128) but must expand all L cached latents first.</p>
        <div class="row2"><svg class="chart" id="ab-chart" viewBox="0 0 540 330"></svg><div id="ab-text"></div></div>
      </div>
      <div class="card">
        <div class="card-h"><div><h2>Weight absorption, one head</h2><p class="sub">With only the latent c<sub>KV</sub> in the cache, a new query can either rebuild the keys of all L tokens, or fold W<sub>UK</sub> into itself once. Same scores, very different work.</p></div>
        <div class="btns"><button class="btn" id="wa-replay">↺ Replay</button></div></div>
        <svg class="chart" id="wa-svg" viewBox="0 0 900 360"></svg>
        <div id="wa-text"></div>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>RoPE frequencies and YaRN</h2><p class="sub">The 64 RoPE dims form 32 pairs; pair j turns by p · θ<sub>j</sub> radians at position p. Dashed hand: the original frequency θ<sub>j</sub> = base<sup>−2j/64</sup>. Solid hand: the YaRN frequency the selected checkpoint uses at inference. The diagrams on this page use K2-Instruct-0905.</p></div>
          <div class="btns"><button class="btn primary" id="rp-play">▶ Play</button>
            <select id="rp-speed" class="btn" aria-label="Speed"><option value="1">1 token / frame</option><option value="16" selected>16 tokens / frame</option><option value="256">256 tokens / frame</option><option value="4096">4096 tokens / frame</option></select></div>
        </div>
        <div class="inline-ctl"><div class="seg" id="rp-cfg"></div></div>
        <div class="narr" id="rp-narr"></div>
        <div class="inline-ctl"><label>position p <input type="range" id="rp-pos" min="0" max="1000" value="0" style="width:320px"></label><span class="pill" id="rp-posv"></span></div>
        <svg class="chart" id="rp-dials" viewBox="0 0 900 450"></svg>
        <h3>Wavelength of each pair: tokens per full turn</h3>
        <svg class="chart" id="rp-wl" viewBox="0 0 900 290"></svg>
      </div>
    </div>`;

    // ---- cache bars
    const cacheRows = [
      { k: 'Multi-head attention with the same 64 heads: K 192 + V 128 per head', v: C.mhaVals, col: 'var(--comm-s)' },
      { k: 'Grouped-query attention with 8 KV heads of 128 (a common dense-model layout, for scale)', v: C.gqa8Vals, col: 'var(--route-s)' },
      { k: 'MLA: 512-dim latent + 64-dim RoPE key (the same in DeepSeek-V3)', v: C.cacheVals, col: 'var(--mem-s)' },
    ];
    const cs = d3.select('#at-cache');
    const xs = d3.scaleLinear().domain([0, C.mhaVals]).range([0, 420]);
    const cbars = [];
    cacheRows.forEach((r, i) => {
      const y = 18 + i * 70;
      cs.append('text').attr('x', 0).attr('y', y).attr('class', 'lbl').text(r.k);
      cbars.push(cs.append('rect').attr('x', 0).attr('y', y + 10).attr('height', 28).attr('rx', 4).attr('width', 0).style('fill', r.col).datum(r));
      cs.append('text').attr('class', 'mono cv').attr('y', y + 29).attr('x', 8).style('font-size', '11.5px').datum(r)
        .text(F.int(r.v) + ' values · ' + F.si(2 * r.v, 'B') + ' per layer · ' + F.si(2 * r.v * C.layers, 'B') + ' per token (61 layers)');
    });
    function growBars() {
      cbars.forEach((b, i) => b.attr('width', 0).transition().delay(dur(i * 200)).duration(dur(900)).ease(d3.easeCubicOut).attr('width', Math.max(3, xs(b.datum().v))));
      cs.selectAll('text.cv').attr('x', d => Math.max(3, xs(d.v)) + 10);
    }

    // ---- prefill vs decode grid
    const NP = 10, ND = 8, NT = NP + ND, csz = 19, gx = 150, gy = 96;
    const pd = d3.select('#pd-svg');
    pd.append('text').attr('x', gx - 12).attr('y', 52).attr('text-anchor', 'end').attr('class', 'lbl').text('kv_cache rows');
    pd.append('text').attr('x', gx - 12).attr('y', gy + 14).attr('text-anchor', 'end').text('query 0');
    pd.append('text').attr('x', gx).attr('y', 30).text('key / cache position t →');
    pd.append('text').attr('transform', 'translate(' + (gx - 70) + ',' + (gy + NT * csz / 2) + ') rotate(-90)').attr('text-anchor', 'middle').text('query position s →');
    const cacheCells = pd.append('g').selectAll('rect').data(d3.range(NT)).join('rect')
      .attr('x', c => gx + c * csz).attr('y', 40).attr('width', csz - 2).attr('height', csz - 2).attr('rx', 3).style('fill', 'var(--bg2)').style('stroke', 'var(--line)');
    const pairs = [];
    for (let r = 0; r < NT; r++) for (let c = 0; c <= r; c++) pairs.push([r, c]);
    const mCells = pd.append('g').selectAll('rect').data(pairs).join('rect')
      .attr('x', d => gx + d[1] * csz).attr('y', d => gy + d[0] * csz).attr('width', csz - 2).attr('height', csz - 2).attr('rx', 2).style('opacity', 0);
    const info = pd.append('g').attr('transform', 'translate(540,60)');
    const infoRows = info.selectAll('g').data(d3.range(7)).join('g').attr('transform', i => 'translate(0,' + i * 50 + ')');
    infoRows.append('text').attr('class', 'k').attr('y', 0).style('font-size', '11.5px');
    infoRows.append('text').attr('class', 'v lbl mono').attr('y', 22).style('font-size', '17px');
    const leg = pd.append('g').attr('transform', 'translate(' + gx + ',' + (gy + NT * csz + 22) + ')');
    [['var(--accent)', 'computed in this step'], ['var(--line)', 'computed in an earlier step (not kept)'], ['var(--mem-s)', 'cached latent row']].forEach((d, i) => {
      const lx = [0, 175, 445][i];
      leg.append('rect').attr('x', lx).attr('y', -10).attr('width', 12).attr('height', 12).attr('rx', 2).style('fill', d[0]);
      leg.append('text').attr('x', lx + 18).attr('y', 0).text(d[1]);
    });
    const pdState = { ph: -1, timer: null, playing: false };
    function pdRender(ph) {
      pdState.ph = ph;
      const rowsNow = ph < 0 ? 0 : NP + ph;
      const curLo = ph === 0 ? 0 : NP + ph - 1, curHi = rowsNow - 1;
      mCells.interrupt().style('fill', d => (d[0] >= curLo && d[0] <= curHi ? 'var(--accent)' : 'var(--line)'))
        .transition().delay(d => (d[0] >= curLo && d[0] <= curHi ? dur(ph === 0 ? (d[0] + d[1]) * 28 : d[1] * 30) : 0)).duration(dur(250))
        .style('opacity', d => (d[0] < rowsNow ? (d[0] >= curLo ? 0.9 : 0.55) : 0));
      cacheCells.interrupt().transition().delay(c => (c >= curLo && c <= curHi ? dur(ph === 0 ? 300 + c * 25 : 300) : 0)).duration(dur(250))
        .style('fill', c => (c < rowsNow ? 'var(--mem-s)' : 'var(--bg2)')).style('stroke', c => (c >= curLo && c <= curHi ? 'var(--accent)' : 'var(--line)'));
      const S = ph < 0 ? 0 : (ph === 0 ? NP : 1), L = rowsNow;
      const pairsNow = ph < 0 ? 0 : (ph === 0 ? NP * (NP + 1) / 2 : L);
      const vals = [
        ['phase', ph < 0 ? '–' : ph === 0 ? 'prefill' : 'decode step ' + ph],
        ['S (new tokens this step)', ph < 0 ? '–' : String(S)],
        ['L (keys = cache rows after the write)', ph < 0 ? '–' : String(L)],
        ['scores tensor', ph < 0 ? '–' : '[B, ' + S + ', 64, ' + L + ']'],
        ['query-key pairs per head (causal)', ph < 0 ? '–' : String(pairsNow)],
        ['GEMM rows T for every weight', ph < 0 ? '–' : S + ' · B'],
        ['cache read per layer (bf16, B = 1)', ph < 0 ? '–' : F.si(L * C.cacheBytesTokLayer, 'B')],
      ];
      infoRows.select('text.k').text((d, i) => vals[i][0]);
      infoRows.select('text.v').text((d, i) => vals[i][1]);
      $('#pd-narr').innerHTML = ph < 0 ? 'Press <b>Play</b>: a 10-token prompt is prefilled, then 8 tokens are generated one at a time.'
        : ph === 0 ? '<b>Prefill.</b> All 10 prompt tokens go through the layer together: S = L = 10. The causal mask limits token s to keys t ≤ s, so 55 of the 100 query-key pairs are computed per head. All 10 latent rows are written to kv_cache in this one step. Every GEMM has T = 10·B rows, so prefill is compute-bound.'
          : '<b>Decode step ' + ph + '.</b> One new token: S = 1, L = ' + L + '. Its single query row reads all ' + L + ' cached rows, and one new latent row is appended. Earlier query rows are never recomputed; only their cached latents persist. Every GEMM has just T = B rows, so at small batch decode is limited by memory bandwidth, not FLOPs.';
    }
    function pdPlay() {
      pdState.playing = true; $('#pd-play').textContent = '❚❚ Pause';
      if (pdState.ph >= ND) pdRender(-1);
      const tick = () => {
        if (!pdState.playing) return;
        if (pdState.ph >= ND) { pdPause(); return; }
        pdRender(pdState.ph + 1);
        pdState.timer = setTimeout(tick, pdState.ph === 0 ? 3600 : 1900);
      };
      tick();
    }
    function pdPause() { pdState.playing = false; clearTimeout(pdState.timer); $('#pd-play').textContent = '▶ Play'; }
    $('#pd-play').onclick = () => (pdState.playing ? pdPause() : pdPlay());
    $('#pd-step').onclick = () => { pdPause(); pdRender(pdState.ph >= ND ? -1 : pdState.ph + 1); };
    $('#pd-reset').onclick = () => { pdPause(); pdRender(-1); };
    pdRender(-1);

    // ---- absorbed vs materialised chart
    const AW = 540, AH = 330, am = { l: 58, r: 16, t: 18, b: 42 };
    const ab = d3.select('#ab-chart');
    const ax = d3.scaleLog().range([am.l, AW - am.r]), ay = d3.scaleLog().range([AH - am.b, am.t]);
    const axG = ab.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (AH - am.b) + ')');
    const ayG = ab.append('g').attr('class', 'axis').attr('transform', 'translate(' + am.l + ',0)');
    ab.append('text').attr('x', (AW + am.l) / 2).attr('y', AH - 6).attr('text-anchor', 'middle').text('S, new tokens in the step (log)');
    ab.append('text').attr('transform', 'translate(14,' + (AH / 2) + ') rotate(-90)').attr('text-anchor', 'middle').text('FLOPs per layer (log)');
    const lineAbs = ab.append('path').style('fill', 'none').style('stroke', 'var(--blue)').style('stroke-width', 2.5);
    const lineMat = ab.append('path').style('fill', 'none').style('stroke', 'var(--accent)').style('stroke-width', 2.5);
    const xLine = ab.append('line').style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4');
    const xLbl = ab.append('text').attr('class', 'lbl').style('font-size', '11px');
    const dotA = ab.append('circle').attr('r', 5).style('fill', 'var(--blue)'), dotM = ab.append('circle').attr('r', 5).style('fill', 'var(--accent)');
    const lg = ab.append('g').attr('transform', 'translate(' + (am.l + 10) + ',' + (am.t + 6) + ')');
    lg.append('rect').attr('width', 14).attr('height', 3).attr('y', -2).style('fill', 'var(--blue)');
    lg.append('text').attr('x', 20).attr('y', 3).text('absorbed (latent-space attention)');
    lg.append('rect').attr('width', 14).attr('height', 3).attr('y', 16).style('fill', 'var(--accent)');
    lg.append('text').attr('x', 20).attr('y', 21).text('materialised (expand K, V)');
    const ABS = ['absorb', 'sc', 'scale', 'smax', 'opr', 'ov'], MAT = ['b1', 'b2', 'b3', 'b4', 'b5', 'b6'];
    const coreF = (ids, S, L) => d3.sum(ids, id => G.cost[id](ctxOf(1, S, L)).flops);
    function abUpdate(c) {
      const L = Math.max(2, c.L);
      const Ss = d3.range(0, 61).map(i => Math.max(1, Math.round(Math.exp(i / 60 * Math.log(L))))).filter((v, i, a) => i === 0 || v !== a[i - 1]);
      const ya = Ss.map(S => coreF(ABS, S, L)), ym = Ss.map(S => coreF(MAT, S, L));
      ax.domain([1, L]);
      ay.domain([Math.min(d3.min(ya), d3.min(ym)) * 0.7, Math.max(d3.max(ya), d3.max(ym)) * 1.4]);
      axG.call(d3.axisBottom(ax).tickValues(logTicks(1, L)).tickFormat(d3.format('~s')));
      ayG.call(d3.axisLeft(ay).tickValues(logTicks(ay.domain()[0], ay.domain()[1])).tickFormat(v => F.si(v, '')));
      const ln = d3.line().x((d, i) => ax(Ss[i])).y(d => ay(d));
      lineAbs.transition().duration(dur(500)).attr('d', ln(ya));
      lineMat.transition().duration(dur(500)).attr('d', ln(ym));
      // crossover: first S where materialised becomes cheaper
      let lo = 1, hi = L, cross = null;
      if (coreF(MAT, 1, L) > coreF(ABS, 1, L) && coreF(MAT, L, L) <= coreF(ABS, L, L)) {
        for (let k = 0; k < 40; k++) { const mid = Math.sqrt(lo * hi); if (coreF(MAT, mid, L) > coreF(ABS, mid, L)) lo = mid; else hi = mid; }
        cross = hi;
      }
      if (cross) {
        xLine.style('opacity', 1).attr('x1', ax(cross)).attr('x2', ax(cross)).attr('y1', am.t).attr('y2', AH - am.b);
        xLbl.style('opacity', 1).attr('x', Math.min(ax(cross) + 6, AW - 130)).attr('y', AH - am.b - 10).text('break-even S ≈ ' + Math.round(cross));
      } else { xLine.style('opacity', 0); xLbl.style('opacity', 0); }
      const Sc = Math.min(c.S, L);
      const fa = coreF(ABS, Sc, L), fm = coreF(MAT, Sc, L);
      dotA.transition().duration(dur(500)).attr('cx', ax(Sc)).attr('cy', ay(fa));
      dotM.transition().duration(dur(500)).attr('cx', ax(Sc)).attr('cy', ay(fm));
      const better = fa <= fm ? 'absorbed' : 'materialised';
      $('#ab-text').innerHTML =
        '<p>At the toolbar settings (S = ' + F.int(Sc) + ', L = ' + F.int(L) + '): absorbed <b>' + F.si(fa, 'FLOP') + '</b>, materialised <b>' + F.si(fm, 'FLOP') + '</b> per layer and sequence. The <b>' + better + '</b> form needs ' + (Math.max(fa, fm) / Math.min(fa, fm)).toFixed(1) + '× fewer FLOPs.</p>' +
        '<p>Both forms also do work that grows with S alone. Absorbed: q<sub>nope</sub> · W<sub>UK</sub> and o′ · W<sub>UV</sub>, 2 × 64 × 128 × 512 multiply-adds per token. Materialised: expanding L latents, 512 × 16,384 multiply-adds per key. These two are the same size per token, so when the step covers the whole context (S = L) materialised always wins; when a few new tokens attend to a long cache (decode, or a short chunk after a long prefix) absorbed wins.</p>' +
        (cross ? '<p>Break-even here: S ≈ ' + Math.round(cross) + ' new tokens against ' + F.int(L) + ' keys. With L ≫ S the break-even tends to 16,384 · 512 / (64 · 768) ≈ 171, the same as for DeepSeek-V3 because both sides scale with the head count.</p>' : '') +
        '<p class="muted small">Memory traffic favours absorbed attention even more: it streams 576 bf16 values per cached token once for all 64 heads, while the materialised form writes and reads 20,480 values per token.</p>';
    }

    // ---- weight absorption figure
    const wa = d3.select('#wa-svg');
    function waDraw(c) {
      wa.selectAll('*').remove();
      const L = Math.max(1, c.L);
      const px = d => Math.max(7, Math.min(150, 4 + 3.1 * Math.sqrt(d)));
      let x = 0;
      const items = [];
      const mat = (y, rows, cols, name, dims, color) => {
        const w = px(cols), h = px(rows);
        items.push({ y, x, w, h, name, dims, color });
        x += w + 16;
      };
      const op = (y, s) => { items.push({ y, x, op: s }); x += 26; };
      const row = (y, title, list) => { x = 150; items.push({ y, x: 0, title }); list(); };
      row(60, 'Materialised', () => {
        mat(60, L, 512, 'c<KV>', 'L × 512', 'var(--mem-s)'); op(60, '·'); mat(60, 512, 128, 'W_UK', '512 × 128', 'var(--gemm-s)'); op(60, '='); mat(60, L, 128, 'K', 'L × 128', 'var(--op-s)');
        x += 20; mat(60, 1, 128, 'q_nope', '1 × 128', 'var(--blue)'); op(60, '·'); mat(60, 128, L, 'K^T', '128 × L', 'var(--op-s)'); op(60, '='); mat(60, 1, L, 'scores', '1 × L', 'var(--mm-s)');
      });
      row(230, 'Absorbed', () => {
        mat(230, 1, 128, 'q_nope', '1 × 128', 'var(--blue)'); op(230, '·'); mat(230, 128, 512, 'W_UK', '128 × 512', 'var(--gemm-s)'); op(230, '='); mat(230, 1, 512, 'q′', '1 × 512', 'var(--blue)');
        x += 20; mat(230, 1, 512, 'q′', '1 × 512', 'var(--blue)'); op(230, '·'); mat(230, 512, L, 'c<KV>^T', '512 × L', 'var(--mem-s)'); op(230, '='); mat(230, 1, L, 'scores', '1 × L', 'var(--mm-s)');
      });
      const maxX = d3.max(items, d => (d.w ? d.x + d.w : d.x + 20));
      const sc = Math.min(1, 890 / maxX);
      const g = wa.append('g').attr('transform', 'scale(' + sc + ')');
      items.forEach((d, i) => {
        if (d.title) { g.append('text').attr('x', d.x).attr('y', d.y + 4).attr('class', 'lbl').style('font-size', '14px').text(d.title); return; }
        if (d.op) { g.append('text').attr('x', d.x + 4).attr('y', d.y + 6).attr('class', 'lbl').style('font-size', '18px').text(d.op); return; }
        const e = g.append('g').style('opacity', 0);
        e.append('rect').attr('x', d.x).attr('y', d.y - d.h / 2).attr('width', d.w).attr('height', d.h).attr('rx', 3)
          .style('fill', d.color).style('fill-opacity', 0.28).style('stroke', d.color).style('stroke-width', 1.5);
        e.append('text').attr('x', d.x + d.w / 2).attr('y', d.y + Math.max(d.h / 2, 4) + 15).attr('text-anchor', 'middle').attr('class', 'lbl').style('font-size', '11.5px').text(d.name.replace('<KV>', '_KV'));
        e.append('text').attr('x', d.x + d.w / 2).attr('y', d.y + Math.max(d.h / 2, 4) + 29).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '10.5px').text(d.dims.replace('L', F.int(L)));
        e.transition().delay(dur(i * 90)).duration(dur(350)).style('opacity', 1);
      });
      const matM = L * 512 * 128 + L * 128, absM = 128 * 512 + L * 512;
      $('#wa-text').innerHTML = '<p>Multiply-adds per head for one new query at L = ' + F.int(L) + ': materialised <b>' + F.int(matM) + '</b> (rebuild L keys, then L dot products), absorbed <b>' + F.int(absM) + '</b> (one 128 × 512 product, then L dot products of length 512). That is ' + (matM / absM).toFixed(0) + '× less work, and the result is identical because (q · W<sub>UK</sub>) · c = q · (W<sub>UK</sub> · c).</p>' +
        '<p class="muted small">The same trick moves W<sub>UV</sub> after the attention-weighted sum, so values never need expanding either. The positional part (q<sub>pe</sub> · k<sub>pe</sub>) is computed separately because RoPE’s position-dependent rotation would block the absorption.</p>';
    }
    $('#wa-replay').onclick = () => waDraw(window.KK2_APP.ctx());

    // ---- RoPE / YaRN, with presets for the K2 variants and DeepSeek-V3
    const PRESETS = [
      { id: 'k0905', name: 'K2-0905 · Thinking', theta: 50000, factor: 64, betaFast: 1, betaSlow: 1, maxPos: 262144 },
      { id: 'kinst', name: 'K2-Instruct (July 2025)', theta: 50000, factor: 32, betaFast: 1, betaSlow: 1, maxPos: 131072 },
      { id: 'k25', name: 'K2.5 · K2.6', theta: 50000, factor: 64, betaFast: 32, betaSlow: 1, maxPos: 262144 },
      { id: 'v3', name: 'DeepSeek-V3', theta: 10000, factor: 40, betaFast: 32, betaSlow: 1, maxPos: 163840 },
    ];
    let cfg = PRESETS[0], Y = M.yarn(cfg);
    $('#rp-cfg').innerHTML = PRESETS.map((p, i) => '<button data-i="' + i + '"' + (i === 0 ? ' class="on"' : '') + '>' + p.name + '</button>').join('');
    const region = f => (f.ramp <= 0 ? 'kept' : f.ramp >= 1 ? 'interp' : 'blend');
    const RC = { kept: 'var(--blue)', blend: 'var(--mem-s)', interp: 'var(--accent)' };
    const dials = d3.select('#rp-dials');
    const dg = dials.selectAll('g.dial').data(d3.range(32)).join('g').attr('class', 'dial')
      .attr('transform', j => 'translate(' + (56 + (j % 8) * 112) + ',' + (60 + Math.floor(j / 8) * 100) + ')');
    const R = 33;
    const ring = dg.append('circle').attr('r', R).style('fill', 'var(--bg)').style('stroke-width', 1.5);
    dg.append('line').attr('x1', R - 5).attr('x2', R).style('stroke', 'var(--faint)');
    const hand0 = dg.append('line').style('stroke', 'var(--faint)').style('stroke-width', 1.5).style('stroke-dasharray', '3 3');
    const hand1 = dg.append('line').style('stroke-width', 3).style('stroke-linecap', 'round');
    dg.append('circle').attr('r', 3).style('fill', 'var(--ink)');
    const dlab = dg.append('text').attr('y', R + 14).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '10px');
    dg.on('mousemove', (ev, j) => {
      const f = Y.freqs[j];
      TT.show('<b>pair j = ' + j + '</b> (dims ' + 2 * j + ', ' + (2 * j + 1) + ')<br>θ = ' + f.theta.toExponential(3) + ' rad/token, wavelength ' + F.si(f.wl, '') + 'tokens<br>turns within 4,096 tokens: ' + (4096 / f.wl).toFixed(2) +
        '<br>YaRN θ′ = ' + f.theta2.toExponential(3) + ', wavelength ' + F.si(f.wl2, '') + 'tokens<br>' +
        (region(f) === 'kept' ? 'kept: at least ' + cfg.betaFast + ' full turn' + (cfg.betaFast > 1 ? 's' : '') + ' within 4K tokens' : region(f) === 'interp' ? 'interpolated: θ / ' + cfg.factor : 'blended: ramp ' + f.ramp.toFixed(2)), ev);
    }).on('mouseleave', () => TT.hide());
    const lgd = dials.append('g').attr('transform', 'translate(10,432)');
    // wavelengths
    const WL = d3.select('#rp-wl'), WW = 900, WH = 290, wm = { l: 58, r: 14, t: 14, b: 38 };
    const wxs = d3.scaleBand().domain(d3.range(32)).range([wm.l, WW - wm.r]).padding(0.2);
    const wys = d3.scaleLog().domain([3, 3e7]).range([WH - wm.b, wm.t]);
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (WH - wm.b) + ')').call(d3.axisBottom(wxs).tickValues(d3.range(0, 32, 2)));
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(' + wm.l + ',0)').call(d3.axisLeft(wys).tickValues([10, 100, 1e3, 1e4, 1e5, 1e6, 1e7]).tickFormat(d3.format('~s')));
    WL.append('text').attr('x', (WW + wm.l) / 2).attr('y', WH - 4).attr('text-anchor', 'middle').text('pair index j');
    const wlRefs = WL.append('g');
    const wlOrig = WL.append('g').selectAll('rect').data(d3.range(32)).join('rect').attr('x', j => wxs(j)).attr('width', wxs.bandwidth() / 2).style('fill', 'var(--faint)').style('opacity', 0.6);
    const wlNew = WL.append('g').selectAll('rect').data(d3.range(32)).join('rect').attr('x', j => wxs(j) + wxs.bandwidth() / 2).attr('width', wxs.bandwidth() / 2)
      .on('mousemove', (ev, j) => TT.show('<b>j = ' + j + '</b><br>original wavelength ' + F.si(Y.freqs[j].wl, '') + 'tokens<br>YaRN wavelength ' + F.si(Y.freqs[j].wl2, '') + 'tokens', ev)).on('mouseleave', () => TT.hide());
    const wlCap = WL.append('text').attr('x', WW - wm.r).attr('y', wm.t + 4).attr('text-anchor', 'end');
    function ropeApply(animate) {
      const t = d3.transition().duration(animate ? dur(600) : 0);
      Y = M.yarn(cfg);
      ring.transition(t).style('stroke', j => RC[region(Y.freqs[j])]);
      hand1.style('stroke', j => RC[region(Y.freqs[j])]);
      dlab.text(j => 'j=' + j + ' · λ′ ' + F.si(Y.freqs[j].wl2, '').trim());
      lgd.selectAll('*').remove();
      const nBlend = Y.high - Y.low - 1;
      [['kept', 'pairs 0–' + Y.low + ': frequency unchanged'],
        ['blend', nBlend > 0 ? 'pairs ' + (Y.low + 1) + '–' + (Y.high - 1) + ': blended' : 'no blended pair (β_fast = β_slow)'],
        ['interp', 'pairs ' + Y.high + '–31: slowed ' + cfg.factor + '×']].forEach((d, i) => {
        lgd.append('rect').attr('x', i * 280).attr('y', -9).attr('width', 12).attr('height', 12).attr('rx', 3).style('fill', RC[d[0]]).style('opacity', d[0] === 'blend' && nBlend <= 0 ? 0.3 : 1);
        lgd.append('text').attr('x', i * 280 + 18).attr('y', 1).text(d[1]);
      });
      wlOrig.transition(t).attr('y', j => wys(Y.freqs[j].wl)).attr('height', j => wys(3) - wys(Y.freqs[j].wl));
      wlNew.style('fill', j => RC[region(Y.freqs[j])]).transition(t).attr('y', j => wys(Y.freqs[j].wl2)).attr('height', j => wys(3) - wys(Y.freqs[j].wl2));
      wlRefs.selectAll('*').remove();
      [[C.origCtx, 'pre-training window 4,096'], [cfg.maxPos, 'max position ' + F.int(cfg.maxPos)]].forEach(d => {
        wlRefs.append('line').attr('x1', wm.l).attr('x2', WW - wm.r).attr('y1', wys(d[0])).attr('y2', wys(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4').style('opacity', 0.6);
        halo(wlRefs.append('text').attr('x', wm.l + 6).attr('y', wys(d[0]) - 5).attr('class', 'lbl').style('font-size', '11px').text(d[1]));
      });
      wlCap.text('grey: original · coloured: YaRN (θ = ' + F.int(cfg.theta) + ', factor ' + cfg.factor + ', β_fast ' + cfg.betaFast + ', β_slow ' + cfg.betaSlow + ')');
      const same = cfg.betaFast === cfg.betaSlow;
      $('#rp-narr').innerHTML = '<b>' + cfg.name + ':</b> θ = ' + F.int(cfg.theta) + ', YaRN factor ' + cfg.factor + ' (4,096 × ' + cfg.factor + ' = ' + F.int(4096 * cfg.factor) + ' positions), β_fast = ' + cfg.betaFast + ', β_slow = ' + cfg.betaSlow + '. ' +
        'β counts full turns inside the 4,096-token pre-training window. yarn_find_correction_range turns each β into the pair index where a pair makes exactly that many turns: ' + Y.rawLow.toFixed(3) + (same ? '' : ' for β_fast and ' + Y.rawHigh.toFixed(3) + ' for β_slow') + '. Rounding down and up gives low = ' + Y.low + ', high = ' + Y.high + '. ' +
        (same
          ? 'With β_fast = β_slow = 1 both indices are the same, 19.165: the pair that turns exactly once in 4K tokens. The ramp (j − 19) / (20 − 19) jumps from 0 to 1 between pair 19 and pair 20, so there is no blend: a pair that turns at least once inside the pre-training window keeps its frequency (the model has seen all its angles), and a pair that never completes a turn is slowed ' + cfg.factor + '× so that every position up to ' + F.int(cfg.maxPos) + ' maps onto angles it saw in training. The code adds 0.001 to high when low = high to avoid dividing by zero; that guard would only fire if the correction index were a whole number, which 19.165 is not.'
          : 'Pairs with more than β_fast turns keep their frequency, pairs with fewer than β_slow turns are slowed ' + cfg.factor + '×, and the ' + Math.max(0, nBlend) + ' pairs in between are blended linearly.');
    }
    document.querySelectorAll('#rp-cfg button').forEach(btn => {
      btn.onclick = () => {
        cfg = PRESETS[+btn.dataset.i];
        document.querySelectorAll('#rp-cfg button').forEach(x => x.classList.toggle('on', x === btn));
        ropeApply(true);
        if (rp.p >= cfg.maxPos) rp.p = 0;
        setPos(rp.p);
      };
    });
    const rp = { p: 0, timer: null };
    function setPos(p) {
      rp.p = p;
      const hand = (sel, key) => sel.each(function (j) {
        const a = (p * Y.freqs[j][key]) % (2 * Math.PI);
        d3.select(this).attr('x2', (R - 6) * Math.cos(a)).attr('y2', -(R - 6) * Math.sin(a));
      });
      hand(hand0, 'theta'); hand(hand1, 'theta2');
      $('#rp-posv').textContent = 'p = ' + F.int(p);
      $('#rp-pos').value = p <= 0 ? 0 : Math.round(Math.log(p) / Math.log(cfg.maxPos - 1) * 1000);
    }
    const posFromSlider = v => (v <= 0 ? 0 : Math.round(Math.exp(v / 1000 * Math.log(cfg.maxPos - 1))));
    $('#rp-pos').oninput = e => { stopRope(); const v = +e.target.value; setPos(posFromSlider(v)); $('#rp-pos').value = v; };
    function stopRope() { if (rp.timer) { rp.timer.stop(); rp.timer = null; } $('#rp-play').textContent = '▶ Play'; }
    $('#rp-play').onclick = () => {
      if (rp.timer) { stopRope(); return; }
      $('#rp-play').textContent = '❚❚ Pause';
      rp.timer = d3.timer(() => {
        const sp = +$('#rp-speed').value;
        let p = rp.p + sp;
        if (p >= cfg.maxPos) p = 0;
        setPos(p);
      });
    };
    ropeApply(false);
    setPos(0);

    let entered = false;
    return {
      update(c) { abUpdate(c); waDraw(c); },
      enter() { growBars(); if (!entered) { entered = true; setTimeout(pdPlay, 500); } },
    };
  }

  // =====================================================================================
  // Compute & memory lab
  // =====================================================================================
  function modelCost(c) {
    const parts = {
      dense: K.scale(G.layerCost('dense', c), C.denseLayers),
      moe: K.scale(G.layerCost('moe', c), C.moeLayers),
      head: G.cost.head(c), emb: G.cost.emb(c), fn: G.cost.fn(c),
    };
    return { parts, total: K.sum(Object.values(parts)) };
  }
  const attnCore = c => C.layers * d3.sum(c.variant === 'materialised' ? ['b1', 'b2', 'b3', 'b4', 'b5', 'b6'] : ['sc', 'scale', 'smax', 'opr'], id => G.cost[id](c).flops);

  function buildMemory(root) {
    root.innerHTML = `<div class="lab">
      <h1>Compute &amp; memory</h1>
      <p class="lede">What one forward step costs at the toolbar settings (phase, batch B, context L): weights, KV cache, FLOPs and bytes, from the same per-operation formulas the diagrams use. Numbers are idealized: no parallelism overheads and uniform expert routing. Hardware: H200 (1,979 TFLOPS dense FP8, 989 bf16, 4.8 TB/s, 141 GB).</p>
      <div class="stats" id="mm-stats"></div>
      <div class="row2" style="margin-top:18px">
        <div class="card"><h2>KV cache versus context</h2><p class="sub">Total cache for the current batch B, all 61 layers, bf16. MLA against two conventional layouts with the same depth.</p><svg class="chart" id="mm-kv" viewBox="0 0 560 330"></svg></div>
        <div class="card"><h2>FLOPs per generated token</h2><p class="sub">One decode step for one sequence: weight GEMMs cost the same at any context, attention grows linearly with L.</p><svg class="chart" id="mm-fl" viewBox="0 0 560 330"></svg></div>
      </div>
      <div class="card">
        <h2>How many experts does a step touch?</h2>
        <p class="sub">Each token uses 8 of 384 routed experts per MoE layer. With T tokens in the step, about 384 · (1 − (376/384)<sup>T</sup>) distinct experts are touched, and every touched expert’s 44M weights must be read. Their GEMMs only become compute-bound once an expert gets about 200 rows, which is why K2 is served with large decode batches spread over many GPUs (Moonshot’s SGLang example decodes on 96 H200s with expert parallelism).</p>
        <div class="row2"><svg class="chart" id="mm-ex" viewBox="0 0 560 300"></svg><svg class="chart" id="mm-ai" viewBox="0 0 560 300"></svg></div>
      </div>
      <div class="card">
        <div class="card-h"><div><h2>Cost of one layer, operation by operation</h2><p class="sub" id="mm-tsub"></p></div>
          <div class="seg" id="mm-kind"><button data-v="dense">Dense layer</button><button data-v="moe" class="on">MoE layer</button></div></div>
        <div class="tablewrap"><table class="ops" id="mm-table"></table></div>
      </div>
    </div>`;
    let kind = 'moe';
    document.querySelectorAll('#mm-kind button').forEach(b => {
      b.onclick = () => { kind = b.dataset.v; document.querySelectorAll('#mm-kind button').forEach(x => x.classList.toggle('on', x === b)); table(window.KK2_APP.ctx()); };
    });

    const kv = chart('#mm-kv', 560, 330, { l: 62, r: 16, t: 16, b: 40 });
    const fl = chart('#mm-fl', 560, 330, { l: 62, r: 16, t: 16, b: 40 });
    const ex = chart('#mm-ex', 560, 300, { l: 50, r: 16, t: 26, b: 40 });
    const ai = chart('#mm-ai', 560, 300, { l: 56, r: 16, t: 26, b: 40 });
    axisLabels(kv, 'context length L (tokens, log)', 'KV cache (log)');
    axisLabels(fl, 'context length L (tokens, log)', 'FLOPs per token (log)');
    axisLabels(ex, 'tokens T in the step (log)', 'distinct experts per MoE layer');
    axisLabels(ai, 'tokens T in the step (log)', 'rows per touched expert (log)');
    const LT = [256, 1024, 4096, 16384, 65536, 262144];

    function kvChart(c) {
      const { W, H, m, gx, gy, body } = kv;
      const x = d3.scaleLog().domain([256, C.maxPos]).range([m.l, W - m.r]);
      const series = [['MHA, 64 heads', C.mhaVals, 'var(--comm-s)'], ['GQA, 8 KV heads', C.gqa8Vals, 'var(--route-s)'], ['MLA', C.cacheVals, 'var(--mem-s)']];
      const bytes = (v, L) => c.B * L * v * 2 * C.layers;
      const y = d3.scaleLog().domain([bytes(C.cacheVals, 256) * 0.5, Math.max(bytes(C.mhaVals, C.maxPos) * 2, 4e12)]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues(LT).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
      body.selectAll('*').remove();
      [[HW.mem, 'one H200 (141 GB)'], [16 * HW.mem, '16 × H200 (2.26 TB)']].forEach(d => {
        if (d[0] < y.domain()[0] || d[0] > y.domain()[1]) return;
        body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(d[0])).attr('y2', y(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.5);
        body.append('text').attr('x', W - m.r).attr('y', y(d[0]) - 4).attr('text-anchor', 'end').style('font-size', '10.5px').text(d[1]);
      });
      const Ls = logspace(256, C.maxPos, 40);
      series.forEach(([name, v, col], k) => {
        body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(bytes(v, L)))(Ls)).style('fill', 'none').style('stroke', col).style('stroke-width', 2.5);
        body.append('text').attr('x', x(320)).attr('y', y(bytes(v, 320)) - 7).attr('class', 'lbl').style('font-size', '11px').style('fill', col).text(name);
        const Lc = Math.max(256, c.L);
        body.append('circle').attr('cx', x(Lc)).attr('cy', y(bytes(v, Lc))).attr('r', 4.5).style('fill', col);
        if (k === 2) body.append('text').attr('x', Math.min(x(Lc) + 8, W - 70)).attr('y', y(bytes(v, Lc)) + 14).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(bytes(v, c.L), 'B'));
      });
      body.append('line').attr('x1', x(Math.max(256, c.L))).attr('x2', x(Math.max(256, c.L))).attr('y1', m.t).attr('y2', H - m.b).style('stroke', 'var(--blue)').style('opacity', 0.5);
    }
    function flChart(c) {
      const { W, H, m, gx, gy, body } = fl;
      const x = d3.scaleLog().domain([64, C.maxPos]).range([m.l, W - m.r]);
      const Ls = logspace(64, C.maxPos, 40);
      const one = L => ctxOf(1, 1, L, 'absorbed');
      const tot = L => modelCost(one(L)).total.flops, att = L => attnCore(one(L));
      const y = d3.scaleLog().domain([att(64) * 0.6, tot(C.maxPos) * 1.5]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues([64, 256, 1024, 4096, 16384, 65536, 262144]).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, '')));
      body.selectAll('*').remove();
      const area = d3.area().x(L => x(L)).y0(L => y(tot(L) - att(L))).y1(L => y(tot(L)));
      body.append('path').attr('d', area(Ls)).style('fill', 'var(--mm-s)').style('opacity', 0.25);
      body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(tot(L) - att(L)))(Ls)).style('fill', 'none').style('stroke', 'var(--gemm-s)').style('stroke-width', 2.5);
      body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(att(L)))(Ls)).style('fill', 'none').style('stroke', 'var(--mm-s)').style('stroke-width', 2.5).style('stroke-dasharray', '6 4');
      body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(tot(L)))(Ls)).style('fill', 'none').style('stroke', 'var(--ink)').style('stroke-width', 2);
      // crossover
      let lo = 64, hi = C.maxPos;
      for (let k = 0; k < 40; k++) { const mid = Math.sqrt(lo * hi); if (att(mid) < tot(mid) - att(mid)) lo = mid; else hi = mid; }
      body.append('line').attr('x1', x(hi)).attr('x2', x(hi)).attr('y1', m.t).attr('y2', H - m.b).style('stroke', 'var(--mm-s)').style('stroke-dasharray', '3 3');
      body.append('text').attr('x', x(hi) + 5).attr('y', H - m.b - 8).style('font-size', '10.5px').text('attention = weights at L ≈ ' + F.si(hi, '').trim());
      body.append('text').attr('x', x(70)).attr('y', y(tot(64) - att(64)) - 8).attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--gemm-s)').text('weight GEMMs ≈ 2 × ' + (P.activeCompute / 1e9).toFixed(1) + 'B params');
      body.append('text').attr('x', x(70)).attr('y', y(att(64)) - 8).attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--mm-s)').text('attention core (absorbed MLA, 64 heads)');
      const Lc = Math.max(64, c.L);
      body.append('circle').attr('cx', x(Lc)).attr('cy', y(tot(Lc))).attr('r', 5).style('fill', 'var(--ink)');
      body.append('text').attr('x', Math.min(x(Lc) + 8, W - 120)).attr('y', y(tot(Lc)) - 8).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(tot(Lc), 'FLOP'));
    }
    function expertCharts(c) {
      const Tc = Math.max(1, c.T);
      const Ts = d3.range(0, 61).map(i => Math.pow(2, i / 60 * 17));
      {
        const { W, H, m, gx, gy, body } = ex;
        const x = d3.scaleLog().domain([1, Math.pow(2, 17)]).range([m.l, W - m.r]);
        const y = d3.scaleLinear().domain([0, C.experts]).range([H - m.b, m.t]);
        gx.call(d3.axisBottom(x).tickValues([1, 8, 64, 512, 4096, 32768]).tickFormat(d3.format('~s')));
        gy.call(d3.axisLeft(y).tickValues([0, 96, 192, 288, 384]));
        body.selectAll('*').remove();
        body.append('path').attr('d', d3.line().x(T => x(T)).y(T => y(K.uniqExperts(T)))(Ts)).style('fill', 'none').style('stroke', 'var(--route-s)').style('stroke-width', 2.5);
        const u = K.uniqExperts(Tc);
        body.append('circle').attr('cx', x(Math.min(Tc, Math.pow(2, 17)))).attr('cy', y(u)).attr('r', 5).style('fill', 'var(--accent)');
        body.append('text').attr('x', m.l + 8).attr('y', m.t - 8).attr('class', 'lbl').style('font-size', '11.5px')
          .text('T = ' + F.int(Tc) + ': ' + u.toFixed(1) + ' experts → ' + F.si(u * P.expert, 'B') + ' of expert weights per layer');
      }
      {
        const { W, H, m, gx, gy, body } = ai;
        const x = d3.scaleLog().domain([1, Math.pow(2, 17)]).range([m.l, W - m.r]);
        const rows = T => T * C.topk / K.uniqExperts(T);
        const y = d3.scaleLog().domain([1, rows(Math.pow(2, 17)) * 1.5]).range([H - m.b, m.t]);
        gx.call(d3.axisBottom(x).tickValues([1, 8, 64, 512, 4096, 32768]).tickFormat(d3.format('~s')));
        gy.call(d3.axisLeft(y).tickValues(logTicks(1, y.domain()[1])).tickFormat(d3.format('~s')));
        body.selectAll('*').remove();
        const need = HW.ridgeFp8 / 2;
        body.append('rect').attr('x', m.l).attr('width', W - m.r - m.l).attr('y', m.t).attr('height', y(need) - m.t).style('fill', 'var(--mm-s)').style('opacity', 0.1);
        body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(need)).attr('y2', y(need)).style('stroke', 'var(--mm-s)').style('stroke-dasharray', '5 4');
        body.append('text').attr('x', W - m.r).attr('y', y(need) - 5).attr('text-anchor', 'end').style('font-size', '10.5px').text('≈ ' + Math.round(need) + ' rows: compute-bound on an H200 (FP8)');
        body.append('path').attr('d', d3.line().x(T => x(T)).y(T => y(rows(T)))(Ts)).style('fill', 'none').style('stroke', 'var(--gemm-s)').style('stroke-width', 2.5);
        body.append('circle').attr('cx', x(Math.min(Tc, Math.pow(2, 17)))).attr('cy', y(rows(Math.min(Tc, Math.pow(2, 17))))).attr('r', 5).style('fill', 'var(--accent)');
        body.append('text').attr('x', m.l + 8).attr('y', m.t - 8).attr('class', 'lbl').style('font-size', '11.5px')
          .text('T = ' + F.int(Tc) + ': ' + rows(Tc).toFixed(1) + ' rows per expert → ' + (2 * rows(Tc)).toFixed(0) + ' FLOP per weight byte');
      }
    }
    function stats(c) {
      const kvBytes = c.B * c.L * C.cacheBytesTok;
      const one = ctxOf(1, 1, c.L, 'absorbed');
      const perTok = modelCost(one).total.flops, attTok = attnCore(one);
      const dec = modelCost(ctxOf(c.B, 1, c.L, 'absorbed')).total;
      const pre = modelCost(ctxOf(c.B, c.L, c.L, 'materialised')).total;
      $('#mm-stats').innerHTML =
        tile(F.si(P.bytes, 'B'), 'weights of the FP8 checkpoint', 'FP8 matrices + fp32 block scales + bf16 embedding, head, norms and routers; no MTP module. K2-Thinking with INT4 experts: ' + F.si(P.int4Bytes, 'B') + '.') +
        tile(F.si(kvBytes, 'B'), 'KV cache now', 'B × L = ' + F.int(c.B * c.L) + ' tokens × 70.3 kB · ' + (kvBytes / HW.mem * 100).toPrecision(2) + '% of one 141 GB H200') +
        tile(F.si(perTok, 'FLOP'), 'per generated token at L = ' + F.int(c.L), F.si(perTok - attTok, 'FLOP') + ' weight GEMMs + ' + F.si(attTok, 'FLOP') + ' attention') +
        tile(F.si(dec.w, 'B'), 'weights read per decode step', 'for B = ' + F.int(c.B) + ': attention + dense FFN + head + ' + K.uniqExperts(c.B).toFixed(1) + ' experts per MoE layer · ' + (dec.flops / (dec.w + dec.a)).toFixed(1) + ' FLOP/B') +
        tile(F.si(pre.flops, 'FLOP'), 'to prefill B × L tokens', F.si(pre.flops / (c.B * c.L), 'FLOP') + ' per prompt token (materialised attention, causal)') +
        tile(F.time(Math.max(dec.flops / HW.fp8, (dec.w + dec.a) / HW.hbm) / 16), 'decode step, 16 × H200 lower bound', 'the smallest recommended FP8 deployment; weights and FLOPs split evenly at peak bandwidth, real systems add communication');
    }
    function table(c) {
      const ids = G.layerOps(kind, c.variant);
      const rows = ids.map(id => ({ id, inf: G.info[id], k: G.cost[id](c) })).filter(r => r.k.flops || r.k.w || r.k.a);
      const tot = K.sum(rows.map(r => r.k));
      const maxF = d3.max(rows, r => r.k.flops) || 1;
      $('#mm-tsub').innerHTML = (kind === 'dense' ? 'Dense layer (× 1, layer 0)' : 'MoE layer (× 60)') + ', ' + (c.mode === 'prefill' ? 'prefill of B = ' + F.int(c.B) + ' × ' + F.int(c.L) + ' tokens' : 'one decode step, B = ' + F.int(c.B) + ', L = ' + F.int(c.L)) +
        ', ' + c.variant + ' attention. Times are roofline lower bounds on one H200.';
      let h = '<tr><th>operation</th><th class="num">FLOPs</th><th>share</th><th class="num">weights</th><th class="num">activations</th><th class="num">FLOP/B</th><th>bound</th><th class="num">≥ time</th></tr>';
      rows.forEach(r => {
        const b = r.k.w + r.k.a, peak = r.inf.prec === 'fp8' ? HW.fp8 : HW.bf16;
        const tc = r.k.flops / peak, tm = b / HW.hbm;
        h += '<tr><td>' + r.inf.title + '</td><td class="num">' + F.si(r.k.flops, '') + '</td><td class="barc"><i style="width:' + (r.k.flops / maxF * 100) + '%"></i></td><td class="num">' + F.si(r.k.w, 'B') + '</td><td class="num">' + F.si(r.k.a, 'B') + '</td><td class="num">' + (b ? (r.k.flops / b).toFixed(1) : '–') + '</td><td class="' + (!b ? 'muted">fused' : tm >= tc ? 'bound-m">memory' : 'bound-c">compute') + '</td><td class="num">' + F.time(Math.max(tc, tm)) + '</td></tr>';
      });
      const tb = tot.w + tot.a;
      h += '<tr class="tot"><td>Layer total</td><td class="num">' + F.si(tot.flops, '') + '</td><td></td><td class="num">' + F.si(tot.w, 'B') + '</td><td class="num">' + F.si(tot.a, 'B') + '</td><td class="num">' + (tot.flops / tb).toFixed(1) + '</td><td></td><td class="num">' +
        F.time(d3.sum(rows, r => Math.max(r.k.flops / (r.inf.prec === 'fp8' ? HW.fp8 : HW.bf16), (r.k.w + r.k.a) / HW.hbm))) + '</td></tr>';
      $('#mm-table').innerHTML = h;
    }
    return { update(c) { stats(c); kvChart(c); flChart(c); expertCharts(c); table(c); } };
  }

  // =====================================================================================
  // Parameters lab
  // =====================================================================================
  function buildParams(root) {
    root.innerHTML = `<div class="lab">
      <h1>Where the 1.03T parameters live</h1>
      <p class="lede">Each rectangle’s area is a share of the parameters. Switch to <b>Used per token</b> to see what a single token touches: all of attention, the dense layer 0, the shared experts and the head, but only 8 of the 384 routed experts in each MoE layer.</p>
      <div class="card">
        <div class="card-h">
          <div class="seg" id="pa-mode"><button data-v="stored" class="on">Stored</button><button data-v="active">Used per token</button></div>
          <label class="chk"><input type="checkbox" id="pa-vis"> add the Kimi-K2.5 vision encoder</label>
        </div>
        <div id="pa-scale" style="margin:14px 0 10px"></div>
        <svg class="chart" id="pa-tree" viewBox="0 0 1100 580"></svg>
        <div class="legend-grid" id="pa-legend" style="margin-top:10px"></div>
      </div>
      <div class="card"><h2>Parameter budget</h2><p class="sub">Exact counts from the checkpoint shapes (config.json and safetensors headers of Kimi-K2-Instruct-0905). The total, 1,026,408,232,448, equals the Hugging Face parameter count minus 3,416 unused rotary_emb.inv_freq values. “Used per token” counts the embedding row lookup as used: 32.86B. Moonshot quotes 1.04T total and 32.6B activated; the Guide tab discusses the gap. There is no Multi-Token Prediction module in any K2 checkpoint.</p><div class="tablewrap"><table class="ops" id="pa-table"></table></div></div>
    </div>`;
    const COL = { attn: 'var(--gemm-s)', dffn: 'var(--mm-s)', routed: 'var(--route-s)', shared: 'var(--mem-s)', router: 'var(--op-s)', io: 'var(--stack-s)', norm: 'var(--faint)', vis: 'var(--comm-s)' };
    const NAMES = { attn: 'MLA attention weights', dffn: 'dense FFN', routed: 'routed experts', shared: 'shared experts', router: 'routers', io: 'embedding and LM head', norm: 'norms', vis: 'K2.5 vision encoder + projector' };
    const attnLeaves = (n, pre) => [['W<sub>DQ</sub>', 'W_DQ', P.wq_a], ['W<sub>UQ</sub>', 'W_UQ', P.wq_b], ['W<sub>DKV</sub> ∥ W<sub>KR</sub>', 'W_DKV‖W_KR', P.wkv_a], ['W<sub>UKV</sub>', 'W_UKV', P.wkv_b], ['W<sub>O</sub>', 'W_O', P.wo]]
      .map(([h, t, v]) => ({ id: pre + t, name: t + ' × ' + n, html: h + ' × ' + n, type: 'attn', stored: v * n, active: v * n }));
    function data(vis) {
      const ch = [
        { id: 'io', name: 'Embedding & LM head', children: [
          { id: 'emb', name: 'Embedding', type: 'io', stored: P.embed, active: P.embed },
          { id: 'head', name: 'LM head', type: 'io', stored: P.head, active: P.head }] },
        { id: 'dense', name: 'Dense layer 0', children: attnLeaves(1, 'd').concat([
          { id: 'dffn', name: 'Dense FFN × 1', type: 'dffn', stored: C.denseLayers * P.denseFfn, active: C.denseLayers * P.denseFfn }]) },
        { id: 'moe', name: 'MoE layers 1–60', children: attnLeaves(60, 'm').concat([
          { id: 'routed', name: 'Routed experts 384 × 60', type: 'routed', stored: C.moeLayers * P.routed, active: C.moeLayers * C.topk * P.expert },
          { id: 'shared', name: 'Shared experts × 60', type: 'shared', stored: C.moeLayers * P.expert, active: C.moeLayers * P.expert },
          { id: 'router', name: 'Routers × 60', type: 'router', stored: C.moeLayers * P.gate, active: C.moeLayers * P.gate }]) },
        { id: 'norms', name: 'Norms', children: [{ id: 'norm', name: 'RMSNorm gains (all)', type: 'norm', stored: C.layers * (P.attnNorms + P.layerNorms) + P.finalNorm, active: C.layers * (P.attnNorms + P.layerNorms) + P.finalNorm }] },
      ];
      if (vis) ch.push({ id: 'vis', name: 'K2.5 vision', children: [
        { id: 'vit', name: 'MoonViT-3D encoder', type: 'vis', stored: P.vit, active: P.vit },
        { id: 'proj', name: 'patch-merger projector', type: 'vis', stored: P.projector, active: P.projector }] });
      return { id: 'root', name: 'Kimi K2', children: ch };
    }
    let mode = 'stored', vis = false;
    const TW = 1100, TH = 580;
    const svg = d3.select('#pa-tree');
    const gParents = svg.append('g'), gLeaves = svg.append('g');
    function layout() {
      const root = d3.hierarchy(data(vis)).sum(d => (d.children ? 0 : d[mode])).sort((a, b) => b.value - a.value);
      d3.treemap().size([TW, TH]).paddingOuter(3).paddingTop(d => (d.depth === 1 ? 20 : 3)).paddingInner(2).round(true)(root);
      return root;
    }
    function render() {
      const root = layout(), total = root.value;
      const t = d3.transition().duration(dur(900)).ease(d3.easeCubicInOut);
      const par = gParents.selectAll('g').data(root.children, d => d.data.id);
      const pe = par.enter().append('g');
      pe.append('rect').attr('rx', 6).style('fill', 'var(--bg2)').style('stroke', 'var(--line)');
      pe.append('text').attr('class', 'lbl').style('font-size', '12px');
      par.exit().transition(t).style('opacity', 0).remove();
      const pall = pe.merge(par);
      pall.select('rect').transition(t).attr('x', d => d.x0).attr('y', d => d.y0).attr('width', d => Math.max(0, d.x1 - d.x0)).attr('height', d => Math.max(0, d.y1 - d.y0));
      pall.select('text').transition(t).attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 14)
        .text(d => (d.x1 - d.x0 > 120 ? d.data.name + ' · ' + F.si(d.value, '') + ' (' + (d.value / total * 100).toFixed(1) + '%)' : (d.x1 - d.x0 > 40 ? F.si(d.value, '').trim() : '')));
      const leaves = gLeaves.selectAll('g').data(root.leaves(), d => d.data.id);
      const le = leaves.enter().append('g').style('cursor', 'default');
      le.append('rect').attr('rx', 4).style('stroke', 'var(--panel)').style('stroke-width', 1)
        .attr('x', d => d.x0).attr('y', d => d.y0).attr('width', 0).attr('height', 0);
      le.append('text').attr('class', 'n lbl').style('font-size', '11.5px');
      le.append('text').attr('class', 'v mono').style('font-size', '10.5px');
      le.on('mousemove', (ev, d) => TT.show('<b>' + (d.data.html || d.data.name) + '</b><br>stored ' + F.int(d.data.stored) + '<br>used per token ' + F.int(d.data.active) + '<br>' + (d.value / total * 100).toFixed(2) + '% of the ' + (mode === 'stored' ? 'stored' : 'used') + ' total', ev))
        .on('mouseleave', () => TT.hide());
      leaves.exit().transition(t).style('opacity', 0).remove();
      const all = le.merge(leaves);
      all.select('rect').style('fill', d => COL[d.data.type]).style('fill-opacity', 0.78)
        .transition(t).attr('x', d => d.x0).attr('y', d => d.y0).attr('width', d => Math.max(0, d.x1 - d.x0)).attr('height', d => Math.max(0, d.y1 - d.y0));
      const show = d => d.x1 - d.x0 > 74 && d.y1 - d.y0 > 34;
      all.select('text.n').transition(t).attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 16).text(d => (show(d) ? d.data.name : ''));
      all.select('text.v').transition(t).attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 30).text(d => (show(d) ? F.si(d.value, '') + '· ' + (d.value / total * 100).toFixed(1) + '%' : ''));
      // scale bars
      const leavesAll = data(vis).children.flatMap(c => c.children);
      const st = d3.sum(leavesAll, d => d.stored), ac = d3.sum(leavesAll, d => d.active);
      $('#pa-scale').innerHTML = '<div class="small" style="display:grid;grid-template-columns:150px 1fr;gap:6px 10px;align-items:center">' +
        '<span>stored <b class="mono">' + F.si(st, '') + '</b></span><div style="height:14px;border-radius:7px;background:var(--stack-s);opacity:.7"></div>' +
        '<span>used per token <b class="mono">' + F.si(ac, '') + '</b></span><div style="height:14px;border-radius:7px;width:' + (ac / st * 100).toFixed(2) + '%;background:var(--accent)"></div></div>' +
        '<p class="small muted">Bars are to scale: a token touches ' + (ac / st * 100).toFixed(1) + '% of the weights' + (vis ? ' (vision counted as used, as for an image prompt)' : '') + '. The treemap below always fills the box, showing the ' + (mode === 'stored' ? 'stored' : 'used') + ' total.</p>';
      // table
      let h = '<tr><th>block</th><th class="num">stored</th><th class="num">% stored</th><th class="num">used per token</th><th class="num">% used</th></tr>';
      leavesAll.forEach(d => {
        h += '<tr><td>' + (d.html || d.name) + '</td><td class="num">' + F.int(d.stored) + '</td><td class="num">' + (d.stored / st * 100).toFixed(2) + '%</td><td class="num">' + F.int(d.active) + '</td><td class="num">' + (d.active / ac * 100).toFixed(2) + '%</td></tr>';
      });
      h += '<tr class="tot"><td>Total' + (vis ? ' incl. K2.5 vision' : '') + '</td><td class="num">' + F.int(st) + '</td><td class="num">100%</td><td class="num">' + F.int(ac) + '</td><td class="num">100%</td></tr>';
      $('#pa-table').innerHTML = h;
    }
    $('#pa-legend').innerHTML = Object.keys(COL).map(k => '<div class="row"><span class="sw" style="background:' + COL[k] + ';border-color:' + COL[k] + ';opacity:.8"></span>' + NAMES[k] + '</div>').join('');
    document.querySelectorAll('#pa-mode button').forEach(b => {
      b.onclick = () => { mode = b.dataset.v; document.querySelectorAll('#pa-mode button').forEach(x => x.classList.toggle('on', x === b)); render(); };
    });
    $('#pa-vis').onchange = e => { vis = e.target.checked; render(); };
    render();
    return {};
  }

  window.KK2_LABS = {
    router: lazy('router', buildRouter),
    design: lazy('design', buildDesign),
    attention: lazy('attention', buildAttention),
    memory: lazy('memory', buildMemory),
    params: lazy('params', buildParams),
  };
})();
