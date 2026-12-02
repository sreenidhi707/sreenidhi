/* GLM-5.3 inference explorer: interactive labs (router, sparse attention, attention, compute & memory, parameters). */
(function () {
  'use strict';
  const M = window.GLM53, G = window.GLM53_GRAPH, C = M.C, P = M.P, F = M.fmt, K = M.cost, HW = M.HW;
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
  const ctxOf = (B, S, L, variant, idx) => ({ B, S, L, T: B * S, K: Math.min(C.idxTopk, L), mode: S === 1 ? 'decode' : 'prefill', variant: variant || 'absorbed', idx: idx || 'full' });
  const tile = (v, k, d) => '<div class="stat"><div class="v">' + v + '</div><div class="k">' + k + '</div>' + (d ? '<div class="d">' + d + '</div>' : '') + '</div>';
  const logspace = (a, b, n) => d3.range(0, n + 1).map(i => Math.exp(Math.log(a) + i / n * (Math.log(b) - Math.log(a))));
  const TICKL = [256, 4096, 65536, 1048576];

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
  // per-token (decode, B = 1) FLOPs of the whole model under three attention designs
  const IDX_GEMMS = ['iq', 'ik', 'iw', 'ikn', 'irq', 'irk'];
  function perToken(L) {
    const c = ctxOf(1, 1, L);
    const total = G.modelCost(c).total.flops;
    const core = G.coreFlops(c), idx = G.indexerFlops(c);
    const idxFixed = d3.sum(IDX_GEMMS, id => G.cost[id](c).flops);
    const weights = total - C.layers * core - C.fullLayers * idx;
    const coreDense = L * C.heads * (2 * C.cacheVals + 2 * C.kvRank + 7);
    return {
      weights, attn: C.layers * core, idx: C.fullLayers * idx, glm: total,
      every: total + C.sharedLayers * (idx + idxFixed),
      dense: weights - C.fullLayers * idxFixed + C.layers * coreDense,
    };
  }

  // =====================================================================================
  // Router lab
  // =====================================================================================
  function buildRouter(root) {
    root.innerHTML = `<div class="lab">
      <h1>Router lab</h1>
      <p class="lede">How one MoE layer picks 8 of its 256 experts for a token, and how a frozen bias keeps the experts evenly loaded. The affinities are simulated (random scores plus a few popular experts), but every step follows the router in the Hugging Face implementation.</p>
      <div class="card">
        <div class="card-h">
          <div><h2>Route one token</h2><p class="sub">256 experts, one cell each. GLM-5.3 has no expert groups: the top-8 is taken over all of them. The colour of a cell is the score used at the current step (viridis: dark = low, yellow = high). Hover a cell for its numbers.</p></div>
          <div class="btns"><button class="btn" id="rl-new">New token</button><button class="btn" id="rl-prev" title="Previous step">◀</button><button class="btn primary" id="rl-play">▶ Play</button><button class="btn" id="rl-next" title="Next step">▶|</button></div>
        </div>
        <div class="narr" id="rl-narr"></div>
        <svg class="chart" id="rl-grid" viewBox="0 0 900 310"></svg>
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
        <p class="sub">Route T simulated tokens and count how many land on each expert (n<sub>i</sub>). Without the bias, popular experts are overloaded and others sit idle. The bias used here was learned with the update rule this routing method uses in training, e<sub>i</sub> ← e<sub>i</sub> − γ · sign(load<sub>i</sub> − mean load), on separate simulated tokens; the mixing weights still come from the unbiased scores.</p>
        <div class="inline-ctl">
          <label>tokens T <input type="range" id="lb-T" min="6" max="14" step="1" value="11"></label><span class="pill" id="lb-Tv"></span>
          <label class="chk"><input type="checkbox" id="lb-bias" checked> with bias e</label>
        </div>
        <svg class="chart" id="lb-hist" viewBox="0 0 900 270"></svg>
        <div class="stats" id="lb-stats"></div>
      </div>
    </div>`;

    const NE = C.experts, TK = C.topk;
    const st = { skew: 0.7, seed: 1, stage: 0, playing: false, timer: null, useBias: true, lbBias: true, lbExp: 11 };
    const sig = x => 1 / (1 + Math.exp(-x));
    function scoresFrom(r) {
      const lg = new Float64Array(NE), s = new Float64Array(NE);
      for (let i = 0; i < NE; i++) { lg[i] = st.pop[i] + M.gauss(r) - 1; s[i] = sig(lg[i]); }
      return { lg, s };
    }
    function routeTok(s, e) {
      const sb = new Float64Array(NE);
      for (let i = 0; i < NE; i++) sb[i] = s[i] + (e ? e[i] : 0);
      const idx = d3.range(NE).sort((a, b) => sb[b] - sb[a]).slice(0, TK);
      const raw = idx.map(i => s[i]), sum = d3.sum(raw), norm = raw.map(v => v / sum);
      return { sb, idx, raw, sum, norm, w: norm.map(v => v * C.routeScale) };
    }
    function learnBias() {
      const r = M.mulberry32(99), toks = [];
      for (let t = 0; t < 256; t++) toks.push(scoresFrom(r).s);
      const e = new Float64Array(NE), mean = toks.length * TK / NE;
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
      const o = scoresFrom(r);
      st.lg = o.lg; st.s = o.s;
      st.res = routeTok(o.s, st.useBias ? st.e : null);
    }

    const cw = 26, chh = 22, x0 = 2, y0 = 34;
    const cx = i => x0 + (i % 32) * 28, cy = i => y0 + Math.floor(i / 32) * 25;
    const svg = d3.select('#rl-grid');
    svg.append('text').attr('x', x0).attr('y', 20).text('expert 0 → 255, 32 per row');
    const gCells = svg.append('g'), gLines = svg.append('g'), gTop = svg.append('g');
    const cells = gCells.selectAll('rect').data(d3.range(NE)).join('rect')
      .attr('x', cx).attr('y', cy).attr('width', cw).attr('height', chh).attr('rx', 3).style('fill', 'var(--bg2)')
      .on('mousemove', (ev, i) => {
        const R = st.res, k = R.idx.indexOf(i);
        TT.show('<b>expert ' + i + '</b><br>logit ' + st.lg[i].toFixed(3) + ' · s = σ(logit) ' + st.s[i].toFixed(3) +
          '<br>bias e ' + (st.useBias ? (st.e[i] >= 0 ? '+' : '') + st.e[i].toFixed(3) : 'off') + ' · s<sub>b</sub> ' + R.sb[i].toFixed(3) +
          (k >= 0 ? '<br><b style="color:var(--accent)">selected #' + (k + 1) + '</b>, weight ' + R.w[k].toFixed(3) : ''), ev);
      }).on('mouseleave', () => TT.hide());
    const ranks = gTop.selectAll('text').data(d3.range(TK)).join('text')
      .attr('text-anchor', 'middle').style('font', '700 11px var(--mono)').style('fill', '#fff').style('pointer-events', 'none');

    const W = 440, H = 240, m = { l: 40, r: 10, t: 22, b: 36 };
    const wsvg = d3.select('#rl-w');
    const wx = d3.scaleBand().domain(d3.range(TK)).range([m.l, W - m.r]).padding(0.25);
    const wy = d3.scaleLinear().range([H - m.b, m.t]);
    const wAxis = wsvg.append('g').attr('class', 'axis').attr('transform', 'translate(' + m.l + ',0)');
    const wBars = wsvg.append('g').selectAll('rect').data(d3.range(TK)).join('rect').attr('x', k => wx(k)).attr('width', wx.bandwidth()).attr('rx', 3)
      .attr('y', H - m.b).attr('height', 0).style('fill', 'var(--accent)');
    const wVal = wsvg.append('g').selectAll('text').data(d3.range(TK)).join('text').attr('x', k => wx(k) + wx.bandwidth() / 2).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '10px');
    const wLab = wsvg.append('g').selectAll('text').data(d3.range(TK)).join('text').attr('x', k => wx(k) + wx.bandwidth() / 2).attr('y', H - m.b + 15).attr('text-anchor', 'middle').attr('class', 'mono');
    const wCap = wsvg.append('text').attr('x', m.l).attr('y', 12).attr('class', 'lbl');
    function setWeights(vals, caption, t) {
      wy.domain([0, Math.max(1, d3.max(st.res.raw))]);
      wAxis.call(d3.axisLeft(wy).ticks(5));
      wBars.transition(t).attr('y', k => wy(vals ? vals[k] : 0)).attr('height', k => wy(0) - wy(vals ? vals[k] : 0));
      wVal.transition(t).attr('y', k => wy(vals ? vals[k] : 0) - 4).text(k => (vals ? vals[k].toFixed(3) : ''));
      wLab.text(k => (vals ? '#' + st.res.idx[k] : ''));
      wCap.text(caption);
    }

    const TOTAL = 6;
    function render(animate) {
      const R = st.res, sg = st.stage;
      const t = d3.transition().duration(animate ? dur(650) : 0);
      const vals = sg === 0 ? st.lg : sg === 1 ? st.s : R.sb;
      const col = d3.scaleSequential(d3.interpolateViridis).domain(d3.extent(vals));
      const sel = new Map(R.idx.map((i, k) => [i, k]));
      cells.style('stroke', i => (sg >= 3 && sel.has(i) ? 'var(--accent)' : 'none')).style('stroke-width', 3);
      cells.transition(t).style('fill', i => col(vals[i])).style('opacity', i => (sg >= 3 && !sel.has(i) ? 0.4 : 1));
      ranks.attr('x', k => cx(R.idx[k]) + cw / 2).attr('y', k => cy(R.idx[k]) + chh / 2 + 4).text(k => (sg >= 3 ? k + 1 : ''));
      gLines.selectAll('*').remove();
      if (sg >= 5) {
        const tx = 430, ty = 284;
        R.idx.forEach((i, k) => {
          const x1 = cx(i) + cw / 2, y1 = cy(i) + chh;
          const p = gLines.append('path').attr('d', 'M' + tx + ',' + (ty - 12) + ' C' + tx + ',' + (ty - 44) + ' ' + x1 + ',' + (y1 + 36) + ' ' + x1 + ',' + y1)
            .style('fill', 'none').style('stroke', 'var(--accent)').style('stroke-width', 1 + 3 * R.w[k]).style('opacity', 0.85);
          const len = p.node().getTotalLength();
          p.attr('stroke-dasharray', len).attr('stroke-dashoffset', len).transition().delay(dur(k * 70)).duration(dur(700)).attr('stroke-dashoffset', 0);
        });
        gLines.append('path').attr('d', 'M' + (tx + 13) + ',' + ty + ' L760,' + ty).style('stroke', 'var(--mem-s)').style('stroke-width', 3).style('fill', 'none');
        gLines.append('circle').attr('cx', tx).attr('cy', ty).attr('r', 13).style('fill', 'var(--accent)');
        gLines.append('text').attr('x', tx - 20).attr('y', ty + 4).attr('text-anchor', 'end').attr('class', 'lbl').text('token x [6144]');
        gLines.append('rect').attr('x', 760).attr('y', ty - 14).attr('width', 136).attr('height', 28).attr('rx', 6).style('fill', 'var(--mem-f)').style('stroke', 'var(--mem-s)');
        gLines.append('text').attr('x', 828).attr('y', ty + 4).attr('text-anchor', 'middle').attr('class', 'lbl').text('shared expert · 1.0');
      }
      const tw = d3.transition().duration(animate ? dur(700) : 0);
      if (sg < 3) setWeights(null, 'chosen at step 4', tw);
      else if (sg === 3) setWeights(R.raw, 'raw sigmoid scores s (sum ' + R.sum.toFixed(3) + ')', tw);
      else {
        setWeights(R.raw, 'raw sigmoid scores s (sum ' + R.sum.toFixed(3) + ')', d3.transition().duration(0));
        if (animate && !reduce && sg === 4) {
          setTimeout(() => { if (st.stage >= 4) setWeights(R.norm, '÷ sum → normalized (sum 1)', d3.transition().duration(700)); }, 700);
          setTimeout(() => { if (st.stage >= 4) setWeights(R.w, '× 2.5 → final weights (sum 2.5)', d3.transition().duration(700)); }, 1700);
        } else setWeights(R.w, '× 2.5 → final weights (sum 2.5)', d3.transition().duration(0));
      }
      $('#rl-narr').innerHTML = '<b class="stepn">' + (sg + 1) + ' / ' + TOTAL + '</b>' + narration(sg);
      $('#rl-math').innerHTML = mathFor(sg);
    }
    function narration(sg) {
      const R = st.res, e = st.e;
      switch (sg) {
        case 0: return '<b>Logits.</b> The router matmul gives one logit per expert: logits = h · W<sub>g</sub> → [256]. Bright cells are experts this token has a high affinity for.';
        case 1: return '<b>Sigmoid.</b> s = σ(logits) lies in (0, 1). Unlike a softmax, each expert’s affinity is independent of the others. These raw scores will become the mixing weights.';
        case 2: return st.useBias
          ? '<b>Add the bias.</b> s<sub>b</sub> = s + e. The bias was learned to push traffic away from popular experts (here it ranges from ' + d3.min(e).toFixed(3) + ' to +' + d3.max(e).toFixed(3) + '). It changes the ranking but never the weights.'
          : '<b>Bias switched off.</b> s<sub>b</sub> = s, so popular experts win more often. Turn the bias back on below to compare.';
        case 3: return '<b>Top-8.</b> The 8 highest s<sub>b</sub> among all 256 experts: ' + R.idx.join(', ') + ' (numbered by rank). There is no group stage in GLM-5.3.';
        case 4: return '<b>Mixing weights.</b> Take the raw s of the 8 winners (sum ' + R.sum.toFixed(3) + '), divide by their sum and multiply by 2.5. Final weights: ' + R.w.map(v => v.toFixed(3)).join(', ') + '.';
        default: return '<b>Dispatch.</b> The token’s hidden vector goes to its 8 routed experts and to the shared expert. Their outputs come back weighted by w (the shared expert with weight 1) and are summed.';
      }
    }
    function mathFor(sg) {
      const R = st.res, i0 = R.idx[0];
      return [
        'logits[i] = Σ<sub>c</sub> h[c] · W<sub>g</sub>[c, i] &nbsp;(6144 MACs × 256 experts)<br>expert ' + i0 + ': logit = ' + st.lg[i0].toFixed(4),
        's[i] = 1 / (1 + e<sup>−logit[i]</sup>)<br>expert ' + i0 + ': s = ' + st.s[i0].toFixed(4),
        's<sub>b</sub>[i] = s[i] + e[i]<br>expert ' + i0 + ': ' + st.s[i0].toFixed(4) + ' + (' + (st.useBias ? st.e[i0].toFixed(4) : '0') + ') = ' + R.sb[i0].toFixed(4),
        'idx = top-8(s<sub>b</sub>) = [' + R.idx.join(', ') + ']',
        'w = 2.5 · s[idx] / Σ s[idx]<br>= 2.5 · [' + R.raw.map(v => v.toFixed(3)).join(', ') + '] / ' + R.sum.toFixed(3) + '<br>Σ w = ' + d3.sum(R.w).toFixed(3),
        'y = Σ<sub>k</sub> w<sub>k</sub> · E<sub>idx k</sub>(x) &nbsp;+&nbsp; E<sub>shared</sub>(x)<br>9 SwiGLU FFNs of width 2048: 9 × 37.7M = 340M weights out of 9.70B in the layer',
      ][sg];
    }
    function go(sg, animate) { st.stage = Math.max(0, Math.min(TOTAL - 1, sg)); render(animate !== false); }
    function pause() { st.playing = false; clearTimeout(st.timer); $('#rl-play').textContent = '▶ Play'; }
    function play() {
      st.playing = true; $('#rl-play').textContent = '❚❚ Pause';
      clearTimeout(st.timer);
      const tick = () => {
        if (!st.playing) return;
        if (st.stage >= TOTAL - 1) { pause(); return; }
        go(st.stage + 1);
        st.timer = setTimeout(tick, st.stage === 4 ? 3400 : 2500);
      };
      st.timer = setTimeout(tick, 1200);
    }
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

    const HW_ = 900, HH = 270, hm = { l: 46, r: 10, t: 16, b: 30 };
    const hsvg = d3.select('#lb-hist');
    const hx = d3.scaleBand().domain(d3.range(NE)).range([hm.l, HW_ - hm.r]).paddingInner(0.15);
    const hy = d3.scaleLinear().range([HH - hm.b, hm.t]);
    const hAxis = hsvg.append('g').attr('class', 'axis').attr('transform', 'translate(' + hm.l + ',0)');
    hsvg.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (HH - hm.b) + ')')
      .call(d3.axisBottom(hx).tickValues(d3.range(0, NE, 32)).tickFormat(d => 'expert ' + d));
    const hBars = hsvg.append('g').selectAll('rect').data(d3.range(NE)).join('rect').attr('x', i => hx(i)).attr('width', hx.bandwidth())
      .attr('y', HH - hm.b).attr('height', 0).style('fill', 'var(--route-s)').style('opacity', 0.85)
      .on('mousemove', (ev, i) => TT.show('<b>expert ' + i + '</b><br>n<sub>i</sub> = ' + st.load[i] + ' tokens', ev)).on('mouseleave', () => TT.hide());
    const meanLine = hsvg.append('line').style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4');
    const meanLbl = hsvg.append('text').attr('class', 'lbl').attr('text-anchor', 'end');
    function runLB() {
      const T = Math.pow(2, st.lbExp);
      $('#lb-Tv').textContent = 'T = ' + F.int(T) + ' tokens → ' + F.int(T * 8) + ' expert slots';
      const r = M.mulberry32(555), load = new Float64Array(NE);
      for (let t = 0; t < T; t++) for (const i of routeTok(scoresFrom(r).s, st.lbBias ? st.e : null).idx) load[i]++;
      st.load = load;
      const mean = T * TK / NE, mx = d3.max(load);
      hy.domain([0, Math.max(mx, mean * 1.5) * 1.05]);
      hAxis.transition().duration(dur(500)).call(d3.axisLeft(hy).ticks(5));
      hBars.transition().duration(dur(700)).attr('y', i => hy(load[i])).attr('height', i => hy(0) - hy(load[i]));
      meanLine.transition().duration(dur(700)).attr('x1', hm.l).attr('x2', HW_ - hm.r).attr('y1', hy(mean)).attr('y2', hy(mean));
      meanLbl.transition().duration(dur(700)).attr('x', HW_ - hm.r).attr('y', hy(mean) - 5).text('mean 8T / 256 = ' + F.int(mean));
      const sd = Math.sqrt(d3.mean(load, v => (v - mean) * (v - mean)));
      $('#lb-stats').innerHTML = tile((mx / mean).toFixed(2) + '×', 'busiest expert vs. mean', 'the slowest expert sets the pace of the whole layer') +
        tile(F.int(load.filter(v => v === 0).length), 'idle experts', 'experts that received no token') +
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
  // Sparse attention lab
  // =====================================================================================
  function buildSparse(root) {
    root.innerHTML = `<div class="lab">
      <h1>Sparse attention lab</h1>
      <p class="lede">With a one-million-token context, attending to every earlier token in every layer would cost far more than the rest of the model. GLM-5.3 instead lets a small scoring network, the indexer, look at every earlier token cheaply and pass only the 2,048 most promising ones to the real attention. And it runs that indexer in only 21 of its 78 layers. This page shows both ideas on a toy scale and what they do to cost.</p>
      <div class="card">
        <div class="card-h">
          <div><h2>Score everything cheaply, attend to a few</h2><p class="sub">One query (the newest token, at the right) and 120 earlier tokens. Top row: the indexer’s score for each token. Bottom row: the attention the model would give each token if it attended to all of them (grey), and what it gives after keeping only the selected ones (orange). Here k is small so you can see it; the model keeps 2,048.</p></div>
          <div class="btns"><button class="btn" id="sp-new">New query</button><button class="btn" id="sp-prev">◀</button><button class="btn primary" id="sp-play">▶ Play</button><button class="btn" id="sp-next">▶|</button></div>
        </div>
        <div class="narr" id="sp-narr"></div>
        <svg class="chart" id="sp-svg" viewBox="0 0 900 360"></svg>
        <div class="inline-ctl">
          <label>tokens kept k <input type="range" id="sp-k" min="2" max="60" value="16"></label><span class="pill" id="sp-kv"></span>
          <label>indexer quality <input type="range" id="sp-q" min="30" max="100" value="95"></label><span class="pill" id="sp-qv"></span>
        </div>
        <div class="stats" id="sp-stats"></div>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>IndexShare: which layers choose, which reuse</h2><p class="sub">Each square is a layer. A layer with an indexer makes a fresh selection (bold outline); the layers after it reuse that selection (same colour). Switch the schedule to compare with running an indexer in every layer, as DeepSeek-V3.2 does.</p></div>
          <div class="btns"><div class="seg" id="is-mode"><button data-v="glm" class="on">GLM-5.3: every 4th</button><button data-v="every">indexer in every layer</button></div><button class="btn primary" id="is-play">▶ Play</button></div>
        </div>
        <div class="narr" id="is-narr"></div>
        <svg class="chart" id="is-svg" viewBox="0 0 900 190"></svg>
      </div>
      <div class="row2">
        <div class="card"><h2>FLOPs per generated token</h2><p class="sub">One decode step, one sequence, whole model. Dense attention grows with the context in all 78 layers. Sparse attention is flat past 2,048 tokens, but the indexer still scans the whole context; IndexShare does that scan 21 times instead of 78.</p><svg class="chart" id="sp-fl" viewBox="0 0 560 340"></svg><div id="sp-fltext" class="small"></div></div>
        <div class="card"><h2>Cache bytes read per decode step</h2><p class="sub">Bandwidth, not arithmetic, usually limits decode. Dense attention streams every cached row of every layer. Sparse attention reads 2,048 rows per layer plus the small index keys of the layers that run an indexer.</p><svg class="chart" id="sp-rd" viewBox="0 0 560 340"></svg><div id="sp-rdtext" class="small"></div></div>
      </div>
    </div>`;

    // ---- toy selection
    const N = 120;
    const st = { seed: 3, k: 16, q: 0.95, stage: 0, playing: false, timer: null };
    function simulate() {
      const r = M.mulberry32(500 + st.seed * 97);
      const a = new Float64Array(N), z = new Float64Array(N);
      for (let t = 0; t < N; t++) { a[t] = 1.1 * M.gauss(r) + 2.6 * Math.exp(-(N - 1 - t) / 7); z[t] = M.gauss(r); }
      for (let j = 0; j < 6; j++) a[Math.floor(r() * (N - 10))] += 3.2 + r();
      const mu = d3.mean(a), sd = d3.deviation(a);
      const idx = new Float64Array(N);
      for (let t = 0; t < N; t++) idx[t] = Math.max(0, 1.2 + st.q * (a[t] - mu) / sd + Math.sqrt(1 - st.q * st.q) * z[t]);
      const mx = d3.max(a);
      const p = Array.from(a, v => Math.exp(v - mx)), ps = d3.sum(p);
      st.p = p.map(v => v / ps); st.idx = idx; select();
    }
    function select() {
      const order = d3.range(N).sort((x, y) => st.idx[y] - st.idx[x]);
      st.sel = new Set(order.slice(0, st.k));
      st.thr = st.idx[order[st.k - 1]];
      st.mass = d3.sum(Array.from(st.sel), t => st.p[t]);
      st.ps = st.p.map((v, t) => (st.sel.has(t) ? v / st.mass : 0));
    }
    const svg = d3.select('#sp-svg');
    const X0 = 60, BW = 6.6, top0 = 30, hI = 110, top1 = 200, hP = 120;
    const xOf = t => X0 + t * (BW + 0.4);
    const yI = d3.scaleLinear().range([top0 + hI, top0]), yP = d3.scaleLinear().range([top1 + hP, top1]);
    svg.append('text').attr('x', X0).attr('y', 18).attr('class', 'lbl').text('indexer score I(t) · 32 × 128 multiply-adds per token, no softmax');
    svg.append('text').attr('x', X0).attr('y', top1 - 12).attr('class', 'lbl').text('attention weight · 64 × 1,088 multiply-adds per token');
    svg.append('text').attr('x', X0).attr('y', 352).text('earlier tokens, oldest → newest');
    svg.append('text').attr('x', xOf(N) + 12).attr('y', top1 + hP + 4).attr('class', 'lbl').style('fill', 'var(--accent)').text('query');
    svg.append('circle').attr('cx', xOf(N) + 6).attr('cy', top1 + hP - 12).attr('r', 6).style('fill', 'var(--accent)');
    const barsI = svg.append('g').selectAll('rect').data(d3.range(N)).join('rect').attr('x', xOf).attr('width', BW).attr('rx', 1.5).attr('y', top0 + hI).attr('height', 0);
    const barsD = svg.append('g').selectAll('rect').data(d3.range(N)).join('rect').attr('x', xOf).attr('width', BW).attr('rx', 1.5).style('fill', 'var(--faint)').style('opacity', 0.55).attr('y', top1 + hP).attr('height', 0);
    const barsS = svg.append('g').selectAll('rect').data(d3.range(N)).join('rect').attr('x', t => xOf(t) + 1.3).attr('width', BW - 2.6).attr('rx', 1.5).style('fill', 'var(--accent)').attr('y', top1 + hP).attr('height', 0);
    const thr = svg.append('line').attr('x1', X0).attr('x2', xOf(N)).style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4').style('opacity', 0);
    const thrL = svg.append('text').attr('x', xOf(N) + 4).attr('class', 'lbl').style('font-size', '11px').style('opacity', 0);
    svg.append('g').selectAll('rect').data(d3.range(N)).join('rect').attr('x', xOf).attr('width', BW + 0.4).attr('y', top0).attr('height', top1 + hP - top0).style('fill', 'transparent')
      .on('mousemove', (ev, t) => TT.show('<b>token ' + t + '</b> (' + (N - t) + ' back)<br>index score ' + st.idx[t].toFixed(3) + (st.sel.has(t) ? ' · <b style="color:var(--accent)">selected</b>' : ' · dropped') +
        '<br>dense attention ' + (st.p[t] * 100).toFixed(2) + '%<br>sparse attention ' + (st.ps[t] * 100).toFixed(2) + '%', ev)).on('mouseleave', () => TT.hide());
    const TOTAL = 3;
    function render(animate) {
      const t = d3.transition().duration(animate ? dur(650) : 0), sg = st.stage;
      yI.domain([0, d3.max(st.idx) * 1.05]); yP.domain([0, Math.max(d3.max(st.p), d3.max(st.ps)) * 1.05]);
      barsI.transition(t).attr('y', i => yI(st.idx[i])).attr('height', i => yI(0) - yI(st.idx[i]))
        .style('fill', i => (sg >= 1 && st.sel.has(i) ? 'var(--accent)' : 'var(--gemm-s)')).style('opacity', i => (sg >= 1 && !st.sel.has(i) ? 0.3 : 0.9));
      thr.transition(t).attr('y1', yI(st.thr)).attr('y2', yI(st.thr)).style('opacity', sg >= 1 ? 0.7 : 0);
      thrL.transition(t).attr('y', yI(st.thr) + 4).style('opacity', sg >= 1 ? 1 : 0).text('top-' + st.k);
      barsD.transition(t).attr('y', i => (sg >= 2 ? yP(st.p[i]) : yP(0))).attr('height', i => (sg >= 2 ? yP(0) - yP(st.p[i]) : 0));
      barsS.transition(t).attr('y', i => (sg >= 2 ? yP(st.ps[i]) : yP(0))).attr('height', i => (sg >= 2 ? yP(0) - yP(st.ps[i]) : 0));
      $('#sp-narr').innerHTML = '<b class="stepn">' + (sg + 1) + ' / ' + TOTAL + '</b>' + [
        '<b>Score.</b> The indexer gives each of the 120 earlier tokens one number: a weighted sum of 32 small ReLU dot products between the query and that token’s 128-dim index key. Recent tokens and a few distant, relevant ones stand out.',
        '<b>Select.</b> The ' + st.k + ' highest scores are kept (orange); the other ' + (N - st.k) + ' tokens are dropped for this query. Only positions are passed on, the scores themselves are discarded.',
        '<b>Attend.</b> The real attention, 17 times more expensive per token, runs on the ' + st.k + ' kept tokens only. They held ' + (st.mass * 100).toFixed(1) + '% of the attention the model would have spread over all 120 (grey); that mass is renormalized over the kept tokens (orange).',
      ][sg];
      const full = N * 64 * 1088, sparse = N * 32 * 128 + st.k * 64 * 1088;
      $('#sp-stats').innerHTML = tile((st.mass * 100).toFixed(1) + '%', 'attention mass kept', 'share of the dense attention that fell on selected tokens') +
        tile(st.k + ' / ' + N, 'tokens read by attention', 'model: 2,048 of up to 1,048,576') +
        tile((full / sparse).toFixed(1) + '×', 'less score work in this toy', 'indexer on 120 tokens + attention on ' + st.k + ', vs attention on 120') +
        tile(((1 - st.q) * 100).toFixed(0) + '%', 'indexer noise', 'at 0% the indexer ranks tokens exactly like the attention would');
    }
    function go(sg, animate) { st.stage = Math.max(0, Math.min(TOTAL - 1, sg)); render(animate !== false); }
    function pause() { st.playing = false; clearTimeout(st.timer); $('#sp-play').textContent = '▶ Play'; }
    function play() {
      st.playing = true; $('#sp-play').textContent = '❚❚ Pause';
      if (st.stage >= TOTAL - 1) go(0);
      const tick = () => { if (!st.playing) return; if (st.stage >= TOTAL - 1) { pause(); return; } go(st.stage + 1); st.timer = setTimeout(tick, 2800); };
      st.timer = setTimeout(tick, 1800);
    }
    $('#sp-play').onclick = () => (st.playing ? pause() : play());
    $('#sp-next').onclick = () => { pause(); go(st.stage + 1); };
    $('#sp-prev').onclick = () => { pause(); go(st.stage - 1); };
    $('#sp-new').onclick = () => { pause(); st.seed++; simulate(); go(0); play(); };
    const labels = () => { $('#sp-kv').textContent = 'k = ' + st.k; $('#sp-qv').textContent = 'correlation ' + st.q.toFixed(2); };
    $('#sp-k').oninput = e => { st.k = +e.target.value; labels(); select(); if (st.stage < 1) st.stage = 1; render(true); };
    $('#sp-q').oninput = e => { st.q = +e.target.value / 100; labels(); simulate(); if (st.stage < 2) st.stage = 2; render(true); };
    labels(); simulate(); go(0, false);

    // ---- IndexShare schedule
    const is = d3.select('#is-svg'), IW = 20, IG = 2, IX = 12, IY = 46;
    const iss = { mode: 'glm', pos: -1, playing: false, timer: null };
    const isFull = i => (iss.mode === 'every' ? true : C.isFull(i));
    const groupOf = i => { let g = -1; for (let j = 0; j <= i; j++) if (isFull(j)) g++; return g; };
    const gcol = g => d3.interpolateSinebow((g * 0.381966) % 1);
    is.append('text').attr('x', IX).attr('y', 20).attr('class', 'lbl').text('layer 0 → 77 · dense layers 0–2, MoE layers 3–77');
    const cellsL = is.append('g').selectAll('g').data(d3.range(C.layers)).join('g').attr('transform', i => 'translate(' + (IX + (i % 39) * (IW + IG + 0.4)) + ',' + (IY + Math.floor(i / 39) * 62) + ')');
    cellsL.append('rect').attr('width', IW).attr('height', 34).attr('rx', 4);
    cellsL.append('text').attr('x', IW / 2).attr('y', 14).attr('text-anchor', 'middle').style('font', '600 9.5px var(--mono)').style('pointer-events', 'none').text(i => i);
    cellsL.append('text').attr('class', 'mk').attr('x', IW / 2).attr('y', 28).attr('text-anchor', 'middle').style('font', '700 10px var(--mono)').style('pointer-events', 'none');
    cellsL.on('mousemove', (ev, i) => TT.show('<b>layer ' + i + '</b> · ' + (i < 3 ? 'dense FFN' : 'MoE FFN') + '<br>' + (isFull(i) ? 'runs its own indexer (9.4M parameters)' : 'reuses the selection of layer ' + d3.max(d3.range(i).filter(isFull))), ev)).on('mouseleave', () => TT.hide());
    const cursor = is.append('path').attr('d', 'M-6,-9 L6,-9 L0,-1 z').style('fill', 'var(--ink)').style('opacity', 0);
    function isRender() {
      cellsL.select('rect').style('fill', i => gcol(groupOf(i))).style('fill-opacity', i => (iss.pos < 0 || i <= iss.pos ? 0.75 : 0.12))
        .style('stroke', i => (isFull(i) ? 'var(--ink)' : 'none')).style('stroke-width', 2.2);
      cellsL.select('text.mk').text(i => (isFull(i) ? 'I' : '·'));
      const p = iss.pos;
      cursor.style('opacity', p >= 0 ? 1 : 0).attr('transform', p >= 0 ? 'translate(' + (IX + (p % 39) * (IW + IG + 0.4) + IW / 2) + ',' + (IY + Math.floor(p / 39) * 62) + ')' : null);
      const nFull = d3.range(C.layers).filter(isFull).length;
      const done = p < 0 ? C.layers : p + 1, ran = d3.range(done).filter(isFull).length;
      const c = window.GLM53_APP.ctx(), pt = perToken(c.L);
      $('#is-narr').innerHTML = (p < 0 ? '' : '<b class="stepn">layer ' + p + '</b>' + (isFull(p) ? 'runs its indexer: scores all L earlier tokens and picks a fresh top-2,048. ' : 'has no indexer: it attends to the tokens picked by layer ' + d3.max(d3.range(p).filter(isFull)) + '. ')) +
        '<b>' + ran + '</b> indexer run' + (ran === 1 ? '' : 's') + ' and <b>' + (done - ran) + '</b> reuse' + (done - ran === 1 ? '' : 's') + ' in ' + done + ' layer' + (done === 1 ? '' : 's') + '. ' +
        (iss.mode === 'glm' ? 'Schedule: ' + nFull + ' selections for 78 layers (indexer_types in config.json). ' : 'Schedule: 78 selections for 78 layers. ') +
        'At the toolbar context L = ' + F.int(c.L) + ' the indexers cost ' + F.si(iss.mode === 'glm' ? pt.idx : pt.every - pt.glm + pt.idx, 'FLOP') + ' per generated token.';
    }
    function isPause() { iss.playing = false; clearTimeout(iss.timer); $('#is-play').textContent = '▶ Play'; }
    function isPlay() {
      iss.playing = true; $('#is-play').textContent = '❚❚ Pause';
      if (iss.pos >= C.layers - 1) iss.pos = -1;
      const tick = () => {
        if (!iss.playing) return;
        if (iss.pos >= C.layers - 1) { isPause(); return; }
        iss.pos++; isRender();
        iss.timer = setTimeout(tick, isFull(iss.pos) ? 520 : 170);
      };
      tick();
    }
    $('#is-play').onclick = () => (iss.playing ? isPause() : isPlay());
    document.querySelectorAll('#is-mode button').forEach(b => {
      b.onclick = () => { iss.mode = b.dataset.v; document.querySelectorAll('#is-mode button').forEach(x => x.classList.toggle('on', x === b)); isPause(); iss.pos = -1; isRender(); };
    });

    // ---- cost charts
    const fl = chart('#sp-fl', 560, 340, { l: 62, r: 16, t: 16, b: 40 });
    const rd = chart('#sp-rd', 560, 340, { l: 62, r: 16, t: 16, b: 40 });
    axisLabels(fl, 'context length L (tokens, log)', 'FLOPs per generated token (log)');
    axisLabels(rd, 'context length L (tokens, log)', 'cache bytes read per step (log)');
    const Ls = logspace(256, C.maxPos, 48);
    const PT = Ls.map(perToken);
    function lines(ch, series, fmtY, c, yDom) {
      const { W, H, m, gx, gy, body } = ch;
      const x = d3.scaleLog().domain([256, C.maxPos]).range([m.l, W - m.r]);
      const y = d3.scaleLog().domain(yDom).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues(TICKL).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(fmtY));
      body.selectAll('*').remove();
      body.append('line').attr('x1', x(C.idxTopk)).attr('x2', x(C.idxTopk)).attr('y1', m.t).attr('y2', H - m.b).style('stroke', 'var(--ink)').style('stroke-dasharray', '3 4').style('opacity', 0.4);
      body.append('text').attr('x', x(C.idxTopk) + 5).attr('y', H - m.b - 6).style('font-size', '10.5px').text('L = 2,048');
      const Lc = Math.max(256, c.L);
      series.forEach(s => {
        body.append('path').attr('d', d3.line().x((d, i) => x(Ls[i])).y(d => y(d))(s.v)).style('fill', 'none').style('stroke', s.col).style('stroke-width', s.w || 2.5).style('stroke-dasharray', s.dash || null);
        body.append('text').attr('x', W - m.r - 4).attr('y', y(s.v[s.v.length - 1]) + (s.dy || -7)).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '11px').style('fill', s.col).text(s.name);
        body.append('circle').attr('cx', x(Lc)).attr('cy', y(s.at(Lc))).attr('r', 4).style('fill', s.col);
      });
      body.append('line').attr('x1', x(Lc)).attr('x2', x(Lc)).attr('y1', m.t).attr('y2', H - m.b).style('stroke', 'var(--blue)').style('opacity', 0.5);
    }
    const rdDense = L => L * C.cacheBytesTokLayer * C.layers;
    const rdGlm = L => Math.min(L, C.idxTopk) * C.cacheBytesTokLayer * C.layers + L * C.idxBytesTokLayer * C.fullLayers;
    const rdEvery = L => Math.min(L, C.idxTopk) * C.cacheBytesTokLayer * C.layers + L * C.idxBytesTokLayer * C.layers;
    function charts(c) {
      lines(fl, [
        { name: 'dense attention in 78 layers', v: PT.map(p => p.dense), at: L => perToken(L).dense, col: 'var(--comm-s)' },
        { name: 'sparse, indexer in every layer', v: PT.map(p => p.every), at: L => perToken(L).every, col: 'var(--route-s)' },
        { name: 'GLM-5.3: sparse + IndexShare', v: PT.map(p => p.glm), at: L => perToken(L).glm, col: 'var(--mm-s)', w: 3, dy: 16 },
        { name: 'weight GEMMs only', v: PT.map(p => p.weights), at: L => perToken(L).weights, col: 'var(--gemm-s)', dash: '5 4', dy: 16 },
      ], v => F.si(v, ''), c, [PT[0].weights * 0.5, PT[PT.length - 1].dense * 2]);
      const a = perToken(c.L), big = perToken(C.maxPos);
      $('#sp-fltext').innerHTML = '<p>At L = ' + F.int(c.L) + ': dense <b>' + F.si(a.dense, 'FLOP') + '</b>, indexer in every layer <b>' + F.si(a.every, 'FLOP') + '</b>, GLM-5.3 <b>' + F.si(a.glm, 'FLOP') + '</b> per token (of which ' + F.si(a.idx, 'FLOP') + ' indexer, ' + F.si(a.attn, 'FLOP') + ' attention on ' + F.int(Math.min(c.L, 2048)) + ' tokens).</p>' +
        '<p>At the full 1,048,576-token context this cost model gives ' + F.si(big.every, 'FLOP') + ' with an indexer in every layer and ' + F.si(big.glm, 'FLOP') + ' with IndexShare: <b>' + (big.every / big.glm).toFixed(1) + '× fewer</b>. Z.ai reports 2.9× for the same comparison. Dense attention would need ' + F.si(big.dense, 'FLOP') + ', ' + (big.dense / big.glm).toFixed(0) + '× more.</p>';
      lines(rd, [
        { name: 'dense: every row, 78 layers', v: Ls.map(rdDense), at: rdDense, col: 'var(--comm-s)' },
        { name: 'sparse, indexer in every layer', v: Ls.map(rdEvery), at: rdEvery, col: 'var(--route-s)' },
        { name: 'GLM-5.3', v: Ls.map(rdGlm), at: rdGlm, col: 'var(--mm-s)', w: 3, dy: 16 },
      ], v => F.si(v, 'B'), c, [rdGlm(256) * 0.5, rdDense(C.maxPos) * 2]);
      $('#sp-rdtext').innerHTML = '<p>At L = ' + F.int(c.L) + ' and B = 1: dense <b>' + F.si(rdDense(c.L), 'B') + '</b>, GLM-5.3 <b>' + F.si(rdGlm(c.L), 'B') + '</b> per decode step (bf16). At 1M tokens: ' + F.si(rdDense(C.maxPos), 'B') + ' against ' + F.si(rdGlm(C.maxPos), 'B') + '; at ' + F.si(HW.hbm * 8, 'B/s') + ' for eight ' + HW.name + ' that is ' + F.time(rdDense(C.maxPos) / (8 * HW.hbm)) + ' against ' + F.time(rdGlm(C.maxPos) / (8 * HW.hbm)) + ' per token just to read the cache.</p>';
    }

    let entered = false;
    return { update(c) { charts(c); isRender(); }, enter() { if (!entered) { entered = true; play(); setTimeout(isPlay, 600); } } };
  }

  // =====================================================================================
  // Attention lab
  // =====================================================================================
  function buildAttention(root) {
    root.innerHTML = `<div class="lab">
      <h1>Attention lab</h1>
      <p class="lede">Multi-head Latent Attention from four angles: what it caches, how prefill differs from decode when attention is sparse, what the two attention kernels cost, and how positions are encoded. Charts follow the context length in the toolbar.</p>
      <div class="card">
        <h2>What each token leaves behind</h2>
        <p class="sub">Per token, summed over all 78 layers, the cache must hold everything later tokens will need. MLA keeps a 512-dim latent and one shared 64-dim RoPE key per layer, plus a 128-dim index key in the 21 indexer layers.</p>
        <svg class="chart" id="at-cache" viewBox="0 0 900 230"></svg>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>Prefill versus decode, with sparse attention</h2><p class="sub">Rows are queries, columns are keys. In this toy each query keeps at most 5 keys (the model keeps 2,048). Blue cells were scored by the indexer only; orange cells were kept and went through the real attention.</p></div>
          <div class="btns"><button class="btn" id="pd-reset">↺ Reset</button><button class="btn" id="pd-step">Step ▶|</button><button class="btn primary" id="pd-play">▶ Play</button></div>
        </div>
        <div class="narr" id="pd-narr"></div>
        <svg class="chart" id="pd-svg" viewBox="0 0 900 470"></svg>
      </div>
      <div class="card">
        <h2>Sparse kernel or masked dense: what one layer’s attention costs</h2>
        <p class="sub">FLOPs of the attention core in one layer for one decode step. The sparse kernel gathers 2,048 latent rows and attends to them in latent space. The masked-dense reference path expands all L latents to keys and values and multiplies all of them, then masks.</p>
        <div class="row2"><svg class="chart" id="ab-chart" viewBox="0 0 540 330"></svg><div id="ab-text"></div></div>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>RoPE frequencies</h2><p class="sub">The 64 RoPE dims of each head form 32 pairs; pair j turns by p · θ<sub>j</sub> radians at position p, with θ<sub>j</sub> = 8,000,000<sup>−2j/64</sup>. Fast pairs tell neighbours apart, slow pairs tell tokens hundreds of thousands of positions apart. The same frequencies rotate half of the indexer’s 128 dims.</p></div>
          <div class="btns"><button class="btn primary" id="rp-play">▶ Play</button>
            <select id="rp-speed" class="btn" aria-label="Speed"><option value="1">1 token / frame</option><option value="16" selected>16 tokens / frame</option><option value="256">256 tokens / frame</option><option value="4096">4096 tokens / frame</option></select></div>
        </div>
        <div class="inline-ctl"><label>position p <input type="range" id="rp-pos" min="0" max="1000" value="0" style="width:320px"></label><span class="pill" id="rp-posv"></span></div>
        <svg class="chart" id="rp-dials" viewBox="0 0 900 240"></svg>
        <h3>Wavelength of each pair: tokens per full turn</h3>
        <svg class="chart" id="rp-wl" viewBox="0 0 900 290"></svg>
      </div>
    </div>`;

    // ---- cache bars
    const rows = [
      { k: 'Multi-head attention with the same 64 heads: K 256 + V 256 per head, 78 layers', v: 2 * C.mhaVals * C.layers, col: 'var(--comm-s)' },
      { k: 'Grouped-query attention with 8 KV heads of 256, 78 layers (a common dense-model layout, for scale)', v: 2 * C.gqa8Vals * C.layers, col: 'var(--route-s)' },
      { k: 'GLM-5.3: 512-dim latent + 64-dim RoPE key in 78 layers, 128-dim index key in 21', v: C.cacheBytesTok, col: 'var(--mem-s)' },
    ];
    const cs = d3.select('#at-cache');
    const xs = d3.scaleLinear().domain([0, rows[0].v]).range([0, 420]);
    const cbars = [];
    rows.forEach((r, i) => {
      const y = 18 + i * 70;
      cs.append('text').attr('x', 0).attr('y', y).attr('class', 'lbl').text(r.k);
      cbars.push(cs.append('rect').attr('x', 0).attr('y', y + 10).attr('height', 28).attr('rx', 4).attr('width', 0).style('fill', r.col).datum(r));
      cs.append('text').attr('class', 'mono').attr('y', y + 29).attr('x', Math.max(3, xs(r.v)) + 10).style('font-size', '11.5px')
        .text(F.si(r.v, 'B') + ' per token in bf16 · ' + F.si(r.v * C.maxPos, 'B') + ' for a 1M-token context');
    });
    function growBars() {
      cbars.forEach((b, i) => b.attr('width', 0).transition().delay(dur(i * 200)).duration(dur(900)).ease(d3.easeCubicOut).attr('width', Math.max(3, xs(b.datum().v))));
    }

    // ---- prefill vs decode grid (sparse)
    const NP = 10, ND = 8, NT = NP + ND, KT = 5, csz = 19, gx = 150, gy = 96;
    const rsel = M.mulberry32(21);
    const keep = [];
    for (let r = 0; r < NT; r++) {
      const sc = d3.range(r + 1).map(c => ({ c, s: rsel() + 1.6 * Math.exp(-(r - c) / 2.5) }));
      keep.push(new Set(sc.sort((a, b) => b.s - a.s).slice(0, KT).map(d => d.c)));
    }
    const pd = d3.select('#pd-svg');
    pd.append('text').attr('x', gx - 12).attr('y', 52).attr('text-anchor', 'end').attr('class', 'lbl').text('cache rows');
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
    [['var(--accent)', 'kept: real attention'], ['var(--gemm-s)', 'scored by the indexer, then dropped'], ['var(--mem-s)', 'cached row']].forEach((d, i) => {
      const lx = [0, 170, 430][i];
      leg.append('rect').attr('x', lx).attr('y', -10).attr('width', 12).attr('height', 12).attr('rx', 2).style('fill', d[0]);
      leg.append('text').attr('x', lx + 18).attr('y', 0).text(d[1]);
    });
    const pdS = { ph: -1, timer: null, playing: false };
    function pdRender(ph) {
      pdS.ph = ph;
      const rowsNow = ph < 0 ? 0 : NP + ph;
      const lo = ph === 0 ? 0 : NP + ph - 1, hi = rowsNow - 1;
      const cur = d => d[0] >= lo && d[0] <= hi;
      mCells.interrupt().style('fill', d => (keep[d[0]].has(d[1]) ? 'var(--accent)' : 'var(--gemm-s)'))
        .transition().delay(d => (cur(d) ? dur(ph === 0 ? (d[0] + d[1]) * 28 : d[1] * 30) : 0)).duration(dur(250))
        .style('opacity', d => (d[0] < rowsNow ? (keep[d[0]].has(d[1]) ? (cur(d) ? 0.95 : 0.6) : (cur(d) ? 0.35 : 0.14)) : 0));
      cacheCells.interrupt().transition().delay(c => (c >= lo && c <= hi ? dur(ph === 0 ? 300 + c * 25 : 300) : 0)).duration(dur(250))
        .style('fill', c => (c < rowsNow ? 'var(--mem-s)' : 'var(--bg2)')).style('stroke', c => (c >= lo && c <= hi ? 'var(--accent)' : 'var(--line)'));
      const S = ph < 0 ? 0 : (ph === 0 ? NP : 1), L = rowsNow, none = ph < 0;
      const dense = ph === 0 ? NP * (NP + 1) / 2 : L;
      const kept = none ? 0 : d3.sum(d3.range(lo, hi + 1), r => keep[r].size);
      const vals = [
        ['phase', none ? '–' : ph === 0 ? 'prefill' : 'decode step ' + ph],
        ['S (new tokens this step)', none ? '–' : String(S)],
        ['L (cache rows after the write)', none ? '–' : String(L)],
        ['pairs scored by the indexer', none ? '–' : String(dense)],
        ['pairs that reach the attention (K = 5 here)', none ? '–' : String(kept)],
        ['scores tensor in the model', none ? '–' : '[B, ' + S + ', 64, min(2048, L)]'],
        ['cache rows read by attention, per query', none ? '–' : Math.min(KT, L) + ' of ' + L],
      ];
      infoRows.select('text.k').text((d, i) => vals[i][0]);
      infoRows.select('text.v').text((d, i) => vals[i][1]);
      $('#pd-narr').innerHTML = none ? 'Press <b>Play</b>: a 10-token prompt is prefilled, then 8 tokens are generated one at a time.'
        : ph === 0 ? '<b>Prefill.</b> All 10 prompt tokens go through the layer together: S = L = 10. The indexer scores all 55 causal query-key pairs, cheaply. Each query then keeps its 5 best keys, so only ' + kept + ' pairs go through the real attention. All 10 rows are written to the cache in this one step.'
          : '<b>Decode step ' + ph + '.</b> One new token: S = 1, L = ' + L + '. The indexer scores all ' + L + ' cached tokens; the attention reads only the 5 it keeps. Whatever the context length, the attention row never gets longer than K.';
    }
    function pdPause() { pdS.playing = false; clearTimeout(pdS.timer); $('#pd-play').textContent = '▶ Play'; }
    function pdPlay() {
      pdS.playing = true; $('#pd-play').textContent = '❚❚ Pause';
      if (pdS.ph >= ND) pdRender(-1);
      const tick = () => {
        if (!pdS.playing) return;
        if (pdS.ph >= ND) { pdPause(); return; }
        pdRender(pdS.ph + 1);
        pdS.timer = setTimeout(tick, pdS.ph === 0 ? 3600 : 1900);
      };
      tick();
    }
    $('#pd-play').onclick = () => (pdS.playing ? pdPause() : pdPlay());
    $('#pd-step').onclick = () => { pdPause(); pdRender(pdS.ph >= ND ? -1 : pdS.ph + 1); };
    $('#pd-reset').onclick = () => { pdPause(); pdRender(-1); };
    pdRender(-1);

    // ---- sparse vs masked dense
    const ab = chart('#ab-chart', 540, 330, { l: 58, r: 16, t: 18, b: 42 });
    axisLabels(ab, 'context length L (tokens, log)', 'attention FLOPs per layer (log)');
    const Ls = logspace(64, C.maxPos, 44);
    const fAbs = L => G.coreFlops(ctxOf(1, 1, L, 'absorbed')) + G.cost.absorb(ctxOf(1, 1, L)).flops + G.cost.ov(ctxOf(1, 1, L)).flops;
    const fMat = L => G.coreFlops(ctxOf(1, 1, L, 'materialised'));
    function abUpdate(c) {
      const { W, H, m, gx, gy, body } = ab;
      const x = d3.scaleLog().domain([64, C.maxPos]).range([m.l, W - m.r]);
      const y = d3.scaleLog().domain([fAbs(64) * 0.5, fMat(C.maxPos) * 2]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues([64].concat(TICKL)).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, '')));
      body.selectAll('*').remove();
      [[fMat, 'var(--accent)', 'masked dense (expand all L)'], [fAbs, 'var(--blue)', 'sparse kernel (K = 2,048 rows)']].forEach(([f, col, name], i) => {
        body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(f(L)))(Ls)).style('fill', 'none').style('stroke', col).style('stroke-width', 2.5);
        const lx = i ? C.maxPos : 20000;
        body.append('text').attr('x', x(lx) - 4).attr('y', y(f(lx)) + (i ? 16 : -10)).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '11px').style('fill', col).text(name);
        body.append('circle').attr('cx', x(Math.max(64, c.L))).attr('cy', y(f(Math.max(64, c.L)))).attr('r', 5).style('fill', col);
      });
      const a = fAbs(c.L), b = fMat(c.L);
      $('#ab-text').innerHTML = '<p>At L = ' + F.int(c.L) + ': sparse kernel <b>' + F.si(a, 'FLOP') + '</b>, masked dense <b>' + F.si(b, 'FLOP') + '</b> per layer and decode step, a factor of ' + (b / a).toFixed(1) + '.</p>' +
        '<p>Below 2,048 tokens the sparse kernel does the same work as ordinary absorbed attention (every token is selected). Above it the sparse cost is constant: 2,048 keys × 64 heads × (576 + 512) multiply-adds, about ' + F.si(fAbs(1e6), 'FLOP') + '.</p>' +
        '<p>The masked-dense path is what the readable reference code does. Most of its cost is re-expanding every cached latent with W<sub>UKV</sub> at every step (512 × 28,672 multiply-adds per cached token), which is why serving engines never use it at long context.</p>' +
        '<p class="muted small">Neither curve includes the indexer; see the Sparse attention lab for the full picture.</p>';
    }

    // ---- RoPE dials
    const R = M.rope();
    const dl = d3.select('#rp-dials');
    const dg = dl.append('g').selectAll('g').data(R).join('g').attr('transform', f => 'translate(' + (30 + (f.j % 16) * 56) + ',' + (44 + Math.floor(f.j / 16) * 112) + ')');
    dg.append('circle').attr('r', 21).style('fill', 'var(--bg)').style('stroke', 'var(--blue)').style('stroke-width', 2);
    const hands = dg.append('line').attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', -19).style('stroke', 'var(--ink)').style('stroke-width', 2.5).style('stroke-linecap', 'round');
    dg.append('circle').attr('r', 2.5).style('fill', 'var(--ink)');
    dg.append('text').attr('y', 37).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '10px').text(f => 'j=' + f.j);
    dg.append('text').attr('y', 50).attr('text-anchor', 'middle').style('font-size', '9.5px').text(f => F.si(f.wl, '', 3).trim());
    const rp = { p: 0, playing: false, timer: null };
    const toP = v => Math.round(Math.exp(v / 1000 * Math.log(C.maxPos))) - 1;
    const fromP = p => Math.log(p + 1) / Math.log(C.maxPos) * 1000;
    function rpRender() {
      hands.attr('transform', f => 'rotate(' + ((rp.p * f.theta * 180 / Math.PI) % 360) + ')');
      $('#rp-posv').textContent = 'p = ' + F.int(rp.p);
    }
    $('#rp-pos').oninput = e => { rp.p = toP(+e.target.value); rpRender(); };
    $('#rp-play').onclick = () => {
      if (rp.playing) { rp.playing = false; rp.timer.stop(); $('#rp-play').textContent = '▶ Play'; return; }
      rp.playing = true; $('#rp-play').textContent = '❚❚ Pause';
      rp.timer = d3.timer(() => {
        rp.p += +$('#rp-speed').value;
        if (rp.p >= C.maxPos) rp.p = 0;
        $('#rp-pos').value = fromP(rp.p);
        rpRender();
      });
    };
    rpRender();
    const WW = 900, WH = 290, wm = { l: 60, r: 14, t: 18, b: 34 };
    const WL = d3.select('#rp-wl');
    const wxs = d3.scaleBand().domain(R.map(f => f.j)).range([wm.l, WW - wm.r]).padding(0.2);
    const wys = d3.scaleLog().domain([3, 1e8]).range([WH - wm.b, wm.t]);
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (WH - wm.b) + ')').call(d3.axisBottom(wxs));
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(' + wm.l + ',0)').call(d3.axisLeft(wys).tickValues(logTicks(10, 1e8)).tickFormat(d3.format('~s')));
    WL.append('text').attr('x', (WW + wm.l) / 2).attr('y', WH - 4).attr('text-anchor', 'middle').text('pair index j');
    [[C.idxTopk, 'tokens a query attends to: 2,048'], [C.maxPos, 'context window 1,048,576']].forEach(d => {
      WL.append('line').attr('x1', wm.l).attr('x2', WW - wm.r).attr('y1', wys(d[0])).attr('y2', wys(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4').style('opacity', 0.6);
      WL.append('text').attr('x', wm.l + 6).attr('y', wys(d[0]) - 5).attr('class', 'lbl').style('font-size', '11px').text(d[1]);
    });
    WL.append('g').selectAll('rect').data(R).join('rect').attr('x', f => wxs(f.j)).attr('width', wxs.bandwidth())
      .attr('y', f => wys(f.wl)).attr('height', f => wys(3) - wys(f.wl)).attr('rx', 2).style('fill', 'var(--blue)').style('opacity', 0.8)
      .on('mousemove', (ev, f) => TT.show('<b>pair j = ' + f.j + '</b><br>θ = ' + f.theta.toExponential(3) + ' rad / token<br>one full turn every ' + F.si(f.wl, '') + 'tokens', ev)).on('mouseleave', () => TT.hide());

    let entered = false;
    return { update(c) { abUpdate(c); }, enter() { growBars(); if (!entered) { entered = true; setTimeout(pdPlay, 500); } } };
  }

  // =====================================================================================
  // Compute & memory lab
  // =====================================================================================
  function buildMemory(root) {
    root.innerHTML = `<div class="lab">
      <h1>Compute &amp; memory</h1>
      <p class="lede">What one forward step costs at the toolbar settings (phase, batch B, context L): weights, cache, FLOPs and bytes, from the same per-operation formulas the diagrams use. Numbers are idealized: no parallelism overheads and uniform expert routing.</p>
      <div class="stats" id="mm-stats"></div>
      <div class="row2" style="margin-top:18px">
        <div class="card"><h2>Cache versus context</h2><p class="sub">Total inference cache for the current batch B. GLM-5.3 in bf16 and with the FP8 cache the vLLM recipe uses, against DeepSeek-V3 (61 layers of the same latent layout, context up to 163,840).</p><svg class="chart" id="mm-kv" viewBox="0 0 560 330"></svg></div>
        <div class="card"><h2>FLOPs per generated token</h2><p class="sub">One decode step for one sequence: weight GEMMs cost the same at any context, attention is capped at 2,048 keys, and the indexer grows linearly with L.</p><svg class="chart" id="mm-fl" viewBox="0 0 560 330"></svg></div>
      </div>
      <div class="card">
        <h2>How many experts does a step touch?</h2>
        <p class="sub">Each token uses 8 of 256 routed experts per MoE layer. With T tokens in the step, about 256 · (1 − (248/256)<sup>T</sup>) distinct experts are touched, and every touched expert’s 37.7M weights must be read. Their GEMMs only become compute-bound once an expert gets a few hundred rows.</p>
        <div class="row2"><svg class="chart" id="mm-ex" viewBox="0 0 560 300"></svg><svg class="chart" id="mm-ai" viewBox="0 0 560 300"></svg></div>
      </div>
      <div class="card">
        <div class="card-h"><div><h2>Cost of one layer, operation by operation</h2><p class="sub" id="mm-tsub"></p></div>
          <div class="btns"><div class="seg" id="mm-kind"><button data-v="dense">Dense layer</button><button data-v="moe" class="on">MoE layer</button></div>
          <div class="seg" id="mm-idx"><button data-v="full" class="on">with indexer</button><button data-v="shared">reusing indices</button></div></div></div>
        <div class="tablewrap"><table class="ops" id="mm-table"></table></div>
      </div>
    </div>`;
    let kind = 'moe', full = true;
    const seg = (id, fn) => document.querySelectorAll(id + ' button').forEach(b => {
      b.onclick = () => { fn(b.dataset.v); document.querySelectorAll(id + ' button').forEach(x => x.classList.toggle('on', x === b)); table(window.GLM53_APP.ctx()); };
    });
    seg('#mm-kind', v => { kind = v; });
    seg('#mm-idx', v => { full = v === 'full'; });
    const kv = chart('#mm-kv', 560, 330, { l: 62, r: 16, t: 16, b: 40 });
    const fl = chart('#mm-fl', 560, 330, { l: 62, r: 16, t: 16, b: 40 });
    const ex = chart('#mm-ex', 560, 300, { l: 50, r: 16, t: 26, b: 40 });
    const ai = chart('#mm-ai', 560, 300, { l: 56, r: 16, t: 26, b: 40 });
    axisLabels(kv, 'context length L (tokens, log)', 'cache (log)');
    axisLabels(fl, 'context length L (tokens, log)', 'FLOPs per token (log)');
    axisLabels(ex, 'tokens T in the step (log)', 'distinct experts per MoE layer');
    axisLabels(ai, 'tokens T in the step (log)', 'rows per touched expert (log)');
    const Ls = logspace(256, C.maxPos, 44), PT = Ls.map(perToken);

    function kvChart(c) {
      const { W, H, m, gx, gy, body } = kv;
      const x = d3.scaleLog().domain([256, C.maxPos]).range([m.l, W - m.r]);
      const series = [
        ['GLM-5.3, bf16 cache', L => c.B * L * C.cacheBytesTok, 'var(--mem-s)', C.maxPos],
        ['GLM-5.3, FP8 cache', L => c.B * L * C.cacheBytesTok / 2, 'var(--mm-s)', C.maxPos],
        ['DeepSeek-V3', L => c.B * L * 70272, 'var(--faint)', 163840],
      ];
      const y = d3.scaleLog().domain([c.B * 256 * 35000 * 0.5, Math.max(c.B * C.maxPos * C.cacheBytesTok * 2, 3e12)]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues(TICKL).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
      body.selectAll('*').remove();
      [[HW.mem, 'one ' + HW.name + ' (141 GB)'], [8 * HW.mem, '8 × ' + HW.name + ' (1.13 TB)']].forEach(d => {
        if (d[0] < y.domain()[0] || d[0] > y.domain()[1]) return;
        body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(d[0])).attr('y2', y(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.5);
        body.append('text').attr('x', m.l + 6).attr('y', y(d[0]) - 4).style('font-size', '10.5px').text(d[1]);
      });
      const Lc = Math.max(256, c.L);
      series.forEach(([name, f, colr, Lmax], k) => {
        const pts = Ls.filter(L => L <= Lmax);
        body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(f(L)))(pts)).style('fill', 'none').style('stroke', colr).style('stroke-width', 2.5);
        const lx = [2500, 120000, 1200][k];
        body.append('text').attr('x', x(lx)).attr('y', y(f(lx)) + (k === 0 ? -8 : 18)).attr('class', 'lbl').style('font-size', '11px').style('fill', colr).text(name);
        if (Lc <= Lmax) body.append('circle').attr('cx', x(Lc)).attr('cy', y(f(Lc))).attr('r', 4.5).style('fill', colr);
        if (k === 0) body.append('text').attr('x', Math.min(x(Lc) + 8, W - 80)).attr('y', y(f(Lc)) - 8).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(f(c.L), 'B'));
      });
      body.append('line').attr('x1', x(Lc)).attr('x2', x(Lc)).attr('y1', m.t).attr('y2', H - m.b).style('stroke', 'var(--blue)').style('opacity', 0.5);
    }
    function flChart(c) {
      const { W, H, m, gx, gy, body } = fl;
      const x = d3.scaleLog().domain([256, C.maxPos]).range([m.l, W - m.r]);
      const y = d3.scaleLog().domain([d3.min(PT, p => Math.min(p.attn, p.idx)) * 0.6, d3.max(PT, p => p.glm) * 1.6]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues(TICKL).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, '')));
      body.selectAll('*').remove();
      const ln = (key, colr, dash, w) => body.append('path').attr('d', d3.line().x((d, i) => x(Ls[i])).y(d => y(d[key]))(PT)).style('fill', 'none').style('stroke', colr).style('stroke-width', w || 2.5).style('stroke-dasharray', dash || null);
      ln('weights', 'var(--gemm-s)'); ln('attn', 'var(--mm-s)', '6 4'); ln('idx', 'var(--route-s)'); ln('glm', 'var(--ink)', null, 2);
      const lab = (key, colr, txt, at, dy) => body.append('text').attr('x', x(at)).attr('y', y(perToken(at)[key]) + dy).attr('class', 'lbl').style('font-size', '11px').style('fill', colr).text(txt);
      lab('weights', 'var(--gemm-s)', 'weight GEMMs ≈ 2 × 40B params', 300, -8);
      lab('attn', 'var(--mm-s)', 'attention on ≤ 2,048 keys, 78 layers', 6000, -8);
      lab('idx', 'var(--route-s)', 'indexer, 21 layers', 300, 16);
      const Lc = Math.max(256, c.L), pt = perToken(Lc);
      body.append('circle').attr('cx', x(Lc)).attr('cy', y(pt.glm)).attr('r', 5).style('fill', 'var(--ink)');
      body.append('text').attr('x', Math.min(x(Lc) + 8, W - 120)).attr('y', y(pt.glm) - 8).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(pt.glm, 'FLOP'));
    }
    function expertCharts(c) {
      const Tc = Math.max(1, c.T), TM = Math.pow(2, 17);
      const Ts = d3.range(0, 61).map(i => Math.pow(2, i / 60 * 17));
      {
        const { W, H, m, gx, gy, body } = ex;
        const x = d3.scaleLog().domain([1, TM]).range([m.l, W - m.r]);
        const y = d3.scaleLinear().domain([0, 256]).range([H - m.b, m.t]);
        gx.call(d3.axisBottom(x).tickValues([1, 8, 64, 512, 4096, 32768]).tickFormat(d3.format('~s')));
        gy.call(d3.axisLeft(y).tickValues([0, 64, 128, 192, 256]));
        body.selectAll('*').remove();
        body.append('path').attr('d', d3.line().x(T => x(T)).y(T => y(K.uniqExperts(T)))(Ts)).style('fill', 'none').style('stroke', 'var(--route-s)').style('stroke-width', 2.5);
        const u = K.uniqExperts(Tc);
        body.append('circle').attr('cx', x(Math.min(Tc, TM))).attr('cy', y(u)).attr('r', 5).style('fill', 'var(--accent)');
        body.append('text').attr('x', m.l + 8).attr('y', m.t - 8).attr('class', 'lbl').style('font-size', '11.5px')
          .text('T = ' + F.int(Tc) + ': ' + u.toFixed(1) + ' experts → ' + F.si(u * P.expert, 'B') + ' of FP8 expert weights per layer');
      }
      {
        const { W, H, m, gx, gy, body } = ai;
        const x = d3.scaleLog().domain([1, TM]).range([m.l, W - m.r]);
        const rows = T => T * C.topk / K.uniqExperts(T);
        const need = HW.ridgeFp8 / 2;
        const y = d3.scaleLog().domain([1, Math.max(rows(TM), need) * 1.5]).range([H - m.b, m.t]);
        gx.call(d3.axisBottom(x).tickValues([1, 8, 64, 512, 4096, 32768]).tickFormat(d3.format('~s')));
        gy.call(d3.axisLeft(y).tickValues(logTicks(1, y.domain()[1])).tickFormat(d3.format('~s')));
        body.selectAll('*').remove();
        body.append('rect').attr('x', m.l).attr('width', W - m.r - m.l).attr('y', m.t).attr('height', y(need) - m.t).style('fill', 'var(--mm-s)').style('opacity', 0.1);
        body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(need)).attr('y2', y(need)).style('stroke', 'var(--mm-s)').style('stroke-dasharray', '5 4');
        body.append('text').attr('x', W - m.r).attr('y', y(need) - 5).attr('text-anchor', 'end').style('font-size', '10.5px').text('≈ ' + Math.round(need) + ' rows: compute-bound on an ' + HW.name + ' (FP8)');
        body.append('path').attr('d', d3.line().x(T => x(T)).y(T => y(rows(T)))(Ts)).style('fill', 'none').style('stroke', 'var(--gemm-s)').style('stroke-width', 2.5);
        body.append('circle').attr('cx', x(Math.min(Tc, TM))).attr('cy', y(rows(Math.min(Tc, TM)))).attr('r', 5).style('fill', 'var(--accent)');
        body.append('text').attr('x', m.l + 8).attr('y', m.t - 8).attr('class', 'lbl').style('font-size', '11.5px')
          .text('T = ' + F.int(Tc) + ': ' + rows(Tc).toFixed(1) + ' rows per expert → ' + (2 * rows(Tc)).toFixed(0) + ' FLOP per weight byte');
      }
    }
    function stats(c) {
      const pt = perToken(c.L);
      const dec = G.modelCost(ctxOf(c.B, 1, c.L)).total;
      const pre = G.modelCost(ctxOf(c.B, c.L, c.L)).total;
      const cb = M.cacheBytes(c.B, c.L);
      $('#mm-stats').innerHTML =
        tile(F.si(P.bytes, 'B'), 'weights of the main model (FP8)', 'FP8 matrices + fp32 block scales + bf16 embedding, head, norms and routers. With the MTP layer: 756 GB on disk; in bf16: 1.5 TB.') +
        tile(F.si(cb, 'B'), 'inference cache now', 'B × L = ' + F.int(c.B * c.L) + ' tokens × 95.2 kB in bf16 · ' + (cb / (8 * HW.mem) * 100).toPrecision(2) + '% of 8 × ' + HW.name + ' · half that with an FP8 cache') +
        tile(F.si(pt.glm, 'FLOP'), 'per generated token at L = ' + F.int(c.L), F.si(pt.weights, 'FLOP') + ' weight GEMMs + ' + F.si(pt.attn, 'FLOP') + ' attention + ' + F.si(pt.idx, 'FLOP') + ' indexer') +
        tile(F.si(dec.w, 'B'), 'weights read per decode step', 'for B = ' + F.int(c.B) + ': attention + dense FFN + head + ' + K.uniqExperts(c.B).toFixed(1) + ' experts per MoE layer · ' + (dec.flops / (dec.w + dec.a)).toFixed(1) + ' FLOP/B') +
        tile(F.si(pre.flops, 'FLOP'), 'to prefill B × L tokens', F.si(pre.flops / (c.B * c.L), 'FLOP') + ' per prompt token (sparse attention, causal indexer)') +
        tile(F.time(Math.max(dec.flops / HW.fp8, (dec.w + dec.a) / HW.hbm) / 8), 'decode step, 8 × ' + HW.name + ' lower bound', 'weights and FLOPs split evenly over 8 GPUs at peak bandwidth; real systems add communication');
    }
    function table(c) {
      const isFull = kind === 'dense' ? true : full;
      document.querySelectorAll('#mm-idx button').forEach(b => { b.disabled = kind === 'dense'; });
      const ids = G.layerOps(kind, c, isFull);
      const rows = ids.map(id => ({ id, inf: G.info[id], k: G.cost[id](c) })).filter(r => r.k.flops || r.k.w || r.k.a);
      const tot = K.sum(rows.map(r => r.k));
      const maxF = d3.max(rows, r => r.k.flops) || 1;
      $('#mm-tsub').innerHTML = (kind === 'dense' ? 'Dense layer (× 3, all with an indexer)' : (isFull ? 'MoE layer with an indexer (× 18)' : 'MoE layer reusing indices (× 57)')) + ', ' + (c.mode === 'prefill' ? 'prefill of B = ' + F.int(c.B) + ' × ' + F.int(c.L) + ' tokens' : 'one decode step, B = ' + F.int(c.B) + ', L = ' + F.int(c.L)) +
        ', ' + (c.variant === 'materialised' ? 'masked dense' : 'sparse') + ' attention. Times are roofline lower bounds on one ' + HW.name + '.';
      let h = '<tr><th>operation</th><th class="num">FLOPs</th><th>share</th><th class="num">weights</th><th class="num">activations</th><th class="num">FLOP/B</th><th>bound</th><th class="num">≥ time</th></tr>';
      const tOf = r => Math.max(r.k.flops / (r.inf.prec === 'fp8' ? HW.fp8 : HW.bf16), (r.k.w + r.k.a) / HW.hbm);
      rows.forEach(r => {
        const b = r.k.w + r.k.a, tc = r.k.flops / (r.inf.prec === 'fp8' ? HW.fp8 : HW.bf16), tm = b / HW.hbm;
        h += '<tr><td>' + r.inf.title + '</td><td class="num">' + F.si(r.k.flops, '') + '</td><td class="barc"><i style="width:' + (r.k.flops / maxF * 100) + '%"></i></td><td class="num">' + F.si(r.k.w, 'B') + '</td><td class="num">' + F.si(r.k.a, 'B') + '</td><td class="num">' + (b ? (r.k.flops / b).toFixed(1) : '–') + '</td><td class="' + (!b ? 'muted">fused' : tm >= tc ? 'bound-m">memory' : 'bound-c">compute') + '</td><td class="num">' + F.time(tOf(r)) + '</td></tr>';
      });
      const tb = tot.w + tot.a;
      h += '<tr class="tot"><td>Layer total</td><td class="num">' + F.si(tot.flops, '') + '</td><td></td><td class="num">' + F.si(tot.w, 'B') + '</td><td class="num">' + F.si(tot.a, 'B') + '</td><td class="num">' + (tot.flops / tb).toFixed(1) + '</td><td></td><td class="num">' + F.time(d3.sum(rows, tOf)) + '</td></tr>';
      $('#mm-table').innerHTML = h;
    }
    return { update(c) { stats(c); kvChart(c); flChart(c); expertCharts(c); table(c); } };
  }

  // =====================================================================================
  // Parameters lab
  // =====================================================================================
  function buildParams(root) {
    root.innerHTML = `<div class="lab">
      <h1>Where the 744B parameters live</h1>
      <p class="lede">Each rectangle’s area is a share of the parameters. Switch to <b>Used per token</b> to see what a single token touches: all of attention, the indexers, the dense layers, the shared experts and the head, but only 8 of the 256 routed experts in each MoE layer.</p>
      <div class="card">
        <div class="card-h">
          <div class="seg" id="pa-mode"><button data-v="stored" class="on">Stored</button><button data-v="active">Used per token</button></div>
          <label class="chk"><input type="checkbox" id="pa-mtp"> include the MTP layer</label>
        </div>
        <div id="pa-scale" style="margin:14px 0 10px"></div>
        <svg class="chart" id="pa-tree" viewBox="0 0 1100 580"></svg>
        <div class="legend-grid" id="pa-legend" style="margin-top:10px"></div>
      </div>
      <div class="card"><h2>Parameter budget</h2><p class="sub">Exact counts from config.json, checked against the tensor shapes in the checkpoint (743,377,019,904 for the main model, 753,329,940,480 with the MTP layer). “Used per token” counts the embedding table as used; Z.ai quotes 744B total and 40B active.</p><div class="tablewrap"><table class="ops" id="pa-table"></table></div></div>
    </div>`;
    const COL = { attn: 'var(--gemm-s)', idx: 'var(--blue)', dffn: 'var(--mm-s)', routed: 'var(--route-s)', shared: 'var(--mem-s)', router: 'var(--op-s)', io: 'var(--stack-s)', norm: 'var(--faint)', mtp: 'var(--comm-s)' };
    const NAMES = { attn: 'MLA attention weights', idx: 'indexers', dffn: 'dense FFN', routed: 'routed experts', shared: 'shared experts', router: 'routers', io: 'embedding and LM head', norm: 'norms', mtp: 'MTP layer' };
    const leaf = (id, name, type, v, act) => ({ id, name, type, stored: v, active: act == null ? v : act });
    const attnLeaves = (n, pre) => [['W_DQ', P.wq_a], ['W_UQ', P.wq_b], ['W_DKV‖W_KR', P.wkv_a], ['W_UKV', P.wkv_b], ['W_O', P.wo]]
      .map(([t, v]) => leaf(pre + t, t + ' × ' + n, 'attn', v * n));
    function data(mtp) {
      const ch = [
        { id: 'io', name: 'Embedding & LM head', children: [leaf('emb', 'Embedding', 'io', P.embed), leaf('head', 'LM head', 'io', P.head)] },
        { id: 'dense', name: 'Dense layers 0–2', children: attnLeaves(3, 'd').concat([leaf('dffn', 'Dense FFN × 3', 'dffn', 3 * P.denseFfn)]) },
        { id: 'moe', name: 'MoE layers 3–77', children: attnLeaves(75, 'm').concat([
          leaf('routed', 'Routed experts 256 × 75', 'routed', C.moeLayers * P.routed, C.moeLayers * C.topk * P.expert),
          leaf('shared', 'Shared experts × 75', 'shared', C.moeLayers * P.expert),
          leaf('router', 'Routers × 75', 'router', C.moeLayers * P.gate)]) },
        { id: 'idx', name: 'Indexers × 21', children: [leaf('iq', 'wq_b × 21', 'idx', C.fullLayers * P.iq), leaf('ik', 'wk, weights_proj, k_norm × 21', 'idx', C.fullLayers * (P.ik + P.iw + P.iknorm))] },
        { id: 'norms', name: 'Norms', children: [leaf('norm', 'RMSNorm gains (all)', 'norm', C.layers * (P.attnNorms + P.layerNorms) + P.finalNorm)] },
      ];
      if (mtp) ch.push({ id: 'mtp', name: 'MTP layer', children: [
        leaf('mtpb', 'layer 78: MLA + indexer + MoE', 'mtp', P.moeLayerFull, P.moeLayerActive + P.indexer), leaf('mtpp', 'eh_proj + norms', 'mtp', P.ehProj + 3 * C.d)] });
      return { id: 'root', name: 'GLM-5.3', children: ch };
    }
    let mode = 'stored', mtp = false;
    const TW = 1100, TH = 580;
    const svg = d3.select('#pa-tree');
    const gParents = svg.append('g'), gLeaves = svg.append('g');
    function render() {
      const root = d3.hierarchy(data(mtp)).sum(d => (d.children ? 0 : d[mode])).sort((a, b) => b.value - a.value);
      d3.treemap().size([TW, TH]).paddingOuter(3).paddingTop(d => (d.depth === 1 ? 20 : 3)).paddingInner(2).round(true)(root);
      const total = root.value;
      const t = d3.transition().duration(dur(900)).ease(d3.easeCubicInOut);
      const par = gParents.selectAll('g').data(root.children, d => d.data.id);
      const pe = par.enter().append('g');
      pe.append('rect').attr('rx', 6).style('fill', 'var(--bg2)').style('stroke', 'var(--line)');
      pe.append('text').attr('class', 'lbl').style('font-size', '12px');
      par.exit().transition(t).style('opacity', 0).remove();
      const pall = pe.merge(par);
      pall.select('rect').transition(t).attr('x', d => d.x0).attr('y', d => d.y0).attr('width', d => Math.max(0, d.x1 - d.x0)).attr('height', d => Math.max(0, d.y1 - d.y0));
      pall.select('text').transition(t).attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 14)
        .text(d => (d.x1 - d.x0 > 150 ? d.data.name + ' · ' + F.params(d.value) + ' (' + (d.value / total * 100).toFixed(1) + '%)' : (d.x1 - d.x0 > 44 ? F.params(d.value) : '')));
      const leaves = gLeaves.selectAll('g').data(root.leaves(), d => d.data.id);
      const le = leaves.enter().append('g').style('cursor', 'default');
      le.append('rect').attr('rx', 4).style('stroke', 'var(--panel)').style('stroke-width', 1).attr('x', d => d.x0).attr('y', d => d.y0).attr('width', 0).attr('height', 0);
      le.append('text').attr('class', 'n lbl').style('font-size', '11.5px');
      le.append('text').attr('class', 'v mono').style('font-size', '10.5px');
      le.on('mousemove', (ev, d) => TT.show('<b>' + d.data.name + '</b><br>stored ' + F.int(d.data.stored) + '<br>used per token ' + F.int(d.data.active) + '<br>' + (d.value / total * 100).toFixed(2) + '% of the ' + (mode === 'stored' ? 'stored' : 'used') + ' total', ev))
        .on('mouseleave', () => TT.hide());
      leaves.exit().transition(t).style('opacity', 0).remove();
      const all = le.merge(leaves);
      all.select('rect').style('fill', d => COL[d.data.type]).style('fill-opacity', 0.78)
        .transition(t).attr('x', d => d.x0).attr('y', d => d.y0).attr('width', d => Math.max(0, d.x1 - d.x0)).attr('height', d => Math.max(0, d.y1 - d.y0));
      const show = d => d.x1 - d.x0 > 74 && d.y1 - d.y0 > 34;
      all.select('text.n').transition(t).attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 16).text(d => (show(d) ? d.data.name : ''));
      all.select('text.v').transition(t).attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 30).text(d => (show(d) ? F.params(d.value) + ' · ' + (d.value / total * 100).toFixed(1) + '%' : ''));
      const flat = data(mtp).children.flatMap(c => c.children);
      const sto = d3.sum(flat, d => d.stored), ac = d3.sum(flat, d => d.active);
      $('#pa-scale').innerHTML = '<div class="small" style="display:grid;grid-template-columns:170px 1fr;gap:6px 10px;align-items:center">' +
        '<span>stored <b class="mono">' + F.params(sto) + '</b></span><div style="height:14px;border-radius:7px;background:var(--stack-s);opacity:.7"></div>' +
        '<span>used per token <b class="mono">' + F.params(ac) + '</b></span><div style="height:14px;border-radius:7px;width:' + (ac / sto * 100).toFixed(2) + '%;background:var(--accent)"></div></div>' +
        '<p class="small muted">Bars are to scale: a token touches ' + (ac / sto * 100).toFixed(1) + '% of the weights. The treemap below always fills the box, showing the ' + (mode === 'stored' ? 'stored' : 'used') + ' total.</p>';
      let h = '<tr><th>block</th><th class="num">stored</th><th class="num">% stored</th><th class="num">used per token</th><th class="num">% used</th></tr>';
      flat.forEach(d => {
        h += '<tr><td>' + d.name + '</td><td class="num">' + F.int(d.stored) + '</td><td class="num">' + (d.stored / sto * 100).toFixed(2) + '%</td><td class="num">' + F.int(d.active) + '</td><td class="num">' + (d.active / ac * 100).toFixed(2) + '%</td></tr>';
      });
      h += '<tr class="tot"><td>Total' + (mtp ? ' incl. MTP' : '') + '</td><td class="num">' + F.int(sto) + '</td><td class="num">100%</td><td class="num">' + F.int(ac) + '</td><td class="num">100%</td></tr>';
      $('#pa-table').innerHTML = h;
    }
    $('#pa-legend').innerHTML = Object.keys(COL).map(k => '<div class="row"><span class="sw" style="background:' + COL[k] + ';border-color:' + COL[k] + ';opacity:.8"></span>' + NAMES[k] + '</div>').join('');
    document.querySelectorAll('#pa-mode button').forEach(b => {
      b.onclick = () => { mode = b.dataset.v; document.querySelectorAll('#pa-mode button').forEach(x => x.classList.toggle('on', x === b)); render(); };
    });
    $('#pa-mtp').onchange = e => { mtp = e.target.checked; render(); };
    render();
    return {};
  }

  window.GLM53_LABS = {
    router: lazy('router', buildRouter),
    sparse: lazy('sparse', buildSparse),
    attention: lazy('attention', buildAttention),
    memory: lazy('memory', buildMemory),
    params: lazy('params', buildParams),
  };
})();
