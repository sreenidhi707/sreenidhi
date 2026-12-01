/* DeepSeek-V3 inference explorer: interactive labs (router, attention, compute & memory, parameters). */
(function () {
  'use strict';
  const M = window.DSV3, G = window.DSV3_GRAPH, C = M.C, P = M.P, F = M.fmt, K = M.cost, HW = M.HW;
  const $ = s => document.querySelector(s);
  const reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const dur = ms => (reduce ? 0 : ms);
  const TT = {
    el() { return $('#tt'); },
    show(html, ev) { const e = this.el(); e.innerHTML = html; e.style.display = 'block'; this.move(ev); },
    move(ev) {
      const e = this.el();
      e.style.left = Math.min(window.innerWidth - e.offsetWidth - 10, ev.clientX + 14) + 'px';
      e.style.top = Math.min(window.innerHeight - e.offsetHeight - 10, ev.clientY + 14) + 'px';
    },
    hide() { $('#tt').style.display = 'none'; },
  };
  const logTicks = (a, b) => { const t = []; for (let e = Math.ceil(Math.log10(a)); e <= Math.floor(Math.log10(b)); e++) t.push(Math.pow(10, e)); return t; };
  const ctxOf = (B, S, L, variant) => ({ B, S, L, T: B * S, variant: variant || 'absorbed' });

  function lazy(id, build) {
    let api = null;
    return {
      show(c, s) { if (!api) api = build($('#view-' + id), c, s); if (api.update) api.update(c, s); if (api.enter) api.enter(); },
      update(c, s) { if (api && api.update) api.update(c, s); },
    };
  }

  // =====================================================================================
  // Router lab
  // =====================================================================================
  function buildRouter(root) {
    root.innerHTML = `<div class="lab">
      <h1>Router lab</h1>
      <p class="lede">How one MoE layer picks 8 of its 256 experts for a token, and how a frozen bias keeps the experts evenly loaded. The affinities are simulated (random scores plus a few popular experts), but every step follows <code>Gate.forward</code> in DeepSeek-V3’s reference code.</p>
      <div class="card">
        <div class="card-h">
          <div><h2>Route one token</h2><p class="sub">256 experts in 8 groups of 32, one block per group. The colour of a cell is the score used at the current step (viridis: dark = low, yellow = high). Hover a cell for its numbers.</p></div>
          <div class="btns"><button class="btn" id="rl-new">New token</button><button class="btn" id="rl-prev" title="Previous step">◀</button><button class="btn primary" id="rl-play">▶ Play</button><button class="btn" id="rl-next" title="Next step">▶|</button></div>
        </div>
        <div class="narr" id="rl-narr"></div>
        <svg class="chart" id="rl-grid" viewBox="0 0 900 410"></svg>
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
        <p class="sub">Route T simulated tokens and count how many land on each expert (n<sub>i</sub>). Without the bias, popular experts are overloaded and others sit idle. The bias used here was learned with DeepSeek’s update rule, e<sub>i</sub> ← e<sub>i</sub> − γ · sign(load<sub>i</sub> − mean load), on separate simulated tokens; the mixing weights still come from the unbiased scores.</p>
        <div class="inline-ctl">
          <label>tokens T <input type="range" id="lb-T" min="6" max="14" step="1" value="11"></label><span class="pill" id="lb-Tv"></span>
          <label class="chk"><input type="checkbox" id="lb-bias" checked> with bias e</label>
        </div>
        <svg class="chart" id="lb-hist" viewBox="0 0 900 270"></svg>
        <div class="stats" id="lb-stats"></div>
      </div>
    </div>`;

    const NE = C.experts, NG = C.groups, GS = C.groupSize;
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
      const gs = new Float64Array(NG), top2 = [];
      for (let g = 0; g < NG; g++) {
        let a = -Infinity, b = -Infinity, ia = -1, ib = -1;
        for (let j = g * GS; j < (g + 1) * GS; j++) {
          const v = sb[j];
          if (v > a) { b = a; ib = ia; a = v; ia = j; } else if (v > b) { b = v; ib = j; }
        }
        gs[g] = a + b; top2.push(ia, ib);
      }
      const keep = d3.range(NG).sort((x, y) => gs[y] - gs[x]).slice(0, C.topkGroups);
      const taken = new Uint8Array(NE), idx = [];
      for (let k = 0; k < C.topk; k++) {
        let best = -1, bv = -Infinity;
        for (const g of keep) for (let j = g * GS; j < (g + 1) * GS; j++) if (!taken[j] && sb[j] > bv) { bv = sb[j]; best = j; }
        taken[best] = 1; idx.push(best);
      }
      const raw = idx.map(i => s[i]), sum = d3.sum(raw), norm = raw.map(v => v / sum);
      return { sb, gs, top2, keep, idx, raw, sum, norm, w: norm.map(v => v * C.routeScale) };
    }
    function learnBias() {
      const r = M.mulberry32(99), toks = [];
      for (let t = 0; t < 256; t++) toks.push(scoresFrom(r).s);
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
    }

    // ---- grid drawing
    const cell = 20, gap = 2, bw = 4 * (cell + gap) - gap, gx0 = 34, gstep = 106, gy0 = 128, barBase = 112, barH = 60;
    const cx = i => gx0 + (i >> 5) * gstep + (i % 4) * (cell + gap);
    const cy = i => gy0 + ((i % 32) >> 2) * (cell + gap);
    const svg = d3.select('#rl-grid');
    const gFrames = svg.append('g'), gBars = svg.append('g'), gCells = svg.append('g'), gLines = svg.append('g'), gTop = svg.append('g');
    d3.range(NG).forEach(g => {
      gFrames.append('rect').attr('x', gx0 + g * gstep - 6).attr('y', gy0 - 6).attr('width', bw + 12).attr('height', 8 * (cell + gap) + 10).attr('rx', 7)
        .style('fill', 'none').style('stroke', 'var(--line)');
      gFrames.append('text').attr('x', gx0 + g * gstep + bw / 2).attr('y', gy0 + 8 * (cell + gap) + 18).attr('text-anchor', 'middle').text('group ' + g + ' · ' + (g * 32) + '–' + (g * 32 + 31));
    });
    gFrames.append('text').attr('x', gx0 - 6).attr('y', 30).text('group score = sum of its top-2 biased scores').style('font-size', '11px');
    const cells = gCells.selectAll('rect').data(d3.range(NE)).join('rect')
      .attr('x', cx).attr('y', cy).attr('width', cell).attr('height', cell).attr('rx', 3)
      .style('fill', 'var(--bg2)')
      .on('mousemove', (ev, i) => TT.show(cellTip(i), ev)).on('mouseleave', () => TT.hide());
    const bars = gBars.selectAll('rect').data(d3.range(NG)).join('rect')
      .attr('x', g => gx0 + g * gstep + 10).attr('width', bw - 20).attr('y', barBase).attr('height', 0).attr('rx', 3).style('fill', 'var(--blue)');
    const barLbl = gBars.selectAll('text').data(d3.range(NG)).join('text')
      .attr('x', g => gx0 + g * gstep + bw / 2).attr('y', barBase - 4).attr('text-anchor', 'middle').attr('class', 'mono lbl').style('font-size', '11px');
    const ranks = gTop.selectAll('text').data(d3.range(C.topk)).join('text')
      .attr('text-anchor', 'middle').attr('class', 'lbl').style('font', '700 11px var(--mono)').style('fill', '#fff').style('pointer-events', 'none');

    function cellTip(i) {
      const R = st.res, k = R.idx.indexOf(i);
      return '<b>expert ' + i + '</b> (group ' + (i >> 5) + ')<br>logit ' + st.lg[i].toFixed(3) + ' · s = σ(logit) ' + st.s[i].toFixed(3) +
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
    const TOTAL = 8;
    function render(animate) {
      const R = st.res, sg = st.stage;
      const t = d3.transition().duration(animate ? dur(650) : 0);
      const vals = sg === 0 ? st.lg : sg === 1 ? st.s : R.sb;
      const col = d3.scaleSequential(d3.interpolateViridis).domain(d3.extent(vals));
      const sel = new Map(R.idx.map((i, k) => [i, k]));
      const top2 = new Set(R.top2), keep = new Set(R.keep);
      cells.style('stroke', i => (sg >= 5 && sel.has(i) ? 'var(--accent)' : (sg >= 3 && sg < 5 && top2.has(i) ? 'var(--ink)' : 'none')))
        .style('stroke-width', i => (sg >= 5 && sel.has(i) ? 3 : 2));
      cells.transition(t).style('fill', i => col(vals[i]))
        .style('opacity', i => (sg >= 4 && !keep.has(i >> 5) ? 0.15 : (sg >= 5 && !sel.has(i) ? 0.45 : 1)));
      const gmax = Math.max(1e-9, d3.max(R.gs));
      bars.style('fill', g => (sg >= 4 ? (keep.has(g) ? 'var(--accent)' : 'var(--faint)') : 'var(--blue)'));
      bars.transition(t).attr('y', g => barBase - (sg >= 3 ? barH * Math.max(0, R.gs[g]) / gmax : 0)).attr('height', g => (sg >= 3 ? barH * Math.max(0, R.gs[g]) / gmax : 0));
      barLbl.transition(t).attr('y', g => barBase - (sg >= 3 ? barH * Math.max(0, R.gs[g]) / gmax : 0) - 4).text(g => (sg >= 3 ? R.gs[g].toFixed(2) : ''));
      ranks.attr('x', k => cx(R.idx[k]) + cell / 2).attr('y', k => cy(R.idx[k]) + cell / 2 + 4).text(k => (sg >= 5 ? k + 1 : ''));
      // dispatch lines
      gLines.selectAll('*').remove();
      if (sg >= 7) {
        const tx = 450, ty = 384;
        const lines = R.idx.map(i => [cx(i) + cell / 2, cy(i) + cell]);
        lines.push([820, 372]);
        lines.forEach(([x1, y1], k) => {
          const p = gLines.append('path').attr('d', 'M' + tx + ',' + (ty - 12) + ' C' + tx + ',' + (ty - 70) + ' ' + x1 + ',' + (y1 + 70) + ' ' + x1 + ',' + y1)
            .style('fill', 'none').style('stroke', k < 8 ? 'var(--accent)' : 'var(--mem-s)').style('stroke-width', 2).style('opacity', 0.85);
          const len = p.node().getTotalLength();
          p.attr('stroke-dasharray', len).attr('stroke-dashoffset', len).transition().delay(dur(k * 70)).duration(dur(700)).attr('stroke-dashoffset', 0);
        });
        gLines.append('circle').attr('cx', tx).attr('cy', ty).attr('r', 13).style('fill', 'var(--accent)');
        gLines.append('text').attr('x', tx + 20).attr('y', ty + 4).attr('class', 'lbl').text('token x [7168]');
        gLines.append('rect').attr('x', 760).attr('y', 372).attr('width', 120).attr('height', 28).attr('rx', 6).style('fill', 'var(--mem-f)').style('stroke', 'var(--mem-s)');
        gLines.append('text').attr('x', 820).attr('y', 390).attr('text-anchor', 'middle').attr('class', 'lbl').text('shared expert');
      }
      // weights chart
      const tw = d3.transition().duration(animate ? dur(700) : 0);
      if (sg < 5) setWeights(null, 'chosen at step 6', tw);
      else if (sg === 5) setWeights(R.raw, 'raw sigmoid scores s (sum ' + R.sum.toFixed(3) + ')', tw);
      else {
        setWeights(R.raw, 'raw sigmoid scores s (sum ' + R.sum.toFixed(3) + ')', d3.transition().duration(0));
        if (animate && !reduce) {
          setTimeout(() => { if (st.stage >= 6) setWeights(R.norm, '÷ sum → normalized (sum 1)', d3.transition().duration(700)); }, 700);
          setTimeout(() => { if (st.stage >= 6) setWeights(R.w, '× 2.5 → final weights (sum 2.5)', d3.transition().duration(700)); }, 1700);
        } else setWeights(R.w, '× 2.5 → final weights (sum 2.5)', d3.transition().duration(0));
      }
      narr.innerHTML = '<b class="stepn">' + (sg + 1) + ' / ' + TOTAL + '</b>' + narration(sg);
      math.innerHTML = mathFor(sg);
    }
    function narration(sg) {
      const R = st.res, e = st.e;
      const kept = R.keep.slice().sort((a, b) => a - b);
      switch (sg) {
        case 0: return '<b>Logits.</b> The router GEMM gives one logit per expert: logits = h · W<sub>g</sub><sup>T</sup> → [256]. Bright cells are experts this token has a high affinity for.';
        case 1: return '<b>Sigmoid.</b> s = σ(logits) lies in (0, 1). Unlike a softmax, each expert’s affinity is independent of the others. These raw scores will become the mixing weights.';
        case 2: return st.useBias
          ? '<b>Add the bias.</b> s<sub>b</sub> = s + e. The bias was learned to push traffic away from popular experts (here it ranges from ' + d3.min(e).toFixed(3) + ' to +' + d3.max(e).toFixed(3) + '). It changes the ranking but never the weights.'
          : '<b>Bias switched off.</b> s<sub>b</sub> = s, so popular experts win more often. Turn the bias back on below to compare.';
        case 3: return '<b>Group scores.</b> In each group of 32 experts the two best biased scores (outlined) are added. Scores: ' + Array.from(R.gs).map((v, g) => 'g' + g + ' ' + v.toFixed(2)).join(', ') + '.';
        case 4: return '<b>Keep 4 of 8 groups.</b> Groups ' + kept.join(', ') + ' survive; the 128 experts in the other groups are masked to −∞. In training each group lived on one node, so a token talks to at most 4 nodes.';
        case 5: return '<b>Top-8.</b> The 8 highest s<sub>b</sub> among the 128 survivors: experts ' + R.idx.join(', ') + ' (numbered by rank).';
        case 6: return '<b>Mixing weights.</b> Take the raw s of the 8 winners (sum ' + R.sum.toFixed(3) + '), divide by their sum and multiply by 2.5. Final weights: ' + R.w.map(v => v.toFixed(3)).join(', ') + '.';
        default: return '<b>Dispatch.</b> The token’s hidden vector goes to its 8 routed experts and to the shared expert. Their outputs come back weighted by w (the shared expert with weight 1) and are summed.';
      }
    }
    function mathFor(sg) {
      const R = st.res, i0 = R.idx[0];
      const rows = [
        'logits[i] = Σ<sub>c</sub> h[c] · W<sub>g</sub>[i, c] &nbsp;(7168 MACs × 256 experts)<br>expert ' + i0 + ': logit = ' + st.lg[i0].toFixed(4),
        's[i] = 1 / (1 + e<sup>−logit[i]</sup>)<br>expert ' + i0 + ': s = ' + st.s[i0].toFixed(4),
        's<sub>b</sub>[i] = s[i] + e[i]<br>expert ' + i0 + ': ' + st.s[i0].toFixed(4) + ' + (' + (st.useBias ? st.e[i0].toFixed(4) : '0') + ') = ' + R.sb[i0].toFixed(4),
        'score[g] = top1(s<sub>b</sub>[g]) + top2(s<sub>b</sub>[g])<br>best group: ' + R.keep[0] + ' → ' + R.gs[R.keep[0]].toFixed(4),
        'keep = top-4(score) = {' + R.keep.slice().sort((a, b) => a - b).join(', ') + '}<br>s<sub>b</sub>[i] = −∞ for i outside kept groups',
        'idx = top-8(s<sub>b</sub>) = [' + R.idx.join(', ') + ']',
        'w = 2.5 · s[idx] / Σ s[idx]<br>= 2.5 · [' + R.raw.map(v => v.toFixed(3)).join(', ') + '] / ' + R.sum.toFixed(3) + '<br>Σ w = ' + d3.sum(R.w).toFixed(3),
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
        st.timer = setTimeout(tick, dur(st.stage === 6 ? 3400 : 2500) || 1200);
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
      .call(d3.axisBottom(hx).tickValues(d3.range(0, NE, 32)).tickFormat(d => 'expert ' + d));
    const gcol = d3.schemeTableau10;
    const hBars = hsvg.append('g').selectAll('rect').data(d3.range(NE)).join('rect').attr('x', i => hx(i)).attr('width', hx.bandwidth())
      .attr('y', HH - hm.b).attr('height', 0).style('fill', i => gcol[i >> 5]).style('opacity', 0.85)
      .on('mousemove', (ev, i) => TT.show('<b>expert ' + i + '</b> (group ' + (i >> 5) + ')<br>n<sub>i</sub> = ' + st.load[i] + ' tokens', ev)).on('mouseleave', () => TT.hide());
    const meanLine = hsvg.append('line').style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4');
    const meanLbl = hsvg.append('text').attr('class', 'lbl').attr('text-anchor', 'end');
    function runLB() {
      const T = Math.pow(2, st.lbExp);
      $('#lb-Tv').textContent = 'T = ' + F.int(T) + ' tokens → ' + F.int(T * 8) + ' expert slots';
      const r = M.mulberry32(555), load = new Float64Array(NE);
      for (let t = 0; t < T; t++) for (const i of routeTok(scoresFrom(r).s, st.lbBias ? st.e : null).idx) load[i]++;
      st.load = load;
      const mean = T * C.topk / NE, mx = d3.max(load);
      hy.domain([0, Math.max(mx, mean * 1.5) * 1.05]);
      hAxis.transition().duration(dur(500)).call(d3.axisLeft(hy).ticks(5));
      hBars.transition().duration(dur(700)).attr('y', i => hy(load[i])).attr('height', i => hy(0) - hy(load[i]));
      meanLine.transition().duration(dur(700)).attr('x1', hm.l).attr('x2', HW_ - hm.r).attr('y1', hy(mean)).attr('y2', hy(mean));
      meanLbl.transition().duration(dur(700)).attr('x', HW_ - hm.r).attr('y', hy(mean) - 5).text('mean 8T / 256 = ' + F.int(mean));
      const sd = Math.sqrt(d3.mean(load, v => (v - mean) * (v - mean)));
      const idle = load.filter(v => v === 0).length;
      const tile = (v, k, d) => '<div class="stat"><div class="v">' + v + '</div><div class="k">' + k + '</div>' + (d ? '<div class="d">' + d + '</div>' : '') + '</div>';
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
  // Attention lab
  // =====================================================================================
  function buildAttention(root) {
    root.innerHTML = `<div class="lab">
      <h1>Attention lab</h1>
      <p class="lede">Multi-head Latent Attention from four angles: what it caches, how prefill differs from decode, why the up-projections can be folded away, and how positions are encoded. Charts follow the context length in the toolbar.</p>
      <div class="card">
        <h2>What each token leaves behind</h2>
        <p class="sub">Per token and per layer, the cache must hold everything later tokens will need. MLA keeps a 512-dim latent and one shared 64-dim RoPE key. Ordinary multi-head attention with the same 128 heads would keep every head’s key and value.</p>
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
          <div><h2>RoPE frequencies and YaRN</h2><p class="sub">The 64 RoPE dims form 32 pairs; pair j turns by p · θ<sub>j</sub> radians at position p. Dashed hand: the original frequency θ<sub>j</sub> = 10000<sup>−2j/64</sup>. Solid hand: the YaRN frequency DeepSeek-V3 uses at inference.</p></div>
          <div class="btns"><button class="btn primary" id="rp-play">▶ Play</button>
            <select id="rp-speed" class="btn" aria-label="Speed"><option value="1">1 token / frame</option><option value="16" selected>16 tokens / frame</option><option value="256">256 tokens / frame</option><option value="4096">4096 tokens / frame</option></select></div>
        </div>
        <div class="inline-ctl"><label>position p <input type="range" id="rp-pos" min="0" max="1000" value="0" style="width:320px"></label><span class="pill" id="rp-posv"></span></div>
        <svg class="chart" id="rp-dials" viewBox="0 0 900 450"></svg>
        <h3>Wavelength of each pair: tokens per full turn</h3>
        <svg class="chart" id="rp-wl" viewBox="0 0 900 290"></svg>
      </div>
    </div>`;

    // ---- cache bars
    const cacheRows = [
      { k: 'Multi-head attention with the same 128 heads: K 192 + V 128 per head', v: C.mhaVals, col: 'var(--comm-s)' },
      { k: 'Grouped-query attention with 8 KV heads of 128 (a common dense-model layout, for scale)', v: C.gqa8Vals, col: 'var(--route-s)' },
      { k: 'MLA: 512-dim latent + 64-dim RoPE key', v: C.cacheVals, col: 'var(--mem-s)' },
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
        ['scores tensor', ph < 0 ? '–' : '[B, ' + S + ', 128, ' + L + ']'],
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
        '<p>Both forms also do work that grows with S alone. Absorbed: q<sub>nope</sub> · W<sub>UK</sub> and o′ · W<sub>UV</sub>, 2 × 128 × 128 × 512 multiply-adds per token. Materialised: expanding L latents, 512 × 32,768 multiply-adds per key. These two are the same size per token, so when the step covers the whole context (S = L) materialised always wins; when a few new tokens attend to a long cache (decode, or a short chunk after a long prefix) absorbed wins.</p>' +
        (cross ? '<p>Break-even here: S ≈ ' + Math.round(cross) + ' new tokens against ' + F.int(L) + ' keys. With L ≫ S the break-even tends to 32,768 · 512 / (128 · 768) ≈ 171.</p>' : '') +
        '<p class="muted small">Memory traffic favours absorbed attention even more: it streams 576 bf16 values per cached token once for all 128 heads, while the materialised form writes and reads 40,960 values per token.</p>';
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
        mat(60, L, 512, 'c<KV>', 'L × 512', 'var(--mem-s)'); op(60, '·'); mat(60, 512, 128, 'W_UK^T', '512 × 128', 'var(--gemm-s)'); op(60, '='); mat(60, L, 128, 'K', 'L × 128', 'var(--op-s)');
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
    $('#wa-replay').onclick = () => waDraw(window.DSV3_APP.ctx());

    // ---- RoPE / YaRN
    const Y = M.yarn();
    const region = f => (f.ramp <= 0 ? 'kept' : f.ramp >= 1 ? 'interp' : 'blend');
    const RC = { kept: 'var(--blue)', blend: 'var(--mem-s)', interp: 'var(--accent)' };
    const dials = d3.select('#rp-dials');
    const dg = dials.selectAll('g.dial').data(Y.freqs).join('g').attr('class', 'dial')
      .attr('transform', f => 'translate(' + (56 + (f.j % 8) * 112) + ',' + (60 + Math.floor(f.j / 8) * 100) + ')');
    const R = 33;
    dg.append('circle').attr('r', R).style('fill', 'var(--bg)').style('stroke', f => RC[region(f)]).style('stroke-width', 1.5);
    dg.append('line').attr('x1', R - 5).attr('x2', R).style('stroke', 'var(--faint)');
    const hand0 = dg.append('line').style('stroke', 'var(--faint)').style('stroke-width', 1.5).style('stroke-dasharray', '3 3');
    const hand1 = dg.append('line').style('stroke', f => RC[region(f)]).style('stroke-width', 3).style('stroke-linecap', 'round');
    dg.append('circle').attr('r', 3).style('fill', 'var(--ink)');
    dg.append('text').attr('y', R + 14).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '10px').text(f => 'j=' + f.j + ' · λ′ ' + F.si(f.wl2, '').trim());
    dg.on('mousemove', (ev, f) => TT.show('<b>pair j = ' + f.j + '</b> (dims ' + 2 * f.j + ', ' + (2 * f.j + 1) + ')<br>θ = ' + f.theta.toExponential(3) + ' rad/token, wavelength ' + F.si(f.wl, '') + 'tokens<br>YaRN θ′ = ' + f.theta2.toExponential(3) + ', wavelength ' + F.si(f.wl2, '') + 'tokens<br>' +
      (region(f) === 'kept' ? 'kept: turns ≥ 32 times within 4K tokens' : region(f) === 'interp' ? 'interpolated: θ / 40' : 'blended: ramp ' + f.ramp.toFixed(2)), ev)).on('mouseleave', () => TT.hide());
    const lgd = dials.append('g').attr('transform', 'translate(10,432)');
    [['kept', 'pairs 0–' + Y.low + ': frequency unchanged'], ['blend', 'pairs ' + (Y.low + 1) + '–' + (Y.high - 1) + ': blended'], ['interp', 'pairs ' + Y.high + '–31: slowed 40×']].forEach((d, i) => {
      lgd.append('rect').attr('x', i * 260).attr('y', -9).attr('width', 12).attr('height', 12).attr('rx', 3).style('fill', RC[d[0]]);
      lgd.append('text').attr('x', i * 260 + 18).attr('y', 1).text(d[1]);
    });
    const rp = { p: 0, timer: null };
    function setPos(p) {
      rp.p = p;
      const hand = (sel, key) => sel.each(function (f) {
        const a = (p * f[key]) % (2 * Math.PI);
        d3.select(this).attr('x2', (R - 6) * Math.cos(a)).attr('y2', -(R - 6) * Math.sin(a));
      });
      hand(hand0, 'theta'); hand(hand1, 'theta2');
      $('#rp-posv').textContent = 'p = ' + F.int(p);
    }
    const posFromSlider = v => (v <= 0 ? 0 : Math.round(Math.exp(v / 1000 * Math.log(C.maxPos - 1))));
    $('#rp-pos').oninput = e => { stopRope(); setPos(posFromSlider(+e.target.value)); };
    function stopRope() { if (rp.timer) { rp.timer.stop(); rp.timer = null; } $('#rp-play').textContent = '▶ Play'; }
    $('#rp-play').onclick = () => {
      if (rp.timer) { stopRope(); return; }
      $('#rp-play').textContent = '❚❚ Pause';
      rp.timer = d3.timer(() => {
        const sp = +$('#rp-speed').value;
        let p = rp.p + sp;
        if (p >= C.maxPos) p = 0;
        setPos(p);
        $('#rp-pos').value = p <= 0 ? 0 : Math.round(Math.log(p) / Math.log(C.maxPos - 1) * 1000);
      });
    };
    setPos(0);
    // wavelengths
    const WL = d3.select('#rp-wl'), WW = 900, WH = 290, wm = { l: 58, r: 14, t: 14, b: 38 };
    const wxs = d3.scaleBand().domain(d3.range(32)).range([wm.l, WW - wm.r]).padding(0.2);
    const wys = d3.scaleLog().domain([3, 4e6]).range([WH - wm.b, wm.t]);
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (WH - wm.b) + ')').call(d3.axisBottom(wxs).tickValues(d3.range(0, 32, 2)));
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(' + wm.l + ',0)').call(d3.axisLeft(wys).tickValues([10, 100, 1e3, 1e4, 1e5, 1e6]).tickFormat(d3.format('~s')));
    WL.append('text').attr('x', (WW + wm.l) / 2).attr('y', WH - 4).attr('text-anchor', 'middle').text('pair index j');
    [[C.origCtx, 'pre-training context 4,096'], [C.maxPos, 'max position 163,840']].forEach(d => {
      WL.append('line').attr('x1', wm.l).attr('x2', WW - wm.r).attr('y1', wys(d[0])).attr('y2', wys(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4').style('opacity', 0.6);
      WL.append('text').attr('x', wm.l + 6).attr('y', wys(d[0]) - 5).attr('class', 'lbl').style('font-size', '11px').text(d[1]);
    });
    WL.append('g').selectAll('rect').data(Y.freqs).join('rect').attr('x', f => wxs(f.j)).attr('width', wxs.bandwidth() / 2)
      .attr('y', f => wys(f.wl)).attr('height', f => wys(3) - wys(f.wl)).style('fill', 'var(--faint)').style('opacity', 0.6);
    WL.append('g').selectAll('rect').data(Y.freqs).join('rect').attr('x', f => wxs(f.j) + wxs.bandwidth() / 2).attr('width', wxs.bandwidth() / 2)
      .attr('y', f => wys(f.wl2)).attr('height', f => wys(3) - wys(f.wl2)).style('fill', f => RC[region(f)])
      .on('mousemove', (ev, f) => TT.show('<b>j = ' + f.j + '</b><br>original wavelength ' + F.si(f.wl, '') + 'tokens<br>YaRN wavelength ' + F.si(f.wl2, '') + 'tokens', ev)).on('mouseleave', () => TT.hide());
    WL.append('text').attr('x', WW - wm.r).attr('y', wm.t + 4).attr('text-anchor', 'end').text('grey: original · coloured: YaRN (θ = 10,000, factor 40, β_fast 32, β_slow 1)');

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
      <p class="lede">What one forward step costs at the toolbar settings (phase, batch B, context L): weights, KV cache, FLOPs and bytes, from the same per-operation formulas the diagrams use. Numbers are idealized: no parallelism overheads and uniform expert routing.</p>
      <div class="stats" id="mm-stats"></div>
      <div class="row2" style="margin-top:18px">
        <div class="card"><h2>KV cache versus context</h2><p class="sub">Total cache for the current batch B, all 61 layers, bf16. MLA against two conventional layouts with the same depth.</p><svg class="chart" id="mm-kv" viewBox="0 0 560 330"></svg></div>
        <div class="card"><h2>FLOPs per generated token</h2><p class="sub">One decode step for one sequence: weight GEMMs cost the same at any context, attention grows linearly with L.</p><svg class="chart" id="mm-fl" viewBox="0 0 560 330"></svg></div>
      </div>
      <div class="card">
        <h2>How many experts does a step touch?</h2>
        <p class="sub">Each token uses 8 of 256 routed experts per MoE layer. With T tokens in the step, about 256 · (1 − (248/256)<sup>T</sup>) distinct experts are touched, and every touched expert’s 44M weights must be read. Their GEMMs only become compute-bound once an expert gets a few hundred rows, which is why DeepSeek serves decode with large batches and one expert per GPU.</p>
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
      b.onclick = () => { kind = b.dataset.v; document.querySelectorAll('#mm-kind button').forEach(x => x.classList.toggle('on', x === b)); table(window.DSV3_APP.ctx()); };
    });

    function chart(sel, W, H, m) {
      const svg = d3.select(sel);
      return { svg, W, H, m, gx: svg.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (H - m.b) + ')'), gy: svg.append('g').attr('class', 'axis').attr('transform', 'translate(' + m.l + ',0)'), body: svg.append('g') };
    }
    const kv = chart('#mm-kv', 560, 330, { l: 62, r: 16, t: 16, b: 40 });
    const fl = chart('#mm-fl', 560, 330, { l: 62, r: 16, t: 16, b: 40 });
    const ex = chart('#mm-ex', 560, 300, { l: 50, r: 16, t: 26, b: 40 });
    const ai = chart('#mm-ai', 560, 300, { l: 56, r: 16, t: 26, b: 40 });
    [[kv, 'context length L (tokens, log)', 'KV cache (log)'], [fl, 'context length L (tokens, log)', 'FLOPs per token (log)'],
      [ex, 'tokens T in the step (log)', 'distinct experts per MoE layer'], [ai, 'tokens T in the step (log)', 'rows per touched expert (log)']].forEach(([ch, xl, yl]) => {
      ch.svg.append('text').attr('x', (ch.W + ch.m.l) / 2).attr('y', ch.H - 5).attr('text-anchor', 'middle').text(xl);
      ch.svg.append('text').attr('transform', 'translate(13,' + (ch.H / 2) + ') rotate(-90)').attr('text-anchor', 'middle').text(yl);
    });

    function kvChart(c) {
      const { svg, W, H, m, gx, gy, body } = kv;
      const x = d3.scaleLog().domain([256, C.maxPos]).range([m.l, W - m.r]);
      const series = [['MHA, 128 heads', C.mhaVals, 'var(--comm-s)'], ['GQA, 8 KV heads', C.gqa8Vals, 'var(--route-s)'], ['MLA', C.cacheVals, 'var(--mem-s)']];
      const bytes = (v, L) => c.B * L * v * 2 * C.layers;
      const y = d3.scaleLog().domain([bytes(C.cacheVals, 256) * 0.5, Math.max(bytes(C.mhaVals, C.maxPos) * 2, 2e12)]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues([256, 1024, 4096, 16384, 65536, 163840]).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
      body.selectAll('*').remove();
      [[80e9, 'one 80 GB GPU'], [640e9, '8 GPUs (640 GB)']].forEach(d => {
        if (d[0] < y.domain()[0] || d[0] > y.domain()[1]) return;
        body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(d[0])).attr('y2', y(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.5);
        body.append('text').attr('x', W - m.r).attr('y', y(d[0]) - 4).attr('text-anchor', 'end').style('font-size', '10.5px').text(d[1]);
      });
      const Ls = d3.range(0, 41).map(i => Math.exp(Math.log(256) + i / 40 * (Math.log(C.maxPos) - Math.log(256))));
      series.forEach(([name, v, col], k) => {
        body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(bytes(v, L)))(Ls)).style('fill', 'none').style('stroke', col).style('stroke-width', 2.5);
        body.append('text').attr('x', x(320)).attr('y', y(bytes(v, 320)) - 7).attr('class', 'lbl').style('font-size', '11px').style('fill', col).text(name);
        const Lc = Math.max(256, c.L);
        body.append('circle').attr('cx', x(Lc)).attr('cy', y(bytes(v, Lc))).attr('r', 4.5).style('fill', col);
        if (k === 2) body.append('text').attr('x', x(Lc) + 8).attr('y', y(bytes(v, Lc)) + 14).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(bytes(v, c.L), 'B'));
      });
      body.append('line').attr('x1', x(Math.max(256, c.L))).attr('x2', x(Math.max(256, c.L))).attr('y1', m.t).attr('y2', H - m.b).style('stroke', 'var(--blue)').style('opacity', 0.5);
    }
    function flChart(c) {
      const { W, H, m, gx, gy, body } = fl;
      const x = d3.scaleLog().domain([64, C.maxPos]).range([m.l, W - m.r]);
      const Ls = d3.range(0, 41).map(i => Math.exp(Math.log(64) + i / 40 * (Math.log(C.maxPos) - Math.log(64))));
      const one = L => ctxOf(1, 1, L, 'absorbed');
      const tot = L => modelCost(one(L)).total.flops, att = L => attnCore(one(L));
      const y = d3.scaleLog().domain([att(64) * 0.6, tot(C.maxPos) * 1.5]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues([64, 256, 1024, 4096, 16384, 65536, 163840]).tickFormat(d3.format('~s')));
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
      body.append('text').attr('x', x(70)).attr('y', y(tot(64) - att(64)) - 8).attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--gemm-s)').text('weight GEMMs ≈ 2 × 37B params');
      body.append('text').attr('x', x(70)).attr('y', y(att(64)) - 8).attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--mm-s)').text('attention core (absorbed MLA)');
      const Lc = Math.max(64, c.L);
      body.append('circle').attr('cx', x(Lc)).attr('cy', y(tot(Lc))).attr('r', 5).style('fill', 'var(--ink)');
      body.append('text').attr('x', Math.min(x(Lc) + 8, W - 120)).attr('y', y(tot(Lc)) - 8).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(tot(Lc), 'FLOP'));
    }
    function expertCharts(c) {
      const Tc = Math.max(1, c.T);
      const Ts = d3.range(0, 61).map(i => Math.pow(2, i / 60 * 17));
      // distinct experts
      {
        const { W, H, m, gx, gy, body } = ex;
        const x = d3.scaleLog().domain([1, Math.pow(2, 17)]).range([m.l, W - m.r]);
        const y = d3.scaleLinear().domain([0, 256]).range([H - m.b, m.t]);
        gx.call(d3.axisBottom(x).tickValues([1, 8, 64, 512, 4096, 32768]).tickFormat(d3.format('~s')));
        gy.call(d3.axisLeft(y).tickValues([0, 64, 128, 192, 256]));
        body.selectAll('*').remove();
        body.append('path').attr('d', d3.line().x(T => x(T)).y(T => y(K.uniqExperts(T)))(Ts)).style('fill', 'none').style('stroke', 'var(--route-s)').style('stroke-width', 2.5);
        const u = K.uniqExperts(Tc);
        body.append('circle').attr('cx', x(Math.min(Tc, Math.pow(2, 17)))).attr('cy', y(u)).attr('r', 5).style('fill', 'var(--accent)');
        body.append('text').attr('x', m.l + 8).attr('y', m.t - 8).attr('class', 'lbl').style('font-size', '11.5px')
          .text('T = ' + F.int(Tc) + ': ' + u.toFixed(1) + ' experts → ' + F.si(u * P.expert, 'B') + ' of expert weights per layer');
      }
      // rows per expert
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
        body.append('text').attr('x', W - m.r).attr('y', y(need) - 5).attr('text-anchor', 'end').style('font-size', '10.5px').text('≈ ' + Math.round(need) + ' rows: compute-bound on an H800 (FP8)');
        body.append('path').attr('d', d3.line().x(T => x(T)).y(T => y(rows(T)))(Ts)).style('fill', 'none').style('stroke', 'var(--gemm-s)').style('stroke-width', 2.5);
        body.append('circle').attr('cx', x(Math.min(Tc, Math.pow(2, 17)))).attr('cy', y(rows(Math.min(Tc, Math.pow(2, 17))))).attr('r', 5).style('fill', 'var(--accent)');
        body.append('text').attr('x', m.l + 8).attr('y', m.t - 8).attr('class', 'lbl').style('font-size', '11.5px')
          .text('T = ' + F.int(Tc) + ': ' + rows(Tc).toFixed(1) + ' rows per expert → ' + (2 * rows(Tc)).toFixed(0) + ' FLOP per weight byte');
      }
    }
    function stats(c) {
      const tile = (v, k, d) => '<div class="stat"><div class="v">' + v + '</div><div class="k">' + k + '</div>' + (d ? '<div class="d">' + d + '</div>' : '') + '</div>';
      const kvBytes = c.B * c.L * C.cacheBytesTok;
      const one = ctxOf(1, 1, c.L, 'absorbed');
      const perTok = modelCost(one).total.flops, attTok = attnCore(one);
      const dec = modelCost(ctxOf(c.B, 1, c.L, 'absorbed')).total;
      const pre = modelCost(ctxOf(c.B, c.L, c.L, 'materialised')).total;
      const mtpBytes = P.moeLayer + 2 * (P.ehProj + P.embed + P.head);
      $('#mm-stats').innerHTML =
        tile(F.si(P.bytes, 'B'), 'weights of the main model', 'FP8 matrices + fp32 block scales + bf16 embedding, head, norms and routers. MTP adds ≈ ' + F.si(mtpBytes, 'B') + '.') +
        tile(F.si(kvBytes, 'B'), 'KV cache now', 'B × L = ' + F.int(c.B * c.L) + ' tokens × 70.3 kB · ' + (kvBytes / 640e9 * 100).toPrecision(2) + '% of an 8 × 80 GB node') +
        tile(F.si(perTok, 'FLOP'), 'per generated token at L = ' + F.int(c.L), F.si(perTok - attTok, 'FLOP') + ' weight GEMMs + ' + F.si(attTok, 'FLOP') + ' attention') +
        tile(F.si(dec.w, 'B'), 'weights read per decode step', 'for B = ' + F.int(c.B) + ': attention + dense FFN + head + ' + K.uniqExperts(c.B).toFixed(1) + ' experts per MoE layer · ' + (dec.flops / (dec.w + dec.a)).toFixed(1) + ' FLOP/B') +
        tile(F.si(pre.flops, 'FLOP'), 'to prefill B × L tokens', F.si(pre.flops / (c.B * c.L), 'FLOP') + ' per prompt token (materialised attention, causal)') +
        tile(F.time(Math.max(dec.flops / HW.fp8, (dec.w + dec.a) / HW.hbm) / 8), 'decode step, 8 × H800 lower bound', 'weights and FLOPs split evenly over 8 GPUs at peak bandwidth; real systems add communication');
    }
    function table(c) {
      const ids = G.layerOps(kind, c.variant);
      const rows = ids.map(id => ({ id, inf: G.info[id], k: G.cost[id](c) })).filter(r => r.k.flops || r.k.w || r.k.a);
      const tot = K.sum(rows.map(r => r.k));
      const maxF = d3.max(rows, r => r.k.flops) || 1;
      $('#mm-tsub').innerHTML = (kind === 'dense' ? 'Dense layer (× 3)' : 'MoE layer (× 58)') + ', ' + (c.mode === 'prefill' ? 'prefill of B = ' + F.int(c.B) + ' × ' + F.int(c.L) + ' tokens' : 'one decode step, B = ' + F.int(c.B) + ', L = ' + F.int(c.L)) +
        ', ' + c.variant + ' attention. Times are roofline lower bounds on one H800.';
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
      <h1>Where the 671B parameters live</h1>
      <p class="lede">Each rectangle’s area is a share of the parameters. Switch to <b>Used per token</b> to see what a single token touches: all of attention, the dense layers, the shared experts and the head, but only 8 of the 256 routed experts in each MoE layer.</p>
      <div class="card">
        <div class="card-h">
          <div class="seg" id="pa-mode"><button data-v="stored" class="on">Stored</button><button data-v="active">Used per token</button></div>
          <label class="chk"><input type="checkbox" id="pa-mtp"> include the MTP module</label>
        </div>
        <div id="pa-scale" style="margin:14px 0 10px"></div>
        <svg class="chart" id="pa-tree" viewBox="0 0 1100 580"></svg>
        <div class="legend-grid" id="pa-legend" style="margin-top:10px"></div>
      </div>
      <div class="card"><h2>Parameter budget</h2><p class="sub">Exact counts from config.json. “Used per token” counts the embedding row lookup as used, like DeepSeek’s 37B figure.</p><div class="tablewrap"><table class="ops" id="pa-table"></table></div></div>
    </div>`;
    const COL = { attn: 'var(--gemm-s)', dffn: 'var(--mm-s)', routed: 'var(--route-s)', shared: 'var(--mem-s)', router: 'var(--op-s)', io: 'var(--stack-s)', norm: 'var(--faint)', mtp: 'var(--comm-s)' };
    const NAMES = { attn: 'MLA attention weights', dffn: 'dense FFN', routed: 'routed experts', shared: 'shared experts', router: 'routers', io: 'embedding and LM head', norm: 'norms', mtp: 'MTP module' };
    const attnLeaves = (n, pre) => [['W<sub>DQ</sub>', 'W_DQ', P.wq_a], ['W<sub>UQ</sub>', 'W_UQ', P.wq_b], ['W<sub>DKV</sub> ∥ W<sub>KR</sub>', 'W_DKV‖W_KR', P.wkv_a], ['W<sub>UKV</sub>', 'W_UKV', P.wkv_b], ['W<sub>O</sub>', 'W_O', P.wo]]
      .map(([h, t, v]) => ({ id: pre + t, name: t + ' × ' + n, html: h + ' × ' + n, type: 'attn', stored: v * n, active: v * n }));
    function data(mtp) {
      const ch = [
        { id: 'io', name: 'Embedding & LM head', children: [
          { id: 'emb', name: 'Embedding', type: 'io', stored: P.embed, active: P.embed },
          { id: 'head', name: 'LM head', type: 'io', stored: P.head, active: P.head }] },
        { id: 'dense', name: 'Dense layers 0–2', children: attnLeaves(3, 'd').concat([
          { id: 'dffn', name: 'Dense FFN × 3', type: 'dffn', stored: 3 * P.denseFfn, active: 3 * P.denseFfn }]) },
        { id: 'moe', name: 'MoE layers 3–60', children: attnLeaves(58, 'm').concat([
          { id: 'routed', name: 'Routed experts 256 × 58', type: 'routed', stored: C.moeLayers * P.routed, active: C.moeLayers * C.topk * P.expert },
          { id: 'shared', name: 'Shared experts × 58', type: 'shared', stored: C.moeLayers * P.expert, active: C.moeLayers * P.expert },
          { id: 'router', name: 'Routers × 58', type: 'router', stored: C.moeLayers * P.gate, active: C.moeLayers * P.gate }]) },
        { id: 'norms', name: 'Norms', children: [{ id: 'norm', name: 'RMSNorm gains (all)', type: 'norm', stored: C.layers * (P.attnNorms + P.layerNorms) + P.finalNorm, active: C.layers * (P.attnNorms + P.layerNorms) + P.finalNorm }] },
      ];
      if (mtp) ch.push({ id: 'mtp', name: 'MTP module', children: [
        { id: 'mtpb', name: 'MTP MLA + MoE layer', type: 'mtp', stored: P.moeLayer, active: P.moeLayerActive },
        { id: 'mtpp', name: 'eh_proj + norms', type: 'mtp', stored: P.ehProj + 3 * C.d, active: P.ehProj + 3 * C.d },
        { id: 'mtpc', name: 'copies of embedding & head', type: 'mtp', stored: P.embed + P.head, active: P.embed + P.head }] });
      return { id: 'root', name: 'DeepSeek-V3', children: ch };
    }
    let mode = 'stored', mtp = false;
    const TW = 1100, TH = 580;
    const svg = d3.select('#pa-tree');
    const gParents = svg.append('g'), gLeaves = svg.append('g');
    function layout() {
      const root = d3.hierarchy(data(mtp)).sum(d => (d.children ? 0 : d[mode])).sort((a, b) => b.value - a.value);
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
      const st = d3.sum(data(mtp).children.flatMap(c => c.children), d => d.stored), ac = d3.sum(data(mtp).children.flatMap(c => c.children), d => d.active);
      $('#pa-scale').innerHTML = '<div class="small" style="display:grid;grid-template-columns:150px 1fr;gap:6px 10px;align-items:center">' +
        '<span>stored <b class="mono">' + F.si(st, '') + '</b></span><div style="height:14px;border-radius:7px;background:var(--stack-s);opacity:.7"></div>' +
        '<span>used per token <b class="mono">' + F.si(ac, '') + '</b></span><div style="height:14px;border-radius:7px;width:' + (ac / st * 100).toFixed(2) + '%;background:var(--accent)"></div></div>' +
        '<p class="small muted">Bars are to scale: a token touches ' + (ac / st * 100).toFixed(1) + '% of the weights. The treemap below always fills the box, showing the ' + (mode === 'stored' ? 'stored' : 'used') + ' total.</p>';
      // table
      let h = '<tr><th>block</th><th class="num">stored</th><th class="num">% stored</th><th class="num">used per token</th><th class="num">% used</th></tr>';
      data(mtp).children.forEach(g => g.children.forEach(d => {
        h += '<tr><td>' + (d.html || d.name) + '</td><td class="num">' + F.int(d.stored) + '</td><td class="num">' + (d.stored / st * 100).toFixed(2) + '%</td><td class="num">' + F.int(d.active) + '</td><td class="num">' + (d.active / ac * 100).toFixed(2) + '%</td></tr>';
      }));
      h += '<tr class="tot"><td>Total' + (mtp ? ' incl. MTP' : '') + '</td><td class="num">' + F.int(st) + '</td><td class="num">100%</td><td class="num">' + F.int(ac) + '</td><td class="num">100%</td></tr>';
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

  window.DSV3_LABS = {
    router: lazy('router', buildRouter),
    attention: lazy('attention', buildAttention),
    memory: lazy('memory', buildMemory),
    params: lazy('params', buildParams),
  };
})();
