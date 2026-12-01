/* Qwen3.5-397B-A17B inference explorer: interactive labs (router, DeltaNet, attention, compute & memory, parameters). */
(function () {
  'use strict';
  const M = window.QW35, G = window.QW35_GRAPH, C = M.C, P = M.P, F = M.fmt, K = M.cost, HW = M.HW;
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
  const ctxOf = (B, S, L) => ({ B, S, L, T: B * S, mode: S === 1 ? 'decode' : 'prefill' });
  const tile = (v, k, d) => '<div class="stat"><div class="v">' + v + '</div><div class="k">' + k + '</div>' + (d ? '<div class="d">' + d + '</div>' : '') + '</div>';
  const logspace = (a, b, n) => d3.range(0, n + 1).map(i => Math.exp(Math.log(a) + i / n * (Math.log(b) - Math.log(a))));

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

  // =====================================================================================
  // Router lab
  // =====================================================================================
  function buildRouter(root) {
    root.innerHTML = `<div class="lab">
      <h1>Router lab</h1>
      <p class="lede">How one MoE layer picks 10 of its 512 experts for a token. The affinities are simulated (random scores plus a few popular experts), but every step follows the router in the Hugging Face implementation: one linear layer, a softmax over all experts, top-10, renormalize.</p>
      <div class="card">
        <div class="card-h">
          <div><h2>Route one token</h2><p class="sub">512 experts, one cell each. The colour of a cell is the score used at the current step (viridis: dark = low, yellow = high). Hover a cell for its numbers.</p></div>
          <div class="btns"><button class="btn" id="rl-new">New token</button><button class="btn" id="rl-prev" title="Previous step">◀</button><button class="btn primary" id="rl-play">▶ Play</button><button class="btn" id="rl-next" title="Next step">▶|</button></div>
        </div>
        <div class="narr" id="rl-narr"></div>
        <svg class="chart" id="rl-grid" viewBox="0 0 900 420"></svg>
        <div class="inline-ctl">
          <label>router confidence (logit spread) <input type="range" id="rl-sharp" min="50" max="400" value="140"></label><span class="pill" id="rl-sharpv"></span>
          <label>expert popularity skew <input type="range" id="rl-skew" min="0" max="150" value="15"></label><span class="pill" id="rl-skewv"></span>
        </div>
        <div class="row2">
          <div><h3>Mixing weights of the chosen experts</h3><svg class="chart" id="rl-w" viewBox="0 0 440 240"></svg></div>
          <div><h3>What this step computes</h3><div class="math" id="rl-math"></div></div>
        </div>
      </div>
      <div class="card">
        <h2>Load over a batch</h2>
        <p class="sub">Route T simulated tokens and count how many land on each expert (n<sub>i</sub>). Qwen3.5’s router has no balancing bias at inference; how even the load is depends entirely on what training taught the router (it used a small auxiliary balancing loss, router_aux_loss_coef = 0.001). Raise the popularity skew above to see what an unbalanced router would cost: the busiest expert sets the pace of the layer.</p>
        <div class="inline-ctl">
          <label>tokens T <input type="range" id="lb-T" min="6" max="14" step="1" value="11"></label><span class="pill" id="lb-Tv"></span>
        </div>
        <svg class="chart" id="lb-hist" viewBox="0 0 900 270"></svg>
        <div class="stats" id="lb-stats"></div>
      </div>
    </div>`;

    const NE = C.experts, TK = C.topk;
    const st = { skew: 0.15, sharp: 1.4, seed: 1, stage: 0, playing: false, timer: null, lbExp: 11 };
    function probsFrom(r) {
      const lg = new Float64Array(NE), p = new Float64Array(NE);
      let mx = -Infinity;
      for (let i = 0; i < NE; i++) { lg[i] = st.sharp * (st.pop[i] + M.gauss(r)); if (lg[i] > mx) mx = lg[i]; }
      let sum = 0;
      for (let i = 0; i < NE; i++) { p[i] = Math.exp(lg[i] - mx); sum += p[i]; }
      for (let i = 0; i < NE; i++) p[i] /= sum;
      return { lg, p };
    }
    function topk(p) {
      const idx = d3.range(NE).sort((a, b) => p[b] - p[a]).slice(0, TK);
      const raw = idx.map(i => p[i]), sum = d3.sum(raw);
      return { idx, raw, sum, w: raw.map(v => v / sum) };
    }
    function sim() {
      const r = M.mulberry32(4242);
      st.pop = new Float64Array(NE);
      for (let i = 0; i < NE; i++) st.pop[i] = M.gauss(r) * st.skew;
    }
    function token() {
      const r = M.mulberry32(1000 + st.seed * 7919);
      const o = probsFrom(r);
      st.lg = o.lg; st.p = o.p; st.res = topk(o.p);
      st.sgate = 1 / (1 + Math.exp(-M.gauss(r)));
    }

    const cw = 26, chh = 17, x0 = 2, y0 = 34;
    const cx = i => x0 + (i % 32) * 28, cy = i => y0 + Math.floor(i / 32) * 19;
    const svg = d3.select('#rl-grid');
    svg.append('text').attr('x', x0).attr('y', 20).text('expert 0 → 511, 32 per row');
    const gCells = svg.append('g'), gLines = svg.append('g'), gTop = svg.append('g');
    const cells = gCells.selectAll('rect').data(d3.range(NE)).join('rect')
      .attr('x', cx).attr('y', cy).attr('width', cw).attr('height', chh).attr('rx', 3).style('fill', 'var(--bg2)')
      .on('mousemove', (ev, i) => {
        const k = st.res.idx.indexOf(i);
        TT.show('<b>expert ' + i + '</b><br>logit ' + st.lg[i].toFixed(3) + '<br>p = ' + (st.p[i] * 100).toFixed(3) + '%' +
          (k >= 0 ? '<br><b style="color:var(--accent)">selected #' + (k + 1) + '</b>, weight ' + st.res.w[k].toFixed(3) : ''), ev);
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
    const wVal = wsvg.append('g').selectAll('text').data(d3.range(TK)).join('text').attr('x', k => wx(k) + wx.bandwidth() / 2).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '9.5px');
    const wLab = wsvg.append('g').selectAll('text').data(d3.range(TK)).join('text').attr('x', k => wx(k) + wx.bandwidth() / 2).attr('y', H - m.b + 15).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '9.5px');
    const wCap = wsvg.append('text').attr('x', m.l).attr('y', 12).attr('class', 'lbl');
    function setWeights(vals, caption, t) {
      wy.domain([0, Math.max(0.2, d3.max(st.res.w)) * 1.1]);
      wAxis.call(d3.axisLeft(wy).ticks(5));
      wBars.transition(t).attr('y', k => wy(vals ? vals[k] : 0)).attr('height', k => wy(0) - wy(vals ? vals[k] : 0));
      wVal.transition(t).attr('y', k => wy(vals ? vals[k] : 0) - 4).text(k => (vals ? vals[k].toFixed(3) : ''));
      wLab.text(k => (vals ? '#' + st.res.idx[k] : ''));
      wCap.text(caption);
    }

    const TOTAL = 5;
    function render(animate) {
      const R = st.res, sg = st.stage;
      const t = d3.transition().duration(animate ? dur(650) : 0);
      const vals = sg === 0 ? st.lg : Array.from(st.p, v => Math.log(v));
      const col = d3.scaleSequential(d3.interpolateViridis).domain(d3.extent(vals));
      const sel = new Map(R.idx.map((i, k) => [i, k]));
      cells.style('stroke', i => (sg >= 2 && sel.has(i) ? 'var(--accent)' : 'none')).style('stroke-width', 3);
      cells.transition(t).style('fill', i => col(vals[i])).style('opacity', i => (sg >= 2 && !sel.has(i) ? 0.3 : 1));
      ranks.attr('x', k => cx(R.idx[k]) + cw / 2).attr('y', k => cy(R.idx[k]) + chh / 2 + 4).text(k => (sg >= 2 ? k + 1 : ''));
      gLines.selectAll('*').remove();
      if (sg >= 4) {
        const tx = 430, ty = 396;
        R.idx.forEach((i, k) => {
          const x1 = cx(i) + cw / 2, y1 = cy(i) + chh;
          const p = gLines.append('path').attr('d', 'M' + tx + ',' + (ty - 12) + ' C' + tx + ',' + (ty - 60) + ' ' + x1 + ',' + (y1 + 50) + ' ' + x1 + ',' + y1)
            .style('fill', 'none').style('stroke', 'var(--accent)').style('stroke-width', 1 + 6 * R.w[k]).style('opacity', 0.85);
          const len = p.node().getTotalLength();
          p.attr('stroke-dasharray', len).attr('stroke-dashoffset', len).transition().delay(dur(k * 60)).duration(dur(700)).attr('stroke-dashoffset', 0);
        });
        gLines.append('path').attr('d', 'M' + (tx + 13) + ',' + ty + ' L720,' + ty).style('stroke', 'var(--mem-s)').style('stroke-width', 1 + 6 * st.sgate).style('fill', 'none');
        gLines.append('circle').attr('cx', tx).attr('cy', ty).attr('r', 13).style('fill', 'var(--accent)');
        gLines.append('text').attr('x', tx - 20).attr('y', ty + 4).attr('text-anchor', 'end').attr('class', 'lbl').text('token x [4096]');
        gLines.append('rect').attr('x', 720).attr('y', ty - 14).attr('width', 176).attr('height', 28).attr('rx', 6).style('fill', 'var(--mem-f)').style('stroke', 'var(--mem-s)');
        gLines.append('text').attr('x', 808).attr('y', ty + 4).attr('text-anchor', 'middle').attr('class', 'lbl').text('shared expert · gate ' + st.sgate.toFixed(2));
      }
      const tw = d3.transition().duration(animate ? dur(700) : 0);
      if (sg < 2) setWeights(null, 'chosen at step 3', tw);
      else if (sg === 2) setWeights(R.raw, 'softmax probabilities of the 10 winners (sum ' + R.sum.toFixed(3) + ')', tw);
      else setWeights(R.w, '÷ sum → mixing weights (sum 1)', tw);
      $('#rl-narr').innerHTML = '<b class="stepn">' + (sg + 1) + ' / ' + TOTAL + '</b>' + narration(sg);
      $('#rl-math').innerHTML = mathFor(sg);
    }
    function narration(sg) {
      const R = st.res;
      switch (sg) {
        case 0: return '<b>Logits.</b> The router GEMM gives one logit per expert: logits = x · W<sub>g</sub><sup>T</sup> → [512]. There is no bias. Bright cells are experts this token has a high affinity for.';
        case 1: return '<b>Softmax.</b> The 512 logits become probabilities that sum to 1 (colours are on a log scale). The experts compete: a strong favourite pushes all others down.';
        case 2: return '<b>Top-10.</b> The 10 most probable experts are kept: ' + R.idx.join(', ') + ' (numbered by rank). Together they hold ' + (R.sum * 100).toFixed(1) + '% of the probability mass; the other 502 experts are not run.';
        case 3: return '<b>Renormalize.</b> The 10 probabilities are divided by their sum (' + R.sum.toFixed(3) + '), so this token’s mixing weights add up to exactly 1: ' + R.w.map(v => v.toFixed(3)).join(', ') + '.';
        default: return '<b>Dispatch.</b> The token’s hidden vector goes to its 10 routed experts (line width = weight) and to the shared expert. The shared expert’s output is scaled by its own sigmoid gate, here ' + st.sgate.toFixed(2) + ', and everything is summed.';
      }
    }
    function mathFor(sg) {
      const R = st.res, i0 = R.idx[0];
      return [
        'logits[i] = Σ<sub>c</sub> x[c] · W<sub>g</sub>[i, c] &nbsp;(4096 MACs × 512 experts)<br>expert ' + i0 + ': logit = ' + st.lg[i0].toFixed(4),
        'p[i] = e<sup>logit[i]</sup> / Σ<sub>j</sub> e<sup>logit[j]</sup><br>expert ' + i0 + ': p = ' + st.p[i0].toFixed(4) + '<br>uniform would be 1/512 = 0.0020',
        'idx = top-10(p) = [' + R.idx.join(', ') + ']<br>Σ p[idx] = ' + R.sum.toFixed(4),
        'w = p[idx] / Σ p[idx]<br>= [' + R.raw.map(v => v.toFixed(3)).join(', ') + '] / ' + R.sum.toFixed(3) + '<br>Σ w = ' + d3.sum(R.w).toFixed(3),
        'y = Σ<sub>k</sub> w<sub>k</sub> · E<sub>idx k</sub>(x) &nbsp;+&nbsp; σ(x · w<sub>sg</sub><sup>T</sup>) · E<sub>shared</sub>(x)<br>11 SwiGLU FFNs of width 1024 run for this token: 11 × 12.6M = 138M weights out of 6.46B in the layer',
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
        st.timer = setTimeout(tick, 2600);
      };
      st.timer = setTimeout(tick, 1400);
    }
    $('#rl-play').onclick = () => { if (st.playing) pause(); else { if (st.stage >= TOTAL - 1) go(0); play(); } };
    $('#rl-next').onclick = () => { pause(); go(st.stage + 1); };
    $('#rl-prev').onclick = () => { pause(); go(st.stage - 1); };
    $('#rl-new').onclick = () => { pause(); st.seed++; token(); go(0); play(); };
    let slTimer = 0;
    const labels = () => { $('#rl-skewv').textContent = 'σ = ' + st.skew.toFixed(2); $('#rl-sharpv').textContent = '× ' + st.sharp.toFixed(1); };
    const onSlide = () => {
      st.skew = +$('#rl-skew').value / 100; st.sharp = +$('#rl-sharp').value / 100; labels();
      clearTimeout(slTimer);
      slTimer = setTimeout(() => { sim(); token(); render(true); runLB(); }, 160);
    };
    $('#rl-skew').oninput = onSlide; $('#rl-sharp').oninput = onSlide;
    labels();

    const HW_ = 900, HH = 270, hm = { l: 46, r: 10, t: 16, b: 30 };
    const hsvg = d3.select('#lb-hist');
    const hx = d3.scaleBand().domain(d3.range(NE)).range([hm.l, HW_ - hm.r]).paddingInner(0.1);
    const hy = d3.scaleLinear().range([HH - hm.b, hm.t]);
    const hAxis = hsvg.append('g').attr('class', 'axis').attr('transform', 'translate(' + hm.l + ',0)');
    hsvg.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (HH - hm.b) + ')')
      .call(d3.axisBottom(hx).tickValues(d3.range(0, NE, 64)).tickFormat(d => 'expert ' + d));
    const hBars = hsvg.append('g').selectAll('rect').data(d3.range(NE)).join('rect').attr('x', i => hx(i)).attr('width', hx.bandwidth())
      .attr('y', HH - hm.b).attr('height', 0).style('fill', 'var(--route-s)').style('opacity', 0.85)
      .on('mousemove', (ev, i) => TT.show('<b>expert ' + i + '</b><br>n<sub>i</sub> = ' + st.load[i] + ' tokens', ev)).on('mouseleave', () => TT.hide());
    const meanLine = hsvg.append('line').style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4');
    const meanLbl = hsvg.append('text').attr('class', 'lbl').attr('text-anchor', 'end');
    function runLB() {
      const T = Math.pow(2, st.lbExp);
      $('#lb-Tv').textContent = 'T = ' + F.int(T) + ' tokens → ' + F.int(T * TK) + ' expert slots';
      const r = M.mulberry32(555), load = new Float64Array(NE);
      for (let t = 0; t < T; t++) for (const i of topk(probsFrom(r).p).idx) load[i]++;
      st.load = load;
      const mean = T * TK / NE, mx = d3.max(load);
      hy.domain([0, Math.max(mx, mean * 1.5) * 1.05]);
      hAxis.transition().duration(dur(500)).call(d3.axisLeft(hy).ticks(5));
      hBars.transition().duration(dur(700)).attr('y', i => hy(load[i])).attr('height', i => hy(0) - hy(load[i]));
      meanLine.transition().duration(dur(700)).attr('x1', hm.l).attr('x2', HW_ - hm.r).attr('y1', hy(mean)).attr('y2', hy(mean));
      meanLbl.transition().duration(dur(700)).attr('x', HW_ - hm.r).attr('y', hy(mean) - 5).text('mean 10T / 512 = ' + F.int(mean));
      const sd = Math.sqrt(d3.mean(load, v => (v - mean) * (v - mean)));
      $('#lb-stats').innerHTML = tile((mx / mean).toFixed(2) + '×', 'busiest expert vs. mean', 'the slowest expert sets the pace of the whole layer') +
        tile(F.int(load.filter(v => v === 0).length), 'idle experts', 'experts that received no token') +
        tile((sd / mean * 100).toFixed(1) + '%', 'coefficient of variation', 'spread of n<sub>i</sub> around the mean') +
        tile(F.int(mx), 'tokens on the busiest expert', 'out of ' + F.int(T) + ' tokens');
    }
    $('#lb-T').oninput = e => { st.lbExp = +e.target.value; runLB(); };

    sim(); token(); go(0, false); runLB();
    let entered = false;
    return { enter() { if (!entered) { entered = true; play(); } } };
  }

  // =====================================================================================
  // DeltaNet lab
  // =====================================================================================
  function buildDelta(root) {
    root.innerHTML = `<div class="lab">
      <h1>DeltaNet lab</h1>
      <p class="lede">Forty-five of Qwen3.5’s sixty layers have no KV cache. Each of their heads keeps one small matrix, a memory that maps keys to values, and rewrites it with every token. This page runs that update on a toy 8 × 8 memory (the real one is 128 × 128, with 64 of them per layer) so you can watch what the five steps in the DeltaNet layer diagram do.</p>
      <div class="card">
        <div class="card-h">
          <div><h2>A memory you can step through</h2><p class="sub">Twelve tokens arrive one by one. Each carries a key (a letter: tokens with the same letter have the same key) and a value. Some letters come back with a <i>new</i> value: watch the memory overwrite the old one. Blue is positive, red negative.</p></div>
          <div class="btns"><button class="btn" id="dl-reset">↺ Reset</button><button class="btn" id="dl-prev">◀</button><button class="btn primary" id="dl-play">▶ Play</button><button class="btn" id="dl-next">▶|</button></div>
        </div>
        <div class="narr" id="dl-narr"></div>
        <svg class="chart" id="dl-svg" viewBox="0 0 900 400"></svg>
        <div class="inline-ctl">
          <label>write strength β <input type="range" id="dl-beta" min="0" max="100" value="100"></label><span class="pill" id="dl-betav"></span>
          <label>decay α <input type="range" id="dl-alpha" min="80" max="100" value="100"></label><span class="pill" id="dl-alphav"></span>
          <label>key overlap <input type="range" id="dl-ov" min="0" max="80" value="0"></label><span class="pill" id="dl-ovv"></span>
        </div>
        <div class="row2">
          <div><h3>How well is each key’s latest value remembered?</h3><svg class="chart" id="dl-err" viewBox="0 0 440 240"></svg></div>
          <div><h3>What this step computes</h3><div class="math" id="dl-math"></div>
            <p class="small muted">Orange bars: the delta rule. Grey bars: plain linear attention, which adds k ⊗ v without first subtracting what the memory already returns. When a key comes back with a new value, the plain rule keeps both and returns their sum; the delta rule replaces the old value. Raise the key overlap to see keys interfere with each other; lower α to see old entries fade.</p></div>
        </div>
      </div>
      <div class="row2">
        <div class="card"><h2>Memory that does not grow</h2><p class="sub">Cache of one layer for the toolbar batch B. An attention layer stores K and V for every token; a DeltaNet layer stores a state of fixed size. They are equal at about 2,100 tokens.</p><svg class="chart" id="dl-mem" viewBox="0 0 560 320"></svg></div>
        <div class="card"><h2>Work per new token</h2><p class="sub">FLOPs of the token-mixing core of one layer for one decode step. Attention compares the query with all L keys; the delta rule does five small matrix operations per head, whatever L is.</p><svg class="chart" id="dl-fl" viewBox="0 0 560 320"></svg></div>
      </div>
      <div class="card">
        <div class="card-h"><div><h2>The causal convolution, one channel</h2><p class="sub">Before the delta rule, each of the 12,288 q ∥ k ∥ v channels is filtered along the sequence with its own 4 taps. The output at position t sees positions t−3 … t and nothing later. In decode the layer keeps the last few inputs of every channel (the conv state) so it can do this one token at a time.</p></div>
          <div class="btns"><button class="btn primary" id="cv-play">▶ Play</button></div></div>
        <svg class="chart" id="cv-svg" viewBox="0 0 900 250"></svg>
      </div>
    </div>`;

    // ---- toy memory
    const D = 8, SLOTS = ['A', 'B', 'C', 'D', 'E'], SCRIPT = [0, 1, 2, 0, 3, 1, 4, 2, 0, 3, 1, 4];
    const NTOK = SCRIPT.length, STAGES = 5;
    const st = { n: -1, beta: 1, alpha: 1, ov: 0, playing: false, timer: null };
    const rng = M.mulberry32(77);
    const noise = SLOTS.map(() => d3.range(D).map(() => M.gauss(rng)));
    const vals = SCRIPT.map(() => d3.range(D).map(() => Math.round((rng() * 2 - 1) * 100) / 100));
    function keyOf(s) {
      const v = d3.range(D).map(i => (i === s ? 1 : 0) + st.ov * noise[s][i] * 0.6);
      const n = Math.sqrt(d3.sum(v, x => x * x));
      return v.map(x => x / n);
    }
    const zeros = () => d3.range(D).map(() => new Array(D).fill(0));
    const recall = (S, k) => d3.range(D).map(j => d3.sum(d3.range(D), i => S[i][j] * k[i]));
    function simulate(n) {
      // n = token * 5 + stage; returns the state after that stage
      let S = zeros(), Hb = zeros();
      const tok = Math.floor(n / STAGES), sg = n < 0 ? -1 : n % STAGES;
      const out = { S, Hb, tok, sg, k: null, v: null, vhat: null, delta: null, o: null };
      const latest = {};
      for (let t = 0; t <= tok && t < NTOK && n >= 0; t++) {
        const k = keyOf(SCRIPT[t]), v = vals[t], last = t === tok;
        const full = !last ? STAGES - 1 : sg;
        S = S.map(r => r.map(x => x * st.alpha));
        out.k = k; out.v = v; out.vhat = out.delta = out.o = null;
        if (full >= 1) out.vhat = recall(S, k);
        if (full >= 2) out.delta = out.vhat.map((x, j) => st.beta * (v[j] - x));
        if (full >= 3) {
          S = S.map((r, i) => r.map((x, j) => x + k[i] * out.delta[j]));
          Hb = Hb.map((r, i) => r.map((x, j) => x * st.alpha + st.beta * k[i] * v[j]));
          latest[SCRIPT[t]] = v;
        }
        if (full >= 4) out.o = recall(S, k);
      }
      out.S = S; out.Hb = Hb; out.latest = latest;
      return out;
    }
    const col = d3.scaleSequential(d3.interpolateRdBu).domain([1.1, -1.1]).clamp(true);
    const slotCol = d3.schemeTableau10;
    const svg = d3.select('#dl-svg');
    const TW = 66, cellW = 34, cellH = 26, sx = 200, sy = 128, vx = 590;
    const strip = svg.append('g').selectAll('g').data(d3.range(NTOK)).join('g').attr('transform', t => 'translate(' + (54 + t * TW) + ',8)');
    strip.append('rect').attr('width', TW - 8).attr('height', 44).attr('rx', 8).style('stroke-width', 2);
    strip.append('text').attr('x', (TW - 8) / 2).attr('y', 20).attr('text-anchor', 'middle').attr('class', 'lbl').style('font-size', '14px').text(t => SLOTS[SCRIPT[t]]);
    strip.append('text').attr('x', (TW - 8) / 2).attr('y', 36).attr('text-anchor', 'middle').style('font-size', '10px').text(t => 'token ' + t);
    svg.append('text').attr('x', sx + D * cellW / 2).attr('y', sy - 22).attr('text-anchor', 'middle').attr('class', 'lbl').text('memory S (rows: key dims · columns: value dims)');
    svg.append('text').attr('x', 132).attr('y', sy - 22).attr('text-anchor', 'middle').attr('class', 'lbl').text('key k');
    const sFrame = svg.append('rect').attr('x', sx - 4).attr('y', sy - 4).attr('width', D * cellW + 8).attr('height', D * cellH + 8).attr('rx', 6).style('fill', 'none').style('stroke', 'var(--line)').style('stroke-width', 2);
    const sCells = svg.append('g').selectAll('rect').data(d3.cross(d3.range(D), d3.range(D))).join('rect')
      .attr('x', d => sx + d[1] * cellW).attr('y', d => sy + d[0] * cellH).attr('width', cellW - 2).attr('height', cellH - 2).attr('rx', 3).style('fill', col(0));
    const kCells = svg.append('g').selectAll('rect').data(d3.range(D)).join('rect')
      .attr('x', 115).attr('y', i => sy + i * cellH).attr('width', cellW - 2).attr('height', cellH - 2).attr('rx', 3).style('fill', col(0));
    const ROWS = [['v', 'value v (to store)'], ['vhat', 'recall v̂ = Sᵀk'], ['delta', 'error δ = β(v − v̂)'], ['o', 'read o = Sᵀq']];
    const rowG = svg.append('g').selectAll('g').data(ROWS).join('g').attr('transform', (d, i) => 'translate(' + vx + ',' + (sy + 6 + i * 54) + ')');
    rowG.append('text').attr('x', 0).attr('y', -6).attr('class', 'lbl').text(d => d[1]);
    rowG.each(function () {
      d3.select(this).selectAll('rect').data(d3.range(D)).join('rect').attr('x', j => j * cellW).attr('y', 0).attr('width', cellW - 2).attr('height', cellH - 2).attr('rx', 3).style('fill', 'var(--bg2)');
    });
    const opLbl = svg.append('text').attr('x', sx + D * cellW / 2).attr('y', sy + D * cellH + 30).attr('text-anchor', 'middle').attr('class', 'mono lbl').style('font-size', '13px');
    // colour legend
    const lg = svg.append('g').attr('transform', 'translate(' + vx + ',' + (sy + D * cellH + 14) + ')');
    d3.range(21).forEach(i => lg.append('rect').attr('x', i * 10).attr('y', 0).attr('width', 10).attr('height', 10).style('fill', col(-1 + i / 10)));
    lg.append('text').attr('x', 0).attr('y', 24).text('−1'); lg.append('text').attr('x', 100).attr('y', 24).attr('text-anchor', 'middle').text('0'); lg.append('text').attr('x', 210).attr('y', 24).attr('text-anchor', 'end').text('+1');

    // error chart
    const EW = 440, EH = 240, em = { l: 40, r: 10, t: 14, b: 32 };
    const esvg = d3.select('#dl-err');
    const ex = d3.scaleBand().domain(d3.range(SLOTS.length)).range([em.l, EW - em.r]).padding(0.25);
    const ey = d3.scaleLinear().domain([0, 1.6]).range([EH - em.b, em.t]).clamp(true);
    esvg.append('g').attr('class', 'axis').attr('transform', 'translate(' + em.l + ',0)').call(d3.axisLeft(ey).ticks(4).tickFormat(d3.format('.0%')));
    esvg.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (EH - em.b) + ')').call(d3.axisBottom(ex).tickFormat(i => 'key ' + SLOTS[i]));
    esvg.append('text').attr('x', em.l + 6).attr('y', em.t + 4).text('relative error ‖Sᵀk − v‖ / ‖v‖ · lower is better');
    const eD = esvg.append('g').selectAll('rect').data(d3.range(SLOTS.length)).join('rect').attr('x', i => ex(i)).attr('width', ex.bandwidth() / 2).attr('rx', 2).style('fill', 'var(--accent)').attr('y', ey(0)).attr('height', 0);
    const eH = esvg.append('g').selectAll('rect').data(d3.range(SLOTS.length)).join('rect').attr('x', i => ex(i) + ex.bandwidth() / 2).attr('width', ex.bandwidth() / 2).attr('rx', 2).style('fill', 'var(--faint)').attr('y', ey(0)).attr('height', 0);

    const nm = v => Math.sqrt(d3.sum(v, x => x * x));
    const f2 = v => '[' + v.slice(0, 4).map(x => x.toFixed(2)).join(', ') + ', …]';
    function render(animate) {
      const R = simulate(st.n), t = d3.transition().duration(animate ? dur(600) : 0);
      strip.select('rect').style('fill', i => (i < R.tok || (i === R.tok && R.sg >= 3) ? slotCol[SCRIPT[i]] : 'var(--bg2)')).style('fill-opacity', i => (i === R.tok ? 0.9 : 0.35))
        .style('stroke', i => (i === R.tok ? 'var(--accent)' : 'var(--line)'));
      sCells.transition(t).style('fill', d => col(R.S[d[0]][d[1]]));
      sFrame.style('stroke', R.sg === 0 || R.sg === 3 ? 'var(--accent)' : 'var(--line)');
      kCells.transition(t).style('fill', i => (R.k ? col(R.k[i]) : col(0)));
      rowG.each(function (d) {
        const v = R[d[0]];
        d3.select(this).style('opacity', v ? 1 : 0.25).selectAll('rect').transition(t).style('fill', j => (v ? col(v[j]) : 'var(--bg2)'));
      });
      opLbl.text(['S ← α · S', 'v̂ = Sᵀ k', 'δ = β · (v − v̂)', 'S ← S + k ⊗ δ', 'o = Sᵀ q'][R.sg] || '');
      eD.transition(t).attr('y', i => ey(errOf(R.S, R.latest, i))).attr('height', i => ey(0) - ey(errOf(R.S, R.latest, i)));
      eH.transition(t).attr('y', i => ey(errOf(R.Hb, R.latest, i))).attr('height', i => ey(0) - ey(errOf(R.Hb, R.latest, i)));
      $('#dl-narr').innerHTML = narr(R);
      $('#dl-math').innerHTML = mathOf(R);
    }
    function errOf(S, latest, s) {
      if (!latest[s]) return 0;
      const r = recall(S, keyOf(s)), v = latest[s];
      return nm(r.map((x, j) => x - v[j])) / nm(v);
    }
    function narr(R) {
      if (st.n < 0) return 'Press <b>Play</b>. The memory starts empty (all zeros). Each token goes through the five steps of the gated delta rule.';
      const L = SLOTS[SCRIPT[R.tok]], seen = SCRIPT.slice(0, R.tok).includes(SCRIPT[R.tok]);
      const head = '<b class="stepn">token ' + R.tok + ' · key ' + L + ' · step ' + (R.sg + 1) + '/5</b>';
      switch (R.sg) {
        case 0: return head + '<b>Decay.</b> Every entry of S is multiplied by α = ' + st.alpha.toFixed(2) + (st.alpha === 1 ? ' (nothing fades at α = 1).' : ', so older associations fade a little.');
        case 1: return head + '<b>Recall.</b> Ask the memory what it already holds for key ' + L + ': v̂ = S<sup>T</sup>k. ' + (seen ? 'Key ' + L + ' was stored before, so v̂ is its <i>old</i> value.' : 'Key ' + L + ' is new, so v̂ is ' + (st.ov > 0 ? 'only what leaks in from overlapping keys.' : 'zero.'));
        case 2: return head + '<b>Error.</b> δ = β · (v − v̂) with β = ' + st.beta.toFixed(2) + ': the part of the new value that the memory does not return yet. ' + (seen ? 'Because the old value is subtracted, writing δ will <i>replace</i> it rather than add to it.' : '');
        case 3: return head + '<b>Write.</b> The outer product k ⊗ δ is added to S: a rank-1 update that touches only the rows where the key is non-zero. ' + (st.beta === 1 ? 'With β = 1 the memory now returns exactly v for key ' + L + '.' : 'With β &lt; 1 the memory moves only part of the way towards v.');
        default: return head + '<b>Read.</b> The token’s query reads the updated memory, o = S<sup>T</sup>q (here q = k, so o shows what is now stored under key ' + L + '). In the model this read-out, not the token history, is what the layer passes on.';
      }
    }
    function mathOf(R) {
      if (st.n < 0 || !R.k) return 'S<sub>0</sub> = 0 &nbsp;(8 × 8)';
      return 'k = ' + f2(R.k) + ' &nbsp;‖k‖ = 1<br>v = ' + f2(R.v) +
        (R.vhat ? '<br>v̂ = S<sup>T</sup>k = ' + f2(R.vhat) : '') +
        (R.delta ? '<br>δ = ' + st.beta.toFixed(2) + ' · (v − v̂) = ' + f2(R.delta) + ' &nbsp;‖δ‖ = ' + nm(R.delta).toFixed(2) : '') +
        (R.o ? '<br>o = S<sup>T</sup>k = ' + f2(R.o) : '') +
        '<br><span class="muted">real layer: k, v ∈ ℝ<sup>128</sup>, S ∈ ℝ<sup>128×128</sup>, 64 heads</span>';
    }
    const MAXN = NTOK * STAGES - 1;
    function go(n, animate) { st.n = Math.max(-1, Math.min(MAXN, n)); render(animate !== false); }
    function pause() { st.playing = false; clearTimeout(st.timer); $('#dl-play').textContent = '▶ Play'; }
    function play() {
      st.playing = true; $('#dl-play').textContent = '❚❚ Pause';
      if (st.n >= MAXN) go(-1, false);
      const tick = () => {
        if (!st.playing) return;
        if (st.n >= MAXN) { pause(); return; }
        go(st.n + 1);
        st.timer = setTimeout(tick, st.n < 2 * STAGES || SCRIPT.slice(0, Math.floor(st.n / STAGES)).includes(SCRIPT[Math.floor(st.n / STAGES)]) ? 1900 : 900);
      };
      tick();
    }
    $('#dl-play').onclick = () => (st.playing ? pause() : play());
    $('#dl-next').onclick = () => { pause(); go(st.n + 1); };
    $('#dl-prev').onclick = () => { pause(); go(st.n - 1); };
    $('#dl-reset').onclick = () => { pause(); go(-1); };
    const sl = () => {
      st.beta = +$('#dl-beta').value / 100; st.alpha = +$('#dl-alpha').value / 100; st.ov = +$('#dl-ov').value / 100;
      $('#dl-betav').textContent = 'β = ' + st.beta.toFixed(2); $('#dl-alphav').textContent = 'α = ' + st.alpha.toFixed(2); $('#dl-ovv').textContent = st.ov === 0 ? 'orthogonal keys' : st.ov.toFixed(2);
      render(true);
    };
    ['#dl-beta', '#dl-alpha', '#dl-ov'].forEach(q => { $(q).oninput = sl; });
    sl();

    // ---- memory + flops charts
    const mem = chart('#dl-mem', 560, 320, { l: 62, r: 16, t: 16, b: 40 });
    const fl = chart('#dl-fl', 560, 320, { l: 62, r: 16, t: 16, b: 40 });
    axisLabels(mem, 'context length L (tokens, log)', 'cache of one layer (log)');
    axisLabels(fl, 'context length L (tokens, log)', 'core FLOPs per new token (log)');
    const Ls = logspace(64, C.maxPos, 40);
    const tickL = [64, 256, 1024, 4096, 16384, 65536, 262144];
    function line(ch, x, y, f, colr, name, dash) {
      ch.body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(f(L)))(Ls)).style('fill', 'none').style('stroke', colr).style('stroke-width', 2.5);
      const right = dash === 'right', lx = right ? 60000 : 80;
      ch.body.append('text').attr('x', x(lx)).attr('y', y(f(lx)) - 9).attr('text-anchor', right ? 'end' : 'start').attr('class', 'lbl').style('font-size', '11px').style('fill', colr).text(name);
    }
    function marker(ch, x, y, L, f, colr) {
      const Lc = Math.max(64, L);
      ch.body.append('circle').attr('cx', x(Lc)).attr('cy', y(f(Lc))).attr('r', 4.5).style('fill', colr);
      ch.body.append('text').attr('x', Math.min(x(Lc) + 8, ch.W - 90)).attr('y', y(f(Lc)) + 15).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(f(L), ch === mem ? 'B' : ''));
    }
    function charts(c) {
      {
        const kv = L => c.B * L * C.kvBytesTokLayer, stt = () => c.B * C.stateBytesLayer;
        const x = d3.scaleLog().domain([64, C.maxPos]).range([mem.m.l, mem.W - mem.m.r]);
        const y = d3.scaleLog().domain([kv(64) * 0.5, kv(C.maxPos) * 2]).range([mem.H - mem.m.b, mem.m.t]);
        mem.gx.call(d3.axisBottom(x).tickValues(tickL).tickFormat(d3.format('~s')));
        mem.gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
        mem.body.selectAll('*').remove();
        line(mem, x, y, kv, 'var(--mm-s)', 'attention layer: K + V, 2,048 B per token', 'right');
        line(mem, x, y, stt, 'var(--mem-s)', 'DeltaNet layer: 4.29 MB, fixed');
        const xc = C.stateBytesLayer / C.kvBytesTokLayer;
        mem.body.append('line').attr('x1', x(xc)).attr('x2', x(xc)).attr('y1', mem.m.t).attr('y2', mem.H - mem.m.b).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.5);
        mem.body.append('text').attr('x', x(xc) + 6).attr('y', mem.H - mem.m.b - 8).style('font-size', '10.5px').text('equal at L ≈ ' + F.int(xc));
        marker(mem, x, y, c.L, kv, 'var(--mm-s)');
      }
      {
        const att = L => G.coreFlops('full', ctxOf(1, 1, L)), dl = () => G.coreFlops('linear', ctxOf(1, 1, 64));
        const x = d3.scaleLog().domain([64, C.maxPos]).range([fl.m.l, fl.W - fl.m.r]);
        const y = d3.scaleLog().domain([att(64) * 0.5, att(C.maxPos) * 2]).range([fl.H - fl.m.b, fl.m.t]);
        fl.gx.call(d3.axisBottom(x).tickValues(tickL).tickFormat(d3.format('~s')));
        fl.gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, '')));
        fl.body.selectAll('*').remove();
        line(fl, x, y, att, 'var(--mm-s)', 'attention: q·Kᵀ and P·V over L keys', 'right');
        line(fl, x, y, dl, 'var(--mem-s)', 'delta rule: ' + F.si(dl(), 'FLOP') + ', constant');
        const xc = dl() / (att(1e4) / 1e4);
        fl.body.append('line').attr('x1', x(xc)).attr('x2', x(xc)).attr('y1', fl.m.t).attr('y2', fl.H - fl.m.b).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.5);
        fl.body.append('text').attr('x', x(xc) + 6).attr('y', fl.H - fl.m.b - 8).style('font-size', '10.5px').text('equal at L ≈ ' + F.int(xc));
        marker(fl, x, y, c.L, att, 'var(--mm-s)');
      }
    }

    // ---- conv animation
    const cv = d3.select('#cv-svg'), NC = 18, bw = 40, cx0 = 90, taps = [0.15, -0.3, 0.45, 0.7];
    const r2 = M.mulberry32(5), xs = d3.range(NC).map(() => r2() * 2 - 1);
    const ys = xs.map((_, t) => d3.sum(taps, (w, j) => w * (t - 3 + j >= 0 ? xs[t - 3 + j] : 0)));
    const bh = d3.scaleLinear().domain([-1.2, 1.2]).range([30, -30]);
    cv.append('text').attr('x', 8).attr('y', 64).attr('class', 'lbl').text('input x');
    cv.append('text').attr('x', 8).attr('y', 194).attr('class', 'lbl').text('output y');
    const bar = (g, v, yMid, c) => g.append('rect').attr('x', 6).attr('width', bw - 12).attr('rx', 3).attr('y', yMid + Math.min(0, bh(v))).attr('height', Math.abs(bh(v))).style('fill', c);
    const inG = cv.append('g').selectAll('g').data(d3.range(NC)).join('g').attr('transform', t => 'translate(' + (cx0 + t * bw) + ',0)');
    inG.each(function (t) { bar(d3.select(this), xs[t], 60, 'var(--gemm-s)'); });
    inG.append('text').attr('x', bw / 2).attr('y', 108).attr('text-anchor', 'middle').style('font-size', '10px').text(t => 't=' + t);
    const outG = cv.append('g').selectAll('g').data(d3.range(NC)).join('g').attr('transform', t => 'translate(' + (cx0 + t * bw) + ',0)').style('opacity', 0);
    outG.each(function (t) { bar(d3.select(this), ys[t], 190, 'var(--accent)'); });
    [60, 190].forEach(y => cv.append('line').attr('x1', cx0).attr('x2', cx0 + NC * bw).attr('y1', y).attr('y2', y).style('stroke', 'var(--line)'));
    const win = cv.append('rect').attr('y', 22).attr('height', 92).attr('width', 4 * bw).attr('rx', 8).style('fill', 'var(--mem-s)').style('fill-opacity', 0.12).style('stroke', 'var(--mem-s)').style('stroke-width', 2);
    const winLbl = cv.append('text').attr('y', 16).attr('class', 'lbl').style('fill', 'var(--mem-s)').style('font-size', '11px');
    const tapG = cv.append('g');
    const cvS = { p: -1, timer: null, playing: false };
    function cvRender(p) {
      cvS.p = p;
      const t = d3.transition().duration(dur(450));
      win.transition(t).attr('x', cx0 + (p - 3) * bw).style('opacity', p < 0 ? 0 : 1);
      winLbl.transition(t).attr('x', cx0 + (p - 3) * bw).style('opacity', p < 0 ? 0 : 1).text('window = conv state + new token');
      outG.transition(t).style('opacity', i => (i <= p ? 1 : 0));
      tapG.selectAll('*').remove();
      if (p < 0) return;
      taps.forEach((w, j) => {
        const xx = cx0 + (p - 3 + j) * bw + bw / 2;
        tapG.append('path').attr('d', 'M' + xx + ',114 L' + (cx0 + p * bw + bw / 2) + ',150').style('stroke', 'var(--accent)').style('stroke-width', 1 + 3 * Math.abs(w)).style('opacity', p - 3 + j < 0 ? 0.2 : 0.8).style('fill', 'none');
        tapG.append('text').attr('x', xx).attr('y', 132).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '9.5px').text((w > 0 ? '×' : '×(') + w + (w > 0 ? '' : ')'));
      });
    }
    function cvPause() { cvS.playing = false; clearTimeout(cvS.timer); $('#cv-play').textContent = '▶ Play'; }
    function cvPlay() {
      cvS.playing = true; $('#cv-play').textContent = '❚❚ Pause';
      const tick = () => { if (!cvS.playing) return; cvRender(cvS.p >= NC - 1 ? 0 : cvS.p + 1); cvS.timer = setTimeout(tick, 850); };
      tick();
    }
    $('#cv-play').onclick = () => (cvS.playing ? cvPause() : cvPlay());
    cvRender(3);

    let entered = false;
    return { update(c) { charts(c); }, enter() { if (!entered) { entered = true; setTimeout(play, 500); } } };
  }

  // =====================================================================================
  // Attention lab
  // =====================================================================================
  function buildAttention(root) {
    root.innerHTML = `<div class="lab">
      <h1>Attention lab</h1>
      <p class="lede">The 15 gated attention layers from four angles: what they cache, how prefill differs from decode, how 32 query heads share 2 key/value heads, and how positions are encoded. Charts follow the context length in the toolbar.</p>
      <div class="card">
        <h2>What each token leaves behind</h2>
        <p class="sub">Per token, summed over the whole model, the cache must hold everything later tokens will need. Three layouts for a 60-layer model with 32 heads of 256 dims.</p>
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
        <h2>Grouped-query attention: 32 query heads, 2 key/value heads</h2>
        <p class="sub">Every query head has its own 256-dim query and its own output gate, but heads 0–15 all read key/value head 0 and heads 16–31 read head 1. Hover a query head. The cache only ever stores the two shared heads.</p>
        <svg class="chart" id="gq-svg" viewBox="0 0 900 250"></svg>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>Partial RoPE: 32 rotating pairs in 64 of 256 dims</h2><p class="sub">Pair j turns by p · θ<sub>j</sub> radians at position p, with θ<sub>j</sub> = 10,000,000<sup>−2j/64</sup>. Fast pairs tell neighbours apart, slow pairs tell distant tokens apart. Colours show which axis a pair encodes for images and video (time, height, width); for text all three carry the same position.</p></div>
          <div class="btns"><button class="btn primary" id="rp-play">▶ Play</button>
            <select id="rp-speed" class="btn" aria-label="Speed"><option value="1">1 token / frame</option><option value="16" selected>16 tokens / frame</option><option value="256">256 tokens / frame</option><option value="4096">4096 tokens / frame</option></select></div>
        </div>
        <div class="inline-ctl"><label>position p <input type="range" id="rp-pos" min="0" max="1000" value="0" style="width:320px"></label><span class="pill" id="rp-posv"></span></div>
        <svg class="chart" id="rp-dials" viewBox="0 0 900 250"></svg>
        <h3>Wavelength of each pair: tokens per full turn</h3>
        <svg class="chart" id="rp-wl" viewBox="0 0 900 290"></svg>
      </div>
    </div>`;

    // ---- cache bars
    const rows = [
      { k: 'Full multi-head attention in all 60 layers: K 256 + V 256 for each of 32 heads', v: C.mhaVals * 2 * C.layers, col: 'var(--comm-s)' },
      { k: 'Grouped-query attention (2 KV heads) in all 60 layers', v: C.allAttnBytesTok, col: 'var(--route-s)' },
      { k: 'Qwen3.5: grouped-query attention in 15 layers, fixed-size DeltaNet state in the other 45', v: C.kvBytesTok, col: 'var(--mem-s)' },
    ];
    const cs = d3.select('#at-cache');
    const xs = d3.scaleLinear().domain([0, rows[0].v]).range([0, 420]);
    const cbars = [];
    rows.forEach((r, i) => {
      const y = 18 + i * 70;
      cs.append('text').attr('x', 0).attr('y', y).attr('class', 'lbl').text(r.k);
      cbars.push(cs.append('rect').attr('x', 0).attr('y', y + 10).attr('height', 28).attr('rx', 4).attr('width', 0).style('fill', r.col).datum(r));
      cs.append('text').attr('class', 'mono cv').attr('y', y + 29).attr('x', Math.max(3, xs(r.v)) + 10).style('font-size', '11.5px')
        .text(F.si(r.v, 'B') + ' per token' + (i === 2 ? ' + ' + F.si(C.stateBytesSeq, 'B') + ' once per sequence' : ''));
    });
    function growBars() {
      cbars.forEach((b, i) => b.attr('width', 0).transition().delay(dur(i * 200)).duration(dur(900)).ease(d3.easeCubicOut).attr('width', Math.max(3, xs(b.datum().v))));
    }

    // ---- prefill vs decode grid
    const NP = 10, ND = 8, NT = NP + ND, csz = 19, gx = 150, gy = 96;
    const pd = d3.select('#pd-svg');
    pd.append('text').attr('x', gx - 12).attr('y', 52).attr('text-anchor', 'end').attr('class', 'lbl').text('K / V cache rows');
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
    [['var(--accent)', 'computed in this step'], ['var(--line)', 'computed in an earlier step (not kept)'], ['var(--mem-s)', 'cached K/V row']].forEach((d, i) => {
      const lx = [0, 175, 445][i];
      leg.append('rect').attr('x', lx).attr('y', -10).attr('width', 12).attr('height', 12).attr('rx', 2).style('fill', d[0]);
      leg.append('text').attr('x', lx + 18).attr('y', 0).text(d[1]);
    });
    const pdS = { ph: -1, timer: null, playing: false };
    function pdRender(ph) {
      pdS.ph = ph;
      const rowsNow = ph < 0 ? 0 : NP + ph;
      const lo = ph === 0 ? 0 : NP + ph - 1, hi = rowsNow - 1;
      mCells.interrupt().style('fill', d => (d[0] >= lo && d[0] <= hi ? 'var(--accent)' : 'var(--line)'))
        .transition().delay(d => (d[0] >= lo && d[0] <= hi ? dur(ph === 0 ? (d[0] + d[1]) * 28 : d[1] * 30) : 0)).duration(dur(250))
        .style('opacity', d => (d[0] < rowsNow ? (d[0] >= lo ? 0.9 : 0.55) : 0));
      cacheCells.interrupt().transition().delay(c => (c >= lo && c <= hi ? dur(ph === 0 ? 300 + c * 25 : 300) : 0)).duration(dur(250))
        .style('fill', c => (c < rowsNow ? 'var(--mem-s)' : 'var(--bg2)')).style('stroke', c => (c >= lo && c <= hi ? 'var(--accent)' : 'var(--line)'));
      const S = ph < 0 ? 0 : (ph === 0 ? NP : 1), L = rowsNow, none = ph < 0;
      const vals = [
        ['phase', none ? '–' : ph === 0 ? 'prefill' : 'decode step ' + ph],
        ['S (new tokens this step)', none ? '–' : String(S)],
        ['L (keys = cache rows after the write)', none ? '–' : String(L)],
        ['scores tensor', none ? '–' : '[B, ' + S + ', 32, ' + L + ']'],
        ['query-key pairs per head (causal)', none ? '–' : String(ph === 0 ? NP * (NP + 1) / 2 : L)],
        ['K/V read per attention layer (B = 1)', none ? '–' : F.si(L * C.kvBytesTokLayer, 'B')],
        ['DeltaNet state per layer (B = 1)', F.si(C.stateBytesLayer, 'B') + ' · unchanged'],
      ];
      infoRows.select('text.k').text((d, i) => vals[i][0]);
      infoRows.select('text.v').text((d, i) => vals[i][1]);
      $('#pd-narr').innerHTML = none ? 'Press <b>Play</b>: a 10-token prompt is prefilled, then 8 tokens are generated one at a time.'
        : ph === 0 ? '<b>Prefill.</b> All 10 prompt tokens go through the layer together: S = L = 10. The causal mask limits token s to keys t ≤ s, so 55 of the 100 query-key pairs are computed per head. All 10 K/V rows are written in this one step. Every GEMM has T = 10·B rows, so prefill is compute-bound.'
          : '<b>Decode step ' + ph + '.</b> One new token: S = 1, L = ' + L + '. Its single query row reads all ' + L + ' cached rows, and one new K/V row is appended. Meanwhile the 45 DeltaNet layers read and rewrite a state whose size never changes.';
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

    // ---- GQA fan
    const gq = d3.select('#gq-svg');
    const qx = h => 34 + h * 26 + (h >= 16 ? 14 : 0), kvx = g => (g === 0 ? 229 : 659);
    const gcol = ['var(--blue)', 'var(--accent)'];
    gq.append('text').attr('x', 34).attr('y', 18).attr('class', 'lbl').text('32 query heads · each q [256] and gate [256] from W_Q');
    const links = gq.append('g').selectAll('path').data(d3.range(C.heads)).join('path')
      .attr('d', h => { const x1 = qx(h) + 10, x2 = kvx(h >> 4) + ((h % 16) - 7.5) * 9; return 'M' + x1 + ',62 C' + x1 + ',120 ' + x2 + ',120 ' + x2 + ',170'; })
      .style('fill', 'none').style('stroke', h => gcol[h >> 4]).style('stroke-width', 1.6).style('opacity', 0.55);
    const qh = gq.append('g').selectAll('g').data(d3.range(C.heads)).join('g').attr('transform', h => 'translate(' + qx(h) + ',30)').style('cursor', 'pointer');
    qh.append('rect').attr('width', 20).attr('height', 32).attr('rx', 4).style('fill', h => gcol[h >> 4]).style('fill-opacity', 0.75);
    qh.append('text').attr('x', 10).attr('y', 20).attr('text-anchor', 'middle').style('fill', '#fff').style('font', '600 10px var(--mono)').text(h => h);
    [0, 1].forEach(g => {
      gq.append('rect').attr('x', kvx(g) - 150).attr('y', 170).attr('width', 300).attr('height', 54).attr('rx', 8).style('fill', 'var(--mem-f)').style('stroke', 'var(--mem-s)').style('stroke-width', 1.5);
      gq.append('text').attr('x', kvx(g)).attr('y', 193).attr('text-anchor', 'middle').attr('class', 'lbl').text('KV head ' + g + ' · K [L × 256] and V [L × 256]');
      gq.append('text').attr('x', kvx(g)).attr('y', 211).attr('text-anchor', 'middle').attr('class', 'mono').text('cached once, read by 16 query heads');
    });
    qh.on('mouseenter', (ev, h) => { links.style('opacity', d => (d === h ? 1 : 0.12)).style('stroke-width', d => (d === h ? 3.5 : 1.6)); })
      .on('mousemove', (ev, h) => TT.show('<b>query head ' + h + '</b><br>reads KV head ' + (h >> 4) + '<br>scores [B, S, L] · output [B, S, 256]<br>own sigmoid gate [256]', ev))
      .on('mouseleave', () => { TT.hide(); links.style('opacity', 0.55).style('stroke-width', 1.6); });
    function drawLinks() {
      links.each(function (h) {
        const len = this.getTotalLength();
        d3.select(this).attr('stroke-dasharray', len).attr('stroke-dashoffset', len).transition().delay(dur(h * 35)).duration(dur(600)).attr('stroke-dashoffset', 0);
      });
    }

    // ---- RoPE dials
    const R = M.rope(), AX = { t: 'var(--blue)', h: 'var(--accent)', w: 'var(--mm-s)' };
    const dl = d3.select('#rp-dials');
    const dg = dl.append('g').selectAll('g').data(R).join('g').attr('transform', f => 'translate(' + (30 + (f.j % 16) * 56) + ',' + (44 + Math.floor(f.j / 16) * 112) + ')');
    dg.append('circle').attr('r', 21).style('fill', 'var(--bg)').style('stroke', f => AX[f.axis]).style('stroke-width', 2);
    const hands = dg.append('line').attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', -19).style('stroke', 'var(--ink)').style('stroke-width', 2.5).style('stroke-linecap', 'round');
    dg.append('circle').attr('r', 2.5).style('fill', 'var(--ink)');
    dg.append('text').attr('y', 37).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '10px').text(f => 'j=' + f.j);
    dg.append('text').attr('y', 50).attr('text-anchor', 'middle').style('font-size', '9.5px').text(f => F.si(f.wl, '', 3).trim());
    const lgd = dl.append('g').attr('transform', 'translate(8,238)');
    [['t', 'time axis · 11 pairs'], ['h', 'height axis · 11 pairs'], ['w', 'width axis · 10 pairs']].forEach((d, i) => {
      lgd.append('circle').attr('cx', 6 + i * 200).attr('cy', -4).attr('r', 5).style('fill', 'none').style('stroke', AX[d[0]]).style('stroke-width', 2);
      lgd.append('text').attr('x', 18 + i * 200).attr('y', 0).text(d[1]);
    });
    lgd.append('text').attr('x', 620).attr('y', 0).text('number under each dial: tokens per full turn');
    const rp = { p: 0, playing: false, timer: null };
    const toP = v => Math.round(Math.exp(v / 1000 * Math.log(C.maxPos))) - 1;
    const fromP = p => Math.log(p + 1) / Math.log(C.maxPos) * 1000;
    function rpRender() {
      hands.attr('transform', f => 'rotate(' + ((rp.p * f.theta * 180 / Math.PI) % 360) + ')');
      $('#rp-posv').textContent = 'p = ' + F.int(rp.p);
    }
    $('#rp-pos').oninput = e => { rp.p = toP(+e.target.value); rpRender(); };
    function rpPause() { rp.playing = false; if (rp.timer) rp.timer.stop(); $('#rp-play').textContent = '▶ Play'; }
    $('#rp-play').onclick = () => {
      if (rp.playing) return rpPause();
      rp.playing = true; $('#rp-play').textContent = '❚❚ Pause';
      rp.timer = d3.timer(() => {
        rp.p += +$('#rp-speed').value;
        if (rp.p >= C.maxPos) rp.p = 0;
        $('#rp-pos').value = fromP(rp.p);
        rpRender();
      });
    };
    rpRender();
    // wavelengths
    const WW = 900, WH = 290, wm = { l: 60, r: 14, t: 18, b: 34 };
    const WL = d3.select('#rp-wl');
    const wxs = d3.scaleBand().domain(R.map(f => f.j)).range([wm.l, WW - wm.r]).padding(0.2);
    const wys = d3.scaleLog().domain([3, 1e8]).range([WH - wm.b, wm.t]);
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (WH - wm.b) + ')').call(d3.axisBottom(wxs));
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(' + wm.l + ',0)').call(d3.axisLeft(wys).tickValues(logTicks(10, 1e8)).tickFormat(d3.format('~s')));
    WL.append('text').attr('x', (WW + wm.l) / 2).attr('y', WH - 4).attr('text-anchor', 'middle').text('pair index j');
    [[C.maxPos, 'native context 262,144'], [C.yarnMax, 'extended context 1,010,000 (YaRN, factor 4)']].forEach(d => {
      WL.append('line').attr('x1', wm.l).attr('x2', WW - wm.r).attr('y1', wys(d[0])).attr('y2', wys(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4').style('opacity', 0.6);
      WL.append('text').attr('x', wm.l + 6).attr('y', wys(d[0]) - 5).attr('class', 'lbl').style('font-size', '11px').text(d[1]);
    });
    WL.append('g').selectAll('rect').data(R).join('rect').attr('x', f => wxs(f.j)).attr('width', wxs.bandwidth())
      .attr('y', f => wys(f.wl)).attr('height', f => wys(3) - wys(f.wl)).attr('rx', 2).style('fill', f => AX[f.axis]).style('opacity', 0.8)
      .on('mousemove', (ev, f) => TT.show('<b>pair j = ' + f.j + '</b><br>θ = ' + f.theta.toExponential(3) + ' rad / token<br>one full turn every ' + F.si(f.wl, '') + 'tokens', ev)).on('mouseleave', () => TT.hide());

    let entered = false;
    return { enter() { growBars(); drawLinks(); if (!entered) { entered = true; setTimeout(pdPlay, 500); } } };
  }

  // =====================================================================================
  // Compute & memory lab
  // =====================================================================================
  function modelCost(c) {
    const parts = {
      lin: K.scale(G.layerCost('linear', c), C.linLayers),
      full: K.scale(G.layerCost('full', c), C.fullLayers),
      head: G.cost.head(c), emb: G.cost.emb(c), fn: G.cost.fn(c),
    };
    return { parts, total: K.sum(Object.values(parts)) };
  }
  const attnCore = c => C.fullLayers * G.coreFlops('full', c);
  const deltaCore = c => C.linLayers * G.coreFlops('linear', c);

  function buildMemory(root) {
    root.innerHTML = `<div class="lab">
      <h1>Compute &amp; memory</h1>
      <p class="lede">What one forward step costs at the toolbar settings (phase, batch B, context L): weights, cache, FLOPs and bytes, from the same per-operation formulas the diagrams use. Numbers are idealized: no parallelism overheads and uniform expert routing.</p>
      <div class="stats" id="mm-stats"></div>
      <div class="row2" style="margin-top:18px">
        <div class="card"><h2>Cache versus context</h2><p class="sub">Total inference cache for the current batch B. Qwen3.5’s hybrid against the same model with attention in every layer, and against DeepSeek-V3’s latent attention (61 layers, 70.3 kB per token).</p><svg class="chart" id="mm-kv" viewBox="0 0 560 330"></svg></div>
        <div class="card"><h2>FLOPs per generated token</h2><p class="sub">One decode step for one sequence. Weight GEMMs and the DeltaNet recurrence cost the same at any context; only the 15 attention layers grow with L.</p><svg class="chart" id="mm-fl" viewBox="0 0 560 330"></svg></div>
      </div>
      <div class="card">
        <h2>How many experts does a step touch?</h2>
        <p class="sub">Each token uses 10 of 512 routed experts per layer. With T tokens in the step, about 512 · (1 − (502/512)<sup>T</sup>) distinct experts are touched, and every touched expert’s 12.6M weights (25 MB in bf16) must be read. Their GEMMs only become compute-bound once an expert gets a few hundred rows, which takes a batch of well over ten thousand tokens.</p>
        <div class="row2"><svg class="chart" id="mm-ex" viewBox="0 0 560 300"></svg><svg class="chart" id="mm-ai" viewBox="0 0 560 300"></svg></div>
      </div>
      <div class="card">
        <div class="card-h"><div><h2>Cost of one layer, operation by operation</h2><p class="sub" id="mm-tsub"></p></div>
          <div class="seg" id="mm-kind"><button data-v="linear" class="on">DeltaNet layer</button><button data-v="full">Attention layer</button></div></div>
        <div class="tablewrap"><table class="ops" id="mm-table"></table></div>
      </div>
    </div>`;
    let kind = 'linear';
    document.querySelectorAll('#mm-kind button').forEach(b => {
      b.onclick = () => { kind = b.dataset.v; document.querySelectorAll('#mm-kind button').forEach(x => x.classList.toggle('on', x === b)); table(window.QW35_APP.ctx()); };
    });
    const kv = chart('#mm-kv', 560, 330, { l: 62, r: 16, t: 16, b: 40 });
    const fl = chart('#mm-fl', 560, 330, { l: 62, r: 16, t: 16, b: 40 });
    const ex = chart('#mm-ex', 560, 300, { l: 50, r: 16, t: 26, b: 40 });
    const ai = chart('#mm-ai', 560, 300, { l: 56, r: 16, t: 26, b: 40 });
    axisLabels(kv, 'context length L (tokens, log)', 'cache (log)');
    axisLabels(fl, 'context length L (tokens, log)', 'FLOPs per token (log)');
    axisLabels(ex, 'tokens T in the step (log)', 'distinct experts per layer');
    axisLabels(ai, 'tokens T in the step (log)', 'rows per touched expert (log)');
    const tickL = [256, 1024, 4096, 16384, 65536, 262144];

    function kvChart(c) {
      const { W, H, m, gx, gy, body } = kv;
      const x = d3.scaleLog().domain([256, C.maxPos]).range([m.l, W - m.r]);
      const series = [
        ['GQA in all 60 layers', L => c.B * L * C.allAttnBytesTok, 'var(--route-s)'],
        ['DeepSeek-V3 (MLA)', L => c.B * L * 70272, 'var(--faint)'],
        ['Qwen3.5 hybrid', L => M.cacheBytes(c.B, L), 'var(--mem-s)'],
      ];
      const y = d3.scaleLog().domain([c.B * 256 * 30720 * 0.5, Math.max(c.B * C.maxPos * C.allAttnBytesTok * 2, 2e11)]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues(tickL).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
      body.selectAll('*').remove();
      [[80e9, 'one 80 GB GPU'], [640e9, '8 GPUs (640 GB)']].forEach(d => {
        if (d[0] < y.domain()[0] || d[0] > y.domain()[1]) return;
        body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(d[0])).attr('y2', y(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.5);
        body.append('text').attr('x', W - m.r).attr('y', y(d[0]) - 4).attr('text-anchor', 'end').style('font-size', '10.5px').text(d[1]);
      });
      const Ls = logspace(256, C.maxPos, 40), Lc = Math.max(256, c.L);
      body.append('path').attr('d', d3.line().x(L => x(L)).y(() => y(M.stateBytes(c.B)))(Ls)).style('fill', 'none').style('stroke', 'var(--mem-s)').style('stroke-width', 1.5).style('stroke-dasharray', '3 4');
      body.append('text').attr('x', W - m.r - 4).attr('y', y(M.stateBytes(c.B)) + 14).attr('text-anchor', 'end').style('font-size', '10.5px').text('DeltaNet state floor ' + F.si(M.stateBytes(c.B), 'B'));
      series.forEach(([name, f, colr], k) => {
        body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(f(L)))(Ls)).style('fill', 'none').style('stroke', colr).style('stroke-width', 2.5);
        const lx = [9000, 40000, 300][k];
        body.append('text').attr('x', x(lx)).attr('y', y(f(lx)) + (k === 1 ? 18 : -7)).attr('class', 'lbl').style('font-size', '11px').style('fill', colr).text(name);
        body.append('circle').attr('cx', x(Lc)).attr('cy', y(f(Lc))).attr('r', 4.5).style('fill', colr);
        if (k === 2) body.append('text').attr('x', Math.min(x(Lc) + 8, W - 80)).attr('y', y(f(Lc)) + 15).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(f(c.L), 'B'));
      });
      body.append('line').attr('x1', x(Lc)).attr('x2', x(Lc)).attr('y1', m.t).attr('y2', H - m.b).style('stroke', 'var(--blue)').style('opacity', 0.5);
    }
    function flChart(c) {
      const { W, H, m, gx, gy, body } = fl;
      const x = d3.scaleLog().domain([64, C.maxPos]).range([m.l, W - m.r]);
      const Ls = logspace(64, C.maxPos, 40);
      const one = L => ctxOf(1, 1, L);
      const tot = L => modelCost(one(L)).total.flops, att = L => attnCore(one(L)), dlt = deltaCore(one(64));
      const y = d3.scaleLog().domain([att(64) * 0.6, tot(C.maxPos) * 1.5]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues([64].concat(tickL)).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, '')));
      body.selectAll('*').remove();
      const ln = (f, colr, dash, w) => body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(f(L)))(Ls)).style('fill', 'none').style('stroke', colr).style('stroke-width', w || 2.5).style('stroke-dasharray', dash || null);
      ln(L => tot(L) - att(L) - dlt, 'var(--gemm-s)');
      ln(() => dlt, 'var(--mem-s)');
      ln(att, 'var(--mm-s)', '6 4');
      ln(tot, 'var(--ink)', null, 2);
      const wts = tot(64) - att(64) - dlt;
      body.append('text').attr('x', x(70)).attr('y', y(wts) - 8).attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--gemm-s)').text('weight GEMMs ≈ 2 × 16B params');
      body.append('text').attr('x', x(70)).attr('y', y(dlt) - 8).attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--mem-s)').text('delta rule, 45 layers');
      body.append('text').attr('x', x(70)).attr('y', y(att(64)) - 8).attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--mm-s)').text('attention core, 15 layers');
      const Lc = Math.max(64, c.L);
      body.append('circle').attr('cx', x(Lc)).attr('cy', y(tot(Lc))).attr('r', 5).style('fill', 'var(--ink)');
      body.append('text').attr('x', Math.min(x(Lc) + 8, W - 120)).attr('y', y(tot(Lc)) - 8).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(tot(Lc), 'FLOP'));
    }
    function expertCharts(c) {
      const Tc = Math.max(1, c.T), TM = Math.pow(2, 17);
      const Ts = d3.range(0, 61).map(i => Math.pow(2, i / 60 * 17));
      {
        const { W, H, m, gx, gy, body } = ex;
        const x = d3.scaleLog().domain([1, TM]).range([m.l, W - m.r]);
        const y = d3.scaleLinear().domain([0, C.experts]).range([H - m.b, m.t]);
        gx.call(d3.axisBottom(x).tickValues([1, 8, 64, 512, 4096, 32768]).tickFormat(d3.format('~s')));
        gy.call(d3.axisLeft(y).tickValues([0, 128, 256, 384, 512]));
        body.selectAll('*').remove();
        body.append('path').attr('d', d3.line().x(T => x(T)).y(T => y(K.uniqExperts(T)))(Ts)).style('fill', 'none').style('stroke', 'var(--route-s)').style('stroke-width', 2.5);
        const u = K.uniqExperts(Tc);
        body.append('circle').attr('cx', x(Math.min(Tc, TM))).attr('cy', y(u)).attr('r', 5).style('fill', 'var(--accent)');
        body.append('text').attr('x', m.l + 8).attr('y', m.t - 8).attr('class', 'lbl').style('font-size', '11.5px')
          .text('T = ' + F.int(Tc) + ': ' + u.toFixed(1) + ' experts → ' + F.si(u * P.expert * 2, 'B') + ' of expert weights per layer');
      }
      {
        const { W, H, m, gx, gy, body } = ai;
        const x = d3.scaleLog().domain([1, TM]).range([m.l, W - m.r]);
        const rows = T => T * C.topk / K.uniqExperts(T);
        const need = HW.ridge;
        const y = d3.scaleLog().domain([1, Math.max(rows(TM), need) * 2]).range([H - m.b, m.t]);
        gx.call(d3.axisBottom(x).tickValues([1, 8, 64, 512, 4096, 32768]).tickFormat(d3.format('~s')));
        gy.call(d3.axisLeft(y).tickValues(logTicks(1, y.domain()[1])).tickFormat(d3.format('~s')));
        body.selectAll('*').remove();
        body.append('rect').attr('x', m.l).attr('width', W - m.r - m.l).attr('y', m.t).attr('height', y(need) - m.t).style('fill', 'var(--mm-s)').style('opacity', 0.1);
        body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(need)).attr('y2', y(need)).style('stroke', 'var(--mm-s)').style('stroke-dasharray', '5 4');
        body.append('text').attr('x', W - m.r).attr('y', y(need) - 5).attr('text-anchor', 'end').style('font-size', '10.5px').text('≈ ' + Math.round(need) + ' rows: compute-bound on an ' + HW.name + ' (bf16)');
        body.append('path').attr('d', d3.line().x(T => x(T)).y(T => y(rows(T)))(Ts)).style('fill', 'none').style('stroke', 'var(--gemm-s)').style('stroke-width', 2.5);
        body.append('circle').attr('cx', x(Math.min(Tc, TM))).attr('cy', y(rows(Math.min(Tc, TM)))).attr('r', 5).style('fill', 'var(--accent)');
        body.append('text').attr('x', m.l + 8).attr('y', m.t - 8).attr('class', 'lbl').style('font-size', '11.5px')
          .text('T = ' + F.int(Tc) + ': ' + rows(Tc).toFixed(1) + ' rows per expert → ' + rows(Tc).toFixed(1) + ' FLOP per weight byte');
      }
    }
    function stats(c) {
      const one = ctxOf(1, 1, c.L);
      const perTok = modelCost(one).total.flops, attTok = attnCore(one), dTok = deltaCore(one);
      const dec = modelCost(ctxOf(c.B, 1, c.L)).total;
      const pre = modelCost(ctxOf(c.B, c.L, c.L)).total;
      const kvB = M.kvBytes(c.B, c.L), stB = M.stateBytes(c.B);
      $('#mm-stats').innerHTML =
        tile(F.si(P.bytes, 'B'), 'weights of the text decoder', 'bf16. The checkpoint files add the vision tower and the MTP head: 807 GB on disk.') +
        tile(F.si(kvB + stB, 'B'), 'inference cache now', F.si(kvB, 'B') + ' K/V (B × L = ' + F.int(c.B * c.L) + ' tokens × 30.7 kB) + ' + F.si(stB, 'B') + ' DeltaNet state') +
        tile(F.si(perTok, 'FLOP'), 'per generated token at L = ' + F.int(c.L), F.si(perTok - attTok - dTok, 'FLOP') + ' weight GEMMs + ' + F.si(dTok, 'FLOP') + ' delta rule + ' + F.si(attTok, 'FLOP') + ' attention') +
        tile(F.si(dec.w, 'B'), 'weights read per decode step', 'for B = ' + F.int(c.B) + ': mixers + head + ' + K.uniqExperts(c.B).toFixed(1) + ' experts per layer · ' + (dec.flops / (dec.w + dec.a)).toFixed(1) + ' FLOP/B') +
        tile(F.si(pre.flops, 'FLOP'), 'to prefill B × L tokens', F.si(pre.flops / (c.B * c.L), 'FLOP') + ' per prompt token (causal attention in 15 layers)') +
        tile(F.time(Math.max(dec.flops / HW.bf16, (dec.w + dec.a) / HW.hbm) / 8), 'decode step, 8 × ' + HW.name + ' lower bound', 'weights and FLOPs split evenly over 8 GPUs at peak bandwidth; real systems add communication');
    }
    function table(c) {
      const ids = G.layerOps(kind);
      const rows = ids.map(id => ({ id, inf: G.info[id], k: G.cost[id](c) })).filter(r => r.k.flops || r.k.w || r.k.a);
      const tot = K.sum(rows.map(r => r.k));
      const maxF = d3.max(rows, r => r.k.flops) || 1;
      $('#mm-tsub').innerHTML = (kind === 'linear' ? 'Gated DeltaNet layer (× 45)' : 'Gated attention layer (× 15)') + ', ' + (c.mode === 'prefill' ? 'prefill of B = ' + F.int(c.B) + ' × ' + F.int(c.L) + ' tokens' : 'one decode step, B = ' + F.int(c.B) + ', L = ' + F.int(c.L)) +
        '. Times are roofline lower bounds on one ' + HW.name + '.';
      let h = '<tr><th>operation</th><th class="num">FLOPs</th><th>share</th><th class="num">weights</th><th class="num">activations</th><th class="num">FLOP/B</th><th>bound</th><th class="num">≥ time</th></tr>';
      rows.forEach(r => {
        const b = r.k.w + r.k.a, tc = r.k.flops / HW.bf16, tm = b / HW.hbm;
        h += '<tr><td>' + r.inf.title + '</td><td class="num">' + F.si(r.k.flops, '') + '</td><td class="barc"><i style="width:' + (r.k.flops / maxF * 100) + '%"></i></td><td class="num">' + F.si(r.k.w, 'B') + '</td><td class="num">' + F.si(r.k.a, 'B') + '</td><td class="num">' + (b ? (r.k.flops / b).toFixed(1) : '–') + '</td><td class="' + (!b ? 'muted">fused' : tm >= tc ? 'bound-m">memory' : 'bound-c">compute') + '</td><td class="num">' + F.time(Math.max(tc, tm)) + '</td></tr>';
      });
      const tb = tot.w + tot.a;
      h += '<tr class="tot"><td>Layer total</td><td class="num">' + F.si(tot.flops, '') + '</td><td></td><td class="num">' + F.si(tot.w, 'B') + '</td><td class="num">' + F.si(tot.a, 'B') + '</td><td class="num">' + (tot.flops / tb).toFixed(1) + '</td><td></td><td class="num">' +
        F.time(d3.sum(rows, r => Math.max(r.k.flops / HW.bf16, (r.k.w + r.k.a) / HW.hbm))) + '</td></tr>';
      $('#mm-table').innerHTML = h;
    }
    return { update(c) { stats(c); kvChart(c); flChart(c); expertCharts(c); table(c); } };
  }

  // =====================================================================================
  // Parameters lab
  // =====================================================================================
  function buildParams(root) {
    root.innerHTML = `<div class="lab">
      <h1>Where the 397B parameters live</h1>
      <p class="lede">Each rectangle’s area is a share of the parameters. Switch to <b>Used per token</b> to see what a single token touches: every token mixer, the shared experts and the head, but only 10 of the 512 routed experts in each layer.</p>
      <div class="card">
        <div class="card-h">
          <div class="seg" id="pa-mode"><button data-v="stored" class="on">Stored</button><button data-v="active">Used per token</button></div>
          <label class="chk"><input type="checkbox" id="pa-mtp"> include the MTP head</label>
        </div>
        <div id="pa-scale" style="margin:14px 0 10px"></div>
        <svg class="chart" id="pa-tree" viewBox="0 0 1100 580"></svg>
        <div class="legend-grid" id="pa-legend" style="margin-top:10px"></div>
      </div>
      <div class="card"><h2>Parameter budget</h2><p class="sub">Exact counts from config.json and the checkpoint’s tensor shapes, text decoder only. “Used per token” counts the embedding table as used, like Qwen’s 17B figure.</p><div class="tablewrap"><table class="ops" id="pa-table"></table></div></div>
    </div>`;
    const COL = { gdn: 'var(--mem-s)', attn: 'var(--mm-s)', routed: 'var(--route-s)', shared: 'var(--gemm-s)', router: 'var(--op-s)', io: 'var(--stack-s)', norm: 'var(--faint)', mtp: 'var(--comm-s)' };
    const NAMES = { gdn: 'Gated DeltaNet weights', attn: 'gated attention weights', routed: 'routed experts', shared: 'shared experts', router: 'routers and shared gates', io: 'embedding and LM head', norm: 'norms', mtp: 'MTP head' };
    const leaf = (id, name, type, v, act) => ({ id, name, type, stored: v, active: act == null ? v : act });
    function data(mtp) {
      const nL = C.linLayers, nF = C.fullLayers, n = C.layers;
      const ch = [
        { id: 'io', name: 'Embedding & LM head', children: [leaf('emb', 'Embedding', 'io', P.embed), leaf('head', 'LM head', 'io', P.head)] },
        { id: 'gdn', name: 'DeltaNet mixers × 45', children: [
          leaf('qkv', 'in_proj_qkv × 45', 'gdn', nL * P.qkv), leaf('z', 'in_proj_z × 45', 'gdn', nL * P.z), leaf('lout', 'out_proj × 45', 'gdn', nL * P.lout),
          leaf('lsm', 'gates, conv, small × 45', 'gdn', nL * (P.a + P.b + P.conv + P.linSmall))] },
        { id: 'attn', name: 'Attention mixers × 15', children: [
          leaf('wq', 'W_Q (query + gate) × 15', 'attn', nF * P.wq), leaf('wkv', 'W_K, W_V × 15', 'attn', nF * (P.wk + P.wv)), leaf('wo', 'W_O × 15', 'attn', nF * P.wo)] },
        { id: 'moe', name: 'MoE FFN × 60', children: [
          leaf('routed', 'Routed experts 512 × 60', 'routed', n * P.routed, n * C.topk * P.expert),
          leaf('shared', 'Shared experts × 60', 'shared', n * P.expert),
          leaf('router', 'Routers + shared gates × 60', 'router', n * (P.gateW + P.sharedGate))] },
        { id: 'norms', name: 'Norms', children: [leaf('norm', 'RMSNorm gains (all)', 'norm', n * P.layerNorms + nF * P.qkNorms + P.finalNorm)] },
      ];
      if (mtp) ch.push({ id: 'mtp', name: 'MTP head', children: [
        leaf('mtpb', 'MTP attention + MoE layer', 'mtp', P.fullLayer, P.fullLayerActive), leaf('mtpp', 'mtp.fc + norms', 'mtp', P.mtpFc + 3 * C.d)] });
      return { id: 'root', name: 'Qwen3.5-397B-A17B', children: ch };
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
        .text(d => (d.x1 - d.x0 > 150 ? d.data.name + ' · ' + F.si(d.value, '') + '(' + (d.value / total * 100).toFixed(1) + '%)' : (d.x1 - d.x0 > 44 ? F.si(d.value, '').trim() : '')));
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
      all.select('text.v').transition(t).attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 30).text(d => (show(d) ? F.si(d.value, '') + '· ' + (d.value / total * 100).toFixed(1) + '%' : ''));
      const flat = data(mtp).children.flatMap(c => c.children);
      const sto = d3.sum(flat, d => d.stored), ac = d3.sum(flat, d => d.active);
      $('#pa-scale').innerHTML = '<div class="small" style="display:grid;grid-template-columns:170px 1fr;gap:6px 10px;align-items:center">' +
        '<span>stored <b class="mono">' + F.si(sto, '') + '</b></span><div style="height:14px;border-radius:7px;background:var(--stack-s);opacity:.7"></div>' +
        '<span>used per token <b class="mono">' + F.si(ac, '') + '</b></span><div style="height:14px;border-radius:7px;width:' + (ac / sto * 100).toFixed(2) + '%;background:var(--accent)"></div></div>' +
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

  window.QW35_LABS = {
    router: lazy('router', buildRouter),
    delta: lazy('delta', buildDelta),
    attention: lazy('attention', buildAttention),
    memory: lazy('memory', buildMemory),
    params: lazy('params', buildParams),
  };
})();
