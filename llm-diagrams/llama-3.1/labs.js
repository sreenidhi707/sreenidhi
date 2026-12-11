/* Llama 3.1 inference explorer: interactive labs (attention, sizes, compute & memory, parameters). */
(function () {
  'use strict';
  const M = window.LL31, G = window.LL31_GRAPH, C = M.C, P = M.P, F = M.fmt, K = M.cost, HW = M.HW, ALL = M.ALL;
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
  const SZ = ['8b', '70b', '405b'], SCOL = { '8b': 'var(--blue)', '70b': 'var(--mm-s)', '405b': 'var(--accent)' };
  const sizeLink = k => (k === M.size ? '<b>' + ALL[k].C.name + '</b>' : '<a href="#size=' + k + '" data-size="' + k + '">' + ALL[k].C.name + '</a>');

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
  // size links inside labs reload the page at that size
  document.addEventListener('click', ev => {
    const a = ev.target.closest('a[data-size]');
    if (!a) return;
    ev.preventDefault();
    const btn = document.querySelector('#size button[data-v="' + a.dataset.size + '"]');
    if (btn) btn.click();
  });

  // whole-model cost of one step: layers + head + embedding + final norm
  function modelCost(c, key) {
    const k = key || M.size, Cc = ALL[k].C, Pc = ALL[k].P;
    if (k === M.size) {
      const parts = { layers: K.scale(G.layerCost(c), C.layers), head: G.cost.head(c), emb: G.cost.emb(c), fn: G.cost.fn(c) };
      return { parts, total: K.sum(Object.values(parts)) };
    }
    // another size: same formulas with its dimensions (used by the sizes lab)
    const H = Cc.heads, pairs = c.B * H * K.pairs(c);
    const lay = K.sum([K.gemm(c.T, Cc.d, Cc.qDim + 2 * Cc.kvDim), K.gemm(c.T, Cc.qDim, Cc.d), K.gemm(c.T, Cc.d, 2 * Cc.ff), K.gemm(c.T, Cc.ff, Cc.d),
      { flops: 4 * pairs * Cc.headDim + 7 * pairs, w: 0, a: 4 * c.B * c.L * Cc.kvDim }]);
    const total = K.sum([K.scale(lay, Cc.layers), K.gemm(c.B, Cc.d, Cc.vocab), { flops: 0, w: 2 * c.T * Cc.d, a: 0 }]);
    return { total, P: Pc };
  }
  const attnCore = c => C.layers * G.coreFlops(c);

  // =====================================================================================
  // Attention lab
  // =====================================================================================
  function buildAttention(root) {
    root.innerHTML = `<div class="lab">
      <h1>Attention lab</h1>
      <p class="lede">Llama 3.1’s self-attention from four angles: what each token leaves in the cache, how prefill differs from decode, how ${C.heads} query heads share 8 key/value heads, and how the RoPE frequencies were rescaled for a 131,072-token context.</p>
      <div class="card">
        <h2>What each token leaves behind</h2>
        <p class="sub">K and V per token, summed over all ${C.layers} layers of Llama 3.1 ${C.name}, for three ways of laying out the heads. Llama uses the middle one.</p>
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
        <h2>Grouped-query attention: ${C.heads} query heads, 8 key/value heads</h2>
        <p class="sub">Every query head has its own 128-dim query, but each group of ${C.groups} consecutive heads reads the same key/value head. Hover a query head. The cache only ever stores the 8 shared heads.</p>
        <svg class="chart" id="gq-svg" viewBox="0 0 900 250"></svg>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>RoPE: 64 rotating pairs, rescaled for long context</h2><p class="sub">Pair j turns by p · θ′<sub>j</sub> radians at position p. Llama 3 was pre-trained with θ<sub>j</sub> = 500,000<sup>−2j/128</sup> on 8,192-token sequences; Llama 3.1 rescales the slow pairs so that 131,072 positions fall within angles the model already knows. Ring colour: <span style="color:var(--blue)">kept</span>, <span style="color:var(--mm-s)">blended</span>, <span style="color:var(--accent)">slowed 8×</span>.</p></div>
          <div class="btns"><button class="btn primary" id="rp-play">▶ Play</button>
            <select id="rp-speed" class="btn" aria-label="Speed"><option value="1">1 token / frame</option><option value="16" selected>16 tokens / frame</option><option value="256">256 tokens / frame</option><option value="4096">4096 tokens / frame</option></select></div>
        </div>
        <div class="inline-ctl"><label>position p <input type="range" id="rp-pos" min="0" max="1000" value="0" style="width:320px"></label><span class="pill" id="rp-posv"></span></div>
        <svg class="chart" id="rp-dials" viewBox="0 0 900 200"></svg>
        <h3>Wavelength of each pair: tokens per full turn. Black tick: before scaling · bar: after</h3>
        <svg class="chart" id="rp-wl" viewBox="0 0 900 320"></svg>
        <p class="small muted">Rule (transformers <code>_compute_llama3_parameters</code>): with factor 8, low_freq_factor 1, high_freq_factor 4 and an original context of 8,192, pairs whose wavelength is under 8,192 / 4 = 2,048 tokens keep their frequency, pairs over 8,192 / 1 tokens are divided by 8, and in between the two are mixed with weight s = (8192 / wavelength − 1) / 3.</p>
      </div>
    </div>`;

    // ---- cache bars
    const rows = [
      { k: 'Multi-head attention: K and V for all ' + C.heads + ' heads in every layer', v: C.mhaBytesTok, col: 'var(--comm-s)' },
      { k: 'Llama 3.1: grouped-query attention, 8 KV heads', v: C.kvBytesTok, col: 'var(--mem-s)' },
      { k: 'Multi-query attention: a single KV head', v: 2 * 2 * C.headDim * C.layers, col: 'var(--route-s)' },
    ];
    const cs = d3.select('#at-cache');
    const xs = d3.scaleLinear().domain([0, rows[0].v]).range([0, 560]);
    const cbars = [];
    rows.forEach((r, i) => {
      const y = 18 + i * 70;
      cs.append('text').attr('x', 0).attr('y', y).attr('class', 'lbl').text(r.k);
      cbars.push(cs.append('rect').attr('x', 0).attr('y', y + 10).attr('height', 28).attr('rx', 4).attr('width', 0).style('fill', r.col).datum(r));
      cs.append('text').attr('class', 'mono cv').attr('y', y + 29).attr('x', Math.max(3, xs(r.v)) + 10).style('font-size', '11.5px')
        .text(F.si(r.v, 'B') + ' per token' + (i === 1 ? ' · ' + (rows[0].v / r.v) + '× less than multi-head' : ''));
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
        ['scores tensor', none ? '–' : '[B, ' + S + ', ' + C.heads + ', ' + L + ']'],
        ['query-key pairs per head (causal)', none ? '–' : String(ph === 0 ? NP * (NP + 1) / 2 : L)],
        ['K/V read per layer (B = 1)', none ? '–' : F.si(L * C.kvBytesTokLayer, 'B')],
        ['K/V written this step, all ' + C.layers + ' layers', none ? '–' : F.si(S * C.kvBytesTok, 'B')],
      ];
      infoRows.select('text.k').text((d, i) => vals[i][0]);
      infoRows.select('text.v').text((d, i) => vals[i][1]);
      $('#pd-narr').innerHTML = none ? 'Press <b>Play</b>: a 10-token prompt is prefilled, then 8 tokens are generated one at a time.'
        : ph === 0 ? '<b>Prefill.</b> All 10 prompt tokens go through the layer together: S = L = 10. The causal mask limits token s to keys t ≤ s, so 55 of the 100 query-key pairs are computed per head. All 10 K/V rows are written in this one step. Every GEMM has T = 10·B rows, so prefill is compute-bound.'
          : '<b>Decode step ' + ph + '.</b> One new token: S = 1, L = ' + L + '. Its single query row reads all ' + L + ' cached rows, and one new K/V row is appended in every layer.';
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
    const gq = d3.select('#gq-svg'), GW = 860, gap = 10, x0 = 20;
    const cw = (GW - 7 * gap) / C.heads, grpW = cw * C.groups;
    const qx = h => x0 + h * cw + Math.floor(h / C.groups) * gap;
    const kvc = g => x0 + g * (grpW + gap) + grpW / 2;
    const gcol = g => 'var(--r' + g + ')';
    gq.append('text').attr('x', x0).attr('y', 18).attr('class', 'lbl').text(C.heads + ' query heads · each q [128] from W_Q');
    const links = gq.append('g').selectAll('path').data(d3.range(C.heads)).join('path')
      .attr('d', h => { const g = Math.floor(h / C.groups), x1 = qx(h) + cw / 2, x2 = kvc(g) + ((h % C.groups) - (C.groups - 1) / 2) * Math.min(6, 90 / C.groups); return 'M' + x1 + ',62 C' + x1 + ',120 ' + x2 + ',120 ' + x2 + ',170'; })
      .style('fill', 'none').style('stroke', h => gcol(Math.floor(h / C.groups))).style('stroke-width', 1.4).style('opacity', 0.55);
    const qh = gq.append('g').selectAll('g').data(d3.range(C.heads)).join('g').attr('transform', h => 'translate(' + qx(h) + ',30)').style('cursor', 'pointer');
    qh.append('rect').attr('width', Math.max(2, cw - 1.5)).attr('height', 32).attr('rx', Math.min(4, cw / 3)).style('fill', h => gcol(Math.floor(h / C.groups))).style('fill-opacity', 0.75);
    if (cw >= 18) qh.append('text').attr('x', cw / 2).attr('y', 20).attr('text-anchor', 'middle').style('fill', '#fff').style('font', '600 10px var(--mono)').text(h => h);
    d3.range(8).forEach(g => {
      gq.append('rect').attr('x', kvc(g) - grpW / 2).attr('y', 170).attr('width', grpW).attr('height', 54).attr('rx', 8).style('fill', 'var(--mem-f)').style('stroke', gcol(g)).style('stroke-width', 1.5);
      gq.append('text').attr('x', kvc(g)).attr('y', 192).attr('text-anchor', 'middle').attr('class', 'lbl').text('KV head ' + g);
      gq.append('text').attr('x', kvc(g)).attr('y', 210).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '10.5px').text('heads ' + g * C.groups + '–' + ((g + 1) * C.groups - 1));
    });
    qh.on('mouseenter', (ev, h) => { links.style('opacity', d => (d === h ? 1 : 0.12)).style('stroke-width', d => (d === h ? 3.5 : 1.4)); })
      .on('mousemove', (ev, h) => TT.show('<b>query head ' + h + '</b><br>reads KV head ' + Math.floor(h / C.groups) + '<br>scores [B, S, L] · output [B, S, 128]', ev))
      .on('mouseleave', () => { TT.hide(); links.style('opacity', 0.55).style('stroke-width', 1.4); });
    function drawLinks() {
      links.each(function (h) {
        const len = this.getTotalLength();
        d3.select(this).attr('stroke-dasharray', len).attr('stroke-dashoffset', len).transition().delay(dur(h * 600 / C.heads)).duration(dur(600)).attr('stroke-dashoffset', 0);
      });
    }

    // ---- RoPE dials (scaled frequencies) and wavelengths
    const R = M.rope(), BC = { high: 'var(--blue)', mid: 'var(--mm-s)', low: 'var(--accent)' };
    const dl = d3.select('#rp-dials');
    const dg = dl.append('g').selectAll('g').data(R).join('g').attr('transform', f => 'translate(' + (20 + (f.j % 32) * 27.4) + ',' + (34 + Math.floor(f.j / 32) * 80) + ')');
    dg.append('circle').attr('r', 11).style('fill', 'var(--bg)').style('stroke', f => BC[f.band]).style('stroke-width', 2);
    const hands = dg.append('line').attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', -10).style('stroke', 'var(--ink)').style('stroke-width', 2).style('stroke-linecap', 'round');
    dg.append('text').attr('y', 26).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '8.5px').text(f => f.j);
    dg.on('mousemove', (ev, f) => TT.show('<b>pair j = ' + f.j + '</b> · ' + ({ high: 'kept', mid: 'blended', low: 'slowed 8×' })[f.band] + '<br>wavelength ' + F.si(f.wl, '') + 'tokens → ' + F.si(f.wlScaled, '') + 'tokens', ev)).on('mouseleave', () => TT.hide());
    dl.append('text').attr('x', 8).attr('y', 190).attr('class', 'lbl').style('font-size', '11px').text('pairs 0–31 (top row, fastest first) and 32–63 (bottom row). Hover a dial for its wavelength.');
    const rp = { p: 0, playing: false, timer: null };
    const toP = v => Math.round(Math.exp(v / 1000 * Math.log(C.maxPos))) - 1;
    const fromP = p => Math.log(p + 1) / Math.log(C.maxPos) * 1000;
    function rpRender() {
      hands.attr('transform', f => 'rotate(' + ((rp.p * f.scaled * 180 / Math.PI) % 360) + ')');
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
    const WW = 900, WH = 320, wm = { l: 60, r: 14, t: 18, b: 34 };
    const WL = d3.select('#rp-wl');
    const wxs = d3.scaleBand().domain(R.map(f => f.j)).range([wm.l, WW - wm.r]).padding(0.15);
    const wys = d3.scaleLog().domain([3, 3e7]).range([WH - wm.b, wm.t]);
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (WH - wm.b) + ')').call(d3.axisBottom(wxs).tickValues(R.filter(f => f.j % 8 === 0).map(f => f.j)));
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(' + wm.l + ',0)').call(d3.axisLeft(wys).tickValues(logTicks(10, 1e7)).tickFormat(d3.format('~s')));
    WL.append('text').attr('x', (WW + wm.l) / 2).attr('y', WH - 4).attr('text-anchor', 'middle').text('pair index j');
    [[2048, '2,048: faster pairs are kept'], [C.origMax, '8,192: pre-training context; slower pairs are divided by 8'], [C.maxPos, '131,072: Llama 3.1 context']].forEach(d => {
      WL.append('line').attr('x1', wm.l).attr('x2', WW - wm.r).attr('y1', wys(d[0])).attr('y2', wys(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4').style('opacity', 0.55);
      WL.append('text').attr('x', wm.l + 6).attr('y', wys(d[0]) - 5).attr('class', 'lbl').style('font-size', '11px').text(d[1]);
    });
    const sbars = WL.append('g').selectAll('rect.s').data(R).join('rect').attr('class', 's').attr('x', f => wxs(f.j) + 1).attr('width', Math.max(1, wxs.bandwidth() - 2))
      .attr('y', f => wys(f.wl)).attr('height', f => wys(3) - wys(f.wl)).attr('rx', 1.5).style('fill', f => BC[f.band]).style('opacity', 0.8)
      .on('mousemove', (ev, f) => TT.show('<b>pair j = ' + f.j + '</b><br>original: one turn every ' + F.si(f.wl, '') + 'tokens<br>Llama 3.1: every ' + F.si(f.wlScaled, '') + 'tokens', ev)).on('mouseleave', () => TT.hide());
    WL.append('g').style('pointer-events', 'none').selectAll('line').data(R).join('line').attr('x1', f => wxs(f.j) - 1).attr('x2', f => wxs(f.j) + wxs.bandwidth() + 1)
      .attr('y1', f => wys(f.wl)).attr('y2', f => wys(f.wl)).style('stroke', 'var(--ink)').style('stroke-width', 2);
    function growWl() { sbars.attr('y', f => wys(f.wl)).attr('height', f => wys(3) - wys(f.wl)).transition().delay(f => dur(400 + f.j * 12)).duration(dur(700)).attr('y', f => wys(f.wlScaled)).attr('height', f => wys(3) - wys(f.wlScaled)); }

    let entered = false;
    return { enter() { growBars(); drawLinks(); growWl(); if (!entered) { entered = true; setTimeout(pdPlay, 500); } } };
  }

  // =====================================================================================
  // Sizes lab
  // =====================================================================================
  function buildSizes(root) {
    root.innerHTML = `<div class="lab">
      <h1>8B, 70B and 405B side by side</h1>
      <p class="lede">The three Llama 3.1 models share one design. They differ in width, depth, number of query heads and MLP width. The vocabulary, the 128-dim heads, the 8 key/value heads and the RoPE settings are identical. Click a size name to open the explorer at that size.</p>
      <div class="card"><h2>Configuration</h2><p class="sub">From each model’s config.json. The highlighted column is the size this page is showing.</p><div class="tablewrap" style="max-height:none"><table class="ops" id="sz-table"></table></div></div>
      <div class="row2">
        <div class="card"><h2>Do the weights fit?</h2><p class="sub">Weight bytes against GPU memory. The 405B FP8 bar uses Meta’s recipe (MLP in FP8 except the first and last layer). Dashed lines: one 80 GB H100, eight H100s, eight 141 GB H200s.</p><svg class="chart" id="sz-fit" viewBox="0 0 560 300"></svg></div>
        <div class="card"><h2>Room left for the KV cache</h2><p class="sub">On one 8 × H100 server (640 GB), after the weights: how many tokens of context fit, summed over all sequences in the batch.</p><svg class="chart" id="sz-room" viewBox="0 0 560 300"></svg></div>
      </div>
      <div class="row2">
        <div class="card"><h2>One layer: attention versus MLP</h2><p class="sub">Parameters per layer. The MLP is about four fifths of every layer at every size.</p><svg class="chart" id="sz-layer" viewBox="0 0 560 280"></svg></div>
        <div class="card"><h2>Cache per token versus model size</h2><p class="sub">KV bytes per token grow only with depth, because all three sizes keep 8 KV heads. Per parameter, the 405B model’s cache is ${(ALL['8b'].C.kvBytesTok / ALL['8b'].P.total / (ALL['405b'].C.kvBytesTok / ALL['405b'].P.total)).toFixed(1)}× smaller than the 8B model’s.</p><svg class="chart" id="sz-kv" viewBox="0 0 560 280"></svg></div>
      </div>
    </div>`;
    // table
    const rowsDef = [
      ['hidden size d', k => F.int(ALL[k].C.d)], ['layers', k => ALL[k].C.layers], ['query heads', k => ALL[k].C.heads], ['KV heads', k => 8],
      ['query heads per KV head', k => ALL[k].C.groups], ['head dim', k => 128], ['MLP width', k => F.int(ALL[k].C.ff)], ['MLP width ÷ d', k => (ALL[k].C.ff / ALL[k].C.d).toFixed(2)],
      ['vocabulary', k => '128,256'], ['context', k => '131,072'],
      ['parameters', k => F.pm(ALL[k].P.total)], ['per layer: attention', k => F.pm(ALL[k].P.attn)], ['per layer: MLP', k => F.pm(ALL[k].P.mlp)],
      ['KV cache per token', k => F.si(ALL[k].C.kvBytesTok, 'B')], ['weights, bf16', k => F.si(ALL[k].P.bytes, 'B')],
      ['weights, FP8 (Meta’s release)', k => (k === '405b' ? F.si(ALL[k].P.bytesFp8, 'B') : '–')],
      ['FLOPs per token, short context', k => F.si(2 * (ALL[k].P.total - ALL[k].P.embed), 'FLOP')],
    ];
    let h = '<tr><th></th>' + SZ.map(k => '<th class="num"' + (k === M.size ? ' style="background:var(--bg2)"' : '') + '>' + sizeLink(k) + '</th>').join('') + '</tr>';
    rowsDef.forEach(([name, f]) => { h += '<tr><td>' + name + '</td>' + SZ.map(k => '<td class="num"' + (k === M.size ? ' style="background:var(--bg2);font-weight:600"' : '') + '>' + f(k) + '</td>').join('') + '</tr>'; });
    $('#sz-table').innerHTML = h;

    // fit chart
    {
      const ch = chart('#sz-fit', 560, 300, { l: 120, r: 20, t: 20, b: 40 });
      axisLabels(ch, 'weight bytes', '');
      const items = SZ.map(k => ({ n: ALL[k].C.name + ' bf16', v: ALL[k].P.bytes, k })).concat([{ n: '405B FP8', v: ALL['405b'].P.bytesFp8, k: '405b' }]);
      const x = d3.scaleLinear().domain([0, 1200e9]).range([ch.m.l, ch.W - ch.m.r]);
      const y = d3.scaleBand().domain(items.map(d => d.n)).range([ch.m.t, ch.H - ch.m.b]).padding(0.3);
      ch.gx.call(d3.axisBottom(x).ticks(6).tickFormat(v => F.si(v, 'B')));
      ch.gy.call(d3.axisLeft(y));
      [[80e9, '1 × H100'], [640e9, '8 × H100'], [1128e9, '8 × H200']].forEach(d => {
        ch.body.append('line').attr('x1', x(d[0])).attr('x2', x(d[0])).attr('y1', ch.m.t - 8).attr('y2', ch.H - ch.m.b).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.5);
        ch.body.append('text').attr('x', x(d[0]) + 3).attr('y', ch.m.t - 8).style('font-size', '10px').text(d[1]);
      });
      ch.body.selectAll('rect').data(items).join('rect').attr('x', ch.m.l).attr('y', d => y(d.n)).attr('height', y.bandwidth()).attr('rx', 3)
        .style('fill', d => SCOL[d.k]).style('opacity', d => (d.n === '405B FP8' ? 0.55 : 0.85)).attr('width', 0)
        .transition().duration(dur(800)).attr('width', d => x(d.v) - ch.m.l);
      ch.body.selectAll('text.v').data(items).join('text').attr('class', 'v mono').style('font-size', '10.5px').attr('x', d => x(d.v) + 5).attr('y', d => y(d.n) + y.bandwidth() / 2 + 4)
        .text(d => F.si(d.v, 'B') + ' · ' + Math.ceil(d.v / 80e9) + ' H100' + (Math.ceil(d.v / 80e9) > 1 ? 's' : ''));
    }
    // room chart
    {
      const ch = chart('#sz-room', 560, 300, { l: 120, r: 20, t: 20, b: 40 });
      axisLabels(ch, 'tokens of KV cache that fit (log)', '');
      const cap = 640e9;
      const items = SZ.map(k => ({ n: ALL[k].C.name + ' bf16', w: ALL[k].P.bytes, k })).concat([{ n: '405B FP8', w: ALL['405b'].P.bytesFp8, k: '405b' }])
        .map(d => Object.assign(d, { tok: Math.max(0, (cap - d.w) / ALL[d.k].C.kvBytesTok) }));
      const x = d3.scaleLog().domain([1e4, 1e7]).range([ch.m.l, ch.W - ch.m.r]);
      const y = d3.scaleBand().domain(items.map(d => d.n)).range([ch.m.t, ch.H - ch.m.b]).padding(0.3);
      ch.gx.call(d3.axisBottom(x).tickValues([1e4, 1e5, 1e6, 1e7]).tickFormat(d3.format('~s')));
      ch.gy.call(d3.axisLeft(y));
      ch.body.append('line').attr('x1', x(C.maxPos)).attr('x2', x(C.maxPos)).attr('y1', ch.m.t - 8).attr('y2', ch.H - ch.m.b).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.5);
      ch.body.append('text').attr('x', x(C.maxPos) + 3).attr('y', ch.m.t - 8).style('font-size', '10px').text('one full 131K context');
      items.forEach(d => {
        if (!d.tok) {
          ch.body.append('text').attr('x', ch.m.l + 6).attr('y', y(d.n) + y.bandwidth() / 2 + 4).style('font-size', '11px').style('fill', 'var(--bad)').text('weights alone exceed 640 GB');
          return;
        }
        ch.body.append('rect').attr('x', ch.m.l).attr('y', y(d.n)).attr('height', y.bandwidth()).attr('rx', 3).style('fill', SCOL[d.k]).style('opacity', 0.8).attr('width', 0)
          .transition().duration(dur(800)).attr('width', x(Math.max(1e4, d.tok)) - ch.m.l);
        ch.body.append('text').attr('class', 'mono').style('font-size', '10.5px').attr('x', x(Math.max(1e4, d.tok)) + 5).attr('y', y(d.n) + y.bandwidth() / 2 + 4)
          .text(F.si(d.tok, '') + 'tokens ≈ ' + (d.tok / C.maxPos).toFixed(1) + ' × 131K');
      });
    }
    // layer composition
    {
      const ch = chart('#sz-layer', 560, 280, { l: 60, r: 20, t: 20, b: 40 });
      axisLabels(ch, '', 'parameters per layer');
      const x = d3.scaleBand().domain(SZ).range([ch.m.l, ch.W - ch.m.r]).padding(0.35);
      const y = d3.scaleLinear().domain([0, ALL['405b'].P.layer * 1.1]).range([ch.H - ch.m.b, ch.m.t]);
      ch.gx.call(d3.axisBottom(x).tickFormat(k => ALL[k].C.name));
      ch.gy.call(d3.axisLeft(y).ticks(5).tickFormat(v => F.pm(v)));
      SZ.forEach(k => {
        const Pk = ALL[k].P;
        ch.body.append('rect').attr('x', x(k)).attr('width', x.bandwidth()).attr('y', y(Pk.attn)).attr('height', y(0) - y(Pk.attn)).style('fill', 'var(--mm-s)').style('opacity', 0.85);
        ch.body.append('rect').attr('x', x(k)).attr('width', x.bandwidth()).attr('y', y(Pk.attn + Pk.mlp)).attr('height', y(Pk.attn) - y(Pk.attn + Pk.mlp)).style('fill', 'var(--gemm-s)').style('opacity', 0.85);
        ch.body.append('text').attr('x', x(k) + x.bandwidth() / 2).attr('y', y(Pk.layer) - 6).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '10.5px').text(F.pm(Pk.layer) + ' · MLP ' + (Pk.mlp / Pk.layer * 100).toFixed(0) + '%');
      });
      [['var(--gemm-s)', 'MLP: gate, up, down'], ['var(--mm-s)', 'attention: Q, K, V, O']].forEach((d, i) => {
        ch.body.append('rect').attr('x', ch.m.l + 10).attr('y', ch.m.t + i * 18).attr('width', 11).attr('height', 11).style('fill', d[0]);
        ch.body.append('text').attr('x', ch.m.l + 26).attr('y', ch.m.t + 10 + i * 18).style('font-size', '11px').text(d[1]);
      });
    }
    // kv per token vs params
    {
      const ch = chart('#sz-kv', 560, 280, { l: 70, r: 20, t: 20, b: 40 });
      axisLabels(ch, 'parameters (log)', 'KV bytes per token');
      const x = d3.scaleLog().domain([5e9, 6e11]).range([ch.m.l, ch.W - ch.m.r]);
      const y = d3.scaleLinear().domain([0, 600e3]).range([ch.H - ch.m.b, ch.m.t]);
      ch.gx.call(d3.axisBottom(x).tickValues([1e10, 3e10, 1e11, 3e11]).tickFormat(v => F.pm(v)));
      ch.gy.call(d3.axisLeft(y).ticks(5).tickFormat(v => F.si(v, 'B')));
      SZ.forEach(k => {
        const px = x(ALL[k].P.total), py = y(ALL[k].C.kvBytesTok);
        ch.body.append('circle').attr('cx', px).attr('cy', py).attr('r', k === M.size ? 8 : 6).style('fill', SCOL[k]);
        ch.body.append('text').attr('x', px + 10).attr('y', py + 4).style('font-size', '11px').text(ALL[k].C.name + ': ' + F.si(ALL[k].C.kvBytesTok, 'B') + ' (' + ALL[k].C.layers + ' layers)');
      });
    }
    return {};
  }

  // =====================================================================================
  // Compute & memory lab
  // =====================================================================================
  function buildMemory(root) {
    root.innerHTML = `<div class="lab">
      <h1>Compute &amp; memory</h1>
      <p class="lede">What one forward step of Llama 3.1 ${C.name} costs at the toolbar settings (phase, batch B, context L): weights, cache, FLOPs and bytes, from the same per-operation formulas the diagrams use. Numbers are idealized: one device, peak bandwidth, no parallelism overheads.</p>
      <div class="stats" id="mm-stats"></div>
      <div class="row2" style="margin-top:18px">
        <div class="card"><h2>KV cache versus context</h2><p class="sub">Total cache for the current batch B, for all three sizes (this size drawn thicker).</p><svg class="chart" id="mm-kv" viewBox="0 0 560 330"></svg></div>
        <div class="card"><h2>FLOPs per generated token</h2><p class="sub">One decode step for one sequence. The weight GEMMs cost about 2 × parameters at any context; attention grows with L and overtakes them at long contexts.</p><svg class="chart" id="mm-fl" viewBox="0 0 560 330"></svg></div>
      </div>
      <div class="card">
        <h2>Why decode is memory-bound, and how batching helps</h2>
        <p class="sub">FLOPs per byte of one decode step against the batch size, at the current context L. Every step must read all the weights once, whatever B is, so batching B sequences multiplies the useful work per weight byte by B. The KV cache does not share like that: each sequence reads its own, at about ${C.groups} FLOPs per byte: every 2-byte cache value is used by the ${C.groups} query heads that share its KV head, at 2 FLOPs each. Long contexts therefore cap what batching can buy.</p>
        <svg class="chart" id="mm-ai" viewBox="0 0 900 320"></svg>
      </div>
      <div class="card">
        <div class="card-h"><div><h2>Cost of one layer, operation by operation</h2><p class="sub" id="mm-tsub"></p></div></div>
        <div class="tablewrap"><table class="ops" id="mm-table"></table></div>
      </div>
    </div>`;
    const kv = chart('#mm-kv', 560, 330, { l: 62, r: 16, t: 16, b: 40 });
    const fl = chart('#mm-fl', 560, 330, { l: 62, r: 16, t: 16, b: 40 });
    const ai = chart('#mm-ai', 900, 320, { l: 62, r: 20, t: 22, b: 40 });
    axisLabels(kv, 'context length L (tokens, log)', 'KV cache (log)');
    axisLabels(fl, 'context length L (tokens, log)', 'FLOPs per token (log)');
    axisLabels(ai, 'batch B (sequences decoded together, log)', 'FLOP per byte (log)');
    const tickL = [256, 1024, 4096, 16384, 65536, 131072];

    function kvChart(c) {
      const { W, H, m, gx, gy, body } = kv;
      const x = d3.scaleLog().domain([256, C.maxPos]).range([m.l, W - m.r]);
      const y = d3.scaleLog().domain([c.B * 256 * ALL['8b'].C.kvBytesTok * 0.5, Math.max(c.B * C.maxPos * ALL['405b'].C.kvBytesTok * 2, 2e12)]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues(tickL).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
      body.selectAll('*').remove();
      [[80e9, 'one 80 GB GPU'], [640e9, '8 GPUs (640 GB)']].forEach(d => {
        if (d[0] < y.domain()[0] || d[0] > y.domain()[1]) return;
        body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(d[0])).attr('y2', y(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.5);
        body.append('text').attr('x', W - m.r).attr('y', y(d[0]) - 4).attr('text-anchor', 'end').style('font-size', '10.5px').text(d[1]);
      });
      const Ls = logspace(256, C.maxPos, 40), Lc = Math.max(256, c.L);
      SZ.forEach((k, i) => {
        const f = L => c.B * L * ALL[k].C.kvBytesTok, cur = k === M.size;
        body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(f(L)))(Ls)).style('fill', 'none').style('stroke', SCOL[k]).style('stroke-width', cur ? 3.5 : 1.8).style('opacity', cur ? 1 : 0.7);
        body.append('text').attr('x', m.l + 10 + i * 58).attr('y', m.t + 12).attr('class', 'lbl').style('font-size', '11.5px').style('font-weight', cur ? 700 : 500).style('fill', SCOL[k]).text('— ' + ALL[k].C.name);
        if (cur) {
          body.append('circle').attr('cx', x(Lc)).attr('cy', y(f(Lc))).attr('r', 4.5).style('fill', SCOL[k]);
          body.append('text').attr('x', Math.min(x(Lc) + 8, W - 80)).attr('y', y(f(Lc)) + 15).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(f(c.L), 'B'));
        }
      });
      body.append('line').attr('x1', x(Lc)).attr('x2', x(Lc)).attr('y1', m.t).attr('y2', H - m.b).style('stroke', 'var(--blue)').style('opacity', 0.5);
    }
    function flChart(c) {
      const { W, H, m, gx, gy, body } = fl;
      const x = d3.scaleLog().domain([64, C.maxPos]).range([m.l, W - m.r]);
      const Ls = logspace(64, C.maxPos, 40);
      const one = L => ctxOf(1, 1, L);
      const tot = L => modelCost(one(L)).total.flops, att = L => attnCore(one(L)), wts = tot(64) - att(64);
      const y = d3.scaleLog().domain([att(64) * 0.6, tot(C.maxPos) * 1.6]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues([64].concat(tickL)).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, '')));
      body.selectAll('*').remove();
      const ln = (f, colr, dash, w) => body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(f(L)))(Ls)).style('fill', 'none').style('stroke', colr).style('stroke-width', w || 2.5).style('stroke-dasharray', dash || null);
      ln(() => wts, 'var(--gemm-s)');
      ln(att, 'var(--mm-s)', '6 4');
      ln(tot, 'var(--ink)', null, 2);
      body.append('text').attr('x', x(70)).attr('y', y(wts) - 8).attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--gemm-s)').text('weight GEMMs ≈ 2 × ' + F.pm(P.total - P.embed) + ' params');
      body.append('text').attr('x', x(70)).attr('y', y(att(64)) - 8).attr('class', 'lbl').style('font-size', '11px').style('fill', 'var(--mm-s)').text('attention core, ' + C.layers + ' layers');
      // crossover
      let lo = 64, hi = C.maxPos * 64;
      for (let i = 0; i < 60; i++) { const mid = Math.sqrt(lo * hi); if (att(mid) < wts) lo = mid; else hi = mid; }
      if (lo < C.maxPos) {
        body.append('line').attr('x1', x(lo)).attr('x2', x(lo)).attr('y1', y(wts)).attr('y2', H - m.b).style('stroke', 'var(--mm-s)').style('stroke-dasharray', '2 3');
        body.append('text').attr('x', x(lo) - 4).attr('y', H - m.b - 6).attr('text-anchor', 'end').style('font-size', '10.5px').text('equal at L ≈ ' + F.si(lo, '').trim());
      }
      const Lc = Math.max(64, c.L);
      body.append('circle').attr('cx', x(Lc)).attr('cy', y(tot(Lc))).attr('r', 5).style('fill', 'var(--ink)');
      body.append('text').attr('x', Math.min(x(Lc) + 8, W - 120)).attr('y', y(tot(Lc)) - 8).attr('class', 'mono lbl').style('font-size', '11px').text(F.si(tot(Lc), 'FLOP'));
    }
    function aiChart(c) {
      const { W, H, m, gx, gy, body } = ai;
      const Bs = logspace(1, 4096, 48), L = c.L;
      const aiOf = B => { const k = modelCost(ctxOf(B, 1, L)).total; return k.flops / (k.w + k.a); };
      const aiW = B => { const k = modelCost(ctxOf(B, 1, 1)).total; return k.flops / (k.w + k.a); };
      const x = d3.scaleLog().domain([1, 4096]).range([m.l, W - m.r]);
      const y = d3.scaleLog().domain([0.5, 4000]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues([1, 4, 16, 64, 256, 1024, 4096]).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y).tickValues([1, 10, 100, 1000]).tickFormat(d3.format('~s')));
      body.selectAll('*').remove();
      body.append('rect').attr('x', m.l).attr('width', W - m.r - m.l).attr('y', m.t).attr('height', y(HW.ridge) - m.t).style('fill', 'var(--mm-s)').style('opacity', 0.08);
      body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(HW.ridge)).attr('y2', y(HW.ridge)).style('stroke', 'var(--mm-s)').style('stroke-dasharray', '5 4');
      body.append('text').attr('x', m.l + 8).attr('y', y(HW.ridge) - 5).style('font-size', '10.5px').text('ridge ≈ ' + Math.round(HW.ridge) + ' FLOP/B: above it an ' + HW.name + ' is compute-bound (bf16)');
      body.append('path').attr('d', d3.line().x(B => x(B)).y(B => y(aiW(B)))(Bs)).style('fill', 'none').style('stroke', 'var(--gemm-s)').style('stroke-width', 2).style('stroke-dasharray', '6 4');
      body.append('path').attr('d', d3.line().x(B => x(B)).y(B => y(aiOf(B)))(Bs)).style('fill', 'none').style('stroke', 'var(--ink)').style('stroke-width', 2.5);
      body.append('text').attr('x', x(6)).attr('y', y(aiW(6)) - 16).attr('text-anchor', 'end').style('font-size', '11px').style('fill', 'var(--gemm-s)').text('weights only (no KV cache)');
      body.append('text').attr('x', x(1200)).attr('y', y(aiOf(1200)) + 16).attr('text-anchor', 'middle').style('font-size', '11px').text('whole step at L = ' + F.int(L));
      const Bc = Math.min(4096, c.B);
      body.append('circle').attr('cx', x(Bc)).attr('cy', y(aiOf(Bc))).attr('r', 5).style('fill', 'var(--accent)');
      body.append('text').attr('x', Math.min(x(Bc) + 10, W - 200)).attr('y', y(aiOf(Bc)) + 18).attr('class', 'mono lbl').style('font-size', '11px').text('B = ' + F.int(c.B) + ': ' + aiOf(Bc).toFixed(1) + ' FLOP/B');
    }
    function stats(c) {
      const one = ctxOf(1, 1, c.L);
      const perTok = modelCost(one).total.flops, attTok = attnCore(one);
      const dec = modelCost(ctxOf(c.B, 1, c.L)).total;
      const pre = modelCost(ctxOf(c.B, c.L, c.L)).total;
      const kvB = M.kvBytes(c.B, c.L);
      const gpus = C.key === '405b' ? 16 : 8;
      $('#mm-stats').innerHTML =
        tile(F.si(P.bytes, 'B'), 'weights in bf16', C.key === '405b' ? 'Meta’s FP8 release: ' + F.si(P.bytesFp8, 'B') + ', which fits on 8 × 80 GB with room for the cache.' : F.pm(P.total) + ' parameters × 2 bytes') +
        tile(F.si(kvB, 'B'), 'KV cache now', 'B × L = ' + F.int(c.B * c.L) + ' tokens × ' + F.si(C.kvBytesTok, 'B')) +
        tile(F.si(perTok, 'FLOP'), 'per generated token at L = ' + F.int(c.L), F.si(perTok - attTok, 'FLOP') + ' weight GEMMs + ' + F.si(attTok, 'FLOP') + ' attention') +
        tile(F.si(dec.w + dec.a, 'B'), 'bytes moved per decode step', 'for B = ' + F.int(c.B) + ': ' + F.si(dec.w, 'B') + ' weights + ' + F.si(dec.a, 'B') + ' KV and activations · ' + (dec.flops / (dec.w + dec.a)).toFixed(1) + ' FLOP/B') +
        tile(F.si(pre.flops, 'FLOP'), 'to prefill B × L tokens', F.si(pre.flops / (c.B * c.L), 'FLOP') + ' per prompt token (causal attention)') +
        tile(F.time(Math.max(dec.flops / HW.bf16, (dec.w + dec.a) / HW.hbm) / gpus), 'decode step, ' + gpus + ' × ' + HW.name + ' lower bound', 'bf16 weights and work split evenly over ' + gpus + ' GPUs at peak bandwidth; real systems add communication');
    }
    function table(c) {
      const ids = G.layerOps();
      const rows = ids.map(id => ({ id, inf: G.info[id], k: G.cost[id](c) })).filter(r => r.k.flops || r.k.w || r.k.a);
      const tot = K.sum(rows.map(r => r.k));
      const maxF = d3.max(rows, r => r.k.flops) || 1;
      $('#mm-tsub').innerHTML = 'Decoder layer (× ' + C.layers + '), ' + (c.mode === 'prefill' ? 'prefill of B = ' + F.int(c.B) + ' × ' + F.int(c.L) + ' tokens' : 'one decode step, B = ' + F.int(c.B) + ', L = ' + F.int(c.L)) +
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
    return { update(c) { stats(c); kvChart(c); flChart(c); aiChart(c); table(c); } };
  }

  // =====================================================================================
  // Parameters lab
  // =====================================================================================
  function buildParams(root) {
    root.innerHTML = `<div class="lab">
      <h1>Where the ${F.pm(P.total)} parameters live</h1>
      <p class="lede">Each rectangle’s area is a share of Llama 3.1 ${C.name}’s parameters. A dense model uses all of them for every token, so there is no “active” view: what you see is both what is stored and what every token touches.</p>
      <div class="card">
        <div id="pa-scale" style="margin:4px 0 10px"></div>
        <svg class="chart" id="pa-tree" viewBox="0 0 1100 560"></svg>
        <div class="legend-grid" id="pa-legend" style="margin-top:10px"></div>
      </div>
      <div class="card"><h2>Parameter budget</h2><p class="sub">Exact counts from config.json and the checkpoint’s tensor shapes.</p><div class="tablewrap"><table class="ops" id="pa-table"></table></div></div>
    </div>`;
    const COL = { attn: 'var(--mm-s)', mlp: 'var(--gemm-s)', io: 'var(--stack-s)', norm: 'var(--faint)' };
    const NAMES = { attn: 'attention: Q, K, V, O', mlp: 'MLP: gate, up, down', io: 'embedding and LM head', norm: 'norms' };
    const n = C.layers, leaf = (id, name, type, v) => ({ id, name, type, v });
    const data = { id: 'root', name: 'Llama 3.1 ' + C.name, children: [
      { id: 'mlp', name: 'MLP × ' + n, children: [leaf('g', 'gate_proj × ' + n, 'mlp', n * P.mat), leaf('u', 'up_proj × ' + n, 'mlp', n * P.mat), leaf('d', 'down_proj × ' + n, 'mlp', n * P.mat)] },
      { id: 'attn', name: 'Attention × ' + n, children: [leaf('q', 'W_Q × ' + n, 'attn', n * P.wq), leaf('o', 'W_O × ' + n, 'attn', n * P.wo), leaf('kv', 'W_K, W_V × ' + n, 'attn', n * (P.wk + P.wv))] },
      { id: 'io', name: 'Embedding & LM head', children: [leaf('emb', 'Embedding', 'io', P.embed), leaf('head', 'LM head', 'io', P.head)] },
      { id: 'norms', name: 'Norms', children: [leaf('norm', 'RMSNorm gains (all)', 'norm', n * P.norms + P.finalNorm)] },
    ] };
    const TW = 1100, TH = 560, svg = d3.select('#pa-tree');
    const root2 = d3.hierarchy(data).sum(d => (d.children ? 0 : d.v)).sort((a, b) => b.value - a.value);
    d3.treemap().size([TW, TH]).paddingOuter(3).paddingTop(d => (d.depth === 1 ? 20 : 3)).paddingInner(2).round(true)(root2);
    const total = root2.value;
    root2.children.forEach(d => {
      svg.append('rect').attr('x', d.x0).attr('y', d.y0).attr('width', d.x1 - d.x0).attr('height', d.y1 - d.y0).attr('rx', 6).style('fill', 'var(--bg2)').style('stroke', 'var(--line)');
      svg.append('text').attr('class', 'lbl').style('font-size', '12px').attr('x', d.x0 + 6).attr('y', d.y0 + 14)
        .text(d.x1 - d.x0 > 150 ? d.data.name + ' · ' + F.si(d.value, '') + '(' + (d.value / total * 100).toFixed(1) + '%)' : (d.x1 - d.x0 > 44 ? F.si(d.value, '').trim() : ''));
    });
    const le = svg.append('g').selectAll('g').data(root2.leaves()).join('g');
    le.append('rect').attr('rx', 4).style('stroke', 'var(--panel)').style('fill', d => COL[d.data.type]).style('fill-opacity', 0.78)
      .attr('x', d => d.x0).attr('y', d => d.y0).attr('width', 0).attr('height', d => d.y1 - d.y0)
      .transition().duration(dur(800)).attr('width', d => Math.max(0, d.x1 - d.x0));
    const show = d => d.x1 - d.x0 > 74 && d.y1 - d.y0 > 34;
    le.append('text').attr('class', 'lbl').style('font-size', '11.5px').attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 16).text(d => (show(d) ? d.data.name : ''));
    le.append('text').attr('class', 'mono').style('font-size', '10.5px').style('fill', 'var(--ink)').attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 30).text(d => (show(d) ? F.si(d.value, '') + '· ' + (d.value / total * 100).toFixed(1) + '%' : ''));
    le.on('mousemove', (ev, d) => TT.show('<b>' + d.data.name + '</b><br>' + F.int(d.value) + ' parameters<br>' + (d.value / total * 100).toFixed(2) + '% of the model<br>' + F.si(2 * d.value, 'B') + ' in bf16', ev)).on('mouseleave', () => TT.hide());
    $('#pa-legend').innerHTML = Object.keys(COL).map(k => '<div class="row"><span class="sw" style="background:' + COL[k] + ';border-color:' + COL[k] + ';opacity:.8"></span>' + NAMES[k] + '</div>').join('');
    $('#pa-scale').innerHTML = '<p class="small muted" style="margin:0">Sizes: ' + SZ.map(k => sizeLink(k) + ' ' + F.pm(ALL[k].P.total)).join(' · ') + '. The MLP holds ' + (n * P.mlp / total * 100).toFixed(1) + '% of this model; the embedding and LM head together hold ' + ((P.embed + P.head) / total * 100).toFixed(1) + '%, which is why the small model’s share is so much larger.</p>';
    const flat = data.children.flatMap(c => c.children);
    let h = '<tr><th>block</th><th class="num">parameters</th><th class="num">share</th><th class="num">bf16 bytes</th></tr>';
    flat.forEach(d => { h += '<tr><td>' + d.name + '</td><td class="num">' + F.int(d.v) + '</td><td class="num">' + (d.v / total * 100).toFixed(2) + '%</td><td class="num">' + F.si(2 * d.v, 'B') + '</td></tr>'; });
    h += '<tr class="tot"><td>Total</td><td class="num">' + F.int(total) + '</td><td class="num">100%</td><td class="num">' + F.si(2 * total, 'B') + '</td></tr>';
    $('#pa-table').innerHTML = h;
    return {};
  }

  window.LL31_LABS = {
    attention: lazy('attention', buildAttention),
    sizes: lazy('sizes', buildSizes),
    memory: lazy('memory', buildMemory),
    params: lazy('params', buildParams),
  };
})();
