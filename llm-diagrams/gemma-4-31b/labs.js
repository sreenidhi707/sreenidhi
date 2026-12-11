/* Gemma 4 31B inference explorer: interactive labs (attention, compute & memory, parameters). */
(function () {
  'use strict';
  const M = window.GM4, G = window.GM4_GRAPH, C = M.C, P = M.P, F = M.fmt, K = M.cost, HW = M.HW, CMP = M.CMP;
  const $ = s => document.querySelector(s);
  const WIN = C.window, NS = C.nSl, NG = C.nGl, H = C.heads;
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
  const ctxOf = (B, S, L) => ({ B, S, L, W: Math.min(L, WIN), T: B * S, mode: S === 1 ? 'decode' : 'prefill' });
  const tile = (v, k, d) => '<div class="stat"><div class="v">' + v + '</div><div class="k">' + k + '</div>' + (d ? '<div class="d">' + d + '</div>' : '') + '</div>';
  const logspace = (a, b, n) => d3.range(0, n + 1).map(i => Math.exp(Math.log(a) + i / n * (Math.log(b) - Math.log(a))));
  const TC = { sliding: 'var(--blue)', global: 'var(--accent)' };      // layer-type colours used in every lab
  const kvColor = g => 'var(--r' + (g % 8) + ')';
  const n3 = x => F.si(x, '').trim();                                    // 33.0 M, 58.5 k
  const fmtL = L => (L >= 1024 ? (L / 1024) + 'K' : String(L));         // 1K, 4K, 256K

  // Llama 3.1 for comparison (same formulas as docs/llama-3.1/model.js)
  const llamaParams = (d, n, ff) => n * (2 * d * d + 2 * d * 1024 + 3 * d * ff + 2 * d) + 2 * 128256 * d + d;
  const LLAMA = {
    '8b': { name: 'Llama 3.1 8B', P: llamaParams(4096, 32, 14336), kv: CMP.llama8b, maxPos: 131072 },
    '70b': { name: 'Llama 3.1 70B', P: llamaParams(8192, 80, 28672), kv: CMP.llama70b, maxPos: 131072 },
  };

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

  // whole-model cost of one step: 50 sliding + 10 global layers + LM head + embedding + final norm + soft-cap
  function modelCost(c) {
    const parts = {
      sliding: K.scale(G.layerCost('sliding', c), NS), global: K.scale(G.layerCost('global', c), NG),
      head: G.cost.head(c), emb: G.cost.emb(c), fn: G.cost.fn(c), cap: G.cost.cap(c),
    };
    return { parts, total: K.sum(Object.values(parts)) };
  }
  const coreSl = c => NS * G.coreFlops('sliding', c);
  const coreGl = c => NG * G.coreFlops('global', c);
  // the sliding layers' attention core if they had no window (full causal attention over L keys)
  const coreSlNoWin = c => NS * c.B * H * K.pairs(c) * (4 * C.sl.headDim + 6);

  // =====================================================================================
  // Attention lab
  // =====================================================================================
  function buildAttention(root, c0) {
    root.innerHTML = `<div class="lab">
      <h1>Attention lab: sliding versus global</h1>
      <p class="lede">Gemma 4 31B has two kinds of attention layer. Fifty layers look back only 1,024 tokens and keep a ring buffer of that size; ten layers look at everything and keep every token. This lab shows what each query can see, what each layer keeps, how the heads are laid out, and how the two layer types encode position.</p>
      <div class="card">
        <div class="card-h">
          <div><h2>Which keys each query sees, and what stays in the cache</h2><p class="sub">Rows are queries, columns are keys. A toy window of <b>4</b> stands in for the real 1,024. Prefill handles an 8-token prompt in one step; then each decode step adds one query row. Hover a row to see its keys.</p></div>
          <div class="btns"><button class="btn" id="sw-reset">↺ Reset</button><button class="btn" id="sw-step">Step ▶|</button><button class="btn primary" id="sw-play">▶ Play</button></div>
        </div>
        <div class="narr" id="sw-narr"></div>
        <svg class="chart" id="sw-svg" viewBox="0 0 900 520"></svg>
        <p class="small" id="sw-real"></p>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>The cache of every layer as the context grows</h2><p class="sub">One bar per layer, one sequence, bf16. Sliding layers store more per token (16 KiB against 8 KiB) but stop at 1,024 tokens; global layers never stop. Press Play to sweep the context from 1 to 262,144 tokens. The vertical scale follows the tallest bar.</p></div>
          <div class="btns"><button class="btn primary" id="lc-play">▶ Play</button></div>
        </div>
        <div class="inline-ctl"><label>context L <input type="range" id="lc-L" min="0" max="1000" value="0" style="width:320px"></label><span class="pill" id="lc-Lv"></span></div>
        <svg class="chart" id="lc-svg" viewBox="0 0 900 300"></svg>
        <div class="stats" id="lc-stats" style="margin-top:10px"></div>
      </div>
      <div class="card">
        <h2>Two head layouts</h2>
        <p class="sub">Both layer types have 32 query heads. Sliding layers pair them with 16 key/value heads of 256 dims; global layers with 4 key/value heads of 512 dims, whose keys and values come from one projection. Hover a query head to see which KV head it reads.</p>
        <svg class="chart" id="hl-svg" viewBox="0 0 900 470"></svg>
      </div>
      <div class="card">
        <div class="card-h">
          <div><h2>RoPE in the two layer types</h2><p class="sub">Each dial is one pair of dims, turned by p · θ<sub>j</sub> at position p. Sliding layers rotate all 128 pairs of their 256-dim heads with θ = 10,000. Global layers use proportional RoPE: θ = 1,000,000, only 64 of their 256 pairs turn, and the other 192 never do.</p></div>
          <div class="btns"><button class="btn primary" id="rp-play">▶ Play</button>
            <select id="rp-speed" class="btn" aria-label="Speed"><option value="0.25">¼ token / frame</option><option value="1" selected>1 token / frame</option><option value="16">16 tokens / frame</option><option value="256">256 tokens / frame</option></select></div>
        </div>
        <div class="inline-ctl"><label>position p <input type="range" id="rp-pos" min="0" max="1000" value="0" style="width:320px"></label><span class="pill" id="rp-posv"></span></div>
        <svg class="chart" id="rp-dials" viewBox="0 0 900 205"></svg>
        <h3>Wavelength of each pair: tokens per full turn</h3>
        <svg class="chart" id="rp-wl" viewBox="0 0 900 320"></svg>
        <p class="small muted">Source: transformers <code>_compute_proportional_rope_parameters</code>: with head_dim 512 and partial_rotary_factor 0.25, rope_angles = 64 and inv_freq = 1,000,000<sup>−(0, 2, …, 126)/512</sup>, padded with 192 zeros. The rotate_half layout pairs dim j with dim j + 256, so the turning dims are 0–63 and 256–319. My reading of why (not stated in the report): a global layer attends over up to 262,144 positions; with only fast pairs turning, position enters its scores as local order, and three quarters of each head compares content alone.</p>
      </div>
    </div>`;

    // ---------------------------------------------------------------- A: who sees whom, with cache eviction
    const NP = 8, ND = 10, NT = NP + ND, w = 4, csz = 17;
    const sv = d3.select('#sw-svg');
    const panels = [{ kind: 'sliding', gx: 70, title: 'Sliding-window layer (toy window 4)' }, { kind: 'global', gx: 500, title: 'Global layer' }];
    const gy = 120;
    const pairs = [];
    for (let r = 0; r < NT; r++) for (let c = 0; c <= r; c++) pairs.push([r, c]);
    panels.forEach(pn => {
      const g = sv.append('g');
      g.append('text').attr('x', pn.gx).attr('y', 18).attr('class', 'lbl').style('font-size', '13px').style('fill', TC[pn.kind]).text(pn.title);
      g.append('text').attr('x', pn.gx - 8).attr('y', 58).attr('text-anchor', 'end').style('font-size', '10.5px').text('cache');
      g.append('text').attr('x', pn.gx).attr('y', 98).style('font-size', '10.5px').text('key position t →');
      g.append('text').attr('x', pn.gx - 8).attr('y', gy + 12).attr('text-anchor', 'end').style('font-size', '10.5px').text('q 0');
      pn.cache = g.append('g').selectAll('rect').data(d3.range(NT)).join('rect')
        .attr('x', c => pn.gx + c * csz).attr('y', 46).attr('width', csz - 2).attr('height', csz - 2).attr('rx', 3).style('fill', 'var(--bg2)').style('stroke', 'var(--line)');
      pn.cells = g.append('g').selectAll('rect').data(pairs).join('rect')
        .attr('x', d => pn.gx + d[1] * csz).attr('y', d => gy + d[0] * csz).attr('width', csz - 2).attr('height', csz - 2).attr('rx', 2).style('opacity', 0);
      pn.rowHit = g.append('g').selectAll('rect').data(d3.range(NT)).join('rect')
        .attr('x', pn.gx - 4).attr('y', r => gy + r * csz - 1).attr('width', NT * csz + 8).attr('height', csz).style('fill', 'transparent').style('cursor', 'crosshair');
      pn.info = g.append('text').attr('x', pn.gx).attr('y', gy + NT * csz + 24).attr('class', 'mono').style('font-size', '11.5px');
      pn.info2 = g.append('text').attr('x', pn.gx).attr('y', gy + NT * csz + 42).attr('class', 'mono').style('font-size', '11.5px');
    });
    const leg = sv.append('g').attr('transform', 'translate(70,' + (gy + NT * csz + 72) + ')');
    [['var(--accent)', 'computed this step'], ['var(--line)', 'computed earlier'], ['masked', 'outside the window, never computed'], ['var(--mem-s)', 'cached row'], ['evicted', 'dropped from the ring buffer']].forEach((d, i) => {
      const lx = [0, 140, 270, 500, 610][i];
      const hollow = d[0] === 'evicted' || d[0] === 'masked';
      leg.append('rect').attr('x', lx).attr('y', -10).attr('width', 12).attr('height', 12).attr('rx', 2)
        .style('fill', d[0] === 'evicted' ? 'var(--bg2)' : hollow ? 'none' : d[0]).style('stroke', hollow ? 'var(--faint)' : 'none').style('stroke-dasharray', hollow ? '2 2' : null);
      leg.append('text').attr('x', lx + 18).attr('y', 0).text(d[1]);
    });
    const inWin = (kind, r, c) => kind === 'global' || c > r - w;
    const swS = { ph: -1, timer: null, playing: false };
    function swRender(ph) {
      swS.ph = ph;
      const rowsNow = ph < 0 ? 0 : NP + ph;
      const lo = ph === 0 ? 0 : NP + ph - 1, hi = rowsNow - 1;
      panels.forEach(pn => {
        const k = pn.kind;
        pn.cells.interrupt().style('fill', d => (!inWin(k, d[0], d[1]) ? 'none' : d[0] >= lo && d[0] <= hi ? 'var(--accent)' : 'var(--line)'))
          .style('stroke', d => (!inWin(k, d[0], d[1]) ? 'var(--faint)' : 'none')).style('stroke-dasharray', d => (!inWin(k, d[0], d[1]) ? '2 2' : null))
          .transition().delay(d => (d[0] >= lo && d[0] <= hi ? dur(ph === 0 ? (d[0] + d[1]) * 25 : d[1] * 25) : 0)).duration(dur(250))
          .style('opacity', d => (d[0] >= rowsNow ? 0 : !inWin(k, d[0], d[1]) ? 0.7 : d[0] >= lo ? 0.9 : 0.55));
        const kept = c => c < rowsNow && (k === 'global' || c >= rowsNow - w);
        const gone = c => c < rowsNow && !kept(c);
        pn.cache.interrupt().transition().delay(c => (c >= lo && c <= hi ? dur(300) : 0)).duration(dur(300))
          .style('fill', c => (kept(c) ? 'var(--mem-s)' : 'var(--bg2)'))
          .style('stroke', c => (c >= lo && c <= hi ? 'var(--accent)' : gone(c) ? 'var(--faint)' : 'var(--line)'))
          .style('stroke-dasharray', c => (gone(c) ? '2 2' : null));
        const nKept = ph < 0 ? 0 : (k === 'global' ? rowsNow : Math.min(rowsNow, w));
        const keysQ = ph < 0 ? 0 : (k === 'global' ? rowsNow : Math.min(rowsNow, w));
        pn.info.text(ph < 0 ? '' : 'newest query sees ' + keysQ + ' key' + (keysQ > 1 ? 's' : '') + ' · cache holds ' + nKept + ' row' + (nKept > 1 ? 's' : ''));
        const computed = ph < 0 ? 0 : (ph === 0 ? (k === 'global' ? NP * (NP + 1) / 2 : K.pairsW({ L: NP, S: NP }, w)) : keysQ);
        pn.info2.text(ph < 0 ? '' : 'query-key pairs this step: ' + computed + (ph === 0 ? ' of ' + NP * NP : ''));
      });
      $('#sw-narr').innerHTML = ph < 0 ? 'Press <b>Play</b>: an 8-token prompt is prefilled, then 10 tokens are generated one at a time.'
        : ph === 0 ? '<b>Prefill.</b> All 8 prompt tokens go through both layers together. The global layer computes the causal triangle: 36 of 64 pairs. The sliding layer computes only a band: each query sees itself and the 3 tokens before it, 26 pairs. Afterwards the global cache holds all 8 rows; the sliding cache keeps the last 4.'
          : '<b>Decode step ' + ph + '.</b> One new query at position ' + (NP + ph - 1) + '. In the global layer it reads all ' + rowsNow + ' cached rows; in the sliding layer only the last 4, and the row that just fell out of the window is ' + (rowsNow > w ? 'dropped from the cache' : 'still kept (the buffer is not full yet)') + '.';
    }
    panels.forEach(pn => {
      pn.rowHit.on('mousemove', (ev, r) => {
        if (r >= (swS.ph < 0 ? 0 : NP + swS.ph)) { TT.hide(); return; }
        const n = pn.kind === 'global' ? r + 1 : Math.min(r + 1, w);
        pn.cells.style('stroke', d => (!inWin(pn.kind, d[0], d[1]) ? 'var(--faint)' : d[0] === r ? 'var(--ink)' : null)).style('stroke-width', d => (d[0] === r ? 1.5 : null));
        TT.show('<b>query ' + r + '</b> (' + pn.kind + ' layer)<br>sees keys ' + (r + 1 - n) + '…' + r + ': ' + n + ' key' + (n > 1 ? 's' : ''), ev);
      }).on('mouseleave', () => { TT.hide(); swRender(swS.ph); });
    });
    function swPause() { swS.playing = false; clearTimeout(swS.timer); $('#sw-play').textContent = '▶ Play'; }
    function swPlay() {
      swS.playing = true; $('#sw-play').textContent = '❚❚ Pause';
      if (swS.ph >= ND) swRender(-1);
      const tick = () => {
        if (!swS.playing) return;
        if (swS.ph >= ND) { swPause(); return; }
        swRender(swS.ph + 1);
        swS.timer = setTimeout(tick, swS.ph === 0 ? 4200 : 2100);
      };
      tick();
    }
    $('#sw-play').onclick = () => (swS.playing ? swPause() : swPlay());
    $('#sw-step').onclick = () => { swPause(); swRender(swS.ph >= ND ? -1 : swS.ph + 1); };
    $('#sw-reset').onclick = () => { swPause(); swRender(-1); };
    swRender(-1);
    function realScale(c) {
      const L = c.L, Wl = Math.min(L, WIN);
      $('#sw-real').innerHTML = 'At the real scale and the toolbar context <b>L = ' + F.int(L) + '</b>: a decode query reads <b>' + F.int(Wl) + '</b> keys in each sliding layer and <b>' + F.int(L) + '</b> in each global layer' +
        (L > WIN ? ' (' + (L / WIN).toFixed(L / WIN < 10 ? 1 : 0) + '× more)' : '') + '. A prefill of L tokens computes about ' + n3(K.pairsW({ L, S: L }, WIN)) + ' query-key pairs per head in a sliding layer and ' + n3(K.pairs({ L, S: L })) + ' in a global one. ' +
        'Information still crosses the whole context: within each block of six layers, the five sliding layers carry it at most 5 × 1,023 = 5,115 tokens, and the global layer that follows connects every position to every earlier one.';
    }

    // ---------------------------------------------------------------- B: cache of every layer vs context
    const lcW = 900, lcH = 300, lm = { l: 84, r: 10, t: 30, b: 46 };
    const lc = d3.select('#lc-svg');
    const bw = 9, bgap = 2.5, blockGap = 12;
    const bx = i => lm.l + i * (bw + bgap) + Math.floor(i / 6) * blockGap;
    const lcY = d3.scaleLinear().range([lcH - lm.b, lm.t]);
    const lcAxis = lc.append('g').attr('class', 'axis').attr('transform', 'translate(' + (lm.l - 6) + ',0)');
    const bars = lc.append('g').selectAll('rect').data(C.layerTypes.map((t, i) => ({ i, t }))).join('rect')
      .attr('x', d => bx(d.i)).attr('width', bw).attr('rx', 2).style('fill', d => TC[d.t]).style('opacity', 0.85)
      .on('mousemove', (ev, d) => TT.show('<b>layer ' + d.i + '</b> · ' + d.t + '<br>' + (d.t === 'sliding' ? '16 × 256' : '4 × 512') + ' K and V per token<br>holds ' + F.int(d.t === 'sliding' ? Math.min(lcS.L, WIN) : lcS.L) + ' rows = ' + F.si(layerBytes(d.t, lcS.L), 'B'), ev)).on('mouseleave', () => TT.hide());
    lc.append('g').selectAll('text').data(d3.range(10)).join('text').attr('x', b => bx(b * 6) + 3 * (bw + bgap) - bgap / 2).attr('y', lcH - lm.b + 16).attr('text-anchor', 'middle').style('font-size', '10px').text(b => (b * 6) + '–' + (b * 6 + 5));
    lc.append('text').attr('x', (lcW + lm.l) / 2).attr('y', lcH - 6).attr('text-anchor', 'middle').text('layer (10 blocks of 5 sliding + 1 global)');
    lc.append('text').attr('transform', 'translate(13,' + (lcH / 2) + ') rotate(-90)').attr('text-anchor', 'middle').text('K + V bytes in the layer');
    [['sliding', 'sliding layer'], ['global', 'global layer']].forEach((d, i) => {
      lc.append('rect').attr('x', 640 + i * 120).attr('y', 4).attr('width', 11).attr('height', 11).style('fill', TC[d[0]]);
      lc.append('text').attr('x', 656 + i * 120).attr('y', 14).style('font-size', '11px').text(d[1]);
    });
    const layerBytes = (t, L) => (t === 'sliding' ? Math.min(L, WIN) * C.sl.kvBytesTok : L * C.gl.kvBytesTok);
    const lcS = { L: Math.max(1, c0.L), playing: false, timer: null };
    const toL = v => Math.max(1, Math.round(Math.exp(v / 1000 * Math.log(C.maxPos))));
    const fromL = L => Math.log(L) / Math.log(C.maxPos) * 1000;
    function lcRender(anim) {
      const L = lcS.L;
      const mx = Math.max(layerBytes('sliding', L), layerBytes('global', L));
      lcY.domain([0, mx * 1.05]);
      lcAxis.call(d3.axisLeft(lcY).ticks(5).tickFormat(v => F.si(v, 'B')));
      (anim ? bars.transition().duration(dur(200)) : bars).attr('y', d => lcY(layerBytes(d.t, L))).attr('height', d => lcY(0) - lcY(layerBytes(d.t, L)));
      $('#lc-L').value = fromL(L);
      $('#lc-Lv').textContent = 'L = ' + F.int(L);
      const sb = M.slBytes(1, L), gb = M.glBytes(1, L);
      $('#lc-stats').innerHTML = tile(F.si(sb, 'B'), '50 sliding layers', F.int(Math.min(L, WIN)) + ' rows each' + (L >= WIN ? ' · full, no longer growing' : '')) +
        tile(F.si(gb, 'B'), '10 global layers', F.int(L) + ' rows each · grows by ' + F.si(NG * C.gl.kvBytesTok, 'B') + ' per token') +
        tile((gb / (sb + gb) * 100).toFixed(0) + '%', 'of the cache in global layers', 'equal shares at L = ' + F.int(NS * C.sl.kvBytesTok * WIN / (NG * C.gl.kvBytesTok))) +
        tile(F.si(L * CMP.noWindow, 'B'), 'the same model without the window', (L * CMP.noWindow / (sb + gb)).toFixed(1) + '× the real cache');
    }
    $('#lc-L').oninput = e => { lcS.L = toL(+e.target.value); lcRender(false); };
    function lcPause() { lcS.playing = false; if (lcS.timer) lcS.timer.stop(); $('#lc-play').textContent = '▶ Play'; }
    $('#lc-play').onclick = () => {
      if (lcS.playing) return lcPause();
      lcS.playing = true; $('#lc-play').textContent = '❚❚ Pause';
      if (lcS.L >= C.maxPos) lcS.L = 1;
      let v = fromL(lcS.L);
      lcS.timer = d3.timer(() => {
        v += 2.2;
        if (v >= 1000) { lcS.L = C.maxPos; lcRender(false); lcPause(); return; }
        lcS.L = toL(v); lcRender(false);
      });
    };
    lcRender(false);

    // ---------------------------------------------------------------- C: head layouts
    const hl = d3.select('#hl-svg'), x0 = 20, GW = 860;
    function fan(y, kvH, hd, kind) {
      const groups = H / kvH, gap = kvH > 8 ? 6 : 12;
      const cw = (GW - (kvH - 1) * gap) / H, grpW = cw * groups;
      const qx = h => x0 + h * cw + Math.floor(h / groups) * gap;
      const kvc = g => x0 + g * (grpW + gap) + grpW / 2;
      hl.append('text').attr('x', x0).attr('y', y).attr('class', 'lbl').style('fill', TC[kind]).style('font-size', '12.5px')
        .text((kind === 'sliding' ? 'Sliding layers' : 'Global layers') + ': 32 query heads of ' + hd + ' → ' + kvH + ' KV heads of ' + hd + ' (' + groups + ' query heads each)');
      const links = hl.append('g').selectAll('path').data(d3.range(H)).join('path')
        .attr('d', h => { const g = Math.floor(h / groups), x1 = qx(h) + cw / 2, x2 = kvc(g) + ((h % groups) - (groups - 1) / 2) * Math.min(5, 60 / groups); return 'M' + x1 + ',' + (y + 40) + ' C' + x1 + ',' + (y + 75) + ' ' + x2 + ',' + (y + 75) + ' ' + x2 + ',' + (y + 100); })
        .style('fill', 'none').style('stroke', h => kvColor(Math.floor(h / groups))).style('stroke-width', 1.4).style('opacity', 0.55);
      const qh = hl.append('g').selectAll('g').data(d3.range(H)).join('g').attr('transform', h => 'translate(' + qx(h) + ',' + (y + 12) + ')').style('cursor', 'pointer');
      qh.append('rect').attr('width', Math.max(2, cw - 1.5)).attr('height', 28).attr('rx', 3).style('fill', h => kvColor(Math.floor(h / groups))).style('fill-opacity', 0.75);
      qh.append('text').attr('x', cw / 2).attr('y', 18).attr('text-anchor', 'middle').style('fill', '#fff').style('font', '600 9.5px var(--mono)').text(h => h);
      d3.range(kvH).forEach(g => {
        hl.append('rect').attr('x', kvc(g) - grpW / 2).attr('y', y + 100).attr('width', grpW).attr('height', 40).attr('rx', 6).style('fill', 'var(--mem-f)').style('stroke', kvColor(g)).style('stroke-width', 1.5);
        hl.append('text').attr('x', kvc(g)).attr('y', y + 118).attr('text-anchor', 'middle').attr('class', 'lbl').style('font-size', kvH > 8 ? '10px' : '11.5px').text(kvH > 8 ? 'KV ' + g : 'KV head ' + g + ' · K and V [' + hd + ']');
        hl.append('text').attr('x', kvc(g)).attr('y', y + 133).attr('text-anchor', 'middle').attr('class', 'mono').style('font-size', '9.5px').text(kvH > 8 ? 'q ' + g * groups + '–' + ((g + 1) * groups - 1) : 'query heads ' + g * groups + '–' + ((g + 1) * groups - 1));
      });
      qh.on('mouseenter', (ev, h) => { links.style('opacity', d => (d === h ? 1 : 0.12)).style('stroke-width', d => (d === h ? 3.5 : 1.4)); })
        .on('mousemove', (ev, h) => TT.show('<b>query head ' + h + '</b> (' + kind + ')<br>reads KV head ' + Math.floor(h / groups) + '<br>q [' + hd + '] · ' + (kind === 'sliding' ? '≤ 1,024 keys' : 'all L keys'), ev))
        .on('mouseleave', () => { TT.hide(); links.style('opacity', 0.55).style('stroke-width', 1.4); });
      return links;
    }
    const fans = [fan(18, 16, 256, 'sliding'), fan(190, 4, 512, 'global')];
    // per-token cache comparison
    const cy = 362, cx = 240, cscale = d3.scaleLinear().domain([0, C.sl.kvBytesTok]).range([0, 420]);
    hl.append('text').attr('x', x0).attr('y', cy - 8).attr('class', 'lbl').style('font-size', '12.5px').text('K + V written per token, per layer (bf16)');
    const crow = [
      ['sliding layer: 2 × 16 × 256', C.sl.kvBytesTok, TC.sliding, 'kept for 1,024 tokens'],
      ['global layer: 2 × 4 × 512', C.gl.kvBytesTok, TC.global, 'kept for every token'],
      ['Llama 3.1 layer: 2 × 8 × 128', 4096, 'var(--faint)', 'for comparison'],
    ];
    const cbars = [];
    crow.forEach((r, i) => {
      const yy = cy + 8 + i * 30;
      hl.append('text').attr('x', cx - 10).attr('y', yy + 14).attr('text-anchor', 'end').style('font-size', '11.5px').text(r[0]);
      cbars.push(hl.append('rect').attr('x', cx).attr('y', yy).attr('height', 20).attr('rx', 3).attr('width', 0).style('fill', r[2]).style('opacity', 0.85).datum(r));
      hl.append('text').attr('x', cx + cscale(r[1]) + 8).attr('y', yy + 14).attr('class', 'mono').style('font-size', '11px').text(F.si(r[1], 'B') + ' · ' + r[3]);
    });
    function growC() { cbars.forEach((b, i) => b.attr('width', 0).transition().delay(dur(i * 150)).duration(dur(700)).attr('width', cscale(b.datum()[1]))); }
    function drawFans() {
      fans.forEach(links => links.each(function (h) {
        const len = this.getTotalLength();
        d3.select(this).attr('stroke-dasharray', len).attr('stroke-dashoffset', len).transition().delay(dur(h * 15)).duration(dur(600)).attr('stroke-dashoffset', 0)
          .on('end', function () { d3.select(this).attr('stroke-dasharray', null); });
      }));
    }

    // ---------------------------------------------------------------- D: RoPE of the two layer types
    const RS = M.rope('sliding'), RG = M.rope('global');
    const dl = d3.select('#rp-dials');
    const ds = 13.6, dx0 = 14, rad = 5.6;
    dl.append('text').attr('x', 6).attr('y', 14).attr('class', 'lbl').style('font-size', '11.5px').style('fill', TC.sliding).text('Sliding layers: 128 pairs of a 256-dim head, all turning (θ = 10,000)');
    const dS = dl.append('g').selectAll('g').data(RS).join('g').attr('transform', f => 'translate(' + (dx0 + (f.j % 64) * ds) + ',' + (32 + Math.floor(f.j / 64) * 18) + ')');
    dl.append('text').attr('x', 6).attr('y', 92).attr('class', 'lbl').style('font-size', '11.5px').style('fill', TC.global).text('Global layers: 256 pairs of a 512-dim head, only the first 64 turn (θ = 1,000,000)');
    const dG = dl.append('g').selectAll('g').data(RG.filter(f => f.on)).join('g').attr('transform', f => 'translate(' + (dx0 + f.j * ds) + ',110)');
    dl.append('rect').attr('x', dx0 - rad).attr('y', 124).attr('width', 64 * ds - (ds - 2 * rad)).attr('height', 40).attr('rx', 6).style('fill', 'var(--bg2)').style('stroke', 'var(--line)').style('stroke-dasharray', '4 3');
    dl.append('text').attr('x', dx0 - rad + 10).attr('y', 141).style('font-size', '11px').text('pairs 64–255 (192 pairs, dims 64–255 and 320–511): frequency 0, never rotated.');
    dl.append('text').attr('x', dx0 - rad + 10).attr('y', 157).style('font-size', '11px').text('Three quarters of every global head carry no position at all.');
    [dS, dG].forEach((g, k) => {
      g.append('circle').attr('r', rad).style('fill', 'var(--bg)').style('stroke', k ? TC.global : TC.sliding).style('stroke-width', 1.5);
      g.on('mousemove', (ev, f) => TT.show('<b>' + (k ? 'global' : 'sliding') + ' pair j = ' + f.j + '</b><br>dims ' + f.dims[0] + ' and ' + f.dims[1] + '<br>one turn every ' + n3(f.wl) + ' tokens', ev)).on('mouseleave', () => TT.hide());
    });
    const hS = dS.append('line').attr('x2', 0).attr('y2', -rad + 0.5).style('stroke', 'var(--ink)').style('stroke-width', 1.6).style('stroke-linecap', 'round');
    const hG = dG.append('line').attr('x2', 0).attr('y2', -rad + 0.5).style('stroke', 'var(--ink)').style('stroke-width', 1.6).style('stroke-linecap', 'round');
    dl.append('text').attr('x', 6).attr('y', 192).style('font-size', '10.5px').text('Fastest pair on the left. Hover a dial for its wavelength.');
    const rp = { p: 0, playing: false, timer: null };
    const toP = v => Math.exp(v / 1000 * Math.log(C.maxPos)) - 1;
    const fromP = p => Math.log(p + 1) / Math.log(C.maxPos) * 1000;
    function rpRender() {
      hS.attr('transform', f => 'rotate(' + ((rp.p * f.theta * 180 / Math.PI) % 360) + ')');
      hG.attr('transform', f => 'rotate(' + ((rp.p * f.theta * 180 / Math.PI) % 360) + ')');
      $('#rp-posv').textContent = 'p = ' + (rp.p < 10 ? rp.p.toFixed(2) : F.int(rp.p));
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
    // wavelength chart: x = position of the pair within its head (0 … 1), so heads of 256 and 512 dims line up
    const WW = 900, WH = 320, wm = { l: 64, r: 16, t: 18, b: 36 };
    const WL = d3.select('#rp-wl');
    const wx = d3.scaleLinear().domain([0, 1]).range([wm.l, WW - wm.r]);
    const wy = d3.scaleLog().domain([3, 3e6]).range([WH - wm.b, wm.t]);
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(0,' + (WH - wm.b) + ')').call(d3.axisBottom(wx).tickValues([0, 0.25, 0.5, 0.75, 1]).tickFormat(d3.format('.0%')));
    WL.append('g').attr('class', 'axis').attr('transform', 'translate(' + wm.l + ',0)').call(d3.axisLeft(wy).tickValues(logTicks(10, 1e6)).tickFormat(d3.format('~s')));
    WL.append('text').attr('x', (WW + wm.l) / 2).attr('y', WH - 3).attr('text-anchor', 'middle').text('pair index as a fraction of the head (j / number of pairs)');
    WL.append('rect').attr('x', wx(0.25)).attr('width', wx(1) - wx(0.25)).attr('y', wm.t).attr('height', wy(3) - wm.t).style('fill', TC.global).style('opacity', 0.07);
    WL.append('text').attr('x', wx(0.625)).attr('y', wm.t + 40).attr('text-anchor', 'middle').style('font-size', '11.5px').style('fill', TC.global).text('global layers: 75% of the pairs never turn (wavelength ∞)');
    [[WIN, '1,024: the sliding window'], [C.maxPos, '262,144: the context']].forEach(d => {
      WL.append('line').attr('x1', wm.l).attr('x2', WW - wm.r).attr('y1', wy(d[0])).attr('y2', wy(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4').style('opacity', 0.5);
      WL.append('text').attr('x', WW - wm.r - 4).attr('y', wy(d[0]) - 5).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '11px').text(d[1]);
    });
    const ptsS = WL.append('g').selectAll('circle').data(RS).join('circle').attr('cx', f => wx(f.j / 128)).attr('cy', f => wy(f.wl)).attr('r', 0).style('fill', TC.sliding);
    const ptsG = WL.append('g').selectAll('circle').data(RG.filter(f => f.on)).join('circle').attr('cx', f => wx(f.j / 256)).attr('cy', f => wy(f.wl)).attr('r', 0).style('fill', TC.global);
    [ptsS, ptsG].forEach((s, k) => s.on('mousemove', (ev, f) => TT.show('<b>' + (k ? 'global' : 'sliding') + ' pair ' + f.j + '</b><br>one turn every ' + n3(f.wl) + ' tokens', ev)).on('mouseleave', () => TT.hide()));
    const last = RS[127], lastG = RG[63];
    WL.append('text').attr('x', wx(0.985)).attr('y', wy(last.wl) - 10).attr('text-anchor', 'end').style('font-size', '11px').style('fill', TC.sliding).text('sliding: slowest pair ' + F.int(last.wl) + ' tokens');
    WL.append('text').attr('x', wx(0.24)).attr('y', wy(lastG.wl) - 12).attr('text-anchor', 'end').style('font-size', '11px').style('fill', TC.global).text('global: slowest turning pair ' + F.int(lastG.wl) + ' tokens');
    function growWl() {
      ptsS.attr('r', 0).transition().delay(f => dur(f.j * 5)).duration(dur(300)).attr('r', 3);
      ptsG.attr('r', 0).transition().delay(f => dur(300 + f.j * 8)).duration(dur(300)).attr('r', 3.4);
    }

    let entered = false;
    return {
      update(c) { realScale(c); },
      enter() { drawFans(); growC(); growWl(); if (!entered) { entered = true; setTimeout(swPlay, 500); } },
    };
  }

  // =====================================================================================
  // Compute & memory lab
  // =====================================================================================
  function buildMemory(root) {
    root.innerHTML = `<div class="lab">
      <h1>Compute &amp; memory</h1>
      <p class="lede">What one forward step of Gemma 4 31B costs at the toolbar settings (phase, batch B, context L): weights, cache, FLOPs and bytes, from the same per-operation formulas the diagrams use. The comparisons ask what the sliding window buys: the same 60 layers with the window switched off, a model whose 60 layers are all shaped like the global ones, and Llama 3.1 8B and 70B. Numbers are idealized: one device, peak bandwidth, no parallelism overheads, no activation workspace.</p>
      <div class="stats" id="mm-stats"></div>
      <div class="card" style="margin-top:18px"><h2>KV cache versus context</h2><p class="sub">Total cache for the current batch B, bf16, log scales. Dashed horizontal line: what is left of one 80 GB GPU after Gemma’s 61.4 GB of weights. Llama 3.1 stops at its 131,072-token context.</p><svg class="chart" id="mm-kv" viewBox="0 0 900 380"></svg></div>
      <div class="row2">
        <div class="card"><h2>Where the cache lives</h2><p class="sub">Share of the cache held by the 10 global layers. Below about 10,000 tokens the 50 sliding layers hold more; past it the global layers take over, and at long context nearly all of the cache is global.</p><svg class="chart" id="mm-share" viewBox="0 0 560 300"></svg></div>
        <div class="card"><h2>Sequences of length L on one 80 GB GPU</h2><p class="sub" id="mm-fitsub"></p><svg class="chart" id="mm-fit" viewBox="0 0 560 300"></svg></div>
      </div>
      <div class="card"><h2>FLOPs per generated token</h2><p class="sub">One decode step for one sequence. The weight GEMMs cost about 2 × parameters at any context. Sliding-layer attention stops growing at 1,024 tokens; global-layer attention grows with L. Dashed: the same model without the window.</p><svg class="chart" id="mm-fl" viewBox="0 0 900 340"></svg></div>
      <div class="card">
        <h2>Why decode is memory-bound, and how batching helps</h2>
        <p class="sub">FLOPs per byte of one decode step against the batch size, at the current context L. Every step reads all the weights once, whatever B is, so batching B sequences multiplies the useful work per weight byte by B. Each sequence’s cache is read only by its own queries, at about 1 FLOP per byte for every query head that shares a KV row (each bf16 value is 2 bytes and feeds one multiply-add per head): ≈ 2 in sliding layers (2 heads per KV head), ≈ 8 in global layers (8 heads). So long contexts cap what batching can buy.</p>
        <svg class="chart" id="mm-ai" viewBox="0 0 900 320"></svg>
      </div>
      <div class="card">
        <div class="card-h"><div><h2>Cost of one layer, operation by operation</h2><p class="sub" id="mm-tsub"></p></div>
          <div class="seg" id="mm-kind"><button data-v="sliding" class="on">Sliding layer</button><button data-v="global">Global layer</button></div></div>
        <div class="tablewrap"><table class="ops" id="mm-table"></table></div>
      </div>
    </div>`;
    const kv = chart('#mm-kv', 900, 380, { l: 66, r: 20, t: 16, b: 40 });
    const sh = chart('#mm-share', 560, 300, { l: 52, r: 16, t: 16, b: 40 });
    const fi = chart('#mm-fit', 560, 300, { l: 150, r: 20, t: 16, b: 40 });
    const fl = chart('#mm-fl', 900, 340, { l: 66, r: 20, t: 16, b: 40 });
    const ai = chart('#mm-ai', 900, 320, { l: 62, r: 20, t: 22, b: 40 });
    axisLabels(kv, 'context length L (tokens, log)', 'KV cache (log)');
    axisLabels(sh, 'context length L (tokens, log)', 'share in global layers');
    axisLabels(fi, 'sequences that fit next to the weights (log)', '');
    axisLabels(fl, 'context length L (tokens, log)', 'FLOPs per token (log)');
    axisLabels(ai, 'batch B (sequences decoded together, log)', 'FLOP per byte (log)');
    const tickL = [256, 1024, 4096, 16384, 65536, 262144];
    let kind = 'sliding', last = null;
    document.querySelectorAll('#mm-kind button').forEach(b => {
      b.onclick = () => { kind = b.dataset.v; document.querySelectorAll('#mm-kind button').forEach(x => x.classList.toggle('on', x === b)); if (last) table(last); };
    });
    const room = HW.mem - P.bytes;
    const SERIES = [
      { k: 'gemma', n: 'Gemma 4 31B', f: (B, L) => M.kvBytes(B, L), col: 'var(--accent)', w: 3.5 },
      { k: 'nowin', n: 'same layers, no window', f: (B, L) => B * L * CMP.noWindow, col: 'var(--blue)', w: 2, dash: '7 4' },
      { k: 'allgl', n: '60 global-shaped layers', f: (B, L) => B * L * CMP.allGlobal, col: 'var(--mm-s)', w: 2, dash: '3 3' },
      { k: 'l8', n: 'Llama 3.1 8B', f: (B, L) => B * L * LLAMA['8b'].kv, col: 'var(--faint)', w: 1.8, max: 131072 },
      { k: 'l70', n: 'Llama 3.1 70B', f: (B, L) => B * L * LLAMA['70b'].kv, col: 'var(--ink)', w: 1.5, max: 131072 },
    ];

    function kvChart(c) {
      const { W, H, m, gx, gy, body } = kv;
      const x = d3.scaleLog().domain([256, C.maxPos]).range([m.l, W - m.r]);
      const y = d3.scaleLog().domain([c.B * 256 * CMP.llama8b * 0.5, Math.max(c.B * C.maxPos * CMP.noWindow * 2, 1e12)]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues(tickL).tickFormat(fmtL));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, 'B')));
      body.selectAll('*').remove();
      [[room, 'room next to the weights on one 80 GB GPU (' + F.si(room, 'B') + ')'], [8 * HW.mem - P.bytes, 'room on 8 GPUs (' + F.si(8 * HW.mem - P.bytes, 'B') + ')']].forEach(d => {
        if (d[0] < y.domain()[0] || d[0] > y.domain()[1]) return;
        body.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(d[0])).attr('y2', y(d[0])).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.45);
        const left = d[0] < 100e9;
        body.append('text').attr('x', left ? m.l + 8 : W - m.r).attr('y', y(d[0]) - 4).attr('text-anchor', left ? 'start' : 'end').style('font-size', '10.5px').text(d[1]);
      });
      const Lc = Math.max(256, c.L);
      SERIES.forEach((sr, i) => {
        const Ls = logspace(256, sr.max || C.maxPos, 60);
        body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(sr.f(c.B, L)))(Ls)).style('fill', 'none').style('stroke', sr.col).style('stroke-width', sr.w).style('stroke-dasharray', sr.dash || null);
        const lx = m.l + 12 + (i % 3) * 200, ly = m.t + 12 + Math.floor(i / 3) * 17;
        body.append('line').attr('x1', lx).attr('x2', lx + 22).attr('y1', ly - 4).attr('y2', ly - 4).style('stroke', sr.col).style('stroke-width', sr.w).style('stroke-dasharray', sr.dash || null);
        body.append('text').attr('x', lx + 28).attr('y', ly).style('font-size', '11px').style('font-weight', i === 0 ? 700 : 500).text(sr.n);
        if (Lc <= (sr.max || C.maxPos)) body.append('circle').attr('cx', x(Lc)).attr('cy', y(sr.f(c.B, Lc))).attr('r', i === 0 ? 5 : 3.2).style('fill', sr.col);
      });
      body.append('line').attr('x1', x(Lc)).attr('x2', x(Lc)).attr('y1', m.t + 36).attr('y2', H - m.b).style('stroke', 'var(--blue)').style('opacity', 0.4);
      body.append('text').attr('x', Math.min(x(Lc) + 8, W - 260)).attr('y', y(M.kvBytes(c.B, Lc)) + 18).attr('class', 'mono lbl').style('font-size', '11px')
        .text('Gemma ' + F.si(M.kvBytes(c.B, c.L), 'B') + ' · no window ' + F.si(c.B * c.L * CMP.noWindow, 'B'));
    }
    function shareChart(c) {
      const { W, H, m, gx, gy, body } = sh;
      const x = d3.scaleLog().domain([64, C.maxPos]).range([m.l, W - m.r]);
      const y = d3.scaleLinear().domain([0, 1]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues([64, 1024, 16384, 262144]).tickFormat(fmtL));
      gy.call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.0%')));
      body.selectAll('*').remove();
      const share = L => M.glBytes(1, L) / M.kvBytes(1, L);
      const Ls = logspace(64, C.maxPos, 80);
      body.append('path').attr('d', d3.area().x(L => x(L)).y0(y(0)).y1(L => y(share(L)))(Ls)).style('fill', TC.global).style('opacity', 0.25);
      body.append('path').attr('d', d3.area().x(L => x(L)).y0(L => y(share(L))).y1(y(1))(Ls)).style('fill', TC.sliding).style('opacity', 0.18);
      body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(share(L)))(Ls)).style('fill', 'none').style('stroke', 'var(--ink)').style('stroke-width', 2);
      body.append('text').attr('x', x(90)).attr('y', y(0.86)).style('font-size', '11px').style('fill', TC.sliding).text('sliding layers');
      body.append('text').attr('x', x(60000)).attr('y', y(0.5)).attr('text-anchor', 'middle').style('font-size', '11px').style('fill', TC.global).text('global layers');
      const eq = NS * C.sl.kvBytesTok * WIN / (NG * C.gl.kvBytesTok);
      body.append('line').attr('x1', x(eq)).attr('x2', x(eq)).attr('y1', y(0.5)).attr('y2', y(0)).style('stroke', 'var(--ink)').style('stroke-dasharray', '2 3');
      body.append('text').attr('x', x(eq) + 4).attr('y', y(0.08)).style('font-size', '10.5px').text('50% at L = ' + F.int(eq));
      body.append('line').attr('x1', x(WIN)).attr('x2', x(WIN)).attr('y1', m.t).attr('y2', H - m.b).style('stroke', TC.sliding).style('stroke-dasharray', '4 3').style('opacity', 0.6);
      body.append('text').attr('x', x(WIN) - 4).attr('y', m.t + 10).attr('text-anchor', 'end').style('font-size', '10px').text('window full');
      const Lc = Math.max(64, c.L);
      body.append('circle').attr('cx', x(Lc)).attr('cy', y(share(Lc))).attr('r', 5).style('fill', 'var(--accent)');
      body.append('text').attr('x', Math.min(x(Lc) + 8, W - 60)).attr('y', y(share(Lc)) + 18).attr('class', 'mono lbl').style('font-size', '11px').text((share(Lc) * 100).toFixed(1) + '%');
    }
    function fitChart(c) {
      const { W, H, m, gx, gy, body } = fi;
      const L = c.L;
      const items = [
        { n: 'Gemma 4 31B', wb: P.bytes, per: M.kvBytes(1, L), col: 'var(--accent)' },
        { n: 'no window', wb: P.bytes, per: L * CMP.noWindow, col: 'var(--blue)' },
        { n: '60 global-shaped', wb: P.bytes, per: L * CMP.allGlobal, col: 'var(--mm-s)' },
        { n: 'Llama 3.1 8B', wb: 2 * LLAMA['8b'].P, per: L * CMP.llama8b, col: 'var(--faint)', max: 131072 },
        { n: 'Llama 3.1 70B', wb: 2 * LLAMA['70b'].P, per: L * CMP.llama70b, col: 'var(--ink)', max: 131072 },
      ].map(d => Object.assign(d, { n2: Math.floor(Math.max(0, HW.mem - d.wb) / d.per) }));
      $('#mm-fitsub').innerHTML = 'How many sequences of the toolbar length <b>L = ' + F.int(L) + '</b> fit in the memory one 80 GB GPU has left after the bf16 weights (no activation workspace counted). The sliding window is what lets Gemma serve long contexts on a single GPU.';
      const x = d3.scaleLog().domain([0.8, 2e4]).range([m.l, W - m.r]).clamp(true);
      const y = d3.scaleBand().domain(items.map(d => d.n)).range([m.t, H - m.b]).padding(0.3);
      gx.call(d3.axisBottom(x).tickValues([1, 10, 100, 1000, 10000]).tickFormat(d3.format('~s')));
      gy.call(d3.axisLeft(y));
      body.selectAll('*').remove();
      items.forEach(d => {
        const yy = y(d.n) + y.bandwidth() / 2 + 4;
        if (d.max && L > d.max) { body.append('text').attr('x', m.l + 6).attr('y', yy).style('font-size', '11px').style('fill', 'var(--muted)').text('context limit is 131,072 tokens'); return; }
        if (d.wb > HW.mem) { body.append('text').attr('x', m.l + 6).attr('y', yy).style('font-size', '11px').style('fill', 'var(--bad)').text('weights alone (' + F.si(d.wb, 'B') + ') exceed 80 GB'); return; }
        if (!d.n2) { body.append('text').attr('x', m.l + 6).attr('y', yy).style('font-size', '11px').style('fill', 'var(--bad)').text('not one sequence fits (needs ' + F.si(d.per, 'B') + ')'); return; }
        body.append('rect').attr('x', m.l).attr('y', y(d.n)).attr('height', y.bandwidth()).attr('rx', 3).style('fill', d.col).style('opacity', 0.8).attr('width', 0)
          .transition().duration(dur(500)).attr('width', x(d.n2) - m.l);
        body.append('text').attr('class', 'mono').style('font-size', '10.5px').attr('x', Math.min(x(d.n2) + 5, W - 120)).attr('y', yy).text(F.int(d.n2) + ' × ' + F.si(d.per, 'B'));
      });
    }
    function flChart(c) {
      const { W, H, m, gx, gy, body } = fl;
      const x = d3.scaleLog().domain([64, C.maxPos]).range([m.l, W - m.r]);
      const Ls = logspace(64, C.maxPos, 60);
      const one = L => ctxOf(1, 1, L);
      const tot = L => modelCost(one(L)).total.flops;
      const sl = L => coreSl(one(L)), gl = L => coreGl(one(L));
      const wts = tot(64) - sl(64) - gl(64);
      const totNW = L => tot(L) - sl(L) + coreSlNoWin(one(L));
      const y = d3.scaleLog().domain([gl(64) * 0.5, totNW(C.maxPos) * 1.6]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues([64].concat(tickL)).tickFormat(fmtL));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, '')));
      body.selectAll('*').remove();
      const ln = (f, colr, dash, w) => body.append('path').attr('d', d3.line().x(L => x(L)).y(L => y(f(L)))(Ls)).style('fill', 'none').style('stroke', colr).style('stroke-width', w || 2.5).style('stroke-dasharray', dash || null);
      ln(() => wts, 'var(--gemm-s)');
      ln(sl, TC.sliding, '6 4');
      ln(gl, TC.global, '6 4');
      ln(totNW, 'var(--ink)', '2 4', 1.6);
      ln(tot, 'var(--ink)', null, 2.4);
      body.append('text').attr('x', x(70)).attr('y', y(wts) - 8).style('font-size', '11px').style('fill', 'var(--gemm-s)').text('weight GEMMs ≈ 2 × ' + F.pm(P.total) + ' params (incl. the tied LM head)');
      body.append('text').attr('x', x(C.maxPos) - 4).attr('y', y(sl(C.maxPos)) - 8).attr('text-anchor', 'end').style('font-size', '11px').style('fill', TC.sliding).text('attention in the 50 sliding layers: flat past 1,024');
      body.append('text').attr('x', x(70)).attr('y', y(gl(70)) + 16).style('font-size', '11px').style('fill', TC.global).text('attention in the 10 global layers');
      body.append('text').attr('x', x(3000)).attr('y', y(totNW(3000)) - 10).style('font-size', '11px').text('total without the window');
      let lo = 64, hi = C.maxPos * 64;
      for (let i = 0; i < 60; i++) { const mid = Math.sqrt(lo * hi); if (sl(mid) + gl(mid) < wts) lo = mid; else hi = mid; }
      if (lo < C.maxPos) {
        body.append('line').attr('x1', x(lo)).attr('x2', x(lo)).attr('y1', y(wts)).attr('y2', H - m.b).style('stroke', TC.global).style('stroke-dasharray', '2 3');
        body.append('text').attr('x', x(lo) - 4).attr('y', H - m.b - 6).attr('text-anchor', 'end').style('font-size', '10.5px').text('attention = weights at L ≈ ' + F.si(lo, '').trim());
      }
      const Lc = Math.max(64, c.L);
      body.append('circle').attr('cx', x(Lc)).attr('cy', y(tot(Lc))).attr('r', 5).style('fill', 'var(--ink)');
      body.append('text').attr('x', m.l + 10).attr('y', m.t + 14).attr('class', 'mono lbl').style('font-size', '11px').text('● at L = ' + F.int(c.L) + ': ' + F.si(tot(Lc), 'FLOP') + ' per token (' + F.si(sl(Lc) + gl(Lc), 'FLOP') + ' of it attention)');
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
      const perTok = modelCost(one).total.flops, attTok = coreSl(one) + coreGl(one);
      const dec = modelCost(ctxOf(c.B, 1, c.L)).total;
      const pre = modelCost(ctxOf(c.B, c.L, c.L)).total;
      const kvB = M.kvBytes(c.B, c.L);
      let gpus = 1;
      while (gpus * HW.mem < P.bytes + kvB && gpus < 64) gpus *= 2;
      $('#mm-stats').innerHTML =
        tile(F.si(P.bytes, 'B'), 'weights in bf16', F.pm(P.total) + ' parameters × 2 bytes; fits on one 80 GB GPU with ' + F.si(room, 'B') + ' to spare. The vision encoder adds ' + F.si(2 * P.vision, 'B') + '.') +
        tile(F.si(kvB, 'B'), 'KV cache now', F.si(M.slBytes(c.B, c.L), 'B') + ' in sliding layers + ' + F.si(M.glBytes(c.B, c.L), 'B') + ' in global layers. Without the window: ' + F.si(c.B * c.L * CMP.noWindow, 'B') + '.') +
        tile(F.si(perTok, 'FLOP'), 'per generated token at L = ' + F.int(c.L), F.si(perTok - attTok, 'FLOP') + ' weight GEMMs + ' + F.si(coreSl(one), 'FLOP') + ' sliding + ' + F.si(coreGl(one), 'FLOP') + ' global attention') +
        tile(F.si(dec.w + dec.a, 'B'), 'bytes moved per decode step', 'for B = ' + F.int(c.B) + ': ' + F.si(dec.w, 'B') + ' weights + ' + F.si(dec.a, 'B') + ' KV and activations · ' + (dec.flops / (dec.w + dec.a)).toFixed(1) + ' FLOP/B') +
        tile(F.si(pre.flops, 'FLOP'), 'to prefill B × L tokens', F.si(pre.flops / (c.B * c.L), 'FLOP') + ' per prompt token (windowed + causal attention)') +
        tile(F.time(Math.max(dec.flops / HW.bf16, (dec.w + dec.a) / HW.hbm) / gpus), 'decode step, ' + gpus + ' × ' + HW.name + ' lower bound', (gpus === 1 ? 'weights and cache fit on one GPU' : 'the fewest GPUs (power of two) that hold weights and cache') + '; peak bandwidth, no communication');
    }
    function table(c) {
      const ids = G.layerOps(kind);
      const rows = ids.map(id => ({ id, inf: G.info[id], k: G.cost[id](c) })).filter(r => r.k.flops || r.k.w || r.k.a);
      const tot = K.sum(rows.map(r => r.k));
      const maxF = d3.max(rows, r => r.k.flops) || 1;
      $('#mm-tsub').innerHTML = (kind === 'sliding' ? 'Sliding-window layer (× 50)' : 'Global layer (× 10)') + ', ' + (c.mode === 'prefill' ? 'prefill of B = ' + F.int(c.B) + ' × ' + F.int(c.L) + ' tokens' : 'one decode step, B = ' + F.int(c.B) + ', L = ' + F.int(c.L)) +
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
    return { update(c) { last = c; stats(c); kvChart(c); shareChart(c); fitChart(c); flChart(c); aiChart(c); table(c); } };
  }

  // =====================================================================================
  // Parameters lab
  // =====================================================================================
  function buildParams(root) {
    root.innerHTML = `<div class="lab">
      <h1>Where the ${F.pm(P.total)} parameters live</h1>
      <p class="lede">Each rectangle’s area is a share of Gemma 4 31B’s text decoder. A dense model uses all of them for every token, so what you see is both what is stored and what every token touches. The vision encoder (${F.pm(P.vision)}) is left out.</p>
      <div class="card">
        <svg class="chart" id="pa-tree" viewBox="0 0 1100 560"></svg>
        <div class="legend-grid" id="pa-legend" style="margin-top:10px"></div>
      </div>
      <div class="card"><h2>The 60 layer scalars</h2><p class="sub">The one number each layer multiplies the residual stream by (layer_scalar, read from the checkpoint). Layers 0 and 1 shrink the stream sharply, after the embedding has been scaled up by √5376; most middle layers stay between 0.6 and 1; the last layer’s 0.036 is undone by the final RMSNorm.</p><svg class="chart" id="pa-scal" viewBox="0 0 1100 260"></svg></div>
      <div class="card"><h2>Parameter budget</h2><p class="sub">Exact counts from config.json, checked against the shapes in the safetensors headers.</p><div class="tablewrap"><table class="ops" id="pa-table"></table></div></div>
    </div>`;
    const COL = { mlp: 'var(--gemm-s)', sl: TC.sliding, gl: TC.global, io: 'var(--stack-s)', norm: 'var(--faint)' };
    const NAMES = { mlp: 'MLP: gate, up, down (all 60 layers)', sl: 'sliding-layer attention: Q, K, V, O', gl: 'global-layer attention: Q, K (= V), O', io: 'embedding, also used as the LM head', norm: 'norms and layer scalars' };
    const leaf = (id, name, type, v) => ({ id, name, type, v });
    const normsAll = C.layers * (P.norms + P.scalar) + P.finalNorm + NS * (P.sl.qn + P.sl.kn) + NG * (P.gl.qn + P.gl.kn);
    const data = { id: 'root', name: 'Gemma 4 31B', children: [
      { id: 'mlp', name: 'MLP × 60', children: [leaf('g', 'gate_proj × 60', 'mlp', 60 * P.mat), leaf('u', 'up_proj × 60', 'mlp', 60 * P.mat), leaf('d', 'down_proj × 60', 'mlp', 60 * P.mat)] },
      { id: 'sl', name: 'Sliding attention × 50', children: [leaf('sq', 'sliding W_Q × 50', 'sl', NS * P.sl.wq), leaf('so', 'sliding W_O × 50', 'sl', NS * P.sl.wo), leaf('sk', 'sliding W_K × 50', 'sl', NS * P.sl.wk), leaf('sv', 'sliding W_V × 50', 'sl', NS * P.sl.wv)] },
      { id: 'gl', name: 'Global attention × 10', children: [leaf('gq', 'global W_Q × 10', 'gl', NG * P.gl.wq), leaf('go', 'global W_O × 10', 'gl', NG * P.gl.wo), leaf('gk', 'global W_K (= V) × 10', 'gl', NG * P.gl.wk)] },
      { id: 'io', name: 'Embedding (tied LM head)', children: [leaf('emb', 'Embedding = LM head', 'io', P.embed)] },
      { id: 'norms', name: 'Norms', children: [leaf('norm', 'RMSNorm gains, QK-norm gains, layer scalars', 'norm', normsAll)] },
    ] };
    const TW = 1100, TH = 560, svg = d3.select('#pa-tree');
    const root2 = d3.hierarchy(data).sum(d => (d.children ? 0 : d.v)).sort((a, b) => b.value - a.value);
    d3.treemap().size([TW, TH]).paddingOuter(3).paddingTop(d => (d.depth === 1 ? 20 : 3)).paddingInner(2).round(true)(root2);
    const total = root2.value;
    root2.children.forEach(d => {
      svg.append('rect').attr('x', d.x0).attr('y', d.y0).attr('width', d.x1 - d.x0).attr('height', d.y1 - d.y0).attr('rx', 6).style('fill', 'var(--bg2)').style('stroke', 'var(--line)');
      svg.append('text').attr('class', 'lbl').style('font-size', '12px').attr('x', d.x0 + 6).attr('y', d.y0 + 14)
        .text(d.y1 - d.y0 < 22 ? '' : (() => { const full = d.data.name + ' · ' + n3(d.value) + ' (' + (d.value / total * 100).toFixed(1) + '%)'; return d.x1 - d.x0 > full.length * 6.8 + 12 ? full : d.x1 - d.x0 > d.data.name.length * 6.8 + 12 ? d.data.name : d.x1 - d.x0 > 44 ? n3(d.value) : ''; })());
    });
    const le = svg.append('g').selectAll('g').data(root2.leaves()).join('g');
    le.append('rect').attr('rx', 4).style('stroke', 'var(--panel)').style('fill', d => COL[d.data.type]).style('fill-opacity', 0.78)
      .attr('x', d => d.x0).attr('y', d => d.y0).attr('width', 0).attr('height', d => d.y1 - d.y0)
      .transition().duration(dur(800)).attr('width', d => Math.max(0, d.x1 - d.x0));
    const show = d => d.x1 - d.x0 > 74 && d.y1 - d.y0 > 34;
    le.append('text').attr('class', 'lbl').style('font-size', '11.5px').attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 16).text(d => (show(d) ? d.data.name : ''));
    le.append('text').attr('class', 'mono').style('font-size', '10.5px').style('fill', 'var(--ink)').attr('x', d => d.x0 + 6).attr('y', d => d.y0 + 30).text(d => (show(d) ? n3(d.value) + ' · ' + (d.value / total * 100).toFixed(1) + '%' : ''));
    le.on('mousemove', (ev, d) => TT.show('<b>' + d.data.name + '</b><br>' + F.int(d.value) + ' parameters<br>' + (d.value / total * 100).toFixed(2) + '% of the decoder<br>' + F.si(2 * d.value, 'B') + ' in bf16', ev)).on('mouseleave', () => TT.hide());
    $('#pa-legend').innerHTML = Object.keys(COL).map(k => '<div class="row"><span class="sw" style="background:' + COL[k] + ';border-color:' + COL[k] + ';opacity:.8"></span>' + NAMES[k] + '</div>').join('');

    // layer scalars
    {
      const ch = chart('#pa-scal', 1100, 260, { l: 50, r: 16, t: 16, b: 40 });
      axisLabels(ch, 'layer', 'layer_scalar');
      const x = d3.scaleBand().domain(d3.range(60)).range([ch.m.l, ch.W - ch.m.r]).padding(0.18);
      const y = d3.scaleLinear().domain([0, 1.05]).range([ch.H - ch.m.b, ch.m.t]);
      ch.gx.call(d3.axisBottom(x).tickValues(d3.range(0, 60, 6).concat([59])));
      ch.gy.call(d3.axisLeft(y).ticks(5));
      ch.body.append('line').attr('x1', ch.m.l).attr('x2', ch.W - ch.m.r).attr('y1', y(1)).attr('y2', y(1)).style('stroke', 'var(--ink)').style('stroke-dasharray', '4 4').style('opacity', 0.4);
      ch.body.selectAll('rect').data(C.layerScalar.map((v, i) => ({ v, i, t: C.layerTypes[i] }))).join('rect')
        .attr('x', d => x(d.i)).attr('width', x.bandwidth()).attr('y', y(0)).attr('height', 0).attr('rx', 2).style('fill', d => TC[d.t]).style('opacity', 0.85)
        .on('mousemove', (ev, d) => TT.show('<b>layer ' + d.i + '</b> · ' + d.t + '<br>layer_scalar = ' + d.v, ev)).on('mouseleave', () => TT.hide())
        .transition().delay(d => dur(d.i * 12)).duration(dur(500)).attr('y', d => y(d.v)).attr('height', d => y(0) - y(d.v));
      [['sliding', 'sliding layer'], ['global', 'global layer']].forEach((d, i) => {
        ch.body.append('rect').attr('x', ch.W - 250 + i * 120).attr('y', ch.m.t - 4).attr('width', 11).attr('height', 11).style('fill', TC[d[0]]);
        ch.body.append('text').attr('x', ch.W - 234 + i * 120).attr('y', ch.m.t + 6).style('font-size', '11px').text(d[1]);
      });
    }

    const flat = data.children.flatMap(c => c.children);
    let h = '<tr><th>block</th><th class="num">parameters</th><th class="num">share</th><th class="num">bf16 bytes</th></tr>';
    flat.forEach(d => { const sh = d.v / total * 100; h += '<tr><td>' + d.name + '</td><td class="num">' + F.int(d.v) + '</td><td class="num">' + (sh < 0.01 ? sh.toPrecision(2) : sh.toFixed(2)) + '%</td><td class="num">' + F.si(2 * d.v, 'B') + '</td></tr>'; });
    h += '<tr class="tot"><td>Text decoder total</td><td class="num">' + F.int(total) + '</td><td class="num">100%</td><td class="num">' + F.si(2 * total, 'B') + '</td></tr>';
    h += '<tr><td class="muted">per sliding layer · per global layer</td><td class="num muted">' + F.int(P.slLayer) + ' · ' + F.int(P.glLayer) + '</td><td></td><td></td></tr>';
    h += '<tr><td class="muted">vision encoder and projector (not drawn)</td><td class="num muted">' + F.int(P.vision) + '</td><td></td><td class="num muted">' + F.si(2 * P.vision, 'B') + '</td></tr>';
    h += '<tr><td class="muted">whole checkpoint</td><td class="num muted">' + F.int(P.checkpoint) + '</td><td></td><td class="num muted">' + F.si(2 * P.checkpoint, 'B') + '</td></tr>';
    $('#pa-table').innerHTML = h;
    return {};
  }

  window.GM4_LABS = {
    attention: lazy('attention', buildAttention),
    memory: lazy('memory', buildMemory),
    params: lazy('params', buildParams),
  };
})();
