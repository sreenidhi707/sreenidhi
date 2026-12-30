/* Kimi K3.1 Pro inference explorer: the "K3 vs K3.1" tab and the sparse attention lab.
   Model numbers come from model.js / graph.js. Weight drift was measured on ranges read from both checkpoints.
   Benchmark scores and prices are Moonshot's own. Token selections in the animations are simulated. */
(function () {
  'use strict';
  const M = window.KK31, G = window.KK31_GRAPH, LABS = window.KK31_LABS, C = M.C, P = M.P, F = M.fmt, HW = M.HW, base = M.base;
  const { $, $$, TT, dur, reduce, chart, axisLabels, pathLine, vline, hoverLog, logspace, logTicks, lazy, tile, segInit, ctxOf } = LABS.util;
  const NEW = 'var(--accent)', OLD = 'var(--blue)';
  const times = x => (x >= 10 ? x.toFixed(0) : x.toFixed(1)) + '×';
  // attention work of all 24 layers for one generated token
  const coreNew = L => C.mlaLayers * G.coreFlops('dsa', ctxOf(1, 1, L));
  const coreOld = base.core;
  const totalNew = L => G.modelCost(ctxOf(1, 1, L)).total.flops;
  const totalOld = L => totalNew(L) - coreNew(L) + coreOld(L);
  const setL = L => { const api = LABS.api; if (api && api.setL) api.setL(L); };

  // ===================================================================== K3 vs K3.1
  // relative change ‖K3.1 − K3‖ / ‖K3‖ over 32 kB ranges from the middle of each tensor, 25 layers from 1 to 92
  const DRIFT = [
    ['shared experts', 0.1096], ['attention and KDA output projections', 0.0964], ['token embedding', 0.0916], ['KDA q, k, v projections', 0.0907],
    ['output gates', 0.0892], ['MLA latent projections', 0.0867], ['vision-to-text projector', 0.0854], ['expert latent projections', 0.0853],
    ['LM head', 0.0582], ['router weights', 0.0523], ['AttnRes queries', 0.0470], ['layer norms', 0.0192], ['vision encoder', 0.0086], ['KDA decay constants', 0.0003], ['router balancing bias', 0],
  ];
  const BENCH = [
    ['HLE-Full, with tools', 56.0, 70.0], ['HLE-Full', 43.5, 51.1], ['PerceptionBench', 58.5, 68.3], ['BabyVision, with Python', 85.7, 95.4],
    ['MMMU-Pro, with Python', 83.4, 90.0], ['MMMU-Pro', 81.6, 84.1], ['CharXiv (RQ), with Python', 91.3, 93.4], ['CharXiv (RQ)', 84.8, 89.0],
    ['BrowseComp', 91.2, 92.1], ['GPQA Diamond', 93.5, 94.2],
  ];
  const ROWS = [
    ['Architecture'],
    ['Attention in 24 of the 93 layers', 'Gated MLA: every query reads the whole context', 'Gated DSA: an indexer picks at most 2,048 tokens, the same MLA attends only to those', 'config, card', 1],
    ['New tensors', '–', '120: five indexer tensors in each of the 24 layers. Nothing was removed or resized', 'weights', 1],
    ['Attention cache per token', '27.6 kB (576 values × 24 layers)', '33.8 kB: the same 576 values plus a 128-dim index key', 'derived', 1],
    ['Kimi Delta Attention', '69 layers, 96 heads, 128 × 128 memory per head', 'the same', 'config, weights', 0],
    ['Attention Residuals', '12-layer depth blocks, 9 sources', 'the same', 'config, weights', 0],
    ['Feed-forward', '896 experts, 16 per token, 2 shared, 3,584-wide latent', 'the same', 'config, weights', 0],
    ['Positional encoding', 'none (NoPE)', 'none, and none in the indexer either', 'config', 0],
    ['Width, depth, vocabulary, context', '7168 · 93 layers · 163,840 · 1,048,576 tokens', 'the same', 'config', 0],
    ['Vision', 'MoonViT-V2, 401M parameters', 'the same encoder, barely retrained', 'config, weights', 0],
    ['Size'],
    ['Parameters stored', F.int(base.total), F.int(P.total) + ' (+178.5M, 0.006%)', 'weights', 1],
    ['Used per token', '104.2B', '104.4B', 'derived', 1],
    ['Checkpoint', '1.56 TB, experts in MXFP4, the rest bf16', '1.56 TB, the same formats', 'weights', 0],
    ['Training'],
    ['How it was made', 'pre-trained, then post-trained', 'K3 with “substantially larger post-training compute”: joint reinforcement learning across hundreds of domains', 'Moonshot', 1],
    ['Weights', '–', 'every weight file differs; most weight matrices changed by 5–11%', 'measured', 1],
    ['Security-related data', '–', 'identified and removed from mid-training and RL data for this open release', 'Moonshot', 1],
    ['Using it'],
    ['Chat format and tokenizer', 'tiktoken, 163,840 entries', 'the same', 'code', 0],
    ['Serving', 'needs an engine with KDA support', 'also needs sparse attention for these layers; the repository contains no modeling code', 'files', 1],
    ['API price per million tokens', '$3.00 in · $15.00 out · $0.30 cached', '$2.00 in · $10.00 out · $0.20 cached', 'Moonshot', 1],
    ['Fast tier', '–', 'K3.1 Pro Highspeed: “2-3×” the speed at $4.00 in · $20.00 out', 'Moonshot', 1],
    ['Licence', 'Kimi K3 License', 'the same text with the name changed', 'files', 0],
    ['Weights released', 'July 2026', 'November 2026', 'Moonshot', 1],
  ];

  function buildVs(root) {
    root.innerHTML = `<div class="lab">
      <h1>What is the difference between Kimi K3 and Kimi K3.1?</h1>
      <p class="lede">Kimi K3.1 Pro is Kimi K3 trained further, with one change to the architecture. In K3, 24 of the 93 layers let every new token read the entire context. In K3.1 those same 24 layers first run a small scoring network that picks the 2,048 most relevant tokens, and attend only to them. Everything else has the same shape. The capability gains come with the extra training; the new attention makes long contexts cheaper.</p>
      <div class="stats" id="vs-stats"></div>

      <div class="card" style="margin-top:18px">
        <div class="card-h"><div><h2>One new token reads the cache</h2><p class="sub">Each strip is the whole context, oldest token on the left. The animation runs one attention layer of each model at the same memory speed, so the shorter bar really finishes sooner. Which tokens get picked is simulated.</p></div>
          <div class="btns"><button class="btn primary" id="vs-run">▶ Run</button></div></div>
        <div class="vs-jump">Context length: <button class="btn small" data-l="2048">2K</button><button class="btn small" data-l="32768">32K</button><button class="btn small" data-l="131072">128K</button><button class="btn small" data-l="1048576">1M</button><span class="pill" id="vs-l"></span></div>
        <svg class="chart" id="vs-race" viewBox="0 0 900 300"></svg>
        <p id="vs-racetext" class="vs-note"></p>
      </div>

      <div class="row2">
        <div class="card"><h2>Attention work per new token</h2><p class="sub">All 24 attention layers, one decode step. K3 grows with every token in the context. In K3.1 only the indexer’s cheap scan still grows.</p><svg class="chart" id="vs-fl" viewBox="0 0 560 330"></svg></div>
        <div class="card"><h2>Cache read per new token</h2><p class="sub">Memory traffic usually limits decoding, so this ratio matters more than the one on the left. K3.1 still has to read every index key.</p><svg class="chart" id="vs-rd" viewBox="0 0 560 330"></svg></div>
      </div>

      <div class="card">
        <div class="card-h"><div><h2>Where the change sits</h2><p class="sub">The 93 layers, 0 to 92. Hover a layer for its type.</p></div>
          <div class="seg" id="vs-m"><button data-v="k3">Kimi K3</button><button data-v="k31" class="on">Kimi K3.1</button></div></div>
        <svg class="chart" id="vs-strip" viewBox="0 0 900 92"></svg>
        <div class="vs-key" id="vs-stripkey"></div>
      </div>

      <div class="card">
        <div class="card-h"><div><h2>Side by side</h2><p class="sub">The last column says where each line comes from. “Weights” and “config” were read from both repositories, “derived” is calculated from them, “Moonshot” is the company’s own statement.</p></div>
          <div class="seg" id="vs-f"><button data-v="all" class="on">Everything</button><button data-v="chg">Only what changed</button></div></div>
        <div class="tablewrap" style="max-height:none;margin-top:12px"><table class="ops vs" id="vs-table"></table></div>
      </div>

      <div class="row2">
        <div class="card"><h2>How far the weights moved</h2><p class="sub">Size of the change relative to K3’s weights, measured on 7 million values sampled from 25 layers of both checkpoints.</p><svg class="chart" id="vs-drift" viewBox="0 0 560 420"></svg>
          <p class="small">The further training touched the whole language model, mostly evenly. The vision encoder barely moved, and the router’s balancing bias is bit-for-bit identical. The experts are stored in 4 bits, so they need a different measure: about 27% of their sampled values changed.</p></div>
        <div class="card"><h2>Reported results</h2><p class="sub">Benchmarks that both model cards report under the same name and that need no coding harness. Scores in percent, from Moonshot; not independently checked.</p><svg class="chart" id="vs-bench" viewBox="0 0 560 420"></svg>
          <p class="small">Moonshot’s blog gives two more direct comparisons: 55.95% to 61.2% on its long-horizon coding benchmark, and a claim-level hallucination rate that fell from 23.4% to 8.3% on an internal stress test. Coding scores in the two cards use different test harnesses and versions, so they are left out here.</p></div>
      </div>

      <div class="card"><h2>What this means in practice</h2>
        <ul>
          <li><b>Short prompts:</b> up to 2,048 tokens of context the indexer drops nothing, so both models compute the same kind of attention. K3.1 does slightly more work there, because it still runs the indexer.</li>
          <li><b>Long agent sessions:</b> this is where the change pays. At 1M tokens a new token costs about 24 times less attention arithmetic and reads about 4.5 times less cache.</li>
          <li><b>Memory:</b> sparse attention does not shrink the cache. All latents stay, and the index keys add 22% per token. K3.1 needs slightly more cache memory than K3.</li>
          <li><b>What can be lost:</b> K3 can spread attention over the entire context, K3.1 over at most 2,048 tokens per query and layer. The choice is made afresh for every token and every layer, and the 69 KDA layers still carry a summary of everything.</li>
        </ul>
        <p class="muted small">Moonshot has not published how much of the lower price comes from sparse attention, or when the indexers were trained. The launch blog does not mention the attention change; the model card does.</p></div>
    </div>`;

    // ---- race
    const race = d3.select('#vs-race'), X0 = 20, XW = 700, NC = 140, CW = XW / NC;
    const pick = (() => { const r = M.mulberry32(71), s = d3.range(NC).map(i => 1.3 * Math.exp(-(NC - 1 - i) / 5) + 0.55 * r()); [18, 19, 47, 83, 84, 110].forEach(i => { s[i] += 0.9; }); const o = d3.range(NC).sort((a, b) => s[b] - s[a]); return o; })();
    const lane = (y, name, sub, col) => {
      const g = race.append('g');
      g.append('text').attr('x', X0).attr('y', y - 24).attr('class', 'lbl').style('font-size', '13.5px').style('font-weight', 600).style('fill', col).text(name);
      const s = g.append('text').attr('x', X0).attr('y', y - 8).style('font-size', '11.5px').text(sub);
      const back = g.append('g').selectAll('rect').data(d3.range(NC)).join('rect').attr('x', i => X0 + i * CW).attr('y', y).attr('width', CW - 1).attr('height', 34).attr('rx', 1.5).style('fill', 'var(--bg2)').style('stroke', 'var(--line)').style('stroke-width', 0.5);
      const cells = g.append('g').selectAll('rect').data(d3.range(NC)).join('rect').attr('x', i => X0 + i * CW).attr('width', CW - 1).attr('rx', 1.5).attr('y', y).attr('height', 34).style('fill', col).style('opacity', 0);
      const bar = g.append('rect').attr('x', X0).attr('y', y + 44).attr('height', 9).attr('rx', 4.5).attr('width', 0).style('fill', col);
      const val = g.append('text').attr('x', X0 + XW + 14).attr('y', y + 16).attr('class', 'mono lbl').style('font-size', '14px').text('');
      const val2 = g.append('text').attr('x', X0 + XW + 14).attr('y', y + 33).style('font-size', '11.5px').text('');
      return { s, back, cells, bar, val, val2, y };
    };
    const A = lane(52, 'Kimi K3', 'reads all cached rows, 1,152 bytes each', OLD);
    const B = lane(190, 'Kimi K3.1', '', NEW);
    // the thin scan of the index keys sits under the chosen rows
    const scan = race.append('g').selectAll('rect').data(d3.range(NC)).join('rect').attr('x', i => X0 + i * CW).attr('width', CW - 1).attr('y', B.y + 26).attr('height', 8).attr('rx', 1.5).style('fill', 'var(--route-s)').style('opacity', 0);
    race.append('text').attr('x', X0 + XW).attr('y', 292).attr('text-anchor', 'end').style('font-size', '11px').text('newest token →');
    race.append('text').attr('x', X0).attr('y', 292).style('font-size', '11px').text('bars: bytes read, same scale');
    let L = 131072, timer = null;
    const chosen = Lx => { const n = Lx <= C.idxTopk ? NC : Math.max(5, Math.round(NC * Math.min(1, C.idxTopk / Lx * 6))); return new Set(pick.slice(0, n)); };
    const bytes = Lx => ({ a: Lx * C.kvBytesTokLayer, key: Lx * C.idxBytesTokLayer, row: Math.min(Lx, C.idxTopk) * C.kvBytesTokLayer });
    function frame(u) {        // u: bytes streamed so far, the same for both lanes
      const b = bytes(L), max = Math.max(b.a, b.key + b.row), sel = chosen(L), order = Array.from(sel).sort((x, y) => x - y);
      const pa = Math.min(1, u / b.a), ps = Math.min(1, u / b.key), pr = Math.max(0, Math.min(1, (u - b.key) / b.row));
      A.cells.style('opacity', i => (i < pa * NC ? 0.85 : 0));
      scan.style('opacity', i => (i < ps * NC ? 0.9 : 0));
      const nr = pr * order.length, on = new Set(order.slice(0, Math.ceil(nr)));
      B.cells.attr('height', 25).style('opacity', i => (on.has(i) ? 0.95 : 0));
      const w = d3.scaleLinear().domain([0, max]).range([0, XW]);
      A.bar.attr('width', w(Math.min(u, b.a))); B.bar.attr('width', w(Math.min(u, b.key + b.row)));
      A.val.text(F.si(Math.min(u, b.a), 'B')); B.val.text(F.si(Math.min(u, b.key + b.row), 'B'));
      A.val2.text(pa >= 1 ? 'done' : 'reading…'); B.val2.text(pr >= 1 ? 'done' : ps >= 1 ? 'reading chosen rows' : 'scanning keys');
    }
    function run() {
      if (timer) timer.stop();
      const b = bytes(L), max = Math.max(b.a, b.key + b.row), T = 5200;
      if (reduce) { frame(max); return; }
      timer = d3.timer(t => { const k = Math.min(1, t / T); frame(max * k); if (k >= 1) timer.stop(); });
    }
    $('#vs-run').onclick = run;
    $$('#view-vs [data-l]').forEach(x => { x.onclick = () => { setL(+x.dataset.l); setTimeout(run, 60); }; });

    // ---- cost charts
    const mg = { l: 64, r: 16, t: 16, b: 42 }, fl = chart('#vs-fl', 560, 330, mg), rd = chart('#vs-rd', 560, 330, mg);
    axisLabels(fl, 'context length L (tokens, log)', 'FLOPs, 24 attention layers (log)');
    axisLabels(rd, 'context length L (tokens, log)', 'cache bytes read (log)');
    const Lmin = 256, Ls = logspace(Lmin, C.maxPos, 60), tickL = [256, 2048, 16384, 131072, 1048576];
    function pair(ch, fo, fn, unit, c) {
      const { W, H, m, gx, gy, body } = ch, x = d3.scaleLog().domain([Lmin, C.maxPos]).range([m.l, W - m.r]);
      const y = d3.scaleLog().domain([Math.min(fo(Lmin), fn(Lmin)) * 0.5, fo(C.maxPos) * 2.5]).range([H - m.b, m.t]);
      gx.call(d3.axisBottom(x).tickValues(tickL).tickFormat(v => (v >= 1048576 ? '1M' : v >= 1024 ? v / 1024 + 'K' : v)));
      gy.call(d3.axisLeft(y).tickValues(logTicks(y.domain()[0], y.domain()[1])).tickFormat(v => F.si(v, unit === 'B' ? 'B' : '')));
      body.selectAll('*').remove();
      body.append('path').attr('d', d3.area().x(d => x(d)).y0(d => y(fn(d))).y1(d => y(fo(d)))(Ls.filter(d => d >= 2048))).style('fill', NEW).style('opacity', 0.1);
      pathLine(body, Ls.map(d => [x(d), y(fo(d))]), OLD); pathLine(body, Ls.map(d => [x(d), y(fn(d))]), NEW, { w: 3 });
      body.append('text').attr('x', x(150000)).attr('y', y(fo(150000)) - 12).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '12px').style('fill', OLD).text('Kimi K3');
      body.append('text').attr('x', W - m.r - 6).attr('y', y(fn(C.maxPos)) + 46).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '12px').style('fill', NEW).text('Kimi K3.1');
      vline(ch, x(2048), 'var(--ink)', 0.35);
      body.append('text').attr('x', x(2048) + 5).attr('y', H - m.b - 7).style('font-size', '10.5px').text('2,048: selection starts');
      const Lc = Math.max(Lmin, c.L);
      vline(ch, x(Lc), OLD, 0.5);
      [[fo, OLD], [fn, NEW]].forEach(d => body.append('circle').attr('cx', x(Lc)).attr('cy', y(d[0](Lc))).attr('r', 5).style('fill', d[1]));
      const r = fo(Lc) / fn(Lc), right = x(Lc) > W - 170;
      body.append('text').attr('x', x(Lc) + (right ? -10 : 10)).attr('y', m.t + 12).attr('text-anchor', right ? 'end' : 'start').attr('class', 'mono lbl').style('font-size', '12px').text('L = ' + F.int(c.L) + ': ' + (r >= 1 ? times(r) + ' less' : ((1 / r - 1) * 100).toFixed(0) + '% more'));
      hoverLog(ch, x, () => [['Kimi K3', fo, OLD, unit], ['Kimi K3.1', fn, NEW, unit]], 'L');
    }

    // ---- layer strip
    const strip = d3.select('#vs-strip'), SW = 900 / 47, st = { v: 'k31' };
    const cells = strip.append('g').selectAll('g').data(d3.range(C.layers)).join('g').attr('transform', i => 'translate(' + (i % 47) * SW + ',' + (4 + Math.floor(i / 47) * 44) + ')');
    cells.append('rect').attr('width', SW - 3).attr('height', 34).attr('rx', 4).style('stroke-width', 1.5);
    cells.append('text').attr('x', (SW - 3) / 2).attr('y', 21).attr('text-anchor', 'middle').style('font', '600 9.5px var(--mono)').style('pointer-events', 'none').text(i => i);
    cells.on('mousemove', (ev, i) => TT.show('<b>layer ' + i + '</b><br>' + (C.isMla(i) ? (st.v === 'k3' ? 'Gated MLA: reads every cached token' : 'Gated DSA: indexer + gated MLA on ≤ 2,048 tokens') : 'Kimi Delta Attention, the same in both') + '<br>' + (i ? 'latent MoE' : 'dense FFN') + ', the same in both', ev)).on('mouseleave', () => TT.hide());
    function stripDraw() {
      cells.select('rect').transition().duration(dur(500)).delay(i => (C.isMla(i) ? dur(i * 8) : 0))
        .style('fill', i => (C.isMla(i) ? (st.v === 'k3' ? OLD : NEW) : 'var(--mm-f)')).style('stroke', i => (C.isMla(i) ? (st.v === 'k3' ? OLD : NEW) : 'var(--mm-s)'));
      cells.select('text').style('fill', i => (C.isMla(i) ? '#fff' : 'var(--muted)'));
      $('#vs-stripkey').innerHTML = '<span><i style="background:var(--mm-f);border:1px solid var(--mm-s)"></i>Kimi Delta Attention: 69 layers, unchanged</span>' + (st.v === 'k3' ? '<span><i style="background:' + OLD + '"></i>Gated MLA, full attention: 24 layers</span>' : '<span><i style="background:' + NEW + '"></i>Gated DSA, sparse attention: 24 layers (3, 7, …, 91 and 92)</span>');
    }
    segInit('#vs-m', v => { st.v = v; stripDraw(); });

    // ---- table
    function tableDraw(f) {
      let h = '<tr><th></th><th>Kimi K3</th><th>Kimi K3.1 Pro</th><th>source</th></tr>', grp = '';
      ROWS.forEach(r => {
        if (r.length === 1) { grp = '<tr class="grp"><td colspan="4">' + r[0] + '</td></tr>'; return; }
        if (f === 'chg' && !r[4]) return;
        h += grp + '<tr class="' + (r[4] ? 'chg' : '') + '"><td>' + r[0] + '</td><td>' + r[1] + '</td><td>' + r[2] + '</td><td class="src">' + r[3] + '</td></tr>'; grp = '';
      });
      $('#vs-table').innerHTML = h;
    }
    segInit('#vs-f', tableDraw);

    // ---- weight drift
    const dr = d3.select('#vs-drift'), dl = 218, dx = d3.scaleLinear().domain([0, 0.12]).range([dl, 500]), dy = d3.scaleBand().domain(d3.range(DRIFT.length)).range([8, 384]).padding(0.28);
    [0, 0.03, 0.06, 0.09, 0.12].forEach(v => { dr.append('line').attr('x1', dx(v)).attr('x2', dx(v)).attr('y1', 6).attr('y2', 386).style('stroke', 'var(--line)'); dr.append('text').attr('x', dx(v)).attr('y', 402).attr('text-anchor', 'middle').style('font-size', '11px').text((v * 100).toFixed(0) + '%'); });
    const dg = dr.append('g').selectAll('g').data(DRIFT).join('g');
    dg.append('text').attr('x', dl - 8).attr('y', (d, i) => dy(i) + dy.bandwidth() / 2 + 4).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '11.5px').text(d => d[0]);
    const dbar = dg.append('rect').attr('x', dl).attr('y', (d, i) => dy(i)).attr('height', dy.bandwidth()).attr('rx', 3).attr('width', 0).style('fill', NEW).style('opacity', 0.85);
    dg.append('text').attr('x', d => dx(d[1]) + 6).attr('y', (d, i) => dy(i) + dy.bandwidth() / 2 + 4).attr('class', 'mono').style('font-size', '11px').text(d => (d[1] === 0 ? 'identical' : (d[1] * 100).toFixed(d[1] < 0.01 ? 2 : 1) + '%'));

    // ---- benchmarks
    const be = d3.select('#vs-bench'), bl = 182, bx = d3.scaleLinear().domain([40, 100]).range([bl, 536]), byy = d3.scaleBand().domain(d3.range(BENCH.length)).range([26, 384]).padding(0.2);
    [40, 60, 80, 100].forEach(v => { be.append('line').attr('x1', bx(v)).attr('x2', bx(v)).attr('y1', 24).attr('y2', 386).style('stroke', 'var(--line)'); be.append('text').attr('x', bx(v)).attr('y', 402).attr('text-anchor', 'middle').style('font-size', '11px').text(v + '%'); });
    [['Kimi K3', OLD, bl], ['Kimi K3.1', NEW, bl + 86]].forEach(d => { be.append('circle').attr('cx', d[2] + 5).attr('cy', 10).attr('r', 5).style('fill', d[1]); be.append('text').attr('x', d[2] + 15).attr('y', 14).attr('class', 'lbl').style('font-size', '11.5px').text(d[0]); });
    const bg = be.append('g').selectAll('g').data(BENCH).join('g').attr('transform', (d, i) => 'translate(0,' + (byy(i) + byy.bandwidth() / 2) + ')');
    bg.append('text').attr('x', bl - 8).attr('y', 4).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '11.5px').text(d => d[0]);
    const bline = bg.append('line').attr('x1', d => bx(d[1])).attr('x2', d => bx(d[1])).style('stroke', NEW).style('stroke-width', 3).style('opacity', 0.45);
    bg.append('circle').attr('cx', d => bx(d[1])).attr('r', 5).style('fill', OLD);
    const bdot = bg.append('circle').attr('cx', d => bx(d[1])).attr('r', 5.5).style('fill', NEW);
    bg.append('rect').attr('x', bl).attr('y', -13).attr('width', 360).attr('height', 26).style('fill', 'transparent')
      .on('mousemove', (ev, d) => TT.show('<b>' + d[0] + '</b><br>Kimi K3 ' + d[1].toFixed(1) + '%<br>Kimi K3.1 ' + d[2].toFixed(1) + '%<br>+' + (d[2] - d[1]).toFixed(1) + ' points', ev)).on('mouseleave', () => TT.hide());

    const m1 = C.maxPos;
    $('#vs-stats').innerHTML = tile('24 of 93', 'layers with a new attention', 'full attention became sparse attention') +
      tile(times(coreOld(m1) / coreNew(m1)), 'less attention work at 1M tokens', F.si(coreOld(m1), 'FLOP') + ' → ' + F.si(coreNew(m1), 'FLOP') + ' per new token (estimate)') +
      tile(times(M.readK3(1, m1) / M.readK31(1, m1)), 'less cache read at 1M tokens', F.si(M.readK3(1, m1), 'B') + ' → ' + F.si(M.readK31(1, m1), 'B') + ' per new token (estimate)') +
      tile('+0.006%', 'parameters', F.int(P.total - base.total) + ' more, all in the 24 indexers') + tile('−33%', 'API price', '$3 / $15 → $2 / $10 per million tokens in / out');
    stripDraw(); tableDraw('all'); frame(0);
    let entered = false;
    return {
      update(c) {
        L = Math.max(1, c.L); const b = bytes(L), r = b.a / (b.key + b.row);
        $('#vs-l').textContent = 'L = ' + F.int(L);
        B.s.text('scans all index keys, 256 bytes each (thin line), then reads the ' + F.int(Math.min(L, 2048)) + ' chosen rows');
        $('#vs-racetext').innerHTML = 'At L = ' + F.int(L) + ' one K3 layer reads <b>' + F.si(b.a, 'B') + '</b>. One K3.1 layer reads ' + F.si(b.key, 'B') + ' of index keys plus ' + F.si(b.row, 'B') + ' of chosen rows, <b>' + F.si(b.key + b.row, 'B') + '</b> in all: ' + (r >= 1 ? '<b>' + times(r) + ' less</b>.' : '<b>' + ((1 / r - 1) * 100).toFixed(0) + '% more</b>, because at this length every token is still chosen.');
        if (timer) timer.stop(); frame(Math.max(b.a, b.key + b.row));
        pair(fl, coreOld, coreNew, 'FLOP', c); pair(rd, x => M.readK3(1, x), x => M.readK31(1, x), 'B', c);
      },
      enter() {
        if (entered) return; entered = true;
        dbar.transition().duration(dur(900)).delay((d, i) => dur(i * 50)).attr('width', d => dx(d[1]) - dl);
        bline.transition().duration(dur(900)).delay((d, i) => dur(i * 60)).attr('x2', d => bx(d[2]));
        bdot.transition().duration(dur(900)).delay((d, i) => dur(i * 60)).attr('cx', d => bx(d[2]));
        setTimeout(run, 400);
      },
    };
  }

  // ===================================================================== sparse attention lab
  function buildSparse(root) {
    const perI = C.idxHeads * C.idxDim, perA = C.heads * (C.cacheVals + C.kvRank);     // 4,096 and 104,448 multiply-adds per token
    root.innerHTML = `<div class="lab">
      <h1>Sparse attention lab</h1>
      <p class="lede">The one new mechanism in Kimi K3.1. Looking closely at a million tokens for every new word is expensive, and most of them do not matter for that word. So each attention layer first takes a quick look at all of them with a small network, the indexer, and then a close look at the 2,048 that scored best.</p>
      <div class="card">
        <div class="card-h">
          <div><h2>Score everything, attend to a few</h2><p class="sub">One query, the newest token at the right, and 120 earlier tokens. Top: the indexer’s score for each. Bottom: the attention each token would get if all were read (grey) and what it gets after the selection (orange). Here k is small so you can see it; the model keeps 2,048. The scores are simulated.</p></div>
          <div class="btns"><button class="btn" id="sp-new">New query</button><button class="btn" id="sp-prev" aria-label="Previous step">◀</button><button class="btn primary" id="sp-play">▶ Play</button><button class="btn" id="sp-next" aria-label="Next step">▶|</button></div>
        </div>
        <div class="narr" id="sp-narr"></div>
        <svg class="chart" id="sp-svg" viewBox="0 0 900 360"></svg>
        <div class="inline-ctl">
          <label>tokens kept k <input type="range" id="sp-k" min="2" max="60" value="16"></label><span class="pill" id="sp-kv"></span>
          <label>how well the indexer agrees with the attention <input type="range" id="sp-q" min="30" max="100" value="95"></label><span class="pill" id="sp-qv"></span>
        </div>
        <div class="stats" id="sp-stats"></div>
      </div>
      <div class="card">
        <h2>Why the quick look is cheap</h2>
        <p class="sub">Work and memory per cached token, for one new token in one layer. The indexer has 32 heads of 128 dims and one key per token; the attention has 96 heads that each compare 576 values and then mix 512 more.</p>
        <svg class="chart" id="sp-cmp" viewBox="0 0 900 150"></svg>
      </div>
      <div class="card">
        <h2>One layer at the toolbar’s context length</h2>
        <p class="sub">Arithmetic for one generated token in one Gated DSA layer, split into its two stages, next to what Kimi K3’s full attention needs in the same layer.</p>
        <svg class="chart" id="sp-one" viewBox="0 0 900 170"></svg>
        <p class="small" id="sp-onetext"></p>
      </div>
      <div class="card"><h2>How K3.1’s version differs from others</h2>
        <ul>
          <li><b>No positions.</b> DeepSeek’s and GLM’s indexers rotate part of the index key with RoPE, which lets them favour recent tokens directly. K3.1 has no positional encoding, so its indexer can only use what the KDA layers wrote into each token.</li>
          <li><b>Every attention layer chooses for itself.</b> GLM-5.3 runs its indexer in 21 of 78 layers and reuses the choice in the rest. K3.1 has only 24 attention layers and runs one indexer in each.</li>
          <li><b>It covers a quarter of the layers.</b> The other 69 are linear attention with a fixed-size memory and need no selection at all.</li>
        </ul>
        <p class="small"><a href="../glm-5.3/#tab=sparse">See the same idea in GLM-5.3, with index sharing across layers →</a></p></div>
    </div>`;
    const N = 120, st = { seed: 3, k: 16, q: 0.95, stage: 0, playing: false, timer: null };
    function simulate() {
      const r = M.mulberry32(900 + st.seed * 97), a = new Float64Array(N), z = new Float64Array(N);
      for (let t = 0; t < N; t++) { a[t] = 1.1 * M.gauss(r) + 2.6 * Math.exp(-(N - 1 - t) / 7); z[t] = M.gauss(r); }
      for (let j = 0; j < 6; j++) a[Math.floor(r() * (N - 10))] += 3.2 + r();
      const mu = d3.mean(a), sd = d3.deviation(a), idx = new Float64Array(N);
      for (let t = 0; t < N; t++) idx[t] = Math.max(0, 1.2 + st.q * (a[t] - mu) / sd + Math.sqrt(1 - st.q * st.q) * z[t]);
      const mx = d3.max(a), p = Array.from(a, v => Math.exp(v - mx)), ps = d3.sum(p);
      st.p = p.map(v => v / ps); st.idx = idx; select();
    }
    function select() {
      const order = d3.range(N).sort((x, y) => st.idx[y] - st.idx[x]);
      st.sel = new Set(order.slice(0, st.k)); st.thr = st.idx[order[st.k - 1]];
      st.mass = d3.sum(Array.from(st.sel), t => st.p[t]); st.ps = st.p.map((v, t) => (st.sel.has(t) ? v / st.mass : 0));
    }
    const svg = d3.select('#sp-svg'), X0 = 30, BW = 6.6, top0 = 30, hI = 110, top1 = 200, hP = 120, xOf = t => X0 + t * (BW + 0.4);
    const yI = d3.scaleLinear().range([top0 + hI, top0]), yP = d3.scaleLinear().range([top1 + hP, top1]);
    svg.append('text').attr('x', X0).attr('y', 18).attr('class', 'lbl').text('indexer score · ' + F.int(perI) + ' multiply-adds per token');
    svg.append('text').attr('x', X0).attr('y', top1 - 12).attr('class', 'lbl').text('attention weight · ' + F.int(perA) + ' multiply-adds per token');
    svg.append('text').attr('x', X0).attr('y', 352).text('earlier tokens, oldest → newest');
    svg.append('circle').attr('cx', xOf(N) + 8).attr('cy', top1 + hP - 14).attr('r', 6).style('fill', NEW);
    svg.append('text').attr('x', xOf(N) + 2).attr('y', top1 + hP + 6).attr('class', 'lbl').style('fill', NEW).style('font-size', '12px').text('query');
    const mk = f => svg.append('g').selectAll('rect').data(d3.range(N)).join('rect').attr('rx', 1.5).attr('height', 0).call(f);
    const bI = mk(s => s.attr('x', xOf).attr('width', BW).attr('y', top0 + hI)), bD = mk(s => s.attr('x', xOf).attr('width', BW).attr('y', top1 + hP).style('fill', 'var(--faint)').style('opacity', 0.55));
    const bS = mk(s => s.attr('x', t => xOf(t) + 1.3).attr('width', BW - 2.6).attr('y', top1 + hP).style('fill', NEW));
    const thr = svg.append('line').attr('x1', X0).attr('x2', xOf(N)).style('stroke', 'var(--ink)').style('stroke-dasharray', '5 4').style('opacity', 0);
    const thrL = svg.append('text').attr('x', xOf(N) + 2).attr('class', 'lbl').style('font-size', '11px').style('opacity', 0);
    svg.append('g').selectAll('rect').data(d3.range(N)).join('rect').attr('x', xOf).attr('width', BW + 0.4).attr('y', top0).attr('height', top1 + hP - top0).style('fill', 'transparent')
      .on('mousemove', (ev, t) => TT.show('<b>' + (N - t) + ' tokens back</b><br>index score ' + st.idx[t].toFixed(2) + (st.sel.has(t) ? ' · <b style="color:' + NEW + '">chosen</b>' : ' · dropped') + '<br>if all were read ' + (st.p[t] * 100).toFixed(2) + '%<br>after selection ' + (st.ps[t] * 100).toFixed(2) + '%', ev)).on('mouseleave', () => TT.hide());
    const TOTAL = 3;
    function render(anim) {
      const t = d3.transition().duration(anim ? dur(650) : 0), sg = st.stage;
      yI.domain([0, d3.max(st.idx) * 1.05]); yP.domain([0, Math.max(d3.max(st.p), d3.max(st.ps)) * 1.05]);
      bI.transition(t).attr('y', i => yI(st.idx[i])).attr('height', i => yI(0) - yI(st.idx[i])).style('fill', i => (sg >= 1 && st.sel.has(i) ? NEW : 'var(--gemm-s)')).style('opacity', i => (sg >= 1 && !st.sel.has(i) ? 0.3 : 0.9));
      thr.transition(t).attr('y1', yI(st.thr)).attr('y2', yI(st.thr)).style('opacity', sg >= 1 ? 0.7 : 0);
      thrL.transition(t).attr('y', yI(st.thr) + 4).style('opacity', sg >= 1 ? 1 : 0).text('top ' + st.k);
      bD.transition(t).attr('y', i => (sg >= 2 ? yP(st.p[i]) : yP(0))).attr('height', i => (sg >= 2 ? yP(0) - yP(st.p[i]) : 0));
      bS.transition(t).attr('y', i => (sg >= 2 ? yP(st.ps[i]) : yP(0))).attr('height', i => (sg >= 2 ? yP(0) - yP(st.ps[i]) : 0));
      $('#sp-narr').innerHTML = '<b class="stepn">' + (sg + 1) + ' / ' + TOTAL + '</b>' + [
        '<b>Score.</b> The indexer gives each of the 120 earlier tokens one number: 32 small dot products between the query and that token’s 128-dim index key, negative ones set to zero, added up with a weight per head.',
        '<b>Choose.</b> The ' + st.k + ' highest scores are kept (orange), the other ' + (N - st.k) + ' tokens are dropped for this query. Only their positions are passed on; the scores are thrown away.',
        '<b>Attend.</b> K3’s attention, ' + (perA / perI).toFixed(0) + ' times more expensive per token, runs on the chosen tokens only. They held ' + (st.mass * 100).toFixed(1) + '% of the attention the model would have spread over all 120 (grey). That share is scaled up to 100% (orange).'][sg];
      const full = N * perA, sp = N * perI + st.k * perA;
      $('#sp-stats').innerHTML = tile((st.mass * 100).toFixed(1) + '%', 'of the attention kept', 'share of full attention that fell on chosen tokens') + tile(st.k + ' of ' + N, 'tokens read closely', 'the model: 2,048 of up to 1,048,576') +
        tile(times(full / sp), 'less work in this toy', 'scoring 120 tokens and attending to ' + st.k + ', against attending to 120') + tile(((1 - st.q) * 100).toFixed(0) + '%', 'disagreement', 'at 0% the indexer ranks tokens as the attention would');
    }
    function go(sg, anim) { st.stage = Math.max(0, Math.min(TOTAL - 1, sg)); render(anim !== false); }
    function pause() { st.playing = false; clearTimeout(st.timer); $('#sp-play').textContent = '▶ Play'; }
    function play() {
      st.playing = true; $('#sp-play').textContent = '❚❚ Pause'; if (st.stage >= TOTAL - 1) go(0);
      const tick = () => { if (!st.playing) return; if (st.stage >= TOTAL - 1) { pause(); return; } go(st.stage + 1); st.timer = setTimeout(tick, 3000); };
      st.timer = setTimeout(tick, 2200);
    }
    $('#sp-play').onclick = () => (st.playing ? pause() : play());
    $('#sp-next').onclick = () => { pause(); go(st.stage + 1); };
    $('#sp-prev').onclick = () => { pause(); go(st.stage - 1); };
    $('#sp-new').onclick = () => { pause(); st.seed++; simulate(); go(0); play(); };
    const labels = () => { $('#sp-kv').textContent = 'k = ' + st.k; $('#sp-qv').textContent = 'correlation ' + st.q.toFixed(2); };
    $('#sp-k').oninput = e => { pause(); st.k = +e.target.value; labels(); select(); if (st.stage < 1) st.stage = 1; render(true); };
    $('#sp-q').oninput = e => { pause(); st.q = +e.target.value / 100; labels(); simulate(); if (st.stage < 2) st.stage = 2; render(true); };
    labels(); simulate(); go(0, false);

    // per-token comparison
    const cm = d3.select('#sp-cmp'), CX = 250, CWd = 480;
    [['multiply-adds per token', perI, perA, v => F.int(v)], ['bytes read per token', C.idxBytesTokLayer, C.kvBytesTokLayer, v => F.int(v) + ' B']].forEach((r, k) => {
      const y = 16 + k * 70, w = d3.scaleLinear().domain([0, r[2]]).range([0, CWd]);
      cm.append('text').attr('x', CX - 118).attr('y', y + 24).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '12px').text(r[0]);
      [['indexer', r[1], 'var(--route-s)'], ['attention', r[2], 'var(--mm-s)']].forEach((d, j) => {
        cm.append('text').attr('x', CX - 10).attr('y', y + 13 + j * 22).attr('text-anchor', 'end').style('font-size', '11.5px').text(d[0]);
        cm.append('rect').attr('x', CX).attr('y', y + 2 + j * 22).attr('height', 15).attr('rx', 3).attr('width', w(d[1])).style('fill', d[2]);
        cm.append('text').attr('x', CX + w(d[1]) + 8).attr('y', y + 14 + j * 22).attr('class', 'mono').style('font-size', '11.5px').text(d[3] || r[3](d[1]) + (j ? '  (' + times(r[2] / r[1]) + ')' : ''));
      });
    });
    // one layer, two stages
    const one = d3.select('#sp-one'), OX = 150, OW = 560;
    ['Kimi K3', 'Kimi K3.1'].forEach((t, i) => one.append('text').attr('x', OX - 12).attr('y', 44 + i * 60).attr('text-anchor', 'end').attr('class', 'lbl').style('font-size', '12.5px').text(t));
    const parts = [['full attention', 0, 'var(--mm-s)'], ['indexer', 1, 'var(--route-s)'], ['attention on chosen tokens', 1, 'var(--mm-s)']];
    const rs = one.selectAll('rect.p').data(parts).join('rect').attr('class', 'p').attr('y', d => 26 + d[1] * 60).attr('height', 28).attr('rx', 3).style('fill', d => d[2]).attr('x', OX).attr('width', 0);
    const rt = [0, 1].map(i => one.append('text').attr('y', 45 + i * 60).attr('class', 'mono').style('font-size', '12px'));
    [['indexer', 'var(--route-s)'], ['attention', 'var(--mm-s)']].forEach((d, i) => { one.append('rect').attr('x', OX + i * 110).attr('y', 140).attr('width', 12).attr('height', 12).attr('rx', 3).style('fill', d[1]); one.append('text').attr('x', OX + 18 + i * 110).attr('y', 150).style('font-size', '11.5px').text(d[0]); });
    let entered = false;
    return {
      update(c) {
        const Lx = Math.max(1, c.L), cc = ctxOf(1, 1, Lx), i = G.cost.isc(cc).flops + G.cost.itop(cc).flops, a = G.coreFlops('dsa', cc) - i, o = coreOld(Lx) / C.mlaLayers, v = [o, i, a];
        const w = d3.scaleLinear().domain([0, Math.max(o, i + a)]).range([0, OW]);
        rs.transition().duration(dur(600)).attr('x', (d, k) => OX + (k === 2 ? w(i) : 0)).attr('width', (d, k) => Math.max(1.5, w(v[k])));
        rt[0].attr('x', OX + w(o) + 10).text(F.si(o, 'FLOP')); rt[1].attr('x', OX + w(i + a) + 10).text(F.si(i + a, 'FLOP'));
        $('#sp-onetext').innerHTML = 'At L = ' + F.int(Lx) + ' the indexer costs ' + F.si(i, 'FLOP') + ' and the attention on ' + F.int(Math.min(Lx, C.idxTopk)) + ' tokens ' + F.si(a, 'FLOP') + '. ' +
          (Lx <= C.idxTopk ? 'Nothing is dropped at this length, so the indexer is pure overhead. Move the context slider past 2,048 to see the saving.' : 'Together that is <b>' + times(o / (i + a)) + ' less</b> than full attention. ' + (i > a ? 'The scan is now the larger part: it is the only cost that keeps growing.' : 'The attention stays at this size however long the context gets; the scan keeps growing.'));
      },
      enter() { if (!entered) { entered = true; play(); } },
    };
  }

  LABS.vs = lazy('vs', buildVs);
  LABS.sparse = lazy('sparse', buildSparse);
})();
