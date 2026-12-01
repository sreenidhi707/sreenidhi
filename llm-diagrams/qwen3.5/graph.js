/* Qwen3.5-397B-A17B inference explorer: diagram views (nodes, edges, groups), block descriptions, costs, walkthroughs.
   Coordinates are canvas pixels; node x/y are top-left corners. Labels may contain {{shape}} templates.
   Nodes with v: 'decode' or v: 'prefill' are dimmed in the other phase. */
(function () {
  'use strict';
  const M = window.QW35, C = M.C, P = M.P, K = M.cost, F = M.fmt;

  const lbl = (t, ...m) => '<div class="t">' + t + '</div>' + m.map(x => '<div class="m">' + x + '</div>').join('');
  const N = (id, cx, y, w, h, cat, label, o) => Object.assign({ id, x: cx - w / 2, y, w, h, cat, label }, o || {});
  const NX = (id, x, y, w, h, cat, label, o) => Object.assign({ id, x, y, w, h, cat, label }, o || {});
  const G = (id, x, y, w, h, title, o) => Object.assign({ id, x, y, w, h, title, group: true }, o || {});
  const E = (from, to, label, o) => Object.assign({ from, to, label: label || '' }, o || {});
  const pm = x => F.si(x, '', 3).trim().replace(' G', 'B').replace(' M', 'M').replace(' k', 'k');

  // =====================================================================================
  // Shared residual skeleton
  // =====================================================================================
  function skeleton(yPlus, mixerOut, mixerLabel) {
    const yDot2 = yPlus + 80, yN2 = yPlus + 110;
    return {
      nodes: [
        N('xin', 825, 96, 560, 34, 'io', 'x<sub>in</sub> {{B,S,4096}} bf16 · residual stream entering layer i'),
        N('dot1', 825, 148, 10, 10, 'dot', ''),
        N('n1', 825, 172, 380, 48, 'op', lbl('RMSNorm · input_layernorm', '(1 + γ) form · γ [4096] · ε = 1e-6')),
        N('plus1', 825, yPlus, 36, 36, 'plus', '+'),
        N('dot2', 825, yDot2, 10, 10, 'dot', ''),
        N('n2', 825, yN2, 380, 48, 'op', lbl('RMSNorm · post_attention_layernorm', '(1 + γ) form · γ [4096] · ε = 1e-6')),
      ],
      groups: [],
      edges: [
        E('xin', 'dot1', '', { noArrow: true }),
        E('dot1', 'n1'),
        E(mixerOut, 'plus1', mixerLabel + ' {{B,S,4096}}', { lp: [825, yPlus - 23] }),
        E('dot1', 'plus1', 'residual x<sub>in</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, 153], [90, yPlus + 18]], lp: [90, (yPlus + 153) / 2] }),
        E('plus1', 'dot2', 'x<sub>mid</sub> {{B,S,4096}}', { noArrow: true, lp: [918, yPlus + 58] }),
        E('dot2', 'n2'),
      ],
    };
  }

  // =====================================================================================
  // Gated full attention (layers 3, 7, ..., 59)
  // =====================================================================================
  function fullPart() {
    const nodes = [
      // query + gate path
      N('wq', 510, 300, 340, 70, 'gemm', lbl('W<sub>Q</sub> · query + output-gate projection', 'W [16384 × 4096] bf16', '67.1M params')),
      N('qsp', 510, 405, 340, 40, 'op', lbl('view [B, S, 32, 512] → chunk 256 | 256')),
      N('gt', 345, 485, 210, 46, 'op', lbl('gate logits', 'reshape → {{B,S,8192}}')),
      N('qn', 630, 485, 250, 46, 'op', lbl('RMSNorm · q_norm', 'γ [256], on each head')),
      N('qrope', 630, 565, 250, 58, 'op', lbl('RoPE on dims 0–63 of q', '32 pairs · θ = 10<sup>7</sup> · 192 dims untouched')),
      // key path
      N('wk', 1010, 300, 300, 70, 'gemm', lbl('W<sub>K</sub> · key projection', 'W [512 × 4096] bf16', '2.1M params')),
      N('kn', 1010, 405, 250, 46, 'op', lbl('view [B, S, 2, 256] · RMSNorm k_norm', 'γ [256]')),
      N('krope', 1010, 485, 250, 48, 'op', lbl('RoPE on dims 0–63 of k', 'rotated once, before caching')),
      N('kc', 1010, 565, 250, 78, 'mem', lbl('K cache', '{{B,2,L,256}} bf16', 'append S rows each step')),
      // value path
      N('wv', 1340, 300, 300, 70, 'gemm', lbl('W<sub>V</sub> · value projection', 'W [512 × 4096] bf16', '2.1M params')),
      N('vv', 1340, 405, 250, 40, 'op', lbl('view → {{B,S,2,256}}')),
      N('vc', 1340, 565, 250, 78, 'mem', lbl('V cache', '{{B,2,L,256}} bf16', 'append S rows each step')),
      // attention core
      NX('sc', 375, 700, 900, 62, 'mm', lbl('scores = q · K<sup>T</sup> &nbsp;(each KV head serves 16 query heads)',
        '{{B,S,32,256}} · {{B,2,L,256}}<sup>T</sup> → {{B,S,32,L}}')),
      N('scale', 825, 800, 660, 46, 'op', lbl('× 256<sup>−½</sup> = 1/16 &nbsp;+&nbsp; causal mask (prefill)')),
      N('smax', 825, 880, 330, 40, 'op', lbl('softmax over L (fp32) → P')),
      N('pv', 825, 955, 460, 58, 'mm', lbl('o = P · V', '{{B,S,32,L}} · {{B,2,L,256}} → {{B,S,32,256}}')),
      N('flat', 825, 1050, 300, 40, 'op', lbl('flatten heads → {{B,S,8192}}')),
      N('gmul', 825, 1125, 660, 58, 'op', lbl('output gate: o ⊙ σ(gate)', 'elementwise on {{B,S,8192}}')),
      N('wo', 825, 1220, 340, 70, 'gemm', lbl('W<sub>O</sub> · output projection', 'W [4096 × 8192] bf16', '33.6M params')),
      NX('fnote1', 1540, 300, 350, 150, 'note', 'Grouped-query attention 32 : 2. Thirty-two query heads share two key/value heads, so the cache keeps 2 × 256 keys and 2 × 256 values per token: 1,024 values instead of 16,384 for full multi-head attention. Only 15 of the 60 layers have this block at all.'),
      NX('fnote_dec', 1540, 700, 350, 100, 'note', '<b>Decode.</b> S = 1: one query row per head reads all L cached rows. No mask is needed, the newest token may see everything. Cost grows linearly with L.', { v: 'decode' }),
      NX('fnote_pre', 1540, 810, 350, 100, 'note', '<b>Prefill.</b> S = L: every prompt token is a query. The causal mask keeps token s from seeing keys t &gt; s, so half of the S × L square is computed.', { v: 'prefill' }),
    ];
    const groups = [
      G('g_attn', 200, 250, 1720, 1080, 'Gated attention · 32 query heads, 2 KV heads (GQA), head dim 256 · QK-norm · partial RoPE · sigmoid output gate'),
    ];
    const edges = [
      E('n1', 'wq', 'h {{B,S,4096}}', { pts: [[825, 236], [510, 236]], lp: [655, 236] }),
      E('n1', 'wk', '', { pts: [[825, 236], [1010, 236]] }),
      E('n1', 'wv', 'h {{B,S,4096}}', { pts: [[825, 236], [1340, 236]], lp: [1180, 236] }),
      E('wq', 'qsp', '{{B,S,16384}}'),
      E('qsp', 'gt', 'gate {{B,S,32,256}}', { fa: 380, ta: 380, lp: [330, 463] }),
      E('qsp', 'qn', 'q {{B,S,32,256}}', { fa: 640, ta: 640, lp: [700, 463] }),
      E('qn', 'qrope', ''),
      E('wk', 'kn', '{{B,S,512}}'),
      E('kn', 'krope', ''),
      E('krope', 'kc', 'write {{B,2,S,256}}'),
      E('wv', 'vv', '{{B,S,512}}'),
      E('vv', 'vc', 'write {{B,2,S,256}}', { lp: [1340, 505] }),
      E('qrope', 'sc', 'q {{B,S,32,256}}', { ta: 630 }),
      E('kc', 'sc', 'read K {{B,2,L,256}}', { ta: 1010 }),
      E('sc', 'scale', '{{B,S,32,L}}', { fa: 825 }),
      E('scale', 'smax', ''),
      E('smax', 'pv', 'P {{B,S,32,L}}'),
      E('vc', 'pv', 'read V {{B,2,L,256}}', { f: [0.5, 1], t: [1, 0.5], lp: [1235, 984] }),
      E('pv', 'flat', 'o {{B,S,32,256}}'),
      E('flat', 'gmul', '{{B,S,8192}}'),
      E('gt', 'gmul', 'gate {{B,S,8192}}', { f: [0.2, 1], t: [0, 0.5], pts: [[282, 600]], lp: [282, 860] }),
      E('gmul', 'wo', '{{B,S,8192}}'),
    ];
    return { nodes, groups, edges };
  }

  // =====================================================================================
  // Gated DeltaNet (layers 0, 1, 2, 4, 5, 6, ...)
  // =====================================================================================
  function linearPart() {
    const nodes = [
      N('wqkv', 600, 300, 360, 70, 'gemm', lbl('in_proj_qkv · q ∥ k ∥ v in one GEMM', 'W [12288 × 4096] bf16', '50.3M params')),
      N('wb', 960, 300, 220, 70, 'gemm', lbl('in_proj_b · write gate', 'W [64 × 4096] bf16')),
      N('wa', 1210, 300, 220, 70, 'gemm', lbl('in_proj_a · decay gate', 'W [64 × 4096] bf16')),
      N('wz', 1560, 300, 300, 70, 'gemm', lbl('in_proj_z · output gate', 'W [8192 × 4096] bf16', '33.6M params')),
      NX('cst', 220, 410, 170, 70, 'mem', lbl('conv state', '{{B,12288,4}}', 'last positions')),
      N('conv', 600, 410, 360, 70, 'g16', lbl('causal depthwise Conv1d · kernel 4', 'weight [12288 × 1 × 4] bf16 · groups = 12288', 'each channel mixes its own last 4 positions')),
      N('silu', 600, 515, 260, 40, 'op', lbl('SiLU')),
      N('split', 600, 590, 440, 40, 'op', lbl('split 2048 | 2048 | 8192 → per-head views')),
      N('ql2', 380, 680, 240, 58, 'op', lbl('q: L2-normalize, × 128<sup>−½</sup>', '{{B,S,16,128}} → repeat ×4 → 64 heads')),
      N('kl2', 650, 680, 240, 58, 'op', lbl('k: L2-normalize', '{{B,S,16,128}} → repeat ×4 → 64 heads')),
      N('beta', 960, 410, 220, 46, 'op', lbl('β = σ(b)', 'write strength, per head')),
      N('alpha', 1210, 410, 220, 58, 'op', lbl('α = exp(−e<sup>A_log</sup> · softplus(a + dt_bias))', 'decay in (0, 1), per head')),
      NX('kern', 250, 805, 1010, 46, 'op', lbl('gated delta rule kernel · everything cast to fp32 · 64 independent heads', 'q, k, v {{B,S,64,128}} · β, α {{B,S,64}}')),
      N('d1', 825, 895, 560, 52, 'mm', lbl('1 · decay &nbsp; S ← α<sub>t</sub> · S', 'the whole 128 × 128 memory fades a little')),
      N('d2', 825, 977, 560, 52, 'mm', lbl('2 · recall &nbsp; v̂ = S<sup>T</sup> k<sub>t</sub>', 'what the memory already returns for this key → {{B,64,128}}')),
      N('d3', 825, 1059, 560, 52, 'op', lbl('3 · error &nbsp; δ = β<sub>t</sub> · (v<sub>t</sub> − v̂)', 'the part of the new value the memory did not predict')),
      N('d4', 825, 1141, 560, 52, 'mm', lbl('4 · write &nbsp; S ← S + k<sub>t</sub> ⊗ δ', 'rank-1 update: one outer product per head')),
      N('d5', 825, 1223, 560, 52, 'mm', lbl('5 · read &nbsp; o<sub>t</sub> = S<sup>T</sup> q<sub>t</sub>', 'query the updated memory → {{B,S,64,128}}')),
      NX('st', 260, 960, 240, 170, 'mem', lbl('recurrent state S', '{{B,64,128,128}} fp32', '1,048,576 values', '4.19 MB per sequence', 'fixed size: no L dimension')),
      NX('lnote_dec', 1122, 890, 205, 150, 'note', '<b>Decode.</b> Exactly these five steps, once per new token. The state is read, updated in place and written back. Nothing depends on the context length.', { v: 'decode' }),
      NX('lnote_pre', 1122, 1050, 205, 230, 'note', '<b>Prefill.</b> The same recurrence is evaluated 64 tokens at a time: inside a chunk all tokens are processed in parallel with matrix products and one triangular solve; the state is carried from chunk to chunk.', { v: 'prefill' }),
      N('gn', 825, 1350, 560, 70, 'op', lbl('gated RMSNorm, per head', 'o / rms(o) ⊙ γ ⊙ SiLU(z) · γ [128] fp32', '→ {{B,S,64,128}}')),
      N('lflat', 825, 1460, 300, 40, 'op', lbl('flatten heads → {{B,S,8192}}')),
      N('lout', 825, 1535, 340, 70, 'gemm', lbl('out_proj · output projection', 'W [4096 × 8192] bf16', '33.6M params')),
      NX('lnote1', 1622, 470, 280, 170, 'note', '<b>No position encoding here.</b> A DeltaNet layer never sees RoPE. Order comes from the recurrence itself (tokens are written one after another, older writes decay) and from the short causal convolution.'),
      NX('lnote2', 1622, 660, 280, 190, 'note', '<b>Why this is called linear attention.</b> The layer never compares a query with every past key. It compares the query with a fixed-size summary S of all past (key, value) pairs, so the work per token is constant instead of growing with L.'),
    ];
    const groups = [
      G('g_gdn', 200, 250, 1720, 1390, 'Gated DeltaNet (linear attention) · 16 q/k heads × 128, 64 value heads × 128 · state instead of a KV cache'),
      G('g_rule', 230, 760, 1110, 540, 'Gated delta rule · one 128 × 128 fast-weight memory per head, 64 heads, fp32', { dashed: true }),
    ];
    const edges = [
      E('n1', 'wqkv', 'h {{B,S,4096}}', { pts: [[825, 236], [600, 236]], lp: [700, 236] }),
      E('n1', 'wb', '', { pts: [[825, 236], [960, 236]] }),
      E('n1', 'wa', '', { pts: [[825, 236], [1210, 236]] }),
      E('n1', 'wz', 'h {{B,S,4096}}', { pts: [[825, 236], [1560, 236]], lp: [1400, 236] }),
      E('wqkv', 'conv', '{{B,S,12288}}'),
      E('cst', 'conv', '', { cls: 'dash bi', f: [1, 0.5], t: [0, 0.5] }),
      E('conv', 'silu', ''),
      E('silu', 'split', '{{B,S,12288}}'),
      E('split', 'ql2', 'q', { fa: 420, ta: 420 }),
      E('split', 'kl2', 'k', { fa: 650, ta: 650 }),
      E('split', 'kern', 'v {{B,S,64,128}}', { fa: 800, ta: 800, lp: [868, 705] }),
      E('wb', 'beta', 'b {{B,S,64}}'),
      E('wa', 'alpha', 'a {{B,S,64}}'),
      E('beta', 'kern', 'β {{B,S,64}}', { ta: 960, lp: [960, 620] }),
      E('alpha', 'kern', 'α {{B,S,64}}', { ta: 1210, lp: [1210, 620] }),
      E('ql2', 'kern', '', { ta: 380 }),
      E('kl2', 'kern', '', { ta: 650 }),
      E('kern', 'd1', '', { fa: 825 }),
      E('d1', 'd2', ''), E('d2', 'd3', 'v̂'), E('d3', 'd4', 'δ {{B,64,128}}'), E('d4', 'd5', ''),
      E('st', 'd1', 'S<sub>t−1</sub>', { cls: 'dash', f: [0.5, 0], t: [0, 0.5], lp: [440, 921] }),
      E('d4', 'st', 'S<sub>t</sub>', { cls: 'dash', f: [0, 0.5], t: [1, 0.8] }),
      E('d5', 'gn', 'o {{B,S,64,128}}'),
      E('wz', 'gn', 'z {{B,S,8192}}', { f: [0.5, 1], t: [1, 0.5], lp: [1560, 900] }),
      E('gn', 'lflat', ''),
      E('lflat', 'lout', '{{B,S,8192}}'),
    ];
    return { nodes, groups, edges };
  }

  // =====================================================================================
  // MoE FFN (every layer). Written for an n2 box at y = 1575, then shifted.
  // =====================================================================================
  function moePart(dy) {
    const nodes = [
      N('v0', 1080, 1705, 300, 36, 'op', lbl('view → {{T,4096}}, T = B·S')),
      N('R', 1080, 1772, 480, 88, 'route', lbl('Router · softmax over 512 → top-10 → renormalize', 'W<sub>g</sub> [512 × 4096] bf16 · no bias', '→ idx {{T,10}} · weights w {{T,10}}')),
      N('D', 1080, 1905, 480, 58, 'comm', lbl('Dispatch tokens to their experts', 'x<sub>i</sub> {{n_i,4096}} for expert i · Σ n<sub>i</sub> = 10T')),
      N('e1', 960, 2050, 220, 70, 'gemm', lbl('W<sub>gate,i</sub>', '[1024 × 4096] bf16', '4.2M params')),
      N('e3', 1200, 2050, 220, 70, 'gemm', lbl('W<sub>up,i</sub>', '[1024 × 4096] bf16', '4.2M params')),
      N('eact', 1080, 2165, 240, 46, 'op', lbl('SiLU(a) ⊙ b')),
      N('e2', 1080, 2255, 300, 70, 'gemm', lbl('W<sub>down,i</sub>', '[4096 × 1024] bf16', '4.2M params')),
      NX('enote1', 850, 2335, 215, 46, 'note', 'n<sub>i</sub> ≈ 10T / 512 rows on average; an expert with no tokens is skipped.'),
      NX('enote2', 1095, 2335, 215, 46, 'note', '12.6M params per expert, stored packed as [512, 2048, 4096] and [512, 4096, 1024].'),
      N('C', 1080, 2435, 480, 58, 'comm', lbl('Combine: y[t] = Σ<sub>k</sub> w[t,k] · E<sub>idx[t,k]</sub>(x<sub>t</sub>)', 'weighted scatter-add → {{T,4096}}')),
      N('F', 1080, 2540, 360, 46, 'op', lbl('ffn_out = y + z → {{B,S,4096}}')),
      // router detail
      N('r1', 485, 1815, 470, 46, 'gemm', lbl('logits = h · W<sub>g</sub><sup>T</sup> → {{T,512}}')),
      N('r2', 485, 1881, 470, 46, 'route', lbl('p = softmax(logits) over all 512 experts (fp32)')),
      N('r3', 485, 1947, 470, 58, 'route', lbl('top-10 of p → idx {{T,10}}', 'the other 502 experts are not run for this token')),
      N('r4', 485, 2025, 470, 66, 'route', lbl('w = p[idx] / Σ p[idx]', 'renormalized: the 10 weights sum to 1 → {{T,10}}')),
      NX('rnote', 250, 2105, 470, 76, 'note', 'No load-balancing bias and no expert groups: selection and weights both come from the same softmax. The Router lab tab runs this procedure step by step.'),
      // shared expert
      N('s1', 1565, 1820, 190, 70, 'gemm', lbl('W<sub>gate,s</sub>', '[1024 × 4096] bf16')),
      N('s3', 1775, 1820, 190, 70, 'gemm', lbl('W<sub>up,s</sub>', '[1024 × 4096] bf16')),
      N('sact', 1670, 1935, 240, 46, 'op', lbl('SiLU(a) ⊙ b')),
      N('s2', 1670, 2025, 300, 70, 'gemm', lbl('W<sub>down,s</sub>', '[4096 × 1024] bf16')),
      N('sg', 1565, 2135, 190, 58, 'gemm', lbl('shared gate σ(x · w<sup>T</sup>)', 'w [1 × 4096] → {{T,1}}')),
      N('smul', 1670, 2228, 300, 46, 'op', lbl('z = gate ⊙ E<sub>s</sub>(x) → {{T,4096}}')),
      N('plus2', 825, 2690, 36, 36, 'plus', '+'),
      N('xout', 825, 2765, 560, 34, 'io', 'x<sub>out</sub> {{B,S,4096}} bf16 · to layer i+1'),
    ];
    const groups = [
      G('g_moe', 200, 1660, 1720, 985, 'MoE FFN · 512 routed experts (top-10) + 1 gated shared expert · every one of the 60 layers'),
      G('g_router', 230, 1772, 510, 425, 'Router detail', { dashed: true }),
      G('g_exp', 840, 2005, 480, 380, 'Routed expert i (one of 512)', { dashed: true }),
      G('g_shared', 1440, 1772, 450, 520, 'Shared expert (every token) with a learned gate', { dashed: true }),
    ];
    const edges = [
      E('n2', 'v0', 'h {{B,S,4096}}', { pts: [[825, 1640], [1080, 1640]], lp: [955, 1640] }),
      E('v0', 'R', '{{T,4096}}'),
      E('R', 'D', 'idx {{T,10}}'),
      E('v0', 'D', 'x {{T,4096}}', { f: [1, 0.5], t: [1, 0.5], pts: [[1370, 1723], [1370, 1934]], lp: [1370, 1880] }),
      E('R', 'C', 'w {{T,10}}', { f: [0, 0.8], t: [0, 0.5], pts: [[790, 1842], [790, 2464]], lp: [790, 2260] }),
      E('R', 'g_router', '', { cls: 'dash', f: [0, 0.3], t: [1, 26.4 / 425] }),
      E('D', 'e1', 'x<sub>i</sub> {{n_i,4096}}', { fa: 960, lp: [960, 1984] }),
      E('D', 'e3', 'x<sub>i</sub> {{n_i,4096}}', { fa: 1200, lp: [1200, 1984] }),
      E('e1', 'eact', 'a {{n_i,1024}}', { ta: 1008, lp: [905, 2143] }),
      E('e3', 'eact', 'b {{n_i,1024}}', { ta: 1152, lp: [1255, 2143] }),
      E('eact', 'e2', '{{n_i,1024}}'),
      E('e2', 'C', 'E<sub>i</sub>(x<sub>i</sub>) {{n_i,4096}}', { lp: [1080, 2410] }),
      E('C', 'F', 'y {{T,4096}}'),
      E('v0', 's1', '{{T,4096}}', { f: [1, 0.5], pts: [[1565, 1723]], lp: [1500, 1723] }),
      E('v0', 's3', '', { f: [1, 0.5], pts: [[1775, 1723]] }),
      E('v0', 'sg', '', { f: [1, 0.5], t: [0, 0.5], pts: [[1455, 1723]] }),
      E('s1', 'sact', 'a {{T,1024}}', { ta: 1598, lp: [1512, 1912] }),
      E('s3', 'sact', 'b {{T,1024}}', { ta: 1742, lp: [1828, 1912] }),
      E('sact', 's2', '{{T,1024}}'),
      E('s2', 'smul', 'E<sub>s</sub>(x) {{T,4096}}', { fa: 1760, ta: 1760, lp: [1760, 2165] }),
      E('sg', 'smul', '{{T,1}}', { ta: 1565 }),
      E('smul', 'F', 'z {{T,4096}}', { t: [1, 0.5], pts: [[1670, 2563]], lp: [1670, 2420] }),
      E('r1', 'r2'), E('r2', 'r3'), E('r3', 'r4'),
      E('F', 'plus2', 'ffn_out {{B,S,4096}}', { pts: [[1080, 2667], [825, 2667]], lp: [955, 2667] }),
      E('dot2', 'plus2', 'residual x<sub>mid</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, 1550], [90, 2708]], lp: [90, 2120] }),
      E('plus2', 'xout'),
    ];
    nodes.forEach(n => { n.y += dy; });
    groups.forEach(g => { g.y += dy; });
    edges.forEach(e => {
      if (e.pts) e.pts = e.pts.map(p => [p[0], p[1] + dy]);
      if (e.lp) e.lp = [e.lp[0], e.lp[1] + dy];
    });
    return { nodes, groups, edges };
  }

  function merge(...parts) {
    return {
      nodes: [].concat(...parts.map(p => p.nodes)),
      groups: [].concat(...parts.map(p => p.groups)),
      edges: [].concat(...parts.map(p => p.edges)),
    };
  }

  // =====================================================================================
  // Model overview
  // =====================================================================================
  function overviewPart() {
    const cacheLabel = '<div class="t">Inference cache · all 60 layers</div>' +
      '<div class="m">45 DeltaNet layers: S {{B,64,128,128}} fp32 + conv {{B,12288,4}}</div>' +
      '<div class="m">15 attention layers: K, V {{B,2,L,256}} bf16 each</div>' +
      '<div class="m">30.7 kB per token &nbsp;+&nbsp; 193 MB per sequence</div>' +
      '<div class="kvm"><div class="kvm-bar"><i></i></div><div class="kvm-t"></div></div>';
    const nodes = [
      N('tok', 420, 40, 420, 40, 'io', 'token ids {{B,S}} · vocabulary 248,320'),
      N('emb', 420, 105, 420, 70, 'g16', lbl('Embedding lookup', 'E [248320 × 4096] bf16', '1.02B params')),
      N('mix', 420, 205, 420, 40, 'op', lbl('splice image / video tokens into the sequence (optional)')),
      NX('vis', 700, 80, 330, 100, 'stack', lbl('Vision encoder (optional input)', 'ViT · 27 layers · width 1152 · patch 16', 'merger → 4096-dim tokens')),
      N('stack_lin', 420, 320, 400, 96, 'stack', lbl('Gated DeltaNet layer × 3 <span class="ctr"></span>', 'linear attention + MoE · layers 4i, 4i+1, 4i+2', pm(P.linLayer) + ' params each · double-click to open')),
      N('stack_full', 420, 460, 400, 90, 'stack', lbl('Gated attention layer × 1 <span class="ctr"></span>', 'softmax attention (GQA 32:2) + MoE · layer 4i+3', pm(P.fullLayer) + ' params · double-click to open')),
      N('fn', 420, 610, 420, 46, 'op', lbl('Final RMSNorm · norm', '(1 + γ) · γ [4096]')),
      N('last', 420, 690, 420, 50, 'op', lbl('keep the last position', '{{B,S,4096}} → {{B,4096}}')),
      N('head', 420, 775, 420, 70, 'g16', lbl('LM head', 'W [248320 × 4096] bf16 · not tied to the embedding', '1.02B params')),
      N('sample', 420, 880, 420, 56, 'route', lbl('softmax(logits / temperature) → sample', 'defaults: temperature 0.6 · top-p 0.95 · top-k 20')),
      N('next', 420, 975, 420, 40, 'io', 'next token id {{B}}'),
      NX('kvbank', 710, 290, 340, 300, 'mem', cacheLabel),
      // MTP
      N('m_tok', 1420, 200, 200, 36, 'io', 'token t+1'),
      N('m_emb', 1420, 260, 200, 60, 'g16', lbl('Embedding (shared)', 'E [248320 × 4096]')),
      N('m_enorm', 1420, 350, 200, 46, 'op', lbl('RMSNorm', 'pre_fc_norm_embedding')),
      N('m_hnorm', 1200, 350, 200, 46, 'op', lbl('RMSNorm', 'pre_fc_norm_hidden')),
      N('m_cat', 1310, 430, 280, 40, 'op', lbl('concat → {{B,S,8192}}')),
      N('m_proj', 1310, 500, 300, 66, 'gemm', lbl('mtp.fc', 'W [4096 × 8192] bf16', '33.6M params')),
      N('m_block', 1310, 600, 300, 80, 'stack', lbl('Gated attention + MoE layer', 'same shapes as layer 4i+3', pm(P.fullLayer) + ' params · own KV cache')),
      N('m_norm', 1310, 715, 300, 46, 'op', lbl('RMSNorm · mtp.norm')),
      N('m_head', 1310, 795, 300, 66, 'g16', lbl('LM head (shared)', '[248320 × 4096]')),
      N('m_out', 1310, 900, 300, 40, 'io', 'draft logits for token t+2 {{B,248320}}'),
    ];
    const groups = [
      G('g_blk', 180, 275, 480, 300, 'Repeated 15 × · block i = layers 4i … 4i+3'),
      G('g_mtp', 1080, 150, 460, 820, 'Multi-Token Prediction head (optional, speculative decoding)', { dashed: true }),
    ];
    const edges = [
      E('tok', 'emb', '{{B,S}}'),
      E('emb', 'mix', ''),
      E('vis', 'mix', '', { cls: 'dash', f: [0.5, 1], t: [1, 0.5] }),
      E('mix', 'stack_lin', 'x<sub>0</sub> {{B,S,4096}}', { lp: [420, 262] }),
      E('stack_lin', 'stack_full', '{{B,S,4096}}'),
      E('stack_full', 'stack_lin', 'next block', { cls: 'loop', f: [0, 0.5], t: [0, 0.5], pts: [[198, 505], [198, 368]], lp: [198, 436] }),
      E('stack_full', 'fn', 'h<sub>59</sub> {{B,S,4096}}', { lp: [420, 592] }),
      E('fn', 'last', '{{B,S,4096}}'),
      E('last', 'head', '{{B,4096}}'),
      E('head', 'sample', 'logits {{B,248320}}'),
      E('sample', 'next'),
      E('next', 'tok', 'decode loop · position += S', { cls: 'loop', f: [0, 0.5], t: [0, 0.5], pts: [[130, 995], [130, 60]], lp: [130, 700] }),
      E('stack_lin', 'kvbank', '×45 state', { cls: 'dash bi', f: [1, 0.5], t: [0, 78 / 300], lp: [665, 352] }),
      E('stack_full', 'kvbank', '×15 K/V', { cls: 'dash bi', f: [1, 0.5], t: [0, 215 / 300], lp: [665, 489] }),
      E('fn', 'm_hnorm', 'h (main model)', { cls: 'dash', f: [1, 0.5], pts: [[1065, 633], [1065, 330], [1200, 330]], lp: [1065, 620] }),
      E('m_tok', 'm_emb'), E('m_emb', 'm_enorm'),
      E('m_enorm', 'm_cat', '', { ta: 1380 }),
      E('m_hnorm', 'm_cat', '', { ta: 1240 }),
      E('m_cat', 'm_proj', '{{B,S,8192}}'),
      E('m_proj', 'm_block', '{{B,S,4096}}'),
      E('m_block', 'm_norm'), E('m_norm', 'm_head'), E('m_head', 'm_out'),
    ];
    return { nodes, groups, edges };
  }

  const views = {
    overview: Object.assign(overviewPart(), { W: 1580, H: 1040, title: 'Model overview' }),
    linear: Object.assign(merge(skeleton(1690, 'lout', 'mixer_out'), linearPart(), moePart(230)), { W: 1960, H: 3060, title: 'Gated DeltaNet layer (45 of 60)' }),
    full: Object.assign(merge(skeleton(1375, 'wo', 'attn_out'), fullPart(), moePart(-90)), { W: 1960, H: 2740, title: 'Gated attention layer (15 of 60)' }),
  };
  views.linear.passthrough = views.full.passthrough = { xin: ['dot1'], plus1: ['dot2'] };
  views.overview.passthrough = {};

  // =====================================================================================
  // Costs (per layer, for the current B, S, L)
  // =====================================================================================
  const pairsH = c => c.B * C.heads * K.pairs(c);       // query-key-head triples actually computed
  const chunks = c => Math.ceil(c.S / C.chunk);          // state round trips per sequence in one step
  const headTok = c => c.T * C.linVHeads;                // (token, head) pairs in the delta rule
  const KK = C.linKDim * C.linVDim;                      // 16,384 entries in one head's memory
  const expertGemm = (Kd, Nd) => c => {
    const g = K.gemm(C.topk * c.T, Kd, Nd);
    g.w = K.uniqExperts(c.T) * 2 * Kd * Nd;
    return g;
  };
  const COST = {
    n1: c => K.norm(c.T, C.d), n2: c => K.norm(c.T, C.d),
    plus1: c => K.elt(c.T, C.d, 1, 2), plus2: c => K.elt(c.T, C.d, 1, 2),
    // gated attention
    wq: c => K.gemm(c.T, C.d, 2 * C.qDim),
    wk: c => K.gemm(c.T, C.d, C.kvDim), wv: c => K.gemm(c.T, C.d, C.kvDim),
    qsp: () => K.zero(), gt: () => K.zero(), vv: () => K.zero(), flat: () => K.zero(), lflat: () => K.zero(), v0: () => K.zero(),
    qn: c => K.norm(c.T, C.qDim), kn: c => K.norm(c.T, C.kvDim),
    qrope: c => ({ flops: 6 * c.T * C.heads * C.rotDim / 2, w: 0, a: 4 * c.T * C.heads * C.rotDim }),
    krope: c => ({ flops: 6 * c.T * C.kvHeads * C.rotDim / 2, w: 0, a: 4 * c.T * C.kvHeads * C.rotDim }),
    kc: c => ({ flops: 0, w: 0, a: 2 * c.T * C.kvDim }),
    vc: c => ({ flops: 0, w: 0, a: 2 * c.T * C.kvDim }),
    sc: c => ({ flops: 2 * pairsH(c) * C.headDim, w: 0, a: 2 * c.B * c.L * C.kvDim + 2 * c.T * C.qDim }),
    scale: c => ({ flops: 2 * pairsH(c), w: 0, a: 0 }),
    smax: c => ({ flops: 5 * pairsH(c), w: 0, a: 0 }),
    pv: c => ({ flops: 2 * pairsH(c) * C.headDim, w: 0, a: 2 * c.B * c.L * C.kvDim + 2 * c.T * C.qDim }),
    gmul: c => K.elt(c.T, C.qDim, 5, 2),
    wo: c => K.gemm(c.T, C.qDim, C.d),
    // gated DeltaNet
    wqkv: c => K.gemm(c.T, C.d, C.convDim),
    wb: c => K.gemm(c.T, C.d, C.linVHeads), wa: c => K.gemm(c.T, C.d, C.linVHeads),
    wz: c => K.gemm(c.T, C.d, C.valDim),
    cst: c => ({ flops: 0, w: 0, a: 2 * 2 * c.B * C.convDim * C.convK }),
    conv: c => ({ flops: 2 * c.T * C.convDim * C.convK, w: 2 * P.conv, a: 4 * c.T * C.convDim }),
    silu: c => K.elt(c.T, C.convDim, 4, 1),
    split: () => K.zero(),
    ql2: c => ({ flops: 4 * c.T * C.keyDim, w: 0, a: 4 * c.T * C.keyDim }),
    kl2: c => ({ flops: 3 * c.T * C.keyDim, w: 0, a: 4 * c.T * C.keyDim }),
    beta: c => ({ flops: 4 * headTok(c), w: 0, a: 4 * headTok(c) }),
    alpha: c => ({ flops: 12 * headTok(c), w: 8 * C.linVHeads, a: 4 * headTok(c) }),
    kern: c => ({ flops: 0, w: 0, a: 4 * c.T * (2 * C.valDim + C.valDim) }),
    st: () => K.zero(),
    d1: c => ({ flops: headTok(c) * KK, w: 0, a: 4 * c.B * C.stateVals * chunks(c) }),
    d2: c => ({ flops: 2 * headTok(c) * KK, w: 0, a: 0 }),
    d3: c => ({ flops: 2 * headTok(c) * C.linVDim, w: 0, a: 0 }),
    d4: c => ({ flops: 2 * headTok(c) * KK, w: 0, a: 4 * c.B * C.stateVals * chunks(c) }),
    d5: c => ({ flops: 2 * headTok(c) * KK, w: 0, a: 4 * c.T * C.valDim }),
    gn: c => ({ flops: 9 * c.T * C.valDim, w: 4 * C.linVDim, a: 6 * c.T * C.valDim }),
    lout: c => K.gemm(c.T, C.valDim, C.d),
    // MoE
    R: c => { const g = K.gemm(c.T, C.d, C.experts); g.flops += 12 * c.T * C.experts; return g; },
    r1: c => K.gemm(c.T, C.d, C.experts),
    r2: c => ({ flops: 5 * c.T * C.experts, w: 0, a: 0 }),
    r3: c => ({ flops: 4 * c.T * C.experts, w: 0, a: 0 }),
    r4: c => ({ flops: 3 * c.T * C.topk, w: 0, a: 4 * c.T * C.topk }),
    D: c => ({ flops: 0, w: 0, a: 2 * C.topk * c.T * C.d }),
    e1: expertGemm(C.d, C.ffExpert), e3: expertGemm(C.d, C.ffExpert), e2: expertGemm(C.ffExpert, C.d),
    eact: c => K.elt(C.topk * c.T, C.ffExpert, 5, 2),
    C: c => ({ flops: 2 * C.topk * c.T * C.d, w: 0, a: 2 * C.topk * c.T * C.d + 2 * c.T * C.d }),
    s1: c => K.gemm(c.T, C.d, C.ffExpert), s3: c => K.gemm(c.T, C.d, C.ffExpert),
    sact: c => K.elt(c.T, C.ffExpert, 5, 2),
    s2: c => K.gemm(c.T, C.ffExpert, C.d),
    sg: c => K.gemm(c.T, C.d, 1),
    smul: c => K.elt(c.T, C.d, 1, 2),
    F: c => K.elt(c.T, C.d, 1, 2),
  };
  // nodes counted in a layer total (r1..r4 are the detail of R; they are not added twice)
  const MOE_OPS = ['R', 'D', 'e1', 'e3', 'eact', 'e2', 'C', 's1', 's3', 'sact', 's2', 'sg', 'smul', 'F', 'plus2'];
  const MOE_IDS = ['v0', 'r1', 'r2', 'r3', 'r4', 'xout', 'n2', 'plus2', 'g_moe', 'g_router', 'g_exp', 'g_shared'].concat(MOE_OPS);
  const MIX_OPS = {
    linear: ['n1', 'wqkv', 'wb', 'wa', 'wz', 'cst', 'conv', 'silu', 'ql2', 'kl2', 'beta', 'alpha', 'kern', 'd1', 'd2', 'd3', 'd4', 'd5', 'gn', 'lout', 'plus1', 'n2'],
    full: ['n1', 'wq', 'wk', 'wv', 'qn', 'kn', 'qrope', 'krope', 'kc', 'vc', 'sc', 'scale', 'smax', 'pv', 'gmul', 'wo', 'plus1', 'n2'],
  };
  const CORE = { linear: ['d1', 'd2', 'd3', 'd4', 'd5'], full: ['sc', 'scale', 'smax', 'pv'] };
  function layerOps(kind) { return MIX_OPS[kind].concat(MOE_OPS); }
  function layerCost(kind, c) { return K.sum(layerOps(kind).map(id => COST[id](c))); }
  function mixerCost(kind, c) { return K.sum(MIX_OPS[kind].slice(0, -2).map(id => COST[id](c))); }
  function coreFlops(kind, c) { return CORE[kind].reduce((s, id) => s + COST[id](c).flops, 0); }
  Object.assign(COST, {
    stack_lin: c => K.scale(layerCost('linear', c), C.linLayers),
    stack_full: c => K.scale(layerCost('full', c), C.fullLayers),
    tok: () => K.zero(), next: () => K.zero(), last: () => K.zero(), kvbank: () => K.zero(), m_tok: () => K.zero(), m_out: () => K.zero(),
    vis: () => K.zero(), mix: () => K.zero(),
    emb: c => ({ flops: 0, w: 2 * c.T * C.d, a: 2 * c.T * C.d }),
    fn: c => K.norm(c.T, C.d),
    head: c => K.gemm(c.B, C.d, C.vocab),
    sample: c => K.elt(c.B, C.vocab, 5, 1),
    m_emb: c => ({ flops: 0, w: 2 * c.T * C.d, a: 2 * c.T * C.d }),
    m_enorm: c => K.norm(c.T, C.d), m_hnorm: c => K.norm(c.T, C.d), m_norm: c => K.norm(c.T, C.d),
    m_cat: c => ({ flops: 0, w: 0, a: 8 * c.T * C.d }),
    m_proj: c => K.gemm(c.T, 2 * C.d, C.d),
    m_block: c => layerCost('full', c),
    m_head: c => K.gemm(c.B, C.d, C.vocab),
  });
  function multiplier(view, id) {
    if (view === 'overview') return null;
    if (MOE_IDS.includes(id) || ['n1', 'plus1', 'xin'].includes(id)) return [C.layers, 'layers'];
    return view === 'linear' ? [C.linLayers, 'DeltaNet layers'] : [C.fullLayers, 'attention layers'];
  }

  // =====================================================================================
  // Block descriptions
  // =====================================================================================
  const HF = s => 'model.language_model.layers.{i}.' + s;
  const I = {};
  const RMS = 'Qwen3.5 uses the zero-centred form of RMSNorm: the stored weight γ starts at 0 and the gain applied is (1 + γ). The norm is computed in fp32 and written back in bf16.';

  // ---- shared skeleton
  I.xin = {
    title: 'x<sub>in</sub> · residual stream', kind: 'io',
    what: 'The hidden state of every token entering the layer: B sequences × S new tokens × d = 4096 channels in bf16. The layer is pre-norm: the residual stream is never normalized in place; each sub-block reads a normalized copy and adds its result back.',
    io: { out: [['x', 'B,S,4096', 'bf16']] },
    notes: ['Decode: S = 1, so the layer sees B vectors of 4096 values (8.2 kB each).',
      'Prefill: S = prompt length. Image and video tokens look exactly like text tokens at this point.'],
    step: 'Hidden states {{B,S,4096}} enter the layer. A copy goes around the mixer on the residual path.',
  };
  I.n1 = {
    title: 'RMSNorm · input_layernorm', kind: 'op', prec: 'bf16',
    what: 'Pre-mixer RMSNorm. Each token vector is divided by its root-mean-square and multiplied by a learned per-channel gain. No mean subtraction, no bias. ' + RMS,
    formula: 'h = x / √(mean(x²) + ε) ⊙ (1 + γ), &nbsp;ε = 10<sup>−6</sup>',
    io: { in: [['x', 'B,S,4096', 'bf16']], out: [['h', 'B,S,4096', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('input_layernorm.weight'), shape: [4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeRMSNorm (input_layernorm)', ref: 'output = self._norm(x.float()) * (1.0 + self.weight.float())' },
    step: 'RMSNorm rescales each token vector; the mixer reads the normalized copy h.',
  };
  I.plus1 = {
    title: 'Residual add after the mixer', kind: 'plus', prec: 'bf16',
    what: 'x<sub>mid</sub> = x<sub>in</sub> + mixer_out, an elementwise bf16 add. The mixer is a Gated DeltaNet in 45 layers and gated attention in 15; the add is the same in both.',
    io: { in: [['x<sub>in</sub>', 'B,S,4096', 'bf16'], ['mixer_out', 'B,S,4096', 'bf16']], out: [['x<sub>mid</sub>', 'B,S,4096', 'bf16']] },
    code: { hf: 'Qwen3_5MoeDecoderLayer.forward', ref: 'hidden_states = residual + hidden_states' },
    step: 'The mixer output is added to the residual stream: x<sub>mid</sub> = x<sub>in</sub> + mixer_out.',
  };
  I.n2 = {
    title: 'RMSNorm · post_attention_layernorm', kind: 'op', prec: 'bf16',
    what: 'Pre-FFN RMSNorm, the same (1 + γ) form as input_layernorm, with its own γ.',
    formula: 'h = x<sub>mid</sub> / √(mean(x<sub>mid</sub>²) + ε) ⊙ (1 + γ)',
    io: { in: [['x<sub>mid</sub>', 'B,S,4096', 'bf16']], out: [['h', 'B,S,4096', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('post_attention_layernorm.weight'), shape: [4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeRMSNorm (post_attention_layernorm)' },
    step: 'A second RMSNorm prepares the input of the MoE FFN.',
  };

  // ---- gated attention
  I.wq = {
    title: 'W<sub>Q</sub> · query + output-gate projection', kind: 'gemm', prec: 'bf16',
    what: 'One GEMM produces two things for each of the 32 heads: a 256-dim query and a 256-dim gate. That is why q_proj has 16,384 outputs, twice what 32 × 256 queries need. The gate half skips attention entirely and is used at the end to scale the attention output channel by channel.',
    formula: '[q ; gate] = h · W<sub>Q</sub><sup>T</sup> → view [B, S, 32, 512]',
    io: { in: [['h', 'B,S,4096', 'bf16']], out: [['[q ; gate]', 'B,S,16384', 'bf16']] },
    weights: [{ n: 'W<sub>Q</sub>', hf: HF('self_attn.q_proj.weight'), shape: [16384, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeAttention.q_proj', ref: 'query_states, gate = torch.chunk(self.q_proj(h).view(B, S, -1, head_dim * 2), 2, dim=-1)' },
    notes: ['64% of the attention block’s 104.9M parameters sit in this one matrix.', 'No bias (attention_bias = false).'],
    step: 'W<sub>Q</sub> produces queries and output-gate logits together: {{B,S,16384}}.',
  };
  I.qsp = {
    title: 'View and chunk', kind: 'op',
    what: 'A free reshape: [B, S, 16384] becomes [B, S, 32, 512] and the last dimension is cut in two. The first 256 values of each head are its query, the last 256 its gate. No data moves.',
    io: { in: [['[q ; gate]', 'B,S,16384', 'bf16']], out: [['q', 'B,S,32,256', 'bf16'], ['gate', 'B,S,32,256', 'bf16']] },
    step: 'Each head’s 512 outputs split into a query {{B,S,32,256}} and a gate {{B,S,32,256}}.',
  };
  I.gt = {
    title: 'Gate logits', kind: 'op',
    what: 'The gate half is flattened to [B, S, 8192] and set aside until attention has finished. It depends only on the current token, not on the context, so it lets a token damp or pass each attention output channel.',
    io: { in: [['gate', 'B,S,32,256', 'bf16']], out: [['gate', 'B,S,8192', 'bf16']] },
    step: 'The gate logits wait on the side until the attention output is ready.',
  };
  I.qn = {
    title: 'RMSNorm · q_norm (QK-norm)', kind: 'op', prec: 'bf16',
    what: 'Each 256-dim query head is RMS-normalized with a shared learned gain. Keys get the same treatment, so the dot products are between vectors of controlled length and the attention logits cannot blow up. Values are not normalized. ' + RMS,
    formula: 'q ← q / rms(q) ⊙ (1 + γ), γ ∈ ℝ<sup>256</sup>',
    io: { in: [['q', 'B,S,32,256', 'bf16']], out: [['q', 'B,S,32,256', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.q_norm.weight'), shape: [256], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeAttention.q_norm' },
    step: 'QK-norm: every query head is RMS-normalized.',
  };
  I.qrope = {
    title: 'Partial RoPE on the query', kind: 'op', prec: 'bf16',
    what: 'Rotary position embedding on the first 64 of the 256 dims of each head (partial_rotary_factor = 0.25). The 64 dims form 32 pairs; pair j is rotated by the angle p · θ<sub>j</sub> where p is the token position and θ<sub>j</sub> = 10<sup>7 · (−2j/64)</sup>. The other 192 dims carry no position and match purely on content.',
    formula: '(q<sub>j</sub>, q<sub>j+32</sub>) ← R(p · θ<sub>j</sub>) · (q<sub>j</sub>, q<sub>j+32</sub>), &nbsp;j = 0 … 31',
    io: { in: [['q', 'B,S,32,256', 'bf16']], out: [['q', 'B,S,32,256', 'bf16']] },
    code: { hf: 'apply_rotary_pos_emb (rotate_half layout)', ref: 'rotary_dim = int(head_dim * partial_rotary_factor) = 64' },
    notes: ['The base 10<sup>7</sup> gives the slowest pair a wavelength of about 46 million tokens, far beyond the 262,144-token native context.',
      'For images and video the 32 frequencies are shared out between three axes (time 11, height 11, width 10, interleaved). For text all three position ids are equal, so this is ordinary 1-D RoPE.',
      'The Attention lab animates all 32 frequencies.'],
    links: [['Open the RoPE animation', 'attention']],
    step: 'RoPE rotates 32 pairs in the first 64 dims of each query head by the token’s position.',
  };
  I.wk = {
    title: 'W<sub>K</sub> · key projection', kind: 'gemm', prec: 'bf16',
    what: 'Keys for only 2 heads of 256 dims: 512 outputs per token. With grouped-query attention each key head is shared by 16 query heads. This tiny projection is what the 32 : 2 layout buys: the matrix is 32× smaller than the query projection and so is the key cache.',
    formula: 'k = h · W<sub>K</sub><sup>T</sup> → view [B, S, 2, 256]',
    io: { in: [['h', 'B,S,4096', 'bf16']], out: [['k', 'B,S,512', 'bf16']] },
    weights: [{ n: 'W<sub>K</sub>', hf: HF('self_attn.k_proj.weight'), shape: [512, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeAttention.k_proj' },
    step: 'W<sub>K</sub> makes 2 key heads of 256 dims: {{B,S,512}}.',
  };
  I.kn = {
    title: 'RMSNorm · k_norm (QK-norm)', kind: 'op', prec: 'bf16',
    what: 'The keys are viewed as [B, S, 2, 256] and RMS-normalized per head, mirroring q_norm. Because the key is normalized before it is cached, the norm never has to run again when the cache is read.',
    io: { in: [['k', 'B,S,2,256', 'bf16']], out: [['k', 'B,S,2,256', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.k_norm.weight'), shape: [256], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeAttention.k_norm' },
    step: 'The 2 key heads are RMS-normalized.',
  };
  I.krope = {
    title: 'Partial RoPE on the key', kind: 'op', prec: 'bf16',
    what: 'The same rotation as for the query, on the first 64 dims of each key head, at the key token’s own position. Keys are rotated once before caching; cached keys are never rotated again.',
    io: { in: [['k', 'B,S,2,256', 'bf16']], out: [['k rotated', 'B,S,2,256', 'bf16']] },
    code: { hf: 'apply_rotary_pos_emb' },
    step: 'RoPE rotates the keys by their positions.',
  };
  I.kc = {
    title: 'K cache', kind: 'mem',
    what: 'A per-layer buffer that survives between forward steps. Each step appends its S new, normalized and rotated key rows; attention then reads all L rows. 2 heads × 256 bf16 values = 1,024 bytes per token per attention layer.',
    io: { in: [['append k', 'B,2,S,256', 'bf16']], out: [['read', 'B,2,L,256', 'bf16']] },
    code: { hf: 'cache.update(key_states, value_states, layer_idx)', ref: 'stored before the 16× GQA repeat' },
    notes: ['K + V together: 1,024 values = 2,048 B per token per attention layer, 30.7 kB per token for all 15 attention layers.',
      'The 45 DeltaNet layers add nothing per token.'],
    cache: c => 2 * c.B * c.L * C.kvDim,
    occ: (c, b) => 'for B = ' + c.B + ' × L = ' + F.int(c.L) + ' tokens in this layer (× 15 attention layers = ' + F.si(b * C.fullLayers, 'B') + ').',
    step: 'The new key rows are appended to the K cache.',
  };
  I.wv = {
    title: 'W<sub>V</sub> · value projection', kind: 'gemm', prec: 'bf16',
    what: 'Values for the same 2 KV heads: 512 outputs per token. Values are neither normalized nor rotated.',
    formula: 'v = h · W<sub>V</sub><sup>T</sup> → view [B, S, 2, 256]',
    io: { in: [['h', 'B,S,4096', 'bf16']], out: [['v', 'B,S,512', 'bf16']] },
    weights: [{ n: 'W<sub>V</sub>', hf: HF('self_attn.v_proj.weight'), shape: [512, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeAttention.v_proj' },
    step: 'W<sub>V</sub> makes 2 value heads of 256 dims: {{B,S,512}}.',
  };
  I.vv = {
    title: 'View values per head', kind: 'op',
    what: 'A free reshape of the 512 value outputs to [B, S, 2, 256].',
    io: { in: [['v', 'B,S,512', 'bf16']], out: [['v', 'B,S,2,256', 'bf16']] },
    step: 'The values are viewed as 2 heads of 256.',
  };
  I.vc = {
    title: 'V cache', kind: 'mem',
    what: 'The value rows of all tokens seen so far in this layer: 1,024 bytes per token, appended each step and read in full by P · V.',
    io: { in: [['append v', 'B,2,S,256', 'bf16']], out: [['read', 'B,2,L,256', 'bf16']] },
    code: { hf: 'cache.update(key_states, value_states, layer_idx)' },
    cache: c => 2 * c.B * c.L * C.kvDim,
    occ: (c, b) => 'for B = ' + c.B + ' × L = ' + F.int(c.L) + ' tokens in this layer (× 15 attention layers = ' + F.si(b * C.fullLayers, 'B') + ').',
    step: 'The new value rows are appended to the V cache.',
  };
  I.sc = {
    title: 'Attention scores q · K<sup>T</sup>', kind: 'mm', prec: 'bf16',
    what: 'Every query head takes a 256-dim dot product with every cached key of its KV head. Query heads 0–15 read key head 0 and heads 16–31 read key head 1. The reference code repeats K 16 times to get a [B, 32, L, 256] tensor; fused kernels simply index the shared head, so the cache streams through once and is reused 16 times.',
    formula: 'scores<sub>b,h,s,t</sub> = q<sub>b,h,s</sub> · k<sub>b,⌊h/16⌋,t</sub>',
    io: { in: [['q', 'B,S,32,256', 'bf16'], ['K cache', 'B,2,L,256', 'bf16']], out: [['scores', 'B,S,32,L', 'fp32']] },
    code: { hf: 'eager / SDPA / flash attention', ref: 'key_states = repeat_kv(key_states, 16); attn = q @ k.transpose(2, 3) * scaling' },
    notes: ['This is the only operation in the model whose cost grows with the context length, and only 15 layers have it.',
      'Prefill costs here count only the unmasked causal triangle, as block-skipping kernels do.'],
    step: 'Scores: each of the 32 query heads compares itself with all L cached keys → {{B,S,32,L}}.',
  };
  I.scale = {
    title: 'Scale and causal mask', kind: 'op',
    what: 'Scores are multiplied by 256<sup>−½</sup> = 1/16. Because q and k were RMS-normalized, the scaled logits stay in a narrow range. In prefill, keys after the query position get −∞. A decode query is the newest token and may see all L keys, so decode needs no mask.',
    formula: 'scores ← scores / 16 + mask',
    io: { in: [['scores', 'B,S,32,L', 'fp32']], out: [['scores', 'B,S,32,L', 'fp32']] },
    code: { hf: 'self.scaling = self.head_dim ** -0.5' },
    step: 'Scores are divided by 16 and, in prefill, causally masked.',
  };
  I.smax = {
    title: 'Softmax over keys', kind: 'op',
    what: 'Normalizes each query-head row over the L keys, in fp32. Fused kernels compute it online with a running max and sum, so the full probability matrix never exists in memory.',
    formula: 'P<sub>b,h,s,t</sub> = exp(scores<sub>t</sub> − max) / Σ<sub>t′</sub> exp(scores<sub>t′</sub> − max)',
    io: { in: [['scores', 'B,S,32,L', 'fp32']], out: [['P', 'B,S,32,L', 'bf16']] },
    step: 'Softmax turns each row of scores into attention probabilities P.',
  };
  I.pv = {
    title: 'P · V', kind: 'mm', prec: 'bf16',
    what: 'Each query head takes a probability-weighted sum of the 256-dim values of its KV head. The V cache is read in the same pass as the K cache in a fused kernel.',
    formula: 'o<sub>b,h,s</sub> = Σ<sub>t</sub> P<sub>b,h,s,t</sub> · v<sub>b,⌊h/16⌋,t</sub>',
    io: { in: [['P', 'B,S,32,L', 'bf16'], ['V cache', 'B,2,L,256', 'bf16']], out: [['o', 'B,S,32,256', 'bf16']] },
    code: { hf: 'attn_output = torch.matmul(attn_weights, value_states)' },
    step: 'P · V gives each head’s output {{B,S,32,256}}.',
  };
  I.flat = {
    title: 'Flatten heads', kind: 'op',
    what: '[B, S, 32, 256] becomes [B, S, 8192]. A free reshape that lines the heads up for the gate and the output projection.',
    io: { in: [['o', 'B,S,32,256', 'bf16']], out: [['o', 'B,S,8192', 'bf16']] },
    step: 'The 32 head outputs are concatenated → {{B,S,8192}}.',
  };
  I.gmul = {
    title: 'Sigmoid output gate', kind: 'op', prec: 'bf16',
    what: 'The “gated” in gated attention. The gate logits that W<sub>Q</sub> produced from the current token are squashed to (0, 1) and multiply the attention output channel by channel. A token can therefore switch off attention channels that are not useful for it, whatever the context returned. Qwen introduced this to keep attention activations well behaved in very deep, very long-context training.',
    formula: 'o ← o ⊙ σ(gate)',
    io: { in: [['o', 'B,S,8192', 'bf16'], ['gate', 'B,S,8192', 'bf16']], out: [['o gated', 'B,S,8192', 'bf16']] },
    code: { hf: 'Qwen3_5MoeAttention.forward', ref: 'attn_output = attn_output * torch.sigmoid(gate)' },
    step: 'The attention output is multiplied by σ(gate), channel by channel.',
  };
  I.wo = {
    title: 'W<sub>O</sub> · output projection', kind: 'gemm', prec: 'bf16',
    what: 'Mixes the 8192 gated head outputs back into the 4096-dim residual space.',
    formula: 'attn_out = o · W<sub>O</sub><sup>T</sup>',
    io: { in: [['o', 'B,S,8192', 'bf16']], out: [['attn_out', 'B,S,4096', 'bf16']] },
    weights: [{ n: 'W<sub>O</sub>', hf: HF('self_attn.o_proj.weight'), shape: [4096, 8192], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeAttention.o_proj' },
    step: 'W<sub>O</sub> projects the heads back to the model width → {{B,S,4096}}.',
  };

  // ---- gated DeltaNet
  I.wqkv = {
    title: 'in_proj_qkv · queries, keys and values', kind: 'gemm', prec: 'bf16',
    what: 'One GEMM makes 12,288 values per token: 2,048 for queries (16 heads × 128), 2,048 for keys (16 heads × 128) and 8,192 for values (64 heads × 128). Keys and queries are four times narrower than values; each q/k head will later be shared by 4 value heads.',
    formula: '[q ; k ; v] = h · W<sub>qkv</sub><sup>T</sup>',
    io: { in: [['h', 'B,S,4096', 'bf16']], out: [['[q ; k ; v]', 'B,S,12288', 'bf16']] },
    weights: [{ n: 'W<sub>qkv</sub>', hf: HF('linear_attn.in_proj_qkv.weight'), shape: [12288, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeGatedDeltaNet.in_proj_qkv' },
    step: 'in_proj_qkv produces queries, keys and values in one GEMM: {{B,S,12288}}.',
  };
  I.cst = {
    title: 'Convolution state', kind: 'mem',
    what: 'To run a kernel-4 causal convolution one token at a time, the layer keeps the most recent pre-convolution columns of each of the 12,288 channels. In decode the new token’s column is appended, the convolution is evaluated on the window, and the oldest column drops out.',
    io: { out: [['state', 'B,12288,4', 'bf16']] },
    code: { hf: 'LinearAttentionLayer (cache_utils.py)', ref: 'causal_conv1d_update: concat state and new token, conv with padding = 0' },
    cache: c => 2 * c.B * C.convDim * C.convK,
    occ: (c, b) => 'for B = ' + c.B + ' in this layer, at any context length (× 45 DeltaNet layers = ' + F.si(b * C.linLayers, 'B') + ').',
    step: 'The conv state holds each channel’s last few positions so decode can run one token at a time.',
  };
  I.conv = {
    title: 'Causal depthwise convolution', kind: 'g16', prec: 'bf16',
    what: 'Each of the 12,288 channels is filtered along the sequence with its own 4 learned taps: the output at position t mixes that channel’s values at t, t−1, t−2 and t−3. Depthwise means channels are not mixed with each other, so the whole layer is only 49,152 parameters. It gives q, k and v a little local context, which helps a model that has no position encoding in this block.',
    formula: 'y<sub>t,c</sub> = Σ<sub>j=0..3</sub> w<sub>c,j</sub> · x<sub>t−3+j, c</sub>',
    io: { in: [['[q ; k ; v]', 'B,S,12288', 'bf16']], out: [['filtered', 'B,S,12288', 'bf16']] },
    weights: [{ n: 'w', hf: HF('linear_attn.conv1d.weight'), shape: [12288, 1, 4], dt: 'bf16' }],
    code: { hf: 'nn.Conv1d(conv_dim, conv_dim, kernel_size=4, groups=conv_dim, padding=3, bias=False)', ref: 'output truncated to seq_len, so no future token leaks in' },
    links: [['See it animated in the DeltaNet lab', 'delta']],
    step: 'A causal depthwise convolution mixes each channel with its own last 4 positions.',
  };
  I.silu = {
    title: 'SiLU', kind: 'op', prec: 'bf16',
    what: 'SiLU(x) = x · σ(x), elementwise on all 12,288 channels after the convolution.',
    io: { in: [['x', 'B,S,12288', 'bf16']], out: [['x', 'B,S,12288', 'bf16']] },
    step: 'SiLU activation on the filtered q ∥ k ∥ v.',
  };
  I.split = {
    title: 'Split into q, k, v', kind: 'op',
    what: 'A free split of the 12,288 channels into 2,048 | 2,048 | 8,192, viewed as q [B, S, 16, 128], k [B, S, 16, 128] and v [B, S, 64, 128].',
    io: { in: [['x', 'B,S,12288', 'bf16']], out: [['q', 'B,S,16,128', 'bf16'], ['k', 'B,S,16,128', 'bf16'], ['v', 'B,S,64,128', 'bf16']] },
    step: 'The channels split into q {{B,S,16,128}}, k {{B,S,16,128}} and v {{B,S,64,128}}.',
  };
  I.ql2 = {
    title: 'Normalize and scale the query', kind: 'op', prec: 'fp32',
    what: 'Each 128-dim query is scaled to unit length (L2 norm) and then multiplied by 128<sup>−½</sup>. The 16 query heads are repeated 4× so that value heads 4j … 4j+3 share query head j.',
    formula: 'q ← q / ‖q‖ · 128<sup>−½</sup>',
    io: { in: [['q', 'B,S,16,128', 'bf16']], out: [['q', 'B,S,64,128', 'fp32']] },
    code: { hf: 'torch_recurrent_gated_delta_rule / torch_chunk_gated_delta_rule', ref: 'l2norm(x) = x * rsqrt(sum(x²) + 1e-6); query = query * (1 / sqrt(128))' },
    step: 'Queries are L2-normalized, scaled by 128<sup>−½</sup> and shared 4× across value heads.',
  };
  I.kl2 = {
    title: 'Normalize the key', kind: 'op', prec: 'fp32',
    what: 'Each 128-dim key is scaled to unit length. With ‖k‖ = 1 the delta rule is exact: writing with β = 1 makes the memory return precisely the new value for that key, and the term (I − β k k<sup>T</sup>) can never amplify the state. The 16 key heads are repeated 4×.',
    formula: 'k ← k / ‖k‖',
    io: { in: [['k', 'B,S,16,128', 'bf16']], out: [['k', 'B,S,64,128', 'fp32']] },
    code: { hf: 'use_qk_l2norm_in_kernel = True' },
    step: 'Keys are L2-normalized to unit length.',
  };
  I.wb = {
    title: 'in_proj_b · write-gate projection', kind: 'gemm', prec: 'bf16',
    what: 'A very small projection: one logit per value head (64 per token), computed from the un-convolved normalized input.',
    io: { in: [['h', 'B,S,4096', 'bf16']], out: [['b', 'B,S,64', 'bf16']] },
    weights: [{ n: 'W<sub>b</sub>', hf: HF('linear_attn.in_proj_b.weight'), shape: [64, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeGatedDeltaNet.in_proj_b' },
    step: 'in_proj_b gives one write-gate logit per head {{B,S,64}}.',
  };
  I.beta = {
    title: 'Write strength β', kind: 'op', prec: 'fp32',
    what: 'β = σ(b) in (0, 1) decides how strongly this token writes to each head’s memory. β = 1 replaces whatever the memory held for this key with the new value; β = 0 leaves the memory untouched. It plays the role of a learning rate in one step of online gradient descent.',
    formula: 'β<sub>t</sub> = σ(b<sub>t</sub>)',
    io: { in: [['b', 'B,S,64', 'bf16']], out: [['β', 'B,S,64', 'fp32']] },
    code: { hf: 'beta = b.sigmoid()' },
    step: 'β = σ(b): how strongly each head writes this token.',
  };
  I.wa = {
    title: 'in_proj_a · decay-gate projection', kind: 'gemm', prec: 'bf16',
    what: 'A second small projection with one output per value head. It feeds the decay gate α.',
    io: { in: [['h', 'B,S,4096', 'bf16']], out: [['a', 'B,S,64', 'bf16']] },
    weights: [{ n: 'W<sub>a</sub>', hf: HF('linear_attn.in_proj_a.weight'), shape: [64, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeGatedDeltaNet.in_proj_a' },
    step: 'in_proj_a gives one decay-gate logit per head {{B,S,64}}.',
  };
  I.alpha = {
    title: 'Decay gate α', kind: 'op', prec: 'fp32',
    what: 'α in (0, 1) multiplies the whole memory of a head before the new token is written. α near 1 keeps everything; α near 0 wipes the head clean, which lets the model forget on purpose at a topic change. The code computes the log of α (called g) from two learned per-head constants, A_log and dt_bias, the same parameterization Mamba2 uses.',
    formula: 'g<sub>t</sub> = −exp(A_log) · softplus(a<sub>t</sub> + dt_bias), &nbsp; α<sub>t</sub> = exp(g<sub>t</sub>)',
    io: { in: [['a', 'B,S,64', 'bf16']], out: [['α', 'B,S,64', 'fp32']] },
    weights: [{ n: 'A_log', hf: HF('linear_attn.A_log'), shape: [64], dt: 'fp32' }, { n: 'dt_bias', hf: HF('linear_attn.dt_bias'), shape: [64], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeGatedDeltaNet.forward', ref: 'g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)' },
    step: 'α = exp(−e<sup>A_log</sup> · softplus(a + dt_bias)): how much of each head’s memory survives.',
  };
  I.kern = {
    title: 'Gated delta rule kernel', kind: 'op', prec: 'fp32',
    what: 'The inputs are cast to fp32 (mamba_ssm_dtype = float32) and the 64 heads run independently. Each head owns a 128 × 128 matrix S that maps keys to values: a small associative memory whose entries are rewritten by every token. The five boxes below are what happens for one token in one head.',
    formula: 'S<sub>t</sub> = α<sub>t</sub> · S<sub>t−1</sub> · (I − β<sub>t</sub> k<sub>t</sub> k<sub>t</sub><sup>T</sup>) + β<sub>t</sub> v<sub>t</sub> k<sub>t</sub><sup>T</sup>, &nbsp; o<sub>t</sub> = S<sub>t</sub> q<sub>t</sub>',
    io: { in: [['q, k', 'B,S,64,128', 'fp32'], ['v', 'B,S,64,128', 'fp32'], ['β, α', 'B,S,64', 'fp32']], out: [['o', 'B,S,64,128', 'fp32']] },
    code: { hf: 'torch_recurrent_gated_delta_rule (decode) · torch_chunk_gated_delta_rule (prefill)' },
    notes: ['The formula is the paper’s compact form (Gated Delta Networks, arXiv 2412.06464). The five steps below are the same update written the way the code runs it.',
      'FLOP counts in this explorer use the token-by-token form in both phases. The chunked prefill form does the same work with more matrix products per chunk.'],
    links: [['Play with a delta-rule memory', 'delta']],
    step: 'The delta-rule kernel starts: 64 independent heads, each with a 128 × 128 memory, in fp32.',
  };
  I.st = {
    title: 'Recurrent state S', kind: 'mem',
    what: 'The only thing a DeltaNet layer remembers about the past: 64 matrices of 128 × 128 fp32 values, 4.19 MB per sequence, whatever the context length. A 200,000-token conversation and a 20-token one occupy exactly the same space here. This is what replaces the KV cache in 45 of the 60 layers.',
    io: { out: [['S', 'B,64,128,128', 'fp32']] },
    code: { hf: 'LinearAttentionLayer.recurrent_states (cache_utils.py)' },
    notes: ['Fixed size means bounded capacity: a 128 × 128 memory can hold about 128 exact key → value pairs per head before associations start to interfere. The 15 attention layers, which keep every token, cover exact long-range recall.',
      'Equal to the K/V cache of one attention layer after 2,048 tokens.'],
    cache: c => 4 * c.B * C.stateVals,
    occ: (c, b) => 'for B = ' + c.B + ' in this layer, at any context length (× 45 DeltaNet layers = ' + F.si(b * C.linLayers, 'B') + ').',
    step: 'The state S {{B,64,128,128}}: a fixed-size memory per head, read here and written back in step 4.',
  };
  I.d1 = {
    title: 'Step 1 · decay', kind: 'mm', prec: 'fp32',
    what: 'Every entry of the head’s memory is multiplied by α<sub>t</sub>. Old associations fade a little with each token unless they are refreshed.',
    formula: 'S ← α<sub>t</sub> · S',
    io: { in: [['S', 'B,64,128,128', 'fp32'], ['α', 'B,64', 'fp32']], out: [['S', 'B,64,128,128', 'fp32']] },
    code: { hf: 'torch_recurrent_gated_delta_rule', ref: 'last_recurrent_state = last_recurrent_state * g_t.exp()' },
    step: 'Decay: the whole memory is multiplied by α.',
  };
  I.d2 = {
    title: 'Step 2 · recall', kind: 'mm', prec: 'fp32',
    what: 'Before writing, the memory is asked what it already associates with the new key: a matrix-vector product of the 128 × 128 state with the unit-length key.',
    formula: 'v̂ = S<sup>T</sup> k<sub>t</sub>',
    io: { in: [['S', 'B,64,128,128', 'fp32'], ['k', 'B,64,128', 'fp32']], out: [['v̂', 'B,64,128', 'fp32']] },
    code: { hf: 'torch_recurrent_gated_delta_rule', ref: 'kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)' },
    step: 'Recall: v̂ = S<sup>T</sup>k, what the memory currently returns for this key.',
  };
  I.d3 = {
    title: 'Step 3 · prediction error', kind: 'op', prec: 'fp32',
    what: 'The delta in “delta rule”: the difference between the value this token wants to store and what the memory already returns, scaled by the write strength. If the memory already holds the right value the error is zero and nothing is written.',
    formula: 'δ = β<sub>t</sub> · (v<sub>t</sub> − v̂)',
    io: { in: [['v', 'B,64,128', 'fp32'], ['v̂', 'B,64,128', 'fp32'], ['β', 'B,64', 'fp32']], out: [['δ', 'B,64,128', 'fp32']] },
    code: { hf: 'torch_recurrent_gated_delta_rule', ref: 'delta = (v_t - kv_mem) * beta_t' },
    notes: ['Plain linear attention would add v<sub>t</sub> k<sub>t</sub><sup>T</sup> without subtracting v̂, so repeated or similar keys pile up. Subtracting the recall first is what lets this memory overwrite.'],
    step: 'Error: δ = β · (v − v̂), only the part of the value the memory did not already know.',
  };
  I.d4 = {
    title: 'Step 4 · write', kind: 'mm', prec: 'fp32',
    what: 'A rank-1 update: the outer product of the key and the error is added to the memory. After this, asking the memory for k<sub>t</sub> returns v̂ + δ, which is exactly v<sub>t</sub> when β = 1. The updated S is written back to the cache.',
    formula: 'S ← S + k<sub>t</sub> ⊗ δ',
    io: { in: [['S', 'B,64,128,128', 'fp32'], ['k', 'B,64,128', 'fp32'], ['δ', 'B,64,128', 'fp32']], out: [['S', 'B,64,128,128', 'fp32']] },
    code: { hf: 'torch_recurrent_gated_delta_rule', ref: 'last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)' },
    step: 'Write: the outer product k ⊗ δ is added to the memory, which is saved back to the state.',
  };
  I.d5 = {
    title: 'Step 5 · read', kind: 'mm', prec: 'fp32',
    what: 'The token’s query reads the freshly updated memory with one more matrix-vector product. The result is a blend of the stored values whose keys resemble the query. This is the layer’s “attention output”, obtained without touching any earlier token.',
    formula: 'o<sub>t</sub> = S<sup>T</sup> q<sub>t</sub>',
    io: { in: [['S', 'B,64,128,128', 'fp32'], ['q', 'B,64,128', 'fp32']], out: [['o', 'B,S,64,128', 'fp32']] },
    code: { hf: 'torch_recurrent_gated_delta_rule', ref: 'core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)' },
    step: 'Read: o = S<sup>T</sup>q, the query reads the updated memory → {{B,S,64,128}}.',
  };
  I.wz = {
    title: 'in_proj_z · output-gate projection', kind: 'gemm', prec: 'bf16',
    what: 'A full-width projection, 4096 → 8192, whose only job is to gate the layer’s output. Like the attention gate it depends on the current token alone.',
    formula: 'z = h · W<sub>z</sub><sup>T</sup>',
    io: { in: [['h', 'B,S,4096', 'bf16']], out: [['z', 'B,S,8192', 'bf16']] },
    weights: [{ n: 'W<sub>z</sub>', hf: HF('linear_attn.in_proj_z.weight'), shape: [8192, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeGatedDeltaNet.in_proj_z' },
    step: 'in_proj_z computes the output gate z {{B,S,8192}} from the current token.',
  };
  I.gn = {
    title: 'Gated RMSNorm', kind: 'op', prec: 'fp32',
    what: 'The memory read-out of each head is RMS-normalized over its 128 dims with a plain learned gain (not the 1 + γ form), then multiplied by SiLU(z). Normalizing here keeps the output scale independent of how much has accumulated in the memory.',
    formula: 'o ← γ ⊙ o / rms(o) ⊙ SiLU(z)',
    io: { in: [['o', 'B,S,64,128', 'fp32'], ['z', 'B,S,64,128', 'bf16']], out: [['o', 'B,S,64,128', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('linear_attn.norm.weight'), shape: [128], dt: 'fp32' }],
    code: { hf: 'Qwen3_5MoeRMSNormGated', ref: 'hidden_states = self.weight * norm(x); hidden_states = hidden_states * F.silu(gate)' },
    step: 'Each head’s read-out is RMS-normalized and gated by SiLU(z).',
  };
  I.lflat = {
    title: 'Flatten heads', kind: 'op',
    what: '[B, S, 64, 128] becomes [B, S, 8192], the same width as the attention layers’ 32 × 256.',
    io: { in: [['o', 'B,S,64,128', 'bf16']], out: [['o', 'B,S,8192', 'bf16']] },
    step: 'The 64 head outputs are concatenated → {{B,S,8192}}.',
  };
  I.lout = {
    title: 'out_proj · output projection', kind: 'gemm', prec: 'bf16',
    what: 'Mixes the 8192 gated head outputs back into the 4096-dim residual space.',
    formula: 'mixer_out = o · W<sub>out</sub><sup>T</sup>',
    io: { in: [['o', 'B,S,8192', 'bf16']], out: [['mixer_out', 'B,S,4096', 'bf16']] },
    weights: [{ n: 'W<sub>out</sub>', hf: HF('linear_attn.out_proj.weight'), shape: [4096, 8192], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeGatedDeltaNet.out_proj' },
    step: 'out_proj projects the heads back to the model width → {{B,S,4096}}.',
  };

  // ---- MoE
  I.v0 = {
    title: 'Flatten to tokens', kind: 'op',
    what: 'The MoE block treats every token independently, so [B, S, 4096] is viewed as T = B·S rows.',
    io: { in: [['h', 'B,S,4096', 'bf16']], out: [['x', 'T,4096', 'bf16']] },
    step: 'The batch is flattened to T = B·S token rows {{T,4096}}.',
  };
  I.R = {
    title: 'Router', kind: 'route', prec: 'bf16',
    what: 'Chooses 10 of the 512 experts for each token and gives each a mixing weight. A single bias-free linear layer scores all experts, a softmax turns the scores into probabilities, the 10 largest are kept and renormalized so they sum to 1. The four boxes on the left show the steps.',
    formula: 'p = softmax(x · W<sub>g</sub><sup>T</sup>), &nbsp; idx = top-10(p), &nbsp; w = p[idx] / Σ p[idx]',
    io: { in: [['x', 'T,4096', 'bf16']], out: [['idx', 'T,10', 'int64'], ['w', 'T,10', 'bf16']] },
    weights: [{ n: 'W<sub>g</sub>', hf: HF('mlp.gate.weight'), shape: [512, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeTopKRouter', ref: 'top_v, idx = torch.topk(softmax(F.linear(h, self.weight)), 10); top_v /= top_v.sum(-1, keepdim=True)' },
    links: [['Open the Router lab', 'router']],
    step: 'The router scores all 512 experts and keeps the 10 best for each token.',
  };
  I.r1 = {
    title: 'Router logits', kind: 'gemm', prec: 'bf16',
    what: 'One GEMM of T rows against a [512 × 4096] matrix: one logit per expert and token. There is no bias.',
    formula: 'logits = x · W<sub>g</sub><sup>T</sup>',
    io: { in: [['x', 'T,4096', 'bf16']], out: [['logits', 'T,512', 'fp32']] },
    weights: [{ n: 'W<sub>g</sub>', hf: HF('mlp.gate.weight'), shape: [512, 4096], dt: 'bf16' }],
    step: 'Router logits: one score per expert → {{T,512}}.',
  };
  I.r2 = {
    title: 'Softmax over experts', kind: 'route',
    what: 'A softmax across all 512 experts, in fp32. Unlike DeepSeek-V3’s independent sigmoids, the experts compete: raising one expert’s probability lowers the others.',
    formula: 'p<sub>i</sub> = e<sup>logit<sub>i</sub></sup> / Σ<sub>j</sub> e<sup>logit<sub>j</sub></sup>',
    io: { in: [['logits', 'T,512', 'fp32']], out: [['p', 'T,512', 'fp32']] },
    step: 'Softmax turns the logits into probabilities over the 512 experts.',
  };
  I.r3 = {
    title: 'Top-10', kind: 'route',
    what: 'The 10 most probable experts are selected for each token (num_experts_per_tok = 10). The other 502 do no work for this token.',
    io: { in: [['p', 'T,512', 'fp32']], out: [['idx', 'T,10', 'int64'], ['p[idx]', 'T,10', 'fp32']] },
    step: 'Top-10: the 10 most probable experts are selected → idx {{T,10}}.',
  };
  I.r4 = {
    title: 'Renormalize', kind: 'route',
    what: 'The 10 kept probabilities are divided by their sum, so the mixing weights of a token always add up to 1. The code does this unconditionally.',
    formula: 'w<sub>k</sub> = p[idx<sub>k</sub>] / Σ<sub>k′</sub> p[idx<sub>k′</sub>]',
    io: { in: [['p[idx]', 'T,10', 'fp32']], out: [['w', 'T,10', 'bf16']] },
    step: 'The 10 probabilities are renormalized to sum to 1 → w {{T,10}}.',
  };
  I.D = {
    title: 'Dispatch', kind: 'comm',
    what: 'Each token’s vector is copied to its 10 experts. Expert i receives the n<sub>i</sub> rows routed to it; over the batch Σ n<sub>i</sub> = 10T. With experts spread over several GPUs this is an all-to-all exchange.',
    io: { in: [['x', 'T,4096', 'bf16'], ['idx', 'T,10', 'int64']], out: [['x<sub>i</sub>', 'n_i,4096', 'bf16']] },
    code: { hf: 'Qwen3_5MoeExperts.forward', ref: 'for each expert hit: current_state = hidden_states[token_idx]' },
    step: 'Each token is copied to its 10 experts; expert i gets n<sub>i</sub> rows.',
  };
  I.e1 = {
    title: 'Expert gate projection W<sub>gate,i</sub>', kind: 'gemm', prec: 'bf16',
    what: 'Gate projection of routed expert i, 4096 → 1024, run on only the n<sub>i</sub> rows routed to it. In the checkpoint the gate and up matrices of all experts are packed in one tensor [512, 2048, 4096]: rows 0–1023 of each expert are the gate, rows 1024–2047 the up projection. Costs below add up all experts: 10T rows in total; weight bytes count the expected number of distinct experts the batch touches.',
    formula: 'a = x<sub>i</sub> · W<sub>gate,i</sub><sup>T</sup>',
    io: { in: [['x<sub>i</sub>', 'n_i,4096', 'bf16']], out: [['a', 'n_i,1024', 'bf16']] },
    weights: [{ n: 'W<sub>gate,i</sub>', hf: HF('mlp.experts.gate_up_proj') + ' [i, :1024]', shape: [1024, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeExperts.gate_up_proj', ref: 'gate, up = F.linear(x, self.gate_up_proj[i]).chunk(2, dim=-1)' },
    step: 'Each selected expert runs its own small SwiGLU on n<sub>i</sub> rows.',
  };
  I.e3 = Object.assign({}, I.e1, {
    title: 'Expert up projection W<sub>up,i</sub>', formula: 'b = x<sub>i</sub> · W<sub>up,i</sub><sup>T</sup>',
    what: 'Up projection of routed expert i, 4096 → 1024: the second half of the packed gate_up_proj tensor. Engines run gate and up as one GEMM with 2,048 outputs.',
    io: { in: [['x<sub>i</sub>', 'n_i,4096', 'bf16']], out: [['b', 'n_i,1024', 'bf16']] },
    weights: [{ n: 'W<sub>up,i</sub>', hf: HF('mlp.experts.gate_up_proj') + ' [i, 1024:]', shape: [1024, 4096], dt: 'bf16' }],
    step: 'Gate and up projections of the expert {{n_i,1024}}.',
  });
  I.eact = {
    title: 'Expert SwiGLU', kind: 'op', prec: 'bf16',
    what: 'SiLU(a) ⊙ b on each expert’s rows, 1,024 wide.',
    io: { in: [['a, b', 'n_i,1024', 'bf16']], out: [['g', 'n_i,1024', 'bf16']] },
    step: 'SwiGLU inside the expert.',
  };
  I.e2 = Object.assign({}, I.e1, {
    title: 'Expert down projection W<sub>down,i</sub>', formula: 'E<sub>i</sub>(x<sub>i</sub>) = g · W<sub>down,i</sub><sup>T</sup>',
    what: 'Down projection of routed expert i, 1024 → 4096. Costs add up all experts, as for the gate projection.',
    io: { in: [['g', 'n_i,1024', 'bf16']], out: [['E<sub>i</sub>(x<sub>i</sub>)', 'n_i,4096', 'bf16']] },
    weights: [{ n: 'W<sub>down,i</sub>', hf: HF('mlp.experts.down_proj') + ' [i]', shape: [4096, 1024], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeExperts.down_proj', ref: 'F.linear(self.act_fn(gate) * up, self.down_proj[i])' },
    step: 'The expert projects back to 4096.',
  });
  I.C = {
    title: 'Combine', kind: 'comm',
    what: 'Scales each expert output by its routing weight and sums the 10 contributions of each token back in token order. With expert parallelism this is the return all-to-all.',
    formula: 'y[t] = Σ<sub>k=1..10</sub> w[t, k] · E<sub>idx[t, k]</sub>(x<sub>t</sub>)',
    io: { in: [['E<sub>i</sub>(x<sub>i</sub>)', 'n_i,4096', 'bf16'], ['w', 'T,10', 'bf16']], out: [['y', 'T,4096', 'bf16']] },
    code: { hf: 'Qwen3_5MoeExperts.forward', ref: 'final_hidden_states.index_add_(0, token_idx, weighted_output)' },
    step: 'Expert outputs are weighted and summed back per token → y {{T,4096}}.',
  };
  I.s1 = {
    title: 'Shared expert gate projection', kind: 'gemm', prec: 'bf16',
    what: 'The shared expert has the same shape as a routed one (4096 → 1024 → 4096) and is run for every token, which lets it hold common knowledge while the routed experts specialize.',
    io: { in: [['x', 'T,4096', 'bf16']], out: [['a', 'T,1024', 'bf16']] },
    weights: [{ n: 'W<sub>gate,s</sub>', hf: HF('mlp.shared_expert.gate_proj.weight'), shape: [1024, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeSparseMoeBlock.shared_expert (Qwen3_5MoeMLP)' },
    step: 'In parallel, every token runs through the shared expert.',
  };
  I.s3 = Object.assign({}, I.s1, { title: 'Shared expert up projection', io: { in: [['x', 'T,4096', 'bf16']], out: [['b', 'T,1024', 'bf16']] },
    weights: [{ n: 'W<sub>up,s</sub>', hf: HF('mlp.shared_expert.up_proj.weight'), shape: [1024, 4096], dt: 'bf16' }], step: 'Shared expert: gate and up projections {{T,1024}}.' });
  I.sact = { title: 'Shared expert SwiGLU', kind: 'op', prec: 'bf16', what: 'SiLU(a) ⊙ b, 1,024 wide.', io: { in: [['a, b', 'T,1024', 'bf16']], out: [['g', 'T,1024', 'bf16']] }, step: 'Shared expert SwiGLU.' };
  I.s2 = Object.assign({}, I.s1, { title: 'Shared expert down projection', what: 'Projects the shared expert back to 4096.',
    io: { in: [['g', 'T,1024', 'bf16']], out: [['E<sub>s</sub>(x)', 'T,4096', 'bf16']] },
    weights: [{ n: 'W<sub>down,s</sub>', hf: HF('mlp.shared_expert.down_proj.weight'), shape: [4096, 1024], dt: 'bf16' }], step: 'The shared expert output E<sub>s</sub>(x) {{T,4096}}.' });
  I.sg = {
    title: 'Shared-expert gate', kind: 'gemm', prec: 'bf16',
    what: 'A single row of 4,096 weights gives one scalar per token; its sigmoid decides how much of the shared expert’s output this token receives. DeepSeek-V3 always adds its shared expert with weight 1; Qwen lets every token choose.',
    formula: 'gate = σ(x · w<sup>T</sup>) ∈ (0, 1)',
    io: { in: [['x', 'T,4096', 'bf16']], out: [['gate', 'T,1', 'bf16']] },
    weights: [{ n: 'w', hf: HF('mlp.shared_expert_gate.weight'), shape: [1, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeSparseMoeBlock.shared_expert_gate', ref: 'F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_expert_output' },
    step: 'A one-row projection and a sigmoid give each token a gate for the shared expert {{T,1}}.',
  };
  I.smul = {
    title: 'Gate the shared expert', kind: 'op', prec: 'bf16',
    what: 'The shared expert’s output is scaled by the token’s scalar gate.',
    formula: 'z = gate ⊙ E<sub>s</sub>(x)',
    io: { in: [['E<sub>s</sub>(x)', 'T,4096', 'bf16'], ['gate', 'T,1', 'bf16']], out: [['z', 'T,4096', 'bf16']] },
    step: 'The shared output is scaled by its gate → z {{T,4096}}.',
  };
  I.F = {
    title: 'Routed + shared', kind: 'op', prec: 'bf16',
    what: 'ffn_out = y + z, reshaped back to [B, S, 4096].',
    io: { in: [['y', 'T,4096', 'bf16'], ['z', 'T,4096', 'bf16']], out: [['ffn_out', 'B,S,4096', 'bf16']] },
    code: { hf: 'Qwen3_5MoeSparseMoeBlock.forward', ref: 'expert_output = expert_output + shared_expert_output' },
    step: 'Routed and shared outputs are added → ffn_out {{B,S,4096}}.',
  };
  I.plus2 = {
    title: 'Residual add after the FFN', kind: 'plus', prec: 'bf16',
    what: 'x<sub>out</sub> = x<sub>mid</sub> + ffn_out. The result is the input of the next layer.',
    io: { in: [['x<sub>mid</sub>', 'B,S,4096', 'bf16'], ['ffn_out', 'B,S,4096', 'bf16']], out: [['x<sub>out</sub>', 'B,S,4096', 'bf16']] },
    step: 'Second residual add: x<sub>out</sub> = x<sub>mid</sub> + ffn_out.',
  };
  I.xout = {
    title: 'x<sub>out</sub> · to the next layer', kind: 'io',
    what: 'The updated residual stream. It enters layer i+1, or the final RMSNorm after layer 59.',
    io: { out: [['x<sub>out</sub>', 'B,S,4096', 'bf16']] },
    step: 'The layer is done: x<sub>out</sub> {{B,S,4096}} goes to the next layer.',
  };

  // ---- overview
  I.tok = {
    title: 'Token ids', kind: 'io',
    what: 'B sequences of S token ids from a vocabulary of 248,320 entries. Prefill feeds the whole prompt (S = prompt length). Each decode step feeds one new token per sequence (S = 1).',
    io: { out: [['tokens', 'B,S', 'int64']] },
    step: 'Token ids {{B,S}} enter the model.',
  };
  I.emb = {
    title: 'Embedding', kind: 'g16', prec: 'bf16',
    what: 'A lookup table [248320 × 4096] in bf16: each id selects one row. No FLOPs, only a gather of T rows of 8.2 kB. It is not tied to the LM head and there is no embedding scaling.',
    io: { in: [['tokens', 'B,S', 'int64']], out: [['x<sub>0</sub>', 'B,S,4096', 'bf16']] },
    weights: [{ n: 'E', hf: 'model.language_model.embed_tokens.weight', shape: [248320, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeTextModel.embed_tokens' },
    step: 'Each id picks its 4096-dim embedding row → {{B,S,4096}}.',
  };
  I.vis = {
    title: 'Vision encoder', kind: 'stack',
    what: 'Qwen3.5 is natively multimodal. Images and video frames go through a 27-layer Vision Transformer (width 1152, 16 heads, patch 16, 2 × 2 spatial merge, 2-frame temporal patch) and a merger that outputs 4096-dim vectors. This explorer covers the text decoder; the vision tower is shown only as an input.',
    notes: ['Vision tokens get 3-D positions (time, height, width); the 32 RoPE frequencies of the attention layers are shared between the three axes.',
      'The vision tower’s weights are not included in the 397B figure.'],
    step: 'Optional: a ViT turns images or video into 4096-dim tokens.',
  };
  I.mix = {
    title: 'Splice vision tokens', kind: 'op',
    what: 'Placeholder positions in the token sequence (image and video pad tokens) are overwritten with the vision encoder’s output vectors. From here on the decoder treats every position the same way. For a text-only prompt this step does nothing.',
    io: { in: [['x<sub>0</sub>', 'B,S,4096', 'bf16']], out: [['x<sub>0</sub>', 'B,S,4096', 'bf16']] },
    code: { hf: 'Qwen3_5MoeModel.forward', ref: 'inputs_embeds.masked_scatter(image_mask, image_embeds)' },
    step: 'Image and video tokens, if any, replace their placeholders in the sequence.',
  };
  I.stack_lin = {
    title: 'Gated DeltaNet layers', kind: 'stack',
    what: 'Three of every four layers (45 in total) mix tokens with a Gated DeltaNet: a linear-attention block that folds the whole past into a fixed-size state instead of keeping every token. Each is followed by the MoE FFN. ' + pm(P.linLayer) + ' parameters each. Double-click the block (or use the DeltaNet layer tab) to see every operation.',
    io: { in: [['x', 'B,S,4096', 'bf16']], out: [['x', 'B,S,4096', 'bf16']] },
    links: [['Open the DeltaNet layer', 'linear']], multiplier: 'all 45 layers',
    step: 'Three Gated DeltaNet layers: each updates a fixed-size memory, then runs the MoE FFN.',
  };
  I.stack_full = {
    title: 'Gated attention layers', kind: 'stack',
    what: 'Every fourth layer (layers 3, 7, …, 59; 15 in total) is ordinary softmax attention over the full context, with grouped-query heads, QK-norm, partial RoPE and a sigmoid output gate, followed by the same MoE FFN. These layers keep a K/V cache that grows with the context and give the model exact access to any earlier token. Double-click to open.',
    io: { in: [['x', 'B,S,4096', 'bf16']], out: [['x', 'B,S,4096', 'bf16']] },
    links: [['Open the attention layer', 'full']], multiplier: 'all 15 layers',
    step: 'One gated attention layer closes the block: softmax attention over all L tokens, then the MoE FFN.',
  };
  I.kvbank = {
    title: 'Inference cache', kind: 'mem',
    what: 'Everything carried from one decode step to the next. The 15 attention layers keep K and V for every token: 30.7 kB per token. The 45 DeltaNet layers keep a state of fixed size: 193 MB per sequence, however long the context. Below about 6,300 tokens the fixed state is the larger part; beyond that the K/V cache dominates, but it grows four times more slowly than it would if all 60 layers were attention.',
    io: { out: [['DeltaNet state, per layer', 'B,64,128,128', 'fp32'], ['K and V, per attention layer', 'B,4,L,256', 'bf16']] },
    cache: c => M.cacheBytes(c.B, c.L),
    occ: c => 'in total for B = ' + c.B + ' × L = ' + F.int(c.L) + ': ' + F.si(M.kvBytes(c.B, c.L), 'B') + ' of K/V in 15 layers + ' + F.si(M.stateBytes(c.B), 'B') + ' of DeltaNet state in 45 layers.',
    links: [['Compare cache layouts', 'memory']],
    step: 'The cache: a fixed-size state for 45 layers and a growing K/V cache for 15.',
  };
  I.fn = {
    title: 'Final RMSNorm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm in the (1 + γ) form on the output of layer 59, before the LM head.',
    io: { in: [['h<sub>59</sub>', 'B,S,4096', 'bf16']], out: [['h', 'B,S,4096', 'bf16']] },
    weights: [{ n: 'γ', hf: 'model.language_model.norm.weight', shape: [4096], dt: 'bf16' }],
    step: 'Final RMSNorm.',
  };
  I.last = {
    title: 'Keep the last position', kind: 'op',
    what: 'Only the last position of each sequence is needed to predict the next token. A prefill therefore yields one next-token distribution per sequence, just like a decode step.',
    io: { in: [['h', 'B,S,4096', 'bf16']], out: [['h', 'B,4096', 'bf16']] },
    code: { hf: 'GenerationMixin', ref: 'logits[:, -1, :]' },
    step: 'Only the last position is needed to predict the next token → {{B,4096}}.',
  };
  I.head = {
    title: 'LM head', kind: 'g16', prec: 'bf16',
    what: 'Projects the final hidden state onto the 248,320-entry vocabulary. It is a separate matrix from the embedding (tie_word_embeddings = false) and, at 2.03 GB in bf16, the largest single matrix in the model.',
    formula: 'logits = h · W<sub>head</sub><sup>T</sup>',
    io: { in: [['h', 'B,4096', 'bf16']], out: [['logits', 'B,248320', 'fp32']] },
    weights: [{ n: 'W<sub>head</sub>', hf: 'lm_head.weight', shape: [248320, 4096], dt: 'bf16' }],
    code: { hf: 'Qwen3_5MoeForConditionalGeneration.lm_head' },
    step: 'The LM head scores all 248,320 tokens → logits {{B,248320}}.',
  };
  I.sample = {
    title: 'Sampling', kind: 'route',
    what: 'logits → softmax with a temperature → top-k and top-p filtering → one token id per sequence. The model’s generation_config suggests temperature 0.6, top-p 0.95 and top-k 20.',
    io: { in: [['logits', 'B,248320', 'fp32']], out: [['token', 'B', 'int64']] },
    code: { hf: 'GenerationMixin' },
    step: 'One token is sampled per sequence.',
  };
  I.next = {
    title: 'Next token', kind: 'io',
    what: 'The new token is appended to each sequence. The next decode step feeds it back in: the attention layers append one K/V row each, the DeltaNet layers rewrite their state in place.',
    io: { out: [['token', 'B', 'int64']] },
    step: 'The new token {{B}} is ready.',
  };
  const MTPNOTE = 'The wiring of the MTP head is inferred here from the checkpoint’s tensor names (mtp.*) and from how vLLM and SGLang use it; Hugging Face transformers ignores these weights.';
  I.m_tok = { title: 'Token t+1', kind: 'io', what: 'The token the main model just produced. The MTP head embeds it to draft the token after it.', io: { out: [['token', 'B,S', 'int64']] }, step: 'MTP (optional): it takes the token just produced…' };
  I.m_emb = { title: 'Embedding (shared)', kind: 'g16', prec: 'bf16', what: 'The MTP head reuses the main embedding table (mtp_use_dedicated_embeddings = false).', io: { in: [['token', 'B,S', 'int64']], out: [['e', 'B,S,4096', 'bf16']] }, step: '…embeds it with the main embedding table…' };
  I.m_enorm = { title: 'RMSNorm · pre_fc_norm_embedding', kind: 'op', prec: 'bf16', what: 'RMSNorm on the embedding of token t+1. ' + MTPNOTE, weights: [{ n: 'γ', hf: 'mtp.pre_fc_norm_embedding.weight', shape: [4096], dt: 'bf16' }], io: { in: [['e', 'B,S,4096', 'bf16']], out: [['ê', 'B,S,4096', 'bf16']] }, step: '…normalizes the embedding…' };
  I.m_hnorm = { title: 'RMSNorm · pre_fc_norm_hidden', kind: 'op', prec: 'bf16', what: 'RMSNorm on the main model’s final hidden state for token t. ' + MTPNOTE, weights: [{ n: 'γ', hf: 'mtp.pre_fc_norm_hidden.weight', shape: [4096], dt: 'bf16' }], io: { in: [['h<sub>t</sub>', 'B,S,4096', 'bf16']], out: [['ĥ', 'B,S,4096', 'bf16']] }, step: '…and the main model’s hidden state for token t.' };
  I.m_cat = { title: 'Concatenate', kind: 'op', what: 'Joins the two normalized 4096-dim vectors into one 8,192-dim vector per token.', io: { out: [['[ê ; ĥ]', 'B,S,8192', 'bf16']] }, step: 'Both are concatenated → {{B,S,8192}}.' };
  I.m_proj = { title: 'mtp.fc', kind: 'gemm', prec: 'bf16', what: 'A linear projection [4096 × 8192] back to the model width.', weights: [{ n: 'W<sub>fc</sub>', hf: 'mtp.fc.weight', shape: [4096, 8192], dt: 'bf16' }], io: { in: [['x', 'B,S,8192', 'bf16']], out: [['h′', 'B,S,4096', 'bf16']] }, step: 'mtp.fc mixes them back to 4096.' };
  I.m_block = { title: 'MTP Transformer layer', kind: 'stack', what: 'One more gated attention + MoE layer with the same shapes as layers 3, 7, … (' + pm(P.fullLayer) + ' parameters) and its own K/V cache. In the checkpoint its experts are stored one tensor per expert rather than packed.', io: { in: [['h′', 'B,S,4096', 'bf16']], out: [['h″', 'B,S,4096', 'bf16']] }, links: [['Open the attention layer', 'full']], step: 'One extra gated attention + MoE layer…' };
  I.m_norm = { title: 'RMSNorm · mtp.norm', kind: 'op', prec: 'bf16', what: 'Final norm of the MTP branch.', weights: [{ n: 'γ', hf: 'mtp.norm.weight', shape: [4096], dt: 'bf16' }], io: { in: [['h″', 'B,S,4096', 'bf16']], out: [['h', 'B,S,4096', 'bf16']] }, step: '…a final norm…' };
  I.m_head = { title: 'LM head (shared)', kind: 'g16', prec: 'bf16', what: 'The MTP branch reuses the main LM head; the checkpoint holds no separate copy.', io: { in: [['h', 'B,4096', 'bf16']], out: [['logits', 'B,248320', 'fp32']] }, step: '…and the shared LM head.' };
  I.m_out = { title: 'Draft for token t+2', kind: 'io', what: 'A distribution for the token after next. Serving engines use it for speculative decoding: the drafted token is checked by the main model in its next step, and when it is accepted two tokens come out of one step.', io: { out: [['logits', 'B,248320', 'fp32']] }, step: 'The draft for token t+2, verified by the main model in the next step.' };

  // ---- groups
  I.g_attn = {
    title: 'Gated attention', kind: 'group',
    what: 'Softmax attention over the whole context, used in every fourth layer. Thirty-two query heads of 256 dims share two key/value heads (grouped-query attention). Queries and keys are RMS-normalized (QK-norm), the first 64 dims of each head carry RoPE, and the output is multiplied by a sigmoid gate computed from the current token.',
    notes: ['104.9M parameters per layer; the query + gate projection is 67.1M of them.',
      'Cache: 1,024 bf16 values per token per layer (K and V for 2 heads).',
      'This block gives exact, content-addressed access to any earlier token. The DeltaNet layers in between cannot do that; they hold a compressed summary.'],
    links: [['Open the Attention lab', 'attention']],
  };
  I.g_gdn = {
    title: 'Gated DeltaNet (linear attention)', kind: 'group',
    what: 'The token mixer of 45 layers. Instead of comparing each query with every earlier key, each head keeps a 128 × 128 matrix that maps keys to values and is rewritten by every token with the delta rule: first see what the memory returns for the new key, then store only the difference. Two learned gates per head control how strongly a token writes (β) and how fast the memory fades (α). Reading is a single matrix-vector product, so the cost per token does not depend on the context length.',
    notes: ['118.0M parameters per layer.',
      'State: 64 heads × 128 × 128 fp32 values plus a small convolution state, 4.29 MB per sequence per layer.',
      'From Gated Delta Networks (Yang, Kautz, Hatamizadeh, 2024), first used by Qwen in Qwen3-Next.'],
    links: [['Open the DeltaNet lab', 'delta']],
  };
  I.g_rule = Object.assign({}, I.kern, { title: 'Gated delta rule', kind: 'group', io: undefined });
  I.g_moe = {
    title: 'MoE FFN', kind: 'group',
    what: 'The feed-forward half of every layer. 512 routed experts, each a SwiGLU FFN of width 1,024, plus one shared expert that every token uses through a learned gate. A softmax router picks 10 routed experts per token, so each token runs 11 small FFNs drawn from a pool of 6.46B parameters while touching only 138M of them.',
    notes: ['6.46B parameters per layer: 512 × 12.6M routed + 12.6M shared + 2.1M router. 98% of the model’s weights are routed experts.',
      'There is no dense FFN anywhere in the model.',
      'Expert parallelism spreads experts over GPUs; dispatch and combine are all-to-all exchanges.'],
    links: [['Open the Router lab', 'router']],
  };
  I.g_router = Object.assign({}, I.R, { title: 'Router detail', kind: 'group', io: undefined, weights: undefined });
  I.g_exp = {
    title: 'Routed expert i', kind: 'group',
    what: 'One of 512 SwiGLU FFNs with identical shapes (12.6M parameters each). An expert only processes the rows routed to it, so its GEMMs have n<sub>i</sub> rows: 10T / 512 on average and zero for unused experts.',
  };
  I.g_shared = {
    title: 'Shared expert', kind: 'group',
    what: 'An eleventh expert with the same shapes that every token goes through. Its output is scaled by a per-token sigmoid gate before it is added to the routed output.',
  };
  I.g_blk = {
    title: 'The repeating block', kind: 'group',
    what: 'The 60 layers are 15 copies of one pattern: three Gated DeltaNet layers followed by one gated attention layer (full_attention_interval = 4). Every layer, of either kind, ends with the same MoE FFN. The model card writes this as 15 × (3 × (Gated DeltaNet → MoE) → 1 × (Gated Attention → MoE)).',
    notes: ['Attention layers are layers 3, 7, 11, …, 59.'],
  };
  I.g_mtp = {
    title: 'Multi-Token Prediction head', kind: 'group',
    what: 'Trained to predict the token after next. It is optional at inference: vLLM and SGLang use it as a draft head for speculative decoding, where it proposes token t+2 and the main model verifies the proposal in its next step. Hugging Face transformers skips these weights when loading.',
    notes: ['Its own weights: ' + pm(P.mtpOwn) + ' (one attention + MoE layer, mtp.fc and three norms). It shares the embedding and the LM head.', MTPNOTE],
  };

  // =====================================================================================
  // Walkthroughs
  // =====================================================================================
  const MOE_STEPS = [['v0'], ['R'], ['r1'], ['r2'], ['r3'], ['r4'], ['D'], ['e1', 'e3'], ['eact'], ['e2'], ['C'],
    ['s1', 's3'], ['sact'], ['s2'], ['sg'], ['smul'], ['F'], ['plus2'], ['xout']];
  function steps(view) {
    if (view === 'overview') {
      return [['tok'], ['emb'], ['vis'], ['mix'], ['stack_lin'], ['stack_full'], ['kvbank'], ['fn'], ['last'], ['head'], ['sample'], ['next'],
        ['m_tok', 'm_hnorm'], ['m_emb'], ['m_enorm'], ['m_cat'], ['m_proj'], ['m_block'], ['m_norm'], ['m_head'], ['m_out'],
        { ids: ['tok'], loop: true }];
    }
    const mix = view === 'linear'
      ? [['xin'], ['n1'], ['wqkv'], ['cst'], ['conv'], ['silu'], ['split'], ['ql2', 'kl2'], ['wb'], ['beta'], ['wa'], ['alpha'], ['kern'], ['st'],
         ['d1'], ['d2'], ['d3'], ['d4'], ['d5'], ['wz'], ['gn'], ['lflat'], ['lout'], ['plus1'], ['n2']]
      : [['xin'], ['n1'], ['wq'], ['qsp'], ['gt'], ['qn'], ['qrope'], ['wk'], ['kn'], ['krope'], ['kc'], ['wv'], ['vv'], ['vc'],
         ['sc'], ['scale'], ['smax'], ['pv'], ['flat'], ['gmul'], ['wo'], ['plus1'], ['n2']];
    return mix.concat(MOE_STEPS);
  }

  const headline = {
    overview: 'Qwen3.5-397B-A17B at a glance',
    linear: 'Gated DeltaNet layer',
    full: 'Gated attention layer',
  };
  const intro = {
    overview: 'Qwen3.5-397B-A17B is a 60-layer decoder with 397B parameters, of which about 17B are used for each token. It is a hybrid: three of every four layers mix tokens with a Gated DeltaNet (linear attention with a fixed-size memory) and every fourth layer with ordinary softmax attention. Every layer ends in a Mixture-of-Experts FFN with 512 experts. Click a block for its description, shapes and cost; double-click a layer stack to open it.',
    linear: 'One Gated DeltaNet layer, the layout of 45 of the 60 layers (0, 1, 2, 4, 5, 6, …). Pre-norm residual structure: x = x + DeltaNet(RMSNorm(x)), then x = x + MoE(RMSNorm(x)). The mixer keeps a 128 × 128 memory per head instead of a KV cache. Every arrow carries its tensor shape; switch Shapes to Numbers to see the sizes for the current batch and context.',
    full: 'One gated attention layer, the layout of layers 3, 7, …, 59. Softmax attention with 32 query heads sharing 2 key/value heads, QK-norm, RoPE on a quarter of each head and a sigmoid output gate. The MoE FFN below is identical to the one in the DeltaNet layers.',
  };
  function tiles(v, c) {
    if (v === 'overview') {
      return [[pm(P.total), 'parameters (text decoder)'], [pm(P.active), 'used per token'],
        ['60', 'layers: 45 DeltaNet + 15 attention'], [F.si(M.cacheBytes(c.B, c.L), 'B'), 'cache at the current B and L']];
    }
    const lc = layerCost(v, c);
    return [[pm(v === 'linear' ? P.linLayer : P.fullLayer), 'parameters per layer'],
      [pm(v === 'linear' ? P.linLayerActive : P.fullLayerActive), 'used per token'],
      [F.si(lc.flops, 'FLOP'), 'this layer, current settings'], [F.si(lc.w, 'B'), 'weights read this step']];
  }
  function counter(id, t) {
    const i = Math.min(C.blocks - 1, Math.floor(t * C.blocks));
    return id === 'stack_lin' ? 'block ' + (i + 1) + '/15 · layers ' + 4 * i + '–' + (4 * i + 2) : 'block ' + (i + 1) + '/15 · layer ' + (4 * i + 3);
  }

  window.QW35_GRAPH = { views, info: I, cost: COST, steps, intro, headline, tiles, counter, multiplier, layerCost, layerOps, mixerCost, coreFlops };
})();
