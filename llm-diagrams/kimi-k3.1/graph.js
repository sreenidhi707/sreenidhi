/* Kimi K3.1 inference explorer: diagram views (nodes, edges, groups), block descriptions, costs, walkthroughs.
   Coordinates are canvas pixels; node x/y are top-left corners. Labels may contain {{shape}} templates.
   Weights are written [in × out] and applied as y = x · W; the side panel also lists the checkpoint's [out, in].
   Nodes with v: 'decode' or v: 'prefill' are dimmed in the other phase. */
(function () {
  'use strict';
  const M = window.KK31, C = M.C, P = M.P, K = M.cost, F = M.fmt;

  const lbl = (t, ...m) => '<div class="t">' + t + '</div>' + m.map(x => '<div class="m">' + x + '</div>').join('');
  const N = (id, cx, y, w, h, cat, label, o) => Object.assign({ id, x: cx - w / 2, y, w, h, cat, label }, o || {});
  const NX = (id, x, y, w, h, cat, label, o) => Object.assign({ id, x, y, w, h, cat, label }, o || {});
  const G = (id, x, y, w, h, title, o) => Object.assign({ id, x, y, w, h, title, group: true }, o || {});
  const E = (from, to, label, o) => Object.assign({ from, to, label: label || '' }, o || {});
  const pm = F.params;
  const LANE_P = 140;      // partial-sum lane (left); the block lane (right) depends on the view

  // =====================================================================================
  // Skeleton: Attention Residuals instead of a residual stream
  // =====================================================================================
  function skeleton(yP, mixerOut, yEnd, LANE_B) {
    const yAr2 = yP + 100, yN2 = yP + 210;
    return {
      nodes: [
        N('pin', 640, 40, 500, 34, 'io', 'p {{B,S,7168}} · partial sum from layer i−1'),
        N('blk', 1440, 40, 600, 34, 'io', 'blocks b<sub>0</sub> … b<sub>n−1</sub> {{n,B,S,7168}} · finished depth blocks'),
        N('dot1', 640, 96, 10, 10, 'dot', ''),
        N('ar1', 825, 126, 660, 88, 'route', lbl('AttnRes · attention over depth, before the mixer',
          'α = softmax over the n+1 sources of w<sub>l</sub> · RMSNorm(v)', 'h = Σ α<sub>i</sub> v<sub>i</sub> with v ∈ {b<sub>0</sub>, …, b<sub>n−1</sub>, p} → {{B,S,7168}}')),
        NX('bnd', 20, 236, 240, 84, 'op', lbl('block boundary', 'if i mod 12 = 0:', 'append p to the blocks, p ← 0')),
        N('n1', 825, 250, 380, 48, 'op', lbl('RMSNorm · input_layernorm', 'γ [7168] · ε = 1e-5')),
        N('plus1', 825, yP, 36, 36, 'plus', '+'),
        N('dot2', 825, yP + 66, 10, 10, 'dot', ''),
        N('ar2', 825, yAr2, 660, 84, 'route', lbl('AttnRes · attention over depth, before the FFN',
          'same rule, its own query w<sub>l</sub>′ · sources {b<sub>0</sub>, …, b<sub>n−1</sub>, p}', 'h′ → {{B,S,7168}}')),
        N('n2', 825, yN2, 380, 48, 'op', lbl('RMSNorm · post_attention_layernorm', 'γ [7168] · ε = 1e-5')),
        N('plus2', 825, yEnd, 36, 36, 'plus', '+'),
        N('xout', 640, yEnd + 80, 500, 34, 'io', 'p {{B,S,7168}} · to layer i+1'),
        N('bout', 1440, yEnd + 80, 600, 34, 'io', 'blocks (one more after a boundary) · to layer i+1'),
      ],
      groups: [],
      edges: [
        E('pin', 'dot1', '', { noArrow: true }),
        E('dot1', 'ar1', 'p', { t: [0.25, 0], lp: [690, 112] }),
        E('blk', 'ar1', 'blocks {{n,B,S,7168}}', { f: [0.25, 1], t: [0.75, 0], lp: [1300, 112] }),
        E('dot1', 'bnd', 'p', { f: [0, 0.5], t: [0.5, 0], pts: [[LANE_P, 101]], lp: [LANE_P, 170] }),
        E('ar1', 'n1', 'h {{B,S,7168}}', { lp: [940, 232] }),
        E(mixerOut, 'plus1', 'a {{B,S,7168}} · mixer output', { lp: [825, yP - 23] }),
        E('bnd', 'plus1', 'p (or 0 just after a boundary)', { cls: 'res', f: [0.5, 1], t: [0, 0.5], pts: [[LANE_P, yP + 18]], lp: [LANE_P, (yP + 320) / 2] }),
        E('plus1', 'dot2', 'p ← p + a', { noArrow: true, lp: [900, yP + 52] }),
        E('dot2', 'ar2', '', {}),
        E('blk', 'ar2', 'blocks', { cls: 'res', f: [1, 0.5], t: [1, 0.5], pts: [[LANE_B, 57], [LANE_B, yAr2 + 42]], lp: [LANE_B, 600] }),
        E('ar2', 'n2', 'h′ {{B,S,7168}}', { lp: [940, yAr2 + 97] }),
        E('dot2', 'plus2', 'p', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[LANE_P, yP + 71], [LANE_P, yEnd + 18]], lp: [LANE_P, (yP + yEnd) / 2 + 200] }),
        E('plus2', 'xout', 'p ← p + m', { f: [0.5, 1], t: [0.5, 0], lp: [760, yEnd + 58] }),
        E('blk', 'bout', '', { cls: 'res', f: [1, 0.5], t: [1, 0.5], pts: [[LANE_B, 57], [LANE_B, yEnd + 97]] }),
      ],
    };
  }

  // =====================================================================================
  // Kimi Delta Attention (69 layers: 0, 1, 2, 4, 5, 6, …)
  // =====================================================================================
  function kdaPart() {
    const nodes = [
      N('wq', 470, 380, 200, 70, 'gemm', lbl('q_proj', 'W [7168 × 12288] bf16', '88.1M params')),
      N('wk', 690, 380, 200, 70, 'gemm', lbl('k_proj', 'W [7168 × 12288] bf16', '88.1M params')),
      N('wv', 910, 380, 200, 70, 'gemm', lbl('v_proj', 'W [7168 × 12288] bf16', '88.1M params')),
      N('fa', 1130, 380, 200, 70, 'gemm', lbl('f_a_proj · decay, down', 'W [7168 × 128] bf16', '0.9M params')),
      N('wb', 1350, 380, 200, 70, 'gemm', lbl('b_proj · write strength', 'W [7168 × 96] bf16', '0.7M params')),
      N('wg', 1570, 380, 200, 70, 'gemm', lbl('g_proj · output gate', 'W [7168 × 12288] bf16', '88.1M params')),
      NX('cst', 215, 486, 140, 70, 'mem', lbl('conv state', '3 × {{B,12288,3}}', 'bf16')),
      N('cq', 470, 490, 200, 62, 'g16', lbl('ShortConv + SiLU', 'kernel 4 · [12288 × 1 × 4] fp32')),
      N('ck', 690, 490, 200, 62, 'g16', lbl('ShortConv + SiLU', 'kernel 4 · [12288 × 1 × 4] fp32')),
      N('cv', 910, 490, 200, 62, 'g16', lbl('ShortConv + SiLU', 'kernel 4 · [12288 × 1 × 4] fp32')),
      N('fb', 1130, 490, 200, 62, 'gemm', lbl('f_b_proj · decay, up', 'W [128 × 12288] bf16 · 1.6M')),
      N('beta', 1350, 490, 200, 62, 'op', lbl('β = σ(b)', 'per head → {{B,S,96}}')),
      N('ql2', 470, 590, 200, 62, 'op', lbl('L2-normalize · × 128<sup>−½</sup>', 'q {{B,S,96,128}}')),
      N('kl2', 690, 590, 200, 62, 'op', lbl('L2-normalize', 'k {{B,S,96,128}}')),
      N('alpha', 1130, 584, 220, 78, 'op', lbl('decay gate, per channel', 'g = −5 · σ(e<sup>A</sup> ⊙ (z + dt_bias))', 'α = e<sup>g</sup> ∈ (0.0067, 1) · {{B,S,96,128}}')),
      NX('kern', 250, 700, 1230, 50, 'op', lbl('KDA kernel · fp32 · 96 independent heads (chunk_kda for prefill, fused_recurrent_kda for decode)',
        'q, k, v {{B,S,96,128}} · α {{B,S,96,128}} · β {{B,S,96}}')),
      N('d1', 825, 815, 560, 52, 'mm', lbl('1 · decay &nbsp; S ← Diag(α<sub>t</sub>) · S', 'each of the 128 key rows fades at its own rate')),
      N('d2', 825, 897, 560, 52, 'mm', lbl('2 · recall &nbsp; v̂ = S<sup>T</sup> k<sub>t</sub>', 'what the memory returns for the new key → {{B,96,128}}')),
      N('d3', 825, 979, 560, 52, 'op', lbl('3 · error &nbsp; δ = β<sub>t</sub> · (v<sub>t</sub> − v̂)', 'the part of the new value the memory did not predict')),
      N('d4', 825, 1061, 560, 52, 'mm', lbl('4 · write &nbsp; S ← S + k<sub>t</sub> ⊗ δ', 'rank-1 update: one outer product per head')),
      N('d5', 825, 1143, 560, 52, 'mm', lbl('5 · read &nbsp; õ<sub>t</sub> = S<sup>T</sup> q<sub>t</sub>', 'query the updated memory → {{B,S,96,128}}')),
      NX('st', 280, 880, 240, 190, 'mem', lbl('recurrent state S', '{{B,96,128,128}} fp32', '1,572,864 values', '6.29 MB per sequence', 'fixed size: no L dimension')),
      NX('lnote_dec', 1160, 780, 300, 120, 'note', '<b>Decode.</b> Exactly these five steps, once per new token, for each of the 96 heads. The state is read, updated in place and written back. Nothing here depends on the context length.', { v: 'decode' }),
      NX('lnote_pre', 1160, 910, 300, 210, 'note', '<b>Prefill.</b> The same recurrence is evaluated 64 tokens at a time (chunk_kda): inside a chunk all tokens are processed in parallel with matrix products (the WY / UT transform); the state is carried from chunk to chunk. FlashKDA overlaps the two, and long prompts are split across SMs and across GPUs (KDA context parallelism).', { v: 'prefill' }),
      NX('lnote1', 1640, 480, 270, 180, 'note', '<b>No position encoding anywhere.</b> K3.1 uses no RoPE in any layer (NoPE). Word order reaches the model only through the KDA layers: the recurrence writes tokens one after another, older writes fade, and the short convolutions mix the last four positions.'),
      NX('lnote2', 1640, 680, 270, 190, 'note', '<b>KDA versus Gated DeltaNet.</b> Gated DeltaNet fades a head’s whole memory with one scalar per token. KDA gives each of the 128 key channels its own decay, chosen per token by a rank-128 projection, so one head can hold some features for thousands of tokens and drop others at once.'),
      NX('lnote3', 1640, 890, 270, 150, 'note', '<b>Bounded decay.</b> K3.1 keeps the log-decay inside (−5, 0). Over a 16-token tile the cumulative decay then stays within bf16 range, so every tile of the chunked kernel runs on Tensor Cores.'),
      N('gn', 825, 1240, 560, 70, 'op', lbl('gated RMSNorm, per head · o_norm', 'RMSNorm(õ) ⊙ γ ⊙ σ(g) · γ [128] fp32', '→ {{B,S,96,128}}')),
      N('lflat', 825, 1335, 300, 40, 'op', lbl('flatten heads → {{B,S,12288}}')),
      N('lout', 825, 1405, 340, 70, 'gemm', lbl('o_proj · output projection', 'W [12288 × 7168] bf16', '88.1M params')),
    ];
    const groups = [
      G('g_kda', 200, 330, 1720, 1175, 'Kimi Delta Attention (KDA) · 96 heads × 128 · channel-wise decay · a fixed-size state instead of a KV cache'),
      G('g_rule', 260, 775, 880, 435, 'Delta rule with channel-wise decay · one 128 × 128 memory per head, fp32', { dashed: true }),
    ];
    const bus = 316;
    const edges = [
      E('n1', 'wq', 'h {{B,S,7168}}', { pts: [[825, bus], [470, bus]], lp: [590, bus] }),
      E('n1', 'wk', '', { pts: [[825, bus], [690, bus]] }),
      E('n1', 'wv', '', { pts: [[825, bus], [910, bus]] }),
      E('n1', 'fa', '', { pts: [[825, bus], [1130, bus]] }),
      E('n1', 'wb', '', { pts: [[825, bus], [1350, bus]] }),
      E('n1', 'wg', 'h {{B,S,7168}}', { pts: [[825, bus], [1570, bus]], lp: [1460, bus] }),
      E('wq', 'cq', ''), E('wk', 'ck', ''), E('wv', 'cv', '{{B,S,12288}}', { lp: [1000, 470] }),
      E('cst', 'cq', '', { cls: 'dash bi', f: [1, 0.5], t: [0, 0.5] }),
      E('cq', 'ql2', ''), E('ck', 'kl2', ''),
      E('fa', 'fb', '{{B,S,128}}', { lp: [1186, 470] }),
      E('fb', 'alpha', ''),
      E('wb', 'beta', ''),
      E('ql2', 'kern', 'q', { ta: 470, lp: [492, 676] }),
      E('kl2', 'kern', 'k', { ta: 690, lp: [712, 676] }),
      E('cv', 'kern', 'v {{B,S,96,128}}', { ta: 910, lp: [910, 626] }),
      E('alpha', 'kern', 'α', { ta: 1130, lp: [1150, 680] }),
      E('beta', 'kern', 'β {{B,S,96}}', { ta: 1350, lp: [1350, 626] }),
      E('kern', 'd1', '', { fa: 825 }),
      E('d1', 'd2', ''), E('d2', 'd3', 'v̂'), E('d3', 'd4', 'δ {{B,96,128}}'), E('d4', 'd5', ''),
      E('st', 'd1', 'S<sub>t−1</sub>', { cls: 'dash', f: [0.5, 0], t: [0, 0.5], lp: [460, 841] }),
      E('d4', 'st', 'S<sub>t</sub>', { cls: 'dash', f: [0, 0.5], t: [1, 0.8] }),
      E('d5', 'gn', 'õ {{B,S,96,128}}'),
      E('wg', 'gn', 'g {{B,S,12288}}', { f: [0.5, 1], t: [1, 0.5], pts: [[1570, 1275]], lp: [1560, 1190] }),
      E('gn', 'lflat', ''),
      E('lflat', 'lout', '{{B,S,12288}}'),
    ];
    return { nodes, groups, edges };
  }

  // =====================================================================================
  // Gated DSA (24 layers: 3, 7, …, 91 and 92): K3's gated MLA plus a sparse-attention indexer, NoPE
  // =====================================================================================
  function dsaPart() {
    const nodes = [
      N('wdq', 510, 380, 330, 70, 'gemm', lbl('W<sub>DQ</sub> · q_a_proj', 'W [7168 × 1536] bf16', '11.0M params')),
      N('qn', 510, 485, 310, 46, 'op', lbl('RMSNorm · q_a_layernorm', 'γ [1536] · ε = 1e-6')),
      N('wuq', 510, 565, 330, 70, 'gemm', lbl('W<sub>UQ</sub> · q_b_proj', 'W [1536 × 18432] bf16', '28.3M params')),
      N('qsp', 510, 670, 300, 40, 'op', lbl('view [B, S, 96, 192] → split 128 | 64')),
      N('qr', 370, 745, 250, 58, 'op', lbl('q<sub>r</sub>: 64 dims, not rotated', 'NoPE: K3.1 has no RoPE')),
      N('absorb', 650, 740, 260, 78, 'g16', lbl('absorb W<sub>UK</sub>: q′ = q<sub>nope</sub> · W<sub>UK</sub>', 'W<sub>UK</sub> [96 × 128 × 512] bf16', 'einsum bshd,hdc→bshc')),
      N('wdkv', 1105, 380, 340, 70, 'gemm', lbl('W<sub>DKV</sub> ∥ W<sub>KR</sub> · kv_a_proj_with_mqa', 'W [7168 × 576] bf16', '4.1M params')),
      N('kvsp', 1105, 485, 200, 40, 'op', lbl('split 512 | 64')),
      N('kr', 960, 560, 250, 50, 'op', lbl('k<sub>r</sub>: one 64-dim key for all heads', 'not rotated (NoPE)')),
      N('kvn', 1250, 560, 250, 50, 'op', lbl('RMSNorm · kv_a_layernorm', 'γ [512] · ε = 1e-6')),
      N('pec', 960, 645, 250, 78, 'mem', lbl('k<sub>r</sub> cache', '{{B,L,64}} bf16', 'append S rows each step')),
      N('kvc', 1250, 645, 250, 78, 'mem', lbl('latent cache c<sub>KV</sub>', '{{B,L,512}} bf16', 'append S rows each step')),
      // indexer
      N('iq', 1551, 415, 146, 78, 'gemm', lbl('wq_b · queries', 'W [1536 × 4096]', 'bf16 · 6.3M')),
      N('iw', 1709, 415, 146, 78, 'gemm', lbl('weights_proj', 'W [7168 × 32]', 'bf16 · 0.23M')),
      N('ik', 1867, 415, 146, 78, 'gemm', lbl('wk · one key', 'W [7168 × 128]', 'bf16 · 0.92M')),
      N('ikn', 1867, 527, 146, 46, 'op', lbl('LayerNorm · k_norm', 'γ, bias [128]')),
      N('ikc', 1867, 607, 146, 84, 'mem', lbl('index-key cache', '{{B,L,128}} bf16', 'append S rows')),
      NX('isc', 1478, 745, 462, 78, 'mm', lbl('I = Σ<sub>h</sub> w<sub>h</sub> · ReLU(q<sub>h</sub> · k / √128)', '{{B,S,32,128}} · {{B,L,128}}<sup>T</sup> → {{B,S,L}}', 'one score for every earlier token')),
      NX('itop', 1478, 859, 462, 58, 'route', lbl('top-K of the scores · K = min(2048, L)', '→ positions {{B,S,K}} int32')),
      // sparse attention core
      NX('gsel', 830, 768, 570, 50, 'route', lbl('sparse select: gather the K chosen rows for each query', '{{B,L,576}} → {{B,S,K,576}}')),
      NX('sc', 260, 870, 1140, 62, 'mm', lbl('scores = q′ · c<sub>KV</sub><sup>T</sup> + q<sub>r</sub> · k<sub>r</sub><sup>T</sup> &nbsp;over the K chosen rows only',
        '{{B,S,96,512}} · {{B,S,K,512}}<sup>T</sup> + {{B,S,96,64}} · {{B,S,K,64}}<sup>T</sup> → {{B,S,96,K}}')),
      N('scale', 825, 970, 660, 46, 'op', lbl('× 192<sup>−½</sup> = 0.0722 &nbsp;(no mask: only visible tokens can be chosen)')),
      N('smax', 825, 1050, 330, 40, 'op', lbl('softmax over K (fp32) → P')),
      N('opr', 825, 1125, 460, 58, 'mm', lbl('o′ = P · chosen latents', '{{B,S,96,K}} · {{B,S,K,512}} → {{B,S,96,512}}')),
      N('ov', 825, 1215, 460, 70, 'g16', lbl('o = o′ · W<sub>UV</sub>', 'W<sub>UV</sub> [96 × 512 × 128] bf16', 'einsum bshc,hcd→bshd')),
      N('flat', 825, 1315, 300, 40, 'op', lbl('flatten heads → {{B,S,12288}}')),
      N('gmul', 825, 1385, 560, 58, 'op', lbl('output gate: o ⊙ σ(g)', 'one sigmoid gate per head and channel · {{B,S,12288}}')),
      N('wo', 825, 1470, 340, 70, 'gemm', lbl('W<sub>O</sub> · o_proj', 'W [12288 × 7168] bf16', '88.1M params')),
      N('mg', 1675, 1010, 340, 70, 'gemm', lbl('W<sub>G</sub> · g_proj · output gate', 'W [7168 × 12288] bf16', '88.1M params')),
      NX('inote', 1465, 1105, 190, 215, 'note', '<b>New in K3.1.</b> Kimi K3 has everything here except the indexer and the select step: its 24 layers score all L cached rows. The indexer scans the same L tokens about 25× more cheaply and lets the full attention read only 2,048 of them.'),
      NX('mnote', 1695, 1105, 250, 215, 'note', '<b>No positions here either.</b> Neither the attention nor the indexer uses RoPE (index_rope_dim = 0). Order comes from the KDA layers, so cached rows and index keys never have to be re-rotated.'),
    ];
    const groups = [
      G('g_mla', 200, 330, 1820, 1240, 'Gated DeepSeek Sparse Attention (Gated DSA) · 96 heads · NoPE · each query attends to at most 2,048 tokens · sigmoid output gate'),
      G('g_idx', 1462, 375, 494, 562, 'Indexer · 32 heads × 128 · new in K3.1', { dashed: true }),
    ];
    const bus = 316, gx = 1986;
    const edges = [
      E('n1', 'wdq', 'h {{B,S,7168}}', { pts: [[825, bus], [510, bus]], lp: [655, bus] }),
      E('n1', 'wdkv', '', { pts: [[825, bus], [1105, bus]] }),
      E('n1', 'iw', '', { pts: [[825, bus], [1709, bus]] }),
      E('n1', 'ik', '', { pts: [[825, bus], [1867, bus]] }),
      E('n1', 'mg', 'h {{B,S,7168}}', { t: [1, 0.5], pts: [[825, bus], [gx, bus], [gx, 1045]], lp: [1400, bus] }),
      E('wdq', 'qn', 'c<sub>Q</sub> {{B,S,1536}}'),
      E('qn', 'wuq', '{{B,S,1536}}'),
      E('wuq', 'qsp', 'q {{B,S,18432}}'),
      E('qsp', 'qr', 'q<sub>r</sub> {{B,S,96,64}}', { fa: 370 }),
      E('qsp', 'absorb', 'q<sub>nope</sub> {{B,S,96,128}}', { fa: 650 }),
      E('wdkv', 'kvsp', '{{B,S,576}}'),
      E('kvsp', 'kvn', 'c<sub>KV</sub> {{B,S,512}}', { f: [0.85, 1], lp: [1312, 543] }),
      E('kvsp', 'kr', 'k<sub>r</sub> {{B,S,64}}', { f: [0.15, 1], lp: [905, 543] }),
      E('kvn', 'kvc', 'write'),
      E('kr', 'pec', 'write'),
      E('pec', 'gsel', 'read', { ta: 960 }),
      E('kvc', 'gsel', 'read', { ta: 1250 }),
      E('qr', 'sc', 'q<sub>r</sub> {{B,S,96,64}}', { ta: 370 }),
      E('absorb', 'sc', 'q′ {{B,S,96,512}}', { ta: 650 }),
      E('gsel', 'sc', 'k<sub>r</sub> {{B,S,K,64}}', { fa: 960, ta: 960 }),
      E('gsel', 'sc', 'c<sub>KV</sub> {{B,S,K,512}}', { fa: 1200, ta: 1200 }),
      E('sc', 'scale', '{{B,S,96,K}}', { fa: 825 }),
      E('scale', 'smax', ''),
      E('smax', 'opr', 'P {{B,S,96,K}}'),
      E('opr', 'ov', 'o′ {{B,S,96,512}}'),
      E('ov', 'flat', 'o {{B,S,96,128}}'),
      E('flat', 'gmul', '{{B,S,12288}}'),
      E('gmul', 'wo', '{{B,S,12288}}'),
      E('gsel', 'opr', 'chosen latents {{B,S,K,512}}', { f: [1, 0.8], t: [1, 0.5], pts: [[1412, 808], [1412, 1154]], lp: [1225, 1154] }),
      // indexer
      E('qn', 'iq', 'normalized query latent {{B,S,1536}}', { cls: 'dash', f: [1, 0.5], t: [0.5, 0], pts: [[715, 508], [715, 366], [1551, 366]], lp: [1395, 366] }),
      E('ik', 'ikn', ''), E('ikn', 'ikc', ''),
      E('iq', 'isc', 'q {{B,S,32,128}}', { ta: 1551, lp: [1551, 615] }),
      E('iw', 'isc', 'w {{B,S,32}}', { ta: 1709, lp: [1709, 660] }),
      E('ikc', 'isc', 'read {{B,L,128}}', { ta: 1867, lp: [1867, 718] }),
      E('isc', 'itop', '{{B,S,L}}'),
      E('itop', 'gsel', 'idx {{B,S,K}}', { f: [0, 0.5], t: [1, 0.32], pts: [[1449, 888], [1449, 784]], lp: [1452, 838] }),
      E('mg', 'gmul', 'g {{B,S,12288}}', { f: [0.5, 1], t: [1, 0.5], pts: [[1675, 1414]], lp: [1675, 1370] }),
    ];
    return { nodes, groups, edges };
  }

  // =====================================================================================
  // Latent MoE (layers 1–92). Written for an n2 box at y = 1575, then shifted by dy.
  // =====================================================================================
  function moePart(dy, withDenseNote) {
    const nodes = [
      N('v0', 1080, 1705, 300, 36, 'op', lbl('view → {{T,7168}}, T = B·S')),
      N('R', 1080, 1772, 480, 88, 'route', lbl('Router · sigmoid + bias → top-16 of 896', 'W<sub>g</sub> [7168 × 896] bf16 · bias e [896] fp32', '→ idx {{T,16}} · weights w {{T,16}}')),
      N('ld', 1080, 1900, 420, 64, 'gemm', lbl('routed_expert_down_proj · into the latent', 'W [7168 × 3584] bf16 · 25.7M params')),
      N('D', 1080, 1995, 480, 58, 'comm', lbl('Dispatch latent rows to their experts', 'z<sub>i</sub> {{n_i,3584}} for expert i · Σ n<sub>i</sub> = 16T')),
      N('e1', 960, 2120, 220, 70, 'q4', lbl('W<sub>1,i</sub> · gate', '[3584 × 3072] MXFP4', '11.0M params')),
      N('e3', 1200, 2120, 220, 70, 'q4', lbl('W<sub>3,i</sub> · up', '[3584 × 3072] MXFP4', '11.0M params')),
      N('eact', 1080, 2230, 260, 46, 'op', lbl('SiTU-GLU(a, b)', 'bounded: |output| &lt; 100')),
      N('e2', 1080, 2310, 300, 70, 'q4', lbl('W<sub>2,i</sub> · down', '[3072 × 3584] MXFP4', '11.0M params')),
      NX('enote1', 850, 2390, 215, 46, 'note', 'n<sub>i</sub> ≈ 16T / 896 rows on average; an expert with no tokens is skipped.'),
      NX('enote2', 1095, 2390, 215, 46, 'note', '33.0M params per expert, 17.5 MB in MXFP4.'),
      N('C', 1080, 2480, 480, 58, 'comm', lbl('Combine in the latent: u = Σ<sub>k</sub> w<sub>k</sub> · E<sub>idx k</sub>(z)', 'weighted scatter-add → {{T,3584}}')),
      N('lnorm', 1080, 2570, 360, 46, 'op', lbl('RMSNorm · routed_expert_norm', 'γ [3584]')),
      N('lu', 1080, 2650, 420, 64, 'gemm', lbl('routed_expert_up_proj · back to 7168', 'W [3584 × 7168] bf16 · 25.7M params')),
      N('F', 1080, 2750, 380, 46, 'op', lbl('m = y<sub>routed</sub> + y<sub>shared</sub> → {{B,S,7168}}')),
      // router detail
      N('r1', 485, 1815, 470, 46, 'g16', lbl('logits = x · W<sub>g</sub> → {{T,896}} (fp32)')),
      N('r2', 485, 1881, 470, 46, 'route', lbl('s = sigmoid(logits) → {{T,896}}')),
      N('r3', 485, 1947, 470, 58, 'route', lbl('s<sub>b</sub> = s + e &nbsp;(bias changes selection only)', 'e_score_correction_bias [896] fp32')),
      N('r4', 485, 2025, 470, 46, 'route', lbl('top-16 of s<sub>b</sub> over all 896 experts → idx {{T,16}}')),
      N('r5', 485, 2091, 470, 66, 'route', lbl('w = s[idx] / Σ s[idx] &nbsp;(× 1.0)', 'unbiased scores, renormalized: the 16 weights sum to 1')),
      NX('rnote', 250, 2175, 470, 86, 'note', 'No expert groups (n_group = 1). The bias e was set during training by Quantile Balancing and is frozen; it only decides which experts are picked. In production the router GEMM is fused with the latent down-projection. The Router lab tab runs this step by step.'),
      // shared experts
      N('s1', 1565, 2120, 190, 70, 'gemm', lbl('gate_proj', '[7168 × 6144] bf16')),
      N('s3', 1775, 2120, 190, 70, 'gemm', lbl('up_proj', '[7168 × 6144] bf16')),
      N('sact', 1670, 2230, 240, 46, 'op', lbl('SiTU-GLU(a, b)')),
      N('s2', 1670, 2310, 300, 70, 'gemm', lbl('down_proj', '[6144 × 7168] bf16')),
      NX('snote', 1475, 2390, 180, 46, 'note', 'Two shared experts fused into one 6,144-wide FFN.'),
      NX('snote2', 1685, 2390, 185, 46, 'note', 'Full-width input, every token, weight 1 · 132.1M params.'),
    ];
    if (withDenseNote) nodes.push(NX('dnote', 1690, 2475, 200, 130, 'note', '<b>Layer 0</b> has a dense FFN in place of all of this: SiTU-GLU 7168 → 33,792 → 7168, 726.7M parameters, every token. It is the only dense FFN in the model.'));
    nodes.push(N('plus2', 825, 2890, 36, 36, 'plus', '+'));
    const groups = [
      G('g_moe', 200, 1660, 1720, 1160, 'Latent MoE · 896 routed experts (top-16) work in a 3,584-wide latent + 2 shared experts · layers 1–92'),
      G('g_router', 230, 1772, 510, 500, 'Router detail · on the full 7168-wide input', { dashed: true }),
      G('g_exp', 840, 2075, 480, 370, 'Routed expert i (one of 896) · in the latent', { dashed: true }),
      G('g_shared', 1460, 2075, 420, 370, 'Shared experts (always on)', { dashed: true }),
    ];
    const edges = [
      E('n2', 'v0', 'x {{B,S,7168}}', { pts: [[825, 1640], [1080, 1640]], lp: [955, 1640] }),
      E('v0', 'R', '{{T,7168}}'),
      E('v0', 'ld', 'x {{T,7168}}', { f: [1, 0.5], t: [1, 0.5], pts: [[1370, 1723], [1370, 1932]], lp: [1370, 1880] }),
      E('R', 'D', 'idx {{T,16}}', { f: [0, 0.6], t: [0, 0.5], pts: [[805, 1825], [805, 2024]], lp: [805, 1960] }),
      E('R', 'C', 'w {{T,16}}', { f: [0, 0.85], t: [0, 0.5], pts: [[775, 1847], [775, 2509]], lp: [775, 2300] }),
      E('R', 'g_router', '', { cls: 'dash', f: [0, 0.3], t: [1, 26.4 / 500] }),
      E('ld', 'D', 'z {{T,3584}}'),
      E('D', 'e1', 'z<sub>i</sub> {{n_i,3584}}', { fa: 960, lp: [960, 2064] }),
      E('D', 'e3', 'z<sub>i</sub> {{n_i,3584}}', { fa: 1200, lp: [1200, 2064] }),
      E('e1', 'eact', 'a {{n_i,3072}}', { ta: 1000, lp: [895, 2205] }),
      E('e3', 'eact', 'b {{n_i,3072}}', { ta: 1160, lp: [1265, 2205] }),
      E('eact', 'e2', '{{n_i,3072}}'),
      E('e2', 'C', 'E<sub>i</sub>(z<sub>i</sub>) {{n_i,3584}}', { lp: [1080, 2455] }),
      E('C', 'lnorm', 'u {{T,3584}}'),
      E('lnorm', 'lu', ''),
      E('lu', 'F', 'y<sub>routed</sub> {{T,7168}}'),
      E('v0', 's1', '{{T,7168}}', { f: [1, 0.5], pts: [[1565, 1723]], lp: [1480, 1723] }),
      E('v0', 's3', '', { f: [1, 0.5], pts: [[1775, 1723]] }),
      E('s1', 'sact', 'a {{T,6144}}', { ta: 1598, lp: [1508, 2205] }),
      E('s3', 'sact', 'b {{T,6144}}', { ta: 1742, lp: [1832, 2205] }),
      E('sact', 's2', '{{T,6144}}'),
      E('s2', 'F', 'y<sub>shared</sub> {{T,7168}}', { t: [1, 0.5], pts: [[1670, 2773]], lp: [1670, 2690] }),
      E('r1', 'r2'), E('r2', 'r3'), E('r3', 'r4'), E('r4', 'r5'),
      E('F', 'plus2', 'm {{B,S,7168}}', { pts: [[1080, 2867], [825, 2867]], lp: [955, 2867] }),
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
  // the skeleton owns plus2; drop the copy from moePart
  function layerView(yP, mixer, mixerOut, withDenseNote, laneB) {
    const dy = yP + 210 - 1575;
    const moe = moePart(dy, withDenseNote);
    const plus2 = moe.nodes.find(n => n.id === 'plus2');
    moe.nodes = moe.nodes.filter(n => n.id !== 'plus2');
    return merge(skeleton(yP, mixerOut, plus2.y, laneB), mixer, moe);
  }

  // =====================================================================================
  // Model overview
  // =====================================================================================
  function schedHTML() {
    let h = '<div class="t">Layer schedule · one row per AttnRes depth block</div><div class="sched">';
    for (let r = 0; r < C.arBlocks; r++) {
      h += '<span class="sr">' + (r * 12) + '</span>';
      for (let k = 0; k < 12; k++) {
        const i = r * 12 + k;
        if (i >= C.layers) { h += '<i class="x"></i>'; continue; }
        h += '<i class="' + (C.isMla(i) ? 'm' : 'k') + (i === 0 ? ' d' : '') + '" title="layer ' + i + ': ' + (C.isMla(i) ? 'Gated DSA' : 'KDA') + (i === 0 ? ', dense FFN' : '') + '"></i>';
      }
    }
    return h + '</div><div class="m"><i class="sw k"></i> KDA (69) &nbsp; <i class="sw m"></i> Gated DSA (24) &nbsp; <i class="sw k d"></i> layer 0: dense FFN</div>';
  }
  function overviewPart() {
    const cacheLabel = '<div class="t">Inference cache</div>' +
      '<div class="m">24 DSA layers: c<sub>KV</sub>, k<sub>r</sub> {{B,L,576}} + index key {{B,L,128}}</div>' +
      '<div class="m">69 KDA layers: S {{B,96,128,128}} fp32 + conv</div>' +
      '<div class="m">33.8 kB per token &nbsp;+&nbsp; 449 MB per sequence</div>' +
      '<div class="kvm"><div class="kvm-bar"><i></i></div><div class="kvm-t"></div></div>';
    const nodes = [
      N('tok', 420, 40, 420, 40, 'io', 'token ids {{B,S}} · vocabulary 163,840'),
      N('emb', 420, 105, 420, 70, 'g16', lbl('Embedding lookup', 'E [163840 × 7168] bf16', '1.17B params')),
      N('mix', 420, 205, 420, 40, 'op', lbl('splice image / video features in place of &lt;|media_pad|&gt; (optional)')),
      NX('vis', 700, 70, 340, 110, 'stack', lbl('MoonViT-V2 vision encoder (optional input)', '27 layers · width 1024 · patch 14 · 401M', 'merge 2 × 2 → 4096 → MLP → 7168')),
      N('stack_kda', 420, 315, 400, 96, 'stack', lbl('KDA layer × 3 <span class="ctr"></span>', 'Kimi Delta Attention + latent MoE · layers 4j, 4j+1, 4j+2', pm(P.kdaLayer) + ' params each · double-click to open')),
      N('stack_mla', 420, 455, 400, 90, 'stack', lbl('Gated DSA layer × 1 <span class="ctr"></span>', 'sparse latent attention + latent MoE · layer 4j+3', pm(P.mlaLayer) + ' params · double-click to open')),
      N('l92', 420, 605, 420, 70, 'stack', lbl('Layer 92 · one more Gated DSA layer', 'the last two layers (91, 92) are both DSA')),
      N('arout', 420, 715, 420, 70, 'route', lbl('Output AttnRes · over all 9 depth sources', 'embedding + 8 block sums → {{B,S,7168}}')),
      N('fn', 420, 820, 420, 46, 'op', lbl('Final RMSNorm · norm', 'γ [7168]')),
      N('last', 420, 900, 420, 50, 'op', lbl('keep the last position', '{{B,S,7168}} → {{B,7168}}')),
      N('head', 420, 985, 420, 70, 'g16', lbl('LM head', 'W [7168 × 163840] bf16 · not tied to the embedding', '1.17B params')),
      N('sample', 420, 1090, 420, 50, 'route', lbl('softmax(logits / temperature) → sample')),
      N('next', 420, 1175, 420, 40, 'io', 'next token id {{B}}'),
      NX('kvbank', 710, 300, 360, 240, 'mem', cacheLabel),
      NX('depth', 710, 575, 360, 170, 'route', lbl('AttnRes depth blocks · per token, never cached', 'b<sub>0</sub> = embedding', 'b<sub>1</sub> … b<sub>7</sub> = sums of layers 0–11, 12–23, …, 72–83', 'plus the running partial sum p of layers 84–92', 'every sublayer reads them; nothing is kept between steps')),
      NX('sched', 1110, 300, 440, 235, 'note', schedHTML()),
    ];
    const groups = [G('g_blk', 180, 290, 480, 280, 'Repeated 23 × · layers 4j … 4j+3 (j = 0 … 22)')];
    const edges = [
      E('tok', 'emb', '{{B,S}}'),
      E('emb', 'mix', ''),
      E('vis', 'mix', '', { cls: 'dash', f: [0.5, 1], t: [1, 0.5] }),
      E('mix', 'stack_kda', 'x<sub>0</sub> = b<sub>0</sub> {{B,S,7168}}', { lp: [420, 268] }),
      E('stack_kda', 'stack_mla', 'p, blocks'),
      E('stack_mla', 'stack_kda', 'next group', { cls: 'loop', f: [0, 0.5], t: [0, 0.5], pts: [[198, 500], [198, 363]], lp: [198, 432] }),
      E('stack_mla', 'l92', 'p, blocks', { lp: [420, 580] }),
      E('l92', 'arout', ''),
      E('arout', 'fn', 'h {{B,S,7168}}'),
      E('fn', 'last', '{{B,S,7168}}'),
      E('last', 'head', '{{B,7168}}'),
      E('head', 'sample', 'logits {{B,163840}}'),
      E('sample', 'next'),
      E('next', 'tok', 'decode loop · S = 1', { cls: 'loop', f: [0, 0.5], t: [0, 0.5], pts: [[130, 1195], [130, 60]], lp: [130, 800] }),
      E('stack_kda', 'kvbank', '×69 state', { cls: 'dash bi', f: [1, 0.35], t: [0, 0.38], lp: [665, 340] }),
      E('stack_mla', 'kvbank', '×24 KV + keys', { cls: 'dash bi', f: [1, 0.5], t: [0, 0.88], lp: [665, 492] }),
      E('l92', 'depth', '', { cls: 'dash bi', f: [1, 0.5], t: [0, 0.37] }),
      E('depth', 'arout', '', { cls: 'dash', f: [0, 0.82], t: [1, 0.5] }),
    ];
    return { nodes, groups, edges };
  }

  const views = {
    overview: Object.assign(overviewPart(), { W: 1580, H: 1240, title: 'Model overview' }),
    kda: Object.assign(layerView(1550, kdaPart(), 'lout', true, 1950), { title: 'KDA layer (69 of 93)' }),
    dsa: Object.assign(layerView(1610, dsaPart(), 'wo', false, 2050), { title: 'Gated DSA layer (24 of 93)' }),
  };
  views.kda.W = 1990;
  views.dsa.W = 2090;
  views.kda.H = 1550 + 210 - 1575 + 2890 + 140;
  views.dsa.H = 1610 + 210 - 1575 + 2890 + 140;
  views.kda.passthrough = views.dsa.passthrough = { pin: ['dot1'], plus1: ['dot2'] };
  views.overview.passthrough = {};

  // =====================================================================================
  // Costs (per layer, for the current B, S, L)
  // =====================================================================================
  const Wd = C.kdaWidth, KK = C.kDim * C.kDim;
  const pairsS = c => c.B * K.pairsSparse(c);            // attended (query, key) pairs, at most 2,048 keys per query
  const pairsD = c => c.B * K.pairs(c);                  // all visible (query, key) pairs: the indexer's workload
  const selRows = c => c.B * Math.min(c.L, K.pairsSparse(c));   // distinct cache rows the sparse kernel can touch
  const chunks = c => Math.ceil(c.S / C.chunk);          // state round trips per sequence in one step
  const headTok = c => c.T * C.kHeads;                   // (token, head) pairs in the delta rule
  const arCost = n => c => ({ flops: 7 * n * C.d * c.T, w: 4 * C.d, a: 2 * c.T * C.d * (n + 1) });
  const expertGemm = (Kd, Nd) => c => {
    const g = K.gemm(C.topk * c.T, Kd, Nd, 'mxfp4');
    g.w = K.uniqExperts(c.T) * Kd * Nd * P.q4BytesPerParam;
    return g;
  };
  const COST = {
    // skeleton
    ar1: arCost(C.arSrcAvg), ar2: arCost(C.arSrcAvg), bnd: () => K.zero(),
    n1: c => K.norm(c.T, C.d), n2: c => K.norm(c.T, C.d),
    plus1: c => K.elt(c.T, C.d, 1, 2), plus2: c => K.elt(c.T, C.d, 1, 2),
    pin: () => K.zero(), blk: () => K.zero(), xout: () => K.zero(), bout: () => K.zero(),
    // KDA
    wq: c => K.gemm(c.T, C.d, Wd), wk: c => K.gemm(c.T, C.d, Wd), wv: c => K.gemm(c.T, C.d, Wd), wg: c => K.gemm(c.T, C.d, Wd),
    fa: c => K.gemm(c.T, C.d, C.gateRank), fb: c => K.gemm(c.T, C.gateRank, Wd), wb: c => K.gemm(c.T, C.d, C.kHeads),
    cq: c => ({ flops: 2 * c.T * Wd * C.convK + 4 * c.T * Wd, w: 4 * Wd * C.convK, a: 4 * c.T * Wd }),
    cst: c => ({ flops: 0, w: 0, a: 2 * c.B * C.convBytesLayer }),
    ql2: c => ({ flops: 4 * c.T * Wd, w: 0, a: 4 * c.T * Wd }),
    kl2: c => ({ flops: 3 * c.T * Wd, w: 0, a: 4 * c.T * Wd }),
    alpha: c => ({ flops: 8 * c.T * Wd, w: 4 * Wd + 4 * C.kHeads, a: 4 * c.T * Wd }),
    beta: c => ({ flops: 4 * headTok(c), w: 0, a: 4 * headTok(c) }),
    kern: c => ({ flops: 0, w: 0, a: 4 * c.T * 4 * Wd }),
    st: () => K.zero(),
    d1: c => ({ flops: headTok(c) * KK, w: 0, a: 4 * c.B * C.stateVals * chunks(c) }),
    d2: c => ({ flops: 2 * headTok(c) * KK, w: 0, a: 0 }),
    d3: c => ({ flops: 2 * headTok(c) * C.kDim, w: 0, a: 0 }),
    d4: c => ({ flops: 2 * headTok(c) * KK, w: 0, a: 4 * c.B * C.stateVals * chunks(c) }),
    d5: c => ({ flops: 2 * headTok(c) * KK, w: 0, a: 4 * c.T * Wd }),
    gn: c => ({ flops: 10 * c.T * Wd, w: 4 * C.kDim, a: 6 * c.T * Wd }),
    lflat: () => K.zero(),
    lout: c => K.gemm(c.T, Wd, C.d),
    // gated MLA
    wdq: c => K.gemm(c.T, C.d, C.qRank),
    qn: c => K.norm(c.T, C.qRank),
    wuq: c => K.gemm(c.T, C.qRank, C.heads * C.qkDim),
    qsp: () => K.zero(), kvsp: () => K.zero(), flat: () => K.zero(), qr: () => K.zero(), kr: () => K.zero(),
    absorb: c => ({ flops: 2 * c.T * C.heads * C.nope * C.kvRank, w: 2 * C.heads * C.nope * C.kvRank, a: 2 * c.T * C.heads * (C.nope + C.kvRank) }),
    wdkv: c => K.gemm(c.T, C.d, C.cacheVals),
    kvn: c => K.norm(c.T, C.kvRank),
    kvc: c => ({ flops: 0, w: 0, a: 2 * c.T * C.kvRank }),
    pec: c => ({ flops: 0, w: 0, a: 2 * c.T * C.rope }),
    // sparse selection and attention on the chosen rows
    gsel: c => ({ flops: 0, w: 0, a: 2 * selRows(c) * C.cacheVals + 4 * c.T * Math.min(C.idxTopk, c.L) }),
    sc: c => ({ flops: 2 * pairsS(c) * C.heads * C.cacheVals, w: 0, a: 2 * c.T * C.heads * C.cacheVals }),
    scale: c => ({ flops: 2 * pairsS(c) * C.heads, w: 0, a: 0 }),
    smax: c => ({ flops: 5 * pairsS(c) * C.heads, w: 0, a: 0 }),
    opr: c => ({ flops: 2 * pairsS(c) * C.heads * C.kvRank, w: 0, a: 2 * c.T * C.heads * C.kvRank }),
    // indexer
    iq: c => K.gemm(c.T, C.qRank, C.idxHeads * C.idxDim), iw: c => K.gemm(c.T, C.d, C.idxHeads), ik: c => K.gemm(c.T, C.d, C.idxDim),
    ikn: c => ({ flops: 6 * c.T * C.idxDim, w: 4 * C.idxDim, a: 4 * c.T * C.idxDim }),
    ikc: c => ({ flops: 0, w: 0, a: 2 * c.T * C.idxDim }),
    isc: c => ({ flops: pairsD(c) * C.idxHeads * (2 * C.idxDim + 3), w: 0, a: 2 * c.B * c.L * C.idxDim + 2 * c.T * C.idxHeads * C.idxDim }),
    itop: c => ({ flops: 4 * pairsD(c), w: 0, a: 4 * c.T * Math.min(C.idxTopk, c.L) }),
    ov: c => ({ flops: 2 * c.T * C.heads * C.kvRank * C.vDim, w: 2 * C.heads * C.kvRank * C.vDim, a: 2 * c.T * C.heads * (C.kvRank + C.vDim) }),
    mg: c => K.gemm(c.T, C.d, C.heads * C.vDim),
    gmul: c => K.elt(c.T, C.heads * C.vDim, 5, 2),
    wo: c => K.gemm(c.T, C.heads * C.vDim, C.d),
    // latent MoE
    v0: () => K.zero(),
    R: c => { const g = K.gemm(c.T, C.d, C.experts); g.flops += 9 * c.T * C.experts; g.w += 4 * C.experts; return g; },
    r1: c => K.gemm(c.T, C.d, C.experts),
    r2: c => ({ flops: 4 * c.T * C.experts, w: 0, a: 0 }),
    r3: c => ({ flops: c.T * C.experts, w: 4 * C.experts, a: 0 }),
    r4: c => ({ flops: 3 * c.T * C.experts, w: 0, a: 0 }),
    r5: c => ({ flops: 4 * c.T * C.topk, w: 0, a: 4 * c.T * C.topk }),
    ld: c => K.gemm(c.T, C.d, C.latent),
    D: c => ({ flops: 0, w: 0, a: C.topk * c.T * C.latent }),
    e1: expertGemm(C.latent, C.ffExpert), e3: expertGemm(C.latent, C.ffExpert), e2: expertGemm(C.ffExpert, C.latent),
    eact: c => K.elt(C.topk * c.T, C.ffExpert, 10, 2),
    C: c => ({ flops: 2 * C.topk * c.T * C.latent, w: 0, a: 2 * C.topk * c.T * C.latent + 2 * c.T * C.latent }),
    lnorm: c => K.norm(c.T, C.latent),
    lu: c => K.gemm(c.T, C.latent, C.d),
    s1: c => K.gemm(c.T, C.d, C.sharedWidth), s3: c => K.gemm(c.T, C.d, C.sharedWidth),
    sact: c => K.elt(c.T, C.sharedWidth, 10, 2),
    s2: c => K.gemm(c.T, C.sharedWidth, C.d),
    F: c => K.elt(c.T, C.d, 1, 2),
    // dense FFN of layer 0 (not drawn as boxes)
    dw1: c => K.gemm(c.T, C.d, C.ffDense), dw3: c => K.gemm(c.T, C.d, C.ffDense),
    dact: c => K.elt(c.T, C.ffDense, 10, 2), dw2: c => K.gemm(c.T, C.ffDense, C.d),
  };
  COST.ck = COST.cq; COST.cv = COST.cq;
  const OPS = {
    skel: ['ar1', 'n1', 'plus1', 'ar2', 'n2', 'plus2'],
    kda: ['wq', 'wk', 'wv', 'cq', 'ck', 'cv', 'cst', 'ql2', 'kl2', 'fa', 'fb', 'alpha', 'wb', 'beta', 'wg', 'kern', 'd1', 'd2', 'd3', 'd4', 'd5', 'gn', 'lout'],
    dsa: ['wdq', 'qn', 'wuq', 'absorb', 'wdkv', 'kvn', 'kvc', 'pec', 'gsel', 'sc', 'scale', 'smax', 'opr', 'ov', 'mg', 'gmul', 'wo'],
    idx: ['iq', 'iw', 'ik', 'ikn', 'ikc', 'isc', 'itop'],
    moe: ['R', 'ld', 'D', 'e1', 'e3', 'eact', 'e2', 'C', 'lnorm', 'lu', 's1', 's3', 'sact', 's2', 'F'],
    dense: ['dw1', 'dw3', 'dact', 'dw2'],
  };
  const MOE_IDS = ['v0', 'r1', 'r2', 'r3', 'r4', 'r5', 'g_moe', 'g_router', 'g_exp', 'g_shared'].concat(OPS.moe);
  const SKEL_IDS = ['pin', 'blk', 'ar1', 'bnd', 'n1', 'plus1', 'ar2', 'n2', 'plus2', 'xout', 'bout'];
  // kind: 'kda' | 'dsa' | 'kda0' (layer 0: KDA + dense FFN)
  function mixerOps(kind, c) { return kind === 'dsa' ? OPS.dsa.concat(OPS.idx) : OPS.kda; }
  function layerOps(kind, c) { return OPS.skel.concat(mixerOps(kind, c), kind === 'kda0' ? OPS.dense : OPS.moe); }
  const sumIds = (ids, c) => K.sum(ids.map(id => COST[id](c)));
  function layerCost(kind, c) { return sumIds(layerOps(kind, c), c); }
  function mixerCost(kind, c) { return sumIds(mixerOps(kind, c), c); }
  function ffnCost(kind, c) { return sumIds(kind === 'kda0' ? OPS.dense : OPS.moe, c); }
  function coreFlops(kind, c) {
    const ids = kind === 'dsa' ? ['gsel', 'sc', 'scale', 'smax', 'opr', 'isc', 'itop'] : ['d1', 'd2', 'd3', 'd4', 'd5'];
    return sumIds(ids, c).flops;
  }
  Object.assign(COST, {
    stack_kda: c => K.sum([K.scale(layerCost('kda', c), C.kdaLayers - 1), layerCost('kda0', c)]),
    stack_mla: c => K.scale(layerCost('dsa', c), C.mlaLayers - 1),
    l92: c => layerCost('dsa', c),
    arout: arCost(C.arSources),
    tok: () => K.zero(), next: () => K.zero(), last: () => K.zero(), kvbank: () => K.zero(), depth: () => K.zero(), sched: () => K.zero(),
    vis: () => K.zero(), mix: () => K.zero(),
    emb: c => ({ flops: 0, w: 2 * c.T * C.d, a: 2 * c.T * C.d }),
    fn: c => K.norm(c.T, C.d),
    head: c => K.gemm(c.B, C.d, C.vocab),
    sample: c => K.elt(c.B, C.vocab, 5, 1),
  });
  function modelCost(c) {
    const parts = {
      kda: K.scale(layerCost('kda', c), C.kdaLayers - 1), kda0: layerCost('kda0', c),
      dsa: K.scale(layerCost('dsa', c), C.mlaLayers),
      head: COST.head(c), emb: COST.emb(c), fn: COST.fn(c), arout: COST.arout(c),
    };
    return { parts, total: K.sum(Object.values(parts)) };
  }
  function multiplier(view, id) {
    if (view === 'overview') return null;
    if (MOE_IDS.includes(id)) return [C.moeLayers, 'MoE layers'];
    if (SKEL_IDS.includes(id)) return [C.layers, 'layers'];
    return view === 'kda' ? [C.kdaLayers, 'KDA layers'] : [C.mlaLayers, 'DSA layers'];
  }

  // =====================================================================================
  // Block descriptions
  // =====================================================================================
  const HF = s => 'language_model.model.layers.{i}.' + s;
  const I = {};
  const AR_WHAT = 'Kimi K3.1, like K3, has no residual stream. In a standard pre-norm Transformer every sublayer adds its output to one running sum, h ← h + f(h). With Attention Residuals each sublayer instead chooses its own input: a learned query vector w<sub>l</sub> attends, with a softmax, over a short list of earlier results. These sources are the token embedding b<sub>0</sub>, the finished 12-layer block sums b<sub>1</sub>, b<sub>2</sub>, … and the partial sum p of the current block. Keys are the sources after an RMSNorm without gain, values are the raw sources, and the query does not depend on the token.';

  // ---- skeleton
  I.pin = {
    title: 'p · partial sum of the current block', kind: 'io',
    what: 'The running sum of the sublayer outputs of the current 12-layer depth block: p = Σ f<sub>j</sub>(h<sub>j</sub>) since the last block boundary. For layer 0 it is the token embedding. This is the closest thing K3.1 has to a residual stream, but it restarts at 0 every 12 layers.',
    io: { out: [['p', 'B,S,7168', 'bf16']] },
    step: 'The layer receives the partial sum p {{B,S,7168}} of the current depth block…',
  };
  I.blk = {
    title: 'Block representations b<sub>0</sub> … b<sub>n−1</sub>', kind: 'io',
    what: 'The finished depth blocks: b<sub>0</sub> is the token embedding and b<sub>k</sub> is the sum of all sublayer outputs of layers 12(k−1) … 12k−1. At most 8 exist (blocks start at layers 0, 12, …, 84). They live only inside one forward pass and are never cached between decode steps; each token carries its own.',
    io: { out: [['blocks', 'n,B,S,7168', 'bf16']] },
    notes: ['n grows from 1 at layer 1 to 8 from layer 85 on.', 'With pipeline parallelism these vectors cross stage boundaries; the report sends only the new blocks.'],
    step: '…and the list of finished depth blocks b<sub>0</sub> … b<sub>n−1</sub>.',
  };
  I.ar1 = {
    title: 'Attention Residuals before the mixer', kind: 'route', prec: 'bf16 / fp32',
    what: AR_WHAT + ' This call builds the input of the token mixer (KDA or Gated DSA). In layer 0 the block list is still empty, so it is skipped and h = p (the embedding).',
    formula: 'k<sub>i</sub> = v<sub>i</sub> / rms(v<sub>i</sub>) &nbsp;·&nbsp; α = softmax<sub>i</sub>(w<sub>l</sub> · k<sub>i</sub>) &nbsp;·&nbsp; h = Σ<sub>i</sub> α<sub>i</sub> v<sub>i</sub>',
    io: { in: [['p', 'B,S,7168', 'bf16'], ['blocks', 'n,B,S,7168', 'bf16']], out: [['α', 'B,S,n1', 'fp32'], ['h', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'res_proj', hf: HF('self_attention_res_proj.weight'), shape: [1, 7168], dt: 'bf16' },
      { n: 'res_norm γ', hf: HF('self_attention_res_norm.weight'), shape: [7168], dt: 'bf16' }],
    code: { hf: 'KimiLinearDecoderLayer._apply_attn_res', ref: 'w = norm.weight * proj.weight[0]; alpha = softmax(rmsnorm(V) @ w, dim=sources); h = alpha @ V' },
    notes: ['The effective query is w<sub>l</sub> = res_norm.γ ⊙ res_proj: one 7168-dim vector per sublayer. Both tensors are stored, only their product matters.',
      'Sources here: 1 + ⌈i / 12⌉ (2 at layers 1–12, up to 9 at layers 85–92). Costs below use the model-wide average of ' + C.arSrcAvg.toFixed(2) + ' sources per call.',
      'The queries start at zero in training, so every sublayer begins with a plain average of its sources.',
      'No state crosses decode steps: AttnRes adds nothing to the cache. The paper reports under 2% inference latency overhead.'],
    links: [['Open the AttnRes lab', 'attnres']],
    step: 'Attention Residuals: a learned query weighs the depth sources with a softmax and mixes them into the mixer input h {{B,S,7168}}.',
  };
  I.ar2 = Object.assign({}, I.ar1, {
    title: 'Attention Residuals before the FFN',
    what: 'The same operation with the FFN’s own query w<sub>l</sub>′. Its sources are the finished blocks plus the partial sum p, which now includes this layer’s mixer output. So the FFN can lean on the mixer output, on the current block, or on any earlier block, as its learned query prefers.',
    weights: [{ n: 'res_proj', hf: HF('mlp_res_proj.weight'), shape: [1, 7168], dt: 'bf16' },
      { n: 'res_norm γ', hf: HF('mlp_res_norm.weight'), shape: [7168], dt: 'bf16' }],
    notes: ['Sources: 2 + ⌊i / 12⌋, from 2 to 9.', 'In production the intra-block merge, the partial-sum update and the following RMSNorm are fused into the tensor-parallel all-reduce.'],
    step: 'A second AttnRes, with its own query, builds the FFN input h′ from the blocks and the updated partial sum.',
  });
  I.bnd = {
    title: 'Block boundary', kind: 'op',
    what: 'At layers 0, 12, 24, …, 84 (i mod 12 = 0) the partial sum p is appended to the block list and p restarts from 0. This happens after the pre-mixer AttnRes has read p. At layer 0 it pushes the embedding as b<sub>0</sub>. Between boundaries p simply accumulates the outputs of 24 sublayers.',
    code: { hf: 'KimiLinearDecoderLayer._forward_attn_residual', ref: 'if layer_idx % attn_res_block_size == 0: blocks.append(p); p = 0' },
    notes: ['8 boundaries give 8 blocks: 7 full blocks of 12 layers and a last partial block of 9 layers (84–92). With the embedding that is 9 sources at the output.'],
    step: 'At a block boundary (every 12th layer) p is pushed onto the block list and restarts from zero.',
  };
  I.n1 = {
    title: 'RMSNorm · input_layernorm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm of the AttnRes output before the token mixer: each token vector is divided by its root-mean-square and multiplied by a learned per-channel gain γ.',
    formula: 'x = h / √(mean(h²) + ε) ⊙ γ, &nbsp;ε = 10<sup>−5</sup>',
    io: { in: [['h', 'B,S,7168', 'bf16']], out: [['x', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('input_layernorm.weight'), shape: [7168], dt: 'bf16' }],
    code: { hf: 'KimiRMSNorm (input_layernorm)' },
    step: 'RMSNorm prepares the mixer input.',
  };
  I.plus1 = {
    title: 'Accumulate the mixer output', kind: 'plus', prec: 'bf16',
    what: 'p ← p + a. The mixer output joins the partial sum of the current depth block (which is 0 right after a boundary). Unlike a residual add, x<sub>in</sub> is not added here: the input of this layer was chosen by AttnRes, not carried along.',
    io: { in: [['p', 'B,S,7168', 'bf16'], ['a', 'B,S,7168', 'bf16']], out: [['p', 'B,S,7168', 'bf16']] },
    step: 'The mixer output is added to the partial sum: p ← p + a.',
  };
  I.n2 = {
    title: 'RMSNorm · post_attention_layernorm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm of the second AttnRes output before the FFN, with its own γ.',
    io: { in: [['h′', 'B,S,7168', 'bf16']], out: [['x', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('post_attention_layernorm.weight'), shape: [7168], dt: 'bf16' }],
    step: 'A second RMSNorm prepares the FFN input.',
  };
  I.plus2 = {
    title: 'Accumulate the FFN output', kind: 'plus', prec: 'bf16',
    what: 'p ← p + m. The partial sum now holds every sublayer output of the current block up to this layer. It goes to the next layer together with the block list.',
    io: { in: [['p', 'B,S,7168', 'bf16'], ['m', 'B,S,7168', 'bf16']], out: [['p', 'B,S,7168', 'bf16']] },
    step: 'The FFN output joins the partial sum: p ← p + m.',
  };
  I.xout = {
    title: 'p · to the next layer', kind: 'io',
    what: 'The updated partial sum. After layer 92 an output AttnRes mixes it with all 8 earlier blocks before the final norm and the LM head.',
    io: { out: [['p', 'B,S,7168', 'bf16']] },
    step: 'The partial sum and the block list move on to layer i + 1.',
  };
  I.bout = {
    title: 'Blocks · to the next layer', kind: 'io',
    what: 'The block list, one entry longer if this layer was a boundary.',
    io: { out: [['blocks', 'n,B,S,7168', 'bf16']] },
    step: 'The block list moves on as well.',
  };

  // ---- KDA
  const kproj = (t, w, extra) => ({
    title: t, kind: 'gemm', prec: 'bf16',
    what: w, formula: extra,
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['', 'B,S,12288', 'bf16']] },
  });
  I.wq = Object.assign(kproj('q_proj · KDA queries', 'Projects each token to 96 query heads of 128 dims. Unlike Qwen3.5’s Gated DeltaNet, which packs q, k and v into one matrix and shares q/k heads between value heads, KDA has three separate full-rank projections with 96 heads each.', 'q̃ = x · W<sub>Q</sub>'),
    { weights: [{ n: 'W<sub>Q</sub>', hf: HF('self_attn.q_proj.weight'), shape: [12288, 7168], dt: 'bf16' }], code: { hf: 'KimiDeltaAttention.q_proj' },
      step: 'Three full-rank projections give 96 heads of queries, keys and values: {{B,S,12288}} each.' });
  I.wk = Object.assign(kproj('k_proj · KDA keys', 'Keys address the memory: a key decides which directions of the state a token writes to and which ones the next tokens read back.', 'k̃ = x · W<sub>K</sub>'),
    { weights: [{ n: 'W<sub>K</sub>', hf: HF('self_attn.k_proj.weight'), shape: [12288, 7168], dt: 'bf16' }], code: { hf: 'KimiDeltaAttention.k_proj' }, step: 'Keys {{B,S,12288}}.' });
  I.wv = Object.assign(kproj('v_proj · KDA values', 'Values are what gets stored under a key.', 'ṽ = x · W<sub>V</sub>'),
    { weights: [{ n: 'W<sub>V</sub>', hf: HF('self_attn.v_proj.weight'), shape: [12288, 7168], dt: 'bf16' }], code: { hf: 'KimiDeltaAttention.v_proj' }, step: 'Values {{B,S,12288}}.' });
  I.cq = {
    title: 'Short causal convolution + SiLU', kind: 'g16', prec: 'fp32 weights',
    what: 'A depthwise causal convolution over time with kernel 4: each of the 12,288 channels becomes a learned mix of its own values at the current and the 3 previous positions, followed by SiLU. q, k and v each have their own convolution. This gives the layer a sharp, local view of word order that the slowly-decaying memory cannot.',
    formula: 'y<sub>t,c</sub> = SiLU( Σ<sub>j=0..3</sub> w<sub>c,j</sub> · x<sub>t−j,c</sub> )',
    io: { in: [['x̃', 'B,S,12288', 'bf16']], out: [['x', 'B,S,12288', 'bf16']] },
    weights: [{ n: 'conv', hf: HF('self_attn.q_conv1d.weight') + ' (and k_conv1d, v_conv1d)', shape: [12288, 1, 4], dt: 'fp32', lookup: true }],
    code: { hf: 'ShortConvolution(kernel_size=4, activation="silu") from fla' },
    notes: ['No bias. In decode the layer needs the last 3 inputs of each channel: the conv state.'],
    step: 'Short causal convolutions (kernel 4) with SiLU mix each channel with its last 3 positions.',
  };
  I.ck = Object.assign({}, I.cq, { step: 'The keys get their own convolution.' });
  I.cv = Object.assign({}, I.cq, { step: 'So do the values.' });
  I.cst = {
    title: 'Conv state', kind: 'mem',
    what: 'The last 3 inputs of each of the 3 × 12,288 convolution channels, kept per sequence between decode steps: 221 kB in bf16 per layer. The fla reference keeps 4 columns (295 kB).',
    io: { out: [['conv state', '3,B,12288,3', 'bf16']] },
    cache: c => c.B * C.convBytesLayer,
    occ: () => 'per KDA layer at the current batch. It does not grow with L.',
    step: 'The convolutions read and update their small conv state.',
  };
  I.ql2 = {
    title: 'L2-normalize the queries', kind: 'op', prec: 'fp32',
    what: 'Inside the kernel each 128-dim query head is scaled to unit length and multiplied by 128<sup>−½</sup>. Normalized queries and keys keep the delta rule stable: a key of length 1 makes the write a clean projection.',
    io: { in: [['q', 'B,S,96,128', 'bf16']], out: [['q', 'B,S,96,128', 'fp32']] },
    code: { hf: 'use_qk_l2norm_in_kernel=True; scale = 128 ** -0.5' },
    step: 'Queries are L2-normalized and scaled by 128<sup>−½</sup>.',
  };
  I.kl2 = {
    title: 'L2-normalize the keys', kind: 'op', prec: 'fp32',
    what: 'Each 128-dim key head is scaled to unit length, so (I − β k k<sup>T</sup>) is a partial projection and the memory cannot blow up.',
    io: { in: [['k', 'B,S,96,128', 'bf16']], out: [['k', 'B,S,96,128', 'fp32']] },
    step: 'Keys are L2-normalized.',
  };
  I.fa = {
    title: 'f_a_proj · decay gate, down', kind: 'gemm', prec: 'bf16',
    what: 'First half of the low-rank decay gate: 7168 → 128. The decay of every key channel of every head is computed per token, but through a rank-128 bottleneck, which costs 2.5M parameters instead of 88M.',
    formula: 'z<sub>low</sub> = x · W<sub>f,a</sub>',
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['z<sub>low</sub>', 'B,S,128', 'bf16']] },
    weights: [{ n: 'W<sub>f,a</sub>', hf: HF('self_attn.f_a_proj.weight'), shape: [128, 7168], dt: 'bf16' }],
    step: 'The decay gate starts with a 7168 → 128 projection…',
  };
  I.fb = {
    title: 'f_b_proj · decay gate, up', kind: 'gemm', prec: 'bf16',
    what: 'Second half: 128 → 12,288, one logit per (head, key channel).',
    formula: 'z = z<sub>low</sub> · W<sub>f,b</sub> → view [B, S, 96, 128]',
    io: { in: [['z<sub>low</sub>', 'B,S,128', 'bf16']], out: [['z', 'B,S,12288', 'bf16']] },
    weights: [{ n: 'W<sub>f,b</sub>', hf: HF('self_attn.f_b_proj.weight'), shape: [12288, 128], dt: 'bf16' }],
    step: '…and expands back to one logit per head and key channel {{B,S,12288}}.',
  };
  I.alpha = {
    title: 'Decay gate (lower-bounded)', kind: 'op', prec: 'fp32',
    what: 'Turns the logits into a retention factor per key channel. K3.1 squashes the log-decay with a sigmoid so it always lies in (−5, 0): a channel keeps at least e<sup>−5</sup> ≈ 0.7% of its content per token and at most all of it. A<sub>h</sub> is a learned log-scale per head and dt_bias a learned bias per channel.',
    formula: 'g = −5 · σ( e<sup>A<sub>h</sub></sup> · (z + dt_bias) ), &nbsp;α = e<sup>g</sup>',
    io: { in: [['z', 'B,S,96,128', 'bf16']], out: [['α', 'B,S,96,128', 'fp32']] },
    weights: [{ n: 'A_log', hf: HF('self_attn.A_log'), shape: [128], dt: 'fp32', lookup: true, note: '96 used, 32 zero padding' },
      { n: 'dt_bias', hf: HF('self_attn.dt_bias'), shape: [12288], dt: 'fp32', lookup: true }],
    code: { hf: 'fla naive_kda_lowerbound_gate (use_gate_in_kernel, safe_gate, lower_bound = −5)' },
    notes: ['Kimi Linear used g = −e<sup>A</sup> · softplus(z + dt_bias), which is unbounded below. The bound lets every tile of the chunked kernel use Tensor Cores.',
      'The checkpoint stores A_log as [128] with the last 32 entries zero; the reference code expects [96] and SGLang trims it.'],
    links: [['Open the KDA lab', 'kdalab']],
    step: 'The decay gate: g = −5·σ(e<sup>A</sup>(z + b)), so each of the 128 key channels of each head keeps a fraction α ∈ (0.0067, 1) of its memory.',
  };
  I.wb = {
    title: 'b_proj · write strength', kind: 'gemm', prec: 'bf16',
    what: 'One logit per head that decides how strongly this token overwrites the memory.',
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['b', 'B,S,96', 'bf16']] },
    weights: [{ n: 'W<sub>b</sub>', hf: HF('self_attn.b_proj.weight'), shape: [96, 7168], dt: 'bf16' }],
    step: 'b_proj gives one write-strength logit per head.',
  };
  I.beta = {
    title: 'β = sigmoid(b)', kind: 'op', prec: 'fp32',
    what: 'The write strength β ∈ (0, 1). β = 1 replaces the value stored under the key; β near 0 leaves the memory unchanged. The sigmoid is applied inside the kernel.',
    io: { in: [['b', 'B,S,96', 'bf16']], out: [['β', 'B,S,96', 'fp32']] },
    code: { hf: 'use_beta_sigmoid_in_kernel=True' },
    step: 'β = σ(b) ∈ (0, 1).',
  };
  I.wg = {
    title: 'g_proj · output gate', kind: 'gemm', prec: 'bf16',
    what: 'A full-rank projection to 12,288 gate logits (use_full_rank_gate = true), one per output channel. They gate the normalized output of the memory. Kimi Linear used a low-rank gate here; K3.1 spends 88M parameters per layer on it.',
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['g', 'B,S,12288', 'bf16']] },
    weights: [{ n: 'W<sub>G</sub>', hf: HF('self_attn.g_proj.weight'), shape: [12288, 7168], dt: 'bf16' }],
    step: 'In parallel, g_proj computes 12,288 output-gate logits from the same input.',
  };
  I.kern = {
    title: 'KDA kernel', kind: 'op', prec: 'fp32',
    what: 'q, k, v, α and β enter the fla kernel and are cast to fp32. Every head keeps a 128 × 128 matrix S that maps keys to values. Per token the state first fades channel by channel, then the delta rule replaces what the memory returns for the new key by the new value, and finally the query reads the memory.',
    formula: 'S<sub>t</sub> = (I − β<sub>t</sub> k<sub>t</sub> k<sub>t</sub><sup>T</sup>) Diag(α<sub>t</sub>) S<sub>t−1</sub> + β<sub>t</sub> k<sub>t</sub> v<sub>t</sub><sup>T</sup> &nbsp;·&nbsp; õ<sub>t</sub> = S<sub>t</sub><sup>T</sup> q<sub>t</sub>',
    io: { in: [['q, k, v', 'B,S,96,128', 'fp32'], ['α', 'B,S,96,128', 'fp32'], ['β', 'B,S,96', 'fp32']], out: [['õ', 'B,S,96,128', 'fp32']] },
    code: { hf: 'fla.ops.kda: chunk_kda (prefill, chunk 64), fused_recurrent_kda (decode)' },
    notes: ['This is a delta rule with a diagonal-plus-low-rank transition, constrained so that it maps onto the same chunked algorithm as DeltaNet.',
      'Costs on the five steps count the recurrent form, 7 · 96 · 128² ≈ 11 MFLOP per token and layer. The chunked prefill does somewhat more arithmetic (≈ 17–18 MFLOP per token at chunk 64) in exchange for matrix-friendly tiles.'],
    links: [['Open the KDA lab', 'kdalab']],
    step: 'The KDA kernel runs the delta rule for 96 heads in fp32.',
  };
  I.st = {
    title: 'Recurrent state S', kind: 'mem',
    what: 'The whole memory of the layer: 96 heads × 128 × 128 fp32 values per sequence, 6.29 MB. It is all the KDA layer keeps from the past, however long the context. Across the 69 KDA layers that is 434 MB per sequence, plus 15 MB of conv state.',
    io: { out: [['S', 'B,96,128,128', 'fp32']] },
    cache: c => c.B * C.stateBytesLayer,
    occ: () => 'per KDA layer at the current batch (state + conv). It does not grow with L.',
    notes: ['vLLM’s K3 decode path keeps the state in fp32 and the conv state in bf16. SGLang can store the state in bf16, which halves it.',
      'Production packs these states into the same paged pool as the attention cache, and saves them only at prefix-cache boundaries (usually conversation turns).',
      'Speculative decoding: instead of snapshotting states, production replays the accepted draft tokens on chip.'],
    step: 'Each head’s 128 × 128 memory S is the only state carried across tokens.',
  };
  I.d1 = {
    title: 'Decay, channel by channel', kind: 'mm', prec: 'fp32',
    what: 'Row j of each head’s state (everything stored along key direction j) is multiplied by α<sub>t,j</sub>. This is where KDA differs from Gated DeltaNet: different directions of key space forget at different rates, chosen per token.',
    formula: 'S ← Diag(α<sub>t</sub>) · S',
    io: { in: [['S', 'B,96,128,128', 'fp32'], ['α<sub>t</sub>', 'B,96,128', 'fp32']], out: [['S', 'B,96,128,128', 'fp32']] },
    code: { ref: 'S = S * exp(g_t)[..., None]' },
    step: 'Step 1: every key channel of the memory fades by its own α.',
  };
  I.d2 = {
    title: 'Recall', kind: 'mm', prec: 'fp32',
    what: 'What the decayed memory currently returns for the new key.',
    formula: 'v̂ = S<sup>T</sup> k<sub>t</sub>',
    io: { in: [['S', 'B,96,128,128', 'fp32'], ['k<sub>t</sub>', 'B,96,128', 'fp32']], out: [['v̂', 'B,96,128', 'fp32']] },
    code: { ref: '(k_t[..., None] * S).sum(-2)' },
    step: 'Step 2: recall v̂ = Sᵀk, what the memory already says about this key.',
  };
  I.d3 = {
    title: 'Prediction error', kind: 'op', prec: 'fp32',
    what: 'The difference between the new value and the recalled one, scaled by the write strength. Only this surprise is written, which is why the rule is called the delta rule.',
    formula: 'δ = β<sub>t</sub> · (v<sub>t</sub> − v̂)',
    io: { in: [['v<sub>t</sub>, v̂', 'B,96,128', 'fp32'], ['β<sub>t</sub>', 'B,96', 'fp32']], out: [['δ', 'B,96,128', 'fp32']] },
    step: 'Step 3: δ = β(v − v̂), the part of the value the memory did not predict.',
  };
  I.d4 = {
    title: 'Write', kind: 'mm', prec: 'fp32',
    what: 'A rank-1 update per head. After it, reading the memory with k<sub>t</sub> returns (1 − β)·v̂ + β·v.',
    formula: 'S ← S + k<sub>t</sub> δ<sup>T</sup>',
    io: { in: [['S', 'B,96,128,128', 'fp32'], ['k<sub>t</sub>, δ', 'B,96,128', 'fp32']], out: [['S', 'B,96,128,128', 'fp32']] },
    code: { ref: 'S = S + outer(beta_t * k_t, v_t - recall)' },
    step: 'Step 4: write the correction with one outer product per head.',
  };
  I.d5 = {
    title: 'Read', kind: 'mm', prec: 'fp32',
    what: 'The query reads the updated memory. One 128 × 128 matrix-vector product per head, whatever the context length.',
    formula: 'õ<sub>t</sub> = S<sup>T</sup> q<sub>t</sub>',
    io: { in: [['S', 'B,96,128,128', 'fp32'], ['q<sub>t</sub>', 'B,96,128', 'fp32']], out: [['õ', 'B,S,96,128', 'fp32']] },
    step: 'Step 5: read õ = Sᵀq.',
  };
  I.gn = {
    title: 'Gated RMSNorm per head · o_norm', kind: 'op', prec: 'fp32',
    what: 'Each 128-dim head output is RMS-normalized with a gain γ shared by all heads, then multiplied by σ(g), the sigmoid of the output-gate logits for that head and channel.',
    formula: 'y = õ / rms(õ) ⊙ γ ⊙ σ(g)',
    io: { in: [['õ', 'B,S,96,128', 'fp32'], ['g', 'B,S,96,128', 'bf16']], out: [['y', 'B,S,96,128', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.o_norm.weight'), shape: [128], dt: 'fp32' }],
    code: { hf: 'fla FusedRMSNormGated(activation="sigmoid")' },
    step: 'The head outputs are normalized and gated by σ(g).',
  };
  I.lflat = { title: 'Flatten heads', kind: 'op', what: '[B, S, 96, 128] becomes [B, S, 12288]. A free reshape.', io: { out: [['y', 'B,S,12288', 'bf16']] }, step: 'The 96 heads are concatenated → {{B,S,12288}}.' };
  I.lout = {
    title: 'o_proj · KDA output projection', kind: 'gemm', prec: 'bf16',
    what: 'Mixes the 96 heads back into the 7168-dim model width.',
    formula: 'a = y · W<sub>O</sub>',
    io: { in: [['y', 'B,S,12288', 'bf16']], out: [['a', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'W<sub>O</sub>', hf: HF('self_attn.o_proj.weight'), shape: [7168, 12288], dt: 'bf16' }],
    notes: ['The five 88M-parameter projections (q, k, v, g, o) make KDA 444M parameters per layer, 1.9× a DSA layer. At batch 1 they are the largest block of weights a decode step reads: 61 GB over the 69 KDA layers, more than the 16 active experts per layer (26 GB in MXFP4).'],
    step: 'o_proj projects back to 7168 → the mixer output a.',
  };

  // ---- gated MLA
  I.wdq = {
    title: 'W<sub>DQ</sub> · query down-projection', kind: 'gemm', prec: 'bf16',
    what: 'First half of MLA’s low-rank query: each token is compressed to a 1536-dim query latent.',
    formula: 'c<sub>Q</sub> = x · W<sub>DQ</sub>',
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['c<sub>Q</sub>', 'B,S,1536', 'bf16']] },
    weights: [{ n: 'W<sub>DQ</sub>', hf: HF('self_attn.q_a_proj.weight'), shape: [1536, 7168], dt: 'bf16' }],
    code: { hf: 'KimiMLAAttention.q_a_proj' },
    step: 'W<sub>DQ</sub> compresses each token to a 1536-dim query latent.',
  };
  I.qn = {
    title: 'RMSNorm · q_a_layernorm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm on the query latent. In the reference code it is built with the class default ε = 10<sup>−6</sup>, while the layer norms use 10<sup>−5</sup>.',
    io: { in: [['c<sub>Q</sub>', 'B,S,1536', 'bf16']], out: [['ĉ<sub>Q</sub>', 'B,S,1536', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.q_a_layernorm.weight'), shape: [1536], dt: 'bf16' }],
    step: 'The query latent is RMS-normalized.',
  };
  I.wuq = {
    title: 'W<sub>UQ</sub> · query up-projection', kind: 'gemm', prec: 'bf16',
    what: 'Expands the latent to 96 heads × 192 dims: a 128-dim content part q<sub>nope</sub> and a 64-dim part q<sub>r</sub>.',
    formula: 'q = ĉ<sub>Q</sub> · W<sub>UQ</sub> → view [B, S, 96, 192]',
    io: { in: [['ĉ<sub>Q</sub>', 'B,S,1536', 'bf16']], out: [['q', 'B,S,18432', 'bf16']] },
    weights: [{ n: 'W<sub>UQ</sub>', hf: HF('self_attn.q_b_proj.weight'), shape: [18432, 1536], dt: 'bf16' }],
    step: 'W<sub>UQ</sub> expands to 96 heads × 192 = {{B,S,18432}}.',
  };
  I.qsp = {
    title: 'View and split the query', kind: 'op',
    what: '[B, S, 18432] → [B, S, 96, 192], split into q<sub>nope</sub> (128) and q<sub>r</sub> (64). No data moves.',
    io: { out: [['q<sub>nope</sub>', 'B,S,96,128', 'bf16'], ['q<sub>r</sub>', 'B,S,96,64', 'bf16']] },
    step: 'The query splits into q<sub>nope</sub> {{B,S,96,128}} and q<sub>r</sub> {{B,S,96,64}}.',
  };
  I.qr = {
    title: 'q<sub>r</sub> · the unrotated 64 dims', kind: 'op',
    what: 'In DeepSeek-V3 and Kimi K2 these 64 dims carry RoPE. K3.1, like K3, is NoPE everywhere (mla_use_nope = true), so they are just 64 more query dims per head that meet a key part shared by all heads. Attention in K3.1 is therefore position-blind; the KDA layers in between supply the order.',
    io: { in: [['q<sub>r</sub>', 'B,S,96,64', 'bf16']], out: [['q<sub>r</sub>', 'B,S,96,64', 'bf16']] },
    code: { hf: 'KimiMLAAttention: assert self.use_nope; no rotary embedding' },
    step: 'q<sub>r</sub> is not rotated: K3.1 uses no positional encoding.',
  };
  I.absorb = {
    title: 'Absorb W<sub>UK</sub> into the query', kind: 'g16', prec: 'bf16',
    what: 'Rather than expanding every cached latent into 96 keys, the key up-projection is moved to the query side, so attention runs directly on the 512-dim latent cache. Each head’s 128-dim content query becomes a 512-dim latent query.',
    formula: "q′ = einsum('bshd,hdc→bshc', q<sub>nope</sub>, W<sub>UK</sub>)",
    io: { in: [['q<sub>nope</sub>', 'B,S,96,128', 'bf16']], out: [['q′', 'B,S,96,512', 'bf16']] },
    weights: [{ n: 'W<sub>UK</sub>', hf: HF('self_attn.kv_b_proj.weight') + ' (rows 0–127 of each head)', shape: [96, 128, 512], dt: 'bf16' }],
    code: { hf: 'serving engines (FlashMLA-style decode); the HF reference expands K and V instead' },
    notes: ['kv_b_proj is stored as [24576, 512]; viewed as [96, 256, 512], rows 0–127 of each head are W<sub>UK</sub> and rows 128–255 are W<sub>UV</sub>.'],
    step: 'Decode: W<sub>UK</sub> is absorbed into the query → q′ {{B,S,96,512}}.',
  };
  I.wdkv = {
    title: 'W<sub>DKV</sub> ∥ W<sub>KR</sub> · joint KV down-projection', kind: 'gemm', prec: 'bf16',
    what: 'One GEMM gives the 512-dim KV latent and a 64-dim key part shared by all heads. These 576 values are everything the layer stores per token.',
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['[c<sub>KV</sub> ; k<sub>r</sub>]', 'B,S,576', 'bf16']] },
    weights: [{ n: '[W<sub>DKV</sub> ; W<sub>KR</sub>]', hf: HF('self_attn.kv_a_proj_with_mqa.weight'), shape: [576, 7168], dt: 'bf16' }],
    step: 'The joint down-projection produces c<sub>KV</sub> (512) and k<sub>r</sub> (64).',
  };
  I.kvsp = { title: 'Split latent | shared key', kind: 'op', what: 'A view: 576 → 512 + 64.', io: { out: [['c<sub>KV</sub>', 'B,S,512', 'bf16'], ['k<sub>r</sub>', 'B,S,64', 'bf16']] }, step: 'Split into c<sub>KV</sub> and k<sub>r</sub>.' };
  I.kr = {
    title: 'k<sub>r</sub> · shared key part, not rotated', kind: 'op',
    what: 'One 64-dim key slice per token, broadcast to all 96 heads (multi-query style). Without RoPE it is cached exactly as computed.',
    io: { out: [['k<sub>r</sub>', 'B,S,64', 'bf16']] },
    step: 'k<sub>r</sub> goes to the cache unrotated.',
  };
  I.kvn = {
    title: 'RMSNorm · kv_a_layernorm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm on the latent (ε = 10<sup>−6</sup>). The normalized latent is what gets cached.',
    io: { in: [['c<sub>KV</sub>', 'B,S,512', 'bf16']], out: [['ĉ<sub>KV</sub>', 'B,S,512', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.kv_a_layernorm.weight'), shape: [512], dt: 'bf16' }],
    step: 'The latent is normalized and appended to the cache.',
  };
  I.kvc = {
    title: 'Latent KV cache', kind: 'mem',
    what: 'The persistent per-layer cache: 512 bf16 values per token. Each step appends S rows and attention reads all L. With k<sub>r</sub>: 576 values = 1,152 B per token per MLA layer, 27.6 kB per token over the 24 MLA layers.',
    io: { in: [['write', 'B,S,512', 'bf16']], out: [['read', 'B,L,512', 'bf16']] },
    cache: c => 2 * c.B * c.L * C.kvRank,
    occ: (c, b) => 'in this layer for B = ' + c.B + ', L = ' + F.int(c.L) + '.',
    notes: ['At the full 1,048,576-token context one sequence needs 29.0 GB of MLA cache in bf16 (14.5 GB with vLLM’s FP8 KV cache).',
      'If all 93 layers were MLA it would be 112 GB: the hybrid keeps 26% of that.',
      'The HF reference instead caches expanded K and V (61,440 B per token per layer), which is impractical at long context.'],
    step: 'The new latent rows join the latent cache.',
  };
  I.pec = {
    title: 'k<sub>r</sub> cache', kind: 'mem',
    what: '64 values per token shared by all heads: 128 B per token per layer.',
    io: { in: [['write', 'B,S,64', 'bf16']], out: [['read', 'B,L,64', 'bf16']] },
    cache: c => 2 * c.B * c.L * C.rope,
    step: 'k<sub>r</sub> is appended to its cache.',
  };
  I.sc = {
    title: 'Attention scores (absorbed form)', kind: 'mm', prec: 'bf16',
    what: 'One 576-dim dot product per head and cached token: [q′ ; q<sub>r</sub>] · [c<sub>KV</sub> ; k<sub>r</sub>]. All 96 heads read the same cache rows, so the cache streams through once per step.',
    io: { in: [['q′', 'B,S,96,512', 'bf16'], ['q<sub>r</sub>', 'B,S,96,64', 'bf16'], ['c<sub>KV</sub>', 'B,L,512', 'bf16'], ['k<sub>r</sub>', 'B,L,64', 'bf16']], out: [['scores', 'B,S,96,L', 'fp32']] },
    notes: ['At L = 1M one decode step costs ≈ 0.22 TFLOP per MLA layer, ≈ 5.3 TFLOP over the 24 MLA layers: far more than the ≈ 0.2 TFLOP of all weight GEMMs together. Long-context decode in K3.1 is dominated by its 24 attention layers.'],
    step: 'Every head compares its 576-dim query with all L cached rows → {{B,S,96,L}}.',
  };
  I.scale = {
    title: 'Scale', kind: 'op',
    what: 'Scores are multiplied by 192<sup>−½</sup> ≈ 0.0722. There is no YaRN factor and no mscale because there is no RoPE to extend. Decode needs no mask; prefill adds the causal mask.',
    io: { in: [['scores', 'B,S,96,L', 'fp32']], out: [['scores', 'B,S,96,L', 'fp32']] },
    step: 'Scores are scaled by 192<sup>−½</sup>.',
  };
  I.smax = { title: 'Softmax over keys', kind: 'op', what: 'fp32 softmax over the L keys, computed online in fused kernels.', io: { out: [['P', 'B,S,96,L', 'bf16']] }, step: 'Softmax gives the attention probabilities.' };
  I.opr = {
    title: 'P · c<sub>KV</sub>', kind: 'mm', prec: 'bf16',
    what: 'The values are the same latent rows: each head averages 512-dim latents.',
    io: { in: [['P', 'B,S,96,L', 'bf16'], ['c<sub>KV</sub>', 'B,L,512', 'bf16']], out: [['o′', 'B,S,96,512', 'bf16']] },
    step: 'Each head averages the latent rows → o′ {{B,S,96,512}}.',
  };
  I.ov = {
    title: 'Up-project with W<sub>UV</sub>', kind: 'g16', prec: 'bf16',
    what: 'Maps each head’s 512-dim latent output to its 128-dim value space.',
    io: { in: [['o′', 'B,S,96,512', 'bf16']], out: [['o', 'B,S,96,128', 'bf16']] },
    weights: [{ n: 'W<sub>UV</sub>', hf: HF('self_attn.kv_b_proj.weight') + ' (rows 128–255 of each head)', shape: [96, 128, 512], dt: 'bf16' }],
    step: 'W<sub>UV</sub> maps each head to 128 value dims.',
  };
  I.flat = { title: 'Flatten heads', kind: 'op', what: '[B, S, 96, 128] → [B, S, 12288].', io: { out: [['o', 'B,S,12288', 'bf16']] }, step: 'Heads are concatenated → {{B,S,12288}}.' };
  I.mg = {
    title: 'g_proj · MLA output gate', kind: 'gemm', prec: 'bf16',
    what: 'A full-rank projection to one gate logit per head and value channel, computed from the same normalized input. Gating the attention output lets a head switch itself off for a token, which removes the attention-sink habit of dumping weight on the first tokens.',
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['g', 'B,S,12288', 'bf16']] },
    weights: [{ n: 'W<sub>G</sub>', hf: HF('self_attn.g_proj.weight'), shape: [12288, 7168], dt: 'bf16' }],
    step: 'g_proj computes 12,288 gate logits.',
  };
  I.gmul = {
    title: 'Output gate', kind: 'op', prec: 'bf16',
    what: 'Elementwise o ⊙ σ(g) before the output projection.',
    formula: 'ô = o ⊙ σ(g)',
    io: { in: [['o', 'B,S,12288', 'bf16'], ['g', 'B,S,12288', 'bf16']], out: [['ô', 'B,S,12288', 'bf16']] },
    step: 'The attention output is gated: o ⊙ σ(g).',
  };
  I.wo = {
    title: 'W<sub>O</sub> · output projection', kind: 'gemm', prec: 'bf16',
    what: 'Mixes the 96 gated heads back into the model width.',
    io: { in: [['ô', 'B,S,12288', 'bf16']], out: [['a', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'W<sub>O</sub>', hf: HF('self_attn.o_proj.weight'), shape: [7168, 12288], dt: 'bf16' }],
    notes: ['239.6M parameters per DSA layer: 232.2M of gated MLA, of which the gate and output projections are 176M, plus the 7.4M indexer.'],
    step: 'W<sub>O</sub> projects back to 7168.',
  };
  // ---- Gated DSA: entries that differ from Kimi K3, and the indexer
  const SGL = 'SGLang DSAIndexer (layers/attention/dsa/dsa_indexer.py)';
  I.absorb.code = { hf: 'serving engines (SGLang and FlashMLA-style sparse kernels); the K3.1 repository ships no modeling code' };
  I.absorb.step = 'W<sub>UK</sub> is absorbed into the query → q′ {{B,S,96,512}}, so attention runs directly on cached latents.';
  I.qn.what = 'RMSNorm on the query latent. Its output goes two ways: up to the 96 attention heads through W<sub>UQ</sub>, and across to the indexer’s wq_b.';
  I.qn.step = 'The normalized query latent feeds both the attention heads and the indexer.';
  I.iq = {
    title: 'wq_b · index queries', kind: 'gemm', prec: 'bf16',
    what: 'Turns the query latent that MLA already computed into 32 small index queries of 128 dims. These are the indexer’s own heads; they have nothing to do with the 96 attention heads.',
    formula: 'q<sub>I</sub> = ĉ<sub>Q</sub> · W<sub>q,b</sub> → view [B, S, 32, 128]',
    io: { in: [['ĉ<sub>Q</sub>', 'B,S,1536', 'bf16']], out: [['q<sub>I</sub>', 'B,S,32,128', 'bf16']] },
    weights: [{ n: 'W<sub>q,b</sub>', hf: HF('self_attn.indexer.wq_b.weight'), shape: [4096, 1536], dt: 'bf16' }],
    code: { hf: SGL, ref: 'q = self.wq_b(q_a_layernorm_output).view(-1, 32, 128)' },
    notes: ['6.3M of the indexer’s 7.4M parameters.'],
    step: 'Indexer: wq_b makes 32 small queries of 128 dims from the query latent.',
  };
  I.iw = {
    title: 'weights_proj · one weight per index head', kind: 'gemm', prec: 'bf16',
    what: 'Decides, per token, how much each of the 32 index heads counts in the final score. The output is multiplied by 32<sup>−½</sup>. The weights can be negative, so a head can also vote against a token.',
    formula: 'w = x · W<sub>w</sub> · 32<sup>−½</sup>',
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['w', 'B,S,32', 'bf16']] },
    weights: [{ n: 'W<sub>w</sub>', hf: HF('self_attn.indexer.weights_proj.weight'), shape: [32, 7168], dt: 'bf16' }],
    code: { hf: SGL },
    step: 'weights_proj says how much each index head counts for this token.',
  };
  I.ik = {
    title: 'wk · one index key per token', kind: 'gemm', prec: 'bf16',
    what: 'Every token gets a single 128-dim index key, shared by all 32 index heads. It is the only thing the indexer keeps per token, and 4.5 times smaller than the 576 values the attention caches.',
    formula: 'k<sub>I</sub> = x · W<sub>k</sub>',
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['k<sub>I</sub>', 'B,S,128', 'bf16']] },
    weights: [{ n: 'W<sub>k</sub>', hf: HF('self_attn.indexer.wk.weight'), shape: [128, 7168], dt: 'bf16' }],
    code: { hf: SGL },
    step: 'wk gives each token one 128-dim index key.',
  };
  I.ikn = {
    title: 'LayerNorm · k_norm', kind: 'op',
    what: 'A real LayerNorm (subtract the mean, divide by the standard deviation, then a learned gain and bias) on the index key. DeepSeek’s and GLM’s indexers would now rotate part of the key with RoPE; K3.1 does not (index_rope_dim = 0).',
    io: { in: [['k<sub>I</sub>', 'B,S,128', 'bf16']], out: [['k̂<sub>I</sub>', 'B,S,128', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.indexer.k_norm.weight'), shape: [128], dt: 'bf16' }, { n: 'bias', hf: HF('self_attn.indexer.k_norm.bias'), shape: [128], dt: 'bf16' }],
    step: 'The index key is LayerNormed; no positional rotation follows.',
  };
  I.ikc = {
    title: 'Index-key cache', kind: 'mem',
    what: 'A second per-layer cache next to the latents: 128 values per token. It adds 256 B per token and layer to the 1,152 B of K3, so the attention cache grows by 22%, from 27.6 to 33.8 kB per token over the 24 layers.',
    io: { in: [['write', 'B,S,128', 'bf16']], out: [['read', 'B,L,128', 'bf16']] },
    cache: c => c.B * c.L * C.idxBytesTokLayer,
    occ: (c) => 'in this layer for B = ' + c.B + ', L = ' + F.int(c.L) + ' (bf16).',
    notes: ['The byte counts assume the keys are cached in bf16; engines can also keep them in FP8.'],
    step: 'The key joins the index-key cache.',
  };
  I.isc = {
    title: 'Index scores', kind: 'mm',
    what: 'The cheap scan. For each query, every earlier token gets one number: 32 dot products of 128 dims, each passed through a ReLU and weighted by w. That is about 25× less arithmetic per token than the full attention needs, and it reads 256 B per token instead of 1,152 B.',
    formula: 'I<sub>s,t</sub> = Σ<sub>h=1..32</sub> w<sub>s,h</sub> · ReLU(q<sub>I s,h</sub> · k̂<sub>I t</sub> / √128)',
    io: { in: [['q<sub>I</sub>', 'B,S,32,128', 'bf16'], ['k̂<sub>I</sub>', 'B,L,128', 'bf16'], ['w', 'B,S,32', 'bf16']], out: [['I', 'B,S,L', 'fp32']] },
    code: { hf: SGL, ref: 'score = (weights[:, :, None] * relu(q @ k.T * 128 ** -0.5)).sum(heads)' },
    notes: ['This is the only part of a K3.1 decode step whose cost still grows with the context. At 1M tokens the 24 indexers cost ≈ 0.21 TFLOP per generated token, about as much as all weight GEMMs together.',
      'The scores are not attention weights. They only rank tokens and are then thrown away.'],
    links: [['Open the Sparse attention lab', 'sparse']],
    step: 'The cheap scan: every earlier token gets one score from 32 small ReLU dot products.',
  };
  I.itop = {
    title: 'Top-K selection', kind: 'route',
    what: 'Keeps the positions of the 2,048 best-scoring visible tokens for each query. With 2,048 tokens or fewer in the context nothing is dropped and the layer behaves like K3’s full attention.',
    formula: 'idx<sub>s</sub> = topK<sub>t ≤ s</sub>(I<sub>s,t</sub>), &nbsp;K = min(2048, visible tokens)',
    io: { in: [['I', 'B,S,L', 'fp32']], out: [['idx', 'B,S,K', 'int32']] },
    notes: ['Every query makes its own selection, so a token dropped now can be chosen again at the next step.',
      'Each of the 24 layers runs its own indexer (index_topk_freq = 1). GLM-5.3, by contrast, reuses a selection across layers.'],
    step: 'Only the positions of the 2,048 best tokens are kept.',
  };
  I.gsel = {
    title: 'Sparse select', kind: 'route',
    what: 'Gathers the K chosen rows from the latent cache and the shared-key cache for each query. Sparse kernels do this while attending, so no copy is materialized.',
    io: { in: [['cache rows', 'B,L,576', 'bf16'], ['idx', 'B,S,K', 'int32']], out: [['chosen rows', 'B,S,K,576', 'bf16']] },
    step: 'The attention kernel gathers just those rows from the cache.',
  };
  I.sc = {
    title: 'Attention scores on the chosen rows', kind: 'mm', prec: 'bf16',
    what: 'The same 576-dim dot products as in K3, for all 96 heads, but over at most 2,048 rows instead of all L.',
    io: { in: [['q′', 'B,S,96,512', 'bf16'], ['q<sub>r</sub>', 'B,S,96,64', 'bf16'], ['chosen c<sub>KV</sub>', 'B,S,K,512', 'bf16'], ['chosen k<sub>r</sub>', 'B,S,K,64', 'bf16']], out: [['scores', 'B,S,96,K', 'fp32']] },
    notes: ['Past 2,048 tokens this cost is flat: ≈ 0.43 GFLOP per generated token and layer. In Kimi K3 the same step reaches ≈ 220 GFLOP per layer at 1M tokens.'],
    links: [['Compare K3 and K3.1', 'vs']],
    step: 'All 96 heads score only the K chosen rows → {{B,S,96,K}}.',
  };
  I.scale = {
    title: 'Scale', kind: 'op',
    what: 'Scores are multiplied by 192<sup>−½</sup> ≈ 0.0722. No causal mask is needed, because the indexer only ranks tokens the query is allowed to see.',
    io: { in: [['scores', 'B,S,96,K', 'fp32']], out: [['scores', 'B,S,96,K', 'fp32']] },
    step: 'Scores are scaled by 192<sup>−½</sup>.',
  };
  I.smax = { title: 'Softmax over the chosen rows', kind: 'op', what: 'fp32 softmax over K entries. The tokens that were not chosen get exactly zero weight; the chosen ones share all of it.', io: { out: [['P', 'B,S,96,K', 'bf16']] }, step: 'Softmax over the K chosen tokens.' };
  I.opr = {
    title: 'P · chosen latents', kind: 'mm', prec: 'bf16',
    what: 'The values are the same latent rows: each head averages the chosen 512-dim latents.',
    io: { in: [['P', 'B,S,96,K', 'bf16'], ['chosen c<sub>KV</sub>', 'B,S,K,512', 'bf16']], out: [['o′', 'B,S,96,512', 'bf16']] },
    step: 'Each head averages the chosen latents → o′ {{B,S,96,512}}.',
  };
  I.kvc.what = 'The persistent per-layer cache: 512 bf16 values per token, exactly as in K3. Each step appends S rows, but a query now reads only the K rows its indexer chose. With k<sub>r</sub> and the index key a token takes 704 values = 1,408 B per DSA layer, 33.8 kB over the 24 layers.';
  I.kvc.notes = ['At the full 1,048,576-token context one sequence needs 35.4 GB of attention cache in bf16: 29.0 GB of latents, as in K3, plus 6.4 GB of index keys.',
    'Nothing is evicted: tokens that no query chooses stay in the cache, because a later query may need them.'];
  I.g_mla = {
    title: 'Gated DeepSeek Sparse Attention', kind: 'group',
    what: 'The 24 attention layers of K3.1. The attention itself is K3’s gated MLA, tensor for tensor. In front of it sits a small scoring network, the indexer, that looks at every cached token cheaply and hands the attention only the 2,048 most promising ones. Moonshot calls the combination Gated DSA.',
    notes: ['239.6M parameters per layer: 232.2M of gated MLA plus a 7.4M indexer.', 'These layers still give content-addressed access to any earlier token, but to at most 2,048 of them per query.'],
    links: [['What changed from Kimi K3', 'vs'], ['Open the Sparse attention lab', 'sparse']],
  };
  I.g_idx = {
    title: 'Indexer', kind: 'group',
    what: 'The only new network in K3.1: five tensors, 7,438,592 parameters per layer, 178.5M in all. It has the same shape as DeepSeek’s sparse-attention indexer: 32 query heads of 128 dims, one shared 128-dim key per token, ReLU dot products, a learned weight per head and a top-2,048 cut. Unlike DeepSeek’s and GLM’s, it uses no positional encoding.',
    notes: ['The K3.1 repository contains the configuration and the weights but no modeling code. The formula follows SGLang’s implementation of these tensors.', 'Moonshot has not said when or how the indexer was trained.'],
    links: [['Open the Sparse attention lab', 'sparse']],
  };

  // ---- latent MoE
  I.v0 = { title: 'Flatten tokens', kind: 'op', what: '[B, S, 7168] → [T, 7168]. Routing is per token.', io: { out: [['x', 'T,7168', 'bf16']] }, step: 'Tokens are flattened to {{T,7168}}.' };
  I.R = {
    title: 'Router', kind: 'route', prec: 'fp32',
    what: 'Scores each token against all 896 experts on the full-width input, before the latent projection. Sigmoid affinities plus a frozen balancing bias choose 16 experts; the weights come from the unbiased scores, renormalized to sum to 1 (routed_scaling_factor = 1.0).',
    formula: 'idx = top16(σ(x · W<sub>g</sub>) + e), &nbsp;w = s<sub>idx</sub> / Σ s<sub>idx</sub>',
    io: { in: [['x', 'T,7168', 'bf16']], out: [['idx', 'T,16', 'int64'], ['w', 'T,16', 'fp32']] },
    weights: [{ n: 'W<sub>g</sub>', hf: HF('block_sparse_moe.gate.weight'), shape: [896, 7168], dt: 'bf16' },
      { n: 'e (bias)', hf: HF('block_sparse_moe.gate.e_score_correction_bias'), shape: [896], dt: 'fp32', lookup: true }],
    code: { hf: 'KimiMoEGate (topk_method = noaux_tc, n_group = 1)' },
    links: [['Open the Router lab', 'router']],
    step: 'The router picks 16 of 896 experts for each token.',
  };
  I.r1 = { title: 'Router logits', kind: 'g16', prec: 'fp32', what: 'One logit per expert, computed in fp32.', io: { out: [['logits', 'T,896', 'fp32']] }, step: '896 logits per token.' };
  I.r2 = { title: 'Sigmoid affinities', kind: 'route', what: 's = σ(logits), kept aside for the weights.', io: { out: [['s', 'T,896', 'fp32']] }, step: 'Sigmoid affinities s.' };
  I.r3 = {
    title: 'Add the balancing bias', kind: 'route',
    what: 's<sub>b</sub> = s + e. K3 set e during pre-training with Quantile Balancing (K3 report §2.3.3) and froze it. In every layer I sampled, K3.1’s bias is bit-for-bit K3’s: post-training left it alone. At inference it only steers which experts win.',
    io: { out: [['s<sub>b</sub>', 'T,896', 'fp32']] },
    step: 'The frozen bias is added; it only affects selection.',
  };
  I.r4 = { title: 'Top-16', kind: 'route', what: 'The 16 highest biased scores among all 896 experts. With n_group = 1 there is no group restriction.', io: { out: [['idx', 'T,16', 'int64']] }, step: 'Top-16 experts → idx {{T,16}}.' };
  I.r5 = { title: 'Mixing weights', kind: 'route', what: 'The unbiased scores of the chosen 16, divided by their sum (+10<sup>−20</sup>) and multiplied by 1.0.', formula: 'w<sub>k</sub> = s<sub>idx k</sub> / Σ<sub>k′</sub> s<sub>idx k′</sub>', io: { out: [['w', 'T,16', 'fp32']] }, step: 'Weights from the raw scores, summing to 1.' };
  I.ld = {
    title: 'Latent down-projection', kind: 'gemm', prec: 'bf16',
    what: 'Stable LatentMoE: before dispatch every token is projected from 7168 to a 3584-wide latent, and all routed experts work in that latent. Dispatch and combine therefore move half as many values, and each expert is narrower on its input and output side.',
    formula: 'z = x · W<sub>down</sub>',
    io: { in: [['x', 'T,7168', 'bf16']], out: [['z', 'T,3584', 'bf16']] },
    weights: [{ n: 'W<sub>down</sub>', hf: HF('block_sparse_moe.routed_expert_down_proj.weight'), shape: [3584, 7168], dt: 'bf16' }],
    step: 'Tokens are projected into the 3584-wide expert latent.',
  };
  I.D = {
    title: 'Dispatch', kind: 'comm',
    what: 'Expert i receives the n<sub>i</sub> latent rows that selected it (Σ n<sub>i</sub> = 16T). With expert parallelism this is an all-to-all; each token is copied to 16 experts but only 3,584 values wide.',
    io: { in: [['z', 'T,3584', 'bf16'], ['idx', 'T,16', 'int64']], out: [['z<sub>i</sub>', 'n_i,3584', 'MXFP8 / bf16']] },
    notes: ['Bytes below assume MXFP8 dispatch (1 byte per value), as the card’s MXFP8 activations suggest.'],
    step: 'Each latent row is sent to its 16 experts.',
  };
  const eW = (n, hf, shape) => [{ n, hf: HF('block_sparse_moe.experts.{j}.' + hf + '.weight_packed'), shape, dt: 'mxfp4', note: 'logical shape; packed as U8 [out, in/2] + one E8M0 scale per 32 values in weight_scale' }];
  I.e1 = {
    title: 'Expert gate projection W<sub>1,i</sub>', kind: 'q4', prec: 'mxfp4',
    what: 'Routed expert i, 3584 → 3072, on its n<sub>i</sub> rows. Weights are MXFP4: 4-bit E2M1 values packed two per byte, with one shared 8-bit exponent (E8M0) per 32 values, 4.25 bits per weight. The model was trained quantization-aware in this format from SFT on, with expert inputs in MXFP8.',
    formula: 'a = z<sub>i</sub> · W<sub>1,i</sub>',
    io: { in: [['z<sub>i</sub>', 'n_i,3584', 'MXFP8']], out: [['a', 'n_i,3072', 'bf16']] },
    weights: eW('W<sub>1,i</sub>', 'w1', [3072, 3584]),
    notes: ['Stored as weight_packed U8 [3072, 1792] and weight_scale U8 [3072, 112].', 'Costs add up all experts: 16T rows; weight bytes count the expected number of distinct experts the batch touches.'],
    step: 'Each chosen expert runs a SiTU-GLU FFN in the latent, with MXFP4 weights.',
  };
  I.e3 = Object.assign({}, I.e1, { title: 'Expert up projection W<sub>3,i</sub>', formula: 'b = z<sub>i</sub> · W<sub>3,i</sub>', io: { in: [['z<sub>i</sub>', 'n_i,3584', 'MXFP8']], out: [['b', 'n_i,3072', 'bf16']] }, weights: eW('W<sub>3,i</sub>', 'w3', [3072, 3584]), step: 'Gate and up projections {{n_i,3072}}.' });
  I.eact = {
    title: 'SiTU-GLU', kind: 'op', prec: 'fp32',
    what: 'K3.1’s activation, used in every FFN. Like SwiGLU, but both branches are squashed by a scaled tanh, so the product is bounded by β<sub>1</sub>·β<sub>2</sub> = 100. The bound keeps activations inside the range MXFP8 can represent.',
    formula: 'out = β<sub>1</sub> tanh(a/β<sub>1</sub>) · σ(a) · β<sub>2</sub> tanh(b/β<sub>2</sub>), &nbsp;β<sub>1</sub> = 4, β<sub>2</sub> = 25',
    io: { in: [['a, b', 'n_i,3072', 'bf16']], out: [['g', 'n_i,3072', 'bf16']] },
    code: { hf: 'SituAndMul (activation_situ_beta = 4, activation_situ_linear_beta = 25)' },
    step: 'SiTU-GLU: a bounded SwiGLU.',
  };
  I.e2 = Object.assign({}, I.e1, { title: 'Expert down projection W<sub>2,i</sub>', formula: 'E<sub>i</sub>(z<sub>i</sub>) = g · W<sub>2,i</sub>', what: 'Back from 3072 to the 3584-wide latent, MXFP4.', io: { in: [['g', 'n_i,3072', 'MXFP8']], out: [['E<sub>i</sub>', 'n_i,3584', 'bf16']] }, weights: eW('W<sub>2,i</sub>', 'w2', [3584, 3072]), notes: ['Stored as weight_packed U8 [3584, 1536] and weight_scale U8 [3584, 96].'], step: 'The expert projects back to the latent.' });
  I.C = {
    title: 'Combine in the latent', kind: 'comm',
    what: 'Weights each expert output and sums the 16 contributions of a token, still 3584 wide. With expert parallelism this is the return all-to-all.',
    formula: 'u[t] = Σ<sub>k=1..16</sub> w[t,k] · E<sub>idx[t,k]</sub>(z<sub>t</sub>)',
    io: { in: [['E<sub>i</sub>', 'n_i,3584', 'bf16'], ['w', 'T,16', 'fp32']], out: [['u', 'T,3584', 'bf16']] },
    step: 'The 16 expert outputs are weighted and summed → u {{T,3584}}.',
  };
  I.lnorm = { title: 'RMSNorm · routed_expert_norm', kind: 'op', prec: 'bf16', what: 'Normalized LatentMoE: the mixed latent is RMS-normalized before it is projected back. This keeps its scale independent of how many experts agree.', io: { in: [['u', 'T,3584', 'bf16']], out: [['û', 'T,3584', 'bf16']] }, weights: [{ n: 'γ', hf: HF('block_sparse_moe.routed_expert_norm.weight'), shape: [3584], dt: 'bf16' }], step: 'The mixed latent is normalized…' };
  I.lu = { title: 'Latent up-projection', kind: 'gemm', prec: 'bf16', what: 'Back from the 3584-wide latent to 7168.', formula: 'y<sub>routed</sub> = û · W<sub>up</sub>', io: { in: [['û', 'T,3584', 'bf16']], out: [['y<sub>routed</sub>', 'T,7168', 'bf16']] }, weights: [{ n: 'W<sub>up</sub>', hf: HF('block_sparse_moe.routed_expert_up_proj.weight'), shape: [7168, 3584], dt: 'bf16' }], step: '…and projected back to 7168.' };
  I.s1 = {
    title: 'Shared experts · gate projection', kind: 'gemm', prec: 'bf16',
    what: 'Two shared experts, fused into one 6,144-wide SiTU-GLU FFN. Unlike the routed experts they work on the full 7168-wide input, every token goes through them with weight 1, and they stay in bf16.',
    io: { in: [['x', 'T,7168', 'bf16']], out: [['a', 'T,6144', 'bf16']] },
    weights: [{ n: 'W<sub>1,s</sub>', hf: HF('block_sparse_moe.shared_experts.gate_proj.weight'), shape: [6144, 7168], dt: 'bf16' }],
    step: 'In parallel every token runs through the two shared experts.',
  };
  I.s3 = Object.assign({}, I.s1, { title: 'Shared experts · up projection', io: { in: [['x', 'T,7168', 'bf16']], out: [['b', 'T,6144', 'bf16']] }, weights: [{ n: 'W<sub>3,s</sub>', hf: HF('block_sparse_moe.shared_experts.up_proj.weight'), shape: [6144, 7168], dt: 'bf16' }], step: 'Shared gate and up projections {{T,6144}}.' });
  I.sact = { title: 'Shared SiTU-GLU', kind: 'op', prec: 'fp32', what: 'SiTU-GLU, 6,144 wide.', io: { out: [['g', 'T,6144', 'bf16']] }, step: 'SiTU-GLU.' };
  I.s2 = Object.assign({}, I.s1, { title: 'Shared experts · down projection', what: 'Back to 7168.', io: { in: [['g', 'T,6144', 'bf16']], out: [['y<sub>shared</sub>', 'T,7168', 'bf16']] }, weights: [{ n: 'W<sub>2,s</sub>', hf: HF('block_sparse_moe.shared_experts.down_proj.weight'), shape: [7168, 6144], dt: 'bf16' }], step: 'The shared output y<sub>shared</sub>.' });
  I.F = { title: 'Routed + shared', kind: 'op', prec: 'bf16', what: 'm = y<sub>routed</sub> + y<sub>shared</sub>, reshaped to [B, S, 7168].', io: { out: [['m', 'B,S,7168', 'bf16']] }, step: 'Routed and shared outputs are added → m.' };

  // ---- overview
  I.tok = { title: 'Token ids', kind: 'io', what: 'B sequences of S token ids from a 163,840-entry tiktoken vocabulary (“160K” = 160 × 1024). Prefill feeds the prompt; each decode step feeds one new token per sequence.', io: { out: [['tokens', 'B,S', 'int64']] }, step: 'Token ids {{B,S}} enter the model.' };
  I.emb = { title: 'Embedding', kind: 'g16', prec: 'bf16', what: 'A [163840 × 7168] bf16 lookup table. Its output is both the input of layer 0 and the first AttnRes source b<sub>0</sub>, which every later sublayer can still attend to.', io: { in: [['tokens', 'B,S', 'int64']], out: [['x<sub>0</sub>', 'B,S,7168', 'bf16']] }, weights: [{ n: 'E', hf: 'language_model.model.embed_tokens.weight', shape: [163840, 7168], dt: 'bf16', lookup: true }], step: 'Each id picks its 7168-dim row → {{B,S,7168}}.' };
  I.vis = {
    title: 'MoonViT-V2 vision encoder', kind: 'stack',
    what: 'Native vision, trained from scratch: a 27-layer ViT of width 1024 (12 heads, patch 14, 401M parameters) with a learnable 2-D position table and 2-D RoPE inside its attention. Groups of 2 × 2 patches (and up to 4 video frames, averaged) become 4096-dim tokens; a two-layer MLP (4096 → 4096 → 7168, 46M parameters) and an RMSNorm map them to the model width.',
    io: { out: [['image tokens', 'n,7168', 'bf16']] },
    notes: ['Up to 16,384 LM tokens per image (3584 × 3584 pixels).', 'Not part of the 104.2B “used per token” figure.'],
    step: 'Images, if any, go through MoonViT-V2…',
  };
  I.mix = { title: 'Splice image features', kind: 'op', what: 'Every placeholder token &lt;|media_pad|&gt; (id 163605) is replaced by that image’s projected features. With no positional encoding in the LM there are no special image positions: image tokens are ordinary tokens in order.', step: '…and replace the placeholder tokens.' };
  I.stack_kda = {
    title: 'KDA layers', kind: 'stack',
    what: '69 of the 93 layers: Kimi Delta Attention followed by the latent MoE (layer 0 has a dense FFN instead). Each keeps a fixed 6.5 MB of state per sequence. Double-click to open.',
    links: [['Open the KDA layer', 'kda']], multiplier: 'all 69 KDA layers',
    step: 'Three KDA layers: linear attention with a fixed-size memory, each followed by the latent MoE…',
  };
  I.stack_mla = {
    title: 'Gated DSA layers', kind: 'stack',
    what: 'Every fourth layer (3, 7, …, 91): gated latent attention over at most 2,048 tokens per query, chosen from the whole context by an indexer, followed by the latent MoE. These 24 layers (with layer 92) hold the KV cache and are the only ones whose architecture changed from Kimi K3. Double-click to open.',
    links: [['Open the Gated DSA layer', 'dsa'], ['What changed from Kimi K3', 'vs']], multiplier: '23 DSA layers (3 … 91)',
    step: '…then one Gated DSA layer, which can reach any earlier token but reads only the 2,048 its indexer picks. The pattern repeats 23 times.',
  };
  I.l92 = { title: 'Layer 92 · extra DSA layer', kind: 'stack', what: 'The backbone ends with one additional attention layer, as in Kimi K3, so layers 91 and 92 are both Gated DSA.', links: [['Open the Gated DSA layer', 'dsa']], step: 'An extra Gated DSA layer closes the stack.' };
  I.arout = {
    title: 'Output AttnRes', kind: 'route', prec: 'bf16 / fp32',
    what: 'Before the final norm, one more AttnRes call with its own query mixes all 9 depth sources: the embedding, the 7 full block sums and the partial sum of the last block (layers 84–92). The LM head therefore reads a learned blend of depths rather than the last layer’s output.',
    weights: [{ n: 'res_proj', hf: 'language_model.model.output_attn_res_proj.weight', shape: [1, 7168], dt: 'bf16' }, { n: 'res_norm γ', hf: 'language_model.model.output_attn_res_norm.weight', shape: [7168], dt: 'bf16' }],
    links: [['Open the AttnRes lab', 'attnres']],
    step: 'An output AttnRes blends all 9 depth sources.',
  };
  I.kvbank = {
    title: 'Inference cache', kind: 'mem',
    what: 'What survives between decode steps: the cache of the 24 DSA layers (576 latent values and a 128-dim index key per token per layer, 33.8 kB per token) and the fixed-size state of the 69 KDA layers (449 MB per sequence). AttnRes adds nothing.',
    cache: c => M.cacheBytes(c.B, c.L),
    occ: (c) => 'for B = ' + c.B + ', L = ' + F.int(c.L) + ': ' + F.si(M.kvBytes(c.B, c.L), 'B') + ' latents and index keys + ' + F.si(M.stateBytes(c.B), 'B') + ' KDA state.',
    notes: ['At 1M tokens: 35.9 GB per sequence in bf16: 29.0 GB of latents, 6.4 GB of index keys and 0.45 GB of KDA state. Kimi K3 needs 29.4 GB; the index keys are the price of sparse attention.',
      'Production stores both kinds in one paged pool with blocks of 1024–6144 tokens and reuses prefixes at 512-token granularity (described for K3; Moonshot has not said whether K3.1 differs).'],
    links: [['Compute & memory', 'memory']],
    step: 'The cache: DSA layers append latents and index keys, KDA layers overwrite their fixed state.',
  };
  I.depth = {
    title: 'AttnRes depth blocks', kind: 'route',
    what: 'Per token and only inside one forward pass: the embedding b<sub>0</sub>, up to 7 finished block sums and the running partial sum. 9 × 7168 values = 129 kB per token in bf16. In a long prefill they add up (≈ 15 GB for 128K tokens), so engines shard them along the sequence and prefill in chunks.',
    links: [['Open the AttnRes lab', 'attnres']],
    step: 'Alongside, each token carries its depth blocks for Attention Residuals.',
  };
  I.sched = {
    title: 'Layer schedule', kind: 'group',
    what: 'Each row is one 12-layer AttnRes depth block; each cell is a layer. The hybrid pattern (3 KDA, 1 Gated DSA) runs from layer 0 to 91 and an extra DSA layer ends the stack at 92. Layer 0 is the only one with a dense FFN. The config lists these layers 1-based (dsa_layers = 4, 8, …, 92, 93); the checkpoint is 0-based.',
  };
  I.fn = { title: 'Final RMSNorm', kind: 'op', prec: 'bf16', what: 'RMSNorm of the output AttnRes result.', weights: [{ n: 'γ', hf: 'language_model.model.norm.weight', shape: [7168], dt: 'bf16' }], step: 'Final RMSNorm.' };
  I.last = { title: 'Keep the last position', kind: 'op', what: 'Only the last position of each sequence is needed to predict the next token.', io: { out: [['h', 'B,7168', 'bf16']] }, step: 'Keep the last position → {{B,7168}}.' };
  I.head = { title: 'LM head', kind: 'g16', prec: 'bf16', what: 'Projects onto the 163,840-token vocabulary. Separate from the embedding; 2.35 GB in bf16.', io: { in: [['h', 'B,7168', 'bf16']], out: [['logits', 'B,163840', 'fp32']] }, weights: [{ n: 'W<sub>head</sub>', hf: 'language_model.lm_head.weight', shape: [163840, 7168], dt: 'bf16' }], step: 'The LM head scores all 163,840 tokens.' };
  I.sample = { title: 'Sampling', kind: 'route', what: 'Softmax with the request’s temperature and top-p, then one token per sequence.', io: { out: [['token', 'B', 'int64']] }, step: 'One token is sampled per sequence.' };
  I.next = { title: 'Next token', kind: 'io', what: 'Fed back in the next decode step. DSA layers append one cache row and one index key; KDA layers update their state in place.', io: { out: [['token', 'B', 'int64']] }, step: 'The new token {{B}} is ready.' };

  // ---- groups
  I.g_kda = {
    title: 'Kimi Delta Attention', kind: 'group',
    what: 'The token mixer of 69 layers. Each of 96 heads keeps a 128 × 128 matrix that maps keys to values. Every token first lets each key channel of that memory fade at its own rate, then writes its value with the delta rule (store only what the memory did not already predict), then reads the memory with its query. Work and memory per token do not depend on the context length.',
    notes: ['443.7M parameters per layer, almost all in five full-rank projections (q, k, v, output gate, output).',
      'Introduced in Kimi Linear (arXiv 2510.26692); K3 added the bounded decay and the full-rank output gate, and K3.1 keeps both.'],
    links: [['Open the KDA lab', 'kdalab']],
  };
  I.g_rule = Object.assign({}, I.kern, { title: 'Delta rule with channel-wise decay', kind: 'group', io: undefined });
  I.g_moe = {
    title: 'Latent MoE', kind: 'group',
    what: 'The FFN of layers 1–92. A sigmoid router on the full-width input picks 16 of 896 experts. The token is projected into a 3584-wide latent, the experts (SiTU-GLU, 3072 wide, MXFP4) work there, their weighted sum is normalized and projected back. Two shared experts run on the full-width input in bf16.',
    notes: ['29.78B parameters per layer, 99.4% of them routed experts; 0.73B used per token.', '98% of all K3.1 parameters are routed experts.'],
    links: [['Open the Router lab', 'router']],
  };
  I.g_router = Object.assign({}, I.R, { title: 'Router detail', kind: 'group', io: undefined, weights: undefined });
  I.g_exp = { title: 'Routed expert i', kind: 'group', what: 'One of 896 SiTU-GLU FFNs, 3584 → 3072 → 3584 in the latent, 33.0M parameters, 17.5 MB in MXFP4. It processes only the n<sub>i</sub> rows routed to it: 16T / 896 on average.' };
  I.g_shared = { title: 'Shared experts', kind: 'group', what: 'Two shared experts, stored fused as one 6,144-wide FFN on the full-width input. Every token uses them with weight 1.' };
  I.g_blk = { title: 'The repeating group', kind: 'group', what: 'Layers 0–91 are 23 copies of (KDA, KDA, KDA, Gated DSA). Every layer ends with the latent MoE, except layer 0 whose FFN is dense. A 93rd layer (92) adds one more Gated DSA layer.' };

  // =====================================================================================
  // Walkthroughs
  // =====================================================================================
  const TOP = [['pin', 'blk'], ['ar1'], ['bnd'], ['n1']];
  const MID = [['plus1'], ['ar2'], ['n2']];
  const MOE_STEPS = [['v0'], ['R'], ['r1'], ['r2'], ['r3'], ['r4'], ['r5'], ['ld'], ['D'], ['e1', 'e3'], ['eact'], ['e2'], ['C'], ['lnorm'], ['lu'],
    ['s1', 's3'], ['sact'], ['s2'], ['F'], ['plus2'], ['xout', 'bout']];
  function steps(view) {
    if (view === 'overview') {
      return [['tok'], ['emb'], ['vis'], ['mix'], ['stack_kda'], ['stack_mla'], ['l92'], ['kvbank'], ['depth'], ['arout'], ['fn'], ['last'], ['head'], ['sample'], ['next'],
        { ids: ['tok'], loop: true }];
    }
    let mix;
    if (view === 'kda') {
      mix = [['wq', 'wk', 'wv'], ['cst'], ['cq', 'ck', 'cv'], ['ql2', 'kl2'], ['fa'], ['fb'], ['alpha'], ['wb'], ['beta'], ['kern'], ['st'],
        ['d1'], ['d2'], ['d3'], ['d4'], ['d5'], ['wg'], ['gn'], ['lflat'], ['lout']];
    } else {
      mix = [['wdq'], ['qn'], ['wuq'], ['qsp'], ['qr']];
      mix.push(['absorb'], ['wdkv'], ['kvsp'], ['kvn'], ['kr'], ['kvc'], ['pec'], ['iq'], ['iw'], ['ik'], ['ikn'], ['ikc'], ['isc'], ['itop'], ['gsel'],
        ['sc'], ['scale'], ['smax'], ['opr'], ['ov'], ['flat'], ['mg'], ['gmul'], ['wo']);
    }
    return TOP.concat(mix, MID, MOE_STEPS);
  }

  const headline = { overview: 'Kimi K3.1 Pro at a glance', kda: 'Kimi Delta Attention layer', dsa: 'Gated DSA layer' };
  const intro = {
    overview: 'Kimi K3.1 Pro is Moonshot AI’s post-trained successor to Kimi K3: the same 93-layer, 2.8-trillion-parameter model with 104B used per token, native vision and a 1M-token context, and one change in architecture. Its 24 attention layers no longer read the whole context. A small indexer in each of them picks the 2,048 most relevant tokens and only those are attended to (Gated DSA). The 69 Kimi Delta Attention layers, Attention Residuals and the latent MoE are unchanged in shape. The K3 vs K3.1 tab lists every difference. Click a block for its description, shapes and cost; double-click a layer stack to open it.',
    kda: 'One KDA layer, the layout of 69 of the 93 layers (0, 1, 2, 4, 5, 6, …). On top, Attention Residuals pick the layer’s input from the depth blocks; then Kimi Delta Attention mixes tokens through a 128 × 128 memory per head; a second AttnRes feeds the latent MoE. Every arrow carries its tensor shape; switch Shapes to Numbers to see the sizes for the current batch and context.',
    dsa: 'One Gated DSA layer, the layout of layers 3, 7, …, 91 and 92. The attention is Kimi K3’s gated latent attention with 96 heads and no positional encoding. New in K3.1 is the indexer on the right: it scores every cached token cheaply and passes the 2,048 best positions to the attention, which reads nothing else. Decode and prefill use the same path here, as SGLang’s sparse kernel does. The AttnRes skeleton and the latent MoE are identical to the KDA layer.',
  };
  function tiles(v, c) {
    if (v === 'overview') {
      return [[pm(P.total), 'parameters (with vision)'], [pm(P.active), 'used per token'],
        ['93', 'layers: 69 KDA + 24 Gated DSA'], [F.si(M.cacheBytes(c.B, c.L), 'B'), 'cache at the current B and L']];
    }
    const lc = layerCost(v, c);
    return [[pm(v === 'kda' ? P.kdaLayer : P.mlaLayer), 'parameters per layer'],
      [pm(v === 'kda' ? P.kdaLayerActive : P.mlaLayerActive), 'used per token'],
      [F.si(lc.flops, 'FLOP'), 'this layer, current settings'], [F.si(lc.w, 'B'), 'weights read this step']];
  }
  function counter(id, t) {
    const j = Math.min(22, Math.floor(t * 23));
    return id === 'stack_kda' ? 'group ' + (j + 1) + '/23 · layers ' + 4 * j + '–' + (4 * j + 2) : 'group ' + (j + 1) + '/23 · layer ' + (4 * j + 3);
  }

  window.KK31_GRAPH = { views, info: I, cost: COST, steps, intro, headline, tiles, counter, multiplier, layerCost, layerOps, mixerCost, ffnCost, coreFlops, modelCost, OPS };
})();
