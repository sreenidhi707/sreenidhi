/* GLM-5.3 inference explorer: diagram views (nodes, edges, groups), block descriptions, costs, walkthroughs.
   Coordinates are canvas pixels; node x/y are top-left corners. Labels may contain {{shape}} templates.
   Weights are written [in × out] and applied as y = x · W. Node tags (v): abs / mat = attention kernel,
   full / shared = layer with its own indexer / layer that reuses the previous indices. */
(function () {
  'use strict';
  const M = window.GLM53, C = M.C, P = M.P, K = M.cost, F = M.fmt;

  const lbl = (t, ...m) => '<div class="t">' + t + '</div>' + m.map(x => '<div class="m">' + x + '</div>').join('');
  const N = (id, cx, y, w, h, cat, label, o) => Object.assign({ id, x: cx - w / 2, y, w, h, cat, label }, o || {});
  const NX = (id, x, y, w, h, cat, label, o) => Object.assign({ id, x, y, w, h, cat, label }, o || {});
  const G = (id, x, y, w, h, title, o) => Object.assign({ id, x, y, w, h, title, group: true }, o || {});
  const E = (from, to, label, o) => Object.assign({ from, to, label: label || '' }, o || {});
  const pm = F.params;

  // =====================================================================================
  // Layer views (dense and MoE share the residual skeleton, the MLA block and the indexer)
  // =====================================================================================
  function attentionPart() {
    const nodes = [
      N('xin', 825, 96, 560, 34, 'io', 'x<sub>in</sub> {{B,S,6144}} bf16 · residual stream entering layer i'),
      N('dot1', 825, 148, 10, 10, 'dot', ''),
      N('n1', 825, 172, 380, 48, 'op', lbl('RMSNorm · input_layernorm', 'γ [6144] · ε = 1e-5')),
      // query path
      N('wdq', 510, 300, 330, 70, 'gemm', lbl('W<sub>DQ</sub> · query down-projection', 'W [6144 × 2048] FP8', '12.6M params')),
      N('qn', 510, 405, 310, 46, 'op', lbl('RMSNorm · q_a_layernorm', 'γ [2048]')),
      N('wuq', 510, 485, 330, 70, 'gemm', lbl('W<sub>UQ</sub> · query up-projection', 'W [2048 × 16384] FP8', '33.6M params')),
      N('qsp', 510, 590, 300, 40, 'op', lbl('view [B, S, 64, 256] → split 192 | 64')),
      N('qrope', 370, 670, 250, 58, 'op', lbl('RoPE on q<sub>pe</sub>', '32 rotation pairs per head · θ = 8·10<sup>6</sup>')),
      N('absorb', 650, 660, 260, 78, 'g16', lbl('absorb W<sub>UK</sub>: q′ = q<sub>nope</sub> · W<sub>UK</sub>', 'W<sub>UK</sub> [64 × 192 × 512] bf16', 'einsum bshd,hdc→bshc'), { v: 'abs' }),
      // key/value path
      N('wdkv', 1105, 300, 340, 70, 'gemm', lbl('W<sub>DKV</sub> ∥ W<sub>KR</sub> · joint KV down-projection', 'W [6144 × 576] FP8', '3.5M params')),
      N('kvsp', 1105, 405, 200, 40, 'op', lbl('split 512 | 64')),
      N('krope', 960, 485, 250, 48, 'op', lbl('RoPE on k<sub>pe</sub>', 'one key shared by all heads')),
      N('kvn', 1250, 485, 250, 48, 'op', lbl('RMSNorm · kv_a_layernorm', 'γ [512]')),
      N('pec', 960, 565, 250, 78, 'mem', lbl('k_rot cache · RoPE keys', '{{B,L,64}} bf16', 'append S rows each step')),
      N('kvc', 1250, 565, 250, 78, 'mem', lbl('k_pass cache · latent', '{{B,L,512}} bf16', 'append S rows each step')),
      // sparse selection + absorbed attention core
      NX('gsel', 830, 690, 570, 50, 'route', lbl('sparse select: gather the K indexed rows for each query', '{{B,L,576}} → {{B,S,K,576}}'), { v: 'abs' }),
      NX('sc', 260, 790, 1140, 62, 'mm', lbl('scores = q′ · c<sub>KV</sub><sup>T</sup> + q<sub>pe</sub> · k<sub>pe</sub><sup>T</sup> &nbsp;over the K selected rows only',
        '{{B,S,64,512}} · {{B,S,K,512}}<sup>T</sup> + {{B,S,64,64}} · {{B,S,K,64}}<sup>T</sup> → {{B,S,64,K}}'), { v: 'abs' }),
      N('scale', 825, 890, 660, 46, 'op', lbl('× 1/16 = 256<sup>−½</sup> &nbsp;(no mask needed: only visible keys were selected)'), { v: 'abs' }),
      N('smax', 825, 970, 330, 40, 'op', lbl('softmax over K (fp32) → P'), { v: 'abs' }),
      N('opr', 825, 1045, 460, 58, 'mm', lbl('o′ = P · selected latents', '{{B,S,64,K}} · {{B,S,K,512}} → {{B,S,64,512}}'), { v: 'abs' }),
      N('ov', 825, 1135, 460, 70, 'g16', lbl('o = o′ · W<sub>UV</sub>', 'W<sub>UV</sub> [64 × 512 × 256] bf16', 'einsum bshc,hcd→bshd'), { v: 'abs' }),
      N('flat', 825, 1235, 300, 40, 'op', lbl('flatten heads → {{B,S,16384}}')),
      N('wo', 825, 1310, 340, 70, 'gemm', lbl('W<sub>O</sub> · output projection', 'W [16384 × 6144] FP8', '100.7M params')),
      // variant B: expand all latents, dense attention under an index mask (the transformers reference path)
      N('b1', 1675, 335, 390, 88, 'gemm', lbl('W<sub>UKV</sub> · expand latents to K, V', 'W [512 × 28672] FP8 · 14.7M params', '{{B,L,512}} → {{B,L,64,448}}'), { v: 'mat' }),
      N('b2', 1675, 443, 390, 66, 'op', lbl('K = [K<sub>nope</sub> ; k<sub>pe</sub>] &nbsp;·&nbsp; V', 'K {{B,L,64,256}} · V {{B,L,64,256}}'), { v: 'mat' }),
      N('b3', 1675, 529, 390, 46, 'op', lbl('Q = [q<sub>nope</sub> ; q<sub>pe</sub>] → {{B,S,64,256}}'), { v: 'mat' }),
      N('b4', 1675, 595, 390, 58, 'mm', lbl('scores = Q · K<sup>T</sup> / 16 + causal mask + index mask', '→ {{B,S,64,L}}'), { v: 'mat' }),
      N('b5', 1675, 673, 390, 40, 'op', lbl('softmax over L → P'), { v: 'mat' }),
      N('b6', 1675, 733, 390, 58, 'mm', lbl('O = P · V', '{{B,S,64,L}} · {{B,L,64,256}} → {{B,S,64,256}}'), { v: 'mat' }),
      NX('bnote', 1480, 800, 390, 44, 'note', 'What transformers runs: every latent is expanded and the L − K unselected keys get −∞. Same result as the sparse kernel, dense cost.', { v: 'mat' }),
      // indexer
      N('iq', 2060, 345, 170, 70, 'gemm', lbl('wq_b · index queries', '[2048 × 4096] FP8', '32 heads × 128'), { v: 'full' }),
      N('ik', 2270, 345, 170, 70, 'gemm', lbl('wk · index key', '[6144 × 128] FP8', '1 head × 128'), { v: 'full' }),
      N('irq', 2060, 445, 170, 40, 'op', lbl('RoPE · dims 0–63'), { v: 'full' }),
      N('ikn', 2270, 445, 170, 40, 'op', lbl('LayerNorm · k_norm'), { v: 'full' }),
      N('irk', 2270, 510, 170, 40, 'op', lbl('RoPE · dims 0–63'), { v: 'full' }),
      N('ikc', 2270, 580, 170, 70, 'mem', lbl('index keys', '{{B,L,128}} bf16', 'append S rows'), { v: 'full' }),
      NX('iw', 2010, 550, 140, 70, 'g16', lbl('weights_proj', '[6144 × 32] bf16', '× 32<sup>−½</sup>'), { v: 'full' }),
      NX('isc', 1960, 690, 400, 76, 'mm', lbl('index score I = Σ<sub>h</sub> w<sub>h</sub> · ReLU(q<sub>h</sub> · k) / √128', '{{B,S,32,128}} · {{B,L,128}}<sup>T</sup> → {{B,S,L}}', 'every earlier token gets one score'), { v: 'full' }),
      N('itop', 2160, 796, 400, 56, 'route', lbl('top-k of the visible keys · K = min(2048, L)', '→ {{B,S,K}} int32'), { v: 'full' }),
      N('ihub', 2160, 882, 400, 50, 'route', lbl('topk_indices {{B,S,K}}', 'used here, and handed on to layer i+1')),
      NX('iprev', 1960, 958, 400, 40, 'io', 'prev_topk_indices from layer i−1 (reused as is)', { v: 'shared' }),
      // residual
      N('plus1', 825, 1465, 36, 36, 'plus', '+'),
      N('dot2', 825, 1545, 10, 10, 'dot', ''),
      N('n2', 825, 1575, 380, 48, 'op', lbl('RMSNorm · post_attention_layernorm', 'γ [6144] · ε = 1e-5')),
    ];
    const groups = [
      G('g_attn', 200, 250, 2200, 1170, 'Multi-head Latent Attention (MLA) with DeepSeek Sparse Attention · 64 heads · cache = 512-dim latent + 64-dim RoPE key · each query attends to at most 2,048 tokens'),
      G('g_varB', 1465, 295, 420, 560, 'Variant B · masked dense (reference code)', { dashed: true, v: 'mat' }),
      G('g_idx', 1940, 295, 440, 720, 'Indexer · runs in 21 of 78 layers', { dashed: true }),
    ];
    const edges = [
      E('xin', 'dot1', '', { noArrow: true }),
      E('dot1', 'n1'),
      E('n1', 'wdq', 'h {{B,S,6144}}', { pts: [[825, 236], [510, 236]], lp: [655, 236] }),
      E('n1', 'wdkv', 'h {{B,S,6144}}', { pts: [[825, 236], [1105, 236]], lp: [990, 236] }),
      E('wdq', 'qn', 'c<sub>Q</sub> {{B,S,2048}}'),
      E('qn', 'wuq', '{{B,S,2048}}'),
      E('wuq', 'qsp', 'q {{B,S,16384}}'),
      E('qsp', 'qrope', 'q<sub>pe</sub> {{B,S,64,64}}', { fa: 370 }),
      E('qsp', 'absorb', 'q<sub>nope</sub> {{B,S,64,192}}', { fa: 650 }),
      E('wdkv', 'kvsp', '{{B,S,576}}'),
      E('kvsp', 'kvn', 'c<sub>KV</sub> {{B,S,512}}', { f: [0.85, 1], lp: [1312, 463] }),
      E('kvsp', 'krope', 'k<sub>pe</sub> {{B,S,64}}', { f: [0.15, 1], lp: [905, 463] }),
      E('kvn', 'kvc', 'write {{B,S,512}}'),
      E('krope', 'pec', 'write {{B,S,64}}'),
      E('pec', 'gsel', 'read', { ta: 960 }),
      E('kvc', 'gsel', 'read', { ta: 1250 }),
      E('qrope', 'sc', 'q<sub>pe</sub> {{B,S,64,64}}', { ta: 370 }),
      E('absorb', 'sc', 'q′ {{B,S,64,512}}', { ta: 650 }),
      E('gsel', 'sc', 'k<sub>pe</sub> {{B,S,K,64}}', { fa: 960, ta: 960 }),
      E('gsel', 'sc', 'c<sub>KV</sub> {{B,S,K,512}}', { fa: 1250, ta: 1250 }),
      E('sc', 'scale', '{{B,S,64,K}}', { fa: 825 }),
      E('scale', 'smax', '{{B,S,64,K}}'),
      E('smax', 'opr', 'P {{B,S,64,K}}'),
      E('opr', 'ov', 'o′ {{B,S,64,512}}'),
      E('ov', 'flat', 'o {{B,S,64,256}}'),
      E('flat', 'wo', '{{B,S,16384}}'),
      E('gsel', 'opr', 'selected latents {{B,S,K,512}}', { f: [1, 0.8], t: [1, 0.5], pts: [[1415, 730], [1415, 1074]], lp: [1235, 1074] }),
      E('kvc', 'b1', 'k_pass {{B,L,512}}', { cls: 'dash', f: [1, 0.19], t: [0, 0.5], pts: [[1440, 580], [1440, 379]], lp: [1440, 470] }),
      E('b1', 'b2'), E('b2', 'b3'), E('b3', 'b4'), E('b4', 'b5'), E('b5', 'b6'),
      E('b6', 'flat', 'O {{B,S,64,256}}', { cls: 'dash', f: [0, 0.5], t: [1, 0.5], pts: [[1440, 762], [1440, 1255]], lp: [1200, 1255] }),
      // indexer
      E('qn', 'iq', 'q_resid {{B,S,2048}} · the same normalized query latent', { cls: 'dash', f: [1, 0.5], t: [0.5, 0], pts: [[700, 428], [700, 288], [2060, 288]], lp: [1640, 288] }),
      E('n1', 'ik', 'h {{B,S,6144}}', { pts: [[825, 236], [2270, 236]], lp: [1700, 236] }),
      E('n1', 'iw', '', { t: [0, 0.5], pts: [[825, 236], [1957, 236]] }),
      E('iq', 'irq', ''), E('ik', 'ikn', ''), E('ikn', 'irk', ''), E('irk', 'ikc', ''),
      E('irq', 'isc', 'q<sub>I</sub> {{B,S,32,128}}', { fa: 1990, ta: 1990, lp: [1990, 520] }),
      E('iw', 'isc', 'w {{B,S,32}}', { ta: 2080 }),
      E('ikc', 'isc', 'read {{B,L,128}}', { ta: 2270 }),
      E('isc', 'itop', '{{B,S,L}}'),
      E('itop', 'ihub', ''),
      E('iprev', 'ihub', '', { f: [0.5, 0], t: [0.5, 1] }),
      E('ihub', 'gsel', 'idx {{B,S,K}}', { f: [0, 0.5], t: [1, 0.5], pts: [[1452, 907], [1452, 715]], lp: [1700, 907] }),
      E('ihub', 'b4', '', { cls: 'dash', f: [0, 0.24], t: [1, 0.5], pts: [[1912, 894], [1912, 624]] }),
      // residual
      E('wo', 'plus1', 'attn_out {{B,S,6144}}', { lp: [825, 1442] }),
      E('dot1', 'plus1', 'residual x<sub>in</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, 153], [90, 1483]], lp: [90, 820] }),
      E('plus1', 'dot2', 'x<sub>mid</sub> {{B,S,6144}}', { noArrow: true, lp: [918, 1523] }),
      E('dot2', 'n2'),
    ];
    return { nodes, groups, edges };
  }

  function densePart() {
    const nodes = [
      N('w1', 605, 1710, 340, 70, 'gemm', lbl('W<sub>1</sub> · gate projection', 'W [6144 × 12288] FP8', '75.5M params')),
      N('w3', 1045, 1710, 340, 70, 'gemm', lbl('W<sub>3</sub> · up projection', 'W [6144 × 12288] FP8', '75.5M params')),
      N('act', 825, 1830, 330, 46, 'op', lbl('SiLU(a) ⊙ b', 'SwiGLU, elementwise')),
      N('w2', 825, 1930, 340, 70, 'gemm', lbl('W<sub>2</sub> · down projection', 'W [12288 × 6144] FP8', '75.5M params')),
      N('plus2', 825, 2075, 36, 36, 'plus', '+'),
      N('xout', 825, 2150, 560, 34, 'io', 'x<sub>out</sub> {{B,S,6144}} bf16 · to layer i+1'),
    ];
    const groups = [G('g_ffn', 200, 1660, 1720, 370, 'Dense FFN · SwiGLU · d<sub>ff</sub> = 12,288 · layers 0–2 only')];
    const edges = [
      E('n2', 'w1', 'h {{B,S,6144}}', { pts: [[825, 1640], [605, 1640]], lp: [705, 1640] }),
      E('n2', 'w3', 'h {{B,S,6144}}', { pts: [[825, 1640], [1045, 1640]], lp: [945, 1640] }),
      E('w1', 'act', 'a {{B,S,12288}}', { ta: 726, lp: [530, 1805] }),
      E('w3', 'act', 'b {{B,S,12288}}', { ta: 924, lp: [1122, 1805] }),
      E('act', 'w2', '{{B,S,12288}}'),
      E('w2', 'plus2', 'ffn_out {{B,S,6144}}', { lp: [825, 2052] }),
      E('dot2', 'plus2', 'residual x<sub>mid</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, 1550], [90, 2093]], lp: [90, 1820] }),
      E('plus2', 'xout'),
    ];
    return { nodes, groups, edges };
  }

  function moePart() {
    const nodes = [
      N('v0', 1080, 1705, 300, 36, 'op', lbl('view → {{T,6144}}, T = B·S')),
      N('R', 1080, 1772, 480, 88, 'route', lbl('Router (gate) · sigmoid + bias → top-8', 'W<sub>g</sub> [6144 × 256] bf16 · bias e [256] fp32', '→ idx {{T,8}} · weights w {{T,8}}')),
      N('D', 1080, 1905, 480, 58, 'comm', lbl('Dispatch tokens to their experts', 'x<sub>i</sub> {{n_i,6144}} for expert i · Σ n<sub>i</sub> = 8T')),
      N('e1', 960, 2050, 220, 70, 'gemm', lbl('W<sub>1,i</sub> · gate', '[6144 × 2048] FP8', '12.6M params')),
      N('e3', 1200, 2050, 220, 70, 'gemm', lbl('W<sub>3,i</sub> · up', '[6144 × 2048] FP8', '12.6M params')),
      N('eact', 1080, 2165, 240, 46, 'op', lbl('SiLU(a) ⊙ b')),
      N('e2', 1080, 2255, 300, 70, 'gemm', lbl('W<sub>2,i</sub> · down', '[2048 × 6144] FP8', '12.6M params')),
      NX('enote1', 850, 2335, 215, 46, 'note', 'n<sub>i</sub> ≈ 8T / 256 rows on average; an expert with no tokens is skipped.'),
      NX('enote2', 1095, 2335, 215, 46, 'note', '37.7M params per expert; engines run all experts as one grouped GEMM.'),
      N('C', 1080, 2435, 480, 58, 'comm', lbl('Combine: y[t] = Σ<sub>k</sub> w[t,k] · E<sub>idx[t,k]</sub>(x<sub>t</sub>)', 'weighted scatter-add → {{T,6144}}')),
      N('F', 1080, 2540, 360, 46, 'op', lbl('ffn_out = y + z → {{B,S,6144}}')),
      // router detail
      N('r1', 485, 1815, 470, 46, 'g16', lbl('logits = h · W<sub>g</sub> → {{T,256}} (fp32)')),
      N('r2', 485, 1881, 470, 46, 'route', lbl('s = sigmoid(logits) → {{T,256}}')),
      N('r3', 485, 1947, 470, 58, 'route', lbl('s<sub>b</sub> = s + e &nbsp;(bias changes selection only)', 'e_score_correction_bias [256] fp32')),
      N('r5', 485, 2025, 470, 46, 'route', lbl('top-8 of s<sub>b</sub> over all 256 experts → idx {{T,8}}')),
      N('r6', 485, 2091, 470, 66, 'route', lbl('w = s[idx] / Σ s[idx] × 2.5', 'unbiased scores · weights sum to 2.5 → {{T,8}}')),
      NX('rnote', 250, 2170, 470, 76, 'note', 'The bias e only decides which experts are picked; the mixing weights come from the raw sigmoid scores. There are no expert groups (n_group = 1). The Router lab tab runs this step by step.'),
      // shared expert
      N('s1', 1565, 1820, 190, 70, 'gemm', lbl('W<sub>1,s</sub> · gate', '[6144 × 2048] FP8')),
      N('s3', 1775, 1820, 190, 70, 'gemm', lbl('W<sub>3,s</sub> · up', '[6144 × 2048] FP8')),
      N('sact', 1670, 1935, 240, 46, 'op', lbl('SiLU(a) ⊙ b')),
      N('s2', 1670, 2025, 300, 70, 'gemm', lbl('W<sub>2,s</sub> · down', '[2048 × 6144] FP8')),
      NX('snote', 1475, 2105, 390, 40, 'note', 'Every token, weight 1 · 37.7M params.'),
      N('plus2', 825, 2690, 36, 36, 'plus', '+'),
      N('xout', 825, 2765, 560, 34, 'io', 'x<sub>out</sub> {{B,S,6144}} bf16 · to layer i+1'),
    ];
    const groups = [
      G('g_moe', 200, 1660, 1720, 985, 'MoE FFN · 256 routed experts (top-8) + 1 shared expert · layers 3–77'),
      G('g_router', 230, 1772, 510, 490, 'Router detail · noaux_tc', { dashed: true }),
      G('g_exp', 840, 2005, 480, 380, 'Routed expert i (one of 256)', { dashed: true }),
      G('g_shared', 1460, 1772, 420, 380, 'Shared expert (always on)', { dashed: true }),
    ];
    const edges = [
      E('n2', 'v0', 'h {{B,S,6144}}', { pts: [[825, 1640], [1080, 1640]], lp: [955, 1640] }),
      E('v0', 'R', '{{T,6144}}'),
      E('R', 'D', 'idx {{T,8}}'),
      E('v0', 'D', 'x {{T,6144}}', { f: [1, 0.5], t: [1, 0.5], pts: [[1370, 1723], [1370, 1934]], lp: [1370, 1880] }),
      E('R', 'C', 'w {{T,8}}', { f: [0, 0.8], t: [0, 0.5], pts: [[790, 1842], [790, 2464]], lp: [790, 2290] }),
      E('R', 'g_router', '', { cls: 'dash', f: [0, 0.3], t: [1, 26.4 / 490] }),
      E('D', 'e1', 'x<sub>i</sub> {{n_i,6144}}', { fa: 960, lp: [960, 1984] }),
      E('D', 'e3', 'x<sub>i</sub> {{n_i,6144}}', { fa: 1200, lp: [1200, 1984] }),
      E('e1', 'eact', 'a {{n_i,2048}}', { ta: 1008, lp: [905, 2143] }),
      E('e3', 'eact', 'b {{n_i,2048}}', { ta: 1152, lp: [1255, 2143] }),
      E('eact', 'e2', '{{n_i,2048}}'),
      E('e2', 'C', 'E<sub>i</sub>(x<sub>i</sub>) {{n_i,6144}}', { lp: [1080, 2410] }),
      E('C', 'F', 'y {{T,6144}}'),
      E('v0', 's1', '{{T,6144}}', { f: [1, 0.5], pts: [[1565, 1723]], lp: [1480, 1723] }),
      E('v0', 's3', '', { f: [1, 0.5], pts: [[1775, 1723]] }),
      E('s1', 'sact', 'a {{T,2048}}', { ta: 1598, lp: [1512, 1912] }),
      E('s3', 'sact', 'b {{T,2048}}', { ta: 1742, lp: [1828, 1912] }),
      E('sact', 's2', '{{T,2048}}'),
      E('s2', 'F', 'z {{T,6144}}', { t: [1, 0.5], pts: [[1670, 2563]], lp: [1670, 2400] }),
      E('r1', 'r2'), E('r2', 'r3'), E('r3', 'r5'), E('r5', 'r6'),
      E('F', 'plus2', 'ffn_out {{B,S,6144}}', { pts: [[1080, 2667], [825, 2667]], lp: [955, 2667] }),
      E('dot2', 'plus2', 'residual x<sub>mid</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, 1550], [90, 2708]], lp: [90, 2120] }),
      E('plus2', 'xout'),
    ];
    return { nodes, groups, edges };
  }

  function merge(a, b) {
    return { nodes: a.nodes.concat(b.nodes), groups: a.groups.concat(b.groups), edges: a.edges.concat(b.edges) };
  }

  // =====================================================================================
  // Model overview
  // =====================================================================================
  function overviewPart() {
    const kvLabel = '<div class="t">Inference cache</div>' +
      '<div class="m">all 78 layers: k_pass {{B,L,512}} + k_rot {{B,L,64}}</div>' +
      '<div class="m">21 indexer layers: index keys {{B,L,128}}</div>' +
      '<div class="m">95.2 kB per token in bf16</div>' +
      '<div class="kvm"><div class="kvm-bar"><i></i></div><div class="kvm-t"></div></div>';
    const nodes = [
      N('tok', 420, 40, 420, 40, 'io', 'token ids {{B,S}} · vocabulary 154,880'),
      N('emb', 420, 110, 420, 70, 'g16', lbl('Embedding lookup', 'E [154880 × 6144] bf16', '951.6M params')),
      N('stack_dense', 420, 230, 420, 96, 'stack', lbl('Dense Transformer layer × 3 <span class="ctr"></span>', 'layers 0–2 · MLA + indexer + SwiGLU FFN (12,288)', pm(P.denseLayer) + ' params each · double-click to open')),
      N('stack_moe', 420, 380, 420, 96, 'stack', lbl('MoE Transformer layer × 75 <span class="ctr"></span>', 'layers 3–77 · MLA + 256 routed (top-8) + 1 shared expert', pm(P.moeLayer) + ' params each · indexer in every 4th · double-click')),
      N('fn', 420, 530, 420, 46, 'op', lbl('Final RMSNorm · norm', 'γ [6144]')),
      N('last', 420, 610, 420, 50, 'op', lbl('keep the last position', '{{B,S,6144}} → {{B,6144}}')),
      N('head', 420, 700, 420, 70, 'g16', lbl('LM head', 'W [6144 × 154880] bf16 · not tied to the embedding', '951.6M params')),
      N('sample', 420, 820, 420, 56, 'route', lbl('softmax(logits / temperature) → sample', 'card default: temperature 1.0 · top-p 0.95')),
      N('next', 420, 930, 420, 40, 'io', 'next token id {{B}}'),
      NX('kvbank', 710, 215, 320, 150, 'mem', kvLabel),
      NX('idxshare', 710, 385, 320, 120, 'route', lbl('IndexShare · which tokens to attend to', 'layers 0, 1, 2, 6, 10, … 74 run the indexer', 'the 3 layers after each one reuse its top-2,048', '21 indexer runs instead of 78')),
      // MTP
      N('m_tok', 1400, 200, 200, 36, 'io', 'token t+1'),
      N('m_emb', 1400, 260, 200, 60, 'g16', lbl('Embedding (shared)', 'E [154880 × 6144]')),
      N('m_enorm', 1400, 350, 200, 46, 'op', lbl('RMSNorm · enorm')),
      N('m_hnorm', 1180, 350, 200, 46, 'op', lbl('RMSNorm · hnorm')),
      N('m_cat', 1290, 430, 280, 40, 'op', lbl('concat → {{B,S,12288}}')),
      N('m_proj', 1290, 500, 300, 66, 'g16', lbl('eh_proj', 'W [12288 × 6144] bf16', '75.5M params')),
      N('m_block', 1290, 600, 300, 80, 'stack', lbl('MLA + indexer + MoE block', 'checkpoint layer 78 · same shapes as layer 6', pm(P.moeLayerFull) + ' params · own cache')),
      N('m_norm', 1290, 715, 300, 46, 'op', lbl('RMSNorm · shared_head.norm')),
      N('m_head', 1290, 795, 300, 66, 'g16', lbl('Output head (shared)', '[6144 × 154880]')),
      N('m_out', 1290, 900, 300, 40, 'io', 'draft logits for token t+2 {{B,154880}}'),
    ];
    const groups = [G('g_mtp', 1060, 150, 460, 820, 'Multi-Token Prediction (optional, speculative decoding)', { dashed: true })];
    const edges = [
      E('tok', 'emb', '{{B,S}}'),
      E('emb', 'stack_dense', 'x<sub>0</sub> {{B,S,6144}}'),
      E('stack_dense', 'stack_moe', '{{B,S,6144}}'),
      E('stack_moe', 'fn', 'h<sub>77</sub> {{B,S,6144}}'),
      E('fn', 'last', '{{B,S,6144}}'),
      E('last', 'head', '{{B,6144}}'),
      E('head', 'sample', 'logits {{B,154880}}'),
      E('sample', 'next'),
      E('next', 'tok', 'decode loop · position += S', { cls: 'loop', f: [0, 0.5], t: [0, 0.5], pts: [[150, 950], [150, 60]], lp: [150, 505] }),
      E('stack_dense', 'kvbank', '×3', { cls: 'dash bi', f: [1, 0.5], t: [0, 63 / 150], lp: [670, 266] }),
      E('stack_moe', 'kvbank', '×75', { cls: 'dash bi', f: [1, 0.2], t: [0, 0.88], lp: [672, 372] }),
      E('stack_moe', 'idxshare', 'idx', { cls: 'dash bi', f: [1, 0.68], t: [0, 0.5], lp: [670, 438] }),
      E('fn', 'm_hnorm', 'h (main model)', { cls: 'dash', f: [1, 0.5], pts: [[1045, 553], [1045, 330], [1180, 330]], lp: [1045, 530] }),
      E('m_tok', 'm_emb'), E('m_emb', 'm_enorm'),
      E('m_enorm', 'm_cat', '', { ta: 1360 }),
      E('m_hnorm', 'm_cat', '', { ta: 1220 }),
      E('m_cat', 'm_proj', '{{B,S,12288}}'),
      E('m_proj', 'm_block', '{{B,S,6144}}'),
      E('m_block', 'm_norm'), E('m_norm', 'm_head'), E('m_head', 'm_out'),
    ];
    return { nodes, groups, edges };
  }

  const views = {
    overview: Object.assign(overviewPart(), { W: 1560, H: 1000, title: 'Model overview' }),
    dense: Object.assign(merge(attentionPart(), densePart()), { W: 2440, H: 2210, title: 'Dense layer (layers 0–2)' }),
    moe: Object.assign(merge(attentionPart(), moePart()), { W: 2440, H: 2830, title: 'MoE layer (layers 3–77)' }),
  };
  views.dense.passthrough = views.moe.passthrough = { xin: ['dot1'], plus1: ['dot2'] };
  views.overview.passthrough = {};

  // =====================================================================================
  // Costs (per layer, for the current B, S, L)
  // =====================================================================================
  const pairsS = c => c.B * K.pairsSparse(c);              // attended (query, key) pairs
  const pairsD = c => c.B * K.pairs(c);                    // all visible (query, key) pairs
  const selRows = c => c.B * Math.min(c.L, K.pairsSparse(c));   // distinct cache rows the sparse kernel can touch
  const expertGemm = (Kd, Nd) => c => {
    const g = K.gemm(C.topk * c.T, Kd, Nd, 'fp8');
    g.w = K.uniqExperts(c.T) * (Kd * Nd + 4 * K.scaleCount(Nd, Kd));
    return g;
  };
  const COST = {
    n1: c => K.norm(c.T, C.d), n2: c => K.norm(c.T, C.d),
    wdq: c => K.gemm(c.T, C.d, C.qRank, 'fp8'),
    qn: c => K.norm(c.T, C.qRank),
    wuq: c => K.gemm(c.T, C.qRank, C.heads * C.qkDim, 'fp8'),
    qsp: () => K.zero(), kvsp: () => K.zero(), flat: () => K.zero(), v0: () => K.zero(), ihub: () => K.zero(), iprev: () => K.zero(),
    qrope: c => ({ flops: 6 * c.T * C.heads * C.rope / 2, w: 0, a: 4 * c.T * C.heads * C.rope }),
    absorb: c => ({ flops: 2 * c.T * C.heads * C.nope * C.kvRank, w: 2 * C.heads * C.nope * C.kvRank, a: 2 * c.T * C.heads * (C.nope + C.kvRank) }),
    wdkv: c => K.gemm(c.T, C.d, C.cacheVals, 'fp8'),
    kvn: c => K.norm(c.T, C.kvRank),
    krope: c => ({ flops: 6 * c.T * C.rope / 2, w: 0, a: 4 * c.T * C.rope }),
    kvc: c => ({ flops: 0, w: 0, a: 2 * c.T * C.kvRank }),
    pec: c => ({ flops: 0, w: 0, a: 2 * c.T * C.rope }),
    gsel: c => ({ flops: 0, w: 0, a: 2 * selRows(c) * C.cacheVals + 4 * c.T * c.K }),
    sc: c => ({ flops: 2 * pairsS(c) * C.heads * C.cacheVals, w: 0, a: 2 * c.T * C.heads * C.cacheVals }),
    scale: c => ({ flops: 2 * pairsS(c) * C.heads, w: 0, a: 0 }),
    smax: c => ({ flops: 5 * pairsS(c) * C.heads, w: 0, a: 0 }),
    opr: c => ({ flops: 2 * pairsS(c) * C.heads * C.kvRank, w: 0, a: 2 * c.T * C.heads * C.kvRank }),
    ov: c => ({ flops: 2 * c.T * C.heads * C.kvRank * C.vDim, w: 2 * C.heads * C.kvRank * C.vDim, a: 2 * c.T * C.heads * (C.kvRank + C.vDim) }),
    wo: c => K.gemm(c.T, C.heads * C.vDim, C.d, 'fp8'),
    b1: c => K.gemm(c.B * c.L, C.kvRank, C.heads * (C.nope + C.vDim), 'fp8'),
    b2: c => ({ flops: 0, w: 0, a: 4 * c.B * c.L * C.heads * C.qkDim }),
    b3: c => ({ flops: 0, w: 0, a: 4 * c.T * C.heads * C.qkDim }),
    b4: c => ({ flops: 2 * pairsD(c) * C.heads * C.qkDim, w: 0, a: 2 * c.B * c.L * C.heads * C.qkDim + 2 * c.T * C.heads * C.qkDim }),
    b5: c => ({ flops: 5 * pairsD(c) * C.heads, w: 0, a: 0 }),
    b6: c => ({ flops: 2 * pairsD(c) * C.heads * C.vDim, w: 0, a: 2 * c.B * c.L * C.heads * C.vDim + 2 * c.T * C.heads * C.vDim }),
    // indexer
    iq: c => K.gemm(c.T, C.qRank, C.idxHeads * C.idxDim, 'fp8'),
    ik: c => K.gemm(c.T, C.d, C.idxDim, 'fp8'),
    ikn: c => K.norm(c.T, C.idxDim),
    irq: c => ({ flops: 6 * c.T * C.idxHeads * C.idxRope / 2, w: 0, a: 4 * c.T * C.idxHeads * C.idxRope }),
    irk: c => ({ flops: 6 * c.T * C.idxRope / 2, w: 0, a: 4 * c.T * C.idxRope }),
    ikc: c => ({ flops: 0, w: 0, a: 2 * c.T * C.idxDim }),
    iw: c => K.gemm(c.T, C.d, C.idxHeads, 'bf16'),
    isc: c => ({ flops: pairsD(c) * C.idxHeads * (2 * C.idxDim + 3), w: 0, a: 2 * c.B * c.L * C.idxDim + 2 * c.T * C.idxHeads * C.idxDim }),
    itop: c => ({ flops: 4 * pairsD(c), w: 0, a: 4 * c.T * c.K }),
    plus1: c => K.elt(c.T, C.d, 1, 2), plus2: c => K.elt(c.T, C.d, 1, 2),
    w1: c => K.gemm(c.T, C.d, C.ffDense, 'fp8'), w3: c => K.gemm(c.T, C.d, C.ffDense, 'fp8'),
    act: c => K.elt(c.T, C.ffDense, 5, 2),
    w2: c => K.gemm(c.T, C.ffDense, C.d, 'fp8'),
    R: c => { const g = K.gemm(c.T, C.d, C.experts, 'bf16'); g.flops += 9 * c.T * C.experts; return g; },
    r1: c => K.gemm(c.T, C.d, C.experts, 'bf16'),
    r2: c => ({ flops: 4 * c.T * C.experts, w: 0, a: 0 }),
    r3: c => ({ flops: c.T * C.experts, w: 4 * C.experts, a: 0 }),
    r5: c => ({ flops: 3 * c.T * C.experts, w: 0, a: 0 }),
    r6: c => ({ flops: 4 * c.T * C.topk, w: 0, a: 4 * c.T * C.topk }),
    D: c => ({ flops: 0, w: 0, a: C.topk * c.T * C.d }),
    e1: expertGemm(C.d, C.ffExpert), e3: expertGemm(C.d, C.ffExpert), e2: expertGemm(C.ffExpert, C.d),
    eact: c => K.elt(C.topk * c.T, C.ffExpert, 5, 2),
    C: c => ({ flops: 2 * C.topk * c.T * C.d, w: 0, a: 2 * C.topk * c.T * C.d + 2 * c.T * C.d }),
    s1: c => K.gemm(c.T, C.d, C.ffExpert, 'fp8'), s3: c => K.gemm(c.T, C.d, C.ffExpert, 'fp8'),
    sact: c => K.elt(c.T, C.ffExpert, 5, 2),
    s2: c => K.gemm(c.T, C.ffExpert, C.d, 'fp8'),
    F: c => K.elt(c.T, C.d, 1, 2),
  };
  // nodes counted in a layer total (r1..r6 are the detail of R; they are not added twice)
  const OPS = {
    common: ['n1', 'wdq', 'qn', 'wuq', 'qrope', 'wdkv', 'kvn', 'krope', 'kvc', 'pec'],
    idx: ['iq', 'irq', 'ik', 'ikn', 'irk', 'ikc', 'iw', 'isc', 'itop'],
    abs: ['absorb', 'gsel', 'sc', 'scale', 'smax', 'opr', 'ov'],
    mat: ['b1', 'b2', 'b3', 'b4', 'b5', 'b6'],
    tail: ['wo', 'plus1', 'n2'],
    dense: ['w1', 'w3', 'act', 'w2', 'plus2'],
    moe: ['R', 'D', 'e1', 'e3', 'eact', 'e2', 'C', 's1', 's3', 'sact', 's2', 'F', 'plus2'],
  };
  const DENSE_IDS = ['w1', 'w3', 'act', 'w2', 'g_ffn'];
  const MOE_IDS = ['v0', 'r1', 'r2', 'r3', 'r5', 'r6', 'g_moe', 'g_router', 'g_exp', 'g_shared'].concat(OPS.moe.slice(0, -1));
  const IDX_IDS = OPS.idx.concat(['g_idx']);
  // kind: 'dense' | 'moe'; full: does the layer run its own indexer; variant from c
  function layerOps(kind, c, full) {
    if (full == null) full = kind === 'dense' || c.idx !== 'shared';
    return OPS.common.concat(full ? OPS.idx : [], c.variant === 'materialised' ? OPS.mat : OPS.abs, OPS.tail, OPS[kind]);
  }
  function layerCost(kind, c, full) { return K.sum(layerOps(kind, c, full).map(id => COST[id](c))); }
  const sumIds = (ids, c) => K.sum(ids.map(id => COST[id](c)));
  // attention core (scores + softmax + value mix) and indexer of one layer
  function coreFlops(c) { return sumIds(c.variant === 'materialised' ? OPS.mat : ['gsel', 'sc', 'scale', 'smax', 'opr'], c).flops; }
  function indexerFlops(c) { return sumIds(['isc', 'itop'], c).flops; }
  function modelCost(c) {
    const parts = {
      dense: K.scale(layerCost('dense', c, true), C.denseLayers),
      moeFull: K.scale(layerCost('moe', c, true), C.fullMoe),
      moeShared: K.scale(layerCost('moe', c, false), C.moeLayers - C.fullMoe),
      head: COST.head(c), emb: COST.emb(c), fn: COST.fn(c),
    };
    return { parts, total: K.sum(Object.values(parts)) };
  }
  Object.assign(COST, {
    stack_dense: c => K.scale(layerCost('dense', c, true), C.denseLayers),
    stack_moe: c => K.sum([K.scale(layerCost('moe', c, true), C.fullMoe), K.scale(layerCost('moe', c, false), C.moeLayers - C.fullMoe)]),
    tok: () => K.zero(), next: () => K.zero(), last: () => K.zero(), kvbank: () => K.zero(), idxshare: () => K.zero(), m_tok: () => K.zero(), m_out: () => K.zero(),
    xin: () => K.zero(), xout: () => K.zero(),
    emb: c => ({ flops: 0, w: 2 * c.T * C.d, a: 2 * c.T * C.d }),
    fn: c => K.norm(c.T, C.d),
    head: c => K.gemm(c.B, C.d, C.vocab, 'bf16'),
    sample: c => K.elt(c.B, C.vocab, 5, 1),
    m_emb: c => ({ flops: 0, w: 2 * c.T * C.d, a: 2 * c.T * C.d }),
    m_enorm: c => K.norm(c.T, C.d), m_hnorm: c => K.norm(c.T, C.d), m_norm: c => K.norm(c.T, C.d),
    m_cat: c => ({ flops: 0, w: 0, a: 8 * c.T * C.d }),
    m_proj: c => K.gemm(c.T, 2 * C.d, C.d, 'bf16'),
    m_block: c => layerCost('moe', c, true),
    m_head: c => K.gemm(c.B, C.d, C.vocab, 'bf16'),
  });
  function multiplier(view, id) {
    if (view === 'overview') return null;
    if (IDX_IDS.includes(id)) return [C.fullLayers, 'indexer layers'];
    if (DENSE_IDS.includes(id)) return [C.denseLayers, 'dense layers'];
    if (MOE_IDS.includes(id)) return [C.moeLayers, 'MoE layers'];
    return [C.layers, 'layers'];
  }

  // =====================================================================================
  // Block descriptions
  // =====================================================================================
  const HF = s => 'model.layers.{i}.' + s;
  const I = {};

  // ---- shared skeleton
  I.xin = {
    title: 'x<sub>in</sub> · residual stream', kind: 'io',
    what: 'The hidden state of every token entering the layer: B sequences × S new tokens × d = 6144 channels in bf16. In this pre-norm Transformer the residual stream is never normalized in place; each sub-block reads a normalized copy and adds its result back.',
    io: { out: [['x', 'B,S,6144', 'bf16']] },
    notes: ['Decode: S = 1, so the layer sees B vectors of 6144 values (12.3 kB each).',
      'Prefill: S = prompt length; serving engines split long prompts into chunks (chunked prefill).'],
    step: 'Hidden states {{B,S,6144}} enter the layer. A copy goes around the attention block on the residual path.',
  };
  I.n1 = {
    title: 'RMSNorm · input_layernorm', kind: 'op', prec: 'bf16',
    what: 'Pre-attention RMSNorm. Each token vector is divided by its root-mean-square and multiplied by a learned per-channel gain γ. There is no mean subtraction and no bias. It is computed in fp32 and written back in bf16. Its output h feeds three things: the query path, the key/value path and, in layers that have one, the indexer.',
    formula: 'h = x / √(mean(x²) + ε) ⊙ γ, &nbsp;ε = 10<sup>−5</sup>',
    io: { in: [['x', 'B,S,6144', 'bf16']], out: [['h', 'B,S,6144', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('input_layernorm.weight'), shape: [6144], dt: 'bf16' }],
    code: { hf: 'GlmMoeDsaRMSNorm (input_layernorm)', ref: 'x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight' },
    step: 'RMSNorm rescales each token vector; attention and the indexer read the normalized copy h.',
  };
  I.wdq = {
    title: 'W<sub>DQ</sub> · query down-projection', kind: 'gemm', prec: 'fp8',
    what: 'First half of the low-rank query path. One FP8 GEMM compresses each token from 6144 to a 2048-dim query latent c<sub>Q</sub>. Queries are never cached, so this saves parameters rather than cache: 12.6M + 33.6M = 46.1M parameters instead of 100.7M for a full-rank query projection. In GLM-5.3 the same latent is also the input of the indexer’s query projection.',
    formula: 'c<sub>Q</sub> = h · W<sub>DQ</sub>',
    io: { in: [['h', 'B,S,6144', 'bf16 → fp8 tiles']], out: [['c<sub>Q</sub>', 'B,S,2048', 'bf16']] },
    weights: [{ n: 'W<sub>DQ</sub>', hf: HF('self_attn.q_a_proj.weight'), shape: [2048, 6144], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaAttention.q_a_proj' },
    step: 'W<sub>DQ</sub> compresses each token to a 2048-dim query latent c<sub>Q</sub> {{B,S,2048}}.',
  };
  I.qn = {
    title: 'RMSNorm · q_a_layernorm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm on the 2048-dim query latent. Its output, called q_resid in the code, goes two ways: up to the 64 attention heads through W<sub>UQ</sub>, and across to the indexer’s wq_b in the layers that run an indexer.',
    formula: 'ĉ<sub>Q</sub> = RMSNorm(c<sub>Q</sub>) with γ ∈ ℝ<sup>2048</sup>, ε = 10<sup>−6</sup>',
    io: { in: [['c<sub>Q</sub>', 'B,S,2048', 'bf16']], out: [['ĉ<sub>Q</sub> (q_resid)', 'B,S,2048', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.q_a_layernorm.weight'), shape: [2048], dt: 'bf16' }],
    code: { hf: 'GlmMoeDsaAttention.q_a_layernorm', ref: 'q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))' },
    notes: ['This norm and kv_a_layernorm use the class default ε = 10<sup>−6</sup>; the two layer norms use the config value 10<sup>−5</sup>.'],
    step: 'The query latent is RMS-normalized; this q_resid also feeds the indexer.',
  };
  I.wuq = {
    title: 'W<sub>UQ</sub> · query up-projection', kind: 'gemm', prec: 'fp8',
    what: 'Expands the query latent to all 64 heads at once: 64 × 256 = 16,384 outputs per token. Each head gets a 192-dim content part q<sub>nope</sub> that carries no position information and a 64-dim positional part q<sub>pe</sub> that RoPE will rotate.',
    formula: 'q = ĉ<sub>Q</sub> · W<sub>UQ</sub> → view [B, S, 64, 256]',
    io: { in: [['ĉ<sub>Q</sub>', 'B,S,2048', 'bf16']], out: [['q', 'B,S,16384', 'bf16']] },
    weights: [{ n: 'W<sub>UQ</sub>', hf: HF('self_attn.q_b_proj.weight'), shape: [16384, 2048], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaAttention.q_b_proj' },
    step: 'W<sub>UQ</sub> expands the latent to 64 heads × 256 dims = {{B,S,16384}}.',
  };
  I.qsp = {
    title: 'View and split the query', kind: 'op',
    what: 'A free reshape: [B, S, 16384] becomes [B, S, 64, 256] and the last dimension splits into q<sub>nope</sub> (first 192 dims) and q<sub>pe</sub> (last 64 dims). No data moves.',
    io: { in: [['q', 'B,S,16384', 'bf16']], out: [['q<sub>nope</sub>', 'B,S,64,192', 'bf16'], ['q<sub>pe</sub>', 'B,S,64,64', 'bf16']] },
    code: { hf: 'GlmMoeDsaAttention.forward', ref: 'q_pass, q_rot = torch.split(q, [qk_nope_head_dim, qk_rope_head_dim], dim=-1)' },
    step: 'The query splits into a content part q<sub>nope</sub> {{B,S,64,192}} and a positional part q<sub>pe</sub> {{B,S,64,64}}.',
  };
  I.qrope = {
    title: 'RoPE on q<sub>pe</sub>', kind: 'op', prec: 'bf16',
    what: 'Rotary position embedding on the 64 positional dims of every head. The 64 values form 32 pairs, and pair j is rotated by the angle p·θ<sub>j</sub>, where p is the absolute position of the token and θ<sub>j</sub> = 8,000,000<sup>−2j/64</sup>. The very large base stretches the slowest pair to about 39 million tokens per turn, so positions stay distinguishable across the full 1,048,576-token context without any rescaling trick.',
    formula: '(q<sub>2j</sub>, q<sub>2j+1</sub>) ← R(p · θ<sub>j</sub>) · (q<sub>2j</sub>, q<sub>2j+1</sub>), &nbsp;j = 0 … 31',
    io: { in: [['q<sub>pe</sub>', 'B,S,64,64', 'bf16']], out: [['q<sub>pe</sub> rotated', 'B,S,64,64', 'bf16']] },
    code: { hf: 'apply_rotary_pos_emb (rope_interleave)', ref: 'q1, q2 = q[..., 0::2], q[..., 1::2]; q_embed = cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin])' },
    notes: ['Decoupled RoPE: position lives in a separate 64-dim channel, which is what lets W<sub>UK</sub> be absorbed into the query.',
      'Input pairs are interleaved (dims 0 and 1, 2 and 3, …); the result is written half-split.',
      'The Attention lab tab animates all 32 frequencies.'],
    links: [['Open the RoPE animation', 'attention']],
    step: 'RoPE rotates the 32 pairs of q<sub>pe</sub> by angles that depend on each token’s position.',
  };
  I.absorb = {
    title: 'Absorb W<sub>UK</sub> into the query', kind: 'g16', prec: 'bf16',
    what: 'The content key of head h would be k<sup>(h)</sup> = c<sub>KV</sub> · W<sub>UK</sub><sup>(h)</sup>. Instead of expanding every cached latent into 64 keys, MLA moves W<sub>UK</sub> to the query side: q<sub>nope</sub> · k = (q<sub>nope</sub> · W<sub>UK</sub><sup>(h)T</sup>) · c<sub>KV</sub>. Each head’s 192-dim content query becomes a 512-dim query in latent space, so attention runs directly on the 512-dim latent cache.',
    formula: "q′ = einsum('bshd,hdc→bshc', q<sub>nope</sub>, W<sub>UK</sub>)",
    io: { in: [['q<sub>nope</sub>', 'B,S,64,192', 'bf16']], out: [['q′', 'B,S,64,512', 'bf16']] },
    weights: [{ n: 'W<sub>UK</sub>', hf: HF('self_attn.kv_b_proj.weight') + ' (rows 0–191 of each head)', shape: [64, 192, 512], dt: 'bf16', note: 'dequantized from FP8' }],
    code: { hf: 'not in transformers (it expands K and V); FlashMLA-style sparse kernels in vLLM and SGLang', ref: 'kv_b_proj.weight.view(64, 448, 512)[:, :192]' },
    notes: ['W<sub>UK</sub> and W<sub>UV</sub> are two parts of one checkpoint tensor, kv_b_proj, stored as [28672, 512]. Viewed as [64 heads, 448, 512], rows 0–191 of each head are W<sub>UK</sub> and rows 192–447 are W<sub>UV</sub>.',
      'Each head has its own matrix, so this is a batched matmul: 64 GEMMs of [T × 192] · [192 × 512].'],
    step: 'Weight absorption: q<sub>nope</sub> is multiplied by W<sub>UK</sub>, giving a 512-dim latent-space query q′ {{B,S,64,512}} per head.',
  };
  I.wdkv = {
    title: 'W<sub>DKV</sub> ∥ W<sub>KR</sub> · joint KV down-projection', kind: 'gemm', prec: 'fp8',
    what: 'One FP8 GEMM produces 576 values per token: the 512-dim KV latent c<sub>KV</sub>, shared by the keys and values of all 64 heads, and a 64-dim RoPE key k<sub>pe</sub>, one key shared by all heads in multi-query style (hence the name kv_a_proj_with_mqa). These 576 values are everything the attention keeps per token.',
    formula: '[c<sub>KV</sub> ; k<sub>pe</sub>] = h · [W<sub>DKV</sub> ; W<sub>KR</sub>]',
    io: { in: [['h', 'B,S,6144', 'bf16 → fp8 tiles']], out: [['[c<sub>KV</sub> ; k<sub>pe</sub>]', 'B,S,576', 'bf16']] },
    weights: [{ n: '[W<sub>DKV</sub> ; W<sub>KR</sub>]', hf: HF('self_attn.kv_a_proj_with_mqa.weight'), shape: [576, 6144], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaAttention.kv_a_proj_with_mqa' },
    step: 'W<sub>DKV</sub> ∥ W<sub>KR</sub> produce the 512-dim latent and the 64-dim RoPE key in one GEMM: {{B,S,576}}.',
  };
  I.kvsp = {
    title: 'Split latent | RoPE key', kind: 'op',
    what: 'Splits the 576 outputs into the KV latent c<sub>KV</sub> (512) and the positional key k<sub>pe</sub> (64). A view, no data movement.',
    io: { in: [['kv', 'B,S,576', 'bf16']], out: [['c<sub>KV</sub>', 'B,S,512', 'bf16'], ['k<sub>pe</sub>', 'B,S,64', 'bf16']] },
    step: 'The output splits into c<sub>KV</sub> {{B,S,512}} and k<sub>pe</sub> {{B,S,64}}.',
  };
  I.kvn = {
    title: 'RMSNorm · kv_a_layernorm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm on the 512-dim latent only (the RoPE key is not normalized). The normalized latent is exactly what is written to the cache, so the norm is never applied again when the cache is read.',
    io: { in: [['c<sub>KV</sub>', 'B,S,512', 'bf16']], out: [['ĉ<sub>KV</sub>', 'B,S,512', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.kv_a_layernorm.weight'), shape: [512], dt: 'bf16' }],
    code: { hf: 'GlmMoeDsaAttention.kv_a_layernorm' },
    step: 'The latent is RMS-normalized; this normalized latent is what gets cached.',
  };
  I.krope = {
    title: 'RoPE on k<sub>pe</sub>', kind: 'op', prec: 'bf16',
    what: 'The same rotation as for q<sub>pe</sub>, applied to the single shared 64-dim key at each token’s position. Keys are rotated before caching, so cached keys never need to be rotated again.',
    io: { in: [['k<sub>pe</sub>', 'B,S,1,64', 'bf16']], out: [['k<sub>pe</sub> rotated', 'B,S,64', 'bf16']] },
    code: { hf: 'apply_rotary_pos_emb' },
    step: 'RoPE rotates the shared key k<sub>pe</sub> by its position.',
  };
  I.kvc = {
    title: 'k_pass cache · latent KV cache', kind: 'mem',
    what: 'A per-layer buffer that survives between forward steps. Each step appends its S new latent rows; 512 bf16 values = 1,024 bytes per token per layer. With sparse attention a query does not read all L rows: it reads only the K ≤ 2,048 rows the indexer selected.',
    io: { in: [['append ĉ<sub>KV</sub>', 'B,S,512', 'bf16']], out: [['stored', 'B,L,512', 'bf16'], ['read per query', 'S,K,512', 'bf16']] },
    code: { hf: 'DynamicIndexedLayer (cache_utils.py)', ref: 'k_pass, k_rot = cache.update(k_pass, k_rot, self.layer_idx)' },
    notes: ['Together with the RoPE-key cache: 576 values = 1,152 B per token per layer, 89.9 kB per token for all 78 layers.',
      'The same rows serve as keys (scores) and as values (P · latents).',
      'The vLLM recipe stores this cache in FP8 (--kv-cache-dtype fp8_e4m3), which halves it; numbers here are bf16.'],
    cache: c => 2 * c.B * c.L * C.kvRank,
    occ: (c, b) => 'for B = ' + c.B + ' × L = ' + F.int(c.L) + ' tokens in this layer (× 78 layers = ' + F.si(b * C.layers, 'B') + ').',
    step: 'The new latent rows are appended to the cache: the only per-token K/V state for 64 heads.',
  };
  I.pec = {
    title: 'k_rot cache · rotated RoPE keys', kind: 'mem',
    what: '64 rotated key values per token, shared by all heads: 128 bytes per token per layer. Appended each step; the sparse kernel reads the K selected rows.',
    io: { in: [['append k<sub>pe</sub>', 'B,S,64', 'bf16']], out: [['stored', 'B,L,64', 'bf16']] },
    code: { hf: 'DynamicIndexedLayer (cache_utils.py)' },
    cache: c => 2 * c.B * c.L * C.rope,
    occ: (c, b) => 'for B = ' + c.B + ' × L = ' + F.int(c.L) + ' tokens in this layer (× 78 layers = ' + F.si(b * C.layers, 'B') + ').',
    step: 'The rotated key is appended to its cache.',
  };
  I.gsel = {
    title: 'Sparse select', kind: 'route',
    what: 'The step that makes attention sparse. For every query, the K = min(2,048, L) cache rows named by topk_indices are picked out, and attention runs on those rows alone. At a context of one million tokens a query therefore reads 2,048 × 576 values per layer instead of 1,048,576 × 576: about 500 times less cache traffic and 500 times fewer score computations.',
    formula: 'c<sub>KV</sub>[s, j] = cache[idx[s, j]], &nbsp;j = 0 … K − 1',
    io: { in: [['idx', 'B,S,K', 'int32'], ['cache', 'B,L,576', 'bf16']], out: [['selected rows', 'B,S,K,576', 'bf16']] },
    code: { hf: 'kernel backends (flashmla_sparse in SGLang); transformers scatters idx into a mask instead' },
    notes: ['While L ≤ 2,048 every visible token is selected and the layer behaves exactly like dense attention.',
      'Each query has its own selection, so in prefill the gather is per query row; sparse kernels read straight from the paged cache without materializing this tensor.'],
    links: [['See the selection animated', 'sparse']],
    step: 'Sparse select: each query keeps only its K indexed cache rows {{B,S,K,576}}.',
  };
  I.sc = {
    title: 'Attention scores (absorbed, sparse)', kind: 'mm', prec: 'bf16',
    what: 'Two batched matmuls whose results are added: content scores in latent space (q′ · c<sub>KV</sub>, 512-dim dot products) and positional scores (q<sub>pe</sub> · k<sub>pe</sub>, 64-dim). Together they are one 576-dim dot product per head, taken against the K selected rows only. All 64 heads read the same rows.',
    formula: 'scores<sub>b,s,h,j</sub> = q′<sub>b,s,h</sub> · c<sub>KV&nbsp;b,s,j</sub> + q<sub>pe&nbsp;b,s,h</sub> · k<sub>pe&nbsp;b,s,j</sub>',
    io: { in: [['q′', 'B,S,64,512', 'bf16'], ['q<sub>pe</sub>', 'B,S,64,64', 'bf16'], ['selected rows', 'B,S,K,576', 'bf16']], out: [['scores', 'B,S,64,K', 'fp32']] },
    code: { hf: 'sparse MLA kernels in vLLM / SGLang; transformers uses Variant B' },
    notes: ['The cost of this box stops growing once L passes 2,048. Compare with the indexer’s score box, which is the only part that still scans all L tokens.'],
    step: 'Scores: every head compares its 576-dim query with the K selected rows → {{B,S,64,K}}.',
  };
  I.scale = {
    title: 'Scale', kind: 'op',
    what: 'Scores are multiplied by 256<sup>−½</sup> = 1/16, where 256 is the per-head query/key dimension before absorption (192 + 64). No causal mask is needed in the sparse path: the indexer already chose only among keys the query is allowed to see.',
    formula: 'scores ← scores / 16',
    io: { in: [['scores', 'B,S,64,K', 'fp32']], out: [['scores', 'B,S,64,K', 'fp32']] },
    code: { hf: 'GlmMoeDsaAttention', ref: 'self.scaling = self.qk_head_dim ** -0.5' },
    step: 'Scores are divided by 16.',
  };
  I.smax = {
    title: 'Softmax over the selected keys', kind: 'op',
    what: 'Normalizes each query-head row over its K selected keys, in fp32. Tokens that were not selected get exactly zero attention.',
    formula: 'P<sub>b,s,h,j</sub> = exp(scores<sub>j</sub> − max) / Σ<sub>j′</sub> exp(scores<sub>j′</sub> − max)',
    io: { in: [['scores', 'B,S,64,K', 'fp32']], out: [['P', 'B,S,64,K', 'bf16']] },
    step: 'Softmax turns each row of scores into attention probabilities P over K keys.',
  };
  I.opr = {
    title: 'P · selected latents', kind: 'mm', prec: 'bf16',
    what: 'The values are the same latent rows as the keys: each head’s output is a probability-weighted sum of the K selected 512-dim latent vectors.',
    formula: "o′ = einsum('bshj,bsjc→bshc', P, selected)",
    io: { in: [['P', 'B,S,64,K', 'bf16'], ['selected latents', 'B,S,K,512', 'bf16']], out: [['o′', 'B,S,64,512', 'bf16']] },
    step: 'Each head averages its K selected latent rows with its probabilities → o′ {{B,S,64,512}}.',
  };
  I.ov = {
    title: 'Up-project with W<sub>UV</sub>', kind: 'g16', prec: 'bf16',
    what: 'Maps each head’s 512-dim latent output to its 256-dim value space with that head’s slice of W<sub>UV</sub>. This is the value part of kv_b_proj, applied once per query after attention instead of once per cached token.',
    formula: "o = einsum('bshc,hcd→bshd', o′, W<sub>UV</sub>)",
    io: { in: [['o′', 'B,S,64,512', 'bf16']], out: [['o', 'B,S,64,256', 'bf16']] },
    weights: [{ n: 'W<sub>UV</sub>', hf: HF('self_attn.kv_b_proj.weight') + ' (rows 192–447 of each head)', shape: [64, 256, 512], dt: 'bf16', note: 'dequantized from FP8; stored [head, out, in]' }],
    code: { hf: 'not in transformers; sparse MLA kernels' },
    step: 'W<sub>UV</sub> maps each head to 256 value dims → {{B,S,64,256}}.',
  };
  I.flat = {
    title: 'Flatten heads', kind: 'op',
    what: '[B, S, 64, 256] becomes [B, S, 16384]. A free reshape that lines the heads up for the output projection.',
    io: { in: [['o', 'B,S,64,256', 'bf16']], out: [['o', 'B,S,16384', 'bf16']] },
    step: 'The 64 head outputs are concatenated → {{B,S,16384}}.',
  };
  I.wo = {
    title: 'W<sub>O</sub> · output projection', kind: 'gemm', prec: 'fp8',
    what: 'Mixes the 64 head outputs back into the 6144-dim residual space. At 100.7M parameters it is the largest matrix in the attention block: 61% of its weights.',
    formula: 'attn_out = o · W<sub>O</sub>',
    io: { in: [['o', 'B,S,16384', 'bf16 → fp8 tiles']], out: [['attn_out', 'B,S,6144', 'bf16']] },
    weights: [{ n: 'W<sub>O</sub>', hf: HF('self_attn.o_proj.weight'), shape: [6144, 16384], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaAttention.o_proj' },
    step: 'W<sub>O</sub> projects the heads back to the model width → {{B,S,6144}}.',
  };
  // ---- variant B
  I.b1 = {
    title: 'W<sub>UKV</sub> · expand latents to K and V', kind: 'gemm', prec: 'fp8',
    what: 'Applies the full kv_b_proj to every cached latent row: 512 → 64 × 448 = 28,672 values per key, viewed as [64 heads, 448] and split into a 192-dim K<sub>nope</sub> and a 256-dim V per head. The transformers implementation does this on all L rows at every step, because it caches only the compressed latents.',
    formula: '[K<sub>nope</sub> ; V] = ĉ<sub>KV</sub> · W<sub>UKV</sub>',
    io: { in: [['k_pass cache', 'B,L,512', 'bf16']], out: [['kv', 'B,L,64,448', 'bf16']] },
    weights: [{ n: 'W<sub>UKV</sub>', hf: HF('self_attn.kv_b_proj.weight'), shape: [28672, 512], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaAttention.kv_b_proj (expand_kv)' },
    notes: ['At L = 1M this single GEMM would be 2 × 512 × 28,672 × 1,048,576 ≈ 31 TFLOP per layer per step. It is a reference implementation, not how the model is served.'],
    step: 'Variant B: W<sub>UKV</sub> expands every cached latent to per-head K<sub>nope</sub> and V {{B,L,64,448}}.',
  };
  I.b2 = {
    title: 'Assemble K and V', kind: 'op',
    what: 'Splits the expansion into K<sub>nope</sub> [B, L, 64, 192] and V [B, L, 64, 256], then appends the shared rotated k<sub>pe</sub> to every head: K = [K<sub>nope</sub> ; broadcast(k<sub>pe</sub>)].',
    io: { in: [['kv', 'B,L,64,448', 'bf16'], ['k_rot cache', 'B,L,64', 'bf16']], out: [['K', 'B,L,64,256', 'bf16'], ['V', 'B,L,64,256', 'bf16']] },
    step: 'K gets the shared RoPE key appended → K {{B,L,64,256}}, V {{B,L,64,256}}.',
  };
  I.b3 = {
    title: 'Assemble Q', kind: 'op',
    what: 'Q = [q<sub>nope</sub> ; q<sub>pe</sub>] per head → [B, S, 64, 256]. No absorption: the query stays in the 256-dim head space.',
    io: { in: [['q<sub>nope</sub>', 'B,S,64,192', 'bf16'], ['q<sub>pe</sub>', 'B,S,64,64', 'bf16']], out: [['Q', 'B,S,64,256', 'bf16']] },
    step: 'Q is the plain concatenation of q<sub>nope</sub> and q<sub>pe</sub> → {{B,S,64,256}}.',
  };
  I.b4 = {
    title: 'Scores Q · K<sup>T</sup> under an index mask', kind: 'mm', prec: 'bf16',
    what: 'Standard multi-head attention scores with head dim 256 against all L keys. The indexer’s selection is turned into an additive mask: the K selected positions get 0, every other position gets −∞, on top of the usual causal mask. The numbers that come out are the same as in the sparse path, but all L keys were multiplied.',
    io: { in: [['Q', 'B,S,64,256', 'bf16'], ['K', 'B,L,64,256', 'bf16'], ['idx', 'B,S,K', 'int32']], out: [['scores', 'B,S,64,L', 'fp32']] },
    code: { hf: 'eager / SDPA attention', ref: 'topk_indices are scattered into the attention mask; unselected = dtype min' },
    step: 'Dense 256-dim scores → {{B,S,64,L}}; unselected keys are masked to −∞.',
  };
  I.b5 = {
    title: 'Softmax over keys', kind: 'op',
    what: 'fp32 softmax over all L positions; masked positions come out as zero.',
    io: { in: [['scores', 'B,S,64,L', 'fp32']], out: [['P', 'B,S,64,L', 'bf16']] },
    step: 'Softmax over the L keys; only K of them are non-zero.',
  };
  I.b6 = {
    title: 'P · V', kind: 'mm', prec: 'bf16',
    what: 'Weighted sum of 256-dim values per head. The output is already in value space, so it goes straight to flatten and W<sub>O</sub>; no W<sub>UV</sub> step is needed.',
    io: { in: [['P', 'B,S,64,L', 'bf16'], ['V', 'B,L,64,256', 'bf16']], out: [['O', 'B,S,64,256', 'bf16']] },
    step: 'P · V gives the head outputs {{B,S,64,256}}, which join the shared path at flatten.',
  };
  // ---- indexer
  I.iq = {
    title: 'wq_b · index queries', kind: 'gemm', prec: 'fp8',
    what: 'The indexer’s query projection. It reuses the 2048-dim query latent the main attention already computed and maps it to 32 small heads of 128 dims. Reusing the latent means the indexer needs no down-projection of its own.',
    formula: 'q<sub>I</sub> = ĉ<sub>Q</sub> · W<sub>wq_b</sub> → view [B, S, 32, 128]',
    io: { in: [['ĉ<sub>Q</sub> (q_resid)', 'B,S,2048', 'bf16 → fp8 tiles']], out: [['q<sub>I</sub>', 'B,S,32,128', 'bf16']] },
    weights: [{ n: 'W<sub>wq_b</sub>', hf: HF('self_attn.indexer.wq_b.weight'), shape: [4096, 2048], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaIndexer.wq_b' },
    step: 'Indexer: wq_b turns the shared query latent into 32 index-query heads {{B,S,32,128}}.',
  };
  I.irq = {
    title: 'RoPE on the index query', kind: 'op', prec: 'bf16',
    what: 'The first 64 of the 128 dims of each index head are rotated by the token position, with the same 32 frequencies as the main attention; the other 64 dims are left alone. So half of the index score depends on relative position and half on content.',
    io: { in: [['q<sub>I</sub>', 'B,S,32,128', 'bf16']], out: [['q<sub>I</sub>', 'B,S,32,128', 'bf16']] },
    code: { hf: 'GlmMoeDsaIndexer.forward', ref: 'split [rope 64 | pass 64]; interleaved pairs (DeepSeek-V3.2 uses half-split here)' },
    step: 'RoPE rotates the first 64 dims of each index query.',
  };
  I.ik = {
    title: 'wk · index key', kind: 'gemm', prec: 'fp8',
    what: 'One 128-dim key per token, computed from the normalized hidden state. A single key head is shared by all 32 index-query heads. At 128 values it is less than a quarter of the 576 values the main attention caches, which is what makes scanning the whole context affordable.',
    formula: 'k<sub>I</sub> = h · W<sub>wk</sub>',
    io: { in: [['h', 'B,S,6144', 'bf16 → fp8 tiles']], out: [['k<sub>I</sub>', 'B,S,128', 'bf16']] },
    weights: [{ n: 'W<sub>wk</sub>', hf: HF('self_attn.indexer.wk.weight'), shape: [128, 6144], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaIndexer.wk' },
    step: 'wk makes one 128-dim index key per token {{B,S,128}}.',
  };
  I.ikn = {
    title: 'LayerNorm · k_norm', kind: 'op', prec: 'bf16',
    what: 'A true LayerNorm (mean subtraction, gain and bias) on the 128-dim index key: the only LayerNorm in the model, everything else is RMSNorm.',
    formula: 'k<sub>I</sub> ← (k<sub>I</sub> − mean) / √(var + 10<sup>−6</sup>) ⊙ γ + β',
    io: { in: [['k<sub>I</sub>', 'B,S,128', 'bf16']], out: [['k<sub>I</sub>', 'B,S,128', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.indexer.k_norm.weight'), shape: [128], dt: 'bf16' }, { n: 'β', hf: HF('self_attn.indexer.k_norm.bias'), shape: [128], dt: 'bf16' }],
    code: { hf: 'nn.LayerNorm(128, eps=1e-6)' },
    step: 'The index key is layer-normalized.',
  };
  I.irk = {
    title: 'RoPE on the index key', kind: 'op', prec: 'bf16',
    what: 'The first 64 dims of the index key are rotated by its position, once, before caching.',
    io: { in: [['k<sub>I</sub>', 'B,S,128', 'bf16']], out: [['k<sub>I</sub>', 'B,S,128', 'bf16']] },
    step: 'RoPE rotates the first 64 dims of the index key.',
  };
  I.ikc = {
    title: 'Index-key cache', kind: 'mem',
    what: 'The indexer keeps its own small cache: one 128-dim key per token, 256 bytes in bf16. Unlike the latent cache it is read in full at every step, because the indexer has to score every earlier token to decide which 2,048 to keep. Only the 21 layers with an indexer have it.',
    io: { in: [['append k<sub>I</sub>', 'B,S,128', 'bf16']], out: [['read', 'B,L,128', 'bf16']] },
    code: { hf: 'DynamicIndexedLayer.indexer_keys (cache_utils.py)' },
    cache: c => 2 * c.B * c.L * C.idxDim,
    occ: (c, b) => 'for B = ' + c.B + ' × L = ' + F.int(c.L) + ' tokens in this layer (× 21 indexer layers = ' + F.si(b * C.fullLayers, 'B') + ').',
    step: 'The new index keys are appended to the indexer’s own cache {{B,L,128}}.',
  };
  I.iw = {
    title: 'weights_proj · head weights', kind: 'g16', prec: 'bf16',
    what: 'A tiny projection gives the current token one weight for each of the 32 index heads, scaled by 32<sup>−½</sup>. The token thus decides how much each head’s opinion counts in its own index score. It is kept in bf16 rather than FP8.',
    formula: 'w = h · W<sub>wp</sub> · 32<sup>−½</sup>',
    io: { in: [['h', 'B,S,6144', 'bf16']], out: [['w', 'B,S,32', 'fp32']] },
    weights: [{ n: 'W<sub>wp</sub>', hf: HF('self_attn.indexer.weights_proj.weight'), shape: [32, 6144], dt: 'bf16' }],
    code: { hf: 'GlmMoeDsaIndexer.weights_proj' },
    step: 'weights_proj gives the token one weight per index head {{B,S,32}}.',
  };
  I.isc = {
    title: 'Index score', kind: 'mm', prec: 'bf16',
    what: 'The “lightning” part. For every earlier token the indexer takes 32 dot products of 128 dims, clips negatives with ReLU, and adds them up with the token’s head weights. The result is one number per (query, earlier token): a cheap estimate of how useful that token will be. One pair costs 32 × 128 multiply-adds, against 64 × 1,088 for a pair in the real attention: 17 times less, with no softmax.',
    formula: 'I<sub>s,t</sub> = Σ<sub>h=1..32</sub> w<sub>s,h</sub> · ReLU(q<sub>I&nbsp;s,h</sub> · k<sub>I&nbsp;t</sub> · 128<sup>−½</sup>)',
    io: { in: [['q<sub>I</sub>', 'B,S,32,128', 'bf16'], ['index keys', 'B,L,128', 'bf16'], ['w', 'B,S,32', 'fp32']], out: [['I', 'B,S,L', 'fp32']] },
    code: { hf: 'GlmMoeDsaIndexer.forward (under torch.no_grad)', ref: 'scores = F.relu(q @ k.transpose(-1, -2) * scale); index_scores = (scores * weights).sum(dim=heads)' },
    notes: ['This is the only operation left in the layer whose cost grows with the context length L.',
      'It is linear in L, so at 1M tokens it becomes the dominant per-token cost; that is why GLM-5.3 runs it in only 21 layers.'],
    links: [['Open the Sparse attention lab', 'sparse']],
    step: 'Index score: every earlier token gets one cheap relevance score → {{B,S,L}}.',
  };
  I.itop = {
    title: 'Top-k selection', kind: 'route',
    what: 'A causal mask removes future tokens, then the K = min(2,048, L) highest index scores are kept for each query (index_topk = 2048). The output is a list of token positions, not weights: the scores themselves are thrown away.',
    formula: 'idx<sub>s</sub> = top-K<sub>t ≤ s</sub>(I<sub>s,t</sub>)',
    io: { in: [['I', 'B,S,L', 'fp32']], out: [['idx', 'B,S,K', 'int32']] },
    code: { hf: 'GlmMoeDsaIndexer.forward', ref: 'topk_indices = index_scores.topk(min(self.index_topk, T), dim=-1)[1]' },
    step: 'Top-k: the 2,048 best-scoring earlier tokens are kept for each query → idx {{B,S,K}}.',
  };
  I.ihub = {
    title: 'topk_indices', kind: 'route',
    what: 'The list of token positions this layer’s attention will read. In a layer with an indexer it comes from the top-k just computed. In the other layers it is simply the list received from the layer below. Either way the layer returns it, so the next layer can reuse it. Z.ai calls this IndexShare.',
    io: { out: [['idx', 'B,S,K', 'int32']] },
    code: { hf: 'GlmMoeDsaDecoderLayer.forward', ref: 'hidden_states, topk_indices = self.self_attn(..., prev_topk_indices=prev_topk_indices)' },
    notes: ['Pattern: layers 0, 1, 2, 6, 10, …, 74 compute; each of those selections serves 4 consecutive layers (the layer itself and the next 3).',
      'Reusing works because neighbouring layers tend to find the same tokens relevant: the selection changes slowly with depth.'],
    links: [['See the schedule', 'sparse']],
    step: 'The selection idx {{B,S,K}} drives this layer’s attention and is passed to the next layer.',
  };
  I.iprev = {
    title: 'prev_topk_indices', kind: 'io',
    what: 'In 57 of the 78 layers there is no indexer at all: no wq_b, wk or weights_proj tensors exist for them in the checkpoint. These layers receive the token selection from the layer below and use it unchanged.',
    io: { out: [['idx', 'B,S,K', 'int32']] },
    code: { hf: 'indexer_types[i] == "shared"' },
    step: 'This layer has no indexer: it reuses the selection made by the last layer that had one.',
  };
  // ---- residual + FFN
  I.plus1 = {
    title: 'Residual add after attention', kind: 'plus', prec: 'bf16',
    what: 'x<sub>mid</sub> = x<sub>in</sub> + attn_out, an elementwise bf16 add. Serving engines usually fuse this add with the next RMSNorm.',
    io: { in: [['x<sub>in</sub>', 'B,S,6144', 'bf16'], ['attn_out', 'B,S,6144', 'bf16']], out: [['x<sub>mid</sub>', 'B,S,6144', 'bf16']] },
    code: { hf: 'GlmMoeDsaDecoderLayer.forward', ref: 'hidden_states = residual + hidden_states' },
    step: 'The attention output is added to the residual stream: x<sub>mid</sub> = x<sub>in</sub> + attn_out.',
  };
  I.n2 = {
    title: 'RMSNorm · post_attention_layernorm', kind: 'op', prec: 'bf16',
    what: 'Pre-FFN RMSNorm, the same form as input_layernorm, with its own γ.',
    formula: 'h = x<sub>mid</sub> / √(mean(x<sub>mid</sub>²) + ε) ⊙ γ',
    io: { in: [['x<sub>mid</sub>', 'B,S,6144', 'bf16']], out: [['h', 'B,S,6144', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('post_attention_layernorm.weight'), shape: [6144], dt: 'bf16' }],
    code: { hf: 'GlmMoeDsaRMSNorm (post_attention_layernorm)' },
    step: 'A second RMSNorm prepares the FFN input.',
  };
  I.w1 = {
    title: 'W<sub>1</sub> · gate projection', kind: 'gemm', prec: 'fp8',
    what: 'The first of two parallel up-projections, 6144 → 12288. Its output passes through SiLU and gates the other branch.',
    formula: 'a = h · W<sub>1</sub>',
    io: { in: [['h', 'B,S,6144', 'bf16 → fp8 tiles']], out: [['a', 'B,S,12288', 'bf16']] },
    weights: [{ n: 'W<sub>1</sub>', hf: HF('mlp.gate_proj.weight'), shape: [12288, 6144], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaMLP.gate_proj' },
    step: 'W<sub>1</sub> (gate) and W<sub>3</sub> (up) both project 6144 → 12288.',
  };
  I.w3 = {
    title: 'W<sub>3</sub> · up projection', kind: 'gemm', prec: 'fp8',
    what: 'The second parallel up-projection, 6144 → 12288, multiplied elementwise with the activated gate. Engines usually fuse W<sub>1</sub> and W<sub>3</sub> into one GEMM with 24,576 outputs.',
    formula: 'b = h · W<sub>3</sub>',
    io: { in: [['h', 'B,S,6144', 'bf16 → fp8 tiles']], out: [['b', 'B,S,12288', 'bf16']] },
    weights: [{ n: 'W<sub>3</sub>', hf: HF('mlp.up_proj.weight'), shape: [12288, 6144], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaMLP.up_proj' },
    step: 'W<sub>3</sub> produces the up branch {{B,S,12288}}.',
  };
  I.act = {
    title: 'SwiGLU activation', kind: 'op', prec: 'bf16',
    what: 'SiLU(a) ⊙ b, with SiLU(a) = a · σ(a). Elementwise and memory-bound; engines fuse it with the FP8 quantization of its output for the next GEMM.',
    formula: 'g = a · σ(a) ⊙ b',
    io: { in: [['a, b', 'B,S,12288', 'bf16']], out: [['g', 'B,S,12288', 'bf16']] },
    step: 'SwiGLU: SiLU(a) ⊙ b.',
  };
  I.w2 = {
    title: 'W<sub>2</sub> · down projection', kind: 'gemm', prec: 'fp8',
    what: 'Projects the 12,288-wide hidden activation back to the 6144-dim residual space.',
    formula: 'ffn_out = g · W<sub>2</sub>',
    io: { in: [['g', 'B,S,12288', 'bf16 → fp8 tiles']], out: [['ffn_out', 'B,S,6144', 'bf16']] },
    weights: [{ n: 'W<sub>2</sub>', hf: HF('mlp.down_proj.weight'), shape: [6144, 12288], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaMLP.down_proj' },
    step: 'W<sub>2</sub> projects back to 6144.',
  };
  I.plus2 = {
    title: 'Residual add after the FFN', kind: 'plus', prec: 'bf16',
    what: 'x<sub>out</sub> = x<sub>mid</sub> + ffn_out. The result is the input of the next layer.',
    io: { in: [['x<sub>mid</sub>', 'B,S,6144', 'bf16'], ['ffn_out', 'B,S,6144', 'bf16']], out: [['x<sub>out</sub>', 'B,S,6144', 'bf16']] },
    step: 'Second residual add: x<sub>out</sub> = x<sub>mid</sub> + ffn_out.',
  };
  I.xout = {
    title: 'x<sub>out</sub> · to the next layer', kind: 'io',
    what: 'The updated residual stream. It enters layer i+1 together with this layer’s topk_indices, or the final RMSNorm after layer 77.',
    io: { out: [['x<sub>out</sub>', 'B,S,6144', 'bf16']] },
    step: 'The layer is done: x<sub>out</sub> {{B,S,6144}} goes to the next layer.',
  };
  // ---- MoE
  I.v0 = {
    title: 'Flatten to tokens', kind: 'op',
    what: 'The MoE block treats every token independently, so [B, S, 6144] is viewed as T = B·S rows.',
    io: { in: [['h', 'B,S,6144', 'bf16']], out: [['x', 'T,6144', 'bf16']] },
    step: 'The batch is flattened to T = B·S token rows {{T,6144}}.',
  };
  I.R = {
    title: 'Router (gate)', kind: 'route', prec: 'bf16',
    what: 'Chooses 8 of the 256 routed experts for each token and gives each a mixing weight. Scores are independent sigmoids. A frozen per-expert bias, learned during training to keep the experts evenly loaded, is added only for the selection; the weights come from the unbiased scores, normalized and multiplied by 2.5. The five boxes on the left show the steps.',
    formula: 's = σ(x · W<sub>g</sub>), &nbsp; idx = top-8(s + e), &nbsp; w = 2.5 · s[idx] / Σ s[idx]',
    io: { in: [['x', 'T,6144', 'bf16']], out: [['idx', 'T,8', 'int64'], ['w', 'T,8', 'bf16']] },
    weights: [{ n: 'W<sub>g</sub>', hf: HF('mlp.gate.weight'), shape: [256, 6144], dt: 'bf16' }, { n: 'e', hf: HF('mlp.gate.e_score_correction_bias'), shape: [256], dt: 'fp32' }],
    code: { hf: 'GlmMoeDsaTopkRouter', ref: 'topk(scores + e_score_correction_bias, 8); weights = scores.gather(idx); weights /= sum; weights *= 2.5' },
    notes: ['The router runs in fp32 (moe_router_dtype) and its weight is left in bf16 in the FP8 checkpoint.',
      'Same routing recipe as DeepSeek-V3, but without expert groups: n_group = 1, so the top-8 is taken over all 256 experts at once.'],
    links: [['Open the Router lab', 'router']],
    step: 'The router scores all 256 experts and keeps 8 for each token.',
  };
  I.r1 = {
    title: 'Router logits', kind: 'g16', prec: 'bf16',
    what: 'One matmul of T rows against a [6144 × 256] matrix: one logit per expert and token, computed in fp32.',
    formula: 'logits = x · W<sub>g</sub>',
    io: { in: [['x', 'T,6144', 'bf16']], out: [['logits', 'T,256', 'fp32']] },
    weights: [{ n: 'W<sub>g</sub>', hf: HF('mlp.gate.weight'), shape: [256, 6144], dt: 'bf16' }],
    step: 'Router logits: one score per expert → {{T,256}}.',
  };
  I.r2 = {
    title: 'Sigmoid scores', kind: 'route',
    what: 's = σ(logits) lies in (0, 1) for each expert independently. Unlike a softmax, one expert’s score does not push the others down.',
    io: { in: [['logits', 'T,256', 'fp32']], out: [['s', 'T,256', 'fp32']] },
    step: 'Sigmoid turns each logit into an affinity in (0, 1).',
  };
  I.r3 = {
    title: 'Add the selection bias', kind: 'route',
    what: 'The bias e was adjusted during training (down for overloaded experts, up for idle ones) and is frozen at inference. It is added to the scores for the ranking only.',
    formula: 's<sub>b</sub> = s + e',
    io: { in: [['s', 'T,256', 'fp32']], out: [['s<sub>b</sub>', 'T,256', 'fp32']] },
    weights: [{ n: 'e', hf: HF('mlp.gate.e_score_correction_bias'), shape: [256], dt: 'fp32' }],
    step: 'The load-balancing bias e is added for selection only.',
  };
  I.r5 = {
    title: 'Top-8', kind: 'route',
    what: 'The 8 experts with the highest biased score are selected, out of all 256. The other 248 do no work for this token.',
    io: { in: [['s<sub>b</sub>', 'T,256', 'fp32']], out: [['idx', 'T,8', 'int64']] },
    step: 'Top-8 of the biased scores → idx {{T,8}}.',
  };
  I.r6 = {
    title: 'Mixing weights', kind: 'route',
    what: 'The raw (unbiased) sigmoid scores of the 8 winners are divided by their sum and multiplied by routed_scaling_factor = 2.5, so a token’s weights add up to 2.5.',
    formula: 'w<sub>k</sub> = 2.5 · s[idx<sub>k</sub>] / Σ<sub>k′</sub> s[idx<sub>k′</sub>]',
    io: { in: [['s[idx]', 'T,8', 'fp32']], out: [['w', 'T,8', 'bf16']] },
    step: 'Weights: normalize the 8 raw scores and multiply by 2.5 → w {{T,8}}.',
  };
  I.D = {
    title: 'Dispatch', kind: 'comm',
    what: 'Each token’s vector is copied to its 8 experts. Expert i receives the n<sub>i</sub> rows routed to it; over the batch Σ n<sub>i</sub> = 8T. With experts spread over several GPUs this is an all-to-all exchange.',
    io: { in: [['x', 'T,6144', 'bf16'], ['idx', 'T,8', 'int64']], out: [['x<sub>i</sub>', 'n_i,6144', 'bf16']] },
    code: { hf: 'GlmMoeDsaNaiveMoe.forward' },
    step: 'Each token is copied to its 8 experts; expert i gets n<sub>i</sub> rows.',
  };
  I.e1 = {
    title: 'Expert gate projection W<sub>1,i</sub>', kind: 'gemm', prec: 'fp8',
    what: 'Gate projection of routed expert i, 6144 → 2048, run on only the n<sub>i</sub> rows routed to it. Costs below add up all 256 experts: 8T rows in total; weight bytes count the expected number of distinct experts the batch touches.',
    formula: 'a = x<sub>i</sub> · W<sub>1,i</sub>',
    io: { in: [['x<sub>i</sub>', 'n_i,6144', 'fp8']], out: [['a', 'n_i,2048', 'bf16']] },
    weights: [{ n: 'W<sub>1,i</sub>', hf: HF('mlp.experts.{j}.gate_proj.weight'), shape: [2048, 6144], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaNaiveMoe (experts)', ref: 'checkpoint: one tensor per expert; transformers packs them to gate_up_proj [256, 4096, 6144] at load' },
    step: 'Each selected expert runs its own small SwiGLU on n<sub>i</sub> rows.',
  };
  I.e3 = Object.assign({}, I.e1, {
    title: 'Expert up projection W<sub>3,i</sub>', formula: 'b = x<sub>i</sub> · W<sub>3,i</sub>',
    io: { in: [['x<sub>i</sub>', 'n_i,6144', 'fp8']], out: [['b', 'n_i,2048', 'bf16']] },
    weights: [{ n: 'W<sub>3,i</sub>', hf: HF('mlp.experts.{j}.up_proj.weight'), shape: [2048, 6144], dt: 'fp8' }],
    step: 'Gate and up projections of the expert {{n_i,2048}}.',
  });
  I.eact = {
    title: 'Expert SwiGLU', kind: 'op', prec: 'bf16',
    what: 'SiLU(a) ⊙ b on each expert’s rows, 2,048 wide.',
    io: { in: [['a, b', 'n_i,2048', 'bf16']], out: [['g', 'n_i,2048', 'bf16']] },
    step: 'SwiGLU inside the expert.',
  };
  I.e2 = Object.assign({}, I.e1, {
    title: 'Expert down projection W<sub>2,i</sub>', formula: 'E<sub>i</sub>(x<sub>i</sub>) = g · W<sub>2,i</sub>',
    what: 'Down projection of routed expert i, 2048 → 6144. Costs add up all experts, as for W<sub>1,i</sub>.',
    io: { in: [['g', 'n_i,2048', 'bf16 → fp8 tiles']], out: [['E<sub>i</sub>(x<sub>i</sub>)', 'n_i,6144', 'bf16']] },
    weights: [{ n: 'W<sub>2,i</sub>', hf: HF('mlp.experts.{j}.down_proj.weight'), shape: [6144, 2048], dt: 'fp8' }],
    step: 'The expert projects back to 6144.',
  });
  I.C = {
    title: 'Combine', kind: 'comm',
    what: 'Scales each expert output by its routing weight and sums the 8 contributions of each token back in token order. With expert parallelism this is the return all-to-all.',
    formula: 'y[t] = Σ<sub>k=1..8</sub> w[t, k] · E<sub>idx[t, k]</sub>(x<sub>t</sub>)',
    io: { in: [['E<sub>i</sub>(x<sub>i</sub>)', 'n_i,6144', 'bf16'], ['w', 'T,8', 'bf16']], out: [['y', 'T,6144', 'bf16']] },
    code: { hf: 'GlmMoeDsaNaiveMoe.forward', ref: 'final_hidden_states.index_add_(0, token_idx, weighted_output)' },
    step: 'Expert outputs are weighted and summed back per token → y {{T,6144}}.',
  };
  I.s1 = {
    title: 'Shared expert gate projection', kind: 'gemm', prec: 'fp8',
    what: 'The shared expert has the same shape as a routed one. Every token goes through it with weight 1, which lets it hold common knowledge while the routed experts specialize.',
    io: { in: [['x', 'T,6144', 'bf16 → fp8 tiles']], out: [['a', 'T,2048', 'bf16']] },
    weights: [{ n: 'W<sub>1,s</sub>', hf: HF('mlp.shared_experts.gate_proj.weight'), shape: [2048, 6144], dt: 'fp8' }],
    code: { hf: 'GlmMoeDsaMoE.shared_experts' },
    step: 'In parallel, every token runs through the shared expert.',
  };
  I.s3 = Object.assign({}, I.s1, { title: 'Shared expert up projection', io: { in: [['x', 'T,6144', 'bf16 → fp8 tiles']], out: [['b', 'T,2048', 'bf16']] },
    weights: [{ n: 'W<sub>3,s</sub>', hf: HF('mlp.shared_experts.up_proj.weight'), shape: [2048, 6144], dt: 'fp8' }], step: 'Shared expert: gate and up projections {{T,2048}}.' });
  I.sact = { title: 'Shared expert SwiGLU', kind: 'op', prec: 'bf16', what: 'SiLU(a) ⊙ b, 2,048 wide.', io: { in: [['a, b', 'T,2048', 'bf16']], out: [['g', 'T,2048', 'bf16']] }, step: 'Shared expert SwiGLU.' };
  I.s2 = Object.assign({}, I.s1, { title: 'Shared expert down projection', what: 'Projects the shared expert back to 6144. Its output z is added to the routed output without any weight.',
    io: { in: [['g', 'T,2048', 'bf16 → fp8 tiles']], out: [['z', 'T,6144', 'bf16']] },
    weights: [{ n: 'W<sub>2,s</sub>', hf: HF('mlp.shared_experts.down_proj.weight'), shape: [6144, 2048], dt: 'fp8' }], step: 'The shared expert output z {{T,6144}}.' });
  I.F = {
    title: 'Routed + shared', kind: 'op', prec: 'bf16',
    what: 'ffn_out = y + z, reshaped back to [B, S, 6144]. The shared output is not scaled.',
    io: { in: [['y', 'T,6144', 'bf16'], ['z', 'T,6144', 'bf16']], out: [['ffn_out', 'B,S,6144', 'bf16']] },
    code: { hf: 'GlmMoeDsaMoE.forward', ref: 'hidden_states = self.experts(...) + self.shared_experts(residuals)' },
    step: 'Routed and shared outputs are added → ffn_out {{B,S,6144}}.',
  };
  // ---- overview
  I.tok = {
    title: 'Token ids', kind: 'io',
    what: 'B sequences of S token ids from a vocabulary of 154,880 entries. Prefill feeds the whole prompt (S = prompt length). Each decode step feeds one new token per sequence (S = 1). GLM-5.3 is text-only.',
    io: { out: [['tokens', 'B,S', 'int64']] },
    step: 'Token ids {{B,S}} enter the model.',
  };
  I.emb = {
    title: 'Embedding', kind: 'g16', prec: 'bf16',
    what: 'A lookup table [154880 × 6144] in bf16: each id selects one row. No FLOPs, only a gather of T rows of 12.3 kB. It is not tied to the LM head.',
    io: { in: [['tokens', 'B,S', 'int64']], out: [['x<sub>0</sub>', 'B,S,6144', 'bf16']] },
    weights: [{ n: 'E', hf: 'model.embed_tokens.weight', shape: [154880, 6144], dt: 'bf16', lookup: true }],
    code: { hf: 'GlmMoeDsaModel.embed_tokens' },
    step: 'Each id picks its 6144-dim embedding row → {{B,S,6144}}.',
  };
  I.stack_dense = {
    title: 'Dense Transformer layers × 3', kind: 'stack',
    what: 'Layers 0, 1 and 2: MLA with sparse attention, each with its own indexer, followed by a dense SwiGLU FFN of width 12,288. ' + pm(P.denseLayer) + ' parameters each. Double-click the block (or use the Dense layer tab) to see every operation.',
    io: { in: [['x<sub>0</sub>', 'B,S,6144', 'bf16']], out: [['x<sub>3</sub>', 'B,S,6144', 'bf16']] },
    links: [['Open the dense layer', 'dense']], multiplier: 'all 3 layers',
    step: 'Three dense layers (0–2): sparse MLA, each running its own indexer, + a dense SwiGLU FFN.',
  };
  I.stack_moe = {
    title: 'MoE Transformer layers × 75', kind: 'stack',
    what: 'Layers 3–77: MLA with sparse attention followed by an MoE FFN with 256 routed experts (8 chosen per token) and 1 shared expert. ' + pm(P.moeLayer) + ' parameters each, of which ' + pm(P.moeLayerActive) + ' are used per token. Only 18 of these layers (6, 10, …, 74) run an indexer; the other 57 reuse the selection from the layer below. Double-click to open.',
    io: { in: [['x<sub>3</sub>', 'B,S,6144', 'bf16']], out: [['h<sub>77</sub>', 'B,S,6144', 'bf16']] },
    links: [['Open the MoE layer', 'moe']], multiplier: 'all 75 layers',
    step: '75 MoE layers (3–77). 98% of the model’s weights live here; every fourth one re-selects which tokens to attend to.',
  };
  I.kvbank = {
    title: 'Inference cache', kind: 'mem',
    what: 'Everything carried from one decode step to the next. Each of the 78 layers keeps a 512-dim latent and a 64-dim RoPE key per token; the 21 indexer layers add a 128-dim index key. In bf16 that is 95.2 kB per token, so a full 1,048,576-token context needs about 100 GB per sequence, which is why the serving recipes store the cache in FP8.',
    io: { out: [['latent + RoPE key, per layer', 'B,L,576', 'bf16'], ['index key, per indexer layer', 'B,L,128', 'bf16']] },
    cache: c => M.cacheBytes(c.B, c.L),
    occ: c => 'in total for B = ' + c.B + ' × L = ' + F.int(c.L) + ': ' + F.si(c.B * c.L * C.kvBytesTok, 'B') + ' of latents and RoPE keys in 78 layers + ' + F.si(c.B * c.L * C.idxBytesTok, 'B') + ' of index keys in 21 layers.',
    links: [['Compare cache layouts', 'memory']],
    step: 'Every layer appends its new rows to the cache; indexer layers also append an index key.',
  };
  I.idxshare = {
    title: 'IndexShare', kind: 'route',
    what: 'GLM-5.3’s attention is sparse: each query attends to at most 2,048 earlier tokens, chosen by a cheap scoring network called the indexer. DeepSeek-V3.2, where this design comes from, runs the indexer in every layer. GLM-5.2 and 5.3 run it in 21 layers and let the next three layers reuse each result. Z.ai reports that this cuts per-token FLOPs by 2.9× at a 1M-token context.',
    notes: ['Schedule from config.json: indexer_types is "full" where max(i − 2, 0) is a multiple of 4, i.e. layers 0, 1, 2, 6, 10, …, 74.',
      'The paper behind it is “IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse” (arXiv 2603.12201).'],
    links: [['Open the Sparse attention lab', 'sparse']],
    step: 'IndexShare: 21 layers choose which 2,048 tokens to attend to, the other 57 reuse a choice.',
  };
  I.fn = {
    title: 'Final RMSNorm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm with its own γ on the output of layer 77, before the LM head.',
    io: { in: [['h<sub>77</sub>', 'B,S,6144', 'bf16']], out: [['h', 'B,S,6144', 'bf16']] },
    weights: [{ n: 'γ', hf: 'model.norm.weight', shape: [6144], dt: 'bf16' }],
    step: 'Final RMSNorm.',
  };
  I.last = {
    title: 'Keep the last position', kind: 'op',
    what: 'Only the last position of each sequence is needed to predict the next token. A prefill therefore yields one next-token distribution per sequence, just like a decode step.',
    io: { in: [['h', 'B,S,6144', 'bf16']], out: [['h', 'B,6144', 'bf16']] },
    code: { hf: 'GenerationMixin', ref: 'logits[:, -1, :]' },
    step: 'Only the last position is needed to predict the next token → {{B,6144}}.',
  };
  I.head = {
    title: 'LM head', kind: 'g16', prec: 'bf16',
    what: 'Projects the final hidden state onto the 154,880-entry vocabulary. It is separate from the embedding (tie_word_embeddings = false) and, at 1.90 GB in bf16, the largest single matrix in the model.',
    formula: 'logits = h · W<sub>head</sub>',
    io: { in: [['h', 'B,6144', 'bf16']], out: [['logits', 'B,154880', 'fp32']] },
    weights: [{ n: 'W<sub>head</sub>', hf: 'lm_head.weight', shape: [154880, 6144], dt: 'bf16' }],
    code: { hf: 'GlmMoeDsaForCausalLM.lm_head' },
    step: 'The LM head scores all 154,880 tokens → logits {{B,154880}}.',
  };
  I.sample = {
    title: 'Sampling', kind: 'route',
    what: 'logits → softmax with a temperature → optional top-p filtering → one token id per sequence. The model card uses temperature 1.0 and top-p 0.95.',
    io: { in: [['logits', 'B,154880', 'fp32']], out: [['token', 'B', 'int64']] },
    code: { hf: 'GenerationMixin' },
    step: 'One token is sampled per sequence.',
  };
  I.next = {
    title: 'Next token', kind: 'io',
    what: 'The new token is appended to each sequence. The next decode step feeds it back in, and every layer appends one row to its cache.',
    io: { out: [['token', 'B', 'int64']] },
    step: 'The new token {{B}} is ready.',
  };
  const MTPNOTE = 'How the MTP pieces connect is inferred from the tensor names, which match DeepSeek-V3’s MTP module; Hugging Face transformers ignores these weights.';
  I.m_tok = { title: 'Token t+1', kind: 'io', what: 'The token the main model just produced. The MTP module embeds it to draft the token after it.', io: { out: [['token', 'B,S', 'int64']] }, step: 'MTP (optional): it takes the token just produced…' };
  I.m_emb = { title: 'Embedding (shared)', kind: 'g16', prec: 'bf16', what: 'The MTP module uses the main model’s embedding table.', io: { in: [['token', 'B,S', 'int64']], out: [['e', 'B,S,6144', 'bf16']] }, step: '…embeds it…' };
  I.m_enorm = { title: 'RMSNorm · enorm', kind: 'op', prec: 'bf16', what: 'RMSNorm on the embedding of token t+1. ' + MTPNOTE, weights: [{ n: 'γ', hf: 'model.layers.78.enorm.weight', shape: [6144], dt: 'bf16' }], io: { in: [['e', 'B,S,6144', 'bf16']], out: [['ê', 'B,S,6144', 'bf16']] }, step: '…normalizes the embedding…' };
  I.m_hnorm = { title: 'RMSNorm · hnorm', kind: 'op', prec: 'bf16', what: 'RMSNorm on the main model’s final hidden state for token t. ' + MTPNOTE, weights: [{ n: 'γ', hf: 'model.layers.78.hnorm.weight', shape: [6144], dt: 'bf16' }], io: { in: [['h<sub>t</sub>', 'B,S,6144', 'bf16']], out: [['ĥ', 'B,S,6144', 'bf16']] }, step: '…and the main model’s hidden state for token t.' };
  I.m_cat = { title: 'Concatenate', kind: 'op', what: 'Joins the two normalized 6144-dim vectors into one 12,288-dim vector per token.', io: { out: [['[ê ; ĥ]', 'B,S,12288', 'bf16']] }, step: 'Both are concatenated → {{B,S,12288}}.' };
  I.m_proj = { title: 'eh_proj', kind: 'g16', prec: 'bf16', what: 'A linear projection [12288 × 6144] back to the model width, kept in bf16.', weights: [{ n: 'M', hf: 'model.layers.78.eh_proj.weight', shape: [6144, 12288], dt: 'bf16' }], io: { in: [['x', 'B,S,12288', 'bf16']], out: [['h′', 'B,S,6144', 'bf16']] }, step: 'eh_proj mixes them back to 6144.' };
  I.m_block = { title: 'MTP Transformer block', kind: 'stack', what: 'One more MLA + MoE layer, stored as layer 78 of the checkpoint, with its own indexer and its own cache (' + pm(P.moeLayerFull) + ' parameters). Serving engines can let it reuse the main model’s token selection across draft steps (index_share_for_mtp_iteration).', io: { in: [['h′', 'B,S,6144', 'bf16']], out: [['h″', 'B,S,6144', 'bf16']] }, links: [['Open the MoE layer', 'moe']], step: 'One extra MoE layer…' };
  I.m_norm = { title: 'RMSNorm · shared_head.norm', kind: 'op', prec: 'bf16', what: 'Final norm of the MTP branch.', weights: [{ n: 'γ', hf: 'model.layers.78.shared_head.norm.weight', shape: [6144], dt: 'bf16' }], io: { in: [['h″', 'B,S,6144', 'bf16']], out: [['h', 'B,S,6144', 'bf16']] }, step: '…a final norm…' };
  I.m_head = { title: 'Output head (shared)', kind: 'g16', prec: 'bf16', what: 'The MTP branch reuses the main model’s LM head.', io: { in: [['h', 'B,6144', 'bf16']], out: [['logits', 'B,154880', 'fp32']] }, step: '…and the shared head.' };
  I.m_out = { title: 'Draft for token t+2', kind: 'io', what: 'A distribution for the token after next. Serving engines use it for speculative decoding: the draft is checked by the main model, and accepted drafts mean more than one token per main-model step. The vLLM recipe drafts 5 tokens by running this block repeatedly.', io: { out: [['logits', 'B,154880', 'fp32']] }, step: 'The draft for token t+2, verified by the main model.' };

  // ---- groups
  I.g_attn = {
    title: 'MLA with DeepSeek Sparse Attention', kind: 'group',
    what: 'Two ideas stacked. Multi-head Latent Attention compresses keys and values into one 512-dim latent per token plus a 64-dim RoPE key, so the cache holds 576 values per token per layer instead of 32,768. Sparse attention then limits every query to at most 2,048 of those rows, picked by the indexer, so the attention work per token stops growing once the context is longer than 2,048 tokens.',
    notes: ['64 heads; per head: 192 content dims + 64 RoPE dims for Q·K, 256 dims for V.', '165.0M parameters per layer, the same in all 78 layers; the indexer adds 9.4M in 21 of them.',
      'Kernel choice: use the Attention kernel switch in the toolbar to compare the sparse path with variant B.'],
    links: [['Open the Sparse attention lab', 'sparse'], ['Open the Attention lab', 'attention']],
  };
  I.g_varB = Object.assign({}, I.b1, {
    title: 'Variant B · masked dense attention', kind: 'group', prec: undefined, weights: undefined, io: undefined, formula: undefined,
    what: 'What the Hugging Face transformers code does: expand every cached latent into per-head keys and values, run ordinary multi-head attention over all L keys, and use the indexer’s selection as a mask. It gives the same output as the sparse kernel and is easy to read, but it does the full dense work, so it cannot be used at long context.',
  });
  I.g_idx = {
    title: 'Indexer (lightning index)', kind: 'group',
    what: 'A small scoring network that decides which earlier tokens a query should attend to. It has its own 128-dim key per token and 32 small query heads, scores every earlier token with a ReLU dot product, and keeps the 2,048 best. It exists in layers 0, 1, 2, 6, 10, …, 74; the other layers reuse the list they are handed. Switch Index to Reused in the toolbar to see such a layer.',
    notes: ['9.4M parameters: wq_b 8.4M, wk 0.8M, weights_proj 0.2M, and a LayerNorm.', 'The design is DeepSeek-V3.2’s sparse attention; GLM uses interleaved RoPE pairs in the indexer and shares indices across layers.',
      'It runs without gradients at inference: only the positions it outputs matter.'],
    links: [['Open the Sparse attention lab', 'sparse']],
  };
  I.g_ffn = {
    title: 'Dense FFN (SwiGLU)', kind: 'group',
    what: 'Only layers 0, 1 and 2 have a dense FFN (first_k_dense_replace = 3); the other 75 use the MoE FFN. Its hidden width 12,288 = 6 × 2,048, smaller than the 9 × 2,048 of expert width a token gets in an MoE layer.',
    notes: ['226.5M parameters per layer: three matrices of 6144 × 12288.'],
  };
  I.g_moe = {
    title: 'MoE FFN', kind: 'group',
    what: 'Layers 3–77. 256 routed experts, each a SwiGLU FFN of width 2,048, plus 1 shared expert that every token uses. A sigmoid router picks 8 routed experts per token, so each token runs 9 small FFNs drawn from a pool of 9.70B parameters while touching only 340M of them.',
    notes: ['9.70B parameters per layer: 256 × 37.7M routed + 37.7M shared + 1.6M router.', 'Expert parallelism spreads experts over GPUs; dispatch and combine are all-to-all exchanges.'],
    links: [['Open the Router lab', 'router']],
  };
  I.g_router = Object.assign({}, I.R, { title: 'Router detail · noaux_tc', kind: 'group', io: undefined, weights: undefined, formula: undefined,
    what: 'The five steps of the routing (topk_method = noaux_tc, scoring_func = sigmoid, routed_scaling_factor = 2.5, no groups). The bias steers selection, the raw scores set the weights.' });
  I.g_exp = {
    title: 'Routed expert i', kind: 'group',
    what: 'One of 256 SwiGLU FFNs with identical shapes (37.7M parameters each). An expert only processes the rows routed to it, so its GEMMs have n<sub>i</sub> rows: 8T / 256 on average and zero for unused experts.',
  };
  I.g_shared = {
    title: 'Shared expert', kind: 'group',
    what: 'A ninth expert with the same shapes that every token goes through with weight 1.',
  };
  I.g_mtp = {
    title: 'Multi-Token Prediction module', kind: 'group',
    what: 'Trained to predict the token after next. It is optional at inference: vLLM and SGLang use it as the draft model for speculative decoding. Z.ai states that GLM-5.2 improved this layer (acceptance length up to 20% longer); GLM-5.3 shares that base model.',
    notes: ['Its own weights: ' + pm(P.mtpOwn) + ' (checkpoint layer 78, eh_proj and three norms). With it the checkpoint holds 753.3B parameters; without it, 743.4B.', MTPNOTE],
  };

  // =====================================================================================
  // Walkthroughs
  // =====================================================================================
  function steps(view, c) {
    if (view === 'overview') {
      return [['tok'], ['emb'], ['stack_dense'], ['idxshare'], ['stack_moe'], ['kvbank'], ['fn'], ['last'], ['head'], ['sample'], ['next'],
        ['m_tok', 'm_hnorm'], ['m_emb'], ['m_enorm'], ['m_cat'], ['m_proj'], ['m_block'], ['m_norm'], ['m_head'], ['m_out'],
        { ids: ['tok'], loop: true }];
    }
    const mat = c.variant === 'materialised', full = view === 'dense' || c.idx !== 'shared';
    const att = [['xin'], ['n1'], ['wdq'], ['qn'], ['wuq'], ['qsp'], ['qrope']];
    if (!mat) att.push(['absorb']);
    att.push(['wdkv'], ['kvsp'], ['kvn'], ['krope'], ['kvc'], ['pec']);
    if (full) att.push(['iq'], ['irq'], ['ik'], ['ikn'], ['irk'], ['ikc'], ['iw'], ['isc'], ['itop']);
    else att.push(['iprev']);
    att.push(['ihub']);
    if (mat) att.push(['b1'], ['b2'], ['b3'], ['b4'], ['b5'], ['b6']);
    else att.push(['gsel'], ['sc'], ['scale'], ['smax'], ['opr'], ['ov']);
    att.push(['flat'], ['wo'], ['plus1'], ['n2']);
    const ffn = view === 'dense'
      ? [['w1', 'w3'], ['act'], ['w2'], ['plus2'], ['xout']]
      : [['v0'], ['R'], ['r1'], ['r2'], ['r3'], ['r5'], ['r6'], ['D'], ['e1', 'e3'], ['eact'], ['e2'], ['C'],
         ['s1', 's3'], ['sact'], ['s2'], ['F'], ['plus2'], ['xout']];
    return att.concat(ffn);
  }

  const headline = { overview: 'GLM-5.3 at a glance', dense: 'Dense layer (layers 0–2)', moe: 'MoE layer (layers 3–77)' };
  const intro = {
    overview: 'GLM-5.3 is a 78-layer decoder-only Transformer with 744B parameters, of which about 40B are used for each token, and a context of 1,048,576 tokens. Its skeleton is the DeepSeek-V3 design: Multi-head Latent Attention in every layer, a dense FFN in layers 0–2 and a Mixture-of-Experts FFN in layers 3–77. On top of that, attention is sparse: each token attends to at most 2,048 earlier tokens chosen by an indexer, and only 21 layers run that indexer. Click a block for its description, shapes and cost; double-click a layer stack to open it.',
    dense: 'One dense Transformer layer, used for layers 0, 1 and 2. Pre-norm residual structure: x = x + Attention(RMSNorm(x)), then x = x + FFN(RMSNorm(x)). All three dense layers run their own indexer (right). Every arrow carries its tensor shape; switch Shapes to Numbers to see the sizes for the current batch and context.',
    moe: 'One MoE Transformer layer, used for layers 3–77. The attention half is the same as in the dense layer; the FFN is a sigmoid-routed MoE with 256 experts (8 per token) and 1 shared expert. Eighteen of these layers have an indexer of their own; the other 57 reuse the previous selection. The Index switch in the toolbar shows either kind.',
  };
  function tiles(v, c) {
    if (v === 'overview') {
      return [[pm(P.total), 'parameters (without the MTP layer)'], [pm(P.active), 'used per token'],
        ['78', 'layers: 3 dense + 75 MoE · 21 with an indexer'], [F.si(M.cacheBytes(c.B, c.L), 'B'), 'cache at the current B and L']];
    }
    const lc = layerCost(v, c);
    const full = v === 'dense' || c.idx !== 'shared';
    return [[pm(v === 'dense' ? P.denseLayer : (full ? P.moeLayerFull : P.moeLayer)), 'parameters in this layer'],
      [pm(v === 'dense' ? P.denseLayer : P.moeLayerActive + (full ? P.indexer : 0)), 'used per token'],
      [F.si(lc.flops, 'FLOP'), 'this layer, current settings'], [F.si(lc.w, 'B'), 'weights read this step']];
  }
  function counter(id, t) {
    if (id === 'stack_dense') return 'layer ' + Math.round(2 * t) + ' · indexer';
    if (id !== 'stack_moe') return '';
    const n = 3 + Math.round(74 * t);
    return 'layer ' + n + (C.isFull(n) ? ' · indexer' : ' · reuses idx');
  }

  window.GLM53_GRAPH = { views, info: I, cost: COST, steps, intro, headline, tiles, counter, multiplier, layerCost, layerOps, coreFlops, indexerFlops, modelCost, OPS };
})();
