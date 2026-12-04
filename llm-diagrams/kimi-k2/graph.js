/* Kimi K2 inference explorer: diagram views (nodes, edges, groups), block descriptions, costs, walkthroughs.
   Coordinates are canvas pixels; node x/y are top-left corners. Labels may contain {{shape}} templates. */
(function () {
  'use strict';
  const M = window.KK2, C = M.C, P = M.P, K = M.cost, F = M.fmt;

  const lbl = (t, ...m) => '<div class="t">' + t + '</div>' + m.map(x => '<div class="m">' + x + '</div>').join('');
  const N = (id, cx, y, w, h, cat, label, o) => Object.assign({ id, x: cx - w / 2, y, w, h, cat, label }, o || {});
  const NX = (id, x, y, w, h, cat, label, o) => Object.assign({ id, x, y, w, h, cat, label }, o || {});
  const G = (id, x, y, w, h, title, o) => Object.assign({ id, x, y, w, h, title, group: true }, o || {});
  const E = (from, to, label, o) => Object.assign({ from, to, label: label || '' }, o || {});
  const pm = x => (x >= 1e12 ? (x / 1e12).toFixed(3) + 'T' : x >= 1e9 ? (x / 1e9).toFixed(2) + 'B' : (x / 1e6).toFixed(1) + 'M');

  // =====================================================================================
  // Layer views (dense and MoE share the residual skeleton and the MLA block)
  // =====================================================================================
  function attentionPart() {
    const nodes = [
      N('xin', 825, 96, 560, 34, 'io', 'x<sub>in</sub> {{B,S,7168}} bf16 · residual stream entering layer i'),
      N('dot1', 825, 148, 10, 10, 'dot', ''),
      N('n1', 825, 172, 380, 48, 'op', lbl('RMSNorm · input_layernorm', 'γ [7168] · ε = 1e-5')),
      // query path
      N('wdq', 510, 300, 330, 70, 'gemm', lbl('W<sub>DQ</sub> · query down-projection', 'W [7168 × 1536] FP8', '11.0M params')),
      N('qn', 510, 405, 310, 46, 'op', lbl('RMSNorm · q_a_layernorm', 'γ [1536]')),
      N('wuq', 510, 485, 330, 70, 'gemm', lbl('W<sub>UQ</sub> · query up-projection', 'W [1536 × 12288] FP8', '18.9M params')),
      N('qsp', 510, 590, 300, 40, 'op', lbl('view [B, S, 64, 192] → split 128 | 64')),
      N('qrope', 370, 670, 250, 58, 'op', lbl('RoPE (YaRN) on q<sub>pe</sub>', '32 rotation pairs per head')),
      N('absorb', 650, 660, 260, 78, 'g16', lbl('absorb W<sub>UK</sub>: q′ = q<sub>nope</sub> · W<sub>UK</sub>', 'W<sub>UK</sub> [64 × 128 × 512] bf16', 'einsum bshd,hdc→bshc'), { v: 'abs' }),
      // key/value path
      N('wdkv', 1105, 300, 340, 70, 'gemm', lbl('W<sub>DKV</sub> ∥ W<sub>KR</sub> · joint KV down-projection', 'W [7168 × 576] FP8', '4.1M params')),
      N('kvsp', 1105, 405, 200, 40, 'op', lbl('split 512 | 64')),
      N('krope', 960, 485, 250, 48, 'op', lbl('RoPE (YaRN) on k<sub>pe</sub>', 'one key shared by all heads')),
      N('kvn', 1250, 485, 250, 48, 'op', lbl('RMSNorm · kv_a_layernorm', 'γ [512]')),
      N('pec', 960, 565, 250, 78, 'mem', lbl('pe_cache · RoPE keys', '{{B,Lmax,64}} bf16', 'write rows [start, start+S)')),
      N('kvc', 1250, 565, 250, 78, 'mem', lbl('kv_cache · latent', '{{B,Lmax,512}} bf16', 'write rows [start, start+S)')),
      // absorbed attention core
      NX('sc', 260, 790, 1140, 62, 'mm', lbl('scores = q′ · kv_cache<sup>T</sup> + q<sub>pe</sub> · pe_cache<sup>T</sup>',
        '{{B,S,64,512}} · {{B,L,512}}<sup>T</sup> + {{B,S,64,64}} · {{B,L,64}}<sup>T</sup> → {{B,S,64,L}}'), { v: 'abs' }),
      N('scale', 825, 890, 660, 46, 'op', lbl('× softmax_scale 0.1447 = 192<sup>−½</sup> · mscale² &nbsp;+&nbsp; causal mask (prefill)'), { v: 'abs' }),
      N('smax', 825, 970, 330, 40, 'op', lbl('softmax over L (fp32) → P'), { v: 'abs' }),
      N('opr', 825, 1045, 460, 58, 'mm', lbl('o′ = P · kv_cache', '{{B,S,64,L}} · {{B,L,512}} → {{B,S,64,512}}'), { v: 'abs' }),
      N('ov', 825, 1135, 460, 70, 'g16', lbl('o = o′ · W<sub>UV</sub>', 'W<sub>UV</sub> [64 × 128 × 512] bf16', 'einsum bshc,hdc→bshd'), { v: 'abs' }),
      N('flat', 825, 1235, 300, 40, 'op', lbl('flatten heads → {{B,S,8192}}')),
      N('wo', 825, 1310, 340, 70, 'gemm', lbl('W<sub>O</sub> · output projection', 'W [8192 × 7168] FP8', '58.7M params')),
      // variant B: materialised K/V
      N('b1', 1675, 335, 390, 88, 'gemm', lbl('W<sub>UKV</sub> · expand latents to K, V', 'W [512 × 16384] FP8 · 8.4M params', '{{B,L,512}} → {{B,L,64,256}}'), { v: 'mat' }),
      N('b2', 1675, 443, 390, 66, 'op', lbl('K = [K<sub>nope</sub> ; k<sub>pe</sub>] &nbsp;·&nbsp; V', 'K {{B,L,64,192}} · V {{B,L,64,128}}'), { v: 'mat' }),
      N('b3', 1675, 529, 390, 46, 'op', lbl('Q = [q<sub>nope</sub> ; q<sub>pe</sub>] → {{B,S,64,192}}'), { v: 'mat' }),
      N('b4', 1675, 595, 390, 58, 'mm', lbl('scores = Q · K<sup>T</sup> × scale + mask', '→ {{B,S,64,L}}'), { v: 'mat' }),
      N('b5', 1675, 673, 390, 40, 'op', lbl('softmax over L → P'), { v: 'mat' }),
      N('b6', 1675, 733, 390, 58, 'mm', lbl('O = P · V', '{{B,S,64,L}} · {{B,L,64,128}} → {{B,S,64,128}}'), { v: 'mat' }),
      NX('bnote', 1480, 800, 390, 44, 'note', 'Standard multi-head attention kernel with head dims 192 (Q·K) and 128 (V), e.g. FlashAttention in vLLM / SGLang prefill.', { v: 'mat' }),
      // residual
      N('plus1', 825, 1465, 36, 36, 'plus', '+'),
      N('dot2', 825, 1545, 10, 10, 'dot', ''),
      N('n2', 825, 1575, 380, 48, 'op', lbl('RMSNorm · post_attention_layernorm', 'γ [7168] · ε = 1e-5')),
    ];
    const groups = [
      G('g_attn', 200, 250, 1720, 1170, 'Multi-head Latent Attention (MLA) · 64 heads · cache = 512-dim latent + 64-dim RoPE key'),
      G('g_varB', 1465, 295, 420, 560, 'Variant B · materialised K/V (prefill)', { dashed: true, v: 'mat' }),
    ];
    const edges = [
      E('xin', 'dot1', '', { noArrow: true }),
      E('dot1', 'n1'),
      E('n1', 'wdq', 'h {{B,S,7168}}', { pts: [[825, 236], [510, 236]], lp: [655, 236] }),
      E('n1', 'wdkv', 'h {{B,S,7168}}', { pts: [[825, 236], [1105, 236]], lp: [990, 236] }),
      E('wdq', 'qn', 'c<sub>Q</sub> {{B,S,1536}}'),
      E('qn', 'wuq', '{{B,S,1536}}'),
      E('wuq', 'qsp', 'q {{B,S,12288}}'),
      E('qsp', 'qrope', 'q<sub>pe</sub> {{B,S,64,64}}', { fa: 370 }),
      E('qsp', 'absorb', 'q<sub>nope</sub> {{B,S,64,128}}', { fa: 650 }),
      E('wdkv', 'kvsp', '{{B,S,576}}'),
      E('kvsp', 'kvn', 'c<sub>KV</sub> {{B,S,512}}', { f: [0.85, 1], lp: [1312, 463] }),
      E('kvsp', 'krope', 'k<sub>pe</sub> {{B,S,64}}', { f: [0.15, 1], lp: [905, 463] }),
      E('kvn', 'kvc', 'write {{B,S,512}}'),
      E('krope', 'pec', 'write {{B,S,64}}'),
      E('qrope', 'sc', 'q<sub>pe</sub> {{B,S,64,64}}', { ta: 370 }),
      E('absorb', 'sc', 'q′ {{B,S,64,512}}', { ta: 650 }),
      E('pec', 'sc', 'read {{B,L,64}}', { ta: 960 }),
      E('kvc', 'sc', 'read {{B,L,512}}', { ta: 1250 }),
      E('sc', 'scale', '{{B,S,64,L}}', { fa: 825 }),
      E('scale', 'smax', '{{B,S,64,L}}'),
      E('smax', 'opr', 'P {{B,S,64,L}}'),
      E('opr', 'ov', 'o′ {{B,S,64,512}}'),
      E('ov', 'flat', 'o {{B,S,64,128}}'),
      E('flat', 'wo', '{{B,S,8192}}'),
      E('kvc', 'opr', 'read kv_cache {{B,L,512}}', { f: [1, 0.705], t: [1, 0.5], pts: [[1415, 620], [1415, 1074]], lp: [1235, 1074] }),
      E('kvc', 'b1', 'kv_cache {{B,L,512}}', { cls: 'dash', f: [1, 0.19], t: [0, 0.5], pts: [[1440, 580], [1440, 379]], lp: [1392, 466] }),
      E('b1', 'b2'), E('b2', 'b3'), E('b3', 'b4'), E('b4', 'b5'), E('b5', 'b6'),
      E('b6', 'flat', 'O {{B,S,64,128}}', { cls: 'dash', f: [0, 0.5], t: [1, 0.5], pts: [[1440, 762], [1440, 1255]], lp: [1200, 1255] }),
      E('wo', 'plus1', 'attn_out {{B,S,7168}}', { lp: [825, 1442] }),
      E('dot1', 'plus1', 'residual x<sub>in</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, 153], [90, 1483]], lp: [90, 820] }),
      E('plus1', 'dot2', 'x<sub>mid</sub> {{B,S,7168}}', { noArrow: true, lp: [918, 1523] }),
      E('dot2', 'n2'),
    ];
    return { nodes, groups, edges };
  }

  function densePart() {
    const nodes = [
      N('w1', 605, 1710, 340, 70, 'gemm', lbl('W<sub>1</sub> · gate projection', 'W [7168 × 18432] FP8', '132.1M params')),
      N('w3', 1045, 1710, 340, 70, 'gemm', lbl('W<sub>3</sub> · up projection', 'W [7168 × 18432] FP8', '132.1M params')),
      N('act', 825, 1830, 330, 46, 'op', lbl('SiLU(a) ⊙ b', 'SwiGLU, elementwise')),
      N('w2', 825, 1930, 340, 70, 'gemm', lbl('W<sub>2</sub> · down projection', 'W [18432 × 7168] FP8', '132.1M params')),
      N('plus2', 825, 2075, 36, 36, 'plus', '+'),
      N('xout', 825, 2150, 560, 34, 'io', 'x<sub>out</sub> {{B,S,7168}} bf16 · to layer i+1'),
    ];
    const groups = [G('g_ffn', 200, 1660, 1720, 370, 'Dense FFN · SwiGLU · d<sub>ff</sub> = 18,432 · layer 0 only')];
    const edges = [
      E('n2', 'w1', 'h {{B,S,7168}}', { pts: [[825, 1640], [605, 1640]], lp: [705, 1640] }),
      E('n2', 'w3', 'h {{B,S,7168}}', { pts: [[825, 1640], [1045, 1640]], lp: [945, 1640] }),
      E('w1', 'act', 'a {{B,S,18432}}', { ta: 726, lp: [530, 1805] }),
      E('w3', 'act', 'b {{B,S,18432}}', { ta: 924, lp: [1122, 1805] }),
      E('act', 'w2', '{{B,S,18432}}'),
      E('w2', 'plus2', 'ffn_out {{B,S,7168}}', { lp: [825, 2052] }),
      E('dot2', 'plus2', 'residual x<sub>mid</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, 1550], [90, 2093]], lp: [90, 1820] }),
      E('plus2', 'xout'),
    ];
    return { nodes, groups, edges };
  }

  const ROUTER_H = 485;   // height of the dashed router-detail box (DeepSeek-V3's had one more step: 575)
  function moePart() {
    const nodes = [
      N('v0', 1080, 1705, 300, 36, 'op', lbl('view → {{T,7168}}, T = B·S')),
      N('R', 1080, 1772, 480, 88, 'route', lbl('Router (gate) · sigmoid + bias → top-8', 'W<sub>g</sub> [7168 × 384] bf16 · bias e [384] fp32', '→ idx {{T,8}} · weights w {{T,8}}')),
      N('D', 1080, 1905, 480, 58, 'comm', lbl('Dispatch tokens to their experts', 'x<sub>i</sub> {{n_i,7168}} for expert i · Σ n<sub>i</sub> = 8T')),
      N('e1', 960, 2050, 220, 70, 'gemm', lbl('W<sub>1,i</sub> · gate', '[7168 × 2048] FP8', '14.7M params')),
      N('e3', 1200, 2050, 220, 70, 'gemm', lbl('W<sub>3,i</sub> · up', '[7168 × 2048] FP8', '14.7M params')),
      N('eact', 1080, 2165, 240, 46, 'op', lbl('SiLU(a) ⊙ b')),
      N('e2', 1080, 2255, 300, 70, 'gemm', lbl('W<sub>2,i</sub> · down', '[2048 × 7168] FP8', '14.7M params')),
      NX('enote1', 850, 2335, 215, 46, 'note', 'n<sub>i</sub> ≈ 8T / 384 rows on average; an expert with no tokens is skipped.'),
      NX('enote2', 1095, 2335, 215, 46, 'note', '44.0M params per expert; engines run all experts as one grouped GEMM.'),
      N('C', 1080, 2435, 480, 58, 'comm', lbl('Combine: y[t] = Σ<sub>k</sub> w[t,k] · E<sub>idx[t,k]</sub>(x<sub>t</sub>)', 'weighted scatter-add → {{T,7168}}')),
      N('F', 1080, 2540, 360, 46, 'op', lbl('ffn_out = y + z → {{B,S,7168}}')),
      // router detail (no expert groups: n_group = topk_group = 1)
      N('r1', 485, 1815, 470, 46, 'g16', lbl('logits = h · W<sub>g</sub> → {{T,384}} (fp32)')),
      N('r2', 485, 1881, 470, 46, 'route', lbl('s = sigmoid(logits) → {{T,384}}')),
      N('r3', 485, 1947, 470, 58, 'route', lbl('s<sub>b</sub> = s + e &nbsp;(bias changes selection only)', 'e_score_correction_bias [384] fp32')),
      N('r5', 485, 2025, 470, 58, 'route', lbl('top-8 of s<sub>b</sub> over all 384 experts → idx {{T,8}}', 'n_group = 1: no group-limited step')),
      N('r6', 485, 2103, 470, 66, 'route', lbl('w = s[idx] / Σ s[idx] × 2.827', 'unbiased scores · weights sum to 2.827 → {{T,8}}')),
      NX('rnote', 250, 2183, 470, 62, 'note', 'The bias e only decides which experts are picked; the mixing weights come from the raw sigmoid scores. The Router lab tab runs this procedure step by step.'),
      NX('enote3', 250, 2350, 470, 62, 'note', 'Every token may reach any of the 384 experts. DeepSeek-V3 first keeps 4 of 8 expert groups to cap each token at 4 nodes; Kimi K2 drops that rule (n_group = 1).'),
      // shared expert
      N('s1', 1565, 1820, 190, 70, 'gemm', lbl('W<sub>1,s</sub> · gate', '[7168 × 2048] FP8')),
      N('s3', 1775, 1820, 190, 70, 'gemm', lbl('W<sub>3,s</sub> · up', '[7168 × 2048] FP8')),
      N('sact', 1670, 1935, 240, 46, 'op', lbl('SiLU(a) ⊙ b')),
      N('s2', 1670, 2025, 300, 70, 'gemm', lbl('W<sub>2,s</sub> · down', '[2048 × 7168] FP8')),
      NX('snote', 1475, 2105, 390, 40, 'note', 'Every token, weight 1 · 44.0M params.'),
      N('plus2', 825, 2690, 36, 36, 'plus', '+'),
      N('xout', 825, 2765, 560, 34, 'io', 'x<sub>out</sub> {{B,S,7168}} bf16 · to layer i+1'),
    ];
    const groups = [
      G('g_moe', 200, 1660, 1720, 985, 'MoE FFN · DeepSeekMoE · 384 routed experts (top-8) + 1 shared expert · layers 1–60'),
      G('g_router', 230, 1772, 510, ROUTER_H, 'Router detail · noaux_tc, no expert groups', { dashed: true }),
      G('g_exp', 840, 2005, 480, 380, 'Routed expert i (one of 384)', { dashed: true }),
      G('g_shared', 1460, 1772, 420, 380, 'Shared expert (always on)', { dashed: true }),
    ];
    const edges = [
      E('n2', 'v0', 'h {{B,S,7168}}', { pts: [[825, 1640], [1080, 1640]], lp: [955, 1640] }),
      E('v0', 'R', '{{T,7168}}'),
      E('R', 'D', 'idx {{T,8}}'),
      E('v0', 'D', 'x {{T,7168}}', { f: [1, 0.5], t: [1, 0.5], pts: [[1370, 1723], [1370, 1934]], lp: [1370, 1880] }),
      E('R', 'C', 'w {{T,8}}', { f: [0, 0.8], t: [0, 0.5], pts: [[790, 1842], [790, 2464]], lp: [790, 2150] }),
      E('R', 'g_router', '', { cls: 'dash', f: [0, 0.3], t: [1, 26.4 / ROUTER_H] }),
      E('D', 'e1', 'x<sub>i</sub> {{n_i,7168}}', { fa: 960, lp: [960, 1984] }),
      E('D', 'e3', 'x<sub>i</sub> {{n_i,7168}}', { fa: 1200, lp: [1200, 1984] }),
      E('e1', 'eact', 'a {{n_i,2048}}', { ta: 1008, lp: [905, 2143] }),
      E('e3', 'eact', 'b {{n_i,2048}}', { ta: 1152, lp: [1255, 2143] }),
      E('eact', 'e2', '{{n_i,2048}}'),
      E('e2', 'C', 'E<sub>i</sub>(x<sub>i</sub>) {{n_i,7168}}', { lp: [1080, 2410] }),
      E('C', 'F', 'y {{T,7168}}'),
      E('v0', 's1', '{{T,7168}}', { f: [1, 0.5], pts: [[1565, 1723]], lp: [1480, 1723] }),
      E('v0', 's3', '', { f: [1, 0.5], pts: [[1775, 1723]] }),
      E('s1', 'sact', 'a {{T,2048}}', { ta: 1598, lp: [1512, 1912] }),
      E('s3', 'sact', 'b {{T,2048}}', { ta: 1742, lp: [1828, 1912] }),
      E('sact', 's2', '{{T,2048}}'),
      E('s2', 'F', 'z {{T,7168}}', { t: [1, 0.5], pts: [[1670, 2563]], lp: [1670, 2400] }),
      E('r1', 'r2'), E('r2', 'r3'), E('r3', 'r5'), E('r5', 'r6'),
      E('F', 'plus2', 'ffn_out {{B,S,7168}}', { pts: [[1080, 2667], [825, 2667]], lp: [955, 2667] }),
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
    const kvLabel = '<div class="t">KV cache · all 61 layers</div>' +
      '<div class="m">each layer: kv_cache {{B,Lmax,512}} + pe_cache {{B,Lmax,64}}</div>' +
      '<div class="m">576 values = 1,152 B per token per layer</div>' +
      '<div class="kvm"><div class="kvm-bar"><i></i></div><div class="kvm-t"></div></div>';
    const nodes = [
      N('tok', 420, 40, 420, 40, 'io', 'token ids {{B,S}} · vocabulary 163,840'),
      N('emb', 420, 110, 420, 70, 'g16', lbl('Embedding lookup', 'E [163840 × 7168] bf16', '1.17B params')),
      N('stack_dense', 420, 230, 420, 96, 'stack', lbl('Dense Transformer layer × 1 <span class="ctr"></span>', 'layer 0 · MLA + SwiGLU FFN (18,432)', '497.5M params · double-click to open')),
      N('stack_moe', 420, 380, 420, 96, 'stack', lbl('MoE Transformer layer × 60 <span class="ctr"></span>', 'layers 1–60 · MLA + 384 routed (top-8) + 1 shared expert', '17.06B params each · 500M used per token · double-click to open')),
      N('fn', 420, 530, 420, 46, 'op', lbl('Final RMSNorm · norm', 'γ [7168]')),
      N('last', 420, 610, 420, 50, 'op', lbl('keep the last position', '{{B,S,7168}} → {{B,7168}}')),
      N('head', 420, 700, 420, 70, 'g16', lbl('LM head', 'W [7168 × 163840] bf16 · not tied to the embedding', '1.17B params')),
      N('sample', 420, 820, 420, 56, 'route', lbl('softmax(logits / temperature) → sample', 'greedy · top-p · top-k')),
      N('next', 420, 930, 420, 40, 'io', 'next token id {{B}}'),
      N('kvbank', 860, 230, 300, 246, 'mem', kvLabel),
      // Kimi K2 checkpoints (no MTP module in any of them)
      N('vk25', 1290, 160, 420, 96, 'var', lbl('Kimi-K2.5 · K2.6', 'LM of K2-Thinking + MoonViT-3D vision encoder', '417M ViT + 54M projector · 256K context')),
      N('vthink', 1290, 290, 420, 96, 'var', lbl('Kimi-K2-Thinking', 'routed experts INT4 (W4A16, group 32) · rest BF16', '594 GB · 256K · 8 × H200')),
      N('v0905', 1290, 420, 420, 96, 'varhere', lbl('Kimi-K2-Instruct-0905 · drawn on this page', 'FP8 e4m3, 128 × 128 blocks · 1.03 TB', '256K · YaRN ×64 · ε 1e-5 · 16 × H200')),
      N('vinst', 1290, 550, 420, 96, 'var', lbl('Kimi-K2-Instruct · Kimi-K2-Base', 'FP8 · 128K · YaRN ×32 · ε 1e-6', 'softmax scale 0.1309 (0905: 0.1447)')),
      N('vdiff', 1290, 690, 420, 150, 'var', lbl('What K2 changed from DeepSeek-V3', '64 heads (V3: 128) · 384 experts (V3: 256)', 'no expert groups (8) · 1 dense layer (3)', 'no MTP module (1) · vocab 163,840 (129,280)', 'RoPE θ 50,000 (10,000) · scale 2.827 (2.5)')),
      NX('vnote', 1080, 870, 420, 70, 'note', 'All five checkpoints share every shape drawn on this page: 61 layers, 64 heads, 384 experts, no Multi-Token Prediction layer. Click a box for what changes.'),
    ];
    const groups = [G('g_var', 1060, 110, 460, 860, 'Kimi K2 checkpoints · one architecture', { dashed: true })];
    const edges = [
      E('tok', 'emb', '{{B,S}}'),
      E('emb', 'stack_dense', 'x<sub>0</sub> {{B,S,7168}}'),
      E('stack_dense', 'stack_moe', 'x<sub>1</sub> {{B,S,7168}}'),
      E('stack_moe', 'fn', 'h<sub>60</sub> {{B,S,7168}}'),
      E('fn', 'last', '{{B,S,7168}}'),
      E('last', 'head', '{{B,7168}}'),
      E('head', 'sample', 'logits {{B,163840}}'),
      E('sample', 'next'),
      E('next', 'tok', 'decode loop · start_pos += S', { cls: 'loop', f: [0, 0.5], t: [0, 0.5], pts: [[150, 950], [150, 60]], lp: [150, 505] }),
      E('stack_dense', 'kvbank', '×1', { cls: 'dash bi', f: [1, 0.5], t: [0, 48 / 246], lp: [670, 266] }),
      E('stack_moe', 'kvbank', '×60', { cls: 'dash bi', f: [1, 0.5], t: [0, 198 / 246], lp: [670, 416] }),
      E('vk25', 'emb', 'K2.5: vision rows replace &lt;|media_pad|&gt;', { cls: 'dash', f: [0, 0.5], t: [1, 0.5], pts: [[1040, 208], [1040, 145]], lp: [835, 145] }),
    ];
    return { nodes, groups, edges };
  }

  const views = {
    overview: Object.assign(overviewPart(), { W: 1560, H: 1000, title: 'Model overview' }),
    dense: Object.assign(merge(attentionPart(), densePart()), { W: 1960, H: 2210, title: 'Dense layer (layer 0)' }),
    moe: Object.assign(merge(attentionPart(), moePart()), { W: 1960, H: 2830, title: 'MoE layer (layers 1–60)' }),
  };
  views.dense.passthrough = views.moe.passthrough = { xin: ['dot1'], plus1: ['dot2'] };
  views.overview.passthrough = {};

  // =====================================================================================
  // Costs (per layer, for the current B, S, L)
  // =====================================================================================
  const pairsH = c => c.B * C.heads * K.pairs(c);   // query-key-head triples actually computed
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
    qsp: () => K.zero(), kvsp: () => K.zero(), flat: () => K.zero(), v0: () => K.zero(),
    qrope: c => ({ flops: 6 * c.T * C.heads * C.rope / 2, w: 0, a: 4 * c.T * C.heads * C.rope }),
    absorb: c => ({ flops: 2 * c.T * C.heads * C.nope * C.kvRank, w: 2 * C.heads * C.nope * C.kvRank, a: 2 * c.T * C.heads * (C.nope + C.kvRank) }),
    wdkv: c => K.gemm(c.T, C.d, C.cacheVals, 'fp8'),
    kvn: c => K.norm(c.T, C.kvRank),
    krope: c => ({ flops: 6 * c.T * C.rope / 2, w: 0, a: 4 * c.T * C.rope }),
    kvc: c => ({ flops: 0, w: 0, a: 2 * c.T * C.kvRank }),
    pec: c => ({ flops: 0, w: 0, a: 2 * c.T * C.rope }),
    sc: c => ({ flops: 2 * pairsH(c) * C.cacheVals, w: 0, a: 2 * c.B * c.L * C.cacheVals + 2 * c.T * C.heads * C.cacheVals }),
    scale: c => ({ flops: 2 * pairsH(c), w: 0, a: 0 }),
    smax: c => ({ flops: 5 * pairsH(c), w: 0, a: 0 }),
    opr: c => ({ flops: 2 * pairsH(c) * C.kvRank, w: 0, a: 2 * c.B * c.L * C.kvRank + 2 * c.T * C.heads * C.kvRank }),
    ov: c => ({ flops: 2 * c.T * C.heads * C.kvRank * C.vDim, w: 2 * C.heads * C.kvRank * C.vDim, a: 2 * c.T * C.heads * (C.kvRank + C.vDim) }),
    wo: c => K.gemm(c.T, C.heads * C.vDim, C.d, 'fp8'),
    b1: c => K.gemm(c.B * c.L, C.kvRank, C.heads * (C.nope + C.vDim), 'fp8'),
    b2: c => ({ flops: 0, w: 0, a: 4 * c.B * c.L * C.heads * C.qkDim }),
    b3: c => ({ flops: 0, w: 0, a: 4 * c.T * C.heads * C.qkDim }),
    b4: c => ({ flops: 2 * pairsH(c) * C.qkDim, w: 0, a: 2 * c.B * c.L * C.heads * C.qkDim + 2 * c.T * C.heads * C.qkDim }),
    b5: c => ({ flops: 5 * pairsH(c), w: 0, a: 0 }),
    b6: c => ({ flops: 2 * pairsH(c) * C.vDim, w: 0, a: 2 * c.B * c.L * C.heads * C.vDim + 2 * c.T * C.heads * C.vDim }),
    plus1: c => K.elt(c.T, C.d, 1, 2), plus2: c => K.elt(c.T, C.d, 1, 2),
    w1: c => K.gemm(c.T, C.d, C.ffDense, 'fp8'), w3: c => K.gemm(c.T, C.d, C.ffDense, 'fp8'),
    act: c => K.elt(c.T, C.ffDense, 5, 2),
    w2: c => K.gemm(c.T, C.ffDense, C.d, 'fp8'),
    R: c => { const g = K.gemm(c.T, C.d, C.experts, 'fp32'); g.flops += 9 * c.T * C.experts; return g; },
    r1: c => K.gemm(c.T, C.d, C.experts, 'fp32'),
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
  // The router weight is stored in bf16 but modeling_deepseek.py upcasts it to fp32 for the GEMM; weight bytes count bf16.
  ['R', 'r1'].forEach(id => { const f = COST[id]; COST[id] = c => { const g = f(c); g.w = 2 * C.d * C.experts; return g; }; });
  // nodes counted in a layer total (r1..r6 are the detail of R; they are not added twice)
  const LAYER_OPS = {
    common: ['n1', 'wdq', 'qn', 'wuq', 'qrope', 'wdkv', 'kvn', 'krope', 'kvc', 'pec'],
    abs: ['absorb', 'sc', 'scale', 'smax', 'opr', 'ov'],
    mat: ['b1', 'b2', 'b3', 'b4', 'b5', 'b6'],
    tail: ['wo', 'plus1', 'n2'],
    dense: ['w1', 'w3', 'act', 'w2', 'plus2'],
    moe: ['R', 'D', 'e1', 'e3', 'eact', 'e2', 'C', 's1', 's3', 'sact', 's2', 'F', 'plus2'],
  };
  const DENSE_FFN = ['w1', 'w3', 'act', 'w2'];
  const MOE_FFN = ['v0', 'R', 'r1', 'r2', 'r3', 'r5', 'r6', 'D', 'e1', 'e3', 'eact', 'e2', 'C', 's1', 's3', 'sact', 's2', 'F'];
  function layerOps(kind, variant) {
    return LAYER_OPS.common.concat(variant === 'materialised' ? LAYER_OPS.mat : LAYER_OPS.abs, LAYER_OPS.tail, LAYER_OPS[kind]);
  }
  function layerCost(kind, c) { return K.sum(layerOps(kind, c.variant).map(id => COST[id](c))); }
  function attnCost(c) { return K.sum(layerOps('dense', c.variant).slice(0, -5).map(id => COST[id](c))); }
  Object.assign(COST, {
    stack_dense: c => K.scale(layerCost('dense', c), C.denseLayers),
    stack_moe: c => K.scale(layerCost('moe', c), C.moeLayers),
    tok: () => K.zero(), next: () => K.zero(), last: () => K.zero(), kvbank: () => K.zero(),
    emb: c => ({ flops: 0, w: 2 * c.T * C.d, a: 2 * c.T * C.d }),
    fn: c => K.norm(c.T, C.d),
    head: c => K.gemm(c.B, C.d, C.vocab, 'bf16'),
    sample: c => K.elt(c.B, C.vocab, 5, 1),
  });
  // how many layers repeat an operation (side-panel "whole model" line)
  function multiplier(view, id) {
    if (!['dense', 'moe'].includes(view)) return null;
    if (DENSE_FFN.includes(id)) return [C.denseLayers, 'dense layer (layer 0 only)'];
    if (MOE_FFN.includes(id)) return [C.moeLayers, 'MoE layers'];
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
    what: 'The hidden state of every token entering the layer: B sequences × S new tokens × d = 7168 channels in bf16. In this pre-norm Transformer the residual stream is never normalized in place; each sub-block reads a normalized copy and adds its result back.',
    io: { out: [['x', 'B,S,7168', 'bf16']] },
    notes: ['Decode: S = 1, so the layer sees B vectors of 7168 values (14.3 kB each).',
      'Prefill: S = prompt length; serving engines split long prompts into chunks (chunked prefill). Moonshot’s SGLang example prefills in chunks of up to 262,144 tokens.'],
    step: 'Hidden states {{B,S,7168}} enter the layer. A copy goes around the attention block on the residual path.',
  };
  I.n1 = {
    title: 'RMSNorm · input_layernorm', kind: 'op', prec: 'bf16',
    what: 'Pre-attention RMSNorm. Each token vector is divided by its root-mean-square and multiplied by a learned per-channel gain γ. There is no mean subtraction and no bias. Kernels accumulate in fp32 and write bf16.',
    formula: 'h = x / √(mean(x²) + ε) ⊙ γ, &nbsp;ε = 10<sup>−5</sup>',
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['h', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('input_layernorm.weight'), ref: 'attn_norm.weight', shape: [7168], dt: 'bf16' }],
    code: { ref: 'Block.attn_norm (RMSNorm)', hf: 'DeepseekV3DecoderLayer.input_layernorm' },
    notes: ['rms_norm_eps is 1e-5 in Kimi-K2-Instruct-0905, K2-Thinking and K2.5, and 1e-6 in the original Kimi-K2-Instruct and K2-Base. No source says whether the change was deliberate; engines use whatever the config says.'],
    step: 'RMSNorm rescales each token vector; MLA reads the normalized copy h.',
  };
  I.wdq = {
    title: 'W<sub>DQ</sub> · query down-projection', kind: 'gemm', prec: 'fp8',
    what: 'First half of the low-rank query path. One FP8 GEMM compresses each token from 7168 to a 1536-dim query latent c<sub>Q</sub>. Queries are never cached, so this saves parameters and activation memory rather than KV cache: 11.0M + 18.9M = 29.9M parameters instead of 88.1M for a full-rank query projection to 64 heads.',
    formula: 'c<sub>Q</sub> = h · W<sub>DQ</sub>',
    io: { in: [['h', 'B,S,7168', 'bf16 → fp8 tiles']], out: [['c<sub>Q</sub>', 'B,S,1536', 'bf16']] },
    weights: [{ n: 'W<sub>DQ</sub>', hf: HF('self_attn.q_a_proj.weight'), ref: 'attn.wq_a.weight', shape: [1536, 7168], dt: 'fp8' }],
    code: { ref: 'MLA.wq_a (Linear)', hf: 'DeepseekV3Attention.q_a_proj' },
    step: 'W<sub>DQ</sub> compresses each token to a 1536-dim query latent c<sub>Q</sub> {{B,S,1536}}.',
  };
  I.qn = {
    title: 'RMSNorm · q_a_layernorm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm on the 1536-dim query latent before the up-projection. MLA normalizes both latents (c<sub>Q</sub> and c<sub>KV</sub>), which keeps their scale stable whatever the input.',
    formula: 'ĉ<sub>Q</sub> = RMSNorm(c<sub>Q</sub>) with γ ∈ ℝ<sup>1536</sup>',
    io: { in: [['c<sub>Q</sub>', 'B,S,1536', 'bf16']], out: [['ĉ<sub>Q</sub>', 'B,S,1536', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.q_a_layernorm.weight'), ref: 'attn.q_norm.weight', shape: [1536], dt: 'bf16' }],
    code: { ref: 'MLA.q_norm', hf: 'DeepseekV3Attention.q_a_layernorm' },
    step: 'The query latent is RMS-normalized.',
  };
  I.wuq = {
    title: 'W<sub>UQ</sub> · query up-projection', kind: 'gemm', prec: 'fp8',
    what: 'Expands the query latent to all 64 heads at once: 64 × 192 = 12,288 outputs per token. Each head gets a 128-dim content part q<sub>nope</sub> that carries no position information and a 64-dim positional part q<sub>pe</sub> that RoPE will rotate.',
    formula: 'q = ĉ<sub>Q</sub> · W<sub>UQ</sub> → view [B, S, 64, 192]',
    io: { in: [['ĉ<sub>Q</sub>', 'B,S,1536', 'bf16']], out: [['q', 'B,S,12288', 'bf16']] },
    weights: [{ n: 'W<sub>UQ</sub>', hf: HF('self_attn.q_b_proj.weight'), ref: 'attn.wq_b.weight', shape: [12288, 1536], dt: 'fp8' }],
    code: { ref: 'MLA.wq_b', hf: 'DeepseekV3Attention.q_b_proj' },
    notes: ['DeepSeek-V3 has 128 heads here: 24,576 outputs and 37.7M parameters. Halving the heads halves W<sub>UQ</sub>, W<sub>UKV</sub> and W<sub>O</sub>, so MLA shrinks from 187.1M to 101.1M parameters per layer.'],
    links: [['Why 64 heads? Open the K2 vs V3 lab', 'design']],
    step: 'W<sub>UQ</sub> expands the latent to 64 heads × 192 dims = {{B,S,12288}}.',
  };
  I.qsp = {
    title: 'View and split the query', kind: 'op',
    what: 'A free reshape: [B, S, 12288] becomes [B, S, 64, 192] and the last dimension splits into q<sub>nope</sub> (first 128 dims) and q<sub>pe</sub> (last 64 dims). No data moves.',
    io: { in: [['q', 'B,S,12288', 'bf16']], out: [['q<sub>nope</sub>', 'B,S,64,128', 'bf16'], ['q<sub>pe</sub>', 'B,S,64,64', 'bf16']] },
    code: { ref: 'torch.split(q, [qk_nope_head_dim, qk_rope_head_dim], dim=-1)', hf: 'torch.split in DeepseekV3Attention.forward' },
    step: 'The query splits into a content part q<sub>nope</sub> {{B,S,64,128}} and a positional part q<sub>pe</sub> {{B,S,64,64}}.',
  };
  I.qrope = {
    title: 'RoPE on q<sub>pe</sub> (YaRN-scaled)', kind: 'op', prec: 'bf16',
    what: 'Rotary position embedding on the 64 positional dims of every head. The 64 values form 32 pairs, and pair j is rotated by the angle p·θ′<sub>j</sub>, where p is the absolute position of the token (start_pos … start_pos+S−1). The base is θ = 50,000 (DeepSeek-V3: 10,000). YaRN with factor 64 leaves pairs 0–19, which turn at least once within the 4,096-token pre-training window, unchanged and divides the frequencies of pairs 20–31 by 64. The model then works up to 262,144 positions.',
    formula: '(q<sub>2j</sub>, q<sub>2j+1</sub>) ← R(p · θ′<sub>j</sub>) · (q<sub>2j</sub>, q<sub>2j+1</sub>), &nbsp;j = 0 … 31',
    io: { in: [['q<sub>pe</sub>', 'B,S,64,64', 'bf16']], out: [['q<sub>pe</sub> rotated', 'B,S,64,64', 'bf16']] },
    code: { ref: 'apply_rotary_emb(q_pe, freqs_cis) with freqs from precompute_freqs_cis', hf: 'apply_rotary_pos_emb with DeepseekV3YarnRotaryEmbedding' },
    notes: ['Decoupled RoPE: position lives in a separate 64-dim channel. A rotation applied to the latent would sit between W<sub>UQ</sub> and W<sub>UK</sub> and make it impossible to absorb W<sub>UK</sub> into the query.',
      'β_fast = β_slow = 1: both YaRN correction dims come out at 19.165, so the ramp is a hard step between pair 19 and pair 20 and no pair is blended. Kimi-K2.5 sets β_fast = 32 and blends pairs 8–20.',
      'The cos/sin tables are not rescaled (mscale = mscale_all_dim = 1). YaRN’s temperature correction lives entirely in the softmax scale.',
      'The pairs are interleaved: modeling_deepseek.py de-interleaves with view(d/2, 2).transpose before its rotate-half, and vLLM sets is_neox_style = False.',
      'The original Kimi-K2-Instruct uses factor 32 (4,096 × 32 = 131,072 positions). The Attention lab tab animates all 32 frequencies for each variant.'],
    links: [['Open the RoPE / YaRN animation', 'attention']],
    step: 'RoPE rotates the 32 pairs of q<sub>pe</sub> by angles that depend on each token’s position.',
  };
  I.absorb = {
    title: 'Absorb W<sub>UK</sub> into the query', kind: 'g16', prec: 'bf16',
    what: 'The content key of head h would be k<sup>(h)</sup> = W<sub>UK</sub><sup>(h)</sup> c<sub>KV</sub>. Instead of expanding every cached latent into 64 keys, MLA moves W<sub>UK</sub> to the query side: q<sub>nope</sub> · k = (q<sub>nope</sub> · W<sub>UK</sub><sup>(h)</sup>) · c<sub>KV</sub>. Each head’s 128-dim content query becomes a 512-dim query in latent space, so attention runs directly on the 512-dim latent cache.',
    formula: "q′ = einsum('bshd,hdc→bshc', q<sub>nope</sub>, W<sub>UK</sub>)",
    io: { in: [['q<sub>nope</sub>', 'B,S,64,128', 'bf16']], out: [['q′', 'B,S,64,512', 'bf16']] },
    weights: [{ n: 'W<sub>UK</sub>', hf: HF('self_attn.kv_b_proj.weight') + ' (rows 0–127 of each head)', ref: 'wkv_b[:, :128]', shape: [64, 128, 512], dt: 'bf16', note: 'dequantized from FP8' }],
    code: { ref: "torch.einsum('bshd,hdc->bshc', q_nope, wkv_b[:, :qk_nope_head_dim])", hf: 'not used: modeling_deepseek.py materialises K/V (variant B)' },
    notes: ['W<sub>UK</sub> and W<sub>UV</sub> are two halves of one checkpoint tensor, kv_b_proj [16384 × 512]. Viewed as [64 heads, 256, 512], rows 0–127 of each head are W<sub>UK</sub> and rows 128–255 are W<sub>UV</sub>.',
      'Serving engines (vLLM, SGLang) dequantize kv_b_proj and prepare the absorbed weights once at load time.',
      'Each head has its own matrix, so this is a batched matmul: 64 GEMMs of [T × 128] · [128 × 512].'],
    step: 'Weight absorption: q<sub>nope</sub> is multiplied by W<sub>UK</sub>, giving a 512-dim latent-space query q′ {{B,S,64,512}} per head.',
  };
  I.wdkv = {
    title: 'W<sub>DKV</sub> ∥ W<sub>KR</sub> · joint KV down-projection', kind: 'gemm', prec: 'fp8',
    what: 'One FP8 GEMM produces 576 values per token: the 512-dim KV latent c<sub>KV</sub>, shared by the keys and values of all 64 heads, and a 64-dim RoPE key k<sub>pe</sub>, one key shared by all heads in multi-query style (hence the HF name kv_a_proj_with_mqa). These 576 values are everything MLA keeps per token.',
    formula: '[c<sub>KV</sub> ; k<sub>pe</sub>] = h · [W<sub>DKV</sub> ; W<sub>KR</sub>]',
    io: { in: [['h', 'B,S,7168', 'bf16 → fp8 tiles']], out: [['[c<sub>KV</sub> ; k<sub>pe</sub>]', 'B,S,576', 'bf16']] },
    weights: [{ n: '[W<sub>DKV</sub> ; W<sub>KR</sub>]', hf: HF('self_attn.kv_a_proj_with_mqa.weight'), ref: 'attn.wkv_a.weight', shape: [576, 7168], dt: 'fp8' }],
    code: { ref: 'MLA.wkv_a', hf: 'DeepseekV3Attention.kv_a_proj_with_mqa' },
    notes: ['576 / 128 = 4.5, so the fifth block of scales along the output dimension covers only 64 outputs (weight_scale_inv [5, 56]).'],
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
    what: 'RMSNorm on the 512-dim latent. The normalized latent is exactly what is written to the cache, so the norm is never applied again when the cache is read.',
    io: { in: [['c<sub>KV</sub>', 'B,S,512', 'bf16']], out: [['ĉ<sub>KV</sub>', 'B,S,512', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.kv_a_layernorm.weight'), ref: 'attn.kv_norm.weight', shape: [512], dt: 'bf16' }],
    code: { ref: 'MLA.kv_norm', hf: 'DeepseekV3Attention.kv_a_layernorm' },
    step: 'The latent is RMS-normalized; this normalized latent is what gets cached.',
  };
  I.krope = {
    title: 'RoPE on k<sub>pe</sub>', kind: 'op', prec: 'bf16',
    what: 'The same rotation as for q<sub>pe</sub>, applied to the single shared 64-dim key at each token’s position. Keys are rotated before caching, so cached keys never need to be rotated again.',
    io: { in: [['k<sub>pe</sub>', 'B,S,1,64', 'bf16']], out: [['k<sub>pe</sub> rotated', 'B,S,64', 'bf16']] },
    code: { ref: 'apply_rotary_emb(k_pe.unsqueeze(2), freqs_cis)', hf: 'apply_rotary_pos_emb' },
    step: 'RoPE rotates the shared key k<sub>pe</sub> by its position.',
  };
  I.kvc = {
    title: 'kv_cache · latent KV cache', kind: 'mem',
    what: 'A persistent per-layer buffer that survives between forward steps. Each step writes its S new rows at positions [start_pos, start_pos + S); attention then reads all L = start_pos + S rows. 512 bf16 values = 1,024 bytes per token per layer.',
    io: { in: [['write ĉ<sub>KV</sub>', 'B,S,512', 'bf16']], out: [['read', 'B,L,512', 'bf16'], ['allocated', 'B,Lmax,512', 'bf16']] },
    code: { ref: "register_buffer('kv_cache', zeros(max_batch_size, max_seq_len, kv_lora_rank))", hf: 'not used: modeling_deepseek.py caches expanded K/V' },
    notes: ['Together with pe_cache: 576 values = 1,152 B per token per layer, 70.3 kB per token for all 61 layers: 9.2 GB for one 128K-token sequence and 18.4 GB at 256K.',
      'Exactly the same as DeepSeek-V3: the latent size does not depend on the number of heads, so K2’s halved head count leaves the cache unchanged.',
      'Serving engines use paged blocks; FlashMLA uses pages of 64 tokens. vLLM’s K2 recipe stores the cache in FP8, which halves it.',
      'The same rows serve as keys (scores) and as values (P · kv_cache).'],
    cache: c => 2 * c.B * c.L * C.kvRank,
    step: 'The new latent rows are appended to kv_cache: the only per-token K/V state for all 64 heads.',
  };
  I.pec = {
    title: 'pe_cache · rotated RoPE keys', kind: 'mem',
    what: '64 rotated key values per token, shared by all heads: 128 bytes per token per layer. Written at [start_pos, start_pos + S), read in full by the score kernel.',
    io: { in: [['write k<sub>pe</sub>', 'B,S,64', 'bf16']], out: [['read', 'B,L,64', 'bf16'], ['allocated', 'B,Lmax,64', 'bf16']] },
    code: { ref: "register_buffer('pe_cache', zeros(max_batch_size, max_seq_len, qk_rope_head_dim))", hf: 'not used' },
    cache: c => 2 * c.B * c.L * C.rope,
    step: 'The rotated key is appended to pe_cache.',
  };
  I.sc = {
    title: 'Attention scores (absorbed form)', kind: 'mm', prec: 'bf16',
    what: 'Two batched matmuls whose results are added: content scores in latent space (q′ · c<sub>KV</sub>, 512-dim dot products) and positional scores (q<sub>pe</sub> · k<sub>pe</sub>, 64-dim). Together they are one 576-dim dot product between [q′ ; q<sub>pe</sub>] and the cached [c<sub>KV</sub> ; k<sub>pe</sub>]. All 64 heads read the same cache rows, so the cache streams through once per step and is reused 64 times. In effect this is multi-query attention with 64 query heads, a 576-dim key and a 512-dim value.',
    formula: 'scores<sub>b,s,h,t</sub> = q′<sub>b,s,h</sub> · c<sub>KV&nbsp;b,t</sub> + q<sub>pe&nbsp;b,s,h</sub> · k<sub>pe&nbsp;b,t</sub>',
    io: { in: [['q′', 'B,S,64,512', 'bf16'], ['q<sub>pe</sub>', 'B,S,64,64', 'bf16'], ['kv_cache', 'B,L,512', 'bf16'], ['pe_cache', 'B,L,64', 'bf16']], out: [['scores', 'B,S,64,L', 'fp32']] },
    code: { ref: "einsum('bshc,btc->bsht', q_nope, kv_cache) + einsum('bshr,btr->bsht', q_pe, pe_cache)", hf: 'not used' },
    notes: ['FlashMLA implements this form for decode: head dim 576 for Q·K and 512 for V.',
      'With half of DeepSeek-V3’s heads, each cached row is reused 64 times instead of 128: half the attention FLOPs for the same cache traffic. The tech report gives this as the reason for 64 heads: at 128K context, 128 heads would cost 83% more inference FLOPs.',
      'vLLM’s K2 recipe adds decode context parallelism (-dcp 8). Inferred reason: MLA has a single latent KV head, which tensor parallelism replicates on every rank instead of splitting.',
      'Prefill costs here count only the unmasked causal triangle, as block-skipping kernels do.'],
    links: [['64 vs 128 heads: open the K2 vs V3 lab', 'design']],
    step: 'Scores: every head compares its 576-dim query with all L cached rows → {{B,S,64,L}}.',
  };
  I.scale = {
    title: 'Scale and causal mask', kind: 'op',
    what: 'Scores are multiplied by softmax_scale = 192<sup>−½</sup> · mscale² ≈ 0.1447. The 192 is the per-head query/key dimension before absorption (128 + 64). mscale = 0.1 · ln(64) + 1 ≈ 1.416 is YaRN’s attention-temperature correction for the 64× context extension; it is applied at every context length, short or long. In prefill, keys after the query position get −∞. A decode query is the newest token and may see all L keys, so decode needs no mask.',
    formula: 'scores ← scores × ' + C.softmaxScale.toFixed(4) + ' + mask',
    io: { in: [['scores', 'B,S,64,L', 'fp32']], out: [['scores', 'B,S,64,L', 'fp32']] },
    code: { ref: 'softmax_scale = qk_head_dim**-0.5 * mscale * mscale; mask = triu(-inf) when seqlen > 1', hf: 'DeepseekV3Attention.softmax_scale' },
    notes: ['The original Kimi-K2-Instruct (factor 32) uses 0.072169 · (0.1 · ln 32 + 1)² = 0.130861; 0905, Thinking and K2.5 use 0.144680. DeepSeek-V3 (factor 40) uses 0.135234.'],
    step: 'Scores are scaled by 0.1447 and, in prefill, causally masked.',
  };
  I.smax = {
    title: 'Softmax over keys', kind: 'op',
    what: 'Normalizes each query-head row over the L keys. The reference code computes it in fp32 and casts back to bf16. Fused kernels compute it online with a running max and sum, so the full probability matrix P never exists in memory.',
    formula: 'P<sub>b,s,h,t</sub> = exp(scores<sub>t</sub> − max) / Σ<sub>t′</sub> exp(scores<sub>t′</sub> − max)',
    io: { in: [['scores', 'B,S,64,L', 'fp32']], out: [['P', 'B,S,64,L', 'bf16']] },
    notes: ['No logit soft-cap or QK-norm: training kept attention logits in check with QK-Clip (part of the MuonClip optimizer), which rescales W<sub>q</sub> and W<sub>k</sub> after optimizer steps and adds nothing to inference.'],
    step: 'Softmax turns each row of scores into attention probabilities P.',
  };
  I.opr = {
    title: 'P · kv_cache → latent output', kind: 'mm', prec: 'bf16',
    what: 'The values are the same latent rows as the keys: each head’s output is a probability-weighted sum of 512-dim latent vectors. The cache is read a second time (in a fused kernel it is the same pass over the cache).',
    formula: "o′ = einsum('bsht,btc→bshc', P, kv_cache)",
    io: { in: [['P', 'B,S,64,L', 'bf16'], ['kv_cache', 'B,L,512', 'bf16']], out: [['o′', 'B,S,64,512', 'bf16']] },
    code: { ref: "torch.einsum('bsht,btc->bshc', scores, kv_cache)", hf: 'not used' },
    step: 'Each head averages the 512-dim latent rows with its probabilities → o′ {{B,S,64,512}}.',
  };
  I.ov = {
    title: 'Up-project with W<sub>UV</sub>', kind: 'g16', prec: 'bf16',
    what: 'Maps each head’s 512-dim latent output to its 128-dim value space with that head’s slice of W<sub>UV</sub>. This is the value half of kv_b_proj, applied once per query after attention instead of once per cached token.',
    formula: "o = einsum('bshc,hdc→bshd', o′, W<sub>UV</sub>)",
    io: { in: [['o′', 'B,S,64,512', 'bf16']], out: [['o', 'B,S,64,128', 'bf16']] },
    weights: [{ n: 'W<sub>UV</sub>', hf: HF('self_attn.kv_b_proj.weight') + ' (rows 128–255 of each head)', ref: 'wkv_b[:, -128:]', shape: [64, 128, 512], dt: 'bf16', note: 'dequantized from FP8' }],
    code: { ref: "torch.einsum('bshc,hdc->bshd', x, wkv_b[:, -v_head_dim:])", hf: 'not used' },
    step: 'W<sub>UV</sub> maps each head back to 128 value dims → {{B,S,64,128}}.',
  };
  I.flat = {
    title: 'Flatten heads', kind: 'op',
    what: '[B, S, 64, 128] becomes [B, S, 8192]. A free reshape that lines the heads up for the output projection.',
    io: { in: [['o', 'B,S,64,128', 'bf16']], out: [['o', 'B,S,8192', 'bf16']] },
    step: 'The 64 head outputs are concatenated → {{B,S,8192}}.',
  };
  I.wo = {
    title: 'W<sub>O</sub> · output projection', kind: 'gemm', prec: 'fp8',
    what: 'Mixes the 64 head outputs back into the 7168-dim residual space. At 58.7M parameters it is the largest matrix in MLA: 58% of the block’s weights (DeepSeek-V3: 117.4M with 128 heads).',
    formula: 'attn_out = o · W<sub>O</sub>',
    io: { in: [['o', 'B,S,8192', 'bf16 → fp8 tiles']], out: [['attn_out', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'W<sub>O</sub>', hf: HF('self_attn.o_proj.weight'), ref: 'attn.wo.weight', shape: [7168, 8192], dt: 'fp8' }],
    code: { ref: 'MLA.wo (RowParallelLinear)', hf: 'DeepseekV3Attention.o_proj' },
    step: 'W<sub>O</sub> projects the heads back to the model width → {{B,S,7168}}.',
  };
  // ---- variant B
  I.b1 = {
    title: 'W<sub>UKV</sub> · expand latents to K and V', kind: 'gemm', prec: 'fp8',
    what: 'Applies the full kv_b_proj to latent rows: 512 → 64 × 256 = 16,384 values per key, viewed as [64 heads, 256] and split into a 128-dim K<sub>nope</sub> and a 128-dim V per head. Here it runs over all L keys, as serving engines do for prefill.',
    formula: '[K<sub>nope</sub> ; V] = ĉ<sub>KV</sub> · W<sub>UKV</sub>',
    io: { in: [['kv_cache', 'B,L,512', 'bf16']], out: [['kv', 'B,L,64,256', 'bf16']] },
    weights: [{ n: 'W<sub>UKV</sub>', hf: HF('self_attn.kv_b_proj.weight'), ref: 'attn.wkv_b.weight', shape: [16384, 512], dt: 'fp8' }],
    code: { ref: "attn_impl='naive': kv = self.wkv_b(self.kv_norm(kv)) on the new tokens", hf: 'DeepseekV3Attention.kv_b_proj' },
    notes: ['modeling_deepseek.py (shipped with the checkpoint) runs this on the S new tokens only and caches the expanded K [B, L<sub>max</sub>, 64, 192] and V [B, L<sub>max</sub>, 64, 128]: 20,480 values per token per layer, 35.6× the latent cache, or 305 GiB for one 128K-token sequence.',
      'vLLM and SGLang keep the latent cache in both phases and expand cached latents on the fly when they run this path for prefill.'],
    step: 'Variant B: W<sub>UKV</sub> expands every cached latent to per-head K<sub>nope</sub> and V {{B,L,64,256}}.',
  };
  I.b2 = {
    title: 'Assemble K and V', kind: 'op',
    what: 'Splits the expansion into K<sub>nope</sub> [B, L, 64, 128] and V [B, L, 64, 128], then appends the shared rotated k<sub>pe</sub> to every head: K = [K<sub>nope</sub> ; broadcast(k<sub>pe</sub>)].',
    io: { in: [['kv', 'B,L,64,256', 'bf16'], ['pe_cache', 'B,L,64', 'bf16']], out: [['K', 'B,L,64,192', 'bf16'], ['V', 'B,L,64,128', 'bf16']] },
    step: 'K gets the shared RoPE key appended → K {{B,L,64,192}}, V {{B,L,64,128}}.',
  };
  I.b3 = {
    title: 'Assemble Q', kind: 'op',
    what: 'Q = [q<sub>nope</sub> ; q<sub>pe</sub>] per head → [B, S, 64, 192]. No absorption: the query stays in the 192-dim head space.',
    io: { in: [['q<sub>nope</sub>', 'B,S,64,128', 'bf16'], ['q<sub>pe</sub>', 'B,S,64,64', 'bf16']], out: [['Q', 'B,S,64,192', 'bf16']] },
    step: 'Q is the plain concatenation of q<sub>nope</sub> and q<sub>pe</sub> → {{B,S,64,192}}.',
  };
  I.b4 = {
    title: 'Scores Q · K<sup>T</sup>', kind: 'mm', prec: 'bf16',
    what: 'Standard multi-head attention scores with head dim 192, the same scale 0.1447 and the same causal mask as the absorbed path. 192 multiply-adds per query-key pair and head instead of 576.',
    io: { in: [['Q', 'B,S,64,192', 'bf16'], ['K', 'B,L,64,192', 'bf16']], out: [['scores', 'B,S,64,L', 'fp32']] },
    code: { ref: "einsum('bshd,bthd->bsht', q, k_cache) * softmax_scale", hf: 'eager / sdpa / flash attention' },
    step: 'Standard 192-dim attention scores → {{B,S,64,L}}.',
  };
  I.b5 = {
    title: 'Softmax over keys', kind: 'op',
    what: 'Same as the absorbed path: fp32 softmax over L, usually fused into the attention kernel.',
    io: { in: [['scores', 'B,S,64,L', 'fp32']], out: [['P', 'B,S,64,L', 'bf16']] },
    step: 'Softmax over the L keys.',
  };
  I.b6 = {
    title: 'P · V', kind: 'mm', prec: 'bf16',
    what: 'Weighted sum of 128-dim values per head. The output is already in value space, so it goes straight to flatten and W<sub>O</sub>; no W<sub>UV</sub> step is needed.',
    io: { in: [['P', 'B,S,64,L', 'bf16'], ['V', 'B,L,64,128', 'bf16']], out: [['O', 'B,S,64,128', 'bf16']] },
    code: { ref: "einsum('bsht,bthd->bshd', scores, v_cache)", hf: 'attention kernel' },
    step: 'P · V gives the head outputs {{B,S,64,128}}, which join the shared path at flatten.',
  };
  I.plus1 = {
    title: 'Residual add after attention', kind: 'plus', prec: 'bf16',
    what: 'x<sub>mid</sub> = x<sub>in</sub> + attn_out, an elementwise bf16 add. Serving engines usually fuse this add with the next RMSNorm.',
    io: { in: [['x<sub>in</sub>', 'B,S,7168', 'bf16'], ['attn_out', 'B,S,7168', 'bf16']], out: [['x<sub>mid</sub>', 'B,S,7168', 'bf16']] },
    code: { ref: 'x = x + self.attn(self.attn_norm(x), start_pos, freqs_cis, mask)', hf: 'hidden_states = residual + hidden_states' },
    step: 'The attention output is added to the residual stream: x<sub>mid</sub> = x<sub>in</sub> + attn_out.',
  };
  I.n2 = {
    title: 'RMSNorm · post_attention_layernorm', kind: 'op', prec: 'bf16',
    what: 'Pre-FFN RMSNorm, the same form as input_layernorm (ε = 10<sup>−5</sup>), with its own γ.',
    formula: 'h = x<sub>mid</sub> / √(mean(x<sub>mid</sub>²) + ε) ⊙ γ',
    io: { in: [['x<sub>mid</sub>', 'B,S,7168', 'bf16']], out: [['h', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('post_attention_layernorm.weight'), ref: 'ffn_norm.weight', shape: [7168], dt: 'bf16' }],
    code: { ref: 'Block.ffn_norm', hf: 'DeepseekV3DecoderLayer.post_attention_layernorm' },
    step: 'A second RMSNorm prepares the FFN input.',
  };
  // ---- dense FFN
  I.w1 = {
    title: 'W<sub>1</sub> · gate projection', kind: 'gemm', prec: 'fp8',
    what: 'The first of two parallel up-projections, 7168 → 18432. Its output passes through SiLU and gates the other branch.',
    formula: 'a = h · W<sub>1</sub>',
    io: { in: [['h', 'B,S,7168', 'bf16 → fp8 tiles']], out: [['a', 'B,S,18432', 'bf16']] },
    weights: [{ n: 'W<sub>1</sub>', hf: HF('mlp.gate_proj.weight'), ref: 'ffn.w1.weight', shape: [18432, 7168], dt: 'fp8' }],
    code: { ref: 'MLP.w1', hf: 'DeepseekV3MLP.gate_proj' },
    step: 'W<sub>1</sub> (gate) and W<sub>3</sub> (up) both project 7168 → 18432.',
  };
  I.w3 = {
    title: 'W<sub>3</sub> · up projection', kind: 'gemm', prec: 'fp8',
    what: 'The second parallel up-projection, 7168 → 18432, multiplied elementwise with the activated gate. Engines usually fuse W<sub>1</sub> and W<sub>3</sub> into one GEMM with 36,864 outputs.',
    formula: 'b = h · W<sub>3</sub>',
    io: { in: [['h', 'B,S,7168', 'bf16 → fp8 tiles']], out: [['b', 'B,S,18432', 'bf16']] },
    weights: [{ n: 'W<sub>3</sub>', hf: HF('mlp.up_proj.weight'), ref: 'ffn.w3.weight', shape: [18432, 7168], dt: 'fp8' }],
    code: { ref: 'MLP.w3', hf: 'DeepseekV3MLP.up_proj' },
    step: 'W<sub>3</sub> produces the up branch {{B,S,18432}}.',
  };
  I.act = {
    title: 'SwiGLU activation', kind: 'op', prec: 'bf16',
    what: 'SiLU(a) ⊙ b, with SiLU(a) = a · σ(a). Elementwise and memory-bound; engines fuse it with the FP8 quantization of its output for the next GEMM.',
    formula: 'g = a · σ(a) ⊙ b',
    io: { in: [['a', 'B,S,18432', 'bf16'], ['b', 'B,S,18432', 'bf16']], out: [['g', 'B,S,18432', 'bf16']] },
    code: { ref: 'F.silu(self.w1(x)) * self.w3(x)', hf: 'act_fn(gate_proj(x)) * up_proj(x)' },
    step: 'SwiGLU: SiLU(a) ⊙ b.',
  };
  I.w2 = {
    title: 'W<sub>2</sub> · down projection', kind: 'gemm', prec: 'fp8',
    what: 'Projects the 18,432-wide activation back to the model width 7168.',
    formula: 'ffn_out = g · W<sub>2</sub>',
    io: { in: [['g', 'B,S,18432', 'bf16 → fp8 tiles']], out: [['ffn_out', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'W<sub>2</sub>', hf: HF('mlp.down_proj.weight'), ref: 'ffn.w2.weight', shape: [7168, 18432], dt: 'fp8' }],
    code: { ref: 'MLP.w2', hf: 'DeepseekV3MLP.down_proj' },
    step: 'W<sub>2</sub> projects back to 7168.',
  };
  I.plus2 = {
    title: 'Residual add after the FFN', kind: 'plus', prec: 'bf16',
    what: 'x<sub>out</sub> = x<sub>mid</sub> + ffn_out. The sum is the layer output and the next layer’s input.',
    io: { in: [['x<sub>mid</sub>', 'B,S,7168', 'bf16'], ['ffn_out', 'B,S,7168', 'bf16']], out: [['x<sub>out</sub>', 'B,S,7168', 'bf16']] },
    code: { ref: 'x = x + self.ffn(self.ffn_norm(x))', hf: 'hidden_states = residual + hidden_states' },
    step: 'The FFN output is added to the residual stream.',
  };
  I.xout = {
    title: 'x<sub>out</sub> · layer output', kind: 'io',
    what: 'The output of layer i and the input of layer i + 1. After layer 60 it goes to the final RMSNorm and the LM head.',
    io: { out: [['x<sub>out</sub>', 'B,S,7168', 'bf16']] },
    step: 'The layer output {{B,S,7168}} moves on to the next layer.',
  };
  // ---- MoE FFN
  I.v0 = {
    title: 'Flatten tokens', kind: 'op',
    what: '[B, S, 7168] becomes [T, 7168] with T = B·S. From here on, batch and sequence no longer matter: routing is decided per token.',
    io: { in: [['h', 'B,S,7168', 'bf16']], out: [['x', 'T,7168', 'bf16']] },
    step: 'Tokens are flattened to {{T,7168}}; routing is per token.',
  };
  I.R = {
    title: 'Router (gate)', kind: 'route', prec: 'bf16',
    what: 'A linear layer scores each token against all 384 experts. Like DeepSeek-V3, Kimi K2 uses sigmoid affinities and an auxiliary-loss-free balancing bias that only affects which experts are selected. Unlike DeepSeek-V3 there are no expert groups (n_group = topk_group = 1), so any 8 of the 384 experts can win. The output is 8 expert indices and 8 mixing weights per token. The dashed box on the left expands the procedure.',
    formula: 'idx, w = noaux_tc_topk(σ(h · W<sub>g</sub>), e)',
    io: { in: [['x', 'T,7168', 'bf16']], out: [['idx', 'T,8', 'int64'], ['w', 'T,8', 'bf16']] },
    weights: [{ n: 'W<sub>g</sub>', hf: HF('mlp.gate.weight'), ref: 'ffn.gate.weight', shape: [384, 7168], dt: 'bf16' },
      { n: 'e (bias)', hf: HF('mlp.gate.e_score_correction_bias'), ref: 'ffn.gate.bias', shape: [384], dt: 'fp32' }],
    code: { ref: 'Gate.forward with score_func=sigmoid, n_expert_groups=1, n_limited_groups=1, route_scale=2.827', hf: 'MoEGate (topk_method=noaux_tc, n_group=1, topk_group=1)' },
    notes: ['config.json also sets aux_loss_alpha = 0.001 and seq_aux = true: a sequence-level balance loss used in training only. It adds nothing at inference.'],
    links: [['Open the Router lab', 'router']],
    step: 'The router scores each token against 384 experts and picks 8 of them.',
  };
  I.r1 = {
    title: 'Router logits', kind: 'g16', prec: 'fp32',
    what: 'logits = h · W<sub>g</sub> → [T, 384]: one affinity logit per expert. W<sub>g</sub> is stored in bf16 [384, 7168]; modeling_deepseek.py casts both operands to fp32 before the GEMM.',
    io: { in: [['x', 'T,7168', 'bf16 → fp32']], out: [['logits', 'T,384', 'fp32']] },
    code: { ref: 'linear(x, self.weight)', hf: 'F.linear(hidden_states.float(), self.weight.float())' },
    step: '384 logits per token from one small GEMM {{T,384}}.',
  };
  I.r2 = {
    title: 'Sigmoid affinities', kind: 'route',
    what: 's = σ(logits) → [T, 384]. These raw scores are kept aside: the final mixing weights come from s, not from the biased scores.',
    io: { in: [['logits', 'T,384', 'fp32']], out: [['s', 'T,384', 'fp32']] },
    step: 'Sigmoid turns logits into affinities s ∈ (0, 1).',
  };
  I.r3 = {
    title: 'Add the load-balancing bias', kind: 'route',
    what: 's<sub>b</sub> = s + e. The bias e (e_score_correction_bias, one fp32 value per expert) was tuned during training to push tokens away from overloaded experts and toward underloaded ones, the auxiliary-loss-free method introduced with DeepSeek-V3. At inference it is a frozen constant. In layer 1 of the Kimi-K2-Thinking checkpoint it ranges from −0.487 to +0.191.',
    io: { in: [['s', 'T,384', 'fp32']], out: [['s<sub>b</sub>', 'T,384', 'fp32']] },
    weights: [{ n: 'e', hf: HF('mlp.gate.e_score_correction_bias'), ref: 'ffn.gate.bias', shape: [384], dt: 'fp32' }],
    step: 'The frozen bias e is added; it only influences which experts win.',
  };
  I.r5 = {
    title: 'Top-8 selection', kind: 'route',
    what: 'Picks the 8 highest biased scores among all 384 experts → idx [T, 8]. There is no group-limited step: with n_group = topk_group = 1 the group mask in MoEGate keeps the single group of 384. (Kimi’s copy of the code fills masked scores with 0.0 where DeepSeek-V3’s uses −∞; with one group nothing is ever masked, so the difference has no effect.)',
    io: { in: [['s<sub>b</sub>', 'T,384', 'fp32']], out: [['idx', 'T,8', 'int64']] },
    code: { ref: 'indices = torch.topk(scores, topk)[1]', hf: 'MoEGate.forward: torch.topk(tmp_scores, k=self.top_k, sorted=False)' },
    notes: ['DeepSeek-V3 splits its 256 experts into 8 groups of 32 and keeps only the 4 best groups, so each token touches at most 4 nodes. The K2 report lists “expert grouping: yes → no” among the changes.'],
    step: 'The top-8 of all 384 biased scores are chosen → idx {{T,8}}.',
  };
  I.r6 = {
    title: 'Mixing weights', kind: 'route',
    what: 'Gathers the unbiased sigmoid scores of the 8 chosen experts, normalizes them to sum to 1 (norm_topk_prob) and multiplies by routed_scaling_factor = 2.827 (DeepSeek-V3: 2.5). The 8 weights of a token therefore always sum to 2.827.',
    formula: 'w<sub>k</sub> = 2.827 · s<sub>idx k</sub> / (Σ<sub>k′</sub> s<sub>idx k′</sub> + 10<sup>−20</sup>)',
    io: { in: [['s', 'T,384', 'fp32'], ['idx', 'T,8', 'int64']], out: [['w', 'T,8', 'bf16']] },
    step: 'Weights come from the raw scores, normalized and scaled by 2.827.',
  };
  I.D = {
    title: 'Dispatch', kind: 'comm',
    what: 'Groups token rows by expert: expert i receives the n<sub>i</sub> tokens that selected it (Σ n<sub>i</sub> = 8T). On one GPU this is a gather; the reference code loops over experts with torch.where. With expert parallelism each token’s hidden vector travels over NVLink or InfiniBand to the GPUs that host its experts. DeepEP’s all-to-all dispatch sends FP8 activations to halve that traffic.',
    io: { in: [['x', 'T,7168', 'bf16'], ['idx', 'T,8', 'int64']], out: [['x<sub>i</sub> per expert', 'n_i,7168', 'fp8 / bf16']] },
    code: { ref: 'for i in experts: idx, top = torch.where(indices == i)', hf: 'DeepseekV3MoE.moe_infer' },
    notes: ['Bytes below assume FP8 dispatch: 8 copies of 7,168 bytes per token.',
      'Moonshot’s large-scale SGLang example decodes on 96 GPUs with DP-attention, DeepEP low-latency mode and 96 redundant expert copies (EPLB) to even out hot experts.'],
    step: 'Each token is copied to its 8 experts; expert i gets n<sub>i</sub> rows.',
  };
  I.e1 = {
    title: 'Expert gate projection W<sub>1,i</sub>', kind: 'gemm', prec: 'fp8',
    what: 'Gate projection of routed expert i, 7168 → 2048, run on only the n<sub>i</sub> rows routed to it. Costs below add up all 384 experts: 8T rows in total; weight bytes count the expected number of distinct experts the batch touches.',
    formula: 'a = x<sub>i</sub> · W<sub>1,i</sub>',
    io: { in: [['x<sub>i</sub>', 'n_i,7168', 'fp8']], out: [['a', 'n_i,2048', 'bf16']] },
    weights: [{ n: 'W<sub>1,i</sub>', hf: HF('mlp.experts.{j}.gate_proj.weight'), ref: 'ffn.experts[j].w1.weight', shape: [2048, 7168], dt: 'fp8' }],
    code: { ref: 'Expert.w1', hf: 'DeepseekV3MLP (expert) .gate_proj' },
    notes: ['Kimi-K2-Thinking and K2.5 store exactly these routed-expert matrices in INT4: weight_packed I32 [2048, 896] and weight_scale BF16 [2048, 224] for this one.'],
    step: 'Each selected expert runs its own small SwiGLU on n<sub>i</sub> rows.',
  };
  I.e3 = Object.assign({}, I.e1, {
    title: 'Expert up projection W<sub>3,i</sub>', formula: 'b = x<sub>i</sub> · W<sub>3,i</sub>',
    io: { in: [['x<sub>i</sub>', 'n_i,7168', 'fp8']], out: [['b', 'n_i,2048', 'bf16']] },
    weights: [{ n: 'W<sub>3,i</sub>', hf: HF('mlp.experts.{j}.up_proj.weight'), ref: 'ffn.experts[j].w3.weight', shape: [2048, 7168], dt: 'fp8' }],
    code: { ref: 'Expert.w3', hf: 'up_proj' }, step: 'Gate and up projections of the expert {{n_i,2048}}.',
  });
  I.eact = {
    title: 'Expert SwiGLU', kind: 'op', prec: 'bf16',
    what: 'SiLU(a) ⊙ b on each expert’s rows, 2,048 wide.',
    io: { in: [['a, b', 'n_i,2048', 'bf16']], out: [['g', 'n_i,2048', 'bf16']] },
    step: 'SwiGLU inside the expert.',
  };
  I.e2 = Object.assign({}, I.e1, {
    title: 'Expert down projection W<sub>2,i</sub>', formula: 'E<sub>i</sub>(x<sub>i</sub>) = g · W<sub>2,i</sub>',
    what: 'Down projection of routed expert i, 2048 → 7168. Costs add up all experts, as for W<sub>1,i</sub>.',
    io: { in: [['g', 'n_i,2048', 'bf16 → fp8 tiles']], out: [['E<sub>i</sub>(x<sub>i</sub>)', 'n_i,7168', 'bf16']] },
    weights: [{ n: 'W<sub>2,i</sub>', hf: HF('mlp.experts.{j}.down_proj.weight'), ref: 'ffn.experts[j].w2.weight', shape: [7168, 2048], dt: 'fp8' }],
    notes: ['In the INT4 checkpoints: weight_packed I32 [7168, 256] and weight_scale BF16 [7168, 64].'],
    code: { ref: 'Expert.w2', hf: 'down_proj' }, step: 'The expert projects back to 7168.',
  });
  I.C = {
    title: 'Combine', kind: 'comm',
    what: 'Scales each expert output by its routing weight and sums the 8 contributions of each token back in token order. With expert parallelism this is the return all-to-all (DeepEP combine, in bf16).',
    formula: 'y[t] = Σ<sub>k=1..8</sub> w[t, k] · E<sub>idx[t, k]</sub>(x<sub>t</sub>)',
    io: { in: [['E<sub>i</sub>(x<sub>i</sub>)', 'n_i,7168', 'bf16'], ['w', 'T,8', 'bf16']], out: [['y', 'T,7168', 'bf16']] },
    code: { ref: 'y[idx] += expert(x[idx]) * weights[idx, top, None]', hf: 'DeepseekV3MoE.moe_infer: expert outputs × topk_weight, summed over the 8 slots' },
    step: 'Expert outputs are weighted and summed back per token → y {{T,7168}}.',
  };
  I.s1 = {
    title: 'Shared expert gate projection', kind: 'gemm', prec: 'fp8',
    what: 'The shared expert has the same shape as a routed one. Every token goes through it with weight 1, which lets it hold common knowledge while the routed experts specialize.',
    io: { in: [['x', 'T,7168', 'bf16 → fp8 tiles']], out: [['a', 'T,2048', 'bf16']] },
    weights: [{ n: 'W<sub>1,s</sub>', hf: HF('mlp.shared_experts.gate_proj.weight'), ref: 'ffn.shared_experts.w1.weight', shape: [2048, 7168], dt: 'fp8' }],
    code: { ref: 'MoE.shared_experts (MLP)', hf: 'DeepseekV3MoE.shared_experts' },
    notes: ['In Kimi-K2-Thinking the shared experts stay BF16; only the routed experts are INT4.'],
    step: 'In parallel, every token runs through the shared expert.',
  };
  I.s3 = Object.assign({}, I.s1, { title: 'Shared expert up projection', io: { in: [['x', 'T,7168', 'bf16 → fp8 tiles']], out: [['b', 'T,2048', 'bf16']] },
    weights: [{ n: 'W<sub>3,s</sub>', hf: HF('mlp.shared_experts.up_proj.weight'), ref: 'ffn.shared_experts.w3.weight', shape: [2048, 7168], dt: 'fp8' }], step: 'Shared expert: gate and up projections {{T,2048}}.' });
  I.sact = { title: 'Shared expert SwiGLU', kind: 'op', prec: 'bf16', what: 'SiLU(a) ⊙ b, 2,048 wide.', io: { in: [['a, b', 'T,2048', 'bf16']], out: [['g', 'T,2048', 'bf16']] }, step: 'Shared expert SwiGLU.' };
  I.s2 = Object.assign({}, I.s1, { title: 'Shared expert down projection', what: 'Projects the shared expert back to 7168. Its output z is added to the routed output without any weight.',
    io: { in: [['g', 'T,2048', 'bf16 → fp8 tiles']], out: [['z', 'T,7168', 'bf16']] },
    weights: [{ n: 'W<sub>2,s</sub>', hf: HF('mlp.shared_experts.down_proj.weight'), ref: 'ffn.shared_experts.w2.weight', shape: [7168, 2048], dt: 'fp8' }], step: 'The shared expert output z {{T,7168}}.' });
  I.F = {
    title: 'Routed + shared', kind: 'op', prec: 'bf16',
    what: 'ffn_out = y + z, reshaped back to [B, S, 7168]. The shared output is not scaled.',
    io: { in: [['y', 'T,7168', 'bf16'], ['z', 'T,7168', 'bf16']], out: [['ffn_out', 'B,S,7168', 'bf16']] },
    code: { ref: 'return (y + z).view(shape)', hf: 'y = y + self.shared_experts(identity)' },
    step: 'Routed and shared outputs are added → ffn_out {{B,S,7168}}.',
  };
  // ---- overview
  I.tok = {
    title: 'Token ids', kind: 'io',
    what: 'B sequences of S token ids from Kimi K2’s tiktoken BPE vocabulary: 163,584 base tokens plus 256 reserved special tokens = 163,840 entries. Prefill feeds the whole prompt (S = prompt length). Each decode step feeds one new token per sequence (S = 1).',
    io: { out: [['tokens', 'B,S', 'int64']] },
    notes: ['Special ids: [BOS] 163584, [EOS] 163585, &lt;|im_end|&gt; 163586 (the end-of-turn token generation stops on), &lt;|im_user|&gt; 163587, &lt;|im_assistant|&gt; 163588, [PAD] 163839.',
      'DeepSeek-V3’s vocabulary has 129,280 entries, so K2’s embedding and LM head are each 27% larger.'],
    step: 'Token ids {{B,S}} enter the model.',
  };
  I.emb = {
    title: 'Embedding', kind: 'g16', prec: 'bf16',
    what: 'A lookup table [163840 × 7168] in bf16: each id selects one row. No FLOPs, only a gather of T rows of 14.3 kB. It is not tied to the LM head (tie_word_embeddings = false).',
    io: { in: [['tokens', 'B,S', 'int64']], out: [['x<sub>0</sub>', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'E', hf: 'model.embed_tokens.weight', ref: 'embed.weight', shape: [163840, 7168], dt: 'bf16', lookup: true }],
    code: { ref: 'ParallelEmbedding', hf: 'DeepseekV3Model.embed_tokens' },
    notes: ['In Kimi-K2.5 the rows at &lt;|media_pad|&gt; positions (id 163605) are overwritten with vision tokens from the MoonViT-3D encoder before layer 0.'],
    step: 'Each id picks its 7168-dim embedding row → {{B,S,7168}}.',
  };
  I.stack_dense = {
    title: 'Dense Transformer layer × 1', kind: 'stack',
    what: 'Layer 0 only: MLA followed by a dense SwiGLU FFN of width 18,432, ' + pm(P.denseLayer) + ' parameters. DeepSeek-V3 has three such layers; Kimi K2 keeps one (first_k_dense_replace = 1). The layer writes S new rows to its own KV cache and reads L rows. Double-click the block (or use the Dense layer tab) to see every operation.',
    io: { in: [['x<sub>0</sub>', 'B,S,7168', 'bf16']], out: [['x<sub>1</sub>', 'B,S,7168', 'bf16']] },
    links: [['Open the dense layer', 'dense']], multiplier: 'layer 0',
    step: 'One dense layer (layer 0): MLA + a dense SwiGLU FFN. It appends S rows to its KV cache.',
  };
  I.stack_moe = {
    title: 'MoE Transformer layers × 60', kind: 'stack',
    what: 'Layers 1–60: MLA followed by the DeepSeekMoE FFN with 384 routed experts (8 chosen per token) and 1 shared expert. ' + pm(P.moeLayer) + ' parameters each, of which ' + pm(P.moeLayerActive) + ' are used per token. Double-click to open.',
    io: { in: [['x<sub>1</sub>', 'B,S,7168', 'bf16']], out: [['h<sub>60</sub>', 'B,S,7168', 'bf16']] },
    links: [['Open the MoE layer', 'moe']], multiplier: 'all 60 layers',
    step: '60 MoE layers (1–60): MLA + routed experts. 99.7% of the model’s weights live here.',
  };
  I.kvbank = {
    title: 'KV cache across all layers', kind: 'mem',
    what: 'Each of the 61 layers keeps its own kv_cache and pe_cache. This is the only state carried from one decode step to the next. At 70.3 kB per token it is about 1/36 of what full multi-head K/V for the same 64 heads would need: 9.2 GB for a 128K-token sequence and 18.4 GB at the full 256K context, in bf16.',
    io: { out: [['per layer', 'B,Lmax,576', 'bf16']] },
    notes: ['Identical to DeepSeek-V3’s cache per token. Halving the heads saves attention FLOPs and weights, not cache.'],
    cache: c => c.B * c.L * C.cacheBytesTok,
    step: 'Every layer appends its new rows to the KV cache.',
  };
  I.fn = {
    title: 'Final RMSNorm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm with its own γ on the output of layer 60, before the LM head.',
    io: { in: [['h<sub>60</sub>', 'B,S,7168', 'bf16']], out: [['h', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'γ', hf: 'model.norm.weight', ref: 'norm.weight', shape: [7168], dt: 'bf16' }],
    step: 'Final RMSNorm.',
  };
  I.last = {
    title: 'Keep the last position', kind: 'op',
    what: 'Logits are needed only for the last position of each sequence. A prefill therefore yields one next-token distribution per sequence, just like a decode step.',
    io: { in: [['h', 'B,S,7168', 'bf16']], out: [['h', 'B,7168', 'bf16']] },
    code: { ref: 'h = self.norm(h)[:, -1]', hf: 'logits_to_keep / slicing in generate' },
    step: 'Only the last position is needed to predict the next token → {{B,7168}}.',
  };
  I.head = {
    title: 'LM head', kind: 'g16', prec: 'bf16',
    what: 'Projects the final hidden state onto the vocabulary. It is separate from the embedding (tie_word_embeddings = false) and, at 2.35 GB in bf16, the largest single matrix in the model. No logit soft-cap follows it.',
    formula: 'logits = h · W<sub>head</sub>',
    io: { in: [['h', 'B,7168', 'bf16']], out: [['logits', 'B,163840', 'fp32']] },
    weights: [{ n: 'W<sub>head</sub>', hf: 'lm_head.weight', ref: 'head.weight', shape: [163840, 7168], dt: 'bf16' }],
    code: { ref: 'ColumnParallelLinear(dim, vocab_size)', hf: 'DeepseekV3ForCausalLM.lm_head' },
    step: 'The LM head scores all 163,840 tokens → logits {{B,163840}}.',
  };
  I.sample = {
    title: 'Sampling', kind: 'route',
    what: 'logits → softmax with a temperature → optional top-p or top-k filtering → one token id per sequence. Greedy decoding takes the argmax instead. Generation stops at &lt;|im_end|&gt; (id 163586).',
    io: { in: [['logits', 'B,163840', 'fp32']], out: [['token', 'B', 'int64']] },
    code: { ref: 'sample(logits, temperature) in generate.py', hf: 'GenerationMixin' },
    step: 'One token is sampled per sequence.',
  };
  I.next = {
    title: 'Next token', kind: 'io',
    what: 'The new token is appended to each sequence. The next decode step feeds it back in with start_pos advanced, and every layer appends one row to its KV cache. Kimi K2 ships no Multi-Token Prediction layer, so there is no built-in draft model for speculative decoding.',
    io: { out: [['token', 'B', 'int64']] },
    step: 'The new token {{B}} is ready.',
  };
  // ---- checkpoint variants
  I.v0905 = {
    title: 'Kimi-K2-Instruct-0905 (drawn on this page)', kind: 'var',
    what: 'The September 2025 update of the instruct model, and the checkpoint every diagram on this page depicts. Its weight layout matches the original Instruct release: FP8 e4m3 matrices with one fp32 scale per 128 × 128 block; bf16 embedding, LM head, norms and router weights; fp32 router biases. The config raises the context to 256K (max_position_embeddings 262,144, YaRN factor 64), sets rms_norm_eps to 1e-5 and so the softmax scale to 0.144680.',
    notes: ['62 safetensors shards, 1,029,173,265,504 bytes (index total_size). Hugging Face repo created 2025-09-03.',
      'generation_config.json still says max_length 131,072; config.json and the README say 256K. Probably a stale file.',
      'Deployment guide: the smallest unit is 16 × H200 (TP16, or data parallel + expert parallel with DeepEP / DeepGEMM). The FP8 weights alone (1.03 TB) fill 7.3 of the 141 GB GPUs.'],
    links: [['FP8 vs INT4: open the K2 vs V3 lab', 'design']],
    step: 'The checkpoint shown on this page: Kimi-K2-Instruct-0905, FP8, 256K context.',
  };
  I.vinst = {
    title: 'Kimi-K2-Instruct and Kimi-K2-Base (July 2025)', kind: 'var',
    what: 'The first release. Base and Instruct have byte-identical config.json files and the same FP8 format and shapes as 0905. Three config values differ: context 128K (max_position_embeddings 131,072 = 4,096 × YaRN factor 32), rms_norm_eps 1e-6, and therefore softmax scale 192<sup>−½</sup> · (0.1 · ln 32 + 1)² = 0.130861 instead of 0.144680.',
    notes: ['YaRN β_fast = β_slow = 1 as in 0905: pairs 0–19 keep their frequency, pairs 20–31 are divided by 32.',
      'Deployment guide: 16 GPUs (H200 or H20), TP16 or DP16 + EP.',
      'Each layer stores an unused rotary_emb.inv_freq buffer (bf16 [56]); loaders ignore it. These 3,416 values are the only difference between the Hugging Face parameter count and the 1,026,408,232,448 computed here.',
      'Hugging Face repos created 2025-07-03 (Base) and 2025-07-11 (Instruct).'],
    step: 'The original Kimi-K2-Instruct and K2-Base: same shapes, 128K context, ε = 1e-6.',
  };
  I.vthink = {
    title: 'Kimi-K2-Thinking (November 2025)', kind: 'var',
    what: 'A reasoning model with the same architecture and config as 0905 (256K, YaRN ×64, ε 1e-5). Moonshot applied quantization-aware training during post-training and released the routed experts in INT4: weight-only, symmetric, one bf16 scale per group of 32 input values (W4A16, compressed-tensors pack-quantized). Only the 384 × 60 × 3 = 69,120 routed-expert matrices are INT4. Attention, the shared experts, the dense layer-0 FFN, the embedding and the LM head are bf16, not FP8. The checkpoint is 594 GB, small enough for one 8 × H200 node.',
    notes: ['Per matrix: weight_packed I32 [out, in/8] holds eight 4-bit values per int32, stored as q + 8; weight_scale BF16 [out, in/32]. Dequantize: W[o, i] = (((packed[o, ⌊i/8⌋] >> 4·(i mod 8)) & 0xF) − 8) × scale[o, ⌊i/32⌋].',
      '4.5 bits per routed weight including scales: 24.8 MB per expert against 44.1 MB in FP8.',
      'README: about 2× generation speed in low-latency mode, with all benchmarks reported at INT4. It does not name the baseline, hardware or batch size.',
      'Deployment: 8 × H200 at TP8 for 256K context.'],
    links: [['Compare FP8 and INT4 in the K2 vs V3 lab', 'design']],
    step: 'Kimi-K2-Thinking: same model shapes, routed experts in INT4, everything else bf16: 594 GB.',
  };
  I.vk25 = {
    title: 'Kimi-K2.5 and Kimi-K2.6 (2026)', kind: 'var',
    what: 'Multimodal versions. The language model is K2-Thinking’s (INT4 routed experts, bf16 elsewhere, the same 61-layer stack) with a MoonViT-3D vision encoder in front. Images and video frames are cut into 14 × 14 patches, encoded by a 27-layer ViT (width 1152, 16 heads, 2D RoPE inside), merged 2 × 2 in space and over up to 4 frames in time, and projected 4608 → 4608 → 7168. The resulting rows replace the embeddings at &lt;|media_pad|&gt; token positions (id 163605) before layer 0.',
    notes: ['Vision encoder 416,866,032 parameters (README: 400M, initialized from SigLIP-SO-400M) + projector 54,277,888. Total with the language model: 1,026,879,376,368.',
      'Config differences from Thinking: rope_scaling.beta_fast = 32, which gives a blended YaRN ramp between pairs 8 and 20 instead of the hard 19 / 20 step; tensor names prefixed with language_model.',
      'K2.5 was continually pre-trained from a near-final Kimi K2 checkpoint on about 15T mixed vision-text tokens, then extended from 32,768 to 262,144 positions with YaRN (K2.5 report, arXiv 2602.02276).',
      'Kimi-K2.6 (April 2026) has the same parameter totals; its config differs from K2.5 only in eos_token_id. Its tensor headers were not checked here.',
      'Deployment: 8 × H200 at TP8; vLLM runs the ViT data-parallel (--mm-encoder-tp-mode data).'],
    step: 'Kimi-K2.5 and K2.6 put a vision encoder in front of the same language model.',
  };
  I.vdiff = {
    title: 'What Kimi K2 changes from DeepSeek-V3', kind: 'var',
    what: 'Kimi K2 keeps DeepSeek-V3’s architecture class (DeepseekV3ForCausalLM; model_type is kimi_k2 only so engines can tell the two apart) and changes its hyper-parameters: 64 attention heads instead of 128, 384 routed experts instead of 256 (sparsity 48 instead of 32), no group-limited routing (n_group 1 instead of 8), one dense layer instead of three, no Multi-Token Prediction module, a 163,840-token tiktoken vocabulary instead of 129,280, RoPE base 50,000 instead of 10,000, and routed_scaling_factor 2.827 instead of 2.5. Everything else is identical: d = 7168, 61 layers, the MLA ranks and head dims, the expert width 2,048, 8 + 1 experts per token, and the KV cache of 576 values per token per layer.',
    notes: ['Total parameters +53% (1.026T vs 671B), activated −12.5% (32.9B vs 37.6B, both counting embedding and head).',
      'The tech report explains the head count and the sparsity; the K2 vs V3 lab plots both trade-offs.',
      'Training used MuonClip: Muon with QK-Clip (τ = 100), which rescales the per-head query and key weights after an optimizer step whenever a head’s max logit exceeds τ. It changes stored weights only; the inference forward pass is plain MLA.'],
    links: [['Open the K2 vs V3 lab', 'design']],
    step: 'Compared with DeepSeek-V3: half the heads, 1.5× the experts, no groups, one dense layer, no MTP.',
  };

  // ---- groups and notes
  I.g_var = {
    title: 'Kimi K2 checkpoints', kind: 'group',
    what: 'Five public checkpoint families share this architecture and every shape drawn on this page; they differ in context length, a few config values and the weight format. The diagrams show Kimi-K2-Instruct-0905 (FP8). None of them contains a Multi-Token Prediction layer (num_nextn_predict_layers = 0, and the weight index has layers 0–60 only).',
    notes: ['modeling_deepseek.py is byte-identical across K2-Instruct, Instruct-0905 and Thinking; K2.5 changes only KV-cache API details.'],
  };
  I.g_attn = {
    title: 'Multi-head Latent Attention (MLA)', kind: 'group',
    what: 'MLA compresses keys and values into one 512-dim latent per token plus a 64-dim RoPE key, so the KV cache holds 576 values per token per layer instead of 20,480 for ordinary multi-head attention with these 64 heads. Queries go through a 1536-dim latent as well. In decode the key and value up-projections are absorbed into the query and output side, so attention runs directly on the compressed cache.',
    notes: ['64 heads; per head: 128 content dims + 64 RoPE dims for Q·K, 128 dims for V.', '101.1M parameters per layer, the same in all 61 layers (DeepSeek-V3: 187.1M with 128 heads).', 'Kernel choice: use the Attention kernel switch in the toolbar to compare the absorbed path with variant B.'],
    links: [['64 vs 128 heads: open the K2 vs V3 lab', 'design']],
  };
  I.g_varB = Object.assign({}, I.b1, {
    title: 'Variant B · materialised K/V', kind: 'group', prec: undefined, weights: undefined, io: undefined, formula: undefined, links: undefined,
    what: 'Instead of absorbing, expand the latent into per-head keys and values and run standard multi-head attention with head dims 192 (Q·K) and 128 (V). This costs fewer FLOPs per query-key pair (320 instead of 1,088 multiply-adds per head) but every key must be expanded once (512 × 16,384 multiply-adds). It pays off when many queries share the same keys, as in prefill, and loses in decode where S = 1.',
  });
  I.g_ffn = {
    title: 'Dense FFN (SwiGLU)', kind: 'group',
    what: 'Only layer 0 has a dense FFN (first_k_dense_replace = 1; DeepSeek-V3 keeps 3 dense layers). The other 60 use the MoE FFN. The hidden width 18,432 = 9 × 2,048 equals the combined width of the 8 routed + 1 shared experts a token uses in an MoE layer, so both layer types do the same FFN work per token: 792.7M FLOPs.',
    notes: ['396.4M parameters: three matrices of 7168 × 18432.', 'In Kimi-K2-Thinking this FFN is stored in bf16 (its quantization config excludes it from INT4).'],
  };
  I.g_moe = {
    title: 'MoE FFN (DeepSeekMoE)', kind: 'group',
    what: 'Layers 1–60. 384 fine-grained routed experts, each a SwiGLU FFN of width 2,048, plus 1 shared expert that every token uses. A sigmoid router picks 8 routed experts per token, so each token runs 9 small FFNs drawn from a pool of 17.0B parameters while touching only 399M of them. Sparsity, total over active routed experts, is 384 / 8 = 48 (DeepSeek-V3: 32).',
    notes: ['16.96B parameters per layer: 384 × 44.0M routed + 44.0M shared + 2.8M router.', 'Routed experts hold 1.015T parameters, 98.9% of the model.', 'Expert parallelism spreads experts over GPUs; dispatch and combine are all-to-all exchanges.'],
    links: [['Open the Router lab', 'router'], ['Sparsity 48 vs 32: open the K2 vs V3 lab', 'design']],
  };
  I.g_router = Object.assign({}, I.R, { title: 'Router detail · noaux_tc', kind: 'group', io: undefined, weights: undefined, formula: undefined, notes: undefined,
    what: 'The five steps of Kimi K2’s routing (topk_method = noaux_tc, scoring_func = sigmoid, n_group = topk_group = 1, routed_scaling_factor = 2.827). DeepSeek-V3 has a sixth step between the bias and the top-8, which keeps only 4 of 8 expert groups; K2 has no expert groups. The bias steers selection, the raw scores set the weights.' });
  I.g_exp = {
    title: 'Routed expert i', kind: 'group',
    what: 'One of 384 SwiGLU FFNs with identical shapes (44.0M parameters each). An expert only processes the rows routed to it, so its GEMMs have n<sub>i</sub> rows: 8T / 384 on average and zero for unused experts. Engines run all experts in one grouped GEMM (DeepGEMM grouped kernels).',
    notes: ['With 1.5× as many experts as DeepSeek-V3 and the same 8 per token, each expert gets 1.5× fewer rows at the same batch size, so a batch has to be 1.5× larger before the expert GEMMs stop being limited by weight bandwidth.'],
  };
  I.g_shared = {
    title: 'Shared expert', kind: 'group',
    what: 'A 9th expert with the same shapes that every token goes through with weight 1. DeepSeek’s own V3 deployment treats it as a routed expert that is always selected, so each token is dispatched to 9 experts; the shapes match in K2, so the same trick applies (inferred, not documented for K2).',
  };

  // =====================================================================================
  // Walkthroughs
  // =====================================================================================
  function steps(view, variant) {
    if (view === 'overview') {
      return [['tok'], ['emb'], ['stack_dense'], ['stack_moe'], ['fn'], ['last'], ['head'], ['sample'], ['next'],
        ['v0905'], ['vinst'], ['vthink'], ['vk25'], ['vdiff'],
        { ids: ['tok'], loop: true }];
    }
    const att = [['xin'], ['n1'], ['wdq'], ['qn'], ['wuq'], ['qsp'], ['qrope']];
    if (variant !== 'materialised') att.push(['absorb']);
    att.push(['wdkv'], ['kvsp'], ['kvn'], ['krope'], ['kvc'], ['pec']);
    if (variant === 'materialised') att.push(['b1'], ['b2'], ['b3'], ['b4'], ['b5'], ['b6']);
    else att.push(['sc'], ['scale'], ['smax'], ['opr'], ['ov']);
    att.push(['flat'], ['wo'], ['plus1'], ['n2']);
    const ffn = view === 'dense'
      ? [['w1', 'w3'], ['act'], ['w2'], ['plus2'], ['xout']]
      : [['v0'], ['R'], ['r1'], ['r2'], ['r3'], ['r5'], ['r6'], ['D'], ['e1', 'e3'], ['eact'], ['e2'], ['C'],
         ['s1', 's3'], ['sact'], ['s2'], ['F'], ['plus2'], ['xout']];
    return att.concat(ffn);
  }

  const headline = { overview: 'Kimi K2 at a glance', dense: 'Dense layer (layer 0)', moe: 'MoE layer (layers 1–60)' };
  const intro = {
    overview: 'Kimi K2 is a 61-layer decoder-only Transformer with 1.03T parameters, of which about 32.9B are used for each token (Moonshot quotes 1.04T and 32.6B). It reuses the DeepSeek-V3 architecture with different settings: 64 attention heads instead of 128, 384 routed experts without expert groups instead of 256 in 8 groups, one dense layer instead of three, and no Multi-Token Prediction module. Layer 0 has a dense SwiGLU FFN and layers 1–60 a Mixture-of-Experts FFN. The diagrams show the Kimi-K2-Instruct-0905 FP8 checkpoint (256K context); the dashed box on the right lists the other K2 checkpoints. Click a block for its description, shapes and cost; double-click a layer stack to open it.',
    dense: 'One dense Transformer layer. In Kimi K2 only layer 0 is dense. Pre-norm residual structure: x = x + MLA(RMSNorm(x)), then x = x + FFN(RMSNorm(x)). Every arrow carries its tensor shape; switch Shapes to Numbers to see the sizes for the current batch and context.',
    moe: 'One MoE Transformer layer, used for layers 1–60. The attention half is identical to the dense layer; the FFN is DeepSeekMoE with a sigmoid router without expert groups, 384 routed experts (8 per token) and 1 shared expert.',
  };
  function tiles(v, c) {
    if (v === 'overview') {
      return [[pm(P.total), 'parameters (Moonshot quotes 1.04T)'], [pm(P.active), 'used per token, incl. embedding (quoted 32.6B)'],
        ['61', 'layers: 1 dense + 60 MoE'], [F.si(C.cacheBytesTok, 'B'), 'KV cache per token']];
    }
    const lc = layerCost(v, c);
    return [[pm(v === 'dense' ? P.denseLayer : P.moeLayer), 'parameters per layer'],
      [pm(v === 'dense' ? P.denseLayer : P.moeLayerActive), 'used per token'],
      [F.si(lc.flops, 'FLOP'), 'this layer, current settings'], [F.si(lc.w, 'B'), 'weights read this step']];
  }
  function counter(id, t) {
    if (id === 'stack_dense') return 'layer 0';
    if (id === 'stack_moe') return 'layer ' + (1 + Math.round(59 * t));
    return '';
  }

  window.KK2_GRAPH = { views, info: I, cost: COST, steps, intro, headline, tiles, counter, multiplier, layerCost, layerOps, attnCost };
})();
