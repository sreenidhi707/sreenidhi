/* DeepSeek-V3 inference explorer: diagram views (nodes, edges, groups), block descriptions, costs, walkthroughs.
   Coordinates are canvas pixels; node x/y are top-left corners. Labels may contain {{shape}} templates. */
(function () {
  'use strict';
  const M = window.DSV3, C = M.C, P = M.P, K = M.cost, F = M.fmt;

  const lbl = (t, ...m) => '<div class="t">' + t + '</div>' + m.map(x => '<div class="m">' + x + '</div>').join('');
  const N = (id, cx, y, w, h, cat, label, o) => Object.assign({ id, x: cx - w / 2, y, w, h, cat, label }, o || {});
  const NX = (id, x, y, w, h, cat, label, o) => Object.assign({ id, x, y, w, h, cat, label }, o || {});
  const G = (id, x, y, w, h, title, o) => Object.assign({ id, x, y, w, h, title, group: true }, o || {});
  const E = (from, to, label, o) => Object.assign({ from, to, label: label || '' }, o || {});
  const pm = x => F.si(x, '', 3).trim();

  // =====================================================================================
  // Layer views (dense and MoE share the residual skeleton and the MLA block)
  // =====================================================================================
  function attentionPart() {
    const nodes = [
      N('xin', 825, 96, 560, 34, 'io', 'x<sub>in</sub> {{B,S,7168}} bf16 · residual stream entering layer i'),
      N('dot1', 825, 148, 10, 10, 'dot', ''),
      N('n1', 825, 172, 380, 48, 'op', lbl('RMSNorm · attn_norm', 'γ [7168] · ε = 1e-6')),
      // query path
      N('wdq', 510, 300, 330, 70, 'gemm', lbl('W<sub>DQ</sub> · query down-projection', 'W [1536 × 7168] FP8', '11.0M params')),
      N('qn', 510, 405, 310, 46, 'op', lbl('RMSNorm · q_norm', 'γ [1536]')),
      N('wuq', 510, 485, 330, 70, 'gemm', lbl('W<sub>UQ</sub> · query up-projection', 'W [24576 × 1536] FP8', '37.7M params')),
      N('qsp', 510, 590, 300, 40, 'op', lbl('view [B, S, 128, 192] → split 128 | 64')),
      N('qrope', 370, 670, 250, 58, 'op', lbl('RoPE (YaRN) on q<sub>pe</sub>', '32 rotation pairs per head')),
      N('absorb', 650, 660, 260, 78, 'g16', lbl('absorb W<sub>UK</sub>: q′ = q<sub>nope</sub> · W<sub>UK</sub>', 'W<sub>UK</sub> [128 × 128 × 512] bf16', 'einsum bshd,hdc→bshc'), { v: 'abs' }),
      // key/value path
      N('wdkv', 1105, 300, 340, 70, 'gemm', lbl('W<sub>DKV</sub> ∥ W<sub>KR</sub> · joint KV down-projection', 'W [576 × 7168] FP8', '4.1M params')),
      N('kvsp', 1105, 405, 200, 40, 'op', lbl('split 512 | 64')),
      N('krope', 960, 485, 250, 48, 'op', lbl('RoPE (YaRN) on k<sub>pe</sub>', 'one key shared by all heads')),
      N('kvn', 1250, 485, 250, 48, 'op', lbl('RMSNorm · kv_norm', 'γ [512]')),
      N('pec', 960, 565, 250, 78, 'mem', lbl('pe_cache · RoPE keys', '{{B,Lmax,64}} bf16', 'write rows [start, start+S)')),
      N('kvc', 1250, 565, 250, 78, 'mem', lbl('kv_cache · latent', '{{B,Lmax,512}} bf16', 'write rows [start, start+S)')),
      // absorbed attention core
      NX('sc', 260, 790, 1140, 62, 'mm', lbl('scores = q′ · kv_cache<sup>T</sup> + q<sub>pe</sub> · pe_cache<sup>T</sup>',
        '{{B,S,128,512}} · {{B,L,512}}<sup>T</sup> + {{B,S,128,64}} · {{B,L,64}}<sup>T</sup> → {{B,S,128,L}}'), { v: 'abs' }),
      N('scale', 825, 890, 660, 46, 'op', lbl('× softmax_scale 0.1352 = 192<sup>−½</sup> · mscale² &nbsp;+&nbsp; causal mask (prefill)'), { v: 'abs' }),
      N('smax', 825, 970, 330, 40, 'op', lbl('softmax over L (fp32) → P'), { v: 'abs' }),
      N('opr', 825, 1045, 460, 58, 'mm', lbl('o′ = P · kv_cache', '{{B,S,128,L}} · {{B,L,512}} → {{B,S,128,512}}'), { v: 'abs' }),
      N('ov', 825, 1135, 460, 70, 'g16', lbl('o = o′ · W<sub>UV</sub>', 'W<sub>UV</sub> [128 × 128 × 512] bf16', 'einsum bshc,hdc→bshd'), { v: 'abs' }),
      N('flat', 825, 1235, 300, 40, 'op', lbl('flatten heads → {{B,S,16384}}')),
      N('wo', 825, 1310, 340, 70, 'gemm', lbl('W<sub>O</sub> · output projection', 'W [7168 × 16384] FP8', '117.4M params')),
      // variant B: materialised K/V
      N('b1', 1675, 335, 390, 88, 'gemm', lbl('W<sub>UKV</sub> · expand latents to K, V', 'W [32768 × 512] FP8 · 16.8M params', '{{B,L,512}} → {{B,L,128,256}}'), { v: 'mat' }),
      N('b2', 1675, 443, 390, 66, 'op', lbl('K = [K<sub>nope</sub> ; k<sub>pe</sub>] &nbsp;·&nbsp; V', 'K {{B,L,128,192}} · V {{B,L,128,128}}'), { v: 'mat' }),
      N('b3', 1675, 529, 390, 46, 'op', lbl('Q = [q<sub>nope</sub> ; q<sub>pe</sub>] → {{B,S,128,192}}'), { v: 'mat' }),
      N('b4', 1675, 595, 390, 58, 'mm', lbl('scores = Q · K<sup>T</sup> × scale + mask', '→ {{B,S,128,L}}'), { v: 'mat' }),
      N('b5', 1675, 673, 390, 40, 'op', lbl('softmax over L → P'), { v: 'mat' }),
      N('b6', 1675, 733, 390, 58, 'mm', lbl('O = P · V', '{{B,S,128,L}} · {{B,L,128,128}} → {{B,S,128,128}}'), { v: 'mat' }),
      NX('bnote', 1480, 800, 390, 44, 'note', 'Standard multi-head attention kernel with head dims 192 (Q·K) and 128 (V), e.g. FlashAttention in vLLM / SGLang prefill.', { v: 'mat' }),
      // residual
      N('plus1', 825, 1465, 36, 36, 'plus', '+'),
      N('dot2', 825, 1545, 10, 10, 'dot', ''),
      N('n2', 825, 1575, 380, 48, 'op', lbl('RMSNorm · ffn_norm', 'γ [7168] · ε = 1e-6')),
    ];
    const groups = [
      G('g_attn', 200, 250, 1720, 1170, 'Multi-head Latent Attention (MLA) · 128 heads · cache = 512-dim latent + 64-dim RoPE key'),
      G('g_varB', 1465, 295, 420, 560, 'Variant B · materialised K/V (prefill)', { dashed: true, v: 'mat' }),
    ];
    const edges = [
      E('xin', 'dot1', '', { noArrow: true }),
      E('dot1', 'n1'),
      E('n1', 'wdq', 'h {{B,S,7168}}', { pts: [[825, 236], [510, 236]], lp: [655, 236] }),
      E('n1', 'wdkv', 'h {{B,S,7168}}', { pts: [[825, 236], [1105, 236]], lp: [990, 236] }),
      E('wdq', 'qn', 'c<sub>Q</sub> {{B,S,1536}}'),
      E('qn', 'wuq', '{{B,S,1536}}'),
      E('wuq', 'qsp', 'q {{B,S,24576}}'),
      E('qsp', 'qrope', 'q<sub>pe</sub> {{B,S,128,64}}', { fa: 370 }),
      E('qsp', 'absorb', 'q<sub>nope</sub> {{B,S,128,128}}', { fa: 650 }),
      E('wdkv', 'kvsp', '{{B,S,576}}'),
      E('kvsp', 'kvn', 'c<sub>KV</sub> {{B,S,512}}', { f: [0.85, 1], lp: [1312, 463] }),
      E('kvsp', 'krope', 'k<sub>pe</sub> {{B,S,64}}', { f: [0.15, 1], lp: [905, 463] }),
      E('kvn', 'kvc', 'write {{B,S,512}}'),
      E('krope', 'pec', 'write {{B,S,64}}'),
      E('qrope', 'sc', 'q<sub>pe</sub> {{B,S,128,64}}', { ta: 370 }),
      E('absorb', 'sc', 'q′ {{B,S,128,512}}', { ta: 650 }),
      E('pec', 'sc', 'read {{B,L,64}}', { ta: 960 }),
      E('kvc', 'sc', 'read {{B,L,512}}', { ta: 1250 }),
      E('sc', 'scale', '{{B,S,128,L}}', { fa: 825 }),
      E('scale', 'smax', '{{B,S,128,L}}'),
      E('smax', 'opr', 'P {{B,S,128,L}}'),
      E('opr', 'ov', 'o′ {{B,S,128,512}}'),
      E('ov', 'flat', 'o {{B,S,128,128}}'),
      E('flat', 'wo', '{{B,S,16384}}'),
      E('kvc', 'opr', 'read kv_cache {{B,L,512}}', { f: [1, 0.705], t: [1, 0.5], pts: [[1415, 620], [1415, 1074]], lp: [1235, 1074] }),
      E('kvc', 'b1', 'kv_cache {{B,L,512}}', { cls: 'dash', f: [1, 0.19], t: [0, 0.5], pts: [[1440, 580], [1440, 379]], lp: [1440, 470] }),
      E('b1', 'b2'), E('b2', 'b3'), E('b3', 'b4'), E('b4', 'b5'), E('b5', 'b6'),
      E('b6', 'flat', 'O {{B,S,128,128}}', { cls: 'dash', f: [0, 0.5], t: [1, 0.5], pts: [[1440, 762], [1440, 1255]], lp: [1200, 1255] }),
      E('wo', 'plus1', 'attn_out {{B,S,7168}}', { lp: [825, 1442] }),
      E('dot1', 'plus1', 'residual x<sub>in</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, 153], [90, 1483]], lp: [90, 820] }),
      E('plus1', 'dot2', 'x<sub>mid</sub> {{B,S,7168}}', { noArrow: true, lp: [918, 1523] }),
      E('dot2', 'n2'),
    ];
    return { nodes, groups, edges };
  }

  function densePart() {
    const nodes = [
      N('w1', 605, 1710, 340, 70, 'gemm', lbl('W<sub>1</sub> · gate projection', 'W [18432 × 7168] FP8', '132.1M params')),
      N('w3', 1045, 1710, 340, 70, 'gemm', lbl('W<sub>3</sub> · up projection', 'W [18432 × 7168] FP8', '132.1M params')),
      N('act', 825, 1830, 330, 46, 'op', lbl('SiLU(a) ⊙ b', 'SwiGLU, elementwise')),
      N('w2', 825, 1930, 340, 70, 'gemm', lbl('W<sub>2</sub> · down projection', 'W [7168 × 18432] FP8', '132.1M params')),
      N('plus2', 825, 2075, 36, 36, 'plus', '+'),
      N('xout', 825, 2150, 560, 34, 'io', 'x<sub>out</sub> {{B,S,7168}} bf16 · to layer i+1'),
    ];
    const groups = [G('g_ffn', 200, 1660, 1720, 370, 'Dense FFN · SwiGLU · d<sub>ff</sub> = 18,432 · layers 0–2 only')];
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

  function moePart() {
    const nodes = [
      N('v0', 1080, 1705, 300, 36, 'op', lbl('view → {{T,7168}}, T = B·S')),
      N('R', 1080, 1772, 480, 88, 'route', lbl('Router (gate) · sigmoid + bias → top-8', 'W<sub>g</sub> [256 × 7168] bf16 · bias e [256] fp32', '→ idx {{T,8}} · weights w {{T,8}}')),
      N('D', 1080, 1905, 480, 58, 'comm', lbl('Dispatch tokens to their experts', 'x<sub>i</sub> {{n_i,7168}} for expert i · Σ n<sub>i</sub> = 8T')),
      N('e1', 960, 2050, 220, 70, 'gemm', lbl('W<sub>1,i</sub> · gate', '[2048 × 7168] FP8', '14.7M params')),
      N('e3', 1200, 2050, 220, 70, 'gemm', lbl('W<sub>3,i</sub> · up', '[2048 × 7168] FP8', '14.7M params')),
      N('eact', 1080, 2165, 240, 46, 'op', lbl('SiLU(a) ⊙ b')),
      N('e2', 1080, 2255, 300, 70, 'gemm', lbl('W<sub>2,i</sub> · down', '[7168 × 2048] FP8', '14.7M params')),
      NX('enote1', 850, 2335, 215, 46, 'note', 'n<sub>i</sub> ≈ 8T / 256 rows on average; an expert with no tokens is skipped.'),
      NX('enote2', 1095, 2335, 215, 46, 'note', '44.0M params per expert; engines run all experts as one grouped GEMM.'),
      N('C', 1080, 2435, 480, 58, 'comm', lbl('Combine: y[t] = Σ<sub>k</sub> w[t,k] · E<sub>idx[t,k]</sub>(x<sub>t</sub>)', 'weighted scatter-add → {{T,7168}}')),
      N('F', 1080, 2540, 360, 46, 'op', lbl('ffn_out = y + z → {{B,S,7168}}')),
      // router detail
      N('r1', 485, 1815, 470, 46, 'g16', lbl('logits = h · W<sub>g</sub><sup>T</sup> → {{T,256}}')),
      N('r2', 485, 1881, 470, 46, 'route', lbl('s = sigmoid(logits) → {{T,256}}')),
      N('r3', 485, 1947, 470, 58, 'route', lbl('s<sub>b</sub> = s + e &nbsp;(bias changes selection only)', 'e_score_correction_bias [256] fp32')),
      N('r4', 485, 2025, 470, 66, 'route', lbl('8 groups × 32: group score = Σ top-2 of s<sub>b</sub>', 'keep the top-4 groups, mask the other 128 experts')),
      N('r5', 485, 2111, 470, 46, 'route', lbl('top-8 of the masked s<sub>b</sub> → idx {{T,8}}')),
      N('r6', 485, 2177, 470, 66, 'route', lbl('w = s[idx] / Σ s[idx] × 2.5', 'unbiased scores · weights sum to 2.5 → {{T,8}}')),
      NX('rnote', 250, 2257, 470, 76, 'note', 'The bias e only decides which experts are picked; the mixing weights come from the raw sigmoid scores. The Router lab tab runs this procedure step by step.'),
      // shared expert
      N('s1', 1565, 1820, 190, 70, 'gemm', lbl('W<sub>1,s</sub> · gate', '[2048 × 7168] FP8')),
      N('s3', 1775, 1820, 190, 70, 'gemm', lbl('W<sub>3,s</sub> · up', '[2048 × 7168] FP8')),
      N('sact', 1670, 1935, 240, 46, 'op', lbl('SiLU(a) ⊙ b')),
      N('s2', 1670, 2025, 300, 70, 'gemm', lbl('W<sub>2,s</sub> · down', '[7168 × 2048] FP8')),
      NX('snote', 1475, 2105, 390, 40, 'note', 'Every token, weight 1 · 44.0M params.'),
      N('plus2', 825, 2690, 36, 36, 'plus', '+'),
      N('xout', 825, 2765, 560, 34, 'io', 'x<sub>out</sub> {{B,S,7168}} bf16 · to layer i+1'),
    ];
    const groups = [
      G('g_moe', 200, 1660, 1720, 985, 'MoE FFN · DeepSeekMoE · 256 routed experts (top-8) + 1 shared expert · layers 3–60'),
      G('g_router', 230, 1772, 510, 575, 'Router detail · noaux_tc', { dashed: true }),
      G('g_exp', 840, 2005, 480, 380, 'Routed expert i (one of 256)', { dashed: true }),
      G('g_shared', 1460, 1772, 420, 380, 'Shared expert (always on)', { dashed: true }),
    ];
    const edges = [
      E('n2', 'v0', 'h {{B,S,7168}}', { pts: [[825, 1640], [1080, 1640]], lp: [955, 1640] }),
      E('v0', 'R', '{{T,7168}}'),
      E('R', 'D', 'idx {{T,8}}'),
      E('v0', 'D', 'x {{T,7168}}', { f: [1, 0.5], t: [1, 0.5], pts: [[1370, 1723], [1370, 1934]], lp: [1370, 1880] }),
      E('R', 'C', 'w {{T,8}}', { f: [0, 0.8], t: [0, 0.5], pts: [[790, 1842], [790, 2464]], lp: [790, 2150] }),
      E('R', 'g_router', '', { cls: 'dash', f: [0, 0.3], t: [1, 26.4 / 575] }),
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
      E('r1', 'r2'), E('r2', 'r3'), E('r3', 'r4'), E('r4', 'r5'), E('r5', 'r6'),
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
      N('tok', 420, 40, 420, 40, 'io', 'token ids {{B,S}} · vocabulary 129,280'),
      N('emb', 420, 110, 420, 70, 'g16', lbl('Embedding lookup', 'E [129280 × 7168] bf16', '926.7M params')),
      N('stack_dense', 420, 230, 420, 96, 'stack', lbl('Dense Transformer layer × 3 <span class="ctr"></span>', 'layers 0–2 · MLA + SwiGLU FFN (18,432)', '583.5M params each · double-click to open')),
      N('stack_moe', 420, 380, 420, 96, 'stack', lbl('MoE Transformer layer × 58 <span class="ctr"></span>', 'layers 3–60 · MLA + 256 routed (top-8) + 1 shared expert', '11.51B params each · 585M used per token · double-click to open')),
      N('fn', 420, 530, 420, 46, 'op', lbl('Final RMSNorm · norm', 'γ [7168]')),
      N('last', 420, 610, 420, 50, 'op', lbl('keep the last position', '{{B,S,7168}} → {{B,7168}}')),
      N('head', 420, 700, 420, 70, 'g16', lbl('LM head', 'W [129280 × 7168] bf16 · not tied to the embedding', '926.7M params')),
      N('sample', 420, 820, 420, 56, 'route', lbl('softmax(logits / temperature) → sample', 'greedy · top-p · top-k')),
      N('next', 420, 930, 420, 40, 'io', 'next token id {{B}}'),
      N('kvbank', 860, 230, 300, 246, 'mem', kvLabel),
      // MTP
      N('m_tok', 1400, 200, 200, 36, 'io', 'token t+1'),
      N('m_emb', 1400, 260, 200, 60, 'g16', lbl('Embedding (shared)', 'E [129280 × 7168]')),
      N('m_enorm', 1400, 350, 200, 46, 'op', lbl('RMSNorm · enorm')),
      N('m_hnorm', 1180, 350, 200, 46, 'op', lbl('RMSNorm · hnorm')),
      N('m_cat', 1290, 430, 280, 40, 'op', lbl('concat → {{B,S,14336}}')),
      N('m_proj', 1290, 500, 300, 66, 'g16', lbl('eh_proj', 'W [7168 × 14336] bf16', '102.8M params')),
      N('m_block', 1290, 600, 300, 80, 'stack', lbl('MLA + MoE block', 'same shapes as layers 3–60', '11.5B params · own KV cache')),
      N('m_norm', 1290, 715, 300, 46, 'op', lbl('RMSNorm · shared_head.norm')),
      N('m_head', 1290, 795, 300, 66, 'g16', lbl('Output head', 'same shape as the LM head', '[129280 × 7168]')),
      N('m_out', 1290, 900, 300, 40, 'io', 'draft logits for token t+2 {{B,129280}}'),
    ];
    const groups = [G('g_mtp', 1060, 150, 460, 820, 'Multi-Token Prediction (optional)', { dashed: true })];
    const edges = [
      E('tok', 'emb', '{{B,S}}'),
      E('emb', 'stack_dense', 'x<sub>0</sub> {{B,S,7168}}'),
      E('stack_dense', 'stack_moe', '{{B,S,7168}}'),
      E('stack_moe', 'fn', 'h<sub>60</sub> {{B,S,7168}}'),
      E('fn', 'last', '{{B,S,7168}}'),
      E('last', 'head', '{{B,7168}}'),
      E('head', 'sample', 'logits {{B,129280}}'),
      E('sample', 'next'),
      E('next', 'tok', 'decode loop · start_pos += S', { cls: 'loop', f: [0, 0.5], t: [0, 0.5], pts: [[150, 950], [150, 60]], lp: [150, 505] }),
      E('stack_dense', 'kvbank', '×3', { cls: 'dash bi', f: [1, 0.5], t: [0, 48 / 246], lp: [670, 266] }),
      E('stack_moe', 'kvbank', '×58', { cls: 'dash bi', f: [1, 0.5], t: [0, 198 / 246], lp: [670, 416] }),
      E('fn', 'm_hnorm', 'h (main model)', { cls: 'dash', f: [1, 0.5], pts: [[1035, 553], [1035, 330], [1180, 330]], lp: [1035, 460] }),
      E('m_tok', 'm_emb'), E('m_emb', 'm_enorm'),
      E('m_enorm', 'm_cat', '', { ta: 1360 }),
      E('m_hnorm', 'm_cat', '', { ta: 1220 }),
      E('m_cat', 'm_proj', '{{B,S,14336}}'),
      E('m_proj', 'm_block', '{{B,S,7168}}'),
      E('m_block', 'm_norm'), E('m_norm', 'm_head'), E('m_head', 'm_out'),
    ];
    return { nodes, groups, edges };
  }

  const views = {
    overview: Object.assign(overviewPart(), { W: 1560, H: 1000, title: 'Model overview' }),
    dense: Object.assign(merge(attentionPart(), densePart()), { W: 1960, H: 2210, title: 'Dense layer (layers 0–2)' }),
    moe: Object.assign(merge(attentionPart(), moePart()), { W: 1960, H: 2830, title: 'MoE layer (layers 3–60)' }),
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
    R: c => { const g = K.gemm(c.T, C.d, C.experts, 'bf16'); g.flops += 12 * c.T * C.experts; return g; },
    r1: c => K.gemm(c.T, C.d, C.experts, 'bf16'),
    r2: c => ({ flops: 4 * c.T * C.experts, w: 0, a: 0 }),
    r3: c => ({ flops: c.T * C.experts, w: 4 * C.experts, a: 0 }),
    r4: c => ({ flops: 3 * c.T * C.experts, w: 0, a: 0 }),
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
  const LAYER_OPS = {
    common: ['n1', 'wdq', 'qn', 'wuq', 'qrope', 'wdkv', 'kvn', 'krope', 'kvc', 'pec'],
    abs: ['absorb', 'sc', 'scale', 'smax', 'opr', 'ov'],
    mat: ['b1', 'b2', 'b3', 'b4', 'b5', 'b6'],
    tail: ['wo', 'plus1', 'n2'],
    dense: ['w1', 'w3', 'act', 'w2', 'plus2'],
    moe: ['R', 'D', 'e1', 'e3', 'eact', 'e2', 'C', 's1', 's3', 'sact', 's2', 'F', 'plus2'],
  };
  function layerOps(kind, variant) {
    return LAYER_OPS.common.concat(variant === 'materialised' ? LAYER_OPS.mat : LAYER_OPS.abs, LAYER_OPS.tail, LAYER_OPS[kind]);
  }
  function layerCost(kind, c) { return K.sum(layerOps(kind, c.variant).map(id => COST[id](c))); }
  function attnCost(c) { return K.sum(layerOps('dense', c.variant).slice(0, -5).map(id => COST[id](c))); }
  Object.assign(COST, {
    stack_dense: c => K.scale(layerCost('dense', c), C.denseLayers),
    stack_moe: c => K.scale(layerCost('moe', c), C.moeLayers),
    tok: () => K.zero(), next: () => K.zero(), last: () => K.zero(), kvbank: () => K.zero(), m_tok: () => K.zero(), m_out: () => K.zero(),
    emb: c => ({ flops: 0, w: 2 * c.T * C.d, a: 2 * c.T * C.d }),
    fn: c => K.norm(c.T, C.d),
    head: c => K.gemm(c.B, C.d, C.vocab, 'bf16'),
    sample: c => K.elt(c.B, C.vocab, 5, 1),
    m_emb: c => ({ flops: 0, w: 2 * c.T * C.d, a: 2 * c.T * C.d }),
    m_enorm: c => K.norm(c.T, C.d), m_hnorm: c => K.norm(c.T, C.d), m_norm: c => K.norm(c.T, C.d),
    m_cat: c => ({ flops: 0, w: 0, a: 8 * c.T * C.d }),
    m_proj: c => K.gemm(c.T, 2 * C.d, C.d, 'bf16'),
    m_block: c => layerCost('moe', c),
    m_head: c => K.gemm(c.B, C.d, C.vocab, 'bf16'),
  });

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
      'Prefill: S = prompt length; serving engines split long prompts into chunks (chunked prefill).'],
    step: 'Hidden states {{B,S,7168}} enter the layer. A copy goes around the attention block on the residual path.',
  };
  I.n1 = {
    title: 'RMSNorm · attn_norm', kind: 'op', prec: 'bf16',
    what: 'Pre-attention RMSNorm. Each token vector is divided by its root-mean-square and multiplied by a learned per-channel gain γ. There is no mean subtraction and no bias. Kernels accumulate in fp32 and write bf16.',
    formula: 'h = x / √(mean(x²) + ε) ⊙ γ, &nbsp;ε = 10<sup>−6</sup>',
    io: { in: [['x', 'B,S,7168', 'bf16']], out: [['h', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('input_layernorm.weight'), ref: 'attn_norm.weight', shape: [7168], dt: 'bf16' }],
    code: { ref: 'Block.attn_norm (RMSNorm)', hf: 'DeepseekV3DecoderLayer.input_layernorm' },
    step: 'RMSNorm rescales each token vector; MLA reads the normalized copy h.',
  };
  I.wdq = {
    title: 'W<sub>DQ</sub> · query down-projection', kind: 'gemm', prec: 'fp8',
    what: 'First half of the low-rank query path. One FP8 GEMM compresses each token from 7168 to a 1536-dim query latent c<sub>Q</sub>. Queries are never cached, so this saves parameters and activation memory rather than KV cache: 11.0M + 37.7M = 48.8M parameters instead of 176M for a full-rank query projection.',
    formula: 'c<sub>Q</sub> = h · W<sub>DQ</sub><sup>T</sup>',
    io: { in: [['h', 'B,S,7168', 'bf16 → fp8 tiles']], out: [['c<sub>Q</sub>', 'B,S,1536', 'bf16']] },
    weights: [{ n: 'W<sub>DQ</sub>', hf: HF('self_attn.q_a_proj.weight'), ref: 'attn.wq_a.weight', shape: [1536, 7168], dt: 'fp8' }],
    code: { ref: 'MLA.wq_a (Linear)', hf: 'DeepseekV3Attention.q_a_proj' },
    step: 'W<sub>DQ</sub> compresses each token to a 1536-dim query latent c<sub>Q</sub> {{B,S,1536}}.',
  };
  I.qn = {
    title: 'RMSNorm · q_norm', kind: 'op', prec: 'bf16',
    what: 'RMSNorm on the 1536-dim query latent before the up-projection. MLA normalizes both latents (c<sub>Q</sub> and c<sub>KV</sub>), which keeps their scale stable whatever the input.',
    formula: 'ĉ<sub>Q</sub> = RMSNorm(c<sub>Q</sub>) with γ ∈ ℝ<sup>1536</sup>',
    io: { in: [['c<sub>Q</sub>', 'B,S,1536', 'bf16']], out: [['ĉ<sub>Q</sub>', 'B,S,1536', 'bf16']] },
    weights: [{ n: 'γ', hf: HF('self_attn.q_a_layernorm.weight'), ref: 'attn.q_norm.weight', shape: [1536], dt: 'bf16' }],
    code: { ref: 'MLA.q_norm', hf: 'DeepseekV3Attention.q_a_layernorm' },
    step: 'The query latent is RMS-normalized.',
  };
  I.wuq = {
    title: 'W<sub>UQ</sub> · query up-projection', kind: 'gemm', prec: 'fp8',
    what: 'Expands the query latent to all 128 heads at once: 128 × 192 = 24,576 outputs per token. Each head gets a 128-dim content part q<sub>nope</sub> that carries no position information and a 64-dim positional part q<sub>pe</sub> that RoPE will rotate.',
    formula: 'q = ĉ<sub>Q</sub> · W<sub>UQ</sub><sup>T</sup> → view [B, S, 128, 192]',
    io: { in: [['ĉ<sub>Q</sub>', 'B,S,1536', 'bf16']], out: [['q', 'B,S,24576', 'bf16']] },
    weights: [{ n: 'W<sub>UQ</sub>', hf: HF('self_attn.q_b_proj.weight'), ref: 'attn.wq_b.weight', shape: [24576, 1536], dt: 'fp8' }],
    code: { ref: 'MLA.wq_b', hf: 'DeepseekV3Attention.q_b_proj' },
    step: 'W<sub>UQ</sub> expands the latent to 128 heads × 192 dims = {{B,S,24576}}.',
  };
  I.qsp = {
    title: 'View and split the query', kind: 'op',
    what: 'A free reshape: [B, S, 24576] becomes [B, S, 128, 192] and the last dimension splits into q<sub>nope</sub> (first 128 dims) and q<sub>pe</sub> (last 64 dims). No data moves.',
    io: { in: [['q', 'B,S,24576', 'bf16']], out: [['q<sub>nope</sub>', 'B,S,128,128', 'bf16'], ['q<sub>pe</sub>', 'B,S,128,64', 'bf16']] },
    code: { ref: 'torch.split(q, [qk_nope_head_dim, qk_rope_head_dim], dim=-1)', hf: 'torch.split in DeepseekV3Attention.forward' },
    step: 'The query splits into a content part q<sub>nope</sub> {{B,S,128,128}} and a positional part q<sub>pe</sub> {{B,S,128,64}}.',
  };
  I.qrope = {
    title: 'RoPE on q<sub>pe</sub> (YaRN-scaled)', kind: 'op', prec: 'bf16',
    what: 'Rotary position embedding on the 64 positional dims of every head. The 64 values form 32 pairs, and pair j is rotated by the angle p·θ′<sub>j</sub>, where p is the absolute position of the token (start_pos … start_pos+S−1). The base is θ = 10,000. YaRN divides the slowest frequencies by 40, so a model pre-trained with 4K positions works up to 163,840.',
    formula: '(q<sub>2j</sub>, q<sub>2j+1</sub>) ← R(p · θ′<sub>j</sub>) · (q<sub>2j</sub>, q<sub>2j+1</sub>), &nbsp;j = 0 … 31',
    io: { in: [['q<sub>pe</sub>', 'B,S,128,64', 'bf16']], out: [['q<sub>pe</sub> rotated', 'B,S,128,64', 'bf16']] },
    code: { ref: 'apply_rotary_emb(q_pe, freqs_cis) with freqs from precompute_freqs_cis', hf: 'apply_rotary_pos_emb with DeepseekV3YarnRotaryEmbedding' },
    notes: ['Decoupled RoPE: position lives in a separate 64-dim channel. A rotation applied to the latent would sit between W<sub>UQ</sub> and W<sub>UK</sub> and make it impossible to absorb W<sub>UK</sub> into the query.',
      'The reference code rotates consecutive pairs (view_as_complex). HF transformers reorders the interleaved pairs at runtime to its rotate-half layout.',
      'The Attention lab tab animates all 32 frequencies and shows which ones YaRN rescales.'],
    links: [['Open the RoPE / YaRN animation', 'attention']],
    step: 'RoPE rotates the 32 pairs of q<sub>pe</sub> by angles that depend on each token’s position.',
  };
  I.absorb = {
    title: 'Absorb W<sub>UK</sub> into the query', kind: 'g16', prec: 'bf16',
    what: 'The content key of head h would be k<sup>(h)</sup> = W<sub>UK</sub><sup>(h)</sup> c<sub>KV</sub>. Instead of expanding every cached latent into 128 keys, MLA moves W<sub>UK</sub> to the query side: q<sub>nope</sub> · k = (q<sub>nope</sub> · W<sub>UK</sub><sup>(h)</sup>) · c<sub>KV</sub>. Each head’s 128-dim content query becomes a 512-dim query in latent space, so attention runs directly on the 512-dim latent cache.',
    formula: "q′ = einsum('bshd,hdc→bshc', q<sub>nope</sub>, W<sub>UK</sub>)",
    io: { in: [['q<sub>nope</sub>', 'B,S,128,128', 'bf16']], out: [['q′', 'B,S,128,512', 'bf16']] },
    weights: [{ n: 'W<sub>UK</sub>', hf: HF('self_attn.kv_b_proj.weight') + ' (rows 0–127 of each head)', ref: 'wkv_b[:, :128]', shape: [128, 128, 512], dt: 'bf16', note: 'dequantized from FP8' }],
    code: { ref: "torch.einsum('bshd,hdc->bshc', q_nope, wkv_b[:, :qk_nope_head_dim])", hf: 'not used: HF transformers materialises K/V (variant B)' },
    notes: ['W<sub>UK</sub> and W<sub>UV</sub> are two halves of one checkpoint tensor, kv_b_proj [32768 × 512]. Viewed as [128 heads, 256, 512], rows 0–127 of each head are W<sub>UK</sub> and rows 128–255 are W<sub>UV</sub>.',
      'The reference code dequantizes kv_b_proj to bf16 with weight_dequant on every forward call. Serving engines prepare the absorbed weights once at load time.',
      'Each head has its own matrix, so this is a batched matmul: 128 GEMMs of [T × 128] · [128 × 512].'],
    step: 'Weight absorption: q<sub>nope</sub> is multiplied by W<sub>UK</sub>, giving a 512-dim latent-space query q′ {{B,S,128,512}} per head.',
  };
  I.wdkv = {
    title: 'W<sub>DKV</sub> ∥ W<sub>KR</sub> · joint KV down-projection', kind: 'gemm', prec: 'fp8',
    what: 'One FP8 GEMM produces 576 values per token: the 512-dim KV latent c<sub>KV</sub>, shared by the keys and values of all 128 heads, and a 64-dim RoPE key k<sub>pe</sub>, one key shared by all heads in multi-query style (hence the HF name kv_a_proj_with_mqa). These 576 values are everything MLA keeps per token.',
    formula: '[c<sub>KV</sub> ; k<sub>pe</sub>] = h · [W<sub>DKV</sub> ; W<sub>KR</sub>]<sup>T</sup>',
    io: { in: [['h', 'B,S,7168', 'bf16 → fp8 tiles']], out: [['[c<sub>KV</sub> ; k<sub>pe</sub>]', 'B,S,576', 'bf16']] },
    weights: [{ n: '[W<sub>DKV</sub> ; W<sub>KR</sub>]', hf: HF('self_attn.kv_a_proj_with_mqa.weight'), ref: 'attn.wkv_a.weight', shape: [576, 7168], dt: 'fp8' }],
    code: { ref: 'MLA.wkv_a', hf: 'DeepseekV3Attention.kv_a_proj_with_mqa' },
    notes: ['576 / 128 = 4.5, so the fifth row-block of scales covers only 64 rows.'],
    step: 'W<sub>DKV</sub> ∥ W<sub>KR</sub> produce the 512-dim latent and the 64-dim RoPE key in one GEMM: {{B,S,576}}.',
  };
  I.kvsp = {
    title: 'Split latent | RoPE key', kind: 'op',
    what: 'Splits the 576 outputs into the KV latent c<sub>KV</sub> (512) and the positional key k<sub>pe</sub> (64). A view, no data movement.',
    io: { in: [['kv', 'B,S,576', 'bf16']], out: [['c<sub>KV</sub>', 'B,S,512', 'bf16'], ['k<sub>pe</sub>', 'B,S,64', 'bf16']] },
    step: 'The output splits into c<sub>KV</sub> {{B,S,512}} and k<sub>pe</sub> {{B,S,64}}.',
  };
  I.kvn = {
    title: 'RMSNorm · kv_norm', kind: 'op', prec: 'bf16',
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
    code: { ref: "register_buffer('kv_cache', zeros(max_batch_size, max_seq_len, kv_lora_rank))", hf: 'not used: HF caches expanded K/V' },
    notes: ['Together with pe_cache: 576 values = 1,152 B per token per layer, 70.3 kB per token for all 61 layers.',
      'The reference code allocates [max_batch_size, max_seq_len, 512] per layer. Serving engines use paged blocks instead; FlashMLA uses pages of 64 tokens.',
      'The same rows serve as keys (scores) and as values (P · kv_cache).'],
    cache: c => 2 * c.B * c.L * C.kvRank,
    step: 'The new latent rows are appended to kv_cache: the only per-token K/V state for 128 heads.',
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
    what: 'Two batched matmuls whose results are added: content scores in latent space (q′ · c<sub>KV</sub>, 512-dim dot products) and positional scores (q<sub>pe</sub> · k<sub>pe</sub>, 64-dim). Together they are one 576-dim dot product between [q′ ; q<sub>pe</sub>] and the cached [c<sub>KV</sub> ; k<sub>pe</sub>]. All 128 heads read the same cache rows, so the cache streams through once per step and is reused 128 times. In effect this is multi-query attention with 128 query heads, a 576-dim key and a 512-dim value.',
    formula: 'scores<sub>b,s,h,t</sub> = q′<sub>b,s,h</sub> · c<sub>KV&nbsp;b,t</sub> + q<sub>pe&nbsp;b,s,h</sub> · k<sub>pe&nbsp;b,t</sub>',
    io: { in: [['q′', 'B,S,128,512', 'bf16'], ['q<sub>pe</sub>', 'B,S,128,64', 'bf16'], ['kv_cache', 'B,L,512', 'bf16'], ['pe_cache', 'B,L,64', 'bf16']], out: [['scores', 'B,S,128,L', 'fp32']] },
    code: { ref: "einsum('bshc,btc->bsht', q_nope, kv_cache) + einsum('bshr,btr->bsht', q_pe, pe_cache)", hf: 'not used' },
    notes: ['FlashMLA implements this form for decode: head dim 576 for Q·K and 512 for V.',
      'The reference code materializes the [B, S, 128, L] scores tensor. Fused kernels keep scores on chip and use an online softmax.',
      'Prefill costs here count only the unmasked causal triangle, as block-skipping kernels do.'],
    step: 'Scores: every head compares its 576-dim query with all L cached rows → {{B,S,128,L}}.',
  };
  I.scale = {
    title: 'Scale and causal mask', kind: 'op',
    what: 'Scores are multiplied by softmax_scale = 192<sup>−½</sup> · mscale² ≈ 0.1352. The 192 is the per-head query/key dimension before absorption (128 + 64). mscale = 0.1 · ln(40) + 1 ≈ 1.369 is YaRN’s attention-temperature correction for the 40× context extension. In prefill, keys after the query position get −∞. A decode query is the newest token and may see all L keys, so decode needs no mask.',
    formula: 'scores ← scores × ' + C.softmaxScale.toFixed(4) + ' + mask',
    io: { in: [['scores', 'B,S,128,L', 'fp32']], out: [['scores', 'B,S,128,L', 'fp32']] },
    code: { ref: 'softmax_scale = qk_head_dim**-0.5 * mscale * mscale; mask = triu(-inf) when seqlen > 1', hf: 'DeepseekV3Attention.softmax_scale' },
    step: 'Scores are scaled by 0.1352 and, in prefill, causally masked.',
  };
  I.smax = {
    title: 'Softmax over keys', kind: 'op',
    what: 'Normalizes each query-head row over the L keys. The reference code computes it in fp32 and casts back to bf16. Fused kernels compute it online with a running max and sum, so the full probability matrix P never exists in memory.',
    formula: 'P<sub>b,s,h,t</sub> = exp(scores<sub>t</sub> − max) / Σ<sub>t′</sub> exp(scores<sub>t′</sub> − max)',
    io: { in: [['scores', 'B,S,128,L', 'fp32']], out: [['P', 'B,S,128,L', 'bf16']] },
    step: 'Softmax turns each row of scores into attention probabilities P.',
  };
  I.opr = {
    title: 'P · kv_cache → latent output', kind: 'mm', prec: 'bf16',
    what: 'The values are the same latent rows as the keys: each head’s output is a probability-weighted sum of 512-dim latent vectors. The cache is read a second time (in a fused kernel it is the same pass over the cache).',
    formula: "o′ = einsum('bsht,btc→bshc', P, kv_cache)",
    io: { in: [['P', 'B,S,128,L', 'bf16'], ['kv_cache', 'B,L,512', 'bf16']], out: [['o′', 'B,S,128,512', 'bf16']] },
    code: { ref: "torch.einsum('bsht,btc->bshc', scores, kv_cache)", hf: 'not used' },
    step: 'Each head averages the 512-dim latent rows with its probabilities → o′ {{B,S,128,512}}.',
  };
  I.ov = {
    title: 'Up-project with W<sub>UV</sub>', kind: 'g16', prec: 'bf16',
    what: 'Maps each head’s 512-dim latent output to its 128-dim value space with that head’s slice of W<sub>UV</sub>. This is the value half of kv_b_proj, applied once per query after attention instead of once per cached token.',
    formula: "o = einsum('bshc,hdc→bshd', o′, W<sub>UV</sub>)",
    io: { in: [['o′', 'B,S,128,512', 'bf16']], out: [['o', 'B,S,128,128', 'bf16']] },
    weights: [{ n: 'W<sub>UV</sub>', hf: HF('self_attn.kv_b_proj.weight') + ' (rows 128–255 of each head)', ref: 'wkv_b[:, -128:]', shape: [128, 128, 512], dt: 'bf16', note: 'dequantized from FP8' }],
    code: { ref: "torch.einsum('bshc,hdc->bshd', x, wkv_b[:, -v_head_dim:])", hf: 'not used' },
    step: 'W<sub>UV</sub> maps each head back to 128 value dims → {{B,S,128,128}}.',
  };
  I.flat = {
    title: 'Flatten heads', kind: 'op',
    what: '[B, S, 128, 128] becomes [B, S, 16384]. A free reshape that lines the heads up for the output projection.',
    io: { in: [['o', 'B,S,128,128', 'bf16']], out: [['o', 'B,S,16384', 'bf16']] },
    step: 'The 128 head outputs are concatenated → {{B,S,16384}}.',
  };
  I.wo = {
    title: 'W<sub>O</sub> · output projection', kind: 'gemm', prec: 'fp8',
    what: 'Mixes the 128 head outputs back into the 7168-dim residual space. At 117.4M parameters it is the largest matrix in MLA: 63% of the block’s weights.',
    formula: 'attn_out = o · W<sub>O</sub><sup>T</sup>',
    io: { in: [['o', 'B,S,16384', 'bf16 → fp8 tiles']], out: [['attn_out', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'W<sub>O</sub>', hf: HF('self_attn.o_proj.weight'), ref: 'attn.wo.weight', shape: [7168, 16384], dt: 'fp8' }],
    code: { ref: 'MLA.wo (RowParallelLinear)', hf: 'DeepseekV3Attention.o_proj' },
    step: 'W<sub>O</sub> projects the heads back to the model width → {{B,S,7168}}.',
  };
  // ---- variant B
  I.b1 = {
    title: 'W<sub>UKV</sub> · expand latents to K and V', kind: 'gemm', prec: 'fp8',
    what: 'Applies the full kv_b_proj to latent rows: 512 → 128 × 256 = 32,768 values per key, viewed as [128 heads, 256] and split into a 128-dim K<sub>nope</sub> and a 128-dim V per head. Here it runs over all L keys, as serving engines do for prefill.',
    formula: '[K<sub>nope</sub> ; V] = ĉ<sub>KV</sub> · W<sub>UKV</sub><sup>T</sup>',
    io: { in: [['kv_cache', 'B,L,512', 'bf16']], out: [['kv', 'B,L,128,256', 'bf16']] },
    weights: [{ n: 'W<sub>UKV</sub>', hf: HF('self_attn.kv_b_proj.weight'), ref: 'attn.wkv_b.weight', shape: [32768, 512], dt: 'fp8' }],
    code: { ref: "attn_impl='naive': kv = self.wkv_b(self.kv_norm(kv)) on the new tokens", hf: 'DeepseekV3Attention.kv_b_proj' },
    notes: ['The reference naive mode and HF transformers run this on the S new tokens only and cache the expanded K [B, L<sub>max</sub>, 128, 192] and V [B, L<sub>max</sub>, 128, 128]: 40,960 values per token per layer, 71× the latent cache.',
      'vLLM and SGLang keep the latent cache in both phases and expand cached latents on the fly when they run this path for prefill.'],
    step: 'Variant B: W<sub>UKV</sub> expands every cached latent to per-head K<sub>nope</sub> and V {{B,L,128,256}}.',
  };
  I.b2 = {
    title: 'Assemble K and V', kind: 'op',
    what: 'Splits the expansion into K<sub>nope</sub> [B, L, 128, 128] and V [B, L, 128, 128], then appends the shared rotated k<sub>pe</sub> to every head: K = [K<sub>nope</sub> ; broadcast(k<sub>pe</sub>)].',
    io: { in: [['kv', 'B,L,128,256', 'bf16'], ['pe_cache', 'B,L,64', 'bf16']], out: [['K', 'B,L,128,192', 'bf16'], ['V', 'B,L,128,128', 'bf16']] },
    step: 'K gets the shared RoPE key appended → K {{B,L,128,192}}, V {{B,L,128,128}}.',
  };
  I.b3 = {
    title: 'Assemble Q', kind: 'op',
    what: 'Q = [q<sub>nope</sub> ; q<sub>pe</sub>] per head → [B, S, 128, 192]. No absorption: the query stays in the 192-dim head space.',
    io: { in: [['q<sub>nope</sub>', 'B,S,128,128', 'bf16'], ['q<sub>pe</sub>', 'B,S,128,64', 'bf16']], out: [['Q', 'B,S,128,192', 'bf16']] },
    step: 'Q is the plain concatenation of q<sub>nope</sub> and q<sub>pe</sub> → {{B,S,128,192}}.',
  };
  I.b4 = {
    title: 'Scores Q · K<sup>T</sup>', kind: 'mm', prec: 'bf16',
    what: 'Standard multi-head attention scores with head dim 192, the same scale 0.1352 and the same causal mask as the absorbed path. 192 multiply-adds per query-key pair and head instead of 576.',
    io: { in: [['Q', 'B,S,128,192', 'bf16'], ['K', 'B,L,128,192', 'bf16']], out: [['scores', 'B,S,128,L', 'fp32']] },
    code: { ref: "einsum('bshd,bthd->bsht', q, k_cache) * softmax_scale", hf: 'eager / sdpa / flash attention' },
    step: 'Standard 192-dim attention scores → {{B,S,128,L}}.',
  };
  I.b5 = {
    title: 'Softmax over keys', kind: 'op',
    what: 'Same as the absorbed path: fp32 softmax over L, usually fused into the attention kernel.',
    io: { in: [['scores', 'B,S,128,L', 'fp32']], out: [['P', 'B,S,128,L', 'bf16']] },
    step: 'Softmax over the L keys.',
  };
  I.b6 = {
    title: 'P · V', kind: 'mm', prec: 'bf16',
    what: 'Weighted sum of 128-dim values per head. The output is already in value space, so it goes straight to flatten and W<sub>O</sub>; no W<sub>UV</sub> step is needed.',
    io: { in: [['P', 'B,S,128,L', 'bf16'], ['V', 'B,L,128,128', 'bf16']], out: [['O', 'B,S,128,128', 'bf16']] },
    code: { ref: "einsum('bsht,bthd->bshd', scores, v_cache)", hf: 'attention kernel' },
    step: 'P · V gives the head outputs {{B,S,128,128}}, which join the shared path at flatten.',
  };
  I.plus1 = {
    title: 'Residual add after attention', kind: 'plus', prec: 'bf16',
    what: 'x<sub>mid</sub> = x<sub>in</sub> + attn_out, an elementwise bf16 add. Serving engines usually fuse this add with the next RMSNorm.',
    io: { in: [['x<sub>in</sub>', 'B,S,7168', 'bf16'], ['attn_out', 'B,S,7168', 'bf16']], out: [['x<sub>mid</sub>', 'B,S,7168', 'bf16']] },
    code: { ref: 'x = x + self.attn(self.attn_norm(x), start_pos, freqs_cis, mask)', hf: 'hidden_states = residual + hidden_states' },
    step: 'The attention output is added to the residual stream: x<sub>mid</sub> = x<sub>in</sub> + attn_out.',
  };
  I.n2 = {
    title: 'RMSNorm · ffn_norm', kind: 'op', prec: 'bf16',
    what: 'Pre-FFN RMSNorm, the same form as attn_norm, with its own γ.',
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
    formula: 'a = h · W<sub>1</sub><sup>T</sup>',
    io: { in: [['h', 'B,S,7168', 'bf16 → fp8 tiles']], out: [['a', 'B,S,18432', 'bf16']] },
    weights: [{ n: 'W<sub>1</sub>', hf: HF('mlp.gate_proj.weight'), ref: 'ffn.w1.weight', shape: [18432, 7168], dt: 'fp8' }],
    code: { ref: 'MLP.w1', hf: 'DeepseekV3MLP.gate_proj' },
    step: 'W<sub>1</sub> (gate) and W<sub>3</sub> (up) both project 7168 → 18432.',
  };
  I.w3 = {
    title: 'W<sub>3</sub> · up projection', kind: 'gemm', prec: 'fp8',
    what: 'The second parallel up-projection, 7168 → 18432, multiplied elementwise with the activated gate. Engines usually fuse W<sub>1</sub> and W<sub>3</sub> into one GEMM with 36,864 outputs.',
    formula: 'b = h · W<sub>3</sub><sup>T</sup>',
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
    formula: 'ffn_out = g · W<sub>2</sub><sup>T</sup>',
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
    what: 'A linear layer scores each token against all 256 experts. DeepSeek-V3 uses sigmoid affinities (V2 used softmax) and an auxiliary-loss-free balancing bias that only affects which experts are selected. The output is 8 expert indices and 8 mixing weights per token. The dashed box on the left expands the procedure.',
    formula: 'idx, w = noaux_tc_topk(σ(h · W<sub>g</sub><sup>T</sup>), e)',
    io: { in: [['x', 'T,7168', 'bf16']], out: [['idx', 'T,8', 'int64'], ['w', 'T,8', 'bf16']] },
    weights: [{ n: 'W<sub>g</sub>', hf: HF('mlp.gate.weight'), ref: 'ffn.gate.weight', shape: [256, 7168], dt: 'bf16' },
      { n: 'e (bias)', hf: HF('mlp.gate.e_score_correction_bias'), ref: 'ffn.gate.bias', shape: [256], dt: 'fp32' }],
    code: { ref: 'Gate.forward (score_func=sigmoid, n_expert_groups=8, n_limited_groups=4, route_scale=2.5)', hf: 'MoEGate (topk_method=noaux_tc)' },
    links: [['Open the Router lab', 'router']],
    step: 'The router scores each token against 256 experts and picks 8 of them.',
  };
  I.r1 = {
    title: 'Router logits', kind: 'g16', prec: 'bf16',
    what: 'logits = h · W<sub>g</sub><sup>T</sup> → [T, 256]: one affinity logit per expert. HF transformers casts both operands to fp32; the reference code runs it as a bf16 linear.',
    io: { in: [['x', 'T,7168', 'bf16']], out: [['logits', 'T,256', 'fp32']] },
    step: '256 logits per token from one small GEMM {{T,256}}.',
  };
  I.r2 = {
    title: 'Sigmoid affinities', kind: 'route',
    what: 's = σ(logits) → [T, 256]. These raw scores are kept aside: the final mixing weights come from s, not from the biased scores.',
    io: { in: [['logits', 'T,256', 'fp32']], out: [['s', 'T,256', 'fp32']] },
    step: 'Sigmoid turns logits into affinities s ∈ (0, 1).',
  };
  I.r3 = {
    title: 'Add the load-balancing bias', kind: 'route',
    what: 's<sub>b</sub> = s + e. The bias e (e_score_correction_bias, one fp32 value per expert) was adjusted during training: after each step it fell by γ for overloaded experts and rose by γ for underloaded ones (γ = 0.001 for most of pre-training). At inference it is a frozen constant that steers selection toward balanced expert load without an auxiliary loss.',
    io: { in: [['s', 'T,256', 'fp32']], out: [['s<sub>b</sub>', 'T,256', 'fp32']] },
    weights: [{ n: 'e', hf: HF('mlp.gate.e_score_correction_bias'), ref: 'ffn.gate.bias', shape: [256], dt: 'fp32' }],
    step: 'The frozen bias e is added; it only influences which experts win.',
  };
  I.r4 = {
    title: 'Group-limited routing', kind: 'route',
    what: 'The 256 experts form 8 groups of 32. A group’s score is the sum of its two highest biased scores; only the best 4 groups stay eligible, and the other 128 experts are masked to −∞. In training the 8 groups matched the 8 nodes of the cluster, so this rule caps each token’s traffic at 4 nodes.',
    io: { in: [['s<sub>b</sub>', 'T,256', 'fp32']], out: [['group scores', 'T,8', 'fp32'], ['masked s<sub>b</sub>', 'T,256', 'fp32']] },
    code: { ref: 'scores.view(T, 8, 32).topk(2)[0].sum(-1) → topk(4) → masked_fill(-inf)', hf: 'MoEGate.get_topk_indices' },
    step: 'Groups of 32 experts compete; the best 4 groups survive.',
  };
  I.r5 = {
    title: 'Top-8 selection', kind: 'route',
    what: 'Picks the 8 highest biased scores among the 128 surviving experts → idx [T, 8].',
    io: { in: [['masked s<sub>b</sub>', 'T,256', 'fp32']], out: [['idx', 'T,8', 'int64']] },
    step: 'The top-8 experts are chosen → idx {{T,8}}.',
  };
  I.r6 = {
    title: 'Mixing weights', kind: 'route',
    what: 'Gathers the unbiased sigmoid scores of the 8 chosen experts, normalizes them to sum to 1 and multiplies by routed_scaling_factor = 2.5. The 8 weights of a token therefore always sum to 2.5.',
    formula: 'w<sub>k</sub> = 2.5 · s<sub>idx k</sub> / Σ<sub>k′</sub> s<sub>idx k′</sub>',
    io: { in: [['s', 'T,256', 'fp32'], ['idx', 'T,8', 'int64']], out: [['w', 'T,8', 'bf16']] },
    step: 'Weights come from the raw scores, normalized and scaled by 2.5.',
  };
  I.D = {
    title: 'Dispatch', kind: 'comm',
    what: 'Groups token rows by expert: expert i receives the n<sub>i</sub> tokens that selected it (Σ n<sub>i</sub> = 8T). On one GPU this is a gather; the reference code loops over experts with torch.where. With expert parallelism each token’s hidden vector travels over NVLink or InfiniBand to the GPUs that host its experts. DeepEP’s all-to-all dispatch sends FP8 activations to halve that traffic.',
    io: { in: [['x', 'T,7168', 'bf16'], ['idx', 'T,8', 'int64']], out: [['x<sub>i</sub> per expert', 'n_i,7168', 'fp8 / bf16']] },
    code: { ref: 'for i in experts: idx, top = torch.where(indices == i)', hf: 'DeepseekV3MoE.moe' },
    notes: ['Bytes below assume FP8 dispatch: 8 copies of 7,168 bytes per token.',
      'In DeepSeek’s decode deployment each token is sent to 9 experts, because the shared expert is treated as an always-selected routed expert.'],
    step: 'Each token is copied to its 8 experts; expert i gets n<sub>i</sub> rows.',
  };
  I.e1 = {
    title: 'Expert gate projection W<sub>1,i</sub>', kind: 'gemm', prec: 'fp8',
    what: 'Gate projection of routed expert i, 7168 → 2048, run on only the n<sub>i</sub> rows routed to it. Costs below add up all 256 experts: 8T rows in total; weight bytes count the expected number of distinct experts the batch touches.',
    formula: 'a = x<sub>i</sub> · W<sub>1,i</sub><sup>T</sup>',
    io: { in: [['x<sub>i</sub>', 'n_i,7168', 'fp8']], out: [['a', 'n_i,2048', 'bf16']] },
    weights: [{ n: 'W<sub>1,i</sub>', hf: HF('mlp.experts.{j}.gate_proj.weight'), ref: 'ffn.experts[j].w1.weight', shape: [2048, 7168], dt: 'fp8' }],
    code: { ref: 'Expert.w1', hf: 'DeepseekV3MLP (expert) .gate_proj' },
    step: 'Each selected expert runs its own small SwiGLU on n<sub>i</sub> rows.',
  };
  I.e3 = Object.assign({}, I.e1, {
    title: 'Expert up projection W<sub>3,i</sub>', formula: 'b = x<sub>i</sub> · W<sub>3,i</sub><sup>T</sup>',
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
    title: 'Expert down projection W<sub>2,i</sub>', formula: 'E<sub>i</sub>(x<sub>i</sub>) = g · W<sub>2,i</sub><sup>T</sup>',
    what: 'Down projection of routed expert i, 2048 → 7168. Costs add up all experts, as for W<sub>1,i</sub>.',
    io: { in: [['g', 'n_i,2048', 'bf16 → fp8 tiles']], out: [['E<sub>i</sub>(x<sub>i</sub>)', 'n_i,7168', 'bf16']] },
    weights: [{ n: 'W<sub>2,i</sub>', hf: HF('mlp.experts.{j}.down_proj.weight'), ref: 'ffn.experts[j].w2.weight', shape: [7168, 2048], dt: 'fp8' }],
    code: { ref: 'Expert.w2', hf: 'down_proj' }, step: 'The expert projects back to 7168.',
  });
  I.C = {
    title: 'Combine', kind: 'comm',
    what: 'Scales each expert output by its routing weight and sums the 8 contributions of each token back in token order. With expert parallelism this is the return all-to-all (DeepEP combine, in bf16).',
    formula: 'y[t] = Σ<sub>k=1..8</sub> w[t, k] · E<sub>idx[t, k]</sub>(x<sub>t</sub>)',
    io: { in: [['E<sub>i</sub>(x<sub>i</sub>)', 'n_i,7168', 'bf16'], ['w', 'T,8', 'bf16']], out: [['y', 'T,7168', 'bf16']] },
    code: { ref: 'y[idx] += expert(x[idx]) * weights[idx, top, None]', hf: 'final_hidden_states.index_add_' },
    step: 'Expert outputs are weighted and summed back per token → y {{T,7168}}.',
  };
  I.s1 = {
    title: 'Shared expert gate projection', kind: 'gemm', prec: 'fp8',
    what: 'The shared expert has the same shape as a routed one. Every token goes through it with weight 1, which lets it hold common knowledge while the routed experts specialize.',
    io: { in: [['x', 'T,7168', 'bf16 → fp8 tiles']], out: [['a', 'T,2048', 'bf16']] },
    weights: [{ n: 'W<sub>1,s</sub>', hf: HF('mlp.shared_experts.gate_proj.weight'), ref: 'ffn.shared_experts.w1.weight', shape: [2048, 7168], dt: 'fp8' }],
    code: { ref: 'MoE.shared_experts (MLP)', hf: 'DeepseekV3MoE.shared_experts' },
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
    code: { ref: 'return (y + z).view(shape)', hf: 'hidden_states + shared_experts(identity)' },
    step: 'Routed and shared outputs are added → ffn_out {{B,S,7168}}.',
  };
  // ---- overview
  I.tok = {
    title: 'Token ids', kind: 'io',
    what: 'B sequences of S token ids from DeepSeek-V3’s byte-level BPE vocabulary of 129,280 entries. Prefill feeds the whole prompt (S = prompt length). Each decode step feeds one new token per sequence (S = 1).',
    io: { out: [['tokens', 'B,S', 'int64']] },
    step: 'Token ids {{B,S}} enter the model.',
  };
  I.emb = {
    title: 'Embedding', kind: 'g16', prec: 'bf16',
    what: 'A lookup table [129280 × 7168] in bf16: each id selects one row. No FLOPs, only a gather of T rows of 14.3 kB. It is not tied to the LM head.',
    io: { in: [['tokens', 'B,S', 'int64']], out: [['x<sub>0</sub>', 'B,S,7168', 'bf16']] },
    weights: [{ n: 'E', hf: 'model.embed_tokens.weight', ref: 'embed.weight', shape: [129280, 7168], dt: 'bf16' }],
    code: { ref: 'ParallelEmbedding', hf: 'DeepseekV3Model.embed_tokens' },
    step: 'Each id picks its 7168-dim embedding row → {{B,S,7168}}.',
  };
  I.stack_dense = {
    title: 'Dense Transformer layers × 3', kind: 'stack',
    what: 'Layers 0, 1 and 2: MLA followed by a dense SwiGLU FFN of width 18,432. 583.5M parameters each. Each layer writes S new rows to its own KV cache and reads L rows. Double-click the block (or use the Dense layer tab) to see every operation.',
    io: { in: [['x<sub>0</sub>', 'B,S,7168', 'bf16']], out: [['x<sub>3</sub>', 'B,S,7168', 'bf16']] },
    links: [['Open the dense layer', 'dense']], multiplier: 'all 3 layers',
    step: 'Three dense layers (0–2): MLA + a dense SwiGLU FFN. Each appends S rows to its KV cache.',
  };
  I.stack_moe = {
    title: 'MoE Transformer layers × 58', kind: 'stack',
    what: 'Layers 3–60: MLA followed by the DeepSeekMoE FFN with 256 routed experts (8 chosen per token) and 1 shared expert. 11.51B parameters each, of which 585M are used per token. Double-click to open.',
    io: { in: [['x<sub>3</sub>', 'B,S,7168', 'bf16']], out: [['h<sub>60</sub>', 'B,S,7168', 'bf16']] },
    links: [['Open the MoE layer', 'moe']], multiplier: 'all 58 layers',
    step: '58 MoE layers (3–60): MLA + routed experts. 97% of the model’s weights live here.',
  };
  I.kvbank = {
    title: 'KV cache across all layers', kind: 'mem',
    what: 'Each of the 61 layers keeps its own kv_cache and pe_cache. This is the only state carried from one decode step to the next. At 70.3 kB per token it is about 1/71 of what full multi-head K/V for the same 128 heads would need.',
    io: { out: [['per layer', 'B,Lmax,576', 'bf16']] },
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
    what: 'The reference code computes logits only for the last position of each sequence (h = norm(h)[:, -1]). A prefill therefore yields one next-token distribution per sequence, just like a decode step.',
    io: { in: [['h', 'B,S,7168', 'bf16']], out: [['h', 'B,7168', 'bf16']] },
    code: { ref: 'h = self.norm(h)[:, -1]', hf: 'logits_to_keep / slicing in generate' },
    step: 'Only the last position is needed to predict the next token → {{B,7168}}.',
  };
  I.head = {
    title: 'LM head', kind: 'g16', prec: 'bf16',
    what: 'Projects the final hidden state onto the vocabulary. It is separate from the embedding (tie_word_embeddings = false) and, at 1.85 GB in bf16, the largest single matrix in the model.',
    formula: 'logits = h · W<sub>head</sub><sup>T</sup>',
    io: { in: [['h', 'B,7168', 'bf16']], out: [['logits', 'B,129280', 'fp32']] },
    weights: [{ n: 'W<sub>head</sub>', hf: 'lm_head.weight', ref: 'head.weight', shape: [129280, 7168], dt: 'bf16' }],
    code: { ref: 'ColumnParallelLinear(dim, vocab_size)', hf: 'DeepseekV3ForCausalLM.lm_head' },
    step: 'The LM head scores all 129,280 tokens → logits {{B,129280}}.',
  };
  I.sample = {
    title: 'Sampling', kind: 'route',
    what: 'logits → softmax with a temperature → optional top-p or top-k filtering → one token id per sequence. Greedy decoding takes the argmax instead.',
    io: { in: [['logits', 'B,129280', 'fp32']], out: [['token', 'B', 'int64']] },
    code: { ref: 'sample(logits, temperature) in generate.py', hf: 'GenerationMixin' },
    step: 'One token is sampled per sequence.',
  };
  I.next = {
    title: 'Next token', kind: 'io',
    what: 'The new token is appended to each sequence. The next decode step feeds it back in with start_pos advanced, and every layer appends one row to its KV cache.',
    io: { out: [['token', 'B', 'int64']] },
    step: 'The new token {{B}} is ready.',
  };
  I.m_tok = { title: 'Token t+1', kind: 'io', what: 'The token the main model just produced (or the known next token while processing a prompt). The MTP module embeds it to predict the token after it.', io: { out: [['token', 'B,S', 'int64']] }, step: 'MTP (optional): it takes the token just produced…' };
  I.m_emb = { title: 'Embedding (shared)', kind: 'g16', prec: 'bf16', what: 'The MTP module uses the same embedding table as the main model. The checkpoint stores a copy under model.layers.61.embed_tokens.', io: { in: [['token', 'B,S', 'int64']], out: [['e', 'B,S,7168', 'bf16']] }, step: '…embeds it…' };
  I.m_enorm = { title: 'RMSNorm · enorm', kind: 'op', prec: 'bf16', what: 'RMSNorm on the embedding of token t+1.', weights: [{ n: 'γ', hf: 'model.layers.61.enorm.weight', ref: '–', shape: [7168], dt: 'bf16' }], io: { in: [['e', 'B,S,7168', 'bf16']], out: [['ê', 'B,S,7168', 'bf16']] }, step: '…normalizes the embedding…' };
  I.m_hnorm = { title: 'RMSNorm · hnorm', kind: 'op', prec: 'bf16', what: 'RMSNorm on the main model’s final hidden state for token t. vLLM and SGLang pass the main model’s last hidden states into this norm.', weights: [{ n: 'γ', hf: 'model.layers.61.hnorm.weight', ref: '–', shape: [7168], dt: 'bf16' }], io: { in: [['h<sub>t</sub>', 'B,S,7168', 'bf16']], out: [['ĥ', 'B,S,7168', 'bf16']] }, step: '…and the main model’s hidden state for token t.' };
  I.m_cat = { title: 'Concatenate', kind: 'op', what: 'Joins the two normalized 7168-dim vectors into one 14,336-dim vector per token.', io: { out: [['[ê ; ĥ]', 'B,S,14336', 'bf16']] }, step: 'Both are concatenated → {{B,S,14336}}.' };
  I.m_proj = { title: 'eh_proj', kind: 'g16', prec: 'bf16', what: 'A linear projection M<sub>k</sub> ∈ ℝ<sup>7168 × 14336</sup> back to the model width. vLLM and SGLang load it as a plain (unquantized) linear layer.', weights: [{ n: 'M', hf: 'model.layers.61.eh_proj.weight', ref: '–', shape: [7168, 14336], dt: 'bf16' }], io: { in: [['x', 'B,S,14336', 'bf16']], out: [['h′', 'B,S,7168', 'bf16']] }, step: 'eh_proj mixes them back to 7168.' };
  I.m_block = { title: 'MTP Transformer block', kind: 'stack', what: 'One more MLA + MoE layer with the same shapes as layers 3–60 (11.5B parameters) and its own KV cache.', io: { in: [['h′', 'B,S,7168', 'bf16']], out: [['h″', 'B,S,7168', 'bf16']] }, links: [['Open the MoE layer', 'moe']], step: 'One extra MoE layer…' };
  I.m_norm = { title: 'RMSNorm · shared_head.norm', kind: 'op', prec: 'bf16', what: 'Final norm of the MTP branch.', weights: [{ n: 'γ', hf: 'model.layers.61.shared_head.norm.weight', ref: '–', shape: [7168], dt: 'bf16' }], io: { in: [['h″', 'B,S,7168', 'bf16']], out: [['h', 'B,S,7168', 'bf16']] }, step: '…a final norm…' };
  I.m_head = { title: 'Output head (shared)', kind: 'g16', prec: 'bf16', what: 'The MTP branch shares the main model’s output head. The checkpoint stores a copy as model.layers.61.shared_head.head.', weights: [{ n: 'W<sub>head</sub>', hf: 'model.layers.61.shared_head.head.weight', ref: '–', shape: [129280, 7168], dt: 'bf16' }], io: { in: [['h', 'B,7168', 'bf16']], out: [['logits', 'B,129280', 'fp32']] }, step: '…and the shared head.' };
  I.m_out = { title: 'Draft for token t+2', kind: 'io', what: 'A distribution for the token after next. In speculative decoding the drafted token is verified by the main model in the next step; DeepSeek reports 85–90% acceptance, which yields about 1.8× more tokens per second.', io: { out: [['logits', 'B,129280', 'fp32']] }, step: 'The draft for token t+2: accepted 85–90% of the time.' };

  // ---- groups and notes
  I.g_attn = {
    title: 'Multi-head Latent Attention (MLA)', kind: 'group',
    what: 'MLA compresses keys and values into one 512-dim latent per token plus a 64-dim RoPE key, so the KV cache holds 576 values per token per layer instead of 40,960 for ordinary multi-head attention with these head sizes. Queries go through a 1536-dim latent as well. In decode the key and value up-projections are absorbed into the query and output side, so attention runs directly on the compressed cache.',
    notes: ['128 heads; per head: 128 content dims + 64 RoPE dims for Q·K, 128 dims for V.', '187.1M parameters per layer, the same in all 61 layers.', 'Kernel choice: use the Attention kernel switch in the toolbar to compare the absorbed path with variant B.'],
  };
  I.g_varB = Object.assign({}, I.b1, {
    title: 'Variant B · materialised K/V', kind: 'group', prec: undefined, weights: undefined, io: undefined, formula: undefined,
    what: 'Instead of absorbing, expand the latent into per-head keys and values and run standard multi-head attention with head dims 192 (Q·K) and 128 (V). This costs fewer FLOPs per query-key pair (320 instead of 1,088 multiply-adds per head) but every key must be expanded once (512 × 32,768 multiply-adds). It pays off when many queries share the same keys, as in prefill, and loses in decode where S = 1.',
  });
  I.g_ffn = {
    title: 'Dense FFN (SwiGLU)', kind: 'group',
    what: 'Only layers 0, 1 and 2 have a dense FFN (first_k_dense_replace = 3); the other 58 use the MoE FFN. The hidden width 18,432 = 9 × 2,048 equals the combined width of the 8 routed + 1 shared experts a token uses in an MoE layer, so both layer types do the same FFN work per token.',
    notes: ['396.4M parameters per layer: three matrices of 7168 × 18432.'],
  };
  I.g_moe = {
    title: 'MoE FFN (DeepSeekMoE)', kind: 'group',
    what: 'Layers 3–60. 256 fine-grained routed experts, each a SwiGLU FFN of width 2,048, plus 1 shared expert that every token uses. A sigmoid router picks 8 routed experts per token, so each token runs 9 small FFNs drawn from a pool of 11.3B parameters while touching only 398M of them.',
    notes: ['11.32B parameters per layer: 256 × 44.0M routed + 44.0M shared + 1.8M router.', 'Expert parallelism spreads experts over GPUs; dispatch and combine are all-to-all exchanges.'],
    links: [['Open the Router lab', 'router']],
  };
  I.g_router = Object.assign({}, I.R, { title: 'Router detail · noaux_tc', kind: 'group', io: undefined, weights: undefined, formula: undefined,
    what: 'The six steps of DeepSeek-V3’s routing (topk_method = noaux_tc, scoring_func = sigmoid, n_group = 8, topk_group = 4, routed_scaling_factor = 2.5). The bias steers selection, the raw scores set the weights.' });
  I.g_exp = {
    title: 'Routed expert i', kind: 'group',
    what: 'One of 256 SwiGLU FFNs with identical shapes (44.0M parameters each). An expert only processes the rows routed to it, so its GEMMs have n<sub>i</sub> rows: 8T / 256 on average and zero for unused experts. Engines run all experts in one grouped GEMM (DeepGEMM grouped kernels).',
  };
  I.g_shared = {
    title: 'Shared expert', kind: 'group',
    what: 'A 9th expert with the same shapes that every token goes through with weight 1. In DeepSeek’s decode deployment it is treated as a routed expert that is always selected, so each token is dispatched to 9 experts.',
  };
  I.g_mtp = {
    title: 'Multi-Token Prediction module', kind: 'group',
    what: 'Trained to predict the token after next. It is optional at inference: DeepSeek uses it for speculative decoding, where the MTP branch drafts token t+2 and the main model verifies the draft in its next step. The tech report measures 85–90% acceptance of the drafted token, about 1.8× tokens per second.',
    notes: ['Its own weights: 11.6B (one MoE layer, eh_proj and three norms). With the checkpoint’s copies of the embedding and head: 13.5B. DeepSeek quotes 14B, for a 685B checkpoint.'],
  };

  // =====================================================================================
  // Walkthroughs
  // =====================================================================================
  function steps(view, variant) {
    if (view === 'overview') {
      return [['tok'], ['emb'], ['stack_dense'], ['stack_moe'], ['fn'], ['last'], ['head'], ['sample'], ['next'],
        ['m_tok', 'm_hnorm'], ['m_emb'], ['m_enorm'], ['m_cat'], ['m_proj'], ['m_block'], ['m_norm'], ['m_head'], ['m_out'],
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
      : [['v0'], ['R'], ['r1'], ['r2'], ['r3'], ['r4'], ['r5'], ['r6'], ['D'], ['e1', 'e3'], ['eact'], ['e2'], ['C'],
         ['s1', 's3'], ['sact'], ['s2'], ['F'], ['plus2'], ['xout']];
    return att.concat(ffn);
  }

  const intro = {
    overview: 'DeepSeek-V3 is a 61-layer decoder-only Transformer with 671B parameters, of which about 37B are used for each token. Every layer uses Multi-head Latent Attention (MLA); layers 0–2 have a dense SwiGLU FFN and layers 3–60 a Mixture-of-Experts FFN. Click a block for its description, shapes and cost; double-click a layer stack to open it.',
    dense: 'One dense Transformer layer, used for layers 0, 1 and 2. Pre-norm residual structure: x = x + MLA(RMSNorm(x)), then x = x + FFN(RMSNorm(x)). Every arrow carries its tensor shape; switch Shapes to Numbers to see the sizes for the current batch and context.',
    moe: 'One MoE Transformer layer, used for layers 3–60. The attention half is identical to the dense layer; the FFN is DeepSeekMoE with a sigmoid router, 256 routed experts (8 per token) and 1 shared expert.',
  };

  window.DSV3_GRAPH = { views, info: I, cost: COST, steps, intro, layerCost, layerOps, attnCost };
})();
