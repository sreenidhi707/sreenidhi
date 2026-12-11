/* Llama 3.1 inference explorer: diagram views (nodes, edges, groups), block descriptions, costs, walkthroughs.
   Coordinates are canvas pixels; node x/y are top-left corners. Labels may contain {{shape}} templates.
   Every model dimension comes from model.js, so the same views serve 8B, 70B and 405B. */
(function () {
  'use strict';
  const M = window.LL31, C = M.C, P = M.P, K = M.cost, F = M.fmt, pm = F.pm;
  const D = C.d, H = C.heads, Q = C.qDim, KV = C.kvDim, FF = C.ff, NL = C.layers, GR = C.groups, HD = C.headDim, V = C.vocab;
  const KVH = C.kvHeads;

  const lbl = (t, ...m) => '<div class="t">' + t + '</div>' + m.map(x => '<div class="m">' + x + '</div>').join('');
  const N = (id, cx, y, w, h, cat, label, o) => Object.assign({ id, x: cx - w / 2, y, w, h, cat, label }, o || {});
  const NX = (id, x, y, w, h, cat, label, o) => Object.assign({ id, x, y, w, h, cat, label }, o || {});
  const G = (id, x, y, w, h, title, o) => Object.assign({ id, x, y, w, h, title, group: true }, o || {});
  const E = (from, to, label, o) => Object.assign({ from, to, label: label || '' }, o || {});
  const s = (...d) => '{{' + d.join(',') + '}}';          // shape template
  const fp8 = C.key === '405b';

  // =====================================================================================
  // Decoder layer (every one of the NL layers is identical)
  // =====================================================================================
  function layerPart() {
    const yPlus = 1265, yDot2 = yPlus + 80, yN2 = yPlus + 110, yM = 1520, yP2 = 1890;
    const nodes = [
      N('xin', 825, 96, 560, 34, 'io', 'x<sub>in</sub> ' + s('B', 'S', D) + ' bf16 · residual stream entering layer i'),
      N('dot1', 825, 148, 10, 10, 'dot', ''),
      N('n1', 825, 172, 380, 48, 'op', lbl('RMSNorm · input_layernorm', 'γ [' + D + '] · ε = 1e-5')),
      // query path
      N('wq', 470, 300, 330, 70, 'gemm', lbl('W<sub>Q</sub> · query projection', 'W [' + D + ' × ' + Q + '] bf16', pm(P.wq) + ' params')),
      N('qv', 470, 405, 330, 40, 'op', lbl('view → ' + s('B', 'S', H, HD))),
      N('qrope', 470, 485, 330, 58, 'op', lbl('RoPE on all 128 dims of q', '64 pairs · θ = 500,000 · Llama 3.1 scaling')),
      // key path
      N('wk', 860, 300, 300, 70, 'gemm', lbl('W<sub>K</sub> · key projection', 'W [' + D + ' × ' + KV + '] bf16', pm(P.wk) + ' params')),
      N('kv', 860, 405, 300, 40, 'op', lbl('view → ' + s('B', 'S', KVH, HD))),
      N('krope', 860, 485, 300, 58, 'op', lbl('RoPE on all 128 dims of k', 'rotated once, before caching')),
      N('kc', 860, 575, 300, 78, 'mem', lbl('K cache', s('B', KVH, 'L', HD) + ' bf16', 'append S rows each step')),
      // value path
      N('wv', 1250, 300, 300, 70, 'gemm', lbl('W<sub>V</sub> · value projection', 'W [' + D + ' × ' + KV + '] bf16', pm(P.wv) + ' params')),
      N('vv', 1250, 405, 300, 40, 'op', lbl('view → ' + s('B', 'S', KVH, HD))),
      N('vc', 1250, 575, 300, 78, 'mem', lbl('V cache', s('B', KVH, 'L', HD) + ' bf16', 'append S rows each step')),
      // attention core
      NX('sc', 290, 710, 1070, 62, 'mm', lbl('scores = q · K<sup>T</sup> &nbsp;(each KV head serves ' + GR + ' query heads)',
        s('B', 'S', H, HD) + ' · ' + s('B', KVH, 'L', HD) + '<sup>T</sup> → ' + s('B', 'S', H, 'L'))),
      N('scale', 825, 810, 660, 46, 'op', lbl('× 128<sup>−½</sup> &nbsp;+&nbsp; causal mask (prefill)')),
      N('smax', 825, 890, 330, 40, 'op', lbl('softmax over L (fp32) → P')),
      N('pv', 825, 965, 520, 58, 'mm', lbl('o = P · V', s('B', 'S', H, 'L') + ' · ' + s('B', KVH, 'L', HD) + ' → ' + s('B', 'S', H, HD))),
      N('flat', 825, 1060, 300, 40, 'op', lbl('flatten heads → ' + s('B', 'S', Q))),
      N('wo', 825, 1130, 340, 70, 'gemm', lbl('W<sub>O</sub> · output projection', 'W [' + Q + ' × ' + D + '] bf16', pm(P.wo) + ' params')),
      NX('fnote1', 1440, 300, 360, 170, 'note', 'Grouped-query attention ' + H + ' : ' + KVH + '. Each group of ' + GR + ' query heads shares one key/value head, so the cache keeps 8 × 128 keys and 8 × 128 values per token per layer: 2,048 values instead of ' + F.int(2 * Q) + ' for full multi-head attention. All three Llama 3.1 sizes have exactly 8 KV heads.'),
      NX('fnote_dec', 1440, 700, 360, 100, 'note', '<b>Decode.</b> S = 1: one query row per head reads all L cached rows. No mask is needed, the newest token may see everything. Cost grows linearly with L.', { v: 'decode' }),
      NX('fnote_pre', 1440, 810, 360, 100, 'note', '<b>Prefill.</b> S = L: every prompt token is a query. The causal mask keeps token s from seeing keys t &gt; s, so half of the S × L square is computed.', { v: 'prefill' }),
      // residuals
      N('plus1', 825, yPlus, 36, 36, 'plus', '+'),
      N('dot2', 825, yDot2, 10, 10, 'dot', ''),
      N('n2', 825, yN2, 380, 48, 'op', lbl('RMSNorm · post_attention_layernorm', 'γ [' + D + '] · ε = 1e-5')),
      // MLP
      N('wg', 620, yM, 330, 70, 'gemm', lbl('W<sub>gate</sub> · gate_proj', 'W [' + D + ' × ' + FF + '] ' + (fp8 ? 'bf16 / FP8' : 'bf16'), pm(P.mat) + ' params')),
      N('wu', 1030, yM, 330, 70, 'gemm', lbl('W<sub>up</sub> · up_proj', 'W [' + D + ' × ' + FF + '] ' + (fp8 ? 'bf16 / FP8' : 'bf16'), pm(P.mat) + ' params')),
      N('act', 825, yM + 120, 440, 52, 'op', lbl('SwiGLU: SiLU(a) ⊙ b', 'elementwise on ' + s('B', 'S', FF))),
      N('wd', 825, yM + 220, 340, 70, 'gemm', lbl('W<sub>down</sub> · down_proj', 'W [' + FF + ' × ' + D + '] ' + (fp8 ? 'bf16 / FP8' : 'bf16'), pm(P.mat) + ' params')),
      NX('mnote1', 1300, yM + 100, 500, 110, 'note', '<b>Dense.</b> Every token goes through all ' + F.int(FF) + ' hidden channels of this MLP: ' + pm(P.mlp) + ' parameters, ' + (P.mlp / P.layer * 100).toFixed(0) + '% of the layer. There is no router and no expert choice.'),
      fp8 ? NX('mnote2', 1300, yM + 225, 500, 90, 'note', '<b>FP8 checkpoint.</b> Meta’s 405B-Instruct-FP8 stores these three matrices in FP8 with one scale per output row, in layers 1–124. Attention and the first and last layer stay bf16.')
        : NX('mnote2', 1300, yM + 225, 500, 90, 'note', 'The ' + C.name + ' MLP is ' + (FF / D).toFixed(2) + '× as wide as the residual stream (' + F.int(FF) + ' vs ' + F.int(D) + ').'),
      N('plus2', 825, yP2, 36, 36, 'plus', '+'),
      N('xout', 825, yP2 + 75, 560, 34, 'io', 'x<sub>out</sub> ' + s('B', 'S', D) + ' bf16 · to layer i+1'),
    ];
    const groups = [
      G('g_attn', 200, 250, 1620, 985, 'Self-attention · ' + H + ' query heads, ' + KVH + ' KV heads (GQA), head dim 128 · RoPE on every dim · no bias'),
      G('g_mlp', 200, 1470, 1620, 380, 'SwiGLU MLP · hidden width ' + F.int(FF) + ' · dense, no bias'),
    ];
    const edges = [
      E('xin', 'dot1', '', { noArrow: true }),
      E('dot1', 'n1'),
      E('n1', 'wq', 'h ' + s('B', 'S', D), { pts: [[825, 236], [470, 236]], lp: [640, 236] }),
      E('n1', 'wk', '', { pts: [[825, 236], [860, 236]] }),
      E('n1', 'wv', 'h ' + s('B', 'S', D), { pts: [[825, 236], [1250, 236]], lp: [1080, 236] }),
      E('wq', 'qv', s('B', 'S', Q)),
      E('qv', 'qrope', ''),
      E('wk', 'kv', s('B', 'S', KV)),
      E('kv', 'krope', ''),
      E('krope', 'kc', 'write ' + s('B', KVH, 'S', HD)),
      E('wv', 'vv', s('B', 'S', KV)),
      E('vv', 'vc', 'write ' + s('B', KVH, 'S', HD), { lp: [1250, 510] }),
      E('qrope', 'sc', 'q ' + s('B', 'S', H, HD), { ta: 470 }),
      E('kc', 'sc', 'read K ' + s('B', KVH, 'L', HD), { ta: 860 }),
      E('sc', 'scale', s('B', 'S', H, 'L'), { fa: 825 }),
      E('scale', 'smax', ''),
      E('smax', 'pv', 'P ' + s('B', 'S', H, 'L')),
      E('vc', 'pv', 'read V ' + s('B', KVH, 'L', HD), { f: [0.5, 1], t: [1, 0.5], lp: [1250, 900] }),
      E('pv', 'flat', 'o ' + s('B', 'S', H, HD)),
      E('flat', 'wo', s('B', 'S', Q)),
      E('wo', 'plus1', 'attn_out ' + s('B', 'S', D), { lp: [825, yPlus - 23] }),
      E('dot1', 'plus1', 'residual x<sub>in</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, 153], [90, yPlus + 18]], lp: [90, (yPlus + 153) / 2] }),
      E('plus1', 'dot2', 'x<sub>mid</sub> ' + s('B', 'S', D), { noArrow: true, lp: [918, yPlus + 58] }),
      E('dot2', 'n2'),
      E('n2', 'wg', 'h ' + s('B', 'S', D), { pts: [[825, 1450], [620, 1450]], lp: [700, 1450] }),
      E('n2', 'wu', '', { pts: [[825, 1450], [1030, 1450]] }),
      E('wg', 'act', 'a ' + s('B', 'S', FF), { ta: 680, lp: [560, yM + 98] }),
      E('wu', 'act', 'b ' + s('B', 'S', FF), { ta: 970, lp: [1090, yM + 98] }),
      E('act', 'wd', s('B', 'S', FF)),
      E('wd', 'plus2', 'mlp_out ' + s('B', 'S', D), { lp: [825, yP2 - 23] }),
      E('dot2', 'plus2', 'residual x<sub>mid</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, yDot2 + 5], [90, yP2 + 18]], lp: [90, (yDot2 + yP2) / 2 + 20] }),
      E('plus2', 'xout'),
    ];
    return { nodes, groups, edges };
  }

  // =====================================================================================
  // Model overview
  // =====================================================================================
  function overviewPart() {
    const cacheLabel = '<div class="t">KV cache · all ' + NL + ' layers</div>' +
      '<div class="m">per layer: K, V ' + s('B', KVH, 'L', HD) + ' bf16 each</div>' +
      '<div class="m">' + F.si(C.kvBytesTok, 'B') + ' per token · grows with L</div>' +
      '<div class="kvm"><div class="kvm-bar"><i></i></div><div class="kvm-t"></div></div>';
    const nodes = [
      N('tok', 420, 40, 420, 40, 'io', 'token ids ' + s('B', 'S') + ' · vocabulary 128,256'),
      N('emb', 420, 105, 420, 70, 'g16', lbl('Embedding lookup', 'E [128256 × ' + D + '] bf16', pm(P.embed) + ' params')),
      N('stack', 420, 245, 400, 110, 'stack', lbl('Decoder layer × ' + NL + ' <span class="ctr"></span>', 'GQA attention + SwiGLU MLP, all identical', pm(P.layer) + ' params each · double-click to open')),
      N('fn', 420, 420, 420, 46, 'op', lbl('Final RMSNorm · norm', 'γ [' + D + ']')),
      N('last', 420, 500, 420, 50, 'op', lbl('keep the last position', s('B', 'S', D) + ' → ' + s('B', D))),
      N('head', 420, 585, 420, 70, 'g16', lbl('LM head', 'W [' + D + ' × 128256] bf16 · not tied to the embedding', pm(P.head) + ' params')),
      N('sample', 420, 690, 420, 56, 'route', lbl('softmax(logits / temperature) → sample', 'defaults: temperature 0.6 · top-p 0.9')),
      N('next', 420, 785, 420, 40, 'io', 'next token id ' + s('B')),
      NX('kvbank', 710, 195, 360, 170, 'mem', cacheLabel),
      NX('onote', 710, 400, 360, 150, 'note', '<b>Llama 3.1 ' + C.name + '.</b> ' + NL + ' layers of width ' + F.int(D) + ', ' + H + ' query heads and 8 KV heads of 128 dims, MLP width ' + F.int(FF) + ', context 131,072. Switch the size at the top: the 8B, 70B and 405B models differ only in these numbers.'),
    ];
    const groups = [
      G('g_blk', 180, 210, 480, 180, 'Repeated ' + NL + ' × · layers 0 … ' + (NL - 1)),
    ];
    const edges = [
      E('tok', 'emb', s('B', 'S')),
      E('emb', 'stack', 'x<sub>0</sub> ' + s('B', 'S', D), { lp: [420, 196] }),
      E('stack', 'stack', 'next layer', { cls: 'loop', f: [0, 0.78], t: [0, 0.22], pts: [[198, 331], [198, 269]], lp: [198, 300] }),
      E('stack', 'fn', 'h<sub>' + (NL - 1) + '</sub> ' + s('B', 'S', D), { lp: [420, 402] }),
      E('fn', 'last', s('B', 'S', D)),
      E('last', 'head', s('B', D)),
      E('head', 'sample', 'logits ' + s('B', 128256)),
      E('sample', 'next'),
      E('next', 'tok', 'decode loop · position += S', { cls: 'loop', f: [0, 0.5], t: [0, 0.5], pts: [[130, 805], [130, 60]], lp: [130, 600] }),
      E('stack', 'kvbank', '×' + NL + ' K/V', { cls: 'dash bi', f: [1, 0.5], t: [0, 105 / 170], lp: [665, 286] }),
    ];
    return { nodes, groups, edges };
  }

  const views = {
    overview: Object.assign(overviewPart(), { W: 1110, H: 850, title: 'Model overview' }),
    layer: Object.assign(layerPart(), { W: 1860, H: 2010, title: 'Decoder layer (all ' + NL + ')' }),
  };
  views.layer.passthrough = { xin: ['dot1'], plus1: ['dot2'] };
  views.overview.passthrough = {};

  // =====================================================================================
  // Costs (per layer, for the current B, S, L)
  // =====================================================================================
  const pairsH = c => c.B * H * K.pairs(c);       // query-key-head triples actually computed
  const COST = {
    xin: () => K.zero(), xout: () => K.zero(),
    n1: c => K.norm(c.T, D), n2: c => K.norm(c.T, D),
    plus1: c => K.elt(c.T, D, 1, 2), plus2: c => K.elt(c.T, D, 1, 2),
    wq: c => K.gemm(c.T, D, Q), wk: c => K.gemm(c.T, D, KV), wv: c => K.gemm(c.T, D, KV),
    qv: () => K.zero(), kv: () => K.zero(), vv: () => K.zero(), flat: () => K.zero(),
    qrope: c => ({ flops: 6 * c.T * H * HD / 2, w: 0, a: 4 * c.T * Q }),
    krope: c => ({ flops: 6 * c.T * KVH * HD / 2, w: 0, a: 4 * c.T * KV }),
    kc: c => ({ flops: 0, w: 0, a: 2 * c.T * KV }),
    vc: c => ({ flops: 0, w: 0, a: 2 * c.T * KV }),
    sc: c => ({ flops: 2 * pairsH(c) * HD, w: 0, a: 2 * c.B * c.L * KV + 2 * c.T * Q }),
    scale: c => ({ flops: 2 * pairsH(c), w: 0, a: 0 }),
    smax: c => ({ flops: 5 * pairsH(c), w: 0, a: 0 }),
    pv: c => ({ flops: 2 * pairsH(c) * HD, w: 0, a: 2 * c.B * c.L * KV + 2 * c.T * Q }),
    wo: c => K.gemm(c.T, Q, D),
    wg: c => K.gemm(c.T, D, FF), wu: c => K.gemm(c.T, D, FF),
    act: c => K.elt(c.T, FF, 5, 2),
    wd: c => K.gemm(c.T, FF, D),
  };
  const LAYER_OPS = ['n1', 'wq', 'wk', 'wv', 'qrope', 'krope', 'kc', 'vc', 'sc', 'scale', 'smax', 'pv', 'wo', 'plus1', 'n2', 'wg', 'wu', 'act', 'wd', 'plus2'];
  const CORE = ['sc', 'scale', 'smax', 'pv'];
  function layerOps() { return LAYER_OPS.slice(); }
  function layerCost(c) { return K.sum(LAYER_OPS.map(id => COST[id](c))); }
  function coreFlops(c) { return CORE.reduce((a, id) => a + COST[id](c).flops, 0); }
  Object.assign(COST, {
    stack: c => K.scale(layerCost(c), NL),
    tok: () => K.zero(), next: () => K.zero(), last: () => K.zero(), kvbank: () => K.zero(),
    emb: c => ({ flops: 0, w: 2 * c.T * D, a: 2 * c.T * D }),
    fn: c => K.norm(c.T, D),
    head: c => K.gemm(c.B, D, V),
    sample: c => K.elt(c.B, V, 5, 1),
  });
  function multiplier(view) {
    return view === 'overview' ? null : [NL, 'layers'];
  }

  // =====================================================================================
  // Block descriptions
  // =====================================================================================
  const HF = x => 'model.layers.{i}.' + x;
  const I = {};
  const RMS = 'Llama uses the plain form of RMSNorm: the stored weight γ is the gain itself (it starts at 1). The norm is computed in fp32 and cast back to bf16.';
  const ROPE_NOTE = 'Meta’s original code rotates adjacent pairs (2j, 2j+1) as complex numbers. The Hugging Face conversion permutes the rows of W<sub>Q</sub> and W<sub>K</sub> so that the same rotation can be written with rotate_half, pairing dim j with dim j + 64. Both give identical results.';

  // ---- residual skeleton
  I.xin = {
    title: 'x<sub>in</sub> · residual stream', kind: 'io',
    what: 'The hidden state of every token entering the layer: B sequences × S new tokens × d = ' + F.int(D) + ' channels in bf16. The layer is pre-norm: the residual stream is never normalized in place; each sub-block reads a normalized copy and adds its result back.',
    io: { out: [['x', 'B,S,' + D, 'bf16']] },
    notes: ['Decode: S = 1, so the layer sees B vectors of ' + F.int(D) + ' values (' + F.si(2 * D, 'B') + ' each).', 'Prefill: S = prompt length.'],
    step: 'Hidden states ' + s('B', 'S', D) + ' enter the layer. A copy goes around attention on the residual path.',
  };
  I.n1 = {
    title: 'RMSNorm · input_layernorm', kind: 'op',
    what: 'Pre-attention RMSNorm. Each token vector is divided by its root-mean-square and multiplied by a learned per-channel gain. No mean subtraction, no bias. ' + RMS,
    formula: 'h = x / √(mean(x²) + ε) ⊙ γ, &nbsp;ε = 10<sup>−5</sup>',
    io: { in: [['x', 'B,S,' + D, 'bf16']], out: [['h', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'γ', hf: HF('input_layernorm.weight'), shape: [D], dt: 'bf16' }],
    code: { hf: 'LlamaRMSNorm (input_layernorm)', ref: 'variance = x.float().pow(2).mean(-1, keepdim=True); x = x * torch.rsqrt(variance + eps); return weight * x.to(input_dtype)' },
    step: 'RMSNorm rescales each token vector; attention reads the normalized copy h.',
  };
  I.plus1 = {
    title: 'Residual add after attention', kind: 'plus',
    what: 'x<sub>mid</sub> = x<sub>in</sub> + attn_out, an elementwise bf16 add.',
    io: { in: [['x<sub>in</sub>', 'B,S,' + D, 'bf16'], ['attn_out', 'B,S,' + D, 'bf16']], out: [['x<sub>mid</sub>', 'B,S,' + D, 'bf16']] },
    code: { hf: 'LlamaDecoderLayer.forward', ref: 'hidden_states = residual + hidden_states' },
    step: 'The attention output is added to the residual stream: x<sub>mid</sub> = x<sub>in</sub> + attn_out.',
  };
  I.n2 = {
    title: 'RMSNorm · post_attention_layernorm', kind: 'op',
    what: 'Pre-MLP RMSNorm, the same form as input_layernorm with its own γ. Despite the name it is applied before the MLP, not after attention’s output.',
    formula: 'h = x<sub>mid</sub> / √(mean(x<sub>mid</sub>²) + ε) ⊙ γ',
    io: { in: [['x<sub>mid</sub>', 'B,S,' + D, 'bf16']], out: [['h', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'γ', hf: HF('post_attention_layernorm.weight'), shape: [D], dt: 'bf16' }],
    code: { hf: 'LlamaRMSNorm (post_attention_layernorm)' },
    step: 'A second RMSNorm prepares the input of the MLP.',
  };
  I.plus2 = {
    title: 'Residual add after the MLP', kind: 'plus',
    what: 'x<sub>out</sub> = x<sub>mid</sub> + mlp_out. The result is the input of the next layer.',
    io: { in: [['x<sub>mid</sub>', 'B,S,' + D, 'bf16'], ['mlp_out', 'B,S,' + D, 'bf16']], out: [['x<sub>out</sub>', 'B,S,' + D, 'bf16']] },
    step: 'Second residual add: x<sub>out</sub> = x<sub>mid</sub> + mlp_out.',
  };
  I.xout = {
    title: 'x<sub>out</sub> · to the next layer', kind: 'io',
    what: 'The updated residual stream. It enters layer i+1, or the final RMSNorm after layer ' + (NL - 1) + '.',
    io: { out: [['x<sub>out</sub>', 'B,S,' + D, 'bf16']] },
    step: 'The layer is done: x<sub>out</sub> ' + s('B', 'S', D) + ' goes to the next layer.',
  };

  // ---- attention
  I.wq = {
    title: 'W<sub>Q</sub> · query projection', kind: 'gemm',
    what: 'One query of 128 dims for each of the ' + H + ' heads: ' + F.int(Q) + ' outputs per token, the same as the model width. This is the largest matrix of the attention block.',
    formula: 'q = h · W<sub>Q</sub> → view [B, S, ' + H + ', 128]',
    io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['q', 'B,S,' + Q, 'bf16']] },
    weights: [{ n: 'W<sub>Q</sub>', hf: HF('self_attn.q_proj.weight'), shape: [Q, D], dt: 'bf16' }],
    code: { hf: 'LlamaAttention.q_proj', ref: 'query_states = self.q_proj(hidden_states).view(B, S, -1, head_dim).transpose(1, 2)' },
    notes: ['No bias (attention_bias = false).', (P.wq / P.attn * 100).toFixed(0) + '% of the attention block’s ' + pm(P.attn) + ' parameters.'],
    step: 'W<sub>Q</sub> makes ' + H + ' query heads of 128 dims: ' + s('B', 'S', Q) + '.',
  };
  I.qv = {
    title: 'View queries per head', kind: 'op',
    what: 'A free reshape: [B, S, ' + Q + '] becomes [B, S, ' + H + ', 128]. No data moves.',
    io: { in: [['q', 'B,S,' + Q, 'bf16']], out: [['q', 'B,S,' + H + ',128', 'bf16']] },
    step: 'The queries are viewed as ' + H + ' heads of 128.',
  };
  I.qrope = {
    title: 'RoPE on the query', kind: 'op',
    what: 'Rotary position embedding on all 128 dims of every head. The dims form 64 pairs; pair j is rotated by the angle p · θ<sub>j</sub>, where p is the token position. Llama 3.1 starts from θ<sub>j</sub> = 500,000<sup>−2j/128</sup> and then rescales the frequencies for its 131,072-token context: pairs that turn faster than once every 2,048 tokens are kept, pairs slower than once every 8,192 tokens are slowed 8×, and the six pairs in between are blended.',
    formula: '(q<sub>j</sub>, q<sub>j+64</sub>) ← R(p · θ′<sub>j</sub>) · (q<sub>j</sub>, q<sub>j+64</sub>), &nbsp;j = 0 … 63',
    io: { in: [['q', 'B,S,' + H + ',128', 'bf16']], out: [['q', 'B,S,' + H + ',128', 'bf16']] },
    code: { hf: 'LlamaRotaryEmbedding + apply_rotary_pos_emb', ref: 'rope_type = "llama3": factor 8, low_freq_factor 1, high_freq_factor 4, original_max_position_embeddings 8192' },
    notes: ['The scaling only touches slow pairs, the ones that carry long-range position. Fast pairs, which tell neighbouring tokens apart, are unchanged, so short-context behaviour from pre-training is preserved.', ROPE_NOTE, 'The Attention lab plots all 64 frequencies before and after scaling.'],
    links: [['Open the RoPE chart', 'attention']],
    step: 'RoPE rotates 64 pairs in each query head by the token’s position, with Llama 3.1’s rescaled frequencies.',
  };
  I.wk = {
    title: 'W<sub>K</sub> · key projection', kind: 'gemm',
    what: 'Keys for only 8 heads of 128 dims: 1,024 outputs per token at every model size. With grouped-query attention each key head is shared by ' + GR + ' query heads, so this matrix is ' + (Q / KV) + '× smaller than W<sub>Q</sub>, and so is the key cache.',
    formula: 'k = h · W<sub>K</sub> → view [B, S, 8, 128]',
    io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['k', 'B,S,' + KV, 'bf16']] },
    weights: [{ n: 'W<sub>K</sub>', hf: HF('self_attn.k_proj.weight'), shape: [KV, D], dt: 'bf16' }],
    code: { hf: 'LlamaAttention.k_proj' },
    step: 'W<sub>K</sub> makes 8 key heads of 128 dims: ' + s('B', 'S', KV) + '.',
  };
  I.kv = {
    title: 'View keys per head', kind: 'op',
    what: 'A free reshape of the 1,024 key outputs to [B, S, 8, 128].',
    io: { in: [['k', 'B,S,' + KV, 'bf16']], out: [['k', 'B,S,8,128', 'bf16']] },
    step: 'The keys are viewed as 8 heads of 128.',
  };
  I.krope = {
    title: 'RoPE on the key', kind: 'op',
    what: 'The same rotation as for the query, on all 128 dims of each key head, at the key token’s own position. Keys are rotated once before caching; cached keys are never rotated again. Because both sides are rotated, the score q · k depends only on how far apart the two tokens are.',
    io: { in: [['k', 'B,S,8,128', 'bf16']], out: [['k rotated', 'B,S,8,128', 'bf16']] },
    code: { hf: 'apply_rotary_pos_emb' },
    notes: [ROPE_NOTE],
    step: 'RoPE rotates the keys by their positions.',
  };
  const occ = (c, b) => 'for B = ' + c.B + ' × L = ' + F.int(c.L) + ' tokens in this layer (× ' + NL + ' layers = ' + F.si(b * NL, 'B') + ').';
  I.kc = {
    title: 'K cache', kind: 'mem',
    what: 'A per-layer buffer that survives between forward steps. Each step appends its S new rotated key rows; attention then reads all L rows. 8 heads × 128 bf16 values = 2,048 bytes per token per layer.',
    io: { in: [['append k', 'B,8,S,128', 'bf16']], out: [['read', 'B,8,L,128', 'bf16']] },
    code: { hf: 'past_key_values.update(key_states, value_states, layer_idx)', ref: 'stored before the ' + GR + '× GQA repeat' },
    notes: ['K + V together: 2,048 values = 4,096 B per token per layer, ' + F.si(C.kvBytesTok, 'B') + ' per token for all ' + NL + ' layers.',
      'Because every size has 8 KV heads, the cache per token grows only with the number of layers: 32, 80 or 126.'],
    cache: c => 2 * c.B * c.L * KV, occ,
    step: 'The new key rows are appended to the K cache.',
  };
  I.wv = {
    title: 'W<sub>V</sub> · value projection', kind: 'gemm',
    what: 'Values for the same 8 KV heads: 1,024 outputs per token. Values are not rotated.',
    formula: 'v = h · W<sub>V</sub> → view [B, S, 8, 128]',
    io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['v', 'B,S,' + KV, 'bf16']] },
    weights: [{ n: 'W<sub>V</sub>', hf: HF('self_attn.v_proj.weight'), shape: [KV, D], dt: 'bf16' }],
    code: { hf: 'LlamaAttention.v_proj' },
    step: 'W<sub>V</sub> makes 8 value heads of 128 dims: ' + s('B', 'S', KV) + '.',
  };
  I.vv = {
    title: 'View values per head', kind: 'op',
    what: 'A free reshape of the 1,024 value outputs to [B, S, 8, 128].',
    io: { in: [['v', 'B,S,' + KV, 'bf16']], out: [['v', 'B,S,8,128', 'bf16']] },
    step: 'The values are viewed as 8 heads of 128.',
  };
  I.vc = {
    title: 'V cache', kind: 'mem',
    what: 'The value rows of all tokens seen so far in this layer: 2,048 bytes per token, appended each step and read in full by P · V.',
    io: { in: [['append v', 'B,8,S,128', 'bf16']], out: [['read', 'B,8,L,128', 'bf16']] },
    code: { hf: 'past_key_values.update(key_states, value_states, layer_idx)' },
    cache: c => 2 * c.B * c.L * KV, occ,
    step: 'The new value rows are appended to the V cache.',
  };
  I.sc = {
    title: 'Attention scores q · K<sup>T</sup>', kind: 'mm',
    what: 'Every query head takes a 128-dim dot product with every cached key of its KV head. Query heads 0–' + (GR - 1) + ' read key head 0, heads ' + GR + '–' + (2 * GR - 1) + ' read key head 1, and so on. The reference code repeats K ' + GR + ' times to get a [B, ' + H + ', L, 128] tensor; fused kernels simply index the shared head, so the cache streams through once and is reused ' + GR + ' times.',
    formula: 'scores<sub>b,h,s,t</sub> = q<sub>b,h,s</sub> · k<sub>b,⌊h/' + GR + '⌋,t</sub>',
    io: { in: [['q', 'B,S,' + H + ',128', 'bf16'], ['K cache', 'B,8,L,128', 'bf16']], out: [['scores', 'B,S,' + H + ',L', 'fp32']] },
    code: { hf: 'eager / SDPA / flash attention', ref: 'key_states = repeat_kv(key_states, ' + GR + '); attn = q @ k.transpose(2, 3) * scaling' },
    notes: ['Together with P · V, the only work in the layer that grows with the context length.', 'Prefill costs here count only the unmasked causal triangle, as block-skipping kernels do.'],
    step: 'Scores: each of the ' + H + ' query heads compares itself with all L cached keys → ' + s('B', 'S', H, 'L') + '.',
  };
  I.scale = {
    title: 'Scale and causal mask', kind: 'op',
    what: 'Scores are multiplied by 128<sup>−½</sup> ≈ 0.088. In prefill, keys after the query position get −∞. A decode query is the newest token and may see all L keys, so decode needs no mask.',
    formula: 'scores ← scores / √128 + mask',
    io: { in: [['scores', 'B,S,' + H + ',L', 'fp32']], out: [['scores', 'B,S,' + H + ',L', 'fp32']] },
    code: { hf: 'self.scaling = self.head_dim ** -0.5' },
    step: 'Scores are divided by √128 and, in prefill, causally masked.',
  };
  I.smax = {
    title: 'Softmax over keys', kind: 'op',
    what: 'Normalizes each query-head row over the L keys, in fp32. Fused kernels compute it online with a running max and sum, so the full probability matrix never exists in memory.',
    formula: 'P<sub>b,h,s,t</sub> = exp(scores<sub>t</sub> − max) / Σ<sub>t′</sub> exp(scores<sub>t′</sub> − max)',
    io: { in: [['scores', 'B,S,' + H + ',L', 'fp32']], out: [['P', 'B,S,' + H + ',L', 'bf16']] },
    step: 'Softmax turns each row of scores into attention probabilities P.',
  };
  I.pv = {
    title: 'P · V', kind: 'mm',
    what: 'Each query head takes a probability-weighted sum of the 128-dim values of its KV head. The V cache is read in the same pass as the K cache in a fused kernel.',
    formula: 'o<sub>b,h,s</sub> = Σ<sub>t</sub> P<sub>b,h,s,t</sub> · v<sub>b,⌊h/' + GR + '⌋,t</sub>',
    io: { in: [['P', 'B,S,' + H + ',L', 'bf16'], ['V cache', 'B,8,L,128', 'bf16']], out: [['o', 'B,S,' + H + ',128', 'bf16']] },
    code: { hf: 'attn_output = torch.matmul(attn_weights, value_states)' },
    step: 'P · V gives each head’s output ' + s('B', 'S', H, HD) + '.',
  };
  I.flat = {
    title: 'Flatten heads', kind: 'op',
    what: '[B, S, ' + H + ', 128] becomes [B, S, ' + Q + ']. A free reshape that lines the heads up for the output projection.',
    io: { in: [['o', 'B,S,' + H + ',128', 'bf16']], out: [['o', 'B,S,' + Q, 'bf16']] },
    step: 'The ' + H + ' head outputs are concatenated → ' + s('B', 'S', Q) + '.',
  };
  I.wo = {
    title: 'W<sub>O</sub> · output projection', kind: 'gemm',
    what: 'Mixes the ' + H + ' head outputs back into the residual space. Like W<sub>Q</sub> it is a square ' + F.int(D) + ' × ' + F.int(D) + ' matrix.',
    formula: 'attn_out = o · W<sub>O</sub>',
    io: { in: [['o', 'B,S,' + Q, 'bf16']], out: [['attn_out', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'W<sub>O</sub>', hf: HF('self_attn.o_proj.weight'), shape: [D, Q], dt: 'bf16' }],
    code: { hf: 'LlamaAttention.o_proj' },
    step: 'W<sub>O</sub> projects the heads back to the model width → ' + s('B', 'S', D) + '.',
  };

  // ---- MLP
  const fp8Note = fp8 ? ['Meta’s 405B-Instruct-FP8 checkpoint stores this matrix in FP8 (e4m3) with one fp32 scale per output row, in layers 1–124; layers 0 and 125 stay bf16. Activations are quantized per token on the fly, with the scale capped at 1200. The diagrams and costs show bf16.'] : [];
  const mlpW = (n, hf, shp) => [{ n, hf: HF(hf), shape: shp, dt: fp8 ? 'bf16 / FP8' : 'bf16' }];
  I.wg = {
    title: 'W<sub>gate</sub> · gate projection', kind: 'gemm',
    what: 'The first half of SwiGLU: projects each token from ' + F.int(D) + ' to ' + F.int(FF) + ' channels. Its output goes through SiLU and then gates the up projection channel by channel.',
    formula: 'a = h · W<sub>gate</sub>',
    io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['a', 'B,S,' + FF, 'bf16']] },
    weights: mlpW('W<sub>gate</sub>', 'mlp.gate_proj.weight', [FF, D]),
    code: { hf: 'LlamaMLP.gate_proj', ref: 'Meta’s code calls it w1' },
    notes: ['Engines usually fuse gate and up into one GEMM with ' + F.int(2 * FF) + ' outputs.'].concat(fp8Note),
    step: 'Gate and up projections widen every token to ' + F.int(FF) + ' channels.',
  };
  I.wu = {
    title: 'W<sub>up</sub> · up projection', kind: 'gemm',
    what: 'The second half of SwiGLU: the same shape as the gate projection. Its output carries the values that the gate lets through.',
    formula: 'b = h · W<sub>up</sub>',
    io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['b', 'B,S,' + FF, 'bf16']] },
    weights: mlpW('W<sub>up</sub>', 'mlp.up_proj.weight', [FF, D]),
    code: { hf: 'LlamaMLP.up_proj', ref: 'Meta’s code calls it w3' },
    notes: fp8Note,
    step: 'Up projection ' + s('B', 'S', FF) + '.',
  };
  I.act = {
    title: 'SwiGLU activation', kind: 'op',
    what: 'SiLU(a) ⊙ b, elementwise over ' + F.int(FF) + ' channels. SiLU(x) = x · σ(x). The gate decides, per token and per channel, how much of the up projection passes.',
    formula: 'g = SiLU(a) ⊙ b = a · σ(a) ⊙ b',
    io: { in: [['a', 'B,S,' + FF, 'bf16'], ['b', 'B,S,' + FF, 'bf16']], out: [['g', 'B,S,' + FF, 'bf16']] },
    code: { hf: 'LlamaMLP.forward', ref: 'down_proj(act_fn(gate_proj(x)) * up_proj(x))' },
    step: 'SwiGLU: SiLU(a) ⊙ b.',
  };
  I.wd = {
    title: 'W<sub>down</sub> · down projection', kind: 'gemm',
    what: 'Projects the ' + F.int(FF) + ' gated channels back to the model width.',
    formula: 'mlp_out = g · W<sub>down</sub>',
    io: { in: [['g', 'B,S,' + FF, 'bf16']], out: [['mlp_out', 'B,S,' + D, 'bf16']] },
    weights: mlpW('W<sub>down</sub>', 'mlp.down_proj.weight', [D, FF]),
    code: { hf: 'LlamaMLP.down_proj', ref: 'Meta’s code calls it w2' },
    notes: fp8Note,
    step: 'W<sub>down</sub> projects back to ' + F.int(D) + ' → ' + s('B', 'S', D) + '.',
  };

  // ---- overview
  I.tok = {
    title: 'Token ids', kind: 'io',
    what: 'B sequences of S token ids from a vocabulary of 128,256 entries (a tiktoken-style BPE: 100k tokens from tiktoken plus 28k extra for non-English text). Prefill feeds the whole prompt (S = prompt length). Each decode step feeds one new token per sequence (S = 1).',
    io: { out: [['tokens', 'B,S', 'int64']] },
    step: 'Token ids ' + s('B', 'S') + ' enter the model.',
  };
  I.emb = {
    title: 'Embedding', kind: 'g16',
    what: 'A lookup table [128256 × ' + F.int(D) + '] in bf16: each id selects one row. No FLOPs, only a gather of T rows. It is not tied to the LM head and there is no embedding scaling.',
    io: { in: [['tokens', 'B,S', 'int64']], out: [['x<sub>0</sub>', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'E', hf: 'model.embed_tokens.weight', shape: [V, D], dt: 'bf16', lookup: true }],
    code: { hf: 'LlamaModel.embed_tokens' },
    step: 'Each id picks its ' + F.int(D) + '-dim embedding row → ' + s('B', 'S', D) + '.',
  };
  I.stack = {
    title: 'Decoder layers', kind: 'stack',
    what: 'All ' + NL + ' layers are identical: pre-norm grouped-query self-attention followed by a pre-norm SwiGLU MLP, each wrapped in a residual add. ' + pm(P.layer) + ' parameters per layer, ' + (P.mlp / P.layer * 100).toFixed(0) + '% of them in the MLP. Double-click the block (or use the Decoder layer tab) to see every operation.',
    io: { in: [['x', 'B,S,' + D, 'bf16']], out: [['x', 'B,S,' + D, 'bf16']] },
    links: [['Open the decoder layer', 'layer']], multiplier: 'all ' + NL + ' layers',
    step: 'The ' + NL + ' decoder layers run one after another. Each appends one K/V row per new token to its own cache.',
  };
  I.kvbank = {
    title: 'KV cache', kind: 'mem',
    what: 'Everything carried from one decode step to the next: K and V for every token in every layer, ' + F.si(C.kvBytesTok, 'B') + ' per token for Llama 3.1 ' + C.name + '. There is no other state; a dense transformer’s memory of the conversation is exactly this cache.',
    io: { out: [['K and V, per layer', 'B,8,L,128', 'bf16']] },
    cache: c => M.cacheBytes(c.B, c.L),
    occ: c => 'in total for B = ' + c.B + ' × L = ' + F.int(c.L) + ' tokens (' + NL + ' layers × 2 × 8 heads × 128 × 2 bytes per token).',
    links: [['Compare with the weights', 'memory']],
    step: 'The KV cache: one K and one V row per token in each of the ' + NL + ' layers.',
  };
  I.fn = {
    title: 'Final RMSNorm', kind: 'op',
    what: 'RMSNorm on the output of layer ' + (NL - 1) + ', before the LM head.',
    io: { in: [['h<sub>' + (NL - 1) + '</sub>', 'B,S,' + D, 'bf16']], out: [['h', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'γ', hf: 'model.norm.weight', shape: [D], dt: 'bf16' }],
    step: 'Final RMSNorm.',
  };
  I.last = {
    title: 'Keep the last position', kind: 'op',
    what: 'Only the last position of each sequence is needed to predict the next token. A prefill therefore yields one next-token distribution per sequence, just like a decode step.',
    io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['h', 'B,' + D, 'bf16']] },
    code: { hf: 'GenerationMixin', ref: 'logits[:, -1, :]' },
    step: 'Only the last position is needed to predict the next token → ' + s('B', D) + '.',
  };
  I.head = {
    title: 'LM head', kind: 'g16',
    what: 'Projects the final hidden state onto the 128,256-entry vocabulary. It is a separate matrix from the embedding (tie_word_embeddings = false): ' + F.si(2 * P.head, 'B') + ' in bf16.',
    formula: 'logits = h · W<sub>head</sub>',
    io: { in: [['h', 'B,' + D, 'bf16']], out: [['logits', 'B,128256', 'fp32']] },
    weights: [{ n: 'W<sub>head</sub>', hf: 'lm_head.weight', shape: [V, D], dt: 'bf16' }],
    code: { hf: 'LlamaForCausalLM.lm_head' },
    step: 'The LM head scores all 128,256 tokens → logits ' + s('B', 128256) + '.',
  };
  I.sample = {
    title: 'Sampling', kind: 'route',
    what: 'logits → softmax with a temperature → top-p filtering → one token id per sequence. The Instruct models’ generation_config suggests temperature 0.6 and top-p 0.9.',
    io: { in: [['logits', 'B,128256', 'fp32']], out: [['token', 'B', 'int64']] },
    code: { hf: 'GenerationMixin' },
    step: 'One token is sampled per sequence.',
  };
  I.next = {
    title: 'Next token', kind: 'io',
    what: 'The new token is appended to each sequence. The next decode step feeds it back in, and every layer appends one more K/V row.',
    io: { out: [['token', 'B', 'int64']] },
    step: 'The new token ' + s('B') + ' is ready.',
  };

  // ---- groups
  I.g_attn = {
    title: 'Grouped-query self-attention', kind: 'group',
    what: 'Softmax attention over the whole context with ' + H + ' query heads and 8 key/value heads of 128 dims. Every dim carries RoPE. There is no QK-norm, no output gate and no bias: Llama 3.1’s attention is the plain 2023 recipe plus GQA.',
    notes: [pm(P.attn) + ' parameters per layer: W<sub>Q</sub> and W<sub>O</sub> are ' + F.int(D) + ' × ' + F.int(D) + ', W<sub>K</sub> and W<sub>V</sub> are ' + F.int(D) + ' × 1,024.',
      'Cache: 2,048 bf16 values per token per layer.'],
    links: [['Open the Attention lab', 'attention']],
  };
  I.g_mlp = {
    title: 'SwiGLU MLP', kind: 'group',
    what: 'The feed-forward half of every layer: gate and up projections to ' + F.int(FF) + ' channels, SiLU(gate) ⊙ up, and a down projection back to ' + F.int(D) + '. Every token uses all of it; this is what makes the model dense.',
    notes: [pm(P.mlp) + ' parameters per layer, ' + (P.mlp / P.layer * 100).toFixed(1) + '% of the layer and ' + (NL * P.mlp / P.total * 100).toFixed(1) + '% of the model.'].concat(fp8 ? ['In the FP8 checkpoint these are the only quantized weights.'] : []),
  };
  I.g_blk = {
    title: 'The layer stack', kind: 'group',
    what: 'Llama 3.1 has no layer types: the same decoder layer is repeated ' + NL + ' times with its own weights. The sizes differ in width, depth, head count and MLP width; the 8 KV heads and the 128-dim heads are the same in all three.',
  };

  // =====================================================================================
  // Walkthroughs
  // =====================================================================================
  function steps(view) {
    if (view === 'overview') return [['tok'], ['emb'], ['stack'], ['kvbank'], ['fn'], ['last'], ['head'], ['sample'], ['next'], { ids: ['tok'], loop: true }];
    return [['xin'], ['n1'], ['wq'], ['qv'], ['qrope'], ['wk'], ['kv'], ['krope'], ['kc'], ['wv'], ['vv'], ['vc'],
      ['sc'], ['scale'], ['smax'], ['pv'], ['flat'], ['wo'], ['plus1'], ['n2'], ['wg', 'wu'], ['act'], ['wd'], ['plus2'], ['xout']];
  }

  const headline = { overview: 'Llama 3.1 ' + C.name + ' at a glance', layer: 'Decoder layer' };
  const intro = {
    overview: 'Llama 3.1 ' + C.name + ' is a dense decoder-only transformer: ' + NL + ' identical layers, each with grouped-query self-attention and a SwiGLU MLP. Every token uses every one of the ' + pm(P.total) + ' parameters. Click a block for its description, shapes and cost; double-click the layer stack to open it.',
    layer: 'One decoder layer, the layout of all ' + NL + '. Pre-norm residual structure: x = x + Attention(RMSNorm(x)), then x = x + MLP(RMSNorm(x)). Every arrow carries its tensor shape; switch Shapes to Numbers to see the sizes for the current batch and context.',
  };
  function tiles(v, c) {
    if (v === 'overview') {
      return [[pm(P.total), 'parameters, all used by every token'], [F.si(P.bytes, 'B'), 'weights in bf16'],
        [String(NL), 'identical layers'], [F.si(M.cacheBytes(c.B, c.L), 'B'), 'KV cache at the current B and L']];
    }
    const lc = layerCost(c);
    return [[pm(P.layer), 'parameters per layer'], [(P.mlp / P.layer * 100).toFixed(0) + '%', 'of them in the MLP'],
      [F.si(lc.flops, 'FLOP'), 'this layer, current settings'], [F.si(lc.w, 'B'), 'weights read this step']];
  }
  function counter(id, t) {
    const i = Math.min(NL - 1, Math.floor(t * NL));
    return 'layer ' + i + ' / ' + (NL - 1);
  }

  window.LL31_GRAPH = { views, info: I, cost: COST, steps, intro, headline, tiles, counter, multiplier, layerCost, layerOps, coreFlops };
})();
