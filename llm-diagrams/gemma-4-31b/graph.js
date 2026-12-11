/* Gemma 4 31B inference explorer: diagram views (nodes, edges, groups), block descriptions, costs, walkthroughs.
   Coordinates are canvas pixels; node x/y are top-left corners. Labels may contain {{shape}} templates.
   W = min(L, 1024) is the number of keys one query sees in a sliding-window layer. */
(function () {
  'use strict';
  const M = window.GM4, C = M.C, P = M.P, K = M.cost, F = M.fmt, pm = F.pm;
  const D = C.d, H = C.heads, FF = C.ff, V = C.vocab, NL = C.layers, NS = C.nSl, NG = C.nGl, WIN = C.window;

  const lbl = (t, ...m) => '<div class="t">' + t + '</div>' + m.map(x => '<div class="m">' + x + '</div>').join('');
  const N = (id, cx, y, w, h, cat, label, o) => Object.assign({ id, x: cx - w / 2, y, w, h, cat, label }, o || {});
  const NX = (id, x, y, w, h, cat, label, o) => Object.assign({ id, x, y, w, h, cat, label }, o || {});
  const G = (id, x, y, w, h, title, o) => Object.assign({ id, x, y, w, h, title, group: true }, o || {});
  const E = (from, to, label, o) => Object.assign({ from, to, label: label || '' }, o || {});
  const s = (...d) => '{{' + d.join(',') + '}}';          // shape template
  const range = a => Math.min(...a).toFixed(3) + ' – ' + Math.max(...a).toFixed(3);
  const slScal = C.layerScalar.filter((v, i) => C.layerTypes[i] === 'sliding');
  const glScal = C.layerScalar.filter((v, i) => C.layerTypes[i] === 'global');

  // per-type constants used by both layer views
  const TY = {
    sliding: { p: 's_', t: C.sl, P: P.sl, n: NS, key: 'W', name: 'sliding-window', shared: false, layer: P.slLayer },
    global: { p: 'g_', t: C.gl, P: P.gl, n: NG, key: 'L', name: 'global', shared: true, layer: P.glLayer },
  };

  // =====================================================================================
  // Decoder layer (sliding-window or global)
  // =====================================================================================
  function layerPart(kind) {
    const y = TY[kind], t = y.t, p = y.p, kk = y.key, HD = t.headDim, KVH = t.kvHeads, Q = t.qDim, KV = t.kvDim;
    const sl = kind === 'sliding';
    const yPlus = 1420, yDot2 = yPlus + 80, yN2 = yPlus + 110, yM = 1680, yP2 = 2100;
    const kx = sl ? 860 : 1055;              // the K projection sits between the K and V columns when it feeds both
    const nodes = [
      N('xin', 825, 96, 560, 34, 'io', 'x<sub>in</sub> ' + s('B', 'S', D) + ' bf16 · residual stream entering layer i'),
      N('dot1', 825, 148, 10, 10, 'dot', ''),
      N('n1', 825, 172, 380, 48, 'op', lbl('RMSNorm · input_layernorm', 'x / rms(x) ⊙ γ [' + D + '] · ε = 1e-6')),
      // query path
      N(p + 'wq', 470, 300, 330, 70, 'gemm', lbl('W<sub>Q</sub> · query projection', 'W [' + D + ' × ' + Q + '] bf16', pm(y.P.wq) + ' params')),
      N(p + 'qv', 470, 405, 330, 40, 'op', lbl('view → ' + s('B', 'S', H, HD))),
      N(p + 'qn', 470, 475, 330, 52, 'op', lbl('q_norm · RMSNorm per head', 'γ [' + HD + '] shared by all 32 heads')),
      N(p + 'qrope', 470, 560, 330, 58, 'op', sl ? lbl('RoPE on all 256 dims of q', '128 pairs · θ = 10,000') : lbl('p-RoPE on 128 of 512 dims of q', '64 of 256 pairs turn · θ = 1,000,000')),
      // key path
      N(p + 'wk', kx, 300, sl ? 300 : 480, 70, 'gemm', sl ? lbl('W<sub>K</sub> · key projection', 'W [' + D + ' × ' + KV + '] bf16', pm(y.P.wk) + ' params')
        : lbl('W<sub>K</sub> · shared key / value projection', 'W [' + D + ' × ' + KV + '] bf16 · there is no W<sub>V</sub>', pm(y.P.wk) + ' params')),
      N(p + 'kv', kx, 405, sl ? 300 : 480, 40, 'op', lbl('view → ' + s('B', 'S', KVH, HD) + (sl ? '' : ' · used twice'))),
      N(p + 'kn', 860, 475, 300, 52, 'op', lbl('k_norm · RMSNorm per head', 'γ [' + HD + ']')),
      N(p + 'krope', 860, 560, 300, 58, 'op', sl ? lbl('RoPE on all 256 dims of k', 'rotated once, before caching') : lbl('p-RoPE on 128 of 512 dims of k', 'dims 0–63 and 256–319 turn')),
      N(p + 'kc', 860, 655, 300, 78, 'mem', sl ? lbl('K cache · last 1,024 positions', s('B', KVH, 'W', HD) + ' bf16', 'append S rows, drop the oldest')
        : lbl('K cache · every position', s('B', KVH, 'L', HD) + ' bf16', 'append S rows each step')),
      // value path
      N(p + 'vn', 1250, 475, 300, 52, 'op', lbl('v_norm · RMSNorm per head', 'no learned γ: scale only')),
      N(p + 'vc', 1250, 655, 300, 78, 'mem', sl ? lbl('V cache · last 1,024 positions', s('B', KVH, 'W', HD) + ' bf16', 'append S rows, drop the oldest')
        : lbl('V cache · every position', s('B', KVH, 'L', HD) + ' bf16', 'no RoPE, no γ: a different tensor from K')),
      // attention core
      NX(p + 'sc', 290, 800, 850, 62, 'mm', lbl('scores = q · K<sup>T</sup> &nbsp;(each KV head serves ' + t.groups + ' query heads)',
        s('B', 'S', H, HD) + ' · ' + s('B', KVH, kk, HD) + '<sup>T</sup> → ' + s('B', 'S', H, kk))),
      N(p + 'mask', 825, 900, 660, 46, 'op', lbl(sl ? 'window mask: key t kept if s − 1024 &lt; t ≤ s &nbsp;·&nbsp; no 1/√d scale' : 'causal mask (prefill) &nbsp;·&nbsp; no 1/√d scale: QK-norm sets the range')),
      N(p + 'smax', 825, 980, 330, 40, 'op', lbl('softmax over ' + (sl ? 'W' : 'L') + ' keys (fp32) → P')),
      N(p + 'pv', 825, 1055, 520, 58, 'mm', lbl('o = P · V', s('B', 'S', H, kk) + ' · ' + s('B', KVH, kk, HD) + ' → ' + s('B', 'S', H, HD))),
      N(p + 'flat', 825, 1150, 300, 40, 'op', lbl('flatten heads → ' + s('B', 'S', Q))),
      N(p + 'wo', 825, 1220, 340, 70, 'gemm', lbl('W<sub>O</sub> · output projection', 'W [' + Q + ' × ' + D + '] bf16', pm(y.P.wo) + ' params')),
      N('postn', 825, 1330, 380, 48, 'op', lbl('RMSNorm · post_attention_layernorm', 'normalizes the attention output · γ [' + D + ']')),
      NX(p + 'note1', 1440, 300, 360, 160, 'note', sl
        ? '<b>Grouped-query attention 32 : 16.</b> Every pair of query heads shares one key/value head of 256 dims. Per token and layer the cache gains 16 × 256 keys and 16 × 256 values: 8,192 values, 16 KiB in bf16. That is 4× what a Llama 3.1 layer stores, but only for the last 1,024 tokens.'
        : '<b>Grouped-query attention 32 : 4, heads of 512.</b> Eight query heads share each key/value head. Per token and layer the cache gains 4 × 512 keys and 4 × 512 values: 4,096 values, 8 KiB in bf16, half a sliding layer’s row, but kept for every token of the context.'),
      sl ? NX(p + 'note2', 1440, 480, 360, 150, 'note', '<b>Sliding window.</b> A query at position s sees keys s − 1,023 … s and nothing older. The cache works as a ring buffer: once 1,024 rows are stored, each new row evicts the oldest. Five of every six layers are like this one, so their memory stops growing at 1,024 tokens.')
        : NX(p + 'note2', 1440, 480, 360, 150, 'note', '<b>One projection, two caches.</b> attention_k_eq_v: the raw key head is used twice. The K branch gets k_norm (with γ) and RoPE; the V branch gets v_norm (no γ) and no rotation. The two cached tensors therefore differ, and transformers and vLLM store both.'),
      NX(p + 'note_dec', 1440, 800, 360, 100, 'note', sl ? '<b>Decode.</b> S = 1: one query row per head reads the W = min(L, 1,024) cached rows. No mask is needed: everything in the buffer is in the window. Cost stops growing at L = 1,024.'
        : '<b>Decode.</b> S = 1: one query row per head reads all L cached rows. No mask is needed. These ten layers are the only part of the model whose cost keeps growing with the context.', { v: 'decode' }),
      NX(p + 'note_pre', 1440, 910, 360, 110, 'note', sl ? '<b>Prefill.</b> S = L: each query row keeps a band of at most 1,024 keys ending at its own position. Kernels skip the key blocks outside the band, so the work is about S × 1,024 per head instead of S² / 2.'
        : '<b>Prefill.</b> S = L: the causal mask keeps token s from seeing keys t &gt; s, so half of the S × L square is computed: S² / 2 per head.', { v: 'prefill' }),
      NX(p + 'note3', 1060, 1325, 640, 60, 'note', '<b>Sandwich norm.</b> Gemma normalizes the sub-block output again before adding it to the residual stream. Llama has no such norm (its post_attention_layernorm is the pre-MLP norm).'),
      // residuals
      N('plus1', 825, yPlus, 36, 36, 'plus', '+'),
      N('dot2', 825, yDot2, 10, 10, 'dot', ''),
      N('n2', 825, yN2, 380, 48, 'op', lbl('RMSNorm · pre_feedforward_layernorm', 'γ [' + D + '] · ε = 1e-6')),
      // MLP
      N('wg', 620, yM, 330, 70, 'gemm', lbl('W<sub>gate</sub> · gate_proj', 'W [' + D + ' × ' + FF + '] bf16', pm(P.mat) + ' params')),
      N('wu', 1030, yM, 330, 70, 'gemm', lbl('W<sub>up</sub> · up_proj', 'W [' + D + ' × ' + FF + '] bf16', pm(P.mat) + ' params')),
      N('act', 825, yM + 120, 440, 52, 'op', lbl('GeGLU: GELU<sub>tanh</sub>(a) ⊙ b', 'elementwise on ' + s('B', 'S', FF))),
      N('wd', 825, yM + 220, 340, 70, 'gemm', lbl('W<sub>down</sub> · down_proj', 'W [' + FF + ' × ' + D + '] bf16', pm(P.mat) + ' params')),
      N('postf', 825, yM + 325, 380, 48, 'op', lbl('RMSNorm · post_feedforward_layernorm', 'normalizes the MLP output · γ [' + D + ']')),
      NX('mnote1', 1300, yM + 100, 500, 110, 'note', '<b>Dense.</b> Every token goes through all ' + F.int(FF) + ' hidden channels, exactly 4 × the width ' + F.int(D) + ': ' + pm(P.mlp) + ' parameters, ' + (P.mlp / y.layer * 100).toFixed(0) + '% of this layer. The MLP is the same in both layer types; only attention differs.'),
      N('plus2', 825, yP2, 36, 36, 'plus', '+'),
      N('lsc', 825, yP2 + 70, 380, 46, 'op', lbl('× layer_scalar', 'one stored bf16 number per layer · ' + range(sl ? slScal : glScal) + ' here')),
      NX('snote', 1060, yP2 + 64, 520, 60, 'note', 'The whole residual stream is multiplied, not just this layer’s update. The next layer’s RMSNorm divides any overall scale back out.'),
      N('xout', 825, yP2 + 150, 560, 34, 'io', 'x<sub>out</sub> ' + s('B', 'S', D) + ' bf16 · to layer i+1'),
    ];
    if (sl) {
      nodes.push(
        N('s_wv', 1250, 300, 300, 70, 'gemm', lbl('W<sub>V</sub> · value projection', 'W [' + D + ' × ' + KV + '] bf16', pm(y.P.wv) + ' params')),
        N('s_vv', 1250, 405, 300, 40, 'op', lbl('view → ' + s('B', 'S', KVH, HD))));
    }
    const groups = [
      G(p + 'g_attn', 200, 250, 1620, 1150, sl ? 'Sliding-window attention · window 1,024 · 32 query heads, 16 KV heads of 256 · QK-norm · RoPE θ 10k on every dim'
        : 'Global attention · whole context · 32 query heads, 4 KV heads of 512 · K = V projection · QK-norm · p-RoPE on 25% of dims'),
      G('g_mlp', 200, 1620, 1620, 445, 'GeGLU MLP · hidden width ' + F.int(FF) + ' · dense, no bias · sandwich-normed'),
    ];
    const edges = [
      E('xin', 'dot1', '', { noArrow: true }),
      E('dot1', 'n1'),
      E('n1', p + 'wq', 'h ' + s('B', 'S', D), { pts: [[825, 236], [470, 236]], lp: [640, 236] }),
      E('n1', p + 'wk', sl ? '' : 'h ' + s('B', 'S', D), { pts: [[825, 236], [kx, 236]], lp: sl ? null : [960, 236] }),
      E(p + 'wq', p + 'qv', s('B', 'S', Q)),
      E(p + 'qv', p + 'qn', ''),
      E(p + 'qn', p + 'qrope', ''),
      E(p + 'wk', p + 'kv', s('B', 'S', KV)),
      E(p + 'kn', p + 'krope', ''),
      E(p + 'krope', p + 'kc', 'write ' + s('B', KVH, 'S', HD), { lp: [860, 637] }),
      E(p + 'vn', p + 'vc', 'write ' + s('B', KVH, 'S', HD), { lp: [1250, 590] }),
      E(p + 'qrope', p + 'sc', 'q ' + s('B', 'S', H, HD), { ta: 470 }),
      E(p + 'kc', p + 'sc', 'read K ' + s('B', KVH, kk, HD), { ta: 860, lp: [860, 767] }),
      E(p + 'sc', p + 'mask', s('B', 'S', H, kk), { fa: 825 }),
      E(p + 'mask', p + 'smax', ''),
      E(p + 'smax', p + 'pv', 'P ' + s('B', 'S', H, kk)),
      E(p + 'vc', p + 'pv', 'read V ' + s('B', KVH, kk, HD), { f: [0.5, 1], t: [1, 0.5], lp: [1250, 960] }),
      E(p + 'pv', p + 'flat', 'o ' + s('B', 'S', H, HD)),
      E(p + 'flat', p + 'wo', s('B', 'S', Q)),
      E(p + 'wo', 'postn', 'attn_out ' + s('B', 'S', D), { lp: [825, 1310] }),
      E('postn', 'plus1', ''),
      E('dot1', 'plus1', 'residual x<sub>in</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, 153], [90, yPlus + 18]], lp: [90, (yPlus + 153) / 2] }),
      E('plus1', 'dot2', 'x<sub>mid</sub> ' + s('B', 'S', D), { noArrow: true, lp: [918, yPlus + 58] }),
      E('dot2', 'n2'),
      E('n2', 'wg', 'h ' + s('B', 'S', D), { pts: [[825, 1600], [620, 1600]], lp: [700, 1600] }),
      E('n2', 'wu', '', { pts: [[825, 1600], [1030, 1600]] }),
      E('wg', 'act', 'a ' + s('B', 'S', FF), { ta: 680, lp: [560, yM + 98] }),
      E('wu', 'act', 'b ' + s('B', 'S', FF), { ta: 970, lp: [1090, yM + 98] }),
      E('act', 'wd', s('B', 'S', FF)),
      E('wd', 'postf', 'mlp_out ' + s('B', 'S', D), { lp: [825, yM + 308] }),
      E('postf', 'plus2', ''),
      E('dot2', 'plus2', 'residual x<sub>mid</sub>', { cls: 'res', f: [0, 0.5], t: [0, 0.5], pts: [[90, yDot2 + 5], [90, yP2 + 18]], lp: [90, (yDot2 + yP2) / 2 + 20] }),
      E('plus2', 'lsc', ''),
      E('lsc', 'xout', ''),
    ];
    if (sl) {
      edges.push(
        E('n1', 's_wv', 'h ' + s('B', 'S', D), { pts: [[825, 236], [1250, 236]], lp: [1080, 236] }),
        E('s_kv', 's_kn', ''),
        E('s_wv', 's_vv', s('B', 'S', KV)),
        E('s_vv', 's_vn', ''));
    } else {
      edges.push(
        E('g_kv', 'g_kn', 'K branch', { fa: 860, lp: [912, 460] }),
        E('g_kv', 'g_vn', 'V branch', { fa: 1250, lp: [1198, 460] }));
    }
    return { nodes, groups, edges };
  }

  // =====================================================================================
  // Model overview
  // =====================================================================================
  function overviewPart() {
    const cacheLabel = '<div class="t">KV cache · all 60 layers</div>' +
      '<div class="m">50 sliding: K, V ' + s('B', 16, 'W', 256) + ' each, W ≤ 1,024</div>' +
      '<div class="m">10 global: K, V ' + s('B', 4, 'L', 512) + ' each</div>' +
      '<div class="m">' + F.si(C.nSl * C.sl.kvBytesTok * WIN, 'B') + ' per sequence (sliding, full) + ' + F.si(C.nGl * C.gl.kvBytesTok, 'B') + ' per token (global)</div>' +
      '<div class="kvm"><div class="kvm-bar"><i></i></div><div class="kvm-t"></div></div>';
    const nodes = [
      N('tok', 420, 40, 420, 40, 'io', 'token ids ' + s('B', 'S') + ' · vocabulary 262,144'),
      N('emb', 420, 105, 420, 70, 'g16', lbl('Embedding lookup × √5376', 'E [262144 × ' + D + '] bf16 · × 73.5 (√5376 in bf16)', pm(P.embed) + ' params, shared with the LM head')),
      N('mix', 420, 205, 420, 40, 'op', lbl('splice image tokens into the sequence (optional)')),
      NX('vis', 700, 80, 330, 100, 'stack', lbl('Vision encoder (optional input)', 'ViT · 27 layers · width 1152 · patch 16', '280 tokens per image → [1152 × 5376] projector')),
      N('stack_sl', 420, 320, 400, 96, 'stack', lbl('Sliding-window layer × 5 <span class="ctr"></span>', 'window 1,024 · GQA 32:16 · head dim 256', pm(P.slLayer) + ' params each · double-click to open')),
      N('stack_gl', 420, 460, 400, 90, 'stack', lbl('Global layer × 1 <span class="ctr"></span>', 'whole context · GQA 32:4 · head dim 512 · K = V', pm(P.glLayer) + ' params · double-click to open')),
      N('fn', 420, 610, 420, 46, 'op', lbl('Final RMSNorm · norm', 'γ [' + D + ']')),
      N('last', 420, 690, 420, 50, 'op', lbl('keep the last position', s('B', 'S', D) + ' → ' + s('B', D))),
      N('head', 420, 775, 420, 70, 'g16', lbl('LM head = embedding table, transposed', 'W = E<sup>T</sup> [' + D + ' × 262144] · tied, no extra weights', '2 × ' + pm(P.embed) + ' FLOPs per token')),
      N('cap', 420, 880, 420, 50, 'op', lbl('final logit soft-cap', 'logits ← 30 · tanh(logits / 30)')),
      N('sample', 420, 965, 420, 56, 'route', lbl('softmax(logits / temperature) → sample', 'defaults: temperature 1.0 · top-p 0.95 · top-k 64')),
      N('next', 420, 1060, 420, 40, 'io', 'next token id ' + s('B')),
      NX('kvbank', 710, 290, 360, 300, 'mem', cacheLabel),
      NX('onote', 710, 625, 360, 170, 'note', '<b>Gemma 4 31B.</b> 60 layers of width 5,376 in a fixed 5 : 1 pattern: layers 5, 11, 17 … 59 are global, the other 50 see only the last 1,024 tokens. The last layer is always global. 30.7B parameters, context 262,144 tokens. A ~0.55B-parameter vision encoder can feed image tokens in; the text decoder is the same either way.'),
    ];
    const groups = [
      G('g_blk', 180, 275, 480, 300, 'Block × 10: layers 6i – 6i+5'),
    ];
    const edges = [
      E('tok', 'emb', s('B', 'S')),
      E('emb', 'mix', ''),
      E('vis', 'mix', '', { cls: 'dash', f: [0.5, 1], t: [1, 0.5] }),
      E('mix', 'stack_sl', 'x<sub>0</sub> ' + s('B', 'S', D), { lp: [420, 262] }),
      E('stack_sl', 'stack_gl', s('B', 'S', D)),
      E('stack_gl', 'stack_sl', 'next block', { cls: 'loop', f: [0, 0.5], t: [0, 0.5], pts: [[198, 505], [198, 368]], lp: [198, 436] }),
      E('stack_gl', 'fn', 'h<sub>59</sub> ' + s('B', 'S', D), { lp: [420, 592] }),
      E('fn', 'last', s('B', 'S', D)),
      E('last', 'head', s('B', D)),
      E('head', 'cap', 'logits ' + s('B', 262144)),
      E('cap', 'sample', ''),
      E('sample', 'next'),
      E('next', 'tok', 'decode loop · position += S', { cls: 'loop', f: [0, 0.5], t: [0, 0.5], pts: [[130, 1080], [130, 60]], lp: [130, 760] }),
      E('stack_sl', 'kvbank', '×50 K/V', { cls: 'dash bi', f: [1, 0.5], t: [0, 78 / 300], lp: [665, 352] }),
      E('stack_gl', 'kvbank', '×10 K/V', { cls: 'dash bi', f: [1, 0.5], t: [0, 215 / 300], lp: [665, 489] }),
    ];
    return { nodes, groups, edges };
  }

  const views = {
    overview: Object.assign(overviewPart(), { W: 1110, H: 1120, title: 'Model overview' }),
    sliding: Object.assign(layerPart('sliding'), { W: 1860, H: 2310, title: 'Sliding-window layer (50 of 60)' }),
    global: Object.assign(layerPart('global'), { W: 1860, H: 2310, title: 'Global layer (10 of 60)' }),
  };
  views.sliding.passthrough = views.global.passthrough = { xin: ['dot1'], plus1: ['dot2'] };
  views.overview.passthrough = {};

  // =====================================================================================
  // Costs (per layer, for the current B, S, L)
  // =====================================================================================
  const COST = {
    xin: () => K.zero(), xout: () => K.zero(),
    n1: c => K.norm(c.T, D), postn: c => K.norm(c.T, D), n2: c => K.norm(c.T, D), postf: c => K.norm(c.T, D),
    plus1: c => K.elt(c.T, D, 1, 2), plus2: c => K.elt(c.T, D, 1, 2),
    lsc: c => Object.assign(K.elt(c.T, D, 1, 1), { w: 2 }),
    wg: c => K.gemm(c.T, D, FF), wu: c => K.gemm(c.T, D, FF),
    act: c => K.elt(c.T, FF, 9, 2),
    wd: c => K.gemm(c.T, FF, D),
  };
  // query-key-head triples actually computed, and K/V rows read per sequence
  const pairsH = (kind, c) => c.B * H * (kind === 'sliding' ? K.pairsW(c, WIN) : K.pairs(c));
  const rowsRead = (kind, c) => (kind === 'sliding' ? Math.min(c.L, c.S + WIN - 1) : c.L);
  const OPS = {};
  ['sliding', 'global'].forEach(kind => {
    const y = TY[kind], t = y.t, p = y.p;
    Object.assign(COST, {
      [p + 'wq']: c => K.gemm(c.T, D, t.qDim),
      [p + 'wk']: c => K.gemm(c.T, D, t.kvDim),
      [p + 'qv']: () => K.zero(), [p + 'kv']: () => K.zero(), [p + 'flat']: () => K.zero(),
      [p + 'qn']: c => K.norm(c.T, t.qDim, t.headDim),
      [p + 'kn']: c => K.norm(c.T, t.kvDim, t.headDim),
      [p + 'vn']: c => K.norm(c.T, t.kvDim, 0),
      [p + 'qrope']: c => ({ flops: 6 * c.T * H * t.rotPairs, w: 0, a: 8 * c.T * H * t.rotPairs }),
      [p + 'krope']: c => ({ flops: 6 * c.T * t.kvHeads * t.rotPairs, w: 0, a: 8 * c.T * t.kvHeads * t.rotPairs }),
      [p + 'kc']: c => ({ flops: 0, w: 0, a: 2 * c.T * t.kvDim }),
      [p + 'vc']: c => ({ flops: 0, w: 0, a: 2 * c.T * t.kvDim }),
      [p + 'sc']: c => ({ flops: 2 * pairsH(kind, c) * t.headDim, w: 0, a: 2 * c.B * rowsRead(kind, c) * t.kvDim + 2 * c.T * t.qDim }),
      [p + 'mask']: c => ({ flops: pairsH(kind, c), w: 0, a: 0 }),
      [p + 'smax']: c => ({ flops: 5 * pairsH(kind, c), w: 0, a: 0 }),
      [p + 'pv']: c => ({ flops: 2 * pairsH(kind, c) * t.headDim, w: 0, a: 2 * c.B * rowsRead(kind, c) * t.kvDim + 2 * c.T * t.qDim }),
      [p + 'wo']: c => K.gemm(c.T, t.qDim, D),
    });
    OPS[kind] = ['n1', p + 'wq', p + 'wk'].concat(kind === 'sliding' ? ['s_wv'] : []).concat([p + 'qn', p + 'kn', p + 'vn', p + 'qrope', p + 'krope', p + 'kc', p + 'vc',
      p + 'sc', p + 'mask', p + 'smax', p + 'pv', p + 'wo', 'postn', 'plus1', 'n2', 'wg', 'wu', 'act', 'wd', 'postf', 'plus2', 'lsc']);
  });
  COST.s_wv = c => K.gemm(c.T, D, C.sl.kvDim);
  COST.s_vv = () => K.zero();
  const CORE = k => ['sc', 'mask', 'smax', 'pv'].map(x => TY[k].p + x);
  function layerOps(kind) { return OPS[kind].slice(); }
  function layerCost(kind, c) { return K.sum(OPS[kind].map(id => COST[id](c))); }
  function coreFlops(kind, c) { return CORE(kind).reduce((a, id) => a + COST[id](c).flops, 0); }
  Object.assign(COST, {
    stack_sl: c => K.scale(layerCost('sliding', c), NS),
    stack_gl: c => K.scale(layerCost('global', c), NG),
    tok: () => K.zero(), next: () => K.zero(), last: () => K.zero(), kvbank: () => K.zero(), mix: () => K.zero(), vis: () => K.zero(),
    emb: c => ({ flops: c.T * D, w: 2 * c.T * D, a: 2 * c.T * D }),
    fn: c => K.norm(c.T, D),
    head: c => K.gemm(c.B, D, V),
    cap: c => K.elt(c.B, V, 3, 1),
    sample: c => K.elt(c.B, V, 5, 1),
  });
  function multiplier(view) {
    if (view === 'sliding') return [NS, 'sliding layers'];
    if (view === 'global') return [NG, 'global layers'];
    return null;
  }

  // =====================================================================================
  // Block descriptions
  // =====================================================================================
  const HF = x => 'model.language_model.layers.{i}.' + x;
  const I = {};
  const RMS = 'Gemma 4 multiplies by γ directly (initialized to 1); Gemma 2 and 3 multiplied by (1 + γ). The norm is computed in fp32 and cast back to bf16.';
  const SANDWICH = 'Gemma keeps both a pre-norm and a post-norm around each sub-block (the “sandwich” layout of Gemma 2 and 3): x = x + RMSNorm(f(RMSNorm(x))).';

  // ---- residual skeleton (shared by both layer types)
  I.xin = {
    title: 'x<sub>in</sub> · residual stream', kind: 'io',
    what: 'The hidden state of every token entering the layer: B sequences × S new tokens × d = 5,376 channels in bf16. ' + SANDWICH + ' After both residual adds the whole stream is multiplied by a stored per-layer scalar.',
    io: { out: [['x', 'B,S,' + D, 'bf16']] },
    notes: ['Decode: S = 1, so the layer sees B vectors of 5,376 values (' + F.si(2 * D, 'B') + ' each).', 'Prefill: S = prompt length.'],
    step: 'Hidden states ' + s('B', 'S', D) + ' enter the layer. A copy goes around attention on the residual path.',
  };
  I.n1 = {
    title: 'RMSNorm · input_layernorm', kind: 'op',
    what: 'Pre-attention RMSNorm: each token vector is divided by its root-mean-square and multiplied by a learned per-channel gain. No mean subtraction, no bias. ' + RMS,
    formula: 'h = x / √(mean(x²) + ε) ⊙ γ, &nbsp;ε = 10<sup>−6</sup>',
    io: { in: [['x', 'B,S,' + D, 'bf16']], out: [['h', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'γ', hf: HF('input_layernorm.weight'), shape: [D], dt: 'bf16' }],
    code: { hf: 'Gemma4RMSNorm (input_layernorm)', ref: 'x * torch.pow(mean(x²) + eps, -0.5) * weight, in fp32' },
    step: 'RMSNorm rescales each token vector; attention reads the normalized copy h.',
  };
  I.postn = {
    title: 'RMSNorm · post_attention_layernorm', kind: 'op',
    what: 'Normalizes the attention output before it is added to the residual stream. In Gemma this norm really sits after attention; in Llama a norm with the same name is the pre-MLP norm. Whatever scale the attention output has, the update written into the stream has an RMS set by γ.',
    formula: 'a = RMSNorm(attn_out) ⊙ γ',
    io: { in: [['attn_out', 'B,S,' + D, 'bf16']], out: [['a', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'γ', hf: HF('post_attention_layernorm.weight'), shape: [D], dt: 'bf16' }],
    code: { hf: 'Gemma4TextDecoderLayer.post_attention_layernorm' },
    step: 'The attention output is normalized again (sandwich norm) before the residual add.',
  };
  I.plus1 = {
    title: 'Residual add after attention', kind: 'plus',
    what: 'x<sub>mid</sub> = x<sub>in</sub> + RMSNorm(attn_out), an elementwise bf16 add.',
    io: { in: [['x<sub>in</sub>', 'B,S,' + D, 'bf16'], ['a', 'B,S,' + D, 'bf16']], out: [['x<sub>mid</sub>', 'B,S,' + D, 'bf16']] },
    code: { hf: 'Gemma4TextDecoderLayer.forward', ref: 'hidden_states = residual + post_attention_layernorm(attn(...))' },
    step: 'The normalized attention output is added to the residual stream: x<sub>mid</sub>.',
  };
  I.n2 = {
    title: 'RMSNorm · pre_feedforward_layernorm', kind: 'op',
    what: 'Pre-MLP RMSNorm, the same form as input_layernorm with its own γ.',
    formula: 'h = x<sub>mid</sub> / √(mean(x<sub>mid</sub>²) + ε) ⊙ γ',
    io: { in: [['x<sub>mid</sub>', 'B,S,' + D, 'bf16']], out: [['h', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'γ', hf: HF('pre_feedforward_layernorm.weight'), shape: [D], dt: 'bf16' }],
    code: { hf: 'Gemma4TextDecoderLayer.pre_feedforward_layernorm' },
    step: 'A second pre-norm prepares the input of the MLP.',
  };
  I.postf = {
    title: 'RMSNorm · post_feedforward_layernorm', kind: 'op',
    what: 'Normalizes the MLP output before the residual add: the second half of the sandwich.',
    formula: 'm = RMSNorm(mlp_out) ⊙ γ',
    io: { in: [['mlp_out', 'B,S,' + D, 'bf16']], out: [['m', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'γ', hf: HF('post_feedforward_layernorm.weight'), shape: [D], dt: 'bf16' }],
    code: { hf: 'Gemma4TextDecoderLayer.post_feedforward_layernorm' },
    step: 'The MLP output is normalized before the residual add.',
  };
  I.plus2 = {
    title: 'Residual add after the MLP', kind: 'plus',
    what: 'x = x<sub>mid</sub> + RMSNorm(mlp_out).',
    io: { in: [['x<sub>mid</sub>', 'B,S,' + D, 'bf16'], ['m', 'B,S,' + D, 'bf16']], out: [['x', 'B,S,' + D, 'bf16']] },
    step: 'Second residual add: x = x<sub>mid</sub> + RMSNorm(mlp_out).',
  };
  I.lsc = {
    title: 'Layer scalar', kind: 'op',
    what: 'Every layer ends by multiplying the whole residual stream by one stored number, layer_scalar. The values in the checkpoint are far from 1: 0.089 and 0.065 for layers 0 and 1, 0.44 to 0.99 in the middle, 0.036 for layer 59. Global layers: ' + range(glScal) + '; sliding layers: ' + range(slScal) + '.',
    formula: 'x<sub>out</sub> = layer_scalar<sub>i</sub> · (x<sub>mid</sub> + RMSNorm(mlp_out))',
    io: { in: [['x', 'B,S,' + D, 'bf16']], out: [['x<sub>out</sub>', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'layer_scalar', hf: HF('layer_scalar'), shape: [1], dt: 'bf16', lookup: true }],
    code: { hf: 'Gemma4TextDecoderLayer.layer_scalar (a buffer stored in the checkpoint)', ref: 'hidden_states *= self.layer_scalar' },
    notes: ['What follows from the code (my reading): the next layer’s input RMSNorm is scale-invariant, so the scalar does not change what that layer reads. It changes the balance between the stream so far and later updates, whose size is set by the post-norm γ. Layer 59’s scalar is undone by the final RMSNorm.',
      'The Parameters tab plots all 60 values.'],
    links: [['Plot all 60 values', 'params']],
    step: 'The whole stream is multiplied by this layer’s stored scalar.',
  };
  I.xout = {
    title: 'x<sub>out</sub> · to the next layer', kind: 'io',
    what: 'The updated residual stream. It enters layer i+1, or the final RMSNorm after layer 59.',
    io: { out: [['x<sub>out</sub>', 'B,S,' + D, 'bf16']] },
    step: 'The layer is done: x<sub>out</sub> ' + s('B', 'S', D) + ' goes to the next layer.',
  };

  // ---- attention, per layer type
  function attnInfo(kind) {
    const y = TY[kind], t = y.t, p = y.p, sl = kind === 'sliding', kk = y.key, HD = t.headDim, KVH = t.kvHeads, Q = t.qDim, KV = t.kvDim, GR = t.groups;
    const which = sl ? 'sliding-window layers (50 of 60)' : 'global layers 5, 11, … 59';
    const occ = (c, b) => 'for B = ' + c.B + (sl ? ' × W = ' + F.int(Math.min(c.L, WIN)) + ' rows (the window caps it)' : ' × L = ' + F.int(c.L) + ' tokens') +
      ' in this layer (× ' + y.n + ' ' + (sl ? 'sliding' : 'global') + ' layers = ' + F.si(b * y.n, 'B') + ').';
    const keys = sl ? 'the W = min(L, 1,024) keys of its window' : 'all L keys';
    const R = M.rope(kind), slow = R.filter(f => f.on).pop();
    const ropeQ = sl
      ? 'Rotary position embedding on all 256 dims of every query head: 128 pairs, pair j turned by p · θ<sub>j</sub> with θ<sub>j</sub> = 10,000<sup>−2j/256</sup>. The fastest pair turns once every 6.3 tokens, the slowest once every ' + F.int(slow.wl) + ' tokens, far more than the 1,024 tokens a window holds.'
      : 'Proportional RoPE (p-RoPE): θ = 1,000,000 and frequencies θ<sup>−2j/512</sup> computed as if the whole 512-dim head were rotated, but only the first 0.25 × 256 = 64 pairs get one. The other 192 pairs have frequency 0. In the rotate_half layout the turning dims are 0–63 and 256–319 of each head; the remaining 384 dims carry no position at all. The slowest turning pair has a wavelength of only ' + F.int(slow.wl) + ' tokens.';
    const ropeNote = sl ? 'transformers rope_type "default"; the layer type picks θ and the head dim.'
      : 'transformers rope_type "proportional" (_compute_proportional_rope_parameters): rope_angles = int(0.25 × 512 / 2) = 64, inv_freq = θ<sup>−(0, 2, …, 126)/512</sup>, then 192 zeros.';
    const pInterp = 'My reading, not from the report: a global layer can match any of 262,144 positions. With only fast pairs turning, position enters its scores as local order, and three quarters of every head compares content alone. The model card says only that p-RoPE and unified keys and values “optimize memory for long contexts”.';
    const out = {};
    out[p + 'wq'] = {
      title: 'W<sub>Q</sub> · query projection', kind: 'gemm',
      what: '32 query heads of ' + HD + ' dims: ' + F.int(Q) + ' outputs per token, ' + (Q / D).toFixed(2) + '× the model width. ' + (sl ? '' : 'Global layers have heads twice as wide as sliding layers, so this is the largest attention matrix in the model.'),
      formula: 'q = h · W<sub>Q</sub> → view [B, S, 32, ' + HD + ']',
      io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['q', 'B,S,' + Q, 'bf16']] },
      weights: [{ n: 'W<sub>Q</sub>', hf: HF('self_attn.q_proj.weight'), shape: [Q, D], dt: 'bf16' }],
      code: { hf: 'Gemma4TextAttention.q_proj', ref: 'query_states = self.q_proj(hidden_states).view(B, S, -1, head_dim)' },
      notes: ['No bias (attention_bias = false).', 'In the ' + which + '.'],
      step: 'W<sub>Q</sub> makes 32 query heads of ' + HD + ' dims: ' + s('B', 'S', Q) + '.',
    };
    out[p + 'qv'] = {
      title: 'View queries per head', kind: 'op',
      what: 'A free reshape: [B, S, ' + F.int(Q) + '] becomes [B, S, 32, ' + HD + ']. No data moves.',
      io: { in: [['q', 'B,S,' + Q, 'bf16']], out: [['q', 'B,S,32,' + HD, 'bf16']] },
      step: 'The queries are viewed as 32 heads of ' + HD + '.',
    };
    out[p + 'qn'] = {
      title: 'QK-norm · q_norm', kind: 'op',
      what: 'RMSNorm over the ' + HD + ' dims of each query head, with one learned γ [' + HD + '] shared by all 32 heads. Because q and k are both normalized, their dot product is bounded, and Gemma 4 drops the usual 1/√d scaling (scaling = 1.0). It replaces the attention-logit soft-capping of Gemma 2.',
      formula: 'q<sub>h</sub> ← q<sub>h</sub> / rms(q<sub>h</sub>) ⊙ γ<sub>q</sub>',
      io: { in: [['q', 'B,S,32,' + HD, 'bf16']], out: [['q', 'B,S,32,' + HD, 'bf16']] },
      weights: [{ n: 'γ<sub>q</sub>', hf: HF('self_attn.q_norm.weight'), shape: [HD], dt: 'bf16' }],
      code: { hf: 'Gemma4TextAttention.q_norm', ref: 'query_states = self.q_norm(query_states)  # before RoPE' },
      step: 'q_norm rescales every query head to unit RMS (times γ).',
    };
    out[p + 'qrope'] = {
      title: sl ? 'RoPE on the query' : 'p-RoPE on the query', kind: 'op',
      what: ropeQ,
      formula: sl ? '(q<sub>j</sub>, q<sub>j+128</sub>) ← R(p · θ<sub>j</sub>) · (q<sub>j</sub>, q<sub>j+128</sub>), &nbsp;j = 0 … 127'
        : '(q<sub>j</sub>, q<sub>j+256</sub>) ← R(p · θ<sub>j</sub>) · (q<sub>j</sub>, q<sub>j+256</sub>) for j &lt; 64; unchanged for j ≥ 64',
      io: { in: [['q', 'B,S,32,' + HD, 'bf16']], out: [['q', 'B,S,32,' + HD, 'bf16']] },
      code: { hf: 'Gemma4TextRotaryEmbedding(layer_type="' + (sl ? 'sliding_attention' : 'full_attention') + '") + apply_rotary_pos_emb', ref: ropeNote },
      notes: (sl ? [] : [pInterp]).concat(['The Attention lab compares the frequencies of both layer types.']),
      links: [['Open the RoPE chart', 'attention']],
      step: sl ? 'RoPE rotates all 128 pairs of each query head by the token’s position (θ = 10,000).' : 'p-RoPE rotates only 64 of the 256 pairs (θ = 1,000,000); 384 dims keep no position.',
    };
    out[p + 'wk'] = {
      title: sl ? 'W<sub>K</sub> · key projection' : 'W<sub>K</sub> · shared key / value projection', kind: 'gemm',
      what: sl ? 'Keys for 16 heads of 256 dims: 4,096 outputs per token. Each key head is shared by 2 query heads.'
        : 'Keys for 4 heads of 512 dims: 2,048 outputs per token. The global layers have no W<sub>V</sub> (attention_k_eq_v = true): this one output is used as the keys and, after its own norm, as the values. Each key/value head is shared by 8 query heads.',
      formula: sl ? 'k = h · W<sub>K</sub> → view [B, S, 16, 256]' : 'k<sub>raw</sub> = h · W<sub>K</sub> → view [B, S, 4, 512]; &nbsp;v<sub>raw</sub> = k<sub>raw</sub>',
      io: { in: [['h', 'B,S,' + D, 'bf16']], out: [[sl ? 'k' : 'k<sub>raw</sub>', 'B,S,' + KV, 'bf16']] },
      weights: [{ n: 'W<sub>K</sub>', hf: HF('self_attn.k_proj.weight'), shape: [KV, D], dt: 'bf16' }],
      code: { hf: 'Gemma4TextAttention.k_proj', ref: sl ? '' : 'value_states = self.v_proj(h) if self.v_proj is not None else key_states' },
      notes: sl ? [] : ['The checkpoint has no v_proj tensor for layers 5, 11, … 59.', 'vLLM loads this matrix into both the K and the V slot of its fused QKV GEMM, so it computes the product twice and keeps the usual kernel shape.',
        'Saves ' + pm(C.d * KV) + ' parameters per global layer compared with a separate W<sub>V</sub>.'],
      step: sl ? 'W<sub>K</sub> makes 16 key heads of 256 dims: ' + s('B', 'S', KV) + '.' : 'W<sub>K</sub> makes 4 heads of 512 dims ' + s('B', 'S', KV) + ', used for both keys and values.',
    };
    out[p + 'kv'] = {
      title: 'View keys per head', kind: 'op',
      what: 'A free reshape of the ' + F.int(KV) + ' key outputs to [B, S, ' + KVH + ', ' + HD + '].' + (sl ? '' : ' In global layers this one tensor feeds two branches: k_norm → RoPE → K cache, and v_norm → V cache.'),
      io: { in: [['k', 'B,S,' + KV, 'bf16']], out: [['k', 'B,S,' + KVH + ',' + HD, 'bf16']] },
      step: 'The keys are viewed as ' + KVH + ' heads of ' + HD + (sl ? '.' : '; the same tensor also becomes the values.'),
    };
    out[p + 'kn'] = {
      title: 'QK-norm · k_norm', kind: 'op',
      what: 'RMSNorm over the ' + HD + ' dims of each key head with a learned γ [' + HD + ']. Applied before RoPE, so the cached keys are normalized and rotated.',
      formula: 'k<sub>h</sub> ← k<sub>h</sub> / rms(k<sub>h</sub>) ⊙ γ<sub>k</sub>',
      io: { in: [['k', 'B,S,' + KVH + ',' + HD, 'bf16']], out: [['k', 'B,S,' + KVH + ',' + HD, 'bf16']] },
      weights: [{ n: 'γ<sub>k</sub>', hf: HF('self_attn.k_norm.weight'), shape: [HD], dt: 'bf16' }],
      code: { hf: 'Gemma4TextAttention.k_norm' },
      step: 'k_norm rescales every key head.',
    };
    out[p + 'krope'] = {
      title: sl ? 'RoPE on the key' : 'p-RoPE on the key', kind: 'op',
      what: 'The same rotation as for the query, at the key token’s own position' + (sl ? ', on all 256 dims.' : ', on dims 0–63 and 256–319 only.') + ' Keys are rotated once before caching. Because both sides are rotated, the score depends only on how far apart the two tokens are.',
      io: { in: [['k', 'B,S,' + KVH + ',' + HD, 'bf16']], out: [['k rotated', 'B,S,' + KVH + ',' + HD, 'bf16']] },
      code: { hf: 'apply_rotary_pos_emb' },
      step: 'RoPE rotates the keys by their positions.',
    };
    out[p + 'kc'] = {
      title: sl ? 'K cache · sliding window' : 'K cache', kind: 'mem',
      what: sl ? 'A ring buffer of the last 1,024 positions: 16 heads × 256 bf16 values = 8 KiB per token, at most ' + F.si(WIN * KV * 2, 'B') + ' per sequence in this layer. Once full, each new row evicts the oldest; a query never needs anything older than 1,023 tokens back.'
        : 'Every position of the context, rotated keys of 4 heads × 512 dims: 2,048 bf16 values = 4 KiB per token in this layer. Of the 60 layers, only these 10 keep growing with the context.',
      io: { in: [['append k', 'B,' + KVH + ',S,' + HD, 'bf16']], out: [['read', 'B,' + KVH + ',' + kk + ',' + HD, 'bf16']] },
      code: { hf: sl ? 'DynamicSlidingWindowLayer.update' : 'DynamicLayer.update', ref: sl ? 'keeps full_key_states[:, :, -sliding_window + 1:, :]: 1,023 rows between steps, 1,024 with the new token' : 'past_key_values.update(key_states, value_states, layer_idx)' },
      notes: sl ? ['K + V of a sliding layer: 16 KiB per token, capped at 1,024 tokens = ' + F.si(WIN * C.sl.kvBytesTok, 'B') + ' per sequence. All 50 sliding layers together: ' + F.si(NS * WIN * C.sl.kvBytesTok, 'B') + ' per sequence, at any context length.']
        : ['K + V of a global layer: 8 KiB per token; all 10 together ' + F.si(NG * C.gl.kvBytesTok, 'B') + ' per token. At 262,144 tokens that is ' + F.si(NG * C.gl.kvBytesTok * C.maxPos, 'B') + ' per sequence.'],
      cache: c => 2 * c.B * (sl ? Math.min(c.L, WIN) : c.L) * KV, occ,
      links: [['Compare the two caches', 'attention']],
      step: sl ? 'The new key rows go into the ring buffer; past 1,024 rows the oldest is dropped.' : 'The new key rows are appended to the K cache.',
    };
    out[p + 'vn'] = {
      title: 'v_norm · RMSNorm without a gain', kind: 'op',
      what: 'Every value head is rescaled to unit RMS over its ' + HD + ' dims. There is no learned γ (with_scale = False), so this norm has no parameters.' + (sl ? '' : ' In global layers its input is the raw key tensor: V = v_norm(k<sub>raw</sub>), while K = RoPE(k_norm(k<sub>raw</sub>)). Values are not rotated.'),
      formula: 'v<sub>h</sub> ← v<sub>h</sub> / √(mean(v<sub>h</sub>²) + ε)',
      io: { in: [[sl ? 'v' : 'k<sub>raw</sub>', 'B,S,' + KVH + ',' + HD, 'bf16']], out: [['v', 'B,S,' + KVH + ',' + HD, 'bf16']] },
      code: { hf: 'Gemma4TextAttention.v_norm', ref: 'Gemma4RMSNorm(head_dim, eps, with_scale=False)' },
      step: sl ? 'v_norm rescales each value head to unit RMS; it has no weights.' : 'The same raw tensor, normalized without γ and not rotated, becomes the values.',
    };
    out[p + 'vc'] = {
      title: sl ? 'V cache · sliding window' : 'V cache', kind: 'mem',
      what: sl ? 'The value rows of the last 1,024 positions: 8 KiB per token, the same ring buffer as the K cache.'
        : 'The value rows of every position: 4 heads × 512 = 4 KiB per token. Although K and V come from one projection, the cached tensors differ: K carries γ<sub>k</sub> and the rotation, V carries neither. transformers and vLLM both store K and V separately, so the shared projection saves weights and one GEMM, not cache.',
      io: { in: [['append v', 'B,' + KVH + ',S,' + HD, 'bf16']], out: [['read', 'B,' + KVH + ',' + kk + ',' + HD, 'bf16']] },
      code: { hf: 'past_key_values.update(key_states, value_states, layer_idx)' },
      notes: sl ? [] : ['Inferred, not implemented anywhere I checked: since K = RoPE(γ<sub>k</sub> ⊙ V), an engine could cache V alone and rebuild K while reading it (one multiply by γ, one rotation of 128 dims). That would halve the global cache to 4 KiB per token per layer.'],
      cache: c => 2 * c.B * (sl ? Math.min(c.L, WIN) : c.L) * KV, occ,
      step: sl ? 'The new value rows go into the ring buffer.' : 'The normalized, unrotated rows go into the V cache.',
    };
    out[p + 'sc'] = {
      title: sl ? 'Scores q · K<sup>T</sup> inside the window' : 'Scores q · K<sup>T</sup> over the whole context', kind: 'mm',
      what: 'Every query head takes a ' + HD + '-dim dot product with ' + keys + ' of its KV head. Query heads 0–' + (GR - 1) + ' read KV head 0, heads ' + GR + '–' + (2 * GR - 1) + ' read KV head 1, and so on.' +
        (sl ? ' A windowed kernel skips the key blocks outside the band, so per query the work stops growing at 1,024 keys.' : ' These are the only scores in the model that span the full context.'),
      formula: 'scores<sub>b,h,s,t</sub> = q<sub>b,h,s</sub> · k<sub>b,⌊h/' + GR + '⌋,t</sub>' + (sl ? ', &nbsp;s − 1024 &lt; t ≤ s' : ', &nbsp;t ≤ s'),
      io: { in: [['q', 'B,S,32,' + HD, 'bf16'], ['K cache', 'B,' + KVH + ',' + kk + ',' + HD, 'bf16']], out: [['scores', 'B,S,32,' + kk, 'fp32']] },
      code: { hf: 'eager / SDPA / flash attention', ref: 'flash_attention(..., sliding_window=' + (sl ? '1024' : 'None') + ', scaling=1.0)' },
      notes: ['Together with P · V, the only work in the layer that depends on the context length.', 'Prefill costs count only the computed part: ' + (sl ? 'the band of at most 1,024 keys per query.' : 'the causal triangle.')],
      step: 'Scores: each of the 32 query heads compares itself with ' + (sl ? 'the ≤ 1,024 keys of its window' : 'all L cached keys') + ' → ' + s('B', 'S', H, kk) + '.',
    };
    out[p + 'mask'] = {
      title: sl ? 'Window mask, no scaling' : 'Causal mask, no scaling', kind: 'op',
      what: (sl ? 'Key t is kept for query s only if s − 1,024 &lt; t ≤ s: the token itself and the 1,023 before it. In decode the ring buffer already holds exactly those rows, so nothing is masked.'
        : 'In prefill, keys after the query position get −∞. A decode query is the newest token and may see all L keys, so decode needs no mask.') +
        ' There is no multiplication by 1/√' + HD + ': scaling = 1.0, because QK-norm already fixes the size of q and k. There is no logit soft-capping inside attention either.',
      formula: sl ? 'scores ← scores + mask<sub>window</sub>' : 'scores ← scores + mask<sub>causal</sub>',
      io: { in: [['scores', 'B,S,32,' + kk, 'fp32']], out: [['scores', 'B,S,32,' + kk, 'fp32']] },
      code: { hf: 'masking_utils.sliding_window_overlay', ref: sl ? 'kv_idx > q_idx - sliding_window (on top of the causal mask)' : 'causal_mask_function' },
      notes: ['Image tokens attend to each other in both directions within one image (use_bidirectional_attention = "vision"); text stays causal.'],
      step: sl ? 'The window mask keeps the last 1,024 keys; no 1/√d scale.' : 'Causal mask in prefill; no 1/√d scale.',
    };
    out[p + 'smax'] = {
      title: 'Softmax over keys', kind: 'op',
      what: 'Normalizes each query-head row over its ' + (sl ? 'W' : 'L') + ' keys, in fp32. Fused kernels compute it online with a running max and sum, so the probability matrix never exists in memory.',
      formula: 'P<sub>t</sub> = exp(scores<sub>t</sub> − max) / Σ<sub>t′</sub> exp(scores<sub>t′</sub> − max)',
      io: { in: [['scores', 'B,S,32,' + kk, 'fp32']], out: [['P', 'B,S,32,' + kk, 'bf16']] },
      step: 'Softmax turns each row of scores into attention probabilities P.',
    };
    out[p + 'pv'] = {
      title: 'P · V', kind: 'mm',
      what: 'Each query head takes a probability-weighted sum of the ' + HD + '-dim values of its KV head. The V cache is read in the same pass as the K cache in a fused kernel.',
      formula: 'o<sub>b,h,s</sub> = Σ<sub>t</sub> P<sub>b,h,s,t</sub> · v<sub>b,⌊h/' + GR + '⌋,t</sub>',
      io: { in: [['P', 'B,S,32,' + kk, 'bf16'], ['V cache', 'B,' + KVH + ',' + kk + ',' + HD, 'bf16']], out: [['o', 'B,S,32,' + HD, 'bf16']] },
      code: { hf: 'attn_output = torch.matmul(attn_weights, value_states)' },
      step: 'P · V gives each head’s output ' + s('B', 'S', H, HD) + '.',
    };
    out[p + 'flat'] = {
      title: 'Flatten heads', kind: 'op',
      what: '[B, S, 32, ' + HD + '] becomes [B, S, ' + F.int(Q) + ']. A free reshape that lines the heads up for the output projection.',
      io: { in: [['o', 'B,S,32,' + HD, 'bf16']], out: [['o', 'B,S,' + Q, 'bf16']] },
      step: 'The 32 head outputs are concatenated → ' + s('B', 'S', Q) + '.',
    };
    out[p + 'wo'] = {
      title: 'W<sub>O</sub> · output projection', kind: 'gemm',
      what: 'Mixes the 32 head outputs back into the residual width: ' + F.int(Q) + ' → 5,376.',
      formula: 'attn_out = o · W<sub>O</sub>',
      io: { in: [['o', 'B,S,' + Q, 'bf16']], out: [['attn_out', 'B,S,' + D, 'bf16']] },
      weights: [{ n: 'W<sub>O</sub>', hf: HF('self_attn.o_proj.weight'), shape: [D, Q], dt: 'bf16' }],
      code: { hf: 'Gemma4TextAttention.o_proj' },
      step: 'W<sub>O</sub> projects the heads back to the model width → ' + s('B', 'S', D) + '.',
    };
    if (sl) {
      out.s_wv = {
        title: 'W<sub>V</sub> · value projection', kind: 'gemm',
        what: 'Values for the same 16 KV heads of 256 dims: 4,096 outputs per token. Sliding layers keep a separate value projection; only the global layers share K and V.',
        formula: 'v = h · W<sub>V</sub> → view [B, S, 16, 256]',
        io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['v', 'B,S,' + KV, 'bf16']] },
        weights: [{ n: 'W<sub>V</sub>', hf: HF('self_attn.v_proj.weight'), shape: [KV, D], dt: 'bf16' }],
        code: { hf: 'Gemma4TextAttention.v_proj' },
        step: 'W<sub>V</sub> makes 16 value heads of 256 dims: ' + s('B', 'S', KV) + '.',
      };
      out.s_vv = {
        title: 'View values per head', kind: 'op',
        what: 'A free reshape of the 4,096 value outputs to [B, S, 16, 256].',
        io: { in: [['v', 'B,S,' + KV, 'bf16']], out: [['v', 'B,S,16,256', 'bf16']] },
        step: 'The values are viewed as 16 heads of 256.',
      };
    }
    out[p + 'g_attn'] = {
      title: sl ? 'Sliding-window attention' : 'Global attention', kind: 'group',
      what: sl ? 'Softmax attention restricted to the last 1,024 tokens, with 32 query heads and 16 key/value heads of 256 dims. QK-norm on queries and keys, a gain-free norm on values, full RoPE with θ = 10,000, no 1/√d scaling, no bias. 50 of the 60 layers are like this.'
        : 'Softmax attention over the whole context with 32 query heads and 4 key/value heads of 512 dims. The key projection doubles as the value projection. QK-norm, a gain-free value norm, p-RoPE on a quarter of each head, no 1/√d scaling, no bias. Layers 5, 11, … 59.',
      notes: [pm(y.P.attn) + ' parameters per layer: W<sub>Q</sub> and W<sub>O</sub> are ' + F.int(D) + ' × ' + F.int(Q) + ', W<sub>K</sub>' + (sl ? ' and W<sub>V</sub> are ' : ' is ') + F.int(D) + ' × ' + F.int(KV) + '.',
        'Cache: ' + F.si(t.kvBytesTok, 'B') + ' per token' + (sl ? ', for the last 1,024 tokens only.' : ', for every token.')],
      links: [['Open the Attention lab', 'attention']],
    };
    return out;
  }
  Object.assign(I, attnInfo('sliding'), attnInfo('global'));

  // ---- MLP
  const mlpW = (n, hf, shp) => [{ n, hf: HF(hf), shape: shp, dt: 'bf16' }];
  I.wg = {
    title: 'W<sub>gate</sub> · gate projection', kind: 'gemm',
    what: 'The first half of GeGLU: projects each token from 5,376 to 21,504 channels. Its output goes through GELU and then gates the up projection channel by channel.',
    formula: 'a = h · W<sub>gate</sub>',
    io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['a', 'B,S,' + FF, 'bf16']] },
    weights: mlpW('W<sub>gate</sub>', 'mlp.gate_proj.weight', [FF, D]),
    code: { hf: 'Gemma4TextMLP.gate_proj' },
    notes: ['Engines usually fuse gate and up into one GEMM with ' + F.int(2 * FF) + ' outputs.'],
    step: 'Gate and up projections widen every token to 21,504 channels.',
  };
  I.wu = {
    title: 'W<sub>up</sub> · up projection', kind: 'gemm',
    what: 'The second half of GeGLU: the same shape as the gate projection. Its output carries the values that the gate lets through.',
    formula: 'b = h · W<sub>up</sub>',
    io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['b', 'B,S,' + FF, 'bf16']] },
    weights: mlpW('W<sub>up</sub>', 'mlp.up_proj.weight', [FF, D]),
    code: { hf: 'Gemma4TextMLP.up_proj' },
    step: 'Up projection ' + s('B', 'S', FF) + '.',
  };
  I.act = {
    title: 'GeGLU activation', kind: 'op',
    what: 'GELU(a) ⊙ b, elementwise over 21,504 channels, with the tanh approximation of GELU (hidden_activation = "gelu_pytorch_tanh"). Llama uses SiLU in the same place (SwiGLU).',
    formula: 'g = GELU<sub>tanh</sub>(a) ⊙ b, &nbsp;GELU<sub>tanh</sub>(a) = ½ a (1 + tanh(√(2/π) (a + 0.044715 a³)))',
    io: { in: [['a', 'B,S,' + FF, 'bf16'], ['b', 'B,S,' + FF, 'bf16']], out: [['g', 'B,S,' + FF, 'bf16']] },
    code: { hf: 'Gemma4TextMLP.forward', ref: 'down_proj(act_fn(gate_proj(x)) * up_proj(x))' },
    step: 'GeGLU: GELU(a) ⊙ b.',
  };
  I.wd = {
    title: 'W<sub>down</sub> · down projection', kind: 'gemm',
    what: 'Projects the 21,504 gated channels back to the model width.',
    formula: 'mlp_out = g · W<sub>down</sub>',
    io: { in: [['g', 'B,S,' + FF, 'bf16']], out: [['mlp_out', 'B,S,' + D, 'bf16']] },
    weights: mlpW('W<sub>down</sub>', 'mlp.down_proj.weight', [D, FF]),
    code: { hf: 'Gemma4TextMLP.down_proj' },
    step: 'W<sub>down</sub> projects back to 5,376 → ' + s('B', 'S', D) + '.',
  };

  // ---- overview
  I.tok = {
    title: 'Token ids', kind: 'io',
    what: 'B sequences of S token ids from a vocabulary of 262,144 entries, shared by all Gemma 4 sizes. Prefill feeds the whole prompt (S = prompt length). Each decode step feeds one new token per sequence (S = 1).',
    io: { out: [['tokens', 'B,S', 'int64']] },
    step: 'Token ids ' + s('B', 'S') + ' enter the model.',
  };
  I.emb = {
    title: 'Embedding × √d', kind: 'g16',
    what: 'A lookup table [262,144 × 5,376] in bf16: each id selects one row, which is then multiplied by √5,376 ≈ 73.3 (73.5 after the cast to bf16). The same table, transposed, is the LM head. At 1.41B parameters it is 4.6% of the model.',
    formula: 'x<sub>0</sub> = E[id] · √5376',
    io: { in: [['tokens', 'B,S', 'int64']], out: [['x<sub>0</sub>', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'E', hf: 'model.language_model.embed_tokens.weight', shape: [V, D], dt: 'bf16', lookup: true }],
    code: { hf: 'Gemma4TextScaledWordEmbedding', ref: 'embed_scale = hidden_size ** 0.5, cast to the weight dtype' },
    step: 'Each id picks its 5,376-dim row, scaled by √5376 → ' + s('B', 'S', D) + '.',
  };
  I.vis = {
    title: 'Vision encoder (optional)', kind: 'stack',
    what: 'Images are encoded by a 27-layer ViT of width 1,152 with 16-pixel patches, pooled to 280 soft tokens per image by default, and projected into the text width by embed_vision [1,152 → 5,376]. About 0.58B parameters with the projector. This explorer follows the text decoder only.',
    weights: [{ n: 'projector', hf: 'model.embed_vision.embedding_projection.weight', shape: [D, 1152], dt: 'bf16' }],
    code: { hf: 'Gemma4VisionModel + Gemma4MultimodalEmbedder' },
    step: 'Optional: image tokens from the vision encoder are spliced into the sequence.',
  };
  I.mix = {
    title: 'Splice image tokens', kind: 'op',
    what: 'Positions holding the image placeholder token are overwritten with the projected vision tokens. From here on the decoder sees one sequence of 5,376-dim vectors. Inside each image the tokens attend to each other in both directions.',
    io: { in: [['x<sub>0</sub>', 'B,S,' + D, 'bf16']], out: [['x<sub>0</sub>', 'B,S,' + D, 'bf16']] },
    step: 'Image tokens, if any, replace their placeholders.',
  };
  I.stack_sl = {
    title: 'Sliding-window layers', kind: 'stack',
    what: 'Five of every six layers: attention over the last 1,024 tokens only, 32 query heads and 16 KV heads of 256, followed by the GeGLU MLP. ' + pm(P.slLayer) + ' parameters each. Double-click to open.',
    io: { in: [['x', 'B,S,' + D, 'bf16']], out: [['x', 'B,S,' + D, 'bf16']] },
    links: [['Open the sliding-window layer', 'sliding']], multiplier: 'all 50 sliding layers',
    step: 'Five sliding-window layers: each attends to the last 1,024 tokens and keeps a capped cache.',
  };
  I.stack_gl = {
    title: 'Global layer', kind: 'stack',
    what: 'Every sixth layer (5, 11, … 59): attention over the whole context with 4 KV heads of 512, keys and values from one projection, p-RoPE. ' + pm(P.glLayer) + ' parameters each. The last layer of the model is always global.',
    io: { in: [['x', 'B,S,' + D, 'bf16']], out: [['x', 'B,S,' + D, 'bf16']] },
    links: [['Open the global layer', 'global']], multiplier: 'all 10 global layers',
    step: 'One global layer: attention over the whole context. Its cache grows with every token.',
  };
  I.kvbank = {
    title: 'KV cache', kind: 'mem',
    what: 'Everything carried from one decode step to the next. The 50 sliding layers hold at most 1,024 rows each: ' + F.si(NS * WIN * C.sl.kvBytesTok, 'B') + ' per sequence once the context passes 1,024 tokens, and no more after that. The 10 global layers add ' + F.si(NG * C.gl.kvBytesTok, 'B') + ' per token without limit. Past about 10,000 tokens most of the cache is global.',
    io: { out: [['sliding K, V (×50)', 'B,16,W,256', 'bf16'], ['global K, V (×10)', 'B,4,L,512', 'bf16']] },
    cache: c => M.cacheBytes(c.B, c.L),
    occ: c => 'in total for B = ' + c.B + ' × L = ' + F.int(c.L) + ' tokens: ' + F.si(M.slBytes(c.B, c.L), 'B') + ' sliding + ' + F.si(M.glBytes(c.B, c.L), 'B') + ' global.',
    links: [['KV cache versus context', 'memory'], ['Sliding versus global', 'attention']],
    step: 'The KV cache: a capped ring buffer in each sliding layer, a growing cache in each global layer.',
  };
  I.fn = {
    title: 'Final RMSNorm', kind: 'op',
    what: 'RMSNorm on the output of layer 59, before the LM head. Being scale-invariant, it also undoes layer 59’s layer_scalar.',
    io: { in: [['h<sub>59</sub>', 'B,S,' + D, 'bf16']], out: [['h', 'B,S,' + D, 'bf16']] },
    weights: [{ n: 'γ', hf: 'model.language_model.norm.weight', shape: [D], dt: 'bf16' }],
    step: 'Final RMSNorm.',
  };
  I.last = {
    title: 'Keep the last position', kind: 'op',
    what: 'Only the last position of each sequence is needed to predict the next token. A prefill therefore yields one next-token distribution per sequence, just like a decode step.',
    io: { in: [['h', 'B,S,' + D, 'bf16']], out: [['h', 'B,' + D, 'bf16']] },
    code: { hf: 'logits_to_keep', ref: 'hidden_states[:, -1:, :]' },
    step: 'Only the last position is needed to predict the next token → ' + s('B', D) + '.',
  };
  I.head = {
    title: 'LM head (tied)', kind: 'g16',
    what: 'Projects the final hidden state onto the 262,144-entry vocabulary using the embedding table itself, transposed (tie_word_embeddings = true). There is no lm_head tensor in the checkpoint; the GEMM still costs 2 × 5,376 × 262,144 = ' + F.si(2 * P.embed, 'FLOP') + ' per token and reads the whole ' + F.si(2 * P.embed, 'B') + ' table every step.',
    formula: 'logits = h · E<sup>T</sup>',
    io: { in: [['h', 'B,' + D, 'bf16']], out: [['logits', 'B,262144', 'fp32']] },
    weights: [{ n: 'E (shared)', hf: 'model.language_model.embed_tokens.weight', shape: [V, D], dt: 'bf16' }],
    code: { hf: 'Gemma4ForConditionalGeneration.lm_head', ref: '_tied_weights_keys: lm_head.weight → embed_tokens.weight' },
    step: 'The tied LM head scores all 262,144 tokens → logits ' + s('B', 262144) + '.',
  };
  I.cap = {
    title: 'Final logit soft-capping', kind: 'op',
    what: 'Squashes every logit smoothly into (−30, 30): logits near 0 pass unchanged, large ones saturate. Gemma 2 introduced it; Gemma 4 keeps this final cap (final_logit_softcapping = 30) but has none inside attention.',
    formula: 'logits ← 30 · tanh(logits / 30)',
    io: { in: [['logits', 'B,262144', 'fp32']], out: [['logits', 'B,262144', 'fp32']] },
    code: { hf: 'Gemma4ForConditionalGeneration.forward', ref: 'logits = tanh(logits / softcap) * softcap' },
    step: 'Soft-capping squashes the logits into (−30, 30).',
  };
  I.sample = {
    title: 'Sampling', kind: 'route',
    what: 'logits → softmax with a temperature → top-k and top-p filtering → one token id per sequence. generation_config.json and the model card recommend temperature 1.0, top-p 0.95, top-k 64.',
    io: { in: [['logits', 'B,262144', 'fp32']], out: [['token', 'B', 'int64']] },
    code: { hf: 'GenerationMixin' },
    step: 'One token is sampled per sequence.',
  };
  I.next = {
    title: 'Next token', kind: 'io',
    what: 'The new token is appended to each sequence. The next decode step feeds it back in; every layer appends one K/V row, and the 50 sliding layers drop their oldest row once they hold 1,024.',
    io: { out: [['token', 'B', 'int64']] },
    step: 'The new token ' + s('B') + ' is ready.',
  };

  // ---- groups
  I.g_mlp = {
    title: 'GeGLU MLP', kind: 'group',
    what: 'The feed-forward half of every layer, identical in both layer types: gate and up projections to 21,504 channels, GELU(gate) ⊙ up, a down projection back to 5,376, then the post-feedforward norm.',
    notes: [pm(P.mlp) + ' parameters per layer, ' + (60 * P.mlp / P.total * 100).toFixed(1) + '% of the model.'],
  };
  I.g_blk = {
    title: 'The 5 : 1 block', kind: 'group',
    what: 'Gemma 4 31B repeats one 6-layer block ten times: five sliding-window layers, then one global layer. The layer types come from layer_types in config.json; configuration_gemma4.py also forces the last layer to be global.',
  };

  // =====================================================================================
  // Walkthroughs
  // =====================================================================================
  function steps(view) {
    if (view === 'overview') return [['tok'], ['emb'], ['vis', 'mix'], ['stack_sl'], ['stack_gl'], ['kvbank'], ['fn'], ['last'], ['head'], ['cap'], ['sample'], ['next'], { ids: ['tok'], loop: true }];
    const p = TY[view].p;
    const v = view === 'sliding' ? [['s_wv'], ['s_vv'], ['s_vn'], ['s_vc']] : [['g_vn'], ['g_vc']];
    return [['xin'], ['n1'], [p + 'wq'], [p + 'qv'], [p + 'qn'], [p + 'qrope'], [p + 'wk'], [p + 'kv'], [p + 'kn'], [p + 'krope'], [p + 'kc']].concat(v, [
      [p + 'sc'], [p + 'mask'], [p + 'smax'], [p + 'pv'], [p + 'flat'], [p + 'wo'], ['postn'], ['plus1'], ['n2'], ['wg', 'wu'], ['act'], ['wd'], ['postf'], ['plus2'], ['lsc'], ['xout']]);
  }

  const headline = { overview: 'Gemma 4 31B at a glance', sliding: 'Sliding-window layer', global: 'Global layer' };
  const intro = {
    overview: 'Gemma 4 31B is a dense decoder-only transformer whose 60 layers come in two kinds: 50 attend only to the last 1,024 tokens, 10 attend to everything. Every token uses all ' + pm(P.total) + ' parameters. Click a block for its description, shapes and cost; double-click a layer stack to open it.',
    sliding: 'One of the 50 sliding-window layers (all layers except 5, 11, … 59). Sandwich norms: x = x + RMSNorm(Attention(RMSNorm(x))), then x = x + RMSNorm(MLP(RMSNorm(x))), then x ×= layer_scalar. W is the number of keys a query sees: min(L, 1,024). Switch Shapes to Numbers to see the sizes for the current batch and context.',
    global: 'One of the 10 global layers (5, 11, … 59). Same skeleton as the sliding layer, but attention covers the whole context with 4 wide KV heads, the key projection doubles as the value projection, and only a quarter of each head is rotated. The MLP is identical.',
  };
  function tiles(v, c) {
    if (v === 'overview') {
      return [[pm(P.total), 'parameters, all used by every token'], [F.si(P.bytes, 'B'), 'weights in bf16'],
        ['50 + 10', 'sliding + global layers'], [F.si(M.cacheBytes(c.B, c.L), 'B'), 'KV cache at the current B and L']];
    }
    const lc = layerCost(v, c), layer = TY[v].layer, t = TY[v].t;
    const kv = c.B * (v === 'sliding' ? Math.min(c.L, WIN) : c.L) * t.kvBytesTok;
    return [[pm(layer), 'parameters per layer'], [(P.mlp / layer * 100).toFixed(0) + '%', 'of them in the MLP'],
      [F.si(lc.flops, 'FLOP'), 'this layer, current settings'], [F.si(kv, 'B'), 'K + V cache of this layer']];
  }
  const SLI = C.layerTypes.map((t, i) => i).filter(i => C.layerTypes[i] === 'sliding');
  function counter(id, t) {
    if (id === 'stack_gl') { const i = Math.min(NG - 1, Math.floor(t * NG)); return 'layer ' + C.globalIdx[i]; }
    const i = Math.min(NS - 1, Math.floor(t * NS)); return 'layer ' + SLI[i];
  }

  window.GM4_GRAPH = { views, info: I, cost: COST, steps, intro, headline, tiles, counter, multiplier, layerCost, layerOps, coreFlops, TY };
})();
