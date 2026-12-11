/* Gemma 4 31B inference explorer: model constants, parameter counts, cache and cost model, formatting.
   Sources: google/gemma-4-31B-it config.json (text_config), generation_config.json and the two safetensors headers
   (tensor names, shapes, the 60 layer_scalar values), transformers src/transformers/models/gemma4/modeling_gemma4.py,
   configuration_gemma4.py, modeling_rope_utils.py (_compute_proportional_rope_parameters), cache_utils.py and
   masking_utils.py, vLLM vllm/model_executor/models/gemma4.py, and the Gemma 4 Technical Report (arXiv 2607.02770). */
(function () {
  'use strict';

  // ------------------------------------------------------------------ config.json, text_config
  const C = {
    name: '31B', d: 5376, layers: 60, heads: 32, vocab: 262144, ff: 21504, eps: 1e-6, maxPos: 262144,
    window: 1024,                       // sliding_window
    softcap: 30,                        // final_logit_softcapping
    temp: 1.0, topP: 0.95, topK: 64,    // generation_config.json
    // sliding_attention layers: head_dim 256, num_key_value_heads 16, rope default θ = 10,000 on all dims
    sl: { kvHeads: 16, headDim: 256, theta: 10000, partial: 1 },
    // full_attention layers: global_head_dim 512, num_global_key_value_heads 4, attention_k_eq_v,
    // rope "proportional", θ = 1,000,000, partial_rotary_factor 0.25
    gl: { kvHeads: 4, headDim: 512, theta: 1e6, partial: 0.25 },
  };
  C.layerTypes = Array.from({ length: C.layers }, (_, i) => ((i + 1) % 6 === 0 ? 'global' : 'sliding'));
  C.globalIdx = C.layerTypes.map((t, i) => (t === 'global' ? i : -1)).filter(i => i >= 0);   // 5, 11, … 59
  C.nGl = C.globalIdx.length;            // 10
  C.nSl = C.layers - C.nGl;              // 50
  C.embScale = Math.sqrt(C.d);           // 73.32, stored as 73.5 once cast to bf16
  [C.sl, C.gl].forEach(t => {
    t.qDim = C.heads * t.headDim;        // 8,192 / 16,384
    t.kvDim = t.kvHeads * t.headDim;     // 4,096 / 2,048
    t.groups = C.heads / t.kvHeads;      // query heads per KV head: 2 / 8
    t.rotPairs = Math.floor(t.partial * t.headDim / 2);   // rotated pairs: 128 / 64
    t.pairs = t.headDim / 2;             // 128 / 256
    t.kvBytesTok = 2 * 2 * t.kvDim;      // K + V in bf16 per token per layer: 16,384 / 8,192
  });
  // layer_scalar, read from the checkpoint (bf16 [1] per layer); multiplies the whole residual stream after the layer
  C.layerScalar = [0.0894, 0.0654, 0.9922, 0.9727, 0.9883, 0.8789, 0.918, 0.8555, 0.8711, 0.8594, 0.9141, 0.793, 0.6836, 0.9766, 0.9805,
    0.8281, 0.9805, 0.8203, 0.9727, 0.8945, 0.8945, 0.9531, 0.9023, 0.6797, 0.8164, 0.7773, 0.6445, 0.6211, 0.4355, 0.5547, 0.6953,
    0.7578, 0.7695, 0.7969, 0.7656, 0.6797, 0.793, 0.8125, 0.8008, 0.6953, 0.6133, 0.6602, 0.7656, 0.8125, 0.8438, 0.8672, 0.8906,
    0.8789, 0.875, 0.8398, 0.8672, 0.8789, 0.8008, 0.8477, 0.9023, 0.8828, 0.8672, 0.8086, 0.7539, 0.0364];

  // ------------------------------------------------------------------ parameters (match the safetensors shapes)
  const P = {};
  function attnParams(t, shared) {
    const o = { wq: C.d * t.qDim, wk: C.d * t.kvDim, wv: shared ? 0 : C.d * t.kvDim, wo: t.qDim * C.d, qn: t.headDim, kn: t.headDim };
    o.attn = o.wq + o.wk + o.wv + o.wo + o.qn + o.kn;
    return o;
  }
  P.sl = attnParams(C.sl, false);
  P.gl = attnParams(C.gl, true);         // no v_proj: values reuse the key projection
  P.mat = C.d * C.ff;                    // one of gate / up / down
  P.mlp = 3 * P.mat;
  P.norms = 4 * C.d;                     // input, post_attention, pre_feedforward, post_feedforward
  P.scalar = 1;
  P.slLayer = P.sl.attn + P.mlp + P.norms + P.scalar;   // 478,959,105
  P.glLayer = P.gl.attn + P.mlp + P.norms + P.scalar;   // 534,009,857
  P.embed = C.vocab * C.d;               // 1,409,286,144, tied with the LM head
  P.finalNorm = C.d;
  P.total = C.nSl * P.slLayer + C.nGl * P.glLayer + P.embed + P.finalNorm;   // 30,697,345,340
  P.bytes = 2 * P.total;
  P.vision = 575743536;                  // vision tower + embed_vision projector, from the checkpoint
  P.checkpoint = P.total + P.vision;     // 31,273,088,876 tensors, 62.5 GB

  // ------------------------------------------------------------------ KV cache
  // Sliding layers keep at most `window` rows (transformers keeps window − 1 between steps and appends the new row);
  // global layers keep every row. K and V are stored separately in both, as transformers and vLLM do.
  const slRows = L => Math.min(L, C.window);
  const slBytes = (B, L) => B * C.nSl * slRows(L) * C.sl.kvBytesTok;
  const glBytes = (B, L) => B * C.nGl * L * C.gl.kvBytesTok;
  const kvBytes = (B, L) => slBytes(B, L) + glBytes(B, L);
  const cacheBytes = kvBytes;
  // comparison models (per token, whole model)
  const CMP = {
    noWindow: C.nSl * C.sl.kvBytesTok + C.nGl * C.gl.kvBytesTok,    // the same 60 layers with the window switched off
    allGlobal: C.layers * C.gl.kvBytesTok,                           // all 60 layers shaped like the global ones
    llama8b: 32 * 2 * 2 * 8 * 128, llama70b: 80 * 2 * 2 * 8 * 128,  // Llama 3.1: 8 KV heads × 128, 32 / 80 layers
  };

  // Spec-sheet peaks of a common serving GPU (dense bf16, no sparsity)
  const HW = { name: 'H100 SXM', bf16: 989e12, fp8: 1979e12, hbm: 3.35e12, mem: 80e9 };
  HW.ridge = HW.bf16 / HW.hbm;

  // ------------------------------------------------------------------ cost model
  // Each cost is {flops, w (weight bytes read), a (activation bytes read + written)} for one layer.
  const cost = {
    gemm(M, K, N) { return { flops: 2 * M * K * N, w: 2 * K * N, a: 2 * M * K + 2 * M * N }; },
    norm(T, n, g) { return { flops: 4 * T * n, w: 2 * (g == null ? n : g), a: 4 * T * n }; },
    elt(T, n, f, reads) { return { flops: (f || 1) * T * n, w: 0, a: 2 * T * n * ((reads || 1) + 1) }; },
    zero() { return { flops: 0, w: 0, a: 0 }; },
    sum(list) {
      return list.reduce((s, c) => ({ flops: s.flops + c.flops, w: s.w + c.w, a: s.a + c.a }), { flops: 0, w: 0, a: 0 });
    },
    scale(c, k) { return { flops: c.flops * k, w: c.w * k, a: c.a * k }; },
    // query-key pairs per sequence and head that a causal kernel computes for the S queries at positions L−S … L−1
    pairs(c) { const start = c.L - c.S; return c.S * start + c.S * (c.S + 1) / 2; },
    // the same for a sliding window of w keys: the query at position p sees min(p + 1, w) keys
    pairsW(c, w) {
      const a = c.L - c.S + 1, b = c.L;            // (p + 1) runs from a to b
      if (b <= w) return (a + b) * (b - a + 1) / 2;
      if (a > w) return c.S * w;
      return (a + w) * (w - a + 1) / 2 + (b - w) * w;
    },
  };

  // ------------------------------------------------------------------ formatting
  function si(x, unit, digits) {
    unit = unit || '';
    digits = digits || 3;
    if (x == null || !isFinite(x)) return '–';
    if (x === 0) return '0 ' + unit;
    const a = Math.abs(x);
    const U = [[1e18, 'E'], [1e15, 'P'], [1e12, 'T'], [1e9, 'G'], [1e6, 'M'], [1e3, 'k']];
    for (const [v, p] of U) if (a >= v * 0.9995) return (x / v).toPrecision(digits) + ' ' + p + unit;
    if (Number.isInteger(x)) return x + ' ' + unit;
    if (a < 1e-3) return x.toExponential(2) + ' ' + unit;
    return x.toPrecision(digits) + ' ' + unit;
  }
  const int = x => Math.round(x).toLocaleString('en-US');
  function time(s) {
    if (!isFinite(s)) return '–';
    if (s >= 1) return s.toPrecision(3) + ' s';
    if (s >= 1e-3) return (s * 1e3).toPrecision(3) + ' ms';
    if (s >= 1e-6) return (s * 1e6).toPrecision(3) + ' µs';
    return (s * 1e9).toPrecision(3) + ' ns';
  }
  const pm = x => si(x, '', 3).trim().replace(' G', 'B').replace(' M', 'M').replace(' k', 'k');

  // Shape strings such as "B,S,256,W" become "[B, S, 256, W]" or, numerically, "[1, 1, 256, 1024]".
  const dimsOf = spec => spec.split(',').map(s => s.trim());
  function shape(spec, ctx, numeric) {
    return '[' + dimsOf(spec).map(p => {
      if (numeric && ctx && Object.prototype.hasOwnProperty.call(ctx, p) && typeof ctx[p] === 'number') return String(ctx[p]);
      return p;
    }).join(', ') + ']';
  }
  function numel(spec, ctx) {
    let n = 1;
    for (const p of dimsOf(spec)) {
      const v = /^\d+$/.test(p) ? +p : ctx[p];
      if (v == null || typeof v !== 'number') return null;
      n *= v;
    }
    return n;
  }
  function tpl(str, ctx, numeric) {
    if (!str) return '';
    return str.replace(/\{\{([^}]+)\}\}/g, (_, s) => '<span class="shp">' + shape(s, ctx, numeric) + '</span>');
  }

  // ------------------------------------------------------------------ RoPE of the two layer types
  // Sliding: default RoPE, 128 pairs with θ_j = 10,000^(−2j/256).
  // Global: "proportional" RoPE: the exponent is divided by the full head dim 512, but only the first
  // 0.25 · 512 / 2 = 64 pairs get a frequency; the other 192 pairs have frequency 0 and are never rotated.
  // In the rotate_half layout pair j joins dim j with dim j + head_dim / 2.
  function rope(type) {
    const t = type === 'global' ? C.gl : C.sl, out = [];
    for (let j = 0; j < t.pairs; j++) {
      const on = j < t.rotPairs;
      const theta = on ? Math.pow(t.theta, -(2 * j) / t.headDim) : 0;
      out.push({ j, theta, on, wl: on ? 2 * Math.PI / theta : Infinity, dims: [j, j + t.pairs] });
    }
    return out;
  }

  window.GM4 = { C, P, HW, CMP, cost, fmt: { si, int, time, pm }, shape, numel, tpl, rope, kvBytes, cacheBytes, slBytes, glBytes, slRows };
})();
