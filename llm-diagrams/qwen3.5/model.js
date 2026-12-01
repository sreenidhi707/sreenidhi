/* Qwen3.5-397B-A17B inference explorer: model constants, parameter counts, cost model and formatting.
   Sources: Qwen/Qwen3.5-397B-A17B config.json, model card and safetensors headers (Hugging Face),
   transformers src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py and cache_utils.py,
   Gated Delta Networks (arXiv 2412.06464). Text decoder only; the vision tower is not counted. */
(function () {
  'use strict';

  // ------------------------------------------------------------------ configuration (config.json, text_config)
  const C = {
    vocab: 248320, d: 4096, layers: 60, blocks: 15, linLayers: 45, fullLayers: 15, interval: 4,
    // gated full attention
    heads: 32, kvHeads: 2, headDim: 256, rotDim: 64, ropeTheta: 1e7,
    // gated DeltaNet
    linKHeads: 16, linVHeads: 64, linKDim: 128, linVDim: 128, convK: 4, chunk: 64,
    // MoE
    ffExpert: 1024, experts: 512, topk: 10, shared: 1,
    eps: 1e-6, maxPos: 262144, yarnMax: 1010000,
  };
  C.qDim = C.heads * C.headDim;                 // 8192
  C.kvDim = C.kvHeads * C.headDim;              // 512
  C.groupsPerKv = C.heads / C.kvHeads;          // 16 query heads per KV head
  C.keyDim = C.linKHeads * C.linKDim;           // 2048
  C.valDim = C.linVHeads * C.linVDim;           // 8192
  C.convDim = 2 * C.keyDim + C.valDim;          // 12288
  C.stateVals = C.linVHeads * C.linKDim * C.linVDim;   // 1,048,576 fp32 values per DeltaNet layer
  C.softmaxScale = Math.pow(C.headDim, -0.5);   // 1/16
  // cache: K and V per attention layer, bf16
  C.kvValsTokLayer = 2 * C.kvDim;                               // 1,024 values
  C.kvBytesTokLayer = 2 * C.kvValsTokLayer;                     // 2,048 B
  C.kvBytesTok = C.kvBytesTokLayer * C.fullLayers;              // 30,720 B per token
  C.stateBytesLayer = 4 * C.stateVals + 2 * C.convDim * C.convK; // 4,292,608 B per sequence
  C.stateBytesSeq = C.stateBytesLayer * C.linLayers;            // 193,167,360 B per sequence
  // comparison layouts
  C.mhaVals = C.heads * 2 * C.headDim;                          // 16,384: K + V for all 32 heads
  C.allAttnBytesTok = C.kvBytesTokLayer * C.layers;             // GQA 32:2 in all 60 layers

  const kvBytes = (B, L) => B * L * C.kvBytesTok;
  const stateBytes = B => B * C.stateBytesSeq;
  const cacheBytes = (B, L) => kvBytes(B, L) + stateBytes(B);

  // Spec-sheet peaks of a common serving GPU (dense bf16, no sparsity)
  const HW = { name: 'H100 SXM', bf16: 989e12, hbm: 3.35e12, mem: 80e9 };
  HW.ridge = HW.bf16 / HW.hbm;

  // ------------------------------------------------------------------ parameter counts
  const P = {};
  P.wq = 2 * C.qDim * C.d;                       // 67,108,864 (query + gate)
  P.wk = C.kvDim * C.d;                          // 2,097,152
  P.wv = C.kvDim * C.d;
  P.wo = C.d * C.qDim;                           // 33,554,432
  P.qkNorms = 2 * C.headDim;
  P.full = P.wq + P.wk + P.wv + P.wo + P.qkNorms; // 104,858,112
  P.qkv = C.convDim * C.d;                       // 50,331,648
  P.z = C.valDim * C.d;                          // 33,554,432
  P.b = C.linVHeads * C.d;                       // 262,144
  P.a = C.linVHeads * C.d;
  P.conv = C.convDim * C.convK;                  // 49,152
  P.linSmall = 2 * C.linVHeads + C.linVDim;      // A_log + dt_bias + norm.weight
  P.lout = C.d * C.valDim;                       // 33,554,432
  P.lin = P.qkv + P.z + P.b + P.a + P.conv + P.linSmall + P.lout;  // 118,014,208
  P.layerNorms = 2 * C.d;
  P.expertMat = C.d * C.ffExpert;                // 4,194,304
  P.expert = 3 * P.expertMat;                    // 12,582,912
  P.routed = C.experts * P.expert;               // 6,442,450,944
  P.gateW = C.experts * C.d;                     // 2,097,152
  P.sharedGate = C.d;
  P.moe = P.routed + P.expert + P.gateW + P.sharedGate;
  P.moeActive = (C.topk + 1) * P.expert + P.gateW + P.sharedGate;
  P.linLayer = P.lin + P.moe + P.layerNorms;
  P.fullLayer = P.full + P.moe + P.layerNorms;
  P.linLayerActive = P.lin + P.moeActive + P.layerNorms;
  P.fullLayerActive = P.full + P.moeActive + P.layerNorms;
  P.embed = C.vocab * C.d;                       // 1,017,118,720
  P.head = C.vocab * C.d;
  P.finalNorm = C.d;
  P.total = C.linLayers * P.linLayer + C.fullLayers * P.fullLayer + P.embed + P.head + P.finalNorm;
  P.active = C.linLayers * P.linLayerActive + C.fullLayers * P.fullLayerActive + P.embed + P.head + P.finalNorm;
  P.mtpFc = C.d * 2 * C.d;
  P.mtpOwn = P.fullLayer + P.mtpFc + 3 * C.d;    // one attention + MoE layer, fc, three norms
  P.fp32Params = C.linLayers * (C.linVHeads + C.linVDim);   // A_log and the gated-norm weight
  P.bytes = 2 * (P.total - P.fp32Params) + 4 * P.fp32Params;

  // ------------------------------------------------------------------ cost model
  // Each cost is {flops, w (weight bytes read), a (activation bytes read + written)} for one layer.
  const cost = {
    gemm(M, K, N) { return { flops: 2 * M * K * N, w: 2 * K * N, a: 2 * M * K + 2 * M * N }; },
    norm(T, n) { return { flops: 4 * T * n, w: 2 * n, a: 4 * T * n }; },
    elt(T, n, f, reads) { return { flops: (f || 1) * T * n, w: 0, a: 2 * T * n * ((reads || 1) + 1) }; },
    zero() { return { flops: 0, w: 0, a: 0 }; },
    sum(list) {
      return list.reduce((s, c) => ({ flops: s.flops + c.flops, w: s.w + c.w, a: s.a + c.a }), { flops: 0, w: 0, a: 0 });
    },
    scale(c, k) { return { flops: c.flops * k, w: c.w * k, a: c.a * k }; },
    // query-key pairs actually computed per sequence and head (causal kernels skip the masked triangle)
    pairs(c) { const start = c.L - c.S; return c.S * start + c.S * (c.S + 1) / 2; },
    // expected distinct routed experts touched by T tokens (uniform routing assumption)
    uniqExperts(T) { return C.experts * (1 - Math.pow(1 - C.topk / C.experts, T)); },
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

  // Shape strings such as "B,S,32,L" become "[B, S, 32, L]" or, numerically, "[1, 1, 32, 4096]".
  const SYM = { n_i: 'n<sub>i</sub>' };
  const dimsOf = spec => spec.split(',').map(s => s.trim());
  function shape(spec, ctx, numeric) {
    return '[' + dimsOf(spec).map(p => {
      if (numeric && ctx && Object.prototype.hasOwnProperty.call(ctx, p) && typeof ctx[p] === 'number') return String(ctx[p]);
      return SYM[p] || p;
    }).join(', ') + ']';
  }
  function numel(spec, ctx) {
    let n = 1;
    for (const p of dimsOf(spec)) {
      let v;
      if (/^\d+$/.test(p)) v = +p;
      else if (p === 'n_i') v = ctx.T * C.topk / C.experts;
      else v = ctx[p];
      if (v == null || typeof v !== 'number') return null;
      n *= v;
    }
    return n;
  }
  function tpl(str, ctx, numeric) {
    if (!str) return '';
    return str.replace(/\{\{([^}]+)\}\}/g, (_, s) => '<span class="shp">' + shape(s, ctx, numeric) + '</span>');
  }

  // ------------------------------------------------------------------ small deterministic RNG
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) {
    let u = 0, v = 0;
    while (u === 0) u = r();
    while (v === 0) v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // ------------------------------------------------------------------ RoPE frequencies (32 pairs on the first 64 dims)
  function rope() {
    const out = [];
    for (let j = 0; j < C.rotDim / 2; j++) {
      const theta = Math.pow(C.ropeTheta, -(2 * j) / C.rotDim);
      // interleaved MRoPE: slots 1, 4, ... belong to the height axis, 2, 5, ... to width, the rest to time
      const axis = j % 3 === 1 && j <= 31 ? 'h' : (j % 3 === 2 && j <= 29 ? 'w' : 't');
      out.push({ j, theta, wl: 2 * Math.PI / theta, axis });
    }
    return out;
  }

  window.QW35 = { C, P, HW, cost, fmt: { si, int, time }, shape, numel, tpl, mulberry32, gauss, rope, kvBytes, stateBytes, cacheBytes };
})();
