/* DeepSeek-V3 inference explorer: model constants, parameter counts, cost model and formatting.
   Sources: deepseek-ai/DeepSeek-V3 config.json (Hugging Face), inference/model.py and
   inference/configs/config_671B.json (GitHub), DeepSeek-V3 technical report (arXiv 2412.19437). */
(function () {
  'use strict';

  // ------------------------------------------------------------------ configuration (config.json)
  const C = {
    vocab: 129280, d: 7168, layers: 61, denseLayers: 3, moeLayers: 58,
    heads: 128, qRank: 1536, kvRank: 512, nope: 128, rope: 64, vDim: 128, qkDim: 192,
    ffDense: 18432, ffExpert: 2048, experts: 256, shared: 1, topk: 8,
    groups: 8, groupSize: 32, topkGroups: 4, routeScale: 2.5, eps: 1e-6,
    ropeTheta: 10000, yarnFactor: 40, origCtx: 4096, maxPos: 163840, betaFast: 32, betaSlow: 1,
    block: 128, fp8Max: 448,
  };
  C.mscale = 0.1 * Math.log(C.yarnFactor) + 1;                  // 1.3689 (YaRN attention temperature)
  C.softmaxScale = Math.pow(C.qkDim, -0.5) * C.mscale * C.mscale; // 0.1352
  C.cacheVals = C.kvRank + C.rope;                                // 576 values / token / layer
  C.cacheBytesTokLayer = 2 * C.cacheVals;                         // bf16: 1,152 B
  C.cacheBytesTok = C.cacheBytesTokLayer * C.layers;              // 70,272 B
  C.mhaVals = C.heads * (C.qkDim + C.vDim);                       // 40,960: expanded K+V per token per layer
  C.gqa8Vals = 8 * (128 + 128);                                   // 2,048: a typical GQA layout, for comparison

  // Spec-sheet peaks of the GPU DeepSeek deployed on (dense, no sparsity)
  const HW = { name: 'H800 SXM', fp8: 1979e12, bf16: 989e12, hbm: 3.35e12, mem: 80e9 };
  HW.ridgeFp8 = HW.fp8 / HW.hbm;
  HW.ridgeBf16 = HW.bf16 / HW.hbm;

  // ------------------------------------------------------------------ parameter counts
  const P = {};
  P.wq_a = C.qRank * C.d;                               // 11,010,048
  P.wq_b = C.heads * C.qkDim * C.qRank;                 // 37,748,736
  P.wkv_a = (C.kvRank + C.rope) * C.d;                  // 4,128,768
  P.wkv_b = C.heads * (C.nope + C.vDim) * C.kvRank;     // 16,777,216
  P.wo = C.d * C.heads * C.vDim;                        // 117,440,512
  P.attnNorms = C.qRank + C.kvRank;
  P.attn = P.wq_a + P.wq_b + P.wkv_a + P.wkv_b + P.wo + P.attnNorms;  // 187,107,328
  P.layerNorms = 2 * C.d;
  P.denseMat = C.d * C.ffDense;
  P.denseFfn = 3 * P.denseMat;                          // 396,361,728
  P.expertMat = C.d * C.ffExpert;
  P.expert = 3 * P.expertMat;                           // 44,040,192
  P.routed = C.experts * P.expert;                      // 11,274,289,152
  P.gateW = C.experts * C.d;
  P.gate = P.gateW + C.experts;                         // weight + bias
  P.moeFfn = P.routed + C.shared * P.expert + P.gate;   // 11,320,164,608
  P.denseLayer = P.attn + P.denseFfn + P.layerNorms;    // 583,483,392
  P.moeLayer = P.attn + P.moeFfn + P.layerNorms;        // 11,507,286,272
  P.embed = C.vocab * C.d;                              // 926,679,040
  P.head = C.vocab * C.d;
  P.finalNorm = C.d;
  P.total = C.denseLayers * P.denseLayer + C.moeLayers * P.moeLayer + P.embed + P.head + P.finalNorm;
  P.moeLayerActive = P.attn + (C.topk + C.shared) * P.expert + P.gate + P.layerNorms;
  P.activeCompute = C.denseLayers * P.denseLayer + C.moeLayers * P.moeLayerActive + P.head + P.finalNorm;
  P.active = P.activeCompute + P.embed;
  P.ehProj = C.d * 2 * C.d;
  P.mtpOwn = P.moeLayer + 2 * C.d + P.ehProj + C.d;     // block + enorm/hnorm + eh_proj + shared_head.norm
  P.mtpCkpt = P.mtpOwn + P.embed + P.head;              // the checkpoint stores its own embedding + head copies

  const scaleCount = (o, i) => Math.ceil(o / C.block) * Math.ceil(i / C.block);
  P.scaleBytesAttn = 4 * (scaleCount(1536, 7168) + scaleCount(24576, 1536) + scaleCount(576, 7168) +
                          scaleCount(32768, 512) + scaleCount(7168, 16384));
  P.scaleBytesDense = 4 * 3 * scaleCount(18432, 7168);
  P.scaleBytesExpert = 4 * 3 * scaleCount(2048, 7168);
  P.fp8Params = C.layers * (P.attn - P.attnNorms) + C.denseLayers * P.denseFfn +
                C.moeLayers * (P.routed + C.shared * P.expert);
  P.scaleBytes = C.layers * P.scaleBytesAttn + C.denseLayers * P.scaleBytesDense +
                 C.moeLayers * (C.experts + C.shared) * P.scaleBytesExpert;
  P.bf16Params = P.embed + P.head + P.finalNorm + C.layers * (P.attnNorms + P.layerNorms) + C.moeLayers * P.gateW;
  P.fp32Params = C.moeLayers * C.experts;               // router bias
  P.bytes = P.fp8Params + P.scaleBytes + 2 * P.bf16Params + 4 * P.fp32Params;

  // ------------------------------------------------------------------ cost model
  // Each cost is {flops, w (weight bytes read), a (activation bytes read + written)} for one layer.
  const cost = {
    gemm(M, K, N, dt) {
      const w = dt === 'fp8' ? K * N + 4 * scaleCount(N, K) : K * N * (dt === 'fp32' ? 4 : 2);
      return { flops: 2 * M * K * N, w, a: 2 * M * K + 2 * M * N };
    },
    norm(T, n) { return { flops: 4 * T * n, w: 2 * n, a: 4 * T * n }; },
    elt(T, n, f, reads) { return { flops: (f || 1) * T * n, w: 0, a: 2 * T * n * ((reads || 1) + 1) }; },
    zero() { return { flops: 0, w: 0, a: 0 }; },
    sum(list) {
      return list.reduce((s, c) => ({ flops: s.flops + c.flops, w: s.w + c.w, a: s.a + c.a }), { flops: 0, w: 0, a: 0 });
    },
    scale(c, k) { return { flops: c.flops * k, w: c.w * k, a: c.a * k }; },
    // number of query-key pairs actually computed per sequence and head (causal kernels skip the masked triangle)
    pairs(c) { const start = c.L - c.S; return c.S * start + c.S * (c.S + 1) / 2; },
    // expected distinct routed experts touched by T tokens (uniform routing assumption)
    uniqExperts(T) { return C.experts * (1 - Math.pow(1 - C.topk / C.experts, T)); },
    scaleCount,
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

  // Shape strings such as "B,S,128,L" become "[B, S, 128, L]" or, numerically, "[1, 1, 128, 4096]".
  const SYM = { Lmax: 'L<sub>max</sub>', n_i: 'n<sub>i</sub>' };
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
      else if (p === 'Lmax') return null;
      else v = ctx[p];
      if (v == null) return null;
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

  // ------------------------------------------------------------------ RoPE / YaRN frequencies (inference/model.py)
  function yarn() {
    const dim = C.rope, base = C.ropeTheta;
    const corrDim = rot => dim * Math.log(C.origCtx / (rot * 2 * Math.PI)) / (2 * Math.log(base));
    const low = Math.max(Math.floor(corrDim(C.betaFast)), 0);
    const high = Math.min(Math.ceil(corrDim(C.betaSlow)), dim - 1);
    const out = [];
    for (let j = 0; j < dim / 2; j++) {
      const theta = 1 / Math.pow(base, (2 * j) / dim);
      const ramp = Math.min(1, Math.max(0, (j - low) / (high - low)));
      const smooth = 1 - ramp;
      const theta2 = theta / C.yarnFactor * (1 - smooth) + theta * smooth;
      out.push({ j, theta, theta2, ramp, wl: 2 * Math.PI / theta, wl2: 2 * Math.PI / theta2 });
    }
    return { low, high, freqs: out };
  }

  window.DSV3 = { C, P, HW, cost, fmt: { si, int, time }, shape, numel, tpl, mulberry32, gauss, yarn };
})();
