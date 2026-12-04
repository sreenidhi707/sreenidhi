/* Kimi K2 inference explorer: model constants, parameter counts, cost model and formatting.
   Depicts the Kimi-K2-Instruct-0905 FP8 checkpoint. Sources:
   - moonshotai/Kimi-K2-Instruct-0905 config.json, model.safetensors.index.json and safetensors headers (Hugging Face)
   - moonshotai/Kimi-K2-Instruct, Kimi-K2-Thinking and Kimi-K2.5 config.json (for the variant notes)
   - modeling_deepseek.py shipped in those repos (MoEGate, DeepseekV3YarnRotaryEmbedding, softmax_scale)
   - Kimi K2 technical report, arXiv 2507.20534v2; docs/deploy_guidance.md; vLLM recipes
   The parameter total below reproduces 1,026,408,232,448 exactly (the Hugging Face count minus 61 × 56 unused
   rotary_emb.inv_freq values). Moonshot quotes 1.04T total / 32.6B activated; see the Guide tab for the gap. */
(function () {
  'use strict';

  // ------------------------------------------------------------------ configuration (Kimi-K2-Instruct-0905 config.json)
  const C = {
    vocab: 163840, d: 7168, layers: 61, denseLayers: 1, moeLayers: 60,
    heads: 64, qRank: 1536, kvRank: 512, nope: 128, rope: 64, vDim: 128, qkDim: 192,
    ffDense: 18432, ffExpert: 2048, experts: 384, shared: 1, topk: 8,
    groups: 1, topkGroups: 1, routeScale: 2.827, eps: 1e-5,
    ropeTheta: 50000, yarnFactor: 64, origCtx: 4096, maxPos: 262144, betaFast: 1, betaSlow: 1,
    block: 128, fp8Max: 448,
  };
  C.mscale = 0.1 * Math.log(C.yarnFactor) + 1;                  // 1.4159 (YaRN attention temperature)
  C.softmaxScale = Math.pow(C.qkDim, -0.5) * C.mscale * C.mscale; // 0.144680
  C.cacheVals = C.kvRank + C.rope;                                // 576 values / token / layer
  C.cacheBytesTokLayer = 2 * C.cacheVals;                         // bf16: 1,152 B
  C.cacheBytesTok = C.cacheBytesTokLayer * C.layers;              // 70,272 B
  C.mhaVals = C.heads * (C.qkDim + C.vDim);                       // 20,480: expanded K+V per token per layer
  C.gqa8Vals = 8 * (128 + 128);                                   // 2,048: a typical GQA layout, for comparison

  // DeepSeek-V3 values where Kimi K2 differs (deepseek-ai/DeepSeek-V3 config.json), for comparisons
  const V3 = {
    heads: 128, experts: 256, denseLayers: 3, moeLayers: 58, vocab: 129280, groups: 8, topkGroups: 4,
    routeScale: 2.5, ropeTheta: 10000, yarnFactor: 40, maxPos: 163840, betaFast: 32, betaSlow: 1, mtp: 1,
    total: 671026419200, active: 37552297472,   // main model, from the same formula as P.total / P.active
  };

  // Spec-sheet peaks of the GPU the FP8 checkpoint is deployed on (dense, no sparsity)
  const HW = { name: 'H200', fp8: 1979e12, bf16: 989e12, hbm: 4.8e12, mem: 141e9 };
  HW.ridgeFp8 = HW.fp8 / HW.hbm;
  HW.ridgeBf16 = HW.bf16 / HW.hbm;

  // ------------------------------------------------------------------ parameter counts
  const P = {};
  P.wq_a = C.qRank * C.d;                               // 11,010,048
  P.wq_b = C.heads * C.qkDim * C.qRank;                 // 18,874,368
  P.wkv_a = (C.kvRank + C.rope) * C.d;                  // 4,128,768
  P.wkv_b = C.heads * (C.nope + C.vDim) * C.kvRank;     // 8,388,608
  P.wo = C.d * C.heads * C.vDim;                        // 58,720,256
  P.attnNorms = C.qRank + C.kvRank;
  P.attn = P.wq_a + P.wq_b + P.wkv_a + P.wkv_b + P.wo + P.attnNorms;  // 101,124,096
  P.layerNorms = 2 * C.d;
  P.denseMat = C.d * C.ffDense;
  P.denseFfn = 3 * P.denseMat;                          // 396,361,728
  P.expertMat = C.d * C.ffExpert;
  P.expert = 3 * P.expertMat;                           // 44,040,192
  P.routed = C.experts * P.expert;                      // 16,911,433,728
  P.gateW = C.experts * C.d;                            // 2,752,512
  P.gate = P.gateW + C.experts;                         // weight + bias
  P.moeFfn = P.routed + C.shared * P.expert + P.gate;   // 16,958,226,816
  P.denseLayer = P.attn + P.denseFfn + P.layerNorms;    // 497,500,160
  P.moeLayer = P.attn + P.moeFfn + P.layerNorms;        // 17,059,365,248
  P.embed = C.vocab * C.d;                              // 1,174,405,120
  P.head = C.vocab * C.d;
  P.finalNorm = C.d;
  P.total = C.denseLayers * P.denseLayer + C.moeLayers * P.moeLayer + P.embed + P.head + P.finalNorm;   // 1,026,408,232,448
  P.moeLayerActive = P.attn + (C.topk + C.shared) * P.expert + P.gate + P.layerNorms;                  // 500,253,056
  P.activeCompute = C.denseLayers * P.denseLayer + C.moeLayers * P.moeLayerActive + P.head + P.finalNorm; // 31,687,095,808
  P.active = P.activeCompute + P.embed;                                                                 // 32,861,500,928
  P.vit = 416866032; P.projector = 54277888;            // Kimi-K2.5 MoonViT-3D encoder + patch-merger projector

  const scaleCount = (o, i) => Math.ceil(o / C.block) * Math.ceil(i / C.block);
  P.scaleBytesAttn = 4 * (scaleCount(C.qRank, C.d) + scaleCount(C.heads * C.qkDim, C.qRank) + scaleCount(C.cacheVals, C.d) +
                          scaleCount(C.heads * (C.nope + C.vDim), C.kvRank) + scaleCount(C.d, C.heads * C.vDim));
  P.scaleBytesDense = 4 * 3 * scaleCount(C.ffDense, C.d);
  P.scaleBytesExpert = 4 * 3 * scaleCount(C.ffExpert, C.d);
  P.fp8Params = C.layers * (P.attn - P.attnNorms) + C.denseLayers * P.denseFfn +
                C.moeLayers * (P.routed + C.shared * P.expert);                     // 1,023,893,241,856
  P.scaleBytes = C.layers * P.scaleBytesAttn + C.denseLayers * P.scaleBytesDense +
                 C.moeLayers * (C.experts + C.shared) * P.scaleBytesExpert;          // 249,980,768
  P.bf16Params = P.embed + P.head + P.finalNorm + C.layers * (P.attnNorms + P.layerNorms) + C.moeLayers * P.gateW;
  P.fp32Params = C.moeLayers * C.experts;               // router bias
  P.bytes = P.fp8Params + P.scaleBytes + 2 * P.bf16Params + 4 * P.fp32Params;        // 1.029 TB (index: 1,029,173,256,720 incl. inv_freq)

  // Kimi-K2-Thinking: routed experts INT4 (group 32, symmetric, packed 8 per int32), everything else BF16
  P.expertBytes = {
    bf16: 2 * P.expert,
    fp8: P.expert + P.scaleBytesExpert,                                      // 44,050,944 B
    int4: 3 * (P.expertMat / 8 * 4 + P.expertMat / 32 * 2) + 3 * 2 * 4,     // packed I32 + BF16 scales + weight_shape: 24,772,632 B
  };
  const nonRouted = P.total - C.moeLayers * P.routed - P.fp32Params;        // params outside the routed experts and router biases
  P.int4Bytes = C.moeLayers * C.experts * P.expertBytes.int4 + 2 * nonRouted + 4 * P.fp32Params;   // 594.2 GB
  P.bf16Bytes = 2 * (P.total - P.fp32Params) + 4 * P.fp32Params;
  // weights every decode step reads whatever the batch (embedding rows excluded), per checkpoint format
  P.fixedBytes = {
    fp8: C.layers * (P.attn - P.attnNorms + P.scaleBytesAttn + 2 * (P.attnNorms + P.layerNorms)) + P.denseFfn + P.scaleBytesDense +
         C.moeLayers * (C.shared * P.expertBytes.fp8 + 2 * P.gateW + 4 * C.experts) + 2 * (P.head + P.finalNorm),
    int4: 2 * (nonRouted - P.embed) + 4 * P.fp32Params,
    bf16: 2 * (nonRouted - P.embed) + 4 * P.fp32Params,
  };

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
    uniqExperts(T, E) { E = E || C.experts; return E * (1 - Math.pow(1 - C.topk / E, T)); },
    scaleCount,
  };
  // weight bytes one decode step reads for T tokens, by checkpoint format ('fp8' Instruct-0905, 'int4' Thinking, 'bf16' reference)
  cost.stepWeightBytes = (fmt, T) => P.fixedBytes[fmt] + C.moeLayers * cost.uniqExperts(T) * P.expertBytes[fmt];

  // Per-token FLOPs of the whole model with H attention heads (384 experts fixed), as in the tech report's head-count
  // comparison. kernel: 'absorbed' (attention on the 576-dim latent) or 'materialised' (192-dim Q·K, 128-dim V).
  // phase 'prefill' averages over a causal prompt of length L (mean context L / 2).
  function tokenFlops(H, L, kernel, phase) {
    const attnLin = 2 * (C.d * C.qRank + C.qRank * H * C.qkDim + C.d * C.cacheVals + H * (C.nope + C.vDim) * C.kvRank + H * C.vDim * C.d);
    const moe = 2 * C.d * C.experts + (C.topk + C.shared) * 2 * P.expert;
    const linear = C.layers * attnLin + C.denseLayers * 2 * P.denseFfn + C.moeLayers * moe + 2 * C.d * C.vocab;
    const ctx = phase === 'prefill' ? L / 2 : L;
    const perPair = kernel === 'materialised' ? 2 * H * (C.qkDim + C.vDim) : 2 * H * (C.cacheVals + C.kvRank);
    const core = C.layers * perPair * ctx;
    return { linear, core, total: linear + core };
  }

  // Parameters of a K2-shaped model with E routed experts (8 active + 1 shared), for the sparsity comparison
  function paramsFor(E) {
    const moeFfn = (E + C.shared) * P.expert + E * C.d + E;
    const total = C.denseLayers * P.denseLayer + C.moeLayers * (P.attn + moeFfn + P.layerNorms) + P.embed + P.head + P.finalNorm;
    const active = C.denseLayers * P.denseLayer + C.moeLayers * (P.attn + (C.topk + C.shared) * P.expert + E * C.d + E + P.layerNorms) + P.embed + P.head + P.finalNorm;
    return { total, active };
  }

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

  // Shape strings such as "B,S,64,L" become "[B, S, 64, L]" or, numerically, "[1, 1, 64, 4096]".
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

  // ------------------------------------------------------------------ RoPE / YaRN frequencies
  // Mirrors DeepseekV3YarnRotaryEmbedding in modeling_deepseek.py: yarn_find_correction_range (floor / ceil, clamped)
  // and yarn_linear_ramp_mask, which adds 0.001 to max when min == max to avoid dividing by zero.
  // With beta_fast = beta_slow = 1 both correction dims are 19.165, so low = 19, high = 20: a hard step, no blended pair.
  function yarn(cfg) {
    cfg = Object.assign({ theta: C.ropeTheta, factor: C.yarnFactor, betaFast: C.betaFast, betaSlow: C.betaSlow, orig: C.origCtx }, cfg || {});
    const dim = C.rope, half = dim / 2, base = cfg.theta;
    const corrDim = rot => dim * Math.log(cfg.orig / (rot * 2 * Math.PI)) / (2 * Math.log(base));
    const rawLow = corrDim(cfg.betaFast), rawHigh = corrDim(cfg.betaSlow);
    const low = Math.max(Math.floor(rawLow), 0);
    const high = Math.min(Math.ceil(rawHigh), dim - 1);
    const hi = high === low ? high + 0.001 : high;
    const out = [];
    for (let j = 0; j < half; j++) {
      const theta = 1 / Math.pow(base, (2 * j) / dim);
      const ramp = Math.min(1, Math.max(0, (j - low) / (hi - low)));
      const keep = 1 - ramp;                                    // inv_freq_mask: 1 keeps the original frequency
      const theta2 = theta / cfg.factor * (1 - keep) + theta * keep;
      out.push({ j, theta, theta2, ramp, wl: 2 * Math.PI / theta, wl2: 2 * Math.PI / theta2 });
    }
    return { low, high, rawLow, rawHigh, cfg, freqs: out };
  }

  window.KK2 = { C, V3, P, HW, cost, fmt: { si, int, time }, shape, numel, tpl, mulberry32, gauss, yarn, tokenFlops, paramsFor };
})();
