/* GLM-5.3 inference explorer: model constants, parameter counts, cost model and formatting.
   Sources: zai-org/GLM-5.3 and zai-org/GLM-5.3-BF16 config.json, model card and safetensors headers (Hugging Face),
   transformers src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py and cache_utils.py,
   GLM-5 technical report (arXiv 2602.15763), IndexCache (arXiv 2603.12201). */
(function () {
  'use strict';

  // ------------------------------------------------------------------ configuration (config.json)
  const C = {
    vocab: 154880, d: 6144, layers: 78, denseLayers: 3, moeLayers: 75,
    heads: 64, qRank: 2048, kvRank: 512, nope: 192, rope: 64, vDim: 256, qkDim: 256,
    ffDense: 12288, ffExpert: 2048, experts: 256, shared: 1, topk: 8, routeScale: 2.5,
    eps: 1e-5, ropeTheta: 8e6, maxPos: 1048576, block: 128, fp8Max: 448,
    // DSA indexer
    idxHeads: 32, idxDim: 128, idxRope: 64, idxTopk: 2048, idxFreq: 4, idxOffset: 3,
  };
  // indexer_types: "full" where (max(i - offset + 1, 0) % freq) == 0, i.e. layers 0, 1, 2, 6, 10, ..., 74
  C.isFull = i => (Math.max(i - C.idxOffset + 1, 0) % C.idxFreq) === 0;
  C.fullList = Array.from({ length: C.layers }, (_, i) => i).filter(C.isFull);
  C.fullLayers = C.fullList.length;                               // 21
  C.sharedLayers = C.layers - C.fullLayers;                       // 57
  C.fullMoe = C.fullLayers - C.denseLayers;                       // 18 MoE layers with their own indexer
  C.softmaxScale = Math.pow(C.qkDim, -0.5);                       // 1/16
  C.cacheVals = C.kvRank + C.rope;                                // 576 values / token / layer
  C.cacheBytesTokLayer = 2 * C.cacheVals;                         // bf16: 1,152 B
  C.idxBytesTokLayer = 2 * C.idxDim;                              // bf16: 256 B, on full layers only
  C.kvBytesTok = C.cacheBytesTokLayer * C.layers;                 // 89,856 B
  C.idxBytesTok = C.idxBytesTokLayer * C.fullLayers;              // 5,376 B
  C.cacheBytesTok = C.kvBytesTok + C.idxBytesTok;                 // 95,232 B
  C.mhaVals = C.heads * (C.qkDim + C.vDim);                       // 32,768: expanded K+V per token per layer
  C.gqa8Vals = 8 * (256 + 256);                                   // 4,096: a GQA layout with 8 KV heads, for scale

  const cacheBytes = (B, L) => B * L * C.cacheBytesTok;

  // Spec-sheet peaks of the GPU the vLLM recipe sizes the FP8 checkpoint for (dense, no sparsity)
  const HW = { name: 'H200', fp8: 1979e12, bf16: 989e12, hbm: 4.8e12, mem: 141e9 };
  HW.ridgeFp8 = HW.fp8 / HW.hbm;
  HW.ridgeBf16 = HW.bf16 / HW.hbm;

  // ------------------------------------------------------------------ parameter counts
  const P = {};
  P.wq_a = C.qRank * C.d;                               // 12,582,912
  P.wq_b = C.heads * C.qkDim * C.qRank;                 // 33,554,432
  P.wkv_a = (C.kvRank + C.rope) * C.d;                  // 3,538,944
  P.wkv_b = C.heads * (C.nope + C.vDim) * C.kvRank;     // 14,680,064
  P.wo = C.d * C.heads * C.vDim;                        // 100,663,296
  P.attnNorms = C.qRank + C.kvRank;
  P.attn = P.wq_a + P.wq_b + P.wkv_a + P.wkv_b + P.wo + P.attnNorms;   // 165,022,208
  P.iq = C.idxHeads * C.idxDim * C.qRank;               // 8,388,608
  P.ik = C.idxDim * C.d;                                // 786,432
  P.iw = C.idxHeads * C.d;                              // 196,608
  P.iknorm = 2 * C.idxDim;                              // LayerNorm weight + bias
  P.indexer = P.iq + P.ik + P.iw + P.iknorm;            // 9,371,904
  P.layerNorms = 2 * C.d;
  P.denseMat = C.d * C.ffDense;
  P.denseFfn = 3 * P.denseMat;                          // 226,492,416
  P.expertMat = C.d * C.ffExpert;
  P.expert = 3 * P.expertMat;                           // 37,748,736
  P.routed = C.experts * P.expert;                      // 9,663,676,416
  P.gateW = C.experts * C.d;
  P.gate = P.gateW + C.experts;                         // weight + selection bias
  P.moeFfn = P.routed + C.shared * P.expert + P.gate;   // 9,702,998,272
  P.denseLayer = P.attn + P.indexer + P.denseFfn + P.layerNorms;
  P.moeLayer = P.attn + P.moeFfn + P.layerNorms;        // without an indexer
  P.moeLayerFull = P.moeLayer + P.indexer;
  P.moeFfnActive = (C.topk + C.shared) * P.expert + P.gate;
  P.moeLayerActive = P.attn + P.moeFfnActive + P.layerNorms;
  P.embed = C.vocab * C.d;                              // 951,582,720
  P.head = C.vocab * C.d;
  P.finalNorm = C.d;
  P.total = C.denseLayers * P.denseLayer + C.moeLayers * P.moeLayer + C.fullMoe * P.indexer + P.embed + P.head + P.finalNorm;
  P.activeCompute = C.denseLayers * P.denseLayer + C.moeLayers * P.moeLayerActive + C.fullMoe * P.indexer + P.head + P.finalNorm;
  P.active = P.activeCompute + P.embed;
  P.ehProj = C.d * 2 * C.d;
  P.mtpOwn = P.moeLayerFull + P.ehProj + 3 * C.d;       // layer 78 + eh_proj + enorm / hnorm / shared_head.norm

  const scaleCount = (o, i) => Math.ceil(o / C.block) * Math.ceil(i / C.block);
  P.fp8Params = C.layers * (P.attn - P.attnNorms) + C.fullLayers * (P.iq + P.ik) + C.denseLayers * P.denseFfn +
                C.moeLayers * (P.routed + C.shared * P.expert);
  P.scaleBytes = 4 * (C.layers * (scaleCount(2048, 6144) + scaleCount(16384, 2048) + scaleCount(576, 6144) + scaleCount(28672, 512) + scaleCount(6144, 16384)) +
                 C.fullLayers * (scaleCount(4096, 2048) + scaleCount(128, 6144)) +
                 C.denseLayers * 3 * scaleCount(12288, 6144) +
                 C.moeLayers * (C.experts + C.shared) * 3 * scaleCount(2048, 6144));
  P.fp32Params = C.moeLayers * C.experts;               // router selection bias
  P.bf16Params = P.total - P.fp8Params - P.fp32Params;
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
    // query-key pairs per sequence when every query sees all earlier keys (causal, no sparsity): the indexer's workload
    pairs(c) { const start = c.L - c.S; return c.S * start + c.S * (c.S + 1) / 2; },
    // query-key pairs per sequence when each query keeps at most k of its visible keys: the attention workload
    pairsSparse(c, k) {
      k = k == null ? C.idxTopk : k;
      const start = c.L - c.S;
      const n1 = Math.max(0, Math.min(c.S, k - start));      // queries that still see fewer than k keys
      return n1 * start + n1 * (n1 + 1) / 2 + (c.S - n1) * k;
    },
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
  const params = x => si(x, '', 3).trim().replace(' G', 'B').replace(' M', 'M').replace(' k', 'k');

  // Shape strings such as "B,S,64,K" become "[B, S, 64, K]" or, numerically, "[1, 1, 64, 2048]".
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

  // ------------------------------------------------------------------ RoPE frequencies (32 pairs on the 64 rope dims)
  function rope() {
    const out = [];
    for (let j = 0; j < C.rope / 2; j++) {
      const theta = Math.pow(C.ropeTheta, -(2 * j) / C.rope);
      out.push({ j, theta, wl: 2 * Math.PI / theta });
    }
    return out;
  }

  window.GLM53 = { C, P, HW, cost, fmt: { si, int, time, params }, shape, numel, tpl, mulberry32, gauss, rope, cacheBytes };
})();
