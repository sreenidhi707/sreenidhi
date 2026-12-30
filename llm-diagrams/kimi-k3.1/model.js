/* Kimi K3.1 Pro inference explorer: model constants, parameter counts, cost model and formatting.
   Sources: moonshotai/Kimi-K3.1-Pro config.json, model card and safetensors headers of all 96 shards (Hugging Face),
   compared tensor by tensor with moonshotai/Kimi-K3; K3 reference code and technical report; SGLang kimi_k3.py and dsa_indexer.py;
   Attention Residuals (arXiv 2603.15031); Kimi Linear (arXiv 2510.26692); fla KDA kernels; vLLM and SGLang recipes. */
(function () {
  'use strict';

  // ------------------------------------------------------------------ configuration (config.json, text config)
  const C = {
    vocab: 163840, d: 7168, layers: 93, kdaLayers: 69, mlaLayers: 24, denseLayers: 1, moeLayers: 92,
    // Kimi Delta Attention
    kHeads: 96, kDim: 128, convK: 4, gateRank: 128, gateLow: -5, chunk: 64,
    // gated MLA (NoPE)
    heads: 96, qRank: 1536, kvRank: 512, nope: 128, rope: 64, vDim: 128, qkDim: 192,
    // sparse-attention indexer (dsa_config), in front of every MLA layer, NoPE
    idxHeads: 32, idxDim: 128, idxTopk: 2048,
    // FFN
    ffDense: 33792, ffExpert: 3072, latent: 3584, experts: 896, topk: 16, shared: 2, routeScale: 1.0,
    situB1: 4, situB2: 25,
    // Attention Residuals
    arBlock: 12,
    eps: 1e-5, maxPos: 1048576,
  };
  C.isMla = i => i % 4 === 3 || i === C.layers - 1;            // 3, 7, …, 91 and 92
  C.mlaList = Array.from({ length: C.layers }, (_, i) => i).filter(C.isMla);
  C.kdaWidth = C.kHeads * C.kDim;                               // 12,288
  C.sharedWidth = C.shared * C.ffExpert;                        // 6,144
  C.stateVals = C.kHeads * C.kDim * C.kDim;                     // 1,572,864 fp32 values per KDA layer
  C.softmaxScale = Math.pow(C.qkDim, -0.5);                     // 0.072169
  C.arBlocks = Math.ceil(C.layers / C.arBlock);                 // 8 depth blocks (start at 0, 12, …, 84)
  C.arSources = C.arBlocks + 1;                                 // 9 sources at the output (embedding + 8 blocks)
  // depth sources read by each AttnRes call (layer 0's pre-attention call is skipped)
  C.srcPreAttn = l => (l === 0 ? 0 : 1 + Math.ceil(l / C.arBlock));
  C.srcPreMlp = l => 2 + Math.floor(l / C.arBlock);
  C.arSrcTotal = (() => { let s = C.arSources; for (let l = 0; l < C.layers; l++) s += C.srcPreAttn(l) + C.srcPreMlp(l); return s; })();   // 1,002
  C.arCalls = 2 * C.layers;                                     // 186 calls, plus the output one
  C.arSrcAvg = (C.arSrcTotal - C.arSources) / (C.arCalls - 1);  // sources per call, averaged over the 185 that run

  // cache
  C.cacheVals = C.kvRank + C.rope;                              // 576 values per token per MLA layer
  C.kvBytesTokLayer = 2 * C.cacheVals;                          // bf16: 1,152 B
  C.idxBytesTokLayer = 2 * C.idxDim;                            // bf16: 256 B, the index key
  C.dsaBytesTokLayer = C.kvBytesTokLayer + C.idxBytesTokLayer;  // 1,408 B per token per DSA layer
  C.kvBytesTok = C.dsaBytesTokLayer * C.mlaLayers;              // 33,792 B per token
  C.k3KvBytesTok = C.kvBytesTokLayer * C.mlaLayers;             // Kimi K3, no index keys: 27,648 B per token
  C.convBytesLayer = 3 * C.kdaWidth * (C.convK - 1) * 2;        // 221,184 B: last 3 inputs of 3 convs, bf16
  C.stateBytesLayer = 4 * C.stateVals + C.convBytesLayer;       // 6,512,640 B per sequence per KDA layer
  C.stateBytesSeq = C.stateBytesLayer * C.kdaLayers;            // 449,372,160 B per sequence
  C.mhaVals = C.heads * (C.qkDim + C.vDim);                     // 30,720: expanded K + V per token per layer
  C.allMlaBytesTok = C.kvBytesTokLayer * C.layers;              // if every layer were MLA

  const kvBytes = (B, L) => B * L * C.kvBytesTok;
  const stateBytes = B => B * C.stateBytesSeq;
  // cache bytes one decode step reads (attention layers): K3 reads every latent row, K3.1 every index key plus K rows
  const readK3 = (B, L) => B * L * C.k3KvBytesTok;
  const readK31 = (B, L) => B * C.mlaLayers * (L * C.idxBytesTokLayer + Math.min(L, C.idxTopk) * C.kvBytesTokLayer);
  const cacheBytes = (B, L) => kvBytes(B, L) + stateBytes(B);

  // Spec-sheet dense peaks of one B300 (Blackwell Ultra), the GPU of vLLM's default 8 × B300 recipe
  const HW = { name: 'B300', bf16: 2.25e15, fp8: 4.5e15, fp4: 13.5e15, hbm: 8e12, mem: 288e9 };
  HW.ridge = HW.bf16 / HW.hbm;

  // ------------------------------------------------------------------ parameter counts (match the safetensors headers)
  const P = {};
  const D = C.d, W = C.kdaWidth;
  // KDA attention block
  P.kq = W * D; P.kk = W * D; P.kv = W * D; P.kg = W * D; P.ko = D * W;   // 88,080,384 each
  P.conv = 3 * W * C.convK;                    // 147,456 (fp32)
  P.fa = C.gateRank * D;                       // 917,504
  P.fb = W * C.gateRank;                       // 1,572,864
  P.kb = C.kHeads * D;                         // 688,128
  P.dtBias = W;                                // 12,288 (fp32)
  P.aLog = 128;                                // stored as [128]: 96 used + 32 zeros (fp32)
  P.oNorm = C.kDim;                            // 128 (fp32)
  P.kda = P.kq + P.kk + P.kv + P.kg + P.ko + P.conv + P.fa + P.fb + P.kb + P.dtBias + P.aLog + P.oNorm;   // 443,740,416
  // gated MLA block
  P.wq_a = C.qRank * D;                        // 11,010,048
  P.wq_b = C.heads * C.qkDim * C.qRank;        // 28,311,552
  P.wkv_a = C.cacheVals * D;                   // 4,128,768
  P.wkv_b = C.heads * (C.nope + C.vDim) * C.kvRank;   // 12,582,912
  P.mg = C.heads * C.vDim * D;                 // 88,080,384
  P.wo = D * C.heads * C.vDim;                 // 88,080,384
  P.mlaNorms = C.qRank + C.kvRank;
  P.mla = P.wq_a + P.wq_b + P.wkv_a + P.wkv_b + P.mg + P.wo + P.mlaNorms;   // 232,196,096
  // indexer: wq_b, wk, weights_proj, k_norm (weight + bias)
  P.iq = C.idxHeads * C.idxDim * C.qRank;      // 6,291,456
  P.ik = C.idxDim * D;                         // 917,504
  P.iw = C.idxHeads * D;                       // 229,376
  P.iknorm = 2 * C.idxDim;                     // 256
  P.indexer = P.iq + P.ik + P.iw + P.iknorm;   // 7,438,592
  P.dsa = P.mla + P.indexer;                   // 239,634,688
  // FFNs
  P.dense = 3 * D * C.ffDense;                 // 726,663,168
  P.expertMat = C.latent * C.ffExpert;         // 11,010,048
  P.expert = 3 * P.expertMat;                  // 33,030,144
  P.routed = C.experts * P.expert;             // 29,595,009,024
  P.sharedFfn = 3 * D * C.sharedWidth;         // 132,120,576
  P.latDown = C.latent * D;                    // 25,690,112
  P.latUp = D * C.latent;
  P.latNorm = C.latent;
  P.latent = P.latDown + P.latUp + P.latNorm;  // 51,383,808
  P.gateW = C.experts * D;                     // 6,422,528
  P.router = P.gateW + C.experts;              // + fp32 bias
  P.moe = P.routed + P.sharedFfn + P.latent + P.router;        // 29,784,936,832
  P.moeActive = C.topk * P.expert + P.sharedFfn + P.latent + P.router;
  // per-layer shared pieces
  P.layerNorms = 2 * D;
  P.arLayer = 4 * D;                           // two pseudo-queries, each stored as res_proj [1, 7168] + res_norm γ [7168]
  P.arOut = 2 * D;
  P.ar = C.layers * P.arLayer + P.arOut;       // 2,680,832
  // whole model
  P.embed = C.vocab * D;                       // 1,174,405,120
  P.head = C.vocab * D;
  P.finalNorm = D;
  P.vision = 401214464;                        // MoonViT-V2 encoder
  P.projector = 46144512;                      // patch merger MLP + norm
  P.kdaLayer = P.kda + P.moe + P.layerNorms + P.arLayer;          // a KDA + MoE layer
  P.mlaLayer = P.dsa + P.moe + P.layerNorms + P.arLayer;          // a Gated DSA + MoE layer
  P.layer0 = P.kda + P.dense + P.layerNorms + P.arLayer;          // KDA + dense FFN
  P.kdaLayerActive = P.kda + P.moeActive + P.layerNorms + P.arLayer;
  P.mlaLayerActive = P.dsa + P.moeActive + P.layerNorms + P.arLayer;
  P.lm = (C.kdaLayers - 1) * P.kdaLayer + C.mlaLayers * P.mlaLayer + P.layer0 + P.arOut + P.embed + P.head + P.finalNorm;
  P.total = P.lm + P.vision + P.projector;                         // 2,780,110,363,392
  // used per token, counted as in the K3 report: without the input embedding and the vision tower
  P.active = (C.kdaLayers - 1) * P.kdaLayerActive + C.mlaLayers * P.mlaLayerActive + P.layer0 + P.arOut + P.head + P.finalNorm;
  P.activeWithEmbed = P.active + P.embed;
  // storage: routed experts MXFP4 (4 bits + one E8M0 byte per 32 values), a few fp32 tensors, the rest bf16
  P.q4BytesPerParam = 4.25 / 8;
  P.expertBytes = P.expert * P.q4BytesPerParam;                    // 17,547,264 B
  P.q4Params = C.moeLayers * P.routed;                             // 2,722,740,830,208
  P.fp32Params = C.kdaLayers * (P.conv + P.dtBias + P.aLog + P.oNorm) + C.moeLayers * C.experts;   // 11,122,432
  P.bf16Params = P.total - P.q4Params - P.fp32Params;              // 57,358,410,752
  P.bytes = P.q4Params * P.q4BytesPerParam + 2 * P.bf16Params + 4 * P.fp32Params;   // 1,561,217,377,280 B

  // ------------------------------------------------------------------ cost model
  // Each cost is {flops, w (weight bytes read), a (activation bytes read + written)} for one layer.
  const WB = { bf16: 2, fp32: 4, mxfp4: P.q4BytesPerParam };
  const cost = {
    gemm(M, K, N, dt) { return { flops: 2 * M * K * N, w: K * N * WB[dt || 'bf16'], a: 2 * M * K + 2 * M * N }; },
    norm(T, n) { return { flops: 4 * T * n, w: 2 * n, a: 4 * T * n }; },
    elt(T, n, f, reads) { return { flops: (f || 1) * T * n, w: 0, a: 2 * T * n * ((reads || 1) + 1) }; },
    zero() { return { flops: 0, w: 0, a: 0 }; },
    sum(list) {
      return list.reduce((s, c) => ({ flops: s.flops + c.flops, w: s.w + c.w, a: s.a + c.a }), { flops: 0, w: 0, a: 0 });
    },
    scale(c, k) { return { flops: c.flops * k, w: c.w * k, a: c.a * k }; },
    // query-key pairs actually computed per sequence and head (causal kernels skip the masked triangle)
    pairs(c) { const start = c.L - c.S; return c.S * start + c.S * (c.S + 1) / 2; },
    // the same when each query keeps at most k of its visible keys
    pairsSparse(c, k) {
      k = k == null ? C.idxTopk : k;
      const start = c.L - c.S, n1 = Math.max(0, Math.min(c.S, k - start));   // queries that still see fewer than k keys
      return n1 * start + n1 * (n1 + 1) / 2 + (c.S - n1) * k;
    },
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
  const params = x => si(x, '', 3).trim().replace(' T', 'T').replace(' G', 'B').replace(' M', 'M').replace(' k', 'k');

  // Shape strings such as "B,S,96,L" become "[B, S, 96, L]" or, numerically, "[1, 1, 96, 4096]".
  const SYM = { n_i: 'n<sub>i</sub>', n1: 'n+1' };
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

  // ------------------------------------------------------------------ activations and gates
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  // SiTU-GLU: β₁·tanh(a/β₁)·σ(a) · β₂·tanh(b/β₂)
  const situ = (a, b) => C.situB1 * Math.tanh(a / C.situB1) * sigmoid(a) * C.situB2 * Math.tanh(b / C.situB2);
  // K3's lower-bounded KDA decay: g = −5·σ(e^A·(z + dt_bias)), retention α = e^g ∈ (e^−5, 1)
  const kdaLogDecay = (z, A) => C.gateLow * sigmoid(Math.exp(A) * z);
  // Kimi Linear's original form, for comparison: g = −e^A·softplus(z)
  const klLogDecay = (z, A) => -Math.exp(A) * Math.log1p(Math.exp(z));

  // Kimi K3, for the comparison tab
  const base = {
    total: P.total - C.mlaLayers * P.indexer, active: P.active - C.mlaLayers * P.indexer, bytes: P.bytes - 2 * C.mlaLayers * P.indexer,
    // attention core of all 24 MLA layers for one decode step of one sequence (scores, scale, softmax, value mix)
    core: L => C.mlaLayers * L * C.heads * (2 * C.cacheVals + 7 + 2 * C.kvRank),
  };

  window.KK31 = { C, P, HW, cost, fmt: { si, int, time, params }, shape, numel, tpl, mulberry32, gauss, sigmoid, situ, kdaLogDecay, klLogDecay, kvBytes, stateBytes, cacheBytes, readK3, readK31, base };
})();
