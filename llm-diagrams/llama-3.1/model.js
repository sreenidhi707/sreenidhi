/* Llama 3.1 inference explorer: model constants for the three sizes, parameter counts, cost model and formatting.
   Sources: config.json of Llama-3.1-8B / 70B / 405B-Instruct (Hugging Face mirrors of the gated meta-llama repos),
   transformers src/transformers/models/llama/modeling_llama.py and modeling_rope_utils.py (_compute_llama3_parameters),
   meta-llama/llama-models models/llama3/quantization/loader.py (FP8 recipe), The Llama 3 Herd of Models (arXiv 2407.21783).
   The size is chosen with #size=8b | 70b | 405b in the address bar (default 405b). */
(function () {
  'use strict';

  // ------------------------------------------------------------------ the three released sizes (config.json)
  const SIZES = {
    '8b': { name: '8B', d: 4096, layers: 32, heads: 32, ff: 14336 },
    '70b': { name: '70B', d: 8192, layers: 80, heads: 64, ff: 28672 },
    '405b': { name: '405B', d: 16384, layers: 126, heads: 128, ff: 53248 },
  };
  const COMMON = {
    vocab: 128256, kvHeads: 8, headDim: 128, eps: 1e-5, maxPos: 131072,
    ropeTheta: 500000, ropeFactor: 8, lowFreqFactor: 1, highFreqFactor: 4, origMax: 8192,
  };
  let size = '405b';
  try { const m = /(?:^|[#&])size=(8b|70b|405b)/.exec(location.hash); if (m) size = m[1]; } catch (e) { /* no location */ }

  function build(key) {
    const C = Object.assign({ key, name: SIZES[key].name }, COMMON, SIZES[key]);
    C.qDim = C.heads * C.headDim;                  // equals d for every size
    C.kvDim = C.kvHeads * C.headDim;               // 1,024
    C.groups = C.heads / C.kvHeads;                // query heads per KV head: 4 / 8 / 16
    C.kvValsTokLayer = 2 * C.kvDim;                // K + V: 2,048 values
    C.kvBytesTokLayer = 2 * C.kvValsTokLayer;      // 4,096 B in bf16
    C.kvBytesTok = C.kvBytesTokLayer * C.layers;   // per token, whole model
    C.mhaBytesTok = 2 * 2 * C.qDim * C.layers;     // the same model with one KV head per query head

    const P = {};
    P.wq = C.d * C.qDim; P.wk = C.d * C.kvDim; P.wv = C.d * C.kvDim; P.wo = C.qDim * C.d;
    P.attn = P.wq + P.wk + P.wv + P.wo;
    P.mat = C.d * C.ff;                            // one of gate / up / down
    P.mlp = 3 * P.mat;
    P.norms = 2 * C.d;
    P.layer = P.attn + P.mlp + P.norms;
    P.embed = C.vocab * C.d; P.head = C.vocab * C.d; P.finalNorm = C.d;
    P.total = C.layers * P.layer + P.embed + P.head + P.finalNorm;
    P.bytes = 2 * P.total;
    // Meta's FP8 recipe (405B-Instruct-FP8): gate, up and down of layers 1 … n-2 in FP8 with one fp32 scale per output row
    P.fp8Layers = C.layers - 2;
    P.fp8Params = P.fp8Layers * P.mlp;
    P.fp8Scales = P.fp8Layers * (2 * C.ff + C.d);
    P.bytesFp8 = 2 * (P.total - P.fp8Params) + P.fp8Params + 4 * P.fp8Scales;
    return { C, P };
  }
  const ALL = {};
  Object.keys(SIZES).forEach(k => { ALL[k] = build(k); });
  const C = ALL[size].C, P = ALL[size].P;

  const kvBytes = (B, L) => B * L * C.kvBytesTok;
  const cacheBytes = kvBytes;

  // Spec-sheet peaks of a common serving GPU (dense bf16, no sparsity)
  const HW = { name: 'H100 SXM', bf16: 989e12, fp8: 1979e12, hbm: 3.35e12, mem: 80e9 };
  HW.ridge = HW.bf16 / HW.hbm;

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

  // Shape strings such as "B,S,128,L" become "[B, S, 128, L]" or, numerically, "[1, 1, 128, 4096]".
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

  // ------------------------------------------------------------------ RoPE: 64 pairs, with Llama 3.1's frequency scaling
  // Same rule as transformers _compute_llama3_parameters: wavelengths below 8192 / 4 = 2048 tokens are kept,
  // wavelengths above 8192 / 1 are stretched 8×, the band in between is blended smoothly.
  function rope() {
    const out = [], dim = C.headDim;
    const lowWl = C.origMax / C.lowFreqFactor, highWl = C.origMax / C.highFreqFactor;
    for (let j = 0; j < dim / 2; j++) {
      const theta = Math.pow(C.ropeTheta, -(2 * j) / dim), wl = 2 * Math.PI / theta;
      let scaled, band;
      if (wl < highWl) { scaled = theta; band = 'high'; }
      else if (wl > lowWl) { scaled = theta / C.ropeFactor; band = 'low'; }
      else {
        const s = (C.origMax / wl - C.lowFreqFactor) / (C.highFreqFactor - C.lowFreqFactor);
        scaled = (1 - s) * theta / C.ropeFactor + s * theta; band = 'mid';
      }
      out.push({ j, theta, scaled, wl, wlScaled: 2 * Math.PI / scaled, band });
    }
    return out;
  }

  window.LL31 = { C, P, HW, ALL, SIZES, size, cost, fmt: { si, int, time, pm }, shape, numel, tpl, mulberry32, rope, kvBytes, cacheBytes };
})();
