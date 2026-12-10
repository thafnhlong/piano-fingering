/*
 * Pure-JS inference for the lumikey FingeringTransformer
 * (PyTorch nn.TransformerEncoder, post-LayerNorm, ReLU, d_model=64, 4 heads, 3 layers, ff=128).
 * No WebAssembly / ONNX Runtime needed, so it works offline from file://.
 */
(function (root) {
  "use strict";

  function decodeWeights(spec) {
    const bin = atob(spec.data);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const all = new Float32Array(bytes.buffer);
    const W = {};
    for (const k in spec.layout) {
      const [off, shape] = spec.layout[k];
      const n = shape.reduce((a, b) => a * b, 1);
      W[k] = all.subarray(off, off + n);
    }
    return W;
  }

  // y[o] = b[o] + sum_i W[o, i] * x[xOff + i]
  function linear(W, b, nOut, nIn, x, xOff, y, yOff) {
    for (let o = 0; o < nOut; o++) {
      let s = b[o];
      const w = o * nIn;
      let i = 0;
      for (; i + 3 < nIn; i += 4)
        s += W[w + i] * x[xOff + i] + W[w + i + 1] * x[xOff + i + 1] + W[w + i + 2] * x[xOff + i + 2] + W[w + i + 3] * x[xOff + i + 3];
      for (; i < nIn; i++) s += W[w + i] * x[xOff + i];
      y[yOff + o] = s;
    }
  }

  function layerNorm(x, off, n, g, b) {
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[off + i];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) { const d = x[off + i] - mean; v += d * d; }
    const inv = 1 / Math.sqrt(v / n + 1e-5);
    for (let i = 0; i < n; i++) x[off + i] = (x[off + i] - mean) * inv * g[i] + b[i];
  }

  function createTransformer(spec, opts) {
    const W = decodeWeights(spec);
    const T = 26, D = 64, H = 4, HD = 16, F = 128, L = 3, CUR = 5;
    const scale = 1 / Math.sqrt(HD);
    const LY = [];
    for (let l = 0; l < L; l++) LY.push({
      qw: W[`l${l}_qkv_w`], qb: W[`l${l}_qkv_b`], ow: W[`l${l}_o_w`], ob: W[`l${l}_o_b`],
      f1w: W[`l${l}_f1_w`], f1b: W[`l${l}_f1_b`], f2w: W[`l${l}_f2_w`], f2b: W[`l${l}_f2_b`],
      n1w: W[`l${l}_norm1_w`], n1b: W[`l${l}_norm1_b`], n2w: W[`l${l}_norm2_w`], n2b: W[`l${l}_norm2_b`],
    });
    const x = new Float32Array(T * D), qkv = new Float32Array(T * 3 * D), ctx = new Float32Array(T * D);
    const tmp = new Float32Array(D), ff = new Float32Array(F), sc = new Float32Array(T);

    function attentionRow(t, out, outOff) {
      for (let h = 0; h < H; h++) {
        const qo = t * 3 * D + h * HD;
        let mx = -Infinity;
        for (let j = 0; j < T; j++) {
          const ko = j * 3 * D + D + h * HD;
          let s = 0;
          for (let d = 0; d < HD; d++) s += qkv[qo + d] * qkv[ko + d];
          s *= scale; sc[j] = s; if (s > mx) mx = s;
        }
        let sum = 0;
        for (let j = 0; j < T; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
        for (let d = 0; d < HD; d++) out[outOff + h * HD + d] = 0;
        for (let j = 0; j < T; j++) {
          const p = sc[j] / sum, vo = j * 3 * D + 2 * D + h * HD;
          for (let d = 0; d < HD; d++) out[outOff + h * HD + d] += p * qkv[vo + d];
        }
      }
    }

    function feedForwardRow(ly, off) {
      linear(ly.f1w, ly.f1b, F, D, x, off, ff, 0);
      for (let i = 0; i < F; i++) if (ff[i] < 0) ff[i] = 0;
      linear(ly.f2w, ly.f2b, D, F, ff, 0, tmp, 0);
      for (let i = 0; i < D; i++) x[off + i] += tmp[i];
      layerNorm(x, off, D, ly.n2w, ly.n2b);
    }

    /** tokens: Float32Array(B*130). Returns Float32Array(B*5) logits. */
    function forward(tokens, B) {
      const logits = new Float32Array(B * 5);
      for (let b = 0; b < B; b++) {
        const tb = b * T * 5;
        for (let t = 0; t < T; t++) {
          linear(W.in_w, W.in_b, D, 5, tokens, tb + t * 5, x, t * D);
          for (let d = 0; d < D; d++) x[t * D + d] += W.pe[t * D + d];
        }
        for (let l = 0; l < L; l++) {
          const ly = LY[l];
          for (let t = 0; t < T; t++) linear(ly.qw, ly.qb, 3 * D, D, x, t * D, qkv, t * 3 * D);
          // in the last layer only the current-note token feeds the output head
          const t0 = l === L - 1 ? CUR : 0, t1 = l === L - 1 ? CUR + 1 : T;
          for (let t = t0; t < t1; t++) attentionRow(t, ctx, t * D);
          for (let t = t0; t < t1; t++) {
            linear(ly.ow, ly.ob, D, D, ctx, t * D, tmp, 0);
            for (let d = 0; d < D; d++) x[t * D + d] += tmp[d];
            layerNorm(x, t * D, D, ly.n1w, ly.n1b);
            feedForwardRow(ly, t * D);
          }
        }
        linear(W.head_w, W.head_b, 5, D, x, CUR * D, logits, b * 5);
      }
      return logits;
    }
    return { forward };
  }

  const api = { createTransformer };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.FingeringTransformer = api;
})(typeof self !== "undefined" ? self : this);
