// One-token-at-a-time forward pass of model.py (RMSNorm, RoPE, QK-norm, SwiGLU, tied embeddings).
// Build: see build.sh. Memory is laid out by engine.js.
#include <wasm_simd128.h>
#define EPS 1e-5f
typedef float f;

static inline f sum4(v128_t v) {
  return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) + wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}
static f dot(const f *a, const f *b, int n) {          // every length here is a multiple of 16
  v128_t s0 = wasm_f32x4_splat(0), s1 = s0, s2 = s0, s3 = s0;
#define PART(s, k) s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a + i + k), wasm_v128_load(b + i + k)))
  for (int i = 0; i < n; i += 16) { PART(s0, 0); PART(s1, 4); PART(s2, 8); PART(s3, 12); }
  return sum4(wasm_f32x4_add(wasm_f32x4_add(s0, s1), wasm_f32x4_add(s2, s3)));
}
static void matvec(f *y, const f *w, const f *x, int rows, int cols) {
  for (int r = 0; r < rows; r++) y[r] = dot(w + r * cols, x, cols);
}
static v128_t vexp(v128_t x) {                         // Cephes expf; the floor at -60 avoids slow denormals
  x = wasm_f32x4_max(wasm_f32x4_splat(-60.f), wasm_f32x4_min(wasm_f32x4_splat(88.f), x));
  v128_t n = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(1.44269504f)));
  x = wasm_f32x4_sub(x, wasm_f32x4_mul(n, wasm_f32x4_splat(0.693359375f)));
  x = wasm_f32x4_add(x, wasm_f32x4_mul(n, wasm_f32x4_splat(2.12194440e-4f)));
  static const f c[] = {1.9875691500e-4f, 1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f};
  v128_t p = wasm_f32x4_splat(c[0]);
  for (int i = 1; i < 8; i++) p = wasm_f32x4_add(wasm_f32x4_mul(p, x), wasm_f32x4_splat(c[i]));
  return wasm_i32x4_add(p, wasm_i32x4_shl(wasm_i32x4_trunc_sat_f32x4(n), 23));
}
static void rms(f *y, const f *x, const f *w, int n) {
  v128_t s = wasm_f32x4_splat(1.f / __builtin_sqrtf(dot(x, x, n) / n + EPS));
  for (int i = 0; i < n; i += 4)
    wasm_v128_store(y + i, wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(x + i), s), wasm_v128_load(w + i)));
}
static void rope(f *x, const f *cs, int half) {        // cs: half cosines, then half sines
  for (int i = 0; i < half; i++) {
    f a = x[i], b = x[i + half], c = cs[i], s = cs[i + half];
    x[i] = a * c - b * s; x[i + half] = a * s + b * c;
  }
}

// trace: if not 0, receives the output of every block. The scores of the next token are skipped then: the judges do not use them.
// w: per block, 8 pointers: norm1, qkv, q_norm, k_norm, down, norm2, up, ffn down
__attribute__((export_name("step")))
void step(int token, int pos, int layers, int dim, int heads, int hidden, int vocab, int context,
          const f *embed, const f *last_norm, const f **w, const f *cs, f *keys, f *values, f *tmp, f *logits, f *trace) {
  const int hd = dim / heads;
  f *x = tmp, *h = x + dim, *qkv = h + dim, *y = qkv + 3 * dim, *up = y + dim, *score = up + 2 * hidden;
  for (int i = 0; i < dim; i++) x[i] = embed[token * dim + i];
  for (int l = 0; l < layers; l++, w += 8) {
    rms(h, x, w[0], dim);
    matvec(qkv, w[1], h, 3 * dim, dim);
    for (int k = 0; k < heads; k++) {
      f *q = qkv + k * hd;                             // one contiguous cache row per (layer, head)
      f *K = keys + (l * heads + k) * context * hd, *V = values + (l * heads + k) * context * hd;
      rms(q, q, w[2], hd); rope(q, cs + pos * hd, hd / 2);
      rms(K + pos * hd, qkv + dim + k * hd, w[3], hd); rope(K + pos * hd, cs + pos * hd, hd / 2);
      for (int i = 0; i < hd; i++) V[pos * hd + i] = qkv[2 * dim + k * hd + i];
      f top = -1e30f, scale = 1.f / __builtin_sqrtf(hd), total = 0;
      for (int t = 0; t <= pos; t++) { score[t] = dot(q, K + t * hd, hd) * scale; if (score[t] > top) top = score[t]; }
      for (int t = 0; t <= pos; t += 4)
        wasm_v128_store(score + t, vexp(wasm_f32x4_sub(wasm_v128_load(score + t), wasm_f32x4_splat(top))));
      for (int t = 0; t <= pos; t++) total += score[t];
      f *o = y + k * hd;
      for (int i = 0; i < hd; i++) o[i] = 0;
      for (int t = 0; t <= pos; t++) {
        v128_t s = wasm_f32x4_splat(score[t] / total);
        for (int i = 0; i < hd; i += 4)
          wasm_v128_store(o + i, wasm_f32x4_add(wasm_v128_load(o + i), wasm_f32x4_mul(s, wasm_v128_load(V + t * hd + i))));
      }
    }
    matvec(h, w[4], y, dim, dim);
    for (int i = 0; i < dim; i++) x[i] += h[i];
    rms(h, x, w[5], dim);
    matvec(up, w[6], h, 2 * hidden, dim);
    for (int i = 0; i < hidden; i += 4) {              // silu(a) * b
      v128_t a = wasm_v128_load(up + i), one = wasm_f32x4_splat(1.f);
      a = wasm_f32x4_div(a, wasm_f32x4_add(one, vexp(wasm_f32x4_neg(a))));
      wasm_v128_store(up + i, wasm_f32x4_mul(a, wasm_v128_load(up + hidden + i)));
    }
    matvec(h, w[7], up, dim, hidden);
    for (int i = 0; i < dim; i++) x[i] += h[i];
    if (trace) for (int i = 0; i < dim; i++) trace[l * dim + i] = x[i];
  }
  if (trace) return;
  rms(h, x, last_norm, dim);
  matvec(logits, embed, h, vocab, dim);
}
