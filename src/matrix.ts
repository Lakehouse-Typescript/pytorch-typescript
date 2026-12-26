import type { Storage } from "./tensor.js";

// Add A @ B to C. Strides let us read either matrix in its original layout.
// A four-by-four tile shares reads of both inputs. Each sum stays in JS double
// precision and visits the reduction dimension in input order.
function product(
  a: Storage,
  a0: number,
  rowStride: number,
  innerStride: number,
  b: Storage,
  b0: number,
  out: Float64Array,
  dest: number,
  m: number,
  n: number,
  k: number,
  step: number,
  col: number,
) {
  let i = 0;
  for (; i + 3 < m; i += 4, a0 += 4 * rowStride, dest += 4 * n) {
    let j = 0;
    for (; j + 3 < n; j += 4) {
      const d = dest + j,
        e = d + n,
        f = e + n,
        h = f + n;
      let s0 = out[d],
        s1 = out[d + 1],
        s2 = out[d + 2],
        s3 = out[d + 3];
      let t0 = out[e],
        t1 = out[e + 1],
        t2 = out[e + 2],
        t3 = out[e + 3];
      let u0 = out[f],
        u1 = out[f + 1],
        u2 = out[f + 2],
        u3 = out[f + 3];
      let v0 = out[h],
        v1 = out[h + 1],
        v2 = out[h + 2],
        v3 = out[h + 3];
      for (let p = 0, x = a0, y = b0 + j * col; p < k; p++, x += innerStride, y += step) {
        const left0 = a[x],
          left1 = a[x + rowStride],
          left2 = a[x + 2 * rowStride],
          left3 = a[x + 3 * rowStride];
        const w0 = b[y],
          w1 = b[y + col],
          w2 = b[y + 2 * col],
          w3 = b[y + 3 * col];
        s0 += left0 * w0;
        s1 += left0 * w1;
        s2 += left0 * w2;
        s3 += left0 * w3;
        t0 += left1 * w0;
        t1 += left1 * w1;
        t2 += left1 * w2;
        t3 += left1 * w3;
        u0 += left2 * w0;
        u1 += left2 * w1;
        u2 += left2 * w2;
        u3 += left2 * w3;
        v0 += left3 * w0;
        v1 += left3 * w1;
        v2 += left3 * w2;
        v3 += left3 * w3;
      }
      out[d] = s0;
      out[d + 1] = s1;
      out[d + 2] = s2;
      out[d + 3] = s3;
      out[e] = t0;
      out[e + 1] = t1;
      out[e + 2] = t2;
      out[e + 3] = t3;
      out[f] = u0;
      out[f + 1] = u1;
      out[f + 2] = u2;
      out[f + 3] = u3;
      out[h] = v0;
      out[h + 1] = v1;
      out[h + 2] = v2;
      out[h + 3] = v3;
    }
    for (; j < n; j++) {
      let s = out[dest + j],
        t = out[dest + n + j],
        u = out[dest + 2 * n + j],
        v = out[dest + 3 * n + j];
      for (let p = 0, x = a0, y = b0 + j * col; p < k; p++, x += innerStride, y += step) {
        s += a[x] * b[y];
        t += a[x + rowStride] * b[y];
        u += a[x + 2 * rowStride] * b[y];
        v += a[x + 3 * rowStride] * b[y];
      }
      out[dest + j] = s;
      out[dest + n + j] = t;
      out[dest + 2 * n + j] = u;
      out[dest + 3 * n + j] = v;
    }
  }
  for (; i < m; i++, a0 += rowStride, dest += n) {
    let j = 0;
    for (; j + 3 < n; j += 4) {
      let s0 = out[dest + j],
        s1 = out[dest + j + 1],
        s2 = out[dest + j + 2],
        s3 = out[dest + j + 3];
      for (let p = 0, x = a0, y = b0 + j * col; p < k; p++, x += innerStride, y += step) {
        const v = a[x];
        s0 += v * b[y];
        s1 += v * b[y + col];
        s2 += v * b[y + 2 * col];
        s3 += v * b[y + 3 * col];
      }
      out[dest + j] = s0;
      out[dest + j + 1] = s1;
      out[dest + j + 2] = s2;
      out[dest + j + 3] = s3;
    }
    for (; j < n; j++) {
      let sum = out[dest + j];
      for (let p = 0, x = a0, y = b0 + j * col; p < k; p++, x += innerStride, y += step) sum += a[x] * b[y];
      out[dest + j] = sum;
    }
  }
}

export function multiply(
  a: Storage,
  a0: number,
  rowStride: number,
  innerStride: number,
  b: Storage,
  b0: number,
  out: Float64Array,
  dest: number,
  m: number,
  n: number,
  k: number,
) {
  product(a, a0, rowStride, innerStride, b, b0, out, dest, m, n, k, n, 1);
}

export function multiplyRows(
  a: Storage,
  a0: number,
  b: Storage,
  b0: number,
  out: Float64Array,
  dest: number,
  m: number,
  n: number,
  k: number,
) {
  product(a, a0, k, 1, b, b0, out, dest, m, n, k, 1, k);
}
