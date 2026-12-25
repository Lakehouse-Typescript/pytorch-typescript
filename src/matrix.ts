import type { Storage } from "./tensor.js";

// Add A @ B to C. Strides let us read either matrix in its original layout.
// A two-by-four tile shares reads of both inputs. Each sum stays in JS double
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
  for (; i + 1 < m; i += 2, a0 += 2 * rowStride, dest += 2 * n) {
    let j = 0;
    for (; j + 3 < n; j += 4) {
      const d = dest + j,
        e = d + n;
      let s0 = out[d],
        s1 = out[d + 1],
        s2 = out[d + 2],
        s3 = out[d + 3];
      let t0 = out[e],
        t1 = out[e + 1],
        t2 = out[e + 2],
        t3 = out[e + 3];
      for (let p = 0, x = a0, y = b0 + j * col; p < k; p++, x += innerStride, y += step) {
        const u = a[x],
          v = a[x + rowStride];
        const w0 = b[y],
          w1 = b[y + col],
          w2 = b[y + 2 * col],
          w3 = b[y + 3 * col];
        s0 += u * w0;
        s1 += u * w1;
        s2 += u * w2;
        s3 += u * w3;
        t0 += v * w0;
        t1 += v * w1;
        t2 += v * w2;
        t3 += v * w3;
      }
      out[d] = s0;
      out[d + 1] = s1;
      out[d + 2] = s2;
      out[d + 3] = s3;
      out[e] = t0;
      out[e + 1] = t1;
      out[e + 2] = t2;
      out[e + 3] = t3;
    }
    for (; j < n; j++) {
      let s = out[dest + j],
        t = out[dest + n + j];
      for (let p = 0, x = a0, y = b0 + j * col; p < k; p++, x += innerStride, y += step) {
        s += a[x] * b[y];
        t += a[x + rowStride] * b[y];
      }
      out[dest + j] = s;
      out[dest + n + j] = t;
    }
  }
  if (i < m) {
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
