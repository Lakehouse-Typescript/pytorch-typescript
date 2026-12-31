import type { Storage } from "./tensor.js";

// Apply the softmax derivative to one row. Attention reuses g as the output,
// so finish all reductions before writing any gradients.
export function softmaxBackward(
  p: Float64Array,
  g: Float64Array,
  out: Float64Array,
  start: number,
  width: number,
  stride: number,
  scale = 1,
) {
  const end = start + width * stride;
  let sum = 0, peak = -1;
  for (let i = start; i < end; i += stride) {
    sum += p[i] * g[i];
    if (p[i] > 0.5) {
      peak = i;
    }
  }
  // Subtracting a common offset leaves the derivative unchanged. When the
  // mean is closer to g[peak] than to zero, center there so tiny terms survive
  // even when p[peak] rounds to 1. Keep the original sum for nonfinite shifts.
  let offset = 0;
  if (peak !== -1 && Math.abs(sum - g[peak]) <= Math.abs(sum)) {
    const origin = g[peak];
    let centered = 0;
    for (let i = start; i < end; i += stride) {
      centered += p[i] * (g[i] - origin);
    }
    if (Number.isFinite(centered)) {
      offset = origin;
      sum = centered;
    }
  }
  for (let i = start; i < end; i += stride) {
    out[i] = p[i] * (g[i] - offset - sum) * scale;
  }
}

// Keep one exp(max - max) out of the sum. Even thousands of small terms
// can disappear if they are added to 1 individually. Ties still contribute
// once per remaining maximum, and undefined shifts propagate NaN.
export function expTail(
  x: Storage,
  start: number,
  width: number,
  stride: number,
  max: number,
  exps?: Float64Array,
) {
  let tail = 0;
  let skipMax = Number.isFinite(max);
  for (let j = 0; j < width; j++) {
    const i = start + j * stride;
    if (skipMax && x[i] === max) {
      if (exps) exps[i] = 1;
      skipMax = false;
      continue;
    }
    const exp = Math.exp(x[i] - max);
    if (exps) exps[i] = exp;
    tail += exp;
  }
  return tail;
}
