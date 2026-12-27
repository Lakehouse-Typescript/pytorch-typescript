import type { Storage } from "./tensor.js";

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

// The softmax derivative is unchanged by adding a constant to every
// upstream value. Subtract the most probable entry first so its derivative
// survives even when its probability rounds to one. Consume g in place.
export function softmaxBackward(
  p: Float64Array,
  g: Float64Array,
  start: number,
  width: number,
  stride: number,
  factor = 1,
) {
  const end = start + width * stride;
  let peak = start;
  let magnitude = 0;
  for (let i = start; i < end; i += stride) {
    if (p[i] > p[peak]) peak = i;
    magnitude = Math.max(magnitude, Math.abs(g[i]));
  }
  // Leave room for two subtractions between opposite finite extremes.
  const scale = magnitude > Number.MAX_VALUE / 4 ? 0.25 : 1;
  const shift = Number.isFinite(g[peak]) ? g[peak] * scale : 0;
  let mean = 0;
  for (let i = start; i < end; i += stride) {
    g[i] = g[i] * scale - shift;
    mean += p[i] * g[i];
  }
  // Without a dominant entry, refine the mean around the first estimate.
  // This keeps small gradients accurate even on wide, nearly uniform rows.
  if (p[peak] <= 0.5 && Number.isFinite(mean)) {
    let correction = 0;
    for (let i = start; i < end; i += stride) correction += p[i] * (g[i] - mean);
    mean += correction;
  }
  for (let i = start; i < end; i += stride) g[i] = ((p[i] * (g[i] - mean)) / scale) * factor;
}
