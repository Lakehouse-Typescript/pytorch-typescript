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
