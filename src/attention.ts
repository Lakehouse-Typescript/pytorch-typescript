import { multiply, multiplyRows } from "./matrix.js";
import { numel, same } from "./shape.js";
import { type Storage, type Tensor, zeros } from "./tensor.js";

function bounded(data: Storage, limit: number) {
  for (let i = 0; i < data.length; i++) if (!(Math.abs(data[i]) <= limit)) return false;
  return true;
}

// Compute one block of queries at a time. In causal attention the last
// query in a block determines the prefix needed by both matrix products.
export function inferCausalAttention(query: Tensor, key: Tensor, value: Tensor, scale: number) {
  const batch = query.shape.slice(0, -2);
  const [rows, depth] = query.shape.slice(-2);
  const cols = key.size(-2),
    width = value.size(-1);
  const dtype = query.dtype;
  if (
    !query.numel() ||
    !cols ||
    !width ||
    !query.isFloatingPoint() ||
    key.dtype !== dtype ||
    value.dtype !== dtype ||
    key.size(-1) !== depth ||
    !same(batch, key.shape.slice(0, -2)) ||
    !same(batch, value.shape.slice(0, -2))
  ) return;

  const round = dtype === "float32" ? Math.fround : (x: number) => x;
  const factor = round(scale);
  // A masked infinity can still produce NaN. Bound depth * Q * K * scale
  // below half the dtype maximum, and rule out zero times a nonfinite value.
  const limit = Math.cbrt((dtype === "float32" ? 2 ** 126 : 2 ** 1022) / depth);
  if (
    !(Math.abs(factor) <= limit) ||
    !bounded(query.raw, limit) ||
    !bounded(key.raw, limit) ||
    !bounded(value.raw, Number.MAX_VALUE)
  ) return;

  const tile = Math.min(32, rows);
  const scores = new Float64Array(tile * Math.min(rows, cols));
  const probs = dtype === "float32" ? new Float32Array(scores.length) : scores;
  const result = new Float64Array(tile * width);
  const out = zeros([...batch, rows, width], { dtype });
  const batches = numel(batch);
  for (let b = 0; b < batches; b++) {
    for (let start = 0; start < rows; start += tile) {
      const count = Math.min(tile, rows - start);
      const offset = b * rows + start;
      const n = Math.min(cols, start + count);
      scores.fill(0, 0, count * n);
      multiplyRows(query.raw, offset * depth, key.raw, b * cols * depth, scores, 0, count, n, depth);
      for (let r = 0; r < count; r++) {
        const base = r * n;
        const end = base + Math.min(n, start + r + 1);
        let max = -Infinity;
        for (let i = base; i < end; i++) {
          // Round the dot product and the scaling separately, just like matmul().mul().
          scores[i] = round(round(scores[i]) * factor);
          max = Math.max(max, scores[i]);
        }
        let sum = 0;
        for (let i = base; i < end; i++) {
          scores[i] = Math.exp(scores[i] - max);
          sum += scores[i];
        }
        for (let i = base; i < end; i++) probs[i] = scores[i] / sum;
        probs.fill(0, end, base + n);
      }
      result.fill(0);
      multiply(probs, 0, n, 1, value.raw, b * cols * width, result, 0, count, width, n);
      out.raw.set(result.subarray(0, count * width), offset * width);
    }
  }
  return out;
}
