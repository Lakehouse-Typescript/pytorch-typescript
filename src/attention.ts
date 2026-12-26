import { multiply, multiplyRows } from "./matrix.js";
import { numel, same } from "./shape.js";
import { isGradEnabled, type Storage, Tensor } from "./tensor.js";

function bounded(data: Storage, limit: number) {
  for (let i = 0; i < data.length; i++) if (!(Math.abs(data[i]) <= limit)) return false;
  return true;
}

// Compute one block of queries at a time. In causal attention the last
// query in a block determines the prefix needed by both matrix products.
export function causalAttention(query: Tensor, key: Tensor, value: Tensor, scale: number) {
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

  const track = isGradEnabled() && (query.requiresGrad || key.requiresGrad || value.requiresGrad);
  // When only V needs gradients, the original graph saves the probabilities
  // and allows Q and K to change. Snapshot those inputs for recomputation.
  if (track && !query.requiresGrad && !key.requiresGrad) {
    query = query.detach();
    key = key.detach();
  }

  const tile = Math.min(32, rows);
  const prefix = Math.min(rows, cols);
  const batches = numel(batch);
  const shape = [...batch, rows, width];
  const Float = dtype === "float32" ? Float32Array : Float64Array;
  const out = new Float(numel(shape));

  // Scratch belongs to one pass. Backward recomputes each block instead of
  // retaining a quadratic matrix of probabilities on the autograd graph.
  function blocks(
    pass: "forward" | "backward" | "fullBackward",
    visit: (offset: number, source: number, count: number, n: number, p: Float64Array, rounded: Storage) => void,
  ) {
    const full = pass === "fullBackward";
    const p = new Float64Array(tile * (full ? cols : prefix));
    const rounded = dtype === "float32" ? new Float32Array(p.length) : p;
    // Forward only needs stored probabilities. Backward also needs double
    // precision probabilities for the softmax derivative, like Tensor.normalize.
    const probabilities = pass === "forward" ? rounded : p;
    for (let b = 0; b < batches; b++) {
      const source = b * cols;
      for (let start = 0; start < rows; start += tile) {
        const count = Math.min(tile, rows - start);
        const offset = b * rows + start;
        const n = full ? cols : Math.min(cols, start + count);
        p.fill(0, 0, count * n);
        multiplyRows(query.raw, offset * depth, key.raw, source * depth, p, 0, count, n, depth);
        for (let r = 0; r < count; r++) {
          const base = r * n;
          const end = base + Math.min(n, start + r + 1);
          let max = -Infinity;
          for (let i = base; i < end; i++) {
            // Round the dot product and the scaling separately, just like matmul().mul().
            p[i] = round(round(p[i]) * factor);
            max = Math.max(max, p[i]);
          }
          let sum = 0;
          for (let i = base; i < end; i++) {
            p[i] = Math.exp(p[i] - max);
            sum += p[i];
          }
          for (let i = base; i < end; i++) probabilities[i] = p[i] / sum;
          probabilities.fill(0, end, base + n);
        }
        if (rounded !== probabilities) rounded.set(p.subarray(0, count * n));
        visit(offset, source, count, n, p, rounded);
      }
    }
  }

  function forward() {
    const result = new Float64Array(tile * width);
    blocks("forward", (offset, source, count, n, _, rounded) => {
      result.fill(0);
      multiply(rounded, 0, n, 1, value.raw, source * width, result, 0, count, width, n);
      out.set(result.subarray(0, count * width), offset * width);
    });
  }
  forward();
  if (!track) return new Tensor(out, { dtype }, shape);

  const inputs = [query, key, value];
  const needsGrad = inputs.map((x) => x.requiresGrad);
  const pending: [Tensor, Float64Array][] = [];
  function backward(g: Float64Array) {
    const [dq, dk, dv] = inputs.map((x, i) => (needsGrad[i] ? new Float64Array(x.numel()) : undefined));
    // A masked zero times an infinite gradient is NaN. Include every key
    // if g or g @ V.T could be nonfinite, even beyond the causal prefix.
    const limit = Math.sqrt(2 ** 1022 / width);
    const full = !bounded(g, limit) || !bounded(value.raw, limit);
    const dp = dq || dk ? new Float64Array(tile * (full ? cols : prefix)) : undefined;
    blocks(full ? "fullBackward" : "backward", (offset, source, count, n, p, rounded) => {
      const dest = offset * width;
      if (dv) multiply(rounded, 0, 1, n, g, dest, dv, source * width, n, width, count);
      if (!dp) return;
      dp.fill(0, 0, count * n);
      multiplyRows(g, dest, value.raw, source * width, dp, 0, count, n, width);
      // Reuse dP for d(Q @ K.T), including the derivative of scaling.
      for (let base = 0; base < count * n; base += n) {
        const end = base + n;
        let sum = 0;
        for (let i = base; i < end; i++) sum += p[i] * dp[i];
        for (let i = base; i < end; i++) dp[i] = p[i] * (dp[i] - sum) * factor;
      }
      if (dq) multiply(dp, 0, n, 1, key.raw, source * depth, dq, offset * depth, count, depth, n);
      if (dk) multiply(dp, 0, 1, n, query.raw, offset * depth, dk, source * depth, n, depth, count);
    });
    // For shared inputs, the final matmul contributed dV before dQ and dK.
    if (dv) pending.push([value, dv]);
    if (dq) pending.push([query, dq]);
    if (dk) pending.push([key, dk]);
  }

  // Autograd pulls all active edges consecutively. Run backward once and
  // hand out each parent's contributions in the original accumulation order.
  const pull = (x: Tensor) => (g: Float64Array) => {
    if (!pending.length) backward(g);
    const index = pending.findIndex(([parent]) => parent === x);
    return pending.splice(index, 1)[0][1];
  };
  return Tensor.fromBuffer(shape, dtype, out, inputs.map((x) => [x, pull(x)]));
}
