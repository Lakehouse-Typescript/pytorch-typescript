import { multiply, multiplyRows } from "./matrix.js";
import { broadcast, numel, project, same, type Shape } from "./shape.js";
import { type DType, isGradEnabled, type Storage, Tensor } from "./tensor.js";

function bounded(data: Storage, limit: number) {
  for (let i = 0; i < data.length; i++) if (!(Math.abs(data[i]) <= limit)) return false;
  return true;
}

// A key padding mask has one bias per key, shared by all query rows.
// Keep its original batch layout, including heads broadcast by the caller.
function keyPadding(
  mask: Tensor,
  batch: Shape,
  cols: number,
  dtype: DType,
  limit: number,
  snapshot: boolean,
) {
  const layout = mask.shape.slice(0, -2);
  if (
    mask.shape.at(-1) !== cols ||
    (mask.shape.at(-2) ?? 1) !== 1 ||
    (mask.dtype !== "bool" && mask.dtype !== dtype) ||
    (isGradEnabled() && mask.requiresGrad) ||
    !same(broadcast(batch, layout), batch)
  ) return;

  // The general path snapshots boolean masks when constructing the bias.
  const boolean = mask.dtype === "bool";
  const bias = boolean ? new Float32Array(mask.numel()) : snapshot ? mask.data : mask.raw;
  const lengths = new Uint32Array(numel(layout));
  for (let i = 0; i < bias.length; i++) {
    if (boolean) bias[i] = mask.raw[i] ? 0 : -Infinity;
    if (bias[i] === -Infinity) continue;
    // An overflowing logit can make even masked probabilities NaN.
    if (!(Math.abs(bias[i]) <= limit)) return;
    lengths[Math.floor(i / cols)] = i % cols + 1;
  }
  return { bias, lengths, index: project(batch, layout) };
}

// Compute one block of queries at a time. Both products can skip keys
// beyond the causal prefix or the final unmasked position in the batch.
export function blockedAttention(
  query: Tensor,
  key: Tensor,
  value: Tensor,
  scale: number,
  causal: boolean,
  mask?: Tensor,
) {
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
  const bound = dtype === "float32" ? 2 ** 126 : 2 ** 1022;
  const limit = Math.cbrt(bound / depth);
  const track = isGradEnabled() && (query.requiresGrad || key.requiresGrad || value.requiresGrad);
  const onlyValue = track && !query.requiresGrad && !key.requiresGrad;
  const padding = mask && keyPadding(mask, batch, cols, dtype, bound, onlyValue);
  if (
    (mask && !padding) ||
    !(Math.abs(factor) <= limit) ||
    !bounded(query.raw, limit) ||
    !bounded(key.raw, limit) ||
    !bounded(value.raw, Number.MAX_VALUE)
  ) return;

  // When only V needs gradients, the original graph saves the probabilities
  // and allows Q and K to change. Snapshot those inputs for recomputation.
  if (onlyValue) {
    query = query.detach();
    key = key.detach();
  }

  const tile = Math.min(32, rows);
  const prefix = causal ? Math.min(rows, cols) : cols;
  const batches = numel(batch);
  const shape = [...batch, rows, width];
  const Float = dtype === "float32" ? Float32Array : Float64Array;
  const out = new Float(numel(shape));
  // Without masked keys to skip, a second Q @ K.T can dominate short
  // training steps. Cache unrounded probabilities up to 4 MiB per operation.
  const entries = batches * rows * cols;
  const cache = track && !causal && !padding && entries <= (4 * 1024 * 1024) / Float64Array.BYTES_PER_ELEMENT
    ? new Float64Array(entries)
    : undefined;

  // Larger inputs recompute each block using scratch local to one pass.
  function blocks(
    pass: "forward" | "backward" | "fullBackward",
    visit: (
      offset: number, source: number, count: number, n: number,
      p: Float64Array | undefined, rounded: Storage,
    ) => void,
  ) {
    const full = pass === "fullBackward";
    const size = tile * (full ? cols : prefix);
    const scratch = cache ? undefined : new Float64Array(size);
    const cast = dtype === "float32" ? new Float32Array(size) : undefined;
    for (let b = 0; b < batches; b++) {
      const source = b * cols;
      const index = padding?.index(b) ?? 0;
      const length = padding ? padding.lengths[index] : cols;
      if (!length && !full) continue;
      for (let start = 0; start < rows; start += tile) {
        const count = Math.min(tile, rows - start);
        const offset = b * rows + start;
        const n = full ? cols : causal ? Math.min(cols, start + count) : length;
        const p = scratch ?? cache!.subarray(offset * cols, (offset + count) * cols);
        const rounded = cast ?? p;
        if (cache && pass === "backward") {
          cast?.set(p);
          visit(offset, source, count, n, p, rounded);
          continue;
        }
        // Backward needs double precision probabilities for the softmax
        // derivative, even when the product with V uses float32.
        const probabilities = pass === "forward" && !cache ? rounded : p;
        p.fill(0, 0, count * n);
        if (!length) {
          // A fully blocked row has zero softmax gradient, but dV still
          // needs the products of zero with a nonfinite upstream gradient.
          rounded.fill(0, 0, count * n);
          visit(offset, source, count, n, undefined, rounded);
          continue;
        }
        multiplyRows(query.raw, offset * depth, key.raw, source * depth, p, 0, count, n, depth);
        for (let r = 0; r < count; r++) {
          const base = r * n;
          const end = base + (causal ? Math.min(n, start + r + 1) : length);
          let max = -Infinity;
          for (let i = base; i < end; i++) {
            // Round the dot product and the scaling separately, just like matmul().mul().
            p[i] = round(round(p[i]) * factor);
            if (padding) p[i] = round(p[i] + padding.bias[index * cols + i - base]);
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
    // if g or g @ V.T could be nonfinite, even in the skipped suffix.
    const limit = Math.sqrt(2 ** 1022 / width);
    const full = (causal || !!padding) && (!bounded(g, limit) || !bounded(value.raw, limit));
    const dp = dq || dk ? new Float64Array(tile * (full ? cols : prefix)) : undefined;
    blocks(full ? "fullBackward" : "backward", (offset, source, count, n, p, rounded) => {
      const dest = offset * width;
      if (dv) multiply(rounded, 0, 1, n, g, dest, dv, source * width, n, width, count);
      if (!dp || !p) return;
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
  // Include the additive bias in the same version check as scores.add(mask).
  const parents = mask && mask.dtype !== "bool" && !onlyValue ? [...inputs, mask] : inputs;
  return Tensor.fromBuffer(shape, dtype, out, parents.map((x) => [x, pull(x)]));
}
