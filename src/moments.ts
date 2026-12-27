import { numel, offset, strides, type ReductionLayout, type Shape } from "./shape.js";
import type { Storage } from "./tensor.js";

// Consecutive axes form one strided run per output. When the axes are
// separated, calculate an offset only once per run along the final axis.
function slices(input: Shape, { axes, reduced, count }: ReductionLayout) {
  const layout = strides(input);
  const last = axes.at(-1) ?? 0;
  const stride = layout[last] ?? 1;
  if (!count || axes.every((d, i) => d === axes[0] + i)) {
    const start = (row: number) => (row - (row % stride)) * count + (row % stride);
    return { start, stride, runs: 1, span: count * stride };
  }
  const outer = axes.slice(0, -1);
  const base = offset(reduced, layout);
  const relative = offset(outer.map((d) => input[d]), outer.map((d) => layout[d]));
  const start = (row: number, run: number) => base(row) + relative(run);
  return { start, stride, runs: count / input[last], span: input[last] * stride };
}

// Work in units where squaring a double cannot overflow or underflow.
// Shifting same-sign values first preserves midpoints between adjacent floats.
export function centeringParameters(min: number, max: number, eps = 0) {
  const magnitude = Math.max(Math.abs(min), Math.abs(max), Math.sqrt(Math.abs(eps)));
  let scale = 1;
  if (min !== max && (magnitude > 2 ** 450 || (magnitude > 0 && magnitude < 2 ** -450)))
    scale = 2 ** Math.min(1023, Math.floor(Math.log2(magnitude)));
  const origin = (min > 0 ? min : max < 0 ? max : 0) / scale;
  return { origin, scale };
}

export function moments(
  x: Storage,
  input: Shape,
  layout: ReductionLayout,
  kind: "variance" | "std",
  correction: number,
  track: boolean,
) {
  const { count, shape } = layout;
  const { start, stride, runs, span } = slices(input, layout);
  const divisor = Math.max(0, count - correction);
  const std = kind === "std";
  const double = x instanceof Float64Array;
  const values = double ? new Float64Array(numel(shape)) : new Float32Array(numel(shape));
  const means = track ? new Float64Array(values.length) : undefined;
  const roots = track && std ? new Float64Array(values.length) : undefined;
  const origins = track && double ? new Float64Array(values.length) : undefined;
  const scales = track && double ? new Float64Array(values.length) : undefined;

  for (let row = 0; row < values.length; row++) {
    // Double accumulation already gives float32 inputs room for their mean
    // and squared deviations. For float64, shift before averaging and use a
    // power-of-two scale when the input would be unsafe to square.
    let origin = 0, scale = 1;
    if (double) {
      let min = Infinity, max = -Infinity;
      for (let r = 0; r < runs; r++) {
        const base = start(row, r);
        for (let i = base; i < base + span; i += stride) {
          min = Math.min(min, x[i]);
          max = Math.max(max, x[i]);
        }
      }
      ({ origin, scale } = centeringParameters(min, max));
      if (origins && scales) {
        origins[row] = origin;
        scales[row] = scale;
      }
    }
    let sum = 0;
    for (let r = 0; r < runs; r++) {
      const base = start(row, r);
      for (let i = base; i < base + span; i += stride) sum += x[i] / scale - origin;
    }
    const mean = sum / count;
    if (means) means[row] = mean;
    let squares = 0;
    for (let r = 0; r < runs; r++) {
      const base = start(row, r);
      for (let i = base; i < base + span; i += stride) {
        const delta = x[i] / scale - origin - mean;
        squares += delta * delta;
      }
    }
    const variance = count ? squares / divisor : NaN;
    if (std) {
      const root = Math.sqrt(variance);
      // Differentiate before restoring the scale or rounding to the output dtype.
      if (roots) roots[row] = root;
      values[row] = root * scale;
    } else values[row] = variance * scale * scale;
  }

  function backward(g: Float64Array, grad: Float64Array = new Float64Array(x.length)) {
    for (let row = 0; row < g.length; row++) {
      // At zero spread the std subgradient is zero. Leave any existing
      // contribution from another branch of the graph untouched.
      if (roots?.[row] === 0) continue;
      const scale = scales?.[row] ?? 1,
        origin = origins?.[row] ?? 0,
        mean = means![row];
      const factor = roots ? 1 / roots[row] / divisor : 2 / divisor;
      for (let r = 0; r < runs; r++) {
        const base = start(row, r);
        for (let i = base; i < base + span; i += stride) {
          const delta = x[i] / scale - origin - mean;
          grad[i] += delta * factor * (std ? 1 : scale) * g[row];
        }
      }
    }
    return grad;
  }
  return { values, backward };
}
