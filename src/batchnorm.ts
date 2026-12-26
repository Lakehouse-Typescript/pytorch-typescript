import { Tensor, isGradEnabled, zeros } from "./tensor.js";

// Each (sample, channel) occupies one contiguous run in NC, NCL and NCHW.
// Visit runs in storage order, accumulating in double precision and rounding
// at the same boundaries as the individual tensor operations.
export function batchMoments(input: Tensor, count: number) {
  const channels = input.size(1),
    width = count / input.size(0);
  const x = input.raw;
  const dtype = input.dtype;
  const round = dtype === "float32" ? Math.fround : (x: number) => x;
  const mean = zeros([channels], { dtype });
  const variance = zeros([channels], { dtype });
  const sums = new Float64Array(channels);
  for (let start = 0, run = 0; start < x.length; start += width, run++) {
    const c = run % channels;
    let sum = sums[c];
    for (let i = start; i < start + width; i++) sum += x[i];
    sums[c] = sum;
  }
  for (let c = 0; c < channels; c++) mean.raw[c] = sums[c] / count;
  sums.fill(0);
  for (let start = 0, run = 0; start < x.length; start += width, run++) {
    const c = run % channels,
      center = mean.raw[c];
    let sum = sums[c];
    for (let i = start; i < start + width; i++) {
      const delta = round(x[i] - center);
      sum += round(delta * delta);
    }
    sums[c] = sum;
  }
  for (let c = 0; c < channels; c++) variance.raw[c] = sums[c] / count;
  return { mean, variance };
}

export function normalizeBatch(
  input: Tensor,
  mean: Tensor,
  variance: Tensor,
  weight: Tensor,
  bias: Tensor,
  eps: number,
  training: boolean,
) {
  const dtype = input.dtype;
  const round = dtype === "float32" ? Math.fround : (x: number) => x;
  const channels = input.size(1),
    count = input.numel() / channels;
  const width = count / input.size(0);
  // Without input gradients the composed graph allows callers to reuse
  // the input buffer. Snapshot it for the weight gradient in that case.
  if (!input.requiresGrad && isGradEnabled() && (weight.requiresGrad || bias.requiresGrad))
    input = input.detach();
  const x = input.raw;
  const out = dtype === "float32" ? new Float32Array(x.length) : new Float64Array(x.length);
  const roots = new Float64Array(channels);
  const epsilon = round(eps);
  for (let c = 0; c < channels; c++) roots[c] = Math.sqrt(round(variance.raw[c] + epsilon));
  for (let start = 0, run = 0; start < x.length; start += width, run++) {
    const c = run % channels,
      center = mean.raw[c],
      divisor = round(roots[c]);
    const scale = weight.raw[c],
      shift = bias.raw[c];
    for (let i = start; i < start + width; i++) {
      const normalized = round(round(x[i] - center) / divisor);
      out[i] = round(normalized * scale) + shift;
    }
  }

  function affineGrad(g: Float64Array, forWeight: boolean) {
    const grad = new Float64Array(channels);
    for (let start = 0, run = 0; start < x.length; start += width, run++) {
      const c = run % channels,
        center = mean.raw[c],
        divisor = round(roots[c]);
      let sum = grad[c];
      for (let i = start; i < start + width; i++)
        sum += forWeight ? g[i] * round(round(x[i] - center) / divisor) : g[i];
      grad[c] = sum;
    }
    return grad;
  }

  function inputGrad(g: Float64Array, pending?: Float64Array) {
    const grad = pending ?? new Float64Array(x.length);
    if (!training) {
      for (let start = 0, run = 0; start < x.length; start += width, run++) {
        const c = run % channels,
          scale = weight.raw[c],
          inverse = 1 / round(roots[c]);
        for (let i = start; i < start + width; i++) grad[i] += g[i] * scale * inverse;
      }
      return grad;
    }

    const dRoot = new Float64Array(channels),
      dMean = new Float64Array(channels);
    for (let start = 0, run = 0; start < x.length; start += width, run++) {
      const c = run % channels,
        center = mean.raw[c],
        divisor = round(roots[c]);
      const scale = weight.raw[c];
      let dr = dRoot[c],
        dm = dMean[c];
      for (let i = start; i < start + width; i++) {
        const upstream = g[i] * scale;
        const direct = upstream * (1 / divisor);
        grad[i] += direct;
        dm -= direct;
        dr += upstream * (-round(x[i] - center) / (divisor * divisor));
      }
      dRoot[c] = dr;
      dMean[c] = dm;
    }
    // sqrt differentiates its unrounded result. The direct, variance
    // and mean paths must reach any residual gradient in that order.
    const viaVariance = new Float64Array(channels);
    for (let start = 0, run = 0; start < x.length; start += width, run++) {
      const c = run % channels,
        center = mean.raw[c];
      const dSquare = (dRoot[c] * (0.5 / roots[c])) / count;
      let sum = viaVariance[c];
      for (let i = start; i < start + width; i++) {
        const part = dSquare * (2 * round(x[i] - center));
        grad[i] += part;
        sum -= part;
      }
      viaVariance[c] = sum;
    }
    for (let start = 0, run = 0; start < x.length; start += width, run++) {
      const c = run % channels,
        shift = (dMean[c] + viaVariance[c]) / count;
      for (let i = start; i < start + width; i++) grad[i] += shift;
    }
    return grad;
  }

  return Tensor.fromBuffer(input.shape, dtype, out, [
    [input, inputGrad],
    [weight, (g) => affineGrad(g, true)],
    [bias, (g) => affineGrad(g, false)],
  ]);
}
