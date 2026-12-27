import { centeringParameters } from "./moments.js";
import { expTail } from "./normalization.js";
import { blockedAttention } from "./attention.js";
import { Tensor, isGradEnabled, rand, zerosLike } from "./tensor.js";
import { numel, same, type Shape } from "./shape.js";

export type Reduction = "none" | "sum" | "mean";
function reduce(loss: Tensor, reduction: Reduction) {
  switch (reduction) {
    case "none":
      return loss;
    case "sum":
      return loss.sum();
    case "mean":
      return loss.mean();
    default:
      throw new TypeError("Unknown reduction");
  }
}

export function linear(input: Tensor, weight: Tensor, bias?: Tensor) {
  if (weight.ndim !== 2 || (bias && !same(bias.shape, [weight.size(0)])))
    throw new RangeError("Invalid linear parameters");
  const out = input.matmulTransposed(weight);
  return bias ? out.add(bias) : out;
}
export function relu(x: Tensor) {
  return x.relu();
}
export function sigmoid(x: Tensor) {
  return x.sigmoid();
}
export function tanh(x: Tensor) {
  return x.tanh();
}
export function silu(x: Tensor) {
  return x.silu();
}
export function softmax(x: Tensor, dim = -1) {
  return x.softmax(dim);
}
export function logSoftmax(x: Tensor, dim = -1) {
  return x.logSoftmax(dim);
}
export function dropout(x: Tensor, p = 0.5, training = true) {
  if (!(p >= 0 && p <= 1)) throw new RangeError("Expected dropout probability in [0, 1]");
  if (!training || p === 0) return x;
  if (p === 1) return x.mul(0);
  return x.mul(rand(x.shape).gt(p).to(x.dtype)).div(1 - p);
}

export function mseLoss(input: Tensor, target: Tensor, reduction: Reduction = "mean") {
  return reduce(input.sub(target).square(), reduction);
}
export function l1Loss(input: Tensor, target: Tensor, reduction: Reduction = "mean") {
  return reduce(input.sub(target).abs(), reduction);
}
export function binaryCrossEntropyWithLogits(input: Tensor, target: Tensor, reduction: Reduction = "mean") {
  if (!same(input.shape, target.shape)) throw new RangeError("Binary target shape mismatch");
  if (reduction !== "none" && reduction !== "sum" && reduction !== "mean")
    throw new TypeError("Unknown reduction");

  const x = input.raw,
    y = target.raw;
  const dtype = input.dtype === "float64" || target.dtype === "float64" ? "float64" : "float32";
  const size = reduction === "none" ? x.length : 1;
  const values = dtype === "float64" ? new Float64Array(size) : new Float32Array(size);
  const slopes = isGradEnabled() && input.requiresGrad ? new Float64Array(x.length) : undefined;
  let total = 0;
  for (let i = 0; i < x.length; i++) {
    // Split off the linear term before rounding. For a confident correct
    // prediction it vanishes, leaving the small loss and gradient intact.
    const z = x[i];
    const linear = z >= 0 ? 1 - y[i] : -y[i];
    const exp = Math.exp(-Math.abs(z));
    // Preserve softplus(-z) + z * (1 - y) for nonfinite logits.
    const loss = Number.isFinite(z)
      ? z * linear + Math.log1p(exp)
      : Math.max(0, -z) + z * (1 - y[i]);
    if (reduction === "none") values[i] = loss;
    else total += loss;
    if (slopes) {
      const tail = exp / (1 + exp);
      slopes[i] = z >= 0 ? linear - tail : linear + tail;
    }
  }
  if (reduction !== "none") values[0] = reduction === "mean" ? total / x.length : total;

  function pullback(forTarget: boolean) {
    return (g: Float64Array, pending?: Float64Array) => {
      const grad = pending ?? new Float64Array(x.length);
      const scale = reduction === "mean" ? g[0] / x.length : g[0];
      for (let i = 0; i < x.length; i++) {
        const upstream = reduction === "none" ? g[i] : scale;
        grad[i] += upstream * (forTarget ? -x[i] : slopes![i]);
      }
      return grad;
    };
  }
  // Saved slopes let callers refill a non-differentiable label buffer.
  return Tensor.fromBuffer(
    reduction === "none" ? input.shape : [],
    dtype,
    values,
    target.requiresGrad ? [[input, pullback(false)], [target, pullback(true)]] : [[input, pullback(false)]],
  );
}

export interface CrossEntropyOptions {
  reduction?: Reduction;
  ignoreIndex?: number;
  labelSmoothing?: number;
  weight?: Tensor;
}

function reduceClassLoss(loss: Tensor, reduction: Reduction, denominator: number) {
  if (reduction !== "mean") return reduce(loss, reduction);
  if (denominator === 0) return loss.sum().mul(0).add(NaN);
  return loss.sum().div(denominator);
}

// For hard labels only the selected log probability is needed. Save two
// statistics per row and recompute probabilities directly into the gradient.
function classIndexLoss(input: Tensor, target: Tensor, dim: number, ignoreIndex: number, reduction: Reduction) {
  const classes = input.size(dim);
  const inner = numel(input.shape.slice(dim + 1));
  const x = input.raw;
  const dtype = input.dtype === "float64" ? "float64" : "float32";
  const rows = target.numel();
  if (reduction !== "none" && reduction !== "sum" && reduction !== "mean")
    throw new TypeError("Unknown reduction");
  const size = reduction === "none" ? rows : 1;
  const values = dtype === "float64" ? new Float64Array(size) : new Float32Array(size);
  const round = dtype === "float32" ? Math.fround : (x: number) => x;
  const track = isGradEnabled() && input.requiresGrad;
  const maxima = track ? new Float64Array(rows) : undefined;
  const tails = track ? new Float64Array(rows) : undefined;
  // Like gather, snapshot the indices so callers can reuse their target buffer.
  const ids = track ? target.data : target.raw;
  const ignored = target.eq(ignoreIndex).raw;
  let count = 0, sum = 0;
  for (let row = 0; row < rows; row++) {
    if (ignored[row] && !track) continue;
    const id = ids[row];
    if (!ignored[row] && (!Number.isInteger(id) || id < 0 || id >= classes))
      throw new RangeError("Index out of range");
    const start = Math.floor(row / inner) * inner * classes + (row % inner);
    let max = -Infinity;
    for (let j = 0; j < classes; j++) max = Math.max(max, x[start + j * inner]);
    // A zero gradient still propagates NaNs from an undefined softmax.
    // For finite maxima, ignored rows can skip both exponential passes.
    if (ignored[row] && Number.isFinite(max)) continue;
    const tail = expTail(x, start, classes, inner, max);
    if (maxima && tails) {
      maxima[row] = max;
      tails[row] = tail;
    }
    if (!ignored[row]) {
      const loss = -(x[start + id * inner] - max - Math.log1p(tail));
      if (reduction === "none") values[row] = loss;
      else sum += round(loss);
      count++;
    }
  }

  // Match the rounding of rows.sum().div(count) without allocating row
  // losses and their gradients for scalar reductions.
  const denominator = round(count);
  if (reduction !== "none") values[0] = reduction === "mean" ? round(sum) / denominator : sum;

  function backward(g: Float64Array, grad: Float64Array = new Float64Array(x.length)) {
    const upstream = reduction === "mean" ? g[0] * (count ? 1 / denominator : 0) : g[0];
    for (let row = 0; row < rows; row++) {
      const start = Math.floor(row / inner) * inner * classes + (row % inner);
      const tail = tails![row];
      if (ignored[row] && tail === 0) continue;
      const total = 1 + tail;
      const max = maxima![row];
      const id = ids[row];
      const scale = ignored[row] ? 0 : reduction === "none" ? g[row] : upstream;
      for (let j = 0; j < classes; j++) {
        const i = start + j * inner;
        const probability = Math.exp(x[i] - max) / total;
        if (j !== id) grad[i] += probability * scale;
        // When the target dominates, p - 1 can round to zero.
        else if (probability > 0.5 && Number.isFinite(scale)) grad[i] -= (tail / total) * scale;
        else grad[i] += probability * scale - scale;
      }
    }
    return grad;
  }
  return Tensor.fromBuffer(reduction === "none" ? target.shape : [], dtype, values, [[input, backward]]);
}

export function crossEntropy(input: Tensor, target: Tensor, options: CrossEntropyOptions = {}) {
  const { reduction = "mean", ignoreIndex = -100, labelSmoothing: s = 0, weight } = options;
  const dim = input.ndim === 1 ? 0 : 1;
  const classes = input.size(dim);
  if (!classes || !(s >= 0 && s <= 1)) throw new RangeError("Invalid class count or label smoothing");
  if (weight && !same(weight.shape, [classes])) throw new RangeError("Expected one weight per class");
  const shape = [...input.shape];
  shape.splice(dim, 1);
  if (!weight && !s && same(shape, target.shape))
    return classIndexLoss(input, target, dim, ignoreIndex, reduction);
  const logP = input.logSoftmax(dim);
  const weights = weight?.reshape(input.shape.map((_, i) => (i === dim ? classes : 1)));
  if (same(input.shape, target.shape)) {
    const probs = target.mul(1 - s).add(s / classes);
    return reduce(
      logP
        .mul(probs)
        .mul(weights ?? 1)
        .sum(dim)
        .neg(),
      reduction,
    );
  }
  if (!same(shape, target.shape)) throw new RangeError("Class target shape mismatch");
  const ignored = target.eq(ignoreIndex);
  const indices = target.maskedFill(ignored, 0).unsqueeze(dim);
  const selected = logP.gather(dim, indices).squeeze(dim);
  const factors = weight?.indexSelect(0, indices.flatten()).reshape(target.shape);
  let loss = selected.neg().mul(factors ?? 1);
  if (s) {
    const smooth = (weights ? logP.mul(weights) : logP).mean(dim).neg();
    loss = loss.mul(1 - s).add(smooth.mul(s));
  }
  loss = loss.maskedFill(ignored, 0);
  const denominator = factors
    ? factors.maskedFill(ignored, 0).sum().item()
    : target.numel() - ignored.sum().item();
  return reduceClassLoss(loss, reduction, denominator);
}

export function layerNorm(input: Tensor, normalizedShape: Shape, weight?: Tensor, bias?: Tensor, eps = 1e-5) {
  if (
    !normalizedShape.length ||
    !same(input.shape.slice(-normalizedShape.length), normalizedShape) ||
    (weight && !same(weight.shape, normalizedShape)) ||
    (bias && !same(bias.shape, normalizedShape))
  ) {
    throw new RangeError("Invalid normalized shape");
  }
  // Compute statistics in double precision, rounding only the normalized
  // output before the affine transform. A float32 mean can lose half a step.
  const width = numel(normalizedShape);
  const dtype = input.dtype === "float64" ? "float64" : "float32";
  const round = dtype === "float32" ? Math.fround : (x: number) => x;
  const x = input.raw;
  const values = dtype === "float32" ? new Float32Array(x.length) : new Float64Array(x.length);
  const track = isGradEnabled() && input.requiresGrad;
  const rows = width ? x.length / width : 0;
  const means = track ? new Float64Array(rows) : undefined;
  const roots = track ? new Float64Array(rows) : undefined;
  const origins = track && dtype === "float64" ? new Float64Array(rows) : undefined;
  const scales = track && dtype === "float64" ? new Float64Array(rows) : undefined;
  for (let row = 0; row < rows; row++) {
    const start = row * width,
      end = start + width;
    let origin = 0, scale = 1;
    if (dtype === "float64") {
      let min = Infinity, max = -Infinity;
      for (let i = start; i < end; i++) {
        min = Math.min(min, x[i]);
        max = Math.max(max, x[i]);
      }
      ({ origin, scale } = centeringParameters(min, max, eps));
      if (origins && scales) {
        origins[row] = origin;
        scales[row] = scale;
      }
    }
    let sum = 0;
    for (let i = start; i < end; i++) sum += x[i] / scale - origin;
    const mean = sum / width;
    let squares = 0;
    for (let i = start; i < end; i++) {
      const centered = x[i] / scale - origin - mean;
      squares += centered * centered;
    }
    const root = Math.sqrt(squares / width + eps / scale / scale);
    if (means && roots) {
      means[row] = mean;
      roots[row] = root;
    }
    for (let i = start; i < end; i++) values[i] = (x[i] / scale - origin - mean) / root;
  }

  function backward(g: Float64Array, pending?: Float64Array) {
    const grad = pending ?? g;
    for (let row = 0; row < rows; row++) {
      const start = row * width,
        end = start + width;
      const origin = origins?.[row] ?? 0,
        scale = scales?.[row] ?? 1,
        mean = means![row],
        root = roots![row];
      let dRoot = 0;
      let constant = Number.isFinite(g[start]) && Number.isFinite(root) && root > 0;
      for (let i = start; i < end; i++) {
        const centered = x[i] / scale - origin - mean;
        dRoot += g[i] * (-centered / (root * root));
        if (g[i] !== g[start]) constant = false;
      }
      // The normalized row sums to zero. A constant seed contributes
      // nothing, even if summing thousands of rounded terms would drift.
      if (constant) {
        if (!pending) grad.fill(0, start, end);
        continue;
      }
      const dSquare = (dRoot * (0.5 / root)) / width;
      let dMean = 0;
      for (let i = start; i < end; i++) {
        const centered = x[i] / scale - origin - mean;
        g[i] = g[i] * (1 / root) + dSquare * (2 * centered);
        dMean -= g[i];
      }
      // Restore input units before accumulating into a residual branch.
      const shift = dMean / width;
      if (pending && scale === 1) {
        for (let i = start; i < end; i++) pending[i] = pending[i] + g[i] + shift;
      } else {
        for (let i = start; i < end; i++) grad[i] = (pending?.[i] ?? 0) + (g[i] + shift) / scale;
      }
    }
    return grad;
  }
  if (!isGradEnabled() && weight?.dtype === dtype && bias?.dtype === dtype) {
    for (let start = 0; start < values.length; start += width)
      for (let j = 0; j < width; j++)
        values[start + j] = round(values[start + j] * weight.raw[j]) + bias.raw[j];
    return new Tensor(values, { dtype }, input.shape);
  }
  const out = Tensor.fromBuffer(input.shape, dtype, values, [[input, backward]]);
  return out.mul(weight ?? 1).add(bias ?? 0);
}

export function embedding(input: Tensor, weight: Tensor, paddingIdx?: number) {
  if (weight.ndim !== 2) throw new RangeError("Expected a matrix of embeddings");
  const [rows, width] = weight.shape;
  const ids = input.data;
  const values = new Float64Array(input.numel() * width);
  ids.forEach((id, i) => {
    if (!Number.isInteger(id) || id < 0 || id >= rows) throw new RangeError("Embedding index out of range");
    values.set(weight.raw.subarray(id * width, (id + 1) * width), i * width);
  });
  return Tensor.op([...input.shape, width], weight.dtype, values, [
    [
      weight,
      (g) => {
        const grad = new Float64Array(weight.numel());
        ids.forEach((id, i) => {
          if (id !== paddingIdx) for (let j = 0; j < width; j++) grad[id * width + j] += g[i * width + j];
        });
        return grad;
      },
    ],
  ]);
}

export function scaledDotProductAttention(
  query: Tensor,
  key: Tensor,
  value: Tensor,
  options: { isCausal?: boolean; attnMask?: Tensor; dropoutP?: number; scale?: number } = {},
) {
  if (key.size(-2) !== value.size(-2)) throw new RangeError("Key and value sequence lengths differ");
  const mask = options.attnMask;
  if (options.isCausal && mask) throw new Error("Choose a causal mask or an explicit mask");
  const scale = options.scale ?? 1 / Math.sqrt(query.size(-1));
  if ((options.dropoutP ?? 0) === 0 && query.ndim >= 2) {
    const out = blockedAttention(query, key, value, scale, options.isCausal ?? false, mask);
    if (out) return out;
  }
  let scores = query.matmulTransposed(key).mul(scale);
  if (options.isCausal || mask?.dtype === "bool") {
    const allowed = mask?.expand(scores.shape);
    const [rows, cols] = scores.shape.slice(-2);
    const bias = zerosLike(scores);
    for (let i = 0; i < bias.numel(); i++) {
      if (allowed ? !allowed.raw[i] : i % cols > Math.floor(i / cols) % rows) bias.raw[i] = -Infinity;
    }
    scores = scores.add(bias);
  } else if (mask) scores = scores.add(mask);
  if (!scores.size(-1)) return scores.matmul(value);
  return dropout(scores.attentionSoftmax(), options.dropoutP ?? 0).matmul(value);
}
export { conv2d, avgPool2d, maxPool2d } from "./spatial.js";
