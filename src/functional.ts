import { Tensor, rand, zerosLike, where } from "./tensor.js";
import { same, type Shape } from "./shape.js";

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
  const out = input.matmul(weight.T);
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
  return reduce(
    input
      .neg()
      .softplus()
      .add(input.mul(target.neg().add(1))),
    reduction,
  );
}

export interface CrossEntropyOptions {
  reduction?: Reduction;
  ignoreIndex?: number;
  labelSmoothing?: number;
  weight?: Tensor;
}

export function crossEntropy(input: Tensor, target: Tensor, options: CrossEntropyOptions = {}) {
  const { reduction = "mean", ignoreIndex = -100, labelSmoothing: s = 0, weight } = options;
  const dim = input.ndim === 1 ? 0 : 1;
  const classes = input.size(dim);
  if (!classes || !(s >= 0 && s <= 1)) throw new RangeError("Invalid class count or label smoothing");
  if (weight && !same(weight.shape, [classes])) throw new RangeError("Expected one weight per class");
  const shape = [...input.shape];
  shape.splice(dim, 1);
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
  if (reduction !== "mean") return reduce(loss, reduction);
  if (denominator === 0) return loss.sum().mul(0).add(NaN);
  return loss.sum().div(denominator);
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
  const dims = normalizedShape.map((_, i) => input.ndim - normalizedShape.length + i);
  const centered = input.sub(input.mean(dims, true));
  const out = centered.div(centered.square().mean(dims, true).add(eps).sqrt());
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
  let scores = query.matmul(key.transpose(-2, -1)).mul(options.scale ?? 1 / Math.sqrt(query.size(-1)));
  const mask = options.attnMask;
  if (options.isCausal && mask) throw new Error("Choose a causal mask or an explicit mask");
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
  const valid = scores.detach().amax(-1, true).ne(-Infinity);
  const safe = where(valid, scores, 0);
  return dropout(safe.softmax(-1).mul(valid), options.dropoutP ?? 0).matmul(value);
}
export { conv2d, avgPool2d, maxPool2d } from "./spatial.js";
