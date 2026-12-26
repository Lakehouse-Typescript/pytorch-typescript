import { Module, Parameter, type FloatType } from "./module.js";
import { Tensor, rand, randn, ones, zeros, noGrad, isGradEnabled } from "./tensor.js";
import { axis, numel, same, type Shape } from "./shape.js";
import * as F from "./functional.js";
import { batchMoments, normalizeBatch } from "./batchnorm.js";
import { pair, type Pair, type ConvOptions, type PoolOptions } from "./spatial.js";
export * from "./module.js";
export * as functional from "./functional.js";
export type { Pair, ConvOptions, PoolOptions } from "./spatial.js";

type AffineOptions = { bias?: boolean; dtype?: FloatType };
function initialized(shape: Shape, fanIn: number, dtype: FloatType = "float32") {
  if (!Number.isSafeInteger(fanIn) || fanIn <= 0) throw new RangeError("Expected positive fan-in");
  return new Parameter(rand(shape, { dtype }).mul(2).sub(1).div(Math.sqrt(fanIn)));
}

export class Linear extends Module {
  readonly weight: Parameter;
  readonly bias?: Parameter;
  constructor(
    readonly inFeatures: number,
    readonly outFeatures: number,
    options: AffineOptions = {},
  ) {
    super();
    this.weight = initialized([outFeatures, inFeatures], inFeatures, options.dtype);
    if (options.bias !== false) this.bias = initialized([outFeatures], inFeatures, options.dtype);
  }
  forward(x: Tensor) {
    return F.linear(x, this.weight, this.bias);
  }
}

export class Conv2d extends Module {
  readonly weight: Parameter;
  readonly bias?: Parameter;
  constructor(
    inChannels: number,
    outChannels: number,
    kernelSize: Pair,
    readonly options: ConvOptions & AffineOptions = {},
  ) {
    super();
    const groups = options.groups ?? 1;
    if (!Number.isInteger(groups) || groups < 1 || inChannels % groups || outChannels % groups)
      throw new RangeError("Invalid groups");
    const kernel = pair(kernelSize);
    const fanIn = (inChannels / groups) * numel(kernel);
    this.weight = initialized([outChannels, inChannels / groups, ...kernel], fanIn, options.dtype);
    if (options.bias !== false) this.bias = initialized([outChannels], fanIn, options.dtype);
  }
  forward(x: Tensor) {
    return F.conv2d(x, this.weight, this.bias, this.options);
  }
}
export class MaxPool2d extends Module {
  constructor(
    readonly kernelSize: Pair,
    readonly options: PoolOptions = {},
  ) {
    super();
  }
  forward(x: Tensor) {
    return F.maxPool2d(x, this.kernelSize, this.options);
  }
}
export class AvgPool2d extends Module {
  constructor(
    readonly kernelSize: Pair,
    readonly options: PoolOptions = {},
  ) {
    super();
  }
  forward(x: Tensor) {
    return F.avgPool2d(x, this.kernelSize, this.options);
  }
}
export class Embedding extends Module {
  readonly weight: Parameter;
  readonly paddingIdx?: number;
  constructor(
    numEmbeddings: number,
    embeddingDim: number,
    options: { paddingIdx?: number; dtype?: FloatType } = {},
  ) {
    super();
    const values = randn([numEmbeddings, embeddingDim], { dtype: options.dtype });
    if (options.paddingIdx !== undefined) {
      this.paddingIdx = axis(options.paddingIdx, numEmbeddings);
      values.raw.fill(0, this.paddingIdx * embeddingDim, (this.paddingIdx + 1) * embeddingDim);
    }
    this.weight = new Parameter(values);
  }
  forward(x: Tensor) {
    return F.embedding(x, this.weight, this.paddingIdx);
  }
}
export class LayerNorm extends Module {
  readonly normalizedShape: Shape;
  readonly weight: Parameter;
  readonly bias?: Parameter;
  constructor(
    shape: number | Shape,
    readonly options: AffineOptions & { eps?: number } = {},
  ) {
    super();
    this.normalizedShape = typeof shape === "number" ? [shape] : [...shape];
    this.weight = new Parameter(ones(this.normalizedShape, { dtype: options.dtype }));
    if (options.bias !== false)
      this.bias = new Parameter(zeros(this.normalizedShape, { dtype: options.dtype }));
  }
  forward(x: Tensor) {
    return F.layerNorm(x, this.normalizedShape, this.weight, this.bias, this.options.eps);
  }
}

class BatchNorm extends Module {
  readonly weight: Parameter;
  readonly bias: Parameter;
  readonly runningMean: Tensor;
  readonly runningVar: Tensor;
  readonly numBatchesTracked = this.registerBuffer("num_batches_tracked", zeros([], { dtype: "int32" }));
  constructor(
    readonly numFeatures: number,
    readonly options: { eps?: number; momentum?: number; dtype?: FloatType } = {},
  ) {
    super();
    const settings = { dtype: options.dtype };
    this.weight = new Parameter(ones([numFeatures], settings));
    this.bias = new Parameter(zeros([numFeatures], settings));
    this.runningMean = this.registerBuffer("running_mean", zeros([numFeatures], settings));
    this.runningVar = this.registerBuffer("running_var", ones([numFeatures], settings));
  }
  forward(x: Tensor) {
    if (x.size(1) !== this.numFeatures) throw new RangeError("BatchNorm channel count mismatch");
    const shape = x.shape.map((s, i) => (i === 1 ? s : 1));
    const dims = x.shape.map((_, i) => i).filter((i) => i !== 1);
    const count = numel(dims.map((d) => x.size(d)));
    const fused =
      x.numel() > 0 &&
      x.dtype === this.weight.dtype &&
      !this.runningMean.requiresGrad &&
      !this.runningVar.requiresGrad;
    // Reshape snapshots the channel values for backward. Inference can read them directly.
    const channel = (t: Tensor) => (fused && !isGradEnabled() ? t : t.reshape(shape));
    let mean: Tensor, variance: Tensor;
    if (this.training) {
      if (count === 1) throw new RangeError("BatchNorm needs more than one value per channel");
      if (!count) return x.clone();
      if (fused) ({ mean, variance } = batchMoments(x, count));
      else {
        mean = x.mean(dims, true);
        variance = x.sub(mean).square().mean(dims, true);
      }
      noGrad(() => {
        const m = this.options.momentum ?? 0.1;
        this.runningMean.copy_(this.runningMean.mul(1 - m).add(mean.flatten().mul(m)));
        this.runningVar.copy_(
          this.runningVar.mul(1 - m).add(variance.flatten().mul((m * count) / (count - 1))),
        );
        this.numBatchesTracked.copy_(this.numBatchesTracked.add(1));
      });
    } else {
      mean = channel(this.runningMean);
      variance = channel(this.runningVar);
    }
    const weight = channel(this.weight);
    const bias = channel(this.bias);
    const eps = this.options.eps ?? 1e-5;
    if (fused) return normalizeBatch(x, mean, variance, weight, bias, eps, this.training);
    return x.sub(mean).div(variance.add(eps).sqrt()).mul(weight).add(bias);
  }
}
export class BatchNorm1d extends BatchNorm {
  override forward(x: Tensor) {
    if (x.ndim !== 2 && x.ndim !== 3) throw new RangeError("Expected NC or NCL input");
    return super.forward(x);
  }
}
export class BatchNorm2d extends BatchNorm {
  override forward(x: Tensor) {
    if (x.ndim !== 4) throw new RangeError("Expected NCHW input");
    return super.forward(x);
  }
}

export class Identity extends Module {
  forward(x: Tensor) {
    return x;
  }
}
export class ReLU extends Module {
  forward(x: Tensor) {
    return x.relu();
  }
}
export class SiLU extends Module {
  forward(x: Tensor) {
    return x.silu();
  }
}
export class Sigmoid extends Module {
  forward(x: Tensor) {
    return x.sigmoid();
  }
}
export class Tanh extends Module {
  forward(x: Tensor) {
    return x.tanh();
  }
}
export class Softmax extends Module {
  constructor(readonly dim = -1) {
    super();
  }
  forward(x: Tensor) {
    return x.softmax(this.dim);
  }
}
export class LogSoftmax extends Module {
  constructor(readonly dim = -1) {
    super();
  }
  forward(x: Tensor) {
    return x.logSoftmax(this.dim);
  }
}
export class Flatten extends Module {
  constructor(
    readonly startDim = 1,
    readonly endDim = -1,
  ) {
    super();
  }
  forward(x: Tensor) {
    return x.flatten(this.startDim, this.endDim);
  }
}
export class Dropout extends Module {
  constructor(readonly p = 0.5) {
    super();
  }
  forward(x: Tensor) {
    return F.dropout(x, this.p, this.training);
  }
}
export class MSELoss extends Module {
  constructor(readonly reduction: F.Reduction = "mean") {
    super();
  }
  forward(x: Tensor, target: Tensor) {
    return F.mseLoss(x, target, this.reduction);
  }
}
export class L1Loss extends Module {
  constructor(readonly reduction: F.Reduction = "mean") {
    super();
  }
  forward(x: Tensor, target: Tensor) {
    return F.l1Loss(x, target, this.reduction);
  }
}
export class BCEWithLogitsLoss extends Module {
  constructor(readonly reduction: F.Reduction = "mean") {
    super();
  }
  forward(x: Tensor, target: Tensor) {
    return F.binaryCrossEntropyWithLogits(x, target, this.reduction);
  }
}
export class CrossEntropyLoss extends Module {
  constructor(readonly options: F.CrossEntropyOptions = {}) {
    super();
  }
  forward(x: Tensor, target: Tensor) {
    return F.crossEntropy(x, target, this.options);
  }
}

/** Gaussian error linear unit with the tanh approximation. */
export class GELU extends Module {
  forward(x: Tensor) {
    return x.gelu();
  }
}

export interface AttentionOptions extends AffineOptions {
  batchFirst?: boolean;
  dropout?: number;
}

/** Packed Q/K/V projections with PyTorch state names. Returns the attention output. */
export class MultiheadAttention extends Module {
  readonly inProjWeight: Parameter;
  readonly inProjBias?: Parameter;
  readonly outProj: Linear;
  constructor(
    readonly embedDim: number,
    readonly numHeads: number,
    readonly options: AttentionOptions = {},
  ) {
    super();
    if (
      !Number.isSafeInteger(numHeads) ||
      numHeads < 1 ||
      !Number.isSafeInteger(embedDim) ||
      embedDim < 1 ||
      embedDim % numHeads
    )
      throw new RangeError("embedDim must divide evenly across heads");
    const { dtype, bias } = options;
    this.inProjWeight = new Parameter(
      rand([3 * embedDim, embedDim], { dtype })
        .mul(2)
        .sub(1)
        .mul(Math.sqrt(1.5 / embedDim)),
    );
    if (bias !== false) this.inProjBias = new Parameter(zeros([3 * embedDim], { dtype }));
    this.outProj = new Linear(embedDim, embedDim, options);
    this.outProj.bias?.copy_(zeros([embedDim], { dtype }));
  }

  protected override stateName(field: string) {
    if (field === "inProjWeight") return "in_proj_weight";
    if (field === "inProjBias") return "in_proj_bias";
    if (field === "outProj") return "out_proj";
    return field;
  }

  forward(query: Tensor, key = query, value = key, attnMask?: Tensor, keyPaddingMask?: Tensor) {
    const unbatched = query.ndim === 2;
    const convert = (x: Tensor) => {
      if (x.ndim !== query.ndim || (!unbatched && x.ndim !== 3) || x.size(-1) !== this.embedDim) {
        throw new RangeError("Expected sequence input ending in embedDim");
      }
      return unbatched ? x.unsqueeze(0) : this.options.batchFirst ? x : x.transpose(0, 1);
    };
    const q = convert(query),
      k = convert(key),
      v = convert(value);
    const [batch, length, width] = q.shape,
      source = k.size(1);
    if (k.size(0) !== batch || !same(k.shape, v.shape)) throw new RangeError("Incompatible key/value shape");
    const project = (x: Tensor, i: number) => {
      const start = i * width,
        end = start + width;
      const y = F.linear(x, this.inProjWeight.slice(0, start, end), this.inProjBias?.slice(0, start, end));
      return y.reshape(batch, x.size(1), this.numHeads, width / this.numHeads).transpose(1, 2);
    };
    // Module masks mark blocked positions. The functional primitive accepts additive bias.
    const additive = (mask: Tensor) =>
      mask.dtype === "bool" ? zeros(mask.shape, { dtype: q.dtype }).maskedFill(mask, -Infinity) : mask;
    let mask: Tensor | undefined;
    if (attnMask) {
      if (same(attnMask.shape, [length, source])) mask = additive(attnMask);
      else if (same(attnMask.shape, [batch * this.numHeads, length, source])) {
        mask = additive(attnMask).reshape(batch, this.numHeads, length, source);
      } else throw new RangeError("Invalid attention mask shape");
    }
    if (keyPaddingMask) {
      if (!same(keyPaddingMask.shape, unbatched ? [source] : [batch, source]))
        throw new RangeError("Invalid padding mask shape");
      const padding = additive(keyPaddingMask).reshape(batch, 1, 1, source);
      mask = mask ? mask.add(padding) : padding;
    }
    const attended = F.scaledDotProductAttention(project(q, 0), project(k, 1), project(v, 2), {
      attnMask: mask,
      dropoutP: this.training ? (this.options.dropout ?? 0) : 0,
    });
    const out = this.outProj.forward(attended.transpose(1, 2).reshape(batch, length, width));
    return unbatched ? out.squeeze(0) : this.options.batchFirst ? out : out.transpose(0, 1);
  }
}

export interface EncoderOptions extends AttentionOptions {
  dimFeedforward?: number;
  normFirst?: boolean;
  layerNormEps?: number;
  activation?: "relu" | "geluTanh";
}

export class TransformerEncoderLayer extends Module {
  readonly selfAttn: MultiheadAttention;
  readonly linear1: Linear;
  readonly linear2: Linear;
  readonly norm1: LayerNorm;
  readonly norm2: LayerNorm;
  readonly dropout: Dropout;

  constructor(
    dModel: number,
    nhead: number,
    readonly options: EncoderOptions = {},
  ) {
    super();
    const hidden = options.dimFeedforward ?? 2048;
    const p = options.dropout ?? 0.1;
    this.selfAttn = new MultiheadAttention(dModel, nhead, { ...options, dropout: p });
    this.linear1 = new Linear(dModel, hidden, options);
    this.linear2 = new Linear(hidden, dModel, options);
    this.norm1 = new LayerNorm(dModel, { ...options, eps: options.layerNormEps });
    this.norm2 = new LayerNorm(dModel, { ...options, eps: options.layerNormEps });
    this.dropout = new Dropout(p);
  }

  protected override stateName(field: string) {
    return field === "selfAttn" ? "self_attn" : field;
  }
  forward(src: Tensor, srcMask?: Tensor, srcKeyPaddingMask?: Tensor) {
    const attend = (x: Tensor) =>
      this.dropout.forward(this.selfAttn.forward(x, x, x, srcMask, srcKeyPaddingMask));
    const feed = (x: Tensor) => {
      const hidden = this.linear1.forward(x);
      const active = this.options.activation === "geluTanh" ? hidden.gelu() : hidden.relu();
      return this.dropout.forward(this.linear2.forward(this.dropout.forward(active)));
    };
    if (this.options.normFirst) {
      const x = src.add(attend(this.norm1.forward(src)));
      return x.add(feed(this.norm2.forward(x)));
    }
    const x = this.norm1.forward(src.add(attend(src)));
    return this.norm2.forward(x.add(feed(x)));
  }
}
export * from "./recurrent.js";
export * as utils from "./utils.js";
