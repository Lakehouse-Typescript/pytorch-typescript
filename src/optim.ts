import { Tensor, tensor, zerosLike } from "./tensor.js";
import { same } from "./shape.js";
import type { StateDict } from "./module.js";

interface Options {
  lr?: number;
  weightDecay?: number;
}
export interface SGDOptions extends Options {
  momentum?: number;
  dampening?: number;
  nesterov?: boolean;
}
export interface AdamOptions extends Options {
  betas?: readonly [number, number];
  eps?: number;
  amsgrad?: boolean;
}

function positive(value: number, name: string) {
  if (!Number.isFinite(value) || value < 0) throw new RangeError(`Invalid ${name}`);
  return value;
}

export abstract class Optimizer {
  readonly params: readonly Tensor[];
  readonly weightDecay: number;
  #lr = 0;
  protected state: StateDict = {};
  protected abstract readonly slots: readonly string[];
  constructor(params: Iterable<Tensor>, options: Options, defaultLR: number) {
    this.params = Object.freeze(Array.from(new Set(params)));
    if (!this.params.length || this.params.some((p) => !p.isLeaf || !p.isFloatingPoint())) {
      throw new Error("Expected floating-point leaf parameters");
    }
    this.lr = options.lr ?? defaultLR;
    this.weightDecay = positive(options.weightDecay ?? 0, "weight decay");
  }
  get lr() {
    return this.#lr;
  }
  set lr(value: number) {
    this.#lr = positive(value, "learning rate");
  }
  zeroGrad() {
    for (const p of this.params) p.zeroGrad();
  }
  protected abstract update(p: Tensor, grad: Tensor, index: number, step: number): Tensor;
  step() {
    for (const p of this.params) {
      if (p.grad && !same(p.shape, p.grad.shape)) throw new RangeError("Gradient shape mismatch");
    }
    this.params.forEach((p, i) => {
      if (!p.grad) return;
      const step = (this.state[`${i}.step`]?.item() ?? 0) + 1;
      p.copy_(this.update(p, p.grad, i, step));
      this.state[`${i}.step`] = tensor(step, { dtype: "float64" });
    });
  }
  stateDict(): StateDict {
    return Object.fromEntries(Object.entries(this.state).map(([key, x]) => [key, x.detach()]));
  }
  loadStateDict(state: StateDict) {
    const next: StateDict = {};
    this.params.forEach((p, i) => {
      const key = `${i}.step`;
      if (!Object.hasOwn(state, key)) return;
      const t = state[key];
      if (t.ndim !== 0 || !Number.isSafeInteger(t.item()) || t.item() <= 0)
        throw new Error("Invalid optimizer step");
      next[key] = t.detach();
      for (const slot of this.slots) {
        const name = `${i}.${slot}`,
          value = state[name];
        if (!value || !same(p.shape, value.shape) || p.dtype !== value.dtype)
          throw new Error(`Invalid optimizer state ${name}`);
        next[name] = value.detach();
      }
    });
    if (Object.keys(next).length !== Object.keys(state).length) throw new Error("Unexpected optimizer state");
    this.state = next;
  }
}

export class SGD extends Optimizer {
  protected readonly slots: string[];
  readonly momentum: number;
  readonly dampening: number;
  readonly nesterov: boolean;
  constructor(params: Iterable<Tensor>, options: SGDOptions = {}) {
    super(params, options, 0.001);
    this.momentum = positive(options.momentum ?? 0, "momentum");
    this.dampening = positive(options.dampening ?? 0, "dampening");
    this.nesterov = options.nesterov ?? false;
    if (this.nesterov && (!this.momentum || this.dampening))
      throw new RangeError("Nesterov requires momentum and zero dampening");
    this.slots = this.momentum ? ["momentum"] : [];
  }
  protected update(p: Tensor, grad: Tensor, i: number, step: number) {
    const out = p.detach();
    const buffer = this.momentum ? (this.state[`${i}.momentum`] ??= zerosLike(p)) : undefined;
    for (let j = 0; j < p.numel(); j++) {
      let g = grad.raw[j] + this.weightDecay * p.raw[j];
      if (buffer) {
        buffer.raw[j] = step === 1 ? g : this.momentum * buffer.raw[j] + (1 - this.dampening) * g;
        g = this.nesterov ? g + this.momentum * buffer.raw[j] : buffer.raw[j];
      }
      out.raw[j] -= this.lr * g;
    }
    return out;
  }
}

export class Adam extends Optimizer {
  protected readonly slots: string[];
  protected readonly decoupled: boolean = false;
  readonly betas: readonly [number, number];
  readonly eps: number;
  readonly amsgrad: boolean;
  constructor(params: Iterable<Tensor>, options: AdamOptions = {}) {
    super(params, options, 0.001);
    this.betas = [...(options.betas ?? [0.9, 0.999])];
    if (this.betas.length !== 2 || !this.betas.every((v) => v >= 0 && v < 1))
      throw new RangeError("Invalid betas");
    this.eps = positive(options.eps ?? 1e-8, "epsilon");
    this.amsgrad = options.amsgrad ?? false;
    this.slots = this.amsgrad ? ["m", "v", "max"] : ["m", "v"];
  }
  protected update(p: Tensor, grad: Tensor, i: number, step: number) {
    const out = p.detach();
    const [m, v, max] = this.slots.map((name) => (this.state[`${i}.${name}`] ??= zerosLike(p)));
    const [b1, b2] = this.betas;
    const c1 = 1 - b1 ** step,
      c2 = 1 - b2 ** step;
    for (let j = 0; j < p.numel(); j++) {
      let g = grad.raw[j];
      if (this.decoupled) out.raw[j] *= 1 - this.lr * this.weightDecay;
      else g += this.weightDecay * p.raw[j];
      m.raw[j] = b1 * m.raw[j] + (1 - b1) * g;
      v.raw[j] = b2 * v.raw[j] + (1 - b2) * g * g;
      if (max) max.raw[j] = Math.max(max.raw[j], v.raw[j]);
      out.raw[j] -= (this.lr * (m.raw[j] / c1)) / (Math.sqrt((max ?? v).raw[j] / c2) + this.eps);
    }
    return out;
  }
}
export class AdamW extends Adam {
  protected override readonly decoupled = true;
  constructor(params: Iterable<Tensor>, options: AdamOptions = {}) {
    super(params, { ...options, weightDecay: options.weightDecay ?? 0.01 });
  }
}

export function clipGradNorm_(params: Iterable<Tensor>, maxNorm: number) {
  positive(maxNorm, "maximum norm");
  const grads = [...new Set(params)].flatMap((p) => (p.grad ? [p.grad] : []));
  let norm = 0;
  for (const g of grads) for (const x of g.raw) norm = Math.hypot(norm, x);
  const scale = Math.min(1, maxNorm / (norm + 1e-6));
  for (const g of grads) g.copy_(g.mul(scale));
  return norm;
}

export class StepLR {
  private epochs = 0;
  constructor(
    readonly optimizer: Optimizer,
    readonly stepSize: number,
    readonly gamma = 0.1,
  ) {
    if (!Number.isSafeInteger(stepSize) || stepSize <= 0) throw new RangeError("Invalid step size");
    positive(gamma, "gamma");
  }
  step() {
    if (++this.epochs % this.stepSize === 0) this.optimizer.lr *= this.gamma;
  }
}
