import { Tensor, type DType } from "./tensor.js";
import { same } from "./shape.js";

export type StateDict = Record<string, Tensor>;

export class Parameter extends Tensor {
  constructor(value: Tensor, requiresGrad = true) {
    super(value.data, { dtype: value.dtype, requiresGrad }, value.shape);
  }
}

export abstract class Module {
  training = true;
  #buffers = new Map<string, Tensor>();

  abstract forward(input: Tensor, ...args: Tensor[]): Tensor;

  protected registerBuffer(name: string, value: Tensor) {
    if (!name || name.includes(".") || this.#buffers.has(name) || value.requiresGrad) {
      throw new Error("Invalid buffer name or value");
    }
    this.#buffers.set(name, value);
    return value;
  }

  protected stateName(field: string) {
    return field;
  }

  protected localParameters(): [string, Parameter][] {
    return Object.entries(this).filter(
      (entry): entry is [string, Parameter] => entry[1] instanceof Parameter,
    );
  }

  protected children(): [string, Module][] {
    return Object.entries(this).filter((entry): entry is [string, Module] => entry[1] instanceof Module);
  }

  private *walk(prefix = "", ancestors = new Set<Module>()): Generator<[string, Module]> {
    if (ancestors.has(this)) throw new Error("Cyclic module hierarchy");
    ancestors.add(this);
    yield [prefix, this];
    for (const [key, child] of this.children())
      yield* child.walk(prefix + this.stateName(key) + ".", ancestors);
    ancestors.delete(this);
  }

  private entries(includeBuffers: boolean) {
    const entries: [string, Tensor][] = [];
    for (const [prefix, mod] of this.walk()) {
      for (const [key, x] of mod.localParameters()) entries.push([prefix + mod.stateName(key), x]);
      if (includeBuffers) for (const [key, x] of mod.#buffers) entries.push([prefix + mod.stateName(key), x]);
    }
    return entries;
  }

  namedParameters(): [string, Parameter][] {
    const seen = new Set<Tensor>();
    return this.entries(false).filter(([, x]) => {
      if (seen.has(x)) return false;
      seen.add(x);
      return true;
    });
  }
  parameters() {
    return this.namedParameters().map(([, x]) => x);
  }
  train(mode = true) {
    for (const [, mod] of this.walk()) mod.training = mode;
    return this;
  }
  eval() {
    return this.train(false);
  }
  zeroGrad() {
    for (const p of this.parameters()) p.zeroGrad();
  }
  requiresGrad_(enabled = true) {
    for (const p of this.parameters()) p.requiresGrad_(enabled);
    return this;
  }
  stateDict(): StateDict {
    return Object.fromEntries(this.entries(true).map(([name, x]) => [name, x.detach()]));
  }
  loadStateDict(state: StateDict, strict = true) {
    const current = new Map(this.entries(true));
    const missingKeys = [...current.keys()].filter((k) => !Object.hasOwn(state, k));
    const unexpectedKeys = Object.keys(state).filter((k) => !current.has(k));
    if (strict && (missingKeys.length || unexpectedKeys.length)) {
      throw new Error(`Missing keys [${missingKeys}], unexpected keys [${unexpectedKeys}]`);
    }
    const updates: [Tensor, Tensor][] = [];
    for (const [k, x] of current) {
      if (!Object.hasOwn(state, k)) continue;
      const value = state[k];
      if (!(value instanceof Tensor) || !same(x.shape, value.shape))
        throw new RangeError(`Shape mismatch for ${k}`);
      updates.push([x, value.detach()]);
    }
    for (const [x, value] of updates) x.copy_(value);
    return { missingKeys, unexpectedKeys };
  }
}

export type FloatType = Extract<DType, "float32" | "float64">;
export class Sequential extends Module {
  readonly layers: readonly Module[];
  constructor(...layers: Module[]) {
    super();
    this.layers = Object.freeze(layers);
  }
  protected override children(): [string, Module][] {
    return this.layers.map((m, i) => [String(i), m]);
  }
  forward(input: Tensor) {
    return this.layers.reduce((x, layer) => layer.forward(x), input);
  }
}
