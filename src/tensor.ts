import { axis, broadcast, inferred, numel, offset, project, same, strides, type Shape } from "./shape.js";
import { rankedIndices } from "./ranking.js";
import { uniform, normal } from "./random.js";

export type DType = "float32" | "float64" | "int32" | "bool";
export type TensorOptions = { dtype?: DType; requiresGrad?: boolean };
export type Storage = Float32Array | Float64Array | Int32Array | Uint8Array;
export type TensorData = number | boolean | Storage | readonly TensorData[];
export interface RankedValues {
  values: Tensor;
  indices: Tensor;
}
export type NestedArray = number | NestedArray[];
// Sparse scatter operations may write directly into a pending gradient and return it.
type Pullback = (grad: Float64Array, pending?: Float64Array) => Float64Array;
type Edge = readonly [Tensor, Pullback];
type Operand = Tensor | number;

let recording = true;
export function isGradEnabled() {
  return recording;
}
export function noGrad<T>(fn: () => T): T {
  const previous = recording;
  recording = false;
  try {
    return fn();
  } finally {
    recording = previous;
  }
}

function storage(dtype: DType, size: number): Storage {
  switch (dtype) {
    case "float32":
      return new Float32Array(size);
    case "float64":
      return new Float64Array(size);
    case "int32":
      return new Int32Array(size);
    case "bool":
      return new Uint8Array(size);
    default:
      throw new TypeError(`Unknown dtype ${dtype}`);
  }
}

function unpack(data: TensorData, values: number[]): number[] {
  if (typeof data === "number" || typeof data === "boolean") {
    values.push(Number(data));
    return [];
  }
  if (ArrayBuffer.isView(data)) {
    for (const x of data) values.push(x);
    return [data.length];
  }
  if (!Array.isArray(data)) throw new TypeError("Expected scalar, array or typed array");
  let inner: number[] | undefined;
  for (const item of data) {
    const dims = unpack(item, values);
    if (inner && !same(dims, inner)) throw new RangeError("Tensor data must be rectangular");
    inner = dims;
  }
  return [data.length, ...(inner ?? [])];
}

function booleanData(data: TensorData): boolean {
  return typeof data === "boolean" || (Array.isArray(data) && data.length > 0 && data.every(booleanData));
}

function promote(a: DType, b: DType): DType {
  if (a === "float64" || b === "float64") return "float64";
  if (a === "float32" || b === "float32") return "float32";
  return "int32";
}

export class Tensor {
  readonly shape: Shape;
  readonly dtype: DType;
  readonly device = "cpu";
  /** @internal */
  readonly raw: Storage;
  #requiresGrad: boolean;
  #parents: Edge[] = [];
  #check?: () => void;
  #version = 0;
  #retain = false;
  grad: Tensor | null = null;

  constructor(data: TensorData, options?: TensorOptions);
  /** @internal */
  constructor(data: Storage, options: TensorOptions, shape: Shape);
  constructor(data: TensorData, options: TensorOptions = {}, shape?: Shape) {
    this.dtype =
      options.dtype ??
      (data instanceof Float64Array
        ? "float64"
        : data instanceof Int32Array
          ? "int32"
          : booleanData(data)
            ? "bool"
            : "float32");
    this.#requiresGrad = options.requiresGrad ?? false;
    if (this.requiresGrad && !this.isFloatingPoint())
      throw new TypeError("Gradients require a floating dtype");
    if (shape) {
      this.shape = Object.freeze([...shape]);
      this.raw = data as Storage;
      if (numel(shape) !== this.raw.length) throw new RangeError("Storage length differs from tensor size");
    } else {
      const values: number[] = [];
      this.shape = Object.freeze(unpack(data, values));
      this.raw = storage(this.dtype, values.length);
      this.raw.set(this.dtype === "bool" ? values.map((x) => Number(x !== 0)) : values);
    }
  }

  /** @internal */
  static op(shape: Shape, dtype: DType, values: ArrayLike<number>, edges: Edge[]) {
    const out = storage(dtype, numel(shape));
    out.set(values);
    const parents = recording ? edges.filter(([x]) => x.requiresGrad) : [];
    const result = new Tensor(out, { dtype, requiresGrad: !!parents.length }, shape);
    if (parents.length) {
      result.#parents = parents;
      const versions = edges.map(([x]) => x.#version);
      result.#check = () => {
        if (edges.some(([x], i) => x.#version !== versions[i])) {
          throw new Error("An input changed after forward. Recompute the output before backward.");
        }
      };
    }
    return result;
  }

  get requiresGrad() {
    return this.#requiresGrad;
  }
  get isLeaf() {
    return !this.#parents.length;
  }
  get ndim() {
    return this.shape.length;
  }
  get data(): Storage {
    return this.raw.slice();
  }
  get T() {
    return this.permute(this.shape.map((_, i) => this.ndim - 1 - i));
  }
  numel() {
    return this.raw.length;
  }
  size(): Shape;
  size(dim: number): number;
  size(dim?: number) {
    return dim === undefined ? this.shape : this.shape[axis(dim, this.ndim)];
  }
  isFloatingPoint() {
    return this.dtype === "float32" || this.dtype === "float64";
  }
  item() {
    if (this.numel() !== 1) throw new RangeError("item() requires exactly one element");
    return this.raw[0];
  }
  toArray(): NestedArray {
    let i = 0;
    const visit = (d: number): NestedArray =>
      d === this.ndim ? this.raw[i++] : Array.from({ length: this.shape[d] }, () => visit(d + 1));
    return visit(0);
  }
  clone() {
    return Tensor.op(this.shape, this.dtype, this.raw, [[this, (g) => g]]);
  }
  detach() {
    return new Tensor(this.raw.slice(), { dtype: this.dtype }, this.shape);
  }
  to(dtype: DType): Tensor {
    if (dtype === this.dtype) return this;
    const values = dtype === "bool" ? this.raw.map((x) => Number(x !== 0)) : this.raw;
    return Tensor.op(this.shape, dtype, values, dtype.startsWith("float") ? [[this, (g) => g]] : []);
  }
  requiresGrad_(enabled = true) {
    if (!this.isLeaf || !this.isFloatingPoint()) throw new Error("Expected a floating-point leaf tensor");
    this.#requiresGrad = enabled;
    return this;
  }
  copy_(other: Tensor) {
    if (!this.isLeaf) throw new Error("Only leaf tensors can be updated");
    if (!same(this.shape, other.shape)) throw new RangeError("copy_ shape mismatch");
    this.raw.set(this.dtype === "bool" ? other.to("bool").raw : other.raw);
    this.#version++;
    return this;
  }
  retainGrad() {
    this.#retain = true;
    return this;
  }
  zeroGrad() {
    this.grad = null;
  }

  backward(gradient?: Tensor) {
    if (!this.requiresGrad) throw new Error("Output does not require gradients");
    if (!gradient && this.numel() !== 1) throw new Error("Non-scalar output requires a gradient");
    if (gradient && !same(gradient.shape, this.shape)) throw new RangeError("Gradient shape mismatch");
    // A postorder traversal keeps shared subgraphs and deep recurrent chains safe.
    const order: Tensor[] = [];
    const seen = new Set<Tensor>();
    const stack: [Tensor, boolean][] = [[this, false]];
    while (stack.length) {
      const [x, done] = stack.pop()!;
      if (done) {
        order.push(x);
        continue;
      }
      if (seen.has(x)) continue;
      seen.add(x);
      x.#check?.();
      stack.push([x, true]);
      for (const [parent] of x.#parents) stack.push([parent, false]);
    }
    const pending = new Map<Tensor, Float64Array>();
    pending.set(this, Float64Array.from(gradient?.raw ?? [1]));
    for (const x of order.reverse()) {
      const grad = pending.get(x)!;
      pending.delete(x);
      if (x.requiresGrad && (x.isLeaf || x.#retain)) {
        x.grad ??= zeros(x.shape, { dtype: x.dtype });
        for (let i = 0; i < grad.length; i++) x.grad.raw[i] += grad[i];
      }
      for (const [parent, backward] of x.#parents) {
        const prior = pending.get(parent);
        const part = backward(grad, prior);
        if (part === prior) continue;
        if (!prior) pending.set(parent, part === grad ? part.slice() : part);
        else for (let i = 0; i < prior.length; i++) prior[i] += part[i];
      }
    }
  }

  private unary(
    fn: (x: number) => number,
    derivative: (x: number, y: number) => number,
    dtype: DType = this.isFloatingPoint() ? this.dtype : "float32",
  ) {
    const values = Float64Array.from(this.raw, fn);
    return Tensor.op(this.shape, dtype, values, [
      [this, (g) => g.map((v, i) => v * derivative(this.raw[i], values[i]))],
    ]);
  }

  private binary(
    other: Operand,
    fn: (a: number, b: number) => number,
    da: (a: number, b: number) => number,
    db: (a: number, b: number) => number,
    dtype?: DType,
  ) {
    const b =
      typeof other === "number"
        ? tensor(other, {
            dtype: this.isFloatingPoint() ? this.dtype : Number.isInteger(other) ? "int32" : "float32",
          })
        : other;
    const shape = broadcast(this.shape, b.shape);
    const left = project(shape, this.shape),
      right = project(shape, b.shape);
    const out = new Float64Array(numel(shape));
    for (let i = 0; i < out.length; i++) out[i] = fn(this.raw[left(i)], b.raw[right(i)]);
    const pull =
      (x: Tensor, index: typeof left, derivative: typeof da): Pullback =>
      (g) => {
        const grad = new Float64Array(x.numel());
        for (let i = 0; i < g.length; i++)
          grad[index(i)] += g[i] * derivative(this.raw[left(i)], b.raw[right(i)]);
        return grad;
      };
    return Tensor.op(
      shape,
      dtype ?? promote(this.dtype, b.dtype),
      out,
      dtype === "bool"
        ? []
        : [
            [this, pull(this, left, da)],
            [b, pull(b, right, db)],
          ],
    );
  }

  add(b: Operand) {
    return this.binary(
      b,
      (x, y) => x + y,
      () => 1,
      () => 1,
    );
  }
  sub(b: Operand) {
    return this.binary(
      b,
      (x, y) => x - y,
      () => 1,
      () => -1,
    );
  }
  mul(b: Operand) {
    return this.binary(
      b,
      (x, y) => x * y,
      (_, y) => y,
      (x) => x,
    );
  }
  div(b: Operand) {
    const dtype = promote(this.dtype, b instanceof Tensor ? b.dtype : this.dtype);
    return this.binary(
      b,
      (x, y) => x / y,
      (_, y) => 1 / y,
      (x, y) => -x / (y * y),
      dtype === "int32" ? "float32" : dtype,
    );
  }
  pow(b: Operand) {
    return this.binary(
      b,
      Math.pow,
      (x, y) => (y === 0 ? 0 : y * x ** (y - 1)),
      (x, y) => (x === 0 && y > 0 ? 0 : x ** y * Math.log(x)),
    );
  }
  eq(b: Operand) {
    return this.binary(
      b,
      (x, y) => +(x === y),
      () => 0,
      () => 0,
      "bool",
    );
  }
  gt(b: Operand) {
    return this.binary(
      b,
      (x, y) => +(x > y),
      () => 0,
      () => 0,
      "bool",
    );
  }
  lt(b: Operand) {
    return this.binary(
      b,
      (x, y) => +(x < y),
      () => 0,
      () => 0,
      "bool",
    );
  }
  ne(b: Operand) {
    return this.binary(
      b,
      (x, y) => +(x !== y),
      () => 0,
      () => 0,
      "bool",
    );
  }
  ge(b: Operand) {
    return this.binary(
      b,
      (x, y) => +(x >= y),
      () => 0,
      () => 0,
      "bool",
    );
  }
  le(b: Operand) {
    return this.binary(
      b,
      (x, y) => +(x <= y),
      () => 0,
      () => 0,
      "bool",
    );
  }
  maskedFill(mask: Tensor, value: number) {
    return where(mask, value, this);
  }
  neg() {
    return this.unary(
      (x) => -x,
      () => -1,
      this.dtype === "bool" ? "int32" : this.dtype,
    );
  }
  abs() {
    return this.unary(Math.abs, Math.sign, this.dtype);
  }
  square() {
    return this.unary(
      (x) => x * x,
      (x) => 2 * x,
      this.dtype === "bool" ? "int32" : this.dtype,
    );
  }
  sqrt() {
    return this.unary(Math.sqrt, (_, y) => 0.5 / y);
  }
  exp() {
    return this.unary(Math.exp, (_, y) => y);
  }
  log() {
    return this.unary(Math.log, (x) => 1 / x);
  }
  log1p() {
    return this.unary(Math.log1p, (x) => 1 / (1 + x));
  }
  sin() {
    return this.unary(Math.sin, Math.cos);
  }
  cos() {
    return this.unary(Math.cos, (x) => -Math.sin(x));
  }
  tanh() {
    return this.unary(Math.tanh, (_, y) => 1 - y * y);
  }
  sigmoid() {
    return this.unary(
      (x) => 1 / (1 + Math.exp(-x)),
      (_, y) => y * (1 - y),
    );
  }
  relu() {
    return this.unary(
      (x) => Math.max(0, x),
      (x) => +(x > 0),
      this.dtype,
    );
  }
  silu() {
    return this.mul(this.sigmoid());
  }
  gelu() {
    const scale = Math.sqrt(2 / Math.PI);
    return this.mul(0.5).mul(this.add(this.pow(3).mul(0.044715)).mul(scale).tanh().add(1));
  }
  softplus() {
    return this.unary(
      (x) => Math.max(0, x) + Math.log1p(Math.exp(-Math.abs(x))),
      (x) => 1 / (1 + Math.exp(-x)),
    );
  }
  clamp(min: number, max: number) {
    return this.unary(
      (x) => Math.min(max, Math.max(min, x)),
      (x) => +(x >= min && x <= max),
      this.dtype,
    );
  }

  reshape(shape: Shape): Tensor;
  reshape(...dims: number[]): Tensor;
  reshape(...args: [Shape] | number[]) {
    const shape = Array.isArray(args[0]) ? args[0] : (args as number[]);
    return Tensor.op(inferred(shape, this.numel()), this.dtype, this.raw, [[this, (g) => g]]);
  }
  flatten(startDim = 0, endDim = -1) {
    if (!this.ndim) return this.reshape([1]);
    const start = axis(startDim, this.ndim),
      end = axis(endDim, this.ndim);
    if (start > end) throw new RangeError("startDim exceeds endDim");
    return this.reshape([
      ...this.shape.slice(0, start),
      numel(this.shape.slice(start, end + 1)),
      ...this.shape.slice(end + 1),
    ]);
  }
  unsqueeze(dim: number) {
    const shape = [...this.shape];
    shape.splice(axis(dim, this.ndim + 1), 0, 1);
    return this.reshape(shape);
  }
  squeeze(dim?: number) {
    const at = dim === undefined ? undefined : axis(dim, Math.max(1, this.ndim));
    return this.reshape(this.shape.filter((s, i) => s !== 1 || (at !== undefined && at !== i)));
  }

  /** @internal */
  remap(shape: Shape, index: (i: number) => number) {
    const out = new Float64Array(numel(shape));
    for (let i = 0; i < out.length; i++) out[i] = this.raw[index(i)];
    return Tensor.op(shape, this.dtype, out, [
      [
        this,
        (g, grad = new Float64Array(this.numel())) => {
          for (let i = 0; i < g.length; i++) grad[index(i)] += g[i];
          return grad;
        },
      ],
    ]);
  }
  permute(dims: Shape) {
    const order = dims.map((d) => axis(d, this.ndim));
    if (order.length !== this.ndim || new Set(order).size !== this.ndim)
      throw new RangeError("Invalid permutation");
    const layout = strides(this.shape);
    const shape = order.map((i) => this.shape[i]);
    return this.remap(
      shape,
      offset(
        shape,
        order.map((i) => layout[i]),
      ),
    );
  }
  transpose(dim0: number, dim1: number) {
    const a = axis(dim0, Math.max(1, this.ndim)),
      b = axis(dim1, Math.max(1, this.ndim));
    if (!this.ndim) return this.clone();
    const order = this.shape.map((_, i) => i);
    [order[a], order[b]] = [b, a];
    return this.permute(order);
  }
  expand(shape: Shape) {
    const target = shape.map((s, i) => (s === -1 ? this.shape[i + this.ndim - shape.length] : s));
    if (!same(broadcast(target, this.shape), target)) throw new RangeError("Invalid expansion");
    return this.remap(target, project(target, this.shape));
  }
  select(dim: number, index: number) {
    const d = axis(dim, this.ndim);
    const i = axis(index, this.shape[d]);
    const shape = [...this.shape],
      layout = strides(this.shape);
    shape.splice(d, 1);
    const base = i * layout.splice(d, 1)[0];
    const address = offset(shape, layout);
    return this.remap(shape, (j) => base + address(j));
  }
  slice(dim = 0, start = 0, end?: number, step = 1) {
    const d = axis(dim, this.ndim),
      n = this.shape[d];
    if (![start, end ?? n, step].every(Number.isSafeInteger) || step <= 0)
      throw new RangeError("Invalid slice");
    const bound = (i: number) => (i < 0 ? Math.max(n + i, 0) : Math.min(i, n));
    const a = bound(start),
      b = bound(end ?? n);
    const shape = [...this.shape],
      layout = strides(shape);
    const base = layout[d] * a;
    layout[d] *= step;
    shape[d] = Math.max(0, Math.ceil((b - a) / step));
    const address = offset(shape, layout);
    return this.remap(shape, (j) => base + address(j));
  }
  indexSelect(dim: number, indices: Tensor) {
    if (indices.ndim !== 1) throw new RangeError("Expected a vector of indices");
    const d = axis(dim, this.ndim);
    const shape = [...this.shape],
      width = shape[d],
      inner = strides(shape)[d];
    const ids = indices.data;
    for (const i of ids)
      if (!Number.isInteger(i) || i < 0 || i >= width) throw new RangeError("Index out of range");
    shape[d] = ids.length;
    return this.remap(
      shape,
      (i) =>
        (Math.floor(i / (inner * ids.length)) * width + ids[Math.floor(i / inner) % ids.length]) * inner +
        (i % inner),
    );
  }

  gather(dim: number, indices: Tensor) {
    const d = axis(dim, this.ndim);
    if (indices.ndim !== this.ndim || indices.shape.some((n, i) => i !== d && n > this.shape[i])) {
      throw new RangeError("Invalid gather shape");
    }
    const ids = indices.data;
    for (const i of ids)
      if (!Number.isInteger(i) || i < 0 || i >= this.shape[d]) throw new RangeError("Index out of range");
    const layout = strides(this.shape),
      stride = layout[d];
    layout[d] = 0;
    const base = offset(indices.shape, layout);
    return this.remap(indices.shape, (i) => base(i) + ids[i] * stride);
  }

  chunk(chunks: number, dim = 0): Tensor[] {
    const n = this.size(dim);
    if (!Number.isSafeInteger(chunks) || chunks <= 0) throw new RangeError("Expected a positive chunk count");
    const width = Math.ceil(n / chunks);
    return Array.from({ length: n ? Math.ceil(n / width) : chunks }, (_, i) =>
      this.slice(dim, i * width, (i + 1) * width),
    );
  }

  private reduce(kind: "sum" | "mean" | "max" | "min", dim?: number | Shape, keepdim = false): Tensor {
    const dims = typeof dim === "number" ? [dim] : dim;
    if (!this.ndim && dims?.length === 1) {
      axis(dims[0], 1);
      return this.reduce(kind, undefined, keepdim);
    }
    const axes = dims?.length ? dims.map((d) => axis(d, this.ndim)) : this.shape.map((_, i) => i);
    if (new Set(axes).size !== axes.length) throw new RangeError("Repeated reduction dimension");
    const reduced = this.shape.map((s, i) => (axes.includes(i) ? 1 : s));
    const shape = keepdim ? reduced : reduced.filter((_, i) => !axes.includes(i));
    const index = project(this.shape, reduced);
    const count = numel(axes.map((i) => this.shape[i]));
    const extreme = kind === "max" || kind === "min";
    if (extreme && !count) throw new RangeError("Empty reduction dimension");
    const out = new Float64Array(numel(shape));
    if (extreme) out.fill(kind === "max" ? -Infinity : Infinity);
    for (let i = 0; i < this.numel(); i++) {
      const j = index(i),
        x = this.raw[i];
      out[j] = kind === "max" ? Math.max(out[j], x) : kind === "min" ? Math.min(out[j], x) : out[j] + x;
    }
    if (kind === "mean") for (let i = 0; i < out.length; i++) out[i] /= count;
    const dtype =
      kind === "mean" && !this.isFloatingPoint()
        ? "float32"
        : kind === "sum" && this.dtype === "bool"
          ? "int32"
          : this.dtype;
    return Tensor.op(shape, dtype, out, [
      [
        this,
        (g) => {
          const grad = new Float64Array(this.numel());
          const ties = new Float64Array(extreme ? out.length : 0);
          if (extreme)
            for (let i = 0; i < grad.length; i++) {
              const j = index(i);
              if (this.raw[i] === out[j]) ties[j]++;
            }
          for (let i = 0; i < grad.length; i++) {
            const j = index(i);
            grad[i] = extreme
              ? this.raw[i] === out[j]
                ? g[j] / ties[j]
                : 0
              : kind === "mean"
                ? g[j] / count
                : g[j];
          }
          return grad;
        },
      ],
    ]);
  }
  sum(dim?: number | Shape, keepdim = false) {
    return this.reduce("sum", dim, keepdim);
  }
  mean(dim?: number | Shape, keepdim = false) {
    return this.reduce("mean", dim, keepdim);
  }
  amax(dim?: number | Shape, keepdim = false) {
    return this.reduce("max", dim, keepdim);
  }
  amin(dim?: number | Shape, keepdim = false) {
    return this.reduce("min", dim, keepdim);
  }
  variance(dim?: number | Shape, correction = 1, keepdim = false) {
    const dims = typeof dim === "number" ? [dim] : dim;
    const n = this.ndim && dims?.length ? numel(dims.map((i) => this.size(i))) : this.numel();
    return this.sub(this.mean(dim, true))
      .square()
      .sum(dim, keepdim)
      .div(Math.max(0, n - correction));
  }
  std(dim?: number | Shape, correction = 1, keepdim = false) {
    return this.variance(dim, correction, keepdim).sqrt();
  }
  private rank(dim: number, descending: boolean, k?: number, sorted = true) {
    const { dims, indices } = rankedIndices(this.raw, this.shape, dim, descending, k, sorted);
    return new Tensor(indices, { dtype: "int32" }, dims);
  }
  argsort(dim = -1, descending = false) {
    return this.rank(dim, descending);
  }
  sort(dim = -1, descending = false): RankedValues {
    const indices = this.argsort(dim, descending);
    return { values: this.ndim ? this.gather(dim, indices) : this.clone(), indices };
  }
  topk(k: number, dim = -1, largest = true, sorted = true): RankedValues {
    const indices = this.rank(dim, largest, k, sorted);
    return { values: this.ndim ? this.gather(dim, indices) : this.clone(), indices };
  }
  argmax(dim?: number, keepdim = false) {
    return this.argExtreme(true, dim, keepdim);
  }
  argmin(dim?: number, keepdim = false) {
    return this.argExtreme(false, dim, keepdim);
  }
  private argExtreme(maximum: boolean, dim?: number, keepdim = false): Tensor {
    if (!this.ndim) {
      if (dim !== undefined) axis(dim, 1);
      return zeros([], { dtype: "int32" });
    }
    if (dim === undefined)
      return this.flatten()
        .argExtreme(maximum, 0)
        .reshape(keepdim ? this.shape.map(() => 1) : []);
    const d = axis(dim, this.ndim),
      n = this.shape[d],
      inner = strides(this.shape)[d];
    if (!n) throw new RangeError("Empty reduction dimension");
    const shape = [...this.shape];
    if (keepdim) shape[d] = 1;
    else shape.splice(d, 1);
    const out = zeros(shape, { dtype: "int32" });
    for (let i = 0; i < out.numel(); i++) {
      const start = Math.floor(i / inner) * inner * n + (i % inner);
      let best = this.raw[start];
      for (let j = 1; j < n; j++) {
        const v = this.raw[start + j * inner];
        if ((maximum ? v > best : v < best) || (Number.isNaN(v) && !Number.isNaN(best))) {
          best = v;
          out.raw[i] = j;
        }
      }
    }
    return out;
  }
  private extreme(maximum: boolean, dim: number, keepdim: boolean): RankedValues {
    const indices = this.argExtreme(maximum, dim, true);
    if (!this.ndim) return { values: this.clone(), indices };
    const values = this.gather(dim, indices);
    return keepdim ? { values, indices } : { values: values.squeeze(dim), indices: indices.squeeze(dim) };
  }
  max(): Tensor;
  max(dim: number, keepdim?: boolean): RankedValues;
  max(dim?: number, keepdim = false) {
    return dim === undefined ? this.amax() : this.extreme(true, dim, keepdim);
  }
  min(): Tensor;
  min(dim: number, keepdim?: boolean): RankedValues;
  min(dim?: number, keepdim = false) {
    return dim === undefined ? this.amin() : this.extreme(false, dim, keepdim);
  }
  private normalize(dim: number, mode: "softmax" | "logSoftmax" | "logsumexp", keepdim = false) {
    const d = axis(dim, Math.max(1, this.ndim)),
      n = this.shape[d] ?? 1;
    const inner = numel(this.shape.slice(d + 1)),
      outer = numel(this.shape.slice(0, d));
    const shape = [...this.shape];
    if (mode === "logsumexp" && this.ndim) {
      if (keepdim) shape[d] = 1;
      else shape.splice(d, 1);
    }
    const values = new Float64Array(numel(shape));
    const probs = new Float64Array(this.numel());
    const rows = n || mode === "logsumexp" ? outer * inner : 0;
    // Keep each normalization in double precision, including the shift for large logits.
    for (let row = 0; row < rows; row++) {
      const start = Math.floor(row / inner) * inner * n + (row % inner);
      let max = -Infinity,
        total = 0;
      for (let j = 0; j < n; j++) max = Math.max(max, this.raw[start + j * inner]);
      for (let j = 0; j < n; j++) {
        const i = start + j * inner;
        probs[i] = Math.exp(this.raw[i] - max);
        total += probs[i];
      }
      const log = Math.log(total);
      if (mode === "logsumexp") values[row] = Number.isFinite(max) ? max + log : max;
      for (let j = 0; j < n; j++) {
        const i = start + j * inner;
        probs[i] /= total;
        if (mode !== "logsumexp") values[i] = mode === "softmax" ? probs[i] : this.raw[i] - max - log;
      }
    }
    return Tensor.op(shape, this.isFloatingPoint() ? this.dtype : "float32", values, [
      [
        this,
        (g) => {
          const grad = new Float64Array(this.numel());
          for (let row = 0; row < rows; row++) {
            const start = Math.floor(row / inner) * inner * n + (row % inner);
            let sum = 0;
            if (mode !== "logsumexp")
              for (let j = 0; j < n; j++) {
                const i = start + j * inner;
                sum += mode === "softmax" ? probs[i] * g[i] : g[i];
              }
            for (let j = 0; j < n; j++) {
              const i = start + j * inner;
              grad[i] =
                mode === "logsumexp"
                  ? probs[i] * g[row]
                  : mode === "softmax"
                    ? probs[i] * (g[i] - sum)
                    : g[i] - probs[i] * sum;
            }
          }
          return grad;
        },
      ],
    ]);
  }
  logsumexp(dim: number, keepdim = false) {
    return this.normalize(dim, "logsumexp", keepdim);
  }
  logSoftmax(dim = -1) {
    return this.normalize(dim, "logSoftmax");
  }
  softmax(dim = -1) {
    return this.normalize(dim, "softmax");
  }

  matmul(b: Tensor) {
    if (!this.ndim || !b.ndim) throw new RangeError("matmul expects vectors or matrices");
    const aVector = this.ndim === 1,
      bVector = b.ndim === 1;
    const m = aVector ? 1 : this.size(-2),
      k = this.size(-1),
      n = bVector ? 1 : b.size(-1);
    if (k !== b.size(bVector ? 0 : -2)) throw new RangeError("matmul inner dimensions differ");
    const aBatch = this.shape.slice(0, -2),
      bBatch = b.shape.slice(0, -2);
    const batch = broadcast(aBatch, bBatch);
    const left = project(batch, aBatch),
      right = project(batch, bBatch);
    const shape = [...batch, ...(aVector ? [] : [m]), ...(bVector ? [] : [n])];
    const batches = numel(batch);
    // Iterate the contiguous output dimension innermost in all three kernels.
    const compute = (mode: "out" | "left" | "right", g?: Float64Array) => {
      const out = new Float64Array(
        mode === "out" ? numel(shape) : mode === "left" ? this.numel() : b.numel(),
      );
      if (!k || !m || !n) return out;
      for (let t = 0; t < batches; t++) {
        const a0 = left(t) * m * k,
          b0 = right(t) * k * n;
        for (let i = 0; i < m; i++) {
          const c = (t * m + i) * n;
          for (let p = 0; p < k; p++) {
            const ai = a0 + i * k + p,
              bi = b0 + p * n;
            if (mode === "out") {
              for (let j = 0; j < n; j++) out[c + j] += this.raw[ai] * b.raw[bi + j];
            } else if (mode === "left") {
              for (let j = 0; j < n; j++) out[ai] += g![c + j] * b.raw[bi + j];
            } else {
              for (let j = 0; j < n; j++) out[bi + j] += this.raw[ai] * g![c + j];
            }
          }
        }
      }
      return out;
    };
    return Tensor.op(shape, promote(this.dtype, b.dtype), compute("out"), [
      [this, (g) => compute("left", g)],
      [b, (g) => compute("right", g)],
    ]);
  }
}

export function tensor(data: TensorData, options?: TensorOptions) {
  return new Tensor(data, options);
}
function generate(shape: Shape, fn: (i: number) => number, options: TensorOptions = {}) {
  const dtype = options.dtype ?? "float32";
  const out = storage(dtype, numel(shape));
  for (let i = 0; i < out.length; i++) out[i] = dtype === "bool" ? +(fn(i) !== 0) : fn(i);
  return new Tensor(out, { ...options, dtype }, shape);
}
export function full(shape: Shape, value: number, options?: TensorOptions) {
  return generate(shape, () => value, options);
}
export function zeros(shape: Shape, options: TensorOptions = {}) {
  const dtype = options.dtype ?? "float32";
  return new Tensor(storage(dtype, numel(shape)), { ...options, dtype }, shape);
}
export function ones(shape: Shape, options?: TensorOptions) {
  return full(shape, 1, options);
}
export function zerosLike(x: Tensor, options?: TensorOptions) {
  return zeros(x.shape, { dtype: x.dtype, ...options });
}
export function onesLike(x: Tensor, options?: TensorOptions) {
  return ones(x.shape, { dtype: x.dtype, ...options });
}
export function rand(shape: Shape, options?: TensorOptions) {
  return generate(shape, uniform, options);
}
export function randn(shape: Shape, options?: TensorOptions) {
  return generate(shape, normal, options);
}
export function eye(n: number, m = n, options?: TensorOptions) {
  return generate([n, m], (i) => +(Math.floor(i / m) === i % m), options);
}
export function arange(start: number, end?: number, step = 1, options?: TensorOptions) {
  if (end === undefined) {
    end = start;
    start = 0;
  }
  if (!step || !Number.isFinite(step)) throw new RangeError("Invalid step");
  return generate([Math.max(0, Math.ceil((end - start) / step))], (i) => start + i * step, options);
}
export function linspace(start: number, end: number, steps: number, options?: TensorOptions) {
  return generate([steps], (i) => (steps === 1 ? start : start + (end - start) * (i / (steps - 1))), options);
}
export function cat(xs: readonly Tensor[], dim = 0) {
  if (!xs.length) throw new RangeError("Expected tensors to concatenate");
  const d = axis(dim, xs[0].ndim);
  const shape = [...xs[0].shape];
  shape[d] = 0;
  for (const x of xs) {
    if (x.ndim !== shape.length || x.shape.some((n, i) => i !== d && n !== shape[i]))
      throw new RangeError("cat shape mismatch");
    shape[d] += x.shape[d];
  }
  const inner = strides(shape)[d],
    size = shape[d] * inner;
  const out = new Float64Array(numel(shape));
  let cursor = 0;
  const edges = xs.map((x): Edge => {
    const width = x.shape[d] * inner,
      start = cursor;
    cursor += width;
    const address = (i: number) => Math.floor(i / width) * size + start + (i % width);
    for (let i = 0; i < x.numel(); i++) out[address(i)] = x.raw[i];
    return [x, (g) => Float64Array.from(x.raw, (_, i) => g[address(i)])];
  });
  return Tensor.op(
    shape,
    xs.map((x) => x.dtype).reduce((a, b) => (a === b ? a : promote(a, b))),
    out,
    edges,
  );
}
export function stack(xs: readonly Tensor[], dim = 0) {
  return cat(
    xs.map((x) => x.unsqueeze(dim)),
    dim,
  );
}
export function matmul(a: Tensor, b: Tensor) {
  return a.matmul(b);
}
export function allclose(a: Tensor, b: Tensor, rtol = 1e-5, atol = 1e-8, equalNan = false) {
  return (
    same(a.shape, b.shape) &&
    a.raw.every((v, i) => {
      const w = b.raw[i];
      return (
        v === w ||
        (equalNan && Number.isNaN(v) && Number.isNaN(w)) ||
        (Number.isFinite(w) && Math.abs(v - w) <= atol + rtol * Math.abs(w))
      );
    })
  );
}

export function where(condition: Tensor, input: Operand, other: Operand): Tensor {
  if (condition.dtype !== "bool") throw new TypeError("Expected a boolean condition");
  const asTensor = (a: Operand, b: Operand) =>
    a instanceof Tensor
      ? a
      : tensor(a, {
          dtype: b instanceof Tensor && (b.isFloatingPoint() || Number.isInteger(a)) ? b.dtype : "float32",
        });
  const a = asTensor(input, other),
    b = asTensor(other, input);
  const shape = broadcast(broadcast(a.shape, b.shape), condition.shape);
  const select = project(shape, condition.shape);
  const left = project(shape, a.shape),
    right = project(shape, b.shape);
  const out = new Float64Array(numel(shape));
  const mask = condition.data;
  for (let i = 0; i < out.length; i++) out[i] = mask[select(i)] ? a.raw[left(i)] : b.raw[right(i)];
  function branch(x: Tensor, index: typeof left, yes: boolean): Edge {
    return [
      x,
      (g) => {
        const grad = new Float64Array(x.numel());
        for (let i = 0; i < g.length; i++) if (!!mask[select(i)] === yes) grad[index(i)] += g[i];
        return grad;
      },
    ];
  }
  return Tensor.op(shape, a.dtype === b.dtype ? a.dtype : promote(a.dtype, b.dtype), out, [
    branch(a, left, true),
    branch(b, right, false),
  ]);
}
