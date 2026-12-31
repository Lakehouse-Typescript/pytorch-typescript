import { axis, broadcast, inferred, numel, offset, project, reduction, same, strides, type Shape } from "./shape.js";
import { reduceBlocks } from "./reductions.js";
import { moments } from "./moments.js";
import { multiply, multiplyInt32, multiplyRows } from "./matrix.js";
import { expTail } from "./normalization.js";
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
// Single-parent operations may consume grad in place after retained gradients
// are copied. Sparse scatters may accumulate directly into pending and return it.
type Pullback = (grad: Float64Array, pending?: Float64Array) => Float64Array;
type Edge = readonly [Tensor, Pullback];
type Operand = Tensor | number;

const addValues = (x: number, y: number) => x + y;
const multiplyValues = (x: number, y: number) => x * y;
const unitDerivative = () => 1;
const passThrough: Pullback = (g) => g;

// Rounding a large floating-point power can discard even its lowest 32 bits.
function intPower(base: number, exponent: number) {
  if (exponent < 0) return base === 1 ? 1 : base === -1 ? (exponent & 1 ? -1 : 1) : 0;
  let result = 1;
  while (exponent > 0) {
    if (exponent & 1) result = Math.imul(result, base);
    exponent >>>= 1;
    base = Math.imul(base, base);
  }
  return result;
}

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

// Exchange adjacent axes, preserving the contiguous suffix of each cell.
function swapAxes(src: Storage, dst: Storage, rows: number, cols: number, inner: number) {
  const size = rows * cols * inner;
  for (let base = 0; base < src.length; base += size) {
    let from = base;
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < cols; c++) {
        const to = base + (c * rows + r) * inner;
        for (let i = 0; i < inner; i++) dst[to + i] = src[from++];
      }
  }
}

// Reducing trailing dimensions gives one contiguous row per output value.
function rowExtrema(x: Tensor, shape: Shape, count: number, maximum: boolean) {
  const input = x.raw;
  const out = storage(x.dtype, numel(shape));
  for (let row = 0; row < out.length; row++) {
    const start = row * count, end = start + count;
    let value = input[start];
    if (maximum) {
      for (let i = start + 1; i < end; i++) value = Math.max(value, input[i]);
    } else {
      for (let i = start + 1; i < end; i++) value = Math.min(value, input[i]);
    }
    out[row] = value;
  }
  return Tensor.fromBuffer(shape, x.dtype, out, [
    [
      x,
      (g) => {
        const grad = new Float64Array(input.length);
        for (let row = 0; row < out.length; row++) {
          const start = row * count, end = start + count, value = out[row];
          let ties = 0;
          for (let i = start; i < end; i++) if (input[i] === value) ties++;
          // A NaN extremum has no ties. Its entire reduction slice has undefined gradients.
          const share = g[row] / ties;
          for (let i = start; i < end; i++) grad[i] = share * Number(input[i] === value);
        }
        return grad;
      },
    ],
  ]);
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
    } else if (ArrayBuffer.isView(data)) {
      this.shape = Object.freeze([data.length]);
      this.raw = storage(this.dtype, data.length);
      if (this.dtype === "bool") {
        for (let i = 0; i < data.length; i++) this.raw[i] = +(data[i] !== 0);
      } else this.raw.set(data);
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
    return Tensor.fromBuffer(shape, dtype, out, edges);
  }

  /** @internal Takes ownership of a fresh result in the requested dtype. */
  static fromBuffer(shape: Shape, dtype: DType, out: Storage, edges: Edge[]) {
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
  /** Read one value by logical coordinates, including negative indices. */
  get(...indices: number[]): number {
    if (indices.length !== this.ndim) throw new RangeError(`Expected ${this.ndim} indices`);
    let position = 0;
    for (let d = 0; d < this.ndim; d++)
      position = position * this.shape[d] + axis(indices[d], this.shape[d]);
    return this.raw[position];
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
      // Only the last edge can take ownership of grad. Earlier edges may
      // still share the same parent (x + x) or accumulate into separate paths.
      for (let i = 0; i < x.#parents.length; i++) {
        const [parent, backward] = x.#parents[i];
        const prior = pending.get(parent);
        const part = backward(grad, prior);
        if (part === prior) continue;
        if (!prior) {
          pending.set(parent, part === grad && i + 1 < x.#parents.length ? part.slice() : part);
        } else for (let i = 0; i < prior.length; i++) prior[i] += part[i];
      }
    }
  }

  private unary(
    fn: (x: number) => number,
    derivative: (x: number, y: number) => number,
    dtype: DType = this.isFloatingPoint() ? this.dtype : "float32",
  ) {
    const input = this.raw;
    const track = recording && this.requiresGrad;
    // Derivatives can depend on the unrounded function result.
    const values = track ? new Float64Array(input.length) : storage(dtype, input.length);
    for (let i = 0; i < values.length; i++) values[i] = fn(input[i]);
    if (!track) return new Tensor(values, { dtype }, this.shape);
    const out = dtype === "float64" ? values : storage(dtype, values.length);
    if (out !== values) out.set(values);
    return Tensor.fromBuffer(this.shape, dtype, out, [
      [
        this,
        (g) => {
          for (let i = 0; i < g.length; i++) g[i] *= derivative(input[i], values[i]);
          return g;
        },
      ],
    ]);
  }

  private binary(
    other: Operand,
    fn: (a: number, b: number) => number,
    da: (a: number, b: number) => number,
    db: (a: number, b: number) => number,
    dtype?: DType,
  ) {
    const a = this.raw;
    if (typeof other === "number") {
      // Round scalars just as a zero-dimensional tensor of the promoted type would.
      const type = this.isFloatingPoint() ? this.dtype : Number.isInteger(other) ? "int32" : "float32";
      const value = type === "float64" ? other : type === "int32" ? other | 0 : Math.fround(other);
      const resultType = dtype ?? type;
      const out = storage(resultType, a.length);
      if (fn === multiplyValues && resultType === "int32") {
        for (let i = 0; i < a.length; i++) out[i] = Math.imul(a[i], value);
      } else if (fn === multiplyValues) {
        for (let i = 0; i < a.length; i++) out[i] = a[i] * value;
      } else for (let i = 0; i < a.length; i++) out[i] = fn(a[i], value);
      if (!recording || !this.requiresGrad || dtype === "bool")
        return new Tensor(out, { dtype: resultType }, this.shape);
      return Tensor.fromBuffer(this.shape, resultType, out, [
        [
          this,
          da === unitDerivative
            ? passThrough
            : (g) => {
                if (fn === multiplyValues) {
                  for (let i = 0; i < a.length; i++) g[i] *= value;
                } else for (let i = 0; i < a.length; i++) g[i] *= da(a[i], value);
                return g;
              },
        ],
      ]);
    }
    const b = other.raw;
    const resultType = dtype ?? promote(this.dtype, other.dtype);
    const equal = same(this.shape, other.shape);
    const shape = equal ? this.shape : broadcast(this.shape, other.shape);
    const out = storage(resultType, equal ? a.length : numel(shape));
    const track = recording && (this.requiresGrad || other.requiresGrad) && dtype !== "bool";
    if (equal) {
      if (fn === addValues) {
        for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
      } else if (fn === multiplyValues && resultType === "int32") {
        for (let i = 0; i < a.length; i++) out[i] = Math.imul(a[i], b[i]);
      } else if (fn === multiplyValues) {
        for (let i = 0; i < a.length; i++) out[i] = a[i] * b[i];
      } else for (let i = 0; i < a.length; i++) out[i] = fn(a[i], b[i]);
      if (!track) return new Tensor(out, { dtype: resultType }, shape);
      const pull = (derivative: typeof da): Pullback =>
        derivative === unitDerivative
          ? passThrough
          : (g) => {
              const grad = new Float64Array(g.length);
              for (let i = 0; i < g.length; i++) grad[i] = g[i] * derivative(a[i], b[i]);
              return grad;
            };
      return Tensor.fromBuffer(shape, resultType, out, [
        [this, pull(da)],
        [other, pull(db)],
      ]);
    }
    const left = project(shape, this.shape),
      right = project(shape, other.shape);
    const apply = fn === multiplyValues && resultType === "int32" ? Math.imul : fn;
    for (let i = 0; i < out.length; i++) out[i] = apply(a[left(i)], b[right(i)]);
    if (!track) return new Tensor(out, { dtype: resultType }, shape);
    const pull = (isLeft: boolean, derivative: typeof da): Pullback => {
      const length = isLeft ? a.length : b.length;
      if (derivative === unitDerivative) {
        if (length === out.length) return passThrough;
        const index = isLeft ? left : right;
        return (g) => {
          const grad = new Float64Array(length);
          for (let i = 0; i < g.length; i++) grad[index(i)] += g[i];
          return grad;
        };
      }
      return (g) => {
        const grad = new Float64Array(length);
        for (let i = 0; i < g.length; i++) {
          const l = left(i),
            r = right(i);
          grad[isLeft ? l : r] += g[i] * derivative(a[l], b[r]);
        }
        return grad;
      };
    };
    return Tensor.fromBuffer(shape, resultType, out, [
      [this, pull(true, da)],
      [other, pull(false, db)],
    ]);
  }

  add(b: Operand) {
    // Dense and recurrent layers reuse a contiguous bias on every row.
    if (b instanceof Tensor && b.ndim === 1 && this.ndim > 1 && b.shape[0] === this.shape[this.ndim - 1]) {
      const input = this.raw,
        bias = b.raw,
        width = bias.length;
      const dtype = promote(this.dtype, b.dtype);
      const out = storage(dtype, input.length);
      for (let i = 0; i < input.length; i += width)
        for (let j = 0; j < width; j++) out[i + j] = input[i + j] + bias[j];
      return Tensor.fromBuffer(this.shape, dtype, out, [
        [this, passThrough],
        [
          b,
          (g) => {
            const grad = new Float64Array(width);
            for (let i = 0; i < g.length; i += width) for (let j = 0; j < width; j++) grad[j] += g[i + j];
            return grad;
          },
        ],
      ]);
    }
    return this.binary(b, addValues, unitDerivative, unitDerivative);
  }
  sub(b: Operand) {
    return this.binary(
      b,
      (x, y) => x - y,
      unitDerivative,
      () => -1,
    );
  }
  mul(b: Operand) {
    return this.binary(
      b,
      multiplyValues,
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
      (x, y) => {
        const square = y * y;
        // Keep the rounding used by fused normalization on the ordinary path.
        return Number.isFinite(square) && square >= 2 ** -1022 ? -x / square : -(x / y) / y;
      },
      dtype === "int32" ? "float32" : dtype,
    );
  }
  pow(b: Operand) {
    if (!this.isFloatingPoint() && (typeof b === "number" ? Number.isInteger(b) : !b.isFloatingPoint())) {
      if (typeof b === "number") {
        if (b < 0) throw new RangeError("Integer tensors require a non-negative scalar integer exponent");
        if (b > 2147483647) throw new RangeError("Exponent exceeds int32 range");
      }
      return this.binary(b, intPower, unitDerivative, unitDerivative);
    }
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
    return where(mask, selectionScalar(value, this.dtype), this);
  }
  neg() {
    return this.unary(
      (x) => -x,
      () => -1,
      this.dtype === "bool" ? "int32" : this.dtype,
    );
  }
  abs() {
    return this.unary(Math.abs, (x) => (x > 0 ? 1 : x < 0 ? -1 : 0), this.dtype);
  }
  square() {
    const dtype = this.dtype === "bool" ? "int32" : this.dtype;
    const input = this.raw;
    const out = storage(dtype, input.length);
    if (dtype === "int32") {
      for (let i = 0; i < input.length; i++) out[i] = Math.imul(input[i], input[i]);
    } else for (let i = 0; i < input.length; i++) out[i] = input[i] * input[i];
    return Tensor.fromBuffer(this.shape, dtype, out, [
      [
        this,
        (g) => {
          for (let i = 0; i < g.length; i++) g[i] *= 2 * input[i];
          return g;
        },
      ],
    ]);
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
  private maskedUnary(value: (x: number) => number, passes: (x: number) => boolean) {
    const input = this.raw;
    const out = storage(this.dtype, input.length);
    for (let i = 0; i < input.length; i++) out[i] = value(input[i]);
    return Tensor.fromBuffer(this.shape, this.dtype, out, [
      [
        this,
        (g) => {
          // A masked gradient is zero even if the upstream value is infinite or NaN.
          for (let i = 0; i < g.length; i++) if (!passes(input[i])) g[i] = 0;
          return g;
        },
      ],
    ]);
  }
  relu() {
    return this.maskedUnary((x) => (x < 0 ? 0 : x), (x) => !(x <= 0));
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
    if (this.dtype === "float32") {
      min = Math.fround(min);
      max = Math.fround(max);
    }
    return this.maskedUnary(
      (x) => Math.min(max, Math.max(min, x)),
      (x) => x > min && x < max,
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
    const out = storage(this.dtype, numel(shape));
    for (let i = 0; i < out.length; i++) out[i] = this.raw[index(i)];
    return Tensor.fromBuffer(shape, this.dtype, out, [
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
    const shape = order.map((i) => this.shape[i]);
    const first = order.findIndex((x, i) => x !== i);
    if (first < 0) return this.clone();
    if (
      order[first] === first + 1 &&
      order[first + 1] === first &&
      order.every((x, i) => i <= first + 1 || x === i)
    ) {
      const rows = this.shape[first],
        cols = this.shape[first + 1],
        inner = numel(this.shape.slice(first + 2));
      const out = storage(this.dtype, this.numel());
      swapAxes(this.raw, out, rows, cols, inner);
      return Tensor.fromBuffer(shape, this.dtype, out, [
        [
          this,
          (g) => {
            const grad = new Float64Array(g.length);
            swapAxes(g, grad, cols, rows, inner);
            return grad;
          },
        ],
      ]);
    }
    const layout = strides(this.shape);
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
    if (d === 0) return this.block(shape, base, numel(shape), numel(shape));
    const address = offset(shape, layout);
    return this.remap(shape, (j) => base + address(j));
  }
  // A contiguous block per row covers time-step selection and packed gate slices.
  private block(shape: Shape, base: number, width: number, stride: number) {
    const out = storage(this.dtype, numel(shape));
    for (let i = 0, src = base; i < out.length; i += width, src += stride) {
      if (width >= 64) out.set(this.raw.subarray(src, src + width), i);
      else for (let j = 0; j < width; j++) out[i + j] = this.raw[src + j];
    }
    return Tensor.fromBuffer(shape, this.dtype, out, [
      [
        this,
        (g, grad = new Float64Array(this.numel())) => {
          for (let i = 0, dest = base; i < g.length; i += width, dest += stride)
            for (let j = 0; j < width; j++) grad[dest + j] += g[i + j];
          return grad;
        },
      ],
    ]);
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
    if (step === 1) return this.block(shape, base, shape[d] * layout[d], n * layout[d]);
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
    if (d === 0 && inner > 1) {
      const out = storage(this.dtype, numel(shape));
      for (let i = 0; i < ids.length; i++) {
        const start = ids[i] * inner;
        out.set(this.raw.subarray(start, start + inner), i * inner);
      }
      return Tensor.fromBuffer(shape, this.dtype, out, [
        [
          this,
          (g, grad = new Float64Array(this.numel())) => {
            for (let i = 0; i < ids.length; i++) {
              const start = ids[i] * inner;
              for (let j = 0; j < inner; j++) grad[start + j] += g[i * inner + j];
            }
            return grad;
          },
        ],
      ]);
    }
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
    const layout = reduction(this.shape, dim, keepdim);
    const { axes, shape, count } = layout;
    const extreme = kind === "max" || kind === "min";
    if (extreme && !count) {
      throw new RangeError("Empty reduction dimension");
    }
    let dtype = this.dtype;
    if (kind === "mean" && !this.isFloatingPoint()) {
      dtype = "float32";
    } else if (kind === "sum" && dtype === "bool") {
      dtype = "int32";
    }
    const contiguous = axes.every((d) => d >= this.ndim - axes.length);
    if (!contiguous) {
      const { out, backward } = reduceBlocks(this.raw, this.shape, layout, kind);
      return Tensor.op(shape, dtype, out, [[this, backward]]);
    }
    if (extreme) {
      return rowExtrema(this, shape, count, kind === "max");
    }
    const input = this.raw;
    const out = storage(dtype, numel(shape));
    for (let row = 0; row < out.length; row++) {
      let sum = 0;
      for (let i = row * count, end = i + count; i < end; i++) {
        sum += input[i];
      }
      out[row] = kind === "mean" ? sum / count : sum;
    }
    return Tensor.fromBuffer(shape, dtype, out, [
      [
        this,
        (g) => {
          const grad = new Float64Array(input.length);
          for (let row = 0; row < g.length; row++) {
            grad.fill(kind === "mean" ? g[row] / count : g[row], row * count, (row + 1) * count);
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
    return this.moment("variance", dim, correction, keepdim);
  }
  std(dim?: number | Shape, correction = 1, keepdim = false) {
    return this.moment("std", dim, correction, keepdim);
  }
  private moment(
    kind: "variance" | "std",
    dim: number | Shape | undefined,
    correction: number,
    keepdim: boolean,
  ) {
    const layout = reduction(this.shape, dim, keepdim);
    const track = recording && this.requiresGrad;
    const { values, backward } = moments(this.raw, this.shape, layout, kind, correction, track);
    const dtype = this.dtype === "float64" ? "float64" : "float32";
    return Tensor.fromBuffer(layout.shape, dtype, values, [[this, backward]]);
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
  private normalize(
    dim: number,
    mode: "softmax" | "logSoftmax" | "logsumexp",
    keepdim = false,
    zeroMasked = false,
  ) {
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
    const probs =
      mode === "softmax"
        ? values
        : recording && this.requiresGrad
          ? new Float64Array(this.numel())
          : undefined;
    const rows = n || mode === "logsumexp" ? outer * inner : 0;
    const complements = mode === "logSoftmax" && probs ? new Float64Array(rows) : undefined;
    let blocked: Uint8Array | undefined;
    // Keep each normalization in double precision, including the shift for large logits.
    for (let row = 0; row < rows; row++) {
      const start = Math.floor(row / inner) * inner * n + (row % inner);
      let max = -Infinity,
        total = 0;
      for (let j = 0; j < n; j++) max = Math.max(max, this.raw[start + j * inner]);
      // A fully blocked attention row has zero probabilities and zero gradient.
      if (zeroMasked && max === -Infinity) {
        if (recording && this.requiresGrad) (blocked ??= new Uint8Array(rows))[row] = 1;
        continue;
      }
      let log = 0;
      if (mode === "softmax") {
        for (let j = 0; j < n; j++) {
          const i = start + j * inner;
          const exp = Math.exp(this.raw[i] - max);
          values[i] = exp;
          total += exp;
        }
      } else {
        const tail = expTail(this.raw, start, n, inner, max, probs);
        total = 1 + tail;
        log = Math.log1p(tail);
        if (complements) complements[row] = tail / total;
      }
      if (mode === "logsumexp") {
        values[row] = Number.isFinite(max) ? max + log : max;
        // exp(x - max) already has the right derivative for infinite reductions.
        if (!Number.isFinite(max)) continue;
      }
      for (let j = 0; j < n; j++) {
        const i = start + j * inner;
        if (probs) probs[i] /= total;
        if (mode === "logSoftmax") values[i] = this.raw[i] - max - log;
      }
    }
    return Tensor.op(shape, this.isFloatingPoint() ? this.dtype : "float32", values, [
      [
        this,
        (g) => {
          const grad = new Float64Array(this.numel());
          for (let row = 0; row < rows; row++) {
            const start = Math.floor(row / inner) * inner * n + (row % inner);
            if (blocked?.[row]) continue;
            let sum = 0;
            let peak = -1;
            if (mode !== "logsumexp")
              for (let j = 0; j < n; j++) {
                const i = start + j * inner;
                if (mode === "softmax") sum += probs![i] * g[i];
                else if (probs![i] > 0.5 && Number.isFinite(g[i])) peak = i;
                else sum += g[i];
              }
            // Separate the dominant class so neither 1 - p nor the sum of
            // the other upstream gradients is lost to cancellation.
            if (peak !== -1) {
              grad[peak] = complements![row] * g[peak] - probs![peak] * sum;
              sum += g[peak];
            }
            for (let j = 0; j < n; j++) {
              const i = start + j * inner;
              if (i === peak) continue;
              grad[i] =
                mode === "logsumexp"
                  ? probs![i] * g[row]
                  : mode === "softmax"
                    ? probs![i] * (g[i] - sum)
                    : g[i] - probs![i] * sum;
            }
          }
          return grad;
        },
      ],
    ]);
  }
  /** @internal */
  attentionSoftmax() {
    return this.normalize(-1, "softmax", false, true);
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
    return this.product(b, false);
  }

  /** @internal */
  matmulTransposed(b: Tensor) {
    return this.product(b, true);
  }

  private product(b: Tensor, transposed: boolean) {
    if (!this.ndim || !b.ndim) throw new RangeError("matmul expects vectors or matrices");
    const aVector = this.ndim === 1,
      bVector = b.ndim === 1;
    const m = aVector ? 1 : this.size(-2),
      k = this.size(-1),
      n = bVector ? 1 : b.size(transposed ? -2 : -1);
    if (transposed && bVector) throw new RangeError("Expected a matrix");
    if (k !== b.size(bVector || transposed ? -1 : -2)) throw new RangeError("matmul inner dimensions differ");
    const aBatch = this.shape.slice(0, -2),
      bBatch = b.shape.slice(0, -2);
    const batch = broadcast(aBatch, bBatch);
    const left = project(batch, aBatch),
      right = project(batch, bBatch);
    const shape = [...batch, ...(aVector ? [] : [m]), ...(bVector ? [] : [n])];
    const batches = numel(batch);
    // A shared right-hand matrix lets all left batches run as a single matrix.
    const rows = bBatch.length ? m : batches * m;
    const loops = bBatch.length ? batches : 1;
    const a = this.raw,
      w = b.raw;
    const dtype = promote(this.dtype, b.dtype);
    if (dtype === "int32") {
      const out = new Int32Array(numel(shape));
      if (k && out.length) {
        for (let t = 0; t < loops; t++) {
          multiplyInt32(a, left(t) * m * k, w, right(t) * k * n, out, t * rows * n, rows, n, k, transposed);
        }
      }
      return new Tensor(out, { dtype }, shape);
    }
    const compute = (mode: "out" | "left" | "right", g?: Float64Array) => {
      const out = new Float64Array(mode === "out" ? numel(shape) : mode === "left" ? a.length : w.length);
      if (!k || !rows || !n) return out;
      for (let t = 0; t < loops; t++) {
        const ai = left(t) * m * k,
          bi = right(t) * k * n,
          ci = t * rows * n;
        if (mode === "out") {
          if (transposed) multiplyRows(a, ai, w, bi, out, ci, rows, n, k);
          else multiply(a, ai, k, 1, w, bi, out, ci, rows, n, k);
        } else if (mode === "left") {
          if (transposed) multiply(g!, ci, n, 1, w, bi, out, ai, rows, k, n);
          else multiplyRows(g!, ci, w, bi, out, ai, rows, k, n);
        } else {
          if (transposed) multiply(g!, ci, 1, n, a, ai, out, bi, n, k, rows);
          else multiply(a, ai, 1, k, g!, ci, out, bi, k, n, rows);
        }
      }
      return out;
    };
    return Tensor.op(shape, dtype, compute("out"), [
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
function join(xs: readonly Tensor[], dim: number, stack: boolean) {
  if (!xs.length) throw new RangeError("Expected tensors to concatenate");
  const d = axis(dim, xs[0].ndim + Number(stack));
  const shape = [...xs[0].shape];
  if (stack) shape.splice(d, 0, xs.length);
  else shape[d] = 0;
  let dtype = xs[0].dtype;
  for (const x of xs) {
    if (stack) {
      if (!same(x.shape, xs[0].shape)) throw new RangeError("stack shape mismatch");
    } else {
      if (x.ndim !== shape.length || x.shape.some((n, i) => i !== d && n !== shape[i]))
        throw new RangeError("cat shape mismatch");
      shape[d] += x.shape[d];
    }
    if (x.dtype !== dtype) dtype = promote(dtype, x.dtype);
  }
  const inner = strides(shape)[d],
    stride = shape[d] * inner;
  const out = storage(dtype, numel(shape));
  let cursor = 0;
  const edges = xs.map((x): Edge => {
    const width = (stack ? 1 : x.shape[d]) * inner,
      start = cursor;
    cursor += width;
    if (x.numel() && width === x.numel()) out.set(x.raw, start);
    else
      for (let i = 0, dst = start; i < x.numel(); i += width, dst += stride)
        for (let j = 0; j < width; j++) out[dst + j] = x.raw[i + j];
    return [
      x,
      (g) => {
        if (width === x.numel()) return g.slice(start, start + width);
        const grad = new Float64Array(x.numel());
        for (let i = 0, src = start; i < grad.length; i += width, src += stride)
          for (let j = 0; j < width; j++) grad[i + j] = g[src + j];
        return grad;
      },
    ];
  });
  return Tensor.fromBuffer(shape, dtype, out, edges);
}
export function cat(xs: readonly Tensor[], dim = 0) {
  return join(xs, dim, false);
}
export function stack(xs: readonly Tensor[], dim = 0) {
  return join(xs, dim, true);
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

function selectionScalar(value: number, dtype: DType) {
  if (dtype === "int32" && !(value >= -2147483648 && value < 2147483648))
    throw new RangeError("Selection value exceeds int32 range");
  if (dtype === "float32" && Number.isFinite(value) && !Number.isFinite(Math.fround(value)))
    throw new RangeError("Selection value exceeds float32 range");
  return tensor(value, { dtype });
}

// A padding mask such as [batch, time, 1] picks a whole row at once.
// Stop where the mask varies or a non-scalar operand would need to repeat.
function selectionWidth(shape: Shape, mask: Shape, a: Tensor, b: Tensor) {
  let width = 1;
  for (let d = 1; d <= shape.length; d++) {
    const size = shape[shape.length - d];
    if ((mask[mask.length - d] ?? 1) !== 1 ||
        (a.numel() !== 1 && a.shape[a.ndim - d] !== size) ||
        (b.numel() !== 1 && b.shape[b.ndim - d] !== size)) {
      break;
    }
    width *= size;
  }
  return width;
}

export function where(condition: Tensor, input: Operand, other: Operand): Tensor {
  if (condition.dtype !== "bool") throw new TypeError("Expected a boolean condition");
  const asTensor = (a: Operand, b: Operand) => {
    if (a instanceof Tensor) return a;
    if (b instanceof Tensor && b.isFloatingPoint()) return selectionScalar(a, b.dtype);
    return selectionScalar(a, b instanceof Tensor && Number.isInteger(a) ? "int32" : "float32");
  };
  const a = asTensor(input, other),
    b = asTensor(other, input);
  const shape = broadcast(broadcast(a.shape, b.shape), condition.shape);
  const select = project(shape, condition.shape);
  const left = project(shape, a.shape),
    right = project(shape, b.shape);
  const dtype = a.dtype === b.dtype ? a.dtype : promote(a.dtype, b.dtype);
  const out = storage(dtype, numel(shape));
  const track = recording && (a.requiresGrad || b.requiresGrad);
  const mask = track ? condition.data : condition.raw;
  const width = selectionWidth(shape, condition.shape, a, b);
  if (width === 1) {
    for (let i = 0; i < out.length; i++) {
      out[i] = mask[select(i)] ? a.raw[left(i)] : b.raw[right(i)];
    }
  } else {
    for (let i = 0; i < out.length; i += width) {
      const yes = mask[select(i)];
      const source = yes ? a.raw : b.raw;
      if (source.length === 1) {
        out.fill(source[0], i, i + width);
      } else {
        const start = yes ? left(i) : right(i);
        for (let j = 0; j < width; j++) {
          out[i + j] = source[start + j];
        }
      }
    }
  }
  if (!track) {
    return new Tensor(out, { dtype }, shape);
  }
  function branch(x: Tensor, index: typeof left, yes: boolean): Edge {
    return [
      x,
      (g) => {
        const grad = new Float64Array(x.numel());
        const step = x.numel() === 1 ? 0 : 1;
        for (let i = 0; i < g.length; i += width) {
          if (!!mask[select(i)] !== yes) {
            continue;
          }
          const start = index(i);
          for (let j = 0; j < width; j++) {
            grad[start + j * step] += g[i + j];
          }
        }
        return grad;
      },
    ];
  }
  return Tensor.fromBuffer(shape, dtype, out, [
    branch(a, left, true),
    branch(b, right, false),
  ]);
}
