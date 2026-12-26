export type Shape = readonly number[];

export function numel(shape: Shape): number {
  let size = 1;
  for (const n of shape) {
    if (!Number.isSafeInteger(n) || n < 0) throw new RangeError(`Invalid shape [${shape}]`);
    size *= n;
    if (!Number.isSafeInteger(size)) throw new RangeError("Tensor size exceeds the safe integer range");
  }
  return size;
}

export function axis(dim: number, rank: number) {
  if (!Number.isInteger(dim) || dim < -rank || dim >= rank) {
    throw new RangeError(`Dimension ${dim} outside rank ${rank}`);
  }
  return dim < 0 ? dim + rank : dim;
}

// Normalize dimensions once so all reductions agree on scalars, negative
// axes, empty dimension lists and the layout of their result.
export function reduction(input: Shape, dim: number | Shape | undefined, keepdim: boolean) {
  const dims = typeof dim === "number" ? [dim] : dim;
  const axes = dims?.length
    ? dims.map((d) => axis(d, Math.max(1, input.length))).sort((a, b) => a - b)
    : input.map((_, i) => i);
  if (new Set(axes).size !== axes.length) throw new RangeError("Repeated reduction dimension");
  if (!input.length) axes.length = 0;
  const reduced = input.map((s, i) => (axes.includes(i) ? 1 : s));
  const shape = keepdim ? reduced : reduced.filter((_, i) => !axes.includes(i));
  const count = numel(axes.map((i) => input[i]));
  return { axes, reduced, shape, count };
}
export type ReductionLayout = ReturnType<typeof reduction>;

export function same(a: Shape, b: Shape) {
  return a.length === b.length && a.every((n, i) => n === b[i]);
}

export function strides(shape: Shape): number[] {
  const result = new Array<number>(shape.length);
  let stride = 1;
  for (let d = shape.length - 1; d >= 0; d--) {
    result[d] = stride;
    stride *= shape[d];
  }
  return result;
}

export function broadcast(a: Shape, b: Shape): number[] {
  const rank = Math.max(a.length, b.length);
  return Array.from({ length: rank }, (_, i) => {
    const x = a[i + a.length - rank] ?? 1,
      y = b[i + b.length - rank] ?? 1;
    if (x !== y && x !== 1 && y !== 1) throw new RangeError(`Cannot broadcast [${a}] with [${b}]`);
    return x === 1 ? y : x;
  });
}

// A zero stride reuses one value across an expanded dimension.
export function offset(shape: Shape, layout: Shape): (index: number) => number {
  const shift = shape.length - layout.length;
  return (index) => {
    let result = 0;
    for (let d = shape.length - 1; d >= shift; d--) {
      result += (index % shape[d]) * layout[d - shift];
      index = Math.floor(index / shape[d]);
    }
    return result;
  };
}

const identity = (i: number) => i;
const scalar = () => 0;

export function project(out: Shape, input: Shape) {
  if (same(out, input)) return identity;
  // Biases, channel scales and reductions commonly project to a single
  // contiguous run of dimensions. Collapse that run into a flat index.
  let first = 0,
    last = input.length - 1;
  while (first <= last && input[first] === 1) first++;
  if (first > last) return scalar;
  while (input[last] === 1) last--;
  const shift = out.length - input.length;
  let width = 1;
  for (let d = first; d <= last; d++) {
    if (input[d] !== out[d + shift]) {
      width = -1;
      break;
    }
    width *= input[d];
  }
  if (width > 0) {
    const inner = numel(out.slice(shift + last + 1));
    if (inner === 1) return (i: number) => i % width;
    if (first + shift === 0) return (i: number) => Math.floor(i / inner);
    return (i: number) => Math.floor(i / inner) % width;
  }
  const layout = strides(input).map((s, d) => (input[d] === 1 ? 0 : s));
  return offset(out, layout);
}

export function inferred(shape: Shape, size: number) {
  const result = [...shape];
  const dim = result.indexOf(-1);
  if (dim >= 0) {
    result[dim] = 1;
    const known = numel(result);
    if (known === 0) throw new RangeError("Cannot infer dimension from a zero product");
    result[dim] = size / known;
  }
  if (numel(result) !== size) throw new RangeError(`Cannot reshape ${size} values to [${shape}]`);
  return result;
}
