import { same } from "./shape.js";

export type DType = "float32" | "float64" | "int32" | "bool";

export type Storage = Float32Array | Float64Array | Int32Array | Uint8Array;

export type TensorData = number | boolean | Storage | readonly TensorData[];

// Rounding a large floating-point power can discard even its lowest 32 bits.
export function intPower(base: number, exponent: number) {
  if (exponent < 0) return base === 1 ? 1 : base === -1 ? (exponent & 1 ? -1 : 1) : 0;
  let result = 1;
  while (exponent > 0) {
    if (exponent & 1) result = Math.imul(result, base);
    exponent >>>= 1;
    base = Math.imul(base, base);
  }
  return result;
}

export function storage(dtype: DType, size: number): Storage {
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

export function unpack(data: TensorData, values: number[]): number[] {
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

export function booleanData(data: TensorData): boolean {
  return typeof data === "boolean" || (Array.isArray(data) && data.length > 0 && data.every(booleanData));
}

export function promote(a: DType, b: DType): DType {
  if (a === "float64" || b === "float64") return "float64";
  if (a === "float32" || b === "float32") return "float32";
  return "int32";
}

// Exchange adjacent axes, preserving the contiguous suffix of each cell.
export function swapAxes(src: Storage, dst: Storage, rows: number, cols: number, inner: number) {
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
