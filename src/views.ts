import { numel, offset, strides, type Shape } from "./shape.js";
import { zeros, type DType, type Storage, type TensorOptions } from "./tensor.js";

type ViewData = Storage | Int8Array | Int16Array | Uint16Array | Uint32Array;
type ViewDType = DType | "int8" | "int16" | "uint8" | "uint16" | "uint32";

/** A CPU array view. Offsets and strides count elements of the supplied typed array. */
export interface TensorView {
  readonly data: ViewData;
  readonly shape: Shape;
  readonly strides?: Shape;
  readonly offset?: number;
  readonly dtype?: ViewDType;
}

function sourceType(data: ViewData): ViewDType {
  if (data instanceof Float32Array) return "float32";
  if (data instanceof Float64Array) return "float64";
  if (data instanceof Int32Array) return "int32";
  if (data instanceof Uint32Array) return "uint32";
  if (data instanceof Int16Array) return "int16";
  if (data instanceof Uint16Array) return "uint16";
  if (data instanceof Int8Array) return "int8";
  if (data instanceof Uint8Array) return "uint8";
  throw new TypeError("Expected a numeric typed array");
}

function tensorType(dtype: ViewDType): DType {
  if (dtype === "float32" || dtype === "float64" || dtype === "bool") return dtype;
  return dtype === "uint32" ? "float64" : "int32";
}

function validate(shape: Shape, layout: Shape, start: number, length: number) {
  if (!Array.isArray(layout) || layout.length !== shape.length)
    throw new RangeError("Strides must match the view rank");
  if (!Number.isSafeInteger(start) || start < 0 || start > length)
    throw new RangeError("View offset exceeds its storage");
  const size = numel(shape);
  let low = start,
    high = start,
    step = 1,
    packed = true;
  for (let i = shape.length - 1; i >= 0; --i) {
    const stride = layout[i];
    if (!Number.isSafeInteger(stride)) throw new RangeError("Expected integer strides");
    if (!size) continue;
    const extent = (shape[i] - 1) * stride;
    low += Math.min(0, extent);
    high += Math.max(0, extent);
    if (shape[i] > 1 && stride !== step) packed = false;
    step *= shape[i];
  }
  if (size && (low < 0 || high >= length)) throw new RangeError("View exceeds its storage");
  return packed;
}

/** Copy a strided numeric view in logical order into an independent leaf tensor. */
export function fromView(view: TensorView, options: TensorOptions = {}) {
  const { data, shape, strides: layout, offset: start = 0 } = view;
  const type = sourceType(data);
  const source = view.dtype ?? type;
  if (source !== type && !(source === "bool" && type === "uint8"))
    throw new TypeError("View dtype differs from its typed storage");
  const dtype = options.dtype ?? tensorType(source);
  if (!Array.isArray(shape)) throw new TypeError("Expected a shape array");
  const steps = layout === undefined ? strides(shape) : layout;
  const packed = validate(shape, steps, start, data.length);
  const result = zeros(shape, { ...options, dtype });
  const out = result.raw;
  if (!out.length) return result;
  const binary = source === "bool" || dtype === "bool";
  if (packed && !binary) {
    out.set(data.subarray(start, start + out.length));
    return result;
  }

  // Compute each outer address once, then walk the last axis directly.
  const rank = shape.length;
  const width = shape[rank - 1] ?? 1;
  const step = steps[rank - 1] ?? 1;
  const rowOffset = rank > 2 ? offset(shape.slice(0, -1), steps.slice(0, -1)) : undefined;
  const rowStride = rank === 2 ? steps[0] : 0;
  let k = 0;
  const rows = out.length / width;
  for (let row = 0; row < rows; row++) {
    let address = start + (rowOffset ? rowOffset(row) : row * rowStride);
    if (binary) {
      for (let column = 0; column < width; column++, address += step) out[k++] = +(data[address] !== 0);
    } else {
      for (let column = 0; column < width; column++, address += step) out[k++] = data[address];
    }
  }
  return result;
}
