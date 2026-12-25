import { zeros, type DType } from "./tensor.js";
import { numel } from "./shape.js";
import type { StateDict } from "./module.js";

const formats = { float32: "F32", float64: "F64", int32: "I32", bool: "BOOL" } as const;
const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const limit = 100_000_000;

/** @internal Convert between native and SafeTensors byte order in either direction. */
export function convertByteOrder(bytes: Uint8Array, width: number, nativeLittleEndian = littleEndian) {
  if (nativeLittleEndian || width === 1) return;
  if (![2, 4, 8].includes(width) || bytes.length % width) throw new RangeError("Invalid element width");
  for (let i = 0; i < bytes.length; i += width) bytes.subarray(i, i + width).reverse();
}

export function saveSafeTensors(state: StateDict): Uint8Array {
  const header: Record<string, unknown> = Object.create(null);
  let size = 0;
  const entries = Object.entries(state);
  for (const [name, x] of entries) {
    if (name === "__metadata__") throw new Error("Reserved tensor name");
    const end = size + x.raw.byteLength;
    header[name] = { dtype: formats[x.dtype], shape: x.shape, data_offsets: [size, end] };
    size = end;
  }
  const json = new TextEncoder().encode(JSON.stringify(header));
  const n = Math.ceil(json.length / 8) * 8;
  if (n > limit) throw new Error("SafeTensors header too large");
  const out = new Uint8Array(8 + n + size);
  new DataView(out.buffer).setBigUint64(0, BigInt(n), true);
  out.set(json, 8);
  out.fill(32, 8 + json.length, 8 + n);
  let offset = 8 + n;
  for (const [, x] of entries) {
    const bytes = new Uint8Array(x.raw.buffer, x.raw.byteOffset, x.raw.byteLength);
    out.set(bytes, offset);
    convertByteOrder(out.subarray(offset, offset + bytes.length), x.raw.BYTES_PER_ELEMENT);
    offset += bytes.length;
  }
  return out;
}

function parseHeader(json: string) {
  if (!json.startsWith("{")) throw new Error("Invalid SafeTensors header");
  const header = JSON.parse(json);
  // JSON.parse keeps only the last duplicate. Inspect object keys before using offsets.
  const stack: Set<string>[] = [];
  for (const [token] of json.matchAll(/"(?:[^"\\]|\\.)*"\s*:?|[{}]/g)) {
    if (token === "{") stack.push(new Set());
    else if (token === "}") stack.pop();
    else if (token.endsWith(":")) {
      const key = JSON.parse(token.slice(0, -1));
      const keys = stack.at(-1)!;
      if (keys.has(key)) throw new Error("Duplicate SafeTensors header key");
      keys.add(key);
    }
  }
  return header as Record<string, { shape: number[]; dtype: string; data_offsets: number[] }>;
}

function half(bits: number) {
  const sign = bits & 32768 ? -1 : 1,
    exponent = (bits >>> 10) & 31,
    fraction = bits & 1023;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  return sign * (1024 + fraction) * 2 ** (exponent - 25);
}

const types = new Map<string, [DType, number]>([
  ["F64", ["float64", 8]],
  ["F32", ["float32", 4]],
  ["I32", ["int32", 4]],
  ["BOOL", ["bool", 1]],
  ["I64", ["int32", 8]],
  ["F16", ["float32", 2]],
  ["BF16", ["float32", 2]],
]);

export function loadSafeTensors(input: Uint8Array | ArrayBuffer): StateDict {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.length < 10) throw new Error("Truncated SafeTensors file");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  const n = Number(view.getBigUint64(0, true));
  if (n > limit || 8 + n > bytes.length) throw new Error("Invalid SafeTensors header length");
  const header = parseHeader(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(8, 8 + n)));
  const state: StateDict = Object.create(null);
  const records = [];
  for (const [key, entry] of Object.entries(header)) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry))
      throw new Error("Invalid SafeTensors record");
    if (key === "__metadata__") {
      if (Object.values(entry).some((x) => typeof x !== "string")) throw new Error("Invalid metadata");
      continue;
    }
    const { shape, dtype, data_offsets: offsets } = entry;
    const format = types.get(dtype);
    if (
      !format ||
      !Array.isArray(shape) ||
      !Array.isArray(offsets) ||
      offsets.length !== 2 ||
      !offsets.every(Number.isSafeInteger) ||
      offsets[1] - offsets[0] !== numel(shape) * format[1]
    ) {
      throw new Error(`Invalid or unsupported SafeTensors entry ${key} (${dtype})`);
    }
    records.push({ key, shape, dtype, format, start: offsets[0], end: offsets[1] });
  }
  records.sort((a, b) => a.start - b.start || a.end - b.end);
  let cursor = 0;
  for (const { start, end } of records) {
    if (start !== cursor || end > bytes.length - 8 - n) throw new Error("Invalid SafeTensors offsets");
    cursor = end;
  }
  if (cursor !== bytes.length - 8 - n) throw new Error("Unexpected SafeTensors data length");
  const scratch = new DataView(new ArrayBuffer(4));
  for (const { key, shape, dtype, format, start, end } of records) {
    const x = (state[key] = zeros(shape, { dtype: format[0] }));
    const base = 8 + n + start;
    if (dtype === "F16" || dtype === "BF16") {
      for (let i = 0; i < x.numel(); i++) {
        const bits = view.getUint16(base + 2 * i, true);
        scratch.setUint16(0, bits);
        x.raw[i] = dtype === "F16" ? half(bits) : scratch.getFloat32(0);
      }
    } else if (dtype === "I64") {
      for (let i = 0; i < x.numel(); i++) {
        const value = view.getBigInt64(base + 8 * i, true);
        if (BigInt.asIntN(32, value) !== value) throw new RangeError("Integer exceeds int32 range");
        x.raw[i] = Number(value);
      }
    } else {
      const out = new Uint8Array(x.raw.buffer);
      out.set(bytes.subarray(base, 8 + n + end));
      convertByteOrder(out, format[1]);
      if (dtype === "BOOL" && out.some((v) => v > 1)) throw new Error("Invalid boolean value");
    }
  }
  return state;
}
