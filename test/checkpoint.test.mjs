import test from "node:test";
import assert from "node:assert/strict";
import { loadSafeTensors as load, saveSafeTensors as save, tensor, zeros } from "pytorch-typescript";

function file(json, size = 0) {
  const header = new TextEncoder().encode(json);
  const bytes = new Uint8Array(8 + header.length + size);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(header.length), true);
  bytes.set(header, 8);
  return bytes;
}

test("SafeTensors handles offsets, scalar and empty tensors, Unicode and reserved JS names", () => {
  const state = {
    "layer.λ": tensor([Infinity, -Infinity, NaN], { dtype: "float64" }),
    empty: zeros([2, 0, 4]),
    ["__proto__"]: tensor([-7], { dtype: "int32" }),
    flag: tensor(true),
    number: tensor(42),
  };
  const bytes = save(state);
  const container = new Uint8Array(3 + bytes.length);
  container.set(bytes, 3);
  const decoded = load(container.subarray(3));
  for (const [name, x] of Object.entries(state)) {
    assert.deepEqual(decoded[name].shape, x.shape);
    assert.deepEqual(decoded[name].data, x.data);
    assert.equal(decoded[name].dtype, x.dtype);
  }
  assert.deepEqual(load(bytes.buffer).number.item(), 42);
  assert.throws(() => save({ __metadata__: tensor(3) }));
});

test("malformed headers, invalid dtypes, overlapping and incomplete payloads fail before loading", () => {
  const entry = (a, b) => ({ shape: [1], dtype: "F32", data_offsets: [a, b] });
  for (const invalid of [
    new Uint8Array(9),
    new Uint8Array(16).fill(255),
    file("null"),
    file("{} ", 1),
    file('{"a":{},"a":{}}'),
    file('{"__metadata__":{"x":1}}'),
    file(JSON.stringify({ x: entry(0, 4) }), 3),
    file(JSON.stringify({ x: entry(1, 5) }), 5),
    file(JSON.stringify({ x: entry(0, 4), y: entry(0, 4) }), 8),
    file(JSON.stringify({ x: { ...entry(0, 4), shape: [-1] } }), 4),
    file(JSON.stringify({ x: { ...entry(0, 4), dtype: "BAD" } }), 4),
    file(JSON.stringify({ x: { ...entry(0, 4), shape: [2] } }), 4),
  ])
    assert.throws(() => load(invalid));
});

test("half precision and checked int64 conversions", () => {
  const bytes = file(
    '{"x":{"shape":[4],"dtype":"F16","data_offsets":[0,8]},"y":{"shape":[],"dtype":"I64","data_offsets":[8,16]}}',
    16,
  );
  const view = new DataView(bytes.buffer, bytes.length - 16);
  [1, 0x3c00, 0xc000, 0x7c00].forEach((bits, i) => view.setUint16(2 * i, bits, true));
  view.setBigInt64(8, -8n, true);
  assert.deepEqual(load(bytes).x.toArray(), [2 ** -24, 1, -2, Infinity]);
  assert.equal(load(bytes).y.item(), -8);
  view.setBigInt64(8, 2n ** 40n, true);
  assert.throws(() => load(bytes), /int32/);
});

test("big-endian conversion reverses individual words inside a subarray", async () => {
  const { convertByteOrder } = await import("../dist/safetensors.js");
  const bytes = Uint8Array.of(99, 0x3f, 0x80, 0, 0, 0xc0, 0, 0, 0, 88);
  const words = bytes.subarray(1, 9);
  const original = bytes.slice();
  convertByteOrder(words, 4, false);
  const view = new DataView(bytes.buffer, 1);
  assert.equal(view.getFloat32(0, true), 1);
  assert.equal(view.getFloat32(4, true), -2);
  convertByteOrder(words, 4, false);
  assert.deepEqual(bytes, original);
  assert.throws(() => convertByteOrder(words, 3, false));
});
