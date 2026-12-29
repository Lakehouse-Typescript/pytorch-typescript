import test from "node:test";
import assert from "node:assert/strict";
import { fromView, torch } from "pytorch-typescript";

test("packed view snapshots the selected subarray as an independent leaf", () => {
  const data = Float64Array.of(101, -1, 1, 2, 3, 4, -2, 102).subarray(1, 7);
  const shape = [2, 2];
  const x = torch.fromView({ data, shape, offset: 1 }, { requiresGrad: true });
  assert.equal(x.isLeaf, true);
  assert.equal(x.dtype, "float64");
  const loss = x.square().sum();
  data.fill(99);
  shape[0] = 99;
  loss.backward();
  assert.deepEqual(x.toArray(), [[1, 2], [3, 4]]);
  assert.deepEqual(x.grad.toArray(), [[2, 4], [6, 8]]);
  assert.deepEqual(fromView(x).toArray(), x.toArray());
  assert.equal(fromView(x).requiresGrad, false);
});

test("matrix imports respect transpose, stepped slices, negative strides and broadcasts", () => {
  const data = Float32Array.of(1, 2, 3, 4, 5, 6);
  const transpose = fromView({ data, shape: [3, 2], strides: [1, 3] });
  assert.equal(transpose.dtype, "float32");
  assert.deepEqual(transpose.toArray(), [[1, 4], [2, 5], [3, 6]]);
  const slice = fromView({ data, shape: [2, 2], strides: [-3, 2], offset: 3 });
  assert.deepEqual(slice.toArray(), [[4, 6], [1, 3]]);
  const broadcast = fromView({ data, shape: [2, 3], strides: [0, -1], offset: 4 });
  assert.deepEqual(broadcast.toArray(), [[5, 4, 3], [5, 4, 3]]);
  data.fill(0);
  assert.deepEqual(slice.toArray(), [[4, 6], [1, 3]]);
});

test("arbitrary rank views map each logical coordinate to a source element", () => {
  const data = Float64Array.from({ length: 36 }, (_, i) => i);
  const result = fromView({ data, shape: [2, 1, 3, 2], strides: [-18, 95, 1, 6], offset: 19 });
  assert.deepEqual(result.toArray(), [
    [[[19, 25], [20, 26], [21, 27]]],
    [[[1, 7], [2, 8], [3, 9]]],
  ]);
  assert.deepEqual(fromView({ data, shape: [3], offset: 5, strides: [-2] }).toArray(), [5, 3, 1]);
  assert.equal(fromView({ data, shape: [], offset: 2 }).item(), 2);
  const empty = fromView({ data, shape: [9, 0, 4], offset: 36, strides: [-999, 9, 1] });
  assert.equal(empty.numel(), 0);
  assert.deepEqual(empty.shape, [9, 0, 4]);
});

test("dtype inference preserves integer ranges and NumPy boolean semantics", () => {
  for (const Type of [Uint8Array, Int8Array, Int16Array, Uint16Array, Int32Array]) {
    const input = { data: Type.of(2, 3), shape: [2] };
    assert.equal(fromView(input).dtype, "int32");
    assert.deepEqual(fromView(input).toArray(), [2, 3]);
    assert.throws(() => fromView(input, { requiresGrad: true }), /floating/);
    assert.equal(fromView(input, { dtype: "float32", requiresGrad: true }).requiresGrad, true);
  }
  const uint = fromView({ data: Uint32Array.of(0xffffffff), shape: [] });
  assert.equal(uint.dtype, "float64");
  assert.equal(uint.item(), 4294967295);
  const input = { data: Uint8Array.of(0, 1, 2), dtype: "bool", shape: [3] };
  assert.equal(fromView(input).dtype, "bool");
  assert.deepEqual(fromView(input, { dtype: "float32" }).toArray(), [0, 1, 1]);
  assert.deepEqual(fromView({ data: Float32Array.of(-1, 0, 1), shape: [3] }, { dtype: "bool" }).toArray(), [1, 0, 1]);
  assert.equal(fromView({ data: Float64Array.of(-4), shape: [] }, { dtype: "bool" }).item(), 1);
});

test("malformed views fail before any data is copied", () => {
  const data = Float32Array.of(1, 2, 3);
  const input = { data, shape: [3] };
  for (const invalid of [
    { shape: [4] }, { shape: [], offset: 3 }, { shape: [0], offset: 4 },
    { shape: [-1] }, { shape: [Number.MAX_SAFE_INTEGER, 2] },
    { strides: [-1] }, { strides: [0.5] }, { strides: [] }, { strides: [1, 2] },
    { strides: [Number.MAX_SAFE_INTEGER] }, { offset: -1 }, { offset: 1.5 }, { offset: 1 },
  ]) assert.throws(() => fromView({ ...input, ...invalid }), RangeError);
  for (const wrong of [new DataView(data.buffer), [1, 2, 3], new BigInt64Array(3)])
    assert.throws(() => fromView({ data: wrong, shape: [3] }), /numeric typed array/);
  assert.throws(() => fromView({ data }), /shape/);
  assert.throws(() => fromView({ ...input, dtype: "float64" }), /dtype/);
});
