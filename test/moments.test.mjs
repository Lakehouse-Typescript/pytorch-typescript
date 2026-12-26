import assert from "node:assert/strict";
import test from "node:test";
import { torch } from "pytorch-typescript";

const grad = { dtype: "float64", requiresGrad: true };

test("constant slices have zero standard deviation gradient, including in a shared graph", () => {
  for (const dtype of ["float32", "float64"]) {
    const x = torch.tensor([[0.1, 1], [0.1, 4], [0.1, 7]], { dtype, requiresGrad: true });
    const y = x.std(0).retainGrad();
    assert.deepEqual(y.toArray(), [0, 3]);
    y.mul(torch.tensor([7, -2], { dtype })).sum().add(x.sum()).backward();
    assert.deepEqual(y.grad.toArray(), [7, -2]);
    assert.deepEqual(x.grad.toArray(), [[1, 2], [1, 1], [1, 0]]);
    y.backward(torch.tensor([1, 2], { dtype }));
    assert.deepEqual(x.grad.toArray(), [[1, 1], [1, 1], [1, 1]]);
  }
});

test("a midpoint between adjacent floats is preserved until the final rounding", () => {
  for (const [dtype, start, gap] of [["float32", 1e8, 8], ["float64", 2 ** 53, 2]]) {
    const x = torch.tensor([start, start + gap], { dtype, requiresGrad: true });
    const variance = x.variance(undefined, 0);
    assert.equal(variance.dtype, dtype);
    assert.equal(variance.item(), gap ** 2 / 4);
    variance.backward();
    assert.deepEqual(x.grad.toArray(), [-gap / 2, gap / 2]);
    x.zeroGrad();
    const std = x.std(-1, 0);
    assert.equal(std.item(), gap / 2);
    std.backward();
    assert.deepEqual(x.grad.toArray(), [-0.5, 0.5]);
  }
});

test("std remains finite when squaring would overflow or underflow", () => {
  for (const [dtype, magnitude] of [
    ["float32", 1e-25], ["float32", 1e25], ["float64", 1e-200], ["float64", 1e308],
  ]) {
    const x = torch.tensor([-magnitude, magnitude], { dtype, requiresGrad: true });
    const y = x.std(0, 0);
    assert.equal(y.item(), x.data[1]);
    y.backward();
    assert.deepEqual(x.grad.toArray(), [-0.5, 0.5]);
  }
  const x = torch.tensor([1e19, -1e19, 1e19, -1e19]);
  assert.equal(x.variance(0, 0).item(), Math.fround(x.data[0] ** 2));
  for (const magnitude of [Number.MIN_VALUE, Number.MAX_VALUE]) {
    const y = torch.tensor([-magnitude, magnitude], grad);
    y.std().backward();
    assert.ok(torch.allclose(y.grad, torch.tensor([-Math.SQRT1_2, Math.SQRT1_2], grad), 1e-14, 0));
  }
});

test("multi-axis moments match finite differences with correction and keepdim", () => {
  const data = Float64Array.from({ length: 24 }, (_, i) => Math.cos(i) * (1 + i % 3));
  const seed = torch.tensor([[[2], [-1], [3]]], grad);
  for (const op of ["variance", "std"]) {
    const reduce = (x) => x.reshape(2, 3, 4)[op]([-1, 0], 0.5, true);
    const x = torch.tensor(data, grad);
    const y = reduce(x);
    assert.deepEqual(y.shape, [1, 3, 1]);
    y.backward(seed);
    const sample = (i, h) => {
      const values = data.slice();
      values[i] += h;
      return reduce(torch.tensor(values)).mul(seed).sum().item();
    };
    const expected = data.map((_, i) => (sample(i, 1e-5) - sample(i, -1e-5)) / 2e-5);
    assert.ok(torch.allclose(x.grad, torch.tensor(expected), 1e-8, 1e-9));
    assert.equal(torch.noGrad(() => reduce(x)).requiresGrad, false);
    x.copy_(x.detach());
    assert.throws(() => y.backward(seed), /changed/);
  }
});

test("undefined moments stay distinct from constant, scalar and empty slices", () => {
  for (const op of ["variance", "std"]) {
    const scalar = torch.tensor(4, grad);
    const y = scalar[op](-1, 0, true);
    assert.deepEqual(y.shape, []);
    assert.equal(y.item(), 0);
    y.backward();
    assert.equal(scalar.grad.item(), 0);
    assert.ok(Number.isNaN(scalar[op]().item()));
    assert.equal(torch.tensor([1, 3])[op](0, 2).item(), Infinity);
    const empty = torch.zeros([2, 0], grad);
    assert.deepEqual(empty[op](1).toArray(), [NaN, NaN]);
    assert.deepEqual(empty[op](0).shape, [0]);
    empty[op]().backward();
    assert.deepEqual(empty.grad.shape, [2, 0]);
    const x = torch.tensor([[Infinity, 1], [2, NaN], [2, 2]], grad);
    assert.deepEqual(x[op](1).toArray(), [NaN, NaN, 0]);
    assert.throws(() => x[op]([1, -1]), /Repeated/);
    assert.throws(() => x[op](2), /outside rank/);
  }
});
