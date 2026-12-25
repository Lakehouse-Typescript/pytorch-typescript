import test from "node:test";
import assert from "node:assert/strict";
import { torch, tensor, zeros } from "pytorch-typescript";

test("topk on inner axes scatters gradients to selected positions", () => {
  const x = tensor(
    [
      [1, 5, 3],
      [2, 4, 9],
      [7, 6, 2],
    ],
    { requiresGrad: true },
  );
  const { values, indices } = torch.topk(x, 2, 0);
  assert.deepEqual(values.toArray(), [
    [7, 6, 9],
    [2, 5, 3],
  ]);
  assert.deepEqual(indices.toArray(), [
    [2, 2, 1],
    [1, 0, 0],
  ]);
  assert.equal(indices.dtype, "int32");
  assert.equal(indices.requiresGrad, false);
  indices.copy_(zeros(indices.shape));
  values.backward(
    tensor([
      [1, 2, 3],
      [4, 5, 6],
    ]),
  );
  assert.deepEqual(x.grad.toArray(), [
    [0, 5, 6],
    [4, 0, 3],
    [1, 2, 0],
  ]);
});

test("stable ordering of ties, infinities and NaN", () => {
  const x = tensor([2, NaN, 1, NaN, 2, Infinity, -Infinity], { dtype: "float64" });
  assert.deepEqual(torch.argsort(x).toArray(), [6, 2, 0, 4, 5, 1, 3]);
  const sorted = torch.sort(x, -1, true);
  assert.deepEqual(sorted.indices.toArray(), [1, 3, 5, 0, 4, 2, 6]);
  assert.equal(sorted.values.dtype, "float64");
  assert.deepEqual(x.topk(4).indices.toArray(), [1, 3, 5, 0]);
  assert.deepEqual(x.topk(3, -1, false).indices.toArray(), [6, 2, 0]);
  assert.equal(x.argmax().item(), 1);
  assert.equal(x.argmin().item(), 1);
});

test("bounded selection matches full sorting on seeded multidimensional inputs", () => {
  torch.manualSeed(584);
  const a = torch.randn([3, 17, 4]).mul(3).to("int32");
  for (const dim of [0, 1, -1])
    for (const largest of [true, false]) {
      const ranked = a.sort(dim, largest);
      for (let k = 0; k <= a.size(dim); k++) {
        const expected = ranked.indices.slice(dim, 0, k);
        assert.deepEqual(a.topk(k, dim, largest).indices.data, expected.data);
        const unordered = a.topk(k, dim, largest, false);
        assert.deepEqual(unordered.indices.sort(dim).values.data, expected.sort(dim).values.data);
        assert.deepEqual(unordered.values.data, a.gather(dim, unordered.indices).data);
      }
    }
});

test("min and max choose first ties by axis and divide global gradients between ties", () => {
  const a = tensor(
    [
      [2, 2, 0],
      [1, 0, 0],
    ],
    { requiresGrad: true },
  );
  assert.deepEqual(torch.argmin(a, 1, true).toArray(), [[2], [1]]);
  assert.deepEqual(torch.min(a, -1, true).values.toArray(), [[0], [0]]);
  assert.deepEqual(torch.max(a, 1).indices.toArray(), [0, 0]);
  assert.equal(torch.min(a).item(), 0);
  assert.equal(torch.max(a).item(), 2);
  a.max(-1).values.sum().add(a.min(-1).values.sum()).backward();
  assert.deepEqual(a.grad.toArray(), [
    [1, 0, 1],
    [1, 1, 0],
  ]);
  a.zeroGrad();
  a.max().backward();
  assert.deepEqual(a.grad.toArray(), [
    [0.5, 0.5, 0],
    [0, 0, 0],
  ]);
});

test("scalar, zero and invalid selections", () => {
  const x = tensor(3, { requiresGrad: true });
  assert.equal(x.topk(0).values.item(), 3);
  assert.equal(x.min(-1).indices.item(), 0);
  x.sort().values.backward();
  assert.equal(x.grad.item(), 1);
  const a = zeros([2, 0, 5], { requiresGrad: true });
  assert.deepEqual(a.sort(1).values.shape, [2, 0, 5]);
  a.topk(0, 1).values.sum().backward();
  assert.deepEqual(a.grad.shape, a.shape);
  for (const k of [-1, 0.5, 6]) assert.throws(() => a.topk(k), /Invalid k/);
  assert.throws(() => a.sort(3), /Dimension/);
  assert.throws(() => a.min(1), /Empty/);
});
