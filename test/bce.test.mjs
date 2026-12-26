import assert from "node:assert/strict";
import test from "node:test";
import { nn, torch } from "pytorch-typescript";

const bce = nn.functional.binaryCrossEntropyWithLogits;
const grad = { dtype: "float64", requiresGrad: true };

test("BCE keeps small losses and gradients for confident predictions of either class", () => {
  for (const dtype of ["float32", "float64"]) {
    const x = torch.tensor([-15, 15, -40, 40, -1000, 1000], { dtype, requiresGrad: true });
    const labels = torch.tensor([0, 1, 0, 1, 1, 0], { dtype: "int32" });
    const loss = new nn.BCEWithLogitsLoss("none").forward(x, labels);
    assert.equal(loss.dtype, dtype);
    const a = Math.log1p(Math.exp(-15)), b = Math.log1p(Math.exp(-40));
    const expected = torch.tensor([a, a, b, b, 1000, 1000], { dtype });
    assert.ok(torch.allclose(loss, expected, 1e-12, 0));
    loss.sum().backward();
    const p = 1 / (1 + Math.exp(15)), q = 1 / (1 + Math.exp(40));
    const slopes = torch.tensor([p, -p, q, -q, -1, 1], { dtype });
    assert.ok(torch.allclose(x.grad, slopes, 1e-12, 0));
  }
});

test("BCE with soft labels differentiates both inputs for all reductions", () => {
  for (const reduction of ["none", "sum", "mean"]) {
    const x = torch.tensor([[-2, 0], [1, 3]], grad);
    const y = torch.tensor([[0.25, 0.5], [0.75, 0.1]], grad);
    const loss = bce(x, y, reduction);
    const p = x.sigmoid();
    const rows = y.mul(p.log()).add(y.neg().add(1).mul(p.neg().add(1).log())).neg();
    const expected = reduction === "none" ? rows : rows[reduction]();
    assert.ok(torch.allclose(loss, expected, 1e-12, 1e-15));
    const inference = torch.noGrad(() => bce(x, y, reduction));
    assert.equal(inference.requiresGrad, false);
    assert.deepEqual(inference.data, loss.data);
    const seed = torch.tensor(reduction === "none" ? [[2, -3], [0, 4]] : -2, { dtype: "float64" });
    loss.backward(seed);
    const scale = reduction === "mean" ? seed.div(x.numel()) : seed;
    assert.ok(torch.allclose(x.grad, p.sub(y).mul(scale), 1e-12, 1e-15));
    assert.ok(torch.allclose(y.grad, x.neg().mul(scale), 1e-12, 1e-15));
  }
});

test("BCE allows label reuse and accumulates repeated and shared gradients", () => {
  const x = torch.tensor([0, 0], grad);
  const labels = torch.tensor([0, 1]);
  const loss = bce(x, labels, "sum").add(x.sum());
  labels.copy_(torch.ones([2]));
  loss.backward();
  loss.backward();
  assert.deepEqual(x.grad.toArray(), [3, 1]);
  x.copy_(labels);
  assert.throws(() => loss.backward(), /changed/);

  const shared = torch.tensor([0.25, 0.75], grad);
  bce(shared, shared, "sum").backward();
  assert.ok(torch.allclose(shared.grad, shared.sigmoid().sub(shared.mul(2)), 1e-12, 1e-15));
  const target = torch.tensor(0.25, grad);
  const mixed = bce(torch.tensor(2), target);
  assert.equal(mixed.dtype, "float64");
  mixed.backward();
  assert.equal(target.grad.item(), -2);
  target.copy_(torch.tensor(1));
  assert.throws(() => mixed.backward(), /changed/);
});

test("BCE preserves nonfinite results of the original expression", () => {
  const x = torch.tensor([-Infinity, -Infinity, Infinity, Infinity, NaN], grad);
  const y = torch.tensor([0, 1, 0, 1, 0]);
  const loss = bce(x, y, "none");
  assert.deepEqual(loss.toArray(), [NaN, NaN, Infinity, NaN, NaN]);
  loss.sum().backward();
  assert.deepEqual(x.grad.toArray(), [0, -1, 1, 0, NaN]);
});

test("BCE preserves empty shapes, reductions and input checks", () => {
  const x = torch.zeros([0, 3], grad);
  const target = torch.zeros(x.shape);
  assert.deepEqual(bce(x, target, "none").shape, [0, 3]);
  assert.equal(bce(x, target, "sum").item(), 0);
  const mean = bce(x, target);
  assert.ok(Number.isNaN(mean.item()));
  mean.backward();
  assert.deepEqual(x.grad.shape, [0, 3]);
  assert.throws(() => bce(x, torch.zeros([3])), /shape mismatch/);
  assert.throws(() => bce(x, target, "bad"), /Unknown reduction/);
});
