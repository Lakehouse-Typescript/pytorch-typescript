import assert from "node:assert/strict";
import test from "node:test";
import { nn, torch } from "pytorch-typescript";

const { crossEntropy } = nn.functional;

function close(actual, expected, dtype) {
  const tolerance = dtype === "float32" ? 2e-7 : 1e-12;
  assert.ok(Math.abs(actual - expected) <= tolerance * Math.abs(expected), `${actual} vs ${expected}`);
}

test("confident predictions retain loss and gradient for hard, weighted and probability targets", () => {
  const a = Math.exp(-40), b = Math.exp(-41);
  for (const dtype of ["float32", "float64"]) {
    const id = torch.tensor(1, { dtype: "int32" });
    const weight = torch.tensor([3, 2, 1], { dtype });
    const probs = torch.tensor([0, 1, 0], { dtype, requiresGrad: true });
    for (const [target, options, scale] of [
      [id, {}, 1],
      [id, { weight, reduction: "sum" }, 2],
      [probs, { reduction: "none" }, 1],
    ]) {
      const x = torch.tensor([0, 40, -1], { dtype, requiresGrad: true });
      const loss = crossEntropy(x, target, options);
      close(loss.item(), scale * Math.log1p(a + b), dtype);
      assert.equal(torch.noGrad(() => crossEntropy(x, target, options)).item(), loss.item());
      loss.backward();
      close(x.grad.data[0], scale * a, dtype);
      close(x.grad.data[1], -scale * (a + b), dtype);
      close(x.grad.data[2], scale * b, dtype);
    }
    close(probs.grad.data[1], Math.log1p(a + b), dtype);
  }
});

test("wide class rows preserve the sum of small probabilities in either class order", () => {
  const n = 4096;
  const tail = (n - 1) * Math.exp(-40);
  for (const peak of [0, n - 1]) {
    const logits = new Float64Array(n).fill(-40);
    logits[peak] = 0;
    const x = torch.tensor(logits, { requiresGrad: true });
    const loss = crossEntropy(x, torch.tensor(peak));
    close(loss.item(), Math.log1p(tail), "float64");
    loss.backward();
    close(x.grad.data[peak], -tail / (1 + tail), "float64");
  }
});

test("softmax preserves dominant gradients and ignores a common upstream offset", () => {
  for (const dtype of ["float32", "float64"]) {
    const x = torch.tensor([[40, 0, 0], [0, 40, 40]], { dtype, requiresGrad: true });
    const seed = torch.tensor([[2, 0, 3], [-1, 1e18, 3]], { dtype });
    x.softmax(0).backward(seed);
    const t = Math.exp(-40);
    const large = t * seed.get(1, 1);
    for (const [i, expected] of [3 * t, -large, 0, -3 * t, large, 0].entries()) {
      close(x.grad.data[i], expected, dtype);
    }
  }
});

test("softmax handles cancelling, constant and nonfinite upstream values", () => {
  function gradient(logits, seed) {
    const x = torch.tensor(logits, { dtype: "float64", requiresGrad: true });
    x.softmax().backward(torch.tensor(seed, { dtype: "float64" }));
    return x.grad.toArray();
  }
  const g = gradient([Math.log(4), 0, 0], [1e18, -4e18, 1]);
  close(g[2], 5 / 36, "float64");
  assert.deepEqual(gradient([0.04, 0], [Number.MAX_VALUE, Number.MAX_VALUE]), [0, 0]);
  assert.deepEqual(gradient([40, 0], [Infinity, 0]), [NaN, -Infinity]);
});

test("logSoftmax keeps tiny upstream terms along a strided class dimension", () => {
  const x = torch.tensor([[40, 0], [0, 40]], { dtype: "float64", requiresGrad: true });
  const t = Math.exp(-40);
  const y = x.logSoftmax(0);
  close(y.data[0], -Math.log1p(t), "float64");
  close(y.data[3], -Math.log1p(t), "float64");
  y.backward(torch.tensor([[2, t], [3 * t, -1]], { dtype: "float64" }));
  for (const [i, expected] of [-t, 2 * t, t, -2 * t].entries()) close(x.grad.data[i], expected, "float64");
});

test("a zero tail still trains wrong predictions and skips ignored labels", () => {
  const x = torch.tensor([[0, -1000], [-1000, 0], [0, -1000]], { requiresGrad: true });
  const loss = crossEntropy(x, torch.tensor([0, 0, -100]));
  assert.equal(loss.item(), 500);
  loss.backward();
  assert.deepEqual(x.grad.toArray(), [[0, 0], [-0.5, 0.5], [0, 0]]);
});

test("log reductions keep ties, small tails and undefined rows distinct", () => {
  const x = torch.tensor([[0, -40], [1, 1], [-Infinity, -Infinity], [Infinity, 0], [0, NaN]], {
    dtype: "float64", requiresGrad: true,
  });
  const sums = x.logsumexp(1).toArray();
  close(sums[0], Math.log1p(Math.exp(-40)), "float64");
  assert.deepEqual(sums.slice(1), [1 + Math.log(2), -Infinity, Infinity, NaN]);
  const labels = torch.tensor([0, 0, -100, -100, -100]);
  const loss = crossEntropy(x, labels, { reduction: "none" });
  assert.deepEqual(loss.toArray(), [sums[0], Math.log(2), 0, 0, 0]);
  loss.sum().backward();
  assert.deepEqual(x.grad.toArray().slice(1), [[-0.5, 0.5], [NaN, NaN], [NaN, NaN], [NaN, NaN]]);
  for (const row of x.logSoftmax(1).toArray().slice(2)) assert.deepEqual(row, [NaN, NaN]);
});
