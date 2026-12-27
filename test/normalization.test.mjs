import assert from "node:assert/strict";
import test from "node:test";
import { nn, torch } from "pytorch-typescript";

const { layerNorm, scaledDotProductAttention } = nn.functional;

function close(actual, expected, dtype) {
  const tolerance = dtype === "float32" ? 2e-6 : 1e-12;
  assert.ok(Math.abs(actual - expected) <= tolerance * Math.abs(expected), `${actual} vs ${expected}`);
}

test("softmax differentiates the dominant probability on strided rows", () => {
  for (const dtype of ["float32", "float64"]) {
    const x = torch.tensor([[40, 0], [0, 40]], { dtype, requiresGrad: true });
    const y = x.softmax(0).retainGrad();
    const seed = torch.tensor([[2, -4], [1, -1]], { dtype });
    y.backward(seed);
    const t = Math.exp(-40);
    for (const [i, want] of [t, -3 * t, -t, 3 * t].entries()) close(x.grad.data[i], want, dtype);
    assert.deepEqual(y.grad.data, seed.data);
    x.zeroGrad();
    y.backward(seed.add(1000));
    for (const [i, want] of [t, -3 * t, -t, 3 * t].entries()) close(x.grad.data[i], want, dtype);
  }
});

test("wide softmax rows keep small terms in either order and cancel a constant seed", () => {
  const n = 4096;
  const tail = (n - 1) * Math.exp(-40);
  for (const peak of [0, n - 1]) {
    const logits = new Float64Array(n).fill(-40);
    logits[peak] = 0;
    const x = torch.tensor(logits, { requiresGrad: true });
    const y = x.softmax();
    assert.equal(y.data[peak], 1 / (1 + tail));
    y.select(0, peak).backward();
    close(x.grad.data[peak], tail / (1 + tail) ** 2, "float64");
    x.zeroGrad();
    y.sum().backward();
    assert.ok(x.grad.data.every((v) => v === 0));
  }
});

test("softmax resolves small gradients in a wide, nearly uniform row", () => {
  const logits = new Float64Array(4096);
  logits[0] = 1;
  const x = torch.tensor(logits, { requiresGrad: true });
  x.softmax().select(0, 0).backward();
  const small = -Math.E / (Math.E + logits.length - 1) ** 2;
  close(x.grad.data[1], small, "float64");
  close(x.grad.data[0], -(logits.length - 1) * small, "float64");
});

test("softmax handles opposite finite extremes and undefined rows", () => {
  const x = torch.tensor([[0, 0], [-Infinity, -Infinity], [NaN, 1]], { dtype: "float64", requiresGrad: true });
  const m = Number.MAX_VALUE;
  x.softmax().backward(torch.tensor([[m, -m], [1, 1], [1, 1]], { dtype: "float64" }));
  assert.deepEqual(x.grad.toArray(), [[m / 2, -m / 2], [NaN, NaN], [NaN, NaN]]);
});

test("cached, causal and masked attention preserve small score gradients", () => {
  for (const dtype of ["float32", "float64"]) {
    const opts = { dtype, requiresGrad: true };
    const q = torch.tensor([[1], [1]], opts);
    const k = torch.tensor([[40], [0]], opts);
    const v = torch.tensor([[1e20], [0]], opts);
    const t = v.data[0] * Math.exp(-40);
    for (const options of [
      {}, { isCausal: true }, { attnMask: torch.tensor([true, true]) },
      { attnMask: torch.tensor([[false, false], [true, true]]) },
    ]) {
      for (const x of [q, k, v]) x.zeroGrad();
      const out = scaledDotProductAttention(q, k, v, options);
      out.select(0, 1).backward();
      close(q.grad.data[1], 40 * t, dtype);
      close(k.grad.data[0], t, dtype);
      close(k.grad.data[1], -t, dtype);
      close(v.grad.data[1], Math.exp(-40), dtype);
    }
  }
});

test("LayerNorm preserves the midpoint between adjacent values and cancels a constant seed", () => {
  for (const [dtype, start, gap] of [["float32", 1e8, 8], ["float64", 2 ** 53, 2]]) {
    const x = torch.tensor([[start, start + gap]], { dtype, requiresGrad: true });
    const y = layerNorm(x, [2]);
    const value = gap / 2 / Math.hypot(gap / 2, Math.sqrt(1e-5));
    close(y.data[0], -value, dtype);
    close(y.data[1], value, dtype);
    y.sum().backward();
    assert.deepEqual(x.grad.toArray(), [[0, 0]]);
  }
});

test("LayerNorm keeps gradients in input units for extreme spreads", () => {
  for (const [dtype, magnitude] of [
    ["float32", 1e30], ["float32", 1e-30], ["float64", 1e250], ["float64", 1e-250],
  ]) {
    const x = torch.tensor([-magnitude, 0, magnitude], { dtype, requiresGrad: true });
    const y = layerNorm(x, [3], undefined, undefined, 0);
    const seed = torch.tensor([1, -2, 1], { dtype });
    y.backward(seed);
    const factor = Math.sqrt(1.5);
    close(y.data[0], -factor, dtype);
    close(y.data[2], factor, dtype);
    for (const [i, v] of seed.data.entries()) close(x.grad.data[i], v * factor / x.data[2], dtype);
  }
});

test("a constant LayerNorm seed leaves the residual gradient untouched", () => {
  const x = torch.arange(257).to("float64").requiresGrad_();
  x.add(layerNorm(x, [257])).sum().backward();
  assert.ok(x.grad.data.every((v) => v === 1));
});
