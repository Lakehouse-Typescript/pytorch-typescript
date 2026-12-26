import assert from "node:assert/strict";
import test from "node:test";
import { nn, torch } from "pytorch-typescript";

function composed(layer, x) {
  const shape = x.shape.map((s, i) => (i === 1 ? s : 1));
  const axes = x.shape.map((_, i) => i).filter((i) => i !== 1);
  const { eps, momentum } = layer.options;
  let mean = layer.runningMean.reshape(shape);
  let variance = layer.runningVar.reshape(shape);
  if (layer.training) {
    mean = x.mean(axes, true);
    variance = x.sub(mean).square().mean(axes, true);
    const n = x.numel() / layer.numFeatures;
    torch.noGrad(() => {
      layer.runningMean.copy_(layer.runningMean.mul(1 - momentum).add(mean.flatten().mul(momentum)));
      layer.runningVar.copy_(
        layer.runningVar.mul(1 - momentum).add(variance.flatten().mul((momentum * n) / (n - 1))),
      );
    });
  }
  return x
    .sub(mean)
    .div(variance.add(eps).sqrt())
    .mul(layer.weight.reshape(shape))
    .add(layer.bias.reshape(shape));
}

test("BatchNorm matches composed outputs, residual gradients and running statistics exactly", () => {
  torch.manualSeed(3081);
  for (const dtype of ["float32", "float64"])
    for (const shape of [
      [7, 5],
      [3, 1, 7],
      [1, 4, 9],
      [3, 5, 2, 7],
      [2, 4, 1, 1],
    ]) {
      const Layer = shape.length === 4 ? nn.BatchNorm2d : nn.BatchNorm1d;
      const options = { dtype, eps: 0.00037, momentum: 0.23 };
      const layer = new Layer(shape[1], options);
      const ref = new Layer(shape[1], options);
      layer.weight.copy_(torch.randn([shape[1]], { dtype }));
      layer.bias.copy_(torch.randn([shape[1]], { dtype }));
      ref.loadStateDict(layer.stateDict());
      let batches = 0;
      for (const [training, record] of [
        [true, true],
        [true, false],
        [false, true],
        [false, false],
      ]) {
        layer.train(training);
        ref.train(training);
        if (training) batches++;
        const x = torch.randn(shape, { dtype, requiresGrad: true });
        const other = x.detach().requiresGrad_();
        const run = (f) => (record ? f() : torch.noGrad(f));
        const actual = run(() => layer.forward(x));
        const expected = run(() => composed(ref, other));
        assert.equal(actual.requiresGrad, record);
        assert.deepEqual(actual.shape, shape);
        assert.deepEqual(actual.data, expected.data);
        assert.deepEqual(layer.runningMean.data, ref.runningMean.data);
        assert.deepEqual(layer.runningVar.data, ref.runningVar.data);
        assert.equal(layer.numBatchesTracked.item(), batches);
        if (!record) continue;
        const seed = torch.randn(shape, { dtype });
        x.add(actual).backward(seed);
        other.add(expected).backward(seed);
        assert.deepEqual(x.grad.data, other.grad.data);
        assert.deepEqual(layer.weight.grad.data, ref.weight.grad.data);
        assert.deepEqual(layer.bias.grad.data, ref.bias.grad.data);
      }
    }
});

test("BatchNorm snapshots frozen inputs and evaluation statistics across later forwards", () => {
  const layer = new nn.BatchNorm1d(2, { eps: 0, momentum: 1 }).eval();
  const x = torch.tensor([
    [1, 2],
    [3, 6],
  ]);
  const y = layer.forward(x);
  x.copy_(torch.ones(x.shape));
  layer.train().forward(
    torch.tensor([
      [3, 9],
      [6, 15],
    ]),
  );
  y.sum().backward();
  assert.deepEqual(layer.weight.grad.toArray(), [4, 8]);
  assert.deepEqual(layer.bias.grad.toArray(), [2, 2]);
  layer.zeroGrad();
  const input = x.requiresGrad_();
  const loss = layer.forward(input).sum();
  input.copy_(torch.zeros(input.shape));
  assert.throws(() => loss.backward(), /changed after forward/);
  assert.equal(layer.weight.grad, null);
  assert.equal(layer.bias.grad, null);
});

test("BatchNorm keeps mixed dtype promotion and skips empty batches", () => {
  const layer = new nn.BatchNorm2d(3, { dtype: "float64" });
  const empty = torch.zeros([0, 3, 4, 5], { requiresGrad: true });
  layer.forward(empty).sum().backward();
  assert.deepEqual(empty.grad.shape, empty.shape);
  assert.equal(layer.numBatchesTracked.item(), 0);
  const x = torch.randn([2, 3, 2, 2], { requiresGrad: true });
  const y = layer.forward(x);
  assert.equal(y.dtype, "float64");
  y.sum().backward();
  assert.equal(x.grad.dtype, "float32");
  assert.equal(layer.weight.grad.dtype, "float64");
});
