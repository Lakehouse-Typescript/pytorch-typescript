import test from "node:test";
import assert from "node:assert/strict";
import { torch, nn, tensor } from "pytorch-typescript";

test("functional tensor API agrees with method calls", () => {
  const x = tensor(
    [
      [1, 2],
      [3, 4],
    ],
    { requiresGrad: true },
  );
  for (const [op, ...args] of [
    ["add", 2],
    ["sub", 2],
    ["mul", 2],
    ["div", 2],
    ["pow", 2],
    ["exp"],
    ["log"],
    ["sqrt"],
    ["abs"],
    ["sin"],
    ["cos"],
    ["square"],
    ["sum", 0],
    ["mean", -1],
    ["variance", [0, 1], 0, true],
    ["std", -1],
    ["amax", 0],
    ["amin", 1],
    ["argmax", 0],
    ["logsumexp", 0],
    ["reshape", [4, 1]],
    ["flatten"],
    ["transpose", 0, 1],
    ["permute", [1, 0]],
    ["squeeze"],
    ["unsqueeze", -1],
    ["indexSelect", 0, tensor([0, 0])],
    ["relu"],
    ["sigmoid"],
    ["tanh"],
    ["softmax", 0],
    ["logSoftmax", 1],
  ]) {
    const actual = torch[op](x, ...args);
    const expected = x[op](...args);
    assert.equal(actual.requiresGrad, expected.requiresGrad, op);
    assert.ok(torch.allclose(actual, expected, 0, 0), op);
  }
});

test("layer and functional activations agree on inputs and derivatives", () => {
  for (const [name, fn] of [
    ["Identity", (x) => x],
    ["Sigmoid", (x) => x.sigmoid()],
    ["SiLU", nn.functional.silu],
    ["ReLU", (x) => x.relu()],
    ["GELU", (x) => x.gelu()],
    ["Softmax", (x) => x.softmax()],
    ["LogSoftmax", (x) => x.logSoftmax()],
  ]) {
    const x = tensor([[-3, 0, 2]], { requiresGrad: true }),
      y = x.detach().requiresGrad_();
    const output = new nn[name]().forward(x),
      other = fn(y);
    assert.ok(torch.allclose(output, other));
    output.sum().backward();
    other.sum().backward();
    assert.ok(torch.allclose(x.grad, y.grad));
  }
  const z = tensor([-2, 0, 2], { requiresGrad: true });
  z.clamp(-1, 1).sum().backward();
  assert.deepEqual(z.grad.toArray(), [0, 1, 0]);
  assert.equal(z.std().item(), 2);
});

test("loss modules and weighted spatial targets", () => {
  const x = tensor([1, 3]),
    y = tensor([2, 1]);
  assert.equal(new nn.MSELoss().forward(x, y).item(), 2.5);
  assert.equal(new nn.L1Loss("sum").forward(x, y).item(), 3);
  assert.ok(
    torch.allclose(new nn.BCEWithLogitsLoss().forward(tensor([0]), tensor([1])), tensor(Math.log(2))),
  );
  const input = torch.zeros([1, 2, 3]);
  const labels = tensor([[0, 1, -100]], { dtype: "int32" });
  const weight = tensor([2, 3]);
  const loss = new nn.CrossEntropyLoss({ weight, labelSmoothing: 0.2, reduction: "none" });
  assert.ok(torch.allclose(loss.forward(input, labels), tensor([[2.1 * Math.log(2), 2.9 * Math.log(2), 0]])));
  assert.throws(() => nn.functional.l1Loss(x, y, "median"));
  assert.throws(() => nn.functional.layerNorm(x, [1, 2]));
});

test("custom modules discover nested parameters and preserve batch norm buffers", () => {
  class Model extends nn.Module {
    norm = new nn.BatchNorm2d(2);
    flat = new nn.Flatten();
    forward(x) {
      return this.flat.forward(this.norm.forward(x));
    }
  }
  const model = new Model();
  const y = model.forward(torch.arange(16).reshape(2, 2, 2, 2));
  assert.deepEqual(y.shape, [2, 8]);
  assert.equal(model.stateDict()["norm.num_batches_tracked"].item(), 1);
  y.sum().backward();
  model.zeroGrad();
  assert.ok(model.parameters().every((p) => !p.grad));
  assert.throws(() => model.norm.forward(torch.zeros([2, 2])));
  model.loop = model;
  assert.throws(() => model.parameters(), /Cyclic/);
});

test("invalid optimizer, dataset and layer settings fail early", () => {
  assert.throws(() => new torch.optim.SGD([]));
  assert.throws(() => new torch.optim.Adam([tensor(1)], { lr: -1 }));
  assert.throws(() => new torch.data.TensorDataset(torch.ones([2]), torch.zeros([1])));
  const dataset = new torch.data.TensorDataset(torch.arange(2), torch.arange(4).reshape(2, 2));
  assert.deepEqual(
    dataset.get(1).map((x) => x.toArray()),
    [1, [2, 3]],
  );
  assert.throws(() => new nn.Linear(0, 1));
  assert.throws(() => new nn.Conv2d(2, 2, 0));
  assert.throws(() => new nn.MaxPool2d(2, { padding: 3 }).forward(torch.ones([1, 4, 4])));
});

test("comparisons, global argmax and factory dtypes", () => {
  const x = tensor(
    [
      [1, 5],
      [5, 2],
    ],
    { dtype: "float64" },
  );
  assert.deepEqual(x.lt(2).toArray(), [
    [1, 0],
    [0, 0],
  ]);
  assert.deepEqual(x.le(2).toArray(), [
    [1, 0],
    [0, 1],
  ]);
  assert.deepEqual(x.ge(5).toArray(), [
    [0, 1],
    [1, 0],
  ]);
  assert.deepEqual(x.argmax(undefined, true).toArray(), [[1]]);
  assert.equal(x.argmax().item(), 1);
  const ones = torch.onesLike(x);
  assert.equal(ones.dtype, "float64");
  assert.deepEqual(torch.matmul(x, ones).toArray(), [
    [6, 6],
    [7, 7],
  ]);
  assert.throws(() => torch.zeros([1], { dtype: "invalid" }), /dtype/);
});

test("custom attention fields and registered buffers use independent names", () => {
  class Attention extends nn.MultiheadAttention {
    scale = new nn.Parameter(tensor(1));
    offset = this.registerBuffer("offset", tensor(2));
    duplicate() {
      this.registerBuffer("offset", tensor(3));
    }
  }
  const module = new Attention(4, 2);
  const state = module.stateDict();
  assert.equal(state.offset.item(), 2);
  assert.equal(state.scale.item(), 1);
  assert.throws(() => module.duplicate(), /buffer/);
  assert.throws(() => module.forward(torch.zeros([1, 1, 2])), /embedDim/);
});

test("per-head masks agree with shared masks, including pre-norm encoders", () => {
  torch.manualSeed(94);
  const layer = new nn.TransformerEncoderLayer(4, 2, {
    dimFeedforward: 8,
    batchFirst: true,
    normFirst: true,
    activation: "geluTanh",
  }).eval();
  const x = torch.randn([2, 3, 4]);
  const mask = tensor([
    [false, true, true],
    [false, false, true],
    [false, false, false],
  ]);
  const shared = layer.forward(x, mask);
  const perHead = layer.forward(x, mask.expand([4, 3, 3]));
  assert.ok(torch.allclose(shared, perHead));
  const changed = torch.cat([x.slice(1, 0, 1), torch.randn([2, 2, 4])], 1);
  assert.ok(torch.allclose(shared.select(1, 0), layer.forward(changed, mask).select(1, 0)));
});
