import test from "node:test";
import assert from "node:assert/strict";
import { torch, nn, data, optim, tensor, zeros, ones } from "pytorch-typescript";
const F = nn.functional;
const close = (a, b) => assert.ok(torch.allclose(a, tensor(b), 1e-5, 1e-6), String(a.toArray()));

test("shared module parameters, buffers and strict restore", () => {
  const layer = new nn.Linear(2, 2);
  const model = new nn.Sequential(layer, new nn.Dropout(), layer);
  assert.deepEqual(
    model.namedParameters().map(([name]) => name),
    ["0.weight", "0.bias"],
  );
  assert.equal(model.eval().layers[1].training, false);
  assert.equal(model.train().layers[1].training, true);
  const state = model.stateDict();
  const before = layer.weight.data;
  state["0.weight"] = ones([2, 2]);
  state["2.bias"] = ones([3]);
  assert.throws(() => model.loadStateDict(state), /Shape/);
  assert.deepEqual(layer.weight.data, before);
  assert.throws(() => model.loadStateDict({}), /Missing/);
  const { missingKeys, unexpectedKeys } = model.loadStateDict({ extra: tensor(1) }, false);
  assert.equal(missingKeys.length, 4);
  assert.deepEqual(unexpectedKeys, ["extra"]);
  model.requiresGrad_(false);
  assert.equal(model.forward(ones([2])).requiresGrad, false);
});

test("dropout, normal and shuffled batches are reproducible", () => {
  const dataset = new data.TensorDataset(torch.arange(11), torch.arange(11).mul(2));
  const loader = new data.DataLoader(dataset, { batchSize: 4, shuffle: true });
  function sample() {
    torch.manualSeed(45);
    const batches = Array.from(loader);
    assert.equal(batches.length, 3);
    for (const [x, y] of batches) assert.ok(torch.allclose(x.mul(2), y));
    assert.equal(batches[2][0].size(0), 3);
    return [batches.map(([x]) => x.toArray()), F.dropout(ones([10])).toArray(), torch.randn([5]).toArray()];
  }
  assert.deepEqual(sample(), sample());
  assert.equal(new data.DataLoader(dataset, { batchSize: 4, dropLast: true }).length, 2);
  assert.throws(() => new data.DataLoader(dataset, { batchSize: 0 }));
  assert.throws(() => F.dropout(ones([2]), 1.1));
  close(new nn.Dropout(1).eval().forward(ones([2])), [1, 1]);
});

test("batch norm uses unbiased running variance during evaluation", () => {
  const bn = new nn.BatchNorm1d(2, { momentum: 1, eps: 0 });
  const x = tensor(
    [
      [1, 2],
      [3, 6],
    ],
    { requiresGrad: true },
  );
  const y = bn.forward(x);
  close(y, [
    [-1, -1],
    [1, 1],
  ]);
  y.sum().backward();
  close(x.grad, [
    [0, 0],
    [0, 0],
  ]);
  close(bn.bias.grad, [2, 2]);
  close(bn.runningVar, [2, 8]);
  close(bn.runningMean, [2, 4]);
  assert.equal(bn.stateDict().num_batches_tracked.item(), 1);
  const copy = new nn.BatchNorm1d(2, { eps: 0 }).eval();
  copy.loadStateDict(bn.stateDict());
  close(copy.forward(x), [
    [-Math.SQRT1_2, -Math.SQRT1_2],
    [Math.SQRT1_2, Math.SQRT1_2],
  ]);
  assert.throws(() => bn.forward(ones([1, 2])));
});

test("padded embeddings and fully masked attention rows", () => {
  const emb = new nn.Embedding(3, 2, { paddingIdx: 0 });
  const input = tensor([0, 1, 1, 2]);
  emb.forward(input).sum().backward();
  close(emb.weight.grad, [
    [0, 0],
    [2, 2],
    [1, 1],
  ]);
  const q = ones([1, 2, 2], { requiresGrad: true });
  const v = tensor(
    [
      [
        [2, 3],
        [8, 9],
      ],
    ],
    { requiresGrad: true },
  );
  const mask = tensor(
    [
      [0, 0],
      [1, 0],
    ],
    { dtype: "bool" },
  );
  const y = F.scaledDotProductAttention(q, q, v, { attnMask: mask });
  close(y, [
    [
      [0, 0],
      [2, 3],
    ],
  ]);
  y.sum().backward();
  close(v.grad, [
    [
      [1, 1],
      [0, 0],
    ],
  ]);
  close(q.grad, [
    [
      [0, 0],
      [0, 0],
    ],
  ]);
});

test("convolution, spatial pooling and overlapping gradients", () => {
  const conv = new nn.Conv2d(1, 1, 2, { bias: false });
  conv.weight.copy_(ones([1, 1, 2, 2]));
  const input = torch.arange(1, 10).reshape(1, 1, 3, 3).detach().requiresGrad_();
  const out = conv.forward(input);
  close(out, [
    [
      [
        [12, 16],
        [24, 28],
      ],
    ],
  ]);
  new nn.AvgPool2d(2).forward(out).sum().backward();
  close(input.grad, [
    [
      [
        [0.25, 0.5, 0.25],
        [0.5, 1, 0.5],
        [0.25, 0.5, 0.25],
      ],
    ],
  ]);
  close(conv.weight.grad, [
    [
      [
        [3, 4],
        [6, 7],
      ],
    ],
  ]);
  const max = new nn.MaxPool2d(2, { stride: 1 });
  const a = tensor(
    [
      [
        [1, 5, 5],
        [3, 4, 2],
      ],
    ],
    { requiresGrad: true },
  );
  max.forward(a).sum().backward();
  close(a.grad, [
    [
      [0, 2, 0],
      [0, 0, 0],
    ],
  ]);
  assert.throws(() => new nn.Conv2d(3, 4, 2, { groups: 2 }));
});

test("class targets, probabilities, ignore index and large binary logits", () => {
  const logits = tensor(
    [
      [0, 0],
      [0, 0],
    ],
    { requiresGrad: true },
  );
  const loss = F.crossEntropy(logits, tensor([0, -100]));
  close(loss, Math.log(2));
  loss.backward();
  close(logits.grad, [
    [-0.5, 0.5],
    [0, 0],
  ]);
  logits.zeroGrad();
  const ignored = F.crossEntropy(logits, tensor([-100, -100]));
  assert.ok(Number.isNaN(ignored.item()));
  ignored.backward();
  close(logits.grad, [
    [0, 0],
    [0, 0],
  ]);
  close(
    F.crossEntropy(
      logits,
      tensor([
        [0.4, 0.6],
        [1, 0],
      ]),
      { reduction: "none" },
    ),
    [Math.log(2), Math.log(2)],
  );
  close(F.binaryCrossEntropyWithLogits(tensor([1000, -1000]), tensor([1, 0])), 0);
  assert.throws(() => F.crossEntropy(logits, tensor([-1, 1])));
});

for (const Optimizer of [optim.SGD, optim.Adam, optim.AdamW]) {
  test(Optimizer.name + " resumes after checkpoint with identical updates", () => {
    const make = () => {
      const model = new nn.Linear(2, 1);
      const opt = new Optimizer(model.parameters(), { lr: 0.03, momentum: 0.5, amsgrad: true });
      const step = () => {
        opt.zeroGrad();
        const y = model.forward(
          tensor([
            [0, 1],
            [2, 2],
          ]),
        );
        F.mseLoss(y, tensor([[1], [4]])).backward();
        opt.step();
      };
      return { model, opt, step };
    };
    const a = make(),
      b = make();
    for (let i = 0; i < 5; i++) a.step();
    for (const k of ["model", "opt"])
      b[k].loadStateDict(torch.loadSafeTensors(torch.saveSafeTensors(a[k].stateDict())));
    a.step();
    b.step();
    assert.deepEqual(torch.saveSafeTensors(a.model.stateDict()), torch.saveSafeTensors(b.model.stateDict()));
    assert.throws(() => b.opt.loadStateDict({ "0.step": tensor(-1) }));
  });
}

test("clip global norm and decay learning rate", () => {
  const p = tensor([2, 3], { requiresGrad: true });
  p.grad = tensor([3, 4]);
  assert.equal(optim.clipGradNorm_([p], 1), 5);
  close(p.grad, [0.6, 0.8]);
  const opt = new optim.SGD([p], { lr: 0.5 });
  const decay = new optim.StepLR(opt, 2);
  decay.step();
  decay.step();
  assert.equal(opt.lr, 0.05);
  assert.throws(() => new optim.Adam([p], { betas: [1, 1] }));
  assert.throws(() => new optim.SGD([p], { nesterov: true }));
});

test("train, checkpoint and classify XOR", async () => {
  await import("../examples/train.mjs");
});

test("cross entropy with masked alternatives stays finite", () => {
  const x = tensor([[1, -Infinity, 1]], { requiresGrad: true });
  const loss = F.crossEntropy(x, tensor([2]));
  close(loss, Math.log(2));
  loss.backward();
  close(x.grad, [[0.5, 0, -0.5]]);
});

test("attention handles padding, unbatched queries and sequence-first layouts", () => {
  torch.manualSeed(855);
  const attn = new nn.MultiheadAttention(4, 2);
  const input = torch.randn([3, 4]);
  const padding = tensor([false, false, true]);
  const out = attn.forward(input, input, input, undefined, padding);
  const batched = input.unsqueeze(1);
  const same = attn.forward(batched, batched, batched, undefined, padding.unsqueeze(0));
  assert.ok(torch.allclose(out, same.squeeze(1)));
  const trimmed = input.slice(0, 0, 2);
  assert.ok(torch.allclose(out, attn.forward(input, trimmed, trimmed)));
  assert.throws(() => new nn.MultiheadAttention(5, 2));
  assert.throws(() => attn.forward(input, input, input, tensor([false])));
});

test("Transformer encoder loads Python keys and trains through residual blocks", () => {
  torch.manualSeed(24);
  const options = { batchFirst: true, dimFeedforward: 12, dropout: 0 };
  const layer = new nn.TransformerEncoderLayer(8, 2, options);
  const x = torch.randn([2, 4, 8], { requiresGrad: true });
  const state = layer.stateDict();
  assert.deepEqual(state["self_attn.in_proj_weight"].shape, [24, 8]);
  assert.deepEqual(state["self_attn.out_proj.weight"].shape, [8, 8]);
  const other = new nn.TransformerEncoderLayer(8, 2, options);
  other.loadStateDict(state);
  const y = layer.forward(x);
  assert.ok(torch.allclose(y, other.forward(x)));
  y.mul(torch.randn(y.shape)).sum().backward();
  for (const p of [x, ...layer.parameters()]) {
    assert.ok(p.grad.data.every(Number.isFinite));
    assert.ok(p.grad.data.some((v) => v !== 0));
  }
});

test("epoch checkpoint replays shuffled batches and dropout", () => {
  torch.manualSeed(51);
  const dataset = new data.TensorDataset(torch.randn([9, 3]), torch.randn([9, 1]));
  const batches = new data.DataLoader(dataset, { batchSize: 3, shuffle: true });
  const make = () => {
    const model = new nn.Sequential(new nn.Linear(3, 4), new nn.Dropout(0.3), new nn.Linear(4, 1));
    const optimizer = new optim.AdamW(model.parameters());
    return {
      model,
      optimizer,
      epoch() {
        for (const [x, y] of batches) {
          optimizer.zeroGrad();
          F.mseLoss(model.forward(x), y).backward();
          optimizer.step();
        }
      },
    };
  };
  const original = make();
  original.epoch();
  const rng = torch.getRngState();
  const weights = original.model.stateDict(),
    moments = original.optimizer.stateDict();
  original.epoch();
  const restored = make();
  restored.model.loadStateDict(weights);
  restored.optimizer.loadStateDict(moments);
  torch.setRngState(rng);
  restored.epoch();
  assert.deepEqual(
    torch.saveSafeTensors(restored.model.stateDict()),
    torch.saveSafeTensors(original.model.stateDict()),
  );
  assert.throws(() => torch.setRngState(-1));
});

test("sequential batches copy contiguous rows and scatter gradients into the source", () => {
  const features = tensor([[1, 2], [3, 4], [5, 6]], { requiresGrad: true });
  const labels = tensor([1, 2, 3], { dtype: "int32" });
  const dataset = new data.TensorDataset(features, labels, zeros([3, 0]));
  const [[x, y, empty], [last, z]] = new data.DataLoader(dataset, { batchSize: 2 });
  assert.deepEqual(empty.shape, [2, 0]);
  assert.equal(y.dtype, "int32");
  y.copy_(tensor([9, 9]));
  assert.deepEqual(labels.toArray(), [1, 2, 3]);
  assert.deepEqual(z.toArray(), [3]);
  x.sum().add(last.sum().mul(2)).backward();
  assert.deepEqual(features.grad.toArray(), [[1, 1], [1, 1], [2, 2]]);
});

test("sequential batches stop with the caller's reason", () => {
  const controller = new AbortController();
  const dataset = new data.TensorDataset(torch.arange(5));
  const batches = new data.DataLoader(dataset, { batchSize: 2, signal: controller.signal });
  const cursor = batches[Symbol.iterator]();
  assert.deepEqual(cursor.next().value[0].toArray(), [0, 1]);
  const reason = new Error("training finished");
  controller.abort(reason);
  assert.throws(() => cursor.next(), error => error === reason);
  assert.throws(() => Array.from(batches), error => error === reason);
  assert.deepEqual(Array.from(new data.DataLoader(dataset, { batchSize: 2 }), ([x]) => x.toArray()),
    [[0, 1], [2, 3], [4]]);
});

test("an epoch can stop independently of other iterators and the loader", () => {
  const scope = new AbortController();
  const epoch = new AbortController();
  const dataset = new data.TensorDataset(torch.arange(3));
  const loader = new data.DataLoader(dataset, { signal: scope.signal });
  const first = loader.batches({ signal: epoch.signal });
  const second = loader.batches();
  assert.deepEqual(first.next().value[0].toArray(), [0]);
  epoch.abort(new Error("end of epoch"));
  assert.throws(() => first.next(), (error) => error === epoch.signal.reason);
  assert.deepEqual(second.next().value[0].toArray(), [0]);
  assert.equal(Array.from(loader).length, 3);
  scope.abort(new Error("end of training"));
  assert.throws(() => second.next(), (error) => error === scope.signal.reason);
  assert.throws(() => Array.from(loader), (error) => error === scope.signal.reason);
});
