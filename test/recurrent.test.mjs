import test from "node:test";
import assert from "node:assert/strict";
import { nn, torch, tensor, zeros, randn, cat, stack, allclose } from "pytorch-typescript";

for (const [Layer, Cell] of [
  [nn.RNN, nn.RNNCell],
  [nn.GRU, nn.GRUCell],
  [nn.LSTM, nn.LSTMCell],
]) {
  test(Layer.name + " matches single-step cells and preserves unbatched state", () => {
    torch.manualSeed(47);
    const layer = new Layer(3, 4, { batchFirst: true });
    const cell = new Cell(3, 4);
    cell.loadStateDict(
      Object.fromEntries(
        Object.entries(layer.stateDict()).map(([key, value]) => [key.replace("_l0", ""), value]),
      ),
    );
    const x = randn([6, 3]);
    const whole = layer.forwardWithState(x);
    const steps = [];
    let h, c;
    for (let t = 0; t < 6; t++) {
      const input = x.select(0, t);
      if (cell instanceof nn.LSTMCell) {
        const next = cell.forwardWithState(input, h, c);
        assert.ok(allclose(cell.forward(input, h, c), next.hidden));
        h = next.hidden;
        c = next.cell;
      } else h = cell.forward(input, h);
      steps.push(h);
    }
    assert.ok(allclose(stack(steps), whole.output));
    assert.ok(allclose(h.unsqueeze(0), whole.hidden));
    if (c) assert.ok(allclose(c.unsqueeze(0), whole.cell));
    assert.deepEqual(whole.output.shape, [6, 4]);
    assert.deepEqual(whole.hidden.shape, [1, 4]);
  });

  test(Layer.name + " carries trainable state across chunks and supports detached state", () => {
    torch.manualSeed(668);
    const model = new Layer(3, 4, { numLayers: 2, batchFirst: true, dtype: "float64" });
    const x = randn([2, 7, 3], { dtype: "float64", requiresGrad: true });
    const whole = model.forward(x);
    whole.square().sum().backward();
    const grads = model.parameters().map((p) => p.grad);
    const inputGrad = x.grad;
    x.zeroGrad();
    model.zeroGrad();
    const first = model.forwardWithState(x.slice(1, 0, 3));
    const last = model.forwardWithState(x.slice(1, 3), first.hidden, first.cell);
    const joined = cat([first.output, last.output], 1);
    assert.ok(allclose(whole, joined, 1e-11, 1e-11));
    joined.square().sum().backward();
    assert.ok(allclose(inputGrad, x.grad, 1e-11, 1e-11));
    model.parameters().forEach((p, i) => assert.ok(allclose(p.grad, grads[i], 1e-11, 1e-11)));
    x.zeroGrad();
    model.forward(x.slice(1, 3), first.hidden.detach(), first.cell?.detach()).sum().backward();
    assert.equal(x.grad.slice(1, 0, 3).abs().sum().item(), 0);
    assert.ok(x.grad.slice(1, 3).abs().sum().item() > 0);
  });

  test(Layer.name + " registers both directions in order and reloads nested weights", () => {
    torch.manualSeed(49);
    const build = () =>
      new nn.Sequential(
        new Layer(2, 3, { numLayers: 2, bidirectional: true, bias: false }),
        new nn.Linear(6, 1),
      );
    const model = build();
    const x = randn([5, 2, 2]);
    const { output, hidden } = model.layers[0].forwardWithState(x);
    assert.deepEqual(output.shape, [5, 2, 6]);
    assert.deepEqual(hidden.shape, [4, 2, 3]);
    assert.ok(allclose(output.select(0, -1).slice(-1, 0, 3), hidden.select(0, 2)));
    assert.ok(allclose(output.select(0, 0).slice(-1, 3), hidden.select(0, 3)));
    const keys = Object.keys(model.stateDict());
    assert.deepEqual(keys.slice(0, 4), [
      "0.weight_ih_l0",
      "0.weight_hh_l0",
      "0.weight_ih_l0_reverse",
      "0.weight_hh_l0_reverse",
    ]);
    assert.equal(model.parameters().length, 10);
    const copy = build();
    copy.loadStateDict(torch.loadSafeTensors(torch.saveSafeTensors(model.stateDict())));
    assert.ok(allclose(copy.forward(x), model.forward(x), 0, 0));
    assert.equal(torch.noGrad(() => model.forward(x)).requiresGrad, false);
  });
}

test("projected bidirectional LSTM distinguishes hidden and cell shapes", () => {
  const model = new nn.LSTM(2, 5, { numLayers: 2, batchFirst: true, projSize: 3, bidirectional: true });
  const x = randn([2, 4, 2], { requiresGrad: true });
  const h = randn([4, 2, 3], { requiresGrad: true });
  const c = randn([4, 2, 5], { requiresGrad: true });
  const result = model.forwardWithState(x, h, c);
  assert.deepEqual(result.output.shape, [2, 4, 6]);
  assert.deepEqual(result.hidden.shape, h.shape);
  assert.deepEqual(result.cell.shape, c.shape);
  assert.deepEqual(model.stateDict().weight_hr_l1_reverse.shape, [3, 5]);
  assert.deepEqual(model.stateDict().weight_ih_l1.shape, [20, 6]);
  result.cell.sum().add(result.hidden.sum()).add(result.output.sum()).backward();
  for (const p of [x, h, c, ...model.parameters()]) {
    assert.ok(p.grad.data.every(Number.isFinite));
    assert.ok(p.grad.abs().sum().item() > 0);
  }
});

test("dropout only acts between layers during training and can be replayed", () => {
  const x = randn([4, 2, 3]);
  const single = new nn.RNN(3, 5, { dropout: 1, nonlinearity: "relu" });
  const train = single.forward(x);
  assert.ok(train.data.every((v) => v >= 0));
  assert.ok(allclose(train, single.eval().forward(x), 0, 0));
  const model = new nn.GRU(3, 4, { dropout: 0.5, numLayers: 2 });
  const rng = torch.getRngState();
  const first = model.forward(x);
  torch.setRngState(rng);
  assert.ok(allclose(first, model.forward(x), 0, 0));
  assert.ok(!allclose(first, model.eval().forward(x)));
  assert.ok(allclose(model.forward(x), model.forward(x), 0, 0));
});

test("recurrent modules validate inputs, configuration and state layouts", () => {
  assert.throws(() => new nn.LSTM(2, 3, { projSize: 3 }), /projSize/);
  assert.throws(() => new nn.GRU(2, 3, { numLayers: 0 }), /numLayers/);
  assert.throws(() => new nn.RNN(2, 3, { dropout: NaN }), /dropout/);
  assert.throws(() => new nn.RNNCell(2, 3, { nonlinearity: "elu" }), /nonlinearity/);
  assert.throws(() => new nn.RNN(2, 3, { nonlinearity: "elu" }), /nonlinearity/);
  const model = new nn.LSTM(3, 4, { batchFirst: true });
  assert.throws(() => model.forward(zeros([2, 0, 3])), /time step/);
  assert.throws(() => model.forward(zeros([2, 3, 4])), /features/);
  assert.throws(() => model.forward(zeros([2, 3], { dtype: "int32" })), /float32/);
  assert.throws(() => model.forward(zeros([2, 3]), zeros([4])), /hidden state/);
  assert.throws(() => model.forward(zeros([2, 3]), zeros([1, 4]), zeros([1, 2])), /cell state/);
  assert.throws(() => model.forward(zeros([2, 3]), zeros([1, 4], { dtype: "float64" })), /float32/);
  assert.deepEqual(model.forward(zeros([0, 3, 3])).shape, [0, 3, 4]);
});

test("backward accumulates overlapping views and dense paths in either order", () => {
  for (const reverse of [true, false]) {
    const x = tensor(
      [
        [1, 2],
        [3, 4],
        [5, 6],
      ],
      { requiresGrad: true },
    );
    const terms = [
      x.select(0, 0).sum(),
      x.slice(0, 0, 2).sum(),
      x.square().sum(),
      x.select(0, -1).mul(3).sum(),
    ];
    stack(reverse ? terms.reverse() : terms)
      .sum()
      .backward();
    assert.deepEqual(x.grad.toArray(), [
      [4, 6],
      [7, 9],
      [13, 15],
    ]);
  }
});

test("padSequence supports either side, time-first layout and input gradients", () => {
  const first = tensor([1, 2], { requiresGrad: true }),
    second = tensor([3], { requiresGrad: true });
  const { padSequence } = nn.utils.rnn;
  const right = padSequence([first, second], false, -1);
  assert.deepEqual(right.toArray(), [
    [1, 3],
    [2, -1],
  ]);
  assert.deepEqual(padSequence([first, second], true, 4, "left").toArray(), [
    [1, 2],
    [4, 3],
  ]);
  right.square().sum().backward();
  assert.deepEqual(first.grad.toArray(), [2, 4]);
  assert.deepEqual(second.grad.toArray(), [6]);
  assert.deepEqual(padSequence([zeros([0, 2]), zeros([0, 2])]).shape, [0, 2, 2]);
  assert.throws(() => padSequence([]), /at least/);
  assert.throws(() => padSequence([first, tensor(4)]), /shapes/);
  assert.throws(() => padSequence([first, second.to("int32")]), /dtypes/);
  assert.throws(() => padSequence([first], true, 0, "middle"), /padding side/);
});

for (const Layer of [nn.LSTM, nn.RNN, nn.GRU]) {
  test(Layer.name + " masks padded inputs in both directions and all layers", () => {
    const layer = new Layer(2, 3, { numLayers: 2, bidirectional: true, batchFirst: true });
    const seqs = [randn([2, 2]), randn([4, 2]), randn([1, 2])];
    const padded = nn.utils.rnn.padSequence(seqs, true, NaN).requiresGrad_();
    const { output, hidden, cell } = layer.forwardPadded(padded, tensor([2, 4, 1], { dtype: "int32" }));
    seqs.forEach((seq, i) => {
      const single = layer.forwardWithState(seq);
      assert.ok(allclose(output.select(0, i).slice(0, 0, seq.size(0)), single.output));
      assert.equal(output.select(0, i).slice(0, seq.size(0)).abs().sum().item(), 0);
      assert.ok(allclose(hidden.select(1, i), single.hidden));
      if (cell) assert.ok(allclose(cell.select(1, i), single.cell));
    });
    output.sum().add(hidden.sum()).backward();
    for (const p of layer.parameters()) assert.ok(p.grad.data.every(Number.isFinite));
    assert.equal(padded.grad.select(0, 0).slice(0, 2).abs().sum().item(), 0);
    assert.ok(padded.grad.select(0, 1).abs().sum().item() > 0);
    for (const lengths of [[0, 1, 2], [2, 4], [2, -1, 2], [2, 5, 1], [1.5, 3, 4], tensor([[2, 4, 1]])]) {
      assert.throws(() => layer.forwardPadded(padded, lengths), /length/);
    }
    assert.throws(() => layer.forwardPadded(seqs[0], [2]), /batched/);
  });
}

test("packed inference gates match recorded states exactly, including projections and padding", () => {
  torch.manualSeed(546);
  for (const dtype of ["float32", "float64"]) {
    for (const Layer of [nn.GRU, nn.LSTM]) {
      const options = { dtype, numLayers: 2, batchFirst: true, bidirectional: true };
      const model =
        Layer === nn.LSTM ? new Layer(3, 7, { ...options, projSize: 4 }) : new Layer(3, 7, options);
      const x = randn([3, 5, 3], { dtype });
      const h = randn([4, 3, model.outputSize / 2], { dtype });
      const c = randn([4, 3, 7], { dtype });
      const run = () => model.forwardPadded(x, [3, 5, 1], h, c);
      const recorded = run();
      const inference = torch.noGrad(run);
      for (const key of Object.keys(recorded)) {
        assert.deepEqual(inference[key].data, recorded[key].data);
        assert.equal(inference[key].requiresGrad, false);
      }
    }
  }
});
