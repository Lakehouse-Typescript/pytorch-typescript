import assert from "node:assert/strict";
import test from "node:test";
import { torch, nn } from "pytorch-typescript";

const F = nn.functional;
const grad = { dtype: "float64", requiresGrad: true };

test("int32 matmul preserves low bits in dot products and broadcast batches", () => {
  const ints = (values) => torch.tensor(values, { dtype: "int32" });
  const m = 2147483647;
  assert.equal(ints([m]).matmul(ints([m])).item(), 1);
  const a = ints([[m, 1, m], [-m, 1, m]]).reshape(2, 1, 1, 3);
  const b = ints([[m, -m], [1, 1], [-m, m]]);
  const y = a.matmul(torch.stack([b, b.neg()]));
  assert.equal(y.dtype, "int32");
  assert.deepEqual(y.toArray(), [[[[1, 1]], [[-1, -1]]], [[[-1, 3]], [[1, -3]]]]);
  const weights = ints([[m, m], [m, -m], [1, 0], [0, -1], [m, 1]]);
  const row = ints([m, m]);
  const expected = [2, 0, m, -m, -2147483648];
  assert.deepEqual(row.matmul(weights.T).toArray(), expected);
  assert.deepEqual(F.linear(row, weights).toArray(), expected);
  assert.deepEqual(ints([[], []]).matmul(torch.zeros([0, 3], { dtype: "int32" })).toArray(), [
    [0, 0, 0],
    [0, 0, 0],
  ]);
  const w = torch.tensor([0.5], grad);
  const mixed = ints([m]).matmul(w);
  assert.equal(mixed.item(), m / 2);
  mixed.backward();
  assert.equal(w.grad.item(), m);
});

test("int32 linear and grouped convolution keep small terms between cancelling products", () => {
  const m = 2147483647;
  const opts = { dtype: "int32" };
  const x = torch.tensor([[m, 1, m], [-m, 1, m]], opts);
  const w = torch.tensor([[m, 1, -m], [-m, 1, m]], opts);
  const bias = torch.tensor([2, -3], opts);
  assert.deepEqual(F.linear(x, w, bias).toArray(), [[3, -2], [1, 0]]);
  const y = F.conv2d(x.reshape(2, 1, 3), w.reshape(2, 1, 1, 3), bias, { groups: 2 });
  assert.equal(y.dtype, "int32");
  assert.deepEqual(y.toArray(), [[[3]], [[0]]]);
});

test("linear handles partial tiles, a single row and zero inner dimensions", () => {
  torch.manualSeed(554);
  for (const [rows, cols, inner] of [
    [1, 9, 7],
    [3, 7, 5],
    [4, 4, 4],
    [5, 6, 7],
    [6, 9, 5],
    [11, 7, 10],
    [2, 4, 0],
    [0, 3, 8],
  ]) {
    const x = torch.randn([rows, inner], grad);
    const w = torch.randn([cols, inner], grad);
    const upstream = torch.randn([rows, cols], grad);
    const y = F.linear(x, w);
    y.backward(upstream);
    const dx = new Float64Array(x.numel()),
      dw = new Float64Array(w.numel());
    const out = new Float64Array(y.numel());
    const a = x.data,
      b = w.data,
      g = upstream.data;
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++)
        for (let k = 0; k < inner; k++) {
          const p = i * inner + k,
            q = j * inner + k,
            r = i * cols + j;
          out[r] += a[p] * b[q];
          dx[p] += b[q] * g[r];
          dw[q] += a[p] * g[r];
        }
    assert.deepEqual(y.data, out);
    assert.deepEqual(x.grad.data, dx);
    assert.deepEqual(w.grad.data, dw);
  }
});

test("grouped convolutions align dilated taps with asymmetric strides and padding", () => {
  const x = torch.arange(60).reshape(2, 5, 6).to("float64").requiresGrad_();
  const w = torch.tensor(
    [
      [
        [
          [1, 2],
          [3, 4],
        ],
      ],
      [
        [
          [5, 6],
          [7, 8],
        ],
      ],
    ],
    grad,
  );
  const y = F.conv2d(x, w, undefined, { groups: 2, stride: [2, 3], dilation: [2, 1], padding: [1, 0] });
  assert.deepEqual(y.shape, [2, 3, 2]);
  const g = torch.arange(1, 13).reshape(y.shape);
  y.backward(g);
  const out = new Float64Array(12),
    dx = new Float64Array(60),
    dw = new Float64Array(8);
  for (let i = 0; i < 12; i++) {
    const channel = Math.floor(i / 6),
      top = 2 * Math.floor((i % 6) / 2) - 1,
      left = (i % 2) * 3;
    for (let j = 0; j < 4; j++) {
      const row = top + 2 * Math.floor(j / 2);
      if (row < 0 || row >= 5) continue;
      const a = channel * 30 + row * 6 + left + (j % 2),
        b = channel * 4 + j;
      out[i] += a * (b + 1);
      dx[a] += (i + 1) * (b + 1);
      dw[b] += (i + 1) * a;
    }
  }
  assert.deepEqual(y.data, out);
  assert.deepEqual(x.grad.data, dx);
  assert.deepEqual(w.grad.data, dw);
});

test("overlapping pool windows retain edge divisors and the first maximum", () => {
  const x = torch.tensor(
    [
      [
        [1, 1],
        [1, 1],
      ],
    ],
    grad,
  );
  const opts = { stride: 1, padding: 1, countIncludePad: false };
  const avg = F.avgPool2d(x, 2, opts);
  opts.countIncludePad = true;
  avg.sum().backward();
  assert.deepEqual(x.grad.toArray(), [
    [
      [2.25, 2.25],
      [2.25, 2.25],
    ],
  ]);
  x.zeroGrad();
  F.maxPool2d(x, 2, opts).sum().backward();
  assert.deepEqual(x.grad.toArray(), [
    [
      [4, 2],
      [2, 1],
    ],
  ]);
  assert.equal(torch.noGrad(() => F.avgPool2d(x, 2, opts)).data[0], 0.25);
});

test("stack and concatenate preserve empty blocks, repeated inputs and mixed precision", () => {
  const a = torch.tensor(
    [
      [1, 2],
      [3, 4],
    ],
    grad,
  );
  const b = torch.zeros([2, 0], grad);
  const c = torch.cat([b, a, torch.ones([2, 1]), a], -1);
  const y = torch.stack([c, c], 1).transpose(1, 2);
  assert.equal(y.dtype, "float64");
  assert.deepEqual(y.shape, [2, 5, 2]);
  y.backward(torch.arange(20).reshape(y.shape));
  assert.deepEqual(a.grad.toArray(), [
    [14, 22],
    [54, 62],
  ]);
  assert.deepEqual(b.grad.shape, [2, 0]);
  assert.deepEqual(torch.stack([b, b], 0).shape, [2, 2, 0]);
  assert.throws(() => torch.stack([a, b]), /shape/);
});

test("scalar operands follow tensor dtype rounding and forward version checks", () => {
  const x = torch.tensor([1, 2], { requiresGrad: true });
  const z = x.mul(16777217);
  assert.deepEqual(z.toArray(), [16777216, 33554432]);
  z.sum().backward();
  assert.deepEqual(x.grad.toArray(), [16777216, 16777216]);
  assert.equal(
    torch
      .tensor(1, { dtype: "int32" })
      .add(2 ** 32 + 1)
      .item(),
    2,
  );
  const saved = x.slice().add(1);
  x.copy_(torch.zeros([2]));
  assert.deepEqual(saved.toArray(), [2, 3]);
  assert.throws(() => saved.sum().backward(), /changed/);
});

test("row selection snapshots repeated indices and sums each bias gradient", () => {
  const x = torch.tensor(
    [
      [1, 2],
      [3, 4],
      [5, 6],
    ],
    grad,
  );
  const bias = torch.tensor([2, -3], grad);
  const ids = torch.tensor([2, 1, 2], { dtype: "int32" });
  const y = x.indexSelect(0, ids).add(bias);
  ids.copy_(torch.zeros([3]));
  assert.deepEqual(y.toArray(), [
    [7, 3],
    [5, 1],
    [7, 3],
  ]);
  y.backward(torch.arange(6).reshape(y.shape));
  assert.deepEqual(x.grad.toArray(), [
    [0, 0],
    [2, 3],
    [4, 6],
  ]);
  assert.deepEqual(bias.grad.toArray(), [6, 9]);
  assert.deepEqual(torch.zeros([4, 0]).add(torch.zeros([0])).shape, [4, 0]);
});

test("pass-through gradients stay independent on repeated and shared paths", () => {
  const x = torch.tensor([2, -1], grad);
  const y = torch.tensor([3, 4], grad);
  const seed = torch.tensor([2, -3], grad);
  const doubled = x.add(x).retainGrad();
  const result = doubled.add(y).add(x.square());
  for (let i = 1; i <= 2; i++) {
    result.backward(seed);
    assert.deepEqual(x.grad.toArray(), [12 * i, 0]);
    assert.deepEqual(y.grad.toArray(), [2 * i, -3 * i]);
    assert.deepEqual(doubled.grad.toArray(), [2 * i, -3 * i]);
    assert.deepEqual(seed.toArray(), [2, -3]);
  }
});

test("unary chains preserve retained gradients, seeds and tensor rounding", () => {
  for (const dtype of ["float32", "float64"]) {
    const x = torch.tensor([-2, 0, 3], { dtype, requiresGrad: true });
    const y = x.relu().retainGrad();
    const z = y.square().mul(0.25).retainGrad();
    const seed = torch.tensor([1, -2, 4], { dtype });
    z.tanh().backward(seed);
    const d = 4 * (1 - Math.tanh(2.25) ** 2);
    const cast = dtype === "float32" ? Math.fround : (v) => v;
    assert.deepEqual(z.grad.toArray(), [1, -2, cast(d)]);
    assert.deepEqual(y.grad.toArray(), [0, 0, cast(1.5 * d)]);
    assert.deepEqual(x.grad.toArray(), [0, 0, cast(1.5 * d)]);
    assert.deepEqual(seed.toArray(), [1, -2, 4]);
  }
  const mask = torch.tensor([true, false]);
  assert.equal(mask.relu().dtype, "bool");
  assert.equal(mask.square().dtype, "int32");
  assert.deepEqual(torch.tensor([-1, 65536], { dtype: "int32" }).square().toArray(), [1, 0]);
});

test("LayerNorm matches composed operations for inference and all three gradients", () => {
  torch.manualSeed(263);
  for (const dtype of ["float32", "float64"]) {
    for (const [shape, suffix] of [
      [[2, 3, 7], [7]],
      [[5, 3, 4], [3, 4]],
      [[3, 1], [1]],
      [[0, 4], [4]],
      [[3, 0], [0]],
    ]) {
      const opts = { dtype, requiresGrad: true };
      const x = torch.randn(shape, opts);
      const w = torch.randn(suffix, opts);
      const b = torch.randn(suffix, opts);
      const seed = torch.randn(shape, { dtype });
      const dims = suffix.map((_, i) => i - suffix.length);
      const eps = 0.00037;
      const centered = x.sub(x.mean(dims, true));
      const expected = centered.div(centered.square().mean(dims, true).add(eps).sqrt()).mul(w).add(b);
      expected.backward(seed);
      const gradients = [x, w, b].map((p) => p.grad.data);
      for (const p of [x, w, b]) p.zeroGrad();
      const run = () => F.layerNorm(x, suffix, w, b, eps);
      assert.deepEqual(torch.noGrad(run).data, expected.data);
      const actual = run();
      assert.deepEqual(actual.shape, shape);
      assert.deepEqual(actual.data, expected.data);
      actual.backward(seed);
      assert.deepEqual([x, w, b].map((p) => p.grad.data), gradients);
    }
  }
});

test("LayerNorm keeps dtype promotion and rejects a changed input before backward", () => {
  const x = torch.tensor([[4, 4], [3, 5]], { requiresGrad: true });
  const weight = torch.ones([2], grad);
  const y = F.layerNorm(x, [2], weight);
  assert.equal(y.dtype, "float64");
  assert.deepEqual(y.toArray()[0], [0, 0]);
  assert.deepEqual(torch.noGrad(() => F.layerNorm(x, [2])).data, y.to("float32").data);
  x.copy_(torch.zeros(x.shape));
  assert.throws(() => y.sum().backward(), /changed after forward/);
  assert.equal(weight.grad, null);
});

function causalMask(rows, cols) {
  return torch.arange(rows).unsqueeze(1).ge(torch.arange(cols));
}

test("bidirectional attention matches full masks for partial blocks and broadcast padding", () => {
  torch.manualSeed(251);
  for (const dtype of ["float32", "float64"]) {
    const opts = { dtype, requiresGrad: true };
    const q = torch.randn([2, 3, 35, 7], opts);
    const k = torch.randn([2, 3, 41, 7], opts);
    const v = torch.randn([2, 3, 41, 5], opts);
    const seed = torch.randn([2, 3, 35, 5], { dtype });
    const keys = torch.arange(41);
    const perBatch = keys.lt(torch.tensor([0, 37]).reshape(2, 1, 1, 1));
    const perHead = keys.lt(torch.tensor([41, 1, 29]).reshape(3, 1, 1));
    const bias = torch.randn(perHead.shape, { dtype }).maskedFill(perHead.eq(0), -Infinity);
    for (const attnMask of [undefined, keys.ne(3), perBatch, bias]) {
      // A query-specific mask forces the general implementation.
      const full = (attnMask ?? torch.ones([41], { dtype: "bool" })).expand([2, 3, 35, 41]);
      const run = (mask) => F.scaledDotProductAttention(q, k, v, { attnMask: mask, scale: -0.37 });
      const expected = run(full);
      expected.backward(seed);
      const gradients = [q, k, v].map((x) => x.grad.data);
      for (const x of [q, k, v]) x.zeroGrad();
      const inference = torch.noGrad(() => run(attnMask));
      assert.equal(inference.requiresGrad, false);
      assert.deepEqual(inference.data, expected.data);
      const actual = run(attnMask);
      assert.deepEqual(actual.shape, seed.shape);
      assert.deepEqual(actual.data, expected.data);
      actual.backward(seed);
      assert.deepEqual([q, k, v].map((x) => x.grad.data), gradients);
      for (const x of [q, k, v]) x.zeroGrad();
    }
  }
});

test("cached, causal and masked attention retain gradients for a dominant key", () => {
  for (const dtype of ["float32", "float64"]) {
    const opts = { dtype, requiresGrad: true };
    const q = torch.tensor([[1], [1]], opts);
    const k = torch.tensor([[20], [0]], opts);
    const v = torch.tensor([[1], [0]], opts);
    const seed = torch.tensor([[0], [1e18]], { dtype });
    const delta = Math.exp(-40) * seed.get(1, 0);
    for (const mask of [{}, { isCausal: true }, { attnMask: causalMask(2, 2) }]) {
      const y = F.scaledDotProductAttention(q, k, v, { scale: 2, ...mask });
      for (let i = 0; i < 2; i++) {
        q.zeroGrad();
        k.zeroGrad();
        v.zeroGrad();
        y.backward(seed);
        assert.ok(torch.allclose(q.grad, torch.tensor([[0], [40 * delta]], opts), 1e-6, 0));
        assert.ok(torch.allclose(k.grad, torch.tensor([[2 * delta], [-2 * delta]], opts), 1e-6, 0));
        assert.ok(torch.allclose(v.grad, torch.tensor([[seed.get(1, 0)], [delta]], opts), 1e-6, 0));
      }
    }
  }
});

test("unmasked training matches composed operations on both sides of the probability cache limit", () => {
  torch.manualSeed(165);
  for (const [rows, cols] of [[33, 65], [513, 1024]]) {
    const q = torch.randn([rows, 2], { requiresGrad: true });
    const k = torch.randn([cols, 2], { requiresGrad: true });
    const v = torch.randn([cols, 3], { requiresGrad: true });
    const seed = torch.randn([rows, 3]);
    const expected = q.matmul(k.T).mul(1 / Math.sqrt(2)).softmax(-1).matmul(v);
    const actual = F.scaledDotProductAttention(q, k, v);
    assert.deepEqual(actual.data, expected.data);
    function gradients(y) {
      for (const x of [q, k, v]) x.zeroGrad();
      y.backward(seed);
      y.backward(seed.mul(-0.25));
      return [q, k, v].map((x) => x.grad.data);
    }
    assert.deepEqual(gradients(actual), gradients(expected));
  }
});

test("padding recomputation preserves snapshots, version checks and trainable bias gradients", () => {
  const q = torch.tensor([[1], [2]]);
  const k = torch.tensor([[2], [1]]);
  const v = torch.tensor([[3], [4]], { requiresGrad: true });
  const run = (attnMask) => F.scaledDotProductAttention(q, k, v, { attnMask }).sum();
  const bias = torch.tensor([0, -Infinity]);
  const onlyValue = run(bias);
  bias.copy_(torch.zeros([2]));
  onlyValue.backward();
  assert.deepEqual(v.grad.toArray(), [[2], [0]]);
  v.zeroGrad();

  const trainable = bias.clone().requiresGrad_();
  run(trainable).backward();
  assert.ok(trainable.grad.data[0] < 0);
  assert.ok(trainable.grad.data[1] > 0);
  v.zeroGrad();

  q.requiresGrad_();
  const allowed = torch.tensor([false, true]);
  const saved = run(allowed);
  allowed.copy_(torch.tensor([true, false]));
  saved.backward();
  assert.deepEqual(v.grad.toArray(), [[0], [2]]);
  q.zeroGrad();
  v.zeroGrad();
  const loss = run(bias);
  bias.copy_(torch.ones([2]));
  assert.throws(() => loss.backward(), /changed after forward/);
  assert.equal(q.grad, null);
  assert.equal(v.grad, null);
});

test("fully and partially padded batches keep nonfinite gradient behavior", () => {
  const q = torch.ones([2, 2, 1], grad);
  const k = torch.ones([2, 3, 1], grad);
  const v = torch.full([2, 3, 1], 2, grad);
  const mask = torch.tensor([[[true, false, false]], [[false, false, false]]]);
  for (const seed of [Infinity, NaN, Number.MAX_VALUE]) {
    function run(attnMask) {
      for (const x of [q, k, v]) x.zeroGrad();
      const y = F.scaledDotProductAttention(q, k, v, { attnMask });
      y.backward(torch.full(y.shape, seed, grad));
      return [q, k, v].map((x) => x.grad.data);
    }
    assert.deepEqual(run(mask), run(mask.expand([2, 2, 3])));
  }
});

test("causal blocks match an explicit mask across partial tiles, batches and unequal lengths", () => {
  torch.manualSeed(928);
  for (const dtype of ["float32", "float64"]) {
    for (const [rows, cols] of [[1, 9], [31, 33], [32, 32], [35, 71], [67, 41], [0, 4], [5, 0]]) {
      const opts = { dtype, requiresGrad: true };
      const q = torch.randn([2, 3, rows, 7], opts);
      const k = torch.randn([2, 3, cols, 7], opts);
      const v = torch.randn([2, 3, cols, 5], opts);
      const seed = torch.randn([2, 3, rows, 5], { dtype });
      const scale = -0.31;
      const expected = F.scaledDotProductAttention(q, k, v, { attnMask: causalMask(rows, cols), scale });
      expected.backward(seed);
      const gradients = [q, k, v].map((x) => x.grad.data);
      for (const x of [q, k, v]) x.zeroGrad();
      const run = () => F.scaledDotProductAttention(q, k, v, { isCausal: true, scale });
      const inference = torch.noGrad(run);
      assert.equal(inference.requiresGrad, false);
      assert.deepEqual(inference.data, expected.data);
      const actual = run();
      assert.deepEqual(actual.shape, seed.shape);
      assert.deepEqual(actual.data, expected.data);
      actual.backward(seed);
      assert.deepEqual([q, k, v].map((x) => x.grad.data), gradients);
    }
  }
});

test("causal backward handles partial gradients, aliased inputs and repeated calls", () => {
  torch.manualSeed(132);
  const x = torch.randn([37, 5], grad);
  const seed = torch.randn(x.shape, grad);
  const mask = causalMask(37, 37);
  for (const ids of [[0, 1, 2], [0, 0, 1], [0, 1, 0], [0, 1, 1], [0, 0, 0]]) {
    for (let bits = 1; bits < 2 ** (Math.max(...ids) + 1); bits++) {
      const leaves = [x, x.neg(), x.square()].map((a, i) => a.detach().requiresGrad_(!!(bits & (1 << i))));
      const [q, k, v] = ids.map((i) => leaves[i]);
      function run(opts) {
        for (const a of leaves) a.zeroGrad();
        const y = F.scaledDotProductAttention(q, k, v, opts).retainGrad();
        const out = y.add(q.square());
        out.backward(seed);
        out.backward(seed.mul(-0.25));
        return [y, ...leaves].map((a) => a.grad?.data);
      }
      assert.deepEqual(run({ isCausal: true }), run({ attnMask: mask }));
    }
  }
});

test("causal recomputation respects input versions and snapshots frozen projections for dV", () => {
  const q = torch.tensor([[1], [2]]);
  const k = torch.tensor([[1], [0]]);
  const v = torch.tensor([[3], [4]], { requiresGrad: true });
  const run = () => F.scaledDotProductAttention(q, k, v, { isCausal: true });
  const y = run();
  const ref = F.scaledDotProductAttention(q, k, v, { attnMask: causalMask(2, 2) });
  q.copy_(torch.zeros(q.shape));
  k.copy_(torch.zeros(k.shape));
  ref.sum().backward();
  const expected = v.grad.data;
  v.zeroGrad();
  y.sum().backward();
  assert.deepEqual(v.grad.data, expected);
  v.zeroGrad();
  q.requiresGrad_();
  const loss = run().sum();
  k.copy_(torch.ones(k.shape));
  assert.throws(() => loss.backward(), /changed after forward/);
  assert.equal(q.grad, null);
  assert.equal(v.grad, null);
});

test("causal backward keeps masked products for nonfinite and overflowing gradients", () => {
  const q = torch.ones([1, 1], grad);
  const k = torch.ones([2, 1], grad);
  const v = torch.tensor([[1], [2]], grad);
  for (const seed of [Infinity, NaN, Number.MAX_VALUE]) {
    function run(opts) {
      for (const x of [q, k, v]) x.zeroGrad();
      const y = F.scaledDotProductAttention(q, k, v, opts);
      y.backward(torch.full(y.shape, seed, grad));
      return [q, k, v].map((x) => x.grad.data);
    }
    assert.deepEqual(run({ isCausal: true }), run({ attnMask: causalMask(1, 2) }));
  }
});

test("causal inference preserves nonfinite masked products and validates dimensions", () => {
  const q = torch.tensor([[2]], { requiresGrad: true });
  const opts = { isCausal: true };
  for (const [key, value] of [[NaN, 3], [3e38, 1], [1, Infinity]]) {
    const k = torch.tensor([[1], [key]]);
    const v = torch.tensor([[2], [value]]);
    const run = () => F.scaledDotProductAttention(q, k, v, opts);
    assert.ok(Number.isNaN(run().item()));
    assert.ok(Number.isNaN(torch.noGrad(run).item()));
  }
  const a = torch.ones([2, 3]);
  const b = torch.ones([2, 4]);
  assert.throws(() => F.scaledDotProductAttention(a, b, b, opts), /inner dimensions/);
  assert.throws(() => F.scaledDotProductAttention(a, a, a, { ...opts, attnMask: a }), /Choose/);
  assert.throws(() => F.scaledDotProductAttention(a, a, a, { ...opts, dropoutP: -1 }), /dropout/);
});

test("LayerNorm adds both gradient paths to a residual in the original order", () => {
  torch.manualSeed(9723);
  const x = torch.randn([2, 11, 16], grad);
  const seed = torch.randn(x.shape, { dtype: "float64" });
  const centered = x.sub(x.mean(-1, true));
  const normalized = centered.div(centered.square().mean(-1, true).add(1e-5).sqrt());
  x.add(normalized).backward(seed);
  const expected = x.grad.data;
  x.zeroGrad();
  x.add(F.layerNorm(x, [16])).backward(seed);
  assert.deepEqual(x.grad.data, expected);
});

test("class-index loss matches logSoftmax and gather across class layouts and reductions", () => {
  torch.manualSeed(113);
  for (const dtype of ["float32", "float64"]) {
    for (const [shape, labels] of [
      [[5], 3],
      [[3, 5], [0, 7, 4]],
      [[2, 5, 2, 2], [[[1, 7], [0, 4]], [[3, 2], [7, 1]]]],
    ]) {
      const dim = shape.length === 1 ? 0 : 1;
      const ids = torch.tensor(labels, { dtype: "int32" });
      const mask = ids.eq(7);
      const indices = ids.maskedFill(mask, 0).unsqueeze(dim);
      const input = torch.randn(shape, { dtype }).mul(30);
      for (const reduction of ["none", "sum", "mean"]) {
        const x = input.clone().requiresGrad_();
        const ref = input.clone().requiresGrad_();
        const options = { ignoreIndex: 7, reduction };
        const actual = F.crossEntropy(x, ids, options);
        const rows = ref.logSoftmax(dim).gather(dim, indices).squeeze(dim).neg().maskedFill(mask, 0);
        const expected = reduction === "none" ? rows : reduction === "sum"
          ? rows.sum()
          : rows.sum().div(ids.numel() - mask.sum().item());
        assert.deepEqual(actual.shape, expected.shape);
        assert.deepEqual(actual.data, expected.data);
        const detached = torch.noGrad(() => F.crossEntropy(x, ids, options));
        assert.equal(detached.requiresGrad, false);
        assert.deepEqual(detached.data, expected.data);
        const seed = torch.randn(actual.shape, { dtype });
        actual.backward(seed);
        expected.backward(seed);
        assert.deepEqual(x.grad.data, ref.grad.data);
      }
    }
  }
});

test("class-index loss snapshots labels and handles shared inputs, empty batches and invalid ids", () => {
  const x = torch.tensor([[1e20, 1e20], [0, 0]], grad);
  const ids = torch.tensor([1, -100]);
  const loss = F.crossEntropy(x, ids);
  ids.copy_(torch.tensor([0, 1]));
  assert.equal(loss.item(), Math.log(2));
  const shared = x.sum().add(loss);
  for (let i = 1; i <= 2; i++) {
    shared.backward();
    assert.deepEqual(x.grad.toArray(), [[1.5 * i, 0.5 * i], [i, i]]);
  }
  x.copy_(torch.zeros(x.shape));
  assert.throws(() => loss.backward(), /changed/);
  const empty = torch.zeros([0, 5], grad);
  const mean = F.crossEntropy(empty, torch.zeros([0]));
  assert.ok(Number.isNaN(mean.item()));
  mean.backward();
  assert.deepEqual(empty.grad.shape, [0, 5]);
  for (const id of [-1, 0.5, 2, NaN])
    assert.throws(() => F.crossEntropy(x, torch.tensor([0, id])), /Index out of range/);
  assert.throws(() => F.crossEntropy(x, ids, { reduction: "bad" }), /Unknown reduction/);
});
