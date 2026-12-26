import assert from "node:assert/strict";
import test from "node:test";
import { torch, nn } from "pytorch-typescript";

const F = nn.functional;
const grad = { dtype: "float64", requiresGrad: true };

test("linear handles partial tiles, a single row and zero inner dimensions", () => {
  torch.manualSeed(554);
  for (const [rows, cols, inner] of [
    [1, 9, 7],
    [3, 7, 5],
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
