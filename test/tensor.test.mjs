import test from "node:test";
import assert from "node:assert/strict";
import { torch, tensor, ones, zeros, arange, allclose } from "pytorch-typescript";

const grad = { requiresGrad: true, dtype: "float64" };
const close = (actual, expected) =>
  assert.ok(allclose(actual, tensor(expected, { dtype: "float64" }), 1e-9, 1e-9), String(actual.toArray()));

test("scalar, ragged and empty tensors", () => {
  assert.deepEqual(tensor(5).shape, []);
  assert.equal(tensor([[1]]).item(), 1);
  assert.throws(() => tensor([1, 2]).item(), /one element/);
  assert.throws(() => tensor([[1], []]), /rectangular/);
  assert.deepEqual(tensor([[], []]).shape, [2, 0]);
  assert.deepEqual(zeros([0, 2]).add(ones([1, 2])).shape, [0, 2]);
  assert.equal(zeros([0]).sum().item(), 0);
  assert.ok(Number.isNaN(zeros([0]).mean().item()));
  assert.throws(() => zeros([-2]));
  assert.throws(() => zeros([0]).reshape(0, -1));
  assert.throws(() => ones([4]).reshape(-1, -1));
  assert.throws(() => ones([2, 3]).add(ones([3, 2])), /broadcast/);
  assert.throws(() => ones([1], { dtype: "int32", requiresGrad: true }));
});

test("get reads one logical coordinate and leaves gradient tracking intact", () => {
  const x = tensor([[1, 2, 3], [4, 5, 6]], grad);
  assert.equal(x.get(1, 0), 4);
  assert.equal(x.get(-1, -2), 5);
  assert.equal(x.T.get(2, 1), 6);
  assert.equal(tensor(3).get(), 3);
  assert.equal(tensor([true]).get(0), 1);
  for (const indices of [[0], [0, 0, 0], [-3, 0], [2, 0], [0, 0.5], [NaN, 0]])
    assert.throws(() => x.get(...indices), RangeError);
  assert.throws(() => zeros([1, 0]).get(0, 0), RangeError);
  x.sum().backward();
  close(x.grad, [[1, 1, 1], [1, 1, 1]]);
});

test("constructors, immutable shapes, typed data and casts", () => {
  const data = new Float64Array([2, 3]);
  const x = tensor(data);
  data.fill(9);
  x.data.fill(7);
  assert.deepEqual(x.toArray(), [2, 3]);
  assert.equal(x.dtype, "float64");
  assert.throws(() => {
    x.shape[0] = 3;
  });
  close(torch.linspace(-2, 2, 5), [-2, -1, 0, 1, 2]);
  close(arange(4, -1, -2), [4, 2, 0]);
  close(torch.eye(2, 3), [
    [1, 0, 0],
    [0, 1, 0],
  ]);
  assert.throws(() => arange(0, 4, 0));
  close(tensor([-2, 0, 4]).to("bool"), [1, 0, 1]);
  assert.equal(tensor([0, 1, 1]).eq(1).sum().item(), 2);
  assert.equal(allclose(tensor(Infinity), tensor(-Infinity)), false);
  assert.equal(allclose(tensor(NaN), tensor(NaN), 0, 0, true), true);
});

test("branches accumulate once per edge, retain intermediate gradients and reset", () => {
  const x = tensor([2, 3], grad);
  const u = x.square().retainGrad();
  const y = u.add(x).mul(u);
  assert.throws(() => y.backward(), /gradient/);
  assert.throws(() => y.backward(tensor(1)), /shape/);
  y.backward(tensor([1, 2]));
  close(x.grad, [44, 270]);
  close(u.grad, [10, 42]);
  y.backward(ones([2]));
  close(x.grad, [88, 405]);
  assert.equal(y.grad, null);
  x.zeroGrad();
  assert.equal(x.grad, null);
  assert.equal(x.detach().requiresGrad, false);
});

test("iterative backward handles long graphs and checks forward versions", () => {
  const x = tensor(1, grad);
  let y = x;
  for (let i = 0; i < 10000; i++) y = y.neg();
  y.backward();
  assert.equal(x.grad.item(), 1);
  const scale = tensor(2);
  const z = x.mul(scale);
  scale.copy_(tensor(3));
  assert.throws(() => z.backward(), /changed/);
  assert.equal(x.grad.item(), 1);
  assert.throws(() =>
    torch.noGrad(() => {
      throw new Error("failure");
    }),
  );
  assert.equal(torch.isGradEnabled(), true);
  assert.equal(torch.noGrad(() => x.exp()).requiresGrad, false);
});

test("broadcasting, reduction axes, tied extrema and zero sizes", () => {
  const x = tensor([[1], [3]], grad);
  const y = tensor([2, 4, 6], grad);
  x.mul(y).mean(1).sum().backward();
  close(x.grad, [[4], [4]]);
  close(y.grad, [4 / 3, 4 / 3, 4 / 3]);
  const a = tensor(
    [
      [1, 3, 3],
      [4, 4, 2],
    ],
    grad,
  );
  a.amax(-1).sum().backward();
  close(a.grad, [
    [0, 0.5, 0.5],
    [0.5, 0.5, 0],
  ]);
  close(a.argmax(1), [1, 0]);
  close(a.amin(1, true), [[1], [2]]);
  close(a.variance(1), [4 / 3, 4 / 3]);
  assert.throws(() => a.sum([1, -1]));
  assert.throws(() => a.sum(-3));
  const b = ones([1, 2], grad);
  b.expand([0, 2]).sum().backward();
  close(b.grad, [[0, 0]]);
});

test("trailing extrema preserve signed zeros, NaNs and tied gradients", () => {
  for (const dtype of ["float32", "float64"]) {
    for (const op of ["amax", "amin"]) {
      const x = tensor(
        [
          [[-0, 0], [0, -0]],
          [[-Infinity, 1], [Infinity, NaN]],
          [[-5, 8], [-5, 8]],
        ],
        { dtype, requiresGrad: true },
      );
      const y = x[op]([-1, 1], true);
      assert.equal(y.dtype, dtype);
      assert.deepEqual(y.shape, [3, 1, 1]);
      assert.equal(y.get(0, 0, 0), op === "amax" ? 0 : -0);
      assert.ok(Number.isNaN(y.get(1, 0, 0)));
      assert.equal(y.get(2, 0, 0), op === "amax" ? 8 : -5);
      y.backward(tensor([[[8]], [[7]], [[-6]]], { dtype }));
      const last = op === "amax" ? [0, -3] : [-3, 0];
      assert.deepEqual(x.grad.toArray(), [
        [[2, 2], [2, 2]],
        [[NaN, NaN], [NaN, NaN]],
        [last, last],
      ]);
    }
  }
});

test("extrema handle full, strided, empty and integral reductions", () => {
  const x = tensor([[3, 4], [3, 1]], grad);
  x.amax(0).sum().add(x.amin()).backward();
  close(x.grad, [[0.5, 1], [0.5, 1]]);
  assert.deepEqual(zeros([0, 2]).amax(1).shape, [0]);
  assert.throws(() => zeros([2, 0]).amin(-1), /Empty reduction/);
  const ints = tensor([[-9, -3], [4, 7]], { dtype: "int32" });
  assert.equal(ints.amax(-1).dtype, "int32");
  assert.deepEqual(ints.amax(-1).toArray(), [-3, 7]);
  assert.deepEqual(ints.amin(-1).toArray(), [-9, 4]);
  const flags = tensor([[true, true], [false, true]]);
  assert.equal(flags.amin(1).dtype, "bool");
  assert.deepEqual(flags.amin(1).toArray(), [1, 0]);
});

test("middle and separated reductions match the same slices in contiguous order", () => {
  const shape = [2, 3, 2, 4];
  const values = Float64Array.from({ length: 48 }, (_, i) => (i * 7) % 5 - 2);
  values.set([2 ** 55, -0, 0, NaN, 1, 0, -0, 2, -(2 ** 55)]);
  for (const dtype of ["float32", "float64"]) {
    for (const dims of [[1], [1, 2], [0, 2], [0, 2, 3]]) {
      const kept = [0, 1, 2, 3].filter((d) => !dims.includes(d));
      const expectedShape = shape.map((size, d) => dims.includes(d) ? 1 : size);
      const axes = dims.map((d) => d - shape.length).reverse();
      for (const op of ["sum", "mean", "amin", "amax"]) {
        const x = tensor(values, { dtype }).reshape(shape).requiresGrad_();
        const ref = x.detach().requiresGrad_();
        const rows = ref.permute([...kept, ...dims]).flatten(kept.length);
        const expected = rows[op](-1).reshape(expectedShape);
        const actual = x[op](axes, true).retainGrad();
        assert.deepEqual(actual.shape, expectedShape);
        assert.deepEqual(actual.toArray(), expected.toArray());
        const seed = arange(actual.numel()).add(1).reshape(expectedShape);
        expected.backward(seed);
        actual.backward(seed);
        assert.deepEqual(actual.grad.toArray(), seed.toArray());
        assert.deepEqual(x.grad.toArray(), ref.grad.toArray());
      }
    }
  }
});

test("middle reductions preserve empty slices and integer promotion", () => {
  const empty = zeros([2, 0, 3], grad);
  const mean = empty.mean(1);
  assert.ok(mean.data.every(Number.isNaN));
  mean.sum().backward();
  assert.deepEqual(empty.grad.shape, [2, 0, 3]);
  assert.deepEqual(empty.sum(1).toArray(), [[0, 0, 0], [0, 0, 0]]);
  assert.throws(() => empty.amin(1), /Empty reduction/);
  assert.deepEqual(zeros([2, 3, 0]).amax(1).shape, [2, 0]);
  const flags = tensor([[[false, true], [true, true]]]);
  assert.equal(flags.sum(1).dtype, "int32");
  assert.deepEqual(flags.sum(1).toArray(), [[1, 2]]);
  assert.equal(flags.mean(1).dtype, "float32");
  assert.deepEqual(flags.mean(1).toArray(), [[0.5, 1]]);
});

test("permutation, stepped slices, repeated gather, stack and cat scatter gradients", () => {
  const a = arange(12).reshape(3, 4).detach().requiresGrad_();
  const z = a.T.slice(0, -4, -1, 2).indexSelect(1, tensor([1, 1, 2]));
  close(z, [
    [4, 4, 8],
    [6, 6, 10],
  ]);
  torch.stack([z, z], -1).sum().backward();
  close(a.grad, [
    [0, 0, 0, 0],
    [4, 0, 4, 0],
    [2, 0, 2, 0],
  ]);
  close(torch.cat([a, a], 1).select(-1, -1), [3, 7, 11]);
  assert.deepEqual(a.unsqueeze(-1).squeeze().shape, a.shape);
  assert.throws(() => a.permute([1, 1]));
  assert.throws(() => a.indexSelect(0, tensor([-1])));
  assert.throws(() => a.slice(1, 0, 1, 0));
  assert.throws(() => torch.cat([a, a.T]));
});

test("vector, batched and empty matrix products", () => {
  close(tensor([2, 3]).matmul(tensor([3, 4])), 18);
  const a = tensor([1, 2], grad);
  const b = arange(12).reshape(2, 2, 3).detach().requiresGrad_();
  const y = a.matmul(b);
  close(y, [
    [6, 9, 12],
    [24, 27, 30],
  ]);
  y.sum().backward();
  close(a.grad, [24, 42]);
  close(b.grad, [
    [
      [1, 1, 1],
      [2, 2, 2],
    ],
    [
      [1, 1, 1],
      [2, 2, 2],
    ],
  ]);
  close(zeros([2, 0]).matmul(zeros([0, 2])), [
    [0, 0],
    [0, 0],
  ]);
  assert.throws(() => a.matmul(ones([3, 4])));
  assert.throws(() => a.matmul(tensor(1)));
});

test("stable normalized exponentials and log sum exp", () => {
  const x = tensor(
    [
      [10000, 10000],
      [-10000, -10000],
    ],
    grad,
  );
  close(x.softmax(1), [
    [0.5, 0.5],
    [0.5, 0.5],
  ]);
  close(x.logsumexp(-1), [10000 + Math.log(2), -10000 + Math.log(2)]);
  x.logSoftmax(1).sum().backward();
  close(x.grad, [
    [0, 0],
    [0, 0],
  ]);
  assert.equal(tensor([-Infinity, -Infinity]).logsumexp(0).item(), -Infinity);
});

test("central differences check nonlinear chains", () => {
  const fn = (x) => x.log1p().sin().mul(x.tanh()).add(x.pow(1.7).sqrt()).div(x.sigmoid()).add(x.silu()).sum();
  const values = [0.1, 0.7, 1.4, 2.7];
  const x = tensor(values, grad);
  fn(x).backward();
  const expected = values.map((_, i) => {
    const sample = (h) =>
      fn(
        tensor(
          values.map((v, j) => (i === j ? v + h : v)),
          grad,
        ),
      ).item();
    return (sample(1e-5) - sample(-1e-5)) / 2e-5;
  });
  assert.ok(allclose(x.grad, tensor(expected, grad), 1e-7, 1e-7));
});

test("gather and where route gradients and preserve integer indices", () => {
  const a = tensor(
    [
      [2, 3, 5],
      [7, 11, 13],
    ],
    grad,
  );
  const mask = tensor([[true], [false]]);
  const b = torch.gather(
    a,
    1,
    tensor([
      [1, 1],
      [0, 2],
    ]),
  );
  torch.where(mask, b, -2).sum().backward();
  close(a.grad, [
    [0, 2, 0],
    [0, 0, 0],
  ]);
  assert.equal(tensor([1, 2], { dtype: "int32" }).maskedFill(tensor([true, false]), 0).dtype, "int32");
  assert.throws(() => a.gather(1, tensor([[0, 4]])));
  assert.throws(() => a.gather(0, tensor([0])));
  assert.throws(() => torch.where(a, b, 1));
  assert.deepEqual(
    torch.chunk(arange(7), 3).map((x) => x.toArray()),
    [[0, 1, 2], [3, 4, 5], [6]],
  );
});

test("normalized reductions handle scalar, empty and non-last axes", () => {
  close(tensor(7).softmax(0), 1);
  close(tensor(7).logSoftmax(-1), 0);
  close(zeros([2, 0]).logsumexp(1), [-Infinity, -Infinity]);
  const x = tensor(
    [
      [1, 0],
      [1, 0],
    ],
    grad,
  );
  x.logsumexp(0).sum().backward();
  close(x.grad, [
    [0.5, 0.5],
    [0.5, 0.5],
  ]);
  close(x.softmax(0), [
    [0.5, 0.5],
    [0.5, 0.5],
  ]);
});

test("scalar dimension aliases and zero inner dimension gradients", () => {
  const x = tensor(3, grad);
  x.squeeze(0).transpose(-1, 0).sum(0).backward();
  assert.equal(x.grad.item(), 1);
  assert.equal(x.argmax(-1).item(), 0);
  assert.equal(x.mean(-1).item(), 3);
  assert.throws(() => x.argmax(1));
  const a = zeros([2, 0], grad),
    b = zeros([0, 3], grad);
  a.matmul(b).sum().backward();
  assert.deepEqual(a.grad.shape, a.shape);
  assert.deepEqual(b.grad.shape, b.shape);
});

test("int32 multiplication preserves low bits across scalar, tensor and broadcast paths", () => {
  const dtype = { dtype: "int32" };
  const x = tensor([2147483647, -2147483647], dtype);
  assert.deepEqual(x.square().toArray(), [1, 1]);
  assert.deepEqual(x.mul(x).toArray(), [1, 1]);
  assert.deepEqual(x.mul(2147483647).toArray(), [1, -1]);
  assert.deepEqual(x.mul(tensor([[2147483647], [-2147483647]], dtype)).toArray(), [[1, -1], [-1, 1]]);
  assert.equal(x.mul(0.5).dtype, "float32");
  assert.equal(x.mul(tensor(0.5, { dtype: "float64" })).toArray()[0], 1073741823.5);
});

test("division preserves finite denominator gradients at extreme scales", () => {
  for (const value of [1e200, 1e-200]) {
    const x = tensor([value], grad);
    const y = tensor([value], grad);
    x.div(y).backward();
    assert.equal(y.grad.item(), -1 / value);
  }
});

test("int32 powers preserve low bits for scalar, paired and broadcast exponents", () => {
  const ints = (values) => tensor(values, { dtype: "int32" });
  const base = ints([2147483647, 46341, 13, -31]);
  assert.deepEqual(base.pow(2).data, base.square().data);
  assert.deepEqual(base.pow(15).toArray(), [2147483647, -1942725491, 1788720133, 510534177]);
  assert.deepEqual(base.pow(ints([2, 3, 15, 20])).toArray(), [1, -1932785795, 1788720133, 211350913]);
  assert.deepEqual(base.pow(ints([[0], [100]])).toArray(), [
    [1, 1, 1, 1],
    [1, 732482801, 1851527441, 1493912449],
  ]);
  assert.deepEqual(ints([-1, -1, -2, 0, 1, 2]).pow(ints([-3, -4, -1, -1, -1, -2])).toArray(), [-1, 1, 0, 0, 1, 0]);
  assert.throws(() => base.pow(-1), /negative/i);
  assert.throws(() => base.pow(2 ** 31), /int32/i);
  assert.equal(ints([4]).pow(0.5).item(), 2);
  assert.equal(tensor(2, grad).pow(-1).item(), 0.5);
});

test("where selects integer values alongside boolean tensors", () => {
  const mask = tensor([true, false]);
  const flag = tensor([false, true]);
  const result = torch.where(mask, flag, 5);
  assert.equal(result.dtype, "int32");
  assert.deepEqual(result.toArray(), [0, 5]);
  assert.deepEqual(torch.where(mask, -3, flag).toArray(), [-3, 1]);
  assert.deepEqual(torch.where(mask, 0.5, flag).toArray(), [0.5, 1]);
  assert.equal(torch.where(mask, flag, flag).dtype, "bool");
  assert.equal(flag.maskedFill(mask, 5).dtype, "bool");
  assert.deepEqual(flag.maskedFill(mask, 5).toArray(), [1, 1]);
});

test("where snapshots row masks and accumulates gradients across repeated rows", () => {
  const mask = tensor([[[true], [true]], [[false], [true]]]);
  const x = tensor([[[1, 2, 3]], [[4, 5, 6]]], grad);
  const other = tensor([7, 8, 9], { requiresGrad: true });
  const y = torch.where(mask, x, other);
  assert.equal(y.dtype, "float64");
  assert.deepEqual(y.toArray(), [[[1, 2, 3], [1, 2, 3]], [[7, 8, 9], [4, 5, 6]]]);
  assert.deepEqual(torch.noGrad(() => torch.where(mask, x, other)).data, y.data);
  mask.copy_(mask.eq(0));
  y.backward(arange(1, 13).reshape(2, 2, 3));
  assert.deepEqual(x.grad.toArray(), [[[5, 7, 9]], [[10, 11, 12]]]);
  assert.deepEqual(other.grad.toArray(), [7, 8, 9]);
});

test("row masks reduce scalar gradients and skip nonfinite values on the inactive branch", () => {
  const mask = tensor([[true], [false]]);
  const x = tensor([[1, 2], [NaN, Infinity]], grad);
  const fill = tensor(-1, grad);
  const y = torch.where(mask, x, fill);
  assert.deepEqual(y.toArray(), [[1, 2], [-1, -1]]);
  y.backward(tensor([[Infinity, NaN], [3, 4]]));
  assert.deepEqual(x.grad.toArray(), [[Infinity, NaN], [0, 0]]);
  assert.equal(fill.grad.item(), 7);
  assert.deepEqual(zeros([2, 0]).maskedFill(mask, 7).shape, [2, 0]);
});

test("masked branches of relu and clamp remain zero with nonfinite upstream gradients", () => {
  for (const dtype of ["float32", "float64"]) {
    const x = tensor([-3, -0, 0, 4, NaN], { dtype, requiresGrad: true });
    const y = x.relu();
    assert.ok(Object.is(y.get(1), -0));
    y.backward(ones([5]));
    assert.deepEqual(x.grad.toArray(), [0, 0, 0, 1, 1]);
    x.zeroGrad();
    y.backward(tensor([Infinity, -Infinity, NaN, 3, 5]));
    assert.deepEqual(x.grad.toArray(), [0, 0, 0, 3, 5]);
    x.zeroGrad();
    x.clamp(-1, 1).backward(tensor([Infinity, 2, 3, NaN, 5]));
    assert.deepEqual(x.grad.toArray(), [0, 2, 3, 0, 0]);
    const bounds = tensor([0.1, 0.2, 0.3], { dtype, requiresGrad: true });
    bounds.clamp(0.1, 0.3).backward(tensor([Infinity, 3, 5]));
    assert.deepEqual(bounds.grad.toArray(), [0, 3, 0]);
    x.zeroGrad();
    x.abs().sum().backward();
    assert.deepEqual(x.grad.toArray(), [-1, 0, 0, 1, 0]);
  }
});

test("extrema propagate undefined gradients only in affected reduction slices", () => {
  for (const method of ["amin", "amax"]) {
    for (const dim of [0, 1]) {
      const rows = tensor([[1, NaN, 3], [4, 4, 4]], grad);
      const x = dim === 0 ? rows.T : rows;
      x[method](dim).backward(tensor([1, 6]));
      assert.deepEqual(rows.grad.toArray(), [[NaN, NaN, NaN], [2, 2, 2]]);
    }
  }
});

test("logsumexp keeps finite terms at zero gradient next to positive infinity", () => {
  const x = tensor([[Infinity, 2, 1], [-Infinity, -Infinity, -Infinity], [NaN, 1, 2]], grad);
  const y = x.logsumexp(1);
  assert.deepEqual(y.toArray(), [Infinity, -Infinity, NaN]);
  y.sum().backward();
  assert.deepEqual(x.grad.toArray(), [[NaN, 0, 0], [NaN, NaN, NaN], [NaN, NaN, NaN]]);
});

test("where and maskedFill validate scalar conversion before narrowing", () => {
  const input = tensor([1, 2], { dtype: "int32" });
  const mask = tensor([true, false]);
  for (const value of [2147483648, -2147483649]) {
    assert.throws(() => torch.where(mask, input, value), /int32/);
    assert.throws(() => torch.where(mask, value, input), /int32/);
    assert.throws(() => input.maskedFill(mask, value), /int32/);
  }
  for (const value of [Infinity, -Infinity, NaN]) {
    assert.throws(() => input.maskedFill(mask, value), /int32/);
    assert.equal(torch.where(mask, input, value).get(1), value);
  }
  assert.deepEqual(input.maskedFill(mask, -1.9).toArray(), [-1, 2]);
  assert.deepEqual(input.maskedFill(mask, -2147483648).toArray(), [-2147483648, 2]);
  assert.deepEqual(torch.where(mask, input, 2147483647).toArray(), [1, 2147483647]);
  assert.throws(() => input.to("float32").maskedFill(mask, 1e100), /float32/);
  assert.equal(input.to("float32").maskedFill(mask, Infinity).get(0), Infinity);
});
