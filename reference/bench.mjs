// Run after npm run build. An optional path points at the baseline's dist/index.js.
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { strict as assert } from "node:assert";
import * as current from "../dist/index.js";

const baseline = process.argv[2] ? await import(pathToFileURL(resolve(process.argv[2]))) : null;
const samples = Number(process.env.SAMPLES ?? 9);
const warmup = Number(process.env.WARMUP ?? 8);
const filter = new RegExp(process.env.FILTER ?? ".");
const clock = process.threadCpuUsage ?? process.cpuUsage;
assert(Number.isSafeInteger(samples) && samples > 0, "SAMPLES must be a positive integer");
assert(Number.isSafeInteger(warmup) && warmup >= 0, "WARMUP must be a nonnegative integer");
const median = (xs) => {
  const sorted = [...xs].sort((a, b) => a - b);
  const middle = Math.floor(xs.length / 2);
  return xs.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};
const workloads = [
  [
    "matmul",
    [128, 128],
    ({ torch }) => {
      const b = torch.randn([128, 128], { requiresGrad: true });
      return { forward: (x) => x.matmul(b), parameters: () => [b] };
    },
  ],
  [
    "elementwise",
    [128, 256],
    ({ torch }) => {
      const bias = torch.randn([256], { requiresGrad: true });
      return { forward: (x) => x.add(bias).relu().mul(0.25).mean(-1), parameters: () => [bias] };
    },
  ],
  [
    "amax",
    [256, 512],
    () => ({ forward: (x) => x.amax(-1), parameters: () => [] }),
  ],
  [
    "amin",
    [32, 64, 64],
    () => ({ forward: (x) => x.amin([1, 2]), parameters: () => [] }),
  ],
  [
    "mean-time",
    [16, 64, 128],
    () => ({ forward: (x) => x.mean(1), parameters: () => [] }),
  ],
  [
    "amax-spatial",
    [4, 16, 16, 128],
    () => ({ forward: (x) => x.amax([1, 2]), parameters: () => [] }),
  ],
  [
    "sum-channel",
    [8, 16, 32, 32],
    () => ({ forward: (x) => x.sum([0, 2, 3]), parameters: () => [] }),
  ],
  ...["mask-rows", "masked-mean"].map((name) => [
    name,
    [16, 64, 128],
    ({ torch }) => {
      const lengths = torch.arange(16, 64, 3).reshape(16, 1);
      const padding = torch.arange(64).ge(lengths).unsqueeze(-1);
      const mask = (x) => x.maskedFill(padding, 0);
      const forward = name === "mask-rows" ? mask : (x) => mask(x).sum(1).div(lengths);
      return { forward, parameters: () => [] };
    },
  ]),
  [
    "dense",
    [64, 64],
    ({ nn }) => new nn.Sequential(new nn.Linear(64, 128), new nn.ReLU(), new nn.Linear(128, 10)),
  ],
  ...[
    [256, 10],
    [64, 4096],
  ].map(([batch, classes]) => [
    "xent" + classes,
    [batch, classes],
    ({ torch, nn }) => {
      const target = torch.tensor(Int32Array.from({ length: batch }, (_, i) => (i * 17) % classes));
      return { forward: (x) => nn.functional.crossEntropy(x, target), parameters: () => [] };
    },
  ]),
  [
    "bce",
    [64, 4096],
    ({ torch, nn }) => {
      const target = torch.rand([64, 4096]).ge(0.5).to("float32");
      return { forward: (x) => nn.functional.binaryCrossEntropyWithLogits(x, target), parameters: () => [] };
    },
  ],
  ["conv", [2, 8, 16, 16], ({ nn }) => new nn.Conv2d(8, 16, 3, { padding: 1 })],
  ["gru", [32, 8, 8], ({ nn }) => new nn.GRU(8, 32, { batchFirst: true })],
  ["lstm", [8, 16, 16], ({ nn }) => new nn.LSTM(16, 32, { batchFirst: true })],
  ["batchnorm1d", [256, 512], ({ nn }) => new nn.BatchNorm1d(512)],
  ["batchnorm1d-ncl", [16, 64, 128], ({ nn }) => new nn.BatchNorm1d(64)],
  ["batchnorm2d", [8, 64, 32, 32], ({ nn }) => new nn.BatchNorm2d(64)],
  ["layernorm", [8, 64, 256], ({ nn }) => new nn.LayerNorm(256)],
  ...["causal", "attention", "padded"].map((name) => [
    name,
    [2, 4, 256, 32],
    ({ nn, torch }) => {
      const k = torch.randn([2, 4, 256, 32], { requiresGrad: true });
      const v = torch.randn(k.shape, { requiresGrad: true });
      const options = { isCausal: name === "causal" };
      if (name === "padded") {
        const padding = torch.arange(256).ge(torch.tensor([128, 192]).reshape(2, 1, 1, 1));
        options.attnMask = torch.zeros(padding.shape).maskedFill(padding, -Infinity);
      }
      return {
        forward: (x) => nn.functional.scaledDotProductAttention(x, k, v, options),
        parameters: () => [k, v],
      };
    },
  ]),
  [
    "encoder",
    [4, 16, 32],
    ({ nn }) => new nn.TransformerEncoderLayer(32, 4, { dimFeedforward: 64, batchFirst: true, dropout: 0 }),
  ],
];
function fixture(lib, [name, shape, make], training) {
  const { torch, optim, nn } = lib;
  torch.manualSeed(736);
  const input = torch.randn(shape, { requiresGrad: training });
  const net = make(lib);
  net.train?.(training);
  const params = net.parameters();
  const optimizer = params.length ? new optim.AdamW(params, { lr: 0.001 }) : null;
  const target = torch.tensor(
    Array.from({ length: shape[0] }, (_, x) => x % 10),
    { dtype: "int32" },
  );
  const infer = () => net.forward(input);
  function step() {
    if (!training) return torch.noGrad(infer);
    optimizer?.zeroGrad();
    input.zeroGrad();
    const y = infer();
    const loss = name === "dense"
      ? nn.functional.crossEntropy(y, target)
      : name === "bce" || name.startsWith("xent")
        ? y
        : y.square().mean();
    loss.backward();
    optimizer?.step();
    return y;
  }
  const output = step();
  const tensors = training ? [output, input.grad, ...params.map((p) => p.grad), ...params] : [output];
  if (name.startsWith("batchnorm")) tensors.push(net.runningMean, net.runningVar, net.numBatchesTracked);
  return { step, tensors };
}

function verify(name, a, b) {
  assert.equal(a.length, b.length);
  for (let i = 0; i < a.length; i++) {
    assert.deepEqual(a[i].shape, b[i].shape);
    assert.equal(a[i].dtype, b[i].dtype);
    const x = a[i].data,
      y = b[i].data;
    for (let j = 0; j < x.length; j++) {
      if (!Number.isFinite(x[j]) || x[j] !== y[j]) {
        throw new Error(`${name} tensor ${i} differs at ${j}: ${x[j]} vs ${y[j]}`);
      }
    }
  }
}
function measure(step, iterations) {
  const start = clock(),
    t = performance.now();
  for (let i = 0; i < iterations; i++) step();
  const elapsed = performance.now() - t,
    cpu = clock(start);
  return [(cpu.user + cpu.system) / 1000 / iterations, elapsed / iterations];
}
const verifyOnly = Boolean(process.env.VERIFY_ONLY);
if (verifyOnly) assert(baseline, "Supply the baseline dist/index.js to verify both builds");
if (!verifyOnly) {
  console.log(
    process.version,
    process.threadCpuUsage ? "thread CPU" : "process CPU",
    samples,
    "samples, medians in ms per step",
  );
  console.log(
    "workload            steps    CPU ms   wall ms" +
      (baseline ? "   base CPU   base wall   CPU gain   wall gain" : ""),
  );
}
let count = 0;
for (const workload of workloads)
  for (const training of [false, true]) {
    const name = workload[0] + (training ? " train" : " infer");
    if (!filter.test(name)) continue;
    count++;
    const pair = [current, ...(baseline ? [baseline] : [])].map((lib) => fixture(lib, workload, training));
    if (baseline) verify(name, pair[1].tensors, pair[0].tensors);
    if (verifyOnly) continue;
    for (const item of pair) item.tensors = [];
    for (let i = 0; i < warmup; i++) for (const item of pair) item.step();
    // Keep optimizer updates aligned and measure several clock ticks even on fast CPUs.
    let iterations = 1;
    while (iterations < 64) {
      const fastest = Math.min(...pair.map((item) => measure(item.step, iterations)[0] * iterations));
      if (fastest >= 10) break;
      iterations *= 2;
    }
    const results = pair.map(() => []);
    for (let i = 0; i < samples; i++) {
      for (let j = 0; j < pair.length; j++) {
        const k = (i + j) % pair.length;
        results[k].push(measure(pair[k].step, iterations));
      }
    }
    const stats = results.map((rows) => [0, 1].map((i) => median(rows.map((row) => row[i]))));
    const gains = baseline ? stats[1].map((v, i) => v / stats[0][i]) : [];
    console.log(
      name.padEnd(17),
      String(iterations).padStart(6),
      ...stats.flat().map((v) => v.toFixed(3).padStart(9)),
      ...gains.map((v) => (v.toFixed(2) + "x").padStart(10)),
    );
  }
assert(count > 0, "FILTER matched zero workloads");
if (baseline)
  console.log(
    count,
    "workloads matched for every output and, in training, input gradient, parameter gradient and updated parameter.",
  );
