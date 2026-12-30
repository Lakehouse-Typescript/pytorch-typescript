import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { torch, nn, optim } from "pytorch-typescript";

import { compareSequences } from "./sequences.mjs";

const path = (name) => join(process.argv[2], name);
const load = (name) => torch.loadSafeTensors(readFileSync(path(name + ".safetensors")));
const save = (name, state) => writeFileSync(path(name + ".safetensors"), torch.saveSafeTensors(state));
const ref = load("reference");
const cases = JSON.parse(readFileSync(path("cases.json")));
const F = nn.functional;
const operations = {
  matmul: torch.matmul,
  broadcast: (x, y) => x.add(y).sin().mul(x.cos()).div(y.square().add(1)).mean([0, 2]),
  layout: (x) => x.transpose(0, 2).slice(1, 1, undefined, 2).flatten(1),
  layerNorm: (x, w, b) => F.layerNorm(x, [3, 4], w, b),
  embedding: (w, i) => F.embedding(i, w, 0),
  crossEntropy: (x, y) =>
    F.crossEntropy(x, y, { weight: torch.tensor([1, 2, 3], { dtype: x.dtype }), labelSmoothing: 0.1 }),
  softLabels: F.crossEntropy,
  bce: F.binaryCrossEntropyWithLogits,
  conv: (x, w, b) => F.conv2d(x, w, b, { stride: [2, 1], padding: [1, 2], dilation: [1, 2], groups: 2 }),
  avgPool: (x) => F.avgPool2d(x, 3, { stride: 2, padding: 1, countIncludePad: false }),
  maxPool: (x) => F.maxPool2d(x, 3, { stride: 1, padding: 1 }),
  causal: (q, k, v) => F.scaledDotProductAttention(q, k, v, { isCausal: true }),
  gather: (x, ids) => x.gather(1, ids),
  logsumexp: (x) => x.logsumexp(1),
  variance: (x) => x.variance([0, 2], 0, true),
  maskedMean: (x, mask, y) => torch.where(mask, x, y).mean(1),
  spatialMax: (x) => x.amax([1, 2], true),
  channelSum: (x) => x.sum([0, 2, 3]),
  std: (x) => x.std(1),
  softmax: (x) => x.softmax(1),
};
let checks = 0;
const errors = { float32: 0, float64: 0, int32: 0 };
function check(name, actual, expected) {
  const tolerance = expected.dtype === "int32" ? 0 : expected.dtype === "float64" ? 1e-10 : 1e-5;
  if (actual.dtype !== expected.dtype || !torch.allclose(actual, expected, tolerance, tolerance)) {
    throw new Error(
      name + " differs: " + JSON.stringify([actual.toArray(), expected.toArray()]).slice(0, 800),
    );
  }
  const values = expected.data;
  actual.data.forEach((v, i) => {
    errors[actual.dtype] = Math.max(errors[actual.dtype], Math.abs(v - values[i]));
  });
  checks++;
}
cases.forEach(([name, n], i) => {
  const get = (key) => ref[i + "." + key];
  const args = Array.from({ length: n }, (_, j) => get("x" + j));
  for (const x of args) if (x.isFloatingPoint()) x.requiresGrad_();
  if (name in optim) {
    const [p] = args;
    const opt = new optim[name]([p], {
      lr: 0.02,
      weightDecay: 0.05,
      momentum: 0.8,
      nesterov: true,
      amsgrad: name === "Adam",
    });
    for (let j = 0; j < 10; j++) {
      p.grad = get("step" + j);
      opt.step();
    }
    check(name, p, get("out"));
    return;
  }
  let y;
  if (get("indices")) {
    const x = args[0];
    const ranked = {
      topk: () => x.topk(3, 1),
      smallest: () => x.topk(2, -1, false),
      sort: () => x.sort(1, true),
      min: () => x.min(1, true),
      max: () => x.max(-1),
    }[name]();
    check(name + " indices", ranked.indices, get("indices"));
    y = ranked.values;
  } else if (name === "batchNorm") {
    const bn = new nn.BatchNorm2d(3, { dtype: args[0].dtype });
    bn.weight.copy_(args[1]);
    bn.bias.copy_(args[2]);
    args[1] = bn.weight;
    args[2] = bn.bias;
    y = bn.forward(args[0]);
  } else y = operations[name](...args);
  check(name, y, get("out"));
  y.backward(get("seed"));
  args.forEach((x, j) => {
    if (x.requiresGrad) check(name + " gradient " + j, x.grad, get("g" + j));
  });
});
const model = new nn.Sequential(
  new nn.Linear(3, 6, { dtype: "float64" }),
  new nn.Tanh(),
  new nn.Linear(6, 2, { dtype: "float64" }),
);
model.loadStateDict(load("model"));
check("prediction", model.forward(ref.input), ref.prediction);
save("restored", model.stateDict());
save("converted", { half: ref.half, bfloat: ref.bfloat, mask: ref.mask });
for (const tag of ["pre", "post"]) {
  const encoder = new nn.TransformerEncoderLayer(8, 2, {
    dimFeedforward: 12,
    dropout: 0,
    batchFirst: true,
    normFirst: tag === "pre",
    dtype: "float64",
    activation: tag === "pre" ? "geluTanh" : "relu",
  });
  const get = (key) => ref[tag + "." + key];
  encoder.loadStateDict(load(tag));
  const src = get("src").requiresGrad_();
  const result = encoder.forward(src, get("mask"), get("padding"));
  check(tag + " encoder", result, get("result"));
  result.backward(get("seed"));
  check(tag + " encoder input gradient", src.grad, get("grad"));
  for (const [key, p] of encoder.namedParameters()) check(tag + " " + key, p.grad, get(key));
}
const sequences = JSON.parse(readFileSync(path("sequences.json")));
compareSequences(sequences, ref, load, save, check);
console.log(
  cases.length + 2 + sequences.length,
  "cases,",
  checks,
  "tensor checks, maximum absolute errors",
  errors,
);
