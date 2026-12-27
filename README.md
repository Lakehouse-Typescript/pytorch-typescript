# PyTorch TypeScript — Neural networks in Node.js and browsers

Train neural networks on the CPU in TypeScript and exchange model weights with Python PyTorch using SafeTensors. Run the tensor engine on Node.js 20+ and modern browsers with JavaScript typed arrays and ES modules.

[Quick start](#quick-start) · [Gradients](#inspect-gradients) · [Resume training](#resume-training) · [Features](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/FEATURES.md) · [Training example](examples/train.mjs) ·
[Sequence training](examples/sequence.mjs) · [Streaming](examples/streaming.ts) ·
[Custom module](examples/classifier.ts) · [Reference checks](reference/README.md) · [Apache 2.0](LICENSE)

## Quick start

Install the library in a Node.js project.

```sh
npm install pytorch-typescript
```

Save the classifier below as `train.mjs` and run `node train.mjs`. It learns
XOR and prints `[0, 1, 1, 0]`. To try the weight save and reload example,
run `node node_modules/pytorch-typescript/examples/train.mjs`.

## Train a classifier

```js
import { torch, nn, optim } from "pytorch-typescript";

torch.manualSeed(42);
const x = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]);
const y = torch.tensor([0, 1, 1, 0], { dtype: "int32" });
const model = new nn.Sequential(
  new nn.Linear(2, 8), new nn.Tanh(), new nn.Linear(8, 2)
);
const optimizer = new optim.Adam(model.parameters(), { lr: 0.05 });

for (let epoch = 0; epoch < 150; epoch++) {
  optimizer.zeroGrad();
  const loss = nn.functional.crossEntropy(model.forward(x), y);
  loss.backward();
  optimizer.step();
}

model.eval();
const labels = torch.noGrad(() => model.forward(x).argmax(1));
console.log(labels.toArray()); // [0, 1, 1, 0]
```

The seed makes the initial weights repeatable. Each step clears the previous
gradients and passes raw logits to cross entropy. For prediction, `model.eval()`
switches layers such as dropout and batch normalization to evaluation mode.
The synchronous `torch.noGrad` callback also skips building a gradient graph
for the prediction.

## Train on sequences

Run `npm run demo:sequence` to train a GRU to remember the first symbol
after reading an entire sequence. The example uses different sequence lengths,
reloads the model and resumes inference from a saved hidden state.

Use `forward()` in a sequential model. To carry state between chunks, call
`forwardWithState()` on a unidirectional layer. The [streaming example](examples/streaming.ts)
checks that encoding two consecutive chunks gives the same result as a single pass.

```js
import { nn, torch } from "pytorch-typescript";

const encoder = new nn.LSTM(3, 8, { batchFirst: true }).eval();
const input = torch.randn([2, 6, 3]);
torch.noGrad(() => {
  const first = encoder.forwardWithState(input.slice(1, 0, 2));
  const last = encoder.forwardWithState(input.slice(1, 2), first.hidden, first.cell);
  console.log(last.output.shape); // [2, 4, 8]
});
```

For unequal lengths, pad on the right and pass the original lengths in batch order.
Here the second example ends after two time steps. Its final state reflects
those two inputs, and the remaining output positions are zero.

```js
import { nn, torch } from "pytorch-typescript";

const sequences = [torch.randn([5, 3]), torch.randn([2, 3])];
const batch = nn.utils.rnn.padSequence(sequences, true);
const gru = new nn.GRU(3, 8, { batchFirst: true });
const { hidden } = gru.forwardPadded(batch, [5, 2]);
const head = new nn.Linear(8, 4);
const scores = head.forward(hidden.select(0, -1)).softmax(-1);
const { values, indices } = scores.topk(2);
console.log(indices.toArray(), values.toArray());
```

## Read a single prediction

Use `get` to read a number directly from a tensor. Give one coordinate per axis.
An index of `-1` picks the last entry on that axis.

```js
import { tensor } from "pytorch-typescript";

const scores = tensor([[0.75, 0.25], [0.125, 0.875]]);
console.log(scores.get(0, 0)); // 0.75
console.log(scores.get(-1, -1)); // 0.875
```

Use `select` to keep a tensor in the gradient graph. For numerical work in
`scipy-typescript`, its `asMatrix(scores)` helper copies the scores into rows.

## Inspect gradients

```js
import { torch } from "pytorch-typescript";

const x = torch.tensor([2, 3], { requiresGrad: true });
x.square().sum().backward();
console.log(x.grad?.toArray()); // [4, 6]

x.zeroGrad();
x.sum().backward();
console.log(x.grad?.toArray()); // [1, 1]
```

Gradients accumulate on leaves. Call `zeroGrad()` before each independent
step. Use `retainGrad()` on an intermediate to inspect its gradient. For a
vector output, pass a tensor of the same shape to `backward(seed)`.

## Exchange weights with Python

Define matching layers and shapes on both sides. This Python example saves
a small model with the state names that PyTorch assigns to sequential layers.

```python
import torch
from safetensors.torch import save_file

model = torch.nn.Sequential(
    torch.nn.Linear(3, 6), torch.nn.Tanh(), torch.nn.Linear(6, 2)
)
save_file(model.state_dict(), "model.safetensors")
```

In Node.js, load the weights, predict one row and write a fresh snapshot.

```js
import { readFileSync, writeFileSync } from "node:fs";
import { torch, nn } from "pytorch-typescript";

const model = new nn.Sequential(
  new nn.Linear(3, 6), new nn.Tanh(), new nn.Linear(6, 2)
).eval();
model.loadStateDict(torch.loadSafeTensors(readFileSync("model.safetensors")));
const scores = torch.noGrad(() => model.forward(torch.tensor([[1, 2, 3]])));
console.log(scores.toArray());
writeFileSync("restored.safetensors", torch.saveSafeTensors(model.stateDict()));
```

In a browser, use `await response.arrayBuffer()` with `torch.loadSafeTensors`.
Serve the built `dist` directory over HTTP and import from `./dist/index.js`,
or use the package name in your bundler.

## Resume training

At an epoch boundary, save the model and optimizer state dictionaries separately
with `torch.saveSafeTensors`. Record the optimizer options, current learning rate,
epoch and `torch.getRngState()` alongside them. Recreate the same architecture
and optimizer with the same parameter order, load both dictionaries, then call
`torch.setRngState(savedState)` before starting the next epoch. This restores the
random sequence used by dropout and shuffled batches.

## Stop between training batches

Pass `{ batchSize: 32, signal }` to `new data.DataLoader(dataset, options)`.
Use `loader.batches({ signal })` to cancel a single epoch and reuse the same
loader for the next one. The signal on the loader applies to every epoch.
The iterator checks the signal before the first batch and between batches,
then throws the caller's reason on cancellation. Sequential loading copies
contiguous slices into each batch. Shuffled loading keeps a full permutation.

## Development

```sh
npm run typecheck
npm test
node reference/package.mjs
node reference/browser.mjs
```

The [reference suite](reference/README.md) compares values and gradients
with Python and trains a classifier on handwritten digits. Python is an
optional development tool. All runtime operations run locally in JavaScript.

### Check a tensor checkpoint

The SafeTensors fixtures cover scalar and empty tensors, offsets into a
larger byte array and exact 64-bit conversions. They also check how the
reader handles overlapping data ranges.

```sh
npm run build
node --test test/checkpoint.test.mjs
```
