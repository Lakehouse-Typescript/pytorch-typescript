# PyTorch TypeScript — Train neural networks in Node.js and browsers

Build tensors, compute gradients and train neural networks on the CPU with JavaScript typed arrays. Exchange model weights with Python PyTorch through SafeTensors.

Node.js 20+ · [`pytorch-typescript` on npm](https://www.npmjs.com/package/pytorch-typescript) · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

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

[Sequence models](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/GUIDE.md#train-on-sequences) · [Inspect gradients](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/GUIDE.md#inspect-gradients) · [Python interoperability](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/GUIDE.md#exchange-weights-with-python) · [Resume training](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/GUIDE.md#resume-training) · [Reference checks](reference/README.md)
