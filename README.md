# PyTorch TypeScript - Train neural networks with tensors and autograd

Train a neural network in Node.js or a browser using JavaScript typed arrays. Tensor operations and gradient calculations run on the CPU. Use SafeTensors to share model weights with PyTorch in Python.

Node.js 20+ · [`pytorch-typescript` on npm](https://www.npmjs.com/package/pytorch-typescript) · [Quick start](#quick-start) · [Install from source](#install-from-source) · [Pass a tensor to another library](#pass-a-tensor-to-another-library) · [Features](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Quick start

Install the library in a Node.js project.

```sh
npm install pytorch-typescript
```

Save the classifier below as `train.mjs` and run `node train.mjs`. It learns XOR, which gives `1` when the two inputs differ. After 150 training steps, the four predictions are `[0, 1, 1, 0]`.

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

`torch.manualSeed(42)` gives each run the same starting weights. Every step clears the old gradients, computes cross-entropy loss from the raw logits and updates the weights.

For prediction, `model.eval()` puts layers like dropout and batch normalization in evaluation mode. `torch.noGrad` pauses gradient tracking for the synchronous callback.

Run `node node_modules/pytorch-typescript/examples/train.mjs` to try saving and reloading weights.

## Pass a tensor to another library

The [unit price example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/independent-packages.md#calculate-unit-prices) supplies the observed totals as a tensor and solves the equations in SciPy. Compare the answer with the result from plain arrays.

[Sequence models](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/GUIDE.md#train-on-sequences) · [Inspect gradients](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/GUIDE.md#inspect-gradients) · [Python interoperability](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/GUIDE.md#exchange-weights-with-python) · [Resume training](https://github.com/Lakehouse-Typescript/pytorch-typescript/blob/main/GUIDE.md#resume-training) · [Reference checks](reference/README.md)

## Run the example locally

From the repository root, install dependencies with `npm ci`. Run `npm run demo` to compare loss at epochs 1 and 150. The [training example](examples/train.mjs) saves the weights, reloads them and checks the predictions against the labels.

## Install from source

From the repository root, build the package and try it in a temporary project.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
(cd "$app" && node --input-type=module -e "import { torch } from 'pytorch-typescript'; console.log(torch.tensor([2, 3]).sum().item())")
```

The two entries add up to `5`.
