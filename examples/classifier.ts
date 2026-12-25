import { nn, optim, torch, type Tensor } from "pytorch-typescript";

class Classifier extends nn.Module {
  readonly hidden = new nn.Linear(2, 8);
  readonly output = new nn.Linear(8, 2);

  forward(input: Tensor) {
    return this.output.forward(this.hidden.forward(input).relu());
  }
}

torch.manualSeed(58);
const model = new Classifier();
const optimizer = new optim.AdamW(model.parameters(), { lr: 0.04 });
const dataset = new torch.data.TensorDataset(
  torch.tensor([
    [-1, -1],
    [-2, 0],
    [1, 1],
    [2, 0],
  ]),
  torch.tensor([0, 0, 1, 1], { dtype: "int32" }),
);
const batches = new torch.data.DataLoader(dataset, { batchSize: 2, shuffle: true });
for (let epoch = 0; epoch < 30; epoch++) {
  for (const [x, y] of batches) {
    optimizer.zeroGrad();
    nn.functional.crossEntropy(model.forward(x), y).backward();
    optimizer.step();
  }
}
model.eval();
const predicted = torch.noGrad(() =>
  model
    .forward(
      torch.tensor([
        [-1, 0],
        [1, 0],
      ]),
    )
    .argmax(1),
);
console.log(predicted.toArray());
