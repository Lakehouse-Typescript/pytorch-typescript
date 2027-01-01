// Run `npm run demo` from the repository root.

import { torch, nn, optim } from "pytorch-typescript";

torch.manualSeed(42);
const inputs = torch.tensor([
  [0, 0],
  [0, 1],
  [1, 0],
  [1, 1],
]);
const labels = torch.tensor([0, 1, 1, 0], { dtype: "int32" });
const network = () => new nn.Sequential(new nn.Linear(2, 8), new nn.Tanh(), new nn.Linear(8, 2));
const model = network();
const optimizer = new optim.Adam(model.parameters(), { lr: 0.05 });
const criterion = new nn.CrossEntropyLoss();
for (let epoch = 0; epoch < 150; epoch++) {
  optimizer.zeroGrad();
  const loss = criterion.forward(model.forward(inputs), labels);
  loss.backward();
  optimizer.step();
  if (epoch === 0 || epoch === 149) console.log("Epoch", epoch + 1, "loss", loss.item());
}

const bytes = torch.saveSafeTensors(model.stateDict());
const restored = network().eval();
restored.loadStateDict(torch.loadSafeTensors(bytes));
const predictions = torch.noGrad(() => restored.forward(inputs).argmax(1));
console.log("Predictions", predictions.toArray());
if (!torch.allclose(predictions, labels)) throw new Error("Unexpected predictions");
