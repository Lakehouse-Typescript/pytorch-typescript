import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { torch, nn, optim, data } from "pytorch-typescript";

const path = (name) => join(process.argv[2], name + ".safetensors");
const { trainX, trainY, testX } = torch.loadSafeTensors(readFileSync(path("digits")));
torch.manualSeed(731);
const batches = new data.DataLoader(new data.TensorDataset(trainX, trainY), { batchSize: 64, shuffle: true });
class RowClassifier extends nn.Module {
  gru = new nn.GRU(8, 32, { batchFirst: true });
  head = new nn.Linear(32, 10);
  forward(x) {
    const { hidden } = this.gru.forwardWithState(x.reshape(-1, 8, 8));
    return this.head.forward(hidden.select(0, 0));
  }
}
const recurrent = process.argv[3] === "--gru";
const model = recurrent
  ? new RowClassifier()
  : new nn.Sequential(new nn.Linear(64, 64), new nn.ReLU(), new nn.Linear(64, 10));
const optimizer = new optim.AdamW(model.parameters(), { lr: 0.01 });
for (let epoch = 0; epoch < 25; epoch++) {
  for (const [x, y] of batches) {
    optimizer.zeroGrad();
    nn.functional.crossEntropy(model.forward(x), y).backward();
    optimizer.step();
  }
}
const logits = torch.noGrad(() => model.eval().forward(testX));
writeFileSync(path("predictions"), torch.saveSafeTensors({ logits, top3: logits.topk(3).indices }));
writeFileSync(path("classifier"), torch.saveSafeTensors(model.stateDict()));
