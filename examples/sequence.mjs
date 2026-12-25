import { torch, nn, optim } from "pytorch-typescript";

// A memory task. Predict the first symbol after reading the entire sequence.
torch.manualSeed(310);
const symbols = torch.eye(3);
const encode = (ids) => symbols.indexSelect(0, torch.tensor(ids, { dtype: "int32" }));
const sequences = [];
const labels = [];
for (let start = 0; start < 3; start++) {
  for (let other = 0; other < 3; other++) {
    sequences.push(encode([start, other]), encode([start, other, (other + 1) % 3]));
    labels.push(start, start);
  }
}
const lengths = sequences.map((x) => x.size(0));
const input = nn.utils.rnn.padSequence(sequences, true);
const target = torch.tensor(labels, { dtype: "int32" });

class Memory extends nn.Module {
  recurrent = new nn.GRU(3, 12, { batchFirst: true });
  classifier = new nn.Linear(12, 3);
  forward(batch, sizes) {
    const { hidden } = this.recurrent.forwardPadded(batch, sizes);
    return this.classifier.forward(hidden.select(0, -1));
  }
}

const model = new Memory();
const optimizer = new optim.Adam(model.parameters(), { lr: 0.04 });
for (let epoch = 0; epoch < 60; epoch++) {
  optimizer.zeroGrad();
  const loss = nn.functional.crossEntropy(model.forward(input, lengths), target);
  loss.backward();
  optimizer.step();
}
const restored = new Memory().eval();
restored.loadStateDict(torch.loadSafeTensors(torch.saveSafeTensors(model.stateDict())));
const guesses = torch.noGrad(() => restored.forward(input, lengths).argmax(1));
if (!torch.allclose(guesses, target)) throw new Error("Memory task failed");

// Feed one time step, then resume from the saved hidden state.
torch.noGrad(() => {
  const seq = encode([2, 0, 1]);
  const first = restored.recurrent.forwardWithState(seq.slice(0, 0, 1));
  const last = restored.recurrent.forwardWithState(seq.slice(0, 1), first.hidden);
  const scores = restored.classifier.forward(last.hidden.select(0, 0));
  const { indices, values } = scores.softmax(-1).topk(2);
  console.log("Most likely first symbols", indices.toArray(), "probabilities", values.toArray());
  if (indices.select(0, 0).item() !== 2) throw new Error("Unexpected first symbol");
});
