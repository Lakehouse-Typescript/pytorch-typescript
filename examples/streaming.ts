import { nn, torch, type Tensor } from "pytorch-typescript";

torch.manualSeed(2026);
const encoder = new nn.LSTM(3, 8, { numLayers: 2, batchFirst: true, projSize: 4 }).eval();
type State = Pick<nn.LSTMOutput, "hidden" | "cell">;

function readChunk(input: Tensor, state?: State) {
  return torch.noGrad(() => encoder.forwardWithState(input, state?.hidden, state?.cell));
}

const input = torch.randn([2, 6, 3]);
const first = readChunk(input.slice(1, 0, 2));
const second = readChunk(input.slice(1, 2), first);
const joined = torch.cat([first.output, second.output], 1);
if (!torch.allclose(joined, readChunk(input).output)) throw new Error("Chunked output differs");

const sequences = [input.select(0, 0), input.select(0, 1).slice(0, 0, 3)];
const padded = nn.utils.rnn.padSequence(sequences, true);
const batch = torch.noGrad(() => encoder.forwardPadded(padded, [6, 3]));
const lastLayer = batch.hidden.select(0, -1);
const { indices, values } = torch.topk(lastLayer, 2);
console.log("Largest hidden features", indices.toArray(), values.toArray());
