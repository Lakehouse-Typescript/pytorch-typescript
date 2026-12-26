import { Module, Parameter, type FloatType } from "./module.js";
import { Tensor, isGradEnabled, rand, zeros, stack, cat, tensor, where } from "./tensor.js";
import { same, type Shape } from "./shape.js";
import { dropout, linear } from "./functional.js";

type Kind = "rnn" | "gru" | "lstm";
export interface CellOptions {
  bias?: boolean;
  dtype?: FloatType;
}
export interface RecurrentOptions extends CellOptions {
  batchFirst?: boolean;
  numLayers?: number;
  bidirectional?: boolean;
  dropout?: number;
}
export interface RNNOptions extends RecurrentOptions {
  nonlinearity?: "tanh" | "relu";
}
export interface LSTMOptions extends RecurrentOptions {
  projSize?: number;
}
export interface RecurrentOutput {
  output: Tensor;
  hidden: Tensor;
}
export interface LSTMOutput extends RecurrentOutput {
  cell: Tensor;
}
export interface RecurrentWeights {
  readonly weightIH: Parameter;
  readonly weightHH: Parameter;
  readonly biasIH?: Parameter;
  readonly biasHH?: Parameter;
  readonly weightHR?: Parameter;
}

function positive(n: number, name: string) {
  if (!Number.isSafeInteger(n) || n <= 0) throw new RangeError(`Expected positive integer ${name}`);
}

function makeWeights(
  kind: Kind,
  input: number,
  hidden: number,
  options: CellOptions,
  projSize = 0,
): RecurrentWeights {
  const gates = hidden * (kind === "lstm" ? 4 : kind === "gru" ? 3 : 1);
  const init = (...shape: number[]) =>
    new Parameter(rand(shape, { dtype: options.dtype }).mul(2).sub(1).div(Math.sqrt(hidden)));
  return Object.freeze({
    weightIH: init(gates, input),
    weightHH: init(gates, projSize || hidden),
    biasIH: options.bias === false ? undefined : init(gates),
    biasHH: options.bias === false ? undefined : init(gates),
    weightHR: projSize ? init(projSize, hidden) : undefined,
  });
}

function entries(w: RecurrentWeights, suffix: string): [string, Parameter][] {
  const params: [string, Parameter][] = [
    ["weight_ih" + suffix, w.weightIH],
    ["weight_hh" + suffix, w.weightHH],
  ];
  if (w.biasIH && w.biasHH) params.push(["bias_ih" + suffix, w.biasIH], ["bias_hh" + suffix, w.biasHH]);
  if (w.weightHR) params.push(["weight_hr" + suffix, w.weightHR]);
  return params;
}

function validateInput(x: Tensor, size: number, rank: number, dtype: FloatType) {
  if ((x.ndim !== rank && x.ndim !== rank + 1) || x.size(-1) !== size) {
    throw new RangeError(`Expected rank ${rank} or ${rank + 1} input ending in ${size} features`);
  }
  if (x.dtype !== dtype) throw new TypeError(`Expected ${dtype} input`);
}

function initial(x: Tensor | undefined, shape: Shape, dtype: FloatType, name: string) {
  if (!x) return zeros(shape, { dtype });
  if (!same(x.shape, shape)) throw new RangeError(`Expected ${name} shape [${shape}], got [${x.shape}]`);
  if (x.dtype !== dtype) throw new TypeError(`Expected ${dtype} ${name}`);
  return x;
}

export type SequenceLengths = readonly number[] | Tensor;

function validSteps(x: Tensor, lengths: SequenceLengths) {
  if (x.ndim !== 3) throw new RangeError("Expected a batched sequence");
  if (lengths instanceof Tensor && (lengths.ndim !== 1 || lengths.dtype === "bool")) {
    throw new RangeError("Expected a vector of sequence lengths");
  }
  const sizes = lengths instanceof Tensor ? Array.from(lengths.data) : lengths;
  if (sizes.length !== x.size(1) || sizes.some((n) => !Number.isSafeInteger(n) || n < 1 || n > x.size(0))) {
    throw new RangeError("Expected one positive length per batch item within the time dimension");
  }
  const lens = tensor(sizes, { dtype: "int32" }).unsqueeze(-1);
  return Array.from({ length: x.size(0) }, (_, i) => lens.gt(i));
}

interface Step {
  hidden: Tensor;
  cell?: Tensor;
}

// Without a graph we can read the packed gates directly. Round at the same
// boundaries as the separate tensor operations, including before activations.
function inferGates(kind: "gru" | "lstm", input: Tensor, recurrent: Tensor, previous: Step): Step {
  const state = kind === "gru" ? previous.hidden : previous.cell!;
  const width = state.size(-1);
  const dtype = state.dtype;
  const round = dtype === "float32" ? Math.fround : (x: number) => x;
  const sigmoid = (x: number) => round(1 / (1 + Math.exp(-round(x))));
  const a = input.raw,
    b = recurrent.raw,
    prev = state.raw;
  const hidden = zeros(state.shape, { dtype });

  if (kind === "gru") {
    for (let row = 0; row < prev.length; row += width) {
      for (let j = 0; j < width; j++) {
        const i = row + j,
          r = 3 * row + j,
          z = r + width,
          n = z + width;
        const reset = sigmoid(a[r] + b[r]);
        const update = sigmoid(a[z] + b[z]);
        const candidate = round(Math.tanh(round(a[n] + round(reset * b[n]))));
        hidden.raw[i] = candidate + round(update * round(prev[i] - candidate));
      }
    }
    return { hidden };
  }

  const cell = zeros(state.shape, { dtype });
  for (let row = 0; row < prev.length; row += width) {
    for (let j = 0; j < width; j++) {
      const pos = row + j,
        i = 4 * row + j,
        f = i + width,
        g = f + width,
        o = g + width;
      const forget = sigmoid(a[f] + b[f]);
      const write = sigmoid(a[i] + b[i]);
      const candidate = round(Math.tanh(round(a[g] + b[g])));
      cell.raw[pos] = round(forget * prev[pos]) + round(write * candidate);
      hidden.raw[pos] = sigmoid(a[o] + b[o]) * round(Math.tanh(cell.raw[pos]));
    }
  }
  return { hidden, cell };
}

// The input projection is independent of the previous state. Sequence modules
// compute it once for the entire layer, and read the recurrent weights directly in their native layout.
function transition(kind: Kind, w: RecurrentWeights, activation: "tanh" | "relu") {
  const projection = w.weightHR;
  return (input: Tensor, previous: Step): Step => {
    let h = previous.hidden.matmulTransposed(w.weightHH);
    if (w.biasHH) h = h.add(w.biasHH);
    if (kind !== "rnn" && !isGradEnabled()) {
      const next = inferGates(kind, input, h, previous);
      if (projection) next.hidden = next.hidden.matmulTransposed(projection);
      return next;
    }
    if (kind === "gru") {
      const [ir, iz, inn] = input.chunk(3, -1);
      const [hr, hz, hn] = h.chunk(3, -1);
      const reset = ir.add(hr).sigmoid();
      const update = iz.add(hz).sigmoid();
      // PyTorch applies reset after the hidden projection, including its bias.
      const candidate = inn.add(reset.mul(hn)).tanh();
      return { hidden: candidate.add(update.mul(previous.hidden.sub(candidate))) };
    }
    const gates = input.add(h);
    if (kind === "rnn") return { hidden: activation === "relu" ? gates.relu() : gates.tanh() };
    const [i, f, g, o] = gates.chunk(4, -1);
    const cell = f.sigmoid().mul(previous.cell!).add(i.sigmoid().mul(g.tanh()));
    const hidden = o.sigmoid().mul(cell.tanh());
    return { hidden: projection ? hidden.matmulTransposed(projection) : hidden, cell };
  };
}

class Cell extends Module {
  readonly weights: RecurrentWeights;
  readonly dtype: FloatType;
  protected constructor(
    private readonly kind: Kind,
    readonly inputSize: number,
    readonly hiddenSize: number,
    options: CellOptions,
    private readonly activation: "tanh" | "relu" = "tanh",
  ) {
    super();
    positive(inputSize, "inputSize");
    positive(hiddenSize, "hiddenSize");
    if (!["relu", "tanh"].includes(activation)) throw new RangeError("Invalid RNN nonlinearity");
    this.dtype = options.dtype ?? "float32";
    this.weights = makeWeights(kind, inputSize, hiddenSize, options);
  }
  protected override localParameters() {
    return [...super.localParameters(), ...entries(this.weights, "")];
  }
  protected step(input: Tensor, hidden?: Tensor, cell?: Tensor) {
    validateInput(input, this.inputSize, 1, this.dtype);
    const shape = [...input.shape.slice(0, -1), this.hiddenSize];
    const h = initial(hidden, shape, this.dtype, "hidden state");
    const c = this.kind === "lstm" ? initial(cell, shape, this.dtype, "cell state") : undefined;
    const projected = linear(input, this.weights.weightIH, this.weights.biasIH);
    return transition(this.kind, this.weights, this.activation)(projected, { hidden: h, cell: c });
  }
  forward(input: Tensor, hidden?: Tensor) {
    return this.step(input, hidden).hidden;
  }
}

export class RNNCell extends Cell {
  constructor(
    inputSize: number,
    hiddenSize: number,
    options: CellOptions & Pick<RNNOptions, "nonlinearity"> = {},
  ) {
    super("rnn", inputSize, hiddenSize, options, options.nonlinearity);
  }
}
export class GRUCell extends Cell {
  constructor(inputSize: number, hiddenSize: number, options: CellOptions = {}) {
    super("gru", inputSize, hiddenSize, options);
  }
}
export class LSTMCell extends Cell {
  constructor(inputSize: number, hiddenSize: number, options: CellOptions = {}) {
    super("lstm", inputSize, hiddenSize, options);
  }
  forwardWithState(input: Tensor, hidden?: Tensor, cell?: Tensor) {
    const next = this.step(input, hidden, cell);
    return { hidden: next.hidden, cell: next.cell! };
  }
  override forward(input: Tensor, hidden?: Tensor, cell?: Tensor) {
    return this.forwardWithState(input, hidden, cell).hidden;
  }
}

abstract class Recurrent extends Module {
  readonly weights: readonly RecurrentWeights[];
  readonly dtype: FloatType;
  readonly numLayers: number;
  readonly batchFirst: boolean;
  readonly bidirectional: boolean;
  readonly dropout: number;
  readonly outputSize: number;
  protected constructor(
    private readonly kind: Kind,
    readonly inputSize: number,
    readonly hiddenSize: number,
    options: RecurrentOptions,
    private readonly activation: "tanh" | "relu" = "tanh",
    readonly projSize = 0,
  ) {
    super();
    this.dtype = options.dtype ?? "float32";
    this.numLayers = options.numLayers ?? 1;
    this.batchFirst = options.batchFirst ?? false;
    this.bidirectional = options.bidirectional ?? false;
    this.dropout = options.dropout ?? 0;
    positive(inputSize, "inputSize");
    positive(hiddenSize, "hiddenSize");
    positive(this.numLayers, "numLayers");
    if (!["relu", "tanh"].includes(activation)) throw new RangeError("Invalid RNN nonlinearity");
    if (!(this.dropout >= 0 && this.dropout <= 1)) throw new RangeError("Invalid dropout probability");
    if (!Number.isSafeInteger(projSize) || projSize < 0 || projSize >= hiddenSize)
      throw new RangeError("Expected 0 <= projSize < hiddenSize");
    const directions = this.bidirectional ? 2 : 1;
    this.outputSize = (projSize || hiddenSize) * directions;
    this.weights = Object.freeze(
      Array.from({ length: this.numLayers * directions }, (_, i) =>
        makeWeights(kind, i < directions ? inputSize : this.outputSize, hiddenSize, options, projSize),
      ),
    );
  }

  protected override localParameters() {
    const params = super.localParameters();
    this.weights.forEach((w, i) => {
      const layer = this.bidirectional ? Math.floor(i / 2) : i;
      const suffix = "_l" + layer + (this.bidirectional && i % 2 ? "_reverse" : "");
      params.push(...entries(w, suffix));
    });
    return params;
  }

  protected run(input: Tensor, hidden?: Tensor, cell?: Tensor, lengths?: SequenceLengths) {
    validateInput(input, this.inputSize, 2, this.dtype);
    const transpose = input.ndim === 3 && this.batchFirst;
    let x = transpose ? input.transpose(0, 1) : input;
    const length = x.size(0);
    if (!length) throw new RangeError("Expected at least one time step");
    const masks = lengths === undefined ? undefined : validSteps(x, lengths);
    // Mask before matrix multiplication so even nonfinite padding contributes zero to weight gradients.
    if (masks) x = where(stack(masks), x, 0);
    const prefix = [this.weights.length, ...x.shape.slice(1, -1)];
    const h0 = initial(hidden, [...prefix, this.projSize || this.hiddenSize], this.dtype, "hidden state");
    const c0 =
      this.kind === "lstm"
        ? initial(cell, [...prefix, this.hiddenSize], this.dtype, "cell state")
        : undefined;
    const finalH: Tensor[] = [],
      finalC: Tensor[] = [];
    const directions = this.bidirectional ? 2 : 1;
    for (let layer = 0; layer < this.numLayers; layer++) {
      const outputs: Tensor[] = [];
      for (let dir = 0; dir < directions; dir++) {
        const index = layer * directions + dir;
        const w = this.weights[index];
        const inputs = linear(x, w.weightIH, w.biasIH);
        const step = transition(this.kind, w, this.activation);
        let state: Step = { hidden: h0.select(0, index), cell: c0?.select(0, index) };
        const sequence = new Array<Tensor>(length);
        for (let t = 0; t < length; t++) {
          const pos = dir ? length - 1 - t : t;
          const next = step(inputs.select(0, pos), state);
          const active = masks?.[pos];
          state = active
            ? {
                hidden: where(active, next.hidden, state.hidden),
                cell: next.cell ? where(active, next.cell, state.cell!) : undefined,
              }
            : next;
          sequence[pos] = active ? where(active, state.hidden, 0) : state.hidden;
        }
        outputs.push(stack(sequence));
        finalH.push(state.hidden);
        if (state.cell) finalC.push(state.cell);
      }
      x = directions === 1 ? outputs[0] : cat(outputs, -1);
      if (layer + 1 < this.numLayers) x = dropout(x, this.dropout, this.training);
    }
    return {
      output: transpose ? x.transpose(0, 1) : x,
      hidden: stack(finalH),
      cell: finalC.length ? stack(finalC) : undefined,
    };
  }
  forwardPadded(input: Tensor, lengths: SequenceLengths, hidden?: Tensor): RecurrentOutput {
    const { output, hidden: next } = this.run(input, hidden, undefined, lengths);
    return { output, hidden: next };
  }
  forwardWithState(input: Tensor, hidden?: Tensor): RecurrentOutput {
    const result = this.run(input, hidden);
    return { output: result.output, hidden: result.hidden };
  }
  forward(input: Tensor, hidden?: Tensor) {
    return this.forwardWithState(input, hidden).output;
  }
}

export class RNN extends Recurrent {
  constructor(inputSize: number, hiddenSize: number, options: RNNOptions = {}) {
    super("rnn", inputSize, hiddenSize, options, options.nonlinearity);
  }
}
export class GRU extends Recurrent {
  constructor(inputSize: number, hiddenSize: number, options: RecurrentOptions = {}) {
    super("gru", inputSize, hiddenSize, options);
  }
}
export class LSTM extends Recurrent {
  constructor(inputSize: number, hiddenSize: number, options: LSTMOptions = {}) {
    super("lstm", inputSize, hiddenSize, options, "tanh", options.projSize);
  }
  override forwardPadded(
    input: Tensor,
    lengths: SequenceLengths,
    hidden?: Tensor,
    cell?: Tensor,
  ): LSTMOutput {
    const result = this.run(input, hidden, cell, lengths);
    return { output: result.output, hidden: result.hidden, cell: result.cell! };
  }
  override forwardWithState(input: Tensor, hidden?: Tensor, cell?: Tensor): LSTMOutput {
    const result = this.run(input, hidden, cell);
    return { output: result.output, hidden: result.hidden, cell: result.cell! };
  }
  override forward(input: Tensor, hidden?: Tensor, cell?: Tensor) {
    return this.forwardWithState(input, hidden, cell).output;
  }
}
