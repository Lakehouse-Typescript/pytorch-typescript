import { Tensor, tensor } from "./tensor.js";
import { uniform } from "./random.js";

export class TensorDataset {
  readonly tensors: readonly Tensor[];
  readonly length: number;
  constructor(...tensors: Tensor[]) {
    if (!tensors.length || tensors.some((x) => x.size(0) !== tensors[0].size(0)))
      throw new RangeError("Dataset lengths differ");
    this.tensors = Object.freeze(tensors);
    this.length = tensors[0].size(0);
  }
  get(index: number) {
    return this.tensors.map((t) => t.select(0, index));
  }
}

export class DataLoader implements Iterable<Tensor[]> {
  readonly batchSize: number;
  constructor(
    readonly dataset: TensorDataset,
    readonly options: { batchSize?: number; shuffle?: boolean; dropLast?: boolean } = {},
  ) {
    this.batchSize = options.batchSize ?? 1;
    if (!Number.isSafeInteger(this.batchSize) || this.batchSize < 1)
      throw new RangeError("Invalid batch size");
  }
  get length() {
    const batches = this.dataset.length / this.batchSize;
    return this.options.dropLast ? Math.floor(batches) : Math.ceil(batches);
  }
  *[Symbol.iterator]() {
    const indices = Array.from({ length: this.dataset.length }, (_, i) => i);
    if (this.options.shuffle)
      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(uniform() * (i + 1));
        [indices[i], indices[j]] = [indices[j], indices[i]];
      }
    for (let i = 0; i < this.length; i++) {
      const ids = tensor(indices.slice(i * this.batchSize, (i + 1) * this.batchSize), { dtype: "int32" });
      yield this.dataset.tensors.map((t) => t.indexSelect(0, ids));
    }
  }
}
