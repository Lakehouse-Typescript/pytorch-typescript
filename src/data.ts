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

export interface DataLoaderOptions {
  batchSize?: number;
  shuffle?: boolean;
  dropLast?: boolean;
  signal?: AbortSignal;
}

export class DataLoader implements Iterable<Tensor[]> {
  readonly batchSize: number;
  constructor(
    readonly dataset: TensorDataset,
    readonly options: DataLoaderOptions = {},
  ) {
    this.batchSize = options.batchSize ?? 1;
    if (!Number.isSafeInteger(this.batchSize) || this.batchSize < 1)
      throw new RangeError("Invalid batch size");
  }
  get length() {
    const batches = this.dataset.length / this.batchSize;
    return this.options.dropLast ? Math.floor(batches) : Math.ceil(batches);
  }
  [Symbol.iterator]() {
    return this.batches();
  }
  /** Iterate one epoch with an optional cancellation scope of its own. */
  *batches({ signal: epoch }: { signal?: AbortSignal } = {}) {
    const { signal: lifetime, shuffle } = this.options;
    const signal = lifetime && epoch ? AbortSignal.any([lifetime, epoch]) : lifetime ?? epoch;
    signal?.throwIfAborted();
    const indices = shuffle ? Array.from({ length: this.dataset.length }, (_, i) => i) : undefined;
    if (indices)
      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(uniform() * (i + 1));
        [indices[i], indices[j]] = [indices[j], indices[i]];
      }
    for (let i = 0; i < this.length; i++) {
      signal?.throwIfAborted();
      const start = i * this.batchSize;
      const end = Math.min(start + this.batchSize, this.dataset.length);
      if (indices) {
        const ids = tensor(indices.slice(start, end), { dtype: "int32" });
        yield this.dataset.tensors.map((t) => t.indexSelect(0, ids));
      } else {
        yield this.dataset.tensors.map((t) => t.slice(0, start, end));
      }
    }
  }
}
