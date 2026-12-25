import { Tensor, cat, full, stack } from "./tensor.js";
import { same } from "./shape.js";

/** Pad the leading time dimension and stack sequences in their original order. */
export function padSequence(
  sequences: readonly Tensor[],
  batchFirst = false,
  paddingValue = 0,
  paddingSide: "left" | "right" = "right",
) {
  if (!sequences.length) throw new RangeError("Expected at least one sequence");
  if (paddingSide !== "left" && paddingSide !== "right") throw new RangeError("Invalid padding side");
  const trailing = sequences[0].shape.slice(1);
  const dtype = sequences[0].dtype;
  let length = 0;
  for (const seq of sequences) {
    if (!seq.ndim || !same(trailing, seq.shape.slice(1)))
      throw new RangeError("Incompatible sequence shapes");
    if (seq.dtype !== dtype) throw new TypeError("Incompatible sequence dtypes");
    length = Math.max(length, seq.size(0));
  }
  return stack(
    sequences.map((seq) => {
      if (seq.size(0) === length) return seq;
      const padding = full([length - seq.size(0), ...trailing], paddingValue, { dtype });
      return cat(paddingSide === "left" ? [padding, seq] : [seq, padding]);
    }),
    batchFirst ? 0 : 1,
  );
}
