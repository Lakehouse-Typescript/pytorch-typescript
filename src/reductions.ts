import { numel, project, type ReductionLayout, type Shape } from "./shape.js";
import type { Storage } from "./tensor.js";

// Collapse the last run of kept or reduced axes. In [batch, time, features]
// reduced over time, each input row adds to one contiguous row of features.
// In [batch, channels, height, width] reduced over batch and space, a whole
// image plane contributes to a single channel. Both visit values in input order.
export function reduceBlocks(
  input: Storage,
  shape: Shape,
  { axes, reduced, shape: output, count }: ReductionLayout,
  kind: "sum" | "mean" | "max" | "min",
) {
  let split = axes[axes.length - 1] + 1;
  const step = split === shape.length ? 0 : 1;
  if (step === 0) {
    for (let i = axes.length - 1; i >= 0 && axes[i] === split - 1; i--) {
      split--;
    }
  }
  const width = input.length ? numel(shape.slice(split)) : 1;
  const rowIndex = project(shape.slice(0, split), reduced.slice(0, split));
  const start = (row: number) => step ? rowIndex(row) * width : rowIndex(row);
  const out = new Float64Array(numel(output));
  const extreme = kind === "max" || kind === "min";
  if (extreme) {
    out.fill(kind === "max" ? -Infinity : Infinity);
  }
  for (let i = 0, row = 0; i < input.length; row++) {
    let j = start(row);
    const end = i + width;
    if (kind === "max") {
      for (; i < end; i++, j += step) {
        out[j] = Math.max(out[j], input[i]);
      }
    } else if (kind === "min") {
      for (; i < end; i++, j += step) {
        out[j] = Math.min(out[j], input[i]);
      }
    } else {
      for (; i < end; i++, j += step) {
        out[j] += input[i];
      }
    }
  }
  if (kind === "mean") {
    for (let i = 0; i < out.length; i++) {
      out[i] /= count;
    }
  }

  function backward(g: Float64Array) {
    // This is a single-parent operation. Scale each upstream value once
    // before broadcasting it back to all the input rows that used it.
    if (extreme) {
      const ties = new Float64Array(out.length);
      for (let i = 0, row = 0; i < input.length; row++) {
        for (let j = start(row), end = i + width; i < end; i++, j += step) {
          ties[j] += Number(input[i] === out[j]);
        }
      }
      for (let j = 0; j < g.length; j++) {
        g[j] /= ties[j];
      }
    } else if (kind === "mean") {
      for (let j = 0; j < g.length; j++) {
        g[j] /= count;
      }
    }
    const grad = new Float64Array(input.length);
    for (let i = 0, row = 0; i < grad.length; row++) {
      let j = start(row);
      const end = i + width;
      if (extreme) {
        for (; i < end; i++, j += step) {
          grad[i] = g[j] * Number(input[i] === out[j]);
        }
      } else if (step === 0) {
        grad.fill(g[j], i, end);
        i = end;
      } else {
        for (; i < end; i++, j++) {
          grad[i] = g[j];
        }
      }
    }
    return grad;
  }
  return { out, backward };
}
