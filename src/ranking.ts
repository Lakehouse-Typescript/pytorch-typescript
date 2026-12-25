import type { Storage } from "./tensor.js";
import { axis, numel, type Shape } from "./shape.js";

// Order ties by input position, including repeated NaNs. This makes the selected
// gradient positions reproducible across hosts and across different values of k.
function compare(a: number, b: number) {
  if (Number.isNaN(a)) return Number.isNaN(b) ? 0 : 1;
  if (Number.isNaN(b)) return -1;
  return a < b ? -1 : a > b ? 1 : 0;
}

function select(width: number, k: number, order: (a: number, b: number) => number, sorted: boolean) {
  const ids = Int32Array.from({ length: k }, (_, i) => i);
  if (k < width) {
    // Keep the worst of the current k candidates at the root of a bounded heap.
    function sink(i: number) {
      while (2 * i + 1 < k) {
        let child = 2 * i + 1;
        if (child + 1 < k && order(ids[child], ids[child + 1]) < 0) child++;
        if (order(ids[i], ids[child]) >= 0) break;
        [ids[i], ids[child]] = [ids[child], ids[i]];
        i = child;
      }
    }
    for (let i = Math.floor(k / 2) - 1; i >= 0; i--) sink(i);
    for (let i = k; i < width; i++) {
      if (order(i, ids[0]) < 0) {
        ids[0] = i;
        sink(0);
      }
    }
  }
  return sorted ? ids.sort(order) : ids;
}

export function rankedIndices(
  data: Storage,
  shape: Shape,
  dim: number,
  descending: boolean,
  k?: number,
  sorted = true,
) {
  const d = axis(dim, Math.max(1, shape.length));
  const width = shape[d] ?? 1;
  const count = k ?? width;
  if (!Number.isSafeInteger(count) || count < 0 || count > width)
    throw new RangeError("Invalid k for selected dimension");
  const dims = [...shape];
  if (shape.length) dims[d] = count;
  const indices = new Int32Array(numel(dims));
  if (!shape.length || !indices.length) return { dims, indices };
  const inner = numel(shape.slice(d + 1));
  for (let row = 0; row < data.length / width; row++) {
    const outer = Math.floor(row / inner) * inner;
    const start = outer * width + (row % inner);
    const dest = outer * count + (row % inner);
    const ids = select(
      width,
      count,
      (a, b) => {
        const cmp = compare(data[start + a * inner], data[start + b * inner]);
        return (descending ? -cmp : cmp) || a - b;
      },
      sorted,
    );
    for (let i = 0; i < count; i++) indices[dest + i * inner] = ids[i];
  }
  return { dims, indices };
}
