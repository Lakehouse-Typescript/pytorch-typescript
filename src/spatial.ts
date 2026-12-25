import { Tensor } from "./tensor.js";
import { numel, same } from "./shape.js";

export type Pair = number | readonly [number, number];
export function pair(value: Pair, min = 1): readonly [number, number] {
  const p = typeof value === "number" ? ([value, value] as const) : value;
  if (p.length !== 2 || p.some((n) => !Number.isSafeInteger(n) || n < min))
    throw new RangeError("Invalid spatial dimensions");
  return p;
}
export interface ConvOptions {
  stride?: Pair;
  padding?: Pair;
  dilation?: Pair;
  groups?: number;
}
export interface PoolOptions {
  stride?: Pair;
  padding?: Pair;
  countIncludePad?: boolean;
}

function windows(x: Tensor, kernel: Pair, options: ConvOptions) {
  if (x.ndim !== 3 && x.ndim !== 4) throw new RangeError("Expected CHW or NCHW input");
  const [c, h, w] = x.shape.slice(-3);
  const [kh, kw] = pair(kernel),
    [sh, sw] = pair(options.stride ?? 1);
  const [ph, pw] = pair(options.padding ?? 0, 0),
    [dh, dw] = pair(options.dilation ?? 1);
  const oh = Math.floor((h + 2 * ph - dh * (kh - 1) - 1) / sh) + 1;
  const ow = Math.floor((w + 2 * pw - dw * (kw - 1) - 1) / sw) + 1;
  if (oh < 1 || ow < 1 || !c || !h || !w) throw new RangeError("Invalid input or kernel size");
  const batch = x.ndim === 4 ? x.size(0) : 1;
  const shape = (channels: number) => [...x.shape.slice(0, -3), channels, oh, ow];
  function visit(pos: number, fn: (spatial: number, kernel: number) => void) {
    const y = Math.floor(pos / ow) * sh - ph,
      z = (pos % ow) * sw - pw;
    for (let r = 0; r < kh; r++) {
      const row = y + r * dh;
      if (row < 0 || row >= h) continue;
      for (let s = 0; s < kw; s++) {
        const col = z + s * dw;
        if (col >= 0 && col < w) fn(row * w + col, r * kw + s);
      }
    }
  }
  return { batch, c, area: h * w, positions: oh * ow, k: kh * kw, shape, visit };
}

export function conv2d(x: Tensor, weight: Tensor, bias?: Tensor, options: ConvOptions = {}) {
  if (weight.ndim !== 4) throw new RangeError("Expected OIHW weights");
  const [channels, inputs, kh, kw] = weight.shape;
  const { batch, c, area, positions, k, shape, visit } = windows(x, [kh, kw], options);
  const groups = options.groups ?? 1;
  if (
    !Number.isInteger(groups) ||
    groups <= 0 ||
    inputs * groups !== c ||
    !channels ||
    channels % groups ||
    (bias && !same(bias.shape, [channels]))
  )
    throw new RangeError("Invalid convolution channels");
  const dims = shape(channels);
  function run(mode: "forward" | "input" | "weight", grad?: Float64Array) {
    const out = new Float64Array(
      mode === "forward" ? numel(dims) : mode === "input" ? x.numel() : weight.numel(),
    );
    for (let n = 0; n < batch; n++)
      for (let oc = 0; oc < channels; oc++) {
        const first = n * c + Math.floor(oc / (channels / groups)) * inputs;
        for (let p = 0; p < positions; p++) {
          const i = (n * channels + oc) * positions + p;
          visit(p, (spatial, kernel) => {
            for (let ic = 0; ic < inputs; ic++) {
              const a = (first + ic) * area + spatial,
                b = (oc * inputs + ic) * k + kernel;
              if (mode === "forward") out[i] += x.raw[a] * weight.raw[b];
              else if (mode === "input") out[a] += grad![i] * weight.raw[b];
              else out[b] += x.raw[a] * grad![i];
            }
          });
        }
      }
    return out;
  }
  const y = Tensor.op(dims, x.dtype, run("forward"), [
    [x, (g) => run("input", g)],
    [weight, (g) => run("weight", g)],
  ]);
  return bias ? y.add(bias.reshape([channels, 1, 1])) : y;
}

function pool(x: Tensor, kernel: Pair, options: PoolOptions, max: boolean) {
  const { c, area, positions, k, shape, visit } = windows(x, kernel, {
    ...options,
    stride: options.stride ?? kernel,
  });
  if (pair(options.padding ?? 0, 0).some((p, i) => p * 2 > pair(kernel)[i]))
    throw new RangeError("Excessive pooling padding");
  const dims = shape(c);
  const out = new Float64Array(numel(dims)),
    indices = new Int32Array(out.length);
  for (let i = 0; i < out.length; i++) {
    const base = Math.floor(i / positions) * area;
    if (max) out[i] = -Infinity;
    let count = 0;
    visit(i % positions, (s) => {
      const v = x.raw[base + s];
      if (!max) out[i] += v;
      else if (!count || v > out[i] || Number.isNaN(v)) {
        out[i] = v;
        indices[i] = base + s;
      }
      count++;
    });
    if (!max) {
      indices[i] = options.countIncludePad === false ? count : k;
      out[i] /= indices[i];
    }
  }
  return Tensor.op(dims, x.dtype, out, [
    [
      x,
      (g) => {
        const grad = new Float64Array(x.numel());
        for (let i = 0; i < g.length; i++) {
          if (max) grad[indices[i]] += g[i];
          else
            visit(i % positions, (s) => {
              grad[Math.floor(i / positions) * area + s] += g[i] / indices[i];
            });
        }
        return grad;
      },
    ],
  ]);
}

export function maxPool2d(x: Tensor, kernel: Pair, options: PoolOptions = {}) {
  return pool(x, kernel, options, true);
}
export function avgPool2d(x: Tensor, kernel: Pair, options: PoolOptions = {}) {
  return pool(x, kernel, options, false);
}
