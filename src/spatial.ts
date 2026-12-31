import { Tensor, isGradEnabled } from "./tensor.js";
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
  return {
    batch,
    c,
    h,
    w,
    kh,
    kw,
    sh,
    sw,
    ph,
    pw,
    dh,
    dw,
    oh,
    ow,
    area: h * w,
    positions: oh * ow,
    k: kh * kw,
    shape,
  };
}

export function conv2d(x: Tensor, weight: Tensor, bias?: Tensor, options: ConvOptions = {}) {
  if (weight.ndim !== 4) throw new RangeError("Expected OIHW weights");
  const [channels, inputs, kh, kw] = weight.shape;
  const { batch, c, h, w, sh, sw, ph, pw, dh, dw, oh, ow, area, positions, k, shape } = windows(
    x,
    [kh, kw],
    options,
  );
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
  // For each kernel tap, find its valid output rectangle once. Rows within
  // that rectangle have a constant input stride, including at padded edges.
  const taps: { src: number; dest: number; tap: number; rows: number; cols: number }[] = [];
  for (let r = 0; r < kh; r++)
    for (let s = 0; s < kw; s++) {
      const y = r * dh - ph,
        z = s * dw - pw;
      const top = Math.max(0, Math.ceil(-y / sh)),
        left = Math.max(0, Math.ceil(-z / sw));
      const rows = Math.min(oh, Math.ceil((h - y) / sh)) - top;
      const cols = Math.min(ow, Math.ceil((w - z) / sw)) - left;
      if (rows > 0 && cols > 0)
        taps.push({
          src: (top * sh + y) * w + left * sw + z,
          dest: top * ow + left,
          tap: r * kw + s,
          rows,
          cols,
        });
    }
  const pixels = x.raw,
    weights = weight.raw;
  const integer = x.dtype === "int32" && weight.dtype === "int32";
  function addIntTap(out: Float64Array, a: number, b: number, rows: number, cols: number, coefficient: number) {
    for (let row = 0; row < rows; row++, a += sh * w, b += ow) {
      for (let j = 0, u = a; j < cols; j++, u += sw) {
        out[b + j] = (out[b + j] + Math.imul(pixels[u], coefficient)) | 0;
      }
    }
  }
  function run(mode: "forward" | "input" | "weight", grad?: Float64Array) {
    const out = new Float64Array(
      mode === "forward" ? numel(dims) : mode === "input" ? x.numel() : weight.numel(),
    );
    for (let n = 0; n < batch; n++)
      for (let oc = 0; oc < channels; oc++) {
        const first = n * c + Math.floor(oc / (channels / groups)) * inputs;
        const plane = (n * channels + oc) * positions;
        for (let t = 0; t < taps.length; t++) {
          // Reverse taps for the input gradient to accumulate in ascending output order.
          const { src, dest, tap, rows, cols } = taps[mode === "input" ? taps.length - 1 - t : t];
          for (let ic = 0; ic < inputs; ic++) {
            const wi = (oc * inputs + ic) * k + tap;
            const coefficient = weights[wi];
            let a = (first + ic) * area + src,
              b = plane + dest;
            if (integer) {
              addIntTap(out, a, b, rows, cols, coefficient);
            } else if (mode === "forward") {
              for (let row = 0; row < rows; row++, a += sh * w, b += ow) {
                for (let j = 0, u = a; j < cols; j++, u += sw) {
                  out[b + j] += pixels[u] * coefficient;
                }
              }
            } else if (mode === "input") {
              for (let row = 0; row < rows; row++, a += sh * w, b += ow)
                for (let j = 0, u = a; j < cols; j++, u += sw) out[u] += grad![b + j] * coefficient;
            } else {
              let total = out[wi];
              for (let row = 0; row < rows; row++, a += sh * w, b += ow)
                for (let j = 0, u = a; j < cols; j++, u += sw) total += pixels[u] * grad![b + j];
              out[wi] = total;
            }
          }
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
  const { c, h, w, kh, kw, sh, sw, ph, pw, oh, ow, area, k, shape } = windows(x, kernel, {
    stride: options.stride ?? kernel,
    padding: options.padding,
  });
  if (ph * 2 > kh || pw * 2 > kw) throw new RangeError("Excessive pooling padding");
  const dims = shape(c);
  const includePad = options.countIncludePad !== false;
  const out = new Float64Array(numel(dims));
  const indices = max && x.requiresGrad && isGradEnabled() ? new Int32Array(out.length) : undefined;
  const pixels = x.raw;
  function scan(g?: Float64Array, grad?: Float64Array) {
    for (let i = 0, base = 0; i < out.length; base += area) {
      for (let r = 0; r < oh; r++) {
        const y = r * sh - ph,
          top = Math.max(0, y),
          bottom = Math.min(y + kh, h);
        for (let s = 0; s < ow; s++, i++) {
          const z = s * sw - pw,
            left = Math.max(0, z),
            right = Math.min(z + kw, w);
          const count = includePad ? k : (bottom - top) * (right - left);
          if (g && grad) {
            const delta = g[i] / count;
            for (let row = top; row < bottom; row++)
              for (let col = left; col < right; col++) grad[base + row * w + col] += delta;
          } else if (max) {
            let best = base + top * w + left;
            for (let row = top; row < bottom; row++)
              for (let col = left; col < right; col++) {
                const j = base + row * w + col;
                if (pixels[j] > pixels[best] || Number.isNaN(pixels[j])) best = j;
              }
            out[i] = pixels[best];
            if (indices) indices[i] = best;
          } else {
            let sum = 0;
            for (let row = top; row < bottom; row++)
              for (let col = left; col < right; col++) sum += pixels[base + row * w + col];
            out[i] = sum / count;
          }
        }
      }
    }
  }
  scan();
  return Tensor.op(dims, x.dtype, out, [
    [
      x,
      (g) => {
        const grad = new Float64Array(x.numel());
        if (indices) for (let i = 0; i < g.length; i++) grad[indices[i]] += g[i];
        else scan(g, grad);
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
