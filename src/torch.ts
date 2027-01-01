export * from "./tensor.js";
export { fromView, type TensorView } from "./views.js";
export type { Shape } from "./shape.js";
export { manualSeed, getRngState, setRngState } from "./random.js";
export { loadSafeTensors, saveSafeTensors } from "./safetensors.js";
export * as nn from "./nn.js";
export * as optim from "./optim.js";
export * as data from "./data.js";
export { relu, sigmoid, tanh, softmax, logSoftmax } from "./functional.js";

import { Tensor } from "./tensor.js";
import type { Shape } from "./shape.js";

export function add(a: Tensor, b: Tensor | number) {
  return a.add(b);
}
export function sub(a: Tensor, b: Tensor | number) {
  return a.sub(b);
}
export function mul(a: Tensor, b: Tensor | number) {
  return a.mul(b);
}
export function div(a: Tensor, b: Tensor | number) {
  return a.div(b);
}
export function pow(a: Tensor, b: Tensor | number) {
  return a.pow(b);
}
export function exp(x: Tensor) {
  return x.exp();
}
export function log(x: Tensor) {
  return x.log();
}
export function sqrt(x: Tensor) {
  return x.sqrt();
}
export function abs(x: Tensor) {
  return x.abs();
}
export function sin(x: Tensor) {
  return x.sin();
}
export function cos(x: Tensor) {
  return x.cos();
}
export function square(x: Tensor) {
  return x.square();
}
export function sum(x: Tensor, dim?: number | Shape, keepdim = false) {
  return x.sum(dim, keepdim);
}
export function mean(x: Tensor, dim?: number | Shape, keepdim = false) {
  return x.mean(dim, keepdim);
}
export function variance(x: Tensor, dim?: number | Shape, correction = 1, keepdim = false) {
  return x.variance(dim, correction, keepdim);
}
export function std(x: Tensor, dim?: number | Shape, correction = 1, keepdim = false) {
  return x.std(dim, correction, keepdim);
}
export function amax(x: Tensor, dim?: number | Shape, keepdim = false) {
  return x.amax(dim, keepdim);
}
export function amin(x: Tensor, dim?: number | Shape, keepdim = false) {
  return x.amin(dim, keepdim);
}
export function argmax(x: Tensor, dim?: number, keepdim = false) {
  return x.argmax(dim, keepdim);
}
export function logsumexp(x: Tensor, dim: number, keepdim = false) {
  return x.logsumexp(dim, keepdim);
}
export function reshape(x: Tensor, shape: Shape) {
  return x.reshape(shape);
}
export function flatten(x: Tensor, startDim = 0, endDim = -1) {
  return x.flatten(startDim, endDim);
}
export function transpose(x: Tensor, dim0: number, dim1: number) {
  return x.transpose(dim0, dim1);
}
export function permute(x: Tensor, dims: Shape) {
  return x.permute(dims);
}
export function squeeze(x: Tensor, dim?: number) {
  return x.squeeze(dim);
}
export function unsqueeze(x: Tensor, dim: number) {
  return x.unsqueeze(dim);
}
export function gather(x: Tensor, dim: number, indices: Tensor) {
  return x.gather(dim, indices);
}
export function indexSelect(x: Tensor, dim: number, indices: Tensor) {
  return x.indexSelect(dim, indices);
}
export function chunk(x: Tensor, chunks: number, dim = 0) {
  return x.chunk(chunks, dim);
}

export function argsort(x: Tensor, dim = -1, descending = false) {
  return x.argsort(dim, descending);
}
export function sort(x: Tensor, dim = -1, descending = false) {
  return x.sort(dim, descending);
}
export function topk(x: Tensor, k: number, dim = -1, largest = true, sorted = true) {
  return x.topk(k, dim, largest, sorted);
}
export function argmin(x: Tensor, dim?: number, keepdim = false) {
  return x.argmin(dim, keepdim);
}
export function max(x: Tensor): Tensor;
export function max(x: Tensor, dim: number, keepdim?: boolean): import("./tensor.js").RankedValues;
export function max(x: Tensor, dim?: number, keepdim = false) {
  return dim === undefined ? x.max() : x.max(dim, keepdim);
}
export function min(x: Tensor): Tensor;
export function min(x: Tensor, dim: number, keepdim?: boolean): import("./tensor.js").RankedValues;
export function min(x: Tensor, dim?: number, keepdim = false) {
  return dim === undefined ? x.min() : x.min(dim, keepdim);
}
export type { StateDict, FloatType } from "./module.js";
export type { ConvOptions, PoolOptions } from "./spatial.js";
export type { Reduction, CrossEntropyOptions } from "./functional.js";
export type { AttentionOptions, EncoderOptions } from "./nn.js";
export type { AdamOptions, SGDOptions } from "./optim.js";
export type { DataLoaderOptions } from "./data.js";
