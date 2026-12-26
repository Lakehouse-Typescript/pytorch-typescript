// Run after building, with node --expose-gc. Optionally pass a baseline dist/index.js.
import { pathToFileURL } from "node:url";
import { setTimeout } from "node:timers/promises";
import * as current from "../dist/index.js";

if (!global.gc) throw new Error("Run with node --expose-gc");
const baseline = process.argv[2] ? await import(pathToFileURL(process.argv[2])) : null;

async function liveBytes() {
  // Sweeping the previous graph can outlive a GC. Sample until the
  // counter settles so that freed buffers don't offset the next result.
  let previous = -1, stable = 0;
  for (let i = 0; i < 12; i++) {
    global.gc();
    await setTimeout(10);
    const bytes = process.memoryUsage().arrayBuffers;
    stable = bytes === previous ? stable + 1 : 0;
    if (stable >= 3) return bytes;
    previous = bytes;
  }
  throw new Error("Array buffer usage did not stabilize");
}

async function measure({ torch, nn }, length, mode) {
  torch.manualSeed(42);
  const make = () => torch.randn([1, 1, length, 32], { requiresGrad: true });
  const q = make(), k = make(), v = make();
  const options = { isCausal: mode === "causal" };
  if (mode === "padded") options.attnMask = torch.arange(length).lt(length * 0.75);
  const before = await liveBytes();
  const y = nn.functional.scaledDotProductAttention(q, k, v, options);
  const bytes = (await liveBytes()) - before;
  // Keep the inputs and the full graph alive through the second measurement.
  if (!y.requiresGrad || !q.requiresGrad || !k.requiresGrad || !v.requiresGrad)
    throw new Error("Expected a training graph");
  if (bytes < y.numel() * Float32Array.BYTES_PER_ELEMENT)
    throw new Error("Unstable measurement: retained bytes below output size");
  return bytes;
}

// Keep console buffers out of the measured intervals.
const results = [];
for (const mode of ["causal", "attention", "padded"]) {
  for (const length of [256, 512, 1024, 2048]) {
    const bytes = await measure(current, length, mode);
    const base = baseline ? await measure(baseline, length, mode) : undefined;
    results.push({ mode, length, bytes, base });
  }
}
console.log(process.version, "extra live array buffer bytes after attention forward, including output");
for (const result of results) console.log(result);
