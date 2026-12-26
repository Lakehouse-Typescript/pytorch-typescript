// Run after building, with node --expose-gc. Optionally pass a baseline dist/index.js.
import { pathToFileURL } from "node:url";
import { setImmediate } from "node:timers/promises";
import * as current from "../dist/index.js";

if (!global.gc) throw new Error("Run with node --expose-gc");
const baseline = process.argv[2] ? await import(pathToFileURL(process.argv[2])) : null;

async function liveBytes() {
  // Give V8 a chance to finish sweeping short-lived array buffers.
  for (let i = 0; i < 3; i++) {
    global.gc();
    await setImmediate();
  }
  return process.memoryUsage().arrayBuffers;
}

async function measure({ torch, nn }, length) {
  torch.manualSeed(42);
  const make = () => torch.randn([1, 1, length, 32], { requiresGrad: true });
  const q = make(), k = make(), v = make();
  const before = await liveBytes();
  const y = nn.functional.scaledDotProductAttention(q, k, v, { isCausal: true });
  const bytes = (await liveBytes()) - before;
  // Keep the inputs and the full graph alive through the second measurement.
  if (!y.requiresGrad || !q.requiresGrad || !k.requiresGrad || !v.requiresGrad)
    throw new Error("Expected a training graph");
  return bytes;
}

console.log(process.version, "extra live array buffer bytes after causal forward, including output");
for (const length of [256, 512, 1024, 2048]) {
  const bytes = await measure(current, length);
  const base = baseline ? await measure(baseline, length) : undefined;
  console.log({ length, bytes, base });
}
