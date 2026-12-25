let seed = Math.floor(Math.random() * 2 ** 32);

export function manualSeed(value: number) {
  if (!Number.isSafeInteger(value)) throw new RangeError("Expected an integer seed");
  seed = value >>> 0;
}

// Mulberry32 uses only deterministic 32-bit arithmetic.
export function uniform() {
  seed = (seed + 0x6d2b79f5) >>> 0;
  let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
  return ((x ^ (x >>> 14)) >>> 0) / 2 ** 32;
}

export function normal() {
  return Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
}

/** Save this value at an epoch boundary to replay shuffling and dropout. */
export function getRngState() {
  return seed;
}

export function setRngState(state: number) {
  if (!Number.isSafeInteger(state) || state < 0 || state > 0xffffffff)
    throw new RangeError("Invalid RNG state");
  seed = state;
}
