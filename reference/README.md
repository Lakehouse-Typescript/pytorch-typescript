# Local verification

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [Features](../FEATURES.md) · [Guide](../GUIDE.md)

Run these commands from a source checkout after `npm ci` and `npm run build`.

| Command | Check |
| --- | --- |
| `npm test` | Tensor math, finite differences, training, checkpoint recovery and input validation |
| `node reference/package.mjs` | Pack the library, install offline in a temporary project, compile a consumer and run the classification, streaming and training examples |
| `node reference/browser.mjs` | Train and reload XOR and a variable-length GRU in a fresh headless Chrome profile. Set `CHROME` to choose the browser executable |
| `python reference/check.py` | Compare with PyTorch on CPU and round-trip model weights through SafeTensors |
| `python reference/digits.py` | Train a classifier in TypeScript and evaluate its predictions and saved weights in Python |
| `python reference/digits.py --gru` | Train a GRU on image rows, load its weights in Python and compare logits and top-three indices |

## Python environment

The reference checks were run with Python 3.12, PyTorch 2.16.0 CPU,
SafeTensors 0.8.0, NumPy 2.5.5 and scikit-learn 1.10.0.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy safetensors scikit-learn
python reference/check.py
python reference/digits.py
python reference/digits.py --gru
```

The comparison uses fixed seeds and sends identical inputs and upstream
gradients to each implementation. It checks dtype, shape and every value,
using absolute and relative tolerances of 1e-5 for float32 and 1e-10 for
float64. Cases include randomized broadcasting, batched matrix products,
gather, multi-axis variance, standard deviation with constant and varying
slices, spatial layers, ten optimizer updates, and two encoder
layers with different normalization orders. Python also reloads the exported
dense model and checks its outputs exactly.

Ranking checks compare integer indices exactly and check gradients through
selected values. Recurrent checks cover single steps and whole sequences,
both input layouts, two directions, projections, initial states and gradients
for each parameter. For right-padded batches Python packs unsorted inputs
and expands the outputs again. Each recurrent model takes one SGD step in
both runtimes. Python reads back the TypeScript weights and compares them
against its own updated parameters.

The digits check uses scikit-learn's 8×8 handwritten digits. A stratified split
with seed 42 reserves 360 examples for evaluation. TypeScript trains on the
other 1,437 examples for 25 epochs. Python keeps the evaluation labels,
compares logits and top-three indices after loading the trained parameters
and checks for at least 95% accuracy. Temporary files are removed after each run.

## CPU benchmarks

Run `node reference/bench.mjs` after building the checkout. The local benchmark
measures float32 matrix multiplication, broadcast addition with ReLU and a
reduction, a dense classifier, class-index cross-entropy, convolution, GRU, LSTM,
BatchNorm, LayerNorm, causal and bidirectional attention and a Transformer encoder.
Inference runs in evaluation mode with gradient recording disabled. Each
training step clears gradients, runs the model and loss, backpropagates through
the input and parameters, and applies AdamW. The standalone loss workloads measure forward
or forward plus backward without an optimizer step. Use `FILTER=xent` for
class-index cross-entropy on [256, 10] and [64, 4096] logits, or `FILTER=bce`
for binary cross-entropy on [64, 4096] logits with independent binary labels.

To compare against a previous revision, build both versions with the same
compiler and pass the baseline entry point to the runner.

```sh
npm run build
base=$(mktemp -d)
git archive 86919cd | tar -x -C "$base"
./node_modules/.bin/tsc -p "$base/tsconfig.json"
node reference/bench.mjs "$base/dist/index.js"
```

The runner seeds both builds identically and checks exact agreement on the first
output, input gradient, parameter gradients and updated weights before timing.
It warms up each workload, calibrates a shared step count and alternates the
execution order. Each gain is the baseline median divided by the current
median across nine samples. Wall time includes scheduling delays. CPU time
covers the current thread when available and the process on older Node releases.

Use `FILTER='gru|lstm' SAMPLES=15 WARMUP=12` before the command to focus on
recurrent workloads. Set `VERIFY_ONLY=1` with a baseline for a quick parity check.

### Reductions and padding

Use `FILTER='mean-time|amax-spatial|sum-channel|mask-rows|masked-mean'` to time
reductions and row masks. The sequence workloads use 16 sequences of 64 steps
with 128 features. They measure the mean over time, filling padded rows with
zero, and averaging only valid steps using each sequence's length. The image
workloads take spatial maxima on [4, 16, 16, 128] in NHWC order and per-channel
sums on [8, 16, 32, 32] in NCHW order.

### Batch normalization

Use `FILTER=batchnorm` to measure BatchNorm1d on [256, 512] and [16, 64, 128]
and BatchNorm2d on [8, 64, 32, 32]. The comparison also checks the running
mean, running variance and batch counter after the first step.

For matching float32 or float64 inputs and parameters, training recomputes
normalized values from the input and per-channel statistics during backward.
When only the affine parameters require gradients, it saves an input snapshot
so the caller can reuse the original buffer. Mixed dtypes use the general path.

### Attention memory

With dropout disabled, causal and bidirectional attention can recompute
probabilities in blocks of up to 32 query rows during backward. For matching
float32 or float64 inputs with equal batch shapes, this keeps the saved graph
linear in sequence length for long sequences. Unmasked training saves the
probabilities when they fit in 4 MiB per attention call. Above that limit it
recomputes the scores, which can cost extra CPU time.

The blocked path also handles a boolean or same-dtype additive bias shared by
all query rows, such as a key padding mask of shape `[batch, 1, 1, keys]`.
It skips trailing masked keys when safe. Query-specific masks, trainable bias,
broadcast input batches, mixed types and nonzero dropout use the general path.

Use the same baseline path as above to compare retained memory and step time.

```sh
node --expose-gc reference/attention-memory.mjs "$base/dist/index.js"
FILTER='causal|attention|padded' SAMPLES=15 WARMUP=8 node reference/bench.mjs "$base/dist/index.js"
```

The memory check measures the change in live array buffer bytes after a
training forward pass and garbage collection. It uses one float32 head of
width 32 and lengths from 256 to 2,048. It includes the output and saved
activations, excludes the preallocated inputs and does not measure peak memory.
The padded memory case uses a boolean mask with 75% of the keys visible.
The timing benchmark uses eight heads across two batches at length 256.
The padded timing case gives the batches 128 and 192 visible keys using an
additive mask, as in a Transformer encoder with key padding.
