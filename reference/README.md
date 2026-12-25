# Local verification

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
gather, reductions, spatial layers, ten optimizer updates, and two encoder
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
