# PyTorch TypeScript operations

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Guide](GUIDE.md)

[Tensors](#tensors) · [Neural networks](#neural-networks) · [Recurrent layers](#recurrent-layers) · [Training and exchange](#training-and-exchange)

This independent implementation covers dense CPU training and inference with
first-order reverse-mode differentiation. The API uses camelCase for methods
and options, arrays for shapes, and `forward` for module calls.

## Tensors

| Task | API |
| --- | --- |
| Create | `tensor`, [`fromView`](GUIDE.md#import-a-typed-view), `zeros`, `ones`, `zerosLike`, `onesLike`, `full`, `eye`, `arange`, `linspace`, `rand`, `randn` |
| Inspect | `shape`, `dtype`, `device`, `ndim`, `size`, `numel`, `item`, `get`, `data`, `toArray`, `allclose` |
| Change shape | `reshape`, `flatten`, `squeeze`, `unsqueeze`, `expand`, `permute`, `transpose`, `T` |
| Select and combine | `slice`, `select`, `gather`, `indexSelect`, `where`, `maskedFill`, `cat`, `stack`, `chunk` |
| Calculate | `add`, `sub`, `mul`, `div`, `pow`, `neg`, `abs`, `square`, `sqrt`, `exp`, `log`, `log1p`, `sin`, `cos`, `clamp`, `matmul` |
| Compare | `eq`, `ne`, `gt`, `ge`, `lt`, `le` |
| Reduce | `sum`, `mean`, `variance`, `std`, `amin`, `amax`, `argmax`, `logsumexp` |
| Rank | `sort`, `argsort`, `topk`, `min`, `max`, `argmin`, `argmax` |
| Differentiate | `requiresGrad_`, `backward`, `grad`, `zeroGrad`, `retainGrad`, `detach`, `clone`, `noGrad`, `isGradEnabled` |

Numeric arrays default to float32. Use float64 for additional precision,
int32 for class indices and bool for masks. Boolean tensors expose 0 and 1.
Shape operations materialize contiguous outputs. The `data` getter, `detach()`
and `stateDict()` return independent snapshots. Use `copy_` to update a leaf,
then recompute the forward pass. Use `to(dtype)` to cast a tensor.

With int32 inputs, `mul`, `matmul`, `nn.functional.linear` and
`nn.functional.conv2d` wrap products and sums to signed 32 bits.
For example, the int32 dot product of `[2147483647]` with itself is `1`.

`get(...indices)` reads one number with one integer per axis. Index from zero
or use negative positions to count from the end. Call `get()` for a scalar
or `item()` for a tensor of any shape with exactly one element.

### Variance and standard deviation

`x.variance(dim, correction, keepdim)` and `x.std(dim, correction, keepdim)`
also work as `torch.variance(x, ...)` and `torch.std(x, ...)`. Omit `dim` to
reduce all elements or pass an axis or array of axes. The default correction
is 1 for sample statistics. Pass 0 for population statistics.

With a positive divisor, a constant slice has zero standard deviation and
zero gradient. A single sample with the default correction gives `NaN`.
The reductions accumulate in float64 before rounding the result. For example,
the float32 values `[100000000, 100000008]` have population variance 16.
Float64 preserves the midpoint between these two adjacent float32 values.

### Ranked values

`sort(dim, descending)` and `topk(k, dim, largest, sorted)` return
`{ values, indices }`. The default axis is the last one. Sorting defaults
to ascending order and top-k defaults to the largest values first. Ties
favor earlier input positions. Indices use int32. Gradients flow through
the returned values to the selected positions.

`min(dim)` and `max(dim)` select the first occurrence of an extreme and
return its value and index. With the dimension omitted they return a scalar and
divide its gradient among tied positions. Use `amin` and `amax` to distribute
gradients across ties along specific axes.

## Neural networks

- Build custom `nn.Module` classes with `nn.Parameter` and module fields,
  or compose layers in `nn.Sequential`. Use `train()`, `eval()`,
  `namedParameters()`, `parameters()`, `stateDict()` and `loadStateDict()`.
- Train dense and convolutional networks with `Linear`, `Conv2d`,
  `MaxPool2d`, `AvgPool2d`, `Flatten`, `BatchNorm1d`, `BatchNorm2d`,
  `LayerNorm`, `Identity` and `Dropout`. Image layers take CHW or NCHW,
  with NCHW for batch normalization.
- Choose `ReLU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU` (tanh approximation),
  `Softmax` and `LogSoftmax`.
- Use `Embedding`, `MultiheadAttention` and `TransformerEncoderLayer` for
  sequences. Attention returns the projected output tensor. Set
  `batchFirst: true` for batch, sequence, feature order. Boolean module
  masks mark blocked positions. In `nn.functional.scaledDotProductAttention`,
  true positions participate in attention.
- Calculate `MSELoss`, `L1Loss`, `BCEWithLogitsLoss` and `CrossEntropyLoss`
  with mean, sum or per-item reduction. Cross entropy supports class weights,
  ignored indices, label smoothing, probability targets and spatial predictions.

## Recurrent layers

Choose `nn.RNN`, `nn.GRU` or `nn.LSTM` for a sequence, or their single-step
counterparts `RNNCell`, `GRUCell` and `LSTMCell`. All support `bias` and
`dtype`. RNN layers and cells support `nonlinearity` values `tanh` and `relu`.

| Option | Meaning | Default |
| --- | --- | --- |
| `numLayers` | Number of recurrent layers | 1 |
| `bidirectional` | Concatenate forward and reverse output features | false |
| `batchFirst` | Use batch, time, feature order for batched input and output | false |
| `dropout` | Dropout probability between layers during training | 0 |
| `projSize` | LSTM hidden projection width, smaller than the cell width | 0 for full width |

- `forward(input)` returns a tensor for composition with other modules.
- `forwardWithState(input, hidden)` returns `{ output, hidden }` for RNN and GRU.
  LSTM accepts an additional cell state and returns `{ output, hidden, cell }`.
  Initial states default to zero. `LSTMCell.forwardWithState` returns `{ hidden, cell }`.
- State dimensions are layers × directions, batch, features. Each layer stores
  the forward state followed by the reverse state for bidirectional models.
  Projected LSTMs use the projected width for hidden state and the original
  hidden size for cell state. Unbatched tensors omit the batch dimension.
- `nn.utils.rnn.padSequence(sequences, batchFirst, paddingValue, paddingSide)`
  stacks along a new batch axis, with zero padding on the right by default.
  Choose `"left"` for left-aligned padding.
- `forwardPadded(input, lengths, hidden, cell)` takes a right-padded batch
  and a vector of positive lengths in the original order. RNN and GRU take
  just the hidden state. The implementation computes a dense batch and masks
  padding in both directions. Padded inputs receive zero gradient.
- Reuse states across chunks to preserve gradient flow. Call `detach()` on each
  state at a training boundary to start a fresh computation graph.
- Recurrent parameter names follow Python state dictionaries, including
  `weight_ih_l0`, `weight_hh_l0_reverse` and projected LSTM `weight_hr_l0`.

## Training and exchange

Use `data.TensorDataset` and `data.DataLoader` for shuffled minibatches.
Choose `optim.SGD` with momentum or Nesterov, `optim.Adam` or `optim.AdamW`
with optional AMSGrad. Apply `optim.clipGradNorm_` and `optim.StepLR` as needed.
The package uses a reproducible local random stream. Match initial weights
across runtimes by exchanging a state dictionary.

SafeTensors reads and writes F32, F64, I32 and BOOL. Loading expands F16
and BF16 to float32 and accepts I64 values in the int32 range. The file holds
named tensors. Application code supplies architecture and training options.
Strict loading checks names and shapes before copying. Pass `false` as the
second argument to load matching keys and inspect missing and unexpected names.
