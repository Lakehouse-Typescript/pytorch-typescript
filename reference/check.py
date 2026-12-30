"""Compare forward values, reverse-mode gradients, updates and weight exchange."""
import json
import random
import subprocess
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from sequences import record_sequences, verify_updates

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
torch.manual_seed(413)
sizes = random.Random(92)
torch.set_default_dtype(torch.float64)
cases = []
tensors = {}


def record(op, fn, *inputs):
    key = str(len(cases))
    cases.append([op, len(inputs)])
    for i, x in enumerate(inputs):
        tensors[f"{key}.x{i}"] = x.detach().clone()
        x.requires_grad_(x.is_floating_point())
    out = fn(*inputs)
    seed = torch.randn_like(out)
    out.backward(seed)
    tensors[f"{key}.seed"] = seed.contiguous()
    tensors[f"{key}.out"] = out.detach().contiguous()
    for i, x in enumerate(inputs):
        if x.requires_grad:
            tensors[f"{key}.g{i}"] = x.grad.contiguous()


for dtype in (torch.float64, torch.float32):
    def r(*shape):
        return torch.randn(*shape, dtype=dtype)

    for a, b in [
        ([5], [5]), ([2, 3], [3]), ([4], [2, 4, 3]), ([2, 1, 3, 4], [1, 5, 4, 2]),
        ([2, 0], [0, 4]), ([3, 2, 3], [3, 4]), ([2, 1, 1, 3], [4, 3, 2]),
    ]:
        record("matmul", torch.matmul, r(*a), r(*b))
    record("broadcast", lambda x, y: ((x + y).sin() * x.cos() / (1 + y.square())).mean((0, 2)), r(3, 1, 4), r(1, 2, 1))
    record("layout", lambda x: x.transpose(0, 2)[:, 1::2, :].flatten(1), r(4, 6, 3))
    record("layerNorm", lambda x, w, b: F.layer_norm(x, (3, 4), w, b), r(5, 3, 4), r(3, 4), r(3, 4))
    record("embedding", lambda w, i: F.embedding(i, w, padding_idx=0), r(6, 3), torch.tensor([[0, 3, 2], [3, 4, 3]]))
    record("crossEntropy", lambda x, y: F.cross_entropy(x, y, weight=x.new_tensor([1, 2, 3]), label_smoothing=.1),
           r(2, 3, 2), torch.tensor([[0, -100], [1, 2]]))
    record("softLabels", lambda x, y: F.cross_entropy(x, y), r(5, 3), r(5, 3).softmax(1))
    record("bce", F.binary_cross_entropy_with_logits, r(4, 5), r(4, 5).sigmoid())
    record("conv", lambda x, w, b: F.conv2d(x, w, b, (2, 1), (1, 2), (1, 2), 2),
           r(2, 4, 7, 6), r(6, 2, 3, 2), r(6))
    record("avgPool", lambda x: F.avg_pool2d(x, 3, 2, 1, count_include_pad=False), r(2, 2, 5, 4))
    record("maxPool", lambda x: F.max_pool2d(x, 3, 1, 1), r(2, 5, 4))
    record("causal", lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
           r(2, 2, 4, 3), r(2, 2, 5, 3), r(2, 2, 5, 2))
    record("batchNorm", lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True), r(2, 3, 4, 5), r(3), r(3))
    for _ in range(30):
        a, b, c, d = (sizes.randint(1, 5) for _ in range(4))
        record("matmul", torch.matmul, r(a, 1, b, c), r(d, c, b))
        record("broadcast", lambda x, y: ((x + y).sin() * x.cos() / (1 + y.square())).mean((0, 2)),
               r(a, 1, c), r(1, b, 1))
        record("logsumexp", lambda x: torch.logsumexp(x, 1), r(a, b, c))
        record("gather", lambda x, i: x.gather(1, i), r(a, b, c), torch.randint(b, (a, d, c)))
        record("softmax", lambda x: x.softmax(1), r(a, b, c))
    for name, kwargs in [
        ("SGD", dict(momentum=.8, nesterov=True)), ("Adam", dict(amsgrad=True)), ("AdamW", dict()),
    ]:
        key = str(len(cases))
        cases.append([name, 1])
        p = nn.Parameter(r(3, 4))
        opt = getattr(torch.optim, name)([p], lr=.02, weight_decay=.05, **kwargs)
        tensors[f"{key}.x0"] = p.detach().clone()
        for step in range(10):
            p.grad = r(3, 4)
            tensors[f"{key}.step{step}"] = p.grad
            opt.step()
        tensors[f"{key}.out"] = p.detach()

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory)
    model = nn.Sequential(nn.Linear(3, 6), nn.Tanh(), nn.Linear(6, 2))
    x = torch.randn(7, 3)
    tensors.update({"input": x, "prediction": model(x).detach(),
                    "half": x.half(), "bfloat": x.bfloat16(), "mask": x > 0})
    for norm_first in [True, False]:
        tag = "pre" if norm_first else "post"
        encoder = nn.TransformerEncoderLayer(
            8, 2, dim_feedforward=12, dropout=0, batch_first=True, norm_first=norm_first,
            activation=nn.GELU(approximate="tanh") if norm_first else "relu",
        )
        src = torch.randn(2, 4, 8, requires_grad=True)
        mask = torch.ones(4, 4, dtype=torch.bool).triu(1)
        padding = torch.tensor([[False, False, False, True], [False, False, True, True]])
        result = encoder(src, src_mask=mask, src_key_padding_mask=padding)
        seed = torch.randn_like(result)
        result.backward(seed)
        tensors.update({tag + ".src": src.detach(), tag + ".seed": seed, tag + ".result": result.detach(),
                        tag + ".grad": src.grad, tag + ".mask": mask, tag + ".padding": padding})
        for name, param in encoder.named_parameters():
            tensors[tag + "." + name] = param.grad.contiguous()
        save_file(encoder.state_dict(), path / f"{tag}.safetensors")
    updated = record_sequences(path, tensors)
    for dtype in (torch.float32, torch.float64):
        for op, fn in [
            ("topk", lambda x: x.topk(3, dim=1)),
            ("smallest", lambda x: x.topk(2, dim=-1, largest=False)),
            ("sort", lambda x: x.sort(dim=1, descending=True, stable=True)),
            ("min", lambda x: x.min(dim=1, keepdim=True)),
            ("max", lambda x: x.max(dim=-1)),
        ]:
            values = torch.randn(2, 7, 4, dtype=dtype)
            tensors[f"{len(cases)}.indices"] = fn(values).indices
            record(op, lambda x: fn(x).values, values)
        record("variance", lambda x: x.var((0, 2), correction=0, keepdim=True),
               torch.randn(3, 4, 5, dtype=dtype))
        record("std", lambda x: x.std(1), torch.randn(2, 5, 3, dtype=dtype))
        record("std", lambda x: x.std(1), torch.tensor([[1, 1, 1], [-1, 0, 1]], dtype=dtype))
        record("maskedMean", lambda x, mask, y: torch.where(mask, x, y).mean(1),
               torch.randn(3, 7, 5, dtype=dtype), torch.rand(3, 7, 1) > .4, torch.randn(5, dtype=dtype))
        record("spatialMax", lambda x: x.amax((1, 2), keepdim=True),
               torch.randint(-2, 3, (2, 4, 3, 5)).to(dtype))
        record("channelSum", lambda x: x.sum((0, 2, 3)), torch.randn(3, 5, 4, 3, dtype=dtype))
    save_file(model.state_dict(), path / "model.safetensors")
    save_file(tensors, path / "reference.safetensors", metadata={"source": "PyTorch"})
    (path / "cases.json").write_text(json.dumps(cases))
    subprocess.run(["node", "reference/compare.mjs", directory], cwd=ROOT, check=True)
    verify_updates(path, updated)
    restored = nn.Sequential(nn.Linear(3, 6), nn.Tanh(), nn.Linear(6, 2))
    restored.load_state_dict(load_file(path / "restored.safetensors"))
    torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
    converted = load_file(path / "converted.safetensors")
    for key in ["half", "bfloat", "mask"]:
        torch.testing.assert_close(converted[key], tensors[key].float() if key != "mask" else tensors[key])
    print(f"Python ↔ TypeScript weights verified against PyTorch {torch.__version__}")
