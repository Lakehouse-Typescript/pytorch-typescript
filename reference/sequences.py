"""Record Python weights and independent upstream gradients for every output."""
import json

import torch
from torch import nn
from safetensors.torch import save_file, load_file


def record_sequences(folder, tensors):
    cases = []
    updated = {}
    torch.manual_seed(294)
    for dtype in (torch.float32, torch.float64):
        for kind in ("RNN", "GRU", "LSTM", "RNNCell", "GRUCell", "LSTMCell"):
            cell = kind.endswith("Cell")
            lstm = kind.startswith("LSTM")
            for variant in range(2 if cell else 6):
                batched = variant != 0
                layers = 2 if variant >= 2 else 1
                directions = 2 if variant >= 2 else 1
                batch_first = variant in (2, 4)
                proj = 2 if lstm and variant in (3, 5) else 0
                opts = dict(bias=variant != 1, dtype=dtype)
                if not cell:
                    opts.update(num_layers=layers, bidirectional=directions == 2, batch_first=batch_first)
                if kind == "LSTM":
                    opts["proj_size"] = proj
                if kind.startswith("RNN"):
                    opts["nonlinearity"] = "relu" if variant % 2 else "tanh"
                model = getattr(nn, kind)(3, 5, **opts)
                batch = [2] if batched else []
                seq = [] if cell else [4]
                prefix = ([] if cell else [layers * directions]) + batch
                x = torch.randn(*(batch + seq if batch_first else seq + batch), 3, dtype=dtype, requires_grad=True)
                h = torch.randn(*prefix, proj or 5, dtype=dtype, requires_grad=True)
                c = torch.randn(*prefix, 5, dtype=dtype, requires_grad=True) if lstm else None
                lengths = [2, 3] if variant >= 4 else None
                sequence = x
                if lengths:
                    sequence = nn.utils.rnn.pack_padded_sequence(
                        x, lengths, batch_first=batch_first, enforce_sorted=False
                    )
                result = model(sequence, (h, c) if lstm else h)
                outputs = {}
                if not cell:
                    outputs["output"], result = result
                    if lengths:
                        outputs["output"], _ = nn.utils.rnn.pad_packed_sequence(
                            outputs["output"], batch_first=batch_first, total_length=4
                        )
                if lstm:
                    outputs["hidden"], outputs["cell"] = result
                else:
                    outputs["hidden"] = result
                tag = f"rec{len(cases)}"
                cases.append([tag, kind, {**opts, "dtype": str(dtype).split(".")[-1]}, lengths])
                save_file(model.state_dict(), folder / f"{tag}.safetensors")
                objective = 0
                for name, out in outputs.items():
                    seed = torch.randn_like(out)
                    tensors[f"{tag}.{name}"] = out.detach().contiguous().clone()
                    tensors[f"{tag}.{name}Seed"] = seed.contiguous()
                    objective = objective + (seed * out).sum()
                objective.backward()
                inputs = {"x": x, "h": h}
                if lstm:
                    inputs["c"] = c
                for name, value in inputs.items():
                    tensors[f"{tag}.{name}"] = value.detach()
                    tensors[f"{tag}.{name}Grad"] = value.grad.contiguous()
                for name, param in model.named_parameters():
                    tensors[f"{tag}.grad.{name}"] = param.grad.contiguous()
                torch.optim.SGD(model.parameters(), lr=0.025).step()
                updated[tag] = model.state_dict()
    (folder / "sequences.json").write_text(json.dumps(cases))
    return updated


def verify_updates(folder, updated):
    for tag, expected in updated.items():
        actual = load_file(folder / f"{tag}.updated.safetensors")
        torch.testing.assert_close(actual, expected)
    print(f"Python verified {len(updated)} recurrent checkpoints after a TypeScript SGD step")
