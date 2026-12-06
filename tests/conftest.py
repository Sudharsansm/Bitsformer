import pytest
import torch

import bitsformer as bf
from bitsformer.patch.boundaries import entropy_and_surprisal

torch.set_num_threads(2)

SMALL = dict(attention_window=4, memory_recent_patches=6, memory_chunk_size=3, decoder_window=12,
             encoder_left_context=3, max_patch_len=5, patcher_window=8)


def make(name="nano", seed=0, **kw):
    """A nano model in double precision whose threshold gives a mix of patch lengths."""
    torch.manual_seed(seed)
    settings = {**SMALL, **kw}
    if name.startswith("dense"):
        settings = {k: v for k, v in kw.items()}
    model = bf.create(name, **settings).double()
    body = getattr(model, "model", model)
    if hasattr(body, "patcher") and model.config.patcher_type != "fixed":
        with torch.no_grad():
            for p in body.patcher.parameters():      # sharper predictions, so entropy varies
                if p.dim() == 2:
                    p.mul_(12)
            x = ids(200, seed=99)
            logits = body.patcher(x)[0]
            ent, sur = entropy_and_surprisal(logits[0], x[0])
        values = sorted(sur if model.config.patcher_type == "surprisal" else ent)
        model.config.entropy_threshold = values[int(0.6 * len(values))] + 1e-7
    return model


def ids(n, batch=1, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(97, 105, (batch, n), generator=g)


@pytest.fixture
def builder():
    return make
