"""Compose a model: input encoders -> shared Bitsformer fusion core -> one output head.

    model = build_model(inputs=["image", "text"], output="classification", size="nano", num_labels=3)
    out = model(image=pixels, text=ids, labels=y)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..core.backbone import GlobalStack
from ..core.base import PreTrainedModel
from ..core.config import BitsformerConfig
from ..core.presets import get_config
from ..core.registry import ENCODERS, HEADS
from ..core.tokenization import BOS_ID, EOS_ID, SEP_ID
from ..decoder import outputs as _outputs  # noqa: F401  (registers the built-in heads)
from ..encoder import inputs as _inputs  # noqa: F401  (registers the built-in encoders)


class ComposedModel(PreTrainedModel):
    """config.modalities: encoder names. config.output_type: head name. config.fusion_layers: layers of
    the shared core that mixes the inputs (0 = just concatenate)."""

    config_class = BitsformerConfig

    def __init__(self, config: BitsformerConfig):
        super().__init__(config)
        if not config.modalities or not config.output_type:
            raise ValueError("set modalities=[...] and output_type=... (or use build_model)")
        if len(set(config.modalities)) != len(config.modalities):
            raise ValueError("each modality can appear once")
        self.encoders = nn.ModuleDict({n: ENCODERS.create(n, config) for n in config.modalities})
        self.modality = nn.Parameter(torch.randn(len(config.modalities), config.hidden_size)
                                     * config.initializer_range)
        self.fusion = None
        if config.fusion_layers:
            flat = BitsformerConfig.from_dict(config.to_dict(), latents_per_patch=1, memory_mode="none")
            self.fusion = GlobalStack(flat, num_layers=config.fusion_layers, causal=False)
            for m in self.fusion.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=config.initializer_range)
        self.head = HEADS.create(config.output_type, config)

    def load_patcher(self, folder_or_model):
        """Give every byte patcher in the model (text input, text output) the same trained weights."""
        from ..patch.patcher import Patcher

        source = folder_or_model if isinstance(folder_or_model, Patcher) else Patcher.from_pretrained(folder_or_model)
        targets = [m for m in self.modules() if isinstance(m, Patcher)]
        if not targets:
            raise ValueError("this model has no byte patcher")
        for target in targets:
            target.load_state_dict(source.state_dict())
            for p in target.parameters():
                p.requires_grad_(False)

    def encode(self, **inputs):
        """-> (latents, real). Pass one tensor per modality; any may be left out."""
        unknown = set(inputs) - set(self.config.modalities)
        if unknown:
            raise ValueError(f"this model has no input {sorted(unknown)}; it takes {self.config.modalities}")
        if not inputs:
            raise ValueError(f"give at least one of {self.config.modalities}")
        parts, masks = [], []
        for i, name in enumerate(self.config.modalities):
            if name in inputs:
                x, real = self.encoders[name](inputs[name])
                parts.append(x + self.modality[i].to(x.dtype))
                masks.append(real)
        if len({p.shape[0] for p in parts}) != 1:
            raise ValueError("all inputs need the same batch size")
        latents, real = torch.cat(parts, 1), torch.cat(masks, 1)
        if self.fusion is not None:
            latents = self.fusion(latents, padding=real)
        return latents, real

    def forward(self, labels=None, decoder_input_ids=None, encoder_outputs=None, state=None, **inputs):
        latents, real = encoder_outputs or self.encode(**inputs)
        extra = {}
        if decoder_input_ids is not None:
            extra["decoder_input_ids"] = decoder_input_ids
        if state is not None:
            extra["state"] = state
        return self.head(latents, real, labels=labels, **extra)

    @torch.no_grad()
    def generate(self, max_new_bytes: int = 64, prompt: str = "", **inputs):
        """Text output only; batch of one."""
        if not hasattr(self.head, "lm_head"):
            raise TypeError(f"output {self.config.output_type!r} does not generate text")
        self.eval()
        source = self.encode(**{k: v.to(self.device) for k, v in inputs.items()})
        if source[0].shape[0] != 1:
            raise ValueError("generate handles one example at a time")
        state = self.head.model.new_cache()
        start = [BOS_ID] + (list(prompt.encode()) + [SEP_ID] if prompt else [])
        nxt = torch.tensor([start], device=self.device)
        produced = []
        for _ in range(max_new_bytes):
            logits = self(decoder_input_ids=nxt, encoder_outputs=source, state=state).logits[0, -1]
            logits = logits.clone()
            logits[[256, 257, 259]] = float("-inf")
            token = int(logits.argmax())
            if token == EOS_ID:
                break
            produced.append(token)
            nxt = torch.tensor([[token]], device=self.device)
        return bytes(t for t in produced if t < 256).decode("utf-8", "replace")


def build_model(inputs, output: str, size: str = "nano", fusion_layers: int = 2, **settings) -> ComposedModel:
    """inputs: encoder name or list of names. output: head name. Other settings go to the config."""
    names = [inputs] if isinstance(inputs, str) else list(inputs)
    config = get_config(size, modalities=names, output_type=output, fusion_layers=fusion_layers, **settings)
    return ComposedModel(config)
