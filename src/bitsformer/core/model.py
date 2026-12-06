"""The Bitsformer core body: patcher -> local encoder -> global model -> local decoder."""
from __future__ import annotations

import torch
import torch.nn as nn

from .backbone import GlobalStack
from .base import PreTrainedModel
from .config import BitsformerConfig
from .outputs import ModelOutput
from .tokenization import PAD_ID
from ..decoder.byte import LocalDecoder
from ..encoder.byte import LocalEncoder
from ..memory.cache import BitsformerCache
from ..patch.boundaries import decide_boundaries, entropy_and_surprisal
from ..patch.patcher import Patcher


class BitsformerModel(PreTrainedModel):
    """The body: one hidden vector (width d_loc) per byte; hidden[:, t] is used to predict byte t+1."""

    config_class = BitsformerConfig

    def __init__(self, config: BitsformerConfig, cross: bool = False):
        super().__init__(config)
        self.patcher = Patcher(config.patcher_config())
        self.encoder = LocalEncoder(config)
        self.global_model = GlobalStack(config, cross=cross)
        self.start_latents = nn.Parameter(torch.randn(config.latents_per_patch, config.hidden_size)
                                          * config.initializer_range)
        self.decoder = LocalDecoder(config)
        self.init_weights()
        self.set_patcher_frozen(config.freeze_patcher)

    def set_patcher_frozen(self, frozen: bool = True):
        self.config.freeze_patcher = frozen
        for p in self.patcher.parameters():
            p.requires_grad_(not frozen)

    def load_patcher(self, folder_or_model):
        source = folder_or_model if isinstance(folder_or_model, Patcher) else Patcher.from_pretrained(folder_or_model)
        self.patcher.load_state_dict(source.state_dict())
        self.set_patcher_frozen(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.freeze_patcher:
            self.patcher.eval()
        return self

    def new_cache(self, bits: int | None = None) -> BitsformerCache:
        c = self.config
        cache = BitsformerCache(len(self.global_model.layers), bits or c.kv_cache_bits)
        cache.patcher = [dict() for _ in range(c.patcher_layers)]
        cache.encoder = [dict() for _ in range(c.local_encoder_layers)]
        cache.decoder = [dict() for _ in range(c.local_decoder_layers)]
        return cache

    # patching -----------------------------------------------------------
    @torch.no_grad()
    def boundaries(self, ids, state=None):
        """Returns (start bool tensor (B, T), finished: per row [(last_byte, known_at)]).
        Updates the patcher part of ``state``."""
        B, T = ids.shape
        cfg = self.config
        if cfg.patcher_type == "fixed":
            logits = None
        else:
            # the patcher always runs outside autocast so training and inference cut alike
            with torch.autocast(ids.device.type, enabled=False):
                logits, caches = self.patcher(ids, None if state is None else state.patcher,
                                              0 if state is None else state.length)
        starts, finished = [], []
        for b in range(B):
            row = ids[b].tolist()
            if logits is None:
                ent = sur = [0.0] * T
            else:
                ent, sur = entropy_and_surprisal(logits[b], ids[b], None if state is None else state.last_logits)
            s, done, plen, last = decide_boundaries(
                row, ent, sur, cfg,
                0 if state is None else state.patch_len, True if state is None else state.closed_last)
            starts.append(s)
            finished.append(done)
        if state is not None:
            state.patch_len, state.closed_last = plen, last
            if logits is not None:
                state.patcher, state.last_logits = caches, logits[0, -1]
        return torch.tensor(starts, device=ids.device), finished

    def forward(self, input_ids, state: BitsformerCache | None = None, use_cache: bool = False,
                source=None, source_mask=None, return_loss_terms: bool = False) -> ModelOutput:
        if input_ids.dim() != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be (batch, length) with length >= 1")
        if use_cache and state is None:
            state = self.new_cache()
        if state is not None and input_ids.shape[0] != 1:
            raise ValueError("cached (incremental) mode handles one sequence at a time")
        B, T = input_ids.shape
        cfg, m, device = self.config, self.config.latents_per_patch, input_ids.device
        start = 0 if state is None else state.length
        starts, finished = self.boundaries(input_ids, state)

        # absolute start position of the patch containing each byte
        positions = torch.arange(start, start + T, device=device).expand(B, T)
        marks = torch.where(starts, positions, torch.full_like(positions, -1))
        patch_start = torch.cummax(marks, dim=1).values
        if state is not None:
            patch_start = torch.where(patch_start < 0, torch.full_like(patch_start, state.patch_start), patch_start)

        if state is not None and state.prev_bytes is not None:
            prev = state.prev_bytes
        else:
            prev = torch.full((B, 2), PAD_ID, dtype=input_ids.dtype, device=device)
        h, enc_cache = self.encoder.encode(input_ids, prev, patch_start, start,
                                           None if state is None else state.encoder)

        # pool every patch that closes inside this call (it may have begun earlier)
        buffered = 0 if state is None or state.open_h is None else state.open_h.shape[1]
        if buffered:
            h = torch.cat([state.open_h, h], 1)
        origin = start - buffered                      # absolute position of h[:, 0]
        latents = []
        for b in range(B):
            if not finished[b]:
                latents.append(h.new_zeros(0, m, cfg.hidden_size))
                continue
            ends = torch.tensor([e for e, _ in finished[b]], device=device)
            if state is None:
                first = patch_start[b, ends]
            else:                          # end -1 = the buffered patch, finished by this call
                first = torch.where(ends >= 0, patch_start[b, ends.clamp_min(0)],
                                    torch.full_like(ends, state.patch_start))
            lengths = start + ends - first + 1
            latents.append(self.encoder.pool_patches(h[b], first - origin, lengths).to(h.dtype))
        counts = [z.shape[0] for z in latents]

        # global model: [start unit] + closed patches, m entries per unit
        fresh = state is None or state.units_done == 0
        P = max(counts)
        seq = h.new_zeros(B, P, m, cfg.hidden_size)
        for b, z in enumerate(latents):
            seq[b, :z.shape[0]] = z
        if fresh:
            seq = torch.cat([self.start_latents.to(seq.dtype)[None, None].expand(B, -1, -1, -1), seq], 1)
        units_before = 0 if state is None else state.units_done
        units = seq.shape[1]
        if units:
            out = self.global_model(seq.reshape(B, units * m, -1), start=units_before * m,
                                    caches=None if state is None else state.layers,
                                    source=source, source_mask=source_mask)
            out = out.reshape(B, units, m, -1)
            if state is not None and state.last_h is not None:
                out = torch.cat([state.last_h, out], 1)
                first_unit = units_before - 1
            else:
                first_unit = units_before
        else:
            out, first_unit = state.last_h, units_before - 1

        # condition each byte on the newest patch known to be finished (unit 0 = start unit)
        done_before = 0 if state is None else state.patches_done
        known = torch.zeros(B, T, dtype=torch.long, device=device)
        for b in range(B):
            for _, at in finished[b]:
                known[b, at] += 1
        cond_unit = done_before + known.cumsum(1)                     # patch j lives in unit j+1
        index = (cond_unit - first_unit).clamp(0, out.shape[1] - 1)
        cond = torch.gather(out, 1, index[:, :, None, None].expand(-1, -1, m, cfg.hidden_size))

        hidden, dec_cache = self.decoder(input_ids, cond, start,
                                         None if state is None else state.decoder)

        if state is not None:
            state.length = start + T
            state.encoder, state.decoder = enc_cache, dec_cache
            state.prev_bytes = torch.cat([prev, input_ids], 1)[:, -2:]
            state.patches_done = done_before + counts[0]
            state.units_done = units_before + units
            state.last_h = out[:, -1:]
            if finished[0] and finished[0][-1][0] == T - 1:
                state.open_h = None
                state.patch_start = start + T
            else:
                state.patch_start = int(patch_start[0, -1])
                state.open_h = h[:, state.patch_start - origin:]

        num_patches = starts.sum(1)
        return ModelOutput(last_hidden_state=hidden, past=state, patch_starts=starts, num_patches=num_patches)
