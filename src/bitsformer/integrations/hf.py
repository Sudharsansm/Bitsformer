"""Use a Bitsformer language model through Hugging Face Transformers (needs ``pip install transformers``).

    from bitsformer.integrations import hf        # registers "bitsformer" with the Auto classes
    hf.export_for_transformers(model, "folder")
    transformers.AutoModelForCausalLM.from_pretrained("folder")

Bitsformer must be installed and imported first: this is not "remote code". Limits: no KV cache inside
Transformers (each new byte reruns the whole text, so use ``bf.generate`` when speed matters) and no
padding (batch only texts of equal byte length). Tried with Transformers 5.26.
"""
from __future__ import annotations

import torch
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationMixin,
                          PreTrainedConfig, PreTrainedModel, PreTrainedTokenizer)
from transformers.modeling_outputs import CausalLMOutput

from ..core.config import BitsformerConfig
from ..core.tokenization import BOS_ID, EOS_ID, PAD_ID, SEP_ID
from ..models.language import BitsformerLM


class BitsformerHFConfig(PreTrainedConfig):
    model_type = "bitsformer"

    def __init__(self, bitsformer: dict | None = None, **kwargs):
        # all Bitsformer settings sit under one key so Transformers cannot reinterpret them
        self.bitsformer = dict(bitsformer) if bitsformer else BitsformerConfig().to_dict()
        kwargs.setdefault("pad_token_id", PAD_ID)
        kwargs.setdefault("bos_token_id", BOS_ID)
        kwargs.setdefault("eos_token_id", EOS_ID)
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)

    @property
    def vocab_size(self):
        return self.bitsformer.get("vocab_size", 260)

    def get_text_config(self, *args, **kwargs):
        return self


class BitsformerForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = BitsformerHFConfig
    main_input_name = "input_ids"
    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def __init__(self, config):
        super().__init__(config)
        self.core = BitsformerLM(BitsformerConfig.from_dict(config.bitsformer))
        self.post_init()

    def _init_weights(self, module):
        pass                                    # Bitsformer initialises its own weights

    def forward(self, input_ids=None, attention_mask=None, labels=None, logits_to_keep=0, **kwargs):
        if kwargs.get("past_key_values") is not None:
            raise ValueError("Bitsformer has no KV cache inside Transformers: pass use_cache=False")
        if kwargs.get("inputs_embeds") is not None:
            raise ValueError("Bitsformer reads bytes: pass input_ids, not inputs_embeds")
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError("padding is not supported: batch only texts of equal byte length")
        out = self.core(input_ids, labels=labels)
        logits = out.logits
        if isinstance(logits_to_keep, torch.Tensor):
            logits = logits[:, logits_to_keep]
        elif logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return CausalLMOutput(loss=out.loss, logits=logits)

    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
        return {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False,
                "logits_to_keep": 1}


_SPECIAL = ("<pad>", "<bos>", "<eos>", "<sep>")


class BitsformerTokenizer(PreTrainedTokenizer):
    """One token per UTF-8 byte (ids 0-255), then pad, bos, eos, sep. Same ids as ``bf.ByteTokenizer``."""

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, **kwargs):
        self._tokens = [f"<0x{i:02X}>" for i in range(256)] + list(_SPECIAL)
        self._ids = {t: i for i, t in enumerate(self._tokens)}
        for name, token in zip(("pad_token", "bos_token", "eos_token", "sep_token"), _SPECIAL):
            kwargs.setdefault(name, token)
        kwargs.setdefault("clean_up_tokenization_spaces", False)
        super().__init__(**kwargs)
        if self.chat_template is None:          # the same layout as bitsformer.inference.chat_format
            self.chat_template = (
                "{% for m in messages %}<sep>{{ m['role'] + '\n' + m['content'] }}<eos>{% endfor %}"
                "{% if add_generation_prompt %}<sep>{{ 'assistant\n' }}{% endif %}")

    @property
    def vocab_size(self):
        return len(self._tokens)

    def get_vocab(self):
        return {**self._ids, **self.added_tokens_encoder}

    def _tokenize(self, text, **kwargs):
        return [self._tokens[b] for b in text.encode("utf-8")]

    def _convert_token_to_id(self, token):
        return self._ids[token]

    def _convert_id_to_token(self, index):
        return self._tokens[index]

    def convert_tokens_to_string(self, tokens):
        data = bytes(self._ids[t] for t in tokens if self._ids.get(t, 256) < 256)
        return data.decode("utf-8", errors="replace")

    def _decode(self, token_ids, skip_special_tokens=False, **kwargs):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        text, run = "", bytearray()
        for i in token_ids:
            if i < 256:
                run.append(i)
                continue
            text += run.decode("utf-8", errors="replace")
            run = bytearray()
            if not skip_special_tokens:
                text += self._tokens[i]
        return text + run.decode("utf-8", errors="replace")

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return ()                               # the vocabulary is fixed: nothing to save


def register() -> None:
    AutoConfig.register("bitsformer", BitsformerHFConfig, exist_ok=True)
    AutoModelForCausalLM.register(BitsformerHFConfig, BitsformerForCausalLM, exist_ok=True)
    AutoTokenizer.register(BitsformerHFConfig, slow_tokenizer_class=BitsformerTokenizer, exist_ok=True)


def to_transformers(model) -> BitsformerForCausalLM:
    """A Transformers copy of a ``BitsformerLM`` (or of a saved model folder)."""
    if isinstance(model, str):
        model = BitsformerLM.from_pretrained(model)
    if not isinstance(model, BitsformerLM):
        raise TypeError(f"only the causal language model can be exported, not {type(model).__name__}")
    wrapped = BitsformerForCausalLM(BitsformerHFConfig(bitsformer=model.config.to_dict()))
    wrapped.core.load_state_dict(model.state_dict())
    return wrapped.eval()


def export_for_transformers(model, folder: str) -> str:
    """Write a folder that ``AutoModelForCausalLM`` and ``AutoTokenizer`` can load."""
    to_transformers(model).save_pretrained(folder)
    BitsformerTokenizer().save_pretrained(folder)
    return folder


register()
