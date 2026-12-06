"""Text (or tensor) in, readable answer out."""
from __future__ import annotations

import torch

from ..core.tokenization import ByteTokenizer, SEP_ID
from ..encoder.bidirectional import MASK_ID


tok = ByteTokenizer()


def _ids(model, *parts):
    ids = []
    for i, part in enumerate(parts):
        ids += ([SEP_ID] if i else []) + list(part.encode())
    if not ids:
        raise ValueError("empty input")
    return torch.tensor([ids], device=model.device)


def _name(model, i):
    names = model.config.label_names
    return names[i] if names else f"LABEL_{i}"


def build(task: str, model):
    from .easy import generate, patches

    model.eval()

    @torch.no_grad()
    def classify(text, text_pair=None):
        parts = (text,) if text_pair is None else (text, text_pair)
        logits = model(_ids(model, *parts)).logits[0].float()
        kind = model.config.problem_type
        if kind == "regression":
            return [{"value": logits.tolist()}]
        scores = logits.sigmoid() if kind == "multi_label" else logits.softmax(-1)
        rows = [{"label": _name(model, i), "score": float(s)} for i, s in enumerate(scores)]
        return sorted(rows, key=lambda r: -r["score"]) if kind == "multi_label" else [max(rows, key=lambda r: r["score"])]

    @torch.no_grad()
    def tag(text):
        data = text.encode()
        labels = model(_ids(model, text)).logits[0].argmax(-1).tolist()
        char_of_byte = [i for i, ch in enumerate(text) for _ in ch.encode()]
        spans, i = [], 0
        while i < len(data):
            j = i
            while j < len(data) and labels[j] == labels[i]:
                j += 1
            if labels[i] != 0:
                start, end = char_of_byte[i], char_of_byte[j - 1] + 1
                spans.append({"entity": _name(model, labels[i]), "start": start, "end": end,
                              "word": text[start:end]})
            i = j
        return spans

    @torch.no_grad()
    def answer(question, context, max_answer_bytes=100):
        ids = _ids(model, question, context)
        out = model(ids)
        first = len(question.encode()) + 1
        start = out.start_logits[0, first:].log_softmax(-1)
        end = out.end_logits[0, first:].log_softmax(-1)
        n = len(start)
        score = start[:, None] + end[None, :]
        i = torch.arange(n, device=score.device)
        ok = (i[None, :] >= i[:, None]) & (i[None, :] - i[:, None] < max_answer_bytes)
        best = int(score.masked_fill(~ok, float("-inf")).argmax())
        s, e = divmod(best, n)
        return {"answer": context.encode()[s:e + 1].decode("utf-8", "replace"),
                "score": float(score[s, e].exp())}

    @torch.no_grad()
    def choose(question, choices):
        from ..training.collators import MultipleChoiceCollator

        batch = MultipleChoiceCollator()([{"question": question, "choices": choices}])
        p = model(**{k: v.to(model.device) for k, v in batch.items()}).logits[0].softmax(-1)
        best = int(p.argmax())
        return {"choice": choices[best], "index": best, "score": float(p[best])}

    @torch.no_grad()
    def fill(text, mask="_"):
        """Fill every hidden byte, written as ``mask`` (one byte per mask)."""
        if len(mask.encode()) != 1:
            raise ValueError("mask must be a single byte")
        data = list(text.encode())
        holes = [i for i, b in enumerate(data) if b == ord(mask)]
        if not holes:
            raise ValueError("no hidden bytes in the text")
        for i in holes:
            data[i] = MASK_ID
        logits = model(torch.tensor([data], device=model.device)).logits[0, :, :256]
        for i in holes:
            data[i] = int(logits[i].argmax())
        return bytes(data).decode("utf-8", "replace")

    @torch.no_grad()
    def embed(text):
        return model.embed(_ids(model, text))[0]

    def similarity(a, b):
        return float(embed(a) @ embed(b))

    @torch.no_grad()
    def media_classes(values, top_k=1):
        p = model(values.to(model.device)).logits[0].float().softmax(-1)
        top = p.topk(min(top_k, len(p)))
        return [{"label": _name(model, int(i)), "score": float(s)} for s, i in zip(top.values, top.indices)]

    def media_text(values, prompt="", **kwargs):
        return [{"generated_text": tok.decode(model.generate(values, prompt, **kwargs)[0])}]

    def text2text(text, **kwargs):
        return [{"generated_text": tok.decode(model.generate(_ids(model, text), **kwargs)[0])}]

    def talk(messages, **kwargs):
        from .chat_format import chat

        return chat(model, messages, **kwargs)

    table = {
        "chat": talk,
        "vision-chat": lambda images, messages, **kw: model.chat(images, messages, **kw),
        "image-segmentation": torch.no_grad()(lambda x: model(x.to(model.device)).logits.argmax(1)),
        "object-detection": lambda x, **kw: model.detect(x, **kw),
        "text-to-speech": lambda text: model.synthesize(text),
        "time-series-forecasting": torch.no_grad()(lambda x: model(x.to(model.device)).logits),
        "tabular": torch.no_grad()(lambda x: model(x.to(model.device)).logits.softmax(-1)),
        "decision": lambda r, s, a: model.act(r, s, a),
        "text-generation": lambda prompt, **kw: [{"generated_text": generate(model, prompt, **kw)}],
        "text2text-generation": text2text, "translation": text2text, "summarization": text2text,
        "patching": lambda text: patches(model, text),
        "text-classification": classify, "sequence-classification": classify,
        "token-classification": tag, "question-answering": answer, "multiple-choice": choose,
        "fill-mask": fill, "masked-lm": fill,
        "feature-extraction": embed, "sentence-similarity": similarity, "sentence-embedding": embed,
        "image-classification": media_classes, "video-classification": media_classes,
        "audio-classification": media_classes,
        "image-to-text": media_text, "video-to-text": media_text,
        "automatic-speech-recognition": media_text, "speech-to-text": media_text,
    }
    if task not in table:
        raise ValueError(f"no pipeline for {task!r}")
    return table[task]
