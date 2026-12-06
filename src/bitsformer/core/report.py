"""Which parts of the Bitsformer architecture (paper 3) a model actually contains."""
from __future__ import annotations


PARTS = {                      # paper section -> class name
    "patcher": "Patcher",                  # 3.2 (a)
    "local_encoder": "LocalEncoder",       # 3.3 (b)
    "global_model": "GlobalStack",         # 3.4 (c)
    "local_decoder": "LocalDecoder",       # 3.5 (d)
    "source_encoder": "BitsformerSourceEncoder",   # 3.7 (e)
}


def architecture_report(model) -> dict:
    """{"patcher": bool, ..., "level": str}. level is one of
    "paper decoder"          3.2-3.5, the paper's first target
    "paper encoder-decoder"  3.2-3.5 and 3.7
    "byte encoder"           byte input as in 3.7, another output
    "shared core only"       only the global model; the input side is not the paper's
                             (the byte-native models, ``bf.ByteBitsformer``, are "paper decoder" or "byte
                             encoder": the data is turned into bytes before the model)
    "not Bitsformer"         e.g. the dense baseline"""
    modules = list(model.modules())
    names = {type(m).__name__ for m in modules}
    report = {part: cls in names for part, cls in PARTS.items()}
    if "DenseModel" in names:
        report["global_model"] = False
    # a decoder-only stack: the paper's text path, not one that reads another kind of input
    other_input = any(c.__name__ == "MediaEncoder" for m in modules for c in type(m).__mro__)
    other = {"SeriesInput", "TableInput", "SignalInput", "ComposedModel"}
    decoder = report["patcher"] and report["local_encoder"] and report["global_model"] and report["local_decoder"]
    if not report["global_model"]:
        level = "not Bitsformer"
    elif decoder and not other_input and not names & other:
        level = "paper encoder-decoder" if report["source_encoder"] else "paper decoder"
    elif report["source_encoder"] and not other_input and not names & other:
        level = "byte encoder"
    else:
        level = "shared core only"
    report["level"] = level
    return report
