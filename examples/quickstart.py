"""Create, inspect, save, load and run a model (untrained, so the text is noise)."""
import tempfile

import bitsformer as bf

model = bf.create("nano")                      # nano, tiny, small, base, large, xl, xxl, xxxl
print("parameters:", model.num_parameters())
print("patches   :", bf.patches(model, "Hello world"))   # one byte each until the patcher is trained
print("output    :", repr(bf.generate(model, "Once upon", max_new_bytes=20)))

with tempfile.TemporaryDirectory() as folder:
    model.save_pretrained(folder)
    model = bf.load(folder)
    print("reloaded  :", type(model).__name__)
