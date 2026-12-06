"""Export to Hugging Face Transformers, and talk to the OpenAI-style server. Needs: pip install transformers"""
import json
import tempfile
import threading
import urllib.request

import bitsformer as bf
from bitsformer.deploy.server import make_server

model = bf.create("nano")                     # untrained: the text is noise

try:
    import transformers
    from bitsformer.integrations import hf
except ImportError:
    print("transformers is not installed: skipping that part")
else:
    with tempfile.TemporaryDirectory() as folder:
        hf.export_for_transformers(model, folder)
        loaded = transformers.AutoModelForCausalLM.from_pretrained(folder)
        tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
        out = loaded.generate(**tokenizer("Once upon", return_tensors="pt"), max_new_tokens=8, do_sample=False)
        print("Transformers wrote:", repr(tokenizer.decode(out[0], skip_special_tokens=True)))

server = make_server("text-generation", model, port=0)
threading.Thread(target=server.serve_forever, daemon=True).start()
request = urllib.request.Request(
    f"http://127.0.0.1:{server.server_address[1]}/v1/completions",
    json.dumps({"prompt": "Once upon", "max_tokens": 8, "temperature": 0}).encode(),
    {"Content-Type": "application/json"})
with urllib.request.urlopen(request) as reply:
    print("Server wrote:", repr(json.load(reply)["choices"][0]["text"]))
server.shutdown()
server.server_close()
