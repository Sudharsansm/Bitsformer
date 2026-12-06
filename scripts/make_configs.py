import glob, os
import bitsformer as bf
for old in glob.glob("configs/*.json"):
    os.remove(old)
for name in bf.list_presets():
    c = bf.get_config(name[len("bitsformer-"):] if name.startswith("bitsformer-") else name)
    c.save_pretrained("configs/tmp")
    os.replace("configs/tmp/config.json", f"configs/{name}.json")
os.rmdir("configs/tmp")
print(len(os.listdir("configs")))
