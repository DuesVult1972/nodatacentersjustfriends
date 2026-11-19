"""Exit 0 only if every safetensors shard in the folder is fully downloaded."""
import json, os, struct, sys
d = sys.argv[1]
files = [f for f in os.listdir(d) if f.endswith(".safetensors")]
ok = bool(files) and not any(f.startswith("part.") for f in os.listdir(d))
for f in files:
    p = os.path.join(d, f)
    with open(p, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        hdr = json.loads(h.read(n))
    end = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
    ok &= os.path.getsize(p) == 8 + n + end
sys.exit(0 if ok else 1)
