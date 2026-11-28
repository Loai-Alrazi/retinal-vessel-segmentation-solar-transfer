"""Read-only: does each checkpoint's encoder retain ImageNet DenseNet121 structure?"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np, torch, timm
REPO = Path(sys.argv[1]); IMNET = Path.home() / ".cache/torch/hub/checkpoints/densenet121-a639ec97.pth"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
solar = [REPO / f"models/best_model_densenet_fold{i}.pth" for i in range(5)]
runs = sorted((REPO / "data/interim/capstone_pilot/weights").glob("*.pth"))
files = solar + runs
before = {str(p): sha(p) for p in files}
# ImageNet state remapped to timm features_only names, conv0 averaged to 1 channel (as the loader does)
pat = re.compile(r"^(.*denselayer\d+\.(?:norm|conv))\.((?:[12])\..*)$")
im = {}
for k, v in torch.load(IMNET, map_location="cpu", weights_only=True).items():
    m = pat.match(k); k2 = m.group(1) + m.group(2) if m else k
    if k2.startswith("features."): im["features_" + k2[9:]] = v
im["features_conv0.weight"] = im["features_conv0.weight"].mean(1, keepdim=True)
torch.manual_seed(0)
rnd = {k: v for k, v in timm.create_model("densenet121", pretrained=False, in_chans=1, features_only=True).state_dict().items()}
def enc(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    meta = {k: (v if isinstance(v, (int, float, str, bool)) else type(v).__name__) for k, v in ck.items() if k != "model_state_dict"} if isinstance(ck, dict) and "model_state_dict" in ck else {}
    return {k[8:]: v for k, v in sd.items() if k.startswith("encoder.")}, meta
def corr(a, b):
    a = a.flatten().double(); b = b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])
conv_keys = [k for k in im if k.endswith(".weight") and im[k].ndim == 4]
def profile(e, ref):
    cs = [corr(e[k], ref[k]) for k in conv_keys if k in e and e[k].shape == ref[k].shape]
    return {"n": len(cs), "median": float(np.median(cs)), "min": float(np.min(cs)), "frac>0.5": float(np.mean(np.array(cs) > 0.5))}
out = {"random_vs_imagenet": profile(rnd, im)}
encs = {}
for p in files:
    e, meta = enc(p); encs[p.name] = e
    out[p.name] = {"vs_imagenet": profile(e, im), "vs_random_seed0": profile(e, rnd), "meta": meta,
                   "conv0_vs_imagenet": corr(e["features_conv0.weight"], im["features_conv0.weight"])}
# solar fold-vs-fold (same random seed would correlate without ImageNet)
names = [p.name for p in solar]
out["solar_fold_pairs_median_conv_corr"] = {f"{a}|{b}": profile(encs[a], encs[b])["median"] for i, a in enumerate(names) for b in names[i+1:]}
after = {str(p): sha(p) for p in files}
out["sha_unchanged"] = before == after
out["solar_sha_prefixes"] = [before[str(p)][:8] for p in solar]
print(json.dumps(out, indent=1))
