#!/usr/bin/env python3
"""
Merge a text-tower LoRA adapter (train_fsdp.py on a Qwen3.5-architecture VL
checkpoint, e.g. Qwen3.8-27B) back into the original checkpoint, shard by
shard, so the result keeps the vision tower / MTP weights and loads in vLLM
as the original architecture.

Adapter keys:    base_model.model.model.layers.N.<mod>.lora_A.weight
Checkpoint keys: model.language_model.layers.N.<mod>.weight
W <- W + (alpha / r) * B @ A, computed in fp32, stored in the checkpoint dtype.
Non-weight files (config, tokenizer, chat template, processor) are copied.

  python src/merge_lora_vl.py --adapter runs/hea/sft_qwen38_27b --out runs/hea/sft_qwen38_27b_merged
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="", help="default: base_model_name_or_path in adapter_config.json")
    args = ap.parse_args()
    ad = Path(args.adapter)
    acfg = json.load(open(ad / "adapter_config.json"))
    base = args.base or acfg["base_model_name_or_path"]
    if not Path(base).is_dir():
        from huggingface_hub import snapshot_download
        base = snapshot_download(base)
    base = Path(base)
    scale = acfg["lora_alpha"] / acfg["r"]
    lora = load_file(str(ad / "adapter_model.safetensors"))
    pairs = {}  # checkpoint key -> (A, B)
    for k, v in lora.items():
        if ".lora_A." not in k:
            continue
        mod = k.replace("base_model.model.", "", 1).replace(".lora_A.weight", "")
        ck = mod.replace("model.", "model.language_model.", 1) + ".weight"
        pairs[ck] = (v, lora[k.replace(".lora_A.", ".lora_B.")])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    for f in sorted(base.glob("*.safetensors")):
        sd = load_file(str(f))
        for k in sd:
            if k in pairs:
                a, b = pairs[k]
                w = sd[k].float() + scale * (b.float() @ a.float())
                sd[k] = w.to(sd[k].dtype)
                done += 1
        save_file(sd, str(out / f.name), metadata={"format": "pt"})
        print(f"{f.name}: merged so far {done}/{len(pairs)}", flush=True)
    if done != len(pairs):
        raise SystemExit(f"only {done} of {len(pairs)} LoRA modules found in the checkpoint")
    for f in base.iterdir():
        if f.suffix != ".safetensors" and f.is_file():
            shutil.copy(f, out / f.name)
    print(f"merged {ad} (scale {scale}) into {base} -> {out}")


if __name__ == "__main__":
    main()
