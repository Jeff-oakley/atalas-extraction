#!/usr/bin/env python3
"""
Merge a LoRA adapter into its base model and save a full bf16 checkpoint
for vLLM inference.

  python src/merge_lora.py --adapter runs/hea/sft_llama8b --out runs/hea/sft_llama8b_merged
"""
import argparse
import json
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = json.load(open(Path(args.adapter) / "adapter_config.json"))["base_model_name_or_path"]
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.out)
    print(f"merged {args.adapter} (base {base}) -> {args.out}")


if __name__ == "__main__":
    main()
