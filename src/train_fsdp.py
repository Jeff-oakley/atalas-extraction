#!/usr/bin/env python3
"""
LoRA supervised fine-tuning with a sharded frozen base (FSDP2), for models that do not fit one device with DDP
(used for Llama-3.1-70B, Qwen3.8-27B and Llama-3.1-8B on Perovskite). Same data, prompt, loss (target tokens only,
chunked cross-entropy) and schedule as train_lora.py, whose helpers are imported.

- The model is built on the meta device, sharded per decoder layer (fully_shard), then materialised on the
  device. Rank 0 reads the base checkpoint once and broadcasts it (set_model_state_dict, broadcast_from_rank0).
- bf16 frozen base, fp32 LoRA weights, bf16 compute (MixedPrecisionPolicy), fp32 gradient reduction.
- Vision-language checkpoints (Qwen3.8-27B): the text tower only; LoRA also on the linear-attention projections.
- lm_head is replaced by Identity and its frozen weight is replicated on every rank for the chunked CE.
- Saves a PEFT adapter (merge with merge_lora.py, or merge_lora_vl.py for Qwen3.8-27B).
- Written for Intel Data Center GPU Max (torch.xpu, xccl backend) on the ALCF Aurora system (see README).

  NER_DATASET=hea NER_ATTN_BLOCK=512 torchrun --standalone --nproc_per_node 12 src/train_fsdp.py \
      --base meta-llama/Llama-3.1-70B-Instruct --out runs/hea/sft_llama70b --epochs 2 --lr 1e-4 \
      --max-len 12288 --grad-accum 2 --save-every-epoch --pad-to-max
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

TRACE = os.environ.get("NER_TRACE") == "1"
EMPTY_CACHE = os.environ.get("NER_EMPTY_CACHE") == "1"  # debug: release cached blocks after each step

from train_lora import CE_CHUNK, NER, DATA, build_sft, chunk_ce, log, chunked_attention


LLAMA_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
# Qwen3.5-architecture models (Qwen3.8): full-attention layers use the Llama names,
# Gated DeltaNet (linear attention) layers project with in_proj_qkv / in_proj_z / out_proj.
QWEN35_TARGETS = LLAMA_TARGETS + ",in_proj_qkv,in_proj_z,out_proj"


def text_only(cfg):
    """Vision-language checkpoints (Qwen3.8 = qwen3_5): train the text tower only.
    Returns (config to build, checkpoint key -> text-model key mapper)."""
    if getattr(cfg, "text_config", None) is not None and cfg.model_type == "qwen3_5":
        def remap(k):
            if k.startswith("model.visual.") or k.startswith("mtp."):
                return None
            return k.replace("model.language_model.", "model.", 1)
        return cfg.text_config, remap
    return cfg, (lambda k: k)


def load_full_state_dict(path, remap=lambda k: k):
    """bf16 state dict from a local dir or HF-cache snapshot (rank 0 only)."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    d = Path(path) if Path(path).is_dir() else Path(snapshot_download(path, allow_patterns=["*.safetensors", "*.json"]))
    sd = {}
    for f in sorted(d.glob("*.safetensors")):
        for k, v in load_file(str(f)).items():
            k2 = remap(k)
            if k2 is not None:
                sd[k2] = v
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--papers", default=str(DATA / "papers.jsonl"))
    ap.add_argument("--gold", default=str(DATA / "gold.jsonl"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--longest-first", action="store_true")
    ap.add_argument("--attn", default="chunked")
    ap.add_argument("--lora-targets", default="", help="comma list; default by architecture (Llama / Qwen3.5)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--save-every-epoch", action="store_true")
    ap.add_argument("--no-save", action="store_true", help="smoke tests")
    ap.add_argument("--pad-to-max", action="store_true",
                    help="right-pad every example to --max-len (labels -100) so all ranks run identical shapes; "
                         "uneven lengths across ranks GPU-segfault deterministically under FSDP on XPU")
    ap.add_argument("--only-idx", default="", help="debug: comma-separated example indices, repeated to fill the run")
    args = ap.parse_args()

    dist.init_process_group("xccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.xpu.set_device(local)
    dev = torch.device(f"xpu:{local}")
    torch.manual_seed(args.seed)

    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    chunked_attention.register()
    tok = AutoTokenizer.from_pretrained(args.base)
    data, skipped = build_sft(tok, args.papers, args.gold, args.split, args.max_len,
                              0 if (args.longest_first or args.only_idx) else args.max_docs)
    if args.only_idx:  # indices into the unsorted training set (as printed by NER_TRACE)
        sel = [data[int(i)] for i in args.only_idx.split(",")]
        data = sel * (world * args.grad_accum * 4)
    elif args.longest_first:
        data = sorted(data, key=lambda d: -len(d["input_ids"]))[:args.max_docs or None]
    log(f"SFT: {len(data)} examples ({skipped} skipped), {sum(len(d['input_ids']) for d in data)/1e6:.1f}M tokens")

    cfg, remap = text_only(AutoConfig.from_pretrained(args.base))
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16,
                                                 attn_implementation=args.attn)
    model.config.use_cache = False
    from peft import LoraConfig, get_peft_model
    lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha or 2 * args.rank, lora_dropout=args.dropout,
                      target_modules=(args.lora_targets or
                                      (QWEN35_TARGETS if cfg.model_type.startswith("qwen3_5") else LLAMA_TARGETS)).split(","),
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    inner = model.get_base_model()
    lm_head_shape = inner.lm_head.weight.shape
    inner.lm_head = torch.nn.Identity()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in inner.model.layers:
        fully_shard(layer, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    model.to_empty(device=dev)
    for m in model.modules():  # non-persistent rotary buffers are not in the checkpoint
        if type(m).__name__.endswith("RotaryEmbedding"):
            m.__init__(m.config, device=dev)

    t0 = time.time()
    full = load_full_state_dict(args.base, remap) if rank == 0 else {}
    lm_w = torch.empty(lm_head_shape, dtype=torch.bfloat16, device=dev)
    if rank == 0:
        lm_w.copy_(full.pop("lm_head.weight"))
    dist.broadcast(lm_w, 0)
    if rank == 0:  # HF names -> PEFT names
        names = {k.replace("base_model.model.", "").replace(".base_layer", ""): k
                 for k in model.state_dict().keys()}
        full = {names[k]: v for k, v in full.items() if k in names}
    # LoRA init before the broadcast: A kaiming (PEFT default), B zero
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_A" in n:
                torch.nn.init.kaiming_uniform_(p.to_local(), a=math.sqrt(5))
            elif "lora_B" in n:
                p.to_local().zero_()
    set_model_state_dict(model, full, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True,
                                                               strict=False))
    del full
    log(f"loaded {args.base} in {time.time()-t0:.0f}s")

    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    log(f"trainable params {n_train/1e6:.1f}M (LoRA), world {world}")

    rng = random.Random(args.seed)
    order = list(range(len(data)))
    steps_per_epoch = len(data) // (world * args.grad_accum)
    total = max(1, int(steps_per_epoch * args.epochs))
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = max(1, int(total * args.warmup))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    log(f"{total} optimizer steps ({steps_per_epoch}/epoch, global batch {world * args.grad_accum})")

    def save(path):
        if args.no_save:
            return
        t = time.time()
        sd = {n: p.full_tensor().cpu() for n, p in model.named_parameters() if p.requires_grad}
        if rank == 0:
            Path(path).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(path, state_dict=sd)
            ac = Path(path) / "adapter_config.json"
            c = json.load(open(ac)); c["base_model_name_or_path"] = args.base
            json.dump(c, open(ac, "w"), indent=1)
            tok.save_pretrained(path)
            json.dump(vars(args) | {"world": world, "steps": step}, open(Path(path) / "train_args.json", "w"), indent=1)
            log(f"saved adapter to {path} ({time.time()-t:.0f}s)")
        dist.barrier()

    step, micro, t0, tok_seen, epoch = 0, 0, time.time(), 0, 0
    run_loss = torch.zeros(2, device=dev)
    while step < total:
        if not args.longest_first:
            rng.shuffle(order)
        mine = order[rank::world][: steps_per_epoch * args.grad_accum]
        for idx in mine:
            ex = data[idx]
            if TRACE:  # localise GPU segfaults to an example: one line per rank per micro-step
                print(f"TRACE rank {rank} step {step} micro {micro} idx {idx} len {len(ex['input_ids'])}", flush=True)
            pad = args.max_len - len(ex["input_ids"]) if args.pad_to_max else 0
            # Right padding is exact for a causal model: real positions never attend to it.
            ids = torch.tensor([ex["input_ids"] + [tok.eos_token_id] * pad], device=dev)
            lab = torch.tensor([ex["labels"] + [-100] * pad], device=dev)
            sync = (micro + 1) % args.grad_accum == 0
            model.set_requires_gradient_sync(sync)
            keep = (lab[0, 1:] != -100).nonzero().squeeze(1)
            h = model(input_ids=ids, logits_to_keep=keep).logits[0]
            y = lab[0, keep + 1]
            loss = sum(checkpoint(chunk_ce, h[i:i + CE_CHUNK], y[i:i + CE_CHUNK], lm_w, use_reentrant=False)
                       for i in range(0, len(y), CE_CHUNK)) / len(y)
            (loss / args.grad_accum).backward()
            run_loss += torch.stack([loss.detach().float(), torch.ones((), device=dev)])
            tok_seen += ids.numel()
            micro += 1
            if not sync:
                continue
            if not torch.isfinite(loss.detach()):
                raise SystemExit(f"non-finite loss at step {step} on rank {rank}")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if EMPTY_CACHE:
                torch.xpu.synchronize(); torch.xpu.empty_cache()
            step += 1
            if step % args.log_every == 0 or step == total:
                dist.all_reduce(run_loss)
                el = time.time() - t0
                mem = torch.xpu.max_memory_allocated(dev) / 2**30
                log(f"step {step}/{total} loss {run_loss[0].item()/run_loss[1].item():.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} tok/s/rank {tok_seen/el:.0f} peak_mem {mem:.1f}GiB")
                run_loss.zero_()
            if step >= total:
                break
        epoch += 1
        if step < total and args.save_every_epoch:
            save(Path(args.out) / f"epoch{epoch}")

    save(args.out)
    # destroy_process_group() races in the oneCCL KVS teardown after a long
    # rank-0 save ("internal_kvs_server put: Broken pipe", SIGABRT), which
    # turns a finished run into exit 1. Everything is saved at this point.
    dist.barrier()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
