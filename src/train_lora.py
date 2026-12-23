#!/usr/bin/env python3
"""
LoRA supervised fine-tuning with data parallelism (used for Llama-3.1-8B): paper text -> JSON records, loss on
the JSON target only, with the same prompt as inference (prompt.py).

- Base weights are bf16 and frozen; LoRA weights (rank 64, alpha 128, dropout 0.05, attention and MLP
  projections) are fp32; the forward pass runs under torch.autocast(bf16).
- Data parallel (DDP) over all local devices, one sequence per rank per micro-step, gradient checkpointing.
- Papers longer than --max-len tokens: the Introduction/Background is removed first, then the text is truncated;
  targets longer than MAX_TARGET tokens are skipped.
- AdamW, no weight decay, 5% linear warm-up then cosine decay. Stops at the first non-finite loss.
- Saves the PEFT adapter (and one per epoch with --save-every-epoch); merge_lora.py makes a merged checkpoint
  for vLLM.
- Written for Intel Data Center GPU Max (torch.xpu, xccl backend) on the ALCF Aurora system; on NVIDIA GPUs use
  torch.cuda and the nccl backend instead (see README).

  NER_DATASET=hea torchrun --standalone --nproc_per_node 12 src/train_lora.py \
      --base meta-llama/Llama-3.1-8B-Instruct --out runs/hea/sft_llama8b --epochs 2 --lr 1e-4 \
      --max-len 12288 --grad-accum 2 --save-every-epoch
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
NER = HERE.parent
sys.path.insert(0, str(HERE))
from systems import DATA  # noqa: E402  work/<NER_DATASET>/
from prompt import messages, target  # noqa: E402
import chunked_attention  # noqa: E402


CE_CHUNK = 1024
# The one training paper with an 8,035-token target (44 records) GPU-segfaults
# on XPU (copy engine, same address every run) whenever it is included; the
# next longest target is 5,117 tokens. Skip targets above this length.
MAX_TARGET = 6144


def chunk_ce(h, y, w):
    return torch.nn.functional.cross_entropy((h @ w.t()).float(), y, reduction="sum")


def log(*a):
    if int(os.environ.get("RANK", 0)) == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


INTRO_RE = re.compile(r"(?m)^#{1,6} +(?:\d+\.?\s*)?(introduction|background)\b.*$", re.I)
HEAD_RE = re.compile(r"(?m)^#{1,6} +.*$")


def drop_intro(text):
    """Remove Introduction/Background sections: they rarely hold the paper's own values."""
    out, pos = [], 0
    for m in INTRO_RE.finditer(text):
        nxt = HEAD_RE.search(text, m.end())
        out.append(text[pos:m.start()])
        pos = nxt.start() if nxt else len(text)
    out.append(text[pos:])
    return "".join(out)


def template_kwargs():
    """apply_chat_template kwargs from NER_TEMPLATE_KWARGS ("k=v,k2=v2"), e.g.
    enable_thinking=false for Qwen3.x, matching infer.py --template-kwargs."""
    out = {}
    for kv in filter(None, os.environ.get("NER_TEMPLATE_KWARGS", "").split(",")):
        k, v = kv.split("=", 1)
        out[k.strip()] = {"true": True, "false": False}.get(v.strip().lower(), v.strip())
    return out


def end_of_turn(tok):
    """End-of-turn token appended to SFT targets: Llama-3 <|eot_id|>, Qwen <|im_end|>."""
    for t in ("<|eot_id|>", "<|im_end|>"):
        if t in tok.get_vocab():
            return t
    return tok.eos_token


def build_sft(tok, papers, gold, split, max_len, max_docs=0):
    g = {r["doi"]: r["records"] for r in map(json.loads, open(gold))}
    tkw, eot = template_kwargs(), end_of_turn(tok)
    out, skipped, truncated, compacted = [], 0, 0, 0
    for r in map(json.loads, open(papers)):
        if r["split"] != split or r["doi"] not in g:
            continue
        t_ids = tok.encode(target(g[r["doi"]]) + eot, add_special_tokens=False)
        if len(t_ids) > min(max_len // 2, MAX_TARGET):
            skipped += 1
            continue
        text = r["text"]
        prompt = tok.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True, **tkw)
        p_ids = tok.encode(prompt, add_special_tokens=False)
        if len(p_ids) + len(t_ids) > max_len:  # drop Introduction/Background first
            text = drop_intro(text)
            prompt = tok.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True, **tkw)
            p_ids = tok.encode(prompt, add_special_tokens=False)
            if len(p_ids) + len(t_ids) <= max_len:
                compacted += 1
        over = len(p_ids) + len(t_ids) - max_len
        if over > 0:  # still too long: truncate the paper text, keep the full target
            text_ids = tok.encode(text, add_special_tokens=False)
            text = tok.decode(text_ids[:len(text_ids) - over - 16]) + "\n[... truncated ...]"
            prompt = tok.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True, **tkw)
            p_ids = tok.encode(prompt, add_special_tokens=False)
            truncated += 1
        out.append({"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids})
        if max_docs and len(out) >= max_docs:
            break
    print(f"SFT build: {compacted} papers fit after dropping the introduction, "
          f"{truncated} truncated to fit {max_len}", flush=True) if int(os.environ.get("RANK", 0)) == 0 else None
    return out, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="HF id or local path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--papers", default=str(DATA / "papers.jsonl"))
    ap.add_argument("--gold", default=str(DATA / "gold.jsonl"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-len", type=int, default=16384,
                    help="SFT max sequence length: longer papers are truncated (target kept); >~20k "
                         "tokens GPU-segfaults on XPU (logs/probe_b*.txt)")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=0, help="default: 2*rank")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (smoke tests)")
    ap.add_argument("--max-docs", type=int, default=0, help="use only the first N docs (smoke tests)")
    ap.add_argument("--longest-first", action="store_true",
                    help="smoke tests: train on the longest examples to measure peak memory")
    ap.add_argument("--full-logits", action="store_true",
                    help="SFT: compute logits/loss over all positions (debug; default keeps only target positions)")
    ap.add_argument("--attn", default="chunked",
                    help="transformers attn_implementation; 'chunked' = chunked_attention.py "
                         "(XPU SDPA has no memory-efficient training kernel)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--save-every-epoch", action="store_true",
                    help="also save <out>/epochN after each full epoch (the final one is <out>)")
    args = ap.parse_args()

    dist.init_process_group("xccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.xpu.set_device(local)
    dev = torch.device(f"xpu:{local}")
    torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    chunked_attention.register()
    tok = AutoTokenizer.from_pretrained(args.base)
    data, skipped = build_sft(tok, args.papers, args.gold, args.split, args.max_len,
                              0 if args.longest_first else args.max_docs)
    if args.longest_first:
        data = sorted(data, key=lambda d: -len(d["input_ids"]))[:args.max_docs or None]
    log(f"SFT: {len(data)} examples ({skipped} longer than {args.max_len} skipped), "
        f"{sum(len(d['input_ids']) for d in data)/1e6:.1f}M tokens")

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16,
                                                 attn_implementation=args.attn)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha or 2 * args.rank, lora_dropout=args.dropout,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    lm_w = None
    if not args.full_logits:
        out_emb = model.get_output_embeddings()
        lm_w = out_emb.weight  # frozen; vocab projection done in chunk_ce
        model.base_model.model.lm_head = torch.nn.Identity()
    model.enable_input_require_grads()
    model.train()  # HF gradient checkpointing is skipped in eval mode (the from_pretrained default)
    model.to(dev)
    if lm_w is not None:
        lm_w = lm_w.to(dev)  # no longer a submodule after the Identity swap, so .to(dev) skipped it
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable params {n_train/1e6:.1f}M, world {world}")
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local])

    rng = random.Random(args.seed)
    order = list(range(len(data)))
    steps_per_epoch = len(data) // (world * args.grad_accum)
    total = max(1, int(steps_per_epoch * args.epochs))
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = max(1, int(total * args.warmup))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            weight_decay=0.0, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    log(f"{total} optimizer steps ({steps_per_epoch}/epoch, global batch {world * args.grad_accum})")

    def save(path):
        if rank == 0:
            Path(path).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(path)
            tok.save_pretrained(path)
            json.dump(vars(args) | {"world": world, "steps": step}, open(Path(path) / "train_args.json", "w"), indent=1)
            log(f"saved adapter to {path}")
        dist.barrier()

    step, micro, t0, tok_seen, epoch = 0, 0, time.time(), 0, 0
    run_loss = torch.zeros(2, device=dev)
    while step < total:
        if not args.longest_first:
            rng.shuffle(order)
        mine = order[rank::world][: steps_per_epoch * args.grad_accum]
        for idx in mine:
            ex = data[idx]
            ids = torch.tensor([ex["input_ids"]], device=dev)
            lab = torch.tensor([ex["labels"]], device=dev)
            sync = (micro + 1) % args.grad_accum == 0
            ctx = ddp.no_sync() if not sync else torch.enable_grad()
            with ctx, torch.autocast("xpu", dtype=torch.bfloat16):
                if not args.full_logits:
                    # Hidden states only where a target token is predicted (the
                    # JSON); lm_head is an Identity, so ".logits" are hidden
                    # states, and the vocab projection + CE run in checkpointed
                    # chunks. A single tensor > 4 GiB (e.g. 9k targets x 128k
                    # vocab in fp32) GPU-segfaults on XPU (copy engine).
                    keep = (lab[0, 1:] != -100).nonzero().squeeze(1)
                    h = ddp(input_ids=ids, logits_to_keep=keep).logits[0]
                    y = lab[0, keep + 1]
                    loss = sum(checkpoint(chunk_ce, h[i:i + CE_CHUNK], y[i:i + CE_CHUNK], lm_w, use_reentrant=False)
                               for i in range(0, len(y), CE_CHUNK)) / len(y)
                else:
                    loss = ddp(input_ids=ids, labels=lab).loss
                (loss / args.grad_accum).backward()
            run_loss += torch.stack([loss.detach().float(), torch.ones((), device=dev)])
            tok_seen += ids.numel()
            micro += 1
            if not sync:
                continue
            if not torch.isfinite(loss.detach()):
                raise SystemExit(f"non-finite loss at step {step} on rank {rank}")
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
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
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
