#!/usr/bin/env python3
"""
Run extraction with vLLM over one split and write predictions.

The model is an HF id or local path (zero-shot), or a merged LoRA checkpoint
(fine-tuned models). Output JSONL rows:
{doi, records, parse_ok, n_input_tokens, n_output_tokens, finish_reason, raw}.
Resumable: papers already in --out are skipped, and results are appended in
batches, so a crashed job (Aurora GPU page faults) loses at most one batch.

  NER_DATASET=hea python src/infer.py --llm meta-llama/Llama-3.1-8B-Instruct --out results/hea/raw_llama8b.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from systems import DATA  # noqa: E402  work/<NER_DATASET>/
from prompt import messages, parse_output  # noqa: E402


def template_kwargs(s):
    """JSON, or "k=v,k2=v2" (qsub -v strips quotes): true/false -> bool."""
    s = s.strip()
    if s.startswith("{"):
        return json.loads(s)
    out = {}
    for kv in filter(None, s.split(",")):
        k, v = kv.split("=", 1)
        out[k.strip()] = {"true": True, "false": False}.get(v.strip().lower(), v.strip())
    return out


def is_garbage(text):
    """Numerical failure seen with Qwen3.8 on XPU (vLLM 0.26): token 0 ('!') repeated."""
    return "!" * 32 in text


def strip_reasoning(text):
    """Drop a reasoning section before the answer (gpt-oss harmony 'final' channel, <think>...</think>)."""
    for marker in ("<|channel|>final<|message|>", "assistantfinal", "</think>"):
        if marker in text:
            text = text.rsplit(marker, 1)[1]
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--tokenizer", default=None, help="defaults to --llm")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--split", default="test")
    ap.add_argument("--papers", default=str(DATA / "papers.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--restart-on-garbage", action="store_true",
                    help="exit with code 3 when a whole first-pass batch is garbage (the vLLM engine is stuck in "
                         "the XPU numerical failure); the caller relaunches and the run resumes from --out")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0, help="first N papers only (smoke tests)")
    ap.add_argument("--template-kwargs", default="{}",
                    help='apply_chat_template kwargs as JSON or k=v list, e.g. enable_thinking=false (Qwen3.x) '
                         'or reasoning_effort=low (gpt-oss, which cannot switch reasoning off)')
    ap.add_argument("--enforce-eager", type=int, default=1)
    ap.add_argument("--max-num-seqs", type=int, default=0,
                    help="cap concurrent sequences in vLLM (0 = vLLM default); Qwen3.8 hybrid "
                         "linear attention emits garbage at high concurrency on XPU (vLLM 0.26)")
    ap.add_argument("--language-model-only", action="store_true",
                    help="load only the text model of a vision-language checkpoint (Qwen3.5-397B: the vision "
                         "encoder's start-up profiling segfaults on XPU, vLLM 0.26)")
    ap.add_argument("--retry-garbage", type=int, default=0,
                    help="regenerate outputs that degenerate into repeated '!' up to N more times")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["doi"] for l in out.open()} if out.exists() else set()
    papers = [r for r in map(json.loads, open(args.papers)) if r["split"] == args.split]
    if args.limit:
        papers = papers[:args.limit]
    todo = [p for p in papers if p["doi"] not in done]
    print(f"{len(todo)} papers to run ({len(done)} already done)", flush=True)
    if not todo:
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.llm)
    budget = args.max_model_len - args.max_tokens - 64
    prompts, n_in = [], []
    for p in todo:
        text = p["text"]
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) > budget - 1200:  # leave room for the instructions
            text = tok.decode(ids[:budget - 1200]) + "\n[... truncated ...]"
        s = tok.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True,
                                    **template_kwargs(args.template_kwargs))
        prompts.append(s)
        n_in.append(len(tok.encode(s, add_special_tokens=False)))

    llm = LLM(model=args.llm, tokenizer=args.tokenizer or args.llm, dtype="bfloat16",
              tensor_parallel_size=args.tensor_parallel_size, enforce_eager=bool(args.enforce_eager),
              max_model_len=args.max_model_len,
              **({"max_num_seqs": args.max_num_seqs} if args.max_num_seqs else {}),
              **({"language_model_only": True} if args.language_model_only else {}))
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    idx = list(range(len(todo)))
    for attempt in range(1 + args.retry_garbage):
        rows = {}
        for b in range(0, len(idx), args.batch_size):
            sel = idx[b:b + args.batch_size]
            outs = llm.generate([prompts[i] for i in sel], sp)
            for i, o in zip(sel, outs):
                c = o.outputs[0]
                recs, ok = parse_output(strip_reasoning(c.text))
                rows[i] = {"doi": todo[i]["doi"], "records": recs, "parse_ok": ok,
                           "n_input_tokens": n_in[i], "n_output_tokens": len(c.token_ids),
                           "finish_reason": c.finish_reason, "raw": c.text}
            bad = [i for i in sel if is_garbage(rows[i]["raw"])] if attempt < args.retry_garbage else []
            with out.open("a") as f:
                for i in sel:
                    if i not in bad:
                        f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
            print(f"pass {attempt}: wrote {min(b + args.batch_size, len(idx))}/{len(idx)}"
                  + (f", {len(bad)} garbage outputs held for retry" if bad else ""), flush=True)
            if args.restart_on_garbage and attempt == 0 and len(sel) >= 4 and len(bad) == len(sel):
                print("whole batch garbage: engine stuck, exiting for a restart", flush=True)
                sys.exit(3)
        idx = [i for i in idx if attempt < args.retry_garbage and is_garbage(rows[i]["raw"])]
        if not idx:
            break


if __name__ == "__main__":
    main()
