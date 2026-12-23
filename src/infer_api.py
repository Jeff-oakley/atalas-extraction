#!/usr/bin/env python3
"""
Zero-shot extraction through an OpenAI-compatible chat endpoint. The study used the ALCF Inference Endpoints
(Nemotron-3-Ultra on cluster tara, Mistral-Large-3 on metis, Llama-3.1-405B on sophia); any other server works
with --base-url and an API key in $OPENAI_API_KEY.

Same prompt (prompt.py) and output rows as infer.py: {doi, records, parse_ok, n_input_tokens, n_output_tokens,
finish_reason, raw}. Greedy decoding (temperature 0); --no-think switches thinking off where the server's chat
template supports it. Resumable: papers already in --out are skipped. Papers that fail (context too long, server
error) are written with finish_reason "error" and count as empty predictions; rerun with --retry-errors.

  NER_DATASET=hea python src/infer_api.py --cluster tara --model nemotron-3-ultra --no-think \
      --out results/hea/raw_nemotron_ultra.jsonl
  NER_DATASET=hea python src/infer_api.py --base-url http://localhost:8000/v1 --model <served name> --out ...
ALCF clusters need an access token: pip install alcf-tokens; alcf-tokens login inference.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from systems import DATA  # noqa: E402  work/<NER_DATASET>/
from prompt import messages, parse_output  # noqa: E402

ALCF = "https://inference-api.alcf.anl.gov/resource_server/{}"
BASE = {"sophia": ALCF.format("sophia/vllm/v1"), "metis": ALCF.format("metis/api/v1"), "tara": ALCF.format("tara/api/v1")}


def client(args):
    """OpenAI client for --base-url (key from $OPENAI_API_KEY) or an ALCF cluster (ALCF access token)."""
    import os
    from openai import OpenAI
    if args.base_url:
        return OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"), base_url=args.base_url, timeout=3600,
                      max_retries=0)
    from alcf_tokens.auth import get_access_token
    return OpenAI(api_key=get_access_token("inference"), base_url=BASE[args.cluster], timeout=3600, max_retries=0)


def run_one(args, p):
    last = None
    for attempt in range(args.retries):
        try:
            kw = {}
            if args.no_think:
                kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            inp = p["text"]
            if args.max_input_chars and len(inp) > args.max_input_chars:
                inp = inp[:args.max_input_chars] + "\n[... truncated ...]"
            msgs = messages(inp)
            r = client(args).chat.completions.create(
                model=args.model, messages=msgs, temperature=0.0,
                max_tokens=args.max_tokens, **kw)
            c = r.choices[0]
            text = c.message.content or ""
            recs, ok = parse_output(text)
            u = r.usage
            return {"doi": p["doi"], "records": recs, "parse_ok": ok,
                    "n_input_tokens": getattr(u, "prompt_tokens", None),
                    "n_output_tokens": getattr(u, "completion_tokens", None),
                    "finish_reason": c.finish_reason, "raw": text,
                    "truncated": len(inp) < len(p["text"])}
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"[:500]
            if "context" in last.lower() or "maximum" in last.lower() or "too long" in last.lower():
                break  # does not fit the served context; retrying will not help
            time.sleep(min(60, 10 * (attempt + 1)))
    return {"doi": p["doi"], "records": [], "parse_ok": False, "n_input_tokens": None,
            "n_output_tokens": None, "finish_reason": "error", "raw": "", "error": last}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", choices=BASE, help="ALCF Inference Endpoints cluster")
    ap.add_argument("--base-url", default="", help="any OpenAI-compatible endpoint instead of --cluster")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--papers", default=str(DATA / "papers.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--max-input-chars", type=int, default=0,
                    help="truncate paper text (endpoints with a short served context; 62000 for Mistral-Large-3)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="first N papers only (smoke tests)")
    ap.add_argument("--no-think", action="store_true", help="send enable_thinking=False (Qwen/Nemotron-style templates)")
    ap.add_argument("--retry-errors", action="store_true", help="rerun papers previously written with an error")
    args = ap.parse_args()
    if not (args.cluster or args.base_url):
        ap.error("give --cluster or --base-url")

    out = Path(args.out)
    rows = [json.loads(l) for l in out.open()] if out.exists() else []
    if args.retry_errors:
        rows = [r for r in rows if r.get("finish_reason") != "error"]
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    done = {r["doi"] for r in rows}
    papers = [r for r in map(json.loads, open(args.papers)) if r["split"] == args.split]
    if args.limit:
        papers = papers[:args.limit]
    todo = [p for p in papers if p["doi"] not in done]
    print(f"{len(todo)} papers to run ({len(done)} already done)", flush=True)
    n = 0
    with ThreadPoolExecutor(args.workers) as ex, out.open("a") as f:
        for row in ex.map(lambda p: run_one(args, p), todo):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if row.get("error"):
                print(f"[{n}/{len(todo)}] {row['doi']} ERROR {row['error'][:200]}", flush=True)
            elif n % 10 == 0:
                print(f"[{n}/{len(todo)}] ok", flush=True)


if __name__ == "__main__":
    main()
