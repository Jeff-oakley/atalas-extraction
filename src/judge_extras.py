#!/usr/bin/env python3
"""
Source verification of unmatched predictions (Table S14): for every predicted record that matches no annotated
record, two judges decide whether the paper itself prepared that sample, so that the annotation only missed it.
A record counts as "annotation missed" only if BOTH judges say yes and both verbatim evidence quotes are found in
the paper; score.py --extras then counts such records neither as true nor as false positives.

Judges: Nemotron-3-Ultra through an OpenAI-compatible endpoint (the study used the ALCF Inference Endpoints) and
Qwen3.8-27B with vLLM, thinking on, greedy decoding.

Candidates: for every test paper, the unmatched predicted records of every model in results/<dataset>/*.jsonl,
deduplicated by record signature, so the verdict on a record is the same for every model. Verdicts are cached in
work/<dataset>/judge/<judge>.jsonl, one row per (doi, signature); rerunning only judges new candidates.

  NER_DATASET=hea python src/judge_extras.py --judge nemotron     # endpoint: JUDGE_BASE_URL / JUDGE_API_KEY
  NER_DATASET=hea python src/judge_extras.py --judge qwen --tensor-parallel-size 4
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from systems import DATA, DATASET, FIELDS, KEY, ROOT  # noqa: E402

JUDGES = {
    "nemotron": {"cluster": "tara", "model": "nemotron-3-ultra"},
    "qwen": {"model": "Qwen/Qwen3.8-27B"},
}

JUDGE_SYSTEM = """You check records that an information-extraction system produced from a
materials-science research paper. The paper's own samples were also
recorded by a human annotator; each record below was NOT found among the
annotator's records. For each record decide whether it describes a sample
that THIS paper itself prepared (synthesized, made) and reports on.

Answer "yes" only if all of these hold:
- the paper itself prepares this material (not only cites it from other work,
  not a review of other studies, not a hypothetical or computed-only composition).
  Sentences and table rows that carry a citation (e.g. "[40]", "ref. 12",
  "reported by Smith et al.") describe other work, also inside comparison
  tables of this paper;
- the formula is the one the paper uses for that sample (a general formula
  with the paper's stated value of x substituted counts; a miscalculated or
  invented formula does not);
- it is a material of the kind the paper is studied for (not an impurity
  phase, an electrode, a substrate or a precursor);
- if the annotator already recorded a sample with the same formula, this
  record must be a genuinely different sample of this paper (e.g. made by a
  different method or at a different temperature), not a duplicate.
Otherwise answer "no".

For every "yes", quote one sentence or table row from the paper, verbatim,
that shows the paper prepared this sample. Do not paraphrase the quote.

Return only a JSON array with one object per record:
[{"id": <record id>, "verdict": "yes" or "no", "sample": "<for yes: the paper's name or code of that sample, e.g. B-1x-SSR950 or Li6.4La3Zr1.4Ta0.6O12 sintered at 1200 C>", "reason": "<one sentence>", "evidence": "<verbatim quote or empty>"}]

Records that describe the same sample of the paper get the same "sample" name."""


def signature(r):
    return json.dumps({k: str(r.get(k, "N/R")).strip() for k in FIELDS}, ensure_ascii=False, sort_keys=True)


def candidates():
    """doi -> {signature: record} over all models (unmatched predicted records only)."""
    from score import load_pred, match_records, reported
    gold = {r["doi"]: r["records"] for r in map(json.loads, open(DATA / "gold.jsonl")) if r["split"] == "test"}
    out = defaultdict(dict)
    models = sorted(glob.glob(str(ROOT / "results" / DATASET / "*.jsonl")))
    for path in models:
        pred = load_pred(path)
        for doi, g in gold.items():
            p = [r for r in pred.get(doi, []) if reported(r.get(KEY))]
            mp = {i for i, _ in match_records(p, g)}
            for i, r in enumerate(p):
                if i not in mp:
                    r = {k: r.get(k, "N/R") for k in FIELDS}
                    out[doi].setdefault(signature(r), r)
    return gold, out, models


def norm(s):
    s = re.sub(r"<[^>]+>", " ", str(s))  # HTML table cells, <math>
    s = re.sub(r"\\(?:text|mathrm|mathbf|rm|mathit)\s*", "", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def evidence_found(quote, text):
    q, t = norm(quote), norm(text)
    if len(q) < 15:
        return False
    if q in t:
        return True
    try:
        from rapidfuzz import fuzz
        return fuzz.partial_ratio(q, t) >= 90
    except ImportError:
        return False


def user_message(text, gold_recs, cands):
    rec = [{k: r.get(k) for k in FIELDS} for r in gold_recs]
    lines = [f"Paper text:\n\n{text}\n",
             "Samples the annotator recorded for this paper:",
             json.dumps(rec, ensure_ascii=False, indent=0),
             "\nRecords to check:"]
    for i, (_, r) in enumerate(cands, 1):
        lines.append(json.dumps({"id": i, **r}, ensure_ascii=False))
    lines.append("\nReturn the JSON array.")
    return "\n".join(lines)


def parse(text, n):
    from prompt import parse_output
    from infer import strip_reasoning
    recs, _ = parse_output(strip_reasoning(text))
    out = {}
    for r in recs:
        try:
            out[int(r.get("id"))] = r
        except (TypeError, ValueError):
            continue
    return out


def cache_rows(path):
    """Rows of a verdict cache plus its shard files (<stem>.s<i>.jsonl, written by --shard)."""
    path = Path(path)
    rows = []
    for f in [path] + sorted(path.parent.glob(path.stem + ".s*.jsonl")):
        if f.exists():
            rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def run_judge(judge, msgs, args, label):
    """Yields (call index, raw text, error) for every message list."""
    if judge == "nemotron":
        from openai import OpenAI
        base = os.environ.get("JUDGE_BASE_URL", "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1")

        def api_key():
            """JUDGE_API_KEY, else an ALCF access token (pip install alcf-tokens; alcf-tokens login inference)."""
            if os.environ.get("JUDGE_API_KEY"):
                return os.environ["JUDGE_API_KEY"]
            from alcf_tokens.auth import get_access_token
            return get_access_token("inference")

        def one(k):
            err = None
            for attempt in range(3):
                try:
                    cl = OpenAI(api_key=api_key(), base_url=base, timeout=3600, max_retries=0)
                    r = cl.chat.completions.create(model=JUDGES["nemotron"]["model"], messages=msgs[k],
                                                   temperature=0.0, max_tokens=args.max_tokens)
                    return k, r.choices[0].message.content or "", None
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"[:300]
                    time.sleep(20 * (attempt + 1))
            return k, "", err
        with ThreadPoolExecutor(args.workers) as ex:
            for n, (k, raw, err) in enumerate(ex.map(one, range(len(msgs))), 1):
                print(f"[{n}/{len(msgs)}] {label(k)} {'ERROR ' + err if err else 'ok'}", flush=True)
                yield k, raw, err
    else:
        from vllm import LLM, SamplingParams
        llm = LLM(model=JUDGES["qwen"]["model"], dtype="bfloat16", tensor_parallel_size=args.tensor_parallel_size,
                  enforce_eager=True, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs)
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
        step = 2 * args.max_num_seqs
        for b in range(0, len(msgs), step):
            ks = list(range(b, min(b + step, len(msgs))))
            outs = llm.chat([msgs[k] for k in ks], sp, chat_template_kwargs={"enable_thinking": True}, use_tqdm=False)
            for k, o in zip(ks, outs):
                c = o.outputs[0]
                yield k, c.text, None if c.finish_reason == "stop" else "finish=" + c.finish_reason
            print(f"{ks[-1] + 1}/{len(msgs)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=JUDGES, required=True)
    ap.add_argument("--tensor-parallel-size", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--max-tokens", type=int, default=24000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-num-seqs", type=int, default=4, help="vLLM concurrency (qwen judge)")
    ap.add_argument("--max-records", type=int, default=40, help="records per judge call (longer lists are split)")
    ap.add_argument("--limit", type=int, default=0, help="first N calls only (smoke tests)")
    ap.add_argument("--redo-unparsed", action="store_true",
                    help="judge again the items whose cached verdicts are all unparsed (e.g. Qwen thinking hit "
                         "--max-tokens); the newer row wins where readers keep the last row per item")
    ap.add_argument("--shard", default="", help="I/N: run every N-th call starting at I and write "
                    "<cache stem>.s<I>.jsonl (several judge instances on one node); merge with cat afterwards")
    args = ap.parse_args()
    texts = {r["doi"]: r["text"] for r in map(json.loads, open(DATA / "papers.jsonl")) if r["split"] == "test"}
    (DATA / "judge").mkdir(parents=True, exist_ok=True)

    gold, cands, models = candidates()
    out = DATA / "judge" / f"{args.judge}.jsonl"
    done = {(r["doi"], r["signature"]) for r in cache_rows(out) if r.get("parsed") or not args.redo_unparsed}
    calls = []
    for doi, c in sorted(cands.items()):
        todo = [(s, r) for s, r in c.items() if (doi, s) not in done]
        for b in range(0, len(todo), args.max_records):
            calls.append((doi, todo[b:b + args.max_records]))
    calls = calls[:args.limit] if args.limit else calls
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        calls, out = calls[i::n], out.with_name(f"{out.stem}.s{i}.jsonl")
    print(f"{len(models)} models, {sum(len(c) for c in cands.values())} candidate records in {len(cands)} papers; "
          f"{sum(len(c) for _, c in calls)} to judge in {len(calls)} calls", flush=True)
    if not calls:
        return
    msgs = [[{"role": "system", "content": JUDGE_SYSTEM},
             {"role": "user", "content": user_message(texts[d], gold[d], c)}] for d, c in calls]
    for k, raw, err in run_judge(args.judge, msgs, args, lambda k: calls[k][0]):
        d, c = calls[k]
        v = parse(raw, len(c)) if raw else {}
        with out.open("a") as f:
            for i, (s, r) in enumerate(c, 1):
                x = v.get(i, {})
                yes = str(x.get("verdict", "")).strip().lower() == "yes"
                ev = str(x.get("evidence", "") or "")
                f.write(json.dumps({"doi": d, "signature": s, "record": r, "verdict": "yes" if yes else "no",
                                    "parsed": i in v, "sample": str(x.get("sample", "") or ""),
                                    "reason": x.get("reason", ""), "evidence": ev,
                                    "evidence_found": bool(yes and evidence_found(ev, texts[d])),
                                    "error": err}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
