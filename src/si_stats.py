#!/usr/bin/env python3
"""
Numbers of the supplementary tables: results/summary/si_stats.json.
  full       every model of each dataset: record P/R/F1, field-average P/R/F1, macro F1, records per paper,
             and for HEA / Perovskite the source-verified record and field precision (Tables S10-S14)
  fields     per-field P / R / F1 / value accuracy on found samples (Tables S4-S8)
  boot       paired bootstrap (test papers resampled, 2000 draws, seed 0) of B - A for macro F1 and field
             precision (Table S18)
  lengths    test-paper length in tokens (Table S1)
  claude     Claude token use and wall time per paper (Table S15), from the raw Claude run files

Needs results/<dataset>/<model>.scores.json (score.py; Mistral-Large-3 on NFM with --skip-error-papers),
<model>.extras.scores.json (score.py --extras, HEA and Perovskite) and results/summary/fields_<dataset>.json
(field_report.py).

  python src/si_stats.py
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ["hea", "perovskite", "nfm", "nfm_enhanced"]
ARMS = ["raw_llama8b", "sft_llama8b", "raw_llama70b", "sft_llama70b", "raw_qwen38_27b", "sft_qwen38_27b",
        "raw_nemotron_ultra", "raw_mistral_large3", "raw_gptoss120b", "raw_llama405b", "raw_claude_opus55_high",
        "raw_claude_fable51_high"]
PAIRS = [("raw_llama8b", "sft_llama8b"), ("raw_llama70b", "sft_llama70b"), ("raw_qwen38_27b", "sft_qwen38_27b"),
         ("raw_claude_fable51_high", "sft_llama8b"), ("raw_claude_fable51_high", "sft_llama70b"),
         ("raw_claude_fable51_high", "sft_qwen38_27b"), ("raw_claude_opus55_high", "raw_claude_fable51_high"),
         ("raw_nemotron_ultra", "sft_llama70b"), ("raw_nemotron_ultra", "sft_qwen38_27b")]


def prf(tp, p, g):
    P = tp / p if p else 0.0
    R = tp / g if g else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def agg(per, papers, fields):
    tot = {f: [0, 0, 0] for f in ["record"] + fields}
    for d in papers:
        for f in tot:
            c = per[d][f]
            tot[f][0] += c["tp"]; tot[f][1] += c["pred"]; tot[f][2] += c["gold"]
    m = {f: prf(*v) for f, v in tot.items()}
    return {"rP": m["record"][0], "rR": m["record"][1], "rF1": m["record"][2],
            "fP": sum(m[f][0] for f in fields) / len(fields), "fR": sum(m[f][1] for f in fields) / len(fields),
            "fF1": sum(m[f][2] for f in fields) / len(fields), "mF1": sum(m[f][2] for f in fields) / len(fields),
            "per_field": {f: dict(zip("PRF", m[f])) for f in fields}}


def load(s, a, suffix=".scores.json"):
    p = ROOT / "results" / s / f"{a}{suffix}"
    return json.load(open(p)) if p.exists() else None


def main():
    out = {"full": {}, "fields": {}, "boot": {}, "lengths": {}, "claude": {}}
    for s in DATASETS:
        out["full"][s], out["fields"][s], out["boot"][s] = {}, {}, []
        per_all = {}
        fr = ROOT / "results/summary" / f"fields_{s}.json"
        fr = json.load(open(fr)) if fr.exists() else None
        for a in ARMS:
            x = load(s, a)
            if not x:
                continue
            fields = [k for k, v in x["summary"].items() if isinstance(v, dict) and k != "record"]
            per = x["per_paper"]
            per_all[a] = per
            r = agg(per, list(per), fields)
            n = len(per)
            npred = sum(per[d]["record"]["pred"] for d in per) / n
            ngold = sum(per[d]["record"]["gold"] for d in per) / n
            row = {k: round(v, 4) for k, v in r.items() if k != "per_field"}
            row.update({"n": n, "pred_per_paper": round(npred, 2), "gold_per_paper": round(ngold, 2)})
            e = load(s, a, ".extras.scores.json")
            if e and s in ("hea", "perovskite"):
                er = agg(e["per_paper"], list(e["per_paper"]), fields)
                row.update({"rP_paper": round(er["rP"], 4), "fP_paper": round(er["fP"], 4)})
            out["full"][s][a] = row
            acc = fr["models"].get(a, {}).get("fields", {}) if fr else {}
            out["fields"][s][a] = {f: {"P": round(v["P"], 3), "R": round(v["R"], 3), "F1": round(v["F"], 3),
                                       "acc": (round(acc[f]["acc"], 3) if acc.get(f, {}).get("acc") is not None else None),
                                       "n": acc.get(f, {}).get("n")} for f, v in r["per_field"].items()}
        rng = random.Random(0)
        for A, B in PAIRS:
            if A not in per_all or B not in per_all:
                continue
            papers = sorted(set(per_all[A]) & set(per_all[B]))
            fields = list(out["fields"][s][A])
            base = {k: agg(per_all[B], papers, fields)[k] - agg(per_all[A], papers, fields)[k] for k in ("mF1", "fP")}
            draws = {"mF1": [], "fP": []}
            for _ in range(2000):
                smp = [rng.choice(papers) for _ in papers]
                ra, rb = agg(per_all[A], smp, fields), agg(per_all[B], smp, fields)
                for k in draws:
                    draws[k].append(rb[k] - ra[k])
            ci = {k: [round(sorted(v)[50], 3), round(sorted(v)[1949], 3)] for k, v in draws.items()}
            out["boot"][s].append({"A": A, "B": B, "n": len(papers), "d_mF1": round(base["mF1"], 3), "ci_mF1": ci["mF1"],
                                   "d_fP": round(base["fP"], 3), "ci_fP": ci["fP"]})
        toks = sorted(json.loads(l)["n_tokens"] for l in open(ROOT / "work" / s / "papers.jsonl")
                      if json.loads(l)["split"] == "test")
        out["lengths"][s] = {"n": len(toks), "p50": toks[len(toks) // 2], "p90": toks[int(.9 * len(toks))],
                             "max": toks[-1], "over_52k": sum(t > 52000 for t in toks)}
        for m in ("opus55", "fable51"):
            p = ROOT / "results" / s / f"claude_{m}_high.jsonl"
            if not p.exists():
                continue
            R = [json.loads(l) for l in open(p)]
            U = [r.get("usage") or {} for r in R]  # input tokens include prompt-cache reads and writes
            u_in = [sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
                    for u in U]
            u_out = [u.get("output_tokens") or 0 for u in U]
            u_th = [(u.get("output_tokens_details") or {}).get("thinking_tokens") or 0 for u in U]
            w = [r.get("wall_s") or 0 for r in R]
            out["claude"].setdefault(s, {})[m] = {"papers": len(R), "input_tokens_mean": round(sum(u_in) / len(R)),
                                                  "output_tokens_mean": round(sum(u_out) / len(R)),
                                                  "thinking_tokens_mean": round(sum(u_th) / len(R)),
                                                  "wall_s_median": round(sorted(w)[len(w) // 2], 1)}
    dst = ROOT / "results/summary/si_stats.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("wrote", dst)


if __name__ == "__main__":
    main()
