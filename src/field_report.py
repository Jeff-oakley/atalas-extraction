#!/usr/bin/env python3
"""
Per-field numbers for every model of one dataset (Fig. 4, Tables S4-S8). For each model and field:
  e2e_F1    end-to-end field F1 as in score.py (strict)
  acc       value accuracy on found samples: among prediction-annotation pairs matched on the record key whose
            annotated value is reported, the fraction whose predicted value is correct
  n         number of such pairs
  nr_rate   among those pairs, the fraction where the prediction says N/R (missed value)
Writes results/summary/fields_<dataset>.json.

  NER_DATASET=hea python src/field_report.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from systems import DATA, DATASET, INFERRED, KEY, ROOT, TYPES  # noqa: E402
from score import SCORED, field_ok, load_pred, match_records, reported, score_paper, summarize  # noqa: E402


def main():
    gold = {r["doi"]: r["records"] for r in map(json.loads, open(DATA / "gold.jsonl")) if r["split"] == "test"}
    models = sorted((ROOT / "results" / DATASET).glob("*.jsonl"))
    out = {"dataset": DATASET, "key": KEY, "fields": SCORED, "inferred": sorted(INFERRED),
           "types": {f: TYPES.get(f) for f in SCORED}, "n_papers": len(gold), "models": {}}
    for path in models:
        pred = load_pred(str(path))
        per, acc = {}, defaultdict(lambda: [0, 0, 0])
        for doi, g in gold.items():
            p = [r for r in pred.get(doi, []) if reported(r.get(KEY))]
            per[doi] = score_paper(p, g, doi)
            for i, j in match_records(p, g):
                for f in SCORED:
                    if reported(g[j].get(f)):
                        a = acc[f]
                        a[0] += 1
                        a[1] += bool(field_ok(f, p[i].get(f), g[j].get(f)))
                        a[2] += not reported(p[i].get(f))
        s = summarize(per)
        out["models"][path.stem] = {
            "record_F1": s["record"]["F1"], "record_P": s["record"]["P"], "record_R": s["record"]["R"],
            "macro_F1": s["macro_F1"],
            "fields": {f: {"e2e_F1": s[f]["F1"], "acc": (acc[f][1] / acc[f][0]) if acc[f][0] else None,
                           "n": acc[f][0], "nr_rate": (acc[f][2] / acc[f][0]) if acc[f][0] else None}
                       for f in SCORED}}
    dst = ROOT / "results" / "summary" / f"fields_{DATASET}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("wrote", dst, len(out["models"]), "models")


if __name__ == "__main__":
    main()
