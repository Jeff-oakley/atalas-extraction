#!/usr/bin/env python3
"""
Builds the working dataset of one dataset (NER_DATASET) from the released annotations and the full texts.

Inputs
    data/expert_annotations.xlsx   annotations and the article-level split (column "Split"), one sheet per dataset.
    --text-dir DIR                 full texts obtained by the user (not redistributed: publisher copyright).
                                   One Markdown or plain-text file per article, named after its DOI with "/" replaced
                                   by "_" (e.g. 10.1002_adma.202512961.md). An optional supporting-information file
                                   <same name>_SI.md is appended after the main text. File names are matched to DOIs
                                   ignoring case and punctuation.
Outputs (work/<dataset>/)
    papers.jsonl   {doi, split, n_chars, n_tokens, text}  text with back matter and OCR loops removed
    gold.jsonl     {doi, split, records: [{<field>: value}]}  values as annotated, "N/R" = not reported
    split.json     DOIs per split
    stats.json     counts, articles without full text, token lengths per split

The study converted the article PDFs to Markdown with the Chandra OCR model (see README). Articles listed in the
annotations but missing from --text-dir are reported and left out; scores are then not directly comparable to
the paper.

  NER_DATASET=hea python src/build_dataset.py --text-dir fulltext/hea
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from systems import ANNOTATIONS, CFG, DATA, DATASET, FIELDS  # noqa: E402
from text_clean import is_back_matter, is_degenerate  # noqa: E402

HEADING_RE = re.compile(r"(?m)^#{1,6} +(.*)$")
SPLITS = ("train", "val", "test")


def clean_doc(fulltext, is_si=False):
    """Drops back-matter sections and degenerate OCR loops; returns (text, number of sections dropped)."""
    heads = list(HEADING_RE.finditer(fulltext))
    if not heads:
        return fulltext.strip(), 0
    parts = [("", fulltext[:heads[0].start()])]
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(fulltext)
        parts.append((h.group(1).strip(), fulltext[h.start():end]))
    kept, dropped = [], 0
    for title, text in parts:
        if (title and is_back_matter(title, is_si)) or is_degenerate(text):
            dropped += 1
            continue
        kept.append(text.strip())
    return "\n\n".join(p for p in kept if p), dropped


def doi_key(d):
    """Loose DOI key: lower case, letters and digits only."""
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", str(d or "").strip().lower())
    return re.sub(r"[^a-z0-9]", "", d)


def value(v):
    """Annotation cell -> string; empty cells are "N/R"."""
    s = str(v).strip()
    return s if s and s.lower() != "nan" else "N/R"


def load_annotations():
    """doi -> (split, records) from the dataset's sheet, records in workbook order."""
    import pandas as pd
    df = pd.read_excel(ANNOTATIONS, sheet_name=CFG["sheet"], dtype=str, keep_default_na=False)
    gold, split = defaultdict(list), {}
    for _, row in df.iterrows():
        doi = row["DOI"].strip()
        split[doi] = row["Split"].strip()
        gold[doi].append({k: value(row[col]) for k, col, _, _ in CFG["fields"]})
    return gold, split


def load_texts(text_dir):
    """doi key -> (main text, [SI texts]) from the files in text_dir."""
    main, si = {}, defaultdict(list)
    for f in sorted(Path(text_dir).iterdir()):
        if f.suffix.lower() not in (".md", ".txt", ".mmd"):
            continue
        stem = f.stem
        is_si = stem.upper().endswith("_SI")
        k = doi_key(stem[:-3] if is_si else stem)
        t = f.read_text(errors="replace")
        if is_si:
            si[k].append(t)
        elif k not in main or len(t) > len(main[k]):
            main[k] = t
    return main, si


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--text-dir", required=True)
    ap.add_argument("--tokenizer", default="meta-llama/Llama-3.1-8B-Instruct",
                    help="tokenizer for the token counts in papers.jsonl and stats.json ('' to skip)")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    gold, split = load_annotations()
    main_txt, si_txt = load_texts(args.text_dir)

    text, n_dropped, missing = {}, 0, []
    for doi in gold:
        k = doi_key(doi)
        if k not in main_txt:
            missing.append(doi)
            continue
        text[doi], d = clean_doc(main_txt[k])
        n_dropped += d
        if si_txt.get(k):
            parts = [clean_doc(x, True)[0] for x in si_txt[k]]
            text[doi] += "\n\n# Supporting Information\n\n" + "\n\n".join(p for p in parts if p)
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    lens = defaultdict(list)
    with open(DATA / "papers.jsonl", "w") as fp:
        for doi in sorted(text):
            n_tok = len(tok.encode(text[doi], add_special_tokens=False)) if tok else None
            lens[split[doi]].append(n_tok)
            fp.write(json.dumps({"doi": doi, "split": split[doi], "n_chars": len(text[doi]), "n_tokens": n_tok,
                                 "text": text[doi]}, ensure_ascii=False) + "\n")
    kept = sorted(text)
    with open(DATA / "gold.jsonl", "w") as fg:
        for doi in kept:
            fg.write(json.dumps({"doi": doi, "split": split[doi], "records": gold[doi]}, ensure_ascii=False) + "\n")
    json.dump({s: [d for d in kept if split[d] == s] for s in SPLITS}, open(DATA / "split.json", "w"), indent=1)

    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))]
    stats = {
        "dataset": DATASET,
        "papers": {s: sum(split[d] == s for d in kept) for s in SPLITS},
        "records": {s: sum(len(gold[d]) for d in kept if split[d] == s) for s in SPLITS},
        "annotated_papers_without_text": len(missing), "annotated_papers_without_text_list": sorted(missing),
        "si_appended": sum(1 for d in kept if si_txt.get(doi_key(d))),
        "sections_dropped": n_dropped,
        "tokens_per_paper": {s: {"p50": pct(v, .5), "p90": pct(v, .9), "max": max(v)}
                             for s, v in lens.items() if tok and v},
        "fields": FIELDS,
    }
    json.dump(stats, open(DATA / "stats.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if not k.endswith("_list")}, indent=1))
    if missing:
        print(f"WARNING: {len(missing)} annotated articles have no full text in {args.text_dir} and are left out")


if __name__ == "__main__":
    main()
