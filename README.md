# Expert annotation and compact LLMs for materials literature extraction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25575249.svg)](https://doi.org/10.5281/zenodo.25575249)

Code and annotations for the study "Expert Annotation Closes the Performance Gap between Small and Large Language
Models for Materials Literature Extraction". The code builds the datasets from the released expert annotations,
fine-tunes compact open-weight models with LoRA, runs extraction with fine-tuned, open-weight and closed models,
scores predictions against the annotations, and reproduces the figures and supplementary tables.

## Contents

```
data/expert_annotations.xlsx   expert annotations (Data S1): sheets HEA, Perovskite, NFM, Enhanced NFM
prompts/                       system prompts (hea, perovskite, nfm; nfm is also used for enhanced NFM)
src/                           dataset construction, training, inference, scoring, statistics
figures/                       one folder per figure: notebook and the data it plots
examples/reproduce.sh          the commands and settings used in the study, step by step
CITATION.cff                   citation metadata (also read by GitHub and Zenodo)
```

| Step | Script | Paper |
|---|---|---|
| Dataset construction | `src/build_dataset.py` (with `text_clean.py`) | Table S1, S9 |
| Prompts and output parsing | `src/prompt.py`, `prompts/` | Figs. S4-S6 |
| LoRA fine-tuning | `src/train_lora.py` (Llama-3.1-8B, DDP), `src/train_fsdp.py` (Llama-3.1-70B, Qwen3.8-27B, FSDP), `src/chunked_attention.py`, `src/merge_lora.py`, `src/merge_lora_vl.py` | Methods |
| Inference, local models (vLLM) | `src/infer.py` | Methods, Table S17 |
| Inference, endpoints | `src/infer_api.py` (any OpenAI-compatible server; the study used the ALCF Inference Endpoints) | Methods, Table S17 |
| Scoring | `src/score.py` (with `chemistry.py`), criteria of Table S2 | Figs. 2-5, Tables S5-S13 |
| Source verification of unmatched predictions | `src/judge_extras.py`, then `score.py --extras` | Table S14 |
| Per-field value accuracy | `src/field_report.py` | Fig. 4, Table S4 |
| Supplementary numbers, paired bootstrap | `src/si_stats.py` | Tables S1, S4-S18 |

## Data

`data/expert_annotations.xlsx` holds 14,049 annotated records from 4,044 articles: HEA (316 articles, 1,001
records), Perovskite (1,995 / 6,231) and NFM (1,733 / 6,817). The sheet Enhanced NFM is the subset of 782 NFM
articles (2,420 records) whose annotations were all independently reviewed. Each row is one record, with the
article DOI, its split (train / val / test, assigned at the article level), the publication year, the
corresponding authors and the annotated fields of Table S2. "N/R" means the paper does not report the value.

The full texts are not redistributed because of publisher copyright. To rebuild the datasets, obtain the articles
by DOI, convert them to Markdown or plain text, and save one file per article named after its DOI with "/"
replaced by "_" (for example `10.1002_adma.202512961.md`; an optional supporting-information file
`10.1002_adma.202512961_SI.md` is appended to the main text). The study converted the PDFs with the Chandra OCR
model (Python package `chandra-ocr` 0.2.0, model `datalab-to/chandra-ocr-2`, command
`chandra <pdf> <out_dir> --method hf`); other converters give slightly different texts and therefore
slightly different scores. `build_dataset.py` reports any annotated article without a full text.

## Installation

Python 3.12. Install PyTorch for your accelerator first, then `pip install -r requirements.txt`. Model weights
come from Hugging Face under their own licenses (Llama 3.1 Community License, Qwen and gpt-oss licenses); request
access where required.

The study ran on the ALCF Aurora system (Intel Data Center GPU Max, 12 tiles per node), with PyTorch built for
XPU and vLLM 0.15 (Llama) or 0.26 (Qwen3.8-27B, gpt-oss-120b). The training scripts use `torch.xpu` and the
`xccl` backend; on NVIDIA GPUs replace them with `torch.cuda` and `nccl`. Workarounds for XPU numerical issues
are optional flags (`--retry-garbage`, `--max-num-seqs`, `NER_ATTN_BLOCK`).

## Reproducing the results

`examples/reproduce.sh` lists every step with the settings used in the study. In short:

```bash
export NER_DATASET=hea                     # hea | perovskite | nfm | nfm_enhanced
python src/build_dataset.py --text-dir fulltext/hea
# zero-shot, local model
python src/infer.py --llm meta-llama/Llama-3.1-8B-Instruct --out results/hea/raw_llama8b.jsonl
# LoRA fine-tuning (2 epochs), merge, inference with the epoch of higher validation macro F1
torchrun --standalone --nproc_per_node 12 src/train_lora.py --base meta-llama/Llama-3.1-8B-Instruct \
    --out runs/hea/sft_llama8b --epochs 2 --lr 1e-4 --max-len 12288 --grad-accum 2 --save-every-epoch
# scoring
python src/score.py results/hea/*.jsonl
```

Predictions are JSONL files `results/<dataset>/<model>.jsonl` with one row per test paper
(`{"doi": ..., "records": [...]}`); scores are written next to them as `<model>.scores.json`.

## Notes

- **NFM prompt.** The NFM prompt also requests the voltage window and first-cycle discharge capacity; these two
  fields were not scored and are not part of this study, and their annotations are not released. In the study the
  fine-tuning targets carried the annotated values of these two fields and record pairing used them to break
  ties; with the released data the targets carry "N/R" and pairing uses the scored fields only. Rescoring the
  study's predictions with this code reproduces all reported HEA and Perovskite numbers exactly and the NFM
  numbers within 0.003.
- **Mistral-Large-3 on NFM.** The endpoint limited input to about 62,000 characters; papers that received no
  response are left out with `score.py --skip-error-papers`, as in the paper.
- **Claude models.** Claude Opus 5.5 and Claude Fable 5.1 were called through the Anthropic API with the same
  system prompt and the full paper text in one call per paper, adaptive thinking at high effort and no tools.
  Their predictions are scored with the same code as all other models.

## License

Code: MIT (see `LICENSE`). Annotations (`data/`): CC BY 4.0.

## Citation

If you use this code or the annotations, please cite:

> Kayla James, Jessie Zheng, Joonyoung Kee, Tanjin He\*, Yan Zeng\*, Bin Ouyang\*.
> **Expert Annotation Closes the Performance Gap between Small and Large Language Models for Materials Literature
> Extraction.** Manuscript submitted (2026).

Code and annotations (v1.0.0): https://doi.org/10.5281/zenodo.25575249

<sub>\* Corresponding authors.</sub>

1. Interdisciplinary Materials Science, Vanderbilt University, Nashville, TN, USA
2. Department of Biological Science, Florida State University, Tallahassee, FL, USA
3. Data Science and Learning Division, Argonne National Laboratory, Lemont, IL, USA
4. Department of Mechanical Engineering, Vanderbilt University, Nashville, TN, USA
5. Department of Chemical and Biomolecular Engineering, Vanderbilt University, Nashville, TN, USA

Affiliations: K. James (1), J. Zheng (2), J. Kee (1), T. He (3), Y. Zeng (1, 4), B. Ouyang (1, 5).

```bibtex
@misc{james2026expert,
  title  = {Expert Annotation Closes the Performance Gap between Small and Large Language Models
            for Materials Literature Extraction},
  author = {James, Kayla and Zheng, Jessie and Kee, Joonyoung and He, Tanjin and Zeng, Yan and Ouyang, Bin},
  year   = {2026},
  note   = {Manuscript submitted}
}
```
