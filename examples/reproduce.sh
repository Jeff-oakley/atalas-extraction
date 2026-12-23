#!/bin/bash
# Steps and settings used in the study, for one dataset. Run from the repository root.
# Dataset: hea | perovskite | nfm | nfm_enhanced. The study ran on one ALCF Aurora node (6 Intel Data Center GPU
# Max, 12 tiles); adjust --nproc_per_node and --tensor-parallel-size to your hardware.
set -e
export NER_DATASET=${NER_DATASET:-hea}
D=$NER_DATASET
mkdir -p results/$D/val runs/$D

# 1. Dataset: annotations from data/expert_annotations.xlsx, full texts from fulltext/<dataset>/ (see README)
python src/build_dataset.py --text-dir fulltext/${D%_enhanced}

# 2. Zero-shot inference, local models (vLLM, greedy, 65,536-token context, 12,000 output tokens)
python src/infer.py --llm meta-llama/Llama-3.1-8B-Instruct --out results/$D/raw_llama8b.jsonl
python src/infer.py --llm meta-llama/Llama-3.1-70B-Instruct --tensor-parallel-size 8 --out results/$D/raw_llama70b.jsonl
python src/infer.py --llm Qwen/Qwen3.8-27B --tensor-parallel-size 4 --template-kwargs enable_thinking=false \
    --max-num-seqs 4 --retry-garbage 3 --out results/$D/raw_qwen38_27b.jsonl
python src/infer.py --llm openai/gpt-oss-120b --tensor-parallel-size 8 --template-kwargs reasoning_effort=low \
    --out results/$D/raw_gptoss120b.jsonl

# 3. Zero-shot inference, endpoints (the study used the ALCF Inference Endpoints; or --base-url for any
#    OpenAI-compatible server)
python src/infer_api.py --cluster tara --model nemotron-3-ultra --no-think --out results/$D/raw_nemotron_ultra.jsonl
python src/infer_api.py --cluster metis --model Mistral-Large-3-675B-Instruct-2512 --max-tokens 6000 \
    --max-input-chars 62000 --out results/$D/raw_mistral_large3.jsonl
python src/infer_api.py --cluster metis --model Mistral-Large-3-675B-Instruct-2512 --max-tokens 6000 \
    --max-input-chars 62000 --retry-errors --out results/$D/raw_mistral_large3.jsonl
# HEA and Perovskite only:
# python src/infer_api.py --cluster sophia --model meta-llama/Meta-Llama-3.1-405B-Instruct --max-tokens 4000 \
#     --max-input-chars 46000 --out results/$D/raw_llama405b.jsonl
# Claude Opus 5.5 / Fable 5.1: see README.

# 4. LoRA fine-tuning: rank 64, alpha 128, dropout 0.05, 2 epochs, AdamW lr 1e-4 (5% warm-up, cosine decay),
#    12,288-token inputs, 12 ranks x 2 accumulation steps = 24 papers per step. Adapter saved after each epoch.
COMMON="--epochs 2 --lr 1e-4 --max-len 12288 --grad-accum 2 --save-every-epoch"
torchrun --standalone --nproc_per_node 12 src/train_lora.py --base meta-llama/Llama-3.1-8B-Instruct \
    --out runs/$D/sft_llama8b $COMMON              # Perovskite: the reported model used train_fsdp.py --pad-to-max
NER_ATTN_BLOCK=512 torchrun --standalone --nproc_per_node 12 src/train_fsdp.py \
    --base meta-llama/Llama-3.1-70B-Instruct --out runs/$D/sft_llama70b $COMMON --pad-to-max
NER_TEMPLATE_KWARGS=enable_thinking=false torchrun --standalone --nproc_per_node 12 src/train_fsdp.py \
    --base Qwen/Qwen3.8-27B --out runs/$D/sft_qwen38_27b $COMMON --pad-to-max

# 5. Epoch selection: merge each epoch, score it on the validation split, keep the higher macro F1, run the test
#    split with it (shown for Llama-3.1-8B; Qwen3.8-27B uses merge_lora_vl.py and the Qwen inference flags above)
best=""; bestf=-1
for e in 1 2; do
  A=runs/$D/sft_llama8b/epoch$e; [ $e = 2 ] && A=runs/$D/sft_llama8b
  python src/merge_lora.py --adapter $A --out ${A}_merged
  python src/infer.py --llm ${A}_merged --split val --out results/$D/val/sft_llama8b_e$e.jsonl
  f=$(python src/score.py results/$D/val/sft_llama8b_e$e.jsonl --split val | tail -1 | awk '{print $NF}')
  if python -c "import sys; sys.exit(0 if $f > $bestf else 1)"; then best=${A}_merged; bestf=$f; fi
done
python src/infer.py --llm $best --out results/$D/sft_llama8b.jsonl

# 6. Scoring (strict), source verification (HEA, Perovskite) and supplementary numbers
SKIP=""; [ "${D#nfm}" != "$D" ] && SKIP="--skip-error-papers"
python src/score.py $(ls results/$D/raw_*.jsonl results/$D/sft_*.jsonl | grep -v mistral)
python src/score.py $SKIP results/$D/raw_mistral_large3.jsonl
if [ "$D" = hea ] || [ "$D" = perovskite ]; then
  python src/judge_extras.py --judge nemotron
  python src/judge_extras.py --judge qwen --tensor-parallel-size 4
  python src/score.py --extras results/$D/raw_*.jsonl results/$D/sft_*.jsonl
fi
python src/field_report.py
# after all four datasets:  python src/si_stats.py
