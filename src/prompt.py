"""
The extraction prompt of the active dataset (NER_DATASET) and the parsing of model output. Zero-shot inference,
fine-tuning and inference with fine-tuned models all use this exact prompt, so models differ only in weights.
The system prompt is prompts/<prompt>.txt; the user turn carries the full paper text.
"""
import json
import re

from systems import PROMPT_OF, PROMPTS, DATASET, TARGET_FIELDS

SYSTEM = (PROMPTS / f"{PROMPT_OF[DATASET]}.txt").read_text().strip()

USER_TEMPLATE = "Paper text:\n\n{text}\n\nExtract the records as a JSON array."


def messages(text):
    """Chat messages for one paper."""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER_TEMPLATE.format(text=text)}]


def target(records):
    """Fine-tuning target string for a list of annotated records (keys in prompt order; absent values "N/R")."""
    return json.dumps([{k: r.get(k, "N/R") for k in TARGET_FIELDS} for r in records], ensure_ascii=False, indent=1)


def parse_output(text):
    """Model output -> (records, ok). Tolerates code fences and a truncated tail."""
    t = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "", text.strip())
    start = t.find("[")
    if start < 0:
        return [], False
    t = t[start:]
    try:
        v = json.loads(t)
        return ([x for x in v if isinstance(x, dict)] if isinstance(v, list) else []), isinstance(v, list)
    except json.JSONDecodeError:
        pass
    end = t.rfind("}")  # truncated: keep complete records
    while end > 0:
        try:
            v = json.loads(t[:end + 1] + "]")
            return [x for x in v if isinstance(x, dict)], False
        except json.JSONDecodeError:
            end = t.rfind("}", 0, end)
    return [], False
