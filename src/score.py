#!/usr/bin/env python3
"""
Scores predicted records against work/<dataset>/gold.jsonl (NER_DATASET), with the criteria of Table S2.

Prediction file: JSONL of {doi, records: [...], ...}; test papers without a row count as zero predictions.

1. Records are matched one to one per paper: the record key (formula / composition) must match (composition within
   0.015 per element, atomic fractions for alloys; coating-, vacancy- and variable-coefficient-aware; else equal
   normalized strings), then pairs are taken greedily by the number of other agreeing fields.
2. Per field, end-to-end counts over reported values (anything not N/R):
   TP = matched pairs whose values agree under the field's rule, pred = reported values in all predicted records,
   gold = reported values in all annotated records. "record" is the key-matching P/R/F1 itself.
   macro_F1 = mean F1 over the non-key fields.

Writes <pred>.scores.json (summary + per-paper counts, used by si_stats.py) and prints a table.
--extras leaves out unmatched predictions that both judges confirmed against the paper (judge_extras.py) and
writes <pred>.extras.scores.json (source-verified precision, Table S14).

  NER_DATASET=hea python src/score.py results/hea/sft_qwen38_27b.jsonl [...]
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from systems import CFG, DATA, FIELDS, INFERRED, KEY, TYPES  # noqa: E402
from chemistry import row_composition, compare, EXACT_TOL  # noqa: E402
import chemistry as SL  # noqa: E402

SCORED = [f for f in FIELDS if f != KEY]
NR_RE = re.compile(r"^\s*(n/?r|n\.r\.|not reported|none|null|nan|-+|–|unknown|n/a|na)?\s*$", re.I)
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
DASHES = str.maketrans({"–": "-", "—": "-", "−": "-", "‐": "-"})


NR_PHRASE = re.compile(r"^\s*(none|not|no)\s+(reported|specified|explicitly|listed|given|stated|available|applicable)|"
                       r"^\s*n/?a\b|^\s*n/r\b|^\s*\?+\s*$", re.I)


def reported(v):
    if isinstance(v, list):
        v = "; ".join(map(str, v))
    return v is not None and not NR_RE.match(str(v)) and not NR_PHRASE.match(str(v))


def as_str(v):
    return "; ".join(map(str, v)) if isinstance(v, list) else str(v)


# ---------------------------------------------------------------- field rules
# alternative settings of the same space group (orthorhombic perovskites, monoclinic No. 14)
SG_SETTINGS = {"pbnm": "pnma", "pmcn": "pnma", "pcmn": "pnma", "pnam": "pnma", "imam": "imma",
               "p21/c": "p21/n", "p21/a": "p21/n", "p121/c1": "p21/n", "p121/n1": "p21/n"}


def sg_list(s):
    s = as_str(s).translate(DASHES)
    s = re.sub(r"\(.*?\)", " ", s)                                  # "(No. 230)", "(cubic)"
    s = re.sub(r"(\d)[\u0305\u0304]", r"-\1", s)                    # I a 3̅ d -> Ia-3d
    s = re.sub(r"\\(?:bar|overline)\s*\{?\s*(\d)\s*\}?", r"-\1", s)  # \bar{3}
    s = re.sub(r"\\(?:mathrm|text|mathit)|[${}\\]", "", s).replace("¯", "-")
    out = []
    for p in re.split(r"[;,+&]|\band\b|\bor\b|\bwith\b", s):
        p = re.sub(r"\b(cubic|tetragonal|phase|space\s*group)\b", " ", p, flags=re.I)
        p = re.sub(r"\s+|_", "", p).lower().replace("-", "")       # bars are often lost in OCR: compare without them
        if re.match(r"^[pcfirab]\S*\d", p) or re.match(r"^[pcfiab][mnabcde]{1,3}$", p):  # Pnma, Pbnm, Imma, Cm
            out.append(SG_SETTINGS.get(p, p))
    return out


SYSTEM_WORDS = {"cubic": r"(?<!pseudo)(?<!pseudo-)cubic", "pseudocubic": r"pseudo[\s-]*cubic",
                "tetragonal": r"tetragonal", "orthorhombic": r"orthorhombic", "rhombohedral": r"rhombohedral|trigonal",
                "monoclinic": r"monoclinic", "hexagonal": r"hexagonal", "triclinic": r"triclinic"}


def crystal_system(sym):
    """Crystal system of a normalized Hermann-Mauguin symbol (sg_list form: lower case, no '-')."""
    s = sym
    if s.startswith("r") or re.match(r"^p3", s):
        return "rhombohedral"
    if "6" in s:
        return "hexagonal"
    if re.match(r"^[pfi][mnad]?3|^[pfi]43|^[pfi]213|^[pfi]4\d?3|^[pfi]\d?3\d?$|^[pfi]\w3\w$", s) or re.match(r"^[fi]d3", s):
        return "cubic"
    if "4" in s:
        return "tetragonal"
    if s in ("p1", "p-1"):
        return "triclinic"
    if re.match(r"^[pcabi](2|21)?/?[mcnab]?$|^[pcbi]21?/[mcnab]$|^c2/?[mc]?$", s):
        return "monoclinic"
    return "orthorhombic"


def systems_of(s):
    """Crystal systems named in words, else derived from the symbols."""
    t = as_str(s).lower()
    words = {k for k, p in SYSTEM_WORDS.items() if re.search(p, t)}
    return words or {crystal_system(x) for x in sg_list(s)}


def eq_sg(a, b):
    la, lb = sg_list(a), sg_list(b)
    if la and lb:
        return set(la) == set(lb) or la[0] == lb[0]
    # one side gives only a crystal system ("cubic", "Orthorhombic"): compare crystal systems
    sa, sb = systems_of(a), systems_of(b)
    if not sa and not sb:  # free text such as "Mixed (P/I type)"
        return eq_cat(a, b)
    return bool(sa and sb) and sa == sb


UNIT_STRIP = re.compile(r"-?\d+(?:\.\d+)?\s*(?:h\b|hr|hours?|min|minutes?|s\b|°?\s*C\s*/\s*min|K\s*/\s*min|"
                        r"[MG]Pa|bar\b|wt\s*%|%|mol)", re.I)


def temps(s):
    s = as_str(s)
    vals = []
    for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*K\b", s):  # Kelvin -> C
        vals.append(float(m.group(1)) - 273.15)
    s = re.sub(r"-?\d+(?:\.\d+)?\s*K\b", " ", s)
    s = UNIT_STRIP.sub(" ", s)
    return vals + [float(x) for x in NUM_RE.findall(s.replace("−", "-"))]


def eq_num(a, b, tol=5.0):
    ta, tb = temps(a), temps(b)
    return bool(ta and tb) and abs(max(ta) - max(tb)) <= tol


def boolv(s):
    s = as_str(s).strip().lower()
    if re.match(r"^(yes|y|true|1)\b", s):
        return True
    if re.match(r"^(no|n|false|0)\b", s):
        return False
    return None


def eq_bool(a, b):
    va, vb = boolv(a), boolv(b)
    return va is not None and va == vb


ROUTES = CFG.get("routes", {})


def routes_ordered(s):
    s = as_str(s).translate(DASHES)
    hits = [(m.start(), k) for k, p in ROUTES.items() for m in [re.search(p, s, re.I)] if m]
    return [k for _, k in sorted(hits)]


def eq_route(a, b):
    ra, rb = routes_ordered(a), routes_ordered(b)
    if ra or rb:
        return bool(ra and rb) and (set(ra) == set(rb) or ra[0] == rb[0])
    return eq_cat(a, b)


def eq_cat(a, b):
    n = lambda s: re.sub(r"[\W_]+", "", as_str(s).translate(DASHES).lower())  # noqa: E731
    return n(a) == n(b) and n(a) != ""


# precursors: chemical name or formula -> "<element>-<anion>" key
ELEMENT_NAMES = {
    "hydrogen": "H", "lithium": "Li", "beryllium": "Be", "boron": "B", "boric": "B", "carbon": "C", "nitrogen": "N",
    "sodium": "Na", "magnesium": "Mg", "aluminum": "Al", "aluminium": "Al", "silicon": "Si", "phosphorus": "P",
    "sulfur": "S", "potassium": "K", "calcium": "Ca", "scandium": "Sc", "titanium": "Ti", "vanadium": "V",
    "chromium": "Cr", "manganese": "Mn", "iron": "Fe", "ferric": "Fe", "ferrous": "Fe", "cobalt": "Co",
    "nickel": "Ni", "copper": "Cu", "cupric": "Cu", "cuprous": "Cu", "zinc": "Zn", "gallium": "Ga",
    "germanium": "Ge", "arsenic": "As", "selenium": "Se", "rubidium": "Rb", "strontium": "Sr", "yttrium": "Y",
    "zirconium": "Zr", "zirconyl": "Zr", "niobium": "Nb", "molybdenum": "Mo", "ruthenium": "Ru", "rhodium": "Rh",
    "palladium": "Pd", "silver": "Ag", "cadmium": "Cd", "indium": "In", "tin": "Sn", "stannous": "Sn",
    "stannic": "Sn", "antimony": "Sb", "tellurium": "Te", "telluric": "Te", "cesium": "Cs", "caesium": "Cs",
    "barium": "Ba", "lanthanum": "La", "cerium": "Ce", "praseodymium": "Pr", "neodymium": "Nd",
    "samarium": "Sm", "europium": "Eu", "gadolinium": "Gd", "terbium": "Tb", "dysprosium": "Dy",
    "holmium": "Ho", "erbium": "Er", "thulium": "Tm", "ytterbium": "Yb", "lutetium": "Lu", "hafnium": "Hf",
    "tantalum": "Ta", "tungsten": "W", "rhenium": "Re", "osmium": "Os", "iridium": "Ir", "platinum": "Pt",
    "gold": "Au", "mercury": "Hg", "thallium": "Tl", "lead": "Pb", "bismuth": "Bi", "uranium": "U",
}
ELEMENTS = sorted(set(SL.ELEMENTS), key=len, reverse=True)
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
ANIONS = [("no3", r"nitrate|no3"), ("acac", r"acetylacetonate|acac"),
          ("ac", r"acetate|acetic|ch3coo|\bac\b|(?<=[a-z])ac\d*$|oac|c2h3o2"),
          ("alkoxide", r"propoxide|ethoxide|butoxide|methoxide|alkoxide|och2ch3|oc2h5|\boet\b|oipr|och\(ch3\)2"),
          ("co3", r"carbonate|co3"), ("c2o4", r"oxalate|c2o4"), ("so4", r"sulfate|sulphate|so4"),
          ("cn", r"cyan|\(cn\)|cn\)"), ("oh", r"hydroxide|\(oh\)|oh\)?\d?$"), ("po4", r"phosphate|po4"),
          ("cl", r"chloride|cl\d*$|cl\d*\b"), ("br", r"bromide|br\d*$|br\d*\b"), ("i", r"iodide|i\d*$"),
          ("f", r"fluoride|f\d*$"), ("o", r"oxide|^[a-z]{1,2}\d*o\d*$")]
DESCRIPTOR = re.compile(r"^(?:(?:nano|micro|high[\s-]*purity|ball[\s-]*milled|pre[\s-]*dried|dried|commercial|"
                        r"anhydrous|fine|analytical[\s-]*grade)[\s-]*)+", re.I)


ORGANICS = [("citric acid", r"citric|c6h8o7"), ("citrate", r"citrate|c6h5o7|c6h5na3o7"),
            ("pvp", r"\bpvp\b|polyvinyl[\s-]*pyrrolidone"), ("edta", r"edta"), ("ethanol", r"^ethanol$|^c2h5oh$"),
            ("ethylene glycol", r"ethylene[\s-]*glycol"), ("urea", r"^urea$"), ("glycine", r"^glycine$"),
            ("ascorbic acid", r"ascorbic")]


def precursor_key(p):
    raw = p.translate(SUBSCRIPTS).strip().strip("\"'“”‘’ ")
    raw = re.sub(r"\(.*?\)$", "", raw).strip()
    raw = DESCRIPTOR.sub("", raw).strip()
    raw = re.sub(r"[.·•∙‧⋅]", "·", raw)
    raw = re.sub(r"-(?=\s*[\dxn.]*\s*H2O)", "·", raw)  # hydrate written with a hyphen, MnCl2-4H2O
    low = raw.lower().translate(DASHES)
    low = re.sub(r"·\s*[\dxn.]*\s*h2o|\b(mono|di|tri|tetra|penta|hexa|hepta|octa|nona)?hydrate\b|anhydrous|"
                 r"\b(nano)?powders?\b|\d+(\.\d+)?\s*%|\bexcess\b", " ", low)
    low = re.sub(r"\s+", " ", low).strip(" .-·")
    if not low:
        return None
    for key, pat in ORGANICS:
        if re.search(pat, low):
            return key
    el = next((m for n, m in ELEMENT_NAMES.items() if re.search(r"\b" + n, low)), None)
    if el is None:
        for cand in (raw[:1].upper() + raw[1:],):  # "liOH" typo -> LiOH
            m = re.search(r"(?:^|[^A-Za-z])(" + "|".join(ELEMENTS) + r")(?![a-z])", cand)
            if m:
                el = m.group(1)
                break
    an = next((k for k, pat in ANIONS if re.search(pat, low)), None)
    if el and an:
        return f"{el}-{an}"
    return re.sub(r"[\s·•]+", "", low)


def precursor_set(s):
    if isinstance(s, list):
        parts = [str(x) for x in s]
    else:
        parts = re.split(r"[;,]|\band\b|\+", str(s))
    return {k for k in map(precursor_key, parts) if k}


def eq_set(a, b, thr=0.8):
    sa, sb = precursor_set(a), precursor_set(b)
    if not sa or not sb:
        return False
    tp = len(sa & sb)
    return tp > 0 and 2 * tp / (len(sa) + len(sb)) >= thr


TAGS = CFG.get("tags", {})


def tags_of(f, s):
    t = as_str(s).lower().translate(DASHES)
    return {k for k, p in TAGS.get(f, {}).items() if re.search(p, t, re.I)}


def make_eq_tags(f):
    def eq(a, b):
        ta, tb = tags_of(f, a), tags_of(f, b)
        if ta or tb:
            return ta == tb
        return eq_cat(a, b)
    return eq


def elements_of(s):
    return set(re.findall(r"(" + "|".join(ELEMENTS) + r")(?![a-z])", as_str(s)))


def eq_elements(a, b):
    ea, eb = elements_of(a), elements_of(b)
    return bool(ea) and ea == eb


def oxstates(s):
    """'Ag:1+ In:3+', 'Cr=+2', '+3', 'II' -> {(element or None, signed int)} -> compared as a set of ints."""
    t = as_str(s)
    roman = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7}
    out = set()
    for m in re.finditer(r"([+-−])?\s*(\d)\s*([+-−])?", t):
        sign = m.group(1) or m.group(3) or "+"
        out.add(-int(m.group(2)) if sign in "-−" else int(m.group(2)))
    for m in re.finditer(r"\(([ivx]+)\)|\b([IV]+)\b", t):
        r = (m.group(1) or m.group(2)).lower()
        if r in roman:
            out.add(roman[r])
    return out


def eq_oxstate(a, b):
    oa, ob = oxstates(a), oxstates(b)
    return bool(oa) and oa == ob


RULE_OF_TYPE = {"elements": eq_elements, "oxstate": eq_oxstate, "sg": eq_sg, "set": eq_set, "num": eq_num, "bool": eq_bool,
                "route": eq_route, "cat": eq_cat}
RULES = {f: (make_eq_tags(f) if TYPES[f] == "tags" else RULE_OF_TYPE[TYPES[f]]) for f in SCORED}


def field_ok(f, p, g):
    return reported(p) and reported(g) and RULES[f](p, g)


# ------------------------------------------------------------- record matching
# formula rules of the NFM test set v1 scorer (score_extraction.py --corrected)
def norm_formula(s):
    return re.sub(r"[\s_{}$\\]", "", as_str(s)).lower()


COAT_RES = [
    re.compile(r"^(?P<coat>.+?)[\s-]+coated\s+(?P<base>.+)$", re.I),
    re.compile(r"^(?P<base>.+?)\s*@\s*(?P<coat>.+)$"),
    re.compile(r"^(?P<base>.+?)\s*\+\s*(?P<coat>(?![δdxy]\b|delta\b).+)$", re.I),
    re.compile(r"^(?P<base>.+?)\s*\((?P<coat>[^()]*(?:coat|layer|shell)[^()]*(?:\([^()]*\)[^()]*)*)\)\s*$", re.I),
]
FORMULA_TOKEN = re.compile(r"[A-Z][a-z]?[0-9.()\[\]A-Za-z/]*")
WT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:wt\s*%|%\s*wt|wt\.?%|mol\s*%)", re.I)
VACANCY_RE = re.compile(r"[□▫◻]\s*[0-9.]*")
VAR_COEF_RE = re.compile(r"([A-Z][a-z]?)_?\{?((?:\d*\.?\d*\s*[-+−]\s*)?[xyzδ](?:\s*[-+−]\s*\d*\.?\d+)?)\}?(?![a-z])")


def split_coating(f):
    f = as_str(f).strip()
    for rx in COAT_RES:
        m = rx.match(f)
        if m:
            return m.group("base").strip(), m.group("coat").strip()
    return f, None


def coat_key(c):
    if c is None:
        return None
    wt = WT_RE.search(c)
    rest = WT_RE.sub(" ", c)
    rest = re.sub(r"\b(coat(ed|ing)?|layer|surface|shell|in-?situ|amorphous|composite|modified|interfacial|doping)\b",
                  " ", rest, flags=re.I)
    toks = [t for t in FORMULA_TOKEN.findall(rest) if any(ch.isupper() for ch in t)]
    ident = toks[0].lower() if toks else re.sub(r"\W+", "", rest.lower())[:12]
    return ident, (float(wt.group(1)) if wt else None)


COMPOSITE_RE = re.compile(r"^\s*(\d*\.?\d+)\s*([A-Z][^·•⋅]*?)\s*[·•⋅]\s*(\d*\.?\d+)\s*([A-Z].*?)\s*$")


def any_composition(f):
    """Element -> amount for any inorganic formula with >= 2 elements ([] treated as ()).
    Two-phase composites 'a X·b Y' (NFM, e.g. 0.80Na0.44MnO2·0.20Na0.70MnO2): a*X + b*Y."""
    m = COMPOSITE_RE.match(as_str(f))
    if m and "H2O" not in m.group(4):
        ca, cb = any_composition(m.group(2)), any_composition(m.group(4))
        if ca and cb:
            wa, wb = float(m.group(1)), float(m.group(3))
            return {e: round(wa * ca.get(e, 0) + wb * cb.get(e, 0), 4) for e in set(ca) | set(cb)}
    f = VACANCY_RE.sub("", as_str(f)).replace("[", "(").replace("]", ")")
    comp = SL.parse_formula(f)
    if comp:
        return comp
    g = SL._clean(f)
    if not g:
        return None
    stack, pos = [{}], 0
    while pos < len(g):
        m = SL.TOKEN_RE.match(g, pos)
        if not m or m.end() == pos:
            return None
        el, n, opn, cls, cn = m.groups()
        if el:
            if el not in SL.ELEMENTS:
                return None
            stack[-1][el] = stack[-1].get(el, 0) + SL._num(n)
        elif opn:
            stack.append({})
        elif cls:
            if len(stack) < 2:
                return None
            inner, k = stack.pop(), SL._num(cn)
            for e, v in inner.items():
                stack[-1][e] = stack[-1].get(e, 0) + v * k
        pos = m.end()
    if len(stack) != 1:
        return None
    comp = {e: round(v, 4) for e, v in stack[0].items() if v > 0}
    return comp if len(comp) >= 2 else None


def composition_with_variables(f):
    f = VACANCY_RE.sub("", as_str(f))
    wild = [m.group(1) for m in VAR_COEF_RE.finditer(f)]
    if not wild:
        return None
    comp = any_composition(VAR_COEF_RE.sub(lambda m: m.group(1) + "1", f))
    if not comp:
        return None
    return {e: (None if e in wild else v) for e, v in comp.items()}


def match_with_variables(p, g):
    for a, b in ((p, g), (g, p)):
        cv, cb = composition_with_variables(a), any_composition(b)
        if cv and cb and set(cv) == set(cb):
            if all(v is None or abs(v - cb[e]) <= EXACT_TOL for e, v in cv.items()):
                return True
    return False


O_TOL = 0.5  # oxygen non-stoichiometry (O12-δ written as O11.975) is the same sample


FRACTIONS = bool(CFG.get("fractions"))      # alloys (HEA): compare atomic fractions
STRIP_WATER = bool(CFG.get("strip_water"))  # option: hydrate water is not part of the sample identity
WATER_RE = re.compile(r"\s*[-·•.∙⋅]?\s*(\d+(\.\d+)?|[nxyz])?\s*H2O\s*$")


def same_composition(a, b):
    """Same element set; every element within EXACT_TOL (0.015), except oxygen within O_TOL.
    With FRACTIONS, amounts are atomic fractions first."""
    if set(a) != set(b):
        return False
    if FRACTIONS:
        ta, tb = sum(a.values()), sum(b.values())
        return all(abs(a[e] / ta - b[e] / tb) <= EXACT_TOL for e in a)
    return all(abs(a[e] - b[e]) <= (O_TOL if e == "O" else EXACT_TOL) for e in a)


def formula_match(p, g):
    if STRIP_WATER:
        p, g = WATER_RE.sub("", as_str(p)), WATER_RE.sub("", as_str(g))
    bp, cp_ = split_coating(p)
    bg, cg_ = split_coating(g)
    kp, kg = coat_key(cp_), coat_key(cg_)
    if (kp is None) != (kg is None):
        return False
    if kp is not None and (kp[0] != kg[0] or (kp[1] is not None and kg[1] is not None and abs(kp[1] - kg[1]) > 1e-6)):
        return False
    ap, ag = any_composition(bp), any_composition(bg)
    if ap and ag:
        return same_composition(ap, ag)
    if match_with_variables(bp, bg):
        return True
    cp, cg = row_composition(bp), row_composition(bg)
    if cp and cg:
        d = compare(cp, cg)
        if d is not None and d <= EXACT_TOL:
            return True
    return norm_formula(bp) == norm_formula(bg) and norm_formula(bg) != ""


def match_records(pred, gold):
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            if formula_match(p.get(KEY, ""), g.get(KEY, "")):
                pairs.append((sum(field_ok(f, p.get(f), g.get(f)) for f in SCORED), i, j))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_p, used_g, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); out.append((i, j))
    return out


EXTRAS = {}  # --extras: doi -> signatures of unmatched predictions both judges accepted (judge_extras.py)


def load_extras(judges=("nemotron", "qwen")):
    """doi -> {signature: sample name (first judge)} for records both judges accept with
    evidence found in the paper (checked here, with HTML/LaTeX stripped and fuzzy matching)."""
    from judge_extras import cache_rows, evidence_found
    texts = {r["doi"]: r["text"] for r in map(json.loads, open(DATA / "papers.jsonl")) if r["split"] == "test"}
    ok, names = [], {}
    for j in judges:
        f = DATA / "judge" / f"{j}.jsonl"
        rows = cache_rows(f)
        if not rows:
            raise SystemExit(f"--extras: missing {f}")
        acc = set()
        for r in rows:
            if r["verdict"] == "yes" and evidence_found(r["evidence"], texts[r["doi"]]):
                acc.add((r["doi"], r["signature"]))
                names.setdefault((r["doi"], r["signature"]), re.sub(r"\W+", "", r.get("sample", "").lower()) or r["signature"])
        ok.append(acc)
    out = defaultdict(dict)
    for d, s in set.intersection(*ok):
        out[d][s] = names[(d, s)]
    return out


def score_paper(pred, gold, doi=None):
    pred = [p for p in pred if reported(p.get(KEY))]
    m = match_records(pred, gold)
    if EXTRAS.get(doi):
        # an unmatched prediction that both judges confirm as a sample of
        # this paper (gold missed it) is not counted: removed from the predictions, fields not scored
        # at most one excused record per judged sample, so duplicates of an unannotated sample still count
        from judge_extras import signature
        mp, used, keep = {i for i, _ in m}, set(), []
        for i, r in enumerate(pred):
            name = EXTRAS[doi].get(signature({k: r.get(k, "N/R") for k in FIELDS}))
            if i not in mp and name is not None and name not in used:
                used.add(name)
                continue
            keep.append(r)
        pred = keep
        m = match_records(pred, gold)
    c = {"record": {"tp": len(m), "pred": len(pred), "gold": len(gold)}}
    for f in SCORED:
        c[f] = {"tp": sum(field_ok(f, pred[i].get(f), gold[j].get(f)) for i, j in m),
                "pred": sum(reported(p.get(f)) for p in pred),
                "gold": sum(reported(g.get(f)) for g in gold)}
    return c


def prf(tp, pred, gold):
    p = tp / pred if pred else 0.0
    r = tp / gold if gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def summarize(per_paper):
    tot = defaultdict(lambda: {"tp": 0, "pred": 0, "gold": 0})
    for c in per_paper.values():
        for f, v in c.items():
            for k in v:
                tot[f][k] += v[k]
    out = {f: dict(zip(("P", "R", "F1"), prf(**tot[f]))) for f in ["record"] + SCORED}
    out["macro_F1"] = sum(out[f]["F1"] for f in SCORED) / len(SCORED)
    expl = [f for f in SCORED if f not in INFERRED]
    if INFERRED:
        out["macro_inferred"] = sum(out[f]["F1"] for f in INFERRED) / len(INFERRED)
        out["macro_explicit"] = sum(out[f]["F1"] for f in expl) / len(expl)
    return out


def load_pred(path):
    pred = {}
    for line in open(path):
        r = json.loads(line)
        pred[r["doi"].lower()] = [x for x in (r.get("records") or []) if isinstance(x, dict)]
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--gold", default=str(DATA / "gold.jsonl"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--suffix", default=".scores.json")
    ap.add_argument("--skip-error-papers", action="store_true",
                    help="leave out papers whose prediction row failed (finish_reason 'error', e.g. endpoint 504) "
                         "instead of scoring them as empty (Mistral-Large-3 on NFM)")
    ap.add_argument("--extras", action="store_true",
                    help="do not count unmatched predictions that both judges confirmed (default suffix .extras.scores.json)")
    args = ap.parse_args()
    if args.extras:
        EXTRAS.update(load_extras())
        if args.suffix == ".scores.json":
            args.suffix = ".extras.scores.json"
    gold = {r["doi"]: r["records"] for r in map(json.loads, open(args.gold)) if r["split"] == args.split}
    cols = ["record"] + SCORED
    print(f"{'file':40s} {'n':>4s} " + " ".join(f"{c[:10]:>10s}" for c in cols) + "   macro")
    for path in args.preds:
        pred = load_pred(path)
        skip = set()
        if args.skip_error_papers:
            skip = {json.loads(l)["doi"].lower() for l in open(path) if json.loads(l).get("finish_reason") == "error"}
        per = {d: score_paper(pred.get(d, []), g, d) for d, g in gold.items() if d.lower() not in skip}
        s = summarize(per)
        s["n_papers"] = len(per)
        s["n_papers_skipped_error"] = len(gold) - len(per)
        s["n_papers_predicted"] = sum(d in pred for d in gold)
        json.dump({"summary": s, "per_paper": per}, open(Path(path).with_suffix(args.suffix), "w"), indent=1)
        print(f"{Path(path).stem[:40]:40s} {len(per):4d} " + " ".join(f"{s[c]['F1']:10.3f}" for c in cols)
              + f"   {s['macro_F1']:.3f}")


if __name__ == "__main__":
    main()
