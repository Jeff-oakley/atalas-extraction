"""
Chemical-formula parsing used by score.py to match predicted and annotated records by composition.

Formulas such as 'Na2/3(Fe1/2Mn1/2)O2', 'Na0.67Fe0.5Mn0.5O2' and 'Na$_{2/3}$Fe$_{1/2}$Mn$_{1/2}$O$_2$' parse to the
same composition (element -> amount).
"""
import re
from collections import defaultdict
from fractions import Fraction
EXACT_TOL = 0.015

ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co
Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba
La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi""".split())

NUM = r"(?:\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)"
TOKEN_RE = re.compile(rf"([A-Z][a-z]?)({NUM})?|([(\[])|([)\]])({NUM})?")


def _num(s):
    if not s:
        return 1.0
    if "/" in s:
        a, b = s.split("/")
        return float(a) / float(b)
    return float(s)


SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def _clean(f):
    """Strip LaTeX/markdown, coatings, composites, hydrates and O-deficiency."""
    f = f.translate(SUBSCRIPTS).replace("□", "").replace("χ", "")
    f = re.sub(r"[−–-]\s*[δxy]$", "", f.strip())
    f = re.sub(r"\\(?:text|mathrm|mathbf|rm)\s*\{([^{}]*)\}", r"\1", f)
    f = re.sub(r"\\frac\{(\d+)\}\{(\d+)\}", r"\1/\2", f)
    f = re.sub(r"[_^${}\\\s]", "", f)
    f = re.split(r"[+@]|/C\b|[·•]|wt%|coat", f)[0]
    return f.strip("-–,;:.")


def parse_formula(f):
    """'Na2/3(Fe1/2Mn1/2)O2' -> {'Na': .667, 'Fe': .5, 'Mn': .5, 'O': 2}.
    Returns None for anything that doesn't look like a Na cathode formula."""
    f = _clean(f)
    if not f:
        return None
    stack = [defaultdict(float)]
    pos = 0
    while pos < len(f):
        m = TOKEN_RE.match(f, pos)
        if not m or m.end() == pos:
            return None
        el, n, opn, cls, cn = m.groups()
        if el:
            if el not in ELEMENTS:
                return None
            stack[-1][el] += _num(n)
        elif opn:
            stack.append(defaultdict(float))
        elif cls:
            if len(stack) < 2:
                return None
            inner = stack.pop()
            k = _num(cn)
            for e, v in inner.items():
                stack[-1][e] += v * k
        pos = m.end()
    if len(stack) != 1:
        return None
    comp = {e: round(v, 4) for e, v in stack[0].items() if v > 0}
    if "Na" not in comp or len(comp) < 3:
        return None
    return comp


def row_composition(f):
    """Spreadsheet formulas often carry annotations ('NM (NaMn0.5Ni0.5O2)',
    'Na0.67Mn0.5Fe0.5O2 (LP-NMFO, coated)'): take the first parsable one."""
    comp = parse_formula(f)
    if comp:
        return comp
    comps = formulas_in_text(f.translate(SUBSCRIPTS))
    return comps[0] if comps else None


def compare(a, b):
    """Max per-element stoichiometry difference, or None if element sets differ."""
    if set(a) != set(b):
        return None
    return max(abs(a[e] - b[e]) for e in a)


CANDIDATE_RE = re.compile(r"[A-Z0-9][A-Za-z0-9.()\[\]/_{}$\\^]*")


def formulas_in_text(text):
    """All compositions mentioned in a piece of text."""
    text = re.sub(r"\\(?:text|mathrm|mathbf|rm)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\$([^$]*)\$", lambda m: re.sub(r"[_^{}\s]", "", m.group(1)), text)
    out = []
    for tok in CANDIDATE_RE.findall(text):
        comp = parse_formula(re.sub(r"[−–-]\s*[δxy]$", "", tok.rstrip(".,;:?)")))
        if comp and comp not in out:
            out.append(comp)
    return out


_rows = None

