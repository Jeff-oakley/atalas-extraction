"""
Full-text cleaning used by build_dataset.py: sections that are back matter (references, acknowledgements,
conflict-of-interest and data-availability statements, publisher notices) and OCR repetition loops are removed.

A section is back matter only if every '/'-joined part of its title is back matter, so
"Conclusions / Acknowledgements" is kept. In supporting-information documents the
"Supporting Information" heading is the document itself and is kept.
"""
import re
import zlib

BACK_MATTER_RE = re.compile(
    r"^\W*(references?|bibliography|notes and references|notes|acknowledge?ments?|"
    r"conflicts? of interests?|competing interests?|declarations?( of (competing )?interests?)?|"
    r"publisher'?s note|author contributions?|credit authorship.*|data availability( statement)?|"
    r"funding( information| sources)?|keywords|abbreviations|additional information|orcid|"
    r"supplementary (data|materials?|information)|supporting information|"
    r"appendix a\.? supplementary (data|material)|the new pat-cell-solid!?|"
    r"associated content|author information|corresponding authors?|ethics statement)\W*$",
    re.I)


def is_back_matter(section_path, is_si=False):
    title = section_path.split("::")[-1]
    parts = [p.strip() for p in title.split("/") if p.strip()]
    if not parts:
        return False
    if is_si and all(re.search(r"supporting information|supplementary", p, re.I) for p in parts):
        return False
    return all(BACK_MATTER_RE.match(p) for p in parts)


def is_degenerate(text):
    b = text.encode()
    return len(b) > 300 and len(zlib.compress(b)) / len(b) < 0.12
