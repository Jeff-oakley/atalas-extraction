"""
Per-dataset configuration. The active dataset is chosen with the environment variable NER_DATASET
(hea, perovskite, nfm, nfm_enhanced). Every script reads its working data from work/<dataset>/
(written by build_dataset.py) and its prompt from prompts/<prompt>.txt.

Fields: (key in the JSON output, column in data/expert_annotations.xlsx, type, inferred). The first field is
the record key. Field types (scoring rules in score.py):
  formula  record key: composition match (max per-element difference <= 0.015)
  sg       space group(s): normalized symbols, set equal or first listed equal
  set      list of chemicals (precursors): Dice overlap >= 0.8 on chemical keys
  num      number (temperature in C): max of the stated numbers within +-5
  bool     Yes / No
  route    synthesis method: route categories (ROUTES in the config), set equal or first equal
  tags     set of labels found by the field's regexes (config "tags"), set equal

"fractions": compare atomic fractions when matching formulas (alloys).
"target_fields": keys of the fine-tuning target in prompt order, when the prompt asks for more fields than are
scored. The NFM prompt also requests the voltage window and first-cycle discharge capacity; these two fields were
not scored and are not part of the study, so they are not in the released annotations and are written as "N/R" in
the fine-tuning targets (in the study the targets carried the annotated values; see README).
"""
import os
from pathlib import Path

DATASET = os.environ.get("NER_DATASET", "hea")
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "work" / DATASET
PROMPTS = ROOT / "prompts"
ANNOTATIONS = ROOT / "data" / "expert_annotations.xlsx"

CONFIG = {'hea': {'sheet': 'HEA',
         'fields': [('composition', 'Composition', 'formula', False),
                    ('methodology', 'Methodology', 'tags', False),
                    ('single_phase', 'Single Phase', 'bool', False),
                    ('crystal_structure', 'Crystal Structure', 'tags', False),
                    ('synthesis_temperature_C', 'Synthesis Temperature (°C)', 'num', False),
                    ('synthesis_method', 'Synthesis Method', 'route', False)],
         'fractions': True,
         'tags': {'methodology': {'exp': '\\bexp',
                                  'dft': 'dft|first[\\s-]*principles',
                                  'calphad': 'calphad|thermo[\\s-]*calc',
                                  'md': '\\bmd\\b|molecular dynamics',
                                  'ml': '\\bml\\b|machine learning',
                                  'simulation': 'simulation|monte carlo|\\bfem\\b'},
                  'crystal_structure': {'fcc': 'fcc|face[\\s-]*centered',
                                        'bcc': 'bcc|body[\\s-]*centered|\\ba2\\b',
                                        'hcp': 'hcp|hexagonal close|\\bε\\b',
                                        'b2': '\\bb2\\b',
                                        'l12': 'l1[_]?2',
                                        'l21': 'l2[_]?1',
                                        'laves': 'laves|c14|c15|c36',
                                        'sigma': 'σ|sigma',
                                        'mu': '\\bμ\\b|\\bmu\\b',
                                        'amorphous': 'amorphous|glass',
                                        'intermetallic': 'intermetallic'}},
         'routes': {'arc-melting': 'arc[\\s-]*melt',
                    'induction-melting': 'induction',
                    'chemical-reduction': 'chemical[\\s-]*reduction|co[\\s-]*reduction|polyol|wet[\\s-]*chem',
                    'sputtering': 'sputter|pvd|physical vapou?r|ion beam',
                    'mechanical-alloying': 'mechanical[\\s-]*alloy|ball[\\s-]*mill',
                    'thermal-shock': 'thermal[\\s-]*shock|carbothermal',
                    'solvo/hydrothermal': 'solvothermal|hydrothermal',
                    'galvanic': 'galvanic',
                    'laser': 'laser',
                    'electrodeposition': 'electro(chemical)?[\\s-]*deposit|electrodeposit',
                    'electrospinning': 'electrospin',
                    'spark-plasma-sintering': 'spark[\\s-]*plasma|\\bsps\\b',
                    'impregnation': 'impregnat',
                    'co-precipitation': 'co[\\s-]*precipitat',
                    'thermal-spray': 'spray',
                    'powder-metallurgy': 'powder metallurgy',
                    'atomization': 'atomi[sz]'}},
 'perovskite': {'sheet': 'Perovskite',
                'fields': [('formula', 'Formula', 'formula', False),
                           ('space_group', 'Space Group', 'sg', False),
                           ('precursors', 'Precursors', 'set', False),
                           ('highest_synthesis_temperature_C', 'Highest Synthesis Temperature (°C)', 'num', False),
                           ('multiple_synthesis_temperatures', 'Multiple Synthesis Temperatures', 'bool', False),
                           ('sintering_temperature_C', 'Sintering Temperature (°C)', 'num', False),
                           ('synthesis_method', 'Synthesis Method', 'route', False)],
                'routes': {'solid-state': 'solid[\\s-]*(state|phase)|ceramic|mixed[\\s-]*oxide|ball[\\s-]*mill|high[\\s-]*pressure',
                           'sol-gel': 'sol[\\s\\-–ñ]*gel|pechini|citr|polymeri[sz]ed[\\s-]*complex|semi[\\s-]*wet',
                           'co-precipitation': 'co[\\s-]*precipitat|coprecipitat',
                           'hydro/solvothermal': 'hydrothermal|solvothermal',
                           'combustion': 'combustion|glycine',
                           'pld': 'pulsed[\\s-]*laser|\\bpld\\b|laser ablation',
                           'sputtering': 'sputter',
                           'mbe': 'molecular[\\s-]*beam|\\bmbe\\b',
                           'cvd': 'cvd|chemical vapou?r',
                           'chemical-solution-deposition': 'chemical solution|spin[\\s-]*coat|\\bcsd\\b',
                           'crystal-growth': 'floating[\\s-]*zone|flux|crystal growth|bridgman|czochralski',
                           'molten-salt': 'molten[\\s-]*salt',
                           'electrospinning': 'electrospin',
                           'spray': 'spray',
                           'microwave': 'microwave'}},
 'nfm': {'sheet': 'NFM',
         'fields': [('formula', 'Formula', 'formula', False),
                    ('phase', 'Phase', 'tags', False),
                    ('space_group', 'Space Group', 'sg', False),
                    ('synthesis_method', 'Synthesis Method', 'route', False),
                    ('synthesis_temperature_C', 'Synthesis Temperature (°C)', 'num', False),
                    ('precursors', 'Precursors', 'set', False)],
         'target_fields': ['formula',
                           'phase',
                           'space_group',
                           'voltage_window_V',
                           'discharge_capacity_mAh_g',
                           'synthesis_method',
                           'synthesis_temperature_C',
                           'precursors'],
         'tags': {'phase': {'p2': "(?<![a-z'′’])p2(?!['′’\\d])",
                            "p'2": "p['′’]2|p2['′’]",
                            'o3': "(?<![a-z'′’])o3(?!['′’\\d])",
                            "o'3": "o['′’]3|o3['′’]",
                            'p3': "(?<![a-z'′’])p3(?!['′’\\d])",
                            'o2': "(?<![a-z'′’])o2(?!\\d)",
                            'o1': "(?<![a-z'′’])o1(?!\\d)",
                            'p1': "(?<![a-z'′’])p1(?!\\d)",
                            'tunnel': 'tunnel',
                            'spinel': 'spinel',
                            'rock-salt': 'rock[\\s-]*salt|\\bdrx\\b',
                            'birnessite': 'birnessite',
                            'alluaudite': 'alluaudite'}},
         'routes': {'solid-state': 'solid[\\s-]*(state|phase)|ceramic|ball[\\s-]*mill|mechanochem',
                    'sol-gel': 'sol[\\s\\-–]*gel|pechini|citric|gel[\\s-]*combustion|self[\\s-]*combustion|polymeri[sz]ed[\\s-]*complex',
                    'co-precipitation': 'co[\\s-]*precipitat|coprecipitat',
                    'hydro/solvothermal': 'hydrothermal|solvothermal',
                    'combustion': 'combustion',
                    'spray': 'spray',
                    'molten-salt': 'molten[\\s-]*salt|flux',
                    'ion-exchange': 'ion[\\s-]*exchange',
                    'electrospinning': 'electrospin',
                    'electrodeposition': 'electrodeposit',
                    'freeze-drying': 'freeze[\\s-]*dr',
                    'microwave': 'microwave',
                    'wet-chemical': 'wet[\\s-]*chem'}}}
CONFIG["nfm_enhanced"] = {**CONFIG["nfm"], "sheet": "Enhanced NFM"}
PROMPT_OF = {"hea": "hea", "perovskite": "perovskite", "nfm": "nfm", "nfm_enhanced": "nfm"}

if DATASET not in CONFIG:
    raise SystemExit(f"NER_DATASET must be one of {sorted(CONFIG)}, not {DATASET!r}")
CFG = CONFIG[DATASET]
FIELDS = [f[0] for f in CFG["fields"]]
TARGET_FIELDS = CFG.get("target_fields", FIELDS)
TYPES = {f[0]: f[2] for f in CFG["fields"]}
INFERRED = [f[0] for f in CFG["fields"] if f[3]]
KEY = FIELDS[0]
