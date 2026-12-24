"""Makes the Phase 4 and Phase 3 code (and, through cj_models, phase1_pretraining/) importable from phase6_judgment_summarization/."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for name in ("phase5_legal_statute_identification", "phase4_court_judgment_prediction"):
    p = os.path.join(os.path.dirname(HERE), name)
    if os.path.isdir(p) and p not in sys.path:
        sys.path.append(p)
