"""Makes the Phase 4 and Phase 3 code (and, through cj_models, phase1_pretraining/) importable from phase5_legal_statute_identification/."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE4 = os.path.join(os.path.dirname(HERE), "phase4_court_judgment_prediction")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if os.path.isdir(PHASE4) and PHASE4 not in sys.path:
    sys.path.append(PHASE4)
