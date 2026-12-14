"""Project paths anchored to this file, independent of terminal working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
LEAF_CHECKPOINT = ARTIFACTS / "leaf/20261214_122322_171677/best_model.pt"
DISEASE_CHECKPOINT = ARTIFACTS / "residual/20261213_190643_097368/best_model.pt"
