from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RESULT = ROOT / 'result'
SEED = 42
C_VALUES = [10.0**i for i in range(-4, 5)]
