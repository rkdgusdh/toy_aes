"""val 예측들의 경계 조정 후 qwk (val 절반 교차 적합, 시드 5회 평균).

    python analysis/cut_eval.py runs/A_val.csv runs/B_val.csv ...
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aes.thresholds import cross_fit_gain  # noqa: E402
from evaluate import TRAITS  # noqa: E402

g = pd.read_json("data/val.jsonl", lines=True)
for f in sys.argv[1:]:
    p = pd.read_csv(f).set_index("id").loc[g.id]
    res = []
    for t in TRAITS:
        r = np.array(g[t + "_raters"].tolist())
        res.append(np.mean([cross_fit_gain(p[t].values, r, seed=s)[1] for s in range(5)]))
    print(f"{f}: expression_2 {res[0]:.3f}  content_2 {res[1]:.3f}")
