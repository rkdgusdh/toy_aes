"""두 모델의 qwk 차이를 같은 부트스트랩 표본에서 비교한다 (질문 3: 차이가 라벨 노이즈보다 큰가).

    python analysis/paired_bootstrap.py --gold data/val.jsonl --a runs/A_val.csv --b runs/B_val.csv [--n 1000]

글을 복원 추출할 때마다 두 모델의 qwk를 같은 표본에서 계산해 차이(B − A)의 분포를 만든다.
각 모델의 신뢰구간이 겹쳐도, 쌍대 차이의 95% 구간이 0을 포함하지 않으면 B가 일관되게 낫다고 말할 수 있다.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import TRAITS, qwk, to_int  # noqa: E402


def mean_qwk(c, r):
    return np.mean([qwk(c, r[:, j]) for j in range(r.shape[1])])


def paired(gold, a, b, n=1000, seed=0, mask=None):
    out = {}
    g = gold if mask is None else gold[mask].reset_index(drop=True)
    A = a.set_index("id").loc[g.id]
    B = b.set_index("id").loc[g.id]
    rng = np.random.default_rng(seed)
    idxs = [rng.integers(0, len(g), len(g)) for _ in range(n)]
    for t in TRAITS:
        r = np.array(g[t + "_raters"].tolist(), int)
        ca, cb = to_int(A[t].values), to_int(B[t].values)
        d = np.array([mean_qwk(cb[i], r[i]) - mean_qwk(ca[i], r[i]) for i in idxs])
        out[t] = {"qwk_a": mean_qwk(ca, r), "qwk_b": mean_qwk(cb, r), "diff": float(np.mean(d)),
                  "diff_lo": float(np.percentile(d, 2.5)), "diff_hi": float(np.percentile(d, 97.5)),
                  "p_b_not_better": float(np.mean(d <= 0))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    gold = pd.read_json(args.gold, lines=True)
    a, b = pd.read_csv(args.a), pd.read_csv(args.b)
    subsets = {"all": None}
    if "unseen" in gold:
        subsets.update(seen=~gold.unseen.astype(bool), unseen=gold.unseen.astype(bool))
    rows = []
    for name, m in subsets.items():
        for t, v in paired(gold, a, b, args.n, mask=m).items():
            rows.append({"subset": name, "trait": t, **v})
    print(f"A = {args.a}\nB = {args.b}")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
