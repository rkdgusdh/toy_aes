"""그래디언트 부스팅 트리(sklearn HistGradientBoostingRegressor)로 같은 입력 블록을 학습 (신경망 아님 → sklearn 허용).
MLP와 다른 방식으로 틀리므로 평균 앙상블용. 반복 수는 val로 조기 종료.

    python train_gbm.py --input feats+lm+rev+bi+w2v+stack+ctberr+rel+c2 --trait expression_2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from aes import features
from evaluate import TRAITS, table, score_subsets
from train_mlp import build_inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--trait", default="expression_2", choices=TRAITS)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    splits = ["train", "val", "test"]
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in splits}
    X = build_inputs(args.input, dfs, {s: features.load(s) for s in splits})
    y = dfs["train"][args.trait].to_numpy(float)
    preds = {s: np.zeros(len(dfs[s])) for s in splits}
    for seed in range(args.seeds):
        m = HistGradientBoostingRegressor(learning_rate=args.lr, max_leaf_nodes=args.leaves, max_iter=2000,
                                          l2_regularization=1.0, min_samples_leaf=40, early_stopping=True,
                                          validation_fraction=0.1, n_iter_no_change=50, random_state=seed)
        m.fit(X["train"], y)
        print(f"seed {seed}: {m.n_iter_} 반복", flush=True)
        for s in splits:
            preds[s] += m.predict(X[s]) / args.seeds
    name = f"gbm_{args.input}_{args.trait}"
    for s in splits:
        p = pd.DataFrame({"id": dfs[s].id, **{t: np.clip(preds[s], 1, 5) for t in TRAITS}})
        p.to_csv(f"runs/{name}_{s}.csv", index=False)
    v = pd.read_csv(f"runs/{name}_val.csv")
    print(table({name: score_subsets(dfs["val"], v)}))


if __name__ == "__main__":
    main()
