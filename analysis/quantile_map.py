"""처음 보는 지시문 예측의 사후 재보정 비교 (지시문 교차검증 평가 겹 예측 사용).

같은 지시문의 글이 시험 때 여러 편 함께 들어오므로, 지시문 안에서의 순위를
train 전체 점수 분포의 분위수로 옮기면(분위수 맞춤) 분포가 맞춰진다.
비교: 그냥 반올림 / 전체 분위수 맞춤(지시문 무시) / 지시문별 분위수 맞춤 / 지시문별 섞기(alpha)

    python analysis/prompt_cv.py --save-preds && python analysis/quantile_map.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import TRAITS, qwk, to_int  # noqa: E402
from aes.thresholds import fit_cuts, apply_cuts  # noqa: E402


def mean_qwk(pred, raters):
    c = to_int(pred)
    return float(np.mean([qwk(c, raters[:, j]) for j in range(raters.shape[1])]))


def qmap(p, ref):
    r = (pd.Series(p).rank(method="average").to_numpy() - 0.5) / len(p)
    return np.quantile(ref, r)


def main():
    df = pd.read_json("data/train.jsonl", lines=True).set_index("id")
    P = pd.read_pickle("runs/prompt_cv_preds.pkl")
    rows = []
    for t in TRAITS:
        for k, g in P[P.trait == t].groupby("fold"):
            g = g.set_index("id")
            ref = df.loc[~df.index.isin(g.index), t].to_numpy()  # 학습 겹 점수 분포
            r = np.array(df.loc[g.index, t + "_raters"].tolist(), float)
            p = g.pred.to_numpy()
            out = {"raw": p, "global_q": qmap(p, ref)}
            pq = np.zeros(len(g))
            for pid in g.prompt_id.unique():
                m = (g.prompt_id == pid).to_numpy()
                pq[m] = qmap(p[m], ref)
            out["prompt_q"] = pq
            for a in (0.25, 0.5, 0.75):
                out[f"mix{a}"] = a * pq + (1 - a) * p
            for name, x in out.items():
                rows.append({"trait": t, "fold": k, "method": name, "qwk": mean_qwk(x, r)})
    # 공정 비교: 지금 쓰는 경계 조정처럼, 다른 겹들의 예측으로 경계를 맞춰 이 겹에 적용
    for t in TRAITS:
        G = P[P.trait == t].set_index("id")
        r_all = np.array(df.loc[G.index, t + "_raters"].tolist(), float)
        ref = df[t].to_numpy()
        tr = {"raw": G.pred.to_numpy(), "prompt_q": np.zeros(len(G)), "prompt_z": np.zeros(len(G))}
        for (k, pid), idx in G.groupby(["fold", "prompt_id"]).indices.items():
            p = G.pred.to_numpy()[idx]
            tr["prompt_q"][idx] = qmap(p, ref)
            tr["prompt_z"][idx] = (p - p.mean()) / (p.std() + 1e-8) * G.pred.std() + G.pred.mean()
        f = G.fold.to_numpy()
        for name, x in tr.items():
            for k in np.unique(f):
                o, m = f != k, f == k
                cuts, _ = fit_cuts(x[o], r_all[o])
                rows.append({"trait": t, "fold": k, "method": f"cuts+{name}", "qwk": mean_qwk(apply_cuts(x[m], cuts), r_all[m])})
    R = pd.DataFrame(rows)
    print(R.groupby(["method", "trait"]).qwk.agg(["mean", "std"]).unstack("trait").round(3))
    R.to_csv("runs/quantile_map.csv", index=False)
    with pd.option_context("display.width", 200):
        print(R.pivot_table(index=["trait", "fold"], columns="method", values="qwk").round(3))


if __name__ == "__main__":
    main()
