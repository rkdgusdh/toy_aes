"""스태킹 특징: 큰 희소 TF-IDF + Ridge의 교차(out-of-fold) 예측.

TF-IDF를 SVD 300차원으로 줄이면 드문 n-gram(예: "됬다", "할수", 특정 오탈자)이 사라진다.
희소 행렬 그대로 Ridge로 예측하고, 그 예측값을 MLP의 입력 특징 하나로 쓴다.
train은 5겹 교차 예측(자기 정답을 본 예측이 들어가지 않도록), val/test는 train 전체로 학습한 모델의 예측.

두 종류의 겹 나누기를 만든다.
- random: 글 단위 무작위 5겹 (본 지시문 상황)
- prompt: 지시문 단위 5겹 (처음 보는 지시문 상황을 흉내 낸 예측. unseen에서 덜 과신하도록)

    python -m aes.stack     # cache/stack_feats_<split>.pkl
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

from evaluate import TRAITS

VECS = {
    "char15": dict(analyzer="char_wb", ngram_range=(1, 5), min_df=3, sublinear_tf=True, max_features=500_000),
    "word12": dict(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"\S+",
                   max_features=300_000),
}


def main():
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val", "test"]}
    tr = dfs["train"]
    X = {}
    for name, kw in VECS.items():
        v = TfidfVectorizer(**kw)
        X[name] = {"train": v.fit_transform(tr.text), **{s: v.transform(dfs[s].text) for s in ["val", "test"]}}
        print(name, X[name]["train"].shape, flush=True)
    X["both"] = {s: sp.hstack([X["char15"][s], X["word12"][s]]).tocsr() for s in dfs}
    splits = {
        "rnd": list(KFold(5, shuffle=True, random_state=0).split(tr)),
        "grp": list(GroupKFold(5).split(tr, groups=tr.prompt_id)),
    }
    out = {s: pd.DataFrame({"id": dfs[s].id}) for s in dfs}
    for xname in ["char15", "word12", "both"]:
        for t in TRAITS:
            y = tr[t].to_numpy(float)
            full = Ridge(alpha=2.0).fit(X[xname]["train"], y)
            for s in ["val", "test"]:
                out[s][f"st_{xname}_{t}"] = full.predict(X[xname][s])
            for fname, folds in splits.items():
                oof = np.zeros(len(tr))
                for a, b in folds:
                    oof[b] = Ridge(alpha=2.0).fit(X[xname]["train"][a], y[a]).predict(X[xname]["train"][b])
                col = f"st_{xname}_{t}" if fname == "rnd" else f"stg_{xname}_{t}"
                out["train"][col] = oof
                if fname == "grp":  # val/test에는 같은 값 (train 전체 모델)
                    for s in ["val", "test"]:
                        out[s][col] = out[s][f"st_{xname}_{t}"]
            r = np.array(dfs["val"][t + "_raters"].tolist())
            print(f"{xname} {t}: val corr {np.corrcoef(out['val'][f'st_{xname}_{t}'], dfs['val'][t])[0, 1]:.3f}", flush=True)
    for s in dfs:
        out[s].to_pickle(f"cache/stack_feats_{s}.pkl")


if __name__ == "__main__":
    main()
