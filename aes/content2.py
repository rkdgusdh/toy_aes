"""구체성 보강 특징 두 가지.

1) 이웃 글 점수 (kNN, 본 지시문 전용): 같은 지시문의 train 글 중 TF-IDF 코사인이 가까운 k개의 content_2 평균(유사도 가중).
   "이 지시문에서 좋은 점수를 받은 글들과 얼마나 닮았나". train은 5겹 교차 적합 (자기 점수 제외).
   처음 보는 지시문에는 이웃이 없어서 0(평균)으로 두고, 그 글들은 어차피 다른 모델로 라우팅된다.
2) 키워드별 의미 포함도 (모든 지시문): 지시문 키워드마다 글의 내용 형태소와의 word2vec 최대 코사인.
   평균·최솟값·0.6 넘는 키워드 비율. 키워드를 글자 그대로 쓰지 않고 바꿔 말한 경우도 잡는다.

    python -m aes.content2    # cache/c2_feats_<split>.pkl
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold

from .tokenize import kiwi

CONTENT_TAGS = ("NNG", "NNP", "VV", "VA", "XR", "SL")


def knn_scores(Xq, Xr, yr, k=20):
    S = (Xq @ Xr.T).toarray()
    idx = np.argsort(-S, axis=1)[:, :k]
    w = np.take_along_axis(S, idx, 1)
    w = np.maximum(w, 0) + 1e-6
    y = yr[idx]
    return (w * y).sum(1) / w.sum(1), w.mean(1)


def main():
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val", "test"]}
    tr = dfs["train"]
    vec = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, sublinear_tf=True)
    mtoks = {s: pickle.load(open(f"cache/tok_morpheme_{s}.pkl", "rb")) for s in dfs}
    docs = {s: [" ".join(t for t in x if t.split("/")[-1] in CONTENT_TAGS) for x in mtoks[s]] for s in dfs}
    X = {"train": vec.fit_transform(docs["train"]), **{s: vec.transform(docs[s]) for s in ["val", "test"]}}
    y = tr.content_2.to_numpy(float)
    out = {s: pd.DataFrame({"id": dfs[s].id, "knn_content": np.nan, "knn_sim": np.nan}) for s in dfs}
    # train: 지시문별로 5겹 교차 적합
    fold = np.zeros(len(tr), int)
    for _, (a, b) in enumerate(KFold(5, shuffle=True, random_state=0).split(tr)):
        fold[b] = _
    for pid, g in tr.groupby("prompt_id"):
        gi = g.index.to_numpy()
        for k in range(5):
            q = gi[fold[gi] == k]
            r = gi[fold[gi] != k]
            if len(q) and len(r):
                sc, sim = knn_scores(X["train"][q], X["train"][r], y[r])
                out["train"].loc[q, "knn_content"] = sc
                out["train"].loc[q, "knn_sim"] = sim
    for s in ["val", "test"]:
        for pid, g in dfs[s].groupby("prompt_id"):
            r = tr.index[tr.prompt_id == pid].to_numpy()
            if len(r) == 0:
                continue  # 처음 보는 지시문
            q = g.index.to_numpy()
            sc, sim = knn_scores(X[s][q], X["train"][r], y[r])
            out[s].loc[q, "knn_content"] = sc
            out[s].loc[q, "knn_sim"] = sim
    for s in dfs:
        out[s]["knn_content"] = out[s]["knn_content"].fillna(y.mean())
        out[s]["knn_sim"] = out[s]["knn_sim"].fillna(0)

    # 키워드별 의미 포함도
    z = np.load("runs/w2v_morpheme.npz", allow_pickle=True)
    W = z["W"] / (np.linalg.norm(z["W"], axis=1, keepdims=True) + 1e-8)
    vocab = {w: i for i, w in enumerate(z["words"])}
    kw_cache = {}
    for s in dfs:
        rows = []
        for toks, kws in zip(mtoks[s], dfs[s].keywords):
            key = ",".join(kws)
            if key not in kw_cache:
                vs = []
                for kw in kws:
                    ids = [vocab[f"{t.form}/{t.tag}"] for t in kiwi().tokenize(kw.replace("(", " ").replace(")", " "))
                           if f"{t.form}/{t.tag}" in vocab and t.tag in CONTENT_TAGS]
                    if ids:
                        v = W[ids].mean(0)
                        vs.append(v / (np.linalg.norm(v) + 1e-8))
                kw_cache[key] = np.array(vs) if vs else np.zeros((0, W.shape[1]))
            K = kw_cache[key]
            ids = [vocab[t] for t in toks if t in vocab and t.split("/")[-1] in CONTENT_TAGS]
            if len(K) == 0 or not ids:
                rows.append({"kwsem_mean": 0.0, "kwsem_min": 0.0, "kwsem_cov": 0.0})
                continue
            m = (K @ W[ids].T).max(1)
            rows.append({"kwsem_mean": float(m.mean()), "kwsem_min": float(m.min()), "kwsem_cov": float((m > 0.6).mean())})
        out[s] = pd.concat([out[s], pd.DataFrame(rows)], axis=1)
        out[s].to_pickle(f"cache/c2_feats_{s}.pkl")
    v = out["val"]
    for c in v.columns[1:]:
        print(c, "val corr content", round(np.corrcoef(v[c], dfs["val"].content_2)[0, 1], 3))


if __name__ == "__main__":
    main()
