"""오류 종류 주머니(ctberr: Kiwi 틈 + 양방향 LM 틈 + 맞춤법 오타 + 틈 문맥)를 Ridge 대신 NumPy MLP로 학습한 스태킹 특징.
희소 입력(2.3만 토큰) → 은닉 64 (ReLU, Dropout 0.3) → 점수. 첫 층은 희소 행렬 곱으로 계산.
Ridge는 토큰마다 무게를 더하기만 하지만, MLP는 "이런 오류가 여러 개 겹치면" 같은 비선형 조합을 배울 수 있다.
train은 5겹 교차 예측, val/test는 train 전체로 학습 (에폭 수는 겹 평균으로 고정).

    python -m aes.errmlp    # cache/emlp_feats_<split>.pkl
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold, GroupKFold


def fit_predict(Xt, y, Xs, epochs=3, H=64, wd=1e-4, lr=2e-3, drop=0.3, seed=0):
    rng = np.random.default_rng(seed)
    P = {"W1": (rng.standard_normal((Xt.shape[1], H)) * 0.05).astype(np.float32), "b1": np.zeros(H, np.float32),
         "W2": (rng.standard_normal((H, 1)) * 0.1).astype(np.float32), "b2": np.array([y.mean()], np.float32)}
    m = {k: np.zeros_like(p) for k, p in P.items()}
    v = {k: np.zeros_like(p) for k, p in P.items()}
    step = 0
    y = y.astype(np.float32)[:, None]
    for _ in range(epochs):
        idx = rng.permutation(Xt.shape[0])
        for i in range(0, len(idx), 128):
            b = idx[i:i + 128]
            X = Xt[b]
            h = X @ P["W1"] + P["b1"]
            mask = (rng.random(h.shape) > drop) / (1 - drop)
            a = np.maximum(h, 0) * mask
            d = 2 * (a @ P["W2"] + P["b2"] - y[b]) / len(b)
            dh = (d @ P["W2"].T) * mask * (h > 0)
            G = {"W2": a.T @ d, "b2": d.sum(0), "W1": np.asarray(X.T @ dh), "b1": dh.sum(0)}
            step += 1
            for k in P:  # Adam
                g = G[k] + wd * P[k]
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                P[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    return [(np.maximum(X @ P["W1"] + P["b1"], 0) @ P["W2"] + P["b2"])[:, 0] for X in Xs]


def main(seeds=3):
    splits = ["train", "val", "test"]
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in splits}
    ld = lambda n: {s: pd.read_pickle(f"cache/{n}_{s}.pkl") for s in splits}  # noqa: E731
    e, lm, ty, cx = ld("errdocs"), ld("lmerrdocs"), ld("typodocs"), ld("errctxdocs")
    docs = {s: [a + " " + " ".join("L" + w for w in b.split()) + " " + c + " " + d
                for a, b, c, d in zip(e[s], lm[s], ty[s], cx[s])] for s in splits}
    vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, min_df=2, sublinear_tf=True, dtype=np.float32)
    X = {"train": vec.fit_transform(docs["train"]).tocsr(), **{s: vec.transform(docs[s]).tocsr() for s in ["val", "test"]}}
    tr = dfs["train"]
    y = tr.expression_2.to_numpy(float)
    out = {s: pd.DataFrame({"id": dfs[s].id}) for s in splits}
    for col, folds in [("emlp_expression_2", KFold(5, shuffle=True, random_state=0).split(tr)),
                       ("emlpg_expression_2", GroupKFold(5).split(tr, groups=tr.prompt_id))]:
        oof = np.zeros(len(tr))
        for a, b in folds:
            for sd in range(seeds):
                oof[b] += fit_predict(X["train"][a], y[a], [X["train"][b]], seed=sd)[0] / seeds
        out["train"][col] = oof
        print(col, "train 교차 예측 상관", round(np.corrcoef(oof, y)[0, 1], 3), flush=True)
    pv = [np.zeros(X[s].shape[0]) for s in ["val", "test"]]
    for sd in range(seeds):
        for i, p in enumerate(fit_predict(X["train"], y, [X["val"], X["test"]], seed=sd)):
            pv[i] += p / seeds
    for i, s in enumerate(["val", "test"]):
        out[s]["emlp_expression_2"] = out[s]["emlpg_expression_2"] = pv[i]
    print("val 상관", round(np.corrcoef(pv[0], dfs["val"].expression_2)[0, 1], 3))
    for s in splits:
        out[s].to_pickle(f"cache/emlp_feats_{s}.pkl")


if __name__ == "__main__":
    main()
