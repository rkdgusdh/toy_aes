"""지시문 단위 교차검증: train을 지시문(prompt_id)으로 5겹 나눠, 학습에 없던 지시문의 글로 평가한다.

test의 unseen(처음 보는 지시문) 상황을 train 안에서 흉내 내서, 어떤 입력이 지시문을 넘어 일반화하는지 본다 (질문 4).
val은 train과 같은 지시문이라 이 비교를 할 수 없다.

    python analysis/prompt_cv.py      # runs/prompt_cv.csv

주의: 언어 모델 특징(aes/lm.py)은 글 단위 2겹 교차 적합이라, 평가 지시문의 다른 글을 언어 모델이 본 적이 있다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aes import features  # noqa: E402
from aes.nn import MLP, MSELoss, Adam  # noqa: E402
from evaluate import TRAITS, qwk, to_int  # noqa: E402


def block(name, ids):
    if name == "kws":  # 키워드 의미 커버리지 (지시문 키워드만 쓰므로 unseen에서도 계산 가능)
        return pd.read_pickle("cache/c2_feats_train.pkl").set_index("id").loc[ids].filter(like="kwsem_").to_numpy(float)
    if name == "spg":  # n-gram 띄어쓰기 모델 (글 단위 5겹 교차 적합이라 평가 지시문의 다른 글이 수에 들어감, LM과 같은 주의)
        return pd.read_pickle("cache/spg_feats_train.pkl").set_index("id").loc[ids].to_numpy(float)
    if name == "cg":  # 대조 n-gram 맞춤법 (spg와 같은 주의)
        return pd.read_pickle("cache/cg_feats_train.pkl").set_index("id").loc[ids].to_numpy(float)
    if name == "ecnn2g":  # 오류 위치 CNN의 지시문 단위 교차 예측 (같은 GroupKFold(5)라 평가 겹 값은 그 지시문을 안 본 모델의 예측)
        return pd.read_pickle("cache/ecnnch_s2_feats_train.pkl").set_index("id").loc[ids][["ecnnchg"]].to_numpy(float)
    if name == "posg":  # 품사 n-gram 주머니의 지시문 단위 교차 예측 (ecnn2g와 같은 GroupKFold(5))
        return pd.read_pickle("cache/pos_feats_train.pkl").set_index("id").loc[ids].filter(like="posg_").to_numpy(float)
    if name == "hsg":  # hunspell-ko (주머니는 지시문 단위 GroupKFold(5) 교차 예측)
        return pd.read_pickle("cache/hs_feats_train.pkl").set_index("id").loc[ids].drop(columns=["hsb_expression_2", "hsb_content_2"]).to_numpy(float)
    if name == "ged":  # 합성 오류 탐지기 (점수를 안 쓰고 2겹 교차라 누수 없음)
        return pd.read_pickle("cache/ged_feats_train.pkl").set_index("id").loc[ids].to_numpy(float)
    if name == "meta":
        return pd.read_pickle("cache/meta_feats_train.pkl").set_index("id").loc[ids].to_numpy(float)
    if name == "rel":
        return pd.read_pickle("cache/rel_feats_train.pkl").set_index("id").loc[ids].to_numpy(float)
    path = {"feats": "cache/feats_train.pkl", "lm": "cache/lm_feats_train.pkl", "w2v": "cache/w2v_feats_train.pkl",
            "rev": "cache/lm_rev_feats_train.pkl", "bi": "cache/lm_bi_feats_train.pkl"}[name]
    F = pd.read_pickle(path).set_index("id").loc[ids]
    return F.to_numpy(float)


def standardize(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    sc = StandardScaler().fit(Xtr)
    return np.clip(sc.transform(Xtr), -6, 6), np.clip(sc.transform(Xte), -6, 6)


def fit_mlp(X, y, epochs=15, seed=0):
    m = MLP(X.shape[1], (128, 64), 1, 0.3, seed, out_bias=[y.mean()])
    loss, opt = MSELoss(), Adam(1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for i in range(0, len(X), 128):
            b = idx[i:i + 128]
            loss.forward(m.predict(X[b], train=True), y[b, None])
            m.backward(loss.backward())
            opt.update(m.params, m.grads)
    return m


def xknn(Xq, Xr, Yr, k=50):
    """다른 지시문 글 중 내용어 TF-IDF가 가장 가까운 k편의 점수(유사도 가중)와 평균 유사도."""
    out = []
    for i in range(0, Xq.shape[0], 1000):
        S = (Xq[i:i + 1000] @ Xr.T).toarray()
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        w = np.maximum(np.take_along_axis(S, idx, 1), 0) + 1e-6
        sc = np.stack([(w * Yr[idx, j]).sum(1) / w.sum(1) for j in range(Yr.shape[1])], 1)
        out.append(np.hstack([sc, w.mean(1, keepdims=True)]))
    return np.vstack(out)


def mean_qwk(pred, raters):
    c = to_int(pred)
    return float(np.mean([qwk(c, raters[:, j]) for j in range(raters.shape[1])]))


CONFIGS = {
    "tfidf+Ridge (기준선)": ("ridge", ["tfidf"]),
    "MLP: 손 특징": ("mlp", ["feats"]),
    "MLP: 손 특징+LM": ("mlp", ["feats", "lm"]),
    "MLP: word2vec": ("mlp", ["w2v"]),
    "MLP: 손 특징+LM+word2vec": ("mlp", ["feats", "lm", "w2v"]),
    "MLP: 손 특징+LM+TF-IDF": ("mlp", ["feats", "lm", "tfidf"]),
    "MLP: 손 특징+LM+word2vec+TF-IDF": ("mlp", ["feats", "lm", "w2v", "tfidf"]),
    "MLP: 손 특징+LM+역방향LM+word2vec": ("mlp", ["feats", "lm", "rev", "w2v"]),
    "MLP: 손 특징+LM+역방향LM+word2vec+TF-IDF": ("mlp", ["feats", "lm", "rev", "w2v", "tfidf"]),
    "MLP: 손 특징+LM+역방향LM+양방향+word2vec": ("mlp", ["feats", "lm", "rev", "bi", "w2v"]),
    "MLP: 손 특징+LM+역방향LM+양방향+word2vec+TF-IDF": ("mlp", ["feats", "lm", "rev", "bi", "w2v", "tfidf"]),
    "MLP: 위 + 스태킹": ("mlp", ["feats", "lm", "rev", "bi", "w2v", "tfidf", "stack"]),
    "MLP: 위 + 스태킹 + 상대": ("mlp", ["feats", "lm", "rev", "bi", "w2v", "tfidf", "stack", "rel"]),
    "MLP: 손 특징+LM+word2vec+상대": ("mlp", ["feats", "lm", "w2v", "rel"]),
    "MLP: 손 특징+LM+word2vec+스태킹": ("mlp", ["feats", "lm", "w2v", "stack"]),
    "MLP: 손 특징+LM+word2vec+스태킹+오류주머니": ("mlp", ["feats", "lm", "w2v", "stack+err"]),
    "MLP: 손 특징+LM+word2vec+스태킹+오류주머니+키워드의미": ("mlp", ["feats", "lm", "w2v", "stack+err", "kws"]),
    "MLP: 손 특징+LM+word2vec+스태킹+오류주머니+다른지시문이웃": ("mlp", ["feats", "lm", "w2v", "stack+err", "xknn"]),
    "MLP: 손 특징+LM+word2vec+스태킹+오류주머니+메타": ("mlp", ["feats", "lm", "w2v", "stack+err", "meta"]),
    "MLP: 손 특징+LM+word2vec+스태킹+개선 오류주머니": ("mlp", ["feats", "lm", "w2v", "stack+ctberr"]),
    "MLP: 손 특징+LM+word2vec+스태킹+개선 오류주머니+n-gram 띄어쓰기": ("mlp", ["feats", "lm", "w2v", "stack+ctberr", "spg"]),
    "MLP: 손 특징+LM+word2vec+스태킹+개선 오류주머니+n-gram 띄어쓰기+대조 맞춤법": ("mlp", ["feats", "lm", "w2v", "stack+ctberr", "spg", "cg"]),
    "MLP: 위 + 오류 위치 CNN": ("mlp", ["feats", "lm", "w2v", "stack+ctberr", "spg", "cg", "ecnn2g"]),
    "MLP: 위 + 오류 위치 CNN + 합성 오류 탐지기": ("mlp", ["feats", "lm", "w2v", "stack+ctberr", "spg", "cg", "ecnn2g", "ged"]),
    "MLP: 위 + 오류 위치 CNN + 맞춤법 검사기": ("mlp", ["feats", "lm", "w2v", "stack+ctberr", "spg", "cg", "ecnn2g", "hsg"]),
    "MLP: 위 + 오류 위치 CNN + 품사 n-gram": ("mlp", ["feats", "lm", "w2v", "stack+ctberr", "spg", "cg", "ecnn2g", "posg"]),
}
if "--save-preds" in sys.argv:  # 기준 설정 하나만 돌리고 평가 겹 예측을 저장 (사후 보정 분석용)
    CONFIGS = {k: v for k, v in CONFIGS.items() if k.endswith("오류주머니")}
elif "--hs" in sys.argv:
    CONFIGS = {k: v for k, v in CONFIGS.items() if k.endswith("CNN") or "검사기" in k}
elif "--ged" in sys.argv:
    CONFIGS = {k: v for k, v in CONFIGS.items() if k.endswith("CNN") or "합성" in k}
elif "--pos" in sys.argv:
    CONFIGS = {k: v for k, v in CONFIGS.items() if "CNN" in k}
elif "--ecnn" in sys.argv:
    CONFIGS = {k: v for k, v in CONFIGS.items() if "대조 맞춤법" in k or "CNN" in k}
elif "--cg" in sys.argv:
    CONFIGS = {k: v for k, v in CONFIGS.items() if "n-gram" in k}
elif "--ctberr" in sys.argv:
    CONFIGS = {k: v for k, v in CONFIGS.items() if "개선" in k}
elif "--only-new" in sys.argv:
    CONFIGS = {k: v for k, v in CONFIGS.items() if k.endswith("오류주머니") or "메타" in k}


def main():
    df = pd.read_json("data/train.jsonl", lines=True)
    features.load("train")
    rows, preds = [], []
    for k, (tr, te) in enumerate(GroupKFold(5).split(df, groups=df.prompt_id)):
        print(f"fold {k}: 학습 지시문 {df.prompt_id.iloc[tr].nunique()}개, 평가 지시문 {df.prompt_id.iloc[te].nunique()}개", flush=True)
        dtr, dte = df.iloc[tr], df.iloc[te]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=5, sublinear_tf=True, max_features=200_000)
        Ttr = vec.fit_transform(dtr.text)
        Tte = vec.transform(dte.text)
        svd = TruncatedSVD(300, random_state=0).fit(Ttr)
        S = standardize(svd.transform(Ttr), svd.transform(Tte))
        ST = None
        XK = None
        if any("xknn" in bl for _, bl in CONFIGS.values()):
            # 다른 지시문 이웃 점수: 학습 부분은 지시문 단위 내부 5겹, 평가 부분은 학습 부분 전체
            import pickle
            CT = ("NNG", "NNP", "VV", "VA", "XR", "SL")
            mt = pickle.load(open("cache/tok_morpheme_train.pkl", "rb"))
            mdocs = [" ".join(t for t in x if t.split("/")[-1] in CT) for x in mt]
            vk = TfidfVectorizer(token_pattern=r"\S+", min_df=2, sublinear_tf=True)
            Ktr = vk.fit_transform([mdocs[i] for i in tr])
            Kte = vk.transform([mdocs[i] for i in te])
            Ytr = dtr[list(TRAITS)].to_numpy(float)
            ktr = np.zeros((len(dtr), len(TRAITS) + 1))
            for a, b in GroupKFold(5).split(dtr, groups=dtr.prompt_id):
                ktr[b] = xknn(Ktr[b], Ktr[a], Ytr[a])
            XK = standardize(ktr, xknn(Kte, Ktr, Ytr))
        if any("stack" in b for _, bl in CONFIGS.values() for b in bl):
            # 스태킹: 겹 안에서 다시 계산 (학습 부분은 지시문 단위 내부 교차 예측, 평가 부분은 학습 부분 전체로 학습한 Ridge)
            v5 = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=3, sublinear_tf=True, max_features=500_000)
            Ctr, Cte = v5.fit_transform(dtr.text), v5.transform(dte.text)
            st_tr, st_te = [], []
            for t in TRAITS:
                y = dtr[t].to_numpy(float)
                oof = np.zeros(len(dtr))
                for a, b in GroupKFold(5).split(dtr, groups=dtr.prompt_id):
                    oof[b] = Ridge(alpha=2.0).fit(Ctr[a], y[a]).predict(Ctr[b])
                st_tr.append(oof)
                st_te.append(Ridge(alpha=2.0).fit(Ctr, y).predict(Cte))
            if any("err" in b for _, bl in CONFIGS.values() for b in bl):  # 한 실행에는 err 또는 ctberr 한 종류만
                # 오류 종류 주머니도 겹 안에서 다시 (어법만)
                docs = pd.read_pickle("cache/errdocs_train.pkl")
                if any("ctberr" in b for _, bl in CONFIGS.values() for b in bl):
                    # 개선된 주머니: + 양방향 LM 오류, 맞춤법 오타 교정, 오류 틈 문맥
                    extra = [pd.read_pickle(f"cache/{n}_train.pkl") for n in ("lmerrdocs", "typodocs", "errctxdocs")]
                    docs = [d + " " + " ".join("L" + w for w in l.split()) + " " + t + " " + c
                            for d, l, t, c in zip(docs, *extra)]
                ve = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, min_df=2, sublinear_tf=True)
                Etr = ve.fit_transform([docs[i] for i in tr])
                Ete = ve.transform([docs[i] for i in te])
                y = dtr["expression_2"].to_numpy(float)
                oof = np.zeros(len(dtr))
                for a, b in GroupKFold(5).split(dtr, groups=dtr.prompt_id):
                    oof[b] = Ridge(alpha=3.0).fit(Etr[a], y[a]).predict(Etr[b])
                st_tr.append(oof)
                st_te.append(Ridge(alpha=3.0).fit(Etr, y).predict(Ete))
            ST = standardize(np.stack(st_tr, 1), np.stack(st_te, 1))
        for name, (kind, blocks) in CONFIGS.items():
            for t in TRAITS:
                y = dtr[t].to_numpy(float)
                if kind == "ridge":
                    p = Ridge(alpha=3.0).fit(Ttr, y).predict(Tte)
                else:
                    parts = [S if b == "tfidf" else XK if b == "xknn" else ST if b in ("stack", "stack+err", "stack+ctberr") else
                             standardize(block(b, dtr.id), block(b, dte.id)) for b in blocks]
                    Xtr = np.hstack([a for a, _ in parts])
                    Xte = np.hstack([b for _, b in parts])
                    p = fit_mlp(Xtr, y).predict(Xte)[:, 0]
                p = np.clip(p, 1, 5)
                r = np.array(dte[t + "_raters"].tolist(), float)
                rows.append({"fold": k, "model": name, "trait": t, "qwk": mean_qwk(p, r)})
                if "--save-preds" in sys.argv:
                    preds.append(pd.DataFrame({"id": dte.id.to_numpy(), "prompt_id": dte.prompt_id.to_numpy(),
                                               "fold": k, "trait": t, "pred": p}))
            print(f"  {name}: " + ", ".join(f"{x['qwk']:.3f}" for x in rows[-2:]), flush=True)
    if preds:
        pd.concat(preds).to_pickle("runs/prompt_cv_preds.pkl")
        return
    R = pd.DataFrame(rows)
    Path("runs").mkdir(exist_ok=True)
    R.to_csv("runs/prompt_cv.csv", index=False)
    summ = R.groupby(["model", "trait"]).qwk.agg(["mean", "std"]).unstack("trait").round(3)
    print(summ.reindex(list(CONFIGS)))


if __name__ == "__main__":
    main()
