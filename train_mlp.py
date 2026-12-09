"""손 특징(+ 선택적으로 문자 n-gram TF-IDF의 SVD 축약)을 NumPy MLP로 학습한다.

    python train_mlp.py --input feats            # 손 특징만
    python train_mlp.py --input feats+tfidf      # 손 특징 + TF-IDF 300차원
    python train_mlp.py --input feats+lm+tfidf   # + 언어 모델 놀람 특징 (python -m aes.lm 먼저)
    python train_mlp.py --input feats --separate # 특성마다 따로 학습 (기본은 두 특성을 함께)

train으로 학습하고 val qwk로 조기 종료한다. 시드 여러 개의 예측을 평균한다.
예측은 runs/mlp_<이름>_<분할>.csv 로 저장한다.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from aes import features
from aes.nn import MLP, MSELoss, Adam
from evaluate import TRAITS, score, score_subsets, table


def build_inputs(kind, dfs, feats):
    mats = {s: [] for s in dfs}
    blocks = []
    if "feats" in kind:
        blocks.append(feats)
    if "lm" in kind:
        blocks.append({s: pd.read_pickle(f"cache/lm_feats_{s}.pkl") for s in dfs})
    if "bi" in kind:
        blocks.append({s: pd.read_pickle(f"cache/lm_bi_feats_{s}.pkl") for s in dfs})
    if "rev" in kind:
        blocks.append({s: pd.read_pickle(f"cache/lm_rev_feats_{s}.pkl") for s in dfs})
    if "w2v" in kind:
        blocks.append({s: pd.read_pickle(f"cache/w2v_feats_{s}.pkl") for s in dfs})
    for block in blocks:
        cols = [c for c in block["train"].columns if c != "id"]
        F = {s: block[s].set_index("id").loc[dfs[s].id, cols].to_numpy(float) for s in dfs}
        med = np.nanmedian(F["train"], axis=0)
        for s in F:
            F[s] = np.where(np.isnan(F[s]), med, F[s])
        sc = StandardScaler().fit(F["train"])
        for s in dfs:
            mats[s].append(np.clip(sc.transform(F[s]), -6, 6))
    if "tfidf" in kind:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=5, sublinear_tf=True, max_features=200_000)
        X = vec.fit_transform(dfs["train"].text)
        svd = TruncatedSVD(300, random_state=0).fit(X)
        Z = {s: svd.transform(vec.transform(dfs[s].text)) for s in dfs}
        sc = StandardScaler().fit(Z["train"])
        for s in dfs:
            mats[s].append(sc.transform(Z[s]))
    return {s: np.hstack(m) for s, m in mats.items()}


def val_qwk(gold, pred, traits):
    p = pd.DataFrame({"id": gold.id, **{t: pred[:, i] for i, t in enumerate(traits)}})
    res = score(gold, p)
    return np.mean([res[t]["qwk"] for t in traits])


def fit(X, Y, Xv, gold_v, traits, args, seed):
    model = MLP(X.shape[1], args.hidden, len(traits), args.dropout, seed, out_bias=Y.mean(0))
    loss, opt = MSELoss(), Adam(args.lr, weight_decay=args.wd)
    rng = np.random.default_rng(seed)
    best, best_ep, best_params, history = -1, 0, None, []
    for ep in range(args.epochs):
        idx = rng.permutation(len(X))
        tot = 0
        for i in range(0, len(X), args.batch):
            b = idx[i:i + args.batch]
            out = model.predict(X[b], train=True)
            tot += loss.forward(out, Y[b]) * len(b)
            model.backward(loss.backward())
            opt.update(model.params, model.grads)
        q = val_qwk(gold_v, model.predict(Xv), traits)
        history.append((ep, tot / len(X), q))
        if q > best:
            best, best_ep, best_params = q, ep, [p.copy() for p in model.params]
        elif ep - best_ep >= args.patience:
            break
    for p, bp in zip(model.params, best_params):
        p[...] = bp
    return model, best, best_ep, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="feats", choices=["feats", "tfidf", "feats+tfidf", "lm", "feats+lm", "feats+lm+tfidf", "w2v", "feats+lm+w2v+tfidf", "feats+lm+w2v", "feats+lm+rev+w2v+tfidf", "feats+lm+rev+w2v", "feats+rev+w2v+tfidf", "feats+lm+rev+bi+w2v+tfidf", "feats+lm+rev+bi+w2v", "feats+lm+bi+w2v+tfidf"])
    ap.add_argument("--separate", action="store_true")
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    args = ap.parse_args()

    splits = ["train", "val", "test"]
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in splits}
    feats = {s: features.load(s) for s in splits}
    X = build_inputs(args.input, dfs, feats)
    name = f"mlp_{args.input}" + ("_sep" if args.separate else "")
    groups = [[t] for t in TRAITS] if args.separate else [TRAITS]

    preds = {s: np.zeros((len(dfs[s]), len(TRAITS))) for s in splits}
    for traits in groups:
        cols = [TRAITS.index(t) for t in traits]
        Y = dfs["train"][traits].to_numpy(float)
        for seed in range(args.seeds):
            model, best, ep, _ = fit(X["train"], Y, X["val"], dfs["val"], traits, args, seed)
            print(f"{'+'.join(traits)} seed {seed}: best val qwk {best:.3f} @ epoch {ep}")
            for s in splits:
                preds[s][:, cols] += model.predict(X[s]) / args.seeds

    args.out.mkdir(exist_ok=True)
    for s in splits:
        p = pd.DataFrame({"id": dfs[s].id, **{t: np.clip(preds[s][:, i], 1, 5) for i, t in enumerate(TRAITS)}})
        p.to_csv(args.out / f"{name}_{s}.csv", index=False)
    # 모델 선택 단계이므로 val만 출력한다 (test는 최종 모델을 정한 뒤 evaluate.py로 한 번만)
    val_pred = pd.read_csv(args.out / f"{name}_val.csv")
    print(table({name: score_subsets(dfs["val"], val_pred)}))


if __name__ == "__main__":
    main()
