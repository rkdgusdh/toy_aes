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
from aes.nn import MLP, MSELoss, Adam, SoftmaxCE, OrdinalBCE, MSERank, softmax
from evaluate import TRAITS, score, score_subsets, table


def build_inputs(kind, dfs, feats):
    mats = {s: [] for s in dfs}
    blocks = []
    if "feats" in kind:
        blocks.append(feats)
    if "lm" in kind:
        blocks.append({s: pd.read_pickle(f"cache/lm_feats_{s}.pkl") for s in dfs})
    if "stackg" in kind:  # 지시문 단위 교차 예측 (처음 보는 지시문용)
        blocks.append({s: pd.read_pickle(f"cache/stack_feats_{s}.pkl").filter(regex="^(id|stg_)") for s in dfs})
    elif "stack" in kind:  # 글 단위 교차 예측
        blocks.append({s: pd.read_pickle(f"cache/stack_feats_{s}.pkl").filter(regex="^(id|st_)") for s in dfs})
    # 오류 주머니 스태킹: err(Kiwi), berr(Kiwi+양방향 LM), tberr(+맞춤법 오타 교정). 끝에 g가 붙으면 지시문 단위 교차 예측
    for key in ["sctberrg", "sctberr", "ctberrg", "ctberr", "cberrg", "cberr", "tberrg", "tberr", "berrg", "berr", "errg", "err"]:
        if key in kind.split("+"):
            pre = key.rstrip("g") if key.endswith("g") else key
            col = f"{pre}g_" if key.endswith("g") else f"{pre}_"
            blocks.append({s: pd.read_pickle(f"cache/err_feats_{s}.pkl").filter(regex=f"^(id|err_n|{col})") for s in dfs})
    if "oovg" in kind.split("+"):
        blocks.append({s: pd.read_pickle(f"cache/oov_feats_{s}.pkl").filter(regex="^(id|oov_n|oovg_)") for s in dfs})
    elif "oov" in kind.split("+"):
        blocks.append({s: pd.read_pickle(f"cache/oov_feats_{s}.pkl").filter(regex="^(id|oov_n|oov_)") for s in dfs})
    if "c2" in kind.split("+"):
        blocks.append({s: pd.read_pickle(f"cache/c2_feats_{s}.pkl") for s in dfs})
    elif "kws" in kind.split("+"):
        blocks.append({s: pd.read_pickle(f"cache/c2_feats_{s}.pkl").filter(regex="^(id|kwsem_)") for s in dfs})
    if "emlpg" in kind.split("+"):  # 오류 주머니 NumPy MLP 스태킹 (지시문 단위 교차 예측)
        blocks.append({s: pd.read_pickle(f"cache/emlp_feats_{s}.pkl").filter(regex="^(id|emlpg_)") for s in dfs})
    elif "emlp" in kind.split("+"):
        blocks.append({s: pd.read_pickle(f"cache/emlp_feats_{s}.pkl").filter(regex="^(id|emlp_)") for s in dfs})
    if "spg" in kind.split("+"):  # n-gram 띄어쓰기 모델 특징
        blocks.append({s: pd.read_pickle(f"cache/spg_feats_{s}.pkl") for s in dfs})
    if "ecnn2g" in kind.split("+"):  # 오류 위치 CNN, 시드 2개 평균, 지시문 단위 교차 예측 (처음 보는 지시문용)
        blocks.append({s: pd.read_pickle(f"cache/ecnnch_s2_feats_{s}.pkl")[["id", "ecnnchg"]] for s in dfs})
    elif "ecnn2" in kind.split("+"):  # 오류 위치 CNN, 시드 2개 평균
        blocks.append({s: pd.read_pickle(f"cache/ecnnch_s2_feats_{s}.pkl")[["id", "ecnnch"]] for s in dfs})
    if "ecnnch" in kind.split("+"):  # 오류 위치 탐지 NumPy CNN (보조 채널) 교차 예측
        blocks.append({s: pd.read_pickle(f"cache/ecnnch_feats_{s}.pkl") for s in dfs})
    if "cg" in kind.split("+"):  # 대조 n-gram 맞춤법 특징 (음절 3-gram, 어절)
        blocks.append({s: pd.read_pickle(f"cache/cg_feats_{s}.pkl") for s in dfs})
    if "posg" in kind.split("+"):  # 품사 n-gram 주머니, 지시문 단위 교차 예측
        blocks.append({s: pd.read_pickle(f"cache/pos_feats_{s}.pkl").filter(regex="^(id|posg_)") for s in dfs})
    elif "pos" in kind.split("+"):  # 품사 n-gram 주머니 (지시문 무관 특징)
        blocks.append({s: pd.read_pickle(f"cache/pos_feats_{s}.pkl").filter(regex="^(id|pos_)") for s in dfs})
    if "hsg" in kind.split("+"):  # hunspell-ko 틀린 어절 수 + 주머니 (지시문 단위 교차 예측)
        blocks.append({s: pd.read_pickle(f"cache/hs_feats_{s}.pkl").drop(columns=["hsb_expression_2", "hsb_content_2"]) for s in dfs})
    elif "hs" in kind.split("+"):  # hunspell-ko 틀린 어절 수 + 주머니 (글 단위 교차 예측)
        blocks.append({s: pd.read_pickle(f"cache/hs_feats_{s}.pkl").drop(columns=["hsbg_expression_2", "hsbg_content_2"]) for s in dfs})
    if "ged" in kind.split("+"):  # 합성 오류 주입으로 학습한 오류 탐지기의 탐지 수 (aes/synged.py)
        blocks.append({s: pd.read_pickle(f"cache/ged_feats_{s}.pkl") for s in dfs})
    if "sent" in kind.split("+"):
        blocks.append({s: pd.read_pickle(f"cache/sent_feats_{s}.pkl") for s in dfs})
    if "meta" in kind.split("+"):
        blocks.append({s: pd.read_pickle(f"cache/meta_feats_{s}.pkl") for s in dfs})
    if "rel" in kind:
        blocks.append({s: pd.read_pickle(f"cache/rel_feats_{s}.pkl") for s in dfs})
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


CLASSES = np.arange(1, 6)


def soft_labels(df, t):
    """채점자 점수 분포 (N, 5)."""
    r = np.array(df[t + "_raters"].tolist(), int)
    Y = np.zeros((len(df), 5))
    for j in range(r.shape[1]):
        Y[np.arange(len(df)), r[:, j] - 1] += 1 / r.shape[1]
    return Y


def ord_labels(df, t):
    """P(score > k), k=1..4 (N, 4). 채점자 점수 분포에서."""
    return soft_labels(df, t)[:, ::-1].cumsum(1)[:, ::-1][:, 1:]


def to_score(model, X, ce):
    out = model.predict(X)
    if ce == "ord":
        return 1 + (1 / (1 + np.exp(-np.clip(out, -30, 30)))).sum(1, keepdims=True)
    return softmax(out) @ CLASSES[:, None] if ce else out


def val_qwk(gold, pred, traits):
    p = pd.DataFrame({"id": gold.id, **{t: pred[:, i] for i, t in enumerate(traits)}})
    res = score(gold, p)
    return np.mean([res[t]["qwk"] for t in traits])


def fit(X, Y, Xv, gold_v, traits, args, seed):
    ce = {"ce": True, "ord": "ord"}.get(args.loss, False)
    if ce == "ord":
        model = MLP(X.shape[1], args.hidden, 4, args.dropout, seed, out_bias=np.log(Y.mean(0) / (1 - Y.mean(0)) + 1e-9))
        loss = OrdinalBCE()
    elif args.loss == "rank":
        model = MLP(X.shape[1], args.hidden, len(traits), args.dropout, seed, out_bias=Y.mean(0))
        loss = MSERank(args.rank_a)
    elif ce:
        model = MLP(X.shape[1], args.hidden, 5, args.dropout, seed, out_bias=np.log(Y.mean(0) + 1e-3))
        loss = SoftmaxCE()
    else:
        model = MLP(X.shape[1], args.hidden, len(traits), args.dropout, seed, out_bias=Y.mean(0))
        loss = MSELoss()
    opt = Adam(args.lr, weight_decay=args.wd)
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
        q = val_qwk(gold_v, to_score(model, Xv, ce), traits)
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
    ap.add_argument("--input", default="feats", help="+로 이은 입력 블록: feats, lm, rev, bi, w2v, tfidf, stack, stackg, err, errg, berr, berrg, oov, oovg, rel, c2, kws, meta, sent, emlp, emlpg, spg, sctberr, cg, ecnnch, ecnn2, ecnn2g")
    ap.add_argument("--separate", action="store_true")
    ap.add_argument("--loss", default="mse", choices=["mse", "ce", "ord", "rank"], help="ce: 채점자 점수 분포를 소프트 라벨로 쓰는 5구간 분류, ord: 순서형 다중 이진, rank: MSE+ListNet")
    ap.add_argument("--rank-a", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--history", type=Path, help="에폭별 (학습 손실, val qwk) 기록을 저장할 CSV (학습 곡선용)")
    args = ap.parse_args()

    splits = ["train", "val", "test"]
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in splits}
    feats = {s: features.load(s) for s in splits}
    X = build_inputs(args.input, dfs, feats)
    name = f"mlp_{args.input}" + ("_sep" if args.separate else "") + ({"ce": "_ce", "ord": "_ord", "rank": "_rank"}.get(args.loss, ""))
    if args.loss in ("ce", "ord"):
        args.separate = True
    groups = [[t] for t in TRAITS] if args.separate else [TRAITS]

    preds = {s: np.zeros((len(dfs[s]), len(TRAITS))) for s in splits}
    hist_rows = []
    for traits in groups:
        cols = [TRAITS.index(t) for t in traits]
        Y = soft_labels(dfs["train"], traits[0]) if args.loss == "ce" else ord_labels(dfs["train"], traits[0]) if args.loss == "ord" else dfs["train"][traits].to_numpy(float)
        for seed in range(args.seeds):
            model, best, ep, hist = fit(X["train"], Y, X["val"], dfs["val"], traits, args, seed)
            hist_rows += [{"trait": "+".join(traits), "seed": seed, "epoch": e, "train_loss": l, "val_qwk": q} for e, l, q in hist]
            print(f"{'+'.join(traits)} seed {seed}: best val qwk {best:.3f} @ epoch {ep}")
            for s in splits:
                preds[s][:, cols] += to_score(model, X[s], {"ce": True, "ord": "ord"}.get(args.loss, False)) / args.seeds

    args.out.mkdir(exist_ok=True)
    if args.history:
        pd.DataFrame(hist_rows).to_csv(args.history, index=False)
    for s in splits:
        p = pd.DataFrame({"id": dfs[s].id, **{t: np.clip(preds[s][:, i], 1, 5) for i, t in enumerate(TRAITS)}})
        p.to_csv(args.out / f"{name}_{s}.csv", index=False)
    # 모델 선택 단계이므로 val만 출력한다 (test는 최종 모델을 정한 뒤 evaluate.py로 한 번만)
    val_pred = pd.read_csv(args.out / f"{name}_val.csv")
    print(table({name: score_subsets(dfs["val"], val_pred)}))


if __name__ == "__main__":
    main()
