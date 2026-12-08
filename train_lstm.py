"""음절(또는 형태소) LSTM + 어텐션 풀링 회귀 모델 학습.

    python train_lstm.py                          # 음절, 어텐션 풀링
    python train_lstm.py --pool mean              # 평균 풀링 (어텐션 효과 비교)
    python train_lstm.py --token morpheme         # 형태소 단위
    python train_lstm.py --extra feats+tfidf      # 손 특징 + TF-IDF를 헤드에 이어 붙인 결합 모델
    python train_lstm.py --emb-init runs/w2v_syllable.npz   # word2vec 사전학습 임베딩

train으로 학습, val qwk로 조기 종료. 예측은 runs/<이름>_<분할>.csv, 모델은 runs/<이름>.npz.
"""
import argparse
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from aes import features
from aes.models import LSTMRegressor, clip_grads
from aes.nn import MSELoss, Adam
from aes.tokenize import TOKENIZERS
from evaluate import TRAITS, score, score_subsets, table

PAD, UNK = "<pad>", "<unk>"


def build_vocab(seqs, min_count=2):
    cnt = Counter(t for s in seqs for t in s)
    itos = [PAD, UNK] + sorted(w for w, c in cnt.items() if c >= min_count)
    return {w: i for i, w in enumerate(itos)}


def encode(seqs, vocab, max_len):
    return [np.array([vocab.get(t, 1) for t in s[:max_len]], dtype=np.int32) for s in seqs]


def batches(ids, order, batch):
    """길이가 비슷한 글끼리 묶어 padding을 줄인다."""
    for i in range(0, len(order), batch):
        b = order[i:i + batch]
        T = max(len(ids[j]) for j in b)
        xs = np.zeros((len(b), T), np.int32)
        mask = np.zeros((len(b), T), bool)
        for r, j in enumerate(b):
            xs[r, :len(ids[j])] = ids[j]
            mask[r, :len(ids[j])] = True
        yield b, xs, mask


def bucket_order(ids, batch, rng):
    """길이순 정렬 후 배치 단위로 섞기."""
    lens = np.array([len(x) for x in ids]) + rng.random(len(ids))  # 같은 길이 안에서도 무작위
    order = np.argsort(lens)
    chunks = [order[i:i + batch] for i in range(0, len(order), batch)]
    rng.shuffle(chunks)
    return np.concatenate(chunks)


def predict(model, ids, extra, batch=256):
    order = np.argsort([len(x) for x in ids])
    out = np.zeros((len(ids), model.fc2.params[1].shape[0]))
    for b, xs, mask in batches(ids, order, batch):
        out[b] = model.predict(xs, mask, None if extra is None else extra[b])
    return out


def mean_qwk(gold, pred):
    p = pd.DataFrame({"id": gold.id, **{t: pred[:, i] for i, t in enumerate(TRAITS)}})
    res = score(gold, p)
    return [res[t]["qwk"] for t in TRAITS]


def load_tokens(split, df, token):
    path = Path("cache") / f"tok_{token}_{split}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    toks = [TOKENIZERS[token](t) for t in df.text]
    path.parent.mkdir(exist_ok=True)
    pickle.dump(toks, open(path, "wb"))
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", default="syllable", choices=list(TOKENIZERS))
    ap.add_argument("--pool", default="attn", choices=["attn", "mean"])
    ap.add_argument("--extra", default="none", choices=["none", "feats", "feats+tfidf", "feats+lm+tfidf"])
    ap.add_argument("--emb-init", type=Path)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--mlp", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="train 일부만 사용 (시간 측정용)")
    ap.add_argument("--name")
    ap.add_argument("--out", type=Path, default=Path("runs"))
    args = ap.parse_args()

    splits = ["train", "val", "test"]
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in splits}
    toks = {s: load_tokens(s, dfs[s], args.token) for s in splits}
    vocab = build_vocab(toks["train"])
    ids = {s: encode(toks[s], vocab, args.max_len) for s in splits}
    print(f"vocab {len(vocab)}, train {len(ids['train'])}")

    extra = {s: None for s in splits}
    if args.extra != "none":
        from train_mlp import build_inputs
        feats = {s: features.load(s) for s in splits}
        extra = build_inputs(args.extra, dfs, feats)

    emb_init = None
    if args.emb_init:
        z = np.load(args.emb_init, allow_pickle=True)
        w2v_vocab = {w: i for i, w in enumerate(z["words"])}
        rng0 = np.random.default_rng(1)
        emb_init = rng0.standard_normal((len(vocab), z["W"].shape[1])) * 0.1
        hit = 0
        for w, i in vocab.items():
            if w in w2v_vocab:
                emb_init[i] = z["W"][w2v_vocab[w]]
                hit += 1
        emb_init = emb_init / (emb_init.std() + 1e-8) * 0.1
        args.emb = emb_init.shape[1]
        print(f"word2vec 임베딩 {hit}/{len(vocab)} 개 사용")

    Y = dfs["train"][TRAITS].to_numpy(np.float32)
    tr_idx = np.arange(len(ids["train"]))
    if args.limit:
        tr_idx = np.random.default_rng(0).permutation(tr_idx)[:args.limit]
    model = LSTMRegressor(len(vocab), args.emb, args.hidden, args.mlp, 2, args.pool,
                          0 if extra["train"] is None else extra["train"].shape[1],
                          args.dropout, args.seed, emb_init, Y.mean(0))
    loss, opt = MSELoss(), Adam(args.lr)
    rng = np.random.default_rng(args.seed)
    name = args.name or f"lstm_{args.token}_{args.pool}" + ("" if args.extra == "none" else f"_{args.extra}") \
        + ("_w2v" if args.emb_init else "")
    best, best_ep, best_params, log = -1, 0, None, []
    train_ids = [ids["train"][i] for i in tr_idx]
    train_extra = None if extra["train"] is None else extra["train"][tr_idx]
    Ytr = Y[tr_idx]
    for ep in range(args.epochs):
        t0 = time.time()
        tot, n = 0.0, 0
        for b, xs, mask in batches(train_ids, bucket_order(train_ids, args.batch, rng), args.batch):
            out = model.predict(xs, mask, None if train_extra is None else train_extra[b], train=True)
            tot += loss.forward(out, Ytr[b]) * len(b)
            n += len(b)
            model.backward(loss.backward())
            clip_grads(model.grads, 5.0)
            opt.update(model.params, model.grads)
        qs = mean_qwk(dfs["val"], predict(model, ids["val"], extra["val"]))
        q = float(np.mean(qs))
        log.append({"epoch": ep, "train_mse": tot / n, "val_qwk_expr": qs[0], "val_qwk_cont": qs[1], "sec": time.time() - t0})
        print(f"epoch {ep}: train mse {tot / n:.3f}  val qwk {qs[0]:.3f} / {qs[1]:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if q > best:
            best, best_ep, best_params = q, ep, [p.copy() for p in model.params]
        elif ep - best_ep >= args.patience:
            break
        if ep == 1:  # 두 번째 에폭 뒤 학습률 절반 (6장의 학습률 조정)
            opt.lr /= 2
        elif ep > 1 and ep - best_ep >= 2:
            opt.lr /= 2
    for p, bp in zip(model.params, best_params):
        p[...] = bp

    args.out.mkdir(exist_ok=True)
    for s in splits:
        pr = predict(model, ids[s], extra[s])
        pd.DataFrame({"id": dfs[s].id, **{t: np.clip(pr[:, i], 1, 5) for i, t in enumerate(TRAITS)}}) \
            .to_csv(args.out / f"{name}_{s}.csv", index=False)
    pd.DataFrame(log).to_csv(args.out / f"{name}_log.csv", index=False)
    np.savez(args.out / f"{name}.npz", *model.params)
    pickle.dump({"vocab": vocab, "args": vars(args)}, open(args.out / f"{name}_meta.pkl", "wb"))
    print(table({name: score_subsets(dfs["val"], pd.read_csv(args.out / f"{name}_val.csv"))}))


if __name__ == "__main__":
    main()
