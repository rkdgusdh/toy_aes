"""CBOW + 네거티브 샘플링 (4장 word2vec 속도 개선) 으로 train 글의 토큰 임베딩을 학습한다.

    python -m aes.word2vec --token morpheme     # runs/w2v_morpheme.npz (words, W)

LSTM의 임베딩 초기값으로 쓰고, 무작위 초기화와 비교한다.
"""
import argparse
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .nn import Adam
from .tokenize import TOKENIZERS


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class CBOWNeg:
    """h = 맥락 임베딩 평균, 정답·오답 단어의 출력 임베딩과 내적 -> 시그모이드 교차 엔트로피."""

    def __init__(self, V, D, seed=0):
        rng = np.random.default_rng(seed)
        self.W_in = (rng.standard_normal((V, D)) * 0.01).astype(np.float32)
        self.W_out = np.zeros((V, D), np.float32)
        self.params = [self.W_in, self.W_out]
        self.grads = [np.zeros_like(self.W_in), np.zeros_like(self.W_out)]

    def step(self, contexts, targets, negs):
        """contexts (N, 2w), targets (N,), negs (N, k). 손실을 반환하고 grads를 채운다."""
        N, C = contexts.shape
        h = self.W_in[contexts].mean(axis=1)                      # (N, D)
        words = np.concatenate([targets[:, None], negs], axis=1)  # (N, 1+k)
        labels = np.zeros(words.shape, np.float32)
        labels[:, 0] = 1
        w = self.W_out[words]                                     # (N, 1+k, D)
        s = np.einsum("nd,nkd->nk", h, w)
        p = sigmoid(s)
        loss = -np.mean(np.sum(labels * np.log(p + 1e-7) + (1 - labels) * np.log(1 - p + 1e-7), axis=1))
        ds = (p - labels) / N                                     # (N, 1+k)
        dh = np.einsum("nk,nkd->nd", ds, w)
        dw = ds[:, :, None] * h[:, None, :]
        for g in self.grads:
            g[...] = 0
        np.add.at(self.grads[1], words, dw)
        np.add.at(self.grads[0], contexts, np.repeat(dh[:, None, :] / C, C, axis=1))
        return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", default="morpheme")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--neg", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()

    path = Path("cache") / f"tok_{args.token}_train.pkl"
    if path.exists():
        toks = pickle.load(open(path, "rb"))
    else:
        df = pd.read_json("data/train.jsonl", lines=True)
        toks = [TOKENIZERS[args.token](t) for t in df.text]
    cnt = Counter(t for s in toks for t in s)
    words = sorted(w for w, c in cnt.items() if c >= 2)
    vocab = {w: i for i, w in enumerate(words)}
    corpus = np.concatenate([[vocab[t] for t in s if t in vocab] for s in toks]).astype(np.int32)
    freq = np.array([cnt[w] for w in words], float) ** 0.75   # 0.75 제곱 분포에서 오답 샘플링
    freq /= freq.sum()
    w = args.window
    contexts = np.stack([corpus[i:len(corpus) - 2 * w + i] for i in range(2 * w + 1) if i != w], axis=1)
    targets = corpus[w:len(corpus) - w]
    print(f"vocab {len(vocab)}, corpus {len(corpus):,} tokens")

    model = CBOWNeg(len(vocab), args.dim)
    opt = Adam(1e-3 * 5)
    rng = np.random.default_rng(0)
    for ep in range(args.epochs):
        t0 = time.time()
        idx = rng.permutation(len(targets))
        tot, n = 0, 0
        for i in range(0, len(idx), args.batch):
            b = idx[i:i + args.batch]
            negs = rng.choice(len(vocab), size=(len(b), args.neg), p=freq)
            tot += model.step(contexts[b], targets[b], negs)
            n += 1
            opt.update(model.params, model.grads)
        print(f"epoch {ep}: loss {tot / n:.3f} ({time.time() - t0:.0f}s)", flush=True)

    Path("runs").mkdir(exist_ok=True)
    np.savez(f"runs/w2v_{args.token}.npz", words=np.array(words, dtype=object), W=model.W_in)
    W = model.W_in / (np.linalg.norm(model.W_in, axis=1, keepdims=True) + 1e-8)
    for q in ["인권/NNG", "광합성/NNG", "예/NNG", "때문/NNB", "많/VA"]:
        if q in vocab:
            sims = W @ W[vocab[q]]
            print(q, "->", [words[j] for j in np.argsort(-sims)[1:6]])


if __name__ == "__main__":
    main()
