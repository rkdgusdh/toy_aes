"""음절 LSTM 언어 모델로 어법 오류 신호 만들기 (5·6장 RNNLM / 퍼플렉서티 응용).

아이디어: 맞춤법·띄어쓰기를 잘 지킨 글(expression_2 >= 4.5)로만 언어 모델을 학습하면,
틀린 곳에서 모델이 "놀란다"(다음 음절의 확률이 낮다). 그 놀람의 양과 위치를 특징으로 쓴다.

학습에 쓴 글은 언어 모델이 외워서 놀람이 작게 나오므로, train은 2겹 교차 적합으로 계산한다
(A 절반으로 학습한 모델이 B 절반을 채점, 반대도). val/test는 두 모델의 평균.

    python -m aes.lm             # cache/lm_feats_<split>.pkl
    python -m aes.lm --reverse   # 역방향, cache/lm_rev_feats_<split>.pkl
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .nn import Adam
from .models import clip_grads
from .rnn import TimeEmbedding, TimeLSTM, TimeDropout
from .tokenize import syllables, SPACE

BOS = "<s>"


class TimeAffine:
    def __init__(self, W, b):
        self.params = [W, b]
        self.grads = [np.zeros_like(W), np.zeros_like(b)]
        self.x = None

    def forward(self, x, train=True):
        N, T, D = x.shape
        W, b = self.params
        self.x = x
        return (x.reshape(N * T, D) @ W + b).reshape(N, T, -1)

    def backward(self, dout):
        N, T, D = self.x.shape
        W, _ = self.params
        dout2 = dout.reshape(N * T, -1)
        self.grads[0][...] = self.x.reshape(N * T, D).T @ dout2
        self.grads[1][...] = dout2.sum(axis=0)
        return (dout2 @ W.T).reshape(N, T, D)


class MaskedSoftmaxCE:
    """시점별 softmax 교차 엔트로피, padding은 제외 (교재 TimeSoftmaxWithLoss의 ignore_label과 같은 역할)."""

    def forward(self, scores, ts, mask):
        s = scores - scores.max(axis=2, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=2, keepdims=True)
        self.cache = (p, ts, mask)
        N, T = ts.shape
        nll = -np.log(p[np.arange(N)[:, None], np.arange(T)[None, :], ts] + 1e-12)
        return float((nll * mask).sum() / mask.sum()), nll, p

    def backward(self):
        p, ts, mask = self.cache
        N, T = ts.shape
        d = p.copy()
        d[np.arange(N)[:, None], np.arange(T)[None, :], ts] -= 1
        return d * (mask / mask.sum())[:, :, None]


class CharLM:
    def __init__(self, V, emb=64, hidden=192, dropout=0.2, seed=0):
        rng = np.random.default_rng(seed)
        r = lambda *s: rng.standard_normal(s).astype(np.float32)
        b = np.zeros(4 * hidden, np.float32)
        b[:hidden] = 1.0
        self.emb = TimeEmbedding(r(V, emb) * 0.1)
        self.d1 = TimeDropout(dropout, rng)
        self.lstm = TimeLSTM(r(emb, 4 * hidden) / np.sqrt(emb), r(hidden, 4 * hidden) / np.sqrt(hidden), b)
        self.d2 = TimeDropout(dropout, rng)
        self.aff = TimeAffine(r(hidden, V) / np.sqrt(hidden), np.zeros(V, np.float32))
        self.layers = [self.emb, self.d1, self.lstm, self.d2, self.aff]
        self.loss = MaskedSoftmaxCE()
        self.params = [p for l in self.layers for p in l.params]
        self.grads = [g for l in self.layers for g in l.grads]

    def forward(self, xs, ts, mask, train=True):
        h = xs
        for l in self.layers:
            h = l.forward(h, train)
        return self.loss.forward(h, ts, mask)

    def backward(self):
        d = self.loss.backward()
        for l in reversed(self.layers):
            d = l.backward(d)


def make_batch(seqs, idx):
    T = max(len(seqs[i]) for i in idx) - 1
    xs = np.zeros((len(idx), T), np.int32)
    ts = np.zeros((len(idx), T), np.int32)
    mask = np.zeros((len(idx), T), np.float32)
    for r, i in enumerate(idx):
        s = seqs[i]
        xs[r, :len(s) - 1] = s[:-1]
        ts[r, :len(s) - 1] = s[1:]
        mask[r, :len(s) - 1] = 1
    return xs, ts, mask


def train_lm(seqs, V, epochs=6, batch=64, lr=3e-3, seed=0, log=lambda m: print(m, flush=True)):
    model = CharLM(V, seed=seed)
    opt = Adam(lr)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        t0 = time.time()
        order = np.argsort([len(s) + rng.random() for s in seqs])
        chunks = [order[i:i + batch] for i in range(0, len(order), batch)]
        rng.shuffle(chunks)
        tot = 0
        for c in chunks:
            xs, ts, mask = make_batch(seqs, c)
            l, _, _ = model.forward(xs, ts, mask, train=True)
            tot += l
            model.backward()
            clip_grads(model.grads, 5.0)
            opt.update(model.params, model.grads)
        if ep >= 3:
            opt.lr /= 2
        log(f"  lm epoch {ep}: loss {tot / len(chunks):.3f} (ppl {np.exp(tot / len(chunks)):.1f}, {time.time() - t0:.0f}s)")
    return model


def surprisal(model, seqs, space_id, batch=32):
    """글마다 시점별 (음절 NLL, 공백이 올 확률, 실제로 공백인가)."""
    out = [None] * len(seqs)
    order = np.argsort([len(s) for s in seqs])
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        xs, ts, mask = make_batch(seqs, idx)
        _, nll, p = model.forward(xs, ts, mask, train=False)
        p_space = p[:, :, space_id].copy()
        del p
        model.loss.cache = None
        for r, j in enumerate(idx):
            n = len(seqs[j]) - 1
            out[j] = (nll[r, :n].copy(), p_space[r, :n], ts[r, :n] == space_id)
    return out


def lm_features(s):
    nll, p_space, is_space = s
    nll = nll[1:] if len(nll) > 1 else nll  # 첫 음절은 문맥이 없어 제외
    p_space, is_space = p_space[1:], is_space[1:]
    return {
        "lm_mean_nll": float(nll.mean()),
        "lm_p90_nll": float(np.percentile(nll, 90)),
        "lm_max_nll": float(nll.max()),
        "lm_n_nll_gt6": int((nll > 6).sum()),
        "lm_n_nll_gt8": int((nll > 8).sum()),
        # 띄어쓰기 전용: 모델이 공백을 강하게 기대했는데 붙였거나, 공백을 거의 기대 안 했는데 띄운 곳
        "lm_missed_space": int(((p_space > 0.7) & ~is_space).sum()),
        "lm_extra_space": int(((p_space < 0.05) & is_space).sum()),
        "lm_space_nll": float(-np.mean(np.where(is_space, np.log(p_space + 1e-9), np.log(1 - p_space + 1e-9)))),
    }


def main(cache=Path("cache"), threshold=4.5, epochs=6, reverse=False):
    """reverse=True면 글을 뒤집어(오른쪽 -> 왼쪽) 학습한다 (7장의 입력 반전).
    뒤 문맥을 보고 놀라는 역방향 모델은 "고발 할"처럼 뒤 음절을 봐야 드러나는 오류를 잡는다."""
    tag = "lm_rev" if reverse else "lm"
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val", "test"]}
    toks = {s: [[BOS] + (syllables(t)[::-1] if reverse else syllables(t)) for t in dfs[s].text] for s in dfs}
    from collections import Counter
    cnt = Counter(t for s in toks["train"] for t in s)
    itos = ["<pad>", "<unk>"] + sorted(w for w, c in cnt.items() if c >= 3)
    vocab = {w: i for i, w in enumerate(itos)}
    seqs = {s: [np.array([vocab.get(t, 1) for t in x[:400]], np.int32) for x in toks[s]] for s in toks}
    space_id = vocab[SPACE]
    good = dfs["train"].expression_2.to_numpy() >= threshold
    rng = np.random.default_rng(0)
    fold = rng.integers(0, 2, len(seqs["train"]))
    print(f"vocab {len(vocab)}, 학습용 글 {good.sum()} (expression_2 >= {threshold})")

    feats = {s: [None] * len(seqs[s]) for s in seqs}
    acc = {s: [] for s in ["val", "test"]}
    for k in range(2):
        tr = [seqs["train"][i] for i in np.where(good & (fold != k))[0]]
        print(f"fold {k}: LM 학습 {len(tr)}편")
        mpath = cache / f"{tag}_fold{k}.npz"
        model = CharLM(len(vocab), seed=k)
        if mpath.exists():
            for p, (_, v) in zip(model.params, sorted(np.load(mpath).items(), key=lambda kv: int(kv[0].split("_")[1]))):
                p[...] = v
        else:
            model = train_lm(tr, len(vocab), epochs=epochs, seed=k)
            np.savez(mpath, *model.params)
        print(f"fold {k}: 채점 중", flush=True)
        target = np.where(fold == k)[0]
        sur = surprisal(model, [seqs["train"][i] for i in target], space_id)
        for i, s in zip(target, sur):
            feats["train"][i] = lm_features(s)
        for s in acc:
            acc[s].append([lm_features(x) for x in surprisal(model, seqs[s], space_id)])
    for s in acc:
        feats[s] = [{k: (a[k] + b[k]) / 2 for k in a} for a, b in zip(*acc[s])]
    for s in feats:
        F = pd.DataFrame(feats[s])
        if reverse:
            F.columns = [c.replace("lm_", "lmr_") for c in F.columns]
        F.insert(0, "id", dfs[s].id.values)
        F.to_pickle(cache / f"{tag}_feats_{s}.pkl")
        if s == "val":
            for c in F.columns[1:]:
                print(f"  {c:18s} corr expr {np.corrcoef(F[c], dfs[s].expression_2)[0, 1]:+.3f}")


if __name__ == "__main__":
    import sys
    main(reverse="--reverse" in sys.argv)
