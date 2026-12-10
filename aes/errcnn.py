"""오류 위치 탐지 모델 (다중 인스턴스 학습, NumPy).

글자 하나하나에 대해 앞뒤 3글자(임베딩)와 그 글자들 앞의 띄어쓰기 여부를 보고 "여기가 오류일 확률" p_i를 낸다
(1차원 합성곱 = 창 7글자를 펼친 입력 → 은닉 64 ReLU → 시그모이드). 글의 점수는 오류 개수 S = Σ p_i 로 예측한다:
    score = c0 + c1 · log(1 + S) + c2 · log(글자 수)
정답은 글 점수뿐이고 오류 위치 정답은 없다. 채점자가 "오류를 세서" 점수를 준다는 관찰(채점자 일치 91%)을 모델 구조에 넣은 것.
Ridge 오류 주머니는 Kiwi가 고친 틈만 볼 수 있지만, 이 모델은 어느 글자 문맥이 오류인지 점수에서 직접 배운다.

    python -m aes.errcnn_ch && python -m aes.errcnn oof 6 --ch          # cache/ecnnch_feats_<split>.pkl (seen용, 1시드)
    python -m aes.errcnn oofgroup 6 2 --ch                              # cache/ecnnch_s2_feats_<split>.pkl (2시드, 지시문 단위 교차 예측 포함)
    python -m aes.errcnn probe 6 --ch                                   # 한 번 학습해 val 상관만
"""
import sys

import numpy as np
import pandas as pd

from .features import spacing_pattern

W = int(__import__("os").environ.get("ECNN_W", 3))  # 앞뒤 창
E = 24         # 글자 임베딩
H = int(__import__("os").environ.get("ECNN_H", 64))  # 은닉


def encode(texts, vocab, extra=None):
    """글자 id와 글자별 채널 (원문 띄어쓰기 + 보조 채널 aes/errcnn_ch.py가 있으면 그것까지)."""
    out = []
    for k, t in enumerate(texts):
        c, b = spacing_pattern(t)
        ch = np.array(b, np.float32)[:, None]
        if extra is not None:
            ch = np.column_stack([ch, extra[k]])
        out.append((np.array([vocab.get(x, 1) for x in c], np.int32), ch.astype(np.float32)))
    return out


def build_vocab(texts, min_count=5):
    from collections import Counter
    cnt = Counter(ch for t in texts for ch in t if not ch.isspace())
    vocab = {"<pad>": 0, "<unk>": 1}
    for ch, n in cnt.items():
        if n >= min_count:
            vocab[ch] = len(vocab)
    return vocab


class ErrCNN:
    def __init__(self, V, seed=0, C=1):
        rng = np.random.default_rng(seed)
        self.C = C
        D = (2 * W + 1) * (E + C)
        self.p = {"emb": (rng.standard_normal((V, E)) * 0.1).astype(np.float32),
                  "W1": (rng.standard_normal((D, H)) * np.sqrt(2 / D)).astype(np.float32),
                  "b1": np.zeros(H, np.float32),
                  "w2": (rng.standard_normal(H) * 0.05).astype(np.float32),
                  "b2": np.array([-3.0], np.float32),   # 처음엔 오류 확률을 낮게
                  "c": np.array([4.0, -0.5, 0.0], np.float32)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def batch(self, docs):
        # 글들을 이어 붙이고 앞뒤를 pad로 채운 뒤 창 인덱스를 만든다
        ids, sp, seg, n = [], [], [], []
        for k, (c, b) in enumerate(docs):
            ids += [np.zeros(W, np.int32), c, np.zeros(W, np.int32)]
            z = np.zeros((W, b.shape[1]), np.float32)
            sp += [z, b, z]
            seg.append(np.full(len(c), k))
            n.append(len(c))
        ids, sp = np.concatenate(ids), np.concatenate(sp)
        starts = np.cumsum([0] + [len(c) + 2 * W for c, _ in docs])[:-1]
        centre = np.concatenate([s + W + np.arange(len(c)) for s, (c, _) in zip(starts, docs)])
        win = centre[:, None] + np.arange(-W, W + 1)[None, :]
        return ids[win], sp[win], np.concatenate(seg), np.array(n, np.float32)

    def forward(self, docs):
        I, S, seg, n = self.batch(docs)
        P = self.p
        X = np.concatenate([P["emb"][I], S], axis=2).reshape(len(I), -1)
        h = X @ P["W1"] + P["b1"]
        a = np.maximum(h, 0)
        z = a @ P["w2"] + P["b2"][0]
        pr = 1 / (1 + np.exp(-z))
        Ssum = np.bincount(seg, weights=pr, minlength=len(docs))
        f = np.stack([np.ones(len(docs)), np.log1p(Ssum), np.log(np.maximum(n, 1))], 1).astype(np.float32)
        pred = f @ P["c"]
        self.cache = (I, X, h, a, pr, seg, Ssum, f)
        return pred, pr, seg

    def backward(self, dpred):
        I, X, h, a, pr, seg, Ssum, f = self.cache
        P = self.p
        G = {"c": f.T @ dpred}
        dS = dpred * P["c"][1] / (1 + Ssum)
        dz = (dS[seg] * pr * (1 - pr)).astype(np.float32)
        G["w2"] = a.T @ dz
        G["b2"] = np.array([dz.sum()], np.float32)
        dh = np.outer(dz, P["w2"]) * (h > 0)
        G["W1"] = X.T @ dh
        G["b1"] = dh.sum(0)
        dX = (dh @ P["W1"].T).reshape(len(I), 2 * W + 1, E + self.C)[:, :, :E]
        g = np.zeros_like(P["emb"])
        np.add.at(g, I.ravel(), dX.reshape(-1, E))
        G["emb"] = g
        return G

    def step(self, G, lr=1e-3, wd=1e-5):
        self.t += 1
        for k in self.p:
            g = G[k] + (wd * self.p[k] if k in ("W1", "emb") else 0)
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            self.p[k] -= lr * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)

    def predict(self, docs, bs=64):
        out = []
        for i in range(0, len(docs), bs):
            out.append(self.forward(docs[i:i + bs])[0])
        return np.concatenate(out)


def train(docs, y, epochs=4, seed=0, val=None, bs=32, lr=2e-3):
    m = ErrCNN(V, seed, C=docs[0][1].shape[1])
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        idx = rng.permutation(len(docs))
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            pred, _, _ = m.forward([docs[j] for j in b])
            m.step(m.backward((2 * (pred - y[b]) / len(b)).astype(np.float32)), lr=lr)
        if val is not None:
            pv = m.predict(val[0])
            print(f"  epoch {ep}: val 상관 {np.corrcoef(pv, val[1])[0, 1]:.4f}", flush=True)
    return m


V = None

if __name__ == "__main__":
    from sklearn.model_selection import KFold
    splits = ["train", "val", "test"]
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in splits}
    vocab = build_vocab(dfs["train"].text)
    V = len(vocab)
    use_ch = "--ch" in sys.argv or "--ch2" in sys.argv
    use_ch2 = "--ch2" in sys.argv   # 보조 채널 2(aes/errcnn_ch2.py)까지
    sys.argv = [a for a in sys.argv if a not in ("--ch", "--ch2")]
    ext = {s: pd.read_pickle(f"cache/ecnn_ch_{s}.pkl") if use_ch else None for s in splits}
    if use_ch2:
        ext = {s: [np.column_stack([a, b]) for a, b in zip(ext[s], pd.read_pickle(f"cache/ecnn_ch2_{s}.pkl"))]
               for s in splits}
    docs = {s: encode(dfs[s].text, vocab, ext[s]) for s in splits}
    y = dfs["train"].expression_2.to_numpy(np.float32)
    yv = dfs["val"].expression_2.to_numpy()
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if len(sys.argv) > 1 and sys.argv[1] == "probe":   # 한 번 학습해서 val 상관만 확인
        train(docs["train"], y, epochs=epochs, val=(docs["val"], yv))
        sys.exit()
    # --seeds N: 시드 N개 평균. group: 지시문 단위 5겹 교차 예측도 만든다 (처음 보는 지시문 모델용, 열 이름 끝 g)
    from sklearn.model_selection import GroupKFold
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    out = {s: pd.DataFrame({"id": dfs[s].id}) for s in splits}
    kinds = [("ecnn", KFold(5, shuffle=True, random_state=0).split(y))]
    if "group" in sys.argv[1]:
        kinds.append(("ecnng", GroupKFold(5).split(y, groups=dfs["train"].prompt_id)))
    for col, folds in kinds:
        oof = np.zeros(len(y))
        for k, (a, b) in enumerate(folds):
            for sd in range(seeds):
                m = train([docs["train"][i] for i in a], y[a], epochs=epochs, seed=10 * sd + k)
                oof[b] += m.predict([docs["train"][i] for i in b]) / seeds
            print(f"{col} fold {k} 교차 예측 상관 {np.corrcoef(oof[b], y[b])[0, 1]:.4f}", flush=True)
        out["train"][col] = oof
    for s in ["val", "test"]:
        out[s]["ecnn"] = 0.0
    for sd in range(seeds):
        m = train(docs["train"], y, epochs=epochs, seed=100 + sd)
        for s in ["val", "test"]:
            out[s]["ecnn"] += m.predict(docs[s]) / seeds
    for s in ["val", "test"]:
        if "ecnng" in out["train"]:
            out[s]["ecnng"] = out[s]["ecnn"]
    print("val 상관", round(np.corrcoef(out["val"].ecnn, yv)[0, 1], 4))
    tag = "ecnnch2" if use_ch2 else "ecnnch" if use_ch else "ecnn"
    for s in splits:
        suffix = "_s%d" % seeds if seeds > 1 else ""
        out[s].rename(columns={"ecnn": tag, "ecnng": tag + "g"}).to_pickle(f"cache/{tag}{suffix}_feats_{s}.pkl")
