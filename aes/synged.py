"""합성 오류 주입으로 학습한 글자 단위 오류 탐지기 (NumPy).

근거:
- Kasewa et al. 2018 (EMNLP), "Wronging a Right": 깨끗한 글에 오류를 인공으로 넣어 만든 데이터로 오류 탐지기를 학습하면 탐지가 좋아진다.
- 아랍어 AES (2025, arXiv 2503.17739): 오류를 주입한 합성 글로 채점 모델을 보강.
- konoise (한국어 잡음 생성기): 띄어쓰기 삭제·삽입, 자모 오타, 발음대로 쓰기.

방법:
1. 어법 4.5점 이상 train 글(깨끗한 글)에 한국어 학습자에게 흔한 오류를 넣는다.
   띄어쓰기: 의존 명사·보조 용언 앞 공백 지우기, 무작위 공백 지우기, 조사·어미 앞 공백 넣기, 무작위 공백 넣기.
   맞춤법: 않/안, 되/돼, 때/떄, 째/쨰, 있/잇, 께/꼐, 의/이, 데/대, 왠/웬, 로서/로써 등 헷갈리는 짝 바꾸기, 받침 탈락.
   문장 부호: 마침표 앞 공백, 쉼표 뒤 공백 지우기.
2. 글자마다 "이 글자 앞 띄어쓰기가 틀림", "이 글자 철자가 틀림" 두 라벨을 매기고,
   앞뒤 4글자 임베딩 + 띄어쓰기 여부 → 은닉 128 ReLU → 시그모이드 2개로 학습 (점수는 전혀 안 씀).
3. 모든 글에 돌려 탐지 오류 수·비율을 특징으로 쓴다. train은 2겹 교차 (자기 글로 학습한 탐지기를 쓰지 않도록).

    python -m aes.synged      # cache/ged_feats_<split>.pkl
"""
import numpy as np
import pandas as pd

from .features import spacing_pattern

W, E, H = 4, 32, 128
RNG = np.random.default_rng(0)

DEP = set("수것때등줄데만뿐지바척체듯")   # 의존 명사·보조 용언 첫 글자 (앞을 띄어야 함)
PARTICLE = ["에서", "으로", "에게", "까지", "부터", "처럼", "보다", "은", "는", "이", "가", "을", "를", "에", "의", "도", "로", "와", "과", "만"]
CONF = [("않", "안"), ("안", "않"), ("되", "돼"), ("돼", "되"), ("때", "떄"), ("째", "쨰"), ("있", "잇"), ("께", "꼐"),
        ("의", "이"), ("데", "대"), ("대", "데"), ("왠", "웬"), ("로써", "로서"), ("로서", "로써"), ("든지", "던지"),
        ("던", "든"), ("게", "개"), ("개", "게"), ("에", "애"), ("세계", "세게"), ("예", "에"), ("했", "햇"),
        ("었", "엇"), ("았", "앗"), ("겠", "겟"), ("빼", "뺴"), ("뻐", "뻐"), ("어떻게", "어떡해"), ("몇 일", "몇일"),
        ("며칠", "몇일"), ("할게", "할께"), ("일부러", "일부로"), ("역할", "역활"), ("희한", "희안"), ("금세", "금새"),
        ("왜냐하면", "왜냐면"), ("바라", "바래"), ("낫", "낳"), ("낳", "낫"), ("맞", "맟"), ("같", "갔"), ("갔", "같"),
        ("습니다", "읍니다"), ("므로", "음으로"), ("거예요", "거에요"), ("이에요", "이예요"), ("돼서", "되서"), ("돼야", "되야")]
CONF = [(a, b) for a, b in CONF if a != b]

BASE, JUNG, JONG = 0xAC00, 21 * 28, 28


def drop_batchim(ch):
    o = ord(ch) - BASE
    if 0 <= o < 11172 and o % JONG:
        return chr(BASE + o - o % JONG)
    return None


def corrupt(text, rate=1.0, rng=RNG):
    """(글자열, 앞공백, 라벨[N,2]) 반환. 라벨 0: 이 글자 앞 띄어쓰기 오류, 1: 철자 오류."""
    # 1) 철자 치환 (문자열 단계)
    s = text
    lab_spans = []
    n_sub = rng.poisson(rate * len(text) / 50)
    for _ in range(n_sub):
        a, b = CONF[rng.integers(len(CONF))]
        idx = [i for i in range(len(s)) if s.startswith(a, i)]
        if not idx:
            continue
        i = idx[rng.integers(len(idx))]
        s = s[:i] + b + s[i + len(a):]
        d = len(b) - len(a)
        lab_spans = [(x + d, y + d) if x > i else (x, y) for x, y in lab_spans]
        lab_spans.append((i, i + len(b)))
    chars, before = spacing_pattern(s)
    # 원문 위치 -> 글자 위치
    pos, k = [], -1
    for c in s:
        if not c.isspace():
            k += 1
        pos.append(max(k, 0))
    lab = np.zeros((len(chars), 2), np.float32)
    for x, y in lab_spans:
        for j in range(x, min(y, len(s))):
            if not s[j].isspace():
                lab[pos[j], 1] = 1
    # 받침 탈락
    for _ in range(rng.poisson(rate * len(chars) / 400)):
        j = rng.integers(len(chars))
        d = drop_batchim(chars[j])
        if d:
            chars[j] = d
            lab[j, 1] = 1
    before = list(before)
    n = len(chars)
    # 2) 띄어쓰기
    for j in range(1, n):
        if lab[j, 1]:
            continue
        r = rng.random()
        if before[j]:
            p = 0.25 if chars[j] in DEP else 0.03
            if r < p * rate:
                before[j] = False
                lab[j, 0] = 1
        else:
            word_start = before[j - 1] or j == 1
            tail = "".join(chars[j:j + 2])
            part = any(tail.startswith(pp) for pp in PARTICLE) and not word_start
            p = 0.06 if part else 0.012
            if chars[j] in ".,!?" and r < 0.05 * rate:
                before[j] = True
                lab[j, 0] = 1
            elif chars[j].isalnum() and r < p * rate:
                before[j] = True
                lab[j, 0] = 1
    return chars, before, lab


def windows(cids, spaces):
    """글자 id [n], 앞공백 [n] -> 창 id [n, 2W+1], 창 공백 [n, 2W+2] (마지막은 다음 글자 앞공백)."""
    n = len(cids)
    pad_c = np.concatenate([np.zeros(W, np.int32), cids, np.zeros(W, np.int32)])
    pad_s = np.concatenate([np.zeros(W, np.float32), spaces, np.zeros(W + 1, np.float32)])
    off = np.arange(-W, W + 1)
    C = pad_c[np.arange(n)[:, None] + W + off]
    S = pad_s[np.arange(n)[:, None] + W + np.arange(-W, W + 2)]
    return C, S


class GED:
    def __init__(self, V, seed=0):
        r = np.random.default_rng(seed)
        D = (2 * W + 1) * E + (2 * W + 2)
        self.emb = r.standard_normal((V, E)).astype(np.float32) * 0.1
        self.W1 = (r.standard_normal((D, H)) * np.sqrt(2 / D)).astype(np.float32)
        self.b1 = np.zeros(H, np.float32)
        self.W2 = (r.standard_normal((H, 2)) * 0.05).astype(np.float32)
        self.b2 = np.array([-3.0, -3.0], np.float32)
        self.params = [self.emb, self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, C, S):
        x = np.concatenate([self.emb[C].reshape(len(C), -1), S], 1)
        h = np.maximum(x @ self.W1 + self.b1, 0)
        z = h @ self.W2 + self.b2
        return x, h, 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def step(self, C, S, Y, lr=2e-3, pos_w=3.0):
        x, h, p = self.forward(C, S)
        w = np.where(Y > 0, pos_w, 1.0)
        dz = w * (p - Y) / len(C)
        gW2, gb2 = h.T @ dz, dz.sum(0)
        dh = (dz @ self.W2.T) * (h > 0)
        gW1, gb1 = x.T @ dh, dh.sum(0)
        dx = dh @ self.W1.T
        demb = np.zeros_like(self.emb)
        np.add.at(demb, C.ravel(), dx[:, :(2 * W + 1) * E].reshape(-1, E))
        self.t += 1
        for i, (p_, g) in enumerate(zip(self.params, [demb, gW1, gb1, gW2, gb2])):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            p_ -= lr * mh / (np.sqrt(vh) + 1e-8)
        return float(-np.mean(w * (Y * np.log(p + 1e-9) + (1 - Y) * np.log(1 - p + 1e-9))))


def make_data(texts, vocab, copies=2, seed=0):
    rng = np.random.default_rng(seed)
    Cs, Ss, Ys = [], [], []
    for t in texts:
        for _ in range(copies):
            ch, bf, lab = corrupt(t, rate=rng.uniform(0.3, 2.0), rng=rng)
            cid = np.array([vocab.get(c, 1) for c in ch], np.int32)
            C, S = windows(cid, np.array(bf, np.float32))
            Cs.append(C), Ss.append(S), Ys.append(lab)
    return np.vstack(Cs), np.vstack(Ss), np.vstack(Ys)


def train(texts, vocab, epochs=3, seed=0, bs=1024):
    C, S, Y = make_data(texts, vocab, seed=seed)
    print("  합성 글자", len(C), "띄어쓰기 오류", int(Y[:, 0].sum()), "철자 오류", int(Y[:, 1].sum()), flush=True)
    m = GED(len(vocab), seed)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        idx = rng.permutation(len(C))
        tot = 0
        for i in range(0, len(C), bs):
            b = idx[i:i + bs]
            tot += m.step(C[b], S[b], Y[b]) * len(b)
        print(f"  epoch {ep} loss {tot / len(C):.4f}", flush=True)
    return m


def doc_feats(m, texts, vocab):
    rows = []
    for t in texts:
        ch, bf = spacing_pattern(t)
        cid = np.array([vocab.get(c, 1) for c in ch], np.int32)
        C, S = windows(cid, np.array(bf, np.float32))
        p = m.forward(C, S)[2]
        n = max(len(ch), 1)
        r = []
        for k in range(2):
            s = p[:, k].sum()
            r += [np.log1p(s), 100 * s / n, (p[:, k] > 0.5).sum(), np.sort(p[:, k])[-3:].mean()]
        r += [np.log1p(p.sum()), 100 * p.sum() / n]
        rows.append(r)
    return np.array(rows)


COLS = [f"ged_{k}_{s}" for k in ["sp", "typo"] for s in ["log", "rate", "n50", "top3"]] + ["ged_all_log", "ged_all_rate"]


def main():
    from .errcnn import build_vocab
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val", "test"]}
    tr = dfs["train"]
    vocab = build_vocab(tr.text)
    clean = (tr.expression_2 >= 4.5).to_numpy()
    fold = np.random.default_rng(0).integers(0, 2, len(tr))
    out = {s: np.zeros((len(dfs[s]), len(COLS))) for s in dfs}
    for k in range(2):
        print(f"fold {k}", flush=True)
        m = train(tr.text[clean & (fold != k)].tolist(), vocab, seed=k)
        out["train"][fold == k] = doc_feats(m, tr.text[fold == k].tolist(), vocab)
        for s in ["val", "test"]:
            out[s] += doc_feats(m, dfs[s].text.tolist(), vocab) / 2
    for s in dfs:
        f = pd.DataFrame(out[s], columns=COLS)
        f.insert(0, "id", dfs[s].id.values)
        f.to_pickle(f"cache/ged_feats_{s}.pkl")
    v = pd.read_pickle("cache/ged_feats_val.pkl")
    for c in COLS:
        print(c, "val corr expr", round(np.corrcoef(v[c], dfs["val"].expression_2)[0, 1], 3),
              "train", round(np.corrcoef(out["train"][:, COLS.index(c)], tr.expression_2)[0, 1], 3))


if __name__ == "__main__":
    main()
