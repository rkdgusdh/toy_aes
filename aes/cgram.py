"""대조 n-gram 맞춤법 특징: 음절 3-gram(공백은 ▁로 남김)과 어절이 못 쓴 글(어법 3점 이하)에서
잘 쓴 글(4.5점 이상)보다 얼마나 더 흔한지 log 비를 구해, 글에서 가장 강한 증거 몇 개를 모은다.
aes/spgram.py의 대조 띄어쓰기 모델을 맞춤법(떄문, 됬다 같은 음절 조합)과 어절로 넓힌 것.
train은 5겹 교차 적합.

    python -m aes.cgram    # cache/cg_feats_<split>.pkl
"""
from collections import Counter

import numpy as np
import pandas as pd

UNITS = {"c3": lambda t: [t[i:i + 3] for i in range(len(t) - 2)],
         "w": lambda t: t.split()}


def prep(t):
    return " ".join(t.split()).replace(" ", "▁")


def units(name, text):
    t = prep(text)
    return UNITS[name](t.replace("▁", " ") if name == "w" else t)


def tables(texts_good, texts_bad, name):
    g, b = Counter(), Counter()
    for t in texts_good:
        g.update(set(units(name, t)))  # 글 단위 출현 (한 글이 반복해도 1번)
    for t in texts_bad:
        b.update(set(units(name, t)))
    return g, b, len(texts_good), len(texts_bad)


def feats(text, name, tab):
    g, b, ng, nb = tab
    s = []
    for u in set(units(name, text)):
        cg, cb = g.get(u, 0), b.get(u, 0)
        if cg + cb >= 3:
            s.append(np.log((cb + 0.5) / (nb + 1)) - np.log((cg + 0.5) / (ng + 1)))
    s = np.sort(np.array(s or [0.0]))
    return {f"cg{name}_top5": s[-5:].mean(), f"cg{name}_top20": s[-20:].mean(), f"cg{name}_mean": s.mean(),
            f"cg{name}_n1": (s > 1).sum(), f"cg{name}_n2": (s > 2).sum(), f"cg{name}_bot5": s[:5].mean()}


def main(good_min=4.5, bad_max=3.0, K=5):
    splits = ["train", "val", "test"]
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in splits}
    tr = dfs["train"]
    fold = np.random.default_rng(0).integers(0, K, len(tr))
    good = (tr.expression_2 >= good_min).to_numpy()
    bad = (tr.expression_2 <= bad_max).to_numpy()
    out = {s: [dict() for _ in range(len(dfs[s]))] for s in splits}
    for name in UNITS:
        for k in range(K):
            tab = tables(tr.text[good & (fold != k)], tr.text[bad & (fold != k)], name)
            for i in np.where(fold == k)[0]:
                out["train"][i].update(feats(tr.text[i], name, tab))
        tab = tables(tr.text[good], tr.text[bad], name)
        for s in ["val", "test"]:
            for i, t in enumerate(dfs[s].text):
                out[s][i].update(feats(t, name, tab))
    for s in splits:
        F = pd.DataFrame(out[s])
        F.insert(0, "id", dfs[s].id)
        F.to_pickle(f"cache/cg_feats_{s}.pkl")
        if s != "test":
            print(s, F.drop(columns="id").corrwith(dfs[s].expression_2).round(3).to_dict(), flush=True)


if __name__ == "__main__":
    main()
