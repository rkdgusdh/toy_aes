"""n-gram 띄어쓰기 모델: 잘 쓴 글(expression_2 >= 4.5)에서 "이 음절 문맥에서 띄어 썼나"를 세어 확률로 만든다.

틈 i(c[i-1]과 c[i] 사이)의 문맥을 왼쪽 2음절 + 오른쪽 2음절로 보고, 드물면 1+1음절로 물러난다.
p = (띄어 쓴 수 + 0.5) / (전체 + 1). 실제 글의 선택이 관례와 얼마나 어긋나는지(-log p)를 오류 신호로 쓴다.
Kiwi 교정과 달리 "잘 쓴 학생 글에서 실제로 어떻게 쓰나"를 기준으로 하므로, 채점자가 문제 삼지 않는 관례
(예: 합성 명사 붙여 쓰기)는 오류로 잡지 않는다. LSTM 언어 모델(aes/lm.py)의 n-gram 짝.
train은 5겹 교차 적합(자기 글이 든 겹은 빼고 셈).

    대조 버전(spc_): 같은 문맥에서 못 쓴 글(3점 이하)의 선택 확률과 비교한 로그 비.

    python -m aes.spgram    # cache/spg_feats_<split>.pkl, cache/spgdocs_<split>.pkl
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from .features import spacing_pattern

ORDERS = [(2, 2), (2, 1), (1, 2), (1, 1)]
MIN_N = 3


def contexts(chars, i):
    return [(a, b, "".join(chars[max(0, i - a):i]), "".join(chars[i:i + b])) for a, b in ORDERS]


def count(texts):
    tab = defaultdict(lambda: [0, 0])  # (문맥) -> [띄움, 전체]
    for t in texts:
        c, before = spacing_pattern(t)
        for i in range(1, len(c)):
            for key in contexts(c, i):
                v = tab[key]
                v[0] += before[i]
                v[1] += 1
    return tab


def score(text, tab):
    c, before = spacing_pattern(text)
    sur, toks = [], []
    for i in range(1, len(c)):
        for key in contexts(c, i):
            v = tab.get(key)
            if v and v[1] >= MIN_N:
                p = (v[0] + 0.5) / (v[1] + 1)
                po = p if before[i] else 1 - p
                sur.append(-np.log(po))
                if po < 0.1:
                    sign = "P" if not before[i] else "M"  # P: 띄어야 하는데 붙임, M: 붙여야 하는데 띄움
                    a, b = c[i - 1], c[i]
                    toks += [f"G{sign}{a}{b}", f"G{sign}{a}_", f"G{sign}_{b}", f"G{sign}"]
                    if po < 0.02:
                        toks.append(f"G{sign}!")
                break
    s = np.array(sur or [0.0])
    n = max(len(c), 1)
    f = {"spg_sum": s.sum(), "spg_mean": s.mean(), "spg_max": s.max(),
         "spg_n10": (s > -np.log(0.1)).sum(), "spg_n02": (s > -np.log(0.02)).sum(),
         "spg_rate10": (s > -np.log(0.1)).sum() / n * 100, "spg_top5": np.sort(s)[-5:].mean()}
    return f, " ".join(toks)


def contrast(text, good, bad):
    """대조 n-gram: 같은 문맥의 띄어쓰기 선택이 못 쓴 글(3점 이하)에서 잘 쓴 글보다 얼마나 더 흔한지 log(P_bad / P_good).
    잘 쓴 글에서도 흔한 선택(채점자가 문제 삼지 않는 관례)은 0 근처로 눌린다."""
    c, before = spacing_pattern(text)
    s, toks = [], []
    for i in range(1, len(c)):
        for key in contexts(c, i):
            g, d = good.get(key), bad.get(key)
            if g and d and g[1] + d[1] >= 5:
                pg, pb = (g[0] + 0.5) / (g[1] + 1), (d[0] + 0.5) / (d[1] + 1)
                if not before[i]:
                    pg, pb = 1 - pg, 1 - pb
                r = np.log(pb / pg)
                s.append(r)
                if r > 1:
                    sign = "P" if not before[i] else "M"
                    a, b = c[i - 1], c[i]
                    toks += [f"C{sign}{a}{b}", f"C{sign}{a}_", f"C{sign}_{b}", f"C{sign}"]
                break
    s = np.array(s or [0.0])
    f = {"spc_sum": s.sum(), "spc_mean": s.mean(), "spc_top5": np.sort(s)[-5:].mean(), "spc_n1": (s > 1).sum(),
         "spc_n2": (s > 2).sum()}
    return f, " ".join(toks)


def both(text, tab, good, bad):
    f, t = score(text, tab)
    f2, t2 = contrast(text, good, bad)
    return {**f, **f2}, t + " " + t2


def main(threshold=4.5, K=5, bad_max=3.0):
    splits = ["train", "val", "test"]
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in splits}
    tr = dfs["train"]
    fold = np.random.default_rng(0).integers(0, K, len(tr))
    clean = (tr.expression_2 >= threshold).to_numpy()
    poor = (tr.expression_2 <= bad_max).to_numpy()
    out = {s: [None] * len(dfs[s]) for s in splits}
    docs = {s: [None] * len(dfs[s]) for s in splits}
    for k in range(K):
        tab = count(tr.text[clean & (fold != k)])
        bad = count(tr.text[poor & (fold != k)])
        for i in np.where(fold == k)[0]:
            out["train"][i], docs["train"][i] = both(tr.text[i], tab, tab, bad)
    # val/test는 학습 글 전체로 센 표. train은 5겹이라 80%로 센 표여서 분포 차이가 작다
    tab = count(tr.text[clean])
    bad = count(tr.text[poor])
    for s in ["val", "test"]:
        for i, t in enumerate(dfs[s].text):
            out[s][i], docs[s][i] = both(t, tab, tab, bad)
    for s in splits:
        F = pd.DataFrame(out[s])
        F.insert(0, "id", dfs[s].id)
        F.to_pickle(f"cache/spg_feats_{s}.pkl")
        pd.to_pickle(docs[s], f"cache/spgdocs_{s}.pkl")
        if s == "val":
            print(F.drop(columns="id").corrwith(dfs[s].expression_2).round(3))


if __name__ == "__main__":
    main()
