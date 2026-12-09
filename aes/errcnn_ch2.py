"""오류 위치 탐지 모델용 보조 채널 2: 글자별
  4) 대조 음절 3-gram 로그 비 (aes/cgram.py와 같은 표: 이 글자를 가운데 둔 3-gram이 못 쓴 글에서 더 흔한 정도)
  5) Kiwi 오타 교정이 고친 형태소 안의 글자인지 (aes/typobag.py)
train은 5겹 교차 적합.

    python -m aes.errcnn_ch2    # cache/ecnn_ch2_<split>.pkl
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .cgram import tables
from .tokenize import kiwi


def norm(text):
    return " ".join(text.split())


def c3_llr(text, tab):
    g, b, ng, nb = tab
    t = norm(text).replace(" ", "▁")
    out = []
    for j, ch in enumerate(t):
        if ch == "▁":
            continue
        u = t[max(0, j - 1):j + 2]
        cg, cb = g.get(u, 0), b.get(u, 0)
        out.append(np.log((cb + 0.5) / (nb + 1)) - np.log((cg + 0.5) / (ng + 1)) if cg + cb >= 3 else 0.0)
    return np.array(out, np.float32)


def typo_flag(text):
    t = norm(text)
    mark = np.zeros(len(t), np.float32)
    for tok in kiwi().tokenize(t, typos="basic_with_continual"):
        if tok.typo_cost > 0:
            mark[tok.start:tok.end] = 1
    return mark[[i for i, ch in enumerate(t) if ch != " "]]


def _init():
    kiwi()


def main(K=5):
    import warnings
    warnings.filterwarnings("ignore")
    splits = ["train", "val", "test"]
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in splits}
    with Pool(4, initializer=_init) as p:
        ty = {s: p.map(typo_flag, list(dfs[s].text), chunksize=64) for s in splits}
    tr = dfs["train"]
    fold = np.random.default_rng(0).integers(0, K, len(tr))
    good, bad = (tr.expression_2 >= 4.5).to_numpy(), (tr.expression_2 <= 3.0).to_numpy()
    c3 = {s: [None] * len(dfs[s]) for s in splits}
    for k in range(K):
        tab = tables(tr.text[good & (fold != k)], tr.text[bad & (fold != k)], "c3")
        for i in np.where(fold == k)[0]:
            c3["train"][i] = c3_llr(tr.text[i], tab)
    tab = tables(tr.text[good], tr.text[bad], "c3")
    for s in ["val", "test"]:
        c3[s] = [c3_llr(t, tab) for t in dfs[s].text]
    for s in splits:
        pd.to_pickle([np.column_stack([a, b]) for a, b in zip(c3[s], ty[s])], f"cache/ecnn_ch2_{s}.pkl")
        print(s, flush=True)


if __name__ == "__main__":
    main()
