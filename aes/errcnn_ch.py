"""오류 위치 탐지 모델(aes/errcnn.py)에 넣을 글자별 보조 채널을 미리 계산한다.
  1) Kiwi 띄어쓰기 교정 결과에서 이 글자 앞에 공백이 있는지
  2) n-gram 띄어쓰기 모델(aes/spgram.py): 잘 쓴 글에서 이 틈을 띄어 쓴 확률
  3) 대조 n-gram: 실제 선택이 못 쓴 글에서 더 흔한 정도 log(P_bad/P_good)
train은 spgram과 같은 5겹 교차 적합 표를 쓴다.

    python -m aes.errcnn_ch    # cache/ecnn_ch_<split>.pkl
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .features import spacing_pattern
from .spgram import contexts, count
from .tokenize import kiwi


def kiwi_flags(text):
    c, b = spacing_pattern(text)
    c2, b2 = spacing_pattern(kiwi().space(text, reset_whitespace=True))
    return np.array(b2 if c2 == c else b, np.float32)


def ngram_ch(text, good, bad):
    c, before = spacing_pattern(text)
    out = np.zeros((len(c), 2), np.float32)
    out[:, 0] = 0.5
    for i in range(1, len(c)):
        for key in contexts(c, i):
            g = good.get(key)
            if g and g[1] >= 3:
                pg = (g[0] + 0.5) / (g[1] + 1)
                out[i, 0] = pg
                d = bad.get(key)
                if d:
                    pb = (d[0] + 0.5) / (d[1] + 1)
                    po_g, po_b = (pg, pb) if before[i] else (1 - pg, 1 - pb)
                    out[i, 1] = np.log(po_b / po_g)
                break
    return out


def _init():
    kiwi()


def main(K=5):
    splits = ["train", "val", "test"]
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in splits}
    with Pool(4, initializer=_init) as p:
        kf = {s: p.map(kiwi_flags, list(dfs[s].text), chunksize=64) for s in splits}
    tr = dfs["train"]
    fold = np.random.default_rng(0).integers(0, K, len(tr))
    good_m = (tr.expression_2 >= 4.5).to_numpy()
    bad_m = (tr.expression_2 <= 3.0).to_numpy()
    ng = {s: [None] * len(dfs[s]) for s in splits}
    for k in range(K):
        good, bad = count(tr.text[good_m & (fold != k)]), count(tr.text[bad_m & (fold != k)])
        for i in np.where(fold == k)[0]:
            ng["train"][i] = ngram_ch(tr.text[i], good, bad)
    good, bad = count(tr.text[good_m]), count(tr.text[bad_m])
    for s in ["val", "test"]:
        ng[s] = [ngram_ch(t, good, bad) for t in dfs[s].text]
    for s in splits:
        pd.to_pickle([np.column_stack([a, b]) for a, b in zip(kf[s], ng[s])], f"cache/ecnn_ch_{s}.pkl")
        print(s, flush=True)


if __name__ == "__main__":
    main()
