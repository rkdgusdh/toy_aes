"""오류 틈의 문맥 토큰: 띄어쓰기 오류 틈마다, 교정된 글에서 틈 왼쪽·오른쪽 형태소의 품사와 오른쪽 형태소를 붙인다.
  예) "할수있다" → 틈 '수' 앞: P|ETM>NNB, PR수/NNB  (관형형 어미 뒤 의존 명사를 붙여 씀)
같은 음절 쌍이라도 문법적 자리가 다르면 다른 오류로 보게 하려는 것.

    python -m aes.errctx    # cache/errctxdocs_<split>.pkl
"""
from multiprocessing import Pool

import pandas as pd

from .features import spacing_pattern
from .tokenize import kiwi


def ctx_tokens(text):
    fixed = kiwi().space(text, reset_whitespace=True)
    ca, ba = spacing_pattern(text)
    cb, bb = spacing_pattern(fixed)
    if ca != cb:
        return ""
    gaps = [i for i in range(1, len(ca)) if ba[i] != bb[i]]
    if not gaps:
        return ""
    # 교정된 글의 각 문자 위치 → 공백 뺀 위치
    nos, k = [], 0
    for c in fixed:
        nos.append(k)
        if not c.isspace():
            k += 1
    nos.append(k)
    starts, ends = {}, {}
    for t in kiwi().tokenize(fixed):
        a, b = nos[t.start], nos[min(t.end, len(fixed))]
        starts.setdefault(a, t)
        ends[b] = t
    toks = []
    for i in gaps:
        sign = "P" if bb[i] else "M"
        L, R = ends.get(i), starts.get(i)
        if L is None or R is None:  # 틈이 형태소 안쪽 (형태소 경계가 아님)
            toks.append(f"{sign}|in")
            continue
        toks += [f"{sign}|{L.tag}>{R.tag}", f"{sign}R{R.form}/{R.tag}", f"{sign}L{L.tag}"]
    return " ".join(toks)


def _init():
    kiwi()


if __name__ == "__main__":
    print(ctx_tokens("나는 할수있는 일을 했다. 그것을 발 할 수 있다."))
    with Pool(4, initializer=_init) as p:
        for s in ["train", "val", "test"]:
            df = pd.read_json(f"data/{s}.jsonl", lines=True)
            pd.to_pickle(p.map(ctx_tokens, list(df.text), chunksize=64), f"cache/errctxdocs_{s}.pkl")
            print(s, flush=True)
