"""맞춤법 오류 주머니: Kiwi의 오타 교정 분석(typos='basic_with_continual')이 고친 형태소를
"T원문>교정/품사" 토큰으로 만든다 (예: T는대>는데/EC, T되요>어요/EF).
기존 오류 종류 주머니(띄어쓰기 틈)는 맞춤법 오류를 보지 못하므로 그 빈자리를 채우는 것이 목적.

    python -m aes.typobag    # cache/typodocs_<split>.pkl
"""
from multiprocessing import Pool

import pandas as pd

from .tokenize import kiwi


def typo_tokens(text):
    toks = []
    for t in kiwi().tokenize(text, typos="basic_with_continual"):
        if t.typo_cost > 0:
            raw = text[t.start:t.end].replace(" ", "")
            toks += [f"T{raw}>{t.form}/{t.tag}", f"T>{t.form}/{t.tag}", f"T/{t.tag}"]
    return " ".join(toks)


def _init():
    kiwi()


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    with Pool(4, initializer=_init) as p:
        for s in ["train", "val", "test"]:
            df = pd.read_json(f"data/{s}.jsonl", lines=True)
            docs = p.map(typo_tokens, list(df.text), chunksize=64)
            pd.to_pickle(docs, f"cache/typodocs_{s}.pkl")
            n = sum(bool(d) for d in docs)
            print(s, f"오타 교정이 하나라도 있는 글 {n}/{len(docs)}", flush=True)
