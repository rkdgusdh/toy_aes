"""문장 구조 특징 (어법 채점이 맞춤법·띄어쓰기 말고 문장 형태도 보는지 확인용).

- 문장 길이: 평균·최대 글자 수, 80자 넘는 문장 비율
- 연결 어미 사슬: 문장당 연결 어미(EC) 수의 평균·최대 (한 문장에 절을 계속 잇는 만연체)
- 종결 어미(EF)로 끝나지 않는 문장 비율 (끊긴 문장)
- 문장 끝 문체 섞임: '-다'체와 '-요/-니다'체가 한 글에 섞였는지
- 쉼표 수 / 문장, 인용·괄호 짝 안 맞음

    python -m aes.sentfeat    # cache/sent_feats_<split>.pkl
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .tokenize import kiwi


def sent_feats(text):
    sents = [s for s in kiwi().split_into_sents(text, return_tokens=True) if s.text.strip()]
    if not sents:
        sents = []
    lens = np.array([len(s.text) for s in sents] or [len(text)], float)
    ec = np.array([sum(t.tag == "EC" for t in s.tokens) for s in sents] or [0], float)
    no_ef = np.mean([not any(t.tag == "EF" for t in s.tokens[-3:]) for s in sents]) if sents else 0.0
    ends = [next((t.form for t in reversed(s.tokens) if t.tag == "EF"), "") for s in sents]
    polite = sum(e.endswith(("요", "니다", "까")) for e in ends)
    plain = sum(e.endswith("다") and not e.endswith("니다") for e in ends)
    return {
        "sent_len_mean": lens.mean(), "sent_len_max": lens.max(), "sent_long_ratio": (lens > 80).mean(),
        "ec_mean": ec.mean(), "ec_max": ec.max(), "no_ef_ratio": no_ef,
        "style_mix": float(polite > 0 and plain > 0) * min(polite, plain) / max(len(ends), 1),
        "comma_per_sent": text.count(",") / max(len(sents), 1),
        "bracket_unbalanced": float(text.count("(") != text.count(")")) + float(text.count("\"") % 2),
    }


def _init():
    kiwi()


if __name__ == "__main__":
    with Pool(4, initializer=_init) as p:
        for s in ["train", "val", "test"]:
            df = pd.read_json(f"data/{s}.jsonl", lines=True)
            out = pd.DataFrame(p.map(sent_feats, list(df.text), chunksize=64))
            out.insert(0, "id", df.id)
            out.to_pickle(f"cache/sent_feats_{s}.pkl")
            if s == "val":
                print(out.drop(columns="id").corrwith(df.expression_2).round(3))
