"""맞춤법 오류 주머니: 어법이 좋은 글(expression_2 >= 4.5)에 한 번도 나오지 않은 어절을 토큰으로 모은다.

"마땅이", "됬다", "할수있다"처럼 틀린 형태는 깨끗한 글의 어휘에 거의 없다. 반대로 드문 고유명사도 걸리지만,
Ridge가 어떤 토큰이 점수와 관계있는지 배운다. 토큰은 어절 그대로(O:마땅이)와 조사·어미를 뗀 앞 2음절(H:마땅)
두 가지. 깨끗한 어휘는 2겹 교차 적합으로 만든다 (자기 글이 깨끗한 어휘에 들어가 오류가 가려지지 않도록).

    python -m aes.oovbag     # cache/oov_feats_<split>.pkl
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

PUNCT = re.compile(r"^[\"'“”‘’(\[]+|[\"'“”‘’)\].,!?;:~]+$")


def eojeols(text):
    return [PUNCT.sub("", w) for w in text.split() if PUNCT.sub("", w)]


def clean_vocab(texts, min_count=1):
    c = Counter(w for t in texts for w in eojeols(t))
    return {w for w, n in c.items() if n >= min_count}


def doc(text, vocab):
    toks = []
    for w in eojeols(text):
        if w not in vocab and not w.isdigit():
            toks += [f"O:{w}", f"H:{w[:2]}", "O"]
    return " ".join(toks)


def main():
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val", "test"]}
    tr = dfs["train"]
    good = tr.expression_2.to_numpy() >= 4.5
    fold = np.random.default_rng(0).integers(0, 2, len(tr))
    vocabs = [clean_vocab(tr.text[good & (fold != k)]) for k in range(2)]
    full_vocab = vocabs[0] | vocabs[1]
    docs = {"train": [doc(t, vocabs[k]) for t, k in zip(tr.text, fold)]}
    for s in ["val", "test"]:
        docs[s] = [doc(t, vocabs[0]) for t in dfs[s].text]  # train과 같은 크기의 어휘 (분포 맞춤)
    # 교차 적합 어휘(절반)와 전체 어휘의 크기 차이 보정: OOV 비율을 따로 특징으로
    out = {s: pd.DataFrame({"id": dfs[s].id, "oov_n": [d.count(" O ") + d.endswith(" O") for d in docs[s]]})
           for s in dfs}
    vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, min_df=2, sublinear_tf=True)
    X = {"train": vec.fit_transform(docs["train"]), **{s: vec.transform(docs[s]) for s in ["val", "test"]}}
    print("vocab", len(vec.vocabulary_))
    t = "expression_2"
    y = tr[t].to_numpy(float)
    full = Ridge(alpha=3.0).fit(X["train"], y)
    for s in ["val", "test"]:
        out[s][f"oov_{t}"] = full.predict(X[s])
        out[s][f"oovg_{t}"] = out[s][f"oov_{t}"]
    for col, folds in [(f"oov_{t}", KFold(5, shuffle=True, random_state=0).split(tr)),
                       (f"oovg_{t}", GroupKFold(5).split(tr, groups=tr.prompt_id))]:
        oof = np.zeros(len(tr))
        for a, b in folds:
            oof[b] = Ridge(alpha=3.0).fit(X["train"][a], y[a]).predict(X["train"][b])
        out["train"][col] = oof
    for s in dfs:
        out[s].to_pickle(f"cache/oov_feats_{s}.pkl")
        pd.to_pickle(docs[s], f"cache/oovdocs_{s}.pkl")
    v = dfs["val"]
    print("val corr: ridge", round(np.corrcoef(out["val"][f"oov_{t}"], v[t])[0, 1], 3),
          "| oov_n", round(np.corrcoef(out["val"]["oov_n"], v[t])[0, 1], 3))
    E = pd.read_pickle("cache/err_feats_val.pkl")
    print("partial check: corr with berr pred", round(np.corrcoef(out["val"][f"oov_{t}"], E["berr_expression_2"])[0, 1], 3))


if __name__ == "__main__":
    main()
