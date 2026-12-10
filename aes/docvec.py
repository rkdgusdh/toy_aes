"""word2vec 형태소 임베딩으로 글 표현과 의미 특징 만들기 (2권 3–4장 응용).

- 글 벡터: 내용 형태소(명사·동사·형용사) 임베딩의 평균 (64차원)
- 지시문 관련도: 글 벡터와 지시문+키워드 벡터의 코사인 유사도
- 의미 폭: 내용 형태소 벡터들의 평균 중심 거리 (여러 세부 대상을 다루는지)
- 지시문에 없는 새 개념 중 지시문과 가까운 것의 수 (관련 있는 세부 내용)

    python -m aes.docvec    # cache/w2v_feats_<split>.pkl (python -m aes.word2vec --token morpheme 먼저)
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .tokenize import kiwi, morphemes

CONTENT_TAGS = ("NNG", "NNP", "VV", "VA", "XR", "SL")


def main():
    z = np.load("runs/w2v_morpheme.npz", allow_pickle=True)
    W = z["W"] / (np.linalg.norm(z["W"], axis=1, keepdims=True) + 1e-8)
    vocab = {w: i for i, w in enumerate(z["words"])}
    k = kiwi()
    for s in ["train", "val", "test"]:
        df = pd.read_json(f"data/{s}.jsonl", lines=True)
        path = Path(f"cache/tok_morpheme_{s}.pkl")
        if path.exists():
            toks = pickle.load(open(path, "rb"))
        else:
            toks = [morphemes(t) for t in df.text]
            path.parent.mkdir(exist_ok=True)
            pickle.dump(toks, open(path, "wb"))
        prompt_cache = {}
        rows = []
        for text_toks, prompt, kws in zip(toks, df.prompt, df.keywords):
            key = prompt + "|" + ",".join(kws)
            if key not in prompt_cache:
                pt = [f"{t.form}/{t.tag}" for t in k.tokenize(prompt + " " + " ".join(kws))]
                pv = [vocab[t] for t in pt if t.split("/")[-1] in CONTENT_TAGS and t in vocab]
                pvec = W[pv].mean(0) if pv else np.zeros(W.shape[1])
                prompt_cache[key] = (pvec / (np.linalg.norm(pvec) + 1e-8), set(pt))
            pvec, pset = prompt_cache[key]
            ids = [vocab[t] for t in text_toks if t.split("/")[-1] in CONTENT_TAGS and t in vocab]
            if not ids:
                ids = [0]
            V = W[ids]
            m = V.mean(0)
            f = {f"w2v_{i}": float(x) for i, x in enumerate(m)}
            f["w2v_prompt_sim"] = float(m @ pvec / (np.linalg.norm(m) + 1e-8))
            f["w2v_spread"] = float(np.mean(1 - V @ (m / (np.linalg.norm(m) + 1e-8))))
            new = [i for t, i in zip([t for t in text_toks if t in vocab and t.split("/")[-1] in CONTENT_TAGS], ids)
                   if t not in pset]
            f["w2v_new_related"] = int(sum(1 for i in set(new) if W[i] @ pvec > 0.3))
            rows.append(f)
        F = pd.DataFrame(rows)
        F.insert(0, "id", df.id.values)
        F.to_pickle(f"cache/w2v_feats_{s}.pkl")
        if s == "val":
            for c in ["w2v_prompt_sim", "w2v_spread", "w2v_new_related"]:
                print(c, "corr content", round(np.corrcoef(F[c], df.content_2)[0, 1], 3),
                      "expr", round(np.corrcoef(F[c], df.expression_2)[0, 1], 3))


if __name__ == "__main__":
    main()
