"""품사 n-gram 주머니: 지시문과 무관한 문법 구조 특징 (Ridley et al. 2021, AAAI의 prompt-independent POS 입력;
Chen & Li 2023 PMAES, Do et al. 2023 ProTACT도 같은 POS 입력을 쓴다).

Kiwi 형태소 분석 결과에서 내용어(명사·동사 어간 등)는 품사만 남기고, 기능어(조사 J*, 어미 E*, 접사 X*)는
형태까지 남긴다. 그러면 "어떤 주제를 썼는지"는 지우고 "문장을 어떻게 이었는지"만 남는다.
이 열에 1~4-gram TF-IDF를 만들고 Ridge 교차 예측을 MLP 입력으로 쓴다.

    python -m aes.posbag     # cache/pos_feats_<split>.pkl (pos_<특성>: 글 단위, posg_<특성>: 지시문 단위)
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

from .tokenize import kiwi
from evaluate import TRAITS

FUNC = ("J", "E", "X", "VCP", "VCN", "VX", "NNB", "MAJ", "SF", "SP", "SS", "SE", "SO", "SW")


def pos_doc(text):
    out = []
    for sent in kiwi().split_into_sents(text):
        out.append("BOS")
        prev_end = None
        for t in kiwi().tokenize(sent.text):
            if prev_end is not None and t.start > prev_end:
                out.append("_")  # 어절 경계
            tag = t.tag.split("-")[0]
            out.append(f"{t.form}/{tag}" if tag.startswith(FUNC) else tag)
            prev_end = t.start + t.len
        out.append("EOS")
    return " ".join(out)


def _init():
    kiwi()


def main():
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val", "test"]}
    with Pool(8, initializer=_init) as pool:
        docs = {s: pool.map(pos_doc, dfs[s].text.tolist(), chunksize=64) for s in dfs}
    for s in dfs:
        pd.to_pickle(docs[s], f"cache/posdocs_{s}.pkl")
    tr = dfs["train"]
    vec = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 4), min_df=3, sublinear_tf=True,
                          max_features=400_000, lowercase=False)
    X = {"train": vec.fit_transform(docs["train"]), **{s: vec.transform(docs[s]) for s in ["val", "test"]}}
    print("pos bag", X["train"].shape, flush=True)
    splits = {"pos": list(KFold(5, shuffle=True, random_state=0).split(tr)),
              "posg": list(GroupKFold(5).split(tr, groups=tr.prompt_id))}
    out = {s: pd.DataFrame({"id": dfs[s].id}) for s in dfs}
    for t in TRAITS:
        y = tr[t].to_numpy(float)
        full = Ridge(alpha=3.0).fit(X["train"], y)
        for name, folds in splits.items():
            oof = np.zeros(len(tr))
            for a, b in folds:
                oof[b] = Ridge(alpha=3.0).fit(X["train"][a], y[a]).predict(X["train"][b])
            out["train"][f"{name}_{t}"] = oof
            for s in ["val", "test"]:
                out[s][f"{name}_{t}"] = full.predict(X[s])
        print(t, "val corr", round(np.corrcoef(out["val"][f"pos_{t}"], dfs["val"][t])[0, 1], 3),
              "train oof rnd/grp", round(np.corrcoef(out["train"][f"pos_{t}"], y)[0, 1], 3),
              round(np.corrcoef(out["train"][f"posg_{t}"], y)[0, 1], 3), flush=True)
    for s in dfs:
        out[s].to_pickle(f"cache/pos_feats_{s}.pkl")


if __name__ == "__main__":
    main()
