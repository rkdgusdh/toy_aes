"""오류 종류 주머니: Kiwi가 다시 띄어 쓴 결과와 원문이 다른 "틈"을 토큰으로 만들어 희소 Ridge로 스태킹한다.

틈 토큰: 띄어야 하는데 붙인 곳은 "+수있" (앞뒤 음절), 붙여야 하는데 띄운 곳은 "-발할".
음절 쌍만으로는 드물 수 있어 앞 음절만(+수_), 뒤 음절만(+_있) 토큰도 같이 넣는다.
"어떤 종류의 띄어쓰기 오류가 몇 번"인지를 Ridge가 점수와 연결해 배운다 (예: 의존 명사 '수', '것' 앞뒤 띄어쓰기).

    python -m aes.errbag     # cache/err_feats_<split>.pkl (교차 예측 1열 + 오류 수)
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

from .features import spacing_pattern
from .tokenize import kiwi
from evaluate import TRAITS


def err_tokens(text):
    fixed = kiwi().space(text, reset_whitespace=True)
    ca, ba = spacing_pattern(text)
    cb, bb = spacing_pattern(fixed)
    if ca != cb:
        return ""
    toks = []
    for i in range(1, len(ca)):
        if ba[i] == bb[i]:
            continue
        sign = "P" if bb[i] else "M"  # P: 띄어야 함, M: 붙여야 함
        a, b = ca[i - 1], ca[i]
        toks += [f"{sign}{a}{b}", f"{sign}{a}_", f"{sign}_{b}", sign]
    return " ".join(toks)


def _init():
    kiwi()


def ridge_stack(X, dfs, t, prefix, out, alpha=3.0):
    tr = dfs["train"]
    y = tr[t].to_numpy(float)
    full = Ridge(alpha=alpha).fit(X["train"], y)
    for s in ["val", "test"]:
        out[s][f"{prefix}_{t}"] = full.predict(X[s])
        out[s][f"{prefix}g_{t}"] = out[s][f"{prefix}_{t}"]
    for col, folds in [(f"{prefix}_{t}", KFold(5, shuffle=True, random_state=0).split(tr)),
                       (f"{prefix}g_{t}", GroupKFold(5).split(tr, groups=tr.prompt_id))]:
        oof = np.zeros(len(tr))
        for a, b in folds:
            oof[b] = Ridge(alpha=alpha).fit(X["train"][a], y[a]).predict(X["train"][b])
        out["train"][col] = oof
    print(prefix, t, "val corr", round(np.corrcoef(out["val"][f"{prefix}_{t}"], dfs["val"][t])[0, 1], 3), flush=True)


def main():
    """kiwi: Kiwi 띄어쓰기 교정 기준 오류 토큰 (err_), lm: 양방향 언어 모델 기준 (lerr_, aes.lm_bi가 만든 것),
    both: 둘을 합친 주머니 (berr_), typo: 맞춤법 오타 교정 (typo_), tberr: 셋 다 (tberr_). 앞 둘이 서로 다른 오류를 잡는지 비교한다."""
    from pathlib import Path
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val", "test"]}
    docs = {}
    if all(Path(f"cache/errdocs_{s}.pkl").exists() for s in dfs):
        docs = {s: pd.read_pickle(f"cache/errdocs_{s}.pkl") for s in dfs}
    else:
        with Pool(4, initializer=_init) as p:
            for s in dfs:
                docs[s] = p.map(err_tokens, list(dfs[s].text), chunksize=64)
                pd.to_pickle(docs[s], f"cache/errdocs_{s}.pkl")
    sources = {"err": docs}
    if all(Path(f"cache/lmerrdocs_{s}.pkl").exists() for s in dfs):
        lm = {s: pd.read_pickle(f"cache/lmerrdocs_{s}.pkl") for s in dfs}
        sources["lerr"] = lm
        sources["berr"] = {s: [a + " " + " ".join("L" + w for w in b.split()) for a, b in zip(docs[s], lm[s])]
                           for s in dfs}
    if all(Path(f"cache/typodocs_{s}.pkl").exists() for s in dfs) and "berr" in sources:
        # 맞춤법 오류(aes/typobag.py)까지 합친 주머니
        ty = {s: pd.read_pickle(f"cache/typodocs_{s}.pkl") for s in dfs}
        sources["typo"] = ty
        sources["tberr"] = {s: [a + " " + b for a, b in zip(sources["berr"][s], ty[s])] for s in dfs}
    if all(Path(f"cache/errctxdocs_{s}.pkl").exists() for s in dfs) and "tberr" in sources:
        # 오류 틈의 문법적 문맥(aes/errctx.py)까지 합친 주머니
        cx = {s: pd.read_pickle(f"cache/errctxdocs_{s}.pkl") for s in dfs}
        sources["cberr"] = {s: [a + " " + b for a, b in zip(sources["berr"][s], cx[s])] for s in dfs}
        sources["ctberr"] = {s: [a + " " + b for a, b in zip(sources["tberr"][s], cx[s])] for s in dfs}
    if all(Path(f"cache/spgdocs_{s}.pkl").exists() for s in dfs) and "ctberr" in sources:
        # n-gram 띄어쓰기 모델(aes/spgram.py)이 관례에서 벗어났다고 본 틈까지 합친 주머니
        sg = {s: pd.read_pickle(f"cache/spgdocs_{s}.pkl") for s in dfs}
        sources["sctberr"] = {s: [a + " " + b for a, b in zip(sources["ctberr"][s], sg[s])] for s in dfs}
    out = {s: pd.DataFrame({"id": dfs[s].id, "err_n": [len(d.split()) // 4 for d in docs[s]]}) for s in dfs}
    for prefix, d in sources.items():
        vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, min_df=2, sublinear_tf=True)
        X = {"train": vec.fit_transform(d["train"]), **{s: vec.transform(d[s]) for s in ["val", "test"]}}
        ridge_stack(X, dfs, "expression_2", prefix, out)
    for s in dfs:
        out[s].to_pickle(f"cache/err_feats_{s}.pkl")


if __name__ == "__main__":
    main()
