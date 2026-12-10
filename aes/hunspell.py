"""사전 기반 맞춤법 검사기(hunspell-ko)로 어절 오류 세기.

신경망이 아니라 국립국어원 자료로 만든 오프라인 사전 + 형태 규칙이다 (외부 전송 없음).
hunspell-ko는 어절 하나를 통째로 검사하므로 '할수', '첫번째', '네가지', '않된다', '떄문에'처럼
띄어쓰기·맞춤법 오류가 들어간 어절을 "사전에 없는 어절"로 잡는다. Kiwi는 띄어쓰기를 확률로만 고치고
오타 교정은 일부만 하기 때문에, 채점자가 세는 것과 비슷한 "틀린 어절 수"를 따로 얻는 것이 목적.

준비 (사전은 GPL이라 저장소에 넣지 않는다):
    curl -sL https://registry.npmjs.org/dictionary-ko/-/dictionary-ko-2.0.0.tgz | tar xz -C /tmp/hko
    (시스템에 libhunspell-1.7이 있어야 한다. ctypes로 부른다.)

    python -m aes.hunspell     # cache/hs_feats_<split>.pkl, cache/hsdocs_<split>.pkl
"""
import ctypes
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

from evaluate import TRAITS

DICT = os.environ.get("HUNSPELL_KO", "/tmp/hko/package/index")
_H = None
_LIB = None
HANGUL = re.compile(r"^[가-힣]+$")
STRIP = "\"'“”‘’.,!?()[]{}<>「」『』《》·…~:;-—_"


def hs():
    global _H, _LIB
    if _H is None:
        _LIB = ctypes.CDLL("libhunspell-1.7.so.0")
        _LIB.Hunspell_create.restype = ctypes.c_void_p
        _LIB.Hunspell_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        _LIB.Hunspell_spell.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        _LIB.Hunspell_suggest.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p)), ctypes.c_char_p]
        _LIB.Hunspell_free_list.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p)), ctypes.c_int]
        _H = _LIB.Hunspell_create(f"{DICT}.aff".encode(), f"{DICT}.dic".encode())
    return _H


def spell(w):
    h = hs()
    return bool(_LIB.Hunspell_spell(h, w.encode()))


def suggest(w, k=3):
    h = hs()
    lst = ctypes.POINTER(ctypes.c_char_p)()
    n = _LIB.Hunspell_suggest(hs(), ctypes.byref(lst), w.encode())
    out = [lst[i].decode() for i in range(min(n, k))]
    _LIB.Hunspell_free_list(hs(), ctypes.byref(lst), n)
    return out


def check(text):
    """어절별 검사. 반환: (특징 dict, 틀린 어절 토큰 문자열)."""
    text = re.sub(r"#@[^#]*#", " ", text)  # 익명화 토큰
    words = []
    for w in text.split():
        w = w.strip(STRIP)
        # 조사 앞 괄호·따옴표가 붙은 경우 등은 버리고 한글로만 된 어절만 검사
        if HANGUL.match(w):
            words.append(w)
    n = len(words)
    bad, toks = [], []
    n_space, n_join, n_other = 0, 0, 0
    for w in words:
        if spell(w):
            continue
        bad.append(w)
        # 띄어 쓰면 맞는지: 한 곳을 나눠 두 조각이 모두 사전에 있으면 띄어쓰기 오류 (제안 생성은 느려서 쓰지 않음)
        sp = next((i for i in range(1, len(w)) if spell(w[:i]) and spell(w[i:])), None)
        if sp is not None:
            kind = "S"
            n_space += 1
            toks.append(f"HS{w[sp - 1]}_{w[sp]}")   # 나눈 자리 앞뒤 글자
            toks.append(f"HS_{w[sp:sp + 2]}")
        else:
            kind = "O"
            n_other += 1
        toks += [f"H{kind}", f"H{w}", f"H{kind}{w[-2:]}"]
    nb = len(bad)
    f = {
        "hs_bad": nb, "hs_log": np.log1p(nb), "hs_rate": 100 * nb / max(n, 1),
        "hs_space": n_space, "hs_space_rate": 100 * n_space / max(n, 1),
        "hs_other": n_other, "hs_other_rate": 100 * n_other / max(n, 1),
        "hs_uniq": len(set(bad)), "hs_words": n,
        "hs_zero": float(nb == 0), "hs_le1": float(nb <= 1), "hs_le2": float(nb <= 2),
    }
    return f, " ".join(toks)


def _init():
    hs()


def main():
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val", "test"]}
    res = {}
    with Pool(4, initializer=_init) as pool:
        for s in dfs:
            res[s] = pool.map(check, dfs[s].text.tolist(), chunksize=64)
    feats = {s: pd.DataFrame([r[0] for r in res[s]]) for s in dfs}
    docs = {s: [r[1] for r in res[s]] for s in dfs}
    for s in dfs:
        pd.to_pickle(docs[s], f"cache/hsdocs_{s}.pkl")
    tr = dfs["train"]
    vec = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", min_df=2, sublinear_tf=True, lowercase=False)
    X = {"train": vec.fit_transform(docs["train"]), **{s: vec.transform(docs[s]) for s in ["val", "test"]}}
    print("hs bag", X["train"].shape, flush=True)
    splits = {"hsb": list(KFold(5, shuffle=True, random_state=0).split(tr)),
              "hsbg": list(GroupKFold(5).split(tr, groups=tr.prompt_id))}
    for t in TRAITS:
        y = tr[t].to_numpy(float)
        full = Ridge(alpha=3.0).fit(X["train"], y)
        for name, folds in splits.items():
            oof = np.zeros(len(tr))
            for a, b in folds:
                oof[b] = Ridge(alpha=3.0).fit(X["train"][a], y[a]).predict(X["train"][b])
            feats["train"][f"{name}_{t}"] = oof
            for s in ["val", "test"]:
                feats[s][f"{name}_{t}"] = full.predict(X[s])
    for s in dfs:
        feats[s].insert(0, "id", dfs[s].id.values)
        feats[s].to_pickle(f"cache/hs_feats_{s}.pkl")
    v = feats["val"]
    for c in v.columns[1:]:
        print(c, "val corr expr", round(np.corrcoef(v[c], dfs["val"].expression_2)[0, 1], 3))


if __name__ == "__main__":
    main()
