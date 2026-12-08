"""손으로 설계한 특징.

어법(expression) 특징: Kiwi 띄어쓰기 교정과의 차이, 자주 틀리는 맞춤법 패턴, 문장부호, 오타 교정 비용 등.
구체성(content) 특징: 숫자·고유명사·예시 표지어, 지시문 키워드 포함, 반복 정도, 어휘 다양도 등.

    python -m aes.features            # data/*.jsonl -> cache/feats_<split>.parquet
"""
import re
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .tokenize import kiwi

# 띄어쓰기와 상관없이 거의 항상 틀린 표기 (형태 자체가 비표준)
MISSPELL = [
    r"됬", r"(?<![가-힣])되요", r"안되요", r"몇일", r"웬지", r"왠만", r"[할줄갈볼일올]께(?:요)?(?![가-힣])",
    r"어떻해", r"금새", r"희안", r"바램", r"설겆이", r"역활", r"오랫만", r"오랜동안", r"일일히", r"곰곰히",
    r"틈틈히", r"깨끗히", r"솔직이", r"당연이", r"마땅이", r"꼼꼼이", r"번번히", r"익숙치", r"되서(?![가-힣])",
    r"안됀", r"됀다", r"햇다", r"했엇", r"있엇", r"그런대", r"어의없", r"않되", r"않한", r"문안하", r"뵈요",
]
MISSPELL_RE = re.compile("|".join(MISSPELL))

EXAMPLE = ["예를 들어", "예를 들면", "예컨대", "가령", "예시", "예로", "처럼", "와 같이", "과 같이", "같은 경우"]
LOGIC = ["왜냐하면", "때문", "따라서", "그러므로", "그래서", "즉", "또한", "첫째", "둘째", "셋째", "반면", "하지만", "결국"]

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def spacing_pattern(s):
    """공백을 뺀 글자열과, 각 글자 앞에 공백이 있었는지."""
    chars, before, prev = [], [], False
    for c in s:
        if c.isspace():
            prev = True
            continue
        chars.append(c)
        before.append(prev)
        prev = False
    return chars, before


def spacing_diff(text):
    """Kiwi가 다시 띄어 쓴 결과와 비교해 (붙여야 할 곳, 띄어야 할 곳) 개수."""
    fixed = kiwi().space(text, reset_whitespace=True)
    ca, ba = spacing_pattern(text)
    cb, bb = spacing_pattern(fixed)
    if ca != cb:  # 드물게 글자가 바뀌면 비교 불가
        return np.nan, np.nan
    need_space = sum(1 for x, y in zip(ba, bb) if y and not x)
    need_join = sum(1 for x, y in zip(ba, bb) if x and not y)
    return need_space, need_join


def keyword_alternatives(kw):
    """'인간(사람)' -> ['인간', '사람']"""
    return [w for w in re.split(r"[()/,]", kw) if w.strip()]


def features(row):
    text, keywords, prompt = row
    text = text.strip()
    k = kiwi()
    f = {}
    n_char = len(text)
    words = text.split()
    n_word = max(len(words), 1)
    sents = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    n_sent = max(len(sents), 1)

    # ---- 공통 ----
    f["log_chars"] = np.log1p(n_char)
    f["log_words"] = np.log1p(n_word)
    f["log_sents"] = np.log1p(n_sent)
    f["chars_per_sent"] = n_char / n_sent

    # ---- 어법 ----
    ns, nj = spacing_diff(text)
    f["sp_need_space"] = ns
    f["sp_need_join"] = nj
    f["sp_total"] = ns + nj
    f["sp_rate"] = (ns + nj) / n_word
    f["misspell"] = len(MISSPELL_RE.findall(text))
    toks = k.tokenize(text, typos="basic_with_continual")
    f["typo_tokens"] = sum(1 for t in toks if t.typo_cost > 0)
    f["oov_tokens"] = sum(1 for t in toks if t.tag in ("UN", "NA") or t.oov)
    f["mean_morph_score"] = float(np.mean([t.score for t in toks])) if toks else 0.0
    f["min_morph_score"] = float(np.min([t.score for t in toks])) if toks else 0.0
    f["sent_end_period"] = sum(1 for s in sents if s[-1] in ".!?") / n_sent
    f["comma_no_space"] = len(re.findall(r"[,.](?=[가-힣])", text))
    f["space_before_punct"] = len(re.findall(r"\s[,.!?]", text))
    f["multi_punct"] = len(re.findall(r"[.!?]{2,}|~", text))
    f["jamo_only"] = len(re.findall(r"[ㄱ-ㅎㅏ-ㅣ]", text))
    f["latin"] = len(re.findall(r"[A-Za-z]", text)) / max(n_char, 1)
    f["double_space"] = len(re.findall(r" {2,}", text))

    # ---- 구체성 ----
    morphs = [(t.form, t.tag) for t in toks]
    nouns = [w for w, t in morphs if t.startswith("NN")]
    content = [w for w, t in morphs if t[:2] in ("NN", "VV", "VA", "XR", "SL", "SN")]
    f["numbers"] = len(re.findall(r"\d+", text))
    f["proper_nouns"] = sum(1 for _, t in morphs if t == "NNP")
    f["distinct_nouns"] = len(set(nouns))
    f["noun_ratio"] = len(nouns) / max(len(morphs), 1)
    f["example_markers"] = sum(text.count(m) for m in EXAMPLE)
    f["logic_markers"] = sum(text.count(m) for m in LOGIC)
    f["distinct1"] = len(set(content)) / max(len(content), 1)
    bigr = list(zip(content, content[1:]))
    f["distinct2"] = len(set(bigr)) / max(len(bigr), 1)
    f["repeat_sent"] = 1 - len(set(sents)) / n_sent
    enc = text.encode("utf-8")
    f["compress_ratio"] = len(zlib.compress(enc)) / max(len(enc), 1)
    alts = [keyword_alternatives(kw) for kw in keywords]
    f["kw_coverage"] = sum(any(a in text for a in alt) for alt in alts) / max(len(alts), 1)
    f["kw_mentions"] = sum(text.count(a) for alt in alts for a in alt) / n_sent
    pr_nouns = {t.form for t in k.tokenize(prompt) if t.tag.startswith("NN")}
    f["prompt_noun_overlap"] = len(pr_nouns & set(nouns)) / max(len(pr_nouns), 1)
    f["new_noun_ratio"] = len(set(nouns) - pr_nouns) / max(len(set(nouns)), 1)
    return f


def _init():
    kiwi()


def extract(df, workers=4):
    rows = list(zip(df.text, df.keywords, df.prompt))
    with Pool(workers, initializer=_init) as p:
        out = p.map(features, rows, chunksize=64)
    F = pd.DataFrame(out)
    F.insert(0, "id", df.id.values)
    return F


def load(split, data=Path("data"), cache=Path("cache")):
    path = cache / f"feats_{split}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    df = pd.read_json(data / f"{split}.jsonl", lines=True)
    F = extract(df)
    cache.mkdir(exist_ok=True)
    F.to_pickle(path)
    return F


if __name__ == "__main__":
    for s in sys.argv[1:] or ["train", "val", "test"]:
        F = load(s)
        print(s, F.shape)
