"""기준선 세 가지를 train으로 학습하고 val, test에서 평가한다.

    python baseline.py [--data data] [--out runs/baseline]

    constant   학습 세트 평균
    surface    표면 특징 6개 + Ridge 회귀 (특성마다 따로)
    tfidf      문자 1–3-gram TF-IDF + Ridge 회귀 (특성마다 따로)

예측은 --out/<모델>_<분할>.csv (id, expression_2, content_2)로 저장한다.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from evaluate import TRAITS, score_subsets, table

SPLITS = ["val", "test"]


def surface_features(text: str) -> list:
    """글자 수, 문장 수, 문장당 글자 수, 어절 다양도, 반복 문장 비율, 숫자 개수."""
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text) if x.strip()]
    words = text.split()
    n_sent = max(len(sents), 1)
    return [
        np.log1p(len(text)),
        np.log1p(n_sent),
        len(text) / n_sent,
        len(set(words)) / max(len(words), 1),
        1 - len(set(sents)) / n_sent,          # 같은 문장이 되풀이된 비율
        len(re.findall(r"\d+", text)),
    ]


def surface_matrix(df):
    return np.array([surface_features(t) for t in df.text], float)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs/baseline"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train = pd.read_json(args.data / "train.jsonl", lines=True)
    sets = {s: pd.read_json(args.data / f"{s}.jsonl", lines=True)
            for s in SPLITS if (args.data / f"{s}.jsonl").exists()}

    preds = {"constant": {}, "surface": {}, "tfidf": {}}
    for s, df in sets.items():
        preds["constant"][s] = pd.DataFrame({"id": df.id, **{t: train[t].mean() for t in TRAITS}})

    scaler = StandardScaler().fit(surface_matrix(train))
    F = scaler.transform(surface_matrix(train))
    surf = {t: Ridge(alpha=1.0).fit(F, train[t]) for t in TRAITS}
    for s, df in sets.items():
        Fs = scaler.transform(surface_matrix(df))
        preds["surface"][s] = pd.DataFrame({"id": df.id, **{t: np.clip(m.predict(Fs), 1, 5) for t, m in surf.items()}})

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=5, sublinear_tf=True, max_features=200_000)
    X = vec.fit_transform(train.text)
    models = {t: Ridge(alpha=3.0).fit(X, train[t]) for t in TRAITS}
    for s, df in sets.items():
        Xs = vec.transform(df.text)
        preds["tfidf"][s] = pd.DataFrame({"id": df.id, **{t: np.clip(m.predict(Xs), 1, 5) for t, m in models.items()}})

    for name, by_split in preds.items():
        for s, p in by_split.items():
            p.to_csv(args.out / f"{name}_{s}.csv", index=False)

    for s, df in sets.items():
        print(f"\n[{s}] {len(df):,}편")
        print(table({name: score_subsets(df, by_split[s]) for name, by_split in preds.items()}))
    print(f"\n예측 -> {args.out}/")


if __name__ == "__main__":
    main()
