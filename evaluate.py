"""예측 파일을 정답과 비교해 특성별 지표를 출력한다.

    python evaluate.py --pred runs/my_test.csv --gold data/test.jsonl

예측 파일: CSV, 열은 id, expression_2, content_2 (실수 가능, 1–5).

지표 (특성마다):
    qwk    반올림한 예측(1–5 정수)과 각 채점자 점수의 QWK, 두 채점자 평균. 주 지표.
    mse    예측과 두 채점자 평균 점수의 평균 제곱 오차 (반올림 전 예측).
    exact  반올림한 예측이 두 채점자 평균을 반올림한 값과 같은 비율.
    human  채점자 1 대 채점자 2의 QWK (참고용 상한).

정답 파일에 unseen 열이 있으면(test) 전체(all)와 학습한 지시문(seen), 처음 보는 지시문(unseen)을 따로 낸다.
--ci N을 주면 글을 N번 복원 추출해 qwk의 95% 신뢰구간(qwk_lo, qwk_hi)도 낸다.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

TRAITS = ["expression_2", "content_2"]
LABELS = [1, 2, 3, 4, 5]


def to_int(p):
    return np.clip(np.floor(np.asarray(p, float) + 0.5), 1, 5).astype(int)


def qwk(a, b):
    return cohen_kappa_score(np.asarray(a, int), np.asarray(b, int), weights="quadratic", labels=LABELS)


def load_gold(path):
    return pd.read_json(path, lines=True)


def score(gold: pd.DataFrame, pred: pd.DataFrame, n_boot: int = 0, seed: int = 0) -> dict:
    """gold: prepare.py가 만든 행(정답 포함), pred: id + 특성 열. 특성별 지표 dict.
    n_boot > 0이면 qwk의 부트스트랩 95% 신뢰구간(qwk_lo, qwk_hi)을 더한다."""
    missing = set(gold.id) - set(pred.id)
    if missing:
        raise ValueError(f"예측이 없는 글 {len(missing)}편 (예: {sorted(missing)[:3]})")
    p = pred.drop_duplicates("id").set_index("id").loc[gold.id]
    out = {}
    for t in TRAITS:
        if t not in p:
            continue
        y = gold[t].to_numpy(float)
        r = np.array(gold[t + "_raters"].tolist(), float)
        yhat = p[t].to_numpy(float)
        if np.isnan(yhat).any():
            raise ValueError(f"{t} 예측에 빈 값이 있습니다")
        c = to_int(yhat)
        out[t] = {
            "qwk": float(np.mean([qwk(c, r[:, i]) for i in range(r.shape[1])])),
            "mse": float(np.mean((np.clip(yhat, 1, 5) - y) ** 2)),
            "exact": float(np.mean(c == to_int(y))),
            "human": float(qwk(r[:, 0], r[:, 1])),
        }
        if n_boot:
            rng = np.random.default_rng(seed)
            ks = []
            for _ in range(n_boot):
                i = rng.integers(0, len(c), len(c))
                ks.append(np.mean([qwk(c[i], r[i, j]) for j in range(r.shape[1])]))
            out[t]["qwk_lo"], out[t]["qwk_hi"] = (float(x) for x in np.nanpercentile(ks, [2.5, 97.5]))
    return out


def score_subsets(gold: pd.DataFrame, pred: pd.DataFrame, n_boot: int = 0) -> dict:
    """{all, seen, unseen: score()}. unseen 열이 없으면 all만."""
    out = {"all": score(gold, pred, n_boot)}
    if "unseen" in gold:
        for name, mask in (("seen", ~gold.unseen.astype(bool)), ("unseen", gold.unseen.astype(bool))):
            if mask.any():
                out[name] = score(gold[mask].reset_index(drop=True), pred, n_boot)
    return out


def table(results: dict) -> str:
    """{모델 이름: score_subsets() 결과} -> 보기 좋은 표 문자열."""
    rows = []
    for name, by_subset in results.items():
        for subset, res in by_subset.items():
            for t, m in res.items():
                rows.append({"model": name, "subset": subset, "trait": t, **m})
    return pd.DataFrame(rows).round(3).to_string(index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred", required=True, help="예측 CSV (id, expression_2, content_2)")
    ap.add_argument("--gold", required=True, help="정답 JSONL (prepare.py 출력)")
    ap.add_argument("--ci", type=int, default=0, metavar="N", help="부트스트랩 반복 수 (예: 1000). 주면 qwk의 95%% 신뢰구간도 출력")
    ap.add_argument("--json", action="store_true", help="결과를 JSON으로 출력")
    args = ap.parse_args()
    gold = load_gold(args.gold)
    if TRAITS[0] not in gold:
        sys.exit(f"{args.gold}에 정답 열이 없습니다")
    res = score_subsets(gold, pd.read_csv(args.pred), n_boot=args.ci)
    print(json.dumps(res, indent=1) if args.json else table({args.pred: res}))


if __name__ == "__main__":
    main()
