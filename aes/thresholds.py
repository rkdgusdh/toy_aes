"""반올림 경계 조정.

evaluate.py는 예측을 0.5 단위로 반올림해 1–5 정수로 만든다. 회귀 모델은 평균 쪽으로 몰린 예측을 내므로
양 끝 점수(1, 5)가 잘 안 나오고 QWK가 손해를 본다. val에서 경계 c1<c2<c3<c4를 찾고,
경계가 1.5, 2.5, 3.5, 4.5로 가도록 예측을 구간별 선형 변환해 제출한다. (val만 쓰므로 규칙 위반이 아니다.)
"""
import numpy as np

from evaluate import qwk

TARGET = np.array([1.5, 2.5, 3.5, 4.5])


def classify(p, cuts):
    return 1 + np.searchsorted(np.asarray(cuts), p, side="right")


def mean_qwk(c, raters):
    return np.mean([qwk(c, raters[:, j]) for j in range(raters.shape[1])])


def fit_cuts(p, raters, iters=3, grid=np.linspace(-0.6, 0.6, 49)):
    """좌표 탐색으로 각 경계를 차례로 움직여 평균 QWK를 최대화."""
    cuts = TARGET.copy()
    best = mean_qwk(classify(p, cuts), raters)
    for _ in range(iters):
        for k in range(4):
            for d in grid:
                c = cuts.copy()
                c[k] = TARGET[k] + d
                if np.any(np.diff(c) <= 0.05):
                    continue
                q = mean_qwk(classify(p, c), raters)
                if q > best + 1e-9:
                    best, cuts = q, c
    return cuts, best


def apply_cuts(p, cuts):
    """경계 cuts가 1.5..4.5에 오도록 구간별 선형 변환 (단조 증가라 순위는 그대로)."""
    xs = np.concatenate([[min(p.min(), cuts[0]) - 1], cuts, [max(p.max(), cuts[-1]) + 1]])
    ys = np.concatenate([[TARGET[0] - (cuts[0] - xs[0])], TARGET, [TARGET[-1] + (xs[-1] - cuts[-1])]])
    return np.clip(np.interp(p, xs, ys), 1, 5)


def cross_fit_gain(p, raters, seed=0):
    """val을 반으로 나눠 한쪽에서 경계를 찾고 다른 쪽에서 평가 (서로 바꿔 평균).
    경계 조정의 이득을 val 과적합 없이 추정한다."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(p))
    halves = [idx[: len(p) // 2], idx[len(p) // 2:]]
    before, after = [], []
    for a, b in [(0, 1), (1, 0)]:
        A, B = halves[a], halves[b]
        cuts, _ = fit_cuts(p[A], raters[A])
        before.append(mean_qwk(classify(p[B], TARGET), raters[B]))
        after.append(mean_qwk(classify(p[B], cuts), raters[B]))
    return float(np.mean(before)), float(np.mean(after))
