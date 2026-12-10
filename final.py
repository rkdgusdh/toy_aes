"""최종 예측 만들기.

1. 기본 모델: NumPy MLP, 특성마다 따로, 시드 5개 평균. 버전별 입력은 아래 VERSIONS 참고
2. 지시문 인지 라우팅: train에 없는 지시문(처음 보는 지시문)의 글은 다른 모델로 예측한다.
   지시문 단위 교차검증에서 지시문별 어휘를 외우는 입력(TF-IDF, 글 단위 교차 예측)이 처음 보는 지시문에서
   과신하거나 해가 됐기 때문. "train에 있던 지시문인가"는 정답 없이 prompt_id만으로 알 수 있다.
3. 반올림 경계: 모델마다 val에서 찾은 경계로 변환 (aes/thresholds.py)

기준선도 같은 경계 조정을 한 버전을 함께 만든다 (공정한 비교용).

    python train_mlp.py --input feats+lm+w2v+tfidf --separate --seeds 5
    python train_mlp.py --input feats+lm+w2v --separate --seeds 5
    python train_mlp.py --input feats+lm+rev+bi+w2v+tfidf --separate --seeds 5
    python -m aes.stack && python -m aes.relative
    python train_mlp.py --input feats+lm+rev+bi+w2v+tfidf+stack+rel --separate --loss ce --seeds 5
    python train_mlp.py --input feats+lm+w2v+stackg --separate --seeds 5
    python -m aes.lm_bi && python -m aes.errbag   # 오류 종류 주머니 (lm_bi가 양방향 오류 토큰도 저장)
    python train_mlp.py --input feats+lm+rev+bi+w2v+tfidf+stack+berr+rel --separate --loss ce --seeds 5
    python train_mlp.py --input feats+lm+w2v+stackg+errg --separate --seeds 5
    python final.py          # v9 -> runs/final_<분할>.csv, runs/tfidf_cut_<분할>.csv
    python final.py --v8     # 이전 버전 (runs/final_v8_<분할>.csv), --v1, --v2도 같음
"""
import json

import numpy as np
import pandas as pd

from aes.thresholds import fit_cuts, apply_cuts
from evaluate import TRAITS

SPLITS = ["val", "test"]


def load(name, s, df):
    return pd.read_csv(f"runs/{name}_{s}.csv").set_index("id").loc[df.id]


def with_cuts(name, dfs, cuts_log):
    """val에서 특성별 경계를 찾아 val·test 예측에 적용."""
    val = load(name, "val", dfs["val"])
    out = {s: load(name, s, dfs[s]).copy() for s in SPLITS}
    for t in TRAITS:
        r = np.array(dfs["val"][t + "_raters"].tolist())
        cuts, q = fit_cuts(val[t].values, r)
        cuts_log[f"{name}/{t}"] = {"cuts": cuts.round(3).tolist(), "val_qwk_after": round(q, 4)}
        for s in SPLITS:
            out[s][t] = apply_cuts(out[s][t].values, cuts)
    return out


VERSIONS = {
    # 이름: (본 지시문 모델 {특성: 실행 이름}, 처음 보는 지시문 모델 {특성: 실행 이름})
    "v1": ({"expression_2": "mlp_feats+lm+w2v+tfidf_sep", "content_2": "mlp_feats+lm+w2v+tfidf_sep"},
           {"content_2": "mlp_feats+lm+w2v_sep"}),
    "v2": ({"expression_2": "mlp_feats+lm+rev+bi+w2v+tfidf_sep", "content_2": "mlp_feats+lm+w2v+tfidf_sep"},
           {"content_2": "mlp_feats+lm+w2v_sep"}),
    # v3: 스태킹(희소 TF-IDF Ridge 교차 예측) + 지시문 내 상대 특징 + 채점자 분포 소프트 라벨 분류.
    #     처음 보는 지시문은 지시문 단위 교차 예측으로 만든 스태킹 특징(stackg)으로 학습한 모델
    "v3": ({t: "mlp_feats+lm+rev+bi+w2v+tfidf+stack+rel_sep_ce" for t in TRAITS},
           {t: "mlp_feats+lm+w2v+stackg_sep" for t in TRAITS}),
    # v4: + 오류 종류 주머니 스태킹 (Kiwi 띄어쓰기 교정 + 양방향 언어 모델이 찾은 오류 틈 토큰의 희소 Ridge)
    "v4": ({t: "mlp_feats+lm+rev+bi+w2v+tfidf+stack+berr+rel_sep_ce" for t in TRAITS},
           {t: "mlp_feats+lm+w2v+stackg+errg_sep" for t in TRAITS}),
    # v5: seen 지시문 구체성에 같은 지시문 kNN 이웃 점수 + 키워드 의미 커버리지(c2) 추가. unseen은 v4 그대로
    "v5": ({"expression_2": "mlp_feats+lm+rev+bi+w2v+tfidf+stack+berr+rel_sep_ce",
            "content_2": "mlp_feats+lm+rev+bi+w2v+tfidf+stack+berr+rel+c2_sep_ce"},
           {t: "mlp_feats+lm+w2v+stackg+errg_sep" for t in TRAITS}),
    # v6: 어법의 오류 주머니 개선 (+맞춤법 오타 교정 토큰, +오류 틈 앞뒤 품사 문맥). 구체성은 v5 그대로
    "v6": ({"expression_2": "mlp_feats+lm+rev+bi+w2v+tfidf+stack+ctberr+rel+c2_sep_ce",
            "content_2": "mlp_feats+lm+rev+bi+w2v+tfidf+stack+berr+rel+c2_sep_ce"},
           {"expression_2": "mlp_feats+lm+w2v+stackg+ctberrg_sep",
            "content_2": "mlp_feats+lm+w2v+stackg+errg_sep"}),
    # v7: 처음 보는 지시문의 어법에 n-gram 띄어쓰기 모델(aes/spgram.py) 추가. 지시문 교차검증 0.586 -> 0.627 (5겹 모두 향상)
    "v7": ({"expression_2": "mlp_feats+lm+rev+bi+w2v+tfidf+stack+ctberr+rel+c2_sep_ce",
            "content_2": "mlp_feats+lm+rev+bi+w2v+tfidf+stack+berr+rel+c2_sep_ce"},
           {"expression_2": "mlp_feats+lm+w2v+stackg+ctberrg+spg_sep",
            "content_2": "mlp_feats+lm+w2v+stackg+errg_sep"}),
    # v8: 처음 보는 지시문 모델에 대조 n-gram 맞춤법 특징(aes/cgram.py) 추가, 구체성도 같은 모델로.
    #     지시문 교차검증 어법 0.627 -> 0.642, 구체성 0.202 -> 0.215
    "v8": ({"expression_2": "mlp_feats+lm+rev+bi+w2v+tfidf+stack+ctberr+rel+c2_sep_ce",
            "content_2": "mlp_feats+lm+rev+bi+w2v+tfidf+stack+berr+rel+c2_sep_ce"},
           {t: "mlp_feats+lm+w2v+stackg+ctberrg+spg+cg_sep" for t in TRAITS}),
    # v9: 어법에 오류 위치 탐지 NumPy CNN(aes/errcnn.py) 스태킹. seen val 0.759 -> 0.766, unseen 지시문 교차검증 0.642 -> 0.651
    "v9": ({"expression_2": "mlp_feats+lm+rev+bi+w2v+tfidf+stack+ctberr+ecnnch+rel+c2_sep_ce",
            "content_2": "mlp_feats+lm+rev+bi+w2v+tfidf+stack+berr+rel+c2_sep_ce"},
           {"expression_2": "mlp_feats+lm+w2v+stackg+ctberrg+spg+cg+ecnn2g_sep",
            "content_2": "mlp_feats+lm+w2v+stackg+ctberrg+spg+cg_sep"}),
}
LATEST = "v9"


def main():
    import sys
    ver = next((a.lstrip("-") for a in sys.argv[1:] if a.lstrip("-") in VERSIONS), LATEST)
    tag = "final" if ver == LATEST else f"final_{ver}"
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train"] + SPLITS}
    seen_prompts = set(dfs["train"].prompt_id)
    cuts_log = {}
    seen_m, new_m = VERSIONS[ver]
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = with_cuts(name, dfs, cuts_log)
        return cache[name]

    base = with_cuts("baseline/tfidf", dfs, cuts_log)
    for s in SPLITS:
        new_prompt = ~dfs[s].prompt_id.isin(seen_prompts).to_numpy()
        p = pd.DataFrame(index=dfs[s].id)
        for t in TRAITS:
            p[t] = get(seen_m[t])[s][t].values
            if t in new_m:
                p.loc[new_prompt, t] = get(new_m[t])[s].loc[new_prompt, t].values
        p.reset_index().to_csv(f"runs/{tag}_{s}.csv", index=False)
        base[s].reset_index().to_csv(f"runs/tfidf_cut_{s}.csv", index=False)
        print(f"{ver} {s}: 처음 보는 지시문의 글 {new_prompt.sum()}편은 {sorted(new_m)} 를 다른 모델로")
    json.dump(cuts_log, open(f"runs/{tag}_cuts.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
