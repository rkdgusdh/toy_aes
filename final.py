"""최종 예측 만들기.

1. 기본 모델: MLP, 특성마다 따로, 시드 5개 평균
   - expression_2: 손 특징 + 정방향 LM + 역방향 LM + 양방향 띄어쓰기 + word2vec + TF-IDF (v2, 12/9 추가)
   - content_2: 손 특징 + 정방향 LM + word2vec + TF-IDF (역방향·양방향은 구체성에 도움이 안 됨)
2. 지시문 인지 라우팅: content_2는 train에 없는 지시문(처음 보는 지시문)의 글에 TF-IDF를 뺀 모델을 쓴다.
   지시문 단위 교차검증에서 TF-IDF가 처음 보는 지시문의 구체성 예측을 해쳤기 때문 (0.200 → 0.168).
   "train에 있던 지시문인가"는 정답 없이 prompt_id만으로 알 수 있다.
3. 반올림 경계: 모델마다 val에서 찾은 경계로 변환 (aes/thresholds.py)

기준선도 같은 경계 조정을 한 버전을 함께 만든다 (공정한 비교용).

    python train_mlp.py --input feats+lm+w2v+tfidf --separate --seeds 5
    python train_mlp.py --input feats+lm+w2v --separate --seeds 5
    python train_mlp.py --input feats+lm+rev+bi+w2v+tfidf --separate --seeds 5
    python final.py          # runs/final_<분할>.csv, runs/tfidf_cut_<분할>.csv
    python final.py --v1     # 역방향·양방향 없는 첫 최종 모델 (runs/final_v1_<분할>.csv)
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


def main():
    import sys
    v1 = "--v1" in sys.argv
    tag = "final_v1" if v1 else "final"
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train"] + SPLITS}
    seen_prompts = set(dfs["train"].prompt_id)
    cuts_log = {}
    full = with_cuts("mlp_feats+lm+w2v+tfidf_sep", dfs, cuts_log)
    if not v1:
        expr = with_cuts("mlp_feats+lm+rev+bi+w2v+tfidf_sep", dfs, cuts_log)
        for s in SPLITS:
            full[s]["expression_2"] = expr[s]["expression_2"]
    no_tfidf = with_cuts("mlp_feats+lm+w2v_sep", dfs, cuts_log)
    base = with_cuts("baseline/tfidf", dfs, cuts_log)
    for s in SPLITS:
        new_prompt = ~dfs[s].prompt_id.isin(seen_prompts).to_numpy()
        p = full[s].copy()
        p.loc[new_prompt, "content_2"] = no_tfidf[s].loc[new_prompt, "content_2"].values
        p.reset_index().to_csv(f"runs/{tag}_{s}.csv", index=False)
        base[s].reset_index().to_csv(f"runs/tfidf_cut_{s}.csv", index=False)
        print(f"{s}: 처음 보는 지시문의 글 {new_prompt.sum()}편에 TF-IDF 없는 구체성 모델 사용")
    json.dump(cuts_log, open(f"runs/{tag}_cuts.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(cuts_log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
