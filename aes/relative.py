"""지시문 내 상대 특징.

구체성은 "이 지시문에 대한 글치고" 얼마나 자세한가의 문제다. 같은 300자라도 짧게 답하는 수학 지시문과
길게 쓰는 사회 지시문은 의미가 다르다. 그래서 몇몇 특징을 같은 지시문 글들 사이의 z-점수와 백분위로 바꾼다.

정답은 쓰지 않는다. 같은 분할(train/val/test) 안에서 같은 prompt_id의 글들만으로 계산하므로,
처음 보는 지시문도 그 지시문의 다른 글들(입력)만 있으면 계산된다. (test 글 본문을 비지도로 쓴다는 점은 보고서에 명시)

    python -m aes.relative     # cache/rel_feats_<split>.pkl
"""
import pandas as pd

COLS = {
    "feats": ["log_chars", "log_sents", "chars_per_sent", "distinct_nouns", "numbers", "proper_nouns",
              "example_markers", "logic_markers", "kw_coverage", "kw_mentions", "distinct1", "compress_ratio",
              "prompt_noun_overlap", "new_noun_ratio", "sp_rate", "misspell"],
    "w2v": ["w2v_prompt_sim", "w2v_spread", "w2v_new_related"],
    "lm": ["lm_mean_nll", "lm_max_nll"],
}


def main():
    for s in ["train", "val", "test"]:
        df = pd.read_json(f"data/{s}.jsonl", lines=True)[["id", "prompt_id"]]
        F = df.copy()
        for block, cols in COLS.items():
            B = pd.read_pickle(f"cache/{block}_feats_{s}.pkl" if block != "feats" else f"cache/feats_{s}.pkl")
            F = F.merge(B[["id"] + cols], on="id")
        out = pd.DataFrame({"id": F.id})
        cols = [c for cs in COLS.values() for c in cs]
        g = F.groupby("prompt_id")[cols]
        z = (F[cols] - g.transform("mean")) / (g.transform("std") + 1e-6)
        pct = g.rank(pct=True)
        for c in cols:
            out[f"rel_z_{c}"] = z[c].fillna(0).values
            out[f"rel_pct_{c}"] = pct[c].fillna(0.5).values
        out = out.set_index("id").loc[df.id].reset_index()
        out.to_pickle(f"cache/rel_feats_{s}.pkl")
        print(s, out.shape)


if __name__ == "__main__":
    main()
