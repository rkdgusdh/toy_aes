"""지시문 메타데이터 특징: 학년(순서), 중학생 여부, 수준(상/중/하), 과목 원-핫.

채점자는 학년을 보고 기대치를 바꾼다 (train 평균: 구체성 초등 2.97~2.99 vs 중학 3.22~3.24,
어법은 반대로 초등 4.01~4.10 vs 중학 3.69~3.87). 처음 보는 지시문에도 메타데이터는 있다.

    python -m aes.meta    # cache/meta_feats_<split>.pkl
"""
import pandas as pd

GRADES = ["초5", "초6", "중1", "중2", "중3"]
LEVELS = ["상", "중", "하"]
SUBJECTS = ["과학", "국어", "사회", "수학"]


def meta(df):
    out = pd.DataFrame({"id": df.id})
    out["meta_grade"] = df.grade.map(GRADES.index).astype(float)
    out["meta_middle"] = df.grade.str.startswith("중").astype(float)
    for v in LEVELS:
        out[f"meta_level_{v}"] = (df.level == v).astype(float)
    for v in SUBJECTS:
        out[f"meta_subj_{v}"] = (df.subject == v).astype(float)
    return out


if __name__ == "__main__":
    for s in ["train", "val", "test"]:
        meta(pd.read_json(f"data/{s}.jsonl", lines=True)).to_pickle(f"cache/meta_feats_{s}.pkl")
