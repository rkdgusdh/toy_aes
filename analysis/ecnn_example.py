"""오류 위치 CNN이 글자마다 낸 오류 확률을 예시 글에 표시 (보고서 그림용).

    python analysis/ecnn_example.py     # runs/ecnn_example.json (글자, 띄어쓰기, 확률)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aes.errcnn as ec  # noqa: E402
from aes.features import spacing_pattern  # noqa: E402

dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val"]}
vocab = ec.build_vocab(dfs["train"].text)
ec.V = len(vocab)
ext = {s: pd.read_pickle(f"cache/ecnn_ch_{s}.pkl") for s in dfs}
docs = {s: ec.encode(dfs[s].text, vocab, ext[s]) for s in dfs}
y = dfs["train"].expression_2.to_numpy(np.float32)
m = ec.train(docs["train"], y, epochs=6, seed=100, val=(docs["val"], dfs["val"].expression_2.to_numpy()))
out = []
v = dfs["val"]
for i in range(len(v)):
    _, pr, _ = m.forward([docs["val"][i]])
    out.append(float(pr.sum()))
v["S"] = out
print(v.groupby("expression_2").S.mean().round(2))
ex = []
for i in v.index[(v.text.str.len() < 200)][:400]:
    _, pr, _ = m.forward([docs["val"][i]])
    c, b = spacing_pattern(v.text[i])
    ex.append({"id": v.id[i], "score": float(v.expression_2[i]), "chars": c, "space": [bool(x) for x in b],
               "p": [round(float(x), 3) for x in pr], "S": float(pr.sum())})
json.dump({"by_score": v.groupby("expression_2").S.mean().round(3).to_dict(), "examples": ex},
          open("runs/ecnn_example.json", "w"), ensure_ascii=False)
