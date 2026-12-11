"""LSTM+어텐션 회귀기의 어텐션 가중치를 오류 위치 CNN의 글자별 오류 확률과 같은 글에서 비교 (보고서 그림용).

    python analysis/attn_example.py [글 id]   # runs/attn_example.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aes.models import LSTMRegressor  # noqa: E402
from train_lstm import load_tokens, encode  # noqa: E402

name = "runs/lstm_syllable_attn_feats+lm+tfidf"
meta = pickle.load(open(f"{name}_meta.pkl", "rb"))
vocab, a = meta["vocab"], meta["args"]
P = list(np.load(f"{name}.npz").values())
extra_dim = P[-4].shape[0] - 2 * a["hidden"]  # fc1 입력 = 풀링(2*H) + extra
m = LSTMRegressor(len(vocab), a["emb"], a["hidden"], a["mlp"], 2, "attn", extra_dim, a["dropout"], a["seed"])
for p, v in zip(m.params, P):
    p[...] = v

val = pd.read_json("data/val.jsonl", lines=True)
toks = load_tokens("val", val, "syllable")
ids = encode(toks, vocab, a["max_len"])
cnn = {e["id"]: e for e in json.load(open("runs/ecnn_example.json"))["examples"]}
want = sys.argv[1:] or list(cnn)
out, stats = [], []
for i in val.index[val.id.isin(want)]:
    x = ids[i][None, :]
    m.predict(x, np.ones_like(x, bool), np.zeros((1, extra_dim), np.float32))
    w = m.attention()[0]  # (2, T): 어법, 구체성 query. 균등(1/T)의 몇 배인지로 저장
    e = cnn[val.id[i]]
    t = [s for s in toks[i] if s.strip() and s != "▁"]
    keep = [j for j, s in enumerate(toks[i][:len(w[0])]) if s.strip() and s != "▁"]
    wa = w[0][keep]
    n = min(len(wa), len(e["p"]))
    r = float(np.corrcoef(wa[:n], e["p"][:n])[0, 1]) if n > 2 else float("nan")
    stats.append(r)
    out.append({"id": val.id[i], "chars": t[:n], "attn_rel": [round(float(x), 3) for x in wa[:n] * len(w[0])],
                "p_cnn": e["p"][:n], "corr": r, "max_rel": float(w[0].max() * len(w[0])), "min_rel": float(w[0].min() * len(w[0]))})
mx = [o["max_rel"] for o in out]
mn = [o["min_rel"] for o in out]
print(f"{len(stats)}편, 어텐션-CNN 상관 중앙값 {np.nanmedian(stats):.3f}, 최대 가중치/균등 중앙값 {np.median(mx):.2f}, 최소/균등 {np.median(mn):.2f}")
json.dump(out, open("runs/attn_example.json", "w"), ensure_ascii=False)
