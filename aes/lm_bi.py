"""정방향·역방향 음절 언어 모델을 합친 양방향 띄어쓰기 탐지 특징.

글자 a, b 사이의 "틈"마다 두 모델에게 "여기에 공백이 와야 하나?"를 묻는다.
- 정방향 모델: a까지 읽고 다음이 공백일 확률 (왼쪽 문맥)
- 역방향 모델: b부터 오른쪽 끝까지 읽고 그 앞이 공백일 확률 (오른쪽 문맥)
두 확률의 logit을 더하면(전문가 곱) 양쪽 문맥을 모두 본 판단이 된다. 이것과 실제 띄어쓰기가 어긋난 틈을 센다.

    python -m aes.lm_bi      # cache/lm_bi_feats_<split>.pkl (aes.lm, aes.lm --reverse 먼저)
"""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .lm import BOS, CharLM, surprisal
from .tokenize import syllables, SPACE


def load_lm(path, V, seed):
    m = CharLM(V, seed=seed)
    z = np.load(path)
    for p, (_, v) in zip(m.params, sorted(z.items(), key=lambda kv: int(kv[0].split("_")[1]))):
        p[...] = v
    return m


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def gaps(s_ids, pf, pr, space_id):
    """s_ids: BOS 없는 음절 id 열. pf[j], pr[j]: 위치 j가 공백일 확률 (정·역방향, 없으면 nan).
    반환: 틈마다 (양방향 logit, 실제 공백 여부)."""
    out_l, out_y = [], []
    n = len(s_ids)
    j = 0
    while j < n - 1:
        if s_ids[j] == space_id:
            j += 1
            continue
        if s_ids[j + 1] == space_id:  # 공백이 있는 틈: 같은 위치 j+1
            k = j + 1
            if k + 1 < n:
                out_l.append(logit(pf[k]) + logit(pr[k]))
                out_y.append(True)
            j = k + 1
        else:  # 공백이 없는 틈: 정방향은 b 위치, 역방향은 a 위치
            out_l.append(logit(pf[j + 1]) + logit(pr[j]))
            out_y.append(False)
            j += 1
    return np.array(out_l), np.array(out_y, bool)


def err_tokens(l, y, chars):
    """양방향 모델이 강하게 어긋난다고 본 틈을 오류 토큰으로 (aes/errbag.py와 같은 꼴). chars: 공백 뺀 음절."""
    toks = []
    p = 1 / (1 + np.exp(-np.nan_to_num(l, nan=0.0)))
    for i, (pp, yy) in enumerate(zip(p, y)):
        if i + 1 >= len(chars):
            break
        a, b = chars[i], chars[i + 1]
        if pp > 0.8 and not yy:
            toks += [f"P{a}{b}", f"P{a}_", f"P_{b}", "P"]
        elif pp < 0.2 and yy:
            toks += [f"M{a}{b}", f"M{a}_", f"M_{b}", "M"]
    return " ".join(toks)


def feats(l, y):
    ok = ~np.isnan(l)
    l, y = l[ok], y[ok]
    if len(l) == 0:
        return {}
    p = 1 / (1 + np.exp(-l))
    return {
        "bi_missed_space": int(((p > 0.8) & ~y).sum()),
        "bi_extra_space": int(((p < 0.2) & y).sum()),
        "bi_missed_space_soft": float((p * ~y).sum()),
        "bi_extra_space_soft": float(((1 - p) * y).sum()),
        "bi_space_err_rate": float((((p > 0.5) != y)).mean()),
        "bi_space_nll": float(-np.mean(np.where(y, np.log(p + 1e-9), np.log(1 - p + 1e-9)))),
    }


def main(cache=Path("cache")):
    dfs = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val", "test"]}
    syl = {s: [syllables(t) for t in dfs[s].text] for s in dfs}
    cnt = Counter(t for x in syl["train"] for t in [BOS] + x)
    itos = ["<pad>", "<unk>"] + sorted(w for w, c in cnt.items() if c >= 3)
    vocab = {w: i for i, w in enumerate(itos)}
    space_id = vocab[SPACE]
    ids = {s: [np.array([vocab.get(t, 1) for t in x], np.int32) for x in syl[s]] for s in syl}
    L = 399  # aes.lm은 BOS 포함 400토큰까지 사용
    fwd = {s: [np.concatenate([[vocab[BOS]], x[:L]]).astype(np.int32) for x in ids[s]] for s in ids}
    rev = {s: [np.concatenate([[vocab[BOS]], x[::-1][:L]]).astype(np.int32) for x in ids[s]] for s in ids}
    fold = np.random.default_rng(0).integers(0, 2, len(ids["train"]))

    def probs(model_f, model_r, split, idx):
        sf = surprisal(model_f, [fwd[split][i] for i in idx], space_id)
        sr = surprisal(model_r, [rev[split][i] for i in idx], space_id)
        out = []
        for i, a, b in zip(idx, sf, sr):
            n = len(ids[split][i])
            pf = np.full(n, np.nan)
            pf[:len(a[1])] = a[1]
            pr = np.full(n, np.nan)
            m = len(b[1])
            pr[n - m:] = b[1][::-1]  # 역방향의 k번째 예측 = 원래 위치 n-1-k
            out.append((pf, pr))
        return out

    acc = {s: [] for s in ["val", "test"]}
    tr_probs = [None] * len(ids["train"])
    for k in range(2):
        mf = load_lm(cache / f"lm_fold{k}.npz", len(vocab), k)
        mr = load_lm(cache / f"lm_rev_fold{k}.npz", len(vocab), k)
        target = np.where(fold == k)[0]
        print(f"fold {k}: train {len(target)}편 채점", flush=True)
        for i, pp in zip(target, probs(mf, mr, "train", target)):
            tr_probs[i] = pp
        for s in acc:
            acc[s].append(probs(mf, mr, s, np.arange(len(ids[s]))))
    allp = {"train": tr_probs}
    for s in acc:
        allp[s] = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(*acc[s])]
    for s, pl in allp.items():
        rows, docs = [], []
        for i, (pf, pr) in enumerate(pl):
            l, y = gaps(ids[s][i], pf, pr, space_id)
            rows.append(feats(l, y))
            docs.append(err_tokens(l, y, [c for c in syl[s][i] if c != SPACE]))
        pd.to_pickle(docs, cache / f"lmerrdocs_{s}.pkl")
        F = pd.DataFrame(rows).fillna(0)
        F.insert(0, "id", dfs[s].id.values)
        F.to_pickle(cache / f"lm_bi_feats_{s}.pkl")
        if s == "val":
            for c in F.columns[1:]:
                print(f"  {c:22s} corr expr {np.corrcoef(F[c], dfs[s].expression_2)[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
