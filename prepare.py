"""AI Hub 서술형 글쓰기 평가 데이터(71818)를 toy 과제용 train / val / test JSONL로 나눈다.

    python prepare.py --data <71818 폴더> [--out data]

--data 아래의 라벨 JSON(압축을 푼 *.json)과 라벨 zip(02.라벨링데이터/*.zip)을 모두 읽는다.
경로에 Training이 있으면 AI Hub Training, Validation이 있으면 AI Hub Validation으로 본다.

분할:
    1. 지시문 60개 중 holdout_prompts개(기본 6)를 과목마다 고르게 골라 학습에서 뺀다.
    2. AI Hub Training 중 나머지 지시문의 글 -> train, val (무작위 val_frac)
       따로 뺀 지시문의 Training 글은 쓰지 않는다.
    3. AI Hub Validation 전체 -> test. 따로 뺀 지시문의 글은 unseen = true.
    4. train에 val/test와 본문이 같은 글이 있으면 train에서 뺀다.

출력 (--out, 기본 data/): train.jsonl, val.jsonl, test.jsonl, stats.json
"""
import argparse
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

TRAITS = ["expression_2", "content_2"]
SEED = 42


# ---------- 읽기 ----------

def decode(raw: bytes) -> dict:
    for enc in ("utf-8-sig", "cp949"):
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raise ValueError("JSON을 읽을 수 없음 (utf-8, cp949 모두 실패)")


def split_of(path: str):
    if "Training" in path or "/TL_" in path or path.startswith("TL_"):
        return "Training"
    if "Validation" in path or "/VL_" in path or path.startswith("VL_"):
        return "Validation"
    return None


def iter_labels(root: Path):
    """(split, 파일 이름, 라벨 dict). split은 경로에서 판단한다."""
    for p in sorted(root.rglob("*")):
        if p.suffix == ".json" and p.is_file():
            s = split_of(str(p))
            if s:
                yield s, p.name, decode(p.read_bytes())
        elif p.suffix == ".zip" and p.is_file():
            with zipfile.ZipFile(p) as z:
                for n in sorted(z.namelist()):
                    if n.endswith(".json"):
                        s = split_of(str(p) + "/" + n)
                        if s:
                            yield s, Path(n).name, decode(z.read(n))


def parse_keywords(s) -> list:
    if isinstance(s, list):
        return [str(k).strip() for k in s if str(k).strip()]
    s = (s or "").strip().strip("[]")
    return [k.strip() for k in s.split(",") if k.strip()]


def record(label: dict, name: str) -> dict:
    q, a = label["essay_question"], label["essay_answer"]
    ana = label["score"]["personal"]["analytic"]
    rec = {
        "id": Path(name).stem,
        "question_id": q.get("id"),
        "subject": q.get("subject"),
        "grade": q.get("grade"),
        "level": q.get("level"),
        "topic": q.get("topic"),
        "prompt": q["prompt"].strip(),
        "keywords": parse_keywords(q.get("keyword")),
        "text": a["text"].strip(),
    }
    for t in TRAITS:
        r = [float(x) for x in ana[t]["score"]]
        rec[t] = sum(r) / len(r)
        rec[t + "_raters"] = r
    return rec


# ---------- 분할 ----------

def prompt_key(rec):
    return hashlib.md5(rec["prompt"].encode("utf-8")).hexdigest()


def choose_holdout(prompts: dict, n: int, rng: random.Random) -> set:
    """과목마다 돌아가며 n개 문항을 고른다 (특정 과목에 몰리지 않게)."""
    by_subj = defaultdict(list)
    for k, info in sorted(prompts.items(), key=lambda kv: kv[1]["prompt_id"]):
        by_subj[info["subject"]].append(k)
    for v in by_subj.values():
        rng.shuffle(v)
    out, subjects = [], sorted(by_subj)
    while len(out) < n and any(by_subj.values()):
        for s in subjects:
            if by_subj[s] and len(out) < n:
                out.append(by_subj[s].pop())
    return set(out)


# ---------- 통계 ----------

def qwk(a, b, lo=1, hi=5):
    """정수 점수 두 벌의 Quadratic Weighted Kappa (의존성 없이)."""
    k = hi - lo + 1
    O = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        O[int(x) - lo][int(y) - lo] += 1
    n = len(a)
    ra = [sum(r) for r in O]
    cb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * O[i][j]
            den += w * ra[i] * cb[j] / n
    return 1 - num / den if den else 0.0


def stats(rows):
    if not rows:
        return {"n": 0}
    out = {"n": len(rows), "prompts": len({r["prompt_id"] for r in rows})}
    for t in TRAITS:
        if t + "_raters" not in rows[0]:
            continue
        r1 = [r[t + "_raters"][0] for r in rows]
        r2 = [r[t + "_raters"][1] for r in rows]
        out[t] = {
            "mean": round(sum(r[t] for r in rows) / len(rows), 3),
            "dist": dict(sorted(Counter(r[t] for r in rows).items())),
            "rater_exact": round(sum(x == y for x, y in zip(r1, r2)) / len(rows), 3),
            "rater_qwk": round(qwk(r1, r2), 3),
        }
    return out


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, type=Path, help="71818 데이터 폴더 (Training/Validation 라벨 JSON 또는 zip 포함)")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--holdout_prompts", type=int, default=6, help="학습에서 통째로 뺄 지시문 수 (기본 6, 전체 60개 중 10%%)")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rows, skipped = {"Training": [], "Validation": []}, 0
    for split, name, label in iter_labels(args.data):
        try:
            rows[split].append(record(label, name))
        except (KeyError, TypeError, ValueError, IndexError) as e:
            skipped += 1
            print(f"skip {name}: {e!r}", file=sys.stderr)
    print(f"read Training {len(rows['Training']):,}, Validation {len(rows['Validation']):,} (skipped {skipped})")
    if not rows["Training"] or not rows["Validation"]:
        sys.exit("Training 또는 Validation 라벨을 찾지 못했습니다. --data 경로를 확인하세요.")
    everything = rows["Training"] + rows["Validation"]

    dup = [k for k, c in Counter(r["id"] for r in everything).items() if c > 1]
    if dup:
        sys.exit(f"id가 겹칩니다: {dup[:5]} ...")

    # 지시문(본문 텍스트) 단위 id: 과목, 학년, 지시문 순으로 P01, P02, ...
    prompts = {}
    for r in everything:
        prompts.setdefault(prompt_key(r), {"subject": r["subject"], "grade": r["grade"], "prompt": r["prompt"]})
    for i, k in enumerate(sorted(prompts, key=lambda k: (str(prompts[k]["subject"]), str(prompts[k]["grade"]), prompts[k]["prompt"])), 1):
        prompts[k]["prompt_id"] = f"P{i:02d}"
    for r in everything:
        r["prompt_id"] = prompts[prompt_key(r)]["prompt_id"]
    train_prompts = {prompt_key(r) for r in rows["Training"]}
    print(f"prompts: {len(train_prompts)} in Training, {len(prompts)} in all")

    holdout = choose_holdout({k: prompts[k] for k in train_prompts}, args.holdout_prompts, rng)
    seen = train_prompts - holdout

    # train / val: Training 중 따로 빼지 않은 지시문의 글
    tr = [r for r in rows["Training"] if prompt_key(r) in seen]
    rng.shuffle(tr)
    n_val = round(len(tr) * args.val_frac)
    val, train = sorted(tr[:n_val], key=lambda r: r["id"]), sorted(tr[n_val:], key=lambda r: r["id"])
    # test: Validation 전체, 학습에 없는 지시문은 unseen
    test = sorted(rows["Validation"], key=lambda r: r["id"])
    for r in test:
        r["unseen"] = prompt_key(r) not in seen

    # train에 val/test와 본문이 같은 글이 있으면 train에서 뺀다
    eval_texts = {r["text"] for r in val + test}
    before = len(train)
    train = [r for r in train if r["text"] not in eval_texts]
    print(f"removed {before - len(train)} train essays whose text also appears in val/test")

    write_jsonl(args.out / "train.jsonl", train)
    write_jsonl(args.out / "val.jsonl", val)
    write_jsonl(args.out / "test.jsonl", test)

    held = sorted(prompts[k]["prompt_id"] for k in holdout)
    st = {
        "seed": args.seed,
        "holdout_prompt_ids": held,
        "splits": {"train": stats(train), "val": stats(val), "test": stats(test),
                   "test (seen)": stats([r for r in test if not r["unseen"]]),
                   "test (unseen)": stats([r for r in test if r["unseen"]])},
    }
    (args.out / "stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in st["splits"].items():
        if v["n"]:
            extra = "  ".join(f"{t} 평균 {v[t]['mean']} / 채점자 QWK {v[t]['rater_qwk']}" for t in TRAITS if t in v)
            print(f"{k:14} {v['n']:6,}편  지시문 {v['prompts']:2}  {extra}")
    print(f"held-out prompts: {', '.join(held)}")
    print(f"-> {args.out}/")


if __name__ == "__main__":
    main()
