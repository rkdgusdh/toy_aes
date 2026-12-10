# Toy AES: 어법의 적절성·설명의 구체성 예측 (NumPy)

[ssuai/toy_aes](https://github.com/ssuai/toy_aes) 과제 풀이 저장소. 학생 서술형 글에서
`expression_2`(어법의 적절성)와 `content_2`(설명의 구체성)를 예측한다.
신경망은 NumPy로 직접 구현하며 딥러닝 라이브러리는 쓰지 않는다.

- 계획: [docs/plan.md](docs/plan.md)
- 실험 기록: [docs/experiments.md](docs/experiments.md)
- `prepare.py`, `evaluate.py`, `baseline.py`는 원 과제 저장소의 파일을 그대로 가져왔다.

## 재현

```bash
pip install -r requirements.txt
# AI Hub 「서술형 글쓰기 평가 데이터」를 받은 뒤 Training/Validation이 든 폴더를 지정
python prepare.py --data "<다운로드 폴더>/3.개방데이터/1.데이터"
python baseline.py
python -m aes.features            # 손 특징 추출 -> cache/ (약 5분)
python -m aes.lm                   # 음절 LSTM 언어 모델 놀람 특징 -> cache/ (약 35분)
python -m aes.word2vec --token morpheme && python -m aes.docvec   # word2vec 특징 (약 10분)
python train_mlp.py --input feats+lm+w2v+tfidf --separate
python train_lstm.py --extra feats+lm+tfidf   # (비교용) LSTM + 어텐션 결합 모델, 약 30분

# 최종 모델
python train_mlp.py --input feats+lm+w2v+tfidf --separate --seeds 5
python -m aes.lm --reverse && python -m aes.lm_bi   # 역방향 LM, 양방향 띄어쓰기 특징 (약 1시간)
python train_mlp.py --input feats+lm+w2v --separate --seeds 5
python train_mlp.py --input feats+lm+rev+bi+w2v+tfidf --separate --seeds 5
python -m aes.stack && python -m aes.relative   # 스태킹(약 10분), 지시문 내 상대 특징
python train_mlp.py --input feats+lm+rev+bi+w2v+tfidf+stack+rel --separate --loss ce --seeds 5
python train_mlp.py --input feats+lm+w2v+stackg --separate --seeds 5
python -m aes.lm_bi && python -m aes.errbag   # 오류 종류 주머니
python train_mlp.py --input feats+lm+rev+bi+w2v+tfidf+stack+berr+rel --separate --loss ce --seeds 5
python train_mlp.py --input feats+lm+w2v+stackg+errg --separate --seeds 5
python -m aes.content2   # 구체성 이웃 점수·키워드 의미 (v5)
python train_mlp.py --input feats+lm+rev+bi+w2v+tfidf+stack+berr+rel+c2 --separate --loss ce --seeds 3
python -m aes.typobag && python -m aes.errctx && python -m aes.errbag   # 개선 오류 주머니 (v6)
python train_mlp.py --input feats+lm+rev+bi+w2v+tfidf+stack+ctberr+rel+c2 --separate --loss ce --seeds 3
python train_mlp.py --input feats+lm+w2v+stackg+ctberrg --separate --seeds 5
python -m aes.spgram   # n-gram 띄어쓰기 모델 (v7)
python train_mlp.py --input feats+lm+w2v+stackg+ctberrg+spg --separate --seeds 5
python -m aes.cgram    # 대조 n-gram 맞춤법 (v8)
python train_mlp.py --input feats+lm+w2v+stackg+ctberrg+spg+cg --separate --seeds 5
python -m aes.errcnn_ch && python -m aes.errcnn oof 6 --ch && python -m aes.errcnn oofgroup 6 2 --ch   # 오류 위치 CNN (v9)
python train_mlp.py --input feats+lm+rev+bi+w2v+tfidf+stack+ctberr+ecnnch+rel+c2 --separate --loss ce --seeds 3
python train_mlp.py --input feats+lm+w2v+stackg+ctberrg+spg+cg+ecnn2g --separate --seeds 5
python final.py           # v9 (--v1 ~ --v8로 이전 버전)
python evaluate.py --pred runs/final_test.csv --gold data/test.jsonl --ci 1000

# 분석
python analysis/prompt_cv.py
python analysis/paired_bootstrap.py --gold data/test.jsonl --a runs/tfidf_cut_test.csv --b runs/final_test.csv
```

데이터(`data/`)는 AI Hub 약관상 저장소에 올리지 않는다.

## 버전별 개발 기록 (val)

모든 버전 선택은 `val`(학습한 지시문)과 지시문 단위 5겹 교차검증(처음 보는 지시문 흉내, 이하 지시문 CV)으로만 했다. 아래 val qwk는 반올림 경계를 val에서 맞춘 값이라 조금 낙관적이다. 자세한 기록은 `docs/experiments.md`.

| 버전 | 바뀐 점 | val `expression_2` | val `content_2` |
|---|---|---|---|
| tfidf + 반올림 경계 조정 (기준선) | | 0.606 | 0.393 |
| v1 | 손 특징 + LM 놀람 + word2vec + TF-IDF SVD, NumPy MLP | 0.660 | 0.453 |
| v2 | 역방향·양방향 LM (어법) | 0.663 | 0.453 |
| v3 | 희소 TF-IDF 스태킹, 지시문 내 상대 특징, 소프트 라벨 | 0.718 | 0.473 |
| v4 | 오류 종류 주머니 스태킹 | 0.754 | 0.476 |
| v5 | 구체성: 같은 지시문 kNN 이웃 점수, 키워드 의미 커버리지 | 0.754 | 0.482 |
| v6 | 오류 주머니 개선 (오타 교정 토큰, 품사 문맥) | 0.764 | 0.482 |
| v7 | unseen 모델에 n-gram 띄어쓰기 관례 (지시문 CV 어법 0.586 → 0.627) | 0.764 | 0.482 |
| v8 | unseen 모델에 대조 맞춤법 (지시문 CV 어법 0.627 → 0.642) | 0.764 | 0.482 |
| **v9** | 오류 위치 CNN (지시문 CV 어법 0.642 → 0.651) | **0.775** | **0.482** |

v7·v8은 처음 보는 지시문 모델만 바꿔서 val(학습한 지시문뿐)은 그대로다.

## 최종 결과 (test qwk, all / seen / unseen)

| 모델 | `expression_2` | `content_2` |
|---|---|---|
| tfidf (기준선) | 0.481 / 0.504 / 0.288 | 0.254 / 0.273 / 0.061 |
| tfidf + 반올림 경계 조정 | 0.589 / 0.605 / 0.450 | 0.368 / 0.391 / 0.141 |
| **최종 v9** (`final.py`) | **0.745** / **0.762** / **0.604** | **0.462** / **0.476** / **0.309** |
| 채점자 간 (`human`) | 0.945 / 0.949 / 0.915 | 0.575 / 0.577 / 0.550 |

test는 버전을 확정할 때마다 확인했지만(v1–v9), 다음 버전의 선택에는 쓰지 않았다.
