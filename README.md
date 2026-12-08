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
```

데이터(`data/`)는 AI Hub 약관상 저장소에 올리지 않는다.

## 기준선 (test qwk, all / seen / unseen)

| 모델 | `expression_2` | `content_2` |
|---|---|---|
| tfidf | 0.481 / 0.504 / 0.288 | 0.254 / 0.273 / 0.061 |
| 채점자 간 (`human`) | 0.945 / 0.949 / 0.915 | 0.575 / 0.577 / 0.550 |
