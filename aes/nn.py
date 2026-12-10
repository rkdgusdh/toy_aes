"""NumPy로 구현한 신경망 계층 (『밑바닥부터 시작하는 딥러닝』 1·2권의 계층 구조를 따름).

모든 계층은 params / grads 리스트와 forward / backward를 가진다.
딥러닝 라이브러리는 쓰지 않는다.
"""
import numpy as np


class Affine:
    def __init__(self, W, b):
        self.params = [W, b]
        self.grads = [np.zeros_like(W), np.zeros_like(b)]
        self.x = None

    def forward(self, x, train=True):
        W, b = self.params
        self.x = x
        return x @ W + b

    def backward(self, dout):
        W, _ = self.params
        self.grads[0][...] = self.x.T @ dout
        self.grads[1][...] = dout.sum(axis=0)
        return dout @ W.T


class ReLU:
    def __init__(self):
        self.params, self.grads = [], []
        self.mask = None

    def forward(self, x, train=True):
        self.mask = x <= 0
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        dout = dout.copy()
        dout[self.mask] = 0
        return dout


class Dropout:
    """역 드롭아웃 (학습 때 1/(1-p)로 키워서 추론 때는 그대로 통과)."""

    def __init__(self, ratio=0.3, rng=None):
        self.params, self.grads = [], []
        self.ratio = ratio
        self.rng = rng or np.random.default_rng(0)
        self.mask = None

    def forward(self, x, train=True):
        if train and self.ratio > 0:
            self.mask = (self.rng.random(x.shape) > self.ratio) / (1 - self.ratio)
            return x * self.mask
        self.mask = None
        return x

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask


class MSELoss:
    """여러 출력(특성)의 평균 제곱 오차. weights로 특성별 가중치를 줄 수 있다."""

    def __init__(self, weights=None):
        self.params, self.grads = [], []
        self.weights = weights

    def forward(self, y, t):
        self.diff = y - t
        w = np.ones(y.shape[1]) if self.weights is None else np.asarray(self.weights, float)
        self.w = w / w.sum()
        return float(np.mean(np.sum(self.diff ** 2 * self.w, axis=1)))

    def backward(self, dout=1.0):
        n = self.diff.shape[0]
        return dout * 2 * self.diff * self.w / n


class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=0.0):
        self.lr, self.beta1, self.beta2, self.wd = lr, beta1, beta2, weight_decay
        self.iter, self.m, self.v = 0, None, None

    def update(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.iter += 1
        lr_t = self.lr * np.sqrt(1 - self.beta2 ** self.iter) / (1 - self.beta1 ** self.iter)
        for p, g, m, v in zip(params, grads, self.m, self.v):
            if self.wd and p.ndim > 1:  # 가중치 행렬에만 L2 감쇠
                g = g + self.wd * p
            m += (1 - self.beta1) * (g - m)
            v += (1 - self.beta2) * (g ** 2 - v)
            p -= lr_t * m / (np.sqrt(v) + 1e-7)


class MLP:
    """입력 -> [Affine -> ReLU -> Dropout] x L -> Affine -> 출력(특성 수)."""

    def __init__(self, in_dim, hidden=(64, 32), out_dim=2, dropout=0.2, seed=0, out_bias=None):
        rng = np.random.default_rng(seed)
        self.layers = []
        d = in_dim
        for h in hidden:
            W = rng.standard_normal((d, h)) * np.sqrt(2.0 / d)  # He 초기화
            self.layers += [Affine(W, np.zeros(h)), ReLU(), Dropout(dropout, rng)]
            d = h
        W = rng.standard_normal((d, out_dim)) * np.sqrt(1.0 / d) * 0.1
        b = np.zeros(out_dim) if out_bias is None else np.asarray(out_bias, float).copy()
        self.layers.append(Affine(W, b))
        self.params = [p for l in self.layers for p in l.params]
        self.grads = [g for l in self.layers for g in l.grads]

    def predict(self, x, train=False):
        for l in self.layers:
            x = l.forward(x, train)
        return x

    def backward(self, dout):
        for l in reversed(self.layers):
            dout = l.backward(dout)
        return dout


class SoftmaxCE:
    """소프트 라벨 교차 엔트로피. 채점자 두 명의 점수 분포(예: 3점 0.5, 4점 0.5)를 그대로 정답 분포로 쓴다.
    예측 점수는 클래스 확률의 기댓값."""

    def __init__(self):
        self.params, self.grads = [], []

    def forward(self, y, t):
        s = y - y.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        self.p, self.t = p, t
        return float(-np.mean(np.sum(t * np.log(p + 1e-12), axis=1)))

    def backward(self, dout=1.0):
        return dout * (self.p - self.t) / self.t.shape[0]


def softmax(y):
    s = y - y.max(axis=1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(axis=1, keepdims=True)


class OrdinalBCE:
    """순서형 다중 이진 손실 (Niu et al. 2016, OR-CNN 방식).
    출력 4개 = 'score > k' (k=1..4)의 로짓. 정답은 채점자 점수 분포로 만든 P(score > k).
    예측 점수 = 1 + Σ sigmoid(로짓)."""

    def __init__(self):
        self.params, self.grads = [], []

    def forward(self, y, t):
        p = 1 / (1 + np.exp(-np.clip(y, -30, 30)))
        self.p, self.t = p, t
        return float(-np.mean(np.sum(t * np.log(p + 1e-12) + (1 - t) * np.log(1 - p + 1e-12), axis=1)))

    def backward(self, dout=1.0):
        return dout * (self.p - self.t) / self.t.shape[0]


class MSERank:
    """회귀 + 배치 내 순위 손실 (Yang et al. 2020, Findings of EMNLP: R2BERT).
    순위 손실은 ListNet top-1: 배치 안에서 softmax(예측)와 softmax(정답)의 교차 엔트로피.
    loss = a * MSE + (1 - a) * ListNet, 열(특성)마다 따로."""

    def __init__(self, a=0.5, temp=1.0):
        self.params, self.grads = [], []
        self.a, self.temp = a, temp

    def forward(self, y, t):
        self.diff = y - t
        ps, pt = softmax_cols(y / self.temp), softmax_cols(t / self.temp)
        self.ps, self.pt = ps, pt
        mse = np.mean(self.diff ** 2)
        rank = -np.mean(np.sum(pt * np.log(ps + 1e-12), axis=0))
        return float(self.a * mse + (1 - self.a) * rank)

    def backward(self, dout=1.0):
        n, k = self.diff.shape
        g_mse = 2 * self.diff / (n * k)
        g_rank = (self.ps - self.pt) / (k * self.temp)
        return dout * (self.a * g_mse + (1 - self.a) * g_rank)


def softmax_cols(y):
    s = y - y.max(axis=0, keepdims=True)
    p = np.exp(s)
    return p / p.sum(axis=0, keepdims=True)
