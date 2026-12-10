"""시계열 계층 (『밑바닥부터 시작하는 딥러닝 2』 5·6·8장의 TimeEmbedding, TimeLSTM, Attention을 따름).

교재 구현과 다른 점
- 글마다 길이가 달라서 padding mask를 받는다. LSTM은 왼쪽에서 오른쪽으로만 읽으므로 뒤쪽 padding은
  앞쪽 은닉 상태에 영향을 주지 않고, 풀링에서 mask로 padding 위치를 제외한다.
- 회귀용 풀링 계층(MaskedAttentionPool, MaskedMeanPool)을 추가했다. 어텐션 풀링은 8장의
  AttentionWeight(내적 → softmax)와 WeightSum(가중합)을 하나로 합치고, query를 학습 가능한 벡터로 둔 것이다.
"""
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class TimeEmbedding:
    def __init__(self, W):
        self.params = [W]
        self.grads = [np.zeros_like(W)]
        self.idx = None

    def forward(self, xs, train=True):
        self.idx = xs
        return self.params[0][xs]

    def backward(self, dout):
        dW = self.grads[0]
        dW[...] = 0
        np.add.at(dW, self.idx, dout)
        return None


class TimeLSTM:
    """Wx: (D, 4H), Wh: (H, 4H), b: (4H,). 게이트 순서 f, g, i, o (교재와 동일)."""

    def __init__(self, Wx, Wh, b):
        self.params = [Wx, Wh, b]
        self.grads = [np.zeros_like(Wx), np.zeros_like(Wh), np.zeros_like(b)]
        self.cache = None

    def forward(self, xs, train=True):
        Wx, Wh, b = self.params
        N, T, D = xs.shape
        H = Wh.shape[0]
        hs = np.empty((N, T, H), dtype=xs.dtype)
        h = np.zeros((N, H), dtype=xs.dtype)
        c = np.zeros((N, H), dtype=xs.dtype)
        xw = xs @ Wx + b  # 입력 쪽 행렬곱은 시간 축 전체를 한 번에
        cache = []
        for t in range(T):
            A = xw[:, t] + h @ Wh
            f = sigmoid(A[:, :H])
            g = np.tanh(A[:, H:2 * H])
            i = sigmoid(A[:, 2 * H:3 * H])
            o = sigmoid(A[:, 3 * H:])
            c_prev, h_prev = c, h
            c = f * c_prev + g * i
            tanh_c = np.tanh(c)
            h = o * tanh_c
            hs[:, t] = h
            cache.append((h_prev, c_prev, f, g, i, o, tanh_c))
        self.cache = (xs, cache)
        return hs

    def backward(self, dhs):
        Wx, Wh, b = self.params
        xs, cache = self.cache
        N, T, D = xs.shape
        H = Wh.shape[0]
        dA_all = np.empty((N, T, 4 * H), dtype=dhs.dtype)
        dWh = np.zeros_like(Wh)
        dh = np.zeros((N, H), dtype=dhs.dtype)
        dc = np.zeros((N, H), dtype=dhs.dtype)
        for t in reversed(range(T)):
            h_prev, c_prev, f, g, i, o, tanh_c = cache[t]
            dh_t = dhs[:, t] + dh
            ds = dc + dh_t * o * (1 - tanh_c ** 2)
            dc = ds * f
            df = ds * c_prev * f * (1 - f)
            dg = ds * i * (1 - g ** 2)
            di = ds * g * i * (1 - i)
            do = dh_t * tanh_c * o * (1 - o)
            dA = np.hstack((df, dg, di, do))
            dA_all[:, t] = dA
            dWh += h_prev.T @ dA
            dh = dA @ Wh.T
        self.grads[0][...] = xs.reshape(N * T, D).T @ dA_all.reshape(N * T, 4 * H)
        self.grads[1][...] = dWh
        self.grads[2][...] = dA_all.sum(axis=(0, 1))
        return dA_all @ Wx.T


class TimeDropout:
    """깊이 방향 드롭아웃 (6장: 시간 방향이 아니라 계층 사이에 넣는다)."""

    def __init__(self, ratio=0.3, rng=None):
        self.params, self.grads = [], []
        self.ratio = ratio
        self.rng = rng or np.random.default_rng(0)
        self.mask = None

    def forward(self, xs, train=True):
        if train and self.ratio > 0:
            self.mask = ((self.rng.random(xs.shape) > self.ratio) / (1 - self.ratio)).astype(xs.dtype)
            return xs * self.mask
        self.mask = None
        return xs

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask


class MaskedAttentionPool:
    """K개의 학습 가능한 query로 은닉 상태 hs (N, T, H)를 가중합 -> (N, K*H).

    score[n,k,t] = hs[n,t] · q[k] / sqrt(H), padding 위치는 -inf, 시간 축 softmax로 가중치 a.
    특성마다 query를 하나씩 두면(K=2) 어법과 구체성이 글의 어느 부분을 보는지 따로 볼 수 있다.
    """

    def __init__(self, Q):
        self.params = [Q]  # (K, H)
        self.grads = [np.zeros_like(Q)]
        self.cache = None
        self.weights = None

    def forward(self, hs, mask, train=True):
        Q = self.params[0]
        N, T, H = hs.shape
        s = np.einsum("nth,kh->nkt", hs, Q) / np.sqrt(H)
        s = np.where(mask[:, None, :], s, -1e9)
        s = s - s.max(axis=2, keepdims=True)
        a = np.exp(s) * mask[:, None, :]
        a = a / a.sum(axis=2, keepdims=True)
        out = np.einsum("nkt,nth->nkh", a, hs)
        self.cache = (hs, a)
        self.weights = a
        return out.reshape(N, -1)

    def backward(self, dout):
        Q = self.params[0]
        hs, a = self.cache
        N, T, H = hs.shape
        K = Q.shape[0]
        dout = dout.reshape(N, K, H)
        dhs = np.einsum("nkt,nkh->nth", a, dout)
        da = np.einsum("nkh,nth->nkt", dout, hs)
        ds = a * (da - (da * a).sum(axis=2, keepdims=True))  # softmax 역전파
        ds = ds / np.sqrt(H)
        self.grads[0][...] = np.einsum("nkt,nth->kh", ds, hs)
        dhs += np.einsum("nkt,kh->nth", ds, Q)
        return dhs


class MaskedMeanPool:
    def __init__(self):
        self.params, self.grads = [], []
        self.cache = None

    def forward(self, hs, mask, train=True):
        m = mask[:, :, None].astype(hs.dtype)
        n = m.sum(axis=1)
        self.cache = (m, n)
        return (hs * m).sum(axis=1) / n

    def backward(self, dout):
        m, n = self.cache
        return m * (dout / n)[:, None, :]
