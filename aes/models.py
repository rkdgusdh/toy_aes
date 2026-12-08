"""시계열 모델: 음절(또는 형태소) 시퀀스 -> 두 특성 점수.

TimeEmbedding -> TimeDropout -> TimeLSTM -> TimeDropout -> 풀링(어텐션/평균/마지막)
  -> [선택: 손 특징 등 extra 이어 붙이기] -> Affine -> ReLU -> Dropout -> Affine(2)
"""
import numpy as np

from .nn import Affine, ReLU, Dropout
from .rnn import TimeEmbedding, TimeLSTM, TimeDropout, MaskedAttentionPool, MaskedMeanPool


class LSTMRegressor:
    def __init__(self, vocab, emb=64, hidden=128, mlp=64, out_dim=2, pool="attn", extra_dim=0,
                 dropout=0.3, seed=0, emb_init=None, out_bias=None, dtype=np.float32):
        rng = np.random.default_rng(seed)
        r = lambda *s: rng.standard_normal(s)
        W_emb = (r(vocab, emb) * 0.1) if emb_init is None else emb_init.copy()
        self.emb = TimeEmbedding(W_emb.astype(dtype))
        self.drop1 = TimeDropout(dropout, rng)
        b = np.zeros(4 * hidden)
        b[:hidden] = 1.0  # forget gate bias 1: 초반에 기억을 잘 유지하도록
        self.lstm = TimeLSTM((r(emb, 4 * hidden) / np.sqrt(emb)).astype(dtype),
                             (r(hidden, 4 * hidden) / np.sqrt(hidden)).astype(dtype), b.astype(dtype))
        self.drop2 = TimeDropout(dropout, rng)
        self.pool_kind = pool
        if pool == "attn":
            self.pool = MaskedAttentionPool((r(out_dim, hidden) * 0.1).astype(dtype))
            pooled = out_dim * hidden
        else:
            self.pool = MaskedMeanPool()
            pooled = hidden
        d = pooled + extra_dim
        self.fc1 = Affine((r(d, mlp) * np.sqrt(2 / d)).astype(dtype), np.zeros(mlp, dtype))
        self.relu = ReLU()
        self.drop3 = Dropout(dropout, rng)
        ob = np.zeros(out_dim) if out_bias is None else np.asarray(out_bias)
        self.fc2 = Affine((r(mlp, out_dim) * 0.01).astype(dtype), ob.astype(dtype))
        self.layers = [self.emb, self.drop1, self.lstm, self.drop2, self.pool, self.fc1, self.relu, self.drop3, self.fc2]
        self.params = [p for l in self.layers for p in l.params]
        self.grads = [g for l in self.layers for g in l.grads]
        self.pooled_dim = pooled

    def predict(self, xs, mask, extra=None, train=False):
        h = self.emb.forward(xs, train)
        h = self.drop1.forward(h, train)
        h = self.lstm.forward(h, train)
        h = self.drop2.forward(h, train)
        z = self.pool.forward(h, mask, train)
        if extra is not None:
            z = np.hstack([z, extra.astype(z.dtype)])
        z = self.fc1.forward(z, train)
        z = self.relu.forward(z, train)
        z = self.drop3.forward(z, train)
        return self.fc2.forward(z, train)

    def backward(self, dout):
        dz = self.fc2.backward(dout)
        dz = self.drop3.backward(dz)
        dz = self.relu.backward(dz)
        dz = self.fc1.backward(dz)
        dz = dz[:, :self.pooled_dim]
        dh = self.pool.backward(dz)
        dh = self.drop2.backward(dh)
        dh = self.lstm.backward(dh)
        dh = self.drop1.backward(dh)
        self.emb.backward(dh)

    def attention(self):
        return None if self.pool_kind != "attn" else self.pool.weights


def clip_grads(grads, max_norm):
    total = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads))
    rate = max_norm / (total + 1e-6)
    if rate < 1:
        for g in grads:
            g *= rate
    return total
