import numpy as np

class NegativeSampler:
    def __init__(self, freq, w2i, power=0.75):
        V = len(w2i)
        counts = np.zeros(V, dtype=np.float64)
        for w, c in freq.items():
            if w in w2i:
                counts[w2i[w]] = c
        p = counts ** power
        self.probs = p / p.sum()
        self.V = V

    def sample(self, B, K):
        return np.random.choice(self.V, size=(B, K), p=self.probs)

class Word2VecSGNS:
    def __init__(self, V, D=100, lr=0.025):
        self.V = V
        self.D = D
        self.lr = lr
        self.W = 0.01 * np.random.randn(V, D).astype(np.float32)
        self.C = 0.01 * np.random.randn(V, D).astype(np.float32)

    @staticmethod
    def sigmoid(x):
        x = np.clip(x, -6, 6)
        return 1. / (1. + np.exp(-x))

    def train_batch(self, centers, contexts, neg_samples):
        B = centers.shape[0]
        v_c = self.W[centers]
        u_pos = self.C[contexts]
        u_neg = self.C[neg_samples]
        pos_scores = np.sum(v_c * u_pos, axis=1)
        pos_probs = self.sigmoid(pos_scores)
        neg_scores = np.einsum('bkd,bd->bk', u_neg, v_c)
        neg_probs = self.sigmoid(neg_scores)
        loss_pos = -np.log(pos_probs + 1e-10)
        loss_neg = -np.sum(np.log(1. - neg_probs + 1e-10), axis=1)
        loss = np.mean(loss_pos + loss_neg)
        g_pos = pos_probs - 1.
        g_neg = neg_probs
        grad_v = g_pos[:, None] * u_pos + np.einsum('bk,bkd->bd', g_neg, u_neg)
        grad_u_pos = g_pos[:, None] * v_c
        grad_u_neg = g_neg[:, :, None] * v_c[:, None, :]
        self.W[centers] -= self.lr * grad_v
        self.C[contexts] -= self.lr * grad_u_pos
        neg_flat = neg_samples.reshape(-1)
        grad_u_neg_flat = grad_u_neg.reshape(-1, self.D)
        np.add.at(self.C, neg_flat, -self.lr * grad_u_neg_flat)
        return float(loss)
