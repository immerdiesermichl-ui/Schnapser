"""A small policy/value MLP in pure numpy, with manual backprop and Adam."""
from __future__ import annotations

import numpy as np

from .encode import OBS_SIZE
from .engine import N_ACTIONS


class PolicyValueNet:
    def __init__(self, hidden: int = 256, seed: int = 0):
        rng = np.random.default_rng(seed)

        def he(i, o):
            return (rng.standard_normal((i, o)) * np.sqrt(2.0 / i)).astype(np.float32)

        self.p = {
            "W1": he(OBS_SIZE, hidden), "b1": np.zeros(hidden, np.float32),
            "W2": he(hidden, hidden), "b2": np.zeros(hidden, np.float32),
            "W3": he(hidden, hidden), "b3": np.zeros(hidden, np.float32),
            "Wp": (he(hidden, N_ACTIONS) * 0.01), "bp": np.zeros(N_ACTIONS, np.float32),
            "Wv": (he(hidden, 1) * 0.01), "bv": np.zeros(1, np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    # ----------------------------------------------------------------- forward
    def forward(self, x: np.ndarray, mask: np.ndarray, cache: bool = False):
        p = self.p
        z1 = x @ p["W1"] + p["b1"]; h1 = np.maximum(z1, 0)
        z2 = h1 @ p["W2"] + p["b2"]; h2 = np.maximum(z2, 0)
        z3 = h2 @ p["W3"] + p["b3"]; h3 = np.maximum(z3, 0) + h2  # residual
        logits = h3 @ p["Wp"] + p["bp"]
        logits = np.where(mask, logits, -1e9)
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits) * mask
        probs = e / e.sum(axis=1, keepdims=True)
        value = np.tanh(h3 @ p["Wv"] + p["bv"])[:, 0]
        if cache:
            self._c = (x, h1, h2, h3, z1, z2, z3, mask, probs, value)
        return probs, value

    # ---------------------------------------------------------------- training
    def train_step(self, x, mask, actions, returns, adv, old_probs=None, lr=3e-4,
                   entropy_coef=0.01, value_coef=0.5, clip=0.2):
        """One PPO-clip gradient step. Returns diagnostics."""
        probs, value = self.forward(x, mask, cache=True)
        _, h1, h2, h3, z1, z2, z3, mask, probs, value = self._c
        n = x.shape[0]
        idx = np.arange(n)
        pa = probs[idx, actions]
        logp = np.log(np.where(mask, probs, 1.0) + 1e-12)
        ent = -(probs * logp).sum(axis=1)

        if old_probs is None:
            old_probs = pa
        ratio = pa / (old_probs + 1e-12)
        unclipped = ratio * adv
        clipped = np.clip(ratio, 1 - clip, 1 + clip) * adv
        use_unclipped = unclipped <= clipped  # gradient flows only through min term
        # d(-ratio*adv)/dlogits = -adv * ratio * (onehot - probs)
        coef = np.where(use_unclipped, -adv * ratio, 0.0) / n
        dlogits = -coef[:, None] * probs
        dlogits[idx, actions] += coef
        # entropy bonus: loss -= c*H ; dH/dlogit_j = -p_j (logp_j + H)
        dlogits += entropy_coef * probs * (logp + ent[:, None]) / n
        dlogits *= mask

        dv = value_coef * 2 * (value - returns) * (1 - value ** 2) / n

        p = self.p
        g = {}
        g["Wp"] = h3.T @ dlogits; g["bp"] = dlogits.sum(0)
        g["Wv"] = h3.T @ dv[:, None]; g["bv"] = np.array([dv.sum()], np.float32)
        dh3 = dlogits @ p["Wp"].T + dv[:, None] @ p["Wv"].T
        dz3 = dh3 * (z3 > 0)
        g["W3"] = h2.T @ dz3; g["b3"] = dz3.sum(0)
        dh2 = dz3 @ p["W3"].T + dh3
        dz2 = dh2 * (z2 > 0)
        g["W2"] = h1.T @ dz2; g["b2"] = dz2.sum(0)
        dh1 = dz2 @ p["W2"].T
        dz1 = dh1 * (z1 > 0)
        g["W1"] = x.T @ dz1; g["b1"] = dz1.sum(0)

        # global norm clipping
        norm = np.sqrt(sum(float((v ** 2).sum()) for v in g.values()))
        scale = min(1.0, 1.0 / (norm + 1e-8))
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k in p:
            gk = g[k].astype(np.float32) * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        return {
            "entropy": float(ent.mean()),
            "value_loss": float(((value - returns) ** 2).mean()),
            "clip_frac": float((np.abs(ratio - 1) > clip).mean()),
            "grad_norm": norm,
        }

    def train_supervised(self, x, mask, target, returns, lr=1e-4, value_coef=0.5):
        """Imitation step: cross-entropy towards `target` move distributions + value MSE."""
        probs, value = self.forward(x, mask, cache=True)
        _, h1, h2, h3, z1, z2, z3, mask, probs, value = self._c
        n = x.shape[0]
        dlogits = (probs - target) * mask / n
        dv = value_coef * 2 * (value - returns) * (1 - value ** 2) / n
        logp = np.log(np.where(mask, probs, 1.0) + 1e-12)
        ce = float(-(target * logp).sum(axis=1).mean())
        acc = float((probs.argmax(1) == target.argmax(1)).mean())
        self._apply(dlogits, dv, x, h1, h2, h3, z1, z2, z3, lr)
        return {"cross_entropy": ce, "accuracy": acc,
                "value_loss": float(((value - returns) ** 2).mean())}

    def _apply(self, dlogits, dv, x, h1, h2, h3, z1, z2, z3, lr):
        p = self.p
        g = {}
        g["Wp"] = h3.T @ dlogits; g["bp"] = dlogits.sum(0)
        g["Wv"] = h3.T @ dv[:, None]; g["bv"] = np.array([dv.sum()], np.float32)
        dh3 = dlogits @ p["Wp"].T + dv[:, None] @ p["Wv"].T
        dz3 = dh3 * (z3 > 0)
        g["W3"] = h2.T @ dz3; g["b3"] = dz3.sum(0)
        dh2 = dz3 @ p["W3"].T + dh3
        dz2 = dh2 * (z2 > 0)
        g["W2"] = h1.T @ dz2; g["b2"] = dz2.sum(0)
        dh1 = dz2 @ p["W2"].T
        dz1 = dh1 * (z1 > 0)
        g["W1"] = x.T @ dz1; g["b1"] = dz1.sum(0)
        norm = np.sqrt(sum(float((v ** 2).sum()) for v in g.values()))
        scale = min(1.0, 1.0 / (norm + 1e-8))
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k in p:
            gk = g[k].astype(np.float32) * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        return norm

    # ------------------------------------------------------------------- io
    def save(self, path: str) -> None:
        np.savez(path, **self.p)

    @classmethod
    def load(cls, path: str) -> "PolicyValueNet":
        data = np.load(path)
        net = cls(hidden=data["W1"].shape[1])
        net.p = {k: data[k].astype(np.float32) for k in data.files}
        net.m = {k: np.zeros_like(v) for k, v in net.p.items()}
        net.v = {k: np.zeros_like(v) for k, v in net.p.items()}
        return net

    def copy(self) -> "PolicyValueNet":
        net = PolicyValueNet.__new__(PolicyValueNet)
        net.p = {k: v.copy() for k, v in self.p.items()}
        net.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        net.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        net.t = 0
        return net
