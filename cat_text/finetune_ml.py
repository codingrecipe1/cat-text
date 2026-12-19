from __future__ import annotations
import os, time
import numpy as np
from .finetune import FineTunedTraitModel


class MarginalLikelihoodTraitModel(FineTunedTraitModel):
    def __init__(self, model_dir, grid, **kw):
        super().__init__(model_dir, **kw)
        self.grid = np.asarray(grid, float); self.name = "ml-" + model_dir.rstrip("/").split("/")[-1]

    def _ml_loss(self, mu, lv, LL):
        torch = self.torch; G = torch.tensor(self.grid, dtype=torch.float32)
        s2 = lv.exp().unsqueeze(1)
        lw = -0.5 * (G.unsqueeze(0) - mu.unsqueeze(1)) ** 2 / s2
        lw = lw - torch.logsumexp(lw, 1, keepdim=True)
        return -torch.logsumexp(lw + LL, 1)

    @staticmethod
    def _ml_np(mu, sd, LL, grid):
        lw = -0.5 * (grid[None, :] - mu[:, None]) ** 2 / sd[:, None] ** 2
        lw -= np.logaddexp.reduce(lw, 1)[:, None]
        return np.logaddexp.reduce(lw + LL, 1)

    def fit(self, texts, LL, texts_cal=None, LL_cal=None):
        texts = list(texts); LL = np.asarray(LL, float)
        self.ym, self.ys = 0.0, 1.0
        self._build(); torch = self.torch
        rng = np.random.default_rng(self.seed); idx = rng.permutation(len(texts)); nv = int(self.val_share * len(idx))
        va, tr = idx[:nv], idx[nv:]
        params = [p for p in self.enc.parameters() if p.requires_grad] + list(self.head.parameters())
        opt = torch.optim.AdamW([{"params": [p for p in self.enc.parameters() if p.requires_grad], "lr": self.lr},
                                 {"params": self.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
        orders = {0: rng.permutation(tr)}
        order_of = lambda ep: orders[0] if ep == 0 else np.random.default_rng(self.seed + 1000 * ep).permutation(tr)
        best, best_state, self.history, ep, pos = np.inf, None, [], 0, 0
        if self.checkpoint and os.path.exists(self.checkpoint):
            ck = torch.load(self.checkpoint, weights_only=False)
            self.enc.load_state_dict(ck["enc"], strict=False); self.head.load_state_dict(ck["head"]); opt.load_state_dict(ck["opt"])
            best, best_state, self.history, ep, pos = ck["best"], ck["best_state"], ck["history"], ck["epoch"], ck.get("pos", 0)
            if "torch_rng" in ck: torch.set_rng_state(ck["torch_rng"])
        save = lambda: torch.save(dict(enc=self._trainable_state(), head=self.head.state_dict(), opt=opt.state_dict(), best=best,
                                       best_state=best_state, history=self.history, epoch=ep, pos=pos,
                                       torch_rng=torch.get_rng_state()), self.checkpoint)
        t0 = time.perf_counter(); self._t_start = t0; tb = []
        while ep < self.epochs:
            self.enc.train(); order = order_of(ep)
            while pos < len(order):
                if self.budget and tb and time.perf_counter() - t0 + 2 * np.mean(tb[-5:]) > self.budget:
                    if self.checkpoint: save()
                    self.log(f"paused in epoch {ep + 1} at {pos}/{len(order)}; resume to continue"); return self
                t1 = time.perf_counter(); bi = order[pos:pos + self.bs]
                mu, lv = self._forward([texts[k] for k in bi]); L = torch.tensor(LL[bi], dtype=torch.float32)
                if ep == 0: lv = torch.zeros_like(lv)
                loss = self._ml_loss(mu, lv, L).mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                pos += len(bi); tb.append(time.perf_counter() - t1)
            mv, lvv = self._predict_std([texts[k] for k in va])
            vnll = float(-np.mean(self._ml_np(mv, np.exp(lvv / 2) if ep > 0 else np.ones_like(mv), LL[va], self.grid)))
            self.history.append(dict(epoch=ep + 1, val_marginal_nll=vnll, seconds=time.perf_counter() - t0))
            self.log(f"epoch {ep + 1} val_marginal_nll {vnll:.4f}")
            if ep > 0 and vnll < best:
                best = vnll; best_state = (self._trainable_state(), {k: v.clone() for k, v in self.head.state_dict().items()})
            ep += 1; pos = 0
            if self.checkpoint: save()
        if best_state is not None:
            self.enc.load_state_dict(best_state[0], strict=False); self.head.load_state_dict(best_state[1])
        self.done = True; self.c = 1.0; self.q90 = self.q95 = None
        if texts_cal is not None:
            out = self._raw_cached(texts_cal, self.checkpoint + ".cal.npz") if self.checkpoint else self._raw(list(texts_cal))
            if out is None: self.done = False; return self
            mu, sd = out; LLc = np.asarray(LL_cal, float)
            cs = np.exp(np.linspace(np.log(0.5), np.log(2.0), 61))
            ll = [self._ml_np(mu, c * sd, LLc, self.grid).mean() for c in cs]
            self.c = float(cs[int(np.argmax(ll))]); self.cal_marginal_ll = float(max(ll))
        return self
