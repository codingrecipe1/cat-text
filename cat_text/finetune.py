from __future__ import annotations
import time
import numpy as np


class FineTunedTraitModel:
    def __init__(self, model_dir, epochs=4, batch_size=32, lr=3e-5, max_len=64, val_share=0.1, seed=0,
                 prefix=None, threads=None, log=print, freeze_layers=0, checkpoint=None, budget_seconds=None):
        self.model_dir, self.epochs, self.bs, self.lr, self.max_len = model_dir, epochs, batch_size, lr, max_len
        self.val_share, self.seed, self.log = val_share, seed, log
        self.prefix = prefix if prefix is not None else ("query: " if "e5" in model_dir.lower() else "")
        self.threads = threads
        self.freeze_layers, self.checkpoint, self.budget = freeze_layers, checkpoint, budget_seconds
        self.done = False
        self.name = "ft-" + model_dir.rstrip("/").split("/")[-1]

    def _build(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if self.threads: torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        self.tok = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        enc = AutoModel.from_pretrained(self.model_dir, local_files_only=True)
        for p in (enc.embeddings.parameters() if self.freeze_layers > 0 else enc.embeddings.word_embeddings.parameters()):
            p.requires_grad = False
        for layer in enc.encoder.layer[: self.freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
        head = torch.nn.Linear(enc.config.hidden_size, 2)
        torch.nn.init.zeros_(head.weight); torch.nn.init.zeros_(head.bias)
        self.enc, self.head, self.torch = enc, head, torch

    def _forward(self, texts):
        torch = self.torch
        b = self.tok([self.prefix + t for t in texts], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        h = self.enc(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        o = self.head(e)
        return o[:, 0], o[:, 1].clamp(-7, 4)

    def _trainable_state(self):
        names = {n for n, p in self.enc.named_parameters() if p.requires_grad}
        return {k: v.clone() for k, v in self.enc.state_dict().items() if k in names}

    def _predict_std(self, texts):
        torch = self.torch
        self.enc.eval(); mu, lv = [], []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                a, b = self._forward(texts[i:i + 64]); mu.append(a.numpy()); lv.append(b.numpy())
        return np.concatenate(mu), np.concatenate(lv)

    def fit(self, texts, theta, texts_cal=None, theta_cal=None):
        texts = list(texts); y = np.asarray(theta, float)
        self.ym, self.ys = float(y.mean()), float(y.std())
        z = (y - self.ym) / self.ys
        self._build(); torch = self.torch
        rng = np.random.default_rng(self.seed); idx = rng.permutation(len(texts)); nv = int(self.val_share * len(idx))
        va, tr = idx[:nv], idx[nv:]
        params = [p for p in self.enc.parameters() if p.requires_grad] + list(self.head.parameters())
        opt = torch.optim.AdamW([{"params": [p for p in self.enc.parameters() if p.requires_grad], "lr": self.lr},
                                 {"params": self.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
        orders = {0: rng.permutation(tr)}
        order_of = lambda ep: orders[0] if ep == 0 else np.random.default_rng(self.seed + 1000 * ep).permutation(tr)
        best, best_state, self.history, ep, pos = np.inf, None, [], 0, 0
        if self.checkpoint and __import__("os").path.exists(self.checkpoint):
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
                mu, lv = self._forward([texts[k] for k in bi]); t = torch.tensor(z[bi], dtype=torch.float32)
                loss = ((t - mu) ** 2).mean() if ep == 0 else (0.5 * (lv + (t - mu) ** 2 / lv.exp())).mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                pos += len(bi); tb.append(time.perf_counter() - t1)
            mv, lvv = self._predict_std([texts[k] for k in va])
            nll = float(np.mean(0.5 * (lvv + (z[va] - mv) ** 2 / np.exp(lvv)))) if ep > 0 else np.inf
            mse = float(np.mean((z[va] - mv) ** 2))
            self.history.append(dict(epoch=ep + 1, val_mse=mse, val_nll=nll, seconds=time.perf_counter() - t0))
            self.log(f"epoch {ep + 1} val_mse {mse:.3f} val_nll {nll:.3f} {time.perf_counter() - t0:.0f}s")
            if ep > 0 and nll < best:
                best = nll; best_state = (self._trainable_state(), {k: v.clone() for k, v in self.head.state_dict().items()})
            ep += 1; pos = 0
            if self.checkpoint: save()
        if best_state is not None:
            self.enc.load_state_dict(best_state[0], strict=False); self.head.load_state_dict(best_state[1])
        self.done = True
        self.train_seconds = time.perf_counter() - t0
        self.c = 1.0; self.q90 = self.q95 = None
        if texts_cal is not None:
            if self.checkpoint:
                out = self._raw_cached(texts_cal, self.checkpoint + ".cal.npz")
                if out is None:
                    self.done = False; return self
                mu, sd = out
            else:
                mu, sd = self._raw(list(texts_cal))
            r = np.asarray(theta_cal, float) - mu
            self.c = float(np.sqrt(np.mean(r ** 2 / sd ** 2)))
            a = np.abs(r) / (self.c * sd); n = len(a)
            self.q90 = float(np.quantile(a, min(1, np.ceil(0.90 * (n + 1)) / n)))
            self.q95 = float(np.quantile(a, min(1, np.ceil(0.95 * (n + 1)) / n)))
        return self

    def _raw_cached(self, texts, path):
        import os
        texts = list(texts); parts = dict(np.load(path)) if os.path.exists(path) else {}
        done = sum(len(v) for k, v in parts.items() if k.startswith("m")); tb = []
        while done < len(texts):
            if self.budget and tb and time.perf_counter() - self._t_start + 2 * np.mean(tb) > self.budget:
                np.savez(path, **parts); self.log(f"paused prediction at {done}/{len(texts)}"); return None
            t1 = time.perf_counter(); m, lv = self._predict_std(texts[done:done + 256])
            parts[f"m{done:07d}"], parts[f"v{done:07d}"] = m, lv; done += len(m); tb.append(time.perf_counter() - t1)
        np.savez(path, **parts)
        m = np.concatenate([parts[k] for k in sorted(parts) if k.startswith("m")]); lv = np.concatenate([parts[k] for k in sorted(parts) if k.startswith("v")])
        return self.ym + self.ys * m, self.ys * np.sqrt(np.exp(lv))

    def predict_resumable(self, texts, path):
        r = self._raw_cached(texts, path)
        return None if r is None else (r[0], r[1] * self.c)

    def _raw(self, texts):
        m, lv = self._predict_std(list(texts))
        return self.ym + self.ys * m, self.ys * np.sqrt(np.exp(lv))

    def predict(self, texts):
        mu, sd = self._raw(texts)
        return mu, sd * self.c
