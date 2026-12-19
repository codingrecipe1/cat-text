import os, sys, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
_ce = os.environ.get("CAT_ENGINE_DIR") or os.path.join(ROOT, "..", "cat_engine_release")
if _ce: sys.path.insert(0, _ce)
from cat_engine import ItemBank, CATSession
from cat_text import CharNgramEncoder, TextTraitModel, text_prior_session, discordance, items_equivalent

POS = ["좋아요", "빠릅니다", "편리", "만족", "감사", "안정적"]
NEG = ["느려요", "오류", "불편", "개선", "답답", "끊김"]
NEU = ["시스템", "입력", "자료", "조회", "화면", "기능", "담당", "요청"]


def synth(n=1500, seed=0):
    rng = np.random.default_rng(seed); th = rng.normal(size=n); texts = []
    for t in th:
        p = 1 / (1 + np.exp(-1.5 * t)); k = rng.integers(3, 9)
        words = [rng.choice(POS) if rng.random() < p else rng.choice(NEG) for _ in range(k // 2)] + list(rng.choice(NEU, k - k // 2))
        rng.shuffle(words); texts.append(" ".join(words))
    return th, texts


def test_text_model_learns_and_is_calibrated():
    th, tx = synth(3000)
    m = TextTraitModel(CharNgramEncoder(min_df=1)).fit(tx[:2000], th[:2000], tx[2000:2500], th[2000:2500])
    mu, sd = m.predict(tx[2500:])
    r = np.corrcoef(mu, th[2500:])[0, 1]
    z = (th[2500:] - mu) / sd
    assert r > 0.5
    assert 0.8 < np.mean(z ** 2) < 1.25
    assert 0.85 < np.mean(np.abs(z) < 1.645) < 0.95


def test_prior_session_uses_text_prediction():
    rng = np.random.default_rng(1)
    bank = ItemBank([f"i{j}" for j in range(10)], rng.uniform(1, 2.5, 10), np.sort(rng.normal(0, 1, (10, 4)), 1))
    s = text_prior_session(bank, mu=1.2, sigma=0.5, seed=3)
    assert abs(s.theta_hat - 1.2) < 0.05 and abs(s.sem - 0.5) < 0.05
    s2 = text_prior_session(bank, mu=0.0, sigma=0.1)
    assert abs(s2.sem - 0.3) < 0.02
    base = CATSession(bank, seed=3)
    assert isinstance(s, CATSession) and base.prior_sd == 1.0


def test_discordance_detects_swapped_texts():
    th, tx = synth(3000, seed=2)
    m = TextTraitModel(CharNgramEncoder(min_df=1)).fit(tx[:2000], th[:2000], tx[2000:2500], th[2000:2500])
    te = np.arange(2500, 3000); mu, sd = m.predict([tx[i] for i in te])
    perm = np.random.default_rng(0).permutation(len(te)); swapped = np.zeros(len(te), bool); swapped[:100] = True
    mu2, sd2 = mu.copy(), sd.copy(); mu2[:100], sd2[:100] = mu[perm[:100]], sd[perm[:100]]
    d = np.abs(discordance(th[te], 0.3, mu2, sd2))
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(swapped, d) > 0.6


def test_items_equivalent():
    assert abs(items_equivalent(0.5, 1.0, 1.0) - 3.0) < 1e-9 and items_equivalent(2.0, 1.0, 1.0) == 0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
