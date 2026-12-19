import os, sys, glob, tempfile
import numpy as np, pytest
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("CAT_ENGINE_DIR", os.path.join(HERE, "..", "cat_engine_release")))
MODEL = os.path.join(HERE, "models", "multilingual-e5-small")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(MODEL, "model.safetensors")), reason="local model not present")

def data():
    rng = np.random.default_rng(0); words = ["좋다", "나쁘다", "빠르다", "느리다", "편하다", "불편하다"]
    y = rng.normal(size=40); t = [" ".join(words[(0 if v > 0 else 1) + 2 * (i % 3)] for i in range(3)) for v in y]
    return t, y

def run(ckpt, budget):
    from cat_text.finetune import FineTunedTraitModel
    t, y = data()
    while True:
        m = FineTunedTraitModel(MODEL, epochs=2, batch_size=8, max_len=16, threads=2, freeze_layers=10,
                                checkpoint=ckpt, budget_seconds=budget, log=lambda *a: None)
        m.fit(t[:32], y[:32], t[32:], y[32:])
        if m.done: return m.predict(t[32:])

def test_pause_resume_equals_single_run():
    import torch; torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as d:
        mu1, sd1 = run(os.path.join(d, "a.pt"), None)
        mu2, sd2 = run(os.path.join(d, "b.pt"), 1e-9)
    assert np.allclose(mu1, mu2, atol=1e-5) and np.allclose(sd1, sd2, atol=1e-5)
