from __future__ import annotations
import numpy as np


class CharNgramEncoder:
    name = "char-ngram"

    def __init__(self, ngram_range=(2, 4), max_features=50000, min_df=2):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, max_features=max_features,
                                   min_df=min_df, sublinear_tf=True)
        self.fitted = False

    def fit(self, texts):
        self.vec.fit(list(texts)); self.fitted = True
        return self

    def encode(self, texts):
        if not self.fitted:
            raise RuntimeError("fit the encoder on training texts first")
        return self.vec.transform(list(texts))


class SentenceEncoder:

    def __init__(self, model_dir: str, prefix: str | None = None, batch_size: int = 32, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_dir, device=device, local_files_only=True)
        self.prefix = prefix if prefix is not None else ("query: " if "e5" in model_dir.lower() else "")
        self.batch_size = batch_size
        self.name = model_dir.rstrip("/").split("/")[-1]
        self.fitted = True

    def fit(self, texts):
        return self

    def encode(self, texts):
        t = [self.prefix + s for s in texts]
        return np.asarray(self.model.encode(t, batch_size=self.batch_size, normalize_embeddings=True,
                                            show_progress_bar=False), dtype=np.float32)
