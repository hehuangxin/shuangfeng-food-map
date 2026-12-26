"""开源向量嵌入层。

优先：BAAI/bge-small-zh-v1.5（Apache-2.0，中文语义嵌入，sentence-transformers 加载）
降级：字符 n-gram TF-IDF + TruncatedSVD（纯 scikit-learn，完全离线、确定性、无需下载权重）

两层接口一致，保证在没有 GPU / 没有模型权重 / 断网的机器上依然可以完整复现实验。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .config import CFG, CACHE_DIR


def _l2(mat: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(n, 1e-9)


class CharTfidfEmbedder:
    """中文字符 1~3 gram TF-IDF + SVD 稠密化，作为可复现的离线降级后端。"""

    name = "char-tfidf-svd(offline)"

    def __init__(self, dim: int = 128, seed: int = 20261226):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        self.dim, self.seed = dim, seed
        self.vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3),
                                   min_df=1, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=dim, random_state=seed)
        self.fitted = False

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        x = self.vec.fit_transform(texts)
        d = min(self.dim, x.shape[1] - 1 if x.shape[1] > 1 else 1)
        if d != self.dim:
            from sklearn.decomposition import TruncatedSVD
            self.svd = TruncatedSVD(n_components=d, random_state=self.seed)
        z = self.svd.fit_transform(x)
        self.fitted = True
        return _l2(np.asarray(z, dtype=np.float32))

    def transform(self, texts: list[str]) -> np.ndarray:
        assert self.fitted
        return _l2(np.asarray(self.svd.transform(self.vec.transform(texts)), dtype=np.float32))


class BgeEmbedder:
    """BAAI/bge-small-zh-v1.5 开源嵌入模型。"""

    name = "BAAI/bge-small-zh-v1.5"

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name or CFG["embed_model"]
        self.model = SentenceTransformer(self.model_name)
        self.fitted = True

    @staticmethod
    def _q(texts: list[str]) -> list[str]:
        # BGE 中文检索约定：查询加指令前缀，文档不加
        return ["为这个句子生成表示以用于检索相关文章：" + t for t in texts]

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return _l2(np.asarray(self.model.encode(texts, normalize_embeddings=True,
                                                show_progress_bar=False), dtype=np.float32))

    def transform(self, texts: list[str], query: bool = False) -> np.ndarray:
        t = self._q(texts) if query else texts
        return _l2(np.asarray(self.model.encode(t, normalize_embeddings=True,
                                                show_progress_bar=False), dtype=np.float32))


class Embedder:
    """自动选择后端的统一封装，并缓存文档向量。"""

    def __init__(self, prefer: str = "auto", cfg: dict | None = None):
        self.cfg = cfg or CFG
        self.backend_obj = None
        if prefer in ("auto", "bge"):
            try:
                self.backend_obj = BgeEmbedder(self.cfg["embed_model"])
            except Exception as e:  # 未安装 / 无权重 / 无网络
                if prefer == "bge":
                    raise
                print(f"[embedder] BGE 不可用，降级到离线后端：{type(e).__name__}")
        if self.backend_obj is None:
            self.backend_obj = CharTfidfEmbedder(self.cfg["embed_dim"], self.cfg["random_seed"])
        self.backend = self.backend_obj.name
        self.fitted = False

    def fit(self, texts: list[str]) -> np.ndarray:
        cache_key = hashlib.md5(("|".join(texts) + self.backend).encode()).hexdigest()[:12]
        cache = CACHE_DIR / f"emb_{self.backend.split('/')[0]}_{cache_key}.npz"
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # 始终拟合一次以恢复后端状态（向量表/SVD），缓存只用于复用结果数组
        z = self.backend_obj.fit_transform(texts)
        if cache.exists():
            z = np.load(cache)["x"]
        else:
            np.savez_compressed(cache, x=z)
        self.fitted = True
        return z

    def encode_query(self, texts: list[str]) -> np.ndarray:
        if isinstance(self.backend_obj, BgeEmbedder):
            return self.backend_obj.transform(texts, query=True)
        return self.backend_obj.transform(texts)

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return _l2(np.asarray(a)) @ _l2(np.asarray(b)).T


def item_text(rec: dict) -> str:
    """拼接用于嵌入的文档文本：口味特点 + 风土背景 + 名称 + 乡镇 + 类别。"""
    return "；".join([str(rec.get("taste_text", "")), str(rec.get("folk_text", "")),
                     str(rec.get("name", "")), str(rec.get("town", "")),
                     str(rec.get("category", ""))])
