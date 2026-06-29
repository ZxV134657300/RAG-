"""
DashScope 嵌入模型封装
通过阿里云百炼 API 调用 text-embedding-v3，替代本地模型推理
"""

import os
import requests
import numpy as np
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed

# DashScope 嵌入 API 端点
EMBEDDING_API_URL = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"


class DashScopeEmbeddings:
    """
    DashScope 嵌入模型（API 调用）

    通过阿里云百炼 API 调用 text-embedding-v3 模型，
    替代本地 ModelScope 模型推理，减小项目体积。

    支持两种接口：
    - embed_documents / embed_query：LangChain 标准接口
    - encode：SentenceTransformer 兼容接口（供 rag_system.py 使用）
    """

    def __init__(self, model: str = "text-embedding-v3", dimension: int = 1024):
        self.model = model
        self.dimension = dimension
        self.api_key = os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError("未找到 DASHSCOPE_API_KEY，请在 .env 文件中设置")

    def _call_api(self, texts: List[str]) -> List[List[float]]:
        """调用 DashScope 嵌入 API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        body = {
            "model": self.model,
            "input": {"texts": texts},
            "parameters": {"dimension": self.dimension}
        }
        resp = requests.post(EMBEDDING_API_URL, json=body, headers=headers, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"DashScope API 错误 ({resp.status_code}): {resp.text}")
        data = resp.json()
        if "output" not in data or "embeddings" not in data["output"]:
            raise RuntimeError(f"DashScope API 返回异常: {data}")
        return [item["embedding"] for item in data["output"]["embeddings"]]

    @staticmethod
    def _normalize(vec) -> List[float]:
        """L2 归一化"""
        norm = np.linalg.norm(vec)
        if norm == 0:
            return vec if isinstance(vec, list) else vec.tolist()
        return (np.array(vec) / norm).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """嵌入文档列表（归一化），LangChain 接口。DashScope 单次最多 10 条，自动分批并行调用。"""
        batch_size = 10
        batches = [(i, texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]
        results = {}

        def _embed_batch(idx, batch):
            return idx, self._call_api(batch)

        with ThreadPoolExecutor(max_workers=min(len(batches), 5)) as executor:
            futures = {executor.submit(_embed_batch, idx, batch): idx for idx, batch in batches}
            for future in as_completed(futures):
                idx, embeddings = future.result()
                results[idx] = embeddings

        all_embeddings = []
        for idx in sorted(results.keys()):
            all_embeddings.extend(results[idx])

        return [self._normalize(vec) for vec in all_embeddings]

    def embed_query(self, text: str) -> List[float]:
        """嵌入单条查询（归一化），LangChain 接口"""
        embedding = self._call_api([text])[0]
        return self._normalize(embedding)

    def encode(self, texts, normalize_embeddings: bool = True, show_progress_bar: bool = False):
        """
        SentenceTransformer 兼容接口（供 rag_system.py 使用）

        Args:
            texts: 字符串或字符串列表
            normalize_embeddings: 是否归一化（默认 True）
            show_progress_bar: 无实际作用，仅为兼容接口

        Returns:
            numpy 数组（单条返回 1D，多条返回 2D）
        """
        single = isinstance(texts, str)
        if single:
            texts = [texts]

        embeddings = self._call_api(texts)

        if normalize_embeddings:
            embeddings = [self._normalize(vec) for vec in embeddings]

        result = np.array(embeddings)
        return result[0] if single else result
