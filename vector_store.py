"""
向量存储模块
使用 ChromaDB 管理向量索引和检索
"""

import os
from typing import List, Dict, Optional, Callable
import chromadb
from chromadb.config import Settings
from chromadb.api.types import Embeddings, Documents


class ChromaEmbeddingFunction:
    """ChromaDB嵌入函数包装器"""
    
    def __init__(self, embed_function: Callable):
        self.embed_function = embed_function
    
    def __call__(self, input: Documents) -> Embeddings:
        return self.embed_function(input)
    
    def name(self) -> str:
        return "custom_embedding_function"


class VectorStore:
    """向量存储管理器,基于 ChromaDB"""

    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        初始化向量存储

        Args:
            persist_directory: 向量数据库持久化路径
        """
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = None

    def create_collection(self, collection_name: str = "rag_collection",
                         embedding_function=None, recreate: bool = False):
        """
        创建或加载集合

        Args:
            collection_name: 集合名称
            embedding_function: 嵌入函数
            recreate: 是否重新创建(删除已有数据)
        """
        if recreate:
            try:
                self.client.delete_collection(collection_name)
            except:
                pass

        # 如果是普通函数,包装成ChromaEmbeddingFunction
        if embedding_function and not hasattr(embedding_function, 'name'):
            embedding_function = ChromaEmbeddingFunction(embedding_function)

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function,
            metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
        )
        print(f"集合 '{collection_name}' 已准备就绪")

    def add_documents(self, documents: List[Dict], embeddings: List[List[float]],
                     ids: Optional[List[str]] = None):
        """
        添加文档到向量存储

        Args:
            documents: 文档列表,每个包含 {'content': str, 'metadata': dict}
            embeddings: 对应的嵌入向量
            ids: 文档ID列表,如不提供则自动生成
        """
        if not self.collection:
            raise ValueError("请先调用 create_collection() 创建集合")

        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]

        texts = [doc['content'] for doc in documents]
        metadatas = [doc['metadata'] for doc in documents]

        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        print(f"已添加 {len(documents)} 个文档")

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        """
        相似性搜索

        Args:
            query_embedding: 查询向量
            top_k: 返回最相似的K个结果

        Returns:
            搜索结果列表
        """
        if not self.collection:
            raise ValueError("集合未初始化")

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i] if 'distances' in results else None
            })

        return formatted_results

    def get_document_count(self) -> int:
        """获取文档总数"""
        if not self.collection:
            return 0
        return self.collection.count()

    def clear(self):
        """清空集合"""
        if self.collection:
            ids = self.collection.get()['ids']
            if ids:
                self.collection.delete(ids=ids)
            print("集合已清空")
