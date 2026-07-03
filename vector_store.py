"""
向量存储模块（企业版）
使用 ChromaDB 管理向量索引和检索，支持部门隔离
"""

import os
from typing import List, Dict, Optional, Callable
import chromadb
from chromadb.config import Settings
from chromadb.api.types import Embeddings, Documents
from department import dept_manager, DEPARTMENTS


class ChromaEmbeddingFunction:
    """ChromaDB嵌入函数包装器"""

    def __init__(self, embed_function: Callable):
        self.embed_function = embed_function

    def __call__(self, input: Documents) -> Embeddings:
        return self.embed_function(input)

    def name(self) -> str:
        return "custom_embedding_function"


class VectorStore:
    """向量存储管理器,基于 ChromaDB，支持部门隔离"""

    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        初始化向量存储

        Args:
            persist_directory: 向量数据库基础路径
        """
        self.base_persist_directory = persist_directory
        self.clients = {}  # 部门 -> chromadb client
        self.collections = {}  # 部门 -> collection

    def _get_client(self, department: str) -> chromadb.PersistentClient:
        """获取部门的ChromaDB客户端"""
        if department not in self.clients:
            persist_dir = str(dept_manager.get_chroma_dir(department))
            self.clients[department] = chromadb.PersistentClient(path=persist_dir)
        return self.clients[department]

    def create_collection(self, department: str, collection_name: str = "rag_collection",
                         embedding_function=None, recreate: bool = False):
        """
        创建或加载部门集合

        Args:
            department: 部门名称
            collection_name: 集合名称
            embedding_function: 嵌入函数
            recreate: 是否重新创建(删除已有数据)
        """
        if department not in DEPARTMENTS:
            raise ValueError(f"无效部门: {department}")

        client = self._get_client(department)

        if recreate:
            try:
                client.delete_collection(collection_name)
            except:
                pass

        # 如果是普通函数,包装成ChromaEmbeddingFunction
        if embedding_function and not hasattr(embedding_function, 'name'):
            embedding_function = ChromaEmbeddingFunction(embedding_function)

        collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function,
            metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
        )

        key = f"{department}_{collection_name}"
        self.collections[key] = collection
        print(f"集合 '{collection_name}' ({department}) 已准备就绪")

    def get_collection(self, department: str, collection_name: str = "rag_collection"):
        """获取部门集合"""
        key = f"{department}_{collection_name}"
        return self.collections.get(key)

    def add_documents(self, department: str, documents: List[Dict],
                     embeddings: List[List[float]], ids: Optional[List[str]] = None,
                     collection_name: str = "rag_collection"):
        """
        添加文档到部门向量存储

        Args:
            department: 部门名称
            documents: 文档列表,每个包含 {'content': str, 'metadata': dict}
            embeddings: 对应的嵌入向量
            ids: 文档ID列表,如不提供则自动生成
            collection_name: 集合名称
        """
        collection = self.get_collection(department, collection_name)
        if not collection:
            raise ValueError(f"部门 {department} 的集合未初始化")

        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]

        texts = [doc['content'] for doc in documents]
        metadatas = [doc['metadata'] for doc in documents]

        collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        print(f"已添加 {len(documents)} 个文档到 {department} 部门")

    def search(self, department: str, query_embedding: List[float],
               top_k: int = 5, collection_name: str = "rag_collection") -> List[Dict]:
        """
        在部门中进行相似性搜索

        Args:
            department: 部门名称
            query_embedding: 查询向量
            top_k: 返回最相似的K个结果
            collection_name: 集合名称

        Returns:
            搜索结果列表
        """
        collection = self.get_collection(department, collection_name)
        if not collection:
            raise ValueError(f"部门 {department} 的集合未初始化")

        results = collection.query(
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

    def search_all_departments(self, query_embedding: List[float],
                              top_k: int = 5, collection_name: str = "rag_collection") -> Dict[str, List[Dict]]:
        """
        在所有部门中进行相似性搜索（管理员使用）

        Args:
            query_embedding: 查询向量
            top_k: 每个部门返回的结果数
            collection_name: 集合名称

        Returns:
            按部门分组的搜索结果
        """
        results = {}
        for dept in DEPARTMENTS:
            try:
                dept_results = self.search(dept, query_embedding, top_k, collection_name)
                results[dept] = dept_results
            except Exception as e:
                print(f"搜索 {dept} 部门失败: {e}")
                results[dept] = []
        return results

    def get_document_count(self, department: str, collection_name: str = "rag_collection") -> int:
        """获取部门文档总数"""
        collection = self.get_collection(department, collection_name)
        if not collection:
            return 0
        return collection.count()

    def get_all_document_counts(self, collection_name: str = "rag_collection") -> Dict[str, int]:
        """获取所有部门文档总数"""
        counts = {}
        for dept in DEPARTMENTS:
            counts[dept] = self.get_document_count(dept, collection_name)
        return counts

    def clear_department(self, department: str, collection_name: str = "rag_collection"):
        """清空部门集合"""
        collection = self.get_collection(department, collection_name)
        if collection:
            ids = collection.get()['ids']
            if ids:
                collection.delete(ids=ids)
            print(f"{department} 部门集合已清空")

    def clear_all(self, collection_name: str = "rag_collection"):
        """清空所有部门集合"""
        for dept in DEPARTMENTS:
            self.clear_department(dept, collection_name)
        print("所有部门集合已清空")


# 全局实例
vector_store_manager = VectorStore()
