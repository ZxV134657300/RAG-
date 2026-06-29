"""
RAG (Retrieval-Augmented Generation) 系统核心模块
集成文档加载、嵌入、向量检索和LLM生成功能
"""

import os
import numpy as np
from typing import List, Dict, Optional
from tqdm import tqdm

from embeddings import DashScopeEmbeddings
from document_loader import DocumentLoader
from vector_store import VectorStore
from llm_client import DeepSeekClient


class RAGSystem:
    """RAG系统主类"""

    def __init__(self,
                 vector_store_path: str = "./chroma_db",
                 enable_llm: bool = False,
                 llm_api_key: str = None,
                 llm_base_url: str = None,
                 llm_model: str = None):
        """
        初始化RAG系统

        Args:
            vector_store_path: 向量存储路径
            enable_llm: 是否启用LLM生成功能
            llm_api_key: LLM API密钥(可选)
            llm_base_url: LLM API基础URL(可选)
            llm_model: LLM模型名称(可选)
        """
        print("正在初始化嵌入模型（DashScope API）...")
        self.embedding_model = DashScopeEmbeddings()
        print("嵌入模型初始化完成")

        # 初始化文档加载器
        self.document_loader = DocumentLoader()

        # 初始化向量存储
        self.vector_store = VectorStore(persist_directory=vector_store_path)
        self.vector_store.create_collection(embedding_function=self._embed_function)

        # 初始化LLM客户端(可选)
        self.llm_client = None
        if enable_llm:
            try:
                self.llm_client = DeepSeekClient(
                    api_key=llm_api_key,
                    base_url=llm_base_url,
                    model=llm_model or "deepseek-v4-flash"
                )
                print("LLM客户端初始化成功")
            except Exception as e:
                print(f"LLM客户端初始化失败: {e}")
                print("将仅使用检索功能,不启用生成功能")

    def _embed_function(self, texts: List[str]) -> List[List[float]]:
        """
        嵌入函数,用于ChromaDB

        Args:
            texts: 文本列表

        Returns:
            嵌入向量列表
        """
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return embeddings.tolist()

    def add_documents_from_directory(self, directory: str, chunk_size: int = 500,
                                     chunk_overlap: int = 50):
        """
        从目录添加文档到RAG系统

        Args:
            directory: 文档目录路径
            chunk_size: 文本分块大小
            chunk_overlap: 分块重叠大小
        """
        print(f"\n正在从目录加载文档: {directory}")

        # 加载文档
        documents = self.document_loader.load_directory(directory)

        if not documents:
            print("未找到文档")
            return

        # 文本分块
        chunked_docs = self._chunk_documents(documents, chunk_size, chunk_overlap)
        print(f"文档已分块为 {len(chunked_docs)} 个片段")

        # 生成嵌入
        print("正在生成嵌入向量...")
        texts = [doc['content'] for doc in chunked_docs]
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        # 添加到向量存储
        self.vector_store.add_documents(chunked_docs, embeddings.tolist())
        print(f"成功添加 {len(chunked_docs)} 个文档片段\n")

    def add_text(self, text: str, metadata: Optional[Dict] = None,
                chunk_size: int = 500, chunk_overlap: int = 50):
        """
        添加单段文本

        Args:
            text: 文本内容
            metadata: 元数据
            chunk_size: 分块大小
            chunk_overlap: 分块重叠
        """
        documents = [{'content': text, 'metadata': metadata or {}}]
        chunked_docs = self._chunk_documents(documents, chunk_size, chunk_overlap)

        texts = [doc['content'] for doc in chunked_docs]
        embeddings = self.embedding_model.encode(texts, normalize_embeddings=True)

        self.vector_store.add_documents(chunked_docs, embeddings.tolist())

    def query(self, question: str, top_k: int = 5) -> List[Dict]:
        """
        查询相关问题

        Args:
            question: 问题文本
            top_k: 返回最相关的K个文档片段

        Returns:
            相关文档片段列表
        """
        # 生成问题嵌入
        query_embedding = self.embedding_model.encode(
            question,
            normalize_embeddings=True
        ).tolist()

        # 检索相关文档
        results = self.vector_store.search(query_embedding, top_k=top_k)

        return results

    def query_with_context(self, question: str, top_k: int = 5) -> str:
        """
        查询并格式化输出上下文

        Args:
            question: 问题
            top_k: 相关文档数量

        Returns:
            格式化的结果字符串
        """
        results = self.query(question, top_k)

        if not results:
            return "未找到相关文档"

        output = f"问题: {question}\n"
        output += "=" * 80 + "\n\n"
        output += f"找到 {len(results)} 个相关文档片段:\n\n"

        for i, result in enumerate(results, 1):
            output += f"[{i}] 相似度得分: {1 - result['distance']:.4f}\n"
            output += f"    来源: {result['metadata'].get('source', '未知')}\n"
            if 'page' in result['metadata']:
                output += f"    页码: {result['metadata']['page']}\n"
            output += f"    内容: {result['content'][:200]}...\n\n"

        return output

    def query_with_llm(self, question: str, top_k: int = 3, 
                       system_prompt: str = None) -> Dict:
        """
        查询并使用LLM生成回答

        Args:
            question: 问题
            top_k: 相关文档数量
            system_prompt: 自定义系统提示词

        Returns:
            包含检索结果和AI回答的字典
        """
        # 检索相关文档
        results = self.query(question, top_k)

        if not results:
            return {
                'question': question,
                'answer': "未找到相关文档",
                'contexts': [],
                'has_answer': False
            }

        # 如果有LLM客户端,生成回答
        if self.llm_client:
            try:
                answer = self.llm_client.generate_with_context(
                    question=question,
                    context_docs=results,
                    system_prompt=system_prompt
                )
            except Exception as e:
                answer = f"LLM生成失败: {str(e)}"
        else:
            answer = "LLM功能未启用,请查看检索到的相关文档片段"

        return {
            'question': question,
            'answer': answer,
            'contexts': results,
            'has_answer': True,
            'llm_enabled': self.llm_client is not None
        }

    def _chunk_documents(self, documents: List[Dict], chunk_size: int,
                        chunk_overlap: int) -> List[Dict]:
        """
        将文档分割成小块

        Args:
            documents: 文档列表
            chunk_size: 块大小(字符数)
            chunk_overlap: 重叠大小

        Returns:
            分块后的文档列表
        """
        chunked_docs = []

        for doc in documents:
            content = doc['content']
            metadata = doc['metadata']

            # 简单按字符分块
            chunks = []
            start = 0
            while start < len(content):
                end = start + chunk_size
                chunk = content[start:end]

                # 尝试在句子边界分割
                if end < len(content):
                    last_period = chunk.rfind('。')
                    last_newline = chunk.rfind('\n')
                    split_point = max(last_period, last_newline)

                    if split_point > chunk_size * 0.5:  # 如果在合理位置
                        chunk = chunk[:split_point + 1]
                        end = start + split_point + 1

                chunks.append(chunk)
                start = end - chunk_overlap

            # 为每个块创建文档
            for i, chunk in enumerate(chunks):
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_index'] = i
                chunked_docs.append({
                    'content': chunk.strip(),
                    'metadata': chunk_metadata
                })

        return chunked_docs

    def get_stats(self) -> Dict:
        """获取系统统计信息"""
        return {
            'document_count': self.vector_store.get_document_count(),
            'embedding_model': str(self.embedding_model),
            'vector_store_path': self.vector_store.persist_directory
        }
