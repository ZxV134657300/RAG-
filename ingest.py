"""
文档入库脚本
读取 docs 目录下的文档，分块、向量化后存入 ChromaDB
"""

import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 配置参数
DOCS_DIR = "./docs"
CHROMA_DIR = "./chroma_db"
CHUNK_SIZE = 200
CHUNK_OVERLAP = 30


def load_documents(docs_dir: str):
    """
    加载 docs 目录下所有支持的文档（PDF、txt、md）

    Args:
        docs_dir: 文档目录路径

    Returns:
        文档列表
    """
    all_docs = []

    # 加载 PDF 文件
    pdf_loader = DirectoryLoader(
        docs_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True
    )
    pdf_docs = pdf_loader.load()
    all_docs.extend(pdf_docs)
    print(f"PDF 文档数: {len(pdf_docs)}")

    # 加载 txt 文件
    txt_loader = DirectoryLoader(
        docs_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True
    )
    txt_docs = txt_loader.load()
    all_docs.extend(txt_docs)
    print(f"TXT 文档数: {len(txt_docs)}")

    # 加载 md 文件
    md_loader = DirectoryLoader(
        docs_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True
    )
    md_docs = md_loader.load()
    all_docs.extend(md_docs)
    print(f"MD 文档数: {len(md_docs)}")

    return all_docs


def split_documents(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """
    文本分块

    Args:
        docs: 文档列表
        chunk_size: 分块大小
        chunk_overlap: 重叠大小

    Returns:
        分块后的文档列表
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n## ", "\n", "。", "！", "？", ".", "!", "?", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    return chunks


def create_vector_store(chunks, persist_dir=CHROMA_DIR):
    """
    将分块文档向量化并存入 ChromaDB

    Args:
        chunks: 分块文档列表
        persist_dir: ChromaDB 持久化目录

    Returns:
        Chroma 向量存储实例
    """
    print("正在初始化嵌入模型（DashScope API）...")
    embeddings = DashScopeEmbeddings()

    print("正在生成向量并存入数据库...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    return vector_store


def main():
    print("=" * 50)
    print("  RAG 文档入库工具")
    print("=" * 50)

    # 1. 加载文档
    print(f"\n[1/3] 正在从 {DOCS_DIR} 加载文档...")
    docs = load_documents(DOCS_DIR)

    if not docs:
        print("未找到任何文档，请检查 docs 目录")
        return

    print(f"共加载 {len(docs)} 个文档")

    # 2. 文本分块
    print(f"\n[2/3] 正在分块（chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}）...")
    chunks = split_documents(docs)
    # 过滤空块
    chunks = [c for c in chunks if c.page_content.strip()]
    print(f"共生成 {len(chunks)} 个文本块")

    # 3. 向量化并存储
    print(f"\n[3/3] 正在向量化并存入 {CHROMA_DIR}...")
    vector_store = create_vector_store(chunks)

    print("\n" + "=" * 50)
    print(f"  入库完成！共处理 {len(chunks)} 个文本块")
    print(f"  向量数据已保存至: {CHROMA_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    main()
