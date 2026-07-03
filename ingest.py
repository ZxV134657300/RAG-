"""
文档入库脚本（企业版）
支持按部门隔离、DOCX格式解析、批量入库
"""

import os
from typing import List, Optional
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from department import dept_manager, DEPARTMENTS
from audit import audit_logger
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 配置参数
CHUNK_SIZE = 200
CHUNK_OVERLAP = 30


class DocxLoader:
    """DOCX文档加载器"""

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> List:
        """加载DOCX文档"""
        try:
            from docx import Document
            from langchain.schema import Document as LCDocument

            doc = Document(self.file_path)
            content = '\n'.join([paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()])

            return [LCDocument(
                page_content=content,
                metadata={
                    "source": self.file_path,
                    "type": "docx"
                }
            )]
        except ImportError:
            raise ImportError("请安装 python-docx: pip install python-docx")
        except Exception as e:
            print(f"加载DOCX文件失败 {self.file_path}: {e}")
            return []


def load_documents(docs_dir: str, department: Optional[str] = None):
    """
    加载指定目录下的所有支持文档（PDF、txt、md、docx）

    Args:
        docs_dir: 文档目录路径
        department: 部门名称（用于日志记录）

    Returns:
        文档列表
    """
    all_docs = []

    # 加载 PDF 文件
    try:
        pdf_loader = DirectoryLoader(
            docs_dir,
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=True
        )
        pdf_docs = pdf_loader.load()
        all_docs.extend(pdf_docs)
        print(f"PDF 文档数: {len(pdf_docs)}")
    except Exception as e:
        print(f"加载PDF失败: {e}")

    # 加载 txt 文件
    try:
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
    except Exception as e:
        print(f"加载TXT失败: {e}")

    # 加载 md 文件
    try:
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
    except Exception as e:
        print(f"加载MD失败: {e}")

    # 加载 docx 文件
    try:
        from pathlib import Path
        docs_path = Path(docs_dir)
        docx_files = list(docs_path.glob("**/*.docx"))

        for docx_file in docx_files:
            loader = DocxLoader(str(docx_file))
            docx_docs = loader.load()
            all_docs.extend(docx_docs)

        print(f"DOCX 文档数: {len(docx_files)}")
    except Exception as e:
        print(f"加载DOCX失败: {e}")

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


def create_vector_store(chunks, persist_dir: str):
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


def ingest_department(department: str, username: str = "system"):
    """
    入库指定部门的文档

    Args:
        department: 部门名称
        username: 操作用户名
    """
    if department not in DEPARTMENTS:
        print(f"无效部门: {department}，可选部门: {DEPARTMENTS}")
        return

    print(f"\n{'='*50}")
    print(f"  部门文档入库: {department}")
    print(f"{'='*50}")

    # 获取部门目录
    docs_dir = str(dept_manager.get_docs_dir(department))
    chroma_dir = str(dept_manager.get_chroma_dir(department))

    # 1. 加载文档
    print(f"\n[1/3] 正在从 {docs_dir} 加载文档...")
    docs = load_documents(docs_dir, department)

    if not docs:
        print(f"{department} 部门未找到任何文档")
        return

    print(f"共加载 {len(docs)} 个文档")

    # 2. 文本分块
    print(f"\n[2/3] 正在分块（chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}）...")
    chunks = split_documents(docs)
    # 过滤空块
    chunks = [c for c in chunks if c.page_content.strip()]
    print(f"共生成 {len(chunks)} 个文本块")

    # 3. 向量化并存储
    print(f"\n[3/3] 正在向量化并存入 {chroma_dir}...")
    vector_store = create_vector_store(chunks, chroma_dir)

    # 记录审计日志
    audit_logger.log_ingest(username, department, len(docs), len(chunks))

    print(f"\n{'='*50}")
    print(f"  {department} 部门入库完成！")
    print(f"  共处理 {len(chunks)} 个文本块")
    print(f"  向量数据已保存至: {chroma_dir}")
    print(f"{'='*50}")


def ingest_all(username: str = "system"):
    """
    入库所有部门的文档

    Args:
        username: 操作用户名
    """
    print("\n" + "="*60)
    print("  全部门文档入库")
    print("="*60)

    for dept in DEPARTMENTS:
        ingest_department(dept, username)

    print("\n" + "="*60)
    print("  全部门入库完成！")
    print("="*60)


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description="RAG 文档入库工具（企业版）")
    parser.add_argument("--department", "-d", type=str, default=None,
                       help="指定部门入库，不指定则入库所有部门")
    parser.add_argument("--username", "-u", type=str, default="system",
                       help="操作用户名")

    args = parser.parse_args()

    if args.department:
        ingest_department(args.department, args.username)
    else:
        ingest_all(args.username)


if __name__ == "__main__":
    main()
