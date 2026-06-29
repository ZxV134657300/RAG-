"""
文档加载器模块
支持多种文档格式的加载和预处理
"""

import os
from typing import List, Dict
from pathlib import Path


class DocumentLoader:
    """文档加载器,支持txt、pdf、docx等格式"""

    def __init__(self):
        self.supported_extensions = {'.txt', '.pdf', '.docx', '.md'}

    def load_document(self, file_path: str) -> List[Dict]:
        """
        加载单个文档

        Args:
            file_path: 文档路径

        Returns:
            文档内容列表,每个元素包含 {'content': str, 'metadata': dict}
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        extension = file_path.suffix.lower()

        if extension == '.txt' or extension == '.md':
            return self._load_text(file_path)
        elif extension == '.pdf':
            return self._load_pdf(file_path)
        elif extension == '.docx':
            return self._load_docx(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {extension}")

    def load_directory(self, directory: str) -> List[Dict]:
        """
        加载目录下所有支持的文档

        Args:
            directory: 目录路径

        Returns:
            所有文档内容列表
        """
        documents = []
        directory = Path(directory)

        for file_path in directory.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_extensions:
                try:
                    docs = self.load_document(str(file_path))
                    documents.extend(docs)
                    print(f"已加载: {file_path}")
                except Exception as e:
                    print(f"加载失败 {file_path}: {e}")

        return documents

    def _load_text(self, file_path: Path) -> List[Dict]:
        """加载文本文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return [{
            'content': content,
            'metadata': {
                'source': str(file_path),
                'type': 'text'
            }
        }]

    def _load_pdf(self, file_path: Path) -> List[Dict]:
        """加载PDF文件"""
        try:
            from pypdf import PdfReader

            reader = PdfReader(file_path)
            documents = []

            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    documents.append({
                        'content': text,
                        'metadata': {
                            'source': str(file_path),
                            'page': page_num + 1,
                            'type': 'pdf'
                        }
                    })

            return documents
        except ImportError:
            raise ImportError("请安装 pypdf: pip install pypdf")

    def _load_docx(self, file_path: Path) -> List[Dict]:
        """加载Word文档"""
        try:
            from docx import Document

            doc = Document(file_path)
            content = '\n'.join([paragraph.text for paragraph in doc.paragraphs])

            return [{
                'content': content,
                'metadata': {
                    'source': str(file_path),
                    'type': 'docx'
                }
            }]
        except ImportError:
            raise ImportError("请安装 python-docx: pip install python-docx")
