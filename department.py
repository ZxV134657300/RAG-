"""
部门管理模块
实现文档按部门隔离存储
"""

import os
import shutil
from typing import List, Dict
from pathlib import Path


# 部门配置
DEPARTMENTS = ["行政", "人事", "技术", "财务"]

# 基础目录配置
BASE_DOCS_DIR = "./docs"
BASE_CHROMA_DIR = "./chroma_db"


class DepartmentManager:
    """部门管理器"""

    def __init__(self, base_docs_dir: str = BASE_DOCS_DIR,
                 base_chroma_dir: str = BASE_CHROMA_DIR):
        self.base_docs_dir = Path(base_docs_dir)
        self.base_chroma_dir = Path(base_chroma_dir)
        self._ensure_directories()

    def _ensure_directories(self):
        """确保部门目录结构存在"""
        for dept in DEPARTMENTS:
            # 创建部门文档目录
            dept_docs_dir = self.base_docs_dir / dept
            dept_docs_dir.mkdir(parents=True, exist_ok=True)

            # 创建部门向量数据库目录
            dept_chroma_dir = self.base_chroma_dir / dept
            dept_chroma_dir.mkdir(parents=True, exist_ok=True)

    def get_docs_dir(self, department: str) -> Path:
        """获取部门文档目录"""
        if department not in DEPARTMENTS:
            raise ValueError(f"无效部门: {department}，可选部门: {DEPARTMENTS}")
        return self.base_docs_dir / department

    def get_chroma_dir(self, department: str) -> Path:
        """获取部门向量数据库目录"""
        if department not in DEPARTMENTS:
            raise ValueError(f"无效部门: {department}，可选部门: {DEPARTMENTS}")
        return self.base_chroma_dir / department

    def get_all_docs_dirs(self) -> Dict[str, Path]:
        """获取所有部门文档目录"""
        return {dept: self.base_docs_dir / dept for dept in DEPARTMENTS}

    def get_all_chroma_dirs(self) -> Dict[str, Path]:
        """获取所有部门向量数据库目录"""
        return {dept: self.base_chroma_dir / dept for dept in DEPARTMENTS}

    def list_department_docs(self, department: str) -> List[str]:
        """列出部门文档"""
        docs_dir = self.get_docs_dir(department)
        if not docs_dir.exists():
            return []
        return [f.name for f in docs_dir.iterdir() if f.is_file()]

    def list_all_docs(self) -> Dict[str, List[str]]:
        """列出所有部门文档"""
        result = {}
        for dept in DEPARTMENTS:
            result[dept] = self.list_department_docs(dept)
        return result

    def delete_department_doc(self, department: str, filename: str) -> bool:
        """删除部门文档"""
        docs_dir = self.get_docs_dir(department)
        file_path = docs_dir / filename

        if file_path.exists():
            file_path.unlink()
            return True
        return False

    def clear_department(self, department: str) -> bool:
        """清空部门数据"""
        try:
            # 清空文档目录
            docs_dir = self.get_docs_dir(department)
            if docs_dir.exists():
                for file in docs_dir.iterdir():
                    if file.is_file():
                        file.unlink()

            # 清空向量数据库目录
            chroma_dir = self.get_chroma_dir(department)
            if chroma_dir.exists():
                shutil.rmtree(chroma_dir)
                chroma_dir.mkdir(parents=True, exist_ok=True)

            return True
        except Exception as e:
            print(f"清空部门 {department} 失败: {e}")
            return False

    def get_department_stats(self) -> Dict[str, Dict]:
        """获取部门统计信息"""
        stats = {}
        for dept in DEPARTMENTS:
            docs_dir = self.get_docs_dir(dept)
            chroma_dir = self.get_chroma_dir(dept)

            doc_count = len(list(docs_dir.iterdir())) if docs_dir.exists() else 0
            has_vectors = chroma_dir.exists() and any(chroma_dir.iterdir())

            stats[dept] = {
                "doc_count": doc_count,
                "has_vectors": has_vectors
            }
        return stats


# 全局实例
dept_manager = DepartmentManager()
