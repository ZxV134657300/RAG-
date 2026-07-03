"""
审计日志模块
JSON格式持久化保存操作日志
"""

import os
import json
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime


# 审计日志文件路径
AUDIT_LOG_FILE = "./logs/audit.json"


class AuditLogger:
    """审计日志管理器"""

    def __init__(self, log_file: str = AUDIT_LOG_FILE):
        self.log_file = Path(log_file)
        self._ensure_log_file()

    def _ensure_log_file(self):
        """确保日志文件存在"""
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

        if not self.log_file.exists():
            self._save_logs([])

    def _load_logs(self) -> List[Dict]:
        """加载日志数据"""
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def _save_logs(self, logs: List[Dict]):
        """保存日志数据"""
        with open(self.log_file, 'w', encoding='utf-8') as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)

    def log_login(self, username: str, success: bool, ip_address: str = "local"):
        """
        记录登录日志

        Args:
            username: 用户名
            success: 是否成功
            ip_address: IP地址
        """
        logs = self._load_logs()

        logs.append({
            "timestamp": datetime.now().isoformat(),
            "event_type": "login",
            "username": username,
            "success": success,
            "ip_address": ip_address,
            "details": "登录成功" if success else "登录失败"
        })

        self._save_logs(logs)

    def log_query(self, username: str, question: str, department: str,
                  source_documents: List[str], answer_length: int):
        """
        记录查询日志

        Args:
            username: 用户名
            question: 提问内容
            department: 查询部门
            source_documents: 检索到的文档列表
            answer_length: 回答长度
        """
        logs = self._load_logs()

        logs.append({
            "timestamp": datetime.now().isoformat(),
            "event_type": "query",
            "username": username,
            "question": question,
            "department": department,
            "source_documents": source_documents,
            "answer_length": answer_length,
            "details": f"检索到 {len(source_documents)} 个相关文档"
        })

        self._save_logs(logs)

    def log_upload(self, username: str, filenames: List[str], department: str,
                   total_size: int):
        """
        记录文档上传日志

        Args:
            username: 用户名
            filenames: 文件名列表
            department: 部门
            total_size: 总文件大小（字节）
        """
        logs = self._load_logs()

        logs.append({
            "timestamp": datetime.now().isoformat(),
            "event_type": "upload",
            "username": username,
            "filenames": filenames,
            "department": department,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "details": f"上传 {len(filenames)} 个文件到 {department} 部门"
        })

        self._save_logs(logs)

    def log_ingest(self, username: str, department: str, doc_count: int, chunk_count: int):
        """
        记录入库日志

        Args:
            username: 用户名
            department: 部门
            doc_count: 文档数量
            chunk_count: 分块数量
        """
        logs = self._load_logs()

        logs.append({
            "timestamp": datetime.now().isoformat(),
            "event_type": "ingest",
            "username": username,
            "department": department,
            "doc_count": doc_count,
            "chunk_count": chunk_count,
            "details": f"入库 {doc_count} 个文档，生成 {chunk_count} 个分块"
        })

        self._save_logs(logs)

    def log_user_management(self, admin_username: str, action: str,
                           target_username: str, details: str = ""):
        """
        记录用户管理日志

        Args:
            admin_username: 管理员用户名
            action: 操作类型（add/delete/update）
            target_username: 目标用户名
            details: 详细信息
        """
        logs = self._load_logs()

        logs.append({
            "timestamp": datetime.now().isoformat(),
            "event_type": "user_management",
            "admin_username": admin_username,
            "action": action,
            "target_username": target_username,
            "details": details or f"{action} 用户 {target_username}"
        })

        self._save_logs(logs)

    def get_logs(self, event_type: Optional[str] = None,
                 username: Optional[str] = None,
                 limit: int = 100) -> List[Dict]:
        """
        获取日志记录

        Args:
            event_type: 事件类型过滤
            username: 用户名过滤
            limit: 返回数量限制

        Returns:
            日志列表
        """
        logs = self._load_logs()

        # 过滤
        if event_type:
            logs = [l for l in logs if l.get("event_type") == event_type]
        if username:
            logs = [l for l in logs if l.get("username") == username]

        # 按时间倒序
        logs.sort(key=lambda x: x.get("timestamp", ""), reverse=True)

        return logs[:limit]

    def clear_logs(self):
        """清空日志"""
        self._save_logs([])


# 全局实例
audit_logger = AuditLogger()
