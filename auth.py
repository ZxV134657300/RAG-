"""
用户认证模块
基于JSON文件的轻量级用户管理系统，支持管理员/普通员工角色
"""

import os
import json
import hashlib
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime


# 用户数据文件路径
USERS_FILE = "./config/users.json"

# 默认部门列表
DEPARTMENTS = ["行政", "人事", "技术", "财务"]


class UserAuth:
    """用户认证管理器"""

    def __init__(self, users_file: str = USERS_FILE):
        self.users_file = Path(users_file)
        self._ensure_users_file()

    def _ensure_users_file(self):
        """确保用户数据文件存在"""
        self.users_file.parent.mkdir(parents=True, exist_ok=True)

        if not self.users_file.exists():
            # 创建默认管理员账号
            default_users = {
                "admin": {
                    "password": self._hash_password("admin123"),
                    "role": "admin",
                    "department": "all",
                    "created_at": datetime.now().isoformat(),
                    "last_login": None
                }
            }
            self._save_users(default_users)
            print(f"已创建默认用户配置: {self.users_file}")
            print("默认管理员账号: admin / admin123")

    def _load_users(self) -> Dict:
        """加载用户数据"""
        try:
            with open(self.users_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def _save_users(self, users: Dict):
        """保存用户数据"""
        with open(self.users_file, 'w', encoding='utf-8') as f:
            json.dump(users, f, ensure_ascii=False, indent=2)

    def _hash_password(self, password: str) -> str:
        """密码哈希（SHA256）"""
        return hashlib.sha256(password.encode()).hexdigest()

    def authenticate(self, username: str, password: str) -> Optional[Dict]:
        """
        验证用户登录

        Args:
            username: 用户名
            password: 密码

        Returns:
            用户信息字典（不含密码），验证失败返回 None
        """
        users = self._load_users()

        if username not in users:
            return None

        user = users[username]
        if user["password"] != self._hash_password(password):
            return None

        # 更新最后登录时间
        user["last_login"] = datetime.now().isoformat()
        users[username] = user
        self._save_users(users)

        # 返回用户信息（不含密码）
        return {
            "username": username,
            "role": user["role"],
            "department": user["department"],
            "created_at": user["created_at"],
            "last_login": user["last_login"]
        }

    def add_user(self, username: str, password: str, role: str = "employee",
                 department: str = "技术") -> bool:
        """
        添加新用户

        Args:
            username: 用户名
            password: 密码
            role: 角色（admin/employee）
            department: 部门

        Returns:
            是否添加成功
        """
        users = self._load_users()

        if username in users:
            return False

        users[username] = {
            "password": self._hash_password(password),
            "role": role,
            "department": department,
            "created_at": datetime.now().isoformat(),
            "last_login": None
        }

        self._save_users(users)
        return True

    def delete_user(self, username: str) -> bool:
        """删除用户"""
        users = self._load_users()

        if username not in users or username == "admin":
            return False

        del users[username]
        self._save_users(users)
        return True

    def update_user(self, username: str, **kwargs) -> bool:
        """更新用户信息"""
        users = self._load_users()

        if username not in users:
            return False

        user = users[username]

        # 可更新字段
        if "password" in kwargs:
            user["password"] = self._hash_password(kwargs["password"])
        if "role" in kwargs:
            user["role"] = kwargs["role"]
        if "department" in kwargs:
            user["department"] = kwargs["department"]

        users[username] = user
        self._save_users(users)
        return True

    def get_user(self, username: str) -> Optional[Dict]:
        """获取用户信息"""
        users = self._load_users()

        if username not in users:
            return None

        user = users[username].copy()
        del user["password"]
        user["username"] = username
        return user

    def get_all_users(self) -> List[Dict]:
        """获取所有用户列表"""
        users = self._load_users()
        result = []

        for username, user in users.items():
            user_info = user.copy()
            del user_info["password"]
            user_info["username"] = username
            result.append(user_info)

        return result

    def get_departments(self) -> List[str]:
        """获取部门列表"""
        return DEPARTMENTS


# 全局实例
auth_manager = UserAuth()
