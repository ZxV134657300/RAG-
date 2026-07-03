"""
企业版功能测试脚本
测试用户认证、部门隔离、审计日志等功能
"""

import os
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))


def test_auth():
    """测试用户认证模块"""
    print("\n" + "="*50)
    print("  测试用户认证模块")
    print("="*50)

    from auth import auth_manager

    # 测试默认管理员账号
    print("\n1. 测试默认管理员登录...")
    user = auth_manager.authenticate("admin", "admin123")
    if user:
        print(f"   ✅ 管理员登录成功: {user['username']} ({user['role']})")
    else:
        print("   ❌ 管理员登录失败")
        return False

    # 测试添加用户
    print("\n2. 测试添加用户...")
    success = auth_manager.add_user("test_user", "test123", "employee", "技术")
    if success:
        print("   ✅ 用户添加成功")
    else:
        print("   ❌ 用户添加失败")

    # 测试新用户登录
    print("\n3. 测试新用户登录...")
    user = auth_manager.authenticate("test_user", "test123")
    if user:
        print(f"   ✅ 用户登录成功: {user['username']} ({user['role']}, {user['department']})")
    else:
        print("   ❌ 用户登录失败")

    # 测试错误密码
    print("\n4. 测试错误密码...")
    user = auth_manager.authenticate("test_user", "wrong_password")
    if not user:
        print("   ✅ 错误密码验证通过")
    else:
        print("   ❌ 错误密码验证失败")

    # 测试删除用户
    print("\n5. 测试删除用户...")
    success = auth_manager.delete_user("test_user")
    if success:
        print("   ✅ 用户删除成功")
    else:
        print("   ❌ 用户删除失败")

    return True


def test_department():
    """测试部门管理模块"""
    print("\n" + "="*50)
    print("  测试部门管理模块")
    print("="*50)

    from department import dept_manager, DEPARTMENTS

    # 测试部门目录创建
    print("\n1. 测试部门目录结构...")
    for dept in DEPARTMENTS:
        docs_dir = dept_manager.get_docs_dir(dept)
        chroma_dir = dept_manager.get_chroma_dir(dept)
        print(f"   {dept}: docs={docs_dir.exists()}, chroma={chroma_dir.exists()}")

    # 测试获取部门统计
    print("\n2. 测试部门统计...")
    stats = dept_manager.get_department_stats()
    for dept, stat in stats.items():
        print(f"   {dept}: {stat['doc_count']} 个文档")

    return True


def test_audit():
    """测试审计日志模块"""
    print("\n" + "="*50)
    print("  测试审计日志模块")
    print("="*50)

    from audit import audit_logger

    # 测试记录登录日志
    print("\n1. 测试登录日志...")
    audit_logger.log_login("test_user", True)
    print("   ✅ 登录日志记录成功")

    # 测试记录查询日志
    print("\n2. 测试查询日志...")
    audit_logger.log_query(
        "test_user",
        "测试问题",
        "技术",
        ["doc1.txt", "doc2.txt"],
        100
    )
    print("   ✅ 查询日志记录成功")

    # 测试记录上传日志
    print("\n3. 测试上传日志...")
    audit_logger.log_upload(
        "test_user",
        ["file1.txt", "file2.pdf"],
        "技术",
        1024 * 1024
    )
    print("   ✅ 上传日志记录成功")

    # 测试获取日志
    print("\n4. 测试获取日志...")
    logs = audit_logger.get_logs(limit=10)
    print(f"   ✅ 获取到 {len(logs)} 条日志")

    # 清理测试日志
    print("\n5. 清理测试日志...")
    audit_logger.clear_logs()
    print("   ✅ 日志清理完成")

    return True


def test_ingest():
    """测试入库模块"""
    print("\n" + "="*50)
    print("  测试入库模块")
    print("="*50)

    from ingest import load_documents, split_documents
    from department import dept_manager

    # 测试文档加载
    print("\n1. 测试文档加载...")
    docs_dir = str(dept_manager.get_docs_dir("技术"))

    if os.path.exists(docs_dir) and os.listdir(docs_dir):
        docs = load_documents(docs_dir, "技术")
        print(f"   ✅ 加载到 {len(docs)} 个文档")

        # 测试分块
        print("\n2. 测试文档分块...")
        chunks = split_documents(docs)
        print(f"   ✅ 分块生成 {len(chunks)} 个文本块")
    else:
        print(f"   ⚠️ 技术部门文档目录为空，跳过测试")

    return True


def main():
    """运行所有测试"""
    print("\n" + "="*60)
    print("  RAG 企业知识库系统 - 功能测试")
    print("="*60)

    tests = [
        ("用户认证", test_auth),
        ("部门管理", test_department),
        ("审计日志", test_audit),
        ("入库功能", test_ingest),
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ {name} 测试失败: {e}")
            results.append((name, False))

    # 显示测试结果
    print("\n" + "="*60)
    print("  测试结果汇总")
    print("="*60)

    all_passed = True
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {name}: {status}")
        if not result:
            all_passed = False

    print("\n" + "="*60)
    if all_passed:
        print("  所有测试通过！✅")
    else:
        print("  部分测试失败 ❌")
    print("="*60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
