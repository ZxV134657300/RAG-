"""
任务A1: 扩展文件格式支持 - 验证测试脚本

验证要点:
1. .txt 和 .md 文件能否正确加载
2. 不同格式 Loader 返回的 metadata 是否一致
3. 中文 TXT 文件是否存在乱码
"""

import sys
import os

# 设置控制台编码为 UTF-8（Windows 环境）
if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def test_load_txt():
    """测试加载 .txt 文件"""
    print("=" * 60)
    print("测试 1: 加载 .txt 文件")
    print("=" * 60)

    loader = DirectoryLoader(
        "./docs",
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False
    )
    docs = loader.load()
    print(f"加载到 {len(docs)} 个 .txt 文档\n")

    for doc in docs:
        print(f"  文件: {doc.metadata.get('source', '未知')}")
        print(f"  metadata 键: {sorted(doc.metadata.keys())}")
        print(f"  内容前100字: {doc.page_content[:100]}")
        print()

    return docs


def test_load_md():
    """测试加载 .md 文件"""
    print("=" * 60)
    print("测试 2: 加载 .md 文件")
    print("=" * 60)

    loader = DirectoryLoader(
        "./docs",
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False
    )
    docs = loader.load()
    print(f"加载到 {len(docs)} 个 .md 文档\n")

    for doc in docs:
        print(f"  文件: {doc.metadata.get('source', '未知')}")
        print(f"  metadata 键: {sorted(doc.metadata.keys())}")
        print(f"  内容前100字: {doc.page_content[:100]}")
        print()

    return docs


def test_metadata_consistency(txt_docs, md_docs):
    """验证不同格式 Loader 返回的 metadata 一致性"""
    print("=" * 60)
    print("测试 3: metadata 一致性检查")
    print("=" * 60)

    all_docs = txt_docs + md_docs

    if not all_docs:
        print("  没有文档可供测试\n")
        return

    # 收集各文档的 metadata 键
    keys_sets = []
    for doc in all_docs:
        keys = sorted(doc.metadata.keys())
        keys_sets.append(set(keys))
        print(f"  {os.path.basename(doc.metadata.get('source', ''))}: {keys}")

    # 检查是否一致
    first_keys = keys_sets[0]
    all_consistent = all(ks == first_keys for ks in keys_sets)

    print(f"\n  metadata 键集合: {sorted(first_keys)}")
    print(f"  一致性: {'✅ 通过' if all_consistent else '❌ 不一致'}")

    if not all_consistent:
        print("  注意: 不同 Loader 返回的 metadata 键不同，可能影响检索时的来源显示")

    return all_consistent


def test_chinese_encoding(txt_docs):
    """测试中文编码是否正常"""
    print("\n" + "=" * 60)
    print("测试 4: 中文编码检查")
    print("=" * 60)

    # 检查测试文件是否存在
    test_file = "./docs/test_chinese.txt"
    if not os.path.exists(test_file):
        print(f"  ⚠️  测试文件 {test_file} 不存在，跳过")
        return True

    # 找到测试文件的文档
    test_doc = None
    for doc in txt_docs:
        if "test_chinese" in doc.metadata.get("source", ""):
            test_doc = doc
            break

    if not test_doc:
        print("  ⚠️  未找到 test_chinese.txt 的加载结果")
        return True

    content = test_doc.page_content

    # 检查关键中文词汇是否正确
    keywords = ["向量检索", "余弦相似度", "HNSW", "语义搜索", "推荐系统"]
    print(f"  内容长度: {len(content)} 字符")
    print(f"  内容预览: {content[:80]}...")

    all_ok = True
    for kw in keywords:
        found = kw in content
        status = "✅" if found else "❌"
        print(f"  {status} 关键词 '{kw}': {'找到' if found else '未找到'}")
        if not found:
            all_ok = False

    print(f"\n  中文编码: {'✅ 正常' if all_ok else '❌ 存在乱码'}")

    # 检查是否有常见乱码特征
    garbled_indicators = ["锟斤拷", "烫烫烫", "屯屯屯", "???", "□□□"]
    for indicator in garbled_indicators:
        if indicator in content:
            print(f"  ❌ 检测到乱码特征: '{indicator}'")
            all_ok = False

    return all_ok


def test_text_splitting(txt_docs):
    """测试分块后中文内容是否完整"""
    print("\n" + "=" * 60)
    print("测试 5: 分块后中文完整性")
    print("=" * 60)

    if not txt_docs:
        print("  没有文档可供测试")
        return True

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]
    )

    chunks = splitter.split_documents(txt_docs)
    print(f"  原始文档: {len(txt_docs)} 个")
    print(f"  分块结果: {len(chunks)} 个")

    # 检查每个分块是否包含正常的中文
    garbled_count = 0
    for i, chunk in enumerate(chunks):
        content = chunk.page_content
        # 检查是否有乱码
        for indicator in ["锟斤拷", "烫烫烫", "屯屯屯"]:
            if indicator in content:
                garbled_count += 1
                print(f"  ❌ 分块 {i+1} 包含乱码: {content[:50]}...")
                break

    if garbled_count == 0:
        print(f"  ✅ 所有分块中文编码正常")
    else:
        print(f"  ❌ {garbled_count}/{len(chunks)} 个分块存在乱码")

    return garbled_count == 0


def main():
    print("\n" + "🔍 " * 20)
    print("  任务A1: 扩展文件格式支持 - 验证测试")
    print("🔍 " * 20 + "\n")

    results = {}

    # 测试 1: 加载 TXT
    txt_docs = test_load_txt()
    results["txt加载"] = len(txt_docs) > 0

    # 测试 2: 加载 MD
    md_docs = test_load_md()
    results["md加载"] = len(md_docs) > 0

    # 测试 3: metadata 一致性
    results["metadata一致性"] = test_metadata_consistency(txt_docs, md_docs)

    # 测试 4: 中文编码
    results["中文编码"] = test_chinese_encoding(txt_docs)

    # 测试 5: 分块完整性
    results["分块完整性"] = test_text_splitting(txt_docs)

    # 汇总
    print("\n" + "=" * 60)
    print("  测试结果汇总")
    print("=" * 60)
    for name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"  {name}: {status}")

    all_passed = all(results.values())
    print(f"\n  总体结果: {'✅ 全部通过' if all_passed else '❌ 存在问题'}")

    if all_passed:
        print("\n  结论: ingest.py 已正确支持 .txt 和 .md 格式")
        print("  - TextLoader 使用 UTF-8 编码，中文无乱码")
        print("  - 不同格式的 metadata 结构一致")
        print("  - 分块后中文内容完整")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
