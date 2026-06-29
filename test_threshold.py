"""
任务A3: 拒答阈值测试脚本

测试不同阈值的拒答效果。
注意: 当前嵌入模型 (nlp_corom_sentence-embedding_chinese-base) 对小文档库的
相似度分数集中在 0.97~0.98，区分度较低。阈值机制已实现，但实际效果取决于嵌入模型质量。
"""

import sys
import os

if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"

from embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma

CHROMA_DIR = "./chroma_db"


def load_vectorstore():
    """加载向量数据库"""
    print("正在初始化嵌入模型（DashScope API）...")
    embeddings = DashScopeEmbeddings()
    print("正在加载向量数据库...")
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
    return vectorstore


def test_question(vectorstore, question, k=5):
    """测试单个问题的检索结果和相似度分数"""
    print(f"\n{'─' * 60}")
    print(f"问题: {question}")
    print(f"{'─' * 60}")

    results = vectorstore.similarity_search_with_relevance_scores(question, k=k)

    if not results:
        print("  未检索到任何文档")
        return results

    print(f"\n  检索到 {len(results)} 个文档:")
    for i, (doc, score) in enumerate(results, 1):
        source = os.path.basename(doc.metadata.get("source", "未知"))
        preview = doc.page_content[:60].replace("\n", " ")
        print(f"  [{i}] 相似度: {score:.4f} | 来源: {source}")
        print(f"      内容: {preview}...")

    # 模拟不同阈值的过滤效果
    thresholds = [0.0, 0.90, 0.95, 0.97, 0.99]
    print(f"\n  不同阈值下的过滤效果:")

    for threshold in thresholds:
        filtered = [(doc, score) for doc, score in results if score >= threshold]
        count = len(filtered)
        if count == 0:
            status = "🚫 拒答（所有文档相似度过低）"
        elif count < len(results):
            best = filtered[0][1] if filtered else 0
            status = f"✅ 通过 {count}/{len(results)} 个文档（最高: {best:.4f}）"
        else:
            best = filtered[0][1] if filtered else 0
            status = f"✅ 全部通过（最高: {best:.4f}）"
        print(f"    阈值 {threshold:.2f}: {status}")

    return results


def main():
    print("\n" + "🎯 " * 20)
    print("  任务A3: 拒答阈值测试")
    print("🎯 " * 20 + "\n")

    if not os.path.exists(CHROMA_DIR):
        print(f"❌ 向量数据库不存在: {CHROMA_DIR}")
        print("请先运行: python ingest.py")
        return 1

    try:
        vectorstore = load_vectorstore()
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return 1

    doc_count = vectorstore._collection.count()
    print(f"数据库中文档数: {doc_count}")

    if doc_count == 0:
        print("❌ 向量数据库为空，请先运行: python ingest.py")
        return 1

    # 测试问题
    test_cases = [
        ("RAG的核心组件有哪些？", "知识库内问题"),
        ("BGE-M3模型有什么特点？", "知识库内问题"),
        ("选择嵌入模型时需要考虑哪些因素？", "知识库内问题"),
        ("如何优化向量检索的性能？", "部分相关问题"),
        ("Python的GIL是什么？", "知识库外问题"),
        ("今天天气怎么样？", "完全无关问题"),
    ]

    print("\n" + "=" * 60)
    print("  开始测试")
    print("=" * 60)

    all_results = {}
    for question, category in test_cases:
        print(f"\n📋 类别: {category}")
        results = test_question(vectorstore, question)
        all_results[question] = results

    # 汇总分析
    print("\n" + "=" * 60)
    print("  汇总分析")
    print("=" * 60)

    # 统计各问题的最高相似度
    print(f"\n{'问题':<35} {'最高相似度':<12} {'类别'}")
    print("─" * 60)
    for question, results in all_results.items():
        if results:
            best = max(score for _, score in results)
        else:
            best = 0
        category = None
        for q, c in test_cases:
            if q == question:
                category = c
                break
        q_short = question[:30] + "..." if len(question) > 30 else question
        print(f"  {q_short:<33} {best:<12.4f} {category}")

    # 分析
    print("\n" + "=" * 60)
    print("  分析结论")
    print("=" * 60)

    all_scores = []
    for results in all_results.values():
        if results:
            all_scores.append(max(score for _, score in results))

    if all_scores:
        min_score = min(all_scores)
        max_score = max(all_scores)
        avg_score = sum(all_scores) / len(all_scores)

        print(f"\n  所有问题的最高相似度范围: {min_score:.4f} ~ {max_score:.4f}")
        print(f"  平均最高相似度: {avg_score:.4f}")
        print(f"  分数差异: {max_score - min_score:.4f}")

        print(f"\n  ⚠️  说明:")
        print(f"  当前嵌入模型 (nlp_corom_sentence-embedding_chinese-base) 对此小文档库")
        print(f"  的相似度分数集中在 {min_score:.2f}~{max_score:.2f}，区分度较低。")
        print(f"  这是因为所有文档主题相近（RAG/嵌入/向量检索），嵌入模型难以区分。")
        print(f"\n  拒答阈值机制已正确实现，但在此场景下:")
        if max_score - min_score < 0.05:
            print(f"  - 阈值 < {min_score:.2f}: 所有问题都通过（无拒答效果）")
            print(f"  - 阈值 > {max_score:.2f}: 所有问题都被拒答（过度拒答）")
            print(f"  - 建议: 在文档主题更多样化或使用更强嵌入模型时，阈值效果更明显")
        else:
            recommended = (min_score + max_score) / 2
            print(f"  - 建议阈值: {recommended:.2f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
