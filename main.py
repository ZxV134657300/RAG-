"""
RAG系统测试脚本
演示如何使用RAG系统进行文档检索
"""

import os
import sys


def test_basic_usage():
    """测试基本使用流程"""
    from rag_system import RAGSystem

    print("=" * 80)
    print("RAG系统测试")
    print("=" * 80)

    # 初始化RAG系统(使用默认本地模型)
    print("\n[1/4] 初始化RAG系统...")
    rag = RAGSystem(vector_store_path="./chroma_db")

    # 添加示例文档
    print("\n[2/4] 加载示例文档...")
    docs_dir = os.path.join(os.path.dirname(__file__), "docs")

    if os.path.exists(docs_dir):
        rag.add_documents_from_directory(
            docs_dir,
            chunk_size=500,
            chunk_overlap=50
        )
    else:
        print(f"警告: 文档目录不存在: {docs_dir}")
        # 添加一些示例文本
        sample_text = """
        RAG是一种将检索系统与生成式AI相结合的技术。
        它通过从外部知识库中检索相关信息来增强LLM的回答能力。
        BGE-M3是一个强大的多语言嵌入模型,支持100多种语言。
        """
        rag.add_text(sample_text, metadata={"source": "sample"})

    # 显示统计信息
    stats = rag.get_stats()
    print(f"\n[3/4] 系统统计:")
    print(f"  - 文档数量: {stats['document_count']}")
    print(f"  - 嵌入模型: {stats['embedding_model']}")
    print(f"  - 向量库路径: {stats['vector_store_path']}")

    # 执行查询测试
    print("\n[4/4] 执行查询测试...")
    test_questions = [
        "什么是RAG?",
        "BGE-M3有什么特点?",
        "嵌入模型有哪些?"
    ]

    for question in test_questions:
        print("\n" + "=" * 80)
        result = rag.query_with_context(question, top_k=3)
        print(result)

    print("\n" + "=" * 80)
    print("测试完成!")
    print("=" * 80)


def test_custom_query():
    """交互式查询测试"""
    from rag_system import RAGSystem

    print("\n进入交互查询模式 (输入 'quit' 退出)\n")

    # 检查是否有已索引的文档
    rag = RAGSystem()

    while True:
        question = input("\n请输入问题: ").strip()

        if question.lower() in ['quit', 'exit', 'q']:
            print("再见!")
            break

        if not question:
            continue

        result = rag.query_with_context(question, top_k=3)
        print("\n" + result)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        test_custom_query()
    else:
        test_basic_usage()
