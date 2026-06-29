"""
任务3: 检索参数调优测试脚本
1. k=1 vs k=5 对比回答详细程度与准确性
2. 文档外问题测试（幻觉检测）
3. 提示词修改前后对比
"""

import os
from embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = "./chroma_db"

# ===== 提示词模板 =====

# 原始提示词（修改前）
PROMPT_BEFORE = """你是一个智能问答助手。请根据提供的参考文档回答问题。
如果文档中没有相关信息，请明确回答"根据现有知识库无法回答此问题"，不要编造答案。

参考文档:
{context}

问题: {question}

回答:"""

# 改进提示词（修改后）- 增强幻觉抑制
PROMPT_AFTER = """你是一个严格的智能问答助手。请遵循以下规则回答问题：

1. **仅基于参考文档回答**: 只使用下方提供的参考文档中的信息来回答问题。
2. **禁止编造**: 绝对不要添加文档中没有的信息、数据或细节。如果文档没有提到某个方面，不要猜测或补充。
3. **明确标注缺失**: 如果参考文档中没有包含回答问题所需的信息，请直接回答"根据现有知识库无法回答此问题"。
4. **引用来源**: 回答时尽量指出信息来自哪份文档。
5. **部分匹配处理**: 如果文档只涉及问题的一部分，明确说明哪些部分可以回答、哪些部分无法回答。

参考文档:
{context}

问题: {question}

回答（请严格遵守上述规则）:"""


def build_qa_chain(search_k: int, prompt_template: str):
    """构建指定 k 值和提示词的 QA 链"""
    embeddings = DashScopeEmbeddings()
    vector_store = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": search_k})

    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model_name = os.getenv("MODEL_NAME", "deepseek-v4-flash")

    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base=base_url,
        temperature=0
    )

    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )


def print_separator(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def show_sources(result):
    """显示检索到的文档来源"""
    if result.get("source_documents"):
        print("\n  📄 检索到的文档片段:")
        for i, doc in enumerate(result["source_documents"], 1):
            source = doc.metadata.get("source", "未知")
            content_preview = doc.page_content[:100].replace("\n", " ")
            print(f"    [{i}] {source}: {content_preview}...")


def main():
    # 测试问题设计
    # 文档内问题: 答案明确存在于两份文档中
    questions_in_doc = [
        "RAG的核心组件有哪些？",
        "选择嵌入模型时需要考虑哪些因素？",
    ]

    # 文档外问题: 文档中没有相关信息
    questions_out_doc = [
        "Transformer模型的注意力机制是如何工作的？",
        "GPT-4的参数量是多少？",
    ]

    # ===== 实验1: k=1 vs k=5 对比 =====
    print_separator("实验1: k=1 vs k=5 对比测试")
    print("测试问题: " + questions_in_doc[0])

    for k in [1, 5]:
        print(f"\n--- k={k} ---")
        chain = build_qa_chain(search_k=k, prompt_template=PROMPT_BEFORE)
        result = chain.invoke({"query": questions_in_doc[0]})
        print(f"\n  回答:\n  {result['result']}")
        show_sources(result)

    # 第二个文档内问题
    print_separator("实验1续: 第二个文档内问题")
    print("测试问题: " + questions_in_doc[1])

    for k in [1, 5]:
        print(f"\n--- k={k} ---")
        chain = build_qa_chain(search_k=k, prompt_template=PROMPT_BEFORE)
        result = chain.invoke({"query": questions_in_doc[1]})
        print(f"\n  回答:\n  {result['result']}")
        show_sources(result)

    # ===== 实验2: 文档外问题 - 幻觉检测 =====
    print_separator("实验2: 文档外问题（幻觉检测）")
    print("使用原始提示词 + k=3")

    for q in questions_out_doc:
        print(f"\n问题: {q}")
        chain = build_qa_chain(search_k=3, prompt_template=PROMPT_BEFORE)
        result = chain.invoke({"query": q})
        print(f"\n  回答:\n  {result['result']}")
        show_sources(result)

    # ===== 实验3: 修改提示词后的效果对比 =====
    print_separator("实验3: 提示词修改前后对比（文档外问题）")
    print("对比改进提示词对幻觉的抑制效果")

    for q in questions_out_doc:
        print(f"\n问题: {q}")

        # 修改前
        chain_before = build_qa_chain(search_k=3, prompt_template=PROMPT_BEFORE)
        result_before = chain_before.invoke({"query": q})
        print(f"\n  【修改前】回答:\n  {result_before['result']}")

        # 修改后
        chain_after = build_qa_chain(search_k=3, prompt_template=PROMPT_AFTER)
        result_after = chain_after.invoke({"query": q})
        print(f"\n  【修改后】回答:\n  {result_after['result']}")

    # ===== 同时也用文档内问题验证改进提示词不会影响正常回答 =====
    print_separator("实验3续: 改进提示词对文档内问题的影响")
    print("验证改进提示词不会降低正常问题的回答质量")

    for q in questions_in_doc:
        print(f"\n问题: {q}")

        chain_before = build_qa_chain(search_k=3, prompt_template=PROMPT_BEFORE)
        result_before = chain_before.invoke({"query": q})
        print(f"\n  【修改前】回答:\n  {result_before['result']}")

        chain_after = build_qa_chain(search_k=3, prompt_template=PROMPT_AFTER)
        result_after = chain_after.invoke({"query": q})
        print(f"\n  【修改后】回答:\n  {result_after['result']}")


if __name__ == "__main__":
    main()
