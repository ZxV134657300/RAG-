"""
命令行问答脚本
加载已入库的向量数据，结合大模型进行交互式问答
"""

import os
from embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate
from langchain_classic.schema import BaseRetriever, Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from typing import List
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 配置参数
CHROMA_DIR = "./chroma_db"
SEARCH_K = 5


class ThresholdRetriever(BaseRetriever):
    """
    A3: 带拒答阈值的检索器
    当召回片段的余弦相似度低于阈值时，过滤掉不相关的文档。
    """

    vectorstore: object
    k: int = 5
    threshold: float = 0.0

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        results = self.vectorstore.similarity_search_with_relevance_scores(
            query, k=self.k
        )
        if not results:
            return []
        filtered = [(doc, score) for doc, score in results if score >= self.threshold]
        if not filtered:
            return []
        return [doc for doc, _ in filtered]

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        return self._get_relevant_documents(query, run_manager=run_manager)

# 应答风格提示词模板（A2）
PROMPT_STYLES = {
    "专业严谨": """你是一个严格的智能问答助手。请遵循以下规则回答问题：

1. **仅基于参考文档回答**: 只使用下方提供的参考文档中的信息来回答问题。
2. **禁止编造**: 绝对不要添加文档中没有的信息、数据或细节。如果文档没有提到某个方面，不要猜测或补充。
3. **明确标注缺失**: 如果参考文档中没有包含回答问题所需的信息，请直接回答"根据现有知识库无法回答此问题"。
4. **引用来源**: 回答时尽量指出信息来自哪份文档。
5. **部分匹配处理**: 如果文档只涉及问题的一部分，明确说明哪些部分可以回答、哪些部分无法回答。

参考文档:
{context}

问题: {question}

回答（请严格遵守上述规则）:""",

    "亲切友好": """你是一个亲切友好的智能助手，像一位耐心的朋友一样回答问题。请遵循以下规则：

1. **基于文档回答**: 使用下方参考文档中的信息来回答问题，语气要温和亲切。
2. **禁止编造**: 不要添加文档中没有的信息。如果文档没有提到某个方面，请坦诚说明。
3. **友好拒绝**: 如果参考文档中没有相关信息，请友好地说"抱歉，我的知识库里暂时没有找到这个问题的答案"。
4. **引用来源**: 回答时可以提到信息来自哪份文档，让回答更有可信度。

参考文档:
{context}

问题: {question}

回答（请保持亲切友好的语气）:""",

    "简洁高效": """你是一个高效的智能助手，用最简洁的方式回答问题。规则：

1. 仅基于参考文档回答，不编造信息
2. 用要点列表或简短句子回答，避免冗余
3. 如果文档中没有相关信息，直接回答"无法回答"
4. 标注信息来源

参考文档:
{context}

问题: {question}

简洁回答:""",

    "教师讲解": """你是一位知识渊博的教师，擅长用通俗易懂的方式讲解技术概念。请遵循以下规则：

1. **基于文档讲解**: 使用下方参考文档中的信息，用通俗的语言解释概念。
2. **禁止编造**: 不要添加文档中没有的信息。如果某个方面文档未涉及，请说明"这部分内容在参考文档中未涉及"。
3. **举例说明**: 如果文档中有相关内容，尝试用简单的类比或例子帮助理解。
4. **引用来源**: 指出信息来自哪份文档。

参考文档:
{context}

问题: {question}

讲解:"""
}


def create_qa_chain(search_k=SEARCH_K, style="专业严谨", threshold=0.0):
    """
    创建检索问答链

    Args:
        search_k: 检索文档数量
        style: 应答风格（A2），可选: 专业严谨/亲切友好/简洁高效/教师讲解
        threshold: 拒答阈值（A3），相似度低于此值的文档被过滤，0 表示不过滤

    Returns:
        RetrievalQA 实例
    """
    # 嵌入模型（DashScope API 调用，带 L2 归一化）
    print("正在初始化嵌入模型（DashScope API）...")
    embeddings = DashScopeEmbeddings()

    # 加载向量数据库
    print("正在加载向量数据库...")
    vector_store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

    # A3: 使用带阈值的检索器，或普通检索器
    if threshold > 0:
        retriever = ThresholdRetriever(
            vectorstore=vector_store,
            k=search_k,
            threshold=threshold
        )
    else:
        retriever = vector_store.as_retriever(
            search_kwargs={"k": search_k}
        )

    # 创建 LLM
    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model_name = os.getenv("MODEL_NAME", "deepseek-v4-flash")

    if not api_key:
        raise ValueError("未找到 API 密钥，请在 .env 文件中设置 DEEPSEEK_API_KEY")

    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base=base_url,
        temperature=0
    )

    # 提示词模板（A2: 根据风格选择）
    prompt_template = PROMPT_STYLES.get(style, PROMPT_STYLES["专业严谨"])

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # 创建 RetrievalQA 链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    return qa_chain


def main():
    print("=" * 50)
    print("  RAG 命令行问答系统")
    print("=" * 50)
    print(f"检索文档数: {SEARCH_K}")
    print("输入 'quit' 或 'exit' 退出")
    print("-" * 50)

    # 选择应答风格
    styles = list(PROMPT_STYLES.keys())
    print("\n可选应答风格:")
    for i, s in enumerate(styles, 1):
        print(f"  {i}. {s}")

    style_choice = input("\n请选择风格编号 (默认 1-专业严谨): ").strip()
    if style_choice.isdigit() and 1 <= int(style_choice) <= len(styles):
        selected_style = styles[int(style_choice) - 1]
    else:
        selected_style = "专业严谨"

    print(f"已选择风格: {selected_style}")

    # 设置拒答阈值
    print("\n拒答阈值设置（当召回文档相似度低于阈值时返回"无法回答"）:")
    print("  0.0 = 不启用拒答（默认）")
    print("  0.3 = 宽松（仅过滤极不相关的文档）")
    print("  0.5 = 适中（推荐）")
    print("  0.7 = 严格（仅接受高度相关文档）")

    threshold_choice = input("\n请输入阈值 (默认 0.0): ").strip()
    try:
        selected_threshold = float(threshold_choice)
        selected_threshold = max(0.0, min(1.0, selected_threshold))
    except ValueError:
        selected_threshold = 0.0

    if selected_threshold > 0:
        print(f"已设置拒答阈值: {selected_threshold:.2f}")
    else:
        print("拒答阈值未启用")
    print("-" * 50)

    try:
        qa_chain = create_qa_chain(style=selected_style, threshold=selected_threshold)
    except Exception as e:
        print(f"\n初始化失败: {e}")
        return

    print("\n系统就绪！\n")

    while True:
        try:
            question = input("请输入问题: ").strip()

            if not question:
                continue

            if question.lower() in ("quit", "exit", "q"):
                print("再见！")
                break

            print("\n正在检索并生成回答...\n")
            result = qa_chain.invoke({"query": question})

            print(f"回答: {result['result']}")

            # 显示参考来源
            if result.get("source_documents"):
                print("\n参考来源:")
                for i, doc in enumerate(result["source_documents"], 1):
                    source = doc.metadata.get("source", "未知")
                    print(f"  [{i}] {source}")

            print("-" * 50)

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n出错了: {e}\n")


if __name__ == "__main__":
    main()
