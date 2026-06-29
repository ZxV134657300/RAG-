"""
RAG 智能问答系统 - Streamlit Web 界面
基于 st.chat_message 实现 chat 风格对话，支持历史记录和参数调节
"""

import os
import streamlit as st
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


class ThresholdRetriever(BaseRetriever):
    """
    A3: 带拒答阈值的检索器
    当召回片段的余弦相似度低于阈值时，过滤掉不相关的文档。
    如果所有文档都被过滤，则返回空列表，触发"无法回答"。

    ChromaDB 使用余弦距离（distance），范围 [0, 2]:
    - 0 = 完全相同
    - 1 = 正交（无关）
    - 2 = 完全相反

    相似度（relevance） = 1 - distance
    阈值基于相似度: 越高越严格（如 0.5 表示相似度需 >= 50%）
    """

    vectorstore: object  # Chroma 实例
    k: int = 5
    threshold: float = 0.0  # 相似度阈值，低于此值的文档被过滤（0 表示不过滤）

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        # 使用带相似度分数的搜索
        results = self.vectorstore.similarity_search_with_relevance_scores(
            query, k=self.k
        )

        if not results:
            return []

        # 过滤掉相似度低于阈值的文档
        filtered = [(doc, score) for doc, score in results if score >= self.threshold]

        if not filtered:
            # 所有文档都不满足阈值，返回空列表 → 触发"无法回答"
            return []

        return [doc for doc, _ in filtered]

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        return self._get_relevant_documents(query, run_manager=run_manager)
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


def init_session_state():
    """
    初始化 Streamlit 会话状态 (st.session_state)

    st.session_state 的作用:
    - Streamlit 每次交互（点击按钮、输入文字）都会从头到尾重新执行整个脚本
    - st.session_state 是一个字典式的状态容器，在整个会话期间持久保存数据
    - 它解决了"脚本重跑后变量丢失"的问题，让对话历史、模型实例等跨轮次保留
    - 只有当用户刷新页面或关闭标签页时，状态才会重置

    本系统用到的 session_state 变量:
    - messages: 存储对话历史 [{"role": "user/assistant", "content": "..."}]
    - qa_chain: 缓存已构建的 RetrievalQA 链，避免每次提问都重新加载模型
    - current_k: 当前检索文档数量，由侧边栏滑块控制
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None
    if "current_k" not in st.session_state:
        st.session_state.current_k = 5
    if "current_style" not in st.session_state:
        st.session_state.current_style = "专业严谨"
    if "current_threshold" not in st.session_state:
        st.session_state.current_threshold = 0.0


def build_qa_chain(search_k: int = 3, style: str = "专业严谨", threshold: float = 0.0):
    """
    构建 RetrievalQA 检索问答链

    Args:
        search_k: 检索文档数量
        style: 应答风格（A2），可选: 专业严谨/亲切友好/简洁高效/教师讲解
        threshold: 拒答阈值（A3），相似度低于此值的文档被过滤，0 表示不过滤

    Returns:
        RetrievalQA 实例
    """
    # 嵌入模型（DashScope API 调用，带 L2 归一化）
    embeddings = DashScopeEmbeddings()

    # 向量数据库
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

    # LLM（从 .env 读取配置）
    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model_name = os.getenv("MODEL_NAME", "deepseek-v4-flash")

    if not api_key:
        st.error("未找到 API 密钥，请在 .env 文件中设置 DEEPSEEK_API_KEY")
        return None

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

    # 构建 QA 链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    return qa_chain


def render_sidebar():
    """渲染侧边栏"""
    with st.sidebar:
        st.header("系统设置")

        # 检索数量 k 滑块
        st.subheader("检索参数")
        k_value = st.slider(
            "检索文档数量 (k)",
            min_value=1,
            max_value=10,
            value=st.session_state.current_k,
            step=1,
            help="调整每次提问时从知识库中检索的文档片段数量"
        )
        st.caption("k 值越大，召回的文档片段越多，回答越全面但可能引入噪声；k 值越小，回答越精简但可能遗漏信息。")

        # k 值变化时重建 QA 链
        if k_value != st.session_state.current_k:
            st.session_state.current_k = k_value
            st.session_state.qa_chain = None
            st.info(f"检索数量已调整为 {k_value}，下次提问生效")

        st.divider()

        # A2: 应答风格选择
        st.subheader("应答风格")
        style_value = st.selectbox(
            "助手应答风格",
            options=list(PROMPT_STYLES.keys()),
            index=list(PROMPT_STYLES.keys()).index(st.session_state.current_style),
            help="选择助手的回答风格，不同风格会影响回答的语气和详细程度"
        )

        # 风格说明
        style_descriptions = {
            "专业严谨": "严格基于文档，不编造，适合正式场景",
            "亲切友好": "温和亲切的语气，像朋友交流",
            "简洁高效": "要点列表，简短直接，快速获取信息",
            "教师讲解": "通俗易懂，举例说明，适合学习场景"
        }
        st.caption(f"💡 {style_descriptions.get(style_value, '')}")

        # 风格变化时重建 QA 链
        if style_value != st.session_state.current_style:
            st.session_state.current_style = style_value
            st.session_state.qa_chain = None
            st.info(f"应答风格已切换为「{style_value}」，下次提问生效")

        st.divider()

        # A3: 拒答阈值设置
        st.subheader("拒答阈值")
        threshold_value = st.slider(
            "相似度阈值",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.current_threshold,
            step=0.01,
            help='当召回文档的相似度低于此阈值时，系统将返回"无法回答"而非编造答案。设为 0 表示不启用拒答。'
        )

        # 阈值说明
        if threshold_value == 0:
            st.caption("🚫 拒答阈值未启用，系统始终尝试回答")
        elif threshold_value <= 0.90:
            st.caption(f"⚠️ 阈值 {threshold_value:.2f}（宽松）：仅过滤极不相关的文档")
        elif threshold_value <= 0.96:
            st.caption(f"✅ 阈值 {threshold_value:.2f}（适中）：推荐范围")
        else:
            st.caption(f"🔒 阈值 {threshold_value:.2f}（严格）：仅接受高度相关的文档，可能拒答正常问题")

        # 阈值变化时重建 QA 链
        if threshold_value != st.session_state.current_threshold:
            st.session_state.current_threshold = threshold_value
            st.session_state.qa_chain = None
            st.info(f"拒答阈值已调整为 {threshold_value:.2f}，下次提问生效")

        st.divider()

        # 系统状态
        if os.path.exists(CHROMA_DIR):
            st.success("向量数据库: 已就绪")
        else:
            st.warning("向量数据库: 未找到，请先运行 python ingest.py")

        # API 配置状态
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if api_key:
            st.success("API 密钥: 已配置")
        else:
            st.error("API 密钥: 未配置")

        st.divider()

        # 文档管理
        st.subheader("文档管理")

        # 显示当前已入库的文档
        docs_dir = "./docs"
        if os.path.exists(docs_dir):
            existing_files = os.listdir(docs_dir)
            if existing_files:
                st.caption(f"当前知识库文档 ({len(existing_files)} 个)：")
                for f in existing_files:
                    st.caption(f"  📄 {f}")
            else:
                st.caption("知识库暂无文档")

        st.divider()

        # 文件上传
        uploaded_files = st.file_uploader(
            "上传文档到知识库",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
            help="支持 .txt、.md、.pdf 格式，可同时上传多个文件"
        )

        if uploaded_files:
            saved_count = 0
            for uploaded_file in uploaded_files:
                save_path = os.path.join(docs_dir, uploaded_file.name)
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                saved_count += 1
            st.success(f"已上传 {saved_count} 个文件到 docs/")
            # 清除 QA 链缓存，强制重新入库后才生效
            st.session_state.qa_chain = None

        st.divider()

        # 重新入库按钮
        if st.button("🔄 重新入库", help="重新处理 docs/ 目录中的所有文档，更新向量数据库"):
            with st.spinner("正在重新入库，请稍候..."):
                try:
                    # 动态调用入库逻辑
                    from ingest import load_documents, split_documents, create_vector_store
                    import shutil

                    docs = load_documents(docs_dir)
                    if not docs:
                        st.error("docs/ 目录中没有找到文档")
                    else:
                        chunks = split_documents(docs)
                        chunks = [c for c in chunks if c.page_content.strip()]

                        # 删除旧向量库
                        if os.path.exists(CHROMA_DIR):
                            shutil.rmtree(CHROMA_DIR)

                        create_vector_store(chunks)
                        st.session_state.qa_chain = None
                        st.success(f"重新入库完成！共 {len(docs)} 个文档，{len(chunks)} 个文本块")
                        st.rerun()
                except Exception as e:
                    st.error(f"入库失败: {e}")

        st.divider()

        # 清空对话
        if st.button("清空对话历史"):
            st.session_state.messages = []
            st.rerun()

        st.divider()

        # 使用帮助
        with st.expander("使用帮助"):
            st.markdown("""
            **首次使用：**
            1. 确认 `.env` 中配置了 API 密钥
            2. 上传文档或确认 docs/ 中已有文档
            3. 点击「重新入库」构建向量数据库
            4. 在对话框输入问题

            **添加新文档：**
            1. 通过上方上传区域添加文件
            2. 点击「重新入库」更新知识库

            **调整检索数量：**
            拖动上方滑块改变 k 值，
            系统会召回不同数量的参考文档，
            回答内容随之变化。
            """)


def main():
    """主函数"""
    st.set_page_config(
        page_title="古诗词智能问答助手",
        page_icon="📖",
        layout="wide"
    )

    init_session_state()
    render_sidebar()

    # 页面标题
    st.title("古诗词智能问答助手")
    st.caption("基于 RAG 技术的古典诗词问答系统，涵盖唐诗、宋词、元曲与边塞咏物诗词")

    # 欢迎语（对话为空时显示）
    if not st.session_state.messages:
        st.markdown("""
        👋 **欢迎使用古诗词智能问答助手！**

        本系统的知识库收录了以下诗词篇章：
        - 📜 **唐诗** — 李白、杜甫、王维、王昌龄、杜牧等经典诗作
        - 📜 **宋词** — 苏轼、李清照、辛弃疾、柳永、李煜等名词佳作
        - 📜 **元曲与古体诗** — 马致远、张养浩、白居易、孟郊等名篇
        - 📜 **边塞与咏物诗词** — 王翰、卢纶、王冕、郑燮、于谦等佳作

        你可以尝试以下问题：
        - *《静夜思》表达了什么情感？*
        - *"但愿人长久，千里共婵娟"出自哪首词？*
        - *李清照属于什么诗词流派？*
        - *"会当凌绝顶，一览众山小"蕴含什么道理？*
        - *《竹石》这首诗表达了诗人怎样的志向？*

        > 💡 侧边栏可调节检索文档数量 (k)，当前默认 k={k}。
        """.format(k=st.session_state.current_k))

    # 显示历史对话
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 用户输入
    if question := st.chat_input("请输入您的问题"):
        # 显示用户消息
        with st.chat_message("user"):
            st.markdown(question)
        st.session_state.messages.append({"role": "user", "content": question})

        # 检查向量数据库是否存在
        if not os.path.exists(CHROMA_DIR):
            with st.chat_message("assistant"):
                st.error("向量数据库未找到，请先运行 `python ingest.py` 入库文档")
            st.session_state.messages.append({
                "role": "assistant",
                "content": "向量数据库未找到，请先运行 `python ingest.py` 入库文档"
            })
            return

        # 构建或复用 QA 链
        if st.session_state.qa_chain is None:
            with st.spinner("正在加载模型和向量数据库..."):
                st.session_state.qa_chain = build_qa_chain(
                    search_k=st.session_state.current_k,
                    style=st.session_state.current_style,
                    threshold=st.session_state.current_threshold
                )

        if st.session_state.qa_chain is None:
            return

        # 生成回答
        with st.chat_message("assistant"):
            with st.spinner("正在检索并生成回答..."):
                try:
                    result = st.session_state.qa_chain.invoke({"query": question})
                    answer = result["result"]
                    st.markdown(answer)

                    # 显示参考来源
                    if result.get("source_documents"):
                        with st.expander("参考来源"):
                            for i, doc in enumerate(result["source_documents"], 1):
                                source = doc.metadata.get("source", "未知")
                                page = doc.metadata.get("page", "")
                                page_info = f" (第{page}页)" if page else ""
                                st.markdown(f"**[{i}]** {source}{page_info}")
                                st.caption(doc.page_content[:200] + "...")

                except Exception as e:
                    answer = f"生成回答时出错: {str(e)}"
                    st.error(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
