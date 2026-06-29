"""
LLM客户端模块
集成DeepSeek API进行文本生成
"""

import os
from typing import List, Dict, Optional
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


class DeepSeekClient:
    """DeepSeek API客户端"""

    def __init__(self, api_key: str = None, base_url: str = None, model: str = "deepseek-v4-flash"):
        """
        初始化DeepSeek客户端

        Args:
            api_key: DeepSeek API密钥,优先使用参数,否则从环境变量读取
            base_url: API基础URL,默认为官方API
            model: 使用的模型名称
        """
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.model = model

        if not self.api_key:
            raise ValueError(
                "未找到DeepSeek API密钥!\n"
                "请设置环境变量 DEEPSEEK_API_KEY 或在初始化时传入api_key参数"
            )

        # 导入openai库(DeepSeek兼容OpenAI API格式)
        try:
            from openai import OpenAI
            # 如果base_url已经以/v1结尾，则不再添加
            if self.base_url.endswith("/v1"):
                final_url = self.base_url
            else:
                final_url = f"{self.base_url}/v1"
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=final_url
            )
        except ImportError:
            raise ImportError("请安装openai库: pip install openai")

    def generate(self,
                 prompt: str,
                 system_prompt: str = None,
                 temperature: float = 0.7,
                 max_tokens: int = 2000) -> str:
        """
        生成文本回复

        Args:
            prompt: 用户提示
            system_prompt: 系统提示词
            temperature: 温度参数(0-1)
            max_tokens: 最大生成token数

        Returns:
            生成的文本
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )

            return response.choices[0].message.content

        except Exception as e:
            return f"API调用失败: {str(e)}"

    def generate_with_context(self,
                              question: str,
                              context_docs: List[Dict],
                              system_prompt: str = None) -> str:
        """
        基于上下文文档生成回答(RAG模式)

        Args:
            question: 用户问题
            context_docs: 相关文档列表
            system_prompt: 自定义系统提示词

        Returns:
            AI生成的回答
        """
        # 构建上下文文本
        context_text = "\n\n".join([
            f"文档片段 {i+1}:\n{doc['content']}"
            for i, doc in enumerate(context_docs)
        ])

        # 默认系统提示词
        if not system_prompt:
            system_prompt = """你是一个智能问答助手。请根据提供的参考文档回答问题。
要求:
1. 严格基于提供的文档内容回答
2. 如果文档中没有相关信息,请说明"根据现有文档无法回答此问题"
3. 回答要准确、简洁、有条理
4. 可以适当引用文档中的关键信息
5. 使用中文回答"""

        # 构建完整提示
        prompt = f"""参考文档:
{context_text}

---

问题: {question}

请根据以上参考文档回答问题:"""

        return self.generate(prompt, system_prompt=system_prompt)


def create_llm_client(api_key: str = None, **kwargs) -> DeepSeekClient:
    """
    工厂函数:创建LLM客户端

    Args:
        api_key: API密钥
        **kwargs: 其他参数

    Returns:
        DeepSeekClient实例
    """
    return DeepSeekClient(api_key=api_key, **kwargs)
