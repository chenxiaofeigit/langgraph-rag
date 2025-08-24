import os
from langchain-openai import ChatOpenAI
from dotenv import load_dotenv
from typing import Optional

load_dotenv()


class DeepSeekClient:
    def __init__(self, api_key: Optional[str] = None):
        # 从环境变量获取API密钥，如果未提供的话
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")

        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY not found in environment variables")

        self.llm = ChatOpenAI(
            model="deepseek-chat",
            openai_api_key=self.api_key,
            openai_api_base="https://api.deepseek.com/v1"
        )

    def generate(self, prompt: str, context: str = "") -> str:
        """生成回答"""
        if context:
            full_prompt = f"""基于以下上下文信息：
                        {context}
                        
                        请回答以下问题：
                        {prompt}
                        
                        如果上下文信息不足以回答问题，请说明这一点，并基于你的知识提供尽可能有帮助的回答。"""
        else:
            full_prompt = prompt

        try:
            response = self.llm.invoke(full_prompt)
            return response.content
        except Exception as e:
            return f"生成回答时出错: {str(e)}"