from langgraph.graph import StateGraph, END
from typing import Dict
from state import RAGState
from vector_store import VectorStoreManager
from llm_client import DeepSeekClient
import logging

logger = logging.getLogger(__name__)


class RAGGraph:
    def __init__(self):
        self.vector_store_manager = VectorStoreManager()
        self.llm_client = DeepSeekClient()
        self.graph = self._build_graph()
        logger.info("RAG图初始化完成")

    def _retrieve_documents(self, state: RAGState) -> Dict[str, list]:
        """检索相关文档"""
        try:
            logger.info(f"检索相关文档，查询: {state.question}")
            retriever = self.vector_store_manager.get_retriever(k=4)
            documents = retriever.invoke(state.question)
            logger.info(f"检索到 {len(documents)} 个相关文档")
            return {"documents": documents}
        except Exception as e:
            logger.error(f"检索文档时出错: {e}")
            return {"documents": []}

    def _format_context(self, state: RAGState) -> Dict[str, str]:
        """格式化上下文"""
        if not state.documents:
            logger.warning("没有检索到相关文档")
            return {"context": ""}

        logger.info("格式化检索到的文档为上下文")
        context_parts = []
        for i, doc in enumerate(state.documents):
            section_info = f"来自 '{doc.metadata.get('section_title', '未知章节')}' 章节" if doc.metadata.get(
                'section_title') else ""
            context_parts.append(f"[文档 {i + 1} {section_info}]:\n{doc.page_content}")

        context = "\n\n".join(context_parts)
        return {"context": context}

    def _generate_answer(self, state: RAGState) -> Dict[str, str]:
        """生成答案"""
        logger.info("基于上下文生成答案")
        answer = self.llm_client.generate(
            prompt=state.question,
            context=state.context
        )
        logger.info("答案生成完成")
        return {"answer": answer}

    def _build_graph(self) -> StateGraph:
        """构建图"""
        logger.info("构建RAG图")
        workflow = StateGraph(RAGState)

        # 添加节点
        workflow.add_node("retrieve", self._retrieve_documents)
        workflow.add_node("format_context", self._format_context)
        workflow.add_node("generate", self._generate_answer)

        # 设置边
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "format_context")
        workflow.add_edge("format_context", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def invoke(self, question: str, evaluate: bool = False, relevant_hashes: List[str] = None):
        """执行图"""
        logger.info(f"执行RAG图，问题: {question}")
        initial_state = RAGState(question=question)
        result = self.graph.invoke(initial_state)

        # 如果需要评估召回率
        if evaluate:
            recall_result = self.vector_store_manager.evaluate_recall(
                question, result.documents, relevant_hashes
            )
            result.recall_evaluation = recall_result

        logger.info("RAG图执行完成")
        return result