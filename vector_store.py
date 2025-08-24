from langchain_chroma import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from typing import List, Optional, Dict, Any
import os
import logging
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class VectorStoreManager:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.persist_directory = persist_directory
        self.vectorstore: Optional[Chroma] = None
        self.evaluation_log_path = os.path.join(persist_directory, "evaluation_log.json")

        logger.info(f"初始化向量存储管理器，持久化目录: {persist_directory}")

    def create_vectorstore(self, documents: List[Document]):
        """创建向量存储"""
        logger.info(f"开始创建向量存储，文档数量: {len(documents)}")
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        self.vectorstore.persist()
        logger.info("向量存储创建完成并已持久化")
        return self.vectorstore

    def load_vectorstore(self) -> Optional[Chroma]:
        """加载现有的向量存储"""
        if os.path.exists(self.persist_directory):
            logger.info("加载现有向量存储")
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
            return self.vectorstore
        else:
            logger.warning("向量存储目录不存在，无法加载")
            return None

    def get_retriever(self, k: int = 4):
        """获取检索器"""
        if not self.vectorstore:
            self.load_vectorstore()

        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Please create or load a vector store first.")

        logger.info(f"获取检索器，k值: {k}")
        return self.vectorstore.as_retriever(search_kwargs={"k": k})

    def clear_vectorstore(self):
        """清空向量存储"""
        if os.path.exists(self.persist_directory):
            import shutil
            logger.info("清空向量存储")
            shutil.rmtree(self.persist_directory)
        self.vectorstore = None

    def evaluate_recall(self, query: str, retrieved_docs: List[Document], relevant_doc_hashes: List[str] = None) -> \
    Dict[str, Any]:
        """
        评估召回率

        Args:
            query: 查询问题
            retrieved_docs: 检索到的文档列表
            relevant_doc_hashes: 相关文档的哈希值列表（可选）

        Returns:
            包含评估结果的字典
        """
        logger.info(f"评估查询 '{query}' 的召回率")

        # 获取检索到的文档哈希值
        retrieved_hashes = [doc.metadata.get("chunk_hash", "") for doc in retrieved_docs]

        # 如果没有提供相关文档哈希值，假设所有文档都是相关的（仅用于演示）
        if relevant_doc_hashes is None:
            relevant_doc_hashes = retrieved_hashes
            logger.warning("未提供相关文档哈希值，假设所有检索到的文档都是相关的")

        # 计算召回率
        relevant_retrieved = set(retrieved_hashes) & set(relevant_doc_hashes)
        recall = len(relevant_retrieved) / len(relevant_doc_hashes) if relevant_doc_hashes else 0

        # 计算平均排名
        ranks = []
        for i, doc_hash in enumerate(retrieved_hashes):
            if doc_hash in relevant_doc_hashes:
                ranks.append(i + 1)  # 排名从1开始

        mean_rank = sum(ranks) / len(ranks) if ranks else float('inf')

        # 准备评估结果
        result = {
            "query": query,
            "timestamp": datetime.now().isoformat(),
            "retrieved_count": len(retrieved_docs),
            "relevant_count": len(relevant_doc_hashes),
            "recall": recall,
            "mean_rank": mean_rank,
            "retrieved_hashes": retrieved_hashes,
            "relevant_hashes": relevant_doc_hashes,
            "relevant_retrieved_hashes": list(relevant_retrieved)
        }

        # 记录评估结果
        self._log_evaluation(result)

        logger.info(f"召回率评估完成: 召回率={recall:.2%}, 平均排名={mean_rank:.2f}")
        return result

    def _log_evaluation(self, evaluation_result: Dict[str, Any]):
        """记录评估结果到日志文件"""
        # 确保目录存在
        os.makedirs(os.path.dirname(self.evaluation_log_path), exist_ok=True)

        # 读取现有日志
        evaluations = []
        if os.path.exists(self.evaluation_log_path):
            try:
                with open(self.evaluation_log_path, 'r') as f:
                    evaluations = json.load(f)
            except json.JSONDecodeError:
                logger.warning("评估日志文件损坏，创建新的日志")
                evaluations = []

        # 添加新评估结果
        evaluations.append(evaluation_result)

        # 写入日志文件
        with open(self.evaluation_log_path, 'w') as f:
            json.dump(evaluations, f, indent=2)

        logger.info(f"评估结果已记录到 {self.evaluation_log_path}")

    def get_evaluation_stats(self) -> Dict[str, Any]:
        """获取评估统计信息"""
        if not os.path.exists(self.evaluation_log_path):
            return {"total_evaluations": 0}

        try:
            with open(self.evaluation_log_path, 'r') as f:
                evaluations = json.load(f)

            if not evaluations:
                return {"total_evaluations": 0}

            # 计算平均召回率和平均排名
            recalls = [e["recall"] for e in evaluations]
            mean_ranks = [e["mean_rank"] for e in evaluations if e["mean_rank"] != float('inf')]

            return {
                "total_evaluations": len(evaluations),
                "average_recall": sum(recalls) / len(recalls) if recalls else 0,
                "average_rank": sum(mean_ranks) / len(mean_ranks) if mean_ranks else float('inf'),
                "last_evaluation": evaluations[-1]
            }
        except json.JSONDecodeError:
            logger.error("评估日志文件损坏，无法读取统计信息")
            return {"total_evaluations": 0, "error": "日志文件损坏"}