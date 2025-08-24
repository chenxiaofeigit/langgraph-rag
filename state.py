from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage


class RAGState(BaseModel):
    question: str
    documents: List[Document] = Field(default_factory=list)
    context: str = ""
    answer: str = ""
    messages: List[BaseMessage] = Field(default_factory=list)