import logging
from dataclasses import dataclass
from typing import Any, Dict, Tuple

from rag_agent import RAGAgent
from api_agent import APIAgent

@dataclass
class SupervisorConfig:
    rag_threshold_keywords: Tuple[str, ...] = (
        "doc", "docs", "document", "file", "local", "txt", "folder", "manual", "note", "policy", "handbook", "guide","gradious", "apple", "rollsroyace"
    )
    api_threshold_keywords: Tuple[str, ...] = (
        "weather", "temperature", "forecast", "humidity", "tell me about", "what is", "how", "when", "who", "wiki", "wikipedia"
    )
    rag_top_k: int = 5

class Supervisor:
    def __init__(self, rag: RAGAgent, api: APIAgent, cfg: SupervisorConfig = SupervisorConfig()):
        self.rag = rag
        self.api = api
        self.cfg = cfg
        self.log = logging.getLogger("Supervisor")

    def route(self, query: str) -> Dict[str, Any]:
        ql = query.lower()
        rag_score = sum(1 for k in self.cfg.rag_threshold_keywords if k in ql)
        api_score = sum(1 for k in self.cfg.api_threshold_keywords if k in ql)
        self.log.info("Routing decision -> rag_score=%d, api_score=%d", rag_score, api_score)

        if rag_score > api_score:
            self.log.info("Supervisor: routing to RAG agent")
            return self.rag.search(query, top_k=self.cfg.rag_top_k)
        elif api_score > rag_score:
            self.log.info("Supervisor: routing to API agent")
            return self.api.run(query)
        else:
            self.log.info("Supervisor: tie -> preferring RAG")
            return self.rag.search(query, top_k=self.cfg.rag_top_k)
