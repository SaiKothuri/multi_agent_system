import argparse
import logging
import os
import sys

from utils import setup_logging
from rag_agent import RAGAgent, RAGConfig
from api_agent import APIAgent
from supervisor import Supervisor

def main():
    parser = argparse.ArgumentParser(description="Supervisor Orchestrator for RAG + API agents (no LLM).")
    parser.add_argument("--data_dir", type=str, default="./data_txt", help="Directory with .txt files to crawl.")
    parser.add_argument("--persist_dir", type=str, default="./chroma_store", help="Chroma persistence directory.")
    parser.add_argument("--collection", type=str, default="documents", help="Chroma collection name.")
    parser.add_argument("--query", type=str, required=True, help="User question/request.")
    parser.add_argument("--reindex", action="store_true", help="Force re-crawl/re-index before answering.")
    parser.add_argument("--verbose", action="store_true", help="Verbose console logging.")
    args = parser.parse_args()

    setup_logging(verbose=args.verbose or True)
    logging.getLogger().info("Booting orchestrator...")

    rag_cfg = RAGConfig(
        data_dir=r"C:\Users\Lenovo\Desktop\multi-agent-docs",  # or args.data_dir
        persist_dir="./chroma_store",
        collection_name="documents"
    )
    print("4. Before RAGAgent")
    rag = RAGAgent(rag_cfg)
    api = APIAgent()
    sup = Supervisor(rag, api)

    # Reindex if requested or first time (no persist dir)
    if args.reindex or not os.path.exists(args.persist_dir):
        logging.getLogger().info("Building/refreshing index...")
        rag.crawl_and_index()
    else:
        logging.getLogger().info("Using existing Chroma index at %s", args.persist_dir)

    logging.getLogger().info("User query: %s", args.query)
    result = sup.route(args.query)

    print("\n===== ANSWER =====")
    print((result.get("answer") or "").strip() or "(no answer)")
    print("\n===== CITATIONS =====")
    for c in result.get("citations", []):
        print("-", c)

if __name__ == "__main__":
    print(1)
    try:
        print("2. Before Main")
        main()
        print("3. After Main")
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
