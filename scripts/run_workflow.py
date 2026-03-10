import sys
from src import get_logger
from src import settings
from src import load_and_split
from src import get_embeddings
from src import build_vectorstore, get_retriever
from src import build_workflow
from langchain_community.tools.tavily_search import TavilySearchResults

logger = get_logger(__name__)

def main(question: str):
    docs = load_and_split(path=settings.CONTEXT_CSV)
    embeddings = get_embeddings()
    vstore = build_vectorstore(docs, embeddings)
    retriever = get_retriever(vstore)
    web_search_tool = TavilySearchResults(k=3)
    app = build_workflow(retriever, web_search_tool)
    inputs = {"question": question}
    for output in app.stream(inputs):
        # print each output state (final generate state contains generation)
        for node_name, value in output.items():
            logger.info("Node '%s' -> %s", node_name, type(value))
    # final value (depends on workflow implementation)
    # The compiled graph returns last 'value' variable in stream - print it if present
    try:
        print("Final output (generation):")
        print(value.get("generation") if isinstance(value, dict) else value)
    except Exception:
        logger.exception("Could not get final generation")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/run_workflow.py \"your question\"")
        sys.exit(1)
    main(sys.argv[1])