from typing import List, Dict, Any
from langgraph.graph import END, StateGraph, START
from langchain.schema import Document
from .logger import get_logger
from .rag_chain import make_rag_chain, format_docs
from .grader import make_retrieval_grader

logger = get_logger(__name__)

def build_workflow(retriever, web_search_tool):
    """
    Build the state graph workflow similar to your original script.
    Pass in a retriever object and a web_search_tool (callable).
    Returns compiled app (callable with .stream(inputs)).
    """
    # components
    rag_chain = make_rag_chain()
    retrieval_grader = make_retrieval_grader()

    def retrieve(state):
        logger.info("---RETRIEVE---")
        question = state["question"]
        documents = retriever.get_relevant_documents(question) if hasattr(retriever, "get_relevant_documents") else retriever.invoke(question)
        return {"documents": documents, "question": question}

    def generate(state):
        logger.info("---GENERATE---")
        question = state["question"]
        documents = state["documents"]
        context = format_docs(documents)
        generation = rag_chain.invoke({"context": context, "question": question})
        return {"documents": documents, "question": question, "generation": generation}

    def grade_documents(state):
        logger.info("---CHECK DOCUMENT RELEVANCE---")
        question = state["question"]
        documents = state["documents"]
        filtered_docs = []
        web_search_flag = False
        for d in documents:
            score = retrieval_grader.invoke({"question": question, "document": d.page_content})
            if score.binary_score == "yes":
                filtered_docs.append(d)
            else:
                web_search_flag = True
        return {"documents": filtered_docs, "question": question, "web_search": "Yes" if web_search_flag else "No"}

    def web_search_node(state):
        logger.info("---WEB SEARCH---")
        question = state["question"]
        docs = web_search_tool.invoke({"query": question})
        web_results = "\n".join([d["content"] for d in docs])
        documents = state["documents"] + [Document(page_content=web_results)]
        return {"documents": documents, "question": question}

    def decide_to_generate(state):
        logger.info("---DECIDE---")
        return "web_search" if state.get("web_search") == "Yes" else "generate"

    # Build graph
    workflow = StateGraph(dict)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("web_search_node", web_search_node)
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges("grade_documents", decide_to_generate, {"web_search": "web_search_node", "generate": "generate"})
    workflow.add_edge("web_search_node", "generate")
    workflow.add_edge("generate", END)
    app = workflow.compile()
    return app