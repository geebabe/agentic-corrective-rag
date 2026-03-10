from langchain.vectorstores import Chroma
from typing import List
from langchain.schema import Document
from .logger import get_logger

logger = get_logger(__name__)

def build_vectorstore(documents: List[Document], embeddings):
    logger.info("Building vectorstore")
    vectorstore = Chroma.from_documents(documents, embeddings)
    return vectorstore


def get_retriever(vectorstore):
    logger.info("Initializing OpenAI retriever")
    return vectorstore.as_retriever()
