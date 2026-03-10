from langchain.document_loaders import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List
from langchain.schema import Document
from src.utils.logger import get_logger
from .config import settings

logger = get_logger(__name__)


def load_and_split(path: str = None, chunk_size: int = 500, chunk_overlap: int = 0) -> List[Document]:
    """
    load csv and split into chunks
    :param path:
    :param chunk_size:
    :param chunk_overlap:
    :return:
    """

    path = path or settings.CONTEXT_CSV
    logger.info("Loading documents from %s", path)
    loader = CSVLoader(path)
    docs = loader.load()
    logger.info("Loaded %d documents. Splitting...", len(docs))
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    split_docs = text_splitter.split_documents(docs)
    logger.info("Split into %d chunks", len(split_docs))
    return split_docs