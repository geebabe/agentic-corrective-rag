from langchain_openai import OpenAIEmbeddings
from .logger import get_logger

logger = get_logger(__name__)


def get_embeddings():
    logger.info("Initializing OpenAI embeddings")
    return OpenAIEmbeddings()