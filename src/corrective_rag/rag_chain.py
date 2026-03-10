from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from .logger import get_logger

logger = get_logger(__name__)


def make_rag_chain(temperature: float = 0.0):
    template = (
        "You are a helpful assistant that answers questions based on the following context.\n"
        "Use the provided context to answer the question.\n\n"
        "Context: {context}\n"
        "Question: {question}\n"
        "Answer:"
    )

    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatOpenAI(temperature=temperature)
    rag_chain = prompt | llm | StrOutputParser()
    return rag_chain

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
