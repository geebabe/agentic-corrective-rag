from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_openai import ChatOpenAI
from src.utils.logger import get_logger


log = get_logger(__name__)

class GradeDocument(BaseModel):
    binary_score: str = Field(description="Document are relevant to the question, 'yes' or 'no")


def make_retrieval_grader(system_message: str = None):
    system_message = system_message or (
        "You are a grader assessing relevance of a retrieved document to a user question. "
        "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant with 'yes' or 'no'."
    )

    grade_prompt = ChatPromptTemplate.from_message(
        [
            ("system", system_message),
            ("human", "Retrieved document: \n\n{document} \n\nUser question: {question}")
        ]
    )
    llm = ChatOpenAI(temperature=0)
    structured_llm_grader = llm.with_structured_output(GradeDocument)
    return grade_prompt | structured_llm_grader # chain from output to structured llm grader, only yes or no

