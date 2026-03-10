import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
    ATHINA_API_KEY = os.getenv("ATHINA_API_KEY")
    CONTEXT_CSV = os.getenv("CONTEXT_CSV", "context.csv")


settings = Settings()
