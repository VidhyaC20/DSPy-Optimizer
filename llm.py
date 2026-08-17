import os
import dspy
from dotenv import load_dotenv

load_dotenv()


def configure_llm():
    lm = dspy.LM(
        os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    dspy.configure(lm=lm)

    return lm