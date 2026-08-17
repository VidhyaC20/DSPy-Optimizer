import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "openai/gpt-5.4-nano"
)

DATASET_PATH = os.getenv(
    "DATASET_PATH",
    "datasets/dspy_dataset.csv"
)

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing in .env")