import logging
import os

import pandas as pd
import dspy

from config import DATASET_PATH


# Logging

def setup_logging() -> None:
    """Configure application logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )



# Product Dataset


def load_products() -> pd.DataFrame:
    """Load and validate the product dataset."""

    if not os.path.isfile(DATASET_PATH):
        raise FileNotFoundError(
            f"Product dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    if df.empty:
        raise ValueError("Product dataset is empty.")

    return df.fillna("")



# Product Formatting


def format_products(df: pd.DataFrame) -> str:
    """Convert product DataFrame into text for DSPy."""

    if df.empty:
        return "No product data available."

    return df.to_string(index=False)



# DSPy Training Examples


def load_examples() -> list:
    """
    Create DSPy training examples from the product dataset.

    Each product becomes a basic product-information example.
    """

    df = load_products()

    product_data = format_products(df)

    examples = []

    for _, row in df.iterrows():

        product_name = str(
            row.get("Product_Name", "")
        ).strip()

        if not product_name:
            continue

        query = (
            f"Tell me about {product_name}."
        )

        answer = (
            f"{product_name} is a "
            f"{row.get('Material', '')} product "
            f"in the {row.get('Category', '')} "
            f"category, priced at ₹"
            f"{row.get('Price_INR', '')}. "
            f"Features: {row.get('Features', '')}. "
            f"Suitable for: "
            f"{row.get('Suitable_For', '')}."
        )

        example = dspy.Example(
            query=query,
            product_data=product_data,
            answer=answer,
        ).with_inputs(
            "query",
            "product_data",
        )

        examples.append(example)

    if not examples:
        raise ValueError(
            "No valid DSPy training examples could be created."
        )

    return examples



# Query Validation


def validate_query(query: str) -> str:
    """Validate and normalize a user query."""

    query = str(query).strip()

    if not query:
        raise ValueError(
            "Query cannot be empty."
        )

    return query



# Project Root


def get_project_root() -> str:
    """Return the project root directory."""

    return os.path.dirname(
        os.path.abspath(__file__)
    )