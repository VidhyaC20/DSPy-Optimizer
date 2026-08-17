import dspy


class ProductAssistant(dspy.Signature):
    """
    Answer product-related questions using the provided product data.
    """

    query: str = dspy.InputField(
        desc="Customer's product-related question."
    )

    product_data: str = dspy.InputField(
        desc="Relevant product information from the dataset."
    )

    answer: str = dspy.OutputField(
        desc="""
        Return recommendations in this exact format:

        Product | Price | Score

        One product per line.
        Do not add explanations.
        """
    )
    