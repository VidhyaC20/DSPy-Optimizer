import dspy

from signatures import ProductAssistant


class ProductModule(dspy.Module):

    def __init__(self, module_type="chain_of_thought", tools=None):
        super().__init__()

        self.module_type = module_type
        self.tools = tools or []
        self.module = self._create_module()

    def _create_module(self):

        if self.module_type == "predict":
            return dspy.Predict(ProductAssistant)

        if self.module_type == "chain_of_thought":
            return dspy.ChainOfThought(ProductAssistant)

        if self.module_type == "react":
            if not self.tools:
                raise ValueError(
                    "ReAct module requires at least one tool."
                )
            return dspy.ReAct(
                ProductAssistant,
                tools=self.tools
            )

        raise ValueError(
            f"Unsupported module type: {self.module_type}"
        )

    def forward(self, query, product_data):

        return self.module(
            query=query,
            product_data=product_data
        )