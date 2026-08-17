import pandas as pd


class ProductSearchTool:

    def __init__(self, products):
        self.products = products

    def search(self, query):
        """Search the product catalogue."""

        query = query.lower()

        result = self.products[
            self.products.astype(str)
            .apply(
                lambda row: row.str.lower().str.contains(
                    query,
                    na=False
                ).any(),
                axis=1
            )
        ]

        if result.empty:
            return "No matching products found."

        return result.to_string(index=False)