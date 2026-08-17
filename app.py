import dspy
import pandas as pd
import contextlib
import io
from config import DATASET_PATH
from modules import ProductModule
from optimizer1 import optimize_module, evaluate_module
from utils import load_examples
from llm import configure_llm
from tools import ProductSearchTool

import logging
import warnings

logging.getLogger("dspy").setLevel(logging.WARNING)
logging.getLogger("dspy.teleprompt").setLevel(logging.WARNING)
logging.getLogger("dspy.evaluate").setLevel(logging.WARNING)

warnings.filterwarnings(
    "ignore",
    category=UserWarning
)



def run_agent(agent, query, product_data):

    return agent(
        query=query,
        product_data=product_data
    )


# MODULE SELECTION

def select_module():

    print("\nDSPy Modules")
    print("-" * 40)
    print("1. Predict")
    print("2. ChainOfThought")
    print("3. ReAct")

    while True:

        choice = input("\nSelect module (1-3): ").strip()

        if choice == "1":
            return "predict"

        if choice == "2":
            return "chain_of_thought"

        if choice == "3":
            return "react"

        print("Invalid selection.")


# OPTIMIZER SELECTION

OPTIMIZERS = {
    "1": "BootstrapFewShot",
    "2": "MIPROv2"
}


def select_optimizer():
    print("\n## DSPy Optimizers")
    print("-" * 50)

    for key, name in OPTIMIZERS.items():
        print(f"{key}. {name}")

    while True:
        choice = input(
            "\nSelect optimizer (1-3): "
        ).strip()

        if choice in OPTIMIZERS:
            optimizer_name = OPTIMIZERS[choice]

            print(f"Selected optimizer: {optimizer_name}")

            return optimizer_name

        print("Invalid selection. Choose 1-3.")


# DISPLAY RECOMMENDATIONS

def display_recommendations(result, query):

    answer = result.answer

    rows = []

    for line in answer.splitlines():

        line = line.strip()

        if not line or "|" not in line:
            continue

        parts = [
            x.strip()
            for x in line.split("|")
        ]

        if len(parts) < 3:
            continue

        product = parts[0]
        price = parts[1]
        #score = parts[2]

        rows.append({
            "Product": product,
            "Price": price,
            #"Score": score
        })

    print("\n" + "=" * 60)
    print("                    RECOMMENDATIONS")
    print("=" * 60)

    print("\nCustomer Query:")
    print(query)

    print()

    print(
        "+------+------------------------------+--------+-------+"
    )

    print(
        "| Rank | Product                      | Price"
    )

    print(
        "+------+------------------------------+--------+-------+"
    )

    for rank, row in enumerate(rows, 1):

        print(
            f"| {rank:<4} | "
            f"{row['Product'][:28]:<28} | "
            f"{row['Price']:<6} | "
            #f"{row['Score']:<5} |"
        )

    print(
        "+------+------------------------------+--------+-------+"
    )

def run_optimization(agent, optimizer_name, evalset):

    with contextlib.redirect_stdout(io.StringIO()):
        with contextlib.redirect_stderr(io.StringIO()):

            return optimize_module(
                agent,
                optimizer_name,
                evalset
            )
# MAIN

def main():

    configure_llm()

    print("\n" + "=" * 60)
    print("              DSPy PRODUCT ASSISTANT")
    print("=" * 60)

    query = input("\nEnter the query: ").strip()

    if not query:
        print("Query cannot be empty.")
        return

    # MODULE
    

    module_type = select_module()

    print(
        f"\nSelected Module: {module_type}"
    )

    # DATASET

    try:

        df = pd.read_csv(DATASET_PATH)

    except Exception as e:

        print(f"Dataset error: {e}")
        return

    if df.empty:

        print("Product dataset is empty.")
        return

    product_data = df.to_string(
        index=False
    )

    
    # CREATE MODULE
    
    if module_type == "react":

        product_tool = ProductSearchTool(df)

        agent = ProductModule(
            module_type="react",
            tools=[product_tool.search]
        )

    else:

        agent = ProductModule(
            module_type=module_type
        )

    

    print("\nGenerating recommendations...")

    try:

        result = run_agent(
            agent,
            query,
            product_data
        )

    except Exception as e:

        print(f"Agent error: {e}")
        return

    
    display_recommendations(
        result,
        query
    )

    
    # EVALUATION DATA
    
    #print("\nLoading evaluation examples...")

    evalset = load_examples()

    #if not evalset:

        #print("No evaluation examples found.")
        #return

    # BEFORE OPTIMIZATION

    print("\n" + "=" * 60)
    print("                 BEFORE OPTIMIZATION")
    print("=" * 60)

    before_score = evaluate_module(
        agent,
        evalset
    )

    print(
        f"\nBefore Optimization Score: "
        f"{before_score:.4f}"
    )

    # SELECT OPTIMIZER

    optimizer_name = select_optimizer()

    # OPTIMIZATION

    print("\n" + "=" * 60)
    print("                 DSPy OPTIMIZATION")
    print("=" * 60)

    print(f"\nModule      : {module_type}")

    print(f"Optimizer   : {optimizer_name}")

    print(f"Evaluation Samples : {len(evalset)}")

    #print("\nOptimizing program...")

    try:

        optimized_module = run_optimization(
            agent,
            optimizer_name,
            evalset
        )

    except Exception as e:

        print(f"\nOptimization failed: {e}")

        return

    print("\n[████████████████████████████] Complete")

    print("\nOptimization completed successfully.")

    
    # AFTER OPTIMIZATION
    

    after_score = evaluate_module(
        optimized_module,
        evalset
    )

    improvement = (
        after_score - before_score
    )

    print("\n" + "=" * 60)
    print("             DSPy OPTIMIZATION RESULT")
    print("=" * 60)

    print(f"\nModule               : {module_type}")

    print(f"Optimizer            : {optimizer_name}")

    print(f"Before Optimization  : {before_score:.4f}")

    print(f"After Optimization   : {after_score:.4f}")

    print(f"Improvement          : {improvement:+.4f}")


if __name__ == "__main__":
    main()