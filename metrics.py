import functools
import os
import time

import psutil
import tiktoken


process = psutil.Process(os.getpid())

USD_TO_INR = 96.53

INPUT_PRICE = 0.05
OUTPUT_PRICE = 0.40


try:
    encoding = tiktoken.encoding_for_model("gpt-5")
except Exception:
    encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(encoding.encode(str(text))) if text else 0


def monitor():
    def decorator(func):

        @functools.wraps(func)
        def wrapper(*args, **kwargs):

            start = time.perf_counter()

            memory_before = (
                process.memory_info().rss / 1024 ** 2
            )

            query = (
                args[1]
                if len(args) > 1
                else kwargs.get("query", "")
            )

            input_tokens = count_tokens(query)

            result = func(*args, **kwargs)

            memory_after = (
                process.memory_info().rss / 1024 ** 2
            )

            execution_time = time.perf_counter() - start

            answer = str(result)

            output_tokens = count_tokens(answer)

            total_tokens = (
                input_tokens + output_tokens
            )

            input_cost = (
                input_tokens * INPUT_PRICE / 1_000_000
            )

            output_cost = (
                output_tokens * OUTPUT_PRICE / 1_000_000
            )

            total_cost = input_cost + output_cost

            metrics = {
                "mode": "DSPy",
                "execution_time": round(
                    execution_time, 3
                ),
                "memory_before": round(
                    memory_before, 2
                ),
                "memory_after": round(
                    memory_after, 2
                ),
                "memory_used": round(
                    memory_after - memory_before,
                    2
                ),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_cost": round(
                    input_cost, 8
                ),
                "output_cost": round(
                    output_cost, 8
                ),
                "total_cost": round(
                    total_cost, 8
                ),
            }

            return {
                "answer": answer,
                "metrics": metrics,
            }

        return wrapper

    return decorator


def print_metrics(metrics):

    print("\n" + "=" * 70)
    print("DSPY METRICS")
    print("=" * 70)

    print(
        f"Execution Time : "
        f"{metrics['execution_time']} sec"
    )

    print("\nMemory")
    print("-" * 70)

    print(
        f"Before         : "
        f"{metrics['memory_before']} MB"
    )

    print(
        f"After          : "
        f"{metrics['memory_after']} MB"
    )

    print(
        f"Used           : "
        f"{metrics['memory_used']:+.2f} MB"
    )

    print("\nToken Usage")
    print("-" * 70)

    print(
        f"Input Tokens   : "
        f"{metrics['input_tokens']:,}"
    )

    print(
        f"Output Tokens  : "
        f"{metrics['output_tokens']:,}"
    )

    print(
        f"Total Tokens   : "
        f"{metrics['total_tokens']:,}"
    )

    print("\nCost")
    print("-" * 70)

    print(
        f"Input Cost     : "
        f"${metrics['input_cost']:.8f} "
        f"(₹{metrics['input_cost'] * USD_TO_INR:.4f})"
    )

    print(
        f"Output Cost    : "
        f"${metrics['output_cost']:.8f} "
        f"(₹{metrics['output_cost'] * USD_TO_INR:.4f})"
    )

    print(
        f"Total Cost     : "
        f"${metrics['total_cost']:.8f} "
        f"(₹{metrics['total_cost'] * USD_TO_INR:.4f})"
    )

    print("=" * 70)