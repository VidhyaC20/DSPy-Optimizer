import dspy

# STANDARD METRIC

def product_metric(example, prediction, trace=None):
    """
    Evaluate a DSPy product-answer prediction.

    Returns:
        float: Score between 0.0 and 1.0
    """

    if prediction is None:
        return 0.0

    answer = getattr(
        prediction,
        "answer",
        ""
    )

    if not answer:
        return 0.0

    answer = str(answer).strip().lower()

    if not answer:
        return 0.0

    expected = str(
        getattr(example, "answer", "")
    ).strip().lower()

    if not expected:
        return 1.0

    # Exact match
    if answer == expected:
        return 1.0

    # Full containment
    if expected in answer or answer in expected:
        return 1.0

    # Partial word overlap
    expected_words = set(expected.split())
    answer_words = set(answer.split())

    if not expected_words:
        return 0.0

    overlap = (
        len(expected_words & answer_words)
        / len(expected_words)
    )

    return min(overlap, 1.0)


# GEPA METRIC

def gepa_metric(
    gold,
    pred,
    trace,
    pred_name,
    pred_trace,
):
    """
    GEPA-compatible metric.

    GEPA requires:
        gold
        pred
        trace
        pred_name
        pred_trace
    """

    if pred is None:
        return 0.0

    answer = getattr(
        pred,
        "answer",
        ""
    )

    if not answer:
        return 0.0

    answer = str(answer).strip().lower()

    if not answer:
        return 0.0

    expected = str(
        getattr(gold, "answer", "")
    ).strip().lower()

    if not expected:
        return 1.0

    # Exact match
    if answer == expected:
        return 1.0

    # Full containment
    if expected in answer or answer in expected:
        return 1.0

    # Partial word overlap
    expected_words = set(expected.split())
    answer_words = set(answer.split())

    if not expected_words:
        return 0.0

    overlap = (
        len(expected_words & answer_words)
        / len(expected_words)
    )

    return min(overlap, 1.0)


# EVALUATE MODULE

def evaluate_module(agent, evalset):
    """
    Evaluate a DSPy module against an evaluation set.

    Args:
        agent: DSPy program/module.
        evalset: List of DSPy Examples.

    Returns:
        Average score between 0.0 and 1.0.
    """

    if not evalset:
        return 0.0

    scores = []

    for example in evalset:

        try:

            prediction = agent(
                query=example.query,
                product_data=example.product_data
            )

            score = product_metric(
                example,
                prediction
            )

            scores.append(score)

        except Exception as e:

            print(
                f"Evaluation error: {e}"
            )

            scores.append(0.0)

    if not scores:
        return 0.0

    return sum(scores) / len(scores)



# OPTIMIZE MODULE

def optimize_module(
    program,
    trainset,
    optimizer="BootstrapFewShot",
):
    """
    Optimize a DSPy program.

    Supported:
        BootstrapFewShot
        MIPROv2
    """

    if not trainset:
        raise ValueError(
            "Training examples are required."
        )

    
    # DEBUG / NORMALIZATION
    

    print(
        f"\nDEBUG optimizer value : {optimizer!r}"
    )

    print(
        f"DEBUG optimizer type  : {type(optimizer)}"
    )

    if isinstance(optimizer, list):

        if len(optimizer) != 1:
            raise ValueError(
                "Expected exactly one optimizer, "
                f"but received: {optimizer}"
            )

        optimizer = optimizer[0]

    if not isinstance(optimizer, str):
        raise TypeError(
            "Optimizer must be a string, "
            f"but received {type(optimizer)}"
        )

    optimizer = optimizer.strip()

    print(
        f"DEBUG normalized optimizer : {optimizer!r}"
    )

    
    # BOOTSTRAP FEW SHOT
    
    if optimizer == "BootstrapFewShot":

        print(
            "\nStarting BootstrapFewShot..."
        )

        optimizer_instance = dspy.BootstrapFewShot(
            metric=product_metric
        )

    
    # MIPROv2
   

    elif optimizer == "MIPROv2":

        print(
            "\nStarting MIPROv2..."
        )

        optimizer_instance = dspy.MIPROv2(
            metric=product_metric,
            auto="light",
        )

    # -----------------------------------------------------
    # GEPA
    # -----------------------------------------------------

    elif optimizer == "GEPA":

        print(
            "\nStarting GEPA..."
        )

        optimizer_instance = dspy.GEPA(
            metric=gepa_metric,
            auto="medium",
        )

    else:

        raise ValueError(
            f"Unsupported optimizer: {optimizer}"
        )

    
    # COMPILE
    

    print(
        f"\nCompiling with {optimizer}..."
    )

    optimized_program = optimizer_instance.compile(
        program,
        trainset=trainset,
    )

    print(
        f"\nOptimization completed: {optimizer}"
    )

    return optimized_program