import json


def confusion_counts(labels, predictions):
    # Rows: true H1/H2; columns: predicted H1/H2/invalid.
    if len(labels) != len(predictions) or not labels:
        raise ValueError("Expected equal, non-empty label and prediction lists")
    matrix = [[0, 0, 0], [0, 0, 0]]
    for label, prediction in zip(labels, predictions):
        if label not in (1, 2) or prediction not in (1, 2, None):
            raise ValueError("Unexpected label or prediction")
        matrix[label - 1][2 if prediction is None else prediction - 1] += 1
    return matrix


def test_metrics(run, path, labels, predictions, metrics):
    import wandb

    matrix = confusion_counts(labels, predictions)
    metrics = {**metrics, "test/accuracy": (matrix[0][0] + matrix[1][1]) / len(labels),
               "test/invalid_rate": (matrix[0][2] + matrix[1][2]) / len(labels)}
    path.with_suffix(".metrics.json").write_text(json.dumps({
        **metrics, "run_id": run.id, "confusion_matrix": matrix,
        "true_labels": ["H1", "H2"], "predicted_labels": ["H1", "H2", "Invalid"],
    }, indent=2) + "\n")
    run.log(metrics)
    run.log({"test/confusion_matrix": wandb.plot.confusion_matrix(
        y_true=[label - 1 for label in labels],
        preds=[2 if pred is None else pred - 1 for pred in predictions],
        class_names=["H1", "H2", "Invalid"],
    )})
    print(metrics, flush=True)
    print(f"Confusion matrix (H1, H2, Invalid): {matrix}", flush=True)
