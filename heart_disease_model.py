import csv
import json
import math
import random
from pathlib import Path

from openpyxl import load_workbook


WORKBOOK = Path(r"C:\Users\FEAR GOD\Desktop\hospital_synthetic_dataset (8).xlsx")
OUTPUT_DIR = Path(__file__).resolve().parent


def load_data(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    rows = list(sheet.iter_rows(values_only=True))
    headers = [str(value) for value in rows[0]]
    records = []
    for row_number, row in enumerate(rows[1:], start=1):
        if not any(row):
            continue
        record = dict(zip(headers, row))
        record["_index"] = row_number - 1
        records.append(record)
    workbook.close()
    return records


def encode(record):
    return [
        float(record["age"]),
        1.0 if record["sex"] == "Male" else 0.0,
        float(record["blood_pressure"]),
        float(record["cholesterol"]),
        float(record["bmi"]),
        1.0 if record["smoker"] == "Yes" else 0.0,
        1.0 if record["diabetes"] == "Yes" else 0.0,
        float(record["physical_activity"]),
        1.0 if record["family_history"] == "Yes" else 0.0,
        float(record["stress_level"]),
    ]


def stratified_split(records, test_fraction=0.2, seed=42):
    random.seed(seed)
    by_class = {0: [], 1: []}
    for record in records:
        by_class[int(record["heart_disease"])].append(record)

    train, test = [], []
    for _, class_records in by_class.items():
        random.shuffle(class_records)
        test_count = max(1, round(len(class_records) * test_fraction))
        test.extend(class_records[:test_count])
        train.extend(class_records[test_count:])
    random.shuffle(train)
    random.shuffle(test)
    return train, test


def standardize(train_features, test_features):
    width = len(train_features[0])
    means = [
        sum(row[column] for row in train_features) / len(train_features)
        for column in range(width)
    ]
    scales = []
    for column in range(width):
        variance = sum((row[column] - means[column]) ** 2 for row in train_features)
        variance /= len(train_features)
        scales.append(math.sqrt(variance) or 1.0)

    def transform(rows):
        return [
            [(row[column] - means[column]) / scales[column] for column in range(width)]
            for row in rows
        ]

    return transform(train_features), transform(test_features), means, scales


def sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def train_logistic(features, labels, learning_rate=0.08, epochs=4000, l2=0.01):
    width = len(features[0])
    weights = [0.0] * width
    bias = 0.0

    for _ in range(epochs):
        weight_gradient = [0.0] * width
        bias_gradient = 0.0
        for row, label in zip(features, labels):
            prediction = sigmoid(sum(weight * value for weight, value in zip(weights, row)) + bias)
            error = prediction - label
            bias_gradient += error
            for column, value in enumerate(row):
                weight_gradient[column] += error * value

        count = len(features)
        bias -= learning_rate * bias_gradient / count
        for column in range(width):
            weights[column] -= learning_rate * (
                weight_gradient[column] / count + l2 * weights[column]
            )
    return weights, bias


def predict_probability(row, weights, bias):
    return sigmoid(sum(weight * value for weight, value in zip(weights, row)) + bias)


def metrics(labels, probabilities, threshold=0.5):
    predictions = [1 if probability >= threshold else 0 for probability in probabilities]
    true_positive = sum(
        predicted == 1 and label == 1
        for predicted, label in zip(predictions, labels)
    )
    true_negative = sum(
        predicted == 0 and label == 0
        for predicted, label in zip(predictions, labels)
    )
    false_positive = sum(
        predicted == 1 and label == 0
        for predicted, label in zip(predictions, labels)
    )
    false_negative = sum(
        predicted == 0 and label == 1
        for predicted, label in zip(predictions, labels)
    )

    accuracy = (true_positive + true_negative) / len(labels)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "roc_auc": roc_auc(labels, probabilities),
        "confusion_matrix": {
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
    }


def roc_auc(labels, probabilities):
    positive = sum(labels)
    negative = len(labels) - positive
    if positive == 0 or negative == 0:
        return 0.0

    pairs = sorted(zip(probabilities, labels), reverse=True)
    false_positive = 0
    true_positive = 0
    area = 0.0
    previous = None
    tie_true = 0
    tie_false = 0

    i = 0
    while i < len(pairs):
        score = pairs[i][0]
        tie_true = 0
        tie_false = 0
        while i < len(pairs) and pairs[i][0] == score:
            tie_true += pairs[i][1]
            tie_false += 1 - pairs[i][1]
            i += 1
        area += false_positive * tie_true
        false_positive += tie_false
        true_positive += tie_true
        previous = score
    return area / (positive * negative)


def main():
    records = load_data(WORKBOOK)
    train_records, test_records = stratified_split(records)
    train_features = [encode(record) for record in train_records]
    test_features = [encode(record) for record in test_records]
    train_features, test_features, means, scales = standardize(train_features, test_features)
    train_labels = [int(record["heart_disease"]) for record in train_records]
    test_labels = [int(record["heart_disease"]) for record in test_records]

    weights, bias = train_logistic(train_features, train_labels)
    test_probabilities = [
        predict_probability(row, weights, bias) for row in test_features
    ]
    test_metrics = metrics(test_labels, test_probabilities)

    feature_names = [
        "age",
        "sex",
        "blood_pressure",
        "cholesterol",
        "bmi",
        "smoker",
        "diabetes",
        "physical_activity",
        "family_history",
        "stress_level",
    ]
    model = {
        "model_type": "regularized_logistic_regression",
        "feature_names": feature_names,
        "means": means,
        "scales": scales,
        "weights": weights,
        "bias": bias,
        "threshold": 0.5,
        "training_rows": len(train_records),
        "test_rows": len(test_records),
    }
    (OUTPUT_DIR / "heart_disease_model.json").write_text(
        json.dumps(model, indent=2), encoding="utf-8"
    )

    with (OUTPUT_DIR / "heart_disease_test_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["index", "actual", "predicted_probability", "predicted_class"])
        for record, probability in zip(test_records, test_probabilities):
            writer.writerow([
                record["_index"],
                int(record["heart_disease"]),
                f"{probability:.6f}",
                1 if probability >= 0.5 else 0,
            ])

    coefficients = sorted(
        zip(feature_names, weights),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    report_lines = [
        "Heart Disease Prediction Model",
        "=" * 32,
        f"Dataset rows: {len(records)}",
        f"Training rows: {len(train_records)}",
        f"Test rows: {len(test_records)}",
        "",
        "Held-out test metrics:",
        f"Accuracy: {test_metrics['accuracy']:.3f}",
        f"Precision: {test_metrics['precision']:.3f}",
        f"Recall: {test_metrics['recall']:.3f}",
        f"Specificity: {test_metrics['specificity']:.3f}",
        f"F1 score: {test_metrics['f1']:.3f}",
        f"ROC AUC: {test_metrics['roc_auc']:.3f}",
        "",
        "Confusion matrix:",
        f"TN={test_metrics['confusion_matrix']['true_negative']} "
        f"FP={test_metrics['confusion_matrix']['false_positive']} "
        f"FN={test_metrics['confusion_matrix']['false_negative']} "
        f"TP={test_metrics['confusion_matrix']['true_positive']}",
        "",
        "Largest standardized coefficients:",
    ]
    report_lines.extend(
        f"{name}: {weight:+.4f}" for name, weight in coefficients
    )
    (OUTPUT_DIR / "heart_disease_model_report.txt").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
