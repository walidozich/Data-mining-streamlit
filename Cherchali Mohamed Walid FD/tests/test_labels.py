"""Class labels shown in the confusion matrix follow their natural order."""

from classifiers import bin_label_names, order_class_labels


def test_text_bins_in_natural_order():
    assert order_class_labels(["Medium", "High", "Low"]) == ["Low", "Medium", "High"]
    assert order_class_labels(
        ["Very High", "Low", "Very Low", "High", "Medium"]
    ) == bin_label_names(5)


def test_level_bins_ordered_by_number():
    labels = [f"Level {i}" for i in (10, 2, 1)]
    assert order_class_labels(labels) == ["Level 1", "Level 2", "Level 10"]


def test_numeric_labels_ordered_by_value():
    assert order_class_labels(["10", "2", "1"]) == ["1", "2", "10"]
    assert order_class_labels(["1.0", "0.0"]) == ["0.0", "1.0"]


def test_other_labels_alphabetical():
    assert order_class_labels(["virginica", "setosa", "versicolor"]) == [
        "setosa",
        "versicolor",
        "virginica",
    ]


def test_mixed_vocabulary_falls_back_to_alphabetical():
    assert order_class_labels(["High", "banana"]) == ["High", "banana"]


def test_bin_label_names_lowest_first():
    assert bin_label_names(3) == ["Low", "Medium", "High"]
    assert bin_label_names(7) == [f"Level {i}" for i in range(1, 8)]
