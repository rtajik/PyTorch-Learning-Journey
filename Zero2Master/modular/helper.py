import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize


def plot_preds(
    train_data,
    train_labels,
    test_data,
    test_labels,
    predictions=None,
    s=4,
):
    """
    Plots training data, test data and compares predictions.
    """

    # to CPU
    train_data, train_labels, test_data, test_labels = to_device(
        train_data, train_labels, test_data, test_labels, "cpu"
    )

    plt.figure(figsize=(7, 5))

    # Plot training data in blue
    plt.scatter(train_data, train_labels, c="b", s=s, label="Trainig Data")

    # Plot testing data in green
    plt.scatter(test_data, test_labels, c="g", s=s, label="Testing Data")

    # Plot prediction data in red
    if predictions is not None:
        predictions = predictions.to("cpu")  # .numpy(force=True)
        # if prediction not under `torch.inference_mode()`

        plt.scatter(
            test_data, predictions, c="r", s=s, marker="+", label="Predtion Data"
        )

    # Show the legend
    plt.legend(prop={"size": 14})


def plot_param(
    param_seq, model, weight=None, bias=None, epochs=None, par_add=True, par_plot=False
):
    """
    Plot Weight and Bias for linear regression in training loop
    """

    if par_add:
        param_seq.weight.append(model.weights.item())
        param_seq.bias.append(model.bias.item())

    if par_plot:
        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        # Plot ideal Weight for line
        plt.hlines(
            weight,
            1,
            epochs,
            colors="b",
            linestyles="dashed",
            label=f"Ideal Weight {weight}",
        )

        # Plot estimated Weight for line in current epoch
        plt.plot(
            range(1, epochs + 1),
            param_seq.weight,
            c="b",
            label=f"Estimated Weight (end estimated weight {param_seq.weight[-1]:.4f}",
        )

        plt.title("Weight changed curves")
        plt.xlabel("Epochs")
        plt.ylabel("Weight")

        plt.legend()

        plt.subplot(1, 2, 2)
        plt.title("Bias")
        # Plot ideal Bias for line
        plt.hlines(
            bias,
            1,
            epochs,
            colors="r",
            linestyles="dashed",
            label=f"Ideal Bias: {bias}",
        )

        # Plot estimated Weight for line in current epoch
        plt.plot(
            range(1, epochs + 1),
            param_seq.bias,
            c="r",
            label=f"Estimated Bias (end estimated bias {param_seq.bias[-1]:.4f}",
        )

        plt.title("Bias changed curves")
        plt.xlabel("Epochs")
        plt.ylabel("Bias")
        plt.legend()

    return param_seq


class Param:
    """
    for initialize param_seq in `plot_param`"""

    def __init__(self):
        self.weight, self.bias = [], []


def data_split(X, y, test_size=0.2, data_val_request=True):
    if data_val_request:
        X_train, X_val_test, y_train, y_val_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_val_test, y_val_test, test_size=0.5, random_state=42
        )
        return X_train, X_val, X_test, y_train, y_val, y_test
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test


def to_device(
    train_data,
    train_labels,
    test_data,
    test_labels,
    device,
    val_data=None,
    val_labels=None,
):
    if val_data is not None:
        train_data, train_labels, test_data, test_labels, val_data, val_labels = (
            a.to(device)
            for a in (
                train_data,
                train_labels,
                test_data,
                test_labels,
                val_data,
                val_labels,
            )
        )
        return train_data, train_labels, test_data, test_labels, val_data, val_labels

    else:
        train_data, train_labels, test_data, test_labels = (
            a.to(device) for a in (train_data, train_labels, test_data, test_labels)
        )
        return train_data, train_labels, test_data, test_labels


def accuracy_fn(y_pred, y_true):
    correct = torch.eq(y_true.squeeze(), y_pred.squeeze()).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc


def precision_recall_cal(
    y_true, y_logits, logits_bool=True, plot_curve=True
):  # logits_bool for y_logits of y_score (y_pred_probs)
    num_classes = np.unique(y_true)

    if logits_bool:
        if len(num_classes) > 2:
            y_true = label_binarize(y_true, np.unique(y_true))  # One vs Rest
            y_score = y_logits.softmax(dim=1)
        else:
            y_score = y_logits.sigmoid()
    else:
        y_score = y_logits

    Precission = np.empty(y_true.shape)
    Recall = np.empty(y_true.shape)
    for i in range(num_classes):
        thresholds = np.linspace(0.0, 1.0, len(y_true))
        p = []
        r = []
        for threshold in thresholds:
            y_pred = y_score[:, i] >= threshold
            y_true_ = y_true[:, i]

            TP = ((y_pred == 1) & (y_true_ == 1)).sum()
            FP = ((y_pred == 1) & (y_true_ == 0)).sum()
            FN = ((y_pred == 0) & (y_true_ == 1)).sum()

            p.append(TP / (TP + FP))
            r.append(TP / (TP + FN))

        precision[] = np.array(p).reshape(-1)
        recall = np.array(r).reshape(-1)

        Precission = precision[~np.isnan(precision)]
        Recall = recall[~np.isnan(precision)]
        Thresholds = thresholds[~np.isnan(precision)]

    return Precission, Recall, Thresholds
