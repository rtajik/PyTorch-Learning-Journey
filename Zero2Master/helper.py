import matplotlib.pyplot as plt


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
    plt.figure(figsize=(7, 5))

    # Plot training data in blue
    plt.scatter(train_data, train_labels, c="b", s=s, label="Trainig Data")

    # Plot testing data in green
    plt.scatter(test_data, test_labels, c="g", s=s, label="Testing Data")

    # Plot prediction data in red
    if predictions is not None:
        plt.scatter(
            test_data, predictions, c="r", s=s, marker="+", label="Predtion Data"
        )

    # Show the legend
    plt.legend(prop={"size": 14})


def plot_param(param_seq, model, weight, bias, epoch, par_add=True, par_plot=False):
    """
    Plot Weight and Bias for linear regression in training loop
    """

    if par_add:
        param_seq.weight.append(model.weights.item())
        param_seq.bias.append(model.bias.item())

    if par_plot and epoch > 1:
        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        plt.title("Weight")
        # Plot ideal Weight for line
        plt.hlines(
            weight, 1, epoch, colors="b", linestyles="dashed", label="Ideal Weight"
        )

        # Plot estimated Weight for line in current epoch
        plt.plot(range(1, epoch + 1), param_seq.weight, c="b", label="Estimated Weight")

        plt.legend()

        plt.subplot(1, 2, 2)
        plt.title("Bias")
        # Plot ideal Bias for line
        plt.hlines(bias, 1, epoch, colors="r", linestyles="dashed", label="Ideal Bias")

        # Plot estimated Weight for line in current epoch
        plt.plot(range(1, epoch + 1), param_seq.bias, c="r", label="Estimated Bias")

        plt.legend()

    return param_seq


class Param:
    """
    for initialize param_seq in `plot_param`"""

    def __init__(self):
        self.weight, self.bias = [], []
