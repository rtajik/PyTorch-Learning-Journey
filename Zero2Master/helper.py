import matplotlib.pyplot as plt


def plot_prediction(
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
    plt.figure(figsize=(10, 7))

    # Plot training data in blue
    plt.scatter(train_data, train_labels, c="b", s=s, label="Trainig Data")

    # Plot testing data in green
    plt.scatter(test_data, test_labels, c="g", s=s, label="Testing Data")

    # Plot prediction data in red
    if predictions is not None:
        plt.scatter(test_data, predictions, c="r", s=s, label="Predtion Data")

    # Show the legend
    plt.legend(prop={"size": 14})
