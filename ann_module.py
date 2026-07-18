from sklearn.neural_network import MLPClassifier


def train_ann(X_train, y_train):
    """
    Train Artificial Neural Network
    """

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model