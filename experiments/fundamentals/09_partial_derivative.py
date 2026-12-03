def predict(x: float, w: float, b: float):
    return x * w + b


def loss_function(target: float, prediction: float):
    return (prediction - target) ** 2


def grad_weight(x: float, prediction: float, target: float):
    return 2 * x * (prediction - target)


def grad_bias(prediction: float, target: float):
    return 2 * (prediction - target)


def main():
    x = 2.0
    target = 6.0

    w = 1.0
    b = 0.0
    learning_rate = 0.1

    prediction = predict(x, w, b)
    loss = loss_function(target, prediction)

    dw = grad_weight(x, prediction, target)
    db = grad_bias(prediction, target)

    print("=== Before Update ===")
    print(f"Weight          : {w}")
    print(f"Bias            : {b}")
    print(f"Prediction      : {prediction}")
    print(f"Loss            : {loss}")
    print(f"Weight Gradient : {dw}")
    print(f"Bias Gradient   : {db}")

    w -= learning_rate * dw
    b -= learning_rate * db

    prediction = predict(x, w, b)
    loss = loss_function(target, prediction)

    print("\n=== After Update ===")
    print(f"Weight     : {w}")
    print(f"Bias       : {b}")
    print(f"Prediction : {prediction}")
    print(f"Loss       : {loss}")


if __name__ == "__main__":
    main()