def predict(x: float, w: float, b: float):
    return x * w + b


def loss_function(target: float, prediction: float):
    return (prediction -target) ** 2


def grad(x: float, prediction: float, target: float):
    e = prediction - target
    dw = 2 * x * e
    db = 2 * e 
    return [dw, db]


def ex1(learning_rate:float):
    x = 2.0
    target = 6.0

    w = 1.0
    b = 0.0

    steps = 5

    for i in range(steps):
        print(f"Step             : {i+1}")
        print(f"Before Weight    : {w}")
        print(f"Before Bias      : {b}")
        y = predict(x, w, b)
        loss = loss_function(target, y)
        gradient = grad(x, y, target)
        w -= learning_rate * gradient[0]
        b -= learning_rate * gradient[1]

        print(f"After Weight     : {w}")
        print(f"After Bias       : {b}")
        print(f"Gradient         : {gradient}")
        print(f"Prediction       : {y}")
        print(f"Loss             : {loss}\n")

    y = predict(x, w ,b)

    print(f"Final Weight     : {w}")
    print(f"Final Bias       : {b}")
    print(f"Final Prediction : {y}")
    print(f"Final Loss       : {loss_function(target, y)}")

    input = 4.0

    print(f"\n=== New Input Test ===")
    print(f"Input            : {input}")
    print(f"Prediction       : {predict(input, w, b)}")

    


def main():
    learning_late_list = [0.05, 0.1, 0.15, 0.2, 0.25]
    for learning_late in learning_late_list:
        print(f"Learning Late: {learning_late}")
        ex1(learning_late)


if __name__ == "__main__":
    main()