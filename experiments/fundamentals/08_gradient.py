def main():
    x = 2.0
    target = 6.0

    w = 1.0
    learning_rate = 0.1

    # Forward
    prediction = x * w

    # Loss
    loss = (prediction - target) ** 2

    # Gradient
    gradient = 8 * w - 24

    print("=== Before Update ===")
    print(f"Weight     : {w}")
    print(f"Prediction : {prediction}")
    print(f"Loss       : {loss}")
    print(f"Gradient   : {gradient}")

    # Parameter Update
    w = w - learning_rate * gradient

    # Forward Again
    prediction = x * w
    loss = (prediction - target) ** 2

    print("\n=== After Update ===")
    print(f"Weight     : {w}")
    print(f"Prediction : {prediction}")
    print(f"Loss       : {loss}")


if __name__ == "__main__":
    main()