def forward(
    x: float,
    target: float,
    w1: float,
    b1: float,
    w2: float,
    b2: float
):
    h = w1 * x + b1
    z = w2 * h + b2
    e = z - target
    loss = e ** 2

    return h, z, e, loss


def backward(
    x: float,
    h: float,
    e: float,
    w2: float
):

    dh_dw1 = x
    dh_db1 = 1
    dz_dh = w2
    dz_dw2 = h
    dz_db2 = 1
    de_dz = 1
    dl_de = 2 * e

    dw2 = dl_de * de_dz * dz_dw2
    db2 = dl_de * de_dz * dz_db2
    dw1 = dl_de * de_dz * dz_dh * dh_dw1
    db1 = dl_de * de_dz * dz_dh * dh_db1

    return dw1, db1, dw2, db2

    


def ex1():
    x = 2.0
    target = 6.0

    w1 = 1.0
    b1 = 0.0

    w2 = 1.0
    b2 = 0.0

    learning_rate = 0.01
    steps = 5
    for i in range(steps):
        print(f"=== Step {i+1} ===")

        print(f"\n=== Original Parameters ===")
        print(f"w1 : {w1}")
        print(f"b1 : {b1}")
        print(f"w2 : {w2}")
        print(f"b2 : {b2}")
        h, z, e, loss = forward(x, target, w1, b1, w2, b2)
        dw1, db1, dw2, db2 = backward(x, h, e, w2)

        w1 -= learning_rate * dw1
        b1 -= learning_rate * db1
        w2 -= learning_rate * dw2
        b2 -= learning_rate * db2

        print(f"\nHidden     : {h}")
        print(f"Prediction : {z}")
        print(f"Error      : {e}")
        print(f"Loss       : {loss}")

        print(f"\n=== Gradients ===")
        print(f"dw1 : {dw1}")
        print(f"db1 : {db1}")
        print(f"dw2 : {dw2}")
        print(f"db2 : {db2}")

        print(f"\n=== Updated Parameters ===")
        print(f"w1 : {w1}")
        print(f"b1 : {b1}")
        print(f"w2 : {w2}")
        print(f"b2 : {b2}")

    h, z, e, loss = forward(x, target, w1, b1, w2, b2)
    
    print(f"Final Prediction:    {z}")
    print(f"Final Loss:          {loss}")


def main():
    ex1()


if __name__ == "__main__":
    main()