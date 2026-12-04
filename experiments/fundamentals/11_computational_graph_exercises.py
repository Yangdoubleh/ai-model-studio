def forward(
    x: float,
    target: float,
    w1: float,
    w2: float,
    w3: float
):

    h = x * w1
    a = h * w2
    b = h * w3
    z = a + b
    e = z - target
    loss = e ** 2

    return h, a, b, z, e, loss


def backward(
    x: float,
    h: float,
    e: float,
    w2: float,
    w3: float
):

    dl_de = 2 * e
    de_dz = 1
    dz_da = 1
    dz_db = 1
    da_dw2 = h
    db_dw3 = h
    da_dh = w2
    db_dh = w3
    dh_dw1 = x

    dl_dz = dl_de * de_dz
    dl_da = dl_dz * dz_da
    dl_db = dl_dz * dz_db
    dl_dw2 = dl_da * da_dw2
    dl_dw3 = dl_db * db_dw3

    dl_dh_a = dl_da * da_dh
    dl_dh_b = dl_db * db_dh
    dl_dh = dl_dh_a + dl_dh_b
    dl_dw1 = dl_dh * dh_dw1

    return dl_dh_a, dl_dh_b, dl_dw1, dl_dw2, dl_dw3
    

def ex1():
    x = 2.0
    target = 10.0

    w1 = 1.0
    w2 = 2.0
    w3 = 1.0

    learning_rate = 0.005
    steps = 5

    for i in range(steps): 
        h, a, b, z, e, loss = forward(x, target, w1, w2, w3)
        dl_dh_a, dl_dh_b, dl_dw1, dl_dw2, dl_dw3 = backward(x, h, e, w2, w3)

        w1 -= learning_rate * dl_dw1
        w2 -= learning_rate * dl_dw2
        w3 -= learning_rate * dl_dw3

        print(f"=== Step {i+1} ===")

        print(f"\nHidden     : {h}")
        print(f"Path A     : {a}")
        print(f"Path B     : {b}")
        print(f"Prediction : {z}")
        print(f"Error      : {e}")
        print(f"Loss       : {loss}")

        print(f"\n=== Hidden Gradients ===")
        print(f"Path A Gradient : {dl_dh_a}")
        print(f"Path B Gradient : {dl_dh_b}")
        print(f"Total Hidden Gradient : {dl_dh_a + dl_dh_b}")

        print(f"\n=== Weight Gradients ===")
        print(f"dw1 : {dl_dw1}")
        print(f"dw2 : {dl_dw2}")
        print(f"dw3 : {dl_dw3}")

        print(f"\n=== Updated Parameters ===")
        print(f"w1 : {w1}")
        print(f"w2 : {w2}")
        print(f"w3 : {w3}\n")

    h, a, b, z, e, loss = forward(x, target, w1, w2, w3)

    print(f"Final Prediction : {z}")
    print(f"Final Loss       : {loss}")

def ex2():
    x = 2.0
    a = x ** 2
    b = 3 * x
    c = a * b

    dl_dc = 2 * c
    da_dx = 2 * x
    db_dx = 3
    dc_dx = b * da_dx + a * db_dx

    dl_dx = dl_dc * dc_dx

    print(dl_dx)
    return dl_dx


def main():
    ex1()
    ex2()

if __name__ == "__main__":
    main()