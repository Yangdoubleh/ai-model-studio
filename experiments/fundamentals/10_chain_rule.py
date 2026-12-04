def main():
    x = 2.0
    target = 6.0

    w = 1.0
    b = 0.0

    # Forward Propagation
    z = x * w + b
    e = z - target
    loss = e ** 2

    # Local Derivatives
    dL_de = 2 * e
    de_dz = 1.0
    dz_dw = x
    dz_db = 1.0

    # Backward Propagation
    dL_dz = dL_de * de_dz

    dL_dw = dL_dz * dz_dw
    dL_db = dL_dz * dz_db

    print("=== Forward ===")
    print(f"Prediction : {z}")
    print(f"Error      : {e}")
    print(f"Loss       : {loss}")

    print("\n=== Backward ===")
    print(f"dL/de : {dL_de}")
    print(f"dL/dz : {dL_dz}")
    print(f"dL/dw : {dL_dw}")
    print(f"dL/db : {dL_db}")


if __name__ == "__main__":
    main()