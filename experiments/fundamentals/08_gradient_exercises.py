def predict(x:float, w:float, b:float | None=None):
    if b is not None:
        return x * w + b
    return x * w

def loss_function(target:float, prediction:float):
    return (prediction - target) ** 2

def grad(x:float, w:float, target:float):
    return 2 * w * (x ** 2) - 2 * target * x

def ex1():
    x = 2.0
    target = 6.0

    w = 1.0
    learning_rate = 0.1
    steps = 5
    
    for i in range(steps):
        print(f"Step          : {i+1}")
        print(f"Before Weight : {w}")
        
        prediction = predict(x, w)
        loss = loss_function(target, prediction)
        gradient = grad(x, w, target)
        w -= gradient * learning_rate

        print(f"Prediction    : {prediction}")
        print(f"Loss          : {loss}")
        print(f"Gradient      : {gradient}")
        print(f"After Weight  : {w}\n")

    final_prediction = predict(x, w)

    print(f"Final Weight     : {w}")
    print(f"Final Prediction : {final_prediction}")
    print(f"Final Loss       : {loss_function(target, final_prediction)}")

def main():
    ex1()

if __name__ == "__main__":
    main()