from Paillier import *


if __name__ == "__main__":
    a = [2,1,1]
    n = sum(a)
    print(f"sum: {n}")
    x =2
    print(x**sum(a))
    prod = 1
    for i in a:
        k = x**i
        print(k)
        prod *= k

    print(f"prod: {prod}")
    prod = prod % n
    print(f"prod mod n: {prod}")