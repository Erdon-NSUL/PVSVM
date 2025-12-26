import numpy as np
from gmpy2 import gmpy2


def L(x, n):
    print(f"  -> L({x}, {n})")
    r = (x - 1) // n
    print(f"  <- L return {r}")
    return r

def partialR(pk, c1, c2):
    print(f" -> partialR({c1}, {c2})")
    [n, g] = pk
    a = int(c1) * int(c2) % (n ** 2)
    m = L(a, n)
    print(f" <- partialR return {m}")
    return m

def partialcombine(pk, c1, c2):
    print("-> partialcombine")
    m = []
    for i in range(c1.shape[0]):
        for j in range(c1.shape[1]):
            x = int(partialR(pk, c1[i][j], c2[i][j]))
            m.append(x)
    m = np.array(m).reshape(c1.shape[0], c1.shape[1])
    print("<- partialcombine")
    return m

def partialD(pk, sk, c):
    print(f" -> partialD({c})")
    [n, g] = pk
    r = int(gmpy2.powmod(c, sk, n ** 2))
    print(f" <- partialD return {r}")
    return r

def partialdec(pk, sk, c):
    print("-> partialdec")
    m = []
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            ciphertext = int(c[i][j])
            x = int(partialD(pk, sk, ciphertext))
            m.append(x)
    m = np.array(m).reshape(c.shape[0], c.shape[1])
    print("<- partialdec")
    return m

def pdec(c, lmd1, lmd2, pk):
    print("=> pdec (top level)")
    Partial_c_Wb_1 = partialdec(pk, lmd1, c)
    Partial_c_Wb_2 = partialdec(pk, lmd2, c)
    Partial_c_Wb = partialcombine(pk, Partial_c_Wb_1, Partial_c_Wb_2) // (10 ** 12)# 这里的话看加密是怎么放缩的
    print("<= pdec done")
    return Partial_c_Wb.astype(np.float64)

# ---------- 伪造一套最小密钥/数据 ----------
def fake_keypair(bit=64):
    """快速生成一对假 Paillier 密钥，仅用于演示计算过程"""
    p = gmpy2.next_prime(gmpy2.mpz_random(gmpy2.random_state(42), 2 ** (bit // 2)))
    q = gmpy2.next_prime(gmpy2.mpz_random(gmpy2.random_state(42), 2 ** (bit // 2)))
    n = p * q
    g = n + 1          # 简化：g = n+1 是标准简化方案
    lmd = (p - 1) * (q - 1)
    pk = [int(n), int(g)]
    sk = int(lmd)
    return pk, sk

# ---------- 演示主入口 ----------

if __name__ == "__main__":
    pk, sk = fake_keypair()
    print(f"pk:{pk}, sk:{sk}")
    lmd1 = sk ^ 0x5A5A5A5A
    lmd2 = sk ^ lmd1
    print(f"lmd1:{lmd1}, lmd2:{lmd2}")

    # 用 gmpy2 自己生成大整数矩阵
    high = pk[0] ** 2
    print(f"high:{high}")
    c = np.array([[gmpy2.mpz_random(gmpy2.random_state(42+i*2+j), high) for i in range(2)] for j in range(2)],
                 dtype=object)
    print(f"c:{c}")

    plain = pdec(c, lmd1, lmd2, pk)
    print("Final plain matrix:\n", plain)


