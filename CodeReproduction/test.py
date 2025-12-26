import random, time
from sympy import nextprime, isprime
from sympy.ntheory import sqrt_mod
from sympy.ntheory.residue_ntheory import quadratic_residues


# -------------------- 椭圆曲线基本工具 --------------------
class Curve:
    """
    短 Weierstrass 曲线 y^2 = x^3 + A*x + B  mod p
    额外要求：p ≡ 1 (mod n) 以便 GF(p) 里有 n 次单位根
    """
    def __init__(self, A, B, p, n):
        self.A, self.B, self.p, self.n = A, B, p, n
        assert (4*A**3 + 27*B**2) % p != 0
        assert p % n == 1

    def add(self, P, Q):
        """点加，含无穷远点 O=None"""
        if P is None: return Q
        if Q is None: return P
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2:
            if y1 != y2: return None
            # 倍点
            if y1 == 0:          # 新增
                return None
            if y1 == 0: return None
            lam = (3*x1*x1 + self.A) * pow(2*y1, -1, self.p) % self.p
        else:
            lam = (y2 - y1) * pow(x2 - x1, -1, self.p) % self.p
        x3 = (lam*lam - x1 - x2) % self.p
        y3 = (lam*(x1 - x3) - y1) % self.p
        return (x3, y3)

    def mul(self, P, k):
        """二进制展开标量乘"""
        R = None
        while k:
            if k & 1: R = self.add(R, P)
            P = self.add(P, P)
            k >>= 1
        return R

# -------------------- 有限域 n 次单位根 --------------------
def find_primitive_n_root(p, n):
    """找 GF(p) 里本原 n 次单位根"""
    assert p % n == 1
    # 先找模 p 原根
    g = 2
    while True:
        if pow(g, (p-1)//n, p) != 1:
            break
        g += 1
    return pow(g, (p-1)//n, p)

# -------------------- 垂直/水平线函数 --------------------
def line_func(P, Q, T, curve):
    """
    计算通过 P,Q 的直线在点 T 处的值 f(T)（用于 Miller 算法）
    返回 (分子, 分母) 模 p
    """
    p = curve.p
    if P is None or Q is None:
        return (1, 1)
    x1, y1 = P
    x2, y2 = Q
    xT, yT = T
    if x1 != x2:
        # 普通直线
        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
    else:
        if y1 == y2:
            # 切线
            lam = (3*x1*x1 + curve.A) * pow(2*y1, -1, p) % p
        else:
            # 垂直线
            return (xT - x1, 1)
    v = (yT - y1 - lam*(xT - x1)) % p
    return (v, 1)

# -------------------- Miller 算法 --------------------
def miller(P, Q, n, curve):
    """
    计算 f_{n,P}(Q) （Weil 配对的一半）
    返回 GF(p) 元素
    """
    if P is None or Q is None:
        return 1
    f = 1
    T = P
    # n 的二进制
    bits = bin(n)[2:]
    for bit in bits[1:]:
        # 倍步
        l = line_func(T, T, Q, curve)
        f = f*f * l[0] * pow(l[1], -1, curve.p) % curve.p
        T = curve.add(T, T)
        if bit == '1':
            # 加步
            l = line_func(T, P, Q, curve)
            f = f * l[0] * pow(l[1], -1, curve.p) % curve.p
            T = curve.add(T, P)
    return f

# -------------------- Weil pairing --------------------
def weil_pairing(P, Q, n, curve):
    """
    e_n(P,Q) = f_{n,P}(Q) / f_{n,Q}(P)   (mod p)
    返回单位根
    """
    root = find_primitive_n_root(curve.p, n)
    f_PQ = miller(P, Q, n, curve)
    f_QP = miller(Q, P, n, curve)
    return f_PQ * pow(f_QP, -1, curve.p) % curve.p

# -------------------- 玩具参数 --------------------
# ---------- 1. 先算曲线阶，确保有 n 阶子群 ----------
def make_toy_params():
    n = 101
    base = 1 << 50
    p = nextprime(base - base % n + 1)
    A, B = 2, 3
    curve = Curve(A, B, p, n)

    # 暴力数点（50bit 1~2s 够了）
    pts = 1  # O
    for x in range(p):
        rhs = (x*x*x + A*x + B) % p
        if pow(rhs, (p-1)//2, p) == 1:
            y = sqrt_mod(rhs, p)[0]          # 取 tuple 第一个根
            pts += 2
    print("curve order =", pts)
    assert pts % n == 0, "curve has no n-torsion"

    # 现在一定能找到 n 阶点
    def random_n_point():
        while True:
            x = random.randrange(p)
            rhs = (x*x*x + A*x + B) % p
            if pow(rhs, (p-1)//2, p) == 1:
                y = sqrt_mod(rhs, p)[0]
                P = (x, y)
                if curve.mul(P, n) is None:          # 确实是 n 阶
                    if curve.mul(P, n//101) is not None:  # 素阶
                        return P
    P = random_n_point()
    Q = random_n_point()
    return curve, P, Q

# -------------------- 演示 --------------------
if __name__ == "__main__":
    curve, P, Q = make_toy_params()
    n = curve.n
    print("Toy curve: y^2 = x^3 + {}x + {}  mod {}".format(curve.A, curve.B, curve.p))
    print("n =", n)
    print("P =", P)
    print("Q =", Q)

    t0 = time.time()
    ePQ = weil_pairing(P, Q, n, curve)
    eQP = weil_pairing(Q, P, n, curve)
    print("e_n(P,Q) =", ePQ)
    print("e_n(Q,P) =", eQP)
    print("互为倒数？", ePQ * eQP % curve.p == 1)

    # 双线性验证 e_n(aP,bQ) == e_n(P,Q)^{ab}
    a, b = random.randrange(1, n), random.randrange(1, n)
    aP = curve.mul(P, a)
    bQ = curve.mul(Q, b)
    eab = weil_pairing(aP, bQ, n, curve)
    expected = pow(ePQ, a*b, curve.p)
    print("e_n(aP,bQ) =", eab)
    print("e_n(P,Q)^{ab} =", expected)
    print("双线性成立？", eab == expected)
    print("耗时 {:.2f} s".format(time.time() - t0))