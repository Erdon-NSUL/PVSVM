import math
import random

# ------------------------------------------------------------------
# 参数区：自己挑
# ------------------------------------------------------------------
# 1. 先选一个足够大的素数 P （P-1 要能被 p 整除）
p = 23                                    # 小 demo 素数
factor = 7                                # 随便再乘一个因子，让 P 更大
P = p * factor + 1                        # P = 161，保证 p | (P-1)
assert (P - 1) % p == 0

# 2. 找一个模 P 的原根（generator of F_P^*），然后取它的 (P-1)/p 次幂
#    就能得到阶为 p 的元素
def find_generator(P):
    """暴力找 F_P^* 的一个原根（P 比较小时够用）"""
    for g in range(2, P):
        if all(pow(g, (P-1)//f, P) != 1 for f in prime_factors(P-1)):
            return g
    raise RuntimeError("没找到原根")

def prime_factors(n):
    """返回 n 的所有素因子（去重）"""
    factors = set()
    while n % 2 == 0:
        factors.add(2)
        n //= 2
    i = 3
    while i*i <= n:
        while n % i == 0:
            factors.add(i)
            n //= i
        i += 2
    if n > 1:
        factors.add(n)
    return factors

root = find_generator(P)
g = pow(root, (P - 1) // p, P)   # 阶为 p 的第一个生成元
print("P =", P)
print("p =", p)
print("root of F_P^* =", root)
print("g =", g, "order check:", pow(g, p, P))

# 3. 再弄一个不同的生成元 h：随机乘一个指数
k = random.randint(1, p-1)
h = pow(g, k, P)
print("h =", h, "order check:", pow(h, p, P))
assert 1 <= k < p and h != g

# ------------------------------------------------------------------
# 群运算定义
# ------------------------------------------------------------------
class MyGroup:
    """素阶 p 的乘法群（模 P 运算）"""
    def __init__(self, P, p, gen):
        self.P, self.p = P, p
        self.gen = gen

    def mult(self, a, b):
        """群乘：a ∘ b"""
        return a * b % self.P

    def pow(self, base, exp):
        """标量乘：base^exp mod P"""
        return pow(base, exp % self.p, self.P)   # exp 模 p 就够了

    def inv(self, a):
        """逆元：a^{-1}"""
        return pow(a, self.p - 2, self.P)        # Fermat 小定理

    def random_elem(self):
        """随机群元素：gen^r"""
        r = random.randint(1, self.p - 1)
        return self.pow(self.gen, r)

# 实例化两个群（其实同一个群，两个生成元）
G1 = MyGroup(P, p, g)
G2 = MyGroup(P, p, h)   # 这里只是为了接口统一，数学上仍是同一个群

# ------------------------------------------------------------------
# 小测试
# ------------------------------------------------------------------
a = random.randint(1, p-1)
b = random.randint(1, p-1)

left  = G1.mult(G1.pow(g, a), G1.pow(h, b))   # g^a * h^b
right = G1.pow(g, (a + b*k) % p)              # g^(a + b*k)
print("g^a * h^b == g^(a + b*k) ?", left == right)

# 再测逆元
x = G1.random_elem()
x_inv = G1.inv(x)
assert G1.mult(x, x_inv) == 1
print("逆元检测通过")