import gmpy2
import random
from log import dump

KPA = 16      # 默认安全参数(4096最大)
SEED = 42

# ================================== 工具 ===============================
def get_prime(bits: int, rng: random.Random) -> int:
    """用指定 RNG 生成指定位数的强素数"""
    while True:
        p = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if gmpy2.is_prime(p): # type: ignore
            return p
        
def KeyGenA(seed: int = 42, bits: int = KPA):         
    """
    对应 PTCD 体制的 KeyGen 函数
    输入: 随机种子 seed, 安全参数 bits
    返回 (pk, sk, g_1)
        pk = (N, PK)
        sk = λ
    """
    # 0. 随机源：随机 or 固定种子
    rng = random.Random(None if seed < 0 else seed)
    rng2 = random.Random(None if seed < 0 else seed+1)

    # 1. 等长素数 p', q'
    p = get_prime(bits // 2, rng)
    q = get_prime(bits // 2, rng2)
    N = p * q
    phi = (p - 1) * (q - 1)
    lam = gmpy2.lcm(p - 1, q - 1)# type: ignore
    NSQ = N * N

    # 2. 选 g_1 ∈ Z_N*，阶为 phi/2
    while True:
        g_1 = rng.randint(1, NSQ)
        if gmpy2.gcd(g_1, NSQ) != 1:# type: ignore
            continue
        gl = gmpy2.powmod(g_1, lam, NSQ) # type: ignore
        L = (gl - 1) // N
        if gmpy2.gcd(L, N) == 1: # type: ignore
            break

    mu = gmpy2.invert(L, N)# type: ignore

    pk = (int(N), int(g_1), int(mu))     # 4. 公钥三元组
    sk = int(lam)
    return pk, sk

def KeyGenB(seed: int = 42, bits: int = KPA):
    """
    对应 PTCD 体制的 KeyGen 函数
    输入: 随机种子 seed, 安全参数 bits
    返回 (pk, sk, g_1)
        pk = (N, PK)
        sk = λ
    """
    # 0. 随机源：随机 or 固定种子
    rng = random.Random(None if seed < 0 else seed)
    rng2 = random.Random(None if seed < 0 else seed+1)

    # 1. 等长素数 p', q'
    p = get_prime(bits // 2, rng)
    q = get_prime(bits // 2, rng2)
    N = p * q
    phi = (p - 1) * (q - 1)
    lam = gmpy2.lcm(p - 1, q - 1) # type: ignore

    # 2. 选 g_1 ∈ Z_N*，阶为 phi/2
    while True:
        g_1 = rng.randint(1, N - 1)
        if gmpy2.gcd(g_1, N) != 1: # type: ignore
            continue
        if gmpy2.powmod(g_1, phi // 2, N) == 1: #and gmpy2.powmod(g_1, phi // 4, N) != 1: # type: ignore
            break

    # 3. SK ∈ Z_N，PK = g_1^SK mod N²
    SK = rng.randint(0, N - 1)#其实相当于随机数;这里有特别实验
    g = gmpy2.powmod(g_1, SK, N * N) #g也是原论文那个张牙舞爪的PK # type: ignore # 看是用SK还是lam作为私钥

    #pk = (int(N), int(PK))
    sk = int(lam)
    return (int(N), int(g)), sk

if __name__ == "__main__":

    pkA, skA = KeyGenA(SEED, KPA)
    pkB, skB = KeyGenB(SEED, KPA)
    print(f"pkA: {pkA}")
    print(f"pkB: {pkB}")
    print(f"skA: {skA}")
    print(f"skB: {skB}")

    pass