import gmpy2
import random
from log import dump

KPA = 16      # 默认安全参数(4096最大)
SEED = 41

# ================================== 工具 ===============================
def get_prime(bits: int, rng: random.Random) -> int:
    """用指定 RNG 生成指定位数的强素数"""
    while True:
        p = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if gmpy2.is_prime(p): # type: ignore
            return p
        
def L(x,PK):
    n = PK[0]
    return (x - 1) // n

def product(c, PK):
    n = PK[0]
    mod = n*n
    prod = 1
    if type(c) != int:
        for i in c:
            prod = (prod * int(i))%mod
    else:
        prod *= int(c)%mod
    return prod

# ================================ 主函数PCTD ===============================
def KeyGen(seed: int = 42, bits: int = KPA):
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
    N2 = N**2

    # 2. 选 g_1 ∈ Z_N*，阶为 phi/2
    while True:
        g_1 = rng.randint(1, N - 1)
        if gmpy2.gcd(g_1, N) != 1: # type: ignore
            continue
        if gmpy2.powmod(g_1, phi, N*N) == 1:
            continue
        if gmpy2.powmod(g_1, phi // 2, N) == 1 and gmpy2.is_prime(g_1): # type: ignore
            break
    secret = L((1+lam*N)%(N2), (N, g_1))
    mu = gmpy2.invert(secret, N2) % N  # type: ignore

    # 3. SK ∈ Z_N，PK = g_1^SK mod N²
    #SK = rng.randint(0, N - 1)#其实相当于随机数;这里有特别实验
    #g = gmpy2.powmod(g_1, SK, N*N ) #g也是原论文那个张牙舞爪的PK # type: ignore # 看是用SK还是lam作为私钥
    # 算出来了，tmd根本不是这么做
    #pk = (int(N), int(PK))
    sk = int(lam)
    return (int(N), int(g_1), mu), sk ,


def KeySplit(lmd: int, PK, k: int, seed = 42):
    """
    对应PTCD的KeySplit函数
    输入: 私钥 λ ∈ ℤ, 参与方数 k ≥ 2, 随机种子 seed
    返回 [λ1,...,λk] 满足
        Σλi ≡ 0 mod lmd
        Σλi ≡ 1 mod N^2
    """
    rng = random.Random(None if seed < 0 else seed)
    if k < 2:
        raise ValueError("k must ≥ 2")

    N = PK[0]
    N2 = N * N
    M = lmd * N2                      # 公共模
    target = (lmd * gmpy2.invert(lmd, N2)) % M   # x ≡0(mod lmd) 且 x ≡1(mod N2) x是target # type: ignore

    # 1. 先随机拆 k-1 份，但留足「余量」给最后一份
    remain = target
    parts = []
    for _ in range(k - 1):
        draw = rng.randint((-M // 2) + 1, (M // 2 )- 1)
        parts.append(draw)
        remain = (remain - draw) % M
    
        '''# 留 1 到 remain-1 给后面还能继续拆
        upper = remain - (k - 1 - i)   # 至少留 1 给后面每份
        if upper <= 0:
            upper = remain - 1
        draw = rng.randint(1, upper) if upper > 1 else 1
        parts.append(draw)
        remain -= draw'''
    parts.append(remain % M)

    '''# 2. 最后一份 = remain，再随机给它加若干圈 M 的倍数，避免太小/为负
    shift = rng.randint(0, 3)         # 加几圈完全随机，可放大范围
    last = remain + shift * M
    parts.append(last)'''

    # 3. 全体再随机洗牌，消除顺序信息
    rng.shuffle(parts)

    # 4. 统一转到标准代表元 {0,...,M-1}，消灭意外负号
    parts = [p % M for p in parts]
    return parts

def Enc(PK,x,seed=42):
    '''
    对应 PTCD 体制的 Enc 函数
    输入公钥 PK = (n,g)，明文 x ∈ ℤ
    '''
    #rng = random.Random(None if seed < 0 else seed)
    n,g,mu = PK
    n2 = n*n
    if x<0:
        x = -x
    c = (g**n * (1+x*n)) % (n2) # type: ignore
     
    return c

def PDec_S(PK,sk,c):
    '''
    对应 PTCD 体制的 PDec_S 函数
    输入私钥 sk = λ，密文 c ∈ ℤ_{n²}
    输出单个明文r
    '''
    n, g ,mu= PK
    r = int(gmpy2.powmod(c, sk, n * n))# type: ignore
    return r

def DDec_S(PK,lst_c):
    '''
    对应 PTCD 体制的 DDec_S 函数
    输入公钥 PK = (n,g)，私钥 sk = λ，部分解密结果 lst_c = [c1,c2,...,ck]
    输出完整明文 m
    '''
    n, g ,mu= PK
    n2 = n*n
    prod = product(lst_c,PK)
    print(f"prod: {prod}")
    '''g_inv = gmpy2.invert(g,n2) # type: ignore
    numerator = (prod * gmpy2.powmod(g_inv, 1, n2)) % n2 # type: ignore
    m = L(numerator, PK)'''
    m = L(prod, PK)*mu % n 
    return m
    

# ================================ 主函数2 =====================================

def secrekeySplit (pk,sk):
    lmd = sk
    n, g ,mu= pk
    s = (lmd * gmpy2.invert(lmd,n**2)) % (lmd * (n ** 2))#Modular inverse operation
    lmd1 = random.randint(1, s)
    lmd2 = s - lmd1

    return lmd1, lmd2





# ---------- 简单测试 ----------
if __name__ == "__main__":

    pass

