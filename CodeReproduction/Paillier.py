import gmpy2
import random
import time
import matplotlib.pyplot as plt

KPA = 128      # 默认安全参数
SEED = 42

# ================================== 工具 ===============================
def get_prime(bits: int, rng: random.Random) -> int:
    """用指定 RNG 生成指定位数的强素数"""
    while True:
        p = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if gmpy2.is_prime(p): # type: ignore
            return p
        
def L(PK,x):
    n = PK[0]
    return (x - 1) // n

def product(PK,c):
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
def KeyGen(bits: int = KPA, seed: int = SEED):
    # 随机源：随机 or 固定种子
    rng = random.Random(None if seed < 0 else seed)
    rng2 = random.Random(None if seed < 0 else seed+1)


    p = get_prime(bits // 2, rng)
    q = get_prime(bits // 2, rng2)
    N = p * q
    phi = (p - 1) * (q - 1)
    lam = gmpy2.lcm(p - 1, q - 1) # type: ignore
    N2 = N**2
    g = N+1
    mu = int(gmpy2.invert(lam, N)) # 因为 L(g^λ)=λ，所以 μ=λ^{-1} mod N # type: ignore
    sk = int(lam)
    return (int(N), int(g)), (sk,mu)


def KeySplit(PK,sk, k: int, bits = KPA, seed: int = SEED):
    """
    Fouque–Stern 加法型阈值 Paillier 的密钥拆分
    输入: 私钥 λ, 公钥PK=(N,...), 参与方数 k≥2, 随机种子, 统计安全参数 κ
    返回 [λ1,...,λk] 满足
        Σλ_i = λ   (在 ℤ 上精确成立)
    每份 λ_i 的分布与 λ 统计独立
    """
    if k < 2:
        raise ValueError("k must ≥ 2")

    N  = PK[0]
    M  = sk[0] * N                    # 只用来最后归代表元，不参与随机
    rng = random.Random(None if seed < 0 else seed)

    # 1. 前 k-1 份：在 [-2^κ·M, 2^κ·M] 里均匀随机
    bound = (1 << bits) * M
    parts = []
    total = 0
    for _ in range(k - 1):
        draw = rng.randint(-bound, bound)
        parts.append(draw)
        total += draw

    # 2. 最后一份 = λ - total
    parts.append(sk[0] - total)

    # 3. 洗牌
    rng.shuffle(parts)

    # 4. 归到 {0,...,M-1} 代表元（可选，只是让数字好看）
    parts = [p % M for p in parts]

    return parts

def Enc(PK,x,seed=SEED):
    n,g = PK
    rng = random.Random(None if seed < 0 else seed)
    r = rng.randint(1, n-1)
    
    n2 = n*n
    if x<0:
        x = -x
    c = gmpy2.powmod(g, x, n2) * gmpy2.powmod(r, n, n2) % n2 # type: ignore
     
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
    '''g_inv = gmpy2.invert(g,n2) # type: ignore
    numerator = (prod * gmpy2.powmod(g_inv, 1, n2)) % n2 # type: ignore
    m = L(numerator, PK)'''
    m = L(prod, PK)*mu % n 
    return m
    

# ================================ 主函数2 =====================================

def Dec(pk,sk,c):
    n,g = pk
    lam,mu = sk
    n2 = n*n
    u = int(gmpy2.powmod(c, lam, n2))# type: ignore
    m = (L(u, pk)*mu) % n
    return m

def PDec_SS(PK,sk,c):
    '''
    对应 PTCD 体制的 PDec_S 函数
    输入私钥 sk = λ，密文 c ∈ ℤ_{n²}
    输出单个明文r
    '''
    n, g = PK
    lma = sk
    r = int(gmpy2.powmod(c, lma, n * n))# type: ignore
    return r

def DDec_SS(PK,sk,lst_c):
    '''
    对应 PTCD 体制的 DDec_S 函数
    输入公钥 PK = (n,g)，私钥 sk = λ，部分解密结果 lst_c = [c1,c2,...,ck]
    输出完整明文 m
    '''
    n, g = PK
    mu = sk[1]
    n2 = n*n
    prod = product(PK,lst_c)
    '''g_inv = gmpy2.invert(g,n2) # type: ignore
    numerator = (prod * gmpy2.powmod(g_inv, 1, n2)) % n2 # type: ignore
    m = L(numerator, PK)'''
    m = L(PK,prod)*mu % n 
    return m

# ===========================================================================

def plaintextgen(bits = KPA-8, seed: int = SEED) -> int:
    """生成指定位数的明文"""
    rng = random.Random(None if seed < 0 else seed)
    m = rng.getrandbits(bits) | (1 << (bits - 1))
    return m

def _step(bits,seed,split):
    x = plaintextgen(bits-8,seed)
    t0 = time.perf_counter()
    pk,sk = KeyGen(bits)
    skt = KeySplit(pk, sk, split)
    c = Enc(pk, x, seed)
    c_list = [PDec_SS(pk, split, c) for split in skt]
    xx = DDec_SS(pk, sk, c_list)
    t1 = time.perf_counter()
    return xx, t1 - t0
def benchmark(seed):
    bits_range = (64, 128, 256, 512, 1024)
    split_range = list(range(2, 7))

    times = {s: [] for s in split_range}   # split -> [t64, t128, ...]
    ok_mat = []                            # 热力图矩阵 5×5

    for b in bits_range:
        ok_row = []
        for s in split_range:
            xx, t = _step(b, seed, s)
            x = plaintextgen(b - 8, seed)
            ok = (xx == x)
            times[s].append(t)
            ok_row.append(ok)
        ok_mat.append(ok_row)

    return bits_range, split_range, times, ok_mat
def plot_results(bits_range, split_range, times, ok_mat):
    # ---------- 1. 耗时折线图 ----------
    plt.figure(figsize=(6, 4))
    for s in split_range:
        plt.plot(bits_range, times[s], marker='o', label=f'split={s}')
    plt.xlabel('bits')
    plt.ylabel('time / s')
    plt.title('Decryption time vs. security bits')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # ---------- 2. 正确性热力图 ----------
    plt.figure(figsize=(4, 3))
    plt.imshow(ok_mat, cmap='RdYlGn', aspect='auto')
    plt.xticks(range(len(split_range)), split_range)
    plt.yticks(range(len(bits_range)), bits_range)
    plt.xlabel('split')
    plt.ylabel('bits')
    plt.title('Correctness (green=OK, red=FAIL)')
    plt.colorbar(ticks=[0, 1], label='0=fail, 1=ok')
    plt.tight_layout()
    plt.show()
# ---------- 简单测试 ----------
if __name__ == "__main__":
    '''pk, sk = KeyGen(bits=8)
    print(f"公钥: {pk}\n私钥: {sk}")
    x = 5
    c = Enc(pk, x, seed=42)
    print(f"明文: {x}\n密文: {c}")
    xx = Dec(pk, sk, c)
    print('明文:', x)
    print('解密:', xx if xx <= pk[0]//2 else xx - pk[0])   # 把负号转回来'''

    '''pk,sk = KeyGen(bits=1024)
    skt = KeySplit(pk, sk, 2)
    x = plaintextgen()
    c = Enc(pk, x, seed=SEED)
    c_list = [PDec_SS(pk, split, c) for split in skt]
    xx = DDec_SS(pk, sk, c_list)

    print('明文:', x)
    print('解密:', xx)'''
    
    seed = SEED
    bits_range, split_range, times, ok_mat = benchmark(seed)
    plot_results(bits_range, split_range, times, ok_mat)

# 修改了原方案中一些细节，使其更符合标准Paillier加密
# 以及修正了一些潜在的错误
# 包括KeySplit函数的返回值等，现在可以指定任意个数的分片数了

