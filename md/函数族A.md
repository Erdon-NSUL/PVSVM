```python
def L(x, n):
    return (x - 1) // n

def partialR(pk,c1,c2):
    [n,g] = pk
    a = c1 * c2 % (n ** 2)
    m = L(a,n)
    return m

def partialcombine(pk,c1,c2):
    m = []
    for i in range(c1.shape[0]) :
        for j in range (c1.shape[1]):
            x = int(partialR(pk,c1[i][j],c2[i][j]))
            m.append(x)
    m = np.array(m).reshape(c1.shape[0],c1.shape[1])
    return m

def partialD(pk,sk,c):
    [n,g] = pk
    m = gmpy2.powmod(c,sk,n**2)
    return m

def partialdec(pk,sk,c):
    m = []
    for i in range(c.shape[0]) :
        for j in range (c.shape[1]):
            ciphertext = int(c[i][j])
            x = int(partialD(pk, sk, ciphertext))
            m.append(x)
    m = np.array(m).reshape(c.shape[0],c.shape[1])
    return m

def pdec(c,lmd1,lmd2,pk):
    Partial_c_Wb_1 = partialdec(pk, lmd1, c)
    Partial_c_Wb_2 = partialdec(pk, lmd2, c)
    Partial_c_Wb = partialcombine(pk, Partial_c_Wb_1, Partial_c_Wb_2) / (10 ** 12)
    return(Partial_c_Wb.astype(np.float64))
```




函数族A，**整体实现的是一个**：

> **分布式 / 部分解密（Partial Decryption） + 同态加法（Homomorphic Addition）** 的 **Paillier 同态加密方案** 的 **变体实现**。

---

### 🔍 一句话总结
> **把 Paillier 加密后的密文，拆成两个部分解密结果，再合并还原出明文，并支持矩阵形式处理。**

---

### 🧩 每个函数的作用

| 函数名 | 作用 |
|--------|------|
| `L(x, n)` | Paillier 解密中的 **辅助函数**：计算$L(x) = \frac{x - 1}{n}$，用于从密文中提取明文。 |
| `partialR(pk, c1, c2)` | **同态加法**：两个密文 `c1`, `c2` 相乘后模$n^2$，再提取明文（即 Paillier 的加法同态性）。 |
| `partialcombine(pk, c1, c2)` | **矩阵版同态加法**：对两个密文矩阵逐元素做 `partialR`，返回明文矩阵。 |
| `partialD(pk, sk, c)` | **部分解密**：用私钥 `sk` 对密文 `c` 做部分解密（模幂运算）。 |
| `partialdec(pk, sk, c)` | **矩阵版部分解密**：对密文矩阵逐元素做 `partialD`。 |
| `pdec(c, lmd1, lmd2, pk)` | **最终解密**：<br>1. 用两个私钥片段 `lmd1`, `lmd2` 分别做部分解密；<br>2. 合并两个部分解密结果；<br>3. 除以$10^{12}$（还原浮点数精度）；<br>4. 返回明文矩阵。 |

---

### 🧪 举个例子（简化版）

假设你有一个 Paillier 加密的矩阵 `c`，你想解密它，但**私钥被拆成了两份**（比如两方各持一份，防止单方解密）：

1. **部分解密**：
   - 第一方用 `lmd1` 解密得到 `Partial_c_Wb_1`
   - 第二方用 `lmd2` 解密得到 `Partial_c_Wb_2`

2. **合并结果**：
   - 用 `partialcombine` 把两个部分解密结果合并成完整明文（模$n$下的整数）

3. **还原精度**：
   - 除以$10^{12}$（因为加密前你可能把浮点数乘以$10^{12}$转成整数）

---

### ✅ 总结一句话
> 这是一个 **支持矩阵输入的 Paillier 分布式解密工具链**，用于**在私钥拆分的情况下，安全地解密同态加密数据**。


# 对应论文
论文 II-B 节中 “Paillier Cryptosystem with Threshold Decryption (PCTD)” 的解密部分实现

| 论文公式/算法                       | 代码中的实现                        | 说明                         |
| ----------------------------- | ----------------------------- | -------------------------- |
| `Enc(PK, x)`                  | （未在代码中实现）                     | 加密函数，代码只关注解密部分             |
| `PDec(λi, [[x]])`             | `partialD()` / `partialdec()` | 用密钥份额 λi 对单个密文做**部分解密**      |
| `DDec([[x]]λ1, ..., [[x]]λk)` | `partialcombine()` / `pdec()` | 合并多个部分解密结果，恢复明文            |
| `L(m) = (m - 1) / N`          | `L()`                         | Paillier 解码函数，用于从合并结果中恢复明文 |

原文是对一个密钥做多分片序列计算，这里代码只是分两片密钥的设计
![alt text](论文2B部分PCTD体制的翻译与推理.jpg)
