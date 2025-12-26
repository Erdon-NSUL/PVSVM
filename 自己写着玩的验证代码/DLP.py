#!/usr/bin/env python3
# -*- coding: utf8 -*-

"""
极简 DLP 演示：只在 64 bit 以内能暴力跑通
目的：让你一眼看到
1. 怎样正向算 y = g^x mod p
2. 怎样反向暴搜 x
3. 计时对比，感受指数级难度
警告：p > 2^64 就别跑 brute_force 了，会挂
"""

import random
import time


# ---------- 1. 工具函数 ----------
def power_mod(base: int, exp: int, mod: int) -> int:
    """
    快速幂（二进制展开）
    base^exp % mod  时间 O(log exp)
    """
    result = 1
    base = base % mod
    while exp:
        if exp & 1:
            result = (result * base) % mod
        base = (base * base) % mod
        exp >>= 1
    return result


def mod_inv(a: int, p: int) -> int:
    """
    费马小定理求逆元，要求 p 为素数
    a^(p-1) ≡ 1  =>  a^-1 ≡ a^(p-2)
    """
    return power_mod(a, p - 2, p)


# ---------- 2. 暴力 DLP ----------
def dlp_brute_force(g: int, y: int, p: int):
    """
    最朴素离散对数算法：顺序试 x = 0,1,2,...,p-2
    返回满足 g^x ≡ y (mod p) 的 x，找不到返回 None
    时间复杂度 O(p)
    """
    h = 1  # g^0
    for x in range(p):
        if h == y:
            return x
        h = h * g % p
    return None


# ---------- 3. 主流程 ----------
def main() -> None:
    # 选一个 31 bit 左右的素数，保证暴力几秒能跑完
    p = 2147483647  # 2^31 - 1（梅森素数）
    g = 7  # 原根之一，这里直接写死
    print(f"p = {p}  ({p.bit_length()} bit)")
    print(f"g = {g}")

    # 随机生成私钥 x
    x = random.randint(1, p - 2)
    print(f"随机私钥 x = {x}")

    # 正向算公钥 y = g^x mod p
    start = time.perf_counter()
    y = power_mod(g, x, p)
    elapsed_enc = time.perf_counter() - start
    print(f"公钥  y = g^x mod p = {y}")
    print(f"快速幂耗时 {elapsed_enc * 1000:.3f} ms")

    # 反向暴搜 x
    print("\n开始暴力 DLP ...")
    start = time.perf_counter()
    x_found = dlp_brute_force(g, y, p)
    elapsed_dlp = time.perf_counter() - start
    if x_found is None:
        print("未找到离散对数！")
    else:
        print(f"暴搜结果 x = {x_found}")
        print(f"验证 g^x mod p = {power_mod(g, x_found, p)}")
        print(f"暴力耗时 {elapsed_dlp:.3f} s")


if __name__ == "__main__":
    main()