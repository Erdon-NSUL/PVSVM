#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
门限解密性能评估脚本
用法:
    python benchmark.py --repeat 30 --klist 2 3 4 5 6 7 8 --bits 64 128 256 512 1024
"""
import argparse, time, statistics, random, sys
from collections import defaultdict
from typing import List, Tuple

# --------------- 把你原来的函数 import 进来 ---------------
from Paillier import KeyGen, KeySplit, Enc, DDec_SS, PDec_SS, plaintextgen
# ---------------------------------------------------------

SEED = 0x12345678          # 固定种子，保证可复现
random.seed(SEED)

# ------------------ 工具：计时器 ------------------
class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self
    def __exit__(self, *args):
        self.elapse = time.perf_counter() - self.start

# ------------------ 最小实验单元 ------------------
def exp_unit(bits: int, k: int) -> Tuple[float, float, bool]:
    """跑一次完整流程，返回 (Enc+Dec 耗时, 门限解密耗时, 是否解密正确)"""
    pk, sk = KeyGen(bits=bits)
    skt = KeySplit(pk, sk, k)
    x = plaintextgen(bits)
    c = Enc(pk, x, seed=SEED)

    # 1. 普通解密耗时
    with Timer() as t1:
        xx_normal = DDec_SS(pk, sk, [PDec_SS(pk, sk, c)])  # 用完整私钥跑一次
    ok_normal = (xx_normal == x)

    # 2. 门限解密耗时
    with Timer() as t2:
        c_list = [PDec_SS(pk, split, c) for split in skt]
        xx_th = DDec_SS(pk, sk, c_list)
    ok_th = (xx_th == x)

    return t1.elapse, t2.elapse, ok_normal and ok_th

# ------------------ 批量实验 ------------------
def run_experiment(repeat: int, k_list: List[int], bits_list: List[int]):
    bench = defaultdict(list)   # key 形如 ('EncDec',1024) 或 ('ThDec',2,1024)

    # 1) 1024-bit 明文，重复 30 次，测 Enc/Dec 与 k=2 门限
    print(">> 1) 1024-bit 明文，Enc/Dec vs k=2 门限，重复 30 次")
    for _ in range(repeat):
        t1, t2, ok = exp_unit(1024, 2)
        bench[('EncDec', 1024)].append(t1)
        bench[('ThDec', 2, 1024)].append(t2)
        if not ok:
            print("WARN: 解密不一致!", file=sys.stderr)

    # 2) k=2…8，各跑 10 次，固定 1024-bit 明文
    print(">> 2) k=2…8 门限耗时，1024-bit 明文，各 10 次")
    for k in k_list:
        for _ in range(10):
            _, t2, ok = exp_unit(1024, k)
            bench[('ThDec', k, 1024)].append(t2)
            if not ok:
                print("WARN: 解密不一致!", file=sys.stderr)

    # 3) 64–1024 bit 明文，k=2，各跑 10 次
    print(">> 3) 64–1024 bit 明文，k=2，各 10 次")
    for b in bits_list:
        for _ in range(10):
            t1, _, ok = exp_unit(b, 2)
            bench[('EncDec', b)].append(t1)
            if not ok:
                print("WARN: 解密不一致!", file=sys.stderr)

    # ------------------ 输出报表 ------------------
    print("\n================== 结果汇总 ==================")
    def agg(key):
        lst = bench[key]
        return f"{statistics.mean(lst)*1000:7.3f} ± {statistics.stdev(lst)*1000:5.3f} ms"

    # 1)
    print("Enc/Dec (1024-bit):", agg(('EncDec', 1024)))
    print("ThDec k=2 (1024-bit):", agg(('ThDec', 2, 1024)))
    # 2)
    for k in k_list:
        print(f"ThDec k={k} (1024-bit):", agg(('ThDec', k, 1024)))
    # 3)
    for b in bits_list:
        print(f"Enc/Dec ({b}-bit):", agg(('EncDec', b)))

# ------------------ main ------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=30,
                        help="Enc/Dec vs k=2 的重复次数")
    parser.add_argument("--klist", nargs="+", type=int,
                        default=[2,3,4,5,6,7,8], help="门限 k 列表")
    parser.add_argument("--bits", nargs="+", type=int,
                        default=[64,128,256,512,1024], help="明文长度列表")
    args = parser.parse_args()

    run_experiment(args.repeat, args.klist, args.bits)