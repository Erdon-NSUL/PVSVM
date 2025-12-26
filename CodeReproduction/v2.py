#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Type-A，k=2，r 阶子群，Tate 配对双线性验证（带打印标识）
"""
import random, time

# ---------- 1. 公开参数 ----------
q1, q2 = 11, 17
r      = q1 * q2
p      = 4 * r + 1
Fp     = p
u2     = 1                       # u^2 = -1

# ---------- 2. 模运算 ----------
add = lambda a,b,mod=p: (a+b) % mod
sub = lambda a,b,mod=p: (a-b) % mod
mul = lambda a,b,mod=p: (a*b) % mod
inv = lambda a,mod=p: pow(a, mod-2, mod)

# ---------- 3. 扩域 Fp2 ----------
class Fp2:
    def __init__(self, x0, x1=0):
        self.x0 = x0 % Fp
        self.x1 = x1 % Fp
    def __add__(self, o): return Fp2(add(self.x0,o.x0), add(self.x1,o.x1))
    def __sub__(self, o): return Fp2(sub(self.x0,o.x0), sub(self.x1,o.x1))
    def __mul__(self, o):
        a,b,c,d = self.x0,self.x1,o.x0,o.x1
        return Fp2(sub(mul(a,c), mul(b,d)), add(mul(a,d), mul(b,c)))
    def inv(self):
        a,b,den = self.x0, self.x1, inv(add(mul(self.x0,self.x0), mul(self.x1,self.x1)))
        return Fp2(mul(a,den), mul(-b % Fp, den))
    def __pow__(self, e):
        e %= (Fp*Fp - 1)
        b, res = self, Fp2(1)
        while e:
            if e & 1: res = res * b
            b = b * b
            e >>= 1
        return res
    def __eq__(self, o): return self.x0==o.x0 and self.x1==o.x1
    def __repr__(self): return f"({self.x0}+{self.x1}u)"

# ---------- 4. 曲线 E: y^2 = x^3 + x ----------
def point_add(P, Q):
    if P is None: return Q
    if Q is None: return P
    (x1,y1),(x2,y2) = P,Q
    if x1 == x2:
        if y1 == y2:
            if y1 == 0: return None
            lam = mul(3*x1*x1 + 1, inv(2*y1))
        else:
            return None
    else:
        lam = mul(sub(y2,y1), inv(sub(x2,x1)))
    x3 = sub(sub(mul(lam,lam), x1), x2)
    y3 = sub(mul(lam, sub(x1,x3)), y1)
    return (x3 % Fp, y3 % Fp)

def scalar_mul(k, P):
    R = None
    for bit in bin(k)[2:]:
        R = point_add(R, R)
        if bit == '1': R = point_add(R, P)
    return R

# ---------- 5. 生成 r-阶点 ----------
def make_r_point():
    while True:
        x = random.randrange(Fp)
        rhs = add(pow(x,3,Fp), x) % Fp
        if pow(rhs, (Fp-1)//2, Fp) == 1:
            y = pow(rhs, (Fp+1)//4, Fp)
            P = (x, y)
            P = scalar_mul(4, P)
            if P is not None and scalar_mul(r, P) is None:
                return P

# ---------- 6. Miller 回路（带打印） ----------
def miller(P, Q):
    Qx, Qy = Q
    Qx2, Qy2 = Fp2(Qx), Fp2(Qy) * Fp2(0,1)
    f = Fp2(1)
    T = P
    loop_cnt = 0
    for bit in bin(r)[3:]:
        loop_cnt += 1
        f = f * f * line_double(T, Qx2, Qy2)
        T = point_add(T, T)
        if bit == '1':
            f = f * line_add(T, P, Qx2, Qy2)
            T = point_add(T, P)
    print(f"[Miller] 循环轮数 = {loop_cnt}，最终 f = {f}")
    return f

def line_double(T, Qx, Qy):
    if T is None: return Fp2(1)
    xT, yT = T
    if yT == 0: return Fp2(1)
    lam = mul(3*xT*xT + 1, inv(2*yT))
    val = Qy - (Fp2(lam) * (Qx - Fp2(xT)) + Fp2(yT))
    return val

def line_add(T, P, Qx, Qy):
    if T is None or P is None: return Fp2(1)
    x1,y1,x2,y2 = *T, *P
    if x1 == x2: return Fp2(1)
    lam = mul(sub(y2,y1), inv(sub(x2,x1)))
    val = Qy - (Fp2(lam) * (Qx - Fp2(x1)) + Fp2(y1))
    return val

# ---------- 7. final exp ----------
def final_exp(f):
    exp = (Fp*Fp - 1) // r
    print(f"[final_exp] 指数 = (p^2-1)/r = {exp}")
    return f ** exp

# ---------- 8. 配对 ----------
def pairing(P, Q):
    return final_exp(miller(P, Q))

# ---------- 9. 验证 ----------
if __name__ == "__main__":
    print("=== 小型 Tate 配对双线性验证（带打印） ===")
    print("p =", p, "r =", r, "k=2")
    G = make_r_point()
    H = make_r_point()
    a = random.randrange(1, r)
    b = random.randrange(1, r)
    aG = scalar_mul(a, G)
    bH = scalar_mul(b, H)

    print(f"私钥 a={a}, b={b}")
    print("开始计算左侧 e(aG,bH) ...")
    t0 = time.time()
    left = pairing(aG, bH)
    t1 = time.time()
    print("左侧完成，耗时 %.3f ms" % ((t1-t0)*1000))

    print("开始计算右侧 e(G,H)^ab ...")
    t0 = time.time()
    right = pairing(G, H) ** (a*b % r)
    t1 = time.time()
    print("右侧完成，耗时 %.3f ms" % ((t1-t0)*1000))

    print("\n结果对比：")
    print("e(aG,bH)  =", left)
    print("e(G,H)^ab =", right)
    print("双线性?", "✔" if left == right else "✗")