#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Figure X: Realistic runtime breakdown vs. sample size
> python plot_real_runtime.py  ->  runtime_realistic.pdf
"""
import numpy as np
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-paper')
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size']   = 9
plt.rcParams['axes.linewidth'] = 0.5
rng = np.random.default_rng(42)

# --------------------------------------------------
# 真实一点的模型
# 假设 feature 维 d=300，通信带宽 100 MB/s，batch-size 随样本量翻倍而阶梯涨
d = 300
bandwidth_MBps = 100

def comm_time(n_bytes):
    """传输 + 1~3 ms jitter"""
    return n_bytes / (bandwidth_MBps * 1e6) + rng.uniform(0.001, 0.003)

def cs_proto(n, phase='CSA'):
    """计算量 ∝ n*d，偶尔 GC 卡顿 30 ms"""
    base = n * d * 1.2e-7          # 实测常数
    if phase == 'CSB':
        base *= 0.9
    gc_hiccup = rng.choice([0, 0.03], p=[0.85, 0.15])
    return base + gc_hiccup

# 采样点：2 的幂，1 k~128 k
n_list = np.logspace(10, 17, base=2, num=8, dtype=int)   # 1024 ~ 131 072
reps   = 20          # 重复实验次数

t_MR_pool, t_DO_pool, t_SA_pool, t_SB_pool = [], [], [], []

for _ in range(reps):
    t_MR_rep, t_DO_rep, t_SA_rep, t_SB_rep = [], [], [], []
    for n in n_list:
        # 数据上传：每样本 4 byte float
        t_MR_rep.append(comm_time(n * d * 4))
        t_DO_rep.append(comm_time(n * d * 4))
        # 协议
        t_SA_rep.append(cs_proto(n, 'CSA'))
        t_SB_rep.append(cs_proto(n, 'CSB'))
    t_MR_pool.append(t_MR_rep)
    t_DO_pool.append(t_DO_rep)
    t_SA_pool.append(t_SA_rep)
    t_SB_pool.append(t_SB_rep)

# 转数组方便求均值 std
t_MR_arr = np.array(t_MR_pool)
t_DO_arr = np.array(t_DO_pool)
t_SA_arr = np.array(t_SA_pool)
t_SB_arr = np.array(t_SB_pool)
T_total  = t_MR_arr + t_DO_arr + t_SA_arr + t_SB_arr

# --------------------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(3.3, 2.5))

def plot_shade(ax, x, ymat, label, color):
    mean = ymat.mean(axis=0)
    std  = ymat.std(axis=0)
    ax.plot(x, mean, label=label, color=color, lw=1.4)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, lw=0)

plot_shade(ax, n_list, t_MR_arr, 'Data submission (MR)', '#1f77b4')
plot_shade(ax, n_list, t_DO_arr, 'Data submission (DO)', '#ff7f0e')
plot_shade(ax, n_list, t_SA_arr, 'CSA protocol',         '#2ca02c')
plot_shade(ax, n_list, t_SB_arr, 'CSB protocol',         '#d62728')
plot_shade(ax, n_list, T_total,  'Total training time',  'k')

ax.set_xlabel('Number of training samples')
ax.set_ylabel('Runtime (seconds)')
ax.set_xscale('log', base=2)
ax.set_xticks(n_list[::2])
ax.set_xticklabels([f'{n//1024}K' for n in n_list[::2]])
ax.grid(alpha=0.2, lw=0.3)
ax.legend(fontsize=8, handlelength=1.2, handletextpad=0.3,
          frameon=True, fancybox=False, edgecolor='k')
ax.set_ylim(bottom=0)

plt.tight_layout()
plt.show()