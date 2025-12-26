<!-- 让 KaTeX 公式再好看一点点 -->
<style>
.katex, .katex * {
  color: #90ee75 !important;          
}

.katex:hover {
  background: rgba(144, 238, 117, 0.25);
  transition: background 0.2s ease;
}
</style>
0️⃣ 1️⃣ 2️⃣ 3️⃣ 4️⃣ 5️⃣ 6️⃣ 7️⃣ 8️⃣ 9️⃣

# IV. 方案概览

如图1所示，本方案由三大阶段组成：  
1. 初始化  
2. 数据提交  
3. 模型训练  

本节给出各阶段的详细构造。为行文简洁，下文用 **$S_A$** 与 **$S_B$** 分别指代两台云服务器。

## 🔑A. 初始化

初始化阶段是后续数据提交与模型训练的前提，具体步骤如下：

### 1️⃣Step 1
TTP 首先执行  
  $KeyGen(κ) → ⟨PK, SK⟩$    

生成密钥对；随后调用  
  $KeySplit(SK = λ , 2) → {λ_A, λ_B}$  

将私钥 SK = λ 拆分为两份。接着运行  
  $Setup(κ) → gp = (e, p, G₁, G₂, g, h)$  

产生全局参数。  
- 将分片密钥 $λ_A$、$λ_B$ 分别秘密发送给云服务器 $S_A$、$S_B$；  
- 把公钥 $PK$ 与全局参数 $gp$ 公开给所有实体。

### 2️⃣Step 2  
在获得 $gp$ 后：  
- 各数据所有者执行  
  $KeyGen(gp) → sk_i = α_i, pk_i = (g^{α_i}, h^{α_i})$  
- 模型请求者执行  
  $KeyGen(gp) → sk_R = α_R, pk_R = (g^{α_R}, h^{α_R})$  

双方本地保存私钥，并将公钥公开给所有实体。  
此外，每位数据所有者还需额外公开 $h^\frac{1}{α_i}$，以便在模型训练阶段支持可验证计算。

## 📊B. 数据提交
### 1️⃣Step 1
模型请求者初始化 SVM 模型为 $w^{(0)}\in Z^{m+1}_N$  
$$
向量形式: w^{(0)} = [w_1 , w_2,...,w_{m+1}]
$$

并对模型权重施加随机数扰动 $\{r_j\}^{m+1}_{j = 1}$ ,其中 $j \in [1, m+1]$
$$
\tilde{w}_j^{(0)} \gets w_j^{(0)} + r_j
$$

随后，模型请求者使用 $(w^{(0)}, sk_R)$ 计算
1. $\omega^{(0)} = \sum_{j = 1}^{m+1}(w_j^{(0)})^2$
2. $Sign(\tilde{w}_j^0,sk_R)$
3. $Sign(r_j, s_{kr})$  
4. $Sign(\omega^{(0)}, sk_R)$

得到验证标签
$$
\rho_{\tilde{w}_j^0} = (\mu_{\tilde{w}_j^0},\delta_{\tilde{w}_j^0})
$$
$$
\rho_{r_j} = (\mu_{r_j}, \delta_{r_j})
$$
$$
\rho_{\omega^{(0)}} = (\mu_{\omega^{(0)}},\delta_{\omega^{(0)}})
$$
其中 $j\in[1,m+1]$

下面将上式展开：

$$
{\mu_{\tilde{w}_j^{(0)}}} = h^{k_j},\quad {\delta_{\tilde{w}_j^{(0)}}} = \alpha_R\bigl(\tilde{w}^{(0)} + k_j\bigr) \bmod p,$$

$$
\mu_{r_j} = {h^{k^{'}_j}},\quad \delta_{r_j} = \alpha_R\bigl(r_j + k'_j\bigr) \bmod p,$$

$$
\mu_{\omega^{(0)}} = h^k,\quad \delta_{\omega^{(0)}} = \alpha_R\bigl(\omega^{(0)} + k\bigr) \bmod p.$$

然后，模型请求者使用公钥 $pk$ 同态加密 
$$
\tilde{w}_j^{(0)} → [[\tilde{w}_j^{(0)}]]$$
以及辅助值 
$$
g^{w^{(0)}_j} \quad 和 \quad h^{\frac{\alpha_R}{\alpha_i}}
$$