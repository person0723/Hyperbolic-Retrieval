# 从谱下界构造随机投影，并估计归一化的代价

[实验](README.md) · [矩阵构造](direct.py) · [代数检验](checks_direct.py) · [下界计算](diagonal.py)

## 1. 目标和比较类

沿用[上一轮](../THEORY.md)的 Lorentz 重心和等距变换，把文档中心移至原点。略去中心点，余下 $n$ 个空间方向 $u_i$ 均为单位向量，按行组成 $U\in\mathbb R^{n\times d}$。给定共享矩阵 $B\in\mathbb R^{d\times k}$，记 $V=\mathcal N(UB)$，其中 $\mathcal N$ 为逐行单位化。对新点也使用同一映射。其双曲坐标为 $(t,rV_i)$，其中 $r$ 为原空间分量的欧氏长度，$t=\sqrt{1+r^2}$。中心点仍为原点。以下假设 $n,d\ge k$，各处求逆的矩阵满秩且相关投影行非零。

令 $G=UU^\top/n$，$F=VV^\top/n$。目标是

$$
 L(B)=\|F-G\|_F^2=\frac1{n^2}\sum_{ij}(V_iV_j^\top-u_i u_j^\top)^2.
$$

这是对夹角余弦误差的均方度量。将 $\cosh d$ 的误差除以 $r_i r_j$ 再平方就得到对应单项。它不能直接替代相对距离误差或真实检索召回。

记 $C=U^\top U/n$，特征值按降序为 $\lambda_j$，并补零。$G$ 具有相同非零谱。对于任意半正定、秩至多 $k$、迹为 1 的输出矩阵，松弛下界为

$$
 L_0=\sum_{j>k}\lambda_j^2+k\tau^2,\qquad
 \tau=\frac{1-\sum_{j\le k}\lambda_j}{k}.
$$

证明见[前篇第 4 节](../THEORY.md)。该松弛仅固定对角之和，可能允许某些文档方向的范数偏离 1。

## 2. 一次分配的闭式解

**命题 1。** 固定一个列正交矩阵 $Q\in\mathbb R^{n\times k}$。记 $S=Q^\top GQ$，$\mu=(1-\operatorname{tr}S)/k$，$H=S+\mu I$。对于 $A\succeq0$、$\operatorname{tr}A=1$，

$$
 \|G-QAQ^\top\|_F^2=
 \underbrace{\|G\|_F^2-\|S\|_F^2+k\mu^2}_{L_Q}
 +\|A-H\|_F^2.
$$

展开平方即可。交叉项因 $\operatorname{tr}(A-H)=0$ 消失，且 $\mu\ge0$。故该列空间内唯一最优矩阵是 $QHQ^\top$。对任意已单位化结果 $V$，令 $A=V^\top V/n$，$Q=VA^{-1/2}/\sqrt n$，可得精确分解

$$
 L(B)-L_0=(L_Q-L_0)+\|A-H\|_F^2.
$$

表中 span_gap 和 scale_gap 分别对应这两项。不同 $B$ 归一化后 $Q$ 也会变化，第二项降低并不保证第一项同步降低。

**转为可用于新点的矩阵。** 给定列正交的候选方向 $P$，取 $Z=UP$，$R=(Z^\top Z/n)^{-1/2}$，$Q=ZR/\sqrt n$。则

$$
 \boxed{B=P R(S+\mu I)^{1/2}},\qquad
 S=(RZ^\top U/n)(RZ^\top U/n)^\top .
$$

归一化之前恰有 $UBB^\top U^\top/n=QHQ^\top$。如果 $P$ 是前 $k$ 个精确特征方向，则

$$
 B=P\operatorname{diag}\left(\sqrt{1+\tau/\lambda_j}\right)_{j=1}^k.
$$

这一步把丢弃的谱质量均分给前 $k$ 个方向。以该矩阵投影，再逐行归一化得到实验中的 one 或 exact。前者使用随机近似子空间。不能对一般近似子空间直接套用最后一个对角公式。

## 3. 随机矩阵分布与期望界

取 $p=2k$，抽取 $n\times p$ 独立标准高斯矩阵 $\Omega$。令 $Y=U^\top\Omega$，每列条件协方差为 $nC$。使用块 Krylov 空间

$$
 \mathcal K_m=\operatorname{span}(Y,CY,\ldots,C^mY).
$$

$P$ 为 $C$ 在此空间的前 $k$ 个 Ritz 方向。single、short、one 对应 $m=0,1,2$。实现用 $U^\top(UX)/n$ 施加 $C$。仅在构造小矩阵和 QR 时产生有限次线性代数操作，无损失函数迭代。精确算术下，秩亏时可用任意正交补齐，只需最终空间包含这些块。

**命题 2。** 假设 $p>k+1$，$p\le\min(d,n)$，$\lambda_k>0$。令

$$
 \delta=\sum_{j\le k}\lambda_j-\operatorname{tr}(P^\top CP).
$$

则

$$
 0\le\mathbb E\delta\le
 \frac{\sum_{j>k}\lambda_j^{2m+1}}{p-k-1}
 \sum_{i\le k}\lambda_i^{-2m}.
$$

**证明。** 在 $C$ 的特征基中，末块除以 $\sqrt n$ 与 $\Lambda^{m+1/2}\Gamma$ 同分布，$\Gamma$ 为标准高斯。分成前 $k$ 行和其余行后，末块张成空间包含列矩阵 $[I;D]$ 的像，其中

$$
D=\Lambda_2^{m+1/2}\Gamma_2\Gamma_1^\dagger\Lambda_1^{-(m+1/2)}.
$$

$\Gamma_1$ 几乎必然满行秩。取这 $k$ 维空间作比较，每个前导特征向量的投影残差平方至多为 $\|De_i\|^2$。Ritz 解只会捕获更多迹，故 $\delta\le\sum_{i\le k}\lambda_i\|De_i\|^2$。先对 $\Gamma_2$ 取条件期望，再用 $\mathbb E\|\Gamma_1^\dagger e_i\|^2=1/(p-k-1)$ 即得。后一个恒等式来自第 $i$ 行到其余行张成空间的距离平方服从 $\chi^2_{p-k+1}$，逆矩阵第 $i$ 个对角元为该距离平方的倒数。

**与损失的联系。** 对第 2 节的 $Q$，其列空间是 $UP$ 的列空间。把 $U$ 投到此空间获得的能量不小于用 $UPP^\top$ 重建时保留的能量，故 $\operatorname{tr}S\ge\operatorname{tr}(P^\top CP)$。压缩谱 $\theta_i=\lambda_i(S)\le\lambda_i$。因此

$$
 0\le L_Q-L_0\le [2(\lambda_1+\tau)+\delta/k]\delta .
$$

这是逐行单位化**之前**的结论。期望界刻画随机子空间的损失，不保证每次抽样都达到同一路径。证明参考[随机值域逼近](https://arxiv.org/abs/0909.4061)与[随机块 Krylov 方法](https://arxiv.org/abs/1504.05477)，这里给出本实验分布下的推导。

## 4. 单位化的代价

记 $Z_*=UB$，$V=\mathcal N(Z_*)$，$A_*=QHQ^\top$，$\Pi=QQ^\top$，$J=I-\Pi$，$\Delta=F-A_*$。因为 $F,A_*$ 的迹相等且 $A_*=\Pi G\Pi+\mu\Pi$，展开得

$$
 L(B)-L_Q=\|\Delta\|_F^2
 -2\langle JGJ+\mu J,F\rangle_F
 -4\langle JG\Pi,\Delta\rangle_F .
$$

中间项非正。令 $\eta^2=n^{-1}\sum_i(\|(Z_*)_i\|-1)^2$，$h=\eta(\|V\|_2+\|Z_*\|_2)/\sqrt n$，矩阵 2 范数为谱范数。分解两个 Gram 矩阵之差可得 $\|\Delta\|_F\le h$。利用两个转置的非对角块正交，得到

$$
 L(B)-L_Q\le h^2+2\sqrt2\|JG\Pi\|_F h .
$$

精确谱子空间使第二项消失。若行范数都恰好为 1，且 $P$ 取精确前导方向，则该构造达到 $L_0$。一般情况下需要额外控制行范数的离散程度。[实际测得的界](results/spectrum.csv)偏松，主要用途是解释误差来源。

## 5. 一次最小二乘校正

保留 $V=\mathcal N(UB)$，令 $C_v=V^\top V/n$，$J_v=U^\top V/n$。把一侧固定，另一侧先解

$$
 \min_R\|RV^\top-UU^\top\|_F^2,\qquad R_i V_i^\top=1.
$$

无约束解为 $T=UJ_v C_v^{-1}$。对第 $i$ 行，在 $C_v$ 度量下投到约束超平面。写 $D=V C_v^{-1}$，得到

$$
 R_i=T_i+\frac{1-T_i V_i^\top}{D_i V_i^\top}D_i .
$$

这一步保持交叉内积对角为 1，没有强制 $R_i$ 为单位向量。用 $[B,U^\top(R-V)]$ 的正交基 $E$，固定原行长度 $h_i=\|(UB)_i\|$，再求小规模回归

$$
 B'=E\left(\operatorname{diag}(1/h_i)UE\right)^\dagger R.
$$

最后对 $\mathcal N(UB')$ 的列空间再执行一次第 2 节尺度分配。若 $Z=\mathcal N(UB')$，则 $\mathcal N(ZM)=\mathcal N(UB'M)$，新点只需最终矩阵 $B'M$。此为 response。twice 跳过回归，直接对 $V$ 做第二次分配。每个子问题有解析解，合成步骤只保证有限计算，不保证最终损失普遍下降。实现对近奇异回归使用相对奇异值阈值 $10^{-10}$。

## 6. 更紧的下界

对任意 $d\in\mathbb R^n$，取 $H_d=G+\operatorname{diag}(d)$。可行 $F$ 的对角为 $1/n$，故

$$
 L=\|G\|_F^2+2\bar d+\|F\|_F^2-2\operatorname{tr}(H_d F).
$$

现在只保留半正定、秩和迹约束。设 $\xi_j$ 为 $H_d$ 的前 $k$ 个特征值，取 $b_j=(\xi_j-\nu)_+$ 使 $\sum b_j=1$。由特征值按序对齐和单纯形投影，

$$
 L\ge D(d)=\|G\|_F^2+2\bar d+\sum_{j=1}^k(b_j^2-2b_j\xi_j).
$$

$d=0$ 即原下界。用种子 0 的 response 结果 $V$，令 $d_i$ 为 $((F-G)V)_i$ 在 $V_i$ 上的内积分量，并减去均值。这个选择消掉 $((F-G-\operatorname{diag}(d))V)_i$ 的径向分量，差一个公共标量。每库在 $0,1/4,1/2,3/4,1$ 倍候选中取下界最大值。任意候选均有效，这个诊断不参与选取投影或检索。

**数值核验。** [diagonal.py](diagonal.py)用矩阵向量乘法求前 $k+1$ 个特征值，在第 $k$ 与 $k+1$ 项之间取 $t$。对分块矩阵以两种顺序作 Schur 补，可得

$$
 n_+(H_d-tI)=\#\{d_i>t\}+
 n_+\left(U^\top\operatorname{diag}((t-d_i)^{-1})U/n-I\right).
$$

这里左上块为 $\operatorname{diag}(d)-tI$，右下块为 $-I$，非对角块为 $U/\sqrt n$ 及其转置。核验正惯性指数恰为 $k$。再取前 $k$ 个 Ritz 向量的正交基 $Q$，以 $\epsilon=\|(I-QQ^\top)H_dQ\|_F$ 控制去掉交叉块时的算子范数扰动。最小 Ritz 值超过 $t+2\epsilon$，结合惯性指数和特征值扰动不等式，去掉交叉块后前 $k$ 个特征值都来自该 Ritz 块。将它们加 $\epsilon+10^{-11}$ 作为上估代入下界。该诊断为双精度数值核验，未使用区间算术，不能作为机器认证的严格舍入界。

若一个领域的下界为 $D>0$，则 $L/L_{\rm opt}-1\le L/D-1$。对各领域等权平均后也成立，分母改为各领域下界的均值。先逐库取比值再平均是另一个统计量。[gaps.csv](results/gaps.csv)同时报告两者与最差单次结果。结论仅限给定中心和角向 Gram 目标，对所有单位向量输出均适用，不保证检索指标最优。
