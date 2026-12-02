# MatInvent：用强化学习加速扩散模型的逆向材料设计<br/>MatInvent: Accelerating inverse materials design using generative diffusion models with reinforcement learning

[![DOI](https://img.shields.io/badge/DOI-10.1038/s42256--026--01334--5-blue.svg)](https://www.nature.com/articles/s42256-026-01334-5)
[![arXiv](https://img.shields.io/badge/arXiv-2511.03112-b31b1b.svg)](https://arxiv.org/abs/2511.03112)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Figures: CC BY 4.0](https://img.shields.io/badge/figures-CC%20BY%204.0-lightgrey.svg)](http://creativecommons.org/licenses/by/4.0/)

> **中英对照讲解版 · Bilingual explainer edition.** 本仓库是 [schwallergroup/matinvent](https://github.com/schwallergroup/matinvent) 的 fork。这份 README 把上游说明改写成中英对照的讲解：每一部分配上论文和代码里的数学公式、论文图解，原有的安装与运行说明全部保留并译成中文。另外新增了 Rust 加速的结构筛查（[`matinvent-rs/`](matinvent-rs)）。
>
> This is a fork of [schwallergroup/matinvent](https://github.com/schwallergroup/matinvent). This README rewrites the upstream one as a bilingual explainer: every part comes with the maths from the paper and the code, plus the paper's figures, and the original setup and usage instructions are kept in full, in both languages. The fork also adds Rust-accelerated structure screening ([`matinvent-rs/`](matinvent-rs)).
>
> 📖 **完整架构文档（逐文件、逐组件）· Full architecture walkthrough (file by file, component by component): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**

每节先中文、后英文（**EN**）。公式中的式号（式 7 等）指论文正文的编号。

Each section is in Chinese first, then English (**EN**). Equation numbers (Eq. 7 etc.) refer to the paper's main text.

## 目录 · Contents

1. [一分钟看懂 · In one minute](#1-一分钟看懂--in-one-minute)
2. [晶体怎么表示 · Representing a crystal](#2-晶体怎么表示--representing-a-crystal)
3. [扩散模型 · The diffusion model](#3-扩散模型--the-diffusion-model)
4. [把去噪写成 MDP · Denoising as an MDP](#4-把去噪写成-mdp--denoising-as-an-mdp)
5. [奖励加权 KL 与最终梯度 · Reward-weighted KL and the final gradient](#5-奖励加权-kl-与最终梯度--reward-weighted-kl-and-the-final-gradient)
6. [代码实际优化的损失 · The loss the code actually minimises](#6-代码实际优化的损失--the-loss-the-code-actually-minimises)
7. [奖励函数 · Rewards](#7-奖励函数--rewards)
8. [有效性筛查与 SUN · Validity screen and SUN](#8-有效性筛查与-sun--validity-screen-and-sun)
9. [多样性过滤与经验回放 · Diversity filter and experience replay](#9-多样性过滤与经验回放--diversity-filter-and-experience-replay)
10. [评价指标 · Metrics](#10-评价指标--metrics)
11. [论文结果图解 · The results in figures](#11-论文结果图解--the-results-in-figures)
12. [论文 ↔ 代码对照 · Paper ↔ code map](#12-论文--代码对照--paper--code-map)
13. [环境安装 · Environment setup](#13-环境安装--environment-setup)
14. [模型权重 · Checkpoints](#14-模型权重--checkpoints)
15. [跑 RL 实验 · RL experiments](#15-跑-rl-实验--rl-experiments)
16. [Rust 加速（本 fork 新增）· Rust acceleration (added in this fork)](#16-rust-加速本-fork-新增-rust-acceleration-added-in-this-fork)
17. [致谢、引用、联系与许可 · Acknowledgements, citation, contact, licence](#17-致谢引用联系与许可--acknowledgements-citation-contact-licence)

---

## 1. 一分钟看懂 · In one minute

MatInvent 是一套通用、高效的强化学习（RL）流程，用来微调扩散模型，让它定向生成具有目标性质的晶体。它能在单目标和多目标的逆向材料设计任务中稳健地优化，并兼容多种扩散模型架构和性质约束，有望在材料发现中广泛适用。

具体做法是把一个**预训练好的晶体扩散模型**（默认 MatterGen）当成 RL 智能体。每一轮：

1. 生成一批晶体；
2. 用机器学习势（MatterSim）弛豫，只留下有效、稳定、唯一、新颖（SUN）的结构；
3. 用任意“不需要梯度”的性质评估器（DFT / 机器学习势 / ML 预测 / 经验公式）打分；
4. 取高分样本，做“奖励加权的去噪微调 + 奖励加权的 KL 正则”，再配上经验回放和多样性过滤。

论文报告单目标任务约 60 轮（约 1,000 次性质评估）收敛。

**EN** · MatInvent is a general and efficient reinforcement-learning workflow that optimises diffusion models for goal-directed crystal generation. It enables robust optimisation for inverse design tasks with single or multiple target properties, is compatible with diverse diffusion-model architectures and property constraints, and could offer broad applicability in materials discovery. It treats a **pretrained crystal diffusion model** (MatterGen by default) as an RL agent. Each loop it (1) generates a batch of crystals, (2) relaxes them with an ML interatomic potential (MatterSim) and keeps only valid, stable, unique and novel (SUN) ones, (3) scores them with any gradient-free property evaluator (DFT / MLIP / ML predictor / empirical formula), and (4) fine-tunes on the top-scoring samples with a reward-weighted denoising loss plus a reward-weighted KL regulariser, helped by experience replay and a diversity filter. The paper reports convergence in about 60 loops (~1,000 property evaluations) for single-objective tasks.

```mermaid
flowchart TD
    A["扩散模型 agent<br/>diffusion model (MatterGen)"] -->|"生成 64 个 · generate 64"| B["有效性筛查<br/>validity screen (§8)"]
    B --> C["MatterSim 弛豫 + SUN<br/>relax + SUN filter (§8)"]
    C -->|"取 16 个 · keep 16"| D["奖励 · reward r (§7)"]
    D --> E["多样性过滤 · diversity filter (§9)"]
    E --> F["前 8 个 + 回放 10 个<br/>top 8 + 10 replayed (§9)"]
    F --> G["奖励加权微调<br/>reward-weighted fine-tuning (§6)"]
    G --> A
```

![Fig. 1](docs/figures/nmi2026_fig1.png)

*图源 / Source: Chen et al., Nat. Mach. Intell. 8, 1812 (2026), Fig. 1, [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), cropped.*

**图 1 怎么读。** (a) 整个闭环：扩散模型生成 m 个样本 → MLIP 弛豫 + 过滤（有效、SUN）→ n 个样本送去评估奖励 → 回放区与多样性过滤 → 策略梯度 + 奖励加权 KL 微调。(b)(c)(d) 都是“目标密度 18 g cm⁻³”任务上的消融：(b) 先弛豫再做 SUN 过滤，让 SUN 比例从约 35% 涨到约 60%；(c) 有回放时约 25 轮逼近目标，没有回放要约 60 轮；(d) 多样性过滤让组成多样性比例在 100 轮后仍保持约 87%，不加时掉到约 76%。

**EN · Reading Fig. 1.** (a) The closed loop: m generated samples → MLIP relaxation and filtering (valid, SUN) → n samples scored → replay buffer and diversity filter → policy gradient with reward-weighted KL. (b)–(d) are ablations on the 18 g cm⁻³ density task: (b) relax-then-SUN-filter raises the SUN ratio from roughly 35% to roughly 60%; (c) with replay the target is approached in about 25 loops versus about 60 without; (d) the diversity filter keeps the composition-diversity ratio near 87% after 100 loops versus about 76% without.

---

## 2. 晶体怎么表示 · Representing a crystal

含 $`N`$ 个原子的晶胞记为 $`\mathcal M=(A,F,L)`$：$`A\in\mathbb R^{h\times N}`$ 是原子类型的 one-hot 编码，$`L=[l_1,l_2,l_3]\in\mathbb R^{3\times3}`$ 是晶格矩阵（列为晶格矢量），$`F=L^{-1}X\in[0,1)^{3\times N}`$ 是分数坐标（$`X`$ 为笛卡尔坐标）。晶胞体积 $`V=\lvert\det L\rvert`$ 必须非零。无限晶体是晶胞沿晶格平移的全部像（论文式 1）：

```math
\big\{(a_i',f_i')\;\big|\;a_i'=a_i,\;\; f_i'=f_i+k,\;\; \forall k\in\mathbb Z^{3}\big\}
```

（**勘误：** 论文式 1 印作 $`f_i'=f_i+Lk\mathbf 1_N`$，把笛卡尔平移 $`Lk`$ 直接加在了分数坐标上。分数坐标下的晶格平移就是整数矢量 $`k`$ 本身，上式已据此改正；换成笛卡尔坐标才是 $`x_i'=x_i+Lk`$。）

**EN** · A unit cell with $`N`$ atoms is $`\mathcal M=(A,F,L)`$: one-hot atom types $`A\in\mathbb R^{h\times N}`$, the lattice matrix $`L=[l_1,l_2,l_3]`$ (lattice vectors as columns) and fractional coordinates $`F=L^{-1}X\in[0,1)^{3\times N}`$ ($`X`$ Cartesian). The volume $`V=\lvert\det L\rvert`$ must be non-zero. The infinite crystal is the set of all lattice translates of the cell (Eq. 1). **Erratum:** the paper prints $`f_i'=f_i+Lk\mathbf 1_N`$, adding the Cartesian translation $`Lk`$ to fractional coordinates. In fractional coordinates a lattice translation is the integer vector $`k`$ itself, as written above; in Cartesian coordinates it is $`x_i'=x_i+Lk`$.

---

## 3. 扩散模型 · The diffusion model

**论文的通用写法（式 2–5）。** 前向过程按方差表 $`\beta_1,\dots,\beta_T`$ 逐步加噪，反向过程由图神经网络学习：

```math
q(\mathcal M_{1:T}\mid\mathcal M_0)=\prod_{t=1}^{T}q(\mathcal M_t\mid\mathcal M_{t-1}),\qquad q(\mathcal M_t\mid\mathcal M_{t-1})=\mathcal N\big(\sqrt{1-\beta_t}\,\mathcal M_{t-1},\,\beta_t I\big)
```

```math
p_\theta(\mathcal M_{0:T})=p_T(\mathcal M_T)\prod_{t=1}^{T}p_\theta(\mathcal M_{t-1}\mid\mathcal M_t),\qquad p_\theta(\mathcal M_{t-1}\mid\mathcal M_t)=\mathcal N\big(\mu_\theta(\mathcal M_t,t),\,\sigma_t^2 I\big)
```

训练通过最大化对数似然的变分下界进行，等价于最小化下面的目标（式 5，$`\tilde\mu`$ 为前向过程的后验均值）：

```math
\mathcal L(\theta)=\mathbb E_{t\sim\mathcal U\{0,T\},\;\mathcal M_t\sim q(\mathcal M_t\mid\mathcal M_0)}\Big[\big\lVert\tilde\mu(\mathcal M_0,t)-\mu_\theta(\mathcal M_t,t)\big\rVert^2\Big].
```

**MatterGen 的具体做法**（默认模型；以下按 `mattergen` 1.0.3 源码和 `mattergen_base` 配置核对，连续时间 $`t\in(0,1]`$，$`n`$ 为原子数）。三个分量各用一种加噪方式：

* **晶格**：方差保持（VP）扩散，极限分布是一个体积随原子数增长的立方晶格，噪声矩阵做了对称化：

```math
\begin{gathered}
q(L_t\mid L_0)=\mathcal N\Big(\bar\alpha_t L_0+(1-\bar\alpha_t)\,\mu_n I,\;(1-\bar\alpha_t^{2})\,\sigma_n^{2}I\Big),\\
\bar\alpha_t=\exp\!\Big(-\tfrac14 t^{2}(\beta_{\max}-\beta_{\min})-\tfrac12 t\,\beta_{\min}\Big),\qquad
\mu_n=\Big(\frac{n}{\rho}\Big)^{1/3},\qquad \sigma_n^{2}=c\,n^{2/3}
\end{gathered}
```

* **分数坐标**：在三维环面上的“包裹正态”方差爆炸（VE）扩散，标准差按 $`n^{-1/3}`$ 缩放：

```math
F_t=\big(F_0+\sigma_t\,n^{-1/3}\,\varepsilon\big)\bmod 1,\qquad \sigma_t=\sigma_{\min}\Big(\frac{\sigma_{\max}}{\sigma_{\min}}\Big)^{t},\qquad \varepsilon\sim\mathcal N(0,I)
```

* **原子类型**：D3PM 离散扩散的吸收态（mask）版本，每个原子以一定概率变成 `[MASK]`：

```math
q(a_t\mid a_0)=\mathrm{Cat}\Big(\bar\gamma_t\,e_{a_0}+(1-\bar\gamma_t)\,e_{\texttt{[MASK]}}\Big),\qquad \bar\gamma_t=1-\frac{\lfloor 999\,t\rfloor+1}{1000}\approx 1-t
```

（D3PM 的 standard 调度，离散步 $`k`$ 上 $`\beta_k=1/(N-k)`$、$`N=1000`$，连乘后保留概率 $`\prod_{j<k}(1-\beta_j)=1-k/N`$ 是线性的，所以被 mask 的概率约等于 $`t`$。）

`mattergen_base` 的配置取 $`\beta_{\min}=0.1`$、$`\beta_{\max}=20`$、$`\rho\approx0.0577`$ 原子/Å³、$`c=0.25`$、$`\sigma_{\max}=5`$，$`\sigma_{\min}=0.01`$ 用类默认值。MatInvent 微调时调用的逐样本去噪损失（`models/mattergen/loss.py::SampleLoss`）是三项加权和：

```math
\begin{gathered}
\mathcal L^{\text{denoise}}_t(\mathcal M_0)=1.0\,\ell_A+1.0\,\ell_L+0.1\,\ell_F,\qquad
\ell_L=\overline{\big(\hat s^{L}_\theta+\varepsilon_L\big)^2},\\
\ell_F=\sum_{i=1}^{n}\overline{\big(\hat s^{F}_{\theta,i}-\sigma'_t\,\nabla_{f_i}\log p_{\text{WN}}(f_{t,i}\mid f_{0,i})\big)^2},\qquad
\ell_A=\sum_{i=1}^{n}\big(\mathcal L_{\text{vb},i}+0.01\,\mathcal L_{\text{CE},i}\big)
\end{gathered}
```

其中上划线表示对分量取平均；网络对晶格和坐标输出“标准差 × 得分”$`\hat s`$（对高斯而言目标就是 $`-\varepsilon`$），$`\sigma'_t=\sigma_t n^{-1/3}`$，$`p_{\text{WN}}`$ 是包裹正态密度；原子类型用 D3PM 的变分界加 0.01 倍交叉熵（hybrid loss）。$`\ell_A`$ 和 $`\ell_F`$ 对原子求和，随原子数增长；$`\ell_L`$ 是 9 个分量的平均，不随原子数增长。

**EN** · **The paper's generic form (Eqs. 2–5)** is shown above: a Gaussian forward chain with variance schedule $`\beta_1,\dots,\beta_T`$, a learned Gaussian reverse chain, and training by the variational bound, equivalent to regressing the posterior mean $`\tilde\mu`$ (Eq. 5). **What MatterGen actually does** (the default model; checked against the `mattergen` 1.0.3 source and the `mattergen_base` config, continuous time $`t\in(0,1]`$, $`n`$ atoms): the **lattice** follows a variance-preserving SDE whose limit is a cubic lattice with volume growing with $`n`$ (symmetrised noise); **fractional coordinates** follow a wrapped-normal variance-exploding SDE on the 3-torus with the standard deviation scaled by $`n^{-1/3}`$; **atom types** use absorbing-state (mask) D3PM with the "standard" schedule ($`\beta_k=1/(N-k)`$, $`N=1000`$), whose keep probability is linear, so the masking probability is about $`t`$. The `mattergen_base` config uses $`\beta_{\min}=0.1`$, $`\beta_{\max}=20`$, $`\rho\approx0.0577`$ atoms/Å³, $`c=0.25`$, $`\sigma_{\max}=5`$, and the class default $`\sigma_{\min}=0.01`$. The per-sample denoising loss MatInvent fine-tunes with (`SampleLoss`) weights atom types, lattice and coordinates 1.0 / 1.0 / 0.1. The network predicts "standard deviation × score" for lattice and coordinates (for a Gaussian the target is $`-\varepsilon`$), the coordinate target is the wrapped-normal score, bars denote means over components, and the atom-type term is D3PM's variational bound plus 0.01 × cross-entropy (the hybrid loss). $`\ell_A`$ and $`\ell_F`$ are summed over atoms and grow with their number; $`\ell_L`$ is a mean over 9 components and does not.

---

## 4. 把去噪写成 MDP · Denoising as an MDP

一般的 MDP 由 $`(\mathcal S,\mathcal A,\rho_0,P,R)`$ 描述，RL 要最大化轨迹上的累计奖励（式 6）。MatInvent 把 $`T`$ 步反向去噪改写成 $`T`$ 步 MDP（式 7）：

```math
s_t=\mathcal M_{T-t},\qquad a_t=\mathcal M_{T-t-1},\qquad \pi(a_t\mid s_t)=p_\theta(\mathcal M_{T-t-1}\mid\mathcal M_{T-t}),\qquad P(s_{t+1}\mid s_t,a_t)=\delta_{a_t},
```

```math
\rho_0(s_0)=\big(\mathcal N(0,I),\;\mathcal U(0,1)\big),\qquad
R(s_t,a_t)=\begin{cases}r(\mathcal M_0), & t=T-1\\ 0, & \text{otherwise.}\end{cases}
```

初始状态就是去噪的起点 $`\mathcal M_T`$：$`A_T`$ 和 $`L_T`$ 取自标准正态，$`F_T`$ 取自均匀分布。（这是论文的通用写法；MatterGen 的起点实际取自第 3 节各自的极限分布：晶格 $`\mathcal N(\mu_n I,\sigma_n^2 I)`$，坐标是方差很大的包裹正态、近似均匀，原子类型全为 `[MASK]`。）中间奖励都是 0，所以每条轨迹的累计奖励就是 $`r(\mathcal M_0)`$，优化策略等价于微调扩散模型，目标是（式 8）

```math
\mathcal J_{\text{RL}}(\theta)=\mathbb E_{p_\theta(\mathcal M_0)}\big[r(\mathcal M_0)\big],
```

其梯度（得分函数估计，式 9）为

```math
\nabla_\theta\mathcal J_{\text{RL}}=\mathbb E_{p_\theta(\mathcal M_{0:T})}\Big[r(\mathcal M_0)\sum_{t=1}^{T}\nabla_\theta\log p_\theta(\mathcal M_{t-1}\mid\mathcal M_t)\Big].
```

**EN** · An MDP is a tuple $`(\mathcal S,\mathcal A,\rho_0,P,R)`$ and RL maximises the expected cumulative reward along trajectories (Eq. 6). MatInvent recasts the $`T`$-step reverse denoising chain as a $`T`$-step MDP (Eq. 7): states are noisy crystals, actions are the next denoised crystal, the policy is the reverse kernel, transitions are deterministic ($`\delta_{a_t}`$), and the only non-zero reward is $`r(\mathcal M_0)`$ at the last step. The initial state is the start of denoising: $`A_T, L_T`$ from a standard normal, $`F_T`$ uniform (the paper's generic form; MatterGen actually starts from the §3 limit distributions: lattice $`\mathcal N(\mu_n I,\sigma_n^2 I)`$, a very wide, nearly uniform wrapped normal for coordinates, and all atom types `[MASK]`). So optimising the policy is fine-tuning the diffusion model, with objective $`\mathbb E[r(\mathcal M_0)]`$ (Eq. 8) and the score-function gradient of Eq. 9.

---

## 5. 奖励加权 KL 与最终梯度 · Reward-weighted KL and the final gradient

只按奖励微调，模型会“奖励过拟合”、离预训练模型太远，忘掉学到的化学常识。所以论文加了一个**奖励加权的 KL 正则**（式 10），$`\lambda`$ 是略大于最大奖励的常数：

```math
\mathbb E_{p_\theta(\mathcal M_{0:T})}\Big[\big(\lambda-r(\mathcal M_0)\big)\sum_{t=1}^{T}\mathrm{KL}\big(p_\theta(\mathcal M_{t-1}\mid\mathcal M_t)\,\big\|\,p_{\text{pre}}(\mathcal M_{t-1}\mid\mathcal M_t)\big)\Big]
```

权重 $`\lambda-r`$ 让高分样本可以离先验远一些、低分样本被拉回先验。论文给出的最终梯度是（式 11，$`\alpha,\beta`$ 分别是奖励项和 KL 项的权重；它是一个待最小化损失的梯度，参数沿其负方向更新）：

```math
\begin{aligned}
&-\alpha\,r(\mathcal M_0)\sum_{t=1}^{T}\nabla_\theta\log p_\theta(\mathcal M_{t-1}\mid\mathcal M_t)\\
&+\beta\,\big(\lambda-r(\mathcal M_0)\big)\sum_{t=1}^{T}\nabla_\theta\mathrm{KL}\big(p_\theta(\mathcal M_{t-1}\mid\mathcal M_t)\,\big\|\,p_{\text{pre}}(\mathcal M_{t-1}\mid\mathcal M_t)\big).
\end{aligned}
```

**EN** · Fine-tuning on rewards alone lets the model over-fit the reward and drift away from the pretrained model, forgetting its chemistry. The paper therefore adds a **reward-weighted KL** to the pretrained model (Eq. 10), with $`\lambda`$ slightly above the maximum reward: the weight $`\lambda-r`$ lets high-reward samples move away from the prior while pulling low-reward ones back. Eq. 11, which the paper calls the final gradient, combines both terms with weights $`\alpha,\beta`$; it is the gradient of a loss to be minimised, so parameters move against it.

---

## 6. 代码实际优化的损失 · The loss the code actually minimises

`pipeline/mat_invent.py::MatInvent.ft_step` 在每个噪声时间点 $`t`$ 上最小化

```math
\ell_t=\frac{1}{\lvert\mathcal D^{\text{ft}}\rvert}\sum_{b\in\mathcal D^{\text{ft}}}\Big[\alpha\,r_b\,\mathcal L^{\text{denoise}}_t\big(\mathcal M_0^{(b)}\big)+\beta\,(\lambda-r_b)\,D_t^{(b)}\Big],\qquad \alpha=1,\;\;\beta=0.025,\;\;\lambda=1.1,
```

```math
D_t^{(b)}=\overline{\big(\hat s^{L}_\theta-\hat s^{L}_{\text{pre}}\big)^2}+\frac{1}{n_b}\sum_{i=1}^{n_b}\overline{\big(\hat s^{F}_{\theta,i}-\hat s^{F}_{\text{pre},i}\big)^2}+\frac{1}{n_b}\sum_{i=1}^{n_b}\overline{\big(z_{\theta,i}-z_{\text{pre},i}\big)^2},
```

其中 $`\mathcal D^{\text{ft}}`$ 是第 9 节的微调集（本轮前 8 个 + 最多 10 个回放样本，至多 18 个，放进一个 batch），网络输入是把**最终生成的样本**重新加噪得到的 $`\tilde{\mathcal M}_t\sim q(\mathcal M_t\mid\mathcal M_0)`$，$`z`$ 是原子类型的 logits，先验 $`p_{\text{pre}}`$ 冻结不训练。时间点取 $`t_i`$ 从 1 均匀降到 $`1/1000`$，共 1000 个；每 50 个时间点做一次 Adam 更新，跑 3 个 epoch，即每轮 60 次参数更新（学习率 $`10^{-5}`$，每轮新建优化器）。

和式 9/11 相比有两处不同，值得知道：

1. **用 ELBO 代替轨迹对数似然。** 式 9 需要采样轨迹上每一步的 $`\log p_\theta(\mathcal M_{t-1}\mid\mathcal M_t)`$。代码不保存轨迹，而是对 $`\mathcal M_0`$ 重新加噪、最小化奖励加权的去噪损失，即最大化 $`r\cdot\mathrm{ELBO}(\mathcal M_0)`$ 的代理目标（奖励加权回归 / 过滤式行为克隆一类）。由于只用前 50% 的样本、不减基线（`baseline` 算了但没用），它更接近“对好样本做加权最大似然”。
2. **KL 用输出的均方差近似。** 把一步反向转移看成同方差高斯，KL 正比于均值差的平方，所以 $`D_t`$ 的晶格项和坐标项分别与对应的 KL 成正比，但比例因子被省略了：晶格项省略的是随 $`t`$ 变化的权重 $`\propto\beta_L(t)/(1-\bar\alpha_t^2)`$（$`\beta_L(t)=\beta_{\min}+t(\beta_{\max}-\beta_{\min})`$ 是第 3 节晶格 VP 扩散的噪声率，不是 KL 权重 $`\beta`$）；坐标项的 KL 对原子求和，代码却对原子取平均，省略的是与原子数 $`n_b`$ 成正比的因子；两项之间的相对权重也和真正的 KL 不同。原子类型是离散扩散，对 logits 取均方差只是 KL 的启发式替代。

**EN** · Per noise level, `MatInvent.ft_step` minimises $`\ell_t`$ above, averaged over the fine-tuning set $`\mathcal D^{\text{ft}}`$ of §9 (this loop's top 8 plus up to 10 replayed samples, at most 18, in one batch). The input $`\tilde{\mathcal M}_t\sim q(\mathcal M_t\mid\mathcal M_0)`$ re-noises the **final generated sample**, $`z`$ are atom-type logits, and the prior is frozen. The 1,000 noise levels $`t_i`$ run evenly from 1 down to $`1/1000`$; Adam steps every 50 levels for 3 epochs, i.e. 60 parameter updates per loop (lr $`10^{-5}`$, a fresh optimiser each loop). Two differences from Eqs. 9/11: (1) **ELBO instead of trajectory log-likelihood.** The code keeps no trajectories; it re-noises $`\mathcal M_0`$ and minimises a reward-weighted denoising loss, a surrogate for $`r\cdot\mathrm{ELBO}(\mathcal M_0)`$ (reward-weighted regression / filtered behaviour cloning). With only the top half of samples and no baseline (`baseline` is computed but unused), it behaves like weighted maximum likelihood on good samples. (2) **KL approximated by output MSE.** Treating one reverse step as equal-variance Gaussians, the KL is proportional to the squared mean difference, so the lattice and coordinate terms of $`D_t`$ are each proportional to that field's KL, up to dropped factors: a $`t`$-dependent weight $`\propto\beta_L(t)/(1-\bar\alpha_t^2)`$ for the lattice, where $`\beta_L(t)=\beta_{\min}+t(\beta_{\max}-\beta_{\min})`$ is §3's lattice VP-SDE rate, not the KL weight $`\beta`$, and for the coordinates a factor proportional to the atom count $`n_b`$, because the KL sums over atoms while the code averages; the relative weight of the two terms also differs from the true KL's. For the discrete atom types, MSE on logits is a heuristic stand-in.

---

## 7. 奖励函数 · Rewards

材料性质和奖励可以来自理论模拟、ML 预测或经验计算；任何成本可接受的性质评估器都能用，不需要梯度。本仓库提供 15 种以上的性质评估器和对应奖励，覆盖电子、磁性、力学、热学、介电、理化性质，以及可合成性和供应链风险。DFT 又贵又慢，所以另外提供 ML 预测模型用于快速测试。所有奖励配置都在 [`configs/reward`](configs/reward)。

**EN** · Material properties and rewards can come from theoretical simulations, ML predictions or empirical calculations; any cost-acceptable property estimator works, with no gradients needed. This codebase provides over 15 property evaluators and corresponding rewards, covering electronic, magnetic, mechanical, thermal, dielectric and physicochemical properties, as well as synthesizability and supply-chain risk. Because DFT is expensive and slow, ML prediction models are also provided for rapid testing. All reward configs live in [`configs/reward`](configs/reward).

**缩放与聚合（`rewards/reward.py`）。** 每个性质 $`y_k`$ 先按配置里的 `target` 线性缩放到 $`[0,1]`$（$`y_{\min},y_{\max}`$ 即配置的 `minv`、`maxv`）：

```math
\begin{aligned}
s_k&=\operatorname{clip}_{[0,1]}\!\left(\frac{y_k-y_{\min}}{y_{\max}-y_{\min}}\right) && (\texttt{ascending}),\\
s_k&=\operatorname{clip}_{[0,1]}\!\left(\frac{y_{\max}-y_k}{y_{\max}-y_{\min}}\right) && (\texttt{descending}),\\
s_k&=\operatorname{clip}_{[0,1]}\!\left(\frac{y_{\max}-\lvert y_k-y^{\star}\rvert}{y_{\max}-y_{\min}}\right) && (\text{target }y^{\star})
\end{aligned}
```

（target 模式下，`minv`–`maxv` 是偏差 $`\lvert y_k-y^{\star}\rvert`$ 的窗口：偏差 ≤ `minv` 得满分，≥ `maxv` 得 0。）再聚合成一个奖励；任何一个性质计算失败（NaN）的样本奖励记 0，并在本轮被剔除：

```math
r=\frac1K\sum_{k=1}^{K}s_k\ \ (\texttt{mean}),\qquad r=\min_k s_k\ \ (\texttt{min}),\qquad r=\sum_{k}w_k\,s_k\ \ (\texttt{weight}).
```

例：HHI 任务（`hhi.yaml`，descending，$`y_{\min}=750`$、$`y_{\max}=3250`$）的奖励是 $`r=\operatorname{clip}\big((3250-\mathrm{HHI})/2500\big)`$，配置里的 `reward_threshold: 0.8` 恰好对应论文的目标 HHI < 1,250（Burden 只统计 $`r>0.8`$ 的化学式，见第 10 节）。带隙任务（target 3.0 eV，$`y_{\min}=0`$、$`y_{\max}=2`$）是 $`r=\operatorname{clip}\big(1-\lvert E_g-3\rvert/2\big)`$。

**几个性质的定义（按代码）。**

```math
\begin{gathered}
\rho=\frac{\sum_i m_i}{V},\qquad
\mathrm{HHI}=\sum_{e}w_e\,\mathrm{HHI}^{\text{reserve}}_e,\qquad
\rho_{\text{mag}}=\frac{n\,\hat m/0.84}{V},\\
\mathrm{FoM}=E_g\cdot\varepsilon_{\text{total}},\qquad
E=\frac{9KG}{3K+G}
\end{gathered}
```

密度 $`\rho`$ 用 pymatgen；HHI 是 pymatgen `HHIModel` 按**储量**计、以元素质量分数 $`w_e`$ 加权；磁密度里的 $`\hat m`$ 是 ALIGNN 预测的每原子磁矩，0.84 是代码里的校正系数（单位 $`\mu_B\,\mathrm{\mathring A}^{-3}`$）；品质因数 FoM 是 ALIGNN 预测的带隙乘总介电常数（两者先截到非负）；杨氏模量 $`E`$ 由 ALIGNN 预测的体模量 $`K`$ 和剪切模量 $`G`$ 合成。

**仓库自带的 19 个奖励配置 · The 19 shipped reward configs**

| 配置 · Config | 性质 · Property | 计算器 · Calculator | 缩放 · Scaling（`minv`–`maxv`） |
|---|---|---|---|
| `hhi` | HHI（储量 · reserve） | `PyMatGen` | descending, 750–3250 |
| `price` | 元素价格 · elemental price | `PyMatGen` | descending, 50–500 |
| `log_abundance` | 地壳丰度（对数）· log crustal abundance | `PyMatGen` | ascending, 2–5 |
| `density` | 密度 · density | `PyMatGen` | target 18 g cm⁻³, 0–10 |
| `mcia` | 与 Si(100) 的最小共格面积 · MCIA on Si(100) | `PyMatGen`（`SubstrateAnalyzer`） | descending, 0–180 Å² |
| `band_gap` | 带隙 · band gap | `ALIGNN` | target 3.0 eV, 0–2 |
| `dft` | 带隙（DFT）· band gap (DFT) | `DFTCalc` | target 3.0 eV, 0–2 |
| `magnetic_density` | 磁密度 · magnetic density | `ALIGNN` | ascending, 0–0.25 |
| `bulk_modulus` | 体模量 · bulk modulus | `ALIGNN` | target 300 GPa, 0–250 |
| `shear_modulus` | 剪切模量 · shear modulus | `ALIGNN` | target 200 GPa, 0–160 |
| `young_modulus` | 杨氏模量 · Young's modulus | `ALIGNN` | ascending, 80–480 |
| `pugh_ratio` | Pugh 比 · Pugh ratio | `ALIGNN` | ascending, 1.5–10 |
| `dielectric` | 总介电常数 · total dielectric constant | `ALIGNN` | ascending, 35–120 |
| `formation_energy` | 形成能 · formation energy | `ALIGNN` | descending, −3.5 to −1.0 |
| `figure_of_merit` | 品质因数 FoM | `ALIGNN` | ascending, 10–250 |
| `fom_gap_dielectric` | FoM + 带隙 + 介电 · FoM + gap + dielectric | `ALIGNN` | weight 0.8 / 0.1 / 0.1 |
| `mag_den_hhi` | 磁密度 + HHI · magnetic density + HHI | `ALIGNN` + `PyMatGen` | min |
| `heat_capacity` | 比热 · heat capacity | `FairChem`（单独的 conda 环境 · separate conda env） | ascending, 0.25–2.0 |
| `syn_score` | 可合成性 · synthesizability | `SynScore` | ascending, 0.5–1.0 |

注意：论文里带隙和磁密度任务用的是 DFT；仓库里 `band_gap.yaml`、`magnetic_density.yaml` 和 `mag_den_hhi.yaml` 用 ALIGNN 做便宜的替身。`dft.yaml` 只是带隙任务的 DFT 版本（`DFTCalc`，通过 SSH/Slurm 提交 atomate2 任务），仓库没有自带磁密度的 DFT 配置。

**EN** · **Scaling and reduction (`rewards/reward.py`).** Each property is linearly scaled to $`[0,1]`$ according to its `target` (ascending, descending, or a target value $`y^\star`$, with $`y_{\min},y_{\max}`$ from `minv`/`maxv`; in target mode they are a window on the deviation $`\lvert y-y^\star\rvert`$: full score up to `minv`, zero from `maxv`), then reduced by `mean`, `min` or a weighted sum; a sample whose property calculation fails (NaN) gets reward 0 and is dropped that loop. Example: the HHI task's reward is $`\operatorname{clip}((3250-\mathrm{HHI})/2500)`$, so its `reward_threshold: 0.8` is exactly the paper's target HHI < 1,250 (Burden counts only formulae with $`r>0.8`$, §10); the band-gap task's is $`\operatorname{clip}(1-\lvert E_g-3\rvert/2)`$. **Property definitions, per the code:** density from pymatgen; HHI from pymatgen's `HHIModel`, reserve-based and weighted by element mass fraction $`w_e`$; magnetic density from ALIGNN's per-atom magnetisation $`\hat m`$ with the code's 0.84 correction factor (units $`\mu_B\,\mathrm{\mathring A}^{-3}`$); FoM is the ALIGNN band gap times the total dielectric constant (both clipped at zero); Young's modulus combines ALIGNN's bulk and shear moduli. The table lists all 19 shipped configs. Note that the paper ran the band-gap and magnetic-density tasks with DFT, whereas `band_gap.yaml`, `magnetic_density.yaml` and `mag_den_hhi.yaml` use ALIGNN as a cheap stand-in. `dft.yaml` is the DFT variant of the band-gap task only (`DFTCalc`, atomate2 jobs over SSH/Slurm); no DFT magnetic-density config is shipped.

---

## 8. 有效性筛查与 SUN · Validity screen and SUN

**有效性筛查**（`pipeline/filters/opt_filter.py::invalid_filter`，MatterGen 的 `structure_validity` + `is_smact_valid`，再加晶格长度上限）。一个结构有效，当且仅当

```math
\underbrace{\min_{i\neq j}d_{ij}\ \ge\ 0.5\ \mathrm{\mathring A}}_{\text{no overlapping atoms}}
\;\wedge\;
\underbrace{V=\lvert\det L\rvert\ \ge\ 0.1\ \mathrm{\mathring A}^3}_{\text{non-degenerate cell}}
\;\wedge\;
\underbrace{\mathrm{SMACT}(\mathcal M)}_{\text{chemically plausible}}
\;\wedge\;
\underbrace{\max_{k}\lVert l_k\rVert\ <\ 25\ \mathrm{\mathring A}}_{\text{lattice not too long}}
```

周期性最短距离按 pymatgen 的做法：先把晶格做 LLL 约化得到 $`\tilde L`$，把分数坐标换到约化基下并取模 1，再在 27 个相邻像里取最小：

```math
d_{ij}=\min_{k\in\{-1,0,1\}^{3}}\big\lVert\tilde L\,(\tilde f_j-\tilde f_i+k)\big\rVert,\qquad \tilde L=\mathrm{LLL}(L),\qquad \tilde f=\big(\tilde L^{-1}L\,f\big)\bmod 1 .
```

（原子与自己的像不比较，所以单原子晶胞总能通过距离检查。）SMACT 检查用约化后的计数 $`c_e`$（各元素原子数除以最大公约数）和 SMACT 3.1.0 的氧化态表 $`\mathcal Q_e`$、Pauling 电负性 $`\chi_e`$：

```math
\begin{aligned}
\mathrm{SMACT}(\mathcal M)\iff{}&\text{single element}\ \vee\ \text{all elements are metals}\\[4pt]
\vee\ {}&\exists\,(q_e)\in\prod_e\mathcal Q_e:\ \ \sum_e c_e\,q_e=0\ \ \wedge\ \ \forall\,e,e':\ q_e>0>q_{e'}\Rightarrow\chi_e<\chi_{e'}
\end{aligned}
```

即：单元素或全是金属时直接通过；否则要存在一组电中性的氧化态分配，并且每个阳离子的电负性都低于每个阴离子。这一步在每轮里跑两次：生成后跑一次（`invalid_filter`，四项全查）；弛豫后在 `OptFilter.relax_and_filter` 里对弛豫后的结构再查距离、体积和 SMACT 三项（SMACT 只看组成，弛豫不改变结果；弛豫后的晶格长度不再检查）。本 fork 用 Rust 重写了它，见第 16 节。

**SUN 过滤**（`OptFilter`，MatterGen 的 `MetricsEvaluator`，MatterSim 弛豫，参考集为带 MP2020 修正的 `reference_MP2020correction`）。弛豫前先剔除含参考集中缺失元素（或该元素参考能量全为 NaN）的结构（`OptFilter.pre_filter_ehull`）。记弛豫后的结构为 $`\mathcal M^{\text{rel}}`$，$`\simeq`$ 为 pymatgen `StructureMatcher` 判定的结构等价，$`\mathcal U_{<i}`$ 为排在 $`i`$ 之前、已被保留为代表的结构：

```math
\begin{aligned}
\mathrm{SUN}(\mathcal M_i)={}&\big[E_{\text{hull}}(\mathcal M_i^{\text{rel}})\le 0.1\ \text{eV/atom}\big]\\
\wedge\ {}&\big[\nexists\,j\in\mathcal U_{<i}:\ \mathcal M_j^{\text{rel}}\simeq\mathcal M_i^{\text{rel}}\big]\ \wedge\ \big[\nexists\,\mathcal M'\in\mathcal D_{\text{ref}}:\ \mathcal M_i^{\text{rel}}\simeq\mathcal M'\big]
\end{aligned}
```

依次是稳定（凸包上方能量 ≤ 0.1 eV/atom）、唯一（在同一约化化学式内贪心地比较，只和已保留的代表比）、新颖（不在参考集中）。有效 ∧ SUN 的结构里取前 16 个送去算奖励。

**EN** · **Validity screen** (`invalid_filter`: MatterGen's `structure_validity` and `is_smact_valid`, plus a lattice-length cap). A structure is valid iff its minimum periodic interatomic distance is ≥ 0.5 Å, its volume is ≥ 0.1 Å³, it passes SMACT, and its longest lattice vector is < 25 Å. Distances follow pymatgen: LLL-reduce the lattice, map fractional coordinates into the reduced basis modulo 1, and take the minimum over the 27 neighbouring images (a site is never compared with its own image, so single-site cells always pass the distance check). SMACT uses the reduced counts $`c_e`$, SMACT 3.1.0's oxidation-state table $`\mathcal Q_e`$ and Pauling electronegativities $`\chi_e`$: true for a single element or an all-metal composition, otherwise true iff some assignment of oxidation states is charge-neutral and every cation is less electronegative than every anion. The screen runs twice per loop: after generation (`invalid_filter`, all four checks) and again on the relaxed structures inside `OptFilter.relax_and_filter`, for distance, volume and SMACT (SMACT depends only on composition, which relaxation keeps; relaxed lattice lengths are not re-checked). This fork reimplements it in Rust (§16). **SUN filter** (`OptFilter`: MatterGen's `MetricsEvaluator`, MatterSim relaxation, the `reference_MP2020correction` reference set). Before relaxation, structures containing an element absent from the reference set (or with only NaN reference energies) are dropped (`OptFilter.pre_filter_ehull`). Then: stable ($`E_{\text{hull}}\le 0.1`$ eV/atom), unique (a greedy pass within each reduced formula, comparing only with representatives already kept, $`\mathcal U_{<i}`$) and novel (not `StructureMatcher`-equivalent to anything in the reference set). The first 16 valid SUN structures are scored.

---

## 9. 多样性过滤与经验回放 · Diversity filter and experience replay

**多样性过滤**（`memory/ltm.py::LongTimeMem.div_filter`）。记 $`\mathrm{Occ}`$ 为该约化化学式在长期记忆里出现的次数（**含本轮自己**，因为先写入记忆再过滤），$`\mathrm{Tol}=3`$、$`\mathrm{Buff}=6`$：

```math
\tilde r=\begin{cases}
r, & \mathrm{Occ}\le\mathrm{Tol}\\[4pt]
r\cdot\dfrac{\mathrm{Buff}-\mathrm{Occ}}{\mathrm{Buff}-\mathrm{Tol}}, & \mathrm{Tol}<\mathrm{Occ}<\mathrm{Buff}\\[8pt]
0\ \ \text{(and purged from the replay buffer)}, & \mathrm{Occ}\ge\mathrm{Buff}
\end{cases}
```

即 Occ = 4 时奖励乘以 2/3、Occ = 5 时乘以 1/3、Occ ≥ 6 时归零并从回放区清除。**勘误：** 论文式 12 把中间一档的系数印成了 $`(\mathrm{Occ}-\mathrm{Tol})/(\mathrm{Buff}-\mathrm{Tol})`$，它会随重复次数**增大**，还会在 Tol 处从 $`r`$ 跳到 $`r/3`$；代码的 $`(\mathrm{Buff}-\mathrm{Occ})/(\mathrm{Buff}-\mathrm{Tol})`$ 才是“越重复越罚”的单调形式。另有两处代码与论文文字不同：论文的 Occ 是“此前出现次数”，代码先写入记忆再计数，含本轮自己（同一批里的重复也互相计入），所以比论文早一次开始打折；论文说凡被惩罚的结构都从回放区清除，代码只清除 Occ ≥ Buff、奖励被清零的那些。

**经验回放**（`memory/replay_buffer.py`）。回放区 $`\mathcal B`$ 最多存 100 个结构，每个化学式只留奖励最高的一个，奖励 ≤ 0.1 的不留。记本轮被多样性过滤清零的化学式集合为 $`\mathcal P_k`$，$`B=16`$：

```math
\mathcal D^{\text{ft}}_k=\operatorname{Top}_{8}\big(\{(\mathcal M^{(b)},\tilde r_b)\}_{b=1}^{B}\big)\ \cup\ \operatorname{Sample}_{10}\big(\mathcal B_k\setminus\mathcal P_k\big),
```

```math
\mathcal B_{k+1}=\Big\{\,x\in\operatorname{Top}_{100}\Big(\operatorname{Dedup}_{\text{formula}}\big((\mathcal B_k\setminus\mathcal P_k)\cup\operatorname{Top}_{8}\big)\Big)\ :\ r(x)>0.1\Big\}.
```

前 8 个是 $`\lfloor 0.5\,B\rfloor`$（`topk_ratio: 0.5`）；回放区不足 10 个时全取。微调集 $`\mathcal D^{\text{ft}}_k`$ 放进**一个** batch 送进第 6 节的损失。

**EN** · **Diversity filter** (`LongTimeMem.div_filter`). With Occ the number of times the reduced formula appears in the long-term memory (**including the current batch**, which is written to memory before filtering), Tol = 3 and Buff = 6: rewards are unchanged for Occ ≤ 3, multiplied by 2/3 at Occ = 4 and 1/3 at Occ = 5, and zeroed (and purged from the replay buffer) for Occ ≥ 6. **Erratum:** Eq. 12 in the paper prints the middle factor as $`(\mathrm{Occ}-\mathrm{Tol})/(\mathrm{Buff}-\mathrm{Tol})`$, which *grows* with repeats and jumps from $`r`$ to $`r/3`$ at Tol; the code's $`(\mathrm{Buff}-\mathrm{Occ})/(\mathrm{Buff}-\mathrm{Tol})`$ is the monotone "more repeats, more penalty" form. Two further differences from the paper's wording: the paper's Occ counts previous occurrences, whereas the code counts after adding the current batch (duplicates within a batch count each other), so penalties start one occurrence earlier; and the paper purges every penalised structure from the replay buffer, whereas the code purges only those zeroed at Occ ≥ Buff. **Experience replay** (`ReplayBuffer`): at most 100 structures, one (the best) per formula, none with reward ≤ 0.1. Each loop the fine-tuning set is the top 8 of the 16 scored samples ($`\lfloor 0.5B\rfloor`$) plus 10 random samples from the buffer after purging the formulae zeroed this loop (all of it if fewer than 10), in a single batch; afterwards the top 8 are merged in, deduplicated by formula, truncated to 100 and cut at reward 0.1.

---

## 10. 评价指标 · Metrics

```math
\begin{gathered}
\mathrm{SUN\ ratio}=\frac{N_{\text{SUN}}}{N_{\text{generated}}},\qquad
\mathrm{Diversity\ ratio}=\frac{N_{\text{unique formulae}}}{N_{\text{eval}}},\\
\mathrm{Burden}=\frac{N_{\text{eval}}}{\big\lvert\{\text{formula}:\ \max r>r_{\text{thr}}\}\big\rvert}
\end{gathered}
```

SUN 比例是生成样本中 SUN 的比例（`scripts/gen_eval.sh` 用 MatterGen 的评估流程算）。Burden（`LongTimeMem.calc_metrics`）是平均每找到一个“合格”化学式要评估多少次：$`N_{\text{eval}}`$ 是长期记忆里成功评估的样本数，分母是奖励超过配置里 `reward_threshold` 的不同化学式数，合格化学式满 100 个之后才开始报告。多样性比例是不同化学式数除以评估数，只在 $`N_{\text{eval}}\le 3000`$ 时报告。

**EN** · The SUN ratio is the fraction of generated samples that are SUN (computed with MatterGen's evaluation in `scripts/gen_eval.sh`). Burden (`LongTimeMem.calc_metrics`) is how many evaluations it takes, on average, to find one qualifying formula: successful evaluations in the long-term memory divided by the number of distinct formulae whose reward exceeds the config's `reward_threshold`, reported once there are at least 100 of them. The diversity ratio is distinct formulae over evaluations, reported while $`N_{\text{eval}}\le 3000`$.

---

## 11. 论文结果图解 · The results in figures

### 图 2：八个单目标任务 · Fig. 2: eight single-objective tasks

![Fig. 2](docs/figures/nmi2026_fig2.png)

*图源 / Source: Chen et al. (2026), Fig. 2, CC BY 4.0, cropped.*

八个任务覆盖四类评估器：DFT（带隙 3.0 eV、磁密度 > 0.2 Å⁻³）、MLIP（比热 > 1.5 J g⁻¹ K⁻¹、与 Si(100) 的最小共格面积 MCIA < 80 Å²）、ML 预测（体模量 300 GPa、总介电常数 > 80、可合成性 > 0.9）以及 pymatgen 直接计算的 HHI < 1,250。上横轴是累计性质评估次数（每轮 16 次）。大多数任务 60 轮内平均值到达目标；右侧是代表性 SUN 结构。

**EN** · The eight tasks span four evaluator types: DFT (band gap 3.0 eV, magnetic density > 0.2 Å⁻³), MLIP (heat capacity > 1.5 J g⁻¹ K⁻¹, minimal co-incident area with Si(100) < 80 Å²), ML predictors (bulk modulus 300 GPa, total dielectric constant > 80, synthesizability > 0.9) and the HHI score < 1,250 computed directly by pymatgen. The top axis is the cumulative property budget (16 evaluations per loop). Most tasks reach the target mean within 60 loops; example SUN structures are on the right.

### 图 3：与条件生成对比 · Fig. 3: versus conditional generation

![Fig. 3](docs/figures/nmi2026_fig3.png)

*图源 / Source: Chen et al. (2026), Fig. 3, CC BY 4.0, cropped.*

在“带隙 3.0 eV”和“磁密度 > 0.2 Å⁻³”两个任务上，MatInvent 100 轮只用 1,600 次 DFT，SUN 比例约为 MatterGen 条件生成的两倍；250 次 DFT 预算内找到的合格 SUN 结构：磁性 27 vs 23，带隙（3.0 ± 0.1 eV）43 vs 11。

**EN** · On the band-gap (3.0 eV) and magnetic-density (> 0.2 Å⁻³) tasks, MatInvent uses 1,600 DFT calls for 100 loops, roughly doubles the SUN ratio of MatterGen's conditional generation, and within a 250-call DFT budget finds 27 vs 23 qualifying SUN magnets and 43 vs 11 SUN structures with band gaps of 3.0 ± 0.1 eV.

### 图 4：低供应链风险永磁体 · Fig. 4: low-supply-chain-risk magnets

![Fig. 4](docs/figures/nmi2026_fig4.png)

*图源 / Source: Chen et al. (2026), Fig. 4, CC BY 4.0, cropped.*

双目标：磁密度 > 0.2 Å⁻³ 且 HHI < 1,500，奖励取两个缩放后性质的**最小值**（$`r=\min(s_{\text{mag}},s_{\text{HHI}})`$，`configs/reward/mag_den_hhi.yaml` 的 `reduce: min`）。论文中 120 轮共 1,920 次 DFT 性质计算，而 MatterGen 条件生成需要约 16 万条标签；SUN 比例 28.7% vs 9.3%。仓库自带的配置用 ALIGNN 预测磁密度，要复现论文的 DFT 版需把该性质的计算器换成 `DFTCalc`。另外，该配置的 `reward_threshold: 0.8` 在 HHI 窗口 750–3250 下对应 HHI < 1,250（磁密度对应 > 0.2），所以 Burden 按 1,250 而不是论文的 1,500 计数。

**EN** · Two objectives: magnetic density > 0.2 Å⁻³ and HHI < 1,500, with the reward being the **minimum** of the two scaled properties ($`r=\min(s_{\text{mag}},s_{\text{HHI}})`$, `reduce: min` in `mag_den_hhi.yaml`). In the paper, 1,920 DFT property calculations over 120 loops versus about 160,000 labels for MatterGen's conditional model; SUN ratio 28.7% vs 9.3%. The shipped config predicts magnetic density with ALIGNN; reproducing the paper's DFT run means swapping that property's calculator for `DFTCalc`. Also, the config's `reward_threshold: 0.8` with the 750–3250 HHI window corresponds to HHI < 1,250 (and magnetic density > 0.2), so Burden counts against 1,250 rather than the paper's 1,500.

### 图 5：高 κ 介电材料 · Fig. 5: high-κ dielectrics

![Fig. 5](docs/figures/nmi2026_fig5.png)

*图源 / Source: Chen et al. (2026), Fig. 5, CC BY 4.0, cropped.*

带隙与介电常数天然此消彼长。目标是 $`E_g>3.0`$ eV、$`\varepsilon_{\text{total}}>30`$、品质因数 $`\mathrm{FoM}=E_g\cdot\varepsilon_{\text{total}}>210`$（t‑HfO₂ 约为 210）。训练时三个性质都由 ALIGNN 预测，最后挑 200 个用 DFT 复核。仓库给了两种奖励写法：`figure_of_merit.yaml`（只优化 FoM）和 `fom_gap_dielectric.yaml`（$`r=0.8\,s_{\text{FoM}}+0.1\,s_{E_g}+0.1\,s_{\varepsilon}`$）。正文的三目标表述与后者吻合，但正文没写明图 5 用的是哪一个（细节在补充材料 F.4）。(b) 的帕累托前沿随迭代外推。

**EN** · Band gap and dielectric constant are anti-correlated. Targets: $`E_g>3.0`$ eV, $`\varepsilon_{\text{total}}>30`$ and $`\mathrm{FoM}=E_g\cdot\varepsilon_{\text{total}}>210`$ (t‑HfO₂ is about 210). All three properties are ALIGNN predictions during training, and 200 final structures are checked with DFT. The repo ships two reward variants: `figure_of_merit.yaml` (FoM only) and `fom_gap_dielectric.yaml` ($`r=0.8\,s_{\text{FoM}}+0.1\,s_{E_g}+0.1\,s_{\varepsilon}`$). The three-objective wording in the main text matches the latter, but the main text does not say which one produced Fig. 5 (details are in Supplementary F.4). Panel (b) shows the Pareto front moving outward over iterations.

---

## 12. 论文 ↔ 代码对照 · Paper ↔ code map

| 论文概念 · Paper concept | 代码位置 · Code | 默认值 · Default |
|---|---|---|
| RL 主循环 · RL loop | `pipeline/mat_invent.py::MatInvent.run_rl / rl_step` | `rl_epoch: 120` |
| 智能体 / 先验 · agent / prior | `MatInvent.load_model`（两份相同的预训练权重，先验冻结 · two copies of one checkpoint, prior frozen） | `model: mattergen` → `mattergen_base` |
| 每轮生成 m 个 · m samples per loop | `ModelSuite.get_sampler().generate` | m = 4 × 16 = 64（MatterGen） |
| 有效性筛查 · validity screen (§8) | `pipeline/filters/opt_filter.py::invalid_filter` | 0.5 Å, 0.1 Å³, SMACT, 25 Å |
| 弛豫 + SUN · relaxation + SUN (§8) | `OptFilter` | MatterSim, $`E_{\text{hull}}\le 0.1`$ eV/atom |
| 送评估 n 个 · n samples scored | `sample_cfg.max_num` | n = `eval_size` = 16 |
| 奖励 r · reward r (§7) | `rewards/reward.py::Reward.scoring` | `reward: hhi` |
| 多样性过滤 · diversity filter, Eq. 12 (§9) | `memory/ltm.py::LongTimeMem.div_filter` | Tol 3, Buff 6 |
| 经验回放 · replay (§9) | `memory/replay_buffer.py::ReplayBuffer` | 100 / 10 / 0.1 |
| 式 11 的损失 · Eq. 11 loss (§6) | `MatInvent.ft_step` + `models/mattergen/pl_module.py` | α = 1, β = 0.025, λ = 1.1 |
| 微调超参 · fine-tuning | `finetune_cfg` | 3 epochs × 1000 timesteps, `accum_steps: 50`, lr 1e-5 |

更多（仓库结构、一次迭代的完整数据流、每个组件、审稿人视角的 9 条发现）见 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**。

More (repository layout, one iteration end to end, every component, nine findings from a careful read) in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## 13. 环境安装 · Environment setup

**系统要求。** 需要一台带 GPU（支持 CUDA ≥ 11）、内存足够（> 2 GB）的普通 Linux 机器。如果你的 GPU 不支持 CUDA ≥ 11，需要修改 [env.yml](env.yml) 里 PyTorch 和 CUDA 的版本。提供两种安装方法，按喜好任选；通常方法 1（约 2 分钟）比方法 2（> 10 分钟）快得多。

**EN · System requirements.** A standard Linux computer with a GPU (CUDA ≥ 11) and enough RAM (> 2 GB). To run on a GPU that does not support CUDA ≥ 11, modify the PyTorch and CUDA versions in [env.yml](env.yml). Two setup methods are provided; pick either. Method 1 (~2 min) is typically much faster than method 2 (> 10 min).

---

**方法 1（uv）· Method 1 (uv)**

[uv](https://docs.astral.sh/uv/) 是一个很快的 Python 包与项目管理器，用它可以快速装好环境。

A quick way to set up the environment is [uv](https://docs.astral.sh/uv/), a fast Python package and project manager.

1. 运行脚本 [uv_install.sh](scripts/uv_install.sh)，创建 uv 环境并把依赖装进 `.venv` 目录 · Run [uv_install.sh](scripts/uv_install.sh) to create a uv environment and install the dependencies into the `.venv` folder:
   ```bash
   bash scripts/uv_install.sh
   ```
2. 激活环境 · Activate it with `source .venv/bin/activate`.

---

**方法 2（conda/mamba）· Method 2 (conda/mamba)**

1. 用 `conda` 在 NVIDIA GPU 机器上安装依赖、配置环境。推荐用 [Miniconda 安装器](https://www.anaconda.com/docs/getting-started/miniconda/install)。也可以用 `conda install mamba -n base -c conda-forge` 把 [`mamba`](https://mamba.readthedocs.io/en/latest/) 装进 base 环境，它是 `conda` 更快的直接替代品。\
   Use `conda` to install the dependencies on an NVIDIA GPU machine. We recommend the [Miniconda installer](https://www.anaconda.com/docs/getting-started/miniconda/install). You can also install [`mamba`](https://mamba.readthedocs.io/en/latest/) into the conda base environment with `conda install mamba -n base -c conda-forge`; `mamba` is a faster, drop-in replacement for `conda`.
2. 创建 conda 环境并安装依赖 · Create the conda environment and install the dependencies:
    ```bash
    conda env create -f env.yml
    # 或者用 mamba 更快 · OR use mamba to create the env faster
    # mamba env create -f env.yml
    ```
    激活环境 · Activate it with `conda activate matinvent`.

---

**其他配置 · Additional configuration**

- 默认用 [Weights & Biases（wandb）](https://wandb.ai/) 记录 RL 结果，可以在线实时看 RL 曲线。要用 `wandb`，请在跑 RL 实验前先[登录](https://wandb.ai/quickstart?product=models)你的账号；不想用的话，把[运行脚本](scripts/run_rl.sh)里的 `logger` 参数改成 `logger=csv`。\
  We use [Weights & Biases (wandb)](https://wandb.ai/) by default to record RL results and visualise RL curves online in real time. To use it, [log in](https://wandb.ai/quickstart?product=models) to your account before running RL experiments; otherwise set the `logger` parameter in the [run script](scripts/run_rl.sh) to `logger=csv`.
- 如果要用 [FairChem](https://github.com/facebookresearch/fairchem) 和预训练机器学习势 [eSEN-30M-OAM](https://huggingface.co/facebook/OMAT24) 计算比热作为 RL 奖励，请按这份[教程](rewards/calculators/fairchem/README.md)安装额外的 conda 环境。\
  To compute specific heat capacities for RL rewards with [FairChem](https://github.com/facebookresearch/fairchem) and the pretrained ML potential [eSEN-30M-OAM](https://huggingface.co/facebook/OMAT24), follow this [tutorial](rewards/calculators/fairchem/README.md) to install the additional conda environment.
- **可选：Rust 加速 · Optional: Rust acceleration** — 见第 16 节 · see §16.

---

## 14. 模型权重 · Checkpoints

预训练扩散模型和性质预测模型的权重在 [Hugging Face](https://huggingface.co/jwchen25/MatInvent)。

Checkpoint files for the pretrained diffusion models and the property prediction models are on [Hugging Face](https://huggingface.co/jwchen25/MatInvent).

---

## 15. 跑 RL 实验 · RL experiments

用下面的命令或 [run_rl.sh](scripts/run_rl.sh) 脚本跑单目标或多目标的 RL 实验。

Use the commands below or the [run_rl.sh](scripts/run_rl.sh) script to run RL experiments for single- or multi-property optimisation.

```bash
# 方式 1 · option 1
python -u main.py \
    expname=test \
    pipeline=mat_invent \
    model=mattergen \
    reward=hhi \
    logger=wandb
```
```bash
# 方式 2 · option 2
bash scripts/run_rl.sh
```

请按自己的任务修改参数：`expname` 是这次 RL 实验的名字；`model` 选 RL 用的[扩散模型](configs/model)；`reward` 选 RL 奖励对应的[目标性质](configs/reward)（第 7 节的表）。输入参数用 [hydra](https://github.com/facebookresearch/hydra) 管理。

Modify the parameters for your own task: `expname` names the RL experiment, `model` selects the [diffusion model](configs/model) used in RL, and `reward` selects the [target property](configs/reward) for the RL reward (table in §7). Input parameters are managed with [hydra](https://github.com/facebookresearch/hydra).

[gen_eval.sh](scripts/gen_eval.sh) 用无条件或 RL 微调过的 [MatterGen](https://github.com/microsoft/mattergen) 模型批量生成晶体，并评估生成质量（如 SUN 比例）。运行前请先修改 [scripts/gen_eval.sh](scripts/gen_eval.sh) 里的环境变量。

[gen_eval.sh](scripts/gen_eval.sh) generates a large number of crystal structures with unconditional or RL-fine-tuned [MatterGen](https://github.com/microsoft/mattergen) models and evaluates the generation quality (such as the SUN ratio). Modify the environment variables in [scripts/gen_eval.sh](scripts/gen_eval.sh) before running it.

```bash
bash scripts/gen_eval.sh
```

---

## 16. Rust 加速（本 fork 新增）· Rust acceleration (added in this fork)

[`matinvent-rs/`](matinvent-rs) 用 Rust 重写了第 8 节的有效性筛查（SMACT 判定、pymatgen 的 LLL 约化与 27 像最短距离、体积和晶格长度检查），用 Rayon 多线程并行，替代上游每轮开的四个 `multiprocessing.Pool`。装上之后 `invalid_filter` 和 `OptFilter` 自动使用；设 `MATINVENT_RS=0` 即可切回原来的 Python 实现。

```bash
# 需要 Rust 工具链（如用 rustup 装的 cargo）· needs a Rust toolchain (e.g. cargo via rustup)
# uv 环境（uv 建的 .venv 里没有 pip）· uv env (the uv-built .venv has no pip)
uv pip install maturin
cd matinvent-rs && maturin develop --release --uv && cd ..
# conda 环境 · conda env:  pip install maturin && cd matinvent-rs && maturin develop --release
```

**结果一致。** 在 x86-64 + OpenBLAS 上（NumPy 1.26 与 2.1，以及六类 OpenBLAS 内核实测），LLL 基和距离矩阵与 pymatgen **逐位相同**，判定结果和异常类型完全一致。其他平台（例如 macOS arm64）只承诺容差：距离误差 ≤ 1e-10 Å，判定相同（距阈值 1e-9 以内的平局除外）。做法与测试见 [matinvent-rs/README.md](matinvent-rs/README.md) 和 [ARCHITECTURE §9](docs/ARCHITECTURE.md#9-性能剖析与-rust-加速--profiling-and-rust-acceleration)。

**快多少**（4 核云端沙箱、不是 GPU 节点，单位毫秒，NumPy 1.26 / 2.1；Rust 一列只计 `invalid_filter_mask_from_structures`，流水线分派时还会对每个结构调用一次 `matinvent_rs.supports()`，约再加 10–20%，未计入）：

| 批次 · Batch | n | 上游（进程池）· upstream (pools) | Rust，4 线程 · 4 threads | 加速 · Speed-up |
|---|---:|---:|---:|---:|
| MatterGen 风格 · realistic | 64 | 65.3 / 64.0 | 3.07 / 2.01 | 21× / 32× |
| MatterGen 风格 · realistic | 10,000 | 4,604 / 3,775 | 298 / 268 | 15× / 14× |
| 多价态多元素 · hard_smact | 64 | 812 / 779 | 4.03 / 1.96 | 202× / 397× |
| 多价态多元素 · hard_smact | 10,000 | 101,886 / 99,065 | 389 / 360 | 262× / 275× |

**老实话。** 一轮 RL 的墙钟时间由 GPU 采样、微调和性质评估主导，阿姆达尔定律不吃 Rust 这一套：默认配置下每轮只省几十到几百毫秒。离线筛查成千上万个结构、尤其是多价态元素多的批次，才省得明显（10,000 个 hard_smact：约 100 秒 → 0.4 秒）。

**EN** · [`matinvent-rs/`](matinvent-rs) reimplements the §8 validity screen in Rust (SMACT, pymatgen's LLL reduction and 27-image minimum distances, the volume and lattice-length checks) with Rayon threads, replacing the four `multiprocessing.Pool`s upstream opens per loop. Once installed, `invalid_filter` and `OptFilter` use it automatically; `MATINVENT_RS=0` switches back to the original Python. **Same results:** on x86-64 with OpenBLAS (measured with NumPy 1.26 and 2.1 and six OpenBLAS kernel families) the LLL bases and distance matrices are **bitwise identical** to pymatgen's and the verdicts and exception classes exactly the same; elsewhere (e.g. macOS arm64) only tolerances are promised: distances within 1e-10 Å and the same verdicts except ties within 1e-9 of a threshold. Details and tests: [matinvent-rs/README.md](matinvent-rs/README.md) and [ARCHITECTURE §9](docs/ARCHITECTURE.md#9-性能剖析与-rust-加速--profiling-and-rust-acceleration). **Speed** (4-core cloud sandbox, not a GPU node; ms, NumPy 1.26 / 2.1): table above; the Rust column times `invalid_filter_mask_from_structures` only, and the pipeline's dispatch also calls `matinvent_rs.supports()` on every structure, adding roughly 10–20%. Building needs a Rust toolchain. **Honestly,** an RL loop's wall-clock is dominated by GPU sampling, fine-tuning and property evaluation, and Rust does not repeal Amdahl's law: the default loop saves tens to hundreds of milliseconds. The gains matter for offline screens of thousands of structures, especially multivalent-heavy ones (10,000 hard_smact structures: about 100 s → 0.4 s).

**本 fork 的其他改动 · Other changes in this fork:** `memory/ltm.py` 的 `div_filter` 改为只数一次、`save` 缓存已序列化的 CIF（结果逐项相同，有测试）；新增 `tests/` 与 CI。· `memory/ltm.py`'s `div_filter` counts occurrences once and `save` caches serialised CIFs (identical results, tested); `tests/` and CI added.

---

## 17. 致谢、引用、联系与许可 · Acknowledgements, citation, contact, licence

**致谢 · Acknowledgements.** 这项工作得到 NCCR Catalysis（资助号 225147）的支持，它是瑞士国家科学基金会资助的国家能力研究中心。

This work was supported as part of NCCR Catalysis (grant number 225147), a National Centre of Competence in Research funded by the Swiss National Science Foundation.

**引用 · Citation.** 如果这项工作对你有用，请引用 · If you find this work useful, please consider citing it:

```bibtex
@article{matinvent,
  title={Accelerating inverse materials design using generative diffusion models with reinforcement learning},
  author={Chen, Junwu and Guo, Jeff and Fako, Edvin and Schwaller, Philippe},
  journal={Nature Machine Intelligence},
  year={2026},
  volume={8},
  pages={1812--1822},
  doi={10.1038/s42256-026-01334-5},
  publisher={Nature Publishing Group UK, London}
}
```

**联系 · Contact.** 关于 MatInvent 方法本身，请联系上游作者 · For questions about MatInvent itself, contact the upstream author: Junwu Chen, jwchen25@gmail.com。关于本 fork 的讲解文档和 Rust 加速，请在本仓库开 issue · For this fork's docs and Rust kernels, please open an issue here.

**许可 · Licence.** 代码沿用上游的 [MIT 许可](LICENSE)（© 2025 Junwu Chen, LIAC, EPFL）。图 1–5 取自 Nature Machine Intelligence 正式版论文（© The Author(s) 2026），以 [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) 开放获取发表；改动：从出版 PDF 裁切、缩放到 1700 px 宽并转为 256 色 PNG，原图注未复制，图下说明为本 fork 撰写。arXiv 预印本采用非独占分发许可，因此没有从预印本取图。

Code is under upstream's [MIT licence](LICENSE) (© 2025 Junwu Chen, LIAC, EPFL). Figures 1–5 are reproduced from the Nature Machine Intelligence article (© The Author(s) 2026), published open access under [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/); changes: cropped from the published PDF, resized to 1700 px width and converted to 256-colour PNG; the original captions are not reproduced and the text under each figure is this fork's. The arXiv preprint is under a non-exclusive distribution licence, so no figures were taken from it.
