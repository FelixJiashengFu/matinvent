# MatInvent 架构详解 · MatInvent Architecture, Explained

> 中英对照。每节先中文、后英文（**EN**）。
> Bilingual: each section is in Chinese first, then English (**EN**).

**论文 / Paper.** J. Chen, J. Guo, E. Fako, P. Schwaller. *Accelerating inverse materials design using generative diffusion models with reinforcement learning.* **Nature Machine Intelligence** 8, 1812–1822 (2026). <https://doi.org/10.1038/s42256-026-01334-5> · 预印本 / preprint: [arXiv:2511.03112](https://arxiv.org/abs/2511.03112)

**代码 / Code.** 上游 upstream: <https://github.com/schwallergroup/matinvent> (MIT). 本 fork / this fork: <https://github.com/FelixJiashengFu/matinvent>.

**图片许可 / Figure licence.** 本文的图 1–5 取自上述 Nature Machine Intelligence 正式版，该文以 [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) 开放获取发表。**改动：** 从出版 PDF 页面裁切出图片区域、缩放到 1700 px 宽并转为 256 色 PNG；原图注未随图复制，下方中文/英文说明为本文作者撰写。arXiv 预印本采用 arXiv 非独占分发许可，因此**没有**从预印本取图。© The Author(s) 2026.
Figures 1–5 are reproduced from the Nature Machine Intelligence article above, published open access under [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/). **Changes made:** cropped from the published PDF pages, resized to 1700 px width and converted to 256-colour PNG; the original captions are not reproduced, the explanatory text below is ours. The arXiv preprint is under arXiv's non-exclusive distribution licence, so no figures were taken from it. © The Author(s) 2026.

---

## 目录 · Contents

1. [一句话 · In one sentence](#1-一句话--in-one-sentence)
2. [论文一页纸 · The paper on one page](#2-论文一页纸--the-paper-on-one-page)
3. [论文 ↔ 代码对照 · Paper ↔ code map](#3-论文--代码对照--paper--code-map)
4. [仓库结构 · Repository layout](#4-仓库结构--repository-layout)
5. [一次 RL 迭代的完整数据流 · One RL iteration, end to end](#5-一次-rl-迭代的完整数据流--one-rl-iteration-end-to-end)
6. [损失函数：论文写的 vs 代码做的 · The loss: paper vs implementation](#6-损失函数论文写的-vs-代码做的--the-loss-paper-vs-implementation)
7. [组件详解 · Components](#7-组件详解--components)
8. [审稿人视角的发现 · Findings from a careful read](#8-审稿人视角的发现--findings-from-a-careful-read)
9. [性能剖析与 Rust 加速 · Profiling and Rust acceleration](#9-性能剖析与-rust-加速--profiling-and-rust-acceleration)
10. [怎么跑 · How to run](#10-怎么跑--how-to-run)

---

## 1. 一句话 · In one sentence

MatInvent 把一个**预训练好的晶体扩散模型**（默认 MatterGen）当成 RL 智能体：每轮生成一批晶体 → 用机器学习势（MatterSim）弛豫并只留下稳定、唯一、新颖（SUN）的结构 → 用任意“不需要梯度”的性质评估器（DFT / MLIP / ML 预测 / 经验公式）打分 → 取高分样本做“奖励加权的去噪微调 + 奖励加权的 KL 正则”，再配上经验回放和多样性过滤。论文报告单目标任务约 60 轮（约 1,000 次性质评估）收敛。

**EN** · MatInvent treats a **pretrained crystal diffusion model** (MatterGen by default) as an RL agent: each iteration it generates a batch of crystals → relaxes them with an ML interatomic potential (MatterSim) and keeps only stable, unique, novel (SUN) ones → scores them with any gradient-free property evaluator (DFT / MLIP / ML predictor / empirical formula) → fine-tunes on the top-scoring samples with a reward-weighted denoising loss plus a reward-weighted KL regulariser, helped by experience replay and a diversity filter. The paper reports convergence in about 60 iterations (~1,000 property evaluations) for single-objective tasks.

---

## 2. 论文一页纸 · The paper on one page

### 2.1 问题与动机 · Problem and motivation

条件生成（如 MatterGen 的 classifier-free guidance）要先有大量带标签数据（论文里 MatterGen 磁性任务用了约 16 万条 DFT 标签）来训练适配器。MatInvent 的卖点是：**不需要预先标注的数据集**，只要一个能打分的黑盒评估器，在线地边生成边学。

**EN** · Conditional generation (e.g. MatterGen's classifier-free guidance) needs a large labelled set to train adapters first (about 160,000 DFT labels for MatterGen's magnet task, per the paper). MatInvent's pitch: **no pre-labelled dataset**, only a black-box scorer, learning online while it generates.

### 2.2 把去噪写成 MDP · Denoising as an MDP

晶胞表示为 $\mathcal{M}=(A,F,L)$：原子类型 one-hot $A$、分数坐标 $F\in[0,1)^{3\times N}$、晶格矩阵 $L$。T 步反向去噪被重写成 T 步 MDP（论文式 7）：

$$
s_t=\mathcal{M}_{T-t},\quad a_t=\mathcal{M}_{T-t-1},\quad \pi(a_t\mid s_t)=p_\theta(\mathcal{M}_{T-t-1}\mid\mathcal{M}_{T-t}),\quad
R(s_t,a_t)=\begin{cases} r(\mathcal{M}_0) & t=T-1\\ 0 & \text{otherwise}\end{cases}
$$

奖励只在最后一步出现，所以目标就是 $\mathcal{J}(\theta)=\mathbb{E}_{p_\theta(\mathcal{M}_0)}[r(\mathcal{M}_0)]$（式 8），其策略梯度为（式 9）

$$
\nabla_\theta\mathcal{J}=\mathbb{E}\Big[r(\mathcal{M}_0)\sum_{t=1}^{T}\nabla_\theta\log p_\theta(\mathcal{M}_{t-1}\mid\mathcal{M}_t)\Big].
$$

为防止“奖励过拟合”、忘掉预训练学到的化学常识，加入**奖励加权的 KL**（式 10），权重 $\lambda-r$，$\lambda$ 略大于最大奖励：高分样本被允许离先验更远，低分样本被拉回先验。最终梯度（式 11）为（代码实际怎么实现见第 6 节）

$$
-\alpha\, r(\mathcal{M}_0)\sum_t\nabla_\theta\log p_\theta(\mathcal{M}_{t-1}\mid\mathcal{M}_t)\;+\;\beta\,(\lambda-r(\mathcal{M}_0))\sum_t\nabla_\theta\,\mathrm{KL}\big(p_\theta(\cdot\mid\mathcal{M}_t)\,\|\,p_{\text{pre}}(\cdot\mid\mathcal{M}_t)\big).
$$

**EN** · A unit cell is $\mathcal{M}=(A,F,L)$: one-hot atom types, fractional coordinates and the lattice matrix. The T-step reverse denoising chain is recast as a T-step MDP (Eq. 7) whose only non-zero reward arrives at the final step, so the objective is $\mathbb{E}[r(\mathcal{M}_0)]$ (Eq. 8) with the score-function gradient of Eq. 9. To keep the agent from over-fitting the reward and forgetting the chemistry learned in pre-training, a **reward-weighted KL** to the pretrained model (Eq. 10, weight $\lambda-r$ with $\lambda$ slightly above the maximum reward) lets high-reward samples move away from the prior while pulling low-reward ones back; Eq. 11 combines both with weights $\alpha,\beta$. Section 6 explains how the code actually realises this.

### 2.3 两个“小技巧” · The two tricks

* **经验回放 / Experience replay.** 缓冲区最多 100 个结构、每种化学组成只留最高分那个；每轮随机抽 10 个，和本轮前 50% 一起微调。
  Buffer of up to 100 structures, one (the best) per composition; 10 are sampled each iteration and mixed with the current top 50%.
* **多样性过滤 / Diversity filter.** 某组成过去出现次数 Occ ≤ Tol=3 时奖励不变；Tol < Occ < Buff=6 时线性打折；Occ ≥ Buff 时奖励归零并从回放区清除（selective memory purge）。注意论文式 12 的打折系数印成了 $(\mathrm{Occ}-\mathrm{Tol})/(\mathrm{Buff}-\mathrm{Tol})$，代码是 $(\mathrm{Buff}-\mathrm{Occ})/(\mathrm{Buff}-\mathrm{Tol})$，后者才是“越重复越罚”的单调递减形式，见第 8 节。
  Rewards are unchanged while a composition's past occurrences Occ ≤ Tol = 3, linearly discounted for Tol < Occ < Buff = 6, and zeroed (and purged from the replay buffer) for Occ ≥ Buff. Eq. 12 in the paper prints the factor as $(\mathrm{Occ}-\mathrm{Tol})/(\mathrm{Buff}-\mathrm{Tol})$; the code uses $(\mathrm{Buff}-\mathrm{Occ})/(\mathrm{Buff}-\mathrm{Tol})$, which decreases monotonically, i.e. the more repeats the larger the penalty (see §8).

### 2.4 图 1：工作流与消融 · Fig. 1: workflow and ablations

![Fig. 1](figures/nmi2026_fig1.png)

*图源 / Source: Chen et al., Nat. Mach. Intell. 8, 1812 (2026), Fig. 1, CC BY 4.0, cropped.*

(a) 整个闭环：扩散模型生成 m 个样本 → MLIP 弛豫 + 过滤（有效、SUN）→ n 个样本送去评估奖励 → 回放区与多样性过滤 → 策略梯度 + 奖励加权 KL 微调。(b)(c)(d) 都是“目标密度 18 g cm⁻³”任务上的消融：(b) 先弛豫再做 SUN 过滤让 SUN 比例从约 35% 涨到约 60%；(c) 有回放时约 25 轮逼近目标，没有回放要约 60 轮；(d) 多样性过滤让组成多样性比例在 100 轮后仍保持约 87%，而不加时掉到约 76%。

**EN** · (a) The closed loop: m generated samples → MLIP relaxation and filtering (valid, SUN) → n samples scored → replay buffer and diversity filter → policy gradient with reward-weighted KL. (b)–(d) are ablations on the 18 g cm⁻³ density task: (b) relax-then-SUN-filter raises the SUN ratio from roughly 35% to roughly 60%; (c) with replay the target is approached in about 25 loops versus about 60 without; (d) the diversity filter keeps the composition-diversity ratio near 87% after 100 loops versus about 76% without.

### 2.5 图 2：八个单目标任务 · Fig. 2: eight single-objective tasks

![Fig. 2](figures/nmi2026_fig2.png)

*图源 / Source: Chen et al. (2026), Fig. 2, CC BY 4.0, cropped.*

八个任务覆盖四类评估器：DFT（带隙 3.0 eV、磁密度 > 0.2 Å⁻³）、MLIP（比热 > 1.5 J g⁻¹ K⁻¹、与 Si(100) 的最小共格面积 MCIA < 80 Å²）、ML 预测（体模量 300 GPa、总介电常数 > 80、可合成性 > 0.9）以及 pymatgen 直接计算的 HHI < 1,250。上横轴是累计性质评估次数（每轮 16 次）。大多数任务 60 轮内平均值到达目标；右侧是代表性 SUN 结构。

**EN** · The eight tasks span four evaluator types: DFT (band gap 3.0 eV, magnetic density > 0.2 Å⁻³), MLIP (heat capacity > 1.5 J g⁻¹ K⁻¹, minimal co-incident area with Si(100) < 80 Å²), ML predictors (bulk modulus 300 GPa, total dielectric constant > 80, synthesizability > 0.9) and the HHI score < 1,250 computed directly by pymatgen. The top axis is the cumulative property budget (16 evaluations per loop). Most tasks reach the target mean within 60 loops; example SUN structures are shown on the right.

### 2.6 图 3：与条件生成对比 · Fig. 3: versus conditional generation

![Fig. 3](figures/nmi2026_fig3.png)

*图源 / Source: Chen et al. (2026), Fig. 3, CC BY 4.0, cropped.*

在“带隙 3.0 eV”和“磁密度 > 0.2 Å⁻³”两个任务上，MatInvent 100 轮只用 1,600 次 DFT，SUN 比例约为 MatterGen 条件生成的两倍；250 次 DFT 预算内找到满足要求的 SUN 结构：磁性 27 vs 23，带隙（3.0 ± 0.1 eV）43 vs 11。

**EN** · On the band-gap (3.0 eV) and magnetic-density (> 0.2 Å⁻³) tasks, MatInvent uses 1,600 DFT calls for 100 loops, roughly doubles the SUN ratio of MatterGen's conditional generation, and within a 250-call DFT budget finds 27 vs 23 qualifying SUN magnets and 43 vs 11 SUN structures with band gaps of 3.0 ± 0.1 eV.

### 2.7 图 4：低供应链风险永磁体 · Fig. 4: low-supply-chain-risk magnets

![Fig. 4](figures/nmi2026_fig4.png)

*图源 / Source: Chen et al. (2026), Fig. 4, CC BY 4.0, cropped.*

双目标：磁密度 > 0.2 Å⁻³ 且 HHI < 1,500，奖励取两个缩放后性质的**最小值**（`reduce: min`，见 `configs/reward/mag_den_hhi.yaml`）。论文中 120 轮共 1,920 次 DFT 性质计算，对比 MatterGen 条件生成所需的约 16 万条标签；SUN 比例 28.7% vs 9.3%。注意：仓库自带的 `mag_den_hhi.yaml` 用 **ALIGNN** 预测磁密度（便宜的替身），要复现论文的 DFT 版需把该性质的计算器换成 `DFTCalc`。

**EN** · Two objectives: magnetic density > 0.2 Å⁻³ and HHI < 1,500, with the reward being the **minimum** of the two scaled properties (`reduce: min`, `configs/reward/mag_den_hhi.yaml`). In the paper, 1,920 DFT property calculations over 120 loops versus about 160,000 labels for MatterGen's conditional model; SUN ratio 28.7% vs 9.3%. Note that the shipped `mag_den_hhi.yaml` predicts magnetic density with **ALIGNN** (a cheap stand-in); reproducing the paper's DFT run means swapping that property's calculator for `DFTCalc`.

### 2.8 图 5：高 κ 介电材料 · Fig. 5: high-κ dielectrics

![Fig. 5](figures/nmi2026_fig5.png)

*图源 / Source: Chen et al. (2026), Fig. 5, CC BY 4.0, cropped.*

带隙与介电常数天然此消彼长。目标是 Eg > 3.0 eV、εtotal > 30、品质因数 FoM = Eg·εtotal > 210（t‑HfO₂ 约为 210）。训练时三个性质都由 ML（ALIGNN）预测，最后挑 200 个用 DFT 复核。仓库给了两种奖励写法：`figure_of_merit.yaml`（option 1，只优化 FoM）和 `fom_gap_dielectric.yaml`（option 2，`reduce: weight`，FoM/带隙/介电常数权重 0.8/0.1/0.1）。正文的三目标表述与 option 2 吻合，但正文没写明图 5 用的是哪一个（细节在补充材料 F.4）。(b) 的帕累托前沿随迭代外推。

**EN** · Band gap and dielectric constant are anti-correlated. Targets: Eg > 3.0 eV, εtotal > 30 and FoM = Eg·εtotal > 210 (t‑HfO₂ is about 210). All three properties are ML (ALIGNN) predictions during training, and 200 final structures are checked with DFT. The repo ships two reward variants: `figure_of_merit.yaml` (option 1, FoM only) and `fom_gap_dielectric.yaml` (option 2, `reduce: weight` with 0.8/0.1/0.1 for FoM/band gap/dielectric constant). The three-objective wording in the main text matches option 2, but the main text does not say which one produced Fig. 5 (details are in Supplementary F.4). Panel (b) shows the Pareto front moving outward over iterations.

---

## 3. 论文 ↔ 代码对照 · Paper ↔ code map

| 论文概念 · Paper concept | 代码位置 · Code | 默认值 · Default |
|---|---|---|
| RL 主循环 · RL loop | `pipeline/mat_invent.py::MatInvent.run_rl / rl_step` | `rl_epoch: 120` (`configs/base.yaml`) |
| 智能体 / 先验 · agent / prior | `MatInvent.load_model` (两份同样的预训练权重 · two copies of the same checkpoint; prior frozen) | `model: mattergen` → `mattergen_base` |
| 每轮生成 m 个 · m samples per loop | `ModelSuite.get_sampler().generate` | m = `eval_size × 4` = 64 (MatterGen); `× 12` for DiffCSP |
| 有效性预筛 · validity pre-filter | `pipeline/filters/opt_filter.py::invalid_filter` | 最短原子距离 ≥ 0.5 Å, SMACT, max(a,b,c) < 25 Å |
| MLIP 弛豫 + SUN 过滤 · relaxation + SUN | `OptFilter` (MatterGen evaluator, MatterSim-v1.0.0-5M, MP2020 reference) | metrics: validity, novel, unique, stable |
| 送评估 n 个 · n samples scored | `sample_cfg.max_num` | n = `eval_size` = 16 |
| 奖励 r · reward r | `rewards/reward.py::Reward.scoring` | `reward: hhi` |
| 长期记忆 · long-term memory | `memory/ltm.py::LongTimeMem` | 全部历史 · all history |
| 多样性过滤 · diversity filter (Eq. 12) | `LongTimeMem.div_filter` | `tol: 3, buff: 6`, by composition |
| 取前 k · top-k | `rl_step` | k = int(16 × 0.5) = 8 |
| 经验回放 · replay | `memory/replay_buffer.py::ReplayBuffer` | size 100, sample 10, cutoff 0.1 |
| 式 11 的损失 · Eq. 11 loss | `MatInvent.ft_step` + `models/mattergen/pl_module.py` | α = 1, β = `sigma` = 0.025, λ = 1.1 |
| 微调超参 · fine-tuning | `finetune_cfg` | 3 epochs × 1000 timesteps, `accum_steps: 50`, lr 1e-5 |

---

## 4. 仓库结构 · Repository layout

```
matinvent/
├── main.py                     # Hydra 入口 · entry point → instantiate(cfg.pipeline).run_rl()
├── configs/
│   ├── base.yaml               # eval_size=16, rl_epoch=120, OptFilter 配置 · settings
│   ├── pipeline/               # mat_invent.yaml (RL), baseline.yaml (只采样 · sample only)
│   ├── model/                  # mattergen.yaml, diffcsp.yaml
│   ├── reward/                 # 19 个任务 · tasks (hhi, band_gap, mag_den_hhi, ...)
│   └── logger/                 # wandb / csv
├── pipeline/
│   ├── base.py                 # ReinL 基类 · base: reward_step, device, dirs
│   ├── mat_invent.py           # MatInvent: sample_step / ft_step / rl_step
│   ├── baseline.py             # 不微调的对照 · no-finetune baseline
│   ├── filters/opt_filter.py   # invalid_filter, OptFilter (relax + SUN), OptEval
│   └── utils/                  # extxyz 保存 · saving, wandb/csv logger
├── models/
│   ├── suite/                  # ModelSuite 适配层 · adapters: load / sample / dataloader / save
│   ├── mattergen/              # MatterGenModule: add_noise, calc_sample_loss, calc_kl_reg
│   └── diffcsp/                # DiffCSP 的自带实现 · vendored DiffCSP implementation
├── rewards/
│   ├── reward.py               # 线性缩放 + mean/min/weight 聚合 · scaling and reduction
│   └── calculators/            # alignn, dft (atomate2 over SSH/Slurm), fairchem (separate conda env),
│                               # pymatgen (density/HHI/price/abundance/MCIA), syn_score
├── memory/                     # LongTimeMem (+diversity filter), ReplayBuffer
├── matinvent-rs/               # 本 fork 新增 · added in this fork: Rust kernels (§9)
├── tests/                      # 本 fork 新增 · added: memory/ltm.py equivalence tests and
│                               # OptFilter dispatch tests (Rust path vs reference)
└── docs/                       # 本文与图 · this document and figures
```

---

## 5. 一次 RL 迭代的完整数据流 · One RL iteration, end to end

```mermaid
flowchart TD
    A["Agent diffusion model<br/>(MatterGen, trainable)"] -->|"generate 64 crystals<br/>1000 predictor + 1000 corrector steps"| B["invalid_filter<br/>min dist ≥ 0.5 Å · SMACT · max abc < 25 Å"]
    B --> C["save step_XXXX_valid.extxyz"]
    C --> D["OptFilter: MatterSim relaxation<br/>+ validity / novel / unique / stable (E_hull ≤ 0.1 eV/atom)"]
    D -->|"keep first max_num = 16"| E["Reward.scoring<br/>calculator(s) → linear scaling → mean/min/weight"]
    E --> F["LongTimeMem.extend<br/>burden / diversity-ratio metrics, CSV"]
    F --> G["div_filter (Tol 3, Buff 6)<br/>→ penalised indices"]
    G --> H["top-k = 8 by reward"]
    H --> I["ReplayBuffer: purge penalised comps,<br/>sample 10, add top-k (dedup by composition)"]
    I --> J["ft_step: 3 epochs × 1000 timesteps<br/>loss = r·L_denoise + 0.025·(1.1 − r)·MSE(agent, prior)"]
    J --> A
    P["Prior (frozen copy)"] -.->|"prior predictions for KL term"| J
```

逐步说明（默认配置，MatterGen + HHI）：

1. **采样**：`MatterGenSampler.generate` 用 MatterGen 默认 sampling config（`N: 1000`，预测器 + 1 步 Langevin 校正器）生成 64 个结构，即每轮约 2,000 次批量 GNN 前向。
2. **有效性预筛**：`invalid_filter` 对每个结构检查周期性最短原子距离 ≥ 0.5 Å 且体积 ≥ 0.1 Å³（MatterGen `structure_validity`）、SMACT 电中性 + 电负性（`is_smact_valid`）、最长晶格边 < 25 Å。上游实现每次调用会开**两个** `multiprocessing.Pool`（每个 `cpu_count()` 个进程）；第 3 步还会对弛豫后的结构再开两个，所以每轮共四个。
3. **弛豫 + SUN**：`OptFilter` 先按参考集剔除含无参考能量元素的结构，再用 MatterSim 弛豫，用 MatterGen 的 `MetricsEvaluator` 计算新颖/唯一/稳定；“有效”则由 `relax_and_filter` 自己对弛豫后的结构再跑一遍 `structure_validity` + `is_smact_valid`（这是 Rust 内核的第二个调用点）。四个掩码取交集。
4. **截断到 16 个**后写 `step_XXXX_eval.extxyz`，交给 `Reward.scoring`。每个性质先按 `ascending / descending / 目标值` 线性缩放到 [0, 1]，再按 `mean / min / weight` 聚合；任何性质失败（NaN）的样本奖励记 0 并被剔除。
5. **长期记忆**：所有成功样本进 `LongTimeMem`，计算 burden（成功评估的样本数，不含奖励计算失败的 ÷ 奖励超过阈值的唯一组成数，即平均每找到一个合格组成要评估几次；合格组成满 100 个后才开始报告）与多样性比例，并把整段历史写成 CSV。
6. **多样性过滤**：按组成计数打折（注意计数里已包含本批自己，因为 `extend` 在 `div_filter` 之前）。
7. **top-k + 回放**：按（打折后）奖励取前 8 个；回放区先清除被罚组成，再随机抽 10 个（不足就全取），最后把本轮前 8 个并入回放区并按组成去重、截到 100、剔除奖励 ≤ 0.1 的。
8. **微调**：把 8 + ≤10 个样本放进**一个** batch，跑 3 个 epoch；每个 epoch 遍历 1000 个确定性时间点 $t_i$（从 $T$ 到 $1/N$），每个时间点对智能体做一次前向 + 反向、对先验做一次前向，每 50 个时间点做一次 Adam 更新（即每轮 60 次参数更新）。每轮都会**新建** Adam 优化器。

**EN** · Step by step (default config, MatterGen + HHI):

1. **Sampling**: `MatterGenSampler.generate` uses MatterGen's default sampling config (`N: 1000`, predictor plus one Langevin corrector step) to draw 64 crystals, i.e. about 2,000 batched GNN forward passes per loop.
2. **Validity pre-filter**: `invalid_filter` keeps a crystal iff its minimum periodic interatomic distance is ≥ 0.5 Å and volume ≥ 0.1 Å³ (MatterGen `structure_validity`), it passes SMACT charge neutrality + electronegativity (`is_smact_valid`), and its longest lattice vector is < 25 Å. Upstream opens **two** `multiprocessing.Pool`s of `cpu_count()` workers per call, and step 3 opens two more on the relaxed structures: four per loop.
3. **Relaxation + SUN**: `OptFilter` drops structures containing elements without reference energies, relaxes with MatterSim, and computes novel/unique/stable with MatterGen's `MetricsEvaluator`; "valid" is computed by `relax_and_filter` itself, re-running `structure_validity` + `is_smact_valid` on the relaxed structures (the second call site of the Rust kernels). The mask is the intersection of the four.
4. **Truncate to 16**, write `step_XXXX_eval.extxyz`, call `Reward.scoring`: each property is linearly scaled to [0, 1] (`ascending`, `descending`, or distance to a float target) and combined by `mean`, `min` or `weight`; samples where any property failed (NaN) get reward 0 and are dropped.
5. **Long-term memory**: successful samples are appended to `LongTimeMem`, which computes the burden (successfully scored samples, failed evaluations excluded, ÷ unique compositions whose reward exceeds the threshold, i.e. evaluations per qualifying composition, reported once at least 100 have been found) and the diversity ratio, and writes the full history to CSV.
6. **Diversity filter**: composition counts discount rewards (the counts already include the current batch, since `extend` runs before `div_filter`).
7. **Top-k + replay**: the top 8 by (discounted) reward; the replay buffer purges penalised compositions, samples up to 10, then absorbs the top 8, deduplicates by composition, keeps the best 100 and drops rewards ≤ 0.1.
8. **Fine-tuning**: the 8 + ≤10 samples form **one** batch for 3 epochs; each epoch walks 1000 deterministic noise levels $t_i$ (from $T$ down to $1/N$), with one agent forward/backward and one prior forward per level and an Adam step every 50 levels (60 parameter updates per loop). A **fresh** Adam optimiser is created every loop.

---

## 6. 损失函数：论文写的 vs 代码做的 · The loss: paper vs implementation

`MatInvent.ft_step` 中每个时间点的损失是

$$
\ell_t=\frac{1}{B}\sum_{b}\Big[\;r_b\,\mathcal{L}^{\text{denoise}}_t(\mathcal{M}_0^{(b)})\;+\;\sigma\,(1.1-r_b)\,\big\|s_\theta(\tilde{\mathcal{M}}_t^{(b)},t)-s_{\text{pre}}(\tilde{\mathcal{M}}_t^{(b)},t)\big\|^2_{\text{mean}}\Big],\qquad \sigma=0.025,
$$

其中 $\tilde{\mathcal{M}}_t=$ `add_noise(M_0, t)` 是把**最终生成的样本**重新加噪到时间 $t$，$\mathcal{L}^{\text{denoise}}_t$ 是 MatterGen 的逐样本去噪损失（原子类型 1.0、晶格 1.0、坐标 0.1 加权），KL 项实现为智能体与先验在 `pos / cell / atomic_numbers` 三个输出上的均方差（按结构平均）。

这和式 9/11 有两点不同，值得知道：

1. **用 ELBO 代替轨迹对数似然。** 式 9 需要采样轨迹上每一步的 $\log p_\theta(\mathcal{M}_{t-1}\mid\mathcal{M}_t)$；代码并不保存采样轨迹，而是对最终样本 $\mathcal{M}_0$ 重新加噪、最小化奖励加权的去噪损失，即最大化 $r\cdot\text{ELBO}(\mathcal{M}_0)$ 的代理目标。这是“奖励加权回归 / 过滤式行为克隆”一类的常用替代，但与式 9 的估计量**不是同一个**。由于只用奖励非负的前 50% 样本且没有减基线（`baseline` 被计算后未使用），它更接近“对好样本做加权最大似然”。
2. **KL 用输出 MSE 近似。** 两个同方差高斯之间的 KL 正比于均值差的平方，所以坐标/晶格上的 MSE 与 KL 成正比（但不同 $t$ 的方差权重被省略了）；原子类型是 D3PM 离散扩散，这里对 logits 做 MSE，只是 KL 的一个启发式替代。

**EN** · Per noise level, `MatInvent.ft_step` minimises the loss above, where $\tilde{\mathcal{M}}_t$ = `add_noise(M_0, t)` re-noises the **final generated sample**, $\mathcal{L}^{\text{denoise}}_t$ is MatterGen's per-sample denoising loss (weights 1.0 atom types, 1.0 lattice, 0.1 positions), and the "KL" is the mean squared difference between agent and prior outputs for `pos / cell / atomic_numbers`, averaged per structure. Two differences from Eqs. 9/11 are worth knowing:

1. **ELBO instead of trajectory log-likelihood.** Eq. 9 needs $\log p_\theta(\mathcal{M}_{t-1}\mid\mathcal{M}_t)$ along the sampled trajectory; the code does not keep trajectories and instead re-noises $\mathcal{M}_0$ and minimises a reward-weighted denoising loss, i.e. a surrogate for $r\cdot\text{ELBO}(\mathcal{M}_0)$. This is a common substitute (reward-weighted regression / filtered behaviour cloning) but **not the same estimator** as Eq. 9. With only the top half of non-negative rewards and no baseline subtraction (`baseline` is computed but unused), it behaves like weighted maximum likelihood on good samples.
2. **KL approximated by output MSE.** For two Gaussians with equal variance the KL is proportional to the squared mean difference, so MSE on positions/lattice is proportional to KL (dropping the $t$-dependent variance weight). Atom types use D3PM discrete diffusion, where MSE on logits is a heuristic stand-in for the categorical KL.

---

## 7. 组件详解 · Components

### 7.1 模型适配层 · Model suites (`models/suite/`)

`ModelSuite` 规定了四个接口：`load_model`、`get_sampler`、`get_dataloader`、`save_model`；扩散模块本身还需提供 `add_noise`、`calc_sample_loss`、`calc_kl_reg`。`MatterGenSuite` 从 Hugging Face 拉 MatterGen 官方权重（或本地路径），`DiffCSPSuite` 从 `jwchen25/MatInvent` 拉 DiffCSP 权重。想接新的扩散模型，实现这七个方法即可（论文补充材料 C.1 讨论了对不同扩散模型架构的兼容性；本仓库自带 MatterGen 与 DiffCSP 两个实现）。

**EN** · `ModelSuite` defines `load_model`, `get_sampler`, `get_dataloader`, `save_model`; the diffusion module must also provide `add_noise`, `calc_sample_loss`, `calc_kl_reg`. `MatterGenSuite` loads MatterGen checkpoints from Hugging Face (or a local path); `DiffCSPSuite` loads DiffCSP weights from `jwchen25/MatInvent`. Plugging in a new diffusion model means implementing these seven methods (the paper's Supplementary C.1 discusses compatibility with other diffusion architectures; this repository ships MatterGen and DiffCSP).

### 7.2 奖励 · Rewards (`rewards/`)

| 计算器 · Calculator | 任务 · Tasks | 运行方式 · How it runs |
|---|---|---|
| `PyMatGen` | density, hhi, price, abundance, log_abundance, mcia | 进程内 · in-process, CPU |
| `ALIGNN` | band_gap, formation_energy, magnetic_density, bulk/shear/Young's modulus, Pugh ratio, dielectric, figure_of_merit | 进程内 GPU 推理 · in-process GPU inference |
| `FairChem` | heat_capacity (phonons), bulk_modulus (elastic) with eSEN-30M-OAM | `conda run -n <env>` 子进程 · subprocess in a separate env |
| `DFTCalc` | DFT band gap / magnetisation / energies | atomate2 + VASP, 经 SSH 提交到 Slurm，每任务 2 h 上限 · submitted over SSH to Slurm, 2 h limit per job |
| `SynScore` | synthesizability | 自带 PyTorch 模型 · bundled PyTorch model |

缩放 `linear_scaling(v, minv, maxv)` 把值截断到 [0, 1]；`ascending` 越大越好，`descending` 越小越好，浮点 `target` 按距离 $|v-\text{target}|$ 越小越好。

**EN** · `linear_scaling(v, minv, maxv)` clips to [0, 1]; `ascending` rewards larger values, `descending` smaller ones, and a float `target` rewards small $|v-\text{target}|$.

### 7.3 记忆 · Memory (`memory/`)

`LongTimeMem` 存所有评估过的晶体（结构、约化化学式、元素组合、奖励、轮次），负责多样性过滤、burden/多样性指标和 CSV 持久化。`ReplayBuffer` 存按组成去重的前 100 名，结构上沿用了 REINVENT 的设计。

**EN** · `LongTimeMem` stores every evaluated crystal (structure, reduced formula, element set, reward, step), drives the diversity filter, the burden/diversity metrics and CSV persistence. `ReplayBuffer` keeps the top 100, deduplicated by composition, following REINVENT's design.

### 7.4 配置 · Configuration

全部由 Hydra 组合：`pipeline × model × reward × logger`，`${calc:...}` 解析器允许在 YAML 里写算式（如 `eval_size * 4`）。

**EN** · Everything is composed with Hydra (`pipeline × model × reward × logger`); the `${calc:...}` resolver allows arithmetic in YAML (e.g. `eval_size * 4`).

---

## 8. 审稿人视角的发现 · Findings from a careful read

| # | 发现 · Finding | 影响 · Impact | 本 fork 的处理 · Action here |
|---|---|---|---|
| 1 | 论文式 12 的打折系数 $(\mathrm{Occ}-\mathrm{Tol})/(\mathrm{Buff}-\mathrm{Tol})$ 会随重复次数**增加**，且在 Tol 处从 $r$ 跳到 $r/3$；代码用 $(\mathrm{Buff}-\mathrm{Occ})/(\mathrm{Buff}-\mathrm{Tol})$（Occ=4→2/3，5→1/3）。The printed Eq. 12 factor *increases* with repeats and jumps from $r$ to $r/3$ at Tol; the code's factor decreases (2/3, 1/3). | 论文排印错误，代码正确 · typo in the paper; the code is right | 仅记录 · documented |
| 2 | `div_filter` 在循环里对整个记忆反复调用 `value_counts()`，复杂度 O(B·M)。`value_counts()` over the whole memory inside the per-sample loop: O(B·M). | 随运行增长 · grows with the run | 改为调用一次，结果逐项相同（有测试）· counted once; identical results, tested |
| 3 | `LongTimeMem.save` 每轮把**全部历史**重新转成 CIF，整个运行 O(T²)。Every loop re-serialises the whole history to CIF: O(T²) over a run. | 默认 120 轮结束时约 1,920 行，实测约 1 s/轮 · ~1 s per loop by the end of a default run (1,920 rows, measured) | 缓存已序列化的 CIF，CSV 字节级相同（有测试）· cache CIF strings; byte-identical CSV, tested |
| 4 | `invalid_filter` 每次调用开两个 `cpu_count()` 大小的进程池，在多核 GPU 节点上启动开销与 pickle 开销反而占主导。Two `cpu_count()`-sized pools per call; on many-core GPU nodes the start-up and pickling dominate. | 见 §9 · see §9 | Rust 内核替换，可用 `MATINVENT_RS=0` 回退 · Rust kernels, `MATINVENT_RS=0` to fall back |
| 5 | 损失是奖励加权 ELBO 代理，未减基线（`baseline` 未使用）；每轮重建 Adam。Loss is a reward-weighted ELBO surrogate with no baseline (`baseline` unused); Adam is re-created every loop. | 设计选择，非 bug · design choices, not bugs | 仅记录（§6）· documented |
| 6 | `average_props` 原地修改第一个缩放后性质数组（`prop_sum += ...`）。`average_props` mutates the first scaled array in place. | 目前无害（该字典未再使用）· harmless today (dict not reused) | 仅记录 · documented |
| 7 | MatterGen 的 `structure_validity` 对含 NaN/inf 坐标的结构返回 True（Cython 最小值从 1e100 起步，`NaN < cutoff` 为假）；若非有限坐标恰在第 0 个原子，pymatgen 2024.10.29 会段错误。MatterGen's `structure_validity` returns True for NaN/inf coordinates; if the non-finite site is site 0, pymatgen 2024.10.29 segfaults. | 极少见；后续 MatterSim 会失败 · rare; MatterSim would fail later | Rust 端保持“返回 True”，第 0 个原子也一样（不复现段错误）；NaN/inf/奇异**晶格**则抛与参考相同的异常 · Rust returns True, for site 0 as well (no segfault); NaN/inf/singular *lattices* raise the same exception as the reference |
| 8 | pymatgen 的 27 镜像最短距离在病态晶胞上不保证最小，且不检查原子与自身镜像的距离。pymatgen's 27-image search is not guaranteed minimal for pathological cells and never checks a site against its own image. | 上游行为 · upstream behaviour | Rust 端保持一致 · reproduced |
| 9 | `models/diffcsp/sample.py::sample_mdp` 以单个参数调用 `invalid_filter(data_list)` 并解包两个返回值，实际运行会 `TypeError`。`sample_mdp` calls `invalid_filter(data_list)` with one argument and unpacks two results, which would raise `TypeError`. | 该函数没有任何调用者（死代码）· the function has no callers (dead code) | 仅记录 · documented |

---

## 9. 性能剖析与 Rust 加速 · Profiling and Rust acceleration

### 9.1 时间花在哪 · Where the time goes

按默认配置数一下每轮的工作量（这些是从配置推出来的次数，不是实测时长）：

| 阶段 · Stage | 每轮工作量 · Work per loop | 设备 · Device | Rust 能帮吗 · Can Rust help? |
|---|---|---|---|
| 采样 · sampling | 64 个结构 × (1000 预测 + 1000 校正) 步 ≈ 2,000 次批量 GNN 前向 · ≈2,000 batched GNN forwards | GPU | 否：GPU 上的 GNN 前向 · no, GPU-side GNN forwards |
| 微调 · fine-tuning | 3 × 1000 次 (智能体前向+反向 + 先验前向) ≈ 3,000 + 3,000 · ≈3,000 fwd+bwd + 3,000 prior fwd | GPU | 否 · no |
| MatterSim 弛豫 · relaxation | ≤ 64 个结构的结构优化 · geometry optimisation of ≤64 structures | GPU | 否 · no |
| SUN 判定 · SUN evaluation | pymatgen `StructureMatcher` 对参考集与批内比对 · against the reference set and within batch | CPU | 可以，但需完整移植 StructureMatcher（下一步）· yes, but needs a full StructureMatcher port (next step) |
| 有效性预筛 · validity pre-filter | 两次：64 个生成结构 + ≤64 个弛豫后结构，各 O(N²·27) 距离 + SMACT 组合枚举，共 4 个进程池 · twice (64 generated + ≤64 relaxed), each O(N²·27) distances + SMACT enumeration, 4 process pools in total | CPU | **是，本 fork 已做** · **yes, done here** |
| 奖励 · reward | 任务相关：默认 HHI 是进程内 pymatgen（毫秒级）；ALIGNN 是 GPU 推理；DFT 是集群上小时级 · default HHI is in-process pymatgen (ms); ALIGNN is GPU inference; DFT takes hours on a cluster | 视任务 · varies | 否：要么已经很便宜（HHI），要么在 GPU/外部程序 · no: already cheap (HHI) or on the GPU / external codes |
| 记忆/日志 · memory/logging | `value_counts` O(B·M)，CSV 全量 CIF O(T) 每轮 · per loop | CPU | 纯 Python 修复已足够 · pure-Python fix suffices |

结论很朴素：**单轮 RL 的墙钟时间由 GPU 和性质评估主导，Rust 改不动阿姆达尔定律。** Rust 值得做的是 CPU 上的结构筛查：它在多核节点上（进程池开销随核数增长）、在 DiffCSP（每轮 192 个样本）以及成千上万个结构的离线筛查中最有意义。（`scripts/gen_eval.sh` 走的是 MatterGen 自己的评估流程，不经过 `invalid_filter`。）

**EN** · The counts above follow from the default configuration (they are counts, not measured durations). The honest conclusion: **an RL loop's wall-clock is dominated by the GPU and by property evaluation, and Rust does not repeal Amdahl's law.** The CPU-side structure screening is where Rust pays off: on many-core nodes (the process-pool overhead grows with the core count), with DiffCSP (192 samples per loop) and in offline screens of thousands of structures. (`scripts/gen_eval.sh` uses MatterGen's own evaluation and does not go through `invalid_filter`.)

### 9.2 Rust 实现了什么 · What the Rust crate does

`matinvent-rs/`（PyO3 + maturin，Rayon 并行，计算时释放 GIL）替换了 `invalid_filter` 与 `OptFilter.relax_and_filter` 背后的两条代码路径：

* **SMACT 有效性**（MatterGen `is_smact_valid` → SMACT 3.1.0 `neutral_ratios` + `pauling_test`）。这是**输出等价的重新实现**，不是逐行移植：Python 版枚举**全部**氧化态笛卡尔积再看列表是否为空，Rust 版找到第一个合格组合就返回，并用剩余电荷上下界剪枝。两者回答的都是“是否存在”，所以布尔值严格相同；异常类型也对齐（Z ≥ 104 抛 `NameError`，空结构、非法原子序数抛 `ValueError`）。元素数据由 `matinvent-rs/scripts/gen_element_data.py` 从已安装的 SMACT 导出；运行时若已安装的 SMACT 版本与内置表不同，会告警一次并退回 Python。
* **周期性最短距离与两项晶胞判断**（pymatgen 2024.10.29 `Structure.distance_matrix` → `Lattice._calculate_lll` → `coord_cython.pbc_shortest_vectors`，以及 `Lattice.volume ≥ 0.1` 与 `max(abc) < 25`）。LLL 约化（Python 银行家舍入 `round`、Cython 的 Python 语义 `% 1`）与 27 镜像循环按原运算顺序移植，判定时遇到第一个过近原子对就提前返回。剩下的差别全部来自 NumPy 调用，分四种处理：
  1. **`np.dot` 的求和顺序**随 NumPy 版本、CPU 和步长而变：NumPy 2.1 是 FMA 链，NumPy 1.26 是普通加法，连续向量还分两个 SIMD 通道。`matinvent_rs` 第一次使用时（约 20 ms），用与 pymatgen 同形状、同步长的数组把八个调用点各跑 64 次（分数坐标乘 LLL 逆：单个原子时 NumPy 走 gemv，多个原子时走 gemm，分开测），为每个调用点选出与 NumPy 完全一致的求和顺序：三项点积有五种候选，Gram–Schmidt 更新里的两项求和有三种（`matinvent_rs.blas_profile()` 可查看）。
  2. **`np.linalg.lstsq`**（LLL 的一个分支）按 LAPACK `dgelsd`/`dlalsd` 对 2×2 对角系统的实际步骤复现：预缩放、倒数缩放、`rcond` 截断，以及 NaN/inf 怎样传播。
  3. **`np.linalg.inv`**（LLL 映射的逆）不模拟：Rust 先算出所有映射，Python 包装层再调用 NumPy 自己的 `np.linalg.inv`，与 pymatgen 是同一个计算，奇异时抛的也是同一个 `LinAlgError`。
  4. **体积和 `max(abc)`**：NumPy 1 下 `Lattice.volume` 的求和顺序取决于晶格数组的内存布局（C 序还是 Fortran 序），而 Rust 只拿到数值。所以 Rust 只在严格的舍入误差界保证“任何求和顺序结论都相同”时自己判断，否则（实际上只有退化晶胞，或距阈值几个 ulp 以内的值）交给 NumPy，用参考实现自己的表达式算。
  
  异常也逐类对齐：NaN/inf 晶格抛 `ValueError`/`OverflowError`；数值上共面的晶胞抛 `LinAlgError`；NumPy 2 下对基矢 0 的约化系数超出 int64 抛 `OverflowError`，NumPy 1 下任一约化系数超出 [−2⁶³, 2⁶⁴) 时参考抛 `TypeError` 的私有子类 `_UFuncOutputCastingError`，包装层用同一个 NumPy 运算抛出同一个类。完整的异常表见 `matinvent-rs/README.md`。
* **契约**：在 x86-64 + OpenBLAS 上（NumPy 1.26 与 2.1 都实测；OpenBLAS 按 CPU 选内核，六类内核都测过），LLL 基与距离矩阵**逐位相同**，布尔与异常类严格相同。MatInvent 的实际环境是 Python 3.10 + NumPy 1.x（mattersim 1.1.2 与 MatterGen 都要求 `numpy<2`），所以 CI 两个 NumPy 主版本都跑。macOS arm64（Apple Accelerate）上校准同样精确，LLL 基与判定也都相同，但大多数距离矩阵末位不同：差别来自 pymatgen 编译好的 Cython 距离循环（推测 arm64 编译器融合了乘加，未验证），不在 BLAS。所以测试在 x86-64 + OpenBLAS 之外只要求：距离 ≤ 1e-10 Å，布尔相同（离截断值或体积阈值 1e-9 以内的平局除外）；CI 在 macOS 上另跑一遍严格模式（`MATINVENT_RS_STRICT=1`），只作记录。
* **适用范围**：有序、三维全周期结构（`matinvent_rs.supports`）。MatterGen/DiffCSP 的输出都满足；不满足时 `opt_filter` 自动走原来的 Python 路径。`MATINVENT_RS=0` 每次调用都重新读取。并行内核在 `fork()` 出来的子进程里自动改为串行（Rayon 线程池不随 fork 复制），不会卡死。

**EN** · `matinvent-rs/` (PyO3 + maturin, Rayon-parallel, GIL released while computing) replaces the two code paths behind `invalid_filter` and `OptFilter.relax_and_filter`:

* **SMACT validity** (MatterGen `is_smact_valid` → SMACT 3.1.0 `neutral_ratios` + `pauling_test`). An **output-equivalent reimplementation**, not a line-by-line port: Python enumerates the full Cartesian product of oxidation states and checks whether the result is non-empty; Rust returns on the first passing combination and prunes with remaining-charge bounds. Both answer "does one exist?", so the booleans are identical, and so are the exception classes (`NameError` for Z ≥ 104, `ValueError` for empty structures and invalid atomic numbers). The element table is dumped from the installed SMACT by `matinvent-rs/scripts/gen_element_data.py`; at runtime, a different installed SMACT version triggers a one-time warning and the Python fallback.
* **Periodic minimum distances and the two cell checks** (pymatgen 2024.10.29 `Structure.distance_matrix` → `Lattice._calculate_lll` → `coord_cython.pbc_shortest_vectors`, plus `Lattice.volume ≥ 0.1` and `max(abc) < 25`). The LLL reduction (Python's banker's `round`, Cython's Python-semantics `% 1`) and the 27-image loop are ported in the original operation order, with early exit on the first clashing pair. Every remaining difference comes from a NumPy call, handled in one of four ways:
  1. **`np.dot` summation order** depends on the NumPy version, the CPU and the strides: NumPy 2.1 uses an FMA chain, NumPy 1.26 plain adds, with two SIMD lanes for contiguous vectors. At first use (about 20 ms), `matinvent_rs` runs each of the eight call sites 64 times on arrays shaped and strided like pymatgen's (the fractional-coordinate product separately for one site, where NumPy calls gemv, and for several, where it calls gemm) and picks, for each, the modelled order that reproduces NumPy exactly: one of five for the 3-term dot products, one of three for the 2-term sum in the Gram–Schmidt update (see `matinvent_rs.blas_profile()`).
  2. **`np.linalg.lstsq`** (one branch of the LLL) is reproduced from what LAPACK `dgelsd`/`dlalsd` actually do to the 2×2 diagonal system: the pre-scaling, the reciprocal scalings, the `rcond` truncation and how NaN/inf propagate.
  3. **`np.linalg.inv`** (the inverse of the LLL mapping) is not emulated: Rust returns all mappings and the Python wrapper calls NumPy's own `np.linalg.inv` on them, the very computation pymatgen does, raising the same `LinAlgError` when singular.
  4. **Volume and `max(abc)`**: under NumPy 1 the summation order of `Lattice.volume` depends on the memory layout of the lattice array (C or Fortran order), and Rust only sees the values. So Rust decides only when a rigorous rounding-error bound guarantees every summation order gives the same verdict; otherwise (in practice only degenerate cells, or a value within a few ulps of the threshold) NumPy decides, with the reference's own expressions.

  Exceptions match class by class: `ValueError`/`OverflowError` for NaN/inf lattices; `LinAlgError` for numerically coplanar cells; under NumPy 2, `OverflowError` for a size-reduction coefficient against basis vector 0 outside int64; under NumPy 1, any coefficient outside [−2⁶³, 2⁶⁴) makes the reference raise `_UFuncOutputCastingError`, a private `TypeError` subclass, and the wrapper raises the same class by running the same NumPy operation. The full table is in `matinvent-rs/README.md`.
* **Contract**: on x86-64 with OpenBLAS (measured with both NumPy 1.26 and 2.1; OpenBLAS picks its kernels by CPU, and all six kernel families were tested), the LLL basis and the distance matrix are **bitwise identical**, and the booleans and exception classes exactly the same. MatInvent's real environment is Python 3.10 with NumPy 1.x (mattersim 1.1.2 and MatterGen both require `numpy<2`), so CI runs both NumPy major versions. On macOS arm64 (Apple Accelerate) calibration is exact too, and LLL bases and verdicts are identical, but most distance matrices differ in the last bit: the difference comes from pymatgen's compiled Cython distance loop (probably multiply-adds fused by the arm64 compiler; not verified), not from the BLAS. So off x86-64 with OpenBLAS the tests demand only distances within 1e-10 Å and the same booleans, except ties within 1e-9 of the cutoff or the volume threshold; CI also runs the macOS leg in strict mode (`MATINVENT_RS_STRICT=1`) for the record.
* **Scope**: ordered, fully 3D-periodic structures (`matinvent_rs.supports`), which covers everything MatterGen and DiffCSP generate; anything else makes `opt_filter` fall back to the original Python path. `MATINVENT_RS=0` is read on every call. In a `fork()`ed child the parallel kernels run serially (Rayon's pool threads do not survive fork) instead of hanging.

### 9.3 一致性 · Consistency

`matinvent-rs/tests/test_consistency.py` 把 Rust 与逐字拷贝自 MatterGen @ 5bb2b39 的 Python 参考实现逐个对比。随机结构分两组：六族常规晶体（MatterGen 风格、强斜切晶胞、边界/重复原子与超大/超小晶胞、两原子距离设为 0.5·(1+ε) Å 且 ε ∈ {0, ±1e-12, ±1e-9, ±1e-6}、4–6 元多价态组成、高对称晶胞 + 特殊位置），以及七族病态晶格（整数、有理数、实数组合出的共面晶胞，缩放到 1e±150 的退化晶胞，基矢长度比接近 2⁶³，接近 float64 上限的元素，用大幺模矩阵写出的非约化基）。另外对 SMACT 做穷举。在参考平台（x86-64 + OpenBLAS）上测试**不留任何容差**：LLL 映射与距离矩阵必须逐位相同，判定和异常类必须完全相同。

下表是每族 5,000 个结构的运行（`MATINVENT_RS_FUZZ=5000`），NumPy 1.26.4 与 NumPy 2.1.3 各跑一次（同一台 x86-64 机器，OpenBLAS），两次结果完全相同，`matinvent-rs/tests` 的全部测试通过（各约 7 分钟）。早先的版本自己求逆、只模拟一种求和顺序，曾在 skewed 族有 762 个、edge 族有 57 个距离矩阵末位不同，symmetric 族有 1 个 `lstsq` 舍入平局；现在都与参考逐位相同：

| 族 · Family | 结构数 · n | LLL 映射不同 · LLL map differs | 距离矩阵逐位相同 · bitwise-identical distance matrices | 最大 \|Δd\| (Å) | `structure_validity` 不同 · differs | `is_smact_valid` 不同 · differs | `invalid_filter` 掩码不同 · mask differs |
|---|---:|---:|---:|---:|---:|---:|---:|
| realistic | 5,000 | 0 | 5,000 | 0 | 0 | 0 | 0 |
| skewed | 5,000 | 0 | 5,000 | 0 | 0 | 0 | 0 |
| edge | 5,000 | 0 | 5,000 | 0 | 0 | 0 | 0 |
| near_cutoff | 5,000 | 0 | 5,000 | 0 | 0 | 0 | 0 |
| hard_smact | 5,000 | 0 | 5,000 | 0 | 0 | 0 | 0 |
| symmetric | 5,000 | 0 | 5,000 | 0 | 0 | 0 | 0 |
| 全部二元组成 · all binaries A<sub>x</sub>B<sub>y</sub> (Z ≤ 103, x, y ≤ 4) | 84,048 | – | – | – | – | 0 | – |

病态晶格每族 2,500 个（同样两个 NumPy 版本各一次，两次只有“跳过”数不同），比的是 `structure_validity` 与 `invalid_filter` 两条路径的判定**或异常类**：

| 族 · Family | 每个 NumPy 版本的晶胞数 · cells per NumPy version | 跳过 · skipped (NumPy 1.26 / 2.1) | 判定或异常不同 · verdict or exception differs |
|---|---:|---:|---:|
| 共面或近共面（整数组合）· coplanar or nearly so, integer combination | 2,500 | 0 / 0 | 0 |
| 共面（有理数组合）· coplanar, rational combination | 2,500 | 0 / 0 | 0 |
| 共面或近共面（实数组合）· coplanar or nearly so, real combination | 2,500 | 0 / 0 | 0 |
| 上述共面晶胞缩放到 1e±150 · the coplanar cells above, scaled to 1e±150 | 2,500 | 0 / 0 | 0 |
| 基矢长度比 ≈ 2⁶³ · basis-length ratio ≈ 2⁶³ | 2,500 | 0 / 0 | 0 |
| 接近 float64 上限 · entries near the float64 limit | 2,500 | 0 / 10 | 0 |
| 强烈非约化的基 · strongly non-reduced basis | 2,500 | 0 / 0 | 0 |

“跳过”的是参考实现自己求出的 LLL 逆含 NaN/inf 的晶胞：这时 pymatgen 2024.10.29 的距离计算会让进程段错误，没有可以对比的“参考答案”。

**换一类 CPU 呢？** OpenBLAS 按 CPU 选内核，求和顺序也跟着变。上面两次运行用的是本机内核：NumPy 2.1 是 SkylakeX 一类；NumPy 1.26 自带的旧 OpenBLAS 校准结果与强制 Prescott 内核时相同，看来没认出这台虚拟机的 CPU。CI 的一台 Ubuntu 机器（校准结果与 Haswell/Zen 内核一致）暴露出一个漏洞：分数坐标乘 LLL 逆这一步，单个原子时 NumPy 走 gemv，多个原子时走 gemm，两者求和顺序不同，校准因此报告“不精确”。（单原子结构唯一的距离是自身的 0，所以判定并未受影响。）现在两者分成两个调用点分别校准。修好以后，把 OpenBLAS 强制切到 Haswell 内核，NumPy 1.26 和 2.1 各跑每族 2,000 个结构、病态晶格每族 1,000 个：LLL 映射与距离矩阵全部逐位相同，判定与异常 0 差异（NumPy 2.1 下同样有 5 个参考自己求逆为非有限的晶胞被跳过）。`test_other_openblas_kernels` 对本机能跑的六类内核（Prescott、Nehalem、Sandybridge、Haswell、Zen、SkylakeX）在子进程里各比较 1,750 个结构，两个 NumPy 版本都是 0 差异。

另有：异常类（Z ≥ 104、Z ≥ 119、DummySpecies、无原子、NaN/inf/零晶格、整数与实数组合的共面晶格、次正规基矢、NumPy 2 下的约化系数 ≥ 2⁶³ 与 NumPy 1 下的 ≥ 2⁶⁴）逐项与参考**完全相同**，包括 `numpy.linalg.LinAlgError` 和 NumPy 1 的私有类 `_UFuncOutputCastingError`；距离恰为 0.5 Å、体积恰为 0.1 Å³、边长恰为 25 Å 以及各自前后一个 ulp 的判定相同；同一个晶格以 C 序和 Fortran 序存储时（NumPy 1 下体积的末位不同）判定也跟着参考走；批量时异常的优先级（晶格错误先于 SMACT 错误、SMACT 错误先于无序结构）与参考相同；畸形输入（错误形状、复数、字符串）一律 `ValueError` 而非 panic；fork 出来的子进程里并行内核不会卡死。仓库根目录 `tests/` 的 43 项测试另外检查：`opt_filter` 的 Rust/Python 分派在 16 类特殊批次（两个调用点各一遍）和 4 族随机批次上与纯 Python 的结果或异常类相同，并且 Rust 路径确实被走到；`MATINVENT_RS`、SMACT 版本不符时的回退与告警；`memory/ltm.py` 两处优化逐项/逐字节等价。

**EN** · `matinvent-rs/tests/test_consistency.py` compares Rust case by case against verbatim copies of MatterGen @ 5bb2b39. The random structures come in two groups: six regular families (MatterGen-like, strongly skewed cells, edge cases with duplicated/boundary sites and tiny/huge cells, two atoms placed 0.5·(1+ε) Å apart with ε ∈ {0, ±1e-12, ±1e-9, ±1e-6}, 4–6-element multivalent compositions, and high-symmetry cells with atoms on special positions) and seven pathological lattice families (coplanar cells built from integer, rational and real combinations, degenerate cells scaled to 1e±150, basis-length ratios near 2⁶³, entries near the float64 limit, and few-Å cells written in a basis with a large unimodular transform), plus an exhaustive SMACT sweep. On the reference platform (x86-64 with OpenBLAS) the tests allow **no tolerance at all**: LLL mappings and distance matrices must be bitwise identical, and verdicts and exception classes exactly the same.

The first table comes from one run per NumPy version (1.26.4 and 2.1.3, same x86-64 machine, OpenBLAS) with 5,000 structures per family (`MATINVENT_RS_FUZZ=5000`). The two runs give exactly the same results, and every test in `matinvent-rs/tests` passed (about 7 minutes each). An earlier version, which computed the inverse itself and modelled a single summation order, showed last-bit differences in 762 skewed-family and 57 edge-family distance matrices and one `lstsq` rounding tie in the symmetric family; all are now bitwise identical to the reference. The pathological families (2,500 cells each, from the same two runs, which differ only in the skipped counts) compare the verdict **or exception class** through both `structure_validity` and `invalid_filter`. "Skipped" cells are those whose LLL inverse, as computed by the reference itself, contains NaN/inf: pymatgen 2024.10.29's distance computation then segfaults the process, so there is no reference answer to compare with.

**What about other CPUs?** OpenBLAS picks its kernels by CPU, and the summation orders change with them. The runs above used this machine's kernels: SkylakeX-class under NumPy 2.1; under NumPy 1.26 the older bundled OpenBLAS calibrates exactly as with forced Prescott kernels, so it apparently did not recognise this virtual CPU. One of CI's Ubuntu runners (whose calibration matched the Haswell/Zen kernels) exposed a gap: in the fractional-coordinate product NumPy calls gemv for a single site and gemm for several, and the two sum in different orders, so calibration reported itself inexact. (The only distance in a one-site structure is its own zero, so no verdict was affected.) The two are now calibrated as separate call sites. After the fix, with OpenBLAS forced onto its Haswell kernels, NumPy 1.26 and 2.1 each ran 2,000 structures per family and 1,000 cells per pathological family: every LLL mapping and distance matrix bitwise identical, zero verdict or exception differences (with, again, 5 cells skipped under NumPy 2.1 where the reference's own inverse is non-finite). `test_other_openblas_kernels` compares 1,750 structures in a subprocess under each of the six kernel families this CPU can run (Prescott, Nehalem, Sandybridge, Haswell, Zen, SkylakeX), with zero differences under both NumPy versions.

Beyond the tables: exception classes (Z ≥ 104, Z ≥ 119, DummySpecies, no sites, NaN/inf/zero lattices, coplanar cells from integer and real combinations, a subnormal basis vector, size-reduction coefficients ≥ 2⁶³ under NumPy 2 and ≥ 2⁶⁴ under NumPy 1) are **identical** to the reference case by case, `numpy.linalg.LinAlgError` and NumPy 1's private `_UFuncOutputCastingError` included; a distance of exactly 0.5 Å, a volume of exactly 0.1 Å³ and a lattice vector of exactly 25 Å, each also one ulp either side, give the same verdicts; the same lattice stored in C and in Fortran order (whose NumPy 1 volumes differ in the last bit) follows the reference either way; in a batch, exceptions take the same precedence as in the reference (lattice errors before SMACT errors, SMACT errors before disordered structures); malformed input (wrong shapes, complex, strings) raises `ValueError` rather than panicking; and the parallel kernels do not hang in a forked child. The 43 tests in the repository-root `tests/` also check that `opt_filter`'s Rust/Python dispatch matches the pure-Python result or exception class on 16 special batches (through both call sites) and 4 random families, and that the Rust path is actually taken; the `MATINVENT_RS` and SMACT-mismatch fallbacks and warning; and that the two `memory/ltm.py` optimisations are element-for-element and byte-for-byte equivalent.

### 9.4 基准 · Benchmarks

`matinvent-rs/bench/bench_invalid_filter.py` 对同一批结构计时 `invalid_filter` 掩码的三种算法：上游原样（两个 `cpu_count()` 大小的进程池）、同一段 Python 代码不开进程池、Rust（`matinvent_rs.invalid_filter_mask_from_structures`；流水线分派时还会先对每个结构调用一次 `matinvent_rs.supports()`，约给 Rust 一列再加 10–20%，表里没有计入）。每格是 “NumPy 1.26.4 / NumPy 2.1.3” 两次运行，单位毫秒；n ≤ 1024 取 3 次中位数，n = 10,000 只跑 1 次。机器是本次开发用的云端沙箱（x86-64，4 核，Python 3.12），**不是** GPU 节点，所以绝对时间只能参考，比例更可信。每组计时之后，脚本都断言各跑法返回的掩码逐项相同（Rust 含 1 线程和 4 线程）。原始数据在 `matinvent-rs/bench/results_np1.json` 与 `results_np2.json`。

| 族 · Family | n | Python + 进程池 · Python, pools (upstream) | Python 串行 · Python, serial | Rust, 4 线程 · 4 threads | 其中打包 · of which packing | 相对上游 · vs upstream |
|---|---:|---:|---:|---:|---:|---:|
| realistic | 64 | 65.3 / 64.0 | 26.8 / 25.8 | 3.07 / 2.01 | 1.89 / 1.14 | 21× / 32× |
| realistic | 1,024 | 378 / 279 | 317 / 314 | 46.5 / 24.0 | 18.9 / 15.2 | 8× / 12× |
| realistic | 10,000 | 4,604 / 3,775 | 3,412 / 2,793 | 298 / 268 | 212 / 184 | 15× / 14× |
| hard_smact | 64 | 812 / 779 | 2,250 / 2,384 | 4.03 / 1.96 | 2.54 / 2.84 | 202× / 397× |
| hard_smact | 1,024 | 10,656 / 10,701 | 38,646 / 37,857 | 36.6 / 32.6 | 26.1 / 27.5 | 291× / 329× |
| hard_smact | 10,000 | 101,886 / 99,065 | 369,847 / 364,850 | 389 / 360 | 268 / 236 | 262× / 275× |

怎么读这张表 · How to read it:

* **realistic**（MatterGen 风格的组成）：Rust 比上游快约 8–32 倍。n = 64 就是默认配置下一轮 RL 的批量；这时上游的大头是开进程池，节点核数越多开销越大，所以在多核 GPU 节点上差距只会更大（本文没有在那种机器上实测）。
* **hard_smact**（4–6 元、多价态元素）：Rust 快约 200–400 倍。SMACT 的 Python 实现枚举全部氧化态组合，组合数随元素数指数增长；Rust 找到第一个合格组合就停，并用电荷上下界剪枝。
* Rust 一列里大约一半到三分之二的时间花在 “打包”：把 pymatgen `Structure` 的晶格、分数坐标和原子序数读成数组。这是 Python 属性访问，Rust 帮不上，所以 4 线程只比 1 线程快一点（单线程的数字在 JSON 里）。“Rust 总时间 − 打包” 也不全是内核：其中还有逐个结构的 `is_ordered` 与周期性检查（同样是 Python 属性访问，n = 10,000 时约 40–80 ms）。数组层面的内核本身（LLL、求逆、距离、SMACT）在 n = 10,000 时只要约 20–50 ms，只占 Rust 总时间的 10–15% 左右（各项分开计时，小批量时有噪声）。
* 小批量（n = 64）的数字只有几毫秒，抖动较大，两个 NumPy 版本之间的差别主要是噪声。首次调用还有约 20 ms 的一次性 BLAS 求和顺序校准，不在表里（中位数把它排除了）。
* 一轮 RL 的墙钟时间仍由 GPU 采样、微调和性质评估主导（§9.1）。这里省下的是每轮几十到几百毫秒的 CPU 时间。离线筛查 10,000 个 MatterGen 风格的结构约省 4 秒（4.6 / 3.8 秒 → 0.3 秒）；只有成千上万个含很多多价态元素的结构才省到分钟级（10,000 个：约 100 秒 → 0.4 秒）。

**EN** · `matinvent-rs/bench/bench_invalid_filter.py` times `invalid_filter`'s mask three ways on the same structures: upstream as is (two `cpu_count()`-sized process pools), the same Python code without the pools, and Rust (`matinvent_rs.invalid_filter_mask_from_structures`; the pipeline's dispatch also calls `matinvent_rs.supports()` on every structure first, which adds roughly 10–20% to the Rust column and is not included). Each cell is "NumPy 1.26.4 / NumPy 2.1.3", in milliseconds; n ≤ 1024 is the median of 3 runs, n = 10,000 a single run. The machine is the cloud sandbox used for this work (x86-64, 4 cores, Python 3.12), **not** a GPU node, so trust the ratios more than the absolute times. After each set of timings, the script asserts that the masks the variants returned are identical element by element (Rust with 1 and 4 threads). Raw data: `matinvent-rs/bench/results_np1.json` and `results_np2.json`.

* **realistic** (MatterGen-like compositions): Rust is about 8–32× faster than upstream. n = 64 is one RL loop's batch under the default config; there the upstream cost is mostly starting the process pools, which grows with the core count, so on a many-core GPU node the gap should be larger (not measured here).
* **hard_smact** (4–6 elements, multivalent): about 200–400× faster. SMACT's Python implementation enumerates every combination of oxidation states, which grows exponentially with the number of elements; Rust stops at the first valid combination and prunes with charge bounds.
* Roughly half to two thirds of the Rust column is "packing": reading the lattices, fractional coordinates and atomic numbers out of pymatgen `Structure` objects. That is Python attribute access Rust cannot speed up, which is why 4 threads are only slightly faster than 1 (single-thread numbers are in the JSON). The Rust total minus packing is not all kernel time either: it also includes the per-structure `is_ordered` and periodicity checks (again Python attribute access, about 40–80 ms at n = 10,000). The array-level kernels themselves (LLL, inverses, distances, SMACT) take only about 20–50 ms at n = 10,000, only about 10–15% of the Rust total (each part timed separately, so small batches are noisy).
* At n = 64 the numbers are a few milliseconds and noisy; the differences between the two NumPy versions there are mostly noise. The first call also pays a one-off ~20 ms BLAS-order calibration, which the medians exclude.
* An RL loop's wall-clock is still dominated by GPU sampling, fine-tuning and property evaluation (§9.1). What this saves is tens to hundreds of milliseconds of CPU time per loop. An offline screen of 10,000 MatterGen-like structures saves about 4 s (4.6 / 3.8 s → 0.3 s); it reaches minutes only for thousands of structures with many multivalent elements (10,000: about 100 s → 0.4 s).

### 9.5 下一步 · Next targets

最值得继续移植的 CPU 热点是 SUN 判定里的 pymatgen `StructureMatcher`（新颖性要与参考集同组成的所有结构比对）。它涉及晶格约化、超胞映射和容差匹配，数值一致性的验证成本远高于本次的两个函数，建议单独立项并先在真实 MatterGen 样本上 profile。

**EN** · The next CPU hotspot worth porting is pymatgen's `StructureMatcher` inside the SUN evaluation (novelty compares against every reference structure of the same composition). It involves lattice reduction, supercell mapping and tolerance matching, so proving numerical equivalence costs far more than for the two functions here; it deserves its own project, profiled on real MatterGen samples first.

---

## 10. 怎么跑 · How to run

```bash
# 1) 上游环境 · upstream environment (GPU, CUDA ≥ 11)
bash scripts/uv_install.sh && source .venv/bin/activate

# 2) 可选：Rust 内核 · optional Rust kernels (needs a Rust toolchain)
#    uv 建的 .venv 里没有 pip · the uv-built .venv has no pip
uv pip install maturin
cd matinvent-rs && maturin develop --release --uv && cd ..
#    conda 环境 · conda env:  pip install maturin && cd matinvent-rs && maturin develop --release
#    关闭 · disable at runtime:  MATINVENT_RS=0 python -u main.py ...

# 3) 跑 RL · run RL
python -u main.py expname=test pipeline=mat_invent model=mattergen reward=hhi logger=csv

# 4) 测试 · tests (CPU only)
uv pip install pytest            # 或 · or: pip install pytest
pytest -q --rootdir=. matinvent-rs/tests tests
```

**引用 · Citation**

```bibtex
@article{chen2026matinvent,
  title   = {Accelerating inverse materials design using generative diffusion models with reinforcement learning},
  author  = {Chen, Junwu and Guo, Jeff and Fako, Edvin and Schwaller, Philippe},
  journal = {Nature Machine Intelligence},
  volume  = {8},
  pages   = {1812--1822},
  year    = {2026},
  doi     = {10.1038/s42256-026-01334-5}
}
```
