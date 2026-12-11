# Project Proposal | 研究提案

# Spectral Siren Cosmology with Simulation-Based Inference: Inferring the Hubble Constant from Binary Black Hole Populations

## 基于模拟推断的谱标准汽笛宇宙学：利用双黑洞质量谱测量哈勃常数 $H_0$

- **课程（Course）**：《宇宙学与星系形成》（*Cosmology and Galaxy Formation*，参考教材：M. Pettini, *Introduction to Cosmology*）
- **研究方向（Research Area）**：Observational Cosmology, Gravitational-Wave Standard Sirens, Simulation-Based Inference
- **团队规模（Team Size）**：1 人独立完成
- **推进方式（Pacing & Scope）**：不设硬性工期上限，按 Phase 1–5 质量门控分阶段递进推进（兼顾课程汇报主线与研究级完备性）
- **计算环境（Compute Environment）**：Apple M4（10-core CPU, 16 GB 统一内存）
- **关键词（Keywords）**：Gravitational Waves, Spectral Sirens, Hubble Constant, Simulation-Based Inference, Hierarchical Bayesian Inference, DeepSets, Set Transformer, Normalizing Flows

---

## 1. 摘要（Abstract）

测量宇宙当前的膨胀速率——哈勃常数 $H_0$——是现代宇宙学的核心问题之一。早期宇宙（CMB）与晚期宇宙（Ia 型超新星距离阶梯）测量结果之间的“哈勃张力”（Hubble Tension）促使学界寻找完全独立于电磁波段的新宇宙学探针。引力波双黑洞（Binary Black Hole, BBH）并合事件能够直接给出光度距离 $d_L$，被称为“标准汽笛”（Standard Sirens）；然而绝大多数 BBH 并合没有电磁对应体，无法直接获得光谱红移 $z$。

**谱标准汽笛（Spectral Sirens）**利用源系（source-frame）双黑洞质量分布中的特征结构（例如约 $35\ M_\odot$ 处的质量峰、约 $10\ M_\odot$ 处低质量结构以及高/低质量截断），通过探测器系观测质量 $m^{\mathrm{det}} = (1+z)m^{\mathrm{src}}$ 的红移拉伸效应，在不依赖电磁对应体和星系巡天星表的情况下，从总体统计上同时约束宇宙学参数 $H_0$ 与黑洞种群参数。

针对传统分层贝叶斯推断（Hierarchical Bayesian Inference, HBI）在事件数量增加与种群维度升高时似然评估及选择效应蒙特卡洛积分计算开销急剧上升的问题，本项目在不设工期上限的前提下，拟构建一个从低维严格验证逐步递进至研究级完备度的**前向物理模拟与神经后验估计（Neural Posterior Estimation, NPE）**框架：
1. **可配置物理前向模拟器**：支持平坦 $\Lambda\mathrm{CDM}$（自由 $H_0$、$\Omega_m$）及修正引力波传播（$\Xi_0$）；包含严格截断归一化的 Power-Law + Peak（含可开关的低质量平滑过渡 $\delta_m$）与 Broken Power-Law + 2 Peaks 质量谱、带有限红移上限 $z_{\max}$ 稳定性检验的并合率红移演化、经 O4a 官方软件注入（software injections）校准的信噪比（SNR）选择效应，以及显式参数化的单事件测量噪声核；
2. **同口径渐进式推断与架构谱系**：构建与模拟器严格共享同一固定 $N$ 条件似然的 HBI 基准（从 2D 精确网格积分递进至 4D+ 蒙特卡洛/MCMC 分层似然），并与置换不变的 **DeepSets**、**Set Transformer** 编码器 + 条件神经样条流（Conditional Neural Spline Flow, NSF）以及手工摘要特征基线（XGBoost 点估计、Summary + Flow）在同等校准检验下展开公平对照；
3. **系统性验证与天体物理应用研究**：覆盖按 $N$ 分层的基于模拟的校准检验（SBC）与经验覆盖度、质量峰 vs. 质量截断约束来源消融、样本量标度律（$N_{\mathrm{obs}} = 50 \to 1000$）与子集重组误差边界核查、质量谱红移演化（$\mu_m(z)$）与模型形状失配压力测试、$(\Omega_m, \Xi_0)$ 扩展推断，以及 **GWTC-5.0** 真实目录（覆盖 O1–O4b、全部候选事件清单与可用 PE 样本审计）的分级实证检验。

---

## 2. 科学背景与课程衔接（Scientific Background & Course Alignment）

### 2.1 与课程核心内容的对应关系

本课题直接呼应课程讲义（M. Pettini, *Introduction to Cosmology*）中的三条主线：

- **Lecture 5（宇宙学红移与距离定义）**：在平坦 $\Lambda\mathrm{CDM}$ 宇宙中，光度距离 $d_L$ 是宇宙学参数 $(H_0, \Omega_m)$ 与红移 $z$ 的函数：
  $$d_L(z; H_0, \Omega_m) = \frac{c(1+z)}{H_0} \int_0^z \frac{\mathrm{d}z'}{\sqrt{\Omega_m(1+z')^3 + (1 - \Omega_m)}} = \frac{c}{H_0}\,\tilde{d}_L(z; \Omega_m)$$
- **Lecture 6（Ia 型超新星哈勃图）**：Ia 型超新星通过经验光变曲线标定成为“标准烛光”，绘制 $d_L\text{–}z$ 关系（哈勃图）。类比之下，致密双星引力波波形的振幅与频率演化直接编码了绝对光度距离 $d_L$，无需宇宙距离阶梯标定，因此被称为“标准汽笛”。
- **Lecture 17（宇宙距离阶梯与哈勃张力）**：Planck 卫星对 CMB 的观测给出 $H_0 \approx 67.4\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$，而基于造父变星与 Ia 型超新星的 SH0ES 距离阶梯给出 $H_0 \approx 73.0 \pm 1.04\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$。建立独立的 $H_0$ 测量方法对于检验该张力是否源自新物理至关重要。

### 2.2 没有红移的哈勃图：谱标准汽笛机制与简并结构

引力波标准汽笛获取红移的三条主要路径为：
1. **亮汽笛（Bright Sirens）**：借助千新星等电磁对应体确定宿主星系红移（如 GW170817），精度高但样本极稀少；
2. **暗汽笛 + 星系表（Catalog Dark Sirens）**：在引力波三维定位体积内对星系表（如 GLADE+、DES-Y6）做统计交叉匹配，但受限于高红移星表的完备度；
3. **谱标准汽笛（Spectral Sirens）**（Ezquiaga & Holz 2022）：仅利用引力波自身数据。探测器测得的是被宇宙膨胀红移拉伸的质量：
   $$m_i^{\mathrm{det}} = (1 + z)\, m_i^{\mathrm{src}}, \qquad i \in \{1, 2\}$$
   若所有双黑洞共享具有物理特征尺度的源系质量分布（如对不稳定超新星脉冲效应等物理过程导致的 $\sim 35\ M_\odot$ 峰或质量截断），则观测质量分布相对于源系特征的平移直接编码了总体红移分布；再与测得的 $d_L$ 联立，即可约束 $H_0$。

**核心物理简并方向与打破机制**：在固定观测到的探测器系峰质量 $m_{\mathrm{peak}}^{\mathrm{det}} = (1+z)\mu_m$ 与光度距离 $d_L$ 下，因平坦 $\Lambda\mathrm{CDM}$ 中无量纲光度距离 $\tilde{d}_L(z;\Omega_m)$ 随 $z$ 单调递增，低红移处满足：

$$H_0 \simeq \frac{c}{d_L}\left(\frac{m_{\mathrm{peak}}^{\mathrm{det}}}{\mu_m} - 1\right)$$

源系质量峰 $\mu_m$ 越大，意味着所需的源红移 $z$ 越小；在固定 $d_L$ 下，更小的 $z$ 要求**更小**的 $H_0$（对所有 $z>0$ 均有 $\partial H_0 / \partial \mu_m < 0$）。因此，**在给定观测质量与距离时，$H_0$ 与 $\mu_m$ 沿负相关（反相关）方向简并**。将同一关系按 $d_L$ 展开至二阶：

$$m_{\mathrm{peak}}^{\mathrm{det}}(d_L) = \mu_m + \frac{\mu_m H_0}{c}\,d_L + \frac{\mu_m H_0^2(3\Omega_m - 4)}{4c^2}\,d_L^2 + \mathcal{O}(d_L^3)$$

上式清晰揭示了简并打破的两个层次：
- **线性哈勃流杠杆臂**：若源系质量峰 $\mu_m$ 稳定且目录覆盖从近邻到较远距离的足够宽 $d_L$ 跨度，则 $m_{\mathrm{peak}}^{\mathrm{det}}(d_L)$ 的零距离截距（$d_L \to 0$）锚定 $\mu_m$，线性斜率 $\mu_m H_0 / c$ 原则上即可直接解耦 $H_0$ 与 $\mu_m$；
- **非线性曲率、多特征与演化的角色**：更宽红移跨度上 $d_L(z)$ 的非线性曲率以及质量谱中的多特征（如 $\sim 10\ M_\odot$ 峰、$\sim 35\ M_\odot$ 峰与上下截断）共同收紧联合后验并进一步约束 $\Omega_m$；反之，若质量峰随红移线性演化 $\mu_m(z) = \mu_{m,0} + \gamma z$，则低红移关系变为 $m_{\mathrm{peak}}^{\mathrm{det}}(d_L) \simeq \mu_{m,0} + \frac{(\mu_{m,0}+\gamma)H_0}{c}\,d_L$——在低红移、截距稳定且质量峰主导推断的极限下，线性斜率将 $H_0$ 与演化斜率 $\gamma$ 直接简并（此时静态模型会把 $\gamma > 0$ 误读为偏大的 $H_0$），更一般的多特征/高红移演化情况则需依靠全似然数值检验来界定偏差符号与幅度。

### 2.3 相关研究现状

- **Ezquiaga & Holz (2022)** 系统论证了利用致密双星完整质量谱（低质量端、对不稳定质量间隙、质量峰）独立测量宇宙膨胀历史 $H(z)$（其中 $H_0 = H(0)$）的可行性，并剖析了特征演化的潜在偏差。
- **Leyde, Green, Toubiana & Gair (2024)**（`arXiv:2311.12093`, *PRD* 109, 064056）率先将**神经后验估计（NPE）**与**子集重组（Subpopulation Recombination）**引入引力波种群与暗汽笛宇宙学推断，证明该方法可自动编码选择效应，在 Toy 暗汽笛基准上单次推断耗时**数分钟**，且在事件数超过约 **600 个** 后性能开始出现退化。
- **Stachurski, Messenger & Hendry (2024, CosmoFlow)**（*PRD* 109, 123547）将归一化流用于结合星系表的暗汽笛分布建模，在 O1–O3 观测到的 **42 个 BBH 事件** 上实现了 $\mathcal{O}(1)$ 秒量级的 $H_0$ 后验评估。
- **Agarwal et al. (2025, Blinded-MDC)**（*ApJ* 987, 47）在其特定的盲测模拟目录设定下表明：若真实 BBH 质量谱随红移演化而分析模型假设其静态，可在 $H_0$ 推断中引入约 $1.5\sigma$ 的系统偏差（具体偏差符号与量级取决于演化形式与种群特征）。
- **GWTC-4.0 宇宙学与谱标准汽笛分析**：
  - **Magaña Hernandez & Palmese (2025, `arXiv:2509.03607`)** 在 $H_0 \in [20, 220]\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$ 均匀先验下，分析了 GWTC-4.0 中满足 $\mathrm{FAR} < 1\ \mathrm{yr}^{-1}$ 的 **152 个 BBH**（共 153 个高置信 BBH，剔除波形系统误差较大的超高双星质量事件 GW231123），给出 68% 可信区间：**纯 BBH 谱标准汽笛**结果在 Power-Law + Peak 下为 $H_0 = 78^{+93}_{-33}\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$，Broken Power-Law + 2 Peaks 下为 $66^{+48}_{-32}$，高斯过程非参数模型下为 $61^{+29}_{-13}$；**联合亮汽笛 GW170817 后**分别为 $73^{+16}_{-8}$（相对精度 **17%**）、$70^{+12}_{-6}$（**13%**）与 $69^{+7}_{-6}$（**10%**）。论文同时指出单峰 Power-Law + Peak 模型已不能很好地拟合 GWTC-4.0 的双黑洞质量谱。
  - **Abac et al. (LVK Collaboration, 2026, *ApJL* 1007, L17 / `arXiv:2509.04348`)** 采用 $\mathrm{FAR} < 0.25\ \mathrm{yr}^{-1}$ 筛选 O1–O4a 的 **142 个致密双星候选体（含 137 个 BBH 及 5 个含中子星候选体）**：在联合 GLADE+ 星表与 GW170817 下得到 $H_0 = 75.4^{+12.8}_{-9.1}\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$（68.3% CI），并对传播指数 $n$ 边缘化后测得修正引力波传播参数 $\Xi_0 = 1.4^{+1.0}_{-0.4}$（宽 $H_0$ 先验）；其附录亦给出 **137 个 BBH 纯谱标准汽笛**基准（Power-Law + Peak 下为 $H_0 = 112.7^{+51.0}_{-35.9}\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$）。
- **GWTC-5.0 进展与本项目数据选型说明**：LVK 合作组于 2026 年 5 月 26 日发布 GWTC-5.0 宇宙学分析，并于 8 月 4 日更新至 v2（`arXiv:2605.27227v2`），利用截至 O4b 的 236 个引力波源联合 DES-Y6 与 GW170817 给出 $H_0 = 71.7^{+9.4}_{-7.5}\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$。本项目改用官方 **GWTC-5.0** 作为真实目录验证对象，保留 GWTC-4.0 论文结果作为外部文献对照。真实目录目标样本按已确定规则纳入候选数据发布中的全部 1,886 个候选事件，并把 FAR < 1 yr$^{-1}$ 与 FAR < 0.25 yr$^{-1}$ 作为敏感性审计标记，而不是预先静默筛选。

---

## 3. 研究目标、假设与范围界定（Objectives, Hypotheses & Scope）

### 研究问题与目标（Research Objectives）

1. **Q1（渐进式同口径后验恢复与校准）**：在统一的观测事件向量 $x_i = (\ln \mathcal{M}_c^{\mathrm{obs}}, q^{\mathrm{obs}}, \ln d_L^{\mathrm{obs}}, \sigma_{\ln d_L, i})$ 设定下，NPE 能否从 2D $(H_0, \mu_m)$ 递进至 4D $(H_0, \mu_m, \alpha, \kappa)$、全 Power-Law + Peak 种群参数及扩展宇宙学参数 $(\Omega_m, \Xi_0)$，在所有维度上与共享同一固定 $N$ 条件似然的 HBI 基准保持一致，并通过按 $N$ 分层的基于模拟的校准检验（SBC）与经验覆盖度测试？
2. **Q2（质量特征消融与表征学习公平对比）**：
   - **(a) 物理约束灵敏度与交叉消融**：在给定种群、先验与选择规则下，放开质量上下截断 $(m_{\min}, m_{\max})$ 或引入低质量平滑开启 $\delta_m$ 会使 $H_0$ 的 68% 可信区间宽度与相对先验的期望信息增益（KL 散度）变化多少？通过“有峰/无峰 $\times$ 固定/自由截断”的 $2\times 2$ 匹配模型交叉模拟，质量峰、截断边界与二者交互效应分别如何贡献约束？
   - **(b) 表征能力对照**：在**均通过校准检验、覆盖度可比**的前提下，置换不变的深度集合编码器（DeepSets 与基于自注意力池化的 Set Transformer）相比人工构造的分箱/矩摘要特征（Summary + Flow；XGBoost 单独作点估计对比）能否保留更多联合信息并提升真值处对数后验密度、收窄可信区间？
3. **Q3（样本量标度律、子集重组边界与哈勃张力前景）**：随着观测事件数从 $N_{\mathrm{obs}} = 50 \to 100 \to 300 \to 600 \to 1000$ 增长，$\sigma_{H_0}/H_0$ 如何标度？直接训练大样本模型与子集重组方案在 $N = 600$ 及 $1000$ 处的近似误差累积与校准边界如何？若将 Planck（$67.4$）与 SH0ES（$73.0$）当作固定参考值并近似高斯后验，纯谱标准汽笛在名义 $3\sigma$ 水平区分二者要求 $\sigma_{H_0} \lesssim (73.0 - 67.4)/3 \simeq 1.87\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$（约 $2.7\%$；若将 SH0ES 测量误差 $\pm 1.04$ 纳入平方和则要求 $\sigma_{H_0} \lesssim 1.55\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$，约 $2.2\%$）。在设定的 O4a 灵敏度与种群假设下，若 $N=1000$ 仍未达到该阈值，实测精度及达成该精度所需的外推事件数与探测条件是什么？
4. **Q4（天体物理系统误差与质量谱形状失配边界）**：当真实宇宙中黑洞质量峰在有效探测红移内随红移演化（$\mu_m(z) = \mu_{m,0} + \gamma z$）而分析模型假设静态时，在“固定质量截断”、“放开质量截断”与“截断共演化”三种设定下分别产生多大的 $H_0$ 系统偏移？当把演化参数 $\gamma$ 纳入联合推断，或当真实种群为双峰/含峰而分析模型误设为单峰/无峰时，偏差与精度如何权衡？
5. **Q5（GWTC-5.0 真实目录独立基准、选择审计与跨轮次推断）**：在保留全部候选事件清单的前提下，利用官方逐事件联合后验样本建立独立的**事件样本 HBI 基准**，再与同一事件集合、先验和选择规则下的“摘要 HBI”及“摘要 NPE”比较。三方结果只有在共同可用事件样本、逐事件 PE 后验、选择效率和校准门控全部满足时才解释。FAR < 1 yr$^{-1}$ 与 FAR < 0.25 yr$^{-1}$ 仅作为敏感性审计，且按 O1/O2 SNR 与 O3/O4a/O4b 搜索元数据分别记录。

> [!NOTE]
> **范围界定（Scope Boundaries）**
> 本项目聚焦于引力波谱标准汽笛的物理建模、统计校准与基于模拟的机器学习推断：单事件前向模拟层采用经过 O4a（及 O1–O3 历史轮次）公开软件注入灵敏度校准的解析/半解析选择函数与参数化单事件观测噪声模型，而非从头搭建时域应变注入与 `Bilby` 全波形单事件贝叶斯采样管道；但在真实目录验证阶段，直接读取官方公开的逐事件后验样本与 $\pi_{\mathrm{PE}}$ 先验构建独立的事后重加权 HBI 基准。因此，**同口径模拟 HBI 验证、按 $N$ 分层的二项校准、$2\times 2$ 质量特征交叉消融、集合表征对比、大样本标度律与系统误差边界定量刻画**构成本项目的核心科学交付物；在 GWTC-5.0 上的工作以 **候选清单完整性、O4a+O4b 选择效率核查、真实/模拟域偏移审计及三方 HBI/NPE 基准对照为前置门控**。若逐事件 PE 或选择效率数据缺失，保留 manifest 和缺失原因，并关闭真实目录表征结论。

---

## 4. 前向物理模拟器与数据设计（Forward Simulator & Datasets）

### 4.1 宇宙学与种群生成模型（Generative Model）

采用平坦 $\Lambda\mathrm{CDM}$ 背景宇宙学；并在扩展模型中纳入修正引力波传播参数 $\Xi_0$（条件固定典型斜率指数 $n = 1.91$，区别于 LVK 对 $n$ 边缘化的设定）：

$$d_L^{\mathrm{GW}}(z) = d_L^{\mathrm{EM}}(z)\left[\Xi_0 + (1 - \Xi_0)(1 + z)^{-n}\right]$$

在修正引力波传播模型下，**引力波信噪比计算、光度距离观测值生成与选择效率校准均采用 $d_L^{\mathrm{GW}}(z)$**，而共动体积元 $\mathrm{d}V_c/\mathrm{d}z$、时间膨胀因子 $(1+z)^{-1}$ 与源红移 $z$ 的关系仍由背景 $\Lambda\mathrm{CDM}$ 宇宙学给出。

双黑洞源系主星质量 $m_1^{\mathrm{src}} \in [m_{\min}, m_{\max}]$ 首先构建截断且独立归一化的 **Power-Law + Peak（含可开关低质量平滑函数）** 基准模型：

$$p(m_1^{\mathrm{src}} \mid \Lambda_m) = \frac{1}{Z_m}\Big[(1 - \lambda_{\mathrm{peak}})\,\mathcal{P}_{[m_{\min}, m_{\max}]}(m_1^{\mathrm{src}} \mid -\alpha) + \lambda_{\mathrm{peak}}\,\mathcal{N}_{[m_{\min}, m_{\max}]}(m_1^{\mathrm{src}} \mid \mu_m, \sigma_m)\Big]\, S(m_1^{\mathrm{src}} \mid m_{\min}, \delta_m)$$

其中：
- 幂律分布 $\mathcal{P}_{[m_{\min}, m_{\max}]}(m_1 \mid -\alpha)$ 与高斯分布 $\mathcal{N}_{[m_{\min}, m_{\max}]}(m_1 \mid \mu_m, \sigma_m)$ 均在 $[m_{\min}, m_{\max}]$ 区间内截断并各自归一化后再按 $(1-\lambda_{\mathrm{peak}}, \lambda_{\mathrm{peak}})$ 混合，避免角点参数处尾部溢出导致总概率权重失真；
- $S(m_1 \mid m_{\min}, \delta_m)$ 为 Talbot & Thrane (2018) 标准低质量平滑开启函数（$\delta_m = 0$ 时退化为硬截断，用于定量评估边界平滑与硬截断对 $H_0$ 标尺的影响）；$Z_m$ 为一维数值归一化常数；
- **联合质量密度口径说明**：项目模拟基准采用条件质量比形式 $p(m_1^{\mathrm{src}},q) = p(m_1^{\mathrm{src}})\,p(q \mid m_1^{\mathrm{src}}, \beta_q)$（其中 $p(q \mid m_1^{\mathrm{src}}, \beta_q) \propto q^{\beta_q}$ 截断归一化于 $[m_{\min}/m_1^{\mathrm{src}}, 1]$，与 LVK Power-Law + Peak 构造一致）。换到双质量坐标时，$p(m_1^{\mathrm{src}},m_2^{\mathrm{src}})=p(m_1^{\mathrm{src}},q)/m_1^{\mathrm{src}}$，其中 $q=m_2^{\mathrm{src}}/m_1^{\mathrm{src}}$。而 Magaña Hernandez & Palmese (2025) 式（5）–（6）采用共同质量函数配对模型 $p(m_1, m_2) \propto p_{\mathrm{BH}}(m_1)p_{\mathrm{BH}}(m_2)q^\beta$（次星同样携带质量峰），且放开 $\Omega_m \sim \mathcal{U}(0, 1)$ 并报后验众数（MAP）。因此 Exp 6 在对比该文献时增设专门的**文献对齐复算配置**，再逐项替换为项目设定。
- 为开展质量谱模型失配测试及真实 GWTC-5.0 对照，另实现 **Broken Power-Law + 2 Peaks** 模型（含约 $10\ M_\odot$ 与 $\sim 35\ M_\odot$ 双峰结构与折断幂律斜率 $\alpha_1, \alpha_2, m_{\mathrm{break}}$）以及无峰纯截断幂律对照模型（用于 Exp 3 $2\times 2$ 交叉消融）。

**并合率红移分布与有限红移上限 $z_{\max}$**：探测器系单位时间的并合红移分布为：

$$\frac{\mathrm{d}N}{\mathrm{d}z\,\mathrm{d}t_{\mathrm{det}}} \propto \frac{1}{1+z}\frac{\mathrm{d}V_c}{\mathrm{d}z}(1+z)^\kappa, \qquad z \in [0, z_{\max}]$$

在平坦 $\Lambda\mathrm{CDM}$ 中，高红移处 $\mathrm{d}V_c/\mathrm{d}z \propto (1+z)^{-3/2}$，未筛选的红移密度尾部正比于 $(1+z)^{\kappa - 5/2}$。当 $\kappa \ge 1.5$ 时（覆盖先验 $\kappa \in [0, 5]$ 中大部分区间），无穷区间 $[0, \infty)$ 上的积分发散。此外，由于带噪判据 $\rho_{\mathrm{obs}} = \rho_{\mathrm{opt}} + \mathcal{N}(0, 1)$ 具有无限高斯尾部，任何有限红移之外形式上仍有非零探测概率，不存在绝对截断红移。因此本模型将**有限红移上限 $z_{\max}$ 显式作为种群生成模型边界条件**，并采用分阶段策略：基线与 Stage C 使用 $z_{\max}=4$，宽先验及 Exp 6 使用 $z_{\max}=6$，Exp 7 使用 $z_{\max}=8$，尾部审计上限延伸至 $z=10$。Phase 1 及 Exp 3 / Exp 7 重点针对**最有利探测的高信号先验角点**——即**大 $H_0$（如 $120$ 或 $220$）、小 $\Xi_0$（如 $0.3$）、大质量 $m_1 = m_{\max}$、正对倾角 $\Theta = 1$ 且高 $\kappa = 5.0$**（因为固定 $z$ 下 $d_L \propto 1/H_0$ 且小 $\Xi_0$ 进一步压低 $d_L^{\mathrm{GW}}$）——检验各阶段越界探测尾部占比以及 $H_0$ / 扩展参数后验分位数漂移是否满足预设数值容差（相对于后验标准差与蒙特卡洛误差）。旧的 $z_{\max}=3\to4$ 单一切点仅作为失败诊断保留，不作为宽先验或 Exp 7 的放行条件。抽样时采用按高红移尾型构造的提议分布或重要性重采样，避免高 $\kappa$ 下拒绝抽样效率塌缩。

**分阶段参数空间递进设计（Stage A → Stage D）**：

| 参数 | 物理含义 | Stage A（2D 基准） | Stage B（4D 核心） | Stage B'（截断消融） | Stage C（全参数 + 扩展物理） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $H_0$ | 哈勃常数 $[\mathrm{km\,s^{-1}\,Mpc^{-1}}]$ | $\mathcal{U}(40, 120)$ | $\mathcal{U}(40, 120)$ | $\mathcal{U}(40, 120)$ | $\mathcal{U}(40, 120)$（GWTC-5.0 审计另记录宽先验 $\mathcal{U}(20, 220)$） |
| $\mu_m$ | 源系高斯质量峰中心 $[M_\odot]$ | $\mathcal{U}(25, 45)$ | $\mathcal{U}(25, 45)$ | $\mathcal{U}(25, 45)$ | $\mathcal{U}(25, 45)$ |
| $\alpha$ | 源系主星质量幂律斜率 | 固定 $3.4$ | $\mathcal{U}(1.5, 5.0)$ | $\mathcal{U}(1.5, 5.0)$ | $\mathcal{U}(1.5, 5.0)$ |
| $\kappa$ | 并合率红移演化幂律指数 | 固定 $2.7$ | $\mathcal{U}(0.0, 5.0)$ | $\mathcal{U}(0.0, 5.0)$ | $\mathcal{U}(0.0, 5.0)$ |
| $\lambda_{\mathrm{peak}}$ | 高斯峰权重比例 | 固定 $0.04$ | 固定 $0.04$ | 对照 $0.0$ / 固定 $0.04$ | $\mathcal{U}(0.01, 0.25)$ |
| $\sigma_m$ | 高斯峰标准差 $[M_\odot]$ | 固定 $3.5$ | 固定 $3.5$ | 固定 $3.5$ | $\mathcal{U}(1.5, 8.0)$ |
| $m_{\min}$ | 质量下限 $[M_\odot]$ | 固定 $5.0$ | 固定 $5.0$ | 对照固定 / $\mathcal{U}(3.0, 10.0)$ | $\mathcal{U}(3.0, 10.0)$ |
| $m_{\max}$ | 质量上限 $[M_\odot]$ | 固定 $85.0$ | 固定 $85.0$ | 对照固定 / $\mathcal{U}(60.0, 110.0)$ | $\mathcal{U}(60.0, 110.0)$ |
| $\delta_m$ | 低质量平滑开启尺度 $[M_\odot]$ | 固定 $0.0$ | 固定 $0.0$ | 对照 $0.0$ / $\mathcal{U}(0.0, 8.0)$ | $\mathcal{U}(0.0, 8.0)$ |
| $\beta_q$ | 质量比幂律指数 | 固定 $1.1$ | 固定 $1.1$ | 固定 $1.1$ | $\mathcal{U}(-1.0, 4.0)$ |
| $\gamma$ | 质量峰红移演化斜率 $[M_\odot]$ | $0$ | $0$ | $0$ | Exp 5 专测（受有效探测红移区间约束，保证 $\mu_m(z)\in[m_{\min}, m_{\max}]$） |
| $\Omega_m, \Xi_0$ | 物质密度 / 修正引力波传播 | $0.315,\; 1.0$ | $0.315,\; 1.0$ | $0.315,\; 1.0$ | Exp 7 专测：$\Omega_m \sim \mathcal{U}(0.15, 0.50)$，$\Xi_0 \sim \mathcal{U}(0.3, 3.0)$（固定 $n=1.91$） |

*(注：Stage D 在 Broken Power-Law + 2 Peaks 质量谱下设置双峰位置 $\mu_{m,1} \sim \mathcal{U}(7, 14)\ M_\odot$、$\mu_{m,2} \sim \mathcal{U}(25, 45)\ M_\odot$、折断斜率 $\alpha_1, \alpha_2$ 与折断点 $m_{\mathrm{break}}$，同时支持 $H_0 \in [20, 220]$ 宽先验训练以对标真实目录。在 Exp 5 演化测试中，为防止无约束线性形式 $\mu_m(z)=\mu_{m,0}+\gamma z$ 在高红移处跑出 $[m_{\min}, m_{\max}]$ 失去物理峰位意义，限定演化斜率范围或采用有界饱和演化形式 $\mu_m(z) = \mu_{m,0} + \gamma\,\frac{z}{1+z}$，确保有效探测红移内峰位始终严格处于质量区间内部。)*

### 4.2 观测选择效应、测量噪声与条件似然口径

1. **单轮次与跨轮次选择函数校准**：
   - **单轮次（O4a 基准）**：对每个源抽样各向同性投影几何因子 $\Theta \in [0, 1]$（Finn–Chernoff 分布），计算探测器系啁啾质量 $\mathcal{M}_c^{\mathrm{det}} = (1+z)\mathcal{M}_c^{\mathrm{src}}$、光度距离 $d_L$（扩展引力下为 $d_L^{\mathrm{GW}}$）与最优化信噪比 $\rho_{\mathrm{opt}}(\mathcal{M}_c^{\mathrm{det}}, q, d_L, \Theta)$（含大质量并合频率截断衰减）。观测信噪比 $\rho_{\mathrm{obs}} = \rho_{\mathrm{opt}} + \epsilon_\rho$（$\epsilon_\rho \sim \mathcal{N}(0, 1)$），当 $\rho_{\mathrm{obs}} \ge \rho_{\mathrm{th}}$（$\rho_{\mathrm{th}} = 8$）时判定为探测（$\mathrm{det}$），并与 LVK 公开的 **O4a 软件注入灵敏度数据集**（`zenodo.org/records/16740117`）直接核对探测效率 $P_{\mathrm{det}}(\mathcal{M}_c^{\mathrm{det}}, q, d_L)$。
   - **跨轮次（O1–O4a 扩展）**：在 **O1–O4 累积灵敏度数据集**（`zenodo.org/records/16740128`）中，O1 与 O2 采用半解析网络 SNR 门槛，而 O3 与 O4a 采用真实搜索管线注入 FAR 门槛（文件同时提供注入抽样密度与混合权重）。跨轮次模拟与真实推断必须严格使用同一入选规则：若对比 $\mathrm{FAR} < 1\ \mathrm{yr}^{-1}$ 与 $\mathrm{FAR} < 0.25\ \mathrm{yr}^{-1}$ 两种目录门槛，须分别为其构造各自对应的探测效率曲线 $P_{\mathrm{det}, r}(\Lambda)$。
2. **显式参数化观测噪声核**：对通过探测门槛的事件，按显式条件测量噪声核 $p_r(x_i \mid \mathcal{M}_c^{\mathrm{det}}, q, d_L, \Theta, \rho_{\mathrm{obs}})$ 抽样单事件观测向量：
   $$x_i = \left(\ln \mathcal{M}_c^{\mathrm{obs}},\; q^{\mathrm{obs}},\; \ln d_L^{\mathrm{obs}},\; \sigma_{\ln d_L, i}\right)$$
   其中 $\sigma_{\ln \mathcal{M}_c, i} \propto 1/\rho_{\mathrm{obs}}$，$\sigma_{q, i}$ 随 $\rho_{\mathrm{obs}}$ 与 $q$ 变化并截断在物理边界 $(0, 1]$，而 $\sigma_{\ln d_L, i}$ 显式编码由 $\Theta$ 与 $\rho_{\mathrm{obs}}$ 决定的距离–倾角简并误差（典型范围 $[0.15, 0.45]$，作为观测协变量输入网络与 HBI）。
3. **固定探测数条件目录生成与同口径 HBI 似然**：
   - **单轮次设定**：先独立于 $\Lambda$ 设定事件数 $N$（单点验证/特定样本量模型采用固定 $N$；摊销变长编码器采用 $N \sim \mathcal{U}(N_{\min}, N_{\max})$ 抽样并将 $\ln N$ 作为全局特征送入聚合层），再通过前向拒绝抽样收集**恰好 $N$ 个**通过 $\rho_{\mathrm{obs}} \ge \rho_{\mathrm{th}}$ 的观测事件构成目录 $\mathcal{D} = \{x_1, \dots, x_N\}$，HBI 与 NPE 共享同一条件目录似然：
     $$\mathcal{L}(\Lambda \mid \mathcal{D}, N) = \prod_{i=1}^N \frac{p(x_i, \mathrm{det} \mid \Lambda)}{P_{\mathrm{det}}(\Lambda)}$$
   - **跨轮次设定**：在模拟、HBI 与 NPE 中统一采用**给定各轮次探测数 $\{N_r\}_{r\in\{\mathrm{O1,O2,O3,O4a,O4b}\}}$ 的分轮条件似然**（避免额外假设跨轮次观测时长与率归一化）：
     $$\mathcal{L}(\Lambda \mid \mathcal{D}, \{N_r\}) \propto \prod_r \left[P_{\mathrm{det}, r}(\Lambda)^{-N_r} \prod_{i \in r} p_r(x_i, \mathrm{det} \mid \Lambda)\right]$$
     并在网络输入中向各事件附带轮次标识（或分轮次独立编码后融合），使不同轮次的灵敏度差异显式传递至 NPE。

### 4.3 真实观测数据、逐事件样本 HBI 基准与文献对照（GWTC-5.0）

- **数据版本与分层策略**：Phase 5 使用 GWOSC 指向的 GWTC-5.0 Stable Release v9。搜索候选表覆盖 O4b 及此前工程期，来自 [Zenodo 20348004](https://zenodo.org/records/20348004)。参数估计汇总和逐事件 PE 来自 [Part 1](https://zenodo.org/records/20348005) 与 [Part 2](https://zenodo.org/records/20348006)。O4a+O4b 注入使用 [Zenodo 19500064](https://zenodo.org/records/19500064)，O1–O4b 累计注入使用 [Zenodo 19500052](https://zenodo.org/records/19500052)。
- **全部候选事件规则**：`SearchSummaryTable.hdf5` 的 1,886 个候选事件全部进入 `results/phase5/gwtc5_manifest.json` 和 CSV。manifest 逐项记录事件类型概率、FAR、SNR、搜索管线、探测器、PE 汇总行、逐事件 PE 文件、选择审计标记和缺失原因。FAR < 1 yr$^{-1}$ 与 FAR < 0.25 yr$^{-1}$ 只作为敏感性审计字段。当前表中两种审计分别标记 105 和 95 个候选，BBH 概率不作为静默删除条件。
- **当前数据审计**：v9 PE 汇总包含 373 个波形结果行和 104 个唯一事件，均与候选表匹配。1,782 个候选缺少公开 PE 汇总。真实目录的 PE 校验、注入结果和缺失原因见 `results/phase5/`。全候选推断还需要与搜索及 PE 可用条件相匹配的地面背景似然。
- **三方门控**：事件样本 HBI 需要逐事件联合 PE 后验与 $π_{\mathrm{PE}}$ 重加权，摘要 HBI 使用同一事件集合的摘要量，摘要 NPE 使用与模拟训练相同的四维摘要输入。三者只有在共同可用样本、选择效率、版本校验和模拟校准门控全部满足时才允许比较。当前 Phase 5 的候选 manifest 门控通过，事件 HBI 和三方比较门控保持关闭，不能把摘要统计量写成真实目录后验。

| 文献或数据集 | 样本与用途 | 质量谱与宇宙学设定 | 结果口径 |
| :--- | :--- | :--- | :--- |
| Magaña Hernandez & Palmese (2025, [arXiv:2509.03607](https://arxiv.org/abs/2509.03607)) | GWTC-4.0 O1–O4a，FAR < 1 yr$^{-1}$，152 BBH | Power-Law + Peak、$H_0\sim\mathcal{U}(20,220)$、MAP | 作为 GWTC-5.0 外部文献基准，不改写为本项目结果 |
| Abac et al. (LVK 2026, [arXiv:2509.04348](https://arxiv.org/abs/2509.04348)) | GWTC-4.0 O1–O4a，FAR < 0.25 yr$^{-1}$，纯谱 137 BBH | Power-Law + Peak，$H_0\sim\mathcal{U}(10,200)$ | v2 附录 D 的纯谱结果 $H_0=112.7^{+51.0}_{-35.9}$ |
| LVK GWTC-5.0 (2026, [arXiv:2605.27227](https://arxiv.org/abs/2605.27227)) | 官方宇宙学样本为 O1–O4b。项目 manifest 为 O4b 和工程期搜索候选，PE 汇总覆盖其中的 104 个事件 | v2 附录 D 的 FullPop-4.0 纯谱结果 $H_0=70.1^{+15.1}_{-13.3}$，并列核对联合星表结果 | 本项目不复制联合星表结论，待三方门控后再报告纯 GW 目录结果 |

## 5. 机器学习与统计推断方法（Methodology & Architecture）

### 5.1 整体推理与验证闭环

```mermaid
flowchart LR
    P["先验抽样 p(Lambda)"] --> S["前向物理模拟器 (有限 z_max + 噪声核 + 分轮选择)"]
    S --> D["条件事件集合 D = {x_1, ..., x_N}"]
    D --> E["置换不变编码器 s_psi(D): DeepSets / Set Transformer"]
    E --> F["条件神经样条流 q_phi(Lambda | s_psi)"]
    F --> C["校准门控: 按N独立 M=1000 SBC + 二项覆盖度 + 对数后验密度"]
    C --> H["同口径模拟 HBI 基准对照与 2x2 消融/系统误差实验"]
    R["GWTC-5.0 (全部候选 + PE 汇总/逐事件样本 + LVK 注入)"] --> G["三方对照: 事件样本 HBI vs 摘要 HBI vs 摘要 NPE"]
    G --> E
    G --> O["可核验真实目录后验 p(H_0 | GWTC-5.0)"]
```

### 5.2 模型谱系设计（同口径 HBI 基准 vs. 人工特征 vs. 深度集合推断）

1. **Model 0（同口径理论金标准：Hierarchical Bayesian Inference, HBI）**：
   - **Stage A（2D）**：在 $(H_0, \mu_m)$ 规则网格上采用高阶数值求积计算单事件边缘化似然与选择概率 $P_{\mathrm{det}}(\Lambda)$，并显式记录网格加密前后的离散化收敛误差，作为高精确数值基准；
   - **Stage B / B' / C（4D+）**：在同一条件似然 $\mathcal{L}(\Lambda \mid \mathcal{D}, N)$ 下构建向量化重要性采样 + MCMC 采样器（`emcee`），并记录有效样本量（ESS）与多次独立运行蒙特卡洛重复误差；
   - **真实目录事件样本 HBI**：如 §4.3 所述，基于官方单事件联合后验样本与 $\pi_{\mathrm{PE}}$ 重加权，同样记录 ESS 与注入选择蒙特卡洛方差。
2. **Model 1（手工统计特征基线：Summary Statistics）**：
   - 从目录 $\mathcal{D}$ 提取手工特征（$\ln \mathcal{M}_c^{\mathrm{obs}}, q^{\mathrm{obs}}, \ln d_L^{\mathrm{obs}}, \sigma_{\ln d_L}$ 的分位数、均值、标准差、偏度、峰度、距离分箱质量分位数及二维直方图频数，配合 $\ln N$ 及跨轮次情形下的轮次标识）：
   - **Model 1a（XGBoost 回归）**：仅输出 $H_0$ 等参数的点估计，用于单独对比点估计误差（RMSE / MAE），不参与概率校准与区间宽度对比；
   - **Model 1b（Summary + Conditional NSF）**：采用与主模型**完全相同的条件归一化流后端与训练预算**，仅将集合编码器替换为手工摘要特征向量，从而严格分离并量化“表征学习 vs. 手工特征工程”对联合后验的信息保留差异。
3. **Model 2（核心深度集合推断：Permutation-Invariant Encoder + Conditional NSF）**：
   - **Model 2a（DeepSets 编码器）**：
     $$s_\psi(\mathcal{D}) = \rho_\psi\!\left(\frac{1}{N}\sum_{i=1}^N \varphi_\psi(x_i)\;\Big\|\;\operatorname{std}_{i=1}^N \varphi_\psi(x_i)\;\Big\|\;\ln N\right)$$
     当针对特定样本量评估时（如固定 $N=150$），$\ln N$ 为常数可省去或保持恒定；当跨变长目录训练时（如 $N \sim \mathcal{U}(50, 200)$），显式向网络传递事件数信息 $\ln N$。
   - **Model 2b（Set Transformer 编码器）**：在 DeepSets 基础上引入多头自注意力机制（Induced Set Attention Blocks + Pooling by Multihead Attention, Lee et al. 2019），用于检验两两事件间的局部密度对比（如 $\sim 10\ M_\odot$ 与 $\sim 35\ M_\odot$ 双峰结构及上下质量边缘斜率）能否比一/二阶全局池化提供更充分的统计量。
   - **条件归一化流与摊销训练**：利用神经样条流（NSF）将标准高斯基底变换为复杂、强简并或偏斜后验 $q_\phi(\Lambda \mid s_\psi(\mathcal{D}))$，以摊销负对数似然为目标联合训练：
     $$\mathcal{L}(\phi, \psi) = -\mathbb{E}_{(\Lambda, \mathcal{D}) \sim p(\Lambda, \mathcal{D})}\big[\log q_\phi(\Lambda \mid s_\psi(\mathcal{D}))\big]$$
4. **大样本拓展方案与误差控制（$N = 300 \to 1000$）**：
   - 对比两种策略：**策略 I（直接大 $N$ 摊销训练）**与 **策略 II（子集重组 Subpopulation Recombination，Leyde et al. 2024）**：将大目录切分为 $K$ 个互不重叠的子目录 $\mathcal{D}_1, \dots, \mathcal{D}_K$，构造近似组合后验：
     $$\tilde{q}_\phi(\Lambda \mid \mathcal{D}) \propto p(\Lambda)^{1-K} \prod_{k=1}^K q_\phi(\Lambda \mid \mathcal{D}_k)$$
     （注：先验修正恒等式仅在每一项均为精确子后验时成立；使用流近似子后验 $q_\phi$ 时，密度估计误差会在 $K$ 次乘积中不断累积——Leyde et al. 2024 已观察到约 600 个事件后性能退化）。因此本项目不对子集重组做无条件外推，而是分别在 $N = 300, 600, 1000$ 上独立运行 SBC 与抽样 HBI 对照，定量测绘误差累积边界并对比直接大 $N$ 训练的效果。
5. **“先校准、再比精度”与二项抽样误差协议**：
   - 所有概率模型（Model 1b, 2a, 2b）必须针对**每个待测样本量档位 $N$ 各自生成 $M = 1{,}000$ 份独立留出目录**（例如若把 1,000 份目录均分到 5 个档位，每档仅 200 份，在名义 50% 覆盖率处的二项标准误已达 $3.54\%$；采用每档独立 $M = 1{,}000$ 可将该标准误压低至 $1.58\%$），随后检验 SBC 秩统计量均匀性与 $50\%/68\%/90\%$ 经验覆盖率是否落在对应的 **95% 二项抽样置信区间**内；
   - 仅在经验覆盖度均落入校准允许带（无严重欠分散/过自信）的条件下，对比各模型在留出测试集上的 $H_0$ 68% 可信区间宽度、真值处的期望对数后验密度 $\mathbb{E}[\log q_\phi(\Lambda^{\mathrm{true}} \mid \mathcal{D})]$（严格正常评分规则），以及与 Model 0 (HBI) 的 KL/Wasserstein 散度及单目录推理耗时。

---

## 6. 实验设计（Experimental Design）

| 实验编号 | 实验名称 | 实验目的与核心设置 | 评估指标与预期交付图表 |
| :--- | :--- | :--- | :--- |
| **Exp 1** | **物理机制、距离分箱与负相关简并** | 在固定 $\mu_m = 35\ M_\odot$ 下对比 $H_0 \in \{50, 70, 90\}$ 的 $m_1^{\mathrm{det}}$ 与 $d_L$ 分布；按 $d_L$ 分箱**同时绘制理论质量峰曲线、无噪声探测样本众数与含噪观测样本众数**，展示选择效应/距离散布与截距–斜率解耦；绘制单距离切片下的 $(H_0, \mu_m)$ 负相关简并等值线 | 质量谱红移平移对比图；理论/无噪声/含噪三线 $m_{\mathrm{peak}}^{\mathrm{det}}(d_L)$ 分箱图；$(H_0, \mu_m)$ 负相关简并曲线 |
| **Exp 2** | **渐进式 HBI 对照与校准对比** | 按 Stage A (2D) → Stage B (4D) → Stage C (全参数) 逐层对比 Model 0 (HBI，记录网格收敛误差与 ESS)、Model 1b (Summary+Flow)、Model 2a (DeepSets) 与 Model 2b (Set Transformer)；在**每 $N$ 档独立 $M = 1{,}000$ 份**留出目录上检验 SBC 与 95% 二项置信带覆盖度，达标后再比宽度与对数后验密度；Model 1a (XGBoost) 单独对比点估计 RMSE/MAE | 分档 SBC 秩直方图、含 95% 二项带的经验覆盖度曲线、Model 0 vs. Model 2 联合后验叠加图、真值对数后验密度与推理耗时对比表 |
| **Exp 3** | **质量特征消融与 $z_{\max}$ 尾部稳定性检验** | (a) 在同一套模拟与选择规则下评估释放 $m_{\max}$、$(m_{\min}, m_{\max})$ 与 $\delta_m$ 对 68% 区间宽度及期望信息增益（KL 散度）的灵敏度；再补充“有峰/无峰 $\times$ 固定/自由边界”的 **$2\times 2$ 匹配模型交叉模拟**，各自用匹配模型恢复并量化交互效应；(b) 按基线 $z_{\max}=4$、宽先验 $z_{\max}=6$ 与 Exp 7 $z_{\max}=8$ 检验高 $H_0$ / 小 $\Xi_0$ / 高 $\kappa$ 角点的探测尾部占比和后验分位数变化，并把 $z=8\to10$ 作为尾部审计 | 边界释放前后的区间宽度与 KL 信息增益对比表；$2\times 2$ 交叉消融交互效应图；极端先验角点分阶段 $z_{\max}$ 尾部占比与后验容差检验图 |
| **Exp 4** | **样本量标度律与子集重组误差边界** | 在 $N_{\mathrm{obs}} \in \{50, 100, 300, 600, 1000\}$ 上对比直接大 $N$ 训练与子集重组策略；在每个 $N$ 上单独生成 $M=1{,}000$ 目录检验 SBC 覆盖度与重组误差累积；对照名义 $3\sigma$ 哈勃张力门槛 $\sigma_{H_0} \lesssim 1.87\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$（及含 SH0ES 误差的 $\lesssim 1.55\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$） | $\sigma_{H_0}/H_0$ vs. $N_{\mathrm{obs}}^{-1/2}$ 双对数标度图（叠加 Planck/SH0ES 区分阈值）；重组 vs. 直接训练校准偏差对比图 |
| **Exp 5** | **红移演化系统误差与模型形状失配** | (a) 在有效探测红移内保持 $\mu_m(z)\in[m_{\min}, m_{\max}]$ 的受限线性或有界演化 $\mu_m(z)$ 下，分别测试静态模型在固定截断、自由截断、截断共演化设定下的 $H_0$ 偏移，再放开演化参数联合推断评估纠偏代价；(b) 测试**真实双峰 vs. 推断单峰**与**真实含峰 vs. 推断无峰**两类形状失配导致的偏差 | 标准化偏移随演化参数变化曲线（对比固定/自由截断）；放开演化参数后的联合后验图；双峰/单峰与有峰/无峰模型失配偏差对照图 |
| **Exp 6** | **GWTC-5.0 真实目录独立基准、选择审计与推断** | 先完成 GWTC-5.0 O4b 和工程期候选表、PE 汇总表和逐事件 PE 可用性审计，目标样本保留全部候选并记录 FAR 敏感性标记；在共同可用样本和选择效率校验通过后，利用 v9 `PESummaryTable.hdf5`、单事件联合后验样本（含 $\pi_{\mathrm{PE}}$ 与雅可比）及官方 O4a+O4b/累计注入集完成**事件样本 HBI vs. 摘要 HBI vs. 摘要 NPE** 三方对照。文献复算只作为外部 GWTC-4.0 对照，不能替代 GWTC-5.0 的数据门控 | 候选完整性与真实/模拟域偏移诊断图；三方基准（若门控通过）后验叠加图；缺失项审计、文献对照表和可复现代码库 |
| **Exp 7** | **扩展宇宙学与修正引力波传播** | 在 Stage C 基础上放开 $\Omega_m \sim \mathcal{U}(0.15, 0.50)$ 并引入 $\Xi_0 \sim \mathcal{U}(0.3, 3.0)$（固定 $n=1.91$，$d_L^{\mathrm{GW}}$ 支配 SNR 与距离选择、背景宇宙学支配 $\mathrm{d}V_c/\mathrm{d}z$），校验小 $\Xi_0$ 下 $z_{\max}$ 尾部稳定性，评估模拟大样本及真实目录对 $(H_0, \Omega_m, \Xi_0)$ 的约束并与 LVK GWTC-5.0 v2 表 4 的宽 $H_0$ 先验、对 $n$ 边缘化纯谱基准 $\Xi_0 = 1.1^{+0.6}_{-0.3}$ 条件对照 | $(H_0, \Omega_m)$ 与 $(H_0, \Xi_0)$ 二维联合后验图；小 $\Xi_0$ 角点 $z_{\max}$ 尾部检查；不同 $N_{\mathrm{obs}}$ 下的 $\sigma_{\Xi_0}$ 预测曲线 |

---

## 7. 软件栈与 Apple M4 算力预算（Software Stack & Compute Feasibility）

### 7.1 环境检查与依赖

在当前运行环境基础上配置独立可复现 Python 环境，核心依赖如下：
- **核心科学计算与机器学习栈**：`numpy`, `scipy`, `torch`, `astropy`, `h5py`, `scikit-learn`, `xgboost`, `matplotlib`（提案设定版本基线为 `numpy 2.4.4`, `scipy 1.18.1`, `torch 2.14.1`, `astropy 8.0.1`, `h5py 3.16.0`, `scikit-learn 1.8.0`, `xgboost 3.4.1`, `matplotlib 3.10.9`）；
- **需补充安装的轻量包**：`zuko`（纯 PyTorch 归一化流库，便于与 DeepSets / Set Transformer 联合端到端训练）、`corner`（多维后验 Corner 图）、`emcee`（用于 Stage B+ 同口径 HBI MCMC 对照）；`sbi` 可作可选对照验证包。

### 7.2 Apple M4（CPU）算力预算与可扩展性设计

在 Apple M4（10-core CPU, 16 GB 统一内存）纯 CPU 条件下（不假设 MPS 加速可用），**以下耗时均为基于模型规模的初步算力预算（Preliminary Compute Budget），将在 Phase 1 完成本机微基准试跑（1,000 份目录生成 + 5 epoch 训练）后以实测数字修正**：

- **光度距离查表与高 $\kappa$ 提议抽样**：针对给定 $(\Omega_m, z)$ 网格预构建 $\tilde{d}_L(z; \Omega_m)$ 二维样条插值表，使无量纲距离评估达到微秒级。为防止高 $\kappa$ 与高 $z_{\max}$ 结合时拒绝抽样接受率过低，红移抽样采用分段/幂律提议分布配合权重重采样。单份中等规模目录（$N \sim 150$）预算生成耗时 **1–5 ms**，$10^5$ 份目录预算耗时 **5–15 分钟**，压缩存储于 HDF5（约 **0.5–1.5 GB**）。
- **分阶段网络训练开销**：DeepSets + 5 层 NSF（约 $2\times 10^5$ 参数）在 M4 CPU 上单模型完整训练（$10^5$ 样本，Batch Size 256，80–120 Epochs）预算耗时 **30–70 分钟**；Set Transformer 及 $N \in \{600, 1000\}$ 直接大样本训练预计单次耗时数小时，在不设硬性工期限制的前提下可安排为夜间批处理任务，峰值内存控制在 $< 4\ \mathrm{GB}$。
- **HBI 与推理开销**：Stage A 2D 精确网格 HBI 单目录耗时秒级；Stage B/C 高维 HBI MCMC 单目录预计数分钟至十余分钟，因此安排在 10–30 份代表性测试目录上运行对照。已训练 NPE 对单目录采样 5,000 个后验样本的推理预算耗时 **$< 0.5$ 秒**。

---

## 8. 分阶段实施路线图与质量门控机制（Phased Roadmap & Quality Gates）

在充足时间前提下，项目采用**严格质量门控（Quality-Gated）的五阶段递进路线**，每个阶段必须通过对应的科学验证门槛后方可输出该阶段的科学结论。前置门控未通过时，后续阶段仍可运行可逆的诊断、压力测试和缺失项审计，但不得把这些输出写成已通过的比较、联合后验或真实目录结论：

| 阶段 | 核心任务 | 具体交付物与质量门控门槛（Exit Criteria） |
| :--- | :--- | :--- |
| **Phase 1：物理模拟器、注入校准与基准测试** | 精读 Leyde+2024、Ezquiaga & Holz 2022、Magaña Hernandez & Palmese 2025 与 LVK 2026；搭建可配置模拟器（截断归一化质量谱、有限 $z_{\max}$、O4a 注入标定选择函数、显式噪声核）；完成 Exp 1 与本机算力微基准实测 | `simulator.py`、选择函数 vs. O4a 官方注入标定图、极端角点 $z_{\max}$ 尾部占比图、Exp 1 三线分箱图；**门控**：在基线 $z_{\max}=4$、宽先验 $z_{\max}=6$ 与 Exp 7 $z_{\max}=8$ 的大 $H_0$ / 小 $\Xi_0$ / 高 $\kappa$ 角点，越界探测尾占比均 $< 0.5\%$，并且 $z=4\to6$ 的后验中位数/宽度变化小于后验标准差的 $2\%$；$z=8\to10$ 作为尾部审计，HBI 似然与模拟器抽样通过单元测试。旧的 $z=3\to4$ 单一切点作为失败诊断保留，不作为阶段放行条件 |
| **Phase 2：2D 严格闭环验证（Stage A）** | 实现 Model 0（2D 网格 HBI，含网格加密收敛测试）、Model 1a/1b 与 Model 2a（DeepSets + NSF）；在 $(H_0, \mu_m)$ 空间完成独立 $M=1{,}000$ 份目录的 SBC、二项覆盖度及 HBI 逐目录一致性检验 | 2D 模型权重、Exp 2（Stage A）SBC 与 HBI 对比图；**门控**：2D 网格加密离散误差 $< 1\%$，$M=1{,}000$ 份独立测试目录在 $50\%/68\%/90\%$ 处的经验覆盖度均落入 95% 二项置信区间内，与 2D 网格 HBI 后验高度重合 |
| **Phase 3：高维推广、表征竞赛与交叉消融（Stage B / B' / C）** | 解锁 4D $(H_0, \mu_m, \alpha, \kappa)$、全种群参数及 Set Transformer（Model 2b）；搭建高维同口径 HBI MCMC（记录 ESS 与重复方差）；完成 Exp 2 全模型对比与 Exp 3（边界释放灵敏度 + $2\times 2$ 交叉消融） | Stage B/B'/C 模型与高维 HBI 对照；Exp 2/3 全套图表；**门控**：全维度每 $N$ 档独立 $M=1{,}000$ SBC 均匀且覆盖度落入 95% 二项允许带后，方产出表征能力对比结论 |
| **Phase 4：大样本标度、系统误差与扩展物理（Exp 4, 5, 7）** | 完成 $N \in \{50, \dots, 1000\}$ 直接训练 vs. 子集重组误差验证（Exp 4）；完成有效红移内受限/有界 $\mu_m(z)$ 演化与“双峰/单峰、有峰/无峰”失配压力测试（Exp 5）；解锁 $\Omega_m$ 与 $\Xi_0$ 联合推断并复核小 $\Xi_0$ 尾部（Exp 7） | Exp 4 标度律与重组校准报告；Exp 5 演化偏移与失配对比图；Exp 7 $(H_0, \Omega_m, \Xi_0)$ 联合约束图 |
| **Phase 5：GWTC-5.0 真实目录独立基准、审计与成果整合（Exp 6）** | 下载并校验 GWTC-5.0 v9 候选与 PE 汇总，建立全部候选 manifest，按可用性抓取逐事件后验与 O4a+O4b/累计灵敏度数据；仅在共同样本门控通过后完成事件样本 HBI、摘要 HBI、摘要 NPE 三方对照；整理完整代码仓库、技术报告与课堂演讲幻灯片 | Exp 6 候选完整性与域偏移审计、三方基准对比图、缺失项清单和可复现代码库；完整论文级项目报告与 12–15 分钟课堂报告 PPT |

> [!TIP]
> **自底向上质量门控与同框架诊断预案（替代跨课题切换）**
> 若在 Phase 3–4 的高维空间（Stage C）或超大样本重组（$N \ge 600$）中发现 SBC 校准偏差或与 HBI 出现系统分歧，**不切换至无关课题**，而是依托已完成的前向模拟器与 2D/4D 精确基线执行同框架诊断与补救：
> 1. **维度退回对照**：在 2D 网格 HBI 与 4D 校验通过的基础上，逐个锁定导致高维流拟合退化的弱约束超参数（如 $\beta_q$ 或 $\delta_m$），将经过严格验证的 2D/4D 精确结果作为核心主线；
> 2. **架构与训练增强**：针对高维或大 $N$ 退化，优先检查并采用（i）扩容归一化流样条数/隐藏维度并配合学习率退火、（ii）将子集重组切换为直接大 $N$ 样本训练或基于特征总结的序贯神经后验估计（SNPE），确保所有报告的机器学习结果均有同口径 HBI 与严格校准曲线背书。

---

## 9. 课堂报告与技术报告大纲

尽管研究层面力求完整，课堂现场汇报仍聚焦核心物理与方法主线（约 **12–15 分钟**），其余扩展分析（Set Transformer 细节、Stage D 双峰与分轮次 O1–O4a 灵敏度推导、$\Xi_0$ 扩展）纳入书面技术报告与附录：

1. **导入：从超新星哈勃图到没有红移的引力波（2 min）**
   - 回顾教材 Lecture 6（Ia 型超新星）与 Lecture 17（哈勃张力），引出“测得到距离 $d_L$ 却测不到红移 $z$”的暗汽笛困境。
2. **物理原理：黑洞质量谱如何充当宇宙学标尺（2.5 min）**
   - 展示 $m^{\mathrm{det}} = (1+z)m^{\mathrm{src}}$、Exp 1 距离分箱 $m_{\mathrm{peak}}^{\mathrm{det}}(d_L)$ 截距–斜率解耦以及 $(H_0, \mu_m)$ 负相关简并结构。
3. **机器学习与统计校准：同口径 HBI 与深度集合推断（3.5 min）**
   - 说明传统 HBI 在高维与大样本下的计算瓶颈，介绍固定 $N$ 条件似然与前向选择效应编码，展示从 2D 网格基准递进到 DeepSets / Set Transformer + NSF 的架构设计，以及 SBC 与覆盖度先行的验证原则。
4. **科学发现一：表征能力定量比较与质量特征消融（2.5 min）**
   - 客观展示覆盖度可比前提下人工摘要特征与深度集合编码器表征的定量比较结果（包含后验宽度与真值对数后验密度），以及 Exp 3 中释放质量边界的灵敏度与 $2\times 2$ 交叉消融对峰–截断交互效应的拆解。
5. **科学发现二：大样本边界、系统误差陷阱与 GWTC-5.0 三方基准（3 min）**
   - 展示 $N = 50 \to 1000$ 标度律及子集重组校准边界、$\mu_m(z)$ 演化与形状失配导致的偏移（Exp 5），以及 GWTC-5.0 真实目录上的事件样本 HBI vs. 摘要 HBI vs. 摘要 NPE 三方对照、候选完整性审计与外部文献纯 BBH 基准比较（Exp 6）。
6. **总结与展望（1 min）**
   - 总结谱标准汽笛在 O5 及下一代探测器（ET/CE）中的精度前景、$(\Omega_m, \Xi_0)$ 扩展潜力及本工作的方法论局限。

---

## 10. 参考文献（References）

1. Pettini, M. *Introduction to Cosmology* (Course Lecture Notes, Lectures 5, 6, 17).
2. Ezquiaga, J. M., & Holz, D. E. (2022). Spectral Sirens: Cosmology from the Full Mass Distribution of Compact Binaries. *Physical Review Letters*, 129, 061102. https://doi.org/10.1103/PhysRevLett.129.061102
3. Talbot, C., & Thrane, E. (2018). Measuring the Binary Black Hole Mass Spectrum with an Astrophysically Motivated Parameterization. *The Astrophysical Journal*, 856, 173. https://doi.org/10.3847/1538-4357/aab34c
4. Leyde, K., Green, S. R., Toubiana, A., & Gair, J. (2024). Gravitational wave populations and cosmology with neural posterior estimation. *Physical Review D*, 109, 064056. https://doi.org/10.1103/PhysRevD.109.064056 (`arXiv:2311.12093`)
5. Stachurski, F., Messenger, C., & Hendry, M. (2024). Cosmological inference using gravitational waves and normalizing flows. *Physical Review D*, 109, 123547. https://doi.org/10.1103/PhysRevD.109.123547
6. Agarwal, A., Dupletsa, U., Leyde, K., et al. (2025). Blinded Mock Data Challenge for Gravitational-wave Cosmology. I. Assessing the Robustness of Methods Using Binary Black Holes Mass Spectrum. *The Astrophysical Journal*, 987, 47. https://doi.org/10.3847/1538-4357/adda3a
7. Magaña Hernandez, I., & Palmese, A. (2025). Spectral siren cosmology from gravitational-wave observations in GWTC-4.0. *arXiv e-prints*, arXiv:2509.03607. https://doi.org/10.48550/arXiv.2509.03607
8. Abac, A. G., Abouelfettouh, I., Acernese, F., et al. (LVK Collaboration) (2026). GWTC-4.0: Constraints on the Cosmic Expansion Rate and Modified Gravitational-wave Propagation. *The Astrophysical Journal Letters*, 1007, L17. (`arXiv:2509.04348`)
9. Abac, A. G., et al. (LVK Collaboration) (2026). GWTC-5.0: Constraints on the Cosmic Expansion Rate and Modified Gravitational-wave Propagation. *arXiv e-prints*, arXiv:2605.27227.
10. LVK Collaboration (2026). GWTC-5.0: Candidate data release (Zenodo Record 20348004, https://zenodo.org/records/20348004); Parameter estimation data release Part 1 (Record 20348005, https://zenodo.org/records/20348005) and Part 2 (Record 20348006, https://zenodo.org/records/20348006); O4a+O4b Search Sensitivity Estimates (Record 19500064, https://zenodo.org/records/19500064); Cumulative O1–O4b Search Sensitivity Estimates (Record 19500052, https://zenodo.org/records/19500052).
11. Zaheer, M., Kottur, S., Ravanbakhsh, S., Póczos, B., Salakhutdinov, R., & Smola, A. (2017). Deep Sets. *Advances in Neural Information Processing Systems*, 30.
12. Lee, J., Lee, Y., Kim, J., Kosiorek, A., Choi, S., & Teh, Y. W. (2019). Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks. *Proceedings of the 36th International Conference on Machine Learning (ICML)*, PMLR 97, 3744–3753.
13. Papamakarios, G., Nalisnick, E., Rezende, D. J., Mohamed, S., & Lakshminarayanan, B. (2021). Normalizing Flows for Probabilistic Modeling and Inference. *Journal of Machine Learning Research*, 22(57), 1–64.
