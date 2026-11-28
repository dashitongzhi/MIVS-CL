# Paper 1 (`MIVS-CL`) 深度学习、公式精讲与导师汇报通关手册

> **本目录定位**：独立医工多组学与临床缺失分型篇（8 页 IEEE Transactions 论文，目标期刊：*IEEE JBHI* / *IEEE TCBB* / *IEEE TBD*）。  
> **配套论文终稿**：[`MIVS-CL_Incomplete_MultiOmics_IEEE.pdf`](MIVS-CL_Incomplete_MultiOmics_IEEE.pdf)（TeX 源码 [`manuscript/main.tex`](manuscript/main.tex)）。

---

## 第一章 核心科学问题与论文独立定位

### 1.1 这篇论文要解决什么独立临床痛点？

真实肿瘤临床队列（如 TCGA、医院多中心随访样本）做精准分子分型时，联合使用 **mRNA 转录组、DNA 甲基化、microRNA（miRNA）** 三种检测面临三个现实难题：
1. **跨平台特征维度与梯度霸权（Scale Imbalance）**：mRNA 过滤后有 `2,000` 维、甲基化 `2,000` 维，而 miRNA 面板只有 `534–901` 维。直接联合优化时，高维大奇异值模态会垄断更新方向，把小维模态的关键信号淹没。
2. **临床患者整块检测缺失（Incomplete / Partial Multi-Omics）**：很多病人只做了一两项测序，整块第 $v$ 组学完全缺失（掩码 $m_i^{(v)}=0$）。传统模型或深度网络常直接**补 0（Zero Imputation）**——这会在欧氏距离上把所有缺测病人都强行拉向原点抱成假簇，或者直接丢弃病人造成样本浪费。
3. **开环特征权重脱离临床分区（Open-Loop Weighting）**：权重只看各自特征矩阵的重构误差，根本不知道下游谱聚类切得清不清楚、簇特征间隙大不大。

为此，本论文提出独立的 **MIVS-CL** 框架，在客观对照 **7 个同侪方法（NEMO、SNF、MCGC、Seurat-WNN、Attention-MOAE、Subtype-GAN、以及开环矩阵消融 MIVS-OpenLoop）** 的同时，给出完整的临床有效性、抗缺失能力与生物学独立验真。

---

## 第二章 零基础读懂生物医学概念（速查词典）

| 论文术语 | 通俗解释 | 在论文里怎么衡量好坏 |
|---|---|---|
| **10-TCGA 泛癌队列** | 从 10 种不同癌症汇总的 `3,113` 例真实癌症病人（含 `1,235` 例死亡随访事件） | 检验聚类分出来的亚型（如 BIC 分 5 类、其余 9 癌种分 4 类）是不是真的“某些组生存期长、某些组恶化快”。 |
| **5,000 次置换 Log-rank $p_{\mathrm{perm}}$** | 把病人分组标签随机打乱 5,000 次，看真实分组的生存差异比多少随机分组更强 | 常写成 $-\log_{10}(p_{\mathrm{perm}})$。大于 `1.301` 即 $p < 0.05$（统计显著）。比普通渐近卡方 $p_{\mathrm{asymp}}$ 更严格、防小样本假阳性。 |
| **$k$-Sweep 灵敏度** | 故意把聚类数从 $k=3$ 扫到 $k=6$（10 队列 $\times$ 4 组 = 40 次实验） | 防止方法只在“某一个恰好凑出来的 $k$”有效；`23/40` 显著说明对簇数不挑剔。 |
| **PAM50 & CNS 分型** | 乳腺癌（Basal / HER2 / LumA / LumB / Normal）与胶质母细胞瘤公开分子金标准 | 我们聚类过程**没看任何标签**，聚完再对比 PAM50。如 Cluster C3 把 `83/85` 个高危三阴性 Basal 归为一类（**97.6% 纯度**）。 |
| **多变量 Cox PH（HR, $c$-index）** | 临床医学硬核检验：把病人的**年龄 Age** 和**肿瘤分期 AJCC Stage**（早晚期）一起作为协变量做生存回归 | 证明我们的分型即使扣除了“年纪大、发现晚”因素，仍有独立死亡风险比（如 BIC `C1 vs C5 HR = 2.92, p = 9.4e-4`）。 |
| **Reactome 通路富集** | 对聚出来的亚型做 Kruskal–Wallis 差异基因检验，看排最前的基因是不是落在已知致癌信号通路上 | BIC 检出 `2,879` 个差异基因（FDR `<0.01`），Top 150 精准富集出**雌激素依赖基因表达（`FDR = 1.77e-8`）**与 **ERBB4/ESR 通路**，证明聚出的不是噪声。 |

---

## 第三章 6 个核心公式逐行精讲（Eq. 1 – Eq. 6）

1. **Eq. (1) 在线隐空间掩码插补 `eq:p1_impute`**：
   $$\hat{X}_i^{(v)}(t) = \begin{cases} X_i^{(v)}, & m_i^{(v)} = 1, \\ Z_i(t) P^{(v)}(t), & m_i^{(v)} = 0 \end{cases}$$
   - 已测组学保留真实值；缺测病人绝不填 0，而是在每次迭代中用当前估计出来的共享肿瘤状态 $Z_i(t)$ 和载荷矩阵 $P^{(v)}(t)$ 在线重建隐空间估计值，避免把缺测病人拉向原点扭曲邻域。

2. **Eq. (2) 算子范数定标 + Stiefel 流形极分解收缩 `eq:p1_zupdate`**：
   $$G_Z(t) = \lambda_Z \tilde{S} Z(t) + \sum_{v=1}^V \frac{w_v(t)}{s_v^2} X_{\mathrm{sh}}^{(v)} P^{(v)\top}, \quad Z(t+1) = \Pi_{\mathcal{S}}\!\left((1-\eta_Z) Z(t) + \eta_Z \Pi_{\mathcal{S}}(G_Z(t))\right)$$
   - 用 $s_v^2 = \sigma_{\max}^2(\hat{X}^{(v)}(0)) + 10^{-8}$ 拉平高维（2,000 维）与低维（534 维）组学的梯度量级；极收缩 $\Pi_{\mathcal{S}}(M) = U_M V_M^\top$ 严格锁定 $Z^\top Z = I_r$、且特异噪声矩阵 $U^{(v)}$ 在正交补空间分解（$Z^\top U^{(v)} = 0$）。

3. **Eq. (3) 严格共观测病人交集融合 `eq:p1_coobs`**：
   $$S_{\mathrm{w},ij}(t) = \frac{\sum_{v=1}^V w_v(t)\, m_i^{(v)} m_j^{(v)} A_{ij}^{(v)}(t)}{\sum_{v=1}^V w_v(t)\, m_i^{(v)} m_j^{(v)} + \varepsilon_{\mathrm{pair}}}$$
   - 两个病人 $i, j$ 只有在同一项检测都实测时（$m_i^{(v)} m_j^{(v)} = 1$），该组学的 $k$-NN 相似度才会参与加权融合，防止插补误差混进病人图连边。

4. **Eq. (4) 基于 Ky Fan 迹的跨簇弱边修剪 `eq:p1_prune`**：
   $$\tilde{S}_{\mathrm{tgt}}(t) = \operatorname{clip}_+\!\left(S_{\mathrm{w}}(t) - \frac{0.14\,\mu(t)}{k}\, H(t)\right)$$
   - 预热期之后，按拉普拉斯底特征向量嵌入距离 $H_{ij} = \|\hat{f}_i - \hat{f}_j\|_2^2$ 和对偶增益 $\mu(t)$ 修剪跨不同亚型的弱连边，拉开簇间隔。

5. **Eq. (5) 观测行校验后的模态可靠度传感评分 `eq:p1_sensor`**：
   $$e_v(t) = \frac{1}{c} J_{\mathrm{spec},v}(t) + \frac{\gamma_{\mathrm{cons}}}{c}\operatorname{Tr}\!\left(F(t)^\top L_v F(t)\right) + \gamma_{\mathrm{rec}}\,\tilde{r}_v(t)$$
   - 同时考核第 $v$ 个组学的自身图清晰度 $J_{\mathrm{spec},v}$、与共识划分的吻合度 $\operatorname{Tr}(F^\top L_v F)$、以及**仅在实测患者行（$m_i^{(v)}=1$）上经过自由度系数 $\phi_v \in [0.25, 1]$ 校正后的重构残差** $\tilde{r}_v$。

6. **Eq. (6) 单纯形上的平滑 KL 镜像下降加权 `eq:p1_weights`**：
   $$w_v(t+1) = \frac{w_v(t)^{1-\eta_w}\exp\!\left(-\frac{\eta_w}{\tau}\tilde{u}_v(t)\right)}{\sum_{j=1}^V w_j(t)^{1-\eta_w}\exp\!\left(-\frac{\eta_w}{\tau}\tilde{u}_j(t)\right)}$$
   - 以带泄露记忆 $I_v(t)$ 的平滑权重更新替代死区硬截断（$\delta_{\mathrm{dz}}=0$），在完整数据上同时保留互补信息与一致性筛选力。

---

## 第四章 4 张图与 4 张表核心结论速记

- **Table I (`p1_tab1_cohorts.tex`)**：10 套 TCGA 数据详情，共 **`3,113` 例样本、`1,235` 例死亡事件**；BIC 用 $k=5$，其余 9 队列用 $k=4$；除了 GBM 不做对数变换外其余 9 队列均取 $\log_2(1+x)$ + Top-2,000 方差筛选。
- **Table II (`p1_tab2_main_benchmark.tex`) & Fig. 2**：
  - MIVS-CL 在 **`5/10`** 队列取得 $p_{\mathrm{perm}} < 0.05$（AML `0.0018`, BIC `0.0470`, GBM `0.0008`, KIRC `0.0042`, LIHC `0.0276`；SARC `0.0680`）；均值 `1.299`，中位 **`1.248`**，Silhouette **`0.509`**；$k$ 扫描 **`23/40`**。
  - **诚实局限**：MCGC 均值（`1.545`）和 Silhouette（`0.795`）在完整数据上更高，NEMO/Seurat-WNN 在 `<0.1s` 内达到 `4/10` BH-FDR 显著；MIVS-CL 的突出优势是中位一致度、`k` 稳健性以及缺测场景。
- **Table III (`p1_tab3_partial_ablation.tex`) & Fig. 3**：
  - **10% 缺测**：MIVS-CL ARI **`0.751`** / ACC **`0.901`** / 生存 **`2.509`** 全场第一（领先 NEMO `0.708 / 0.861 / 2.346` 和填零 OpenLoop-MAVS `1.522`）。
  - **30% & 50% 缺测**：MIVS-CL 保持 **`2.099` 和 `1.351`**（加死区 `1.447`）显著生存边界，显著超过 NEMO（`1.621`, `0.953`），而填零 SNF 跌至 `0.959 -> 0.412`、Subtype-GAN ARI 跌破 `0.02`。
  - **消融 Table III(b) & Fig. 3(c)**：加上死区 `DZ-PI` 显著数从 `5/10 -> 4/10`（中位 `1.248 -> 0.845`）；去积分 `P-only` 中位 `0.809`；去谱间隙 `w/o Spec. Ref.` Silhouette 跌到 `0.481`；新增补充消融（`modality_ablation_v2.csv`，本地 ARM CPU 运行）显示去掉正交特异变量分离 `w/o Var. Sep.` 显著数跌至 `3/10`（中位 `0.681`，Silhouette `0.487`），单模态 `miRNA` 仅 `1/10`（均值 `0.864`），三组学在 LIHC 解锁协同增益（`1.559` vs. 单/双模态 $\le 0.860$），且闭环自适应权重均值自动分配为 `Methy 0.494`、`mRNA 0.386`、`miRNA 0.119`。
- **Table IV (`p1_tab4_clinical_bio.tex`) & Fig. 4**：PAM50 ($\chi^2 = 725.96$, $p = 3.84\times 10^{-144}$, C3 Basal Purity **`97.6%`**), GBM CNS (Purity **`0.961`**), BIC 多变量 Cox ($c=0.797$, C1 HR `2.92`, C3 HR `1.98`), LIHC Cox (`HR 1.85`), Reactome Estrogen 通路 ($\mathrm{FDR}=1.77\times 10^{-8}$)。

---

## 第五章 导师汇报模板与高频提问回答（Paper 1 专用）

### 给导师的沟通短讯示例

> 老师好！我把近期做的不完整多组学癌症分型工作整理成了一篇完整的 8 页 IEEE 论文初稿（`MIVS-CL`，可投 *JBHI / TCBB / TBD*）：针对多平台维度尺度差和患者 10%–50% 整块检测缺失问题，设计了算子范数 Stiefel 分离 + 在线隐空间插补 + 共观测交集融合 + 平滑闭环加权。在 10 个 TCGA 队列（3,113 例，5,000 次置换检验）达到 5/10 显著（中位 1.248），10%–50% 缺测全面超越 NEMO 和填零法，并补齐了 PAM50（97.6% Basal 纯度）、Age/Stage 多变量 Cox 和 Reactome 通路验证。随信附 PDF 和实验代码，请您指正修改意见和投稿/署名安排！

### 3 个最核心审稿/导师问答

1. **Q1：既然 NEMO 也能处理缺失多组学且跑得更快（0.09s），MIVS-CL 比 NEMO 强在哪里？**  
   答：NEMO 是静态一次计算样本交集图，缺测高达 30%–50% 时缺少跨模态隐空间信号修复能力，生存分离跌到 `1.621` 和 `0.953`；我们把“共观测交集图融合”放进了共享正交隐状态 $Z(t)$ 的闭环迭代重构中（Eq. 1 + Eq. 3），并用下游谱划分反馈调节模态权重，因此 10%–50% 全程稳步领先 NEMO（`2.509 / 2.099 / 1.351`）。
2. **Q2：为什么缺测实验里的对比法（如 OpenLoop-MAVS、SNF、Subtype-GAN）用“填零”，这公平吗？**  
   答：因为这些方法的原算法和公开源码要求完整矩阵输入，自身不支持样本交集或掩码重构机制，填零是目前临床多组学工具箱对这类方法的标准处理；而对于原生态支持不完整多组学的 **NEMO**，我们专门完整保留了它的“交集不插补（Co-obs. intersection）”模式进行公平对决并依然取得领先。
3. **Q3：为什么不把 `Null-SNR` 或 `90,261` 单细胞加进这篇里？**  
   答：临床患者多组学的核心挑战是小/中样本量（百例级）、整块缺测和生物学/预后真理性（PAM50/Cox/Reactome），而非极高并发硬件吞吐；控制稳定性证明、极强故障压力与十万单细胞计算加速已被独立整理在 `Paper 2`，使本篇故事专注、公式简洁、医工定位纯正。
