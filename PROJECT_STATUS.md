# Spectral Siren NPE 项目状态

## 2026 年 12 月 7 日课程交付

本轮交付聚焦谱标准汽笛的物理机制、Stage A 的 2D DeepSets 与数值 HBI 验证，以及高维推广的校准限制。课堂材料按 12–15 分钟组织，附技术报告、逐页中文讲稿和答辩准备。验收时核对每项数字的来源、图表与公式、文献、可编辑 PPT 和 PDF 的一致性，以及暂停实验的真实完成状态。完整 Phase 1–5 研究路线留作后续工作。

课程版本已整理为 11 页主讲、6 页备用（共 17 页），主讲计划 9 分 20 秒（严格适配 10 分钟汇报限时并预留 40 秒缓冲），附逐页备注。重建只读取已有数据、缓存和模型。训练、HBI 复核和大型数据下载继续暂停；课程交付不代表完整研究路线通过验收。

验收依据为 Proposal Phase 1–5。Phase 5 保留 GWTC‑5.0 Stable Release v9 候选表的全部 1,886 行。FAR < 1 yr⁻¹ 和 FAR < 0.25 yr⁻¹ 用于敏感性检查。基线、宽先验和修正传播的红移上限分别为 4、6、8，尾部检查延伸到 10。

| 阶段 | 已完成的证据 | 判读状态 |
| --- | --- | --- |
| Phase 1 | O4a 注入选择校准、Exp 1、M4 性能测量及分阶段红移尾部 | 基线尾部与后验漂移检查通过；Exp 7 完整稳定性未通过验收 |
| Phase 2 | Stage A 的 2D 网格 HBI 和独立 SBC | DeepSets 9/9 覆盖与两参数秩检验通过；网格加密最大相对差异 0.284% |
| Phase 3 | Stage B、Stage C v1–v3、新留出集复核和 Exp 3 | Stage B 独立确认未通过；Stage C 全模型确认和 HBI 收敛未完成 |
| Phase 4 | 直接样本量、子目录重组、质量演化与 12D 模型的部分输出 | 大 N、演化联合恢复及传播完整门控未完成；仅作诊断 |
| Phase 5 | 候选表与注入文件校验、公开 PE 审计、域偏移、文献结果复算 | 全候选 HBI 与三方后验门控关闭 |

## Phase 1–2

[红移尾部审计](results/phase1/zmax_audit.json)中，基线、宽先验和 Exp 7 角点的尾比分别为 0.0838%、0.1694% 和 0.1484%。同一模拟目录的基线 4→6 后验中位数和 68% 宽度变化为 0.00131σ、0.00013σ。早期 3→4 比较的中位数变化为 0.121σ，作为失败记录保留。[网格加密](results/phase2/grid_refinement_audit.json)在五份目录的已记录边际摘要中给出 120→240 最大相对变化 0.284%，这一检查不覆盖观测核的全部数值误差。

[Stage A](results/phase2/stage_a_metrics.json)使用 54,000/6,000/1,000 份训练、验证、测试目录。DeepSets 的 H₀ 三档覆盖为 49.6%、67.2%、90.1%，μm 为 50.1%、67.8%、90.1%，联合 TARP 为 49.5%、67.4%、88.2%。KS p 值为 0.452、0.675。25 份预选 HBI 对照的平均 H₀ Wasserstein 距离为 0.151σ，最大 0.496σ。Summary 虽然覆盖通过，其 μm 的 KS p 值为 3.85×10⁻⁴，不能据此宣称全部表征均已校准。

## Phase 3

[Stage B 结果](results/phase3/stage_b_metrics.json)记录 Summary 两种子 142/542、DeepSets 两种子 143/543 与 Set Transformer 均通过原测试集的 15/15 覆盖检查。三者 H₀ 的 68% 区间宽度中位数为 21.84、16.91 和 18.01 km s⁻¹ Mpc⁻¹。原测试集上部分单项秩检验的未校正 p 值低于 0.05。Exp 3 另取的独立目录上，DeepSets 4D 混合模型通过 13/15，两个失败项均为 κ 的覆盖率。这限制了对严格门控和表征优劣的泛化解释。

[Stage B 独立确认](results/phase3_calibrated/stage_b_independent_confirmation.json)为 Summary 14/15、DeepSets 12/15，Set Transformer 被暂停。因此首轮结果不能用于宣称稳健的全模型门控已打开。

[Stage C 32 万目录版本](results/phase3_v3/stage_c_metrics.json)的三种模型通过 30/33、32/33、31/33 项。[首次新留出集校准](results/phase3_calibrated/stage_c_calibrated_metrics.json)分别通过 28/33、30/33、29/33。潜变量高斯校准使用验证目录拟合和按验证对数密度选模型。[HBI 复核](results/phase3_calibrated/stage_c_hbi_refinement.json)对同一确定性似然使用两次独立的重要性采样，并列记录有效样本量和重复距离。原 10D HBI 链的最大 split-R̂ 为 1.902。

[第二轮独立复核](results/phase3_adaptive_calibration/stage_c_calibrated_metrics.json)已完成的 Summary、DeepSets 各为 33/33，Set Transformer 被暂停。结果保留为部分进展，不能按测试表现选择其中一轮替代其他记录。HBI 重要性复核完成 4/8 份目录，完整高维基准仍待验收。

[Exp 3 原版](results/phase3/exp3_metrics.json)保留全部交叉消融和边界释放结果。[独立复核](results/phase3_calibrated/exp3_fresh_calibration.json)使用新模拟目录检查各模型，按分阶段红移边界链接尾部证据。消融对比只有在对应单元全部达到校准标准时才放行。

## Phase 4

[直接样本量实验](results/phase4_full/exp4_fixed_n.json)已输出 N=50、100、300 的指标，N=600、1000 未完成。[N=300 重组](results/phase4_full/exp4_recombination.json)通过 8/15 覆盖检查，23 份目录的重要性 ESS < 100。[演化实验](results/phase4_full/exp5_systematics.json)静态自由边界拟合完成 20/21，演化联合模型训练被暂停。

[修正传播实验](results/phase4_full/exp7_joint_recovery.json)的 N=150 12D 拟合完成 36/39，N=600 未完成。8→10 红移漂移审核只完成 H₀ 固定干扰参数切片：中位数变化 0.0487σ，宽度变化 0.0692σ，超过 0.02σ 容差。Ξ₀ 切片和完整 JSON 尚未输出；该结果只留在日志，不能写成完整稳定性通过。

## Phase 5

GWOSC v9 搜索表含 1,841 个 O4b 候选和 45 个工程期候选。PE 汇总的 373 个波形结果行属于 104 个候选。其余 1,782 个候选没有公开 PE 汇总。FAR 两档分别标出 105 和 95 个候选。

两个注入文件均已通过 Zenodo MD5 校验。分轮次检查处理了累计文件的 2,504,653 行和 O4a+O4b 文件的 2,959,534 行。O4a、O4b 在 FAR < 1 yr⁻¹ 时恢复注入数分别为 482,163 和 504,666，两个文件的计数一致。选择权重仅用于指定种群和阈值的敏感性审计。[注入审计](results/phase5/gwtc5_injection_audit.json)

[冻结证据](reports/delivery_evidence.json)核对到 39 个公开 PE 文件的校验收据，合计 8.964 GB；两个注入文件合计 4.084 GB。最后完成的 PE 先验审核为 34 个事件。清单中旧缓存计数 36 不作为课程版本的当前下载数，原始数值文件保持原样。

104 个有 PE 汇总的事件用于域偏移诊断。比较固定模拟基准后，质量比、距离和距离不确定度的 Wasserstein 距离超过模拟目录间差异的第 95 百分位。[候选清单](results/phase5/gwtc5_manifest.json) · [候选完整性图](results/phase5/gwtc5_candidate_completeness.png) · [域偏移](results/phase5/gwtc5_domain_shift.json)

已使用官方公开的两个后验文件回算 GWTC‑5.0 FullPop‑4.0 纯谱 H₀ 区间。合并中位数为 70.08 km s⁻¹ Mpc⁻¹，68.3% 等尾区间为 [56.67, 85.22]。GWTC‑4.0 官方两管线的等权复算中位数为 113.42。Magaña Hernandez 与 Palmese 的 152 事件原始数据重拟合仍未执行。[文献对照](results/phase5/gwtc_literature_reference.json)

全候选三方推断依然缺少部分逐事件观测和与候选规则匹配的地面背景似然。逐事件重加权审计的作用是检验 PE 坐标和先验。独立的真实目录 H₀ 后验没有通过发布门控。[逐事件 PE 审计](results/phase5/gwtc5_event_pe_audit.json)

## 交付文件

[交付与复现入口](reports/README.md) · [技术报告 PDF](reports/technical_report.pdf) · [技术报告源文件](reports/technical_report.md) · [课堂 PowerPoint](reports/spectral_siren_course_talk.pptx) · [课堂 PDF](reports/spectral_siren_course_talk.pdf) · [中文逐页讲稿](reports/speaker_notes.pdf) · [答辩准备](reports/qa_preparation.pdf)

2026-12-05 交付检查：25 个冻结来源的 SHA-256 一致，PPTX 17 页和 17 份嵌入备注完整，报告/课件/讲稿/Q&A PDF 分别为 9/17/5/3 页，无缺字警告。重做了“Deep Space Observatory”风格 10 分钟版 PPTX、修复了 Figure 1 文字压线、补充了 6 页可视化答辩备用页与专业答辩口径，并完成渲染复核。模型、后验校准和种群的 19 项针对性测试通过。一键重建和交付验证命令均已实际执行；训练、HBI 与下载进程为空。当前分支与既有未提交工作保留，未提交或推送。[自动验收记录](reports/delivery_validation.json)
