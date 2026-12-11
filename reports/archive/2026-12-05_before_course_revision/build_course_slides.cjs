const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const PptxGenJS = require('pptxgenjs');

const root = path.resolve(__dirname, '..');
const pptx = new PptxGenJS();
pptx.layout = 'LAYOUT_WIDE';
pptx.title = '用双黑洞质量谱测量宇宙膨胀';
pptx.subject = 'Cosmology and Galaxy Formation · 12–15 minute course talk';
pptx.lang = 'zh-CN';
pptx.theme = { headFontFace: 'Microsoft YaHei', bodyFontFace: 'Microsoft YaHei', lang: 'zh-CN' };

const palette = { paper: 'F5F1E8', white: 'FFFFFF', ink: '182A2B', dark: '14292A',
  secondary: '465C59', teal: '126761', cyan: '80C3B5', cream: 'F6DBAA', amber: '9A4C2D',
  line: 'C9D5CA', faint: 'E6EEE5' };

function read(relative, fallback = null) {
  const file = path.join(root, relative);
  return fs.existsSync(file) ? JSON.parse(fs.readFileSync(file)) : fallback;
}

function txt(slide, value, x, y, w, h, opts = {}) {
  slide.addText(value, { x, y, w, h, margin: 0, valign: 'mid', fontFace: 'Microsoft YaHei', lang: 'zh-CN',
    fontSize: 20, color: palette.ink, ...opts });
}

function box(slide, x, y, w, h, color) {
  slide.addShape(pptx.ShapeType.rect, { x, y, w, h, line: { color, transparency: 100 }, fill: { color } });
}

function heading(section, title, subtitle) {
  const slide = pptx.addSlide();
  slide.background = { color: palette.paper };
  txt(slide, section, 0.66, 0.38, 12, 0.23, { color: palette.teal, bold: true, fontSize: 12, charSpacing: 2 });
  txt(slide, title, 0.66, 0.72, 12, 0.69, { bold: true, fontSize: 35 });
  if (subtitle) txt(slide, subtitle, 0.68, 1.48, 11.95, 0.4, { color: palette.secondary, fontSize: 16 });
  return slide;
}

function figure(slide, rel, x, y, w, h, description) {
  const file = path.join(root, rel);
  box(slide, x, y, w, h, palette.white);
  const png = fs.readFileSync(file);
  const width = png.readUInt32BE(16);
  const height = png.readUInt32BE(20);
  const scale = Math.min((w - 0.22) / width, (h - 0.20) / height);
  slide.addImage({ path: file, x: x + (w - width * scale) / 2, y: y + (h - height * scale) / 2,
    w: width * scale, h: height * scale, altText: description });
}

function equation(slide, latex, x, y, w, h, description) {
  const render = spawnSync(process.env.SPECTRAL_PYTHON || path.join(root, '.venv/bin/python'), ['-c', `
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig = plt.figure(figsize=(7.5, 1))
label = fig.text(0.5, 0.5, '$' + sys.argv[1] + '$', ha='center', va='center', fontsize=22, color='#126761')
fig.canvas.draw()
box = label.get_window_extent().transformed(fig.dpi_scale_trans.inverted()).expanded(1.06, 1.18)
fig.savefig(sys.stdout.buffer, format='png', dpi=220, transparent=True, bbox_inches=box)
`, latex], { maxBuffer: 1048576 });
  if (render.status !== 0) throw new Error(render.stderr.toString());
  const width = render.stdout.readUInt32BE(16);
  const height = render.stdout.readUInt32BE(20);
  const scale = Math.min(w / width, h / height);
  slide.addImage({ data: `image/png;base64,${render.stdout.toString('base64')}`, x, y: y + (h - height * scale) / 2,
    w: width * scale, h: height * scale, altText: description });
}

function footer(slide, source) {
  txt(slide, source, 0.68, 7.04, 11.65, 0.21, { fontSize: 9.4, color: palette.secondary });
  txt(slide, String(pptx._slides.length).padStart(2, '0'), 12.24, 7.02, 0.43, 0.25,
      { fontSize: 10, bold: true, color: palette.teal, align: 'right' });
}

function note(slide, text) { slide.addNotes(text); }

function side(slide, value, title, body, y) {
  txt(slide, value, 9.42, y, 3.19, 0.51, { fontSize: 28, bold: true, color: palette.teal });
  txt(slide, title, 9.43, y + 0.58, 3.18, 0.34, { fontSize: 17, bold: true });
  txt(slide, body, 9.43, y + 0.99, 3.15, 0.74, { fontSize: 15, color: palette.secondary, valign: 'top' });
}

const stageB = read('results/phase3/stage_b_metrics.json');
const stageC = read('results/phase3_calibrated/stage_c_calibrated_metrics.json');
const exp4 = read('results/phase4_full/exp4_fixed_n.json', { direct: {} });
const exp5 = read('results/phase4_full/exp5_systematics.json', {});
const exp7 = read('results/phase4_full/exp7_joint_recovery.json', { simulation: {} });
const manifest = read('results/phase5/gwtc5_manifest.json');

{
  const slide = pptx.addSlide();
  slide.background = { color: palette.dark };
  txt(slide, 'COSMOLOGY AND GALAXY FORMATION', 0.77, 0.67, 11.8, 0.3,
      { fontFace: 'Aptos', fontSize: 15, charSpacing: 2.2, bold: true, color: palette.cyan });
  txt(slide, '用双黑洞质量谱\n测量宇宙膨胀', 0.76, 1.85, 8.4, 2.05,
      { fontSize: 47, bold: true, color: palette.paper, valign: 'top' });
  txt(slide, '从引力波前向模拟到哈勃常数的贝叶斯推断', 0.81, 4.4, 8.42, 0.45,
      { fontSize: 20, color: palette.paper });
  txt(slide, '课程研究汇报  ·  2026 年 12 月', 0.81, 6.67, 9, 0.3,
      { fontSize: 14, color: palette.cyan });
  // Nested circles depict distance shells and the increasing detector-frame mass feature.
  for (const diameter of [3.7, 3.05, 2.4, 1.75, 1.10]) {
    slide.addShape(pptx.ShapeType.ellipse, { x: 10.43 - diameter / 2, y: 3.93 - diameter / 2,
      w: diameter, h: diameter, line: { color: palette.cyan, transparency: 40, width: 1.2 },
      fill: { color: palette.dark, transparency: 100 } });
  }
  for (const [x, y, d] of [[10.36, 3.86, 0.14], [11.12, 3.05, 0.18], [11.76, 2.67, 0.24]]) {
    slide.addShape(pptx.ShapeType.ellipse, { x, y, w: d, h: d, line: { color: palette.cream }, fill: { color: palette.cream } });
  }
  note(slide, '0:40。先回忆 Ia 超新星的哈勃图。对双黑洞通常只有引力波距离，缺少逐事件宿主红移。今天的问题是能否把双黑洞整体的质量谱当作统计标尺，以及这种推断在哪些条件下通过校准。');
}

{
  const slide = heading('物理机制', '质量峰随距离向高质量移动', 'Exp 1 在三个哈勃常数设定下模拟同一类双黑洞种群。');
  figure(slide, 'results/phase1/exp1_dL_binned_peak.png', 0.68, 2.02, 8.35, 4.73, '距离分箱下的探测器坐标系质量峰');
  equation(slide, String.raw`\mathcal{M}_{\rm det}=(1+z)\mathcal{M}_{\rm src}`, 9.40, 2.35, 3.10, 0.55,
      '探测器坐标系啁啾质量等于源坐标系啁啾质量乘以一加红移');
  txt(slide, '低红移近似', 9.40, 3.00, 1.48, 0.48, { fontSize: 16, bold: true });
  equation(slide, String.raw`z\simeq H_0d_L/c`, 10.87, 3.02, 1.65, 0.42, '红移约等于 H0 乘光度距离除以光速');
  txt(slide, '给定探测器质量，较高的 H₀ 对应较低的源坐标系质量。', 9.40, 3.76, 3.10, 1.14,
      { fontSize: 18, color: palette.secondary, valign: 'top' });
  txt(slide, '距离分箱中的峰形还受到探测选择的影响。', 9.40, 5.32, 3.10, 0.88,
      { fontSize: 15, color: palette.secondary, valign: 'top' });
  footer(slide, '来源  ·  Exp 1 模拟  ·  Ezquiaga & Holz (2022)');
  note(slide, '1:35。展示横轴的距离以及各组质量峰。观测到的是 Mdet，单个事件无法区分红移质量缩放与源质量。若种群有稳定峰位，近处事件约束源峰，远处分箱增加对 H₀ 的敏感性。高红移处不同质量的可探测率也不同，因此不能把折线直接当成无选择效应的哈勃图。');
}

{
  const slide = heading('推断方法', '模拟与 HBI 共用固定 N 的选择规则', '先指定每个目录的探测数，再通过带噪 SNR 的检测门槛。');
  const stages = [
    ['种群', '截断幂律 + 质量峰\n红移率与宇宙学'],
    ['观测', '距离与探测器质量\n噪声、SNR 与选择'],
    ['后验', '网格 / MCMC HBI\n摘要特征与集合编码'],
    ['验收', '独立模拟目录上的 SBC\n可信区间与联合覆盖'],
  ];
  stages.forEach(([name, text], i) => {
    const x = 0.70 + i * 3.11;
    box(slide, x, 2.34, 2.74, 2.07, i === 3 ? palette.dark : palette.faint);
    txt(slide, name, x + 0.19, 2.58, 2.36, 0.48, { bold: true, fontSize: 24, color: i === 3 ? palette.cyan : palette.teal });
    txt(slide, text, x + 0.19, 3.16, 2.37, 0.90, { fontSize: 15.5, color: i === 3 ? palette.paper : palette.secondary });
    if (i < 3) txt(slide, '→', x + 2.78, 3.03, 0.28, 0.45, { fontFace: 'Aptos', color: palette.teal, fontSize: 23 });
  });
  box(slide, 0.70, 4.90, 12.02, 1.27, palette.white);
  txt(slide, '固定探测数的目录似然', 0.98, 5.22, 3.55, 0.35, { bold: true, fontSize: 17 });
  equation(slide, String.raw`\mathcal{L}\propto\prod_r\left[P_{\rm det,r}(\Lambda)^{-N_r}\prod_{i\in r}p_r(x_i,\rm det\mid\Lambda)\right]`,
      4.35, 5.06, 7.85, 0.70, '固定各轮次探测数的分轮条件似然');
  footer(slide, '来源  ·  Proposal §4–5  ·  Leyde et al. (2024)');
  note(slide, '1:40。按固定 N 条件化意味着每个事件的似然都带一个探测效率的倒数。网络输入四个量：对数探测器啁啾质量、质量比、对数光度距离、对数距离不确定度。三个概率模型共享神经样条流，编码器是主要区别。后验覆盖的直观含义是重复生成许多目录，真值落入标称可信区间的频率应匹配该标称比例。');
}

{
  const slide = heading('校准 · 4D', '三种后验估计器通过首轮 4D 覆盖检查', 'N = 150，每种模型用同一批 1,000 份留出目录检验。');
  const rows = [['Summary+NSF', 'summary_nsf'], ['DeepSets+NSF', 'deepsets_nsf'], ['Set Transformer+NSF', 'settransformer_nsf']];
  rows.forEach(([name, key], i) => {
    const d = stageB['sbc_' + key];
    const value = d.marginal_coverage.H0.width68_median;
    const y = 2.42 + i * 1.08;
    txt(slide, name, 0.78, y - 0.07, 3.40, 0.44, { bold: true, fontFace: 'Aptos', fontSize: 19.5 });
    box(slide, 4.19, y, value * 0.26, 0.30, i === 1 ? palette.teal : '8AAEA7');
    txt(slide, value.toFixed(2), 4.33 + value * 0.26, y - 0.07, 1.05, 0.42,
        { bold: true, fontFace: 'Aptos', fontSize: 19, color: palette.teal });
    txt(slide, d.coverage_pass_count + '/' + d.coverage_total_checks, 11.12, y - 0.07, 1.35, 0.42,
        { bold: true, fontFace: 'Aptos', fontSize: 19, color: palette.teal, align: 'right' });
  });
  txt(slide, 'H₀ 的 68% 区间宽度中位数  ·  km s⁻¹ Mpc⁻¹', 4.18, 5.83, 6.20, 0.44,
      { color: palette.secondary, fontSize: 14.5 });
  txt(slide, '覆盖检查', 10.74, 5.83, 1.74, 0.44, { color: palette.secondary, align: 'right', fontSize: 14.5 });
  txt(slide, 'Stage A 网格加密差异为 0.284%。独立复核中，DeepSets 的 κ 仍有覆盖偏差。', 0.78, 6.48, 11.8, 0.31,
      { color: palette.secondary, fontSize: 15 });
  footer(slide, '来源  ·  Phase 2 网格误差  ·  Phase 3 Stage B 指标');
  note(slide, '1:40。四个参数是 H₀、峰位、幂律斜率和红移率指数。每个参数三项覆盖，联合 TARP 再三项，共十五项。首轮 DeepSets 的 H₀ 区间最窄，对 12 个 HBI 对照目录的平均 H₀ Wasserstein 距离为 0.219 个 HBI 标准差。摘要和 DeepSets 分别使用两个种子后验的等权混合。另一个留出集中 κ 的 50% 和 90% 覆盖超出二项允许带，因此首轮结果的泛化有明确边界。');
}

{
  const slide = heading('校准 · 10D', '增加模拟数据后，10D 比较仍未过门控', '重新校准使用验证数据拟合，并在 1,000 份全新的模拟目录上检验。');
  const names = ['Summary+NSF', 'DeepSets', 'Set Transformer'];
  Object.values(stageC.models).forEach((model, i) => {
    const x = 0.70 + i * 4.13;
    box(slide, x, 2.32, 3.68, 2.36, palette.white);
    txt(slide, names[i], x + 0.20, 2.65, 3.27, 0.36, { bold: true, fontFace: 'Aptos', fontSize: 20 });
    txt(slide, model.sbc.coverage_pass_count + '/33', x + 0.20, 3.11, 3.23, 1.04,
        { bold: true, fontFace: 'Aptos', fontSize: 48, color: palette.amber });
  });
  txt(slide, '原始 10D HBI 链中最大的 split-R̂ 为 1.902。', 0.75, 5.18, 11.85, 0.42,
      { fontSize: 21, bold: true });
  txt(slide, '这两项诊断共同限制了高维后验间的定量比较。', 0.75, 5.87, 11.85, 0.42,
      { fontSize: 18, color: palette.secondary });
  footer(slide, '来源  ·  320,000 训练目录版本  ·  Stage C 新留出集');
  note(slide, '1:15。10D 放开峰比例、峰宽、截断、平滑和质量比等种群参数。此前把训练样本提高到了 32 万再训练，仍有缺口。新的潜变量高斯校准按验证集对数密度选择，最终测试不回用已有目录。比较受到模型覆盖与参考链两个独立问题的限制。');
}

{
  const slide = heading('消融 · EXP 3', '自由质量截断可能显著拓宽 H₀ 区间', '对含峰和无峰的模拟分别匹配拟合模型，观察峰与边界的交互。');
  figure(slide, 'results/phase3/exp3_2x2_interaction.png', 0.68, 2.04, 8.48, 4.62, '质量特征二乘二交互的模拟诊断');
  side(slide, '13.23', '区间宽度交互诊断', '单位为 km s⁻¹ Mpc⁻¹。部分自由截断模型未通过覆盖检查。', 2.61);
  txt(slide, '红移尾部的三个阶段上限均通过 0.5% 容差。', 9.43, 5.13, 3.15, 0.87,
      { fontSize: 15.5, bold: true, color: palette.teal });
  footer(slide, '来源  ·  Exp 3 交叉消融  ·  Phase 1 分阶段红移尾部');
  note(slide, '1:25。左图看峰和截断共同约束 H₀ 的方式。放开边界后有峰模型的中位区间宽度增加约十二，无峰模型增加约二十五。右图是相对先验的边际信息增益。这里的数值来自校准尚未全部通过的诊断，可以展示方向和可复现的实验设计。');
}

{
  const slide = heading('扩展 · EXP 4 / 5 / 7', '样本量、种群演化与传播需要分别检验', '数值指标均来自模拟目录。');
  const plot = ['results/phase4_full/exp4_direct_and_recombination.png', 'results/phase4_full/exp4_fixed_n.png']
    .find(file => fs.existsSync(path.join(root, file)));
  if (plot) {
    figure(slide, plot, 0.70, 2.05, 8.43, 4.51, '不同事件数的直接训练与重组覆盖检查');
  } else {
    box(slide, 0.70, 2.08, 8.43, 4.55, palette.white);
    txt(slide, '独立训练和子目录重组', 0.97, 2.44, 7.73, 0.50, { fontSize: 24, bold: true });
    Object.entries(exp4.direct).forEach(([n, r], i) => {
      txt(slide, 'N = ' + n, 0.96, 3.31 + i * 0.45, 2.3, 0.40, { fontSize: 18, bold: true });
      txt(slide, `${r.sbc.coverage_pass_count}/${r.sbc.coverage_total_checks} 覆盖项`, 3.32, 3.31 + i * 0.45, 3.4, 0.40, { fontSize: 18, color: palette.teal });
    });
  }
  txt(slide, '质量谱演化', 9.43, 2.42, 3.14, 0.39, { bold: true, fontSize: 19, color: palette.teal });
  txt(slide, exp5.quality_gate?.joint_evolution_allowed ? '有界峰位演化的联合模型通过本轮 SBC。' : '联合恢复与静态失配试验采用各自的校准检查。',
      9.43, 2.97, 3.15, 1.12, { fontSize: 16, color: palette.secondary, valign: 'top' });
  txt(slide, '修正引力波传播', 9.43, 4.42, 3.14, 0.39, { bold: true, fontSize: 19, color: palette.teal });
  txt(slide, exp7.official_joint_forecast_allowed ? '扩展联合模拟满足发布门控。' : 'zmax = 8 的小 Ξ₀ 尾部通过核查，联合预测仍受高维门控约束。',
      9.43, 4.96, 3.15, 1.19, { fontSize: 16, color: palette.secondary, valign: 'top' });
  footer(slide, '来源  ·  Phase 4 实验输出');
  note(slide, '1:35。解释子目录为什么必须互不重叠，组合后验需要去掉 K−1 次先验。每档 N 使用不同的训练与测试目录。演化试验主动区分峰位变化、截断共演化以及质量谱家族失配。修正传播的 GW 距离改 SNR 与观测核，背景宇宙学决定体积元。');
}

{
  const slide = heading('真实目录 · EXP 6', '公开 PE 汇总覆盖 104 个候选', 'GWTC-5.0 搜索表覆盖 O4b 和之前的工程期。累计注入覆盖 O1–O4b。');
  figure(slide, 'results/phase5/gwtc5_domain_shift.png', 0.68, 2.04, 8.36, 4.68, '真实 PE 汇总代理与固定参考模拟的特征分布');
  side(slide, manifest.counts.candidate_events.toLocaleString('en-US'), '全部候选进入清单', 'FAR 两档只用于敏感性审计，分别标记 105 和 95 个候选。', 2.34);
  side(slide, manifest.counts.events_missing_pe_summary.toLocaleString('en-US'), '缺少公开 PE 汇总', '全候选 HBI 还需与选择规则匹配的背景触发似然。', 4.40);
  footer(slide, '来源  ·  GWOSC v9  ·  Zenodo 20348004、20348005、20348006、19500052');
  note(slide, '1:50。明确两种数据的范围：这里统计的 1,886 个是公开候选表中的 O4b 和工程期搜索触发，累计注入按 O1–O4b。104 个有公开 PE 汇总，是一个不同的样本。图显示 q、对数距离、距离误差的差异需要后续检验。单事件重加权和注入权重是可以核查的，整份候选目录还必须建模地面背景及缺失观测。');
}

{
  const slide = pptx.addSlide();
  slide.background = { color: palette.dark };
  txt(slide, '汇报结论', 0.76, 0.53, 11.64, 0.30, { color: palette.cyan, bold: true, fontSize: 13, charSpacing: 2 });
  txt(slide, '4D 对照满足首轮覆盖要求', 0.76, 1.38, 11.78, 0.80,
      { color: palette.paper, fontSize: 42, bold: true });
  const conclusions = [
    ['质量谱', '探测器坐标系的峰位随距离变化，选择函数参与决定峰形。'],
    ['高维与大样本', '对联合后验和子目录重组分别执行独立覆盖检查。'],
    ['GWTC-5.0', '完整候选清单、公开 PE 和注入校验已纳入审计，全候选推断仍有数据缺口。'],
  ];
  for (const [i, [name, sentence]] of conclusions.entries()) {
    const y = 2.75 + 0.94 * i;
    txt(slide, name, 0.79, y, 3.14, 0.47, { color: palette.cyan, fontSize: 19, bold: true });
    txt(slide, sentence, 4.05, y, 8.22, 0.63, { color: palette.paper, fontSize: 18 });
  }
  txt(slide, '技术报告 · 数值记录与复现入口', 0.79, 6.45, 11.47, 0.30, { color: palette.cyan, fontSize: 14 });
  note(slide, '0:50。回到开头的问题。模拟数据已经支撑四维比较，高维局限可以定位到覆盖和参考链。真实目录的结果现在是有证据的缺失审计。后续观测能增加目录规模，但需要同样的逐轮选择校验和背景模型。总口播时间约 12 分 30 秒。');
}

pptx.writeFile({ fileName: path.join(__dirname, 'spectral_siren_course_talk.pptx') });
