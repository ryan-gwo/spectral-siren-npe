const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const PptxGenJS = require('pptxgenjs');

const root = path.resolve(__dirname, '..');
const pptx = new PptxGenJS();
pptx.layout = 'LAYOUT_WIDE'; // 13.333" x 7.5"
pptx.author = 'Spectral Siren NPE Project';
pptx.title = '基于双黑洞质量谱的哈勃常数推断';
pptx.subject = 'Cosmology and Galaxy Formation · 10-minute course talk';
pptx.lang = 'zh-CN';
pptx.theme = { headFontFace: 'Microsoft YaHei', bodyFontFace: 'Microsoft YaHei', lang: 'zh-CN' };

// Deep Space Observatory Palette (NO '#' prefixes, NO 8-char hex)
const C = {
  navy: '0F1D2C',
  navyCard: '182A3D',
  paper: 'F7F5F0',
  white: 'FFFFFF',
  border: 'D8E0E6',
  teal: '0D6E6E',
  tealSoft: 'E6F2F1',
  amber: 'C86D2D',
  amberSoft: 'FCF0E6',
  slate: '4A5D6E',
  muted: '738594',
  cyan: '7AC5BC',
  gold: 'F2C97D',
  tintAlt: 'EEF3F4',
};

const W = 13.333;
const MARGIN = 0.62;
const USABLE_W = W - 2 * MARGIN; // 12.093"

const makeShadow = (opacity = 0.08) => ({
  type: 'outer',
  color: '0F1D2C',
  blur: 8,
  offset: 2,
  angle: 135,
  opacity,
});

function readJson(relative) {
  return JSON.parse(fs.readFileSync(path.join(root, relative), 'utf8'));
}

// Convert tokens like H₀, μₘ, σ_m, z_max, Ω_m, Ξ₀, λ_peak, m_min, m_max, δ_m, β_q, R̂, s⁻¹, 10⁻⁴ into clean PptxGenJS rich runs
function richRuns(text, baseOpts = {}) {
  const tokens = [
    ['H₀', [{ text: 'H' }, { text: '0', options: { subscript: true } }]],
    ['H_0', [{ text: 'H' }, { text: '0', options: { subscript: true } }]],
    ['μₘ', [{ text: 'μ' }, { text: 'm', options: { subscript: true } }]],
    ['μ_m', [{ text: 'μ' }, { text: 'm', options: { subscript: true } }]],
    ['Ωₘ', [{ text: 'Ω' }, { text: 'm', options: { subscript: true } }]],
    ['Ω_m', [{ text: 'Ω' }, { text: 'm', options: { subscript: true } }]],
    ['Ξ₀', [{ text: 'Ξ' }, { text: '0', options: { subscript: true } }]],
    ['Ξ_0', [{ text: 'Ξ' }, { text: '0', options: { subscript: true } }]],
    ['λ_peak', [{ text: 'λ' }, { text: 'peak', options: { subscript: true } }]],
    ['σ_ln dL', [{ text: 'σ' }, { text: 'ln d', options: { subscript: true } }, { text: 'L', options: { subscript: true } }]],
    ['σ_m', [{ text: 'σ' }, { text: 'm', options: { subscript: true } }]],
    ['β_q', [{ text: 'β' }, { text: 'q', options: { subscript: true } }]],
    ['m_min', [{ text: 'm' }, { text: 'min', options: { subscript: true } }]],
    ['m_max', [{ text: 'm' }, { text: 'max', options: { subscript: true } }]],
    ['δ_m', [{ text: 'δ' }, { text: 'm', options: { subscript: true } }]],
    ['z_max', [{ text: 'z' }, { text: 'max', options: { subscript: true } }]],
    ['M_⊙', [{ text: 'M' }, { text: '⊙', options: { subscript: true } }]],
    ['m₁⁻¹', [{ text: 'm' }, { text: '1', options: { subscript: true } }, { text: '−1', options: { superscript: true } }]],
    ['m₁', [{ text: 'm' }, { text: '1', options: { subscript: true } }]],
    ['m₂', [{ text: 'm' }, { text: '2', options: { subscript: true } }]],
    ['x₁₅₀', [{ text: 'x' }, { text: '150', options: { subscript: true } }]],
    ['x₁', [{ text: 'x' }, { text: '1', options: { subscript: true } }]],
    ['P_det(Λ)⁻ᴺ', [{ text: 'P' }, { text: 'det', options: { subscript: true } }, { text: '(Λ)' }, { text: '−N', options: { superscript: true } }]],
    ['P_det', [{ text: 'P' }, { text: 'det', options: { subscript: true } }]],
    ['ρ_obs', [{ text: 'ρ' }, { text: 'obs', options: { subscript: true } }]],
    ['d_L', [{ text: 'd' }, { text: 'L', options: { subscript: true } }]],
    ['V_c', [{ text: 'V' }, { text: 'c', options: { subscript: true } }]],
    ['M_c', [{ text: 'M' }, { text: 'c', options: { subscript: true } }]],
    ['(1+z)^(κ−1)', [{ text: '(1+z)' }, { text: 'κ−1', options: { superscript: true } }]],
    ['^{K−1}', [{ text: 'K−1', options: { superscript: true } }]],
    ['x_i', [{ text: 'x' }, { text: 'i', options: { subscript: true } }]],
    ['D_k', [{ text: 'D' }, { text: 'k', options: { subscript: true } }]],
    ['q_φ', [{ text: 'q' }, { text: 'φ', options: { subscript: true } }]],
    ['w₆₈', [{ text: 'w' }, { text: '68', options: { subscript: true } }]],
    ['km s⁻¹ Mpc⁻¹', [{ text: 'km s' }, { text: '−1', options: { superscript: true } }, { text: ' Mpc' }, { text: '−1', options: { superscript: true } }]],
    ['yr⁻¹', [{ text: 'yr' }, { text: '−1', options: { superscript: true } }]],
    ['10⁻⁴', [{ text: '10' }, { text: '−4', options: { superscript: true } }]],
    ['ℝ¹²⁸', [{ text: 'ℝ', options: { fontFace: 'DejaVu Sans' } }, { text: '128', options: { superscript: true } }]],
    ['R̂', [{ text: 'R\u0302', options: { fontFace: 'DejaVu Sans' } }]],
  ];

  // Build sorted regex matching longest tokens first
  const escaped = tokens.map(([k]) => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const re = new RegExp('(' + escaped.join('|') + ')', 'g');
  const map = new Map(tokens);
  const runs = [];
  const parts = String(text).split(re);
  for (const part of parts) {
    if (!part) continue;
    if (map.has(part)) {
      for (const seg of map.get(part)) {
        runs.push({ text: seg.text, options: { ...baseOpts, ...(seg.options || {}) } });
      }
    } else {
      runs.push({ text: part, options: { ...baseOpts } });
    }
  }
  return runs.length ? runs : [{ text: '', options: { ...baseOpts } }];
}

function addRichText(slide, text, x, y, w, h, opts = {}) {
  const { fontFace = 'Microsoft YaHei', fontSize = 15, color = C.navy, bold = false,
          italic = false, align = 'left', valign = 'middle', margin = 0, lineSpacingMultiple } = opts;
  const baseOpts = { fontFace, fontSize, color, bold, italic, lang: 'zh-CN' };
  const boxOpts = { x, y, w, h, margin, align, valign };
  if (lineSpacingMultiple) boxOpts.lineSpacingMultiple = lineSpacingMultiple;
  const lines = String(text).split('\n');
  const runs = [];
  lines.forEach((line, idx) => {
    const lineRuns = richRuns(line, baseOpts);
    if (idx < lines.length - 1 && lineRuns.length) {
      lineRuns[lineRuns.length - 1].options.breakLine = true;
    }
    runs.push(...lineRuns);
  });
  slide.addText(runs, boxOpts);
}

function addCard(slide, x, y, w, h, opts = {}) {
  const { fill = C.white, border = C.border, accentColor = null, shadow = true, accentTop = false } = opts;
  const shapeOpts = {
    x, y, w, h,
    fill: { color: fill },
    line: border ? { color: border, width: 0.75 } : { color: fill, transparency: 100 },
  };
  if (shadow) shapeOpts.shadow = makeShadow(0.06);
  slide.addShape(pptx.ShapeType.rect, shapeOpts);
  if (accentColor) {
    if (accentTop) {
      slide.addShape(pptx.ShapeType.rect, {
        x, y, w, h: 0.06,
        fill: { color: accentColor },
        line: { color: accentColor, transparency: 100 },
      });
    } else {
      slide.addShape(pptx.ShapeType.rect, {
        x, y, w: 0.075, h,
        fill: { color: accentColor },
        line: { color: accentColor, transparency: 100 },
      });
    }
  }
}

function addImageFit(slide, rel, x, y, w, h, description, opts = {}) {
  const { card = true, padding = 0.08, accentColor = null } = opts;
  if (card) {
    addCard(slide, x, y, w, h, { fill: C.white, border: C.border, accentColor });
  }
  const file = path.join(root, rel);
  const png = fs.readFileSync(file);
  const origW = png.readUInt32BE(16);
  const origH = png.readUInt32BE(20);
  const availW = w - 2 * padding;
  const availH = h - 2 * padding;
  const scale = Math.min(availW / origW, availH / origH);
  const drawW = origW * scale;
  const drawH = origH * scale;
  slide.addImage({
    path: file,
    x: x + (w - drawW) / 2,
    y: y + (h - drawH) / 2,
    w: drawW,
    h: drawH,
    altText: description,
  });
}

function addEquation(slide, latex, x, y, w, h, description, colorHex = '#0D6E6E', fontSize = 22) {
  const py = process.env.SPECTRAL_PYTHON || path.join(root, '.venv/bin/python');
  const render = spawnSync(py, ['-c', `
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig = plt.figure(figsize=(8.0, 1.2))
label = fig.text(0.5, 0.5, '$' + sys.argv[1] + '$', ha='center', va='center', fontsize=int(sys.argv[3]), color=sys.argv[2])
fig.canvas.draw()
box = label.get_window_extent().transformed(fig.dpi_scale_trans.inverted()).expanded(1.04, 1.14)
fig.savefig(sys.stdout.buffer, format='png', dpi=260, transparent=True, bbox_inches=box, pad_inches=0.03)
`, latex, colorHex, String(fontSize)], { maxBuffer: 2097152 });
  if (render.status !== 0) {
    throw new Error('Equation render failed: ' + render.stderr.toString());
  }
  const origW = render.stdout.readUInt32BE(16);
  const origH = render.stdout.readUInt32BE(20);
  const scale = Math.min(w / origW, h / origH);
  const drawW = origW * scale;
  const drawH = origH * scale;
  slide.addImage({
    data: `image/png;base64,${render.stdout.toString('base64')}`,
    x: x + (w - drawW) / 2,
    y: y + (h - drawH) / 2,
    w: drawW,
    h: drawH,
    altText: description,
  });
}

function addHeader(badgeText, title, subtitle, isBackup = false) {
  const slide = pptx.addSlide();
  slide.background = { color: C.paper };
  const badgeW = Math.min(3.9, Math.max(1.8, badgeText.length * 0.145 + 0.45));
  const pillFill = isBackup ? C.amberSoft : C.tealSoft;
  const pillColor = isBackup ? C.amber : C.teal;
  slide.addShape(pptx.ShapeType.rect, {
    x: MARGIN, y: 0.34, w: badgeW, h: 0.29,
    fill: { color: pillFill },
    line: { color: pillColor, width: 0.6 },
  });
  addRichText(slide, badgeText, MARGIN + 0.10, 0.34, badgeW - 0.20, 0.29, {
    fontSize: 10.5, bold: true, color: pillColor, align: 'center',
  });
  addRichText(slide, title, MARGIN, 0.70, USABLE_W, 0.54, {
    fontSize: 27, bold: true, color: C.navy, valign: 'middle',
  });
  if (subtitle) {
    addRichText(slide, subtitle, MARGIN, 1.27, USABLE_W, 0.34, {
      fontSize: 13.5, color: C.slate, valign: 'middle',
    });
  }
  return slide;
}

function addStyledTable(slide, rows, x, y, widths, opts = {}) {
  const { rowH = 0.48, fontSize = 12.5, headerSize = 12.5 } = opts;
  const totalW = widths.reduce((a, b) => a + b, 0);
  rows.forEach((row, rIdx) => {
    const isHdr = rIdx === 0;
    const rowY = y + rIdx * rowH;
    slide.addShape(pptx.ShapeType.rect, {
      x, y: rowY, w: totalW, h: rowH - 0.02,
      fill: { color: isHdr ? C.navy : (rIdx % 2 === 1 ? C.white : C.tintAlt) },
      line: { color: isHdr ? C.navy : C.border, width: 0.5 },
    });
    let cx = x;
    row.forEach((cell, cIdx) => {
      addRichText(slide, String(cell), cx + 0.12, rowY + 0.04, widths[cIdx] - 0.24, rowH - 0.10, {
        fontSize: isHdr ? headerSize : fontSize,
        bold: isHdr || cIdx === 0,
        color: isHdr ? C.paper : (cIdx === 0 ? C.navy : C.slate),
      });
      cx += widths[cIdx];
    });
  });
}

const content = readJson('reports/course_talk_content.json');
const evidence = readJson('reports/delivery_evidence.json');
const stageC_v3 = readJson('results/phase3_v3/stage_c_metrics.json');
const stageC_adap = readJson('results/phase3_adaptive_calibration/stage_c_calibrated_metrics.json');
const stageB_init = readJson('results/phase3/stage_b_metrics.json');
const stageB_conf = readJson('results/phase3_calibrated/stage_b_independent_confirmation.json');
const exp3_orig = readJson('results/phase3/exp3_metrics.json');
const exp3_fresh = readJson('results/phase3_calibrated/exp3_fresh_calibration.json');
const exp4_n = readJson('results/phase4_full/exp4_fixed_n.json');
const exp4_rec = readJson('results/phase4_full/exp4_recombination.json');
const exp5_sys = readJson('results/phase4_full/exp5_systematics.json');
const exp7_rec = readJson('results/phase4_full/exp7_joint_recovery.json');
const lit_ref = readJson('results/phase5/gwtc_literature_reference.json');
const inj_audit = readJson('results/phase5/gwtc5_injection_audit.json');

const notes = [];
let mainIdx = 0;
let backupIdx = 0;

function finishSlide(slide, source, isBackup = false, isDark = false) {
  const rec = isBackup ? content.backup_slides[backupIdx++] : content.main_slides[mainIdx++];
  const prefix = isBackup ? '答辩备用页。' : `建议讲述时长 ${rec.seconds} 秒。`;
  slide.addNotes(prefix + '\n\n' + rec.notes);
  notes.push({ ...rec, number: pptx._slides.length, backup: isBackup });

  if (!isDark) {
    slide.addShape(pptx.ShapeType.line, {
      x: MARGIN, y: 6.96, w: USABLE_W, h: 0,
      line: { color: C.border, width: 0.6 },
    });
    addRichText(slide, source, MARGIN, 7.03, 11.2, 0.24, {
      fontSize: 9.2, color: C.muted,
    });
    const pgLabel = String(pptx._slides.length).padStart(2, '0');
    slide.addShape(pptx.ShapeType.rect, {
      x: W - MARGIN - 0.44, y: 7.01, w: 0.44, h: 0.27,
      fill: { color: isBackup ? C.amberSoft : C.tealSoft },
      line: { color: isBackup ? C.amber : C.teal, width: 0.5 },
    });
    addRichText(slide, pgLabel, W - MARGIN - 0.44, 7.01, 0.44, 0.27, {
      fontSize: 9.5, bold: true, color: isBackup ? C.amber : C.teal, align: 'center',
    });
  }
}

// =========================================================================
// SLIDE 01 · HERO COVER (Dark Observatory Bookend)
// =========================================================================
{
  const s = pptx.addSlide();
  s.background = { color: C.navy };

  // Right orbital gravitational-wave motif
  const cx = 10.65, cy = 3.40;
  [4.3, 3.45, 2.6, 1.75, 0.95].forEach((d, idx) => {
    s.addShape(pptx.ShapeType.ellipse, {
      x: cx - d / 2, y: cy - d / 2, w: d, h: d,
      fill: { color: C.navy, transparency: 100 },
      line: { color: C.cyan, width: idx === 1 ? 1.4 : 0.9, transparency: 30 + idx * 10 },
    });
  });
  [[cx - 0.08, cy - 0.08, 0.16], [cx + 0.56, cy - 0.68, 0.22], [cx + 1.28, cy - 1.14, 0.28]].forEach(([px, py, sz]) => {
    s.addShape(pptx.ShapeType.ellipse, {
      x: px, y: py, w: sz, h: sz,
      fill: { color: C.gold },
      line: { color: C.gold, transparency: 100 },
    });
  });

  // Eyebrow badge
  s.addShape(pptx.ShapeType.rect, {
    x: 0.72, y: 0.72, w: 5.10, h: 0.34,
    fill: { color: C.navyCard },
    line: { color: C.cyan, width: 0.8 },
  });
  addRichText(s, 'COSMOLOGY & GALAXY FORMATION · 10-MIN TALK', 0.82, 0.72, 4.90, 0.34, {
    fontFace: 'DejaVu Sans', fontSize: 10.5, bold: true, color: C.cyan, align: 'center',
  });

  addRichText(s, '基于双黑洞质量谱的\n哈勃常数推断', 0.72, 1.48, 7.6, 1.85, {
    fontSize: 40, bold: true, color: C.paper, valign: 'top', lineSpacingMultiple: 1.15,
  });
  addRichText(s, '物理闭环模拟 · 神经后验校准 · 推广边界定量审计', 0.74, 3.56, 7.6, 0.45, {
    fontSize: 18.5, color: C.cyan,
  });

  // 3 compact scope cards along bottom
  const cards = [
    ['01 · 二维闭环验证', 'DeepSets + NSF 对标网格 HBI', C.cyan],
    ['02 · 严格统计校准', '1,000 留出 SBC · 9/9 覆盖与 0.151σ', C.gold],
    ['03 · 推广边界审计', '4D/10D 校准退化与 GWTC-5.0 域偏移', C.amber],
  ];
  cards.forEach(([hdr, sub, col], i) => {
    const bx = 0.72 + i * 4.02;
    addCard(s, bx, 4.78, 3.76, 1.15, { fill: C.navyCard, border: '2A4258', accentColor: col, accentTop: true, shadow: false });
    addRichText(s, hdr, bx + 0.20, 4.98, 3.36, 0.34, { fontSize: 14, bold: true, color: col });
    addRichText(s, sub, bx + 0.20, 5.38, 3.36, 0.42, { fontSize: 12.5, color: C.paper });
  });

  addRichText(s, '课程研究汇报  ·  2026 年 12 月 7 日  ·  主讲 11 页（9 分 20 秒）+ 6 页答辩备用', 0.72, 6.72, 11.8, 0.34, {
    fontSize: 12.5, color: C.muted,
  });
  finishSlide(s, '', false, true);
}

// =========================================================================
// SLIDE 02 · PHYSICAL MECHANISM (Hero Fig Left + Formula & Insight Stack Right)
// =========================================================================
{
  const s = addHeader(
    '01 · 物理机制',
    '质量谱峰位红移如何在无宿主星系时提供 H₀ 信息',
    '固定 Ω_m = 0.315 与源质量峰 μ_m = 35 M_⊙ 时的确定性宇宙学红移映射（未叠加选择效应与噪声）。'
  );
  addImageFit(s, 'reports/figures/mass_scale.png', MARGIN, 1.78, 7.65, 4.94, '固定源质量峰的红移映射曲线', { accentColor: C.teal });

  const rx = 8.52, rw = 4.19;
  addCard(s, rx, 1.78, rw, 1.56, { accentColor: C.teal });
  addRichText(s, '单事件的质量–红移简并', rx + 0.22, 1.90, rw - 0.36, 0.32, { fontSize: 14.5, bold: true, color: C.teal });
  addEquation(s, '\\mathcal{M}_{\\rm det}=(1+z)\\mathcal{M}_{\\rm src},\\quad d_L(z;H_0,\\Omega_m)', rx + 0.16, 2.30, rw - 0.28, 0.56, '红移与光度距离关系', '#0F1D2C', 17);
  addRichText(s, '单个事件只测探测器系质量与 d_L，z 未知。', rx + 0.22, 2.94, rw - 0.36, 0.30, { fontSize: 12, color: C.slate });

  addCard(s, rx, 3.52, rw, 1.72, { accentColor: C.amber });
  addRichText(s, '后验负相关的物理根源', rx + 0.22, 3.64, rw - 0.36, 0.32, { fontSize: 14.5, bold: true, color: C.amber });
  addRichText(
    s,
    '同距离下更高 H₀ → 更高红移 z。\n给定观测质量与 d_L，高 H₀ 要求更小推断源质量，构成 H₀–μ_m 负相关脊线；推断中亦同步放开未知 μ_m。',
    rx + 0.22, 4.02, rw - 0.36, 1.12,
    { fontSize: 12.0, color: C.slate, valign: 'top', lineSpacingMultiple: 1.24 }
  );

  addCard(s, rx, 5.42, rw, 1.30, { fill: C.navy, border: C.navy });
  addRichText(s, '物理闭环提示', rx + 0.22, 5.56, rw - 0.36, 0.28, { fontSize: 12.5, bold: true, color: C.cyan });
  addRichText(s, '实际目录似然必须计入探测选择与噪声（见下页及 Exp 1 分箱诊断）。', rx + 0.22, 5.90, rw - 0.36, 0.70, {
    fontSize: 12, color: C.paper, valign: 'top', lineSpacingMultiple: 1.2,
  });

  finishSlide(s, 'Ezquiaga & Holz 2022, PRL 129, 061102  ·  项目平直 ΛCDM 宇宙学模块 (Ω_m = 0.315)');
}

// =========================================================================
// SLIDE 03 · FORWARD MODEL & SELECTION LIKELIHOOD
// =========================================================================
{
  const s = addHeader(
    '02 · 前向模型与似然闭环',
    'O4a 探测选择同步进入正向模拟器与条件目录似然',
    '固定收集 N = 150 个探测事件，确保模拟生成与贝叶斯推断共享完全同源的选择归一化和噪声核。'
  );

  const steps = [
    ['01', '种群参数采样', '源质量 PL+Peak、质量比 q\n演化红移率 (1+z)^(κ−1) dV_c/dz', C.teal],
    ['02', '探测器系观测', '红移至探测器系质量与 d_L\nO4a SNR 与异方差 σ_ln dL', C.teal],
    ['03', '固定计数截断', '仅收录带噪 ρ_obs ≥ 8\n每份目录精确收满 N = 150', C.amber],
    ['04', '同源联合推断', '2D 数值网格 HBI 与 DeepSets\n共用同一观测核与 P_det(Λ)', C.navy],
  ];
  steps.forEach(([num, ttl, desc, col], i) => {
    const sx = MARGIN + i * 3.12;
    addCard(s, sx, 1.78, 2.74, 1.70, { accentColor: col, accentTop: true });
    s.addShape(pptx.ShapeType.rect, { x: sx + 0.18, y: 1.98, w: 0.42, h: 0.28, fill: { color: col }, line: { color: col } });
    addRichText(s, num, sx + 0.18, 1.98, 0.42, 0.28, { fontFace: 'DejaVu Sans', fontSize: 11, bold: true, color: C.white, align: 'center' });
    addRichText(s, ttl, sx + 0.68, 1.96, 1.92, 0.32, { fontSize: 14.5, bold: true, color: C.navy });
    addRichText(s, desc, sx + 0.18, 2.42, 2.40, 0.94, { fontSize: 12, color: C.slate, valign: 'top', lineSpacingMultiple: 1.25 });
    if (i < 3) {
      addRichText(s, '→', sx + 2.79, 2.42, 0.28, 0.42, { fontSize: 20, bold: true, color: C.teal, align: 'center' });
    }
  });

  // Middle likelihood equation card
  addCard(s, MARGIN, 3.66, USABLE_W, 1.44, { accentColor: C.teal });
  addRichText(s, '条件于固定探测数 N 的层次似然', MARGIN + 0.24, 3.84, 3.50, 0.36, { fontSize: 15.5, bold: true, color: C.teal });
  addRichText(s, '因 N 由实验方案固定、与 Λ 无关，总率被条件化，仅保留单事件选择归一因子 P_det(Λ)⁻ᴺ。', MARGIN + 0.24, 4.26, 3.60, 0.72, {
    fontSize: 12, color: C.slate, valign: 'top', lineSpacingMultiple: 1.2,
  });
  addEquation(s, '\\mathcal{L}(\\Lambda\\mid\\mathcal{D},N)=P_{\\rm det}(\\Lambda)^{-N}\\prod_{i=1}^{N}p(x_i,\\mathrm{det}\\mid\\Lambda)', 4.55, 3.88, 7.90, 0.96, '条件目录似然', '#0F1D2C', 24);

  // Bottom 2 cards
  addCard(s, MARGIN, 5.30, 5.88, 1.42, { fill: C.tealSoft, border: 'B9D8D6', accentColor: C.teal });
  addRichText(s, 'O4a 灵敏度校准与已知残差', MARGIN + 0.22, 5.42, 5.44, 0.32, { fontSize: 14, bold: true, color: C.teal });
  addRichText(s, '对标 Zenodo 16740117 (FAR < 1 yr⁻¹)，拟合 48 组人群库 SNR 形状相对误差 1.59%（均值偏差 7.51%）；这是同口径可控近似，不声称已覆盖全部真实管线误差。', MARGIN + 0.22, 5.80, 5.44, 0.82, {
    fontSize: 11.8, color: C.navy, valign: 'top', lineSpacingMultiple: 1.2,
  });

  addCard(s, MARGIN + 6.21, 5.30, 5.88, 1.42, { fill: C.amberSoft, border: 'E8C9B0', accentColor: C.amber });
  addRichText(s, '质量坐标雅可比与观测核', MARGIN + 6.43, 5.42, 5.44, 0.32, { fontSize: 14, bold: true, color: C.amber });
  addRichText(s, '严格计入组件质量比变换 p(m₁, m₂) = p(m₁, q) m₁⁻¹；观测向量 x = (ln M_c, q, ln d_L, σ_ln dL) 经由对称 1D–3D Gauss–Legendre 核数值验证无偏。', MARGIN + 6.43, 5.80, 5.44, 0.82, {
    fontSize: 11.8, color: C.navy, valign: 'top', lineSpacingMultiple: 1.2,
  });

  finishSlide(s, 'configs/o4a_selection_calibrated.yaml (Zenodo 16740117, f_duty = 0.404)  ·  tests/test_likelihood_consistency.py');
}

// =========================================================================
// SLIDE 04 · STAGE A BENCHMARK & DEEPSETS ARCHITECTURE
// =========================================================================
{
  const s = addHeader(
    '03 · 二维基准与模型架构',
    'Stage A 同时推断 H₀ 与 μ_m，并采用排列不变的 DeepSets + NSF',
    '固定其余形状与红移率参数于基准值（z_max = 4），三组完全独立随机数种子生成训练、验证与留出测试集。'
  );

  // Left: Parameter table + 3 dataset split cards
  addStyledTable(s, [
    ['参数维度', '先验 / 固定设置'],
    ['自由参数 (2D)', 'H₀ ~ U(40, 120) km s⁻¹ Mpc⁻¹；μ_m ~ U(25, 45) M_⊙'],
    ['固定质量谱形状', 'α = 3.4，λ_peak = 0.04，σ_m = 3.5 M_⊙，β_q = 1.1'],
    ['固定质量边界', 'm_min = 5 M_⊙，m_max = 85 M_⊙，δ_m = 0'],
    ['固定率与宇宙学', 'κ = 2.7，Ω_m = 0.315，Ξ₀ = 1，z_max = 4'],
    ['每目录事件数', 'N = 150（无序 4 维观测集合）'],
  ], MARGIN, 1.80, [2.05, 4.15], { rowH: 0.50, fontSize: 11.5 });

  const splits = [
    ['54,000', '训练集 · seed 1001', C.teal],
    ['6,000', '验证集 · seed 2002', C.slate],
    ['1,000', '独立留出 · seed 3003', C.amber],
  ];
  splits.forEach(([val, lbl, col], i) => {
    const bx = MARGIN + i * 2.11;
    addCard(s, bx, 5.08, 1.98, 1.62, { accentColor: col, accentTop: true });
    addRichText(s, val, bx + 0.14, 5.32, 1.70, 0.56, { fontFace: 'DejaVu Sans', fontSize: 25, bold: true, color: col, align: 'center' });
    addRichText(s, lbl, bx + 0.14, 6.02, 1.70, 0.44, { fontSize: 11.5, color: C.slate, align: 'center' });
  });

  // Right: Vertical DeepSets + NSF architecture diagram
  const rx = 7.16, rw = 5.55;
  addCard(s, rx, 1.80, rw, 4.90, { accentColor: C.teal });
  addRichText(s, 'DeepSets + 条件神经样条流（329,830 参数）', rx + 0.22, 1.96, rw - 0.40, 0.36, { fontSize: 15, bold: true, color: C.navy });

  const tiers = [
    ['事件集合  D = {x₁, …, x₁₅₀}', '4 维特征标准化 + 3 层残差编码 φ(x_i) ∈ ℝ¹²⁸', C.tealSoft, C.teal],
    ['置换不变对称聚合', '拼接均值 mean_i φ(x_i)、标准差 std_i φ(x_i) 与 ln N', C.tealSoft, C.teal],
    ['5 层神经样条流 (NSF, 8 bins)', '盒子截断正则化，训练目标 min E[−log q_φ(H₀, μ_m | D)]', C.amberSoft, C.amber],
  ];
  tiers.forEach(([t1, t2, bg, ac], i) => {
    const ty = 2.48 + i * 1.12;
    addCard(s, rx + 0.28, ty, rw - 0.56, 0.80, { fill: bg, border: C.border, shadow: false });
    addRichText(s, t1, rx + 0.44, ty + 0.10, rw - 0.88, 0.30, { fontSize: 13.5, bold: true, color: ac });
    addRichText(s, t2, rx + 0.44, ty + 0.42, rw - 0.88, 0.30, { fontSize: 11.5, color: C.navy });
    if (i < 2) {
      addRichText(s, '↓', rx + rw / 2 - 0.20, ty + 0.82, 0.40, 0.28, { fontSize: 16, bold: true, color: C.teal, align: 'center' });
    }
  });

  addCard(s, rx + 0.28, 5.86, rw - 0.56, 0.66, { fill: C.navy, border: C.navy, shadow: false });
  addEquation(s, 'q_\\phi(H_0,\\mu_m\\mid\\mathcal{D})\\approx p_{\\rm HBI}(H_0,\\mu_m\\mid\\mathcal{D})', rx + 0.42, 5.95, rw - 0.84, 0.48, '条件神经后验', '#7AC5BC', 19);

  finishSlide(s, 'configs/stage_a_2d.yaml  ·  Zaheer et al. 2017 (Deep Sets)  ·  Durkan et al. 2019 (Neural Spline Flows)');
}

// =========================================================================
// SLIDE 05 · POSTERIOR SHAPE OVERLAY (Hero Contour Top + 3 Bottom Cards)
// =========================================================================
{
  const s = addHeader(
    '04 · 后验形状验证',
    'DeepSets 精确重现 2D 网格 HBI 的简并结构与先验截断',
    '展示既定选样规则中的第 0 号（内部）与第 3 号（近边界）目录，对比 68% / 95% 等概率轮廓。'
  );
  addImageFit(s, 'reports/figures/stage_a_overlay.png', MARGIN, 1.76, USABLE_W, 3.68, '二维网格 HBI 与 DeepSets 后验轮廓叠图', { accentColor: C.teal });

  const bCards = [
    ['目录 #0 · 内部基准', '精确复现 H₀–μ_m 负相关香蕉形等高线与倾斜角，注入真值落于 68% 核区内部。', C.teal],
    ['目录 #3 · 边界截断', '精准捕捉 μ_m = 45 M_⊙ 先验壁截断处的变形轮廓，未出现无约束分布常见越界失真。', C.amber],
    ['0.284% 网格收敛验证', '5 份目录从 120×120 加密至 240×240 后，边际摘要最大相对变化仅 0.284% (H₀ w₆₈)。', C.navy],
  ];
  bCards.forEach(([ttl, body, col], i) => {
    const bx = MARGIN + i * 4.11;
    addCard(s, bx, 5.62, 3.86, 1.16, { accentColor: col });
    addRichText(s, ttl, bx + 0.20, 5.72, 3.46, 0.30, { fontSize: 13.5, bold: true, color: col });
    addRichText(s, body, bx + 0.20, 6.06, 3.46, 0.64, { fontSize: 11.5, color: C.slate, valign: 'top', lineSpacingMultiple: 1.18 });
  });

  finishSlide(s, 'results/phase2/stage_a_metrics.json  ·  results/phase2/grid_refinement_audit.json (120→240)');
}

// =========================================================================
// SLIDE 06 · CALIBRATION I: SBC RANKS (Left Hist + Right Warning Stack)
// =========================================================================
{
  const s = addHeader(
    '05 · 校准检验 (一)：SBC 秩分布',
    '1,000 份独立留出目录检验后验秩均匀性',
    '若后验推断无偏，注入真值在后验抽样中的归一化秩在先验预测总体下应服从均匀分布。'
  );
  addImageFit(s, 'reports/figures/stage_a_ranks.png', MARGIN, 1.80, 8.22, 4.92, 'Stage A DeepSets SBC 秩直方图', { accentColor: C.teal });

  const rx = 9.08, rw = 3.63;
  addCard(s, rx, 1.80, rw, 1.48, { fill: C.navy, border: C.navy });
  addRichText(s, '1,000 × 1,000', rx + 0.20, 1.94, rw - 0.40, 0.56, { fontFace: 'DejaVu Sans', fontSize: 28, bold: true, color: C.gold });
  addRichText(s, '1,000 份未见过测试目录 × 每份 1,000 个后验抽样；全部 20 分箱落于 95% 二项带内。', rx + 0.20, 2.54, rw - 0.40, 0.62, {
    fontSize: 11.5, color: C.paper, valign: 'top', lineSpacingMultiple: 1.2,
  });

  addCard(s, rx, 3.46, rw, 1.56, { accentColor: C.teal });
  addRichText(s, 'DeepSets+NSF 秩检验全通过', rx + 0.20, 3.58, rw - 0.36, 0.30, { fontSize: 14, bold: true, color: C.teal });
  addRichText(s, 'KS p 值：H₀ = 0.452，μ_m = 0.675\nχ² p 值：H₀ = 0.930，μ_m = 0.904\n无系统性过自信、欠覆盖或均值偏移。', rx + 0.20, 3.94, rw - 0.36, 0.98, {
    fontSize: 12, color: C.slate, valign: 'top', lineSpacingMultiple: 1.28,
  });

  addCard(s, rx, 5.20, rw, 1.52, { fill: C.amberSoft, border: 'E8C9B0', accentColor: C.amber });
  addRichText(s, '基线警示：Summary+NSF', rx + 0.20, 5.32, rw - 0.36, 0.30, { fontSize: 14, bold: true, color: C.amber });
  addRichText(s, '手工摘要虽同样通过 9/9 覆盖检查，但其 μ_m 秩分布 KS p = 3.85×10⁻⁴。\n→ 仅检覆盖率会漏掉显著形状偏差！', rx + 0.20, 5.68, rw - 0.36, 0.94, {
    fontSize: 11.8, color: C.navy, valign: 'top', lineSpacingMultiple: 1.25,
  });

  finishSlide(s, 'Talts et al. 2018 (SBC, arXiv:1804.06788)  ·  results/phase2/stage_a_metrics.json');
}

// =========================================================================
// SLIDE 07 · CALIBRATION II: COVERAGE & TARP (Top Curves + 3 Bottom Cards)
// =========================================================================
{
  const s = addHeader(
    '06 · 校准检验 (二)：区间覆盖与联合 TARP',
    '两维边际与联合 TARP 共九项精确二项检查 100% 通过',
    '对观测命中数计算精确双侧 Clopper–Pearson 95% 置信区间，检验标称可信水平是否诚实无偏。'
  );
  addImageFit(s, 'reports/figures/stage_a_coverage.png', MARGIN, 1.76, USABLE_W, 3.44, '边际与联合 TARP 经验覆盖率曲线', { accentColor: C.teal });

  const cov = [
    ['50% 标称水平 · PASS', '49.6%', 'μ_m 覆盖：50.1%\n联合 TARP：49.5%', 'Clopper–Pearson 95% CI: [46.5%, 52.7%]', C.teal],
    ['68% 标称水平 · PASS', '67.2%', 'μ_m 覆盖：67.8%\n联合 TARP：67.4%', 'Clopper–Pearson 95% CI: [64.2%, 70.1%]', C.teal],
    ['90% 标称水平 · PASS', '90.1%', 'μ_m 覆盖：90.1%\n联合 TARP：88.2%', 'Clopper–Pearson 95% CI: [88.1%, 91.9%]', C.navy],
  ];
  cov.forEach(([hdr, big, mid, foot, col], i) => {
    const bx = MARGIN + i * 4.11;
    addCard(s, bx, 5.36, 3.86, 1.44, { accentColor: col });
    addRichText(s, hdr, bx + 0.20, 5.45, 3.46, 0.26, { fontSize: 12.5, bold: true, color: col });
    addRichText(s, big, bx + 0.20, 5.74, 1.42, 0.52, { fontFace: 'DejaVu Sans', fontSize: 27, bold: true, color: C.navy });
    addRichText(s, 'H₀ 实测覆盖', bx + 0.20, 6.26, 1.40, 0.22, { fontSize: 10.2, color: C.muted });
    addRichText(s, mid, bx + 1.66, 5.76, 2.02, 0.62, { fontSize: 12, color: C.slate, lineSpacingMultiple: 1.26 });
    addRichText(s, foot, bx + 0.20, 6.53, 3.46, 0.22, { fontSize: 9.6, color: C.muted });
  });

  finishSlide(s, 'Lemos et al. 2023 (TARP, arXiv:2302.03026)  ·  1,000 目录名义 50% 二项标准误 ≈ 1.58 个百分点');
}

// =========================================================================
// SLIDE 08 · 25-CATALOG HBI AGREEMENT & SPEEDUP (Left Parity + Right 3 KPIs)
// =========================================================================
{
  const s = addHeader(
    '07 · 定量对照与摊销加速',
    '25 份网格 HBI 交叉验证一致，重复推理提速 ~380 倍',
    '预先选取 20 份内部目录 + 5 份近边界目录，逐一将 DeepSets 后验与 120×120 精确数值网格对照。'
  );
  addImageFit(s, 'reports/figures/stage_a_benchmark.png', MARGIN, 1.80, 7.90, 4.92, '25 份对照目录的中位数与 68% 宽度比较', { accentColor: C.teal });

  const rx = 8.76, rw = 3.95;
  addCard(s, rx, 1.80, rw, 1.52, { accentColor: C.teal });
  addRichText(s, '0.151 σ', rx + 0.22, 1.92, 2.1, 0.56, { fontFace: 'DejaVu Sans', fontSize: 30, bold: true, color: C.teal });
  addRichText(s, '平均 H₀ Wasserstein 距离', rx + 0.22, 2.48, rw - 0.38, 0.30, { fontSize: 13.5, bold: true, color: C.navy });
  addRichText(s, '单目录最大 0.496σ · 2D 联合 JSD = 0.0115 nats', rx + 0.22, 2.82, rw - 0.38, 0.38, { fontSize: 11.5, color: C.slate });

  addCard(s, rx, 3.50, rw, 1.52, { accentColor: C.teal });
  addRichText(s, '1.010', rx + 0.22, 3.62, 2.1, 0.56, { fontFace: 'DejaVu Sans', fontSize: 30, bold: true, color: C.teal });
  addRichText(s, '68% 区间宽度比均值 (NPE / HBI)', rx + 0.22, 4.18, rw - 0.38, 0.30, { fontSize: 13.5, bold: true, color: C.navy });
  addRichText(s, 'μ_m 宽度比均值 0.995 · 中位误差均值 0.154σ', rx + 0.22, 4.52, rw - 0.38, 0.38, { fontSize: 11.5, color: C.slate });

  addCard(s, rx, 5.20, rw, 1.52, { fill: C.amberSoft, border: 'E8C9B0', accentColor: C.amber });
  addRichText(s, '~380× 重复推理提速', rx + 0.22, 5.32, rw - 0.38, 0.46, { fontFace: 'DejaVu Sans', fontSize: 22, bold: true, color: C.amber });
  addRichText(s, '单目录 5k 样本：71.8 ms vs 网格 27.31 s\n含前置成本：离线训练 32.8 分钟 + 数据模拟', rx + 0.22, 5.84, rw - 0.38, 0.72, {
    fontSize: 11.5, color: C.navy, valign: 'top', lineSpacingMultiple: 1.28,
  });

  finishSlide(s, 'results/phase2/stage_a_metrics.json  ·  hbi_comparison_deepsets_nsf & 同机 CPU 计时记录');
}

// =========================================================================
// SLIDE 09 · HIGH-D BOUNDARIES (Left Bars + Right 4D/10D Two-Tier Stack)
// =========================================================================
{
  const s = addHeader(
    '08 · 高维推广的统计与计算限制',
    '4D 独立复核暴露干扰参数偏差，10D MCMC 参考链尚未收敛',
    '按照预定的严格门控原则：不因首次测试通过而忽略新留出集复核，也不基于未收敛参考链宣称高维胜出。'
  );
  addImageFit(s, 'reports/figures/stage_b_confirmation.png', MARGIN, 1.80, 6.95, 4.92, 'Stage B 原始测试与独立确认对比图', { accentColor: C.amber });

  const rx = 7.82, rw = 4.89;
  addCard(s, rx, 1.80, rw, 2.38, { accentColor: C.amber });
  addRichText(s, 'Stage B (4D, 释放 α, κ): 独立确认拆解', rx + 0.22, 1.94, rw - 0.36, 0.34, { fontSize: 14.5, bold: true, color: C.amber });
  addRichText(
    s,
    '• 首轮 15/15 → 种子 3251 新测试集 Summary 14/15，DeepSets 12/15（Set Transformer 暂停）\n• 精准定位：两模型 H₀ 与 4D TARP 其实全通过；DeepSets 3 项失手均在 μ_m (87.3%) 与 α (46.5%/64.4%，最大差 3.6%)\n• 结论：按全模型全参数门控，暂停发布架构排名',
    rx + 0.22, 2.34, rw - 0.36, 1.72,
    { fontSize: 11.6, color: C.navy, valign: 'top', lineSpacingMultiple: 1.26 }
  );

  addCard(s, rx, 4.36, rw, 2.36, { accentColor: C.navy });
  addRichText(s, 'Stage C (10D 全 PL+P): 校准进展与 HBI 硬瓶颈', rx + 0.22, 4.50, rw - 0.36, 0.34, { fontSize: 14.5, bold: true, color: C.navy });
  addRichText(
    s,
    `• 32 万训练版 v3 覆盖：30/33、32/33、31/33\n• 第二轮潜空间自适应校准：Summary 与 DeepSets 均升至 33/33（Set Transformer 暂停）\n• 硬瓶颈：原 10D MCMC 参考链 max split R̂ = ${stageC_v3.mcmc_hbi_diagnostics.max_split_rhat.toFixed(3)} 未收敛，IS 复核仅完 4/8 → 10D 正式对比门控关闭`,
    rx + 0.22, 4.90, rw - 0.36, 1.70,
    { fontSize: 11.6, color: C.slate, valign: 'top', lineSpacingMultiple: 1.26 }
  );

  finishSlide(s, 'results/phase3_calibrated/stage_b_independent_confirmation.json  ·  results/phase3_adaptive_calibration/');
}

// =========================================================================
// SLIDE 10 · GWTC-5.0 DATA AUDIT & DOMAIN SHIFT
// =========================================================================
{
  const s = addHeader(
    '09 · 真实目录条件审计',
    'GWTC-5.0 数据缺口与域偏移证实尚不具备独立 H₀ 推断条件',
    '对 GWTC-5.0 Stable Release v9 官方候选表、注入文件和逐事件 PE 进行可验证审计，不跳过门控强行拟合。'
  );

  const funnel = [
    ['1,886', '全部搜索候选', '1,841 O4b + 45 工程期；累计注入跨 O1–O4b', C.navy],
    ['104', '有公开 PE 汇总', '373 条波形行 · FAR<1 yr⁻¹ 为 105 项 (1,782 无 PE)', C.teal],
    ['39 / 104', '本地校验 PE 文件', '8.96 GB (34 项过先验审计) + 4.08 GB 注入', C.amber],
  ];
  funnel.forEach(([num, ttl, sub, col], i) => {
    const fx = MARGIN + i * 4.11;
    addCard(s, fx, 1.76, 3.86, 1.30, { accentColor: col, accentTop: true });
    addRichText(s, num, fx + 0.18, 1.90, 1.55, 0.44, { fontFace: 'DejaVu Sans', fontSize: 23, bold: true, color: col });
    addRichText(s, ttl, fx + 1.76, 1.92, 1.96, 0.42, { fontSize: 13.5, bold: true, color: C.navy });
    addRichText(s, sub, fx + 0.18, 2.46, 3.52, 0.48, { fontSize: 10.8, color: C.slate, valign: 'top', lineSpacingMultiple: 1.2 });
  });

  addImageFit(s, 'results/phase5/gwtc5_domain_shift.png', MARGIN, 3.24, 7.45, 3.52, 'GWTC-5.0 与固定模拟基准域偏移对比', { accentColor: C.teal });

  addCard(s, 8.30, 3.24, 4.41, 3.52, { accentColor: C.amber });
  addRichText(s, '未输出独立真实 H₀ 的两项硬依据', 8.52, 3.38, 4.02, 0.34, { fontSize: 14.5, bold: true, color: C.amber });
  addRichText(
    s,
    '1. 样本下载尚不完整\n    截止冻结仅完成 39/104 份完整 PE 校验，尚不足以构成无偏高显著度（FAR<1 yr⁻¹）样本。\n\n2. 定量域偏移显著超限\n    左图显示真实事件在 q、ln d_L 和距离误差 σ_ln dL 上均超出简化 O4a 模拟器 95% 分位，直接迁移模拟训练 NPE 必产生失配偏倚。\n\n• 官方文献仅作外部复算参考（见备用 E）。',
    8.52, 3.80, 4.02, 2.86,
    { fontSize: 11.4, color: C.navy, valign: 'top', lineSpacingMultiple: 1.18 }
  );

  finishSlide(s, 'GWOSC Stable Release v9 (Zenodo 20348004/20348005/20348006, 19500064/19500052)  ·  gwtc5_domain_shift.json');
}

// =========================================================================
// SLIDE 11 · CONCLUSION (Dark Finale Bookend)
// =========================================================================
{
  const s = pptx.addSlide();
  s.background = { color: C.navy };

  s.addShape(pptx.ShapeType.rect, {
    x: 0.72, y: 0.68, w: 2.30, h: 0.32,
    fill: { color: C.navyCard },
    line: { color: C.cyan, width: 0.8 },
  });
  addRichText(s, '10 · 总结与下一步', 0.80, 0.68, 2.14, 0.32, { fontSize: 11, bold: true, color: C.cyan, align: 'center' });

  addRichText(s, '二维验证坚实闭环，清晰界定高维校准与实测边界', 0.72, 1.24, 11.88, 0.74, {
    fontSize: 31, bold: true, color: C.paper,
  });

  const pillars = [
    [
      '01',
      '物理与同源似然闭环',
      '质量特征红移与光度距离协同打破暗汽笛简并；O4a 灵敏度拟合（形状误差 1.59%）与固定计数归一化因子 P_det(Λ)⁻ᴺ 严格同步进入模拟与 HBI。',
      C.cyan,
    ],
    [
      '02',
      'Stage A 二维全面通过',
      'DeepSets + NSF 通过 1,000 留出目录的 9/9 精确二项覆盖与 SBC 秩检验（KS p = 0.452 / 0.675），在 25 份网格 HBI 对照中取得 0.151σ 一致性与 ~380× 推理提速。',
      C.gold,
    ],
    [
      '03',
      '高维与真实目录路线图',
      '诚实界定边界：修复 4D 干扰参数轻度欠分散、完成 10D MCMC 参考收敛（R̂=1.902→<1.05），并基于匹配 FAR 选择与域校准模拟推进 GWTC-5.0 联合推断。',
      C.amber,
    ],
  ];
  pillars.forEach(([num, ttl, body, col], i) => {
    const px = 0.72 + i * 4.02;
    addCard(s, px, 2.38, 3.76, 3.68, { fill: C.navyCard, border: '2A4258', accentColor: col, accentTop: true, shadow: false });
    addRichText(s, num, px + 0.24, 2.64, 1.0, 0.48, { fontFace: 'DejaVu Sans', fontSize: 24, bold: true, color: col });
    addRichText(s, ttl, px + 0.24, 3.22, 3.28, 0.42, { fontSize: 17, bold: true, color: C.paper });
    addRichText(s, body, px + 0.24, 3.78, 3.28, 2.08, { fontSize: 13, color: 'C7D4DF', valign: 'top', lineSpacingMultiple: 1.32 });
  });

  addRichText(s, '感谢各位老师聆听 · 技术报告、完整讲稿与 6 页答辩备用材料随时欢迎交流提问', 0.72, 6.62, 11.88, 0.36, {
    fontSize: 13.5, color: C.cyan,
  });
  finishSlide(s, '', false, true);
}

// =========================================================================
// SLIDE 12 · BACKUP A (Stage A Full Params & Staged z_max Audit)
// =========================================================================
{
  const s = addHeader(
    '备用 A · 参数配置与红移边界',
    'Stage A 完整固定参数与分阶段红移截断 z_max 尾部审计',
    '基线模型采用有限红移截止 z_max = 4；宽先验与修正引力扩展须按独立尾部与漂移门控逐级抬升上限。',
    true
  );

  addStyledTable(s, [
    ['参数组', '数值 / 先验分布'],
    ['自由参数 (2D)', 'H₀ ∈ [40, 120] km s⁻¹ Mpc⁻¹；μ_m ∈ [25, 45] M_⊙'],
    ['质量谱形状', 'α = 3.4；λ_peak = 0.04；σ_m = 3.5 M_⊙；β_q = 1.1'],
    ['质量边界', 'm_min = 5 M_⊙；m_max = 85 M_⊙；δ_m = 0 M_⊙'],
    ['率与宇宙学', 'κ = 2.7；Ω_m = 0.315；Ξ₀ = 1.0；n_GW = 1.91'],
    ['数值与模拟', 'z_max = 4.0；N = 150；网格 120 × 120（加密 240 × 240 最大变化 0.284%）'],
  ], MARGIN, 1.80, [2.40, 9.69], { rowH: 0.56, fontSize: 12.5 });

  const zCards = [
    ['基线 z_max = 4', 'Stage C 角点 z > 4 尾比 0.0838% (< 0.5%)\nz = 4→6 后验中位漂移 0.00131σ (< 0.02σ)', C.teal],
    ['宽先验 z_max = 6', 'H₀ ∈ [20, 220] 角点 z > 6 尾比 0.1694%\n（若用 z_max = 4 则漏尾达 13.6%，不可复用）', C.amber],
    ['Exp 7 z_max = 8', 'Ξ₀ = 0.3 角点 z > 8 尾比 0.1484%\nz = 8→10 H₀ 切片漂移 0.0487σ（日志留待完整验收）', C.navy],
  ];
  zCards.forEach(([ttl, txt, col], i) => {
    const zx = MARGIN + i * 4.11;
    addCard(s, zx, 5.40, 3.86, 1.34, { accentColor: col });
    addRichText(s, ttl, zx + 0.20, 5.52, 3.46, 0.30, { fontSize: 13.5, bold: true, color: col });
    addRichText(s, txt, zx + 0.20, 5.88, 3.46, 0.78, { fontSize: 11.2, color: C.slate, valign: 'top', lineSpacingMultiple: 1.24 });
  });

  finishSlide(s, 'configs/stage_a_2d.yaml  ·  results/phase1/zmax_audit.json  ·  results/logs/exp7_zmax_drift.log', true);
}

// =========================================================================
// SLIDE 13 · BACKUP B (Stage B Corner Overlay + Stage A/B/C Calibration Matrix)
// =========================================================================
{
  const s = addHeader(
    '备用 B · 4D 后验结构与全阶段校准矩阵',
    'Stage B 四维联合后验叠图及 2D / 4D / 10D 校准全记录',
    '保留多轮次、多随机种子测试的完整校准计数，不按测试表现挑选单一版本作为全局结论。',
    true
  );

  addImageFit(s, 'results/phase3/exp2_stage_b_corner_overlay.png', MARGIN, 1.80, 5.55, 4.92, 'Stage B 4D Corner 后验叠图（诊断）', { accentColor: C.teal });

  addStyledTable(s, [
    ['阶段 / 版本', 'DeepSets', 'Summary', 'SetTrans.', '门控状态'],
    ['Stage A (2D)', '9/9 ✓ (KS 0.45/0.68)', '9/9 (KS μ_m 3.8e-4)', '9/9 ✓', '主线通过'],
    ['Stage B 首轮 (4D)', '15/15', '15/15', '15/15', '首轮通过'],
    ['Stage B 复核 (3251)', `${stageB_conf.models.deepsets_nsf.sbc.coverage_pass_count}/15 (H₀/TARP ✓)`, `${stageB_conf.models.summary_nsf.sbc.coverage_pass_count}/15 (H₀/TARP ✓)`, '暂停', '干扰参数'],
    ['Stage C v3 (320k)', `${stageC_v3.sbc_deepsets_nsf.coverage_pass_count}/33`, `${stageC_v3.sbc_summary_nsf.coverage_pass_count}/33`, `${stageC_v3.sbc_settransformer_nsf.coverage_pass_count}/33`, `R̂=${stageC_v3.mcmc_hbi_diagnostics.max_split_rhat.toFixed(2)}`],
    ['Stage C 自适应校准', `${stageC_adap.models.deepsets_nsf.sbc.coverage_pass_count}/33`, `${stageC_adap.models.summary_nsf.sbc.coverage_pass_count}/33`, '暂停', 'IS 4/8'],
  ], 6.40, 1.80, [1.74, 1.36, 1.38, 0.94, 0.89], { rowH: 0.57, fontSize: 10.3, headerSize: 10.4 });

  addCard(s, 6.40, 5.44, 6.31, 1.28, { fill: C.amberSoft, border: 'E8C9B0', accentColor: C.amber });
  addRichText(s, '核心统计教训', 6.62, 5.54, 5.90, 0.28, { fontSize: 13, bold: true, color: C.amber });
  addRichText(
    s,
    '左图显示在 Stage B 4D 基准目录 #0 上 DeepSets 与 Set Transformer 能很好地追踪 4D MCMC 后验相关性；但新种子 3251 的复核与 10D 参考链 R̂ = 1.902 证明：多维模型必须通过独立重抽与参考收敛双重校验后才可对比架构优劣。',
    6.62, 5.86, 5.90, 0.78,
    { fontSize: 10.8, color: C.navy, valign: 'top', lineSpacingMultiple: 1.2 }
  );

  finishSlide(s, 'results/phase3/exp2_stage_b_corner_overlay.png  ·  results/phase3_v3/stage_c_metrics.json  ·  results/phase3_adaptive_calibration/', true);
}

// =========================================================================
// SLIDE 14 · BACKUP C (Exp 3 Mass-Boundary Ablation)
// =========================================================================
{
  const s = addHeader(
    '备用 C · Exp 3 质量边界消融诊断',
    '有峰 vs 无峰 × 固定/自由质量边界：Peak × Cutoff 物理交互效应',
    '注：该组模型在新留出集上虽已有 5/6 通过 H₀ 与 TARP 门控，但因未全部达标仍按协议标记为机制诊断。',
    true
  );

  addImageFit(s, 'results/phase3/exp3_2x2_interaction.png', MARGIN, 1.80, 7.75, 4.92, 'Exp 3 2x2 质量边界消融交互图', { accentColor: C.teal });

  const rx = 8.60, rw = 4.11;
  addCard(s, rx, 1.80, rw, 2.38, { accentColor: C.teal });
  addRichText(s, '2×2 物理交互定量发现', rx + 0.20, 1.92, rw - 0.36, 0.32, { fontSize: 14.5, bold: true, color: C.teal });
  const fac = exp3_orig.exp3a_factorial_2x2;
  addRichText(
    s,
    `• 有 35 M_⊙ 高斯峰时：放开 (m_min, m_max) 使 H₀ 68% 宽度增加 +${fac.fiducial_cutoff_penalty_with_peak_w68.toFixed(2)}\n• 无峰纯幂律 (Pure PL) 时：放开边界导致 H₀ 宽度暴增 +${fac.fiducial_cutoff_penalty_without_peak_w68.toFixed(2)}\n• 交互项：+${fac.fiducial_interaction_w68_median.toFixed(2)} (95% CI [${fac.fiducial_interaction_w68_ci95[0].toFixed(2)}, ${fac.fiducial_interaction_w68_ci95[1].toFixed(2)}])\n• 物理含义：高斯峰位主导宇宙学信息；失去特征峰时推断高度脆弱于边界截断设定。`,
    rx + 0.20, 2.30, rw - 0.36, 1.80,
    { fontSize: 11.4, color: C.navy, valign: 'top', lineSpacingMultiple: 1.24 }
  );

  addCard(s, rx, 4.36, rw, 2.36, { fill: C.amberSoft, border: 'E8C9B0', accentColor: C.amber });
  addRichText(s, '新留出集独立校准状态（门控保持严谨）', rx + 0.20, 4.48, rw - 0.36, 0.32, { fontSize: 14, bold: true, color: C.amber });
  const freshM = exp3_fresh.models;
  addRichText(
    s,
    `• 已达 H₀/TARP 且全覆盖：5D (+m_max) ${freshM.stage_b_mmax.sbc.coverage_pass_count}/18、6D ${freshM.stage_b_cutoffs.sbc.coverage_pass_count}/21、7D Stage B' ${freshM.stage_b_prime.sbc.coverage_pass_count}/24、Pure PL 固定 ${freshM.pure_pl_fixed.sbc.coverage_pass_count}/12\n• 未全达标单元格：Pure PL 自由边界 (${freshM.pure_pl_free.sbc.coverage_pass_count}/18)、新抽 Stage B (${freshM.stage_b.sbc.coverage_pass_count}/15)\n• 故本页数字保留为物理诊断，暂不开启正式析因对比验收门控。`,
    rx + 0.20, 4.86, rw - 0.36, 1.76,
    { fontSize: 11.2, color: C.navy, valign: 'top', lineSpacingMultiple: 1.22 }
  );

  finishSlide(s, 'results/phase3/exp3_metrics.json  ·  results/phase3_calibrated/exp3_fresh_calibration.json', true);
}

// =========================================================================
// SLIDE 15 · BACKUP D (Phase 4 Partial Status & Explanations)
// =========================================================================
{
  const s = addHeader(
    '备用 D · 后续扩展暂停清单',
    'Exp 4 大样本与重组、Exp 5 演化及 Exp 7 修正引力传播状态',
    '按 2026-12-05 冻结状态完整披露已完成指标与阻塞点，不外推未完成的大样本计算。',
    true
  );

  addStyledTable(s, [
    ['Phase 4 实验模块', '已完成输出', '未完成 / 未通过门控原因'],
    [
      'Exp 4 直接大样本 N',
      `N=50 (${exp4_n.direct['50'].sbc.coverage_pass_count}/15, w₆₈=${exp4_n.direct['50'].sbc.marginal_coverage.H0.width68_median.toFixed(1)}), N=100 (${exp4_n.direct['100'].sbc.coverage_pass_count}/15), N=300 (${exp4_n.direct['300'].sbc.coverage_pass_count}/15, w₆₈=${exp4_n.direct['300'].sbc.marginal_coverage.H0.width68_median.toFixed(1)})`,
      'N=600 与 N=1,000 尚未运行；N=100 本身校准仅 8/15',
    ],
    [
      'Exp 4 子目录后验重组',
      `N=300 = 3×100 互斥子目录 (${exp4_rec['300'].sbc.coverage_pass_count}/15 通过；ESS 中位数 ${exp4_rec['300'].importance_ess_median.toFixed(0)})`,
      `23 份目录 ESS < 100（最低 ${exp4_rec['300'].importance_ess_min.toFixed(2)}）；乘积放大了 N=100 基模型误差`,
    ],
    [
      'Exp 5 质量演化与失配',
      `静态自由边界 6D 校准参考完成 (${exp5_sys.validation.free_static.sbc.coverage_pass_count}/21，H₀/TARP ✓)`,
      '演化 μ_m(z) 联合训练及 BPL+2P 失配比对在冻结时中断',
    ],
    [
      'Exp 7 修正引力传播 12D',
      `N=150 联合拟合完成 (${exp7_rec.simulation['150'].sbc.coverage_pass_count}/39，H₀/TARP ✓；z_max=8)`,
      'N=600 预测尚未完成；z=8→10 仅跑完 H₀ 切片 (0.0487σ > 0.02σ 阈值)',
    ],
  ], MARGIN, 1.78, [2.30, 5.15, 4.64], { rowH: 0.68, fontSize: 10.6, headerSize: 11.5 });

  addCard(s, MARGIN, 5.36, USABLE_W, 1.38, { fill: C.tealSoft, border: 'B9D8D6', accentColor: C.teal });
  addRichText(s, '关键诊断洞见（Exp 4 重组退化与 Leyde et al. 2024 互证）', MARGIN + 0.22, 5.48, USABLE_W - 0.40, 0.30, { fontSize: 13.5, bold: true, color: C.teal });
  addRichText(
    s,
    '子目录后验乘积 p(Λ|D) ∝ ∏ p(Λ|D_k) / p(Λ)^{K−1} 在代码单元测试中对精确高斯完全成立（test_posterior_calibration.py 已验证）；但在真实 N=300 实验中，因 N=100 基模型仅达 8/15 覆盖，三次乘积与重加权把轻度基模型偏差放大为严重覆盖不足和低 ESS——这定量验证了单子集校准精度是后验重组的先决条件。',
    MARGIN + 0.22, 5.84, USABLE_W - 0.40, 0.80,
    { fontSize: 11.2, color: C.navy, valign: 'top', lineSpacingMultiple: 1.24 }
  );

  finishSlide(s, 'results/phase4_full/{exp4_fixed_n,exp4_recombination,exp5_systematics,exp7_joint_recovery}.json  ·  exp7_zmax_drift.log', true);
}

// =========================================================================
// SLIDE 16 · BACKUP E (Published LVK Posterior Replay & Injection Audit)
// =========================================================================
{
  const s = addHeader(
    '备用 E · 官方文献复算与注入审计',
    'GWTC-5.0 / GWTC-4.0 官方后验复算及 O4a/O4b 注入审计',
    '利用 Zenodo 公开后验样本与官方注入文件做外部一致性基准核对，清晰区分“官方样本复算”与“本项目独立推断”。',
    true
  );

  addImageFit(s, 'results/phase5/gwtc5_published_spectral_reference.png', MARGIN, 1.80, 7.60, 4.92, 'GWTC-5.0 与 GWTC-4.0 官方谱标准汽笛后验复算', { accentColor: C.teal });

  const rx = 8.48, rw = 4.23;
  const g5 = lit_ref.replays.gwtc5_fullpop_spectral.equal_pipeline_weight_interval;
  const g4 = lit_ref.replays.gwtc4_plp_spectral.equal_pipeline_weight_interval;
  addCard(s, rx, 1.80, rw, 2.38, { accentColor: C.teal });
  addRichText(s, '官方后验精确复算', rx + 0.20, 1.94, rw - 0.36, 0.32, { fontSize: 14.5, bold: true, color: C.teal });
  addRichText(
    s,
    `• GWTC-5.0 FullPop-4.0 纯谱（icarogw+gwcosmo 等权）：\n  H₀ = ${g5[1].toFixed(2)} [${g5[0].toFixed(2)}, ${g5[2].toFixed(2)}] km s⁻¹ Mpc⁻¹\n  与 arXiv:2605.27227 表值差 ≤ ${lit_ref.replays.gwtc5_fullpop_spectral.max_absolute_difference.toFixed(2)}\n• GWTC-4.0 PL+Peak 纯谱（arXiv:2509.04348）：\n  H₀ = ${g4[1].toFixed(2)} [${g4[0].toFixed(2)}, ${g4[2].toFixed(2)}]`,
    rx + 0.20, 2.32, rw - 0.36, 1.74,
    { fontSize: 11.4, color: C.navy, valign: 'top', lineSpacingMultiple: 1.24 }
  );

  const o4a = inj_audit.sources.sensitivity_o4ab.by_period.O4a.far_lt_1.recovered_rows;
  const o4b = inj_audit.sources.sensitivity_o4ab.by_period.O4b.far_lt_1.recovered_rows;
  addCard(s, rx, 4.36, rw, 2.36, { accentColor: C.amber });
  addRichText(s, '官方灵敏度注入文件校验（4.084 GB）', rx + 0.20, 4.50, rw - 0.36, 0.32, { fontSize: 14, bold: true, color: C.amber });
  addRichText(
    s,
    `• 两份 Zenodo 注入文件均通过 MD5 校验\n• 累计文件 2,504,653 行 vs O4a+O4b 文件 2,959,534 行分轮次完全一致\n• FAR < 1 yr⁻¹ 恢复注入数：\n  O4a = ${o4a.toLocaleString()} 个 · O4b = ${o4b.toLocaleString()} 个\n  (H₀=70 重要性 ESS > 39,000)`,
    rx + 0.20, 4.88, rw - 0.36, 1.72,
    { fontSize: 11.4, color: C.slate, valign: 'top', lineSpacingMultiple: 1.24 }
  );

  finishSlide(s, 'results/phase5/gwtc_literature_reference.json  ·  results/phase5/gwtc5_injection_audit.json', true);
}

// =========================================================================
// SLIDE 17 · BACKUP F (References & Reproducibility Chain)
// =========================================================================
{
  const s = addHeader(
    '备用 F · 核心文献与复现链',
    '方法学参考文献与冻结证据校验清单',
    '所有数字、图件与交付文件均与 2026-12-05 冻结的 SHA-256 指纹账本一一绑定，无任何未验证手填结果。',
    true
  );

  const refs = [
    ['[1] 谱标准汽笛机制', 'Ezquiaga, J. M., & Holz, D. E. (2022). Spectral sirens: cosmology from the full mass distribution of compact binaries. PRL 129, 061102.'],
    ['[2] 宇宙学种群 NPE', 'Leyde, K., Green, S. R., Toubiana, A., & Gair, J. (2024). Gravitational wave populations and cosmology with neural posterior estimation. PRD 109, 064056.'],
    ['[3] 置换不变集合编码', 'Zaheer, M. et al. (2017). Deep Sets. NeurIPS 30 (arXiv:1703.06114); Set Transformer: Lee et al. (2019).'],
    ['[4] 神经样条流密度估计', 'Durkan, C., Bekasov, A., Murray, I., & Papamakarios, G. (2019). Neural Spline Flows. NeurIPS 32 (arXiv:1906.04032).'],
    ['[5] SBC 与联合 TARP 检验', 'Talts, S. et al. (2018) arXiv:1804.06788; Lemos, P. et al. (2023) TARP, PMLR 202 (arXiv:2302.03026).'],
    ['[6] 实测公开数据发布', 'GWOSC GWTC-5.0 Stable Release v9 (Zenodo 20348004/20348005/20348006; Injections 19500064/19500052).'],
  ];
  refs.forEach(([tag, cite], i) => {
    const ry = 1.78 + i * 0.84;
    addCard(s, MARGIN, ry, 7.65, 0.72, { accentColor: i % 2 === 0 ? C.teal : C.navy, shadow: false });
    addRichText(s, tag, MARGIN + 0.18, ry + 0.12, 2.02, 0.48, { fontSize: 11.5, bold: true, color: C.teal });
    addRichText(s, cite, MARGIN + 2.24, ry + 0.10, 5.28, 0.52, { fontSize: 10.6, color: C.navy, lineSpacingMultiple: 1.16 });
  });

  addCard(s, 8.54, 1.78, 4.17, 4.92, { fill: C.navy, border: C.navy });
  addRichText(s, '可复现与校验入口', 8.76, 1.98, 3.73, 0.38, { fontSize: 16, bold: true, color: C.gold });
  addRichText(
    s,
    '• 证据指纹账本：\n  reports/delivery_evidence.json\n  （锁定 25 项核心配置/指标 SHA-256）\n\n• 一键离线重建脚本：\n  bash reports/rebuild_course_delivery.sh\n\n• 结构与数值自动验收：\n  reports/verify_course_delivery.py\n\n• 配套完整交付物：\n  英文技术报告（9 页）、中文讲稿（5 页）与 18 题答辩手册（3 页）',
    8.76, 2.48, 3.73, 4.02,
    { fontSize: 11.6, color: C.paper, valign: 'top', lineSpacingMultiple: 1.28 }
  );

  finishSlide(s, 'reports/delivery_evidence.json  ·  reports/verify_course_delivery.py  ·  reports/technical_report.md', true);
}

if (mainIdx !== 11 || backupIdx !== 6) {
  throw new Error(`Slide count mismatch: main=${mainIdx}, backup=${backupIdx}`);
}

const totalSeconds = content.main_slides.reduce((sum, item) => sum + item.seconds, 0);
const mins = Math.floor(totalSeconds / 60);
const secs = totalSeconds % 60;

const mdLines = [
  '---',
  'title: "课程汇报讲稿（10 分钟精炼版）"',
  'subtitle: "基于双黑洞质量谱的哈勃常数推断"',
  'date: "2026 年 12 月 7 日"',
  'lang: zh-CN',
  'documentclass: scrartcl',
  'fontsize: 11pt',
  'mainfont: "Microsoft YaHei"',
  'sansfont: "Microsoft YaHei"',
  'CJKmainfont: "Microsoft YaHei"',
  'geometry: margin=24mm',
  '---',
  '',
  '# 使用方式',
  '',
  `主讲为第 1–11 页，第 12–17 页为答辩备用。按下表节奏控制，建议主讲总时长 **${mins} 分 ${secs} 秒**（严格适配 10 分钟课堂时限，预留 40 秒缓冲）。图表页请留出短暂视读停顿，指明坐标轴、颜色图例与注入真值。`,
  '',
  '| 页码 | 主题 | 建议时长 |',
  '| :--- | :--- | :--- |',
  ...notes.filter((s) => !s.backup).map((s) => `| ${s.number} | ${s.title} | ${s.seconds} 秒 |`),
  '',
  ...notes.flatMap((s) => [
    s.number === 12 ? '\\clearpage\n' : '',
    `# 第 ${s.number} 页 · ${s.title}`,
    '',
    s.backup ? '答辩备用页。' : `建议用时 ${s.seconds} 秒。`,
    '',
    s.notes,
    '',
  ]),
];

const pdfLatexTokens = [
  ['q_φ(H₀, μ_m | D)', '$q_\\phi(H_0, \\mu_m \\mid \\mathcal{D})$'],
  ['(1+z)m_src', '$(1+z)m_{\\mathrm{src}}$'],
  ['35 M_⊙', '$35\\,M_\\odot$'],
  ['P_det(Λ)^N', '$P_{\\mathrm{det}}(\\Lambda)^N$'],
  ['P_det(Λ)', '$P_{\\mathrm{det}}(\\Lambda)$'],
  ['m_1^{-1}', '$m_1^{-1}$'],
  ['σ_ln dL', '$\\sigma_{\\ln d_L}$'],
  ['ln d_L', '$\\ln d_L$'],
  ['H₀', '$H_0$'],
  ['H_0', '$H_0$'],
  ['Ξ₀', '$\\Xi_0$'],
  ['μₘ', '$\\mu_m$'],
  ['μ_m', '$\\mu_m$'],
  ['Ωₘ', '$\\Omega_m$'],
  ['Ω_m', '$\\Omega_m$'],
  ['σ_m', '$\\sigma_m$'],
  ['β_q', '$\\beta_q$'],
  ['δ_m', '$\\delta_m$'],
  ['z_max', '$z_{\\max}$'],
  ['m_min', '$m_{\\min}$'],
  ['m_max', '$m_{\\max}$'],
  ['λ_peak', '$\\lambda_{\\mathrm{peak}}$'],
  ['m_src', '$m_{\\mathrm{src}}$'],
  ['d_L', '$d_L$'],
  ['M_⊙', '$M_\\odot$'],
  ['R-hat', '$\\hat R$'],
  ['R̂', '$\\hat R$'],
  ['10^-4', '$10^{-4}$'],
  ['‑', '-'],
];
const pdfLatexMap = new Map(pdfLatexTokens);
const pdfLatexRe = new RegExp(
  '(' + pdfLatexTokens.map(([k]) => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')',
  'g'
);
const pdfProse = (val) => val.replace(pdfLatexRe, (m) => pdfLatexMap.get(m) || m);

fs.writeFileSync(path.join(__dirname, 'speaker_notes.md'), pdfProse(mdLines.join('\n')), 'utf8');
pptx.writeFile({ fileName: path.join(__dirname, 'spectral_siren_course_talk.pptx') }).then(() => {
  console.log(`Built ${mainIdx} main slides (${totalSeconds}s) and ${backupIdx} backup slides (${mainIdx + backupIdx} total).`);
});
