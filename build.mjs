import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md', slug: '', part: 'Overview', short: '教程总览与 Triton/Gluon 全景', title: 'Triton & Gluon 官方教程（2026 中文双版本）', subtitle: '完整涵盖 triton-lang/triton 全部 11 篇核心教程与 14 篇 Gluon 底层方言教程，逐篇源码精译与交互精学', group: '教程总览' },

  // Module I: Triton Core (01-07)
  { file: '01-vector-add.md', slug: '01-vector-add', part: 'T01', short: '01 向量加法 (Vector Add)', title: 'Tutorial 01：向量加法（Vector Addition）与 Triton 编程入门', subtitle: 'Program ID、块级指针算术、边界掩码（Mask）、异步启动与 triton.testing 性能基准', group: '模块 I · Triton 核心编程（01–07）' },
  { file: '02-fused-softmax.md', slug: '02-fused-softmax', part: 'T02', short: '02 融合 Softmax', title: 'Tutorial 02：融合 Softmax（Fused Softmax）与片上 SRAM 驻留', subtitle: '从 8MN HBM 往返压缩至 2MN 单遍读写、Occupany 估算与持久行循环调度', group: '模块 I · Triton 核心编程（01–07）' },
  { file: '03-matrix-multiplication.md', slug: '03-matrix-multiplication', part: 'T03', short: '03 矩阵乘法与 L2 Swizzle', title: 'Tutorial 03：高性能矩阵乘法（GEMM）与 L2 Cache 分组调度', subtitle: '二维分块、GROUP_SIZE_M L2 复用优化、Autotune 搜索空间与 FP8 扩展', group: '模块 I · Triton 核心编程（01–07）' },
  { file: '04-low-memory-dropout.md', slug: '04-low-memory-dropout', part: 'T04', short: '04 低显存 Dropout (Philox)', title: 'Tutorial 04：低显存随机失活（Low-Memory Seeded Dropout）', subtitle: '基于 tl.rand 并行 Philox 伪随机数生成器，用单整数 Seed 替代全尺寸掩码张量', group: '模块 I · Triton 核心编程（01–07）' },
  { file: '05-layer-norm.md', slug: '05-layer-norm', part: 'T05', short: '05 融合 LayerNorm 前反向', title: 'Tutorial 05：融合层归一化（Layer Normalization）前向与反向传播', subtitle: 'Welford/两遍均值方差、反向 dx 单遍融合与基于自旋锁的两阶段 dw/db 并行归约', group: '模块 I · Triton 核心编程（01–07）' },
  { file: '06-fused-attention.md', slug: '06-fused-attention', part: 'T06', short: '06 融合 FlashAttention', title: 'Tutorial 06：融合注意力（Fused FlashAttention-2 / Hopper FP8）', subtitle: '在线 Safe Softmax 重缩放、因果分块、Hopper TMA/Warp Specialization 与反向重计算', group: '模块 I · Triton 核心编程（01–07）' },
  { file: '07-extern-functions.md', slug: '07-extern-functions', part: 'T07', short: '07 外部 Libdevice 函数', title: 'Tutorial 07：调用外部数学库函数（Libdevice External Functions）', subtitle: 'tl.extra.cuda.libdevice 与自定义 LLVM Bitcode / Extern Elementwise 扩展机制', group: '模块 I · Triton 核心编程（01–07）' },

  // Module II: Triton Frontier Kernel Engineering (08-11)
  { file: '08-grouped-gemm.md', slug: '08-grouped-gemm', part: 'T08', short: '08 分组矩阵乘 Grouped GEMM', title: 'Tutorial 08：分组矩阵乘法（Grouped GEMM）与动态持久调度', subtitle: '面向 MoE 与多尺寸批量的单 Kernel 融合、设备端指针表与持久 Tile 分配', group: '模块 II · Triton 前沿内核（08–11）' },
  { file: '09-persistent-matmul.md', slug: '09-persistent-matmul', part: 'T09', short: '09 持久 GEMM 与 TMA 流水线', title: 'Tutorial 09：持久矩阵乘法（Persistent Matmul）、TMA 与 Hopper/Blackwell', subtitle: '消除 Wave Quantization、TensorDescriptor TMA 异步拷贝、Warp Specialization 与 Epilogue 子分块', group: '模块 II · Triton 前沿内核（08–11）' },
  { file: '10-block-scaled-matmul.md', slug: '10-block-scaled-matmul', part: 'T10', short: '10 微缩放 GEMM (MXFP4/NVFP4)', title: 'Tutorial 10：块缩放矩阵乘法（Block-Scaled Matmul：MXFP8 / MXFP4 / NVFP4）', subtitle: 'Blackwell 第五代张量核硬件微缩放协议、Scale Tensor 5D 重排布局与 tl.dot_scaled 实战', group: '模块 II · Triton 前沿内核（08–11）' },
  { file: '11-programmatic-dependent-launch.md', slug: '11-programmatic-dependent-launch', part: 'T11', short: '11 程序化依赖启动 (PDL)', title: 'Tutorial 11：程序化依赖启动（Programmatic Dependent Launch, PDL）', subtitle: 'Hopper/Blackwell 核间前序 Epilogue 与后序 Prologue 重叠执行、gdc_launch_dependents 与 gdc_wait', group: '模块 II · Triton 前沿内核（08–11）' },

  // Module III: Gluon Low-Level Dialect & Hardware Primitives (G01-G06)
  { file: 'gluon-01-intro.md', slug: 'gluon-01-intro', part: 'G01', short: 'G01 Gluon 底层方言导论', title: 'Gluon 01：Gluon 导论——面向显式硬件控制的 Triton 底层方言', subtitle: '超越自动推理：显式 Layout、显式 SMEM/TMEM 管理与手写异步指令的编译边界', group: '模块 III · Gluon 底层方言（G01–G06）' },
  { file: 'gluon-02-layouts.md', slug: 'gluon-02-layouts', part: 'G02', short: 'G02 显式张量布局与线性代数', title: 'Gluon 02：显式张量布局系统（Blocked / Slice / Swizzled / Linear Layout）', subtitle: '线程-寄存器-Warp-CTA 映射数学、Bank Conflict 消除 Swizzle 与 Layout 转换代价', group: '模块 III · Gluon 底层方言（G01–G06）' },
  { file: 'gluon-03-async-copy.md', slug: 'gluon-03-async-copy', part: 'G03', short: 'G03 cp.async 异步拷贝流水线', title: 'Gluon 03：异步全局到共享内存拷贝（cp.async）与多级软件流水线', subtitle: 'Bypass 寄存器直写 SMEM、commit_group/wait_group 同步与主循环双缓冲重排', group: '模块 III · Gluon 底层方言（G01–G06）' },
  { file: 'gluon-04-tma.md', slug: 'gluon-04-tma', part: 'G04', short: 'G04 TMA 异步拷贝与 mbarrier', title: 'Gluon 04：张量内存加速器（TMA）与异步内存屏障（mbarrier）', subtitle: 'TensorDescriptor 硬件多维越界填充、expect_barrier 字节计数与零地址算术开销拷贝', group: '模块 III · Gluon 底层方言（G01–G06）' },
  { file: 'gluon-05-wgmma.md', slug: 'gluon-05-wgmma', part: 'G05', short: 'G05 Hopper WGMMA 异步矩阵乘', title: 'Gluon 05：Hopper Warpgroup 矩阵乘（WGMMA）与深度流水线编排', subtitle: '4-Warp 协同异步 MMA、NVMMASharedLayout 描述符、wait_group 重叠与寄存器累加布局', group: '模块 III · Gluon 底层方言（G01–G06）' },
  { file: 'gluon-06-tcgen05.md', slug: 'gluon-06-tcgen05', part: 'G06', short: 'G06 Blackwell tcgen05 与 TMEM', title: 'Gluon 06：Blackwell 第五代张量核（tcgen05）与片上张量内存（TMEM）', subtitle: '单线程异步发射 tcgen05.mma、256 KB 专用 TMEM 累加器分配与 tmem_load/store 读回', group: '模块 III · Gluon 底层方言（G01–G06）' },

  // Module IV: Gluon Blackwell Extreme Optimization (G07-G14)
  { file: 'gluon-07-persistence.md', slug: 'gluon-07-persistence', part: 'G07', short: 'G07 Gluon 持久内核调度', title: 'Gluon 07：持久内核（Persistent Kernels）与跨 Tile 流水线无缝衔接', subtitle: '在 Gluon 中构建持久主循环、Prologue/Epilogue 重叠与全芯片 SM 负载均衡', group: '模块 IV · Gluon Blackwell 极限优化（G07–G14）' },
  { file: 'gluon-08-warp-specialization.md', slug: 'gluon-08-warp-specialization', part: 'G08', short: 'G08 Warp Specialization 角色分离', title: 'Gluon 08：Warp Specialization——生产者/消费者分工与动态寄存器重配', subtitle: 'gl.warp_specialize 多分区并发、异步双屏障环形队列与 Hopper/Blackwell 寄存器配比', group: '模块 IV · Gluon Blackwell 极限优化（G07–G14）' },
  { file: 'gluon-09-tma-gather-scatter.md', slug: 'gluon-09-tma-gather-scatter', part: 'G09', short: 'G09 TMA Gather4/Scatter4 访存', title: 'Gluon 09：Blackwell TMA Gather / Scatter 非连续张量硬件搬运', subtitle: '索引驱动的行级 Gather4/Scatter4 异步指令、Embedding/MoE 路由稀疏访存加速', group: '模块 IV · Gluon Blackwell 极限优化（G07–G14）' },
  { file: 'gluon-10-tcgen05-copy.md', slug: 'gluon-10-tcgen05-copy', part: 'G10', short: 'G10 tcgen05.cp (SMEM→TMEM)', title: 'Gluon 10：Blackwell tcgen05.cp 异步拷贝（SMEM 直通 TMEM）', subtitle: '绕过寄存器堆将共享内存数据或缩放因子直接送入 TMEM 的异步数据通路', group: '模块 IV · Gluon Blackwell 极限优化（G07–G14）' },
  { file: 'gluon-11-tcgen05-mma-scaled.md', slug: 'gluon-11-tcgen05-mma-scaled', part: 'G11', short: 'G11 tcgen05.mma.scaled 微缩放', title: 'Gluon 11：Blackwell tcgen05.mma.scaled 底层微缩放矩阵乘法', subtitle: 'MXFP8/MXFP4/NVFP4 缩放因子 TMEM 布局、tcgen05.cp 协同装填与极速低比特 GEMM', group: '模块 IV · Gluon Blackwell 极限优化（G07–G14）' },
  { file: 'gluon-12-cluster-launch-control.md', slug: 'gluon-12-cluster-launch-control', part: 'G12', short: 'G12 Blackwell CLC 动态调度', title: 'Gluon 12：Blackwell Cluster Launch Control (CLC) 硬件动态工作窃取', subtitle: '硬件级异步取消未发射 CTA 块、消除不规则负载长尾与动态持久化调度', group: '模块 IV · Gluon Blackwell 极限优化（G07–G14）' },
  { file: 'gluon-13-conv-im2col.md', slug: 'gluon-13-conv-im2col', part: 'G13', short: 'G13 TMA Im2col 隐式卷积', title: 'Gluon 13：基于 TMA Im2col 硬件模式的高性能隐式卷积内核', subtitle: '零显存膨胀的硬件级 5D Im2col 描述符映射、卷积边界自动补零与 tcgen05 融合', group: '模块 IV · Gluon Blackwell 极限优化（G07–G14）' },
  { file: 'gluon-14-multicta.md', slug: 'gluon-14-multicta', part: 'G14', short: 'G14 Blackwell 2-CTA 协同 GEMM', title: 'Gluon 14：Blackwell 2-CTA / Multi-CTA 跨 SM 协同张量核矩阵乘法', subtitle: 'Thread Block Cluster、TMA Multicast 广播、Distributed Shared Memory 与 256×256 协同 MMA', group: '模块 IV · Gluon Blackwell 极限优化（G07–G14）' }
];

const UPSTREAM_URL = 'https://triton-lang.org/main/getting-started/tutorials/';
const REPO_URL = 'https://github.com/Seanium/triton-tutorials-cn';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').trim().toLowerCase()
    .replace(/[^\p{L}\p{N}\s-]/gu, '').replace(/\s+/g, '-').replace(/-+/g, '-').replace(/^-|-$/g, '') || 'section';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[((?:[^\[\]]|\[[^\]]*\])*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\b([^>]*?)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2] + m[3], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, editionPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered, edition) {
  const isRoot = ch.slug === '';
  const isGuide = edition === 'guide';
  const editionPrefix = isRoot ? './' : '../';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : null;
  const nextHref = next ? `${editionPrefix}${next.slug}/` : null;
  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '源码精译版'} · Triton Tutorials</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">Triton Tutorials<span>${isGuide ? '交互精学版' : '源码精译版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">源码精译版</a>
      </nav>
      <a class="icon-btn" href="${UPSTREAM_URL}" target="_blank" rel="noopener">官方文档 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · ${isGuide ? '交互精学版' : '源码精译版'}</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原教程：<a href="${UPSTREAM_URL}" target="_blank" rel="noopener">triton-lang/triton Tutorials (main) ↗</a></span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至源码精译版 →' : '切换至交互精学版 →'}</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一节 (${escapeHtml(prev.part)})</span><span class="pager-title">${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一节 (${escapeHtml(next.part)}) →</span><span class="pager-title">${escapeHtml(next.short)}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  ${isGuide ? `<script src="${assetPrefix}assets/widgets.js"></script>` : ''}
</body>
</html>`;
}

function build() {
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let fullCount = 0, guideCount = 0;

  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const fullPath = path.join(CONTENT_DIR, ch.file);
    if (fs.existsSync(fullPath)) {
      const raw = stripFrontmatter(fs.readFileSync(fullPath, 'utf8'));
      const assetPrefix = ch.slug === '' ? './' : '../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'full'));
      fullCount++;
    }
    const guidePath = path.join(GUIDE_DIR, ch.file);
    if (fs.existsSync(guidePath)) {
      const raw = stripFrontmatter(fs.readFileSync(guidePath, 'utf8'));
      const assetPrefix = ch.slug === '' ? '../' : '../../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? path.join(OUT_DIR, 'guide') : path.join(OUT_DIR, 'guide', ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'guide'));
      guideCount++;
    }
  }
  console.log(`Built Full: ${fullCount}/${CHAPTERS.length} | Guide: ${guideCount}/${CHAPTERS.length}`);
}

build();
