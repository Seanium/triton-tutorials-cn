// Shared toast & clipboard helpers
const __sbToastState = { timer: null };
function sbShowToast(msg) {
  let el = document.getElementById('latexCopyToast');
  if (!el) {
    el = document.createElement('div');
    el.id = 'latexCopyToast';
    el.className = 'copy-toast';
    document.body.appendChild(el);
  }
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(__sbToastState.timer);
  __sbToastState.timer = setTimeout(() => el.classList.remove('show'), 1800);
}

async function sbCopyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {}
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.cssText = 'position:fixed;left:-9999px;top:0;opacity:0;';
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand('copy'); } catch {}
  ta.remove();
  return ok;
}

// Theme management
(function initTheme() {
  const saved = localStorage.getItem('sb-theme');
  const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  if (saved === 'dark' || (!saved && prefersDark)) {
    document.documentElement.classList.add('dark');
  }
})();

document.addEventListener('DOMContentLoaded', () => {
  // Inject AI Infra Learning Hub link button into top header
  const headerRight = document.querySelector('.site-header .header-right');
  if (headerRight && !headerRight.querySelector('.hub-nav-btn')) {
    const hubLink = document.createElement('a');
    hubLink.className = 'icon-btn hub-nav-btn';
    hubLink.href = 'https://seanium.github.io/ai-infra-learning-hub/';
    hubLink.target = '_blank';
    hubLink.rel = 'noopener';
    hubLink.setAttribute('aria-label', '课程总导航');
    hubLink.setAttribute('title', 'AI Infra 全部 17 站课程学习导航');
    hubLink.innerHTML = '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2" width="4.5" height="4.5" rx="1"/><rect x="9.5" y="2" width="4.5" height="4.5" rx="1"/><rect x="2" y="9.5" width="4.5" height="4.5" rx="1"/><rect x="9.5" y="9.5" width="4.5" height="4.5" rx="1"/></svg><span class="hub-nav-label">导航</span>';
    const ghLink = headerRight.querySelector('a[aria-label="GitHub 仓库"]');
    const themeToggleEl = document.getElementById('themeToggle');
    headerRight.insertBefore(hubLink, ghLink || themeToggleEl || null);
  }

  // Theme toggle
  const themeBtn = document.getElementById('themeToggle');
  function syncThemeLabel() {
    if (!themeBtn) return;
    const isDark = document.documentElement.classList.contains('dark');
    themeBtn.textContent = isDark ? '☀ 浅色' : '☾ 深色';
  }
  syncThemeLabel();
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      document.documentElement.classList.toggle('dark');
      localStorage.setItem('sb-theme', document.documentElement.classList.contains('dark') ? 'dark' : 'light');
      syncThemeLabel();
      window.dispatchEvent(new Event('sb-themechange'));
    });
  }

  // Mobile sidebar drawer
  const menuBtn = document.getElementById('menuToggle');
  const sidebar = document.getElementById('sidebarNav');
  const backdrop = document.getElementById('sidebarBackdrop');
  function setDrawer(open) {
    if (!sidebar || !backdrop) return;
    sidebar.classList.toggle('open', open);
    backdrop.hidden = !open;
  }
  if (menuBtn) menuBtn.addEventListener('click', () => setDrawer(!sidebar.classList.contains('open')));
  if (backdrop) backdrop.addEventListener('click', () => setDrawer(false));

  // Reading progress bar
  const progress = document.getElementById('readProgress');
  if (progress) {
    window.addEventListener('scroll', () => {
      const h = document.documentElement;
      const pct = (h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) * 100;
      progress.style.width = `${Math.min(100, pct)}%`;
    }, { passive: true });
  }

  // Inline footnotes toggle
  document.querySelectorAll('.fn-ref').forEach(btn => {
    btn.addEventListener('click', () => {
      const id = btn.getAttribute('data-fn');
      const box = document.getElementById(`fn-inline-${id}`);
      if (box) box.hidden = !box.hidden;
    });
  });

  // Back-links from bottom footnotes/references: auto-open ancestor <details> if needed
  document.querySelectorAll('.fn-back').forEach(link => {
    link.addEventListener('click', () => {
      const targetId = link.getAttribute('href').slice(1);
      const target = document.getElementById(targetId);
      if (!target) return;
      let parent = target.parentElement;
      while (parent) {
        if (parent.tagName === 'DETAILS') parent.open = true;
        parent = parent.parentElement;
      }
    });
  });

  // Code copy buttons
  document.querySelectorAll('.prose pre').forEach(pre => {
    if (pre.parentElement && pre.parentElement.classList.contains('code-block-wrap')) return;
    const wrap = document.createElement('div');
    wrap.className = 'code-block-wrap';
    pre.parentNode.insertBefore(wrap, pre);
    wrap.appendChild(pre);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy-code-btn';
    btn.textContent = '复制';
    btn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(pre.innerText);
        btn.textContent = '已复制 ✓';
        setTimeout(() => (btn.textContent = '复制'), 1500);
      } catch {
        btn.textContent = '复制失败';
      }
    });
    wrap.appendChild(btn);
  });

  // Image lightbox zoom
  const lightbox = document.getElementById('imgLightbox');
  const lbImg = document.getElementById('lightboxImg');
  if (lightbox && lbImg) {
    document.querySelectorAll('.book-figure img').forEach(img => {
      img.addEventListener('click', () => {
        lbImg.src = img.src;
        lbImg.alt = img.alt || '';
        lightbox.hidden = false;
      });
    });
    lightbox.addEventListener('click', () => { lightbox.hidden = true; });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') lightbox.hidden = true; });
  }

  // Scroll-spy for right TOC + Mobile Floating Bottom-Sheet TOC (<= 1180px)
  const tocLinks = Array.from(document.querySelectorAll('.toc-list a'));
  let mobileTocLinks = [];
  let setMobileTocOpen = null;

  if (tocLinks.length) {
    // Build mobile floating TOC trigger + bottom sheet
    const fab = document.createElement('button');
    fab.type = 'button';
    fab.className = 'mobile-toc-fab';
    fab.setAttribute('aria-label', '打开本页目录');
    fab.setAttribute('aria-expanded', 'false');
    fab.innerHTML = '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M2.5 4h11M2.5 8h8.5M2.5 12h6.5"/></svg><span>目录</span>';

    const tocBackdrop = document.createElement('div');
    tocBackdrop.className = 'mobile-toc-backdrop';
    tocBackdrop.hidden = true;

    const sheet = document.createElement('aside');
    sheet.className = 'mobile-toc-sheet';
    sheet.setAttribute('aria-label', '本页目录');
    sheet.setAttribute('aria-hidden', 'true');

    const desktopList = document.querySelector('.toc-list');
    const clonedList = desktopList ? desktopList.cloneNode(true) : document.createElement('ul');
    clonedList.className = 'mobile-toc-list';

    sheet.innerHTML = `
      <div class="mobile-toc-handle" aria-hidden="true"></div>
      <div class="mobile-toc-header">
        <div class="mobile-toc-title">本页目录 <span class="mobile-toc-count">${tocLinks.length} 节</span></div>
        <div class="mobile-toc-actions">
          <button type="button" class="mobile-toc-action-btn" data-toc-top>回到顶部 ↑</button>
          <button type="button" class="mobile-toc-action-btn" data-toc-close aria-label="关闭目录">✕</button>
        </div>
      </div>
      <div class="mobile-toc-body"></div>
    `;
    const sheetBody = sheet.querySelector('.mobile-toc-body');
    sheetBody.appendChild(clonedList);
    mobileTocLinks = Array.from(clonedList.querySelectorAll('a'));

    document.body.appendChild(fab);
    document.body.appendChild(tocBackdrop);
    document.body.appendChild(sheet);

    setMobileTocOpen = (open) => {
      if (open && sidebar && sidebar.classList.contains('open')) setDrawer(false);
      sheet.classList.toggle('open', open);
      sheet.setAttribute('aria-hidden', open ? 'false' : 'true');
      tocBackdrop.hidden = !open;
      fab.setAttribute('aria-expanded', open ? 'true' : 'false');
      if (open) {
        const activeLink = clonedList.querySelector('a.active');
        if (activeLink) {
          requestAnimationFrame(() => {
            activeLink.scrollIntoView({ block: 'center', behavior: 'instant' });
          });
        }
      }
    };

    fab.addEventListener('click', () => setMobileTocOpen(!sheet.classList.contains('open')));
    tocBackdrop.addEventListener('click', () => setMobileTocOpen(false));
    sheet.querySelector('[data-toc-close]').addEventListener('click', () => setMobileTocOpen(false));
    sheet.querySelector('[data-toc-top]').addEventListener('click', () => {
      setMobileTocOpen(false);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
    clonedList.addEventListener('click', (e) => {
      const a = e.target && e.target.closest ? e.target.closest('a[href^="#"]') : null;
      if (a) setMobileTocOpen(false);
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && sheet.classList.contains('open')) setMobileTocOpen(false);
    });
    if (menuBtn) {
      menuBtn.addEventListener('click', () => {
        if (sheet.classList.contains('open')) setMobileTocOpen(false);
      });
    }

    const headings = tocLinks
      .map(a => document.getElementById(a.getAttribute('href').slice(1)))
      .filter(Boolean);
    const spy = () => {
      let current = headings[0];
      for (const h of headings) {
        if (h.getBoundingClientRect().top <= 110) current = h;
      }
      const activeHref = current ? `#${current.id}` : '';
      tocLinks.forEach(a => a.classList.toggle('active', activeHref && a.getAttribute('href') === activeHref));
      mobileTocLinks.forEach(a => a.classList.toggle('active', activeHref && a.getAttribute('href') === activeHref));
    };
    window.addEventListener('scroll', spy, { passive: true });
    spy();
  }
});


// ===== MathJax 3 Copy-TeX (drag selection + double-click copy) =====
(function initMathJaxCopyTex() {
  const showToast = sbShowToast;

  function formatTex(tex, isDisplay) {
    const clean = (tex || '').trim();
    if (!clean) return '';
    return isDisplay ? `\n$$\n${clean}\n$$\n` : `$${clean}$`;
  }

  function annotateMathJax() {
    const mj = window.MathJax;
    if (!mj || !mj.startup || !mj.startup.document || !mj.startup.document.getMathItemsWithin) return false;
    try {
      const items = mj.startup.document.getMathItemsWithin(document.body);
      for (const item of items) {
        const root = item && item.typesetRoot;
        if (!root) continue;
        if (root.dataset.tex !== item.math) {
          root.dataset.tex = item.math || '';
          root.dataset.display = item.display ? '1' : '0';
          if (!root.getAttribute('title')) root.setAttribute('title', '双击复制 LaTeX 源码');
        }
      }
      return items.length > 0;
    } catch {
      return false;
    }
  }

  function closestMjx(node) {
    const el = node && node.nodeType === 1 ? node : node && node.parentElement;
    return el && el.closest ? el.closest('mjx-container') : null;
  }

  function copyFallback(text) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.cssText = 'position:fixed;left:-9999px;top:0;opacity:0;';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch {}
    ta.remove();
  }

  document.addEventListener('DOMContentLoaded', () => {
    // Watch for MathJax inserting mjx-container asynchronously
    const obs = new MutationObserver((muts) => {
      for (const m of muts) {
        for (const n of m.addedNodes) {
          if (n.nodeType === 1 && (n.tagName === 'MJX-CONTAINER' || (n.querySelector && n.querySelector('mjx-container')))) {
            annotateMathJax();
            return;
          }
        }
      }
    });
    obs.observe(document.body, { childList: true, subtree: true });
    if (window.MathJax && window.MathJax.startup && window.MathJax.startup.promise) {
      window.MathJax.startup.promise.then(annotateMathJax).catch(() => {});
    }
  });

  // 1) Drag-selection copy: preserve inline $...$ and display $$...$$ LaTeX
  document.addEventListener('copy', (e) => {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || sel.rangeCount === 0) return;
    annotateMathJax();

    const range = sel.getRangeAt(0).cloneRange();
    const startMjx = closestMjx(range.startContainer);
    const endMjx = closestMjx(range.endContainer);

    // Selection wholly inside a single formula
    if (startMjx && startMjx === endMjx && startMjx.dataset.tex) {
      const out = formatTex(startMjx.dataset.tex, startMjx.dataset.display === '1').trim();
      if (out && e.clipboardData) {
        e.clipboardData.setData('text/plain', out);
        e.preventDefault();
      }
      return;
    }

    if (startMjx) range.setStartBefore(startMjx);
    if (endMjx) range.setEndAfter(endMjx);

    const frag = range.cloneContents();
    const mjxNodes = frag.querySelectorAll('mjx-container[data-tex]');
    if (!mjxNodes.length) return; // Plain text / code selection -> keep native copy

    mjxNodes.forEach((node) => {
      const tex = formatTex(node.dataset.tex, node.dataset.display === '1');
      node.replaceWith(document.createTextNode(tex));
    });
    frag.querySelectorAll('mjx-assistive-mml').forEach((n) => n.remove());

    const tmp = document.createElement('div');
    tmp.style.cssText = 'position:fixed;left:-99999px;top:0;opacity:0;pointer-events:none;';
    tmp.appendChild(frag);
    document.body.appendChild(tmp);
    const text = (tmp.innerText || tmp.textContent || '').replace(/\n{3,}/g, '\n\n');
    tmp.remove();

    if (e.clipboardData) {
      e.clipboardData.setData('text/plain', text);
      e.preventDefault();
    }
  });

  // 2) Double-click any formula to copy its LaTeX directly
  document.addEventListener('dblclick', async (e) => {
    const mjx = closestMjx(e.target);
    if (!mjx) return;
    annotateMathJax();
    if (!mjx.dataset.tex) return;
    const out = formatTex(mjx.dataset.tex, mjx.dataset.display === '1').trim();
    if (!out) return;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(out);
      } else {
        copyFallback(out);
      }
      const preview = out.length > 42 ? out.slice(0, 42) + '…' : out;
      showToast(`已复制 LaTeX：${preview}`);
    } catch {
      copyFallback(out);
      showToast('已复制 LaTeX 源码');
    }
  });

  // 3) Real-time visual highlight for MathJax formulas inside active text selection
  const selectedMjx = new Set();
  function clearSelectedMjx() {
    selectedMjx.forEach((el) => el.classList.remove('mjx-selected'));
    selectedMjx.clear();
  }
  function syncSelectedMjx() {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || sel.rangeCount === 0) {
      if (selectedMjx.size) clearSelectedMjx();
      return;
    }
    const range = sel.getRangeAt(0);
    const next = new Set();
    const sMjx = closestMjx(range.startContainer);
    const eMjx = closestMjx(range.endContainer);
    if (sMjx) next.add(sMjx);
    if (eMjx) next.add(eMjx);
    const ancestor = range.commonAncestorContainer;
    const scope = ancestor && ancestor.nodeType === 1 ? ancestor : ancestor && ancestor.parentElement;
    if (scope && scope.querySelectorAll) {
      const list = scope.querySelectorAll('mjx-container');
      for (let i = 0; i < list.length; i++) {
        const el = list[i];
        try {
          if (range.intersectsNode(el)) next.add(el);
        } catch {}
      }
    }
    selectedMjx.forEach((el) => {
      if (!next.has(el)) {
        el.classList.remove('mjx-selected');
        selectedMjx.delete(el);
      }
    });
    next.forEach((el) => {
      if (!selectedMjx.has(el)) {
        el.classList.add('mjx-selected');
        selectedMjx.add(el);
      }
    });
  }
  document.addEventListener('selectionchange', syncSelectedMjx);
})();


// ===== Local Disclosure State Memory (<details> & inline footnotes per page) =====
(function initDisclosureStateMemory() {
  function normPath(p) {
    return (p || '/').replace(/index\.html$/, '').replace(/\/+$/, '/') || '/';
  }
  const STORE_KEY = 'ui-open:' + normPath(location.pathname);

  function loadMap() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === 'object') return parsed;
      }
    } catch {}
    return {};
  }

  function saveMap(map) {
    try {
      const keys = Object.keys(map);
      if (keys.length === 0) localStorage.removeItem(STORE_KEY);
      else localStorage.setItem(STORE_KEY, JSON.stringify(map));
    } catch {}
  }

  document.addEventListener('DOMContentLoaded', () => {
    const state = loadMap();
    let restoring = true;

    // 1) Restore & persist every <details> block (e.g. .problem-details)
    const detailsList = Array.from(document.querySelectorAll('details'));
    detailsList.forEach((el, idx) => {
      const key = el.id ? `id:${el.id}` : `d:${idx}`;
      const defaultOpen = el.hasAttribute('open');
      if (Object.prototype.hasOwnProperty.call(state, key)) {
        el.open = Boolean(state[key]);
      }
      el.addEventListener('toggle', () => {
        if (restoring) return;
        const cur = loadMap();
        if (el.open === defaultOpen) delete cur[key];
        else cur[key] = el.open ? 1 : 0;
        saveMap(cur);
      });
    });

    // 2) Restore & persist inline footnote boxes (.fn-inline)
    const fnBoxes = Array.from(document.querySelectorAll('.fn-inline[id]'));
    fnBoxes.forEach((box) => {
      const key = `fn:${box.id}`;
      if (Object.prototype.hasOwnProperty.call(state, key)) {
        box.hidden = !Boolean(state[key]);
      }
    });
    document.querySelectorAll('.fn-ref').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.getAttribute('data-fn');
        const box = document.getElementById(`fn-inline-${id}`);
        if (!box) return;
        // Persist state right after the primary toggle listener runs
        queueMicrotask(() => {
          const key = `fn:${box.id}`;
          const cur = loadMap();
          if (box.hidden) delete cur[key];
          else cur[key] = 1;
          saveMap(cur);
        });
      });
    });

    // Release restoring guard after browser's queued synchronous/microtask toggle events
    setTimeout(() => { restoring = false; }, 0);
  });
})();


// ===== Local Reading Progress Memory (per-page & version-switch restore) =====
(function initReadingPositionMemory() {
  function normPath(p) {
    return (p || '/').replace(/index\.html$/, '').replace(/\/+$/, '/') || '/';
  }
  const pagePath = normPath(location.pathname);
  const STORE_KEY = 'readpos:' + pagePath;
  const SWITCH_KEY = 'readpos:switch-hint';

  function getMaxScroll() {
    const h = document.documentElement;
    return Math.max(1, h.scrollHeight - h.clientHeight);
  }

  function saveNow() {
    try {
      const y = Math.round(window.scrollY || document.documentElement.scrollTop || 0);
      if (y <= 15) {
        localStorage.removeItem(STORE_KEY);
      } else {
        const pct = Math.min(1, Math.max(0, y / getMaxScroll()));
        localStorage.setItem(STORE_KEY, JSON.stringify({ y, pct, ts: Date.now() }));
      }
    } catch {}
  }

  // Save immediately before any same-origin navigation (sidebar, pager, in-text links, version switch)
  document.addEventListener('click', (e) => {
    const a = e.target && e.target.closest ? e.target.closest('a[href]') : null;
    if (!a || !a.href) return;
    try {
      const targetUrl = new URL(a.href, location.href);
      if (targetUrl.origin !== location.origin) return;
      const targetPath = normPath(targetUrl.pathname);
      if (targetPath === pagePath) return; // in-page anchor
      saveNow();
      // Only attach proportional hint when switching Guide <-> Full of the same chapter
      if (a.matches('.version-switch a, .chapter-meta a')) {
        const y = window.scrollY || 0;
        if (y > 60) {
          const pct = Math.min(1, Math.max(0, y / getMaxScroll()));
          sessionStorage.setItem(SWITCH_KEY, JSON.stringify({ target: targetPath, pct, ts: Date.now() }));
        }
      }
    } catch {}
  });

  let saveTimer = null;
  window.addEventListener('scroll', () => {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveNow, 180);
  }, { passive: true });
  window.addEventListener('pagehide', saveNow);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') saveNow();
  });

  // Restore saved position (unless navigating to a specific #hash anchor)
  if (location.hash) return;

  let saved = null;
  try {
    const raw = localStorage.getItem(STORE_KEY);
    if (raw) saved = JSON.parse(raw);
  } catch {}

  let switchHint = null;
  try {
    const rawHint = sessionStorage.getItem(SWITCH_KEY);
    if (rawHint) {
      const parsed = JSON.parse(rawHint);
      if (parsed && parsed.target === pagePath && Date.now() - parsed.ts < 15000) {
        switchHint = parsed;
      }
      sessionStorage.removeItem(SWITCH_KEY);
    }
  } catch {}

  if ((!saved || !(saved.y > 60)) && !switchHint) return;
  if ('scrollRestoration' in history) { try { history.scrollRestoration = 'manual'; } catch {} }

  let userInteracted = false;
  const markInteracted = () => { userInteracted = true; };
  ['wheel', 'touchstart', 'pointerdown', 'keydown'].forEach((ev) => {
    window.addEventListener(ev, markInteracted, { passive: true, once: true });
  });

  function applyRestore() {
    if (userInteracted) return;
    const targetY = (saved && saved.y > 60)
      ? Math.min(saved.y, getMaxScroll())
      : Math.round((switchHint ? switchHint.pct : 0) * getMaxScroll());
    if (targetY > 60) {
      window.scrollTo({ top: targetY, behavior: 'instant' });
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    requestAnimationFrame(applyRestore);
    setTimeout(applyRestore, 150);
    if (window.MathJax && window.MathJax.startup && window.MathJax.startup.promise) {
      window.MathJax.startup.promise.then(() => {
        setTimeout(applyRestore, 60);
      }).catch(() => {});
    }
  });
})();


// ===== Precision Hash Anchor Scroll & Section Heading Copy-Link =====
(function initPrecisionAnchorAndHeadingCopy() {
  const HEADER_OFFSET = 76;

  function resolveHashTarget(rawHash) {
    if (!rawHash || rawHash === '#') return null;
    const raw = rawHash.charAt(0) === '#' ? rawHash.slice(1) : rawHash;
    let decoded = raw;
    try { decoded = decodeURIComponent(raw); } catch {}
    return document.getElementById(decoded) || document.getElementById(raw);
  }

  function openAncestorDetails(el) {
    let p = el && el.parentElement;
    while (p) {
      if (p.tagName === 'DETAILS') p.open = true;
      p = p.parentElement;
    }
  }

  function promoteImagesAbove(target) {
    const imgs = document.querySelectorAll('img[loading="lazy"]');
    for (let i = 0; i < imgs.length; i++) {
      const img = imgs[i];
      try {
        if (img.compareDocumentPosition(target) & Node.DOCUMENT_POSITION_FOLLOWING) {
          img.loading = 'eager';
        }
      } catch {}
    }
  }

  function scrollToElementExact(target, behavior) {
    if (!target) return;
    openAncestorDetails(target);
    const rect = target.getBoundingClientRect();
    const top = Math.max(0, Math.round(rect.top + window.scrollY - HEADER_OFFSET));
    window.scrollTo({ top, behavior: behavior || 'instant' });
  }

  function flashHeading(target) {
    if (!target) return;
    target.classList.remove('heading-target-flash');
    void target.offsetWidth;
    target.classList.add('heading-target-flash');
  }

  let activeCleanup = null;

  function lockAnchorPosition(target, opts) {
    if (!target) return;
    if (activeCleanup) { activeCleanup(); activeCleanup = null; }

    const flash = !opts || opts.flash !== false;
    openAncestorDetails(target);
    promoteImagesAbove(target);
    scrollToElementExact(target, 'instant');
    if (flash) flashHeading(target);

    let stopped = false;
    let settleTimer = null;
    let ro = null;
    const timers = [];

    const stop = () => {
      if (stopped) return;
      stopped = true;
      clearTimeout(settleTimer);
      timers.forEach(clearTimeout);
      if (ro) { try { ro.disconnect(); } catch {} ro = null; }
      ['wheel', 'touchstart', 'pointerdown', 'keydown'].forEach((ev) => {
        window.removeEventListener(ev, onUserInteract);
      });
      if (activeCleanup === stop) activeCleanup = null;
    };

    const onUserInteract = (e) => {
      if (e && e.type === 'keydown') {
        const k = e.key;
        if (!['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' '].includes(k)) return;
      }
      stop();
    };

    ['wheel', 'touchstart', 'pointerdown', 'keydown'].forEach((ev) => {
      window.addEventListener(ev, onUserInteract, { passive: true });
    });

    const realign = () => {
      if (stopped) return;
      const rect = target.getBoundingClientRect();
      if (Math.abs(rect.top - HEADER_OFFSET) > 3) {
        scrollToElementExact(target, 'instant');
      }
    };

    requestAnimationFrame(realign);
    [60, 180, 400, 800, 1400].forEach((ms) => {
      timers.push(setTimeout(realign, ms));
    });

    const hookMathJax = () => {
      if (window.MathJax && window.MathJax.startup && window.MathJax.startup.promise) {
        window.MathJax.startup.promise.then(() => {
          if (!stopped) {
            requestAnimationFrame(realign);
            timers.push(setTimeout(realign, 80));
          }
        }).catch(() => {});
      }
    };
    hookMathJax();

    const onWinLoad = () => {
      if (!stopped) {
        hookMathJax();
        realign();
        timers.push(setTimeout(realign, 120));
      }
    };
    if (document.readyState !== 'complete') {
      window.addEventListener('load', onWinLoad, { once: true });
    }

    // Watch any async height expansion (widgets, MathJax, decoding images) above the target
    if (typeof ResizeObserver !== 'undefined') {
      const scope = document.querySelector('.article-wrap') || document.body;
      ro = new ResizeObserver(() => {
        if (!stopped) requestAnimationFrame(realign);
      });
      ro.observe(scope);
    }

    // Stop auto-tracking after layout has settled (or immediately on user scroll/click)
    settleTimer = setTimeout(stop, 6000);
    activeCleanup = stop;
  }

  function getHeadingTitleText(h) {
    const clone = h.cloneNode(true);
    clone.querySelectorAll('.heading-anchor').forEach((n) => n.remove());
    return (clone.textContent || '').replace(/\s+/g, ' ').trim();
  }

  function injectHeadingCopyAnchors() {
    const headings = document.querySelectorAll('.prose h2[id], .prose h3[id], .prose h4[id]');
    headings.forEach((h) => {
      if (h.querySelector('.heading-anchor')) return;
      const id = h.id;
      if (!id) return;

      const a = document.createElement('a');
      a.className = 'heading-anchor';
      a.href = `#${id}`;
      a.setAttribute('aria-label', '复制本小节链接');
      a.setAttribute('title', '复制本小节链接');
      a.textContent = '#';

      a.addEventListener('click', async (e) => {
        e.preventDefault();
        const url = `${location.origin}${location.pathname}#${id}`;
        try { history.replaceState(null, '', `#${id}`); } catch {}
        lockAnchorPosition(h, { flash: true });
        await sbCopyText(url);
        a.textContent = '✓';
        a.classList.add('copied');
        const label = getHeadingTitleText(h);
        const preview = label.length > 28 ? label.slice(0, 28) + '…' : label;
        sbShowToast(`已复制小节链接：${preview}`);
        setTimeout(() => {
          a.textContent = '#';
          a.classList.remove('copied');
        }, 1500);
      });

      h.appendChild(a);
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    injectHeadingCopyAnchors();

    // Handle initial page load with #hash
    if (location.hash) {
      if ('scrollRestoration' in history) { try { history.scrollRestoration = 'manual'; } catch {} }
      const target = resolveHashTarget(location.hash);
      if (target) lockAnchorPosition(target, { flash: true });
    }

    // Intercept same-page anchor clicks (TOC, in-text links like #appendix-b-..., footnotes)
    document.addEventListener('click', (e) => {
      const a = e.target && e.target.closest ? e.target.closest('a[href^="#"]') : null;
      if (!a || a.classList.contains('heading-anchor')) return;
      const href = a.getAttribute('href');
      if (!href || href === '#') return;
      const target = resolveHashTarget(href);
      if (!target) return;
      e.preventDefault();
      try { history.pushState(null, '', href); } catch { location.hash = href; }
      lockAnchorPosition(target, { flash: true });
    });
  });

  window.addEventListener('hashchange', () => {
    const target = resolveHashTarget(location.hash);
    if (target) lockAnchorPosition(target, { flash: true });
  });
})();

/* Global cross-repo Pagefind search (shared from ai-infra-learning-hub) */
(function () {
  if (document.getElementById('ai-infra-global-search-loader')) return;
  const s = document.createElement('script');
  s.id = 'ai-infra-global-search-loader';
  s.src = 'https://seanium.github.io/ai-infra-learning-hub/assets/global-search.js';
  s.defer = true;
  document.head.appendChild(s);
})();
