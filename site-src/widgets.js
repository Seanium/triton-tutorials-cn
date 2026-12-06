// Bespoke Interactive Labs for Official Triton & Gluon Tutorials
(function () {
  const REGISTRY = {
    'triton-l2-swizzle'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟器 · GEMM L2 Cache Swizzling 分组调度（GROUP_SIZE_M）</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>M 方向分块数 (num_pid_m)</span><span class="w-val" data-vm>8</span></span><input type="range" min="4" max="12" step="2" value="8" data-m /></label>
          <label class="w-field"><span class="w-field-row"><span>N 方向分块数 (num_pid_n)</span><span class="w-val" data-vn>8</span></span><input type="range" min="4" max="12" step="2" value="8" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>分组大小 GROUP_SIZE_M</span><span class="w-val" data-vg>4</span></span><input type="range" min="1" max="8" step="1" value="4" data-g /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-svg-wrap" data-svg></div>
        <div class="w-note" data-note></div>
      `;
      const mEl = el.querySelector('[data-m]'), nEl = el.querySelector('[data-n]'), gEl = el.querySelector('[data-g]');
      const vm = el.querySelector('[data-vm]'), vn = el.querySelector('[data-vn]'), vg = el.querySelector('[data-vg]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]'), svgWrap = el.querySelector('[data-svg]'), note = el.querySelector('[data-note]');

      function draw() {
        const M = +mEl.value, N = +nEl.value, G = Math.min(+gEl.value, M);
        vm.textContent = `${M}`; vn.textContent = `${N}`; vg.textContent = `${G}`;
        const total = M * N;
        const win = Math.min(total, Math.max(G * 3, 9));
        // Build execution order
        const order = [];
        for (let pid = 0; pid < total; pid++) {
          const numInGroup = G * N;
          const groupId = Math.floor(pid / numInGroup);
          const firstM = groupId * G;
          const gSize = Math.min(M - firstM, G);
          const pidM = firstM + ((pid % numInGroup) % gSize);
          const pidN = Math.floor((pid % numInGroup) / gSize);
          order.push({ pid, pidM, pidN });
        }
        // Measure unique A rows & B cols loaded in first `win` CTAs
        const seenM = new Set(), seenN = new Set();
        const firstWinSet = new Set();
        for (let i = 0; i < win; i++) {
          seenM.add(order[i].pidM);
          seenN.add(order[i].pidN);
          firstWinSet.add(`${order[i].pidM},${order[i].pidN}`);
        }
        const naiveM = new Set(), naiveN = new Set();
        for (let i = 0; i < win; i++) {
          naiveM.add(Math.floor(i / N));
          naiveN.add(i % N);
        }
        const swizLoads = seenM.size + seenN.size;
        const naiveLoads = naiveM.size + naiveN.size;
        const reduction = ((1 - swizLoads / Math.max(1, naiveLoads)) * 100);

        badge.textContent = G === 1 ? '无分组（行优先）' : `L2 读取缩减 ${reduction >= 0 ? reduction.toFixed(0) : 0}%`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">前 ${win} 个 CTA 读取 A+B 块数</div><div class="w-kpi-val" style="color:var(--primary)">${seenM.size}A + ${seenN.size}B = ${swizLoads}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">朴素行优先（G=1）读取块数</div><div class="w-kpi-val">${naiveM.size}A + ${naiveN.size}B = ${naiveLoads}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">计算/L2 访存复用比</div><div class="w-kpi-val" style="color:var(--success)">${(win / swizLoads).toFixed(2)}×</div></div>
        `;

        const cell = 32, pad = 28;
        const W = pad + N * cell + 8, H = pad + M * cell + 8;
        const grid = Array.from({ length: M }, () => Array(N).fill(0));
        order.forEach(o => { grid[o.pidM][o.pidN] = o.pid; });

        let cellsSvg = '';
        for (let r = 0; r < M; r++) {
          cellsSvg += `<text x="${pad - 6}" y="${pad + r * cell + 20}" text-anchor="end" font-size="10" fill="var(--text-muted)">${r}</text>`;
          for (let c = 0; c < N; c++) {
            const p = grid[r][c];
            const inWin = firstWinSet.has(`${r},${c}`);
            const hue = 215 - Math.round((p / Math.max(1, total - 1)) * 145);
            const fill = inWin ? `hsl(${hue}, 78%, 52%)` : `hsla(${hue}, 40%, 55%, 0.18)`;
            const txtColor = inWin ? '#ffffff' : 'var(--text-muted)';
            cellsSvg += `<rect x="${pad + c * cell + 1}" y="${pad + r * cell + 1}" width="${cell - 2}" height="${cell - 2}" rx="4" fill="${fill}" stroke="var(--border)" stroke-width="0.7" />`;
            cellsSvg += `<text x="${pad + c * cell + cell / 2}" y="${pad + r * cell + 20}" text-anchor="middle" font-size="10" font-weight="${inWin ? '700' : '500'}" fill="${txtColor}">${p}</text>`;
          }
        }
        for (let c = 0; c < N; c++) {
          cellsSvg += `<text x="${pad + c * cell + cell / 2}" y="${pad - 8}" text-anchor="middle" font-size="10" fill="var(--text-muted)">${c}</text>`;
        }
        svgWrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${Math.min(W, 460)}px;margin:0 auto;">${cellsSvg}</svg>`;
        note.textContent = `高亮格表示最早同时在 SM 上并发执行的前 ${win} 个 Program（pid 0..${win - 1}）。当 GROUP_SIZE_M = ${G} 时，它们紧密聚集在 ${seenM.size}×${seenN.size} 的近正方形子块内，A 与 B 在 L2 Cache 中被高频复用。`;
      }
      [mEl, nEl, gEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'triton-roofline-fusion'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · Fused Softmax / LayerNorm 融合 HBM 流量与加速比</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>列宽 N (特征/词表维)</span><span class="w-val" data-vn>4096</span></span><input type="range" min="256" max="16384" step="256" value="4096" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>行数 M (Batch × Seq)</span><span class="w-val" data-vm>4096</span></span><input type="range" min="512" max="16384" step="512" value="4096" data-m /></label>
          <label class="w-field"><span class="w-field-row"><span>目标 GPU 显存带宽</span><span class="w-val" data-vg>H100 (3350 GB/s)</span></span>
            <select data-g>
              <option value="3350">NVIDIA H100 SXM (3350 GB/s)</option>
              <option value="2039">NVIDIA A100 80GB (2039 GB/s)</option>
              <option value="8000">NVIDIA B200 (8000 GB/s)</option>
              <option value="1008">NVIDIA RTX 4090 (1008 GB/s)</option>
            </select>
          </label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note" data-note></div>
      `;
      const nEl = el.querySelector('[data-n]'), mEl = el.querySelector('[data-m]'), gEl = el.querySelector('[data-g]');
      const vn = el.querySelector('[data-vn]'), vm = el.querySelector('[data-vm]'), vg = el.querySelector('[data-vg]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]'), note = el.querySelector('[data-note]');

      function draw() {
        const N = +nEl.value, M = +mEl.value, bw = +gEl.value;
        vn.textContent = `${N}`; vm.textContent = `${M}`; vg.textContent = `${bw} GB/s`;
        const bpe = 2; // FP16/BF16
        const naiveBytes = (5 * M * N + 2 * M + 3 * M * N + 2 * M) * bpe;
        const fusedBytes = (2 * M * N) * bpe;
        const speedup = naiveBytes / fusedBytes;
        const naiveUs = (naiveBytes / (bw * 1e9)) * 1e6;
        const fusedUs = (fusedBytes / (bw * 1e9)) * 1e6;
        const blockSize = Math.pow(2, Math.ceil(Math.log2(N)));
        const rowSramKB = (blockSize * 4) / 1024; // fp32 accumulation in SRAM/regs

        badge.textContent = `理论带宽加速 ${speedup.toFixed(2)}× · BLOCK_SIZE=${blockSize}`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">朴素 Eager 访存量 (8MN)</div><div class="w-kpi-val">${(naiveBytes / 1e6).toFixed(1)} MB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Triton 融合访存量 (2MN)</div><div class="w-kpi-val" style="color:var(--success)">${(fusedBytes / 1e6).toFixed(1)} MB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">理论延迟对比 (Eager→Fused)</div><div class="w-kpi-val" style="color:var(--primary)">${naiveUs.toFixed(0)} → ${fusedUs.toFixed(0)} μs</div></div>
          <div class="w-kpi"><div class="w-kpi-label">单行 FP32 片上占用</div><div class="w-kpi-val">${rowSramKB.toFixed(1)} KB</div></div>
        `;
        note.textContent = `朴素 PyTorch 实现将 max、sub、exp、sum、div 拆成多个 Kernel，需往返 HBM 读写 8MN 元素；Triton Fused Kernel 一次性将整行拉入片上 SRAM/寄存器完成全部计算，仅 1 读 1 写（2MN），直逼理论 4.0× 带宽极限。`;
      }
      [nEl, mEl, gEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'triton-gluon-pipeline'(el) {
      const ARCHS = [
        { k: 'ampere', name: 'Ampere (cp.async + mma)', dma: '每线程 16B cp.async', mma: 'Warp 级 mma.sync', acc: 'RF 寄存器累加', regSplit: '均分 (无 Warp Spec)', smemCap: 164, note: '线程级拷贝地址计算开销大；寄存器堆既存累加器又存控制状态，易触发 Register Spill。' },
        { k: 'hopper', name: 'Hopper (TMA + WGMMA)', dma: '单线程异步 TMA (mbarrier)', mma: 'Warpgroup 4-Warp 异步 WGMMA', acc: 'RF 寄存器累加 (setmaxnreg)', regSplit: 'Producer 40 / Consumer 232', smemCap: 228, note: '引入 TMA 硬件地址生成与 Warp Specialization，Producer 释放寄存器给 Consumer 扩大 MMA Tile。' },
        { k: 'blackwell', name: 'Blackwell (TMA + tcgen05)', dma: 'TMA + 2-CTA Multicast', mma: '单线程发射 tcgen05.mma', acc: '256 KB 专用 TMEM 张量内存', regSplit: '解耦累加器 → TMEM 零占 RF', smemCap: 228, note: 'Blackwell 将累加器彻底迁入每 SM 256 KB 专用 TMEM，释放寄存器瓶颈，并支持 2-CTA 跨 SM 协同共享操作数！' }
      ];
      let cur = 'blackwell', stages = 3;
      function render() {
        const a = ARCHS.find(x => x.k === cur) || ARCHS[2];
        const tileKB = 128 * 64 * 2 * 2 / 1024; // 128x64 A + 64x128 B in FP16 = 32 KB per stage
        const smemUsed = tileKB * stages;
        const ok = smemUsed <= a.smemCap;
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互架构对比 · Ampere → Hopper → Blackwell（Gluon 异步流水线演进）</div>
            <span class="w-badge" style="color:${ok ? 'var(--success)' : 'var(--danger)'}">${smemUsed} / ${a.smemCap} KB SMEM</span>
          </div>
          <div class="w-btn-group" style="margin:0.4rem 0 0.75rem;">${ARCHS.map(x => `<button type="button" class="w-btn ${x.k===cur?'active':''}" data-k="${x.k}">${x.name}</button>`).join('')}</div>
          <div class="w-controls">
            <label class="w-field"><span class="w-field-row"><span>流水线缓冲深度 num_stages (128×128×64 FP16)</span><span class="w-val">${stages} stages (${smemUsed} KB)</span></span><input type="range" min="2" max="8" step="1" value="${stages}" data-st /></label>
          </div>
          <div class="w-kpis">
            <div class="w-kpi"><div class="w-kpi-label">异步数据搬运引擎</div><div class="w-kpi-val" style="font-size:0.82rem;color:var(--primary)">${a.dma}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">矩阵乘执行原语</div><div class="w-kpi-val" style="font-size:0.82rem;">${a.mma}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">累加器驻留位置</div><div class="w-kpi-val" style="font-size:0.82rem;color:var(--success)">${a.acc}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">Warp 寄存器配比</div><div class="w-kpi-val" style="font-size:0.82rem;">${a.regSplit}</div></div>
          </div>
          <div class="w-note">${a.note} ${ok ? '' : '⚠️ 当前 num_stages 超出单 SM 共享内存上限，需减小 BLOCK_K 或开启 2-CTA 拆分！'}</div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
        el.querySelector('[data-st]').addEventListener('input', (e) => { stages = +e.target.value; render(); });
      }
      render();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
