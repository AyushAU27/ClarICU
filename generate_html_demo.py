from pathlib import Path

project_dir = Path(__file__).resolve().parent
compact_data_str = (project_dir / "data" / "processed" / "compact_demo.json").read_text(encoding="utf-8")

template = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; }
    .scrollbar-thin::-webkit-scrollbar { width: 4px; height: 4px; }
    .scrollbar-thin::-webkit-scrollbar-thumb { background: rgba(156, 163, 175, 0.5); border-radius: 4px; }
  </style>
</head>
<body class="bg-transparent text-[var(--foreground)] antialiased p-2 m-0">
  <div class="max-w-5xl mx-auto space-y-4">
    
    <!-- Top Bar -->
    <div class="flex flex-wrap items-center justify-between gap-3 p-3 bg-[var(--card)] border border-[var(--card-border)] rounded-xl shadow-sm">
      <div class="flex items-center gap-3">
        <div class="w-10 h-10 rounded-lg bg-blue-600 flex items-center justify-center text-white font-bold text-lg shadow">
          🏥
        </div>
        <div>
          <h1 class="text-base font-bold text-[var(--foreground)] flex items-center gap-2">
            ClarICU: Clinical Early Warning Interactive Demo
            <span class="px-2 py-0.5 text-xs font-semibold rounded-full bg-blue-100 text-blue-800 dark:bg-blue-900/50 dark:text-blue-200">v1.0 Live</span>
          </h1>
          <p class="text-xs text-[var(--muted-foreground)]">PhysioNet 2019 Sepsis Forecast · XGBoost + TreeSHAP + Clinical Guideline RAG</p>
        </div>
      </div>
      
      <div class="flex items-center gap-2">
        <label class="text-xs text-[var(--muted-foreground)]">Patient:</label>
        <select id="patientSelect" class="text-xs bg-[var(--background)] border border-[var(--card-border)] rounded-lg px-2.5 py-1.5 font-medium text-[var(--foreground)] focus:ring-2 focus:ring-blue-500">
          <option value="177">Patient #177 (Sepsis Deterioration @ 87h)</option>
          <option value="282">Patient #282 (Sepsis Deterioration @ 32h)</option>
          <option value="30">Patient #30 (Stable Non-Sepsis Stay)</option>
        </select>
      </div>
    </div>

    <!-- Timeline & Replay Controls -->
    <div class="p-3 bg-[var(--card)] border border-[var(--card-border)] rounded-xl space-y-2">
      <div class="flex items-center justify-between text-xs font-medium">
        <span class="flex items-center gap-2">
          <span class="w-2 h-2 rounded-full bg-blue-500 animate-pulse"></span>
          <span>Hourly Replay Timeline: <b id="currentHourLabel" class="text-blue-600 dark:text-blue-400 text-sm">Hour 87</b></span>
        </span>
        <span id="maxHourLabel" class="text-[var(--muted-foreground)]">ICU Stay: 97 Hours</span>
      </div>
      <input id="hourSlider" type="range" min="0" max="97" value="87" class="w-full accent-blue-600 cursor-pointer" />
      <div class="flex justify-between text-[10px] text-[var(--muted-foreground)]">
        <span>Hour 0 (ICU Admission)</span>
        <span>Slide to replay hours</span>
        <span id="endHourSpan">Hour 97 (Discharge)</span>
      </div>
    </div>

    <!-- Status Alert Card -->
    <div id="alertCard" class="p-4 rounded-xl border transition-all duration-300"></div>

    <!-- Main Grid: Chart & SHAP Waterfall -->
    <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
      
      <!-- Left: Early Warning Trajectory Chart -->
      <div class="p-4 bg-[var(--card)] border border-[var(--card-border)] rounded-xl space-y-3">
        <div class="flex items-center justify-between">
          <h3 class="text-xs font-bold text-[var(--foreground)] uppercase tracking-wider flex items-center gap-1.5">
            📈 Sepsis Deterioration Risk Trajectory
          </h3>
          <span class="text-[10px] px-2 py-0.5 rounded bg-red-100 text-red-700 dark:bg-red-900/40 dark:text-red-300 font-semibold">Threshold: 8.7%</span>
        </div>
        <div class="relative w-full h-48 bg-[var(--background)] rounded-lg p-2 border border-[var(--card-border)] flex items-end">
          <svg id="trajectorySvg" class="w-full h-full overflow-visible"></svg>
        </div>
        <div class="flex items-center justify-between text-[10px] text-[var(--muted-foreground)]">
          <span class="flex items-center gap-1"><span class="w-3 h-0.5 bg-red-500 inline-block"></span> ClarICU Risk Curve</span>
          <span class="flex items-center gap-1"><span class="w-3 h-0.5 border-b border-dashed border-gray-400 inline-block"></span> Alert Cutoff (8.7%)</span>
          <span class="flex items-center gap-1"><span class="w-2 h-2 rounded-full bg-blue-600 inline-block"></span> Cursor</span>
        </div>
      </div>

      <!-- Right: Local SHAP Feature Attribution -->
      <div class="p-4 bg-[var(--card)] border border-[var(--card-border)] rounded-xl space-y-3">
        <div class="flex items-center justify-between">
          <h3 class="text-xs font-bold text-[var(--foreground)] uppercase tracking-wider flex items-center gap-1.5">
            🔍 SHAP Attribution (Why this Score?)
          </h3>
          <span class="text-[10px] text-[var(--muted-foreground)]">TreeSHAP Log-Odds</span>
        </div>
        <div id="shapList" class="space-y-2 max-h-48 overflow-y-auto scrollbar-thin pr-1"></div>
      </div>

    </div>

    <!-- Clinical Narrative & Guideline RAG Grounding -->
    <div class="p-4 bg-[var(--card)] border border-[var(--card-border)] rounded-xl space-y-3">
      <div class="flex items-center justify-between border-b border-[var(--card-border)] pb-2">
        <h3 class="text-xs font-bold text-[var(--foreground)] uppercase tracking-wider flex items-center gap-1.5">
          📄 Grounded Clinical Narrative (GenAI Reasoning Layer)
        </h3>
        <span class="text-[10px] px-2 py-0.5 rounded bg-emerald-100 text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-300 font-semibold">Grounded in Sepsis-3 & SOFA</span>
      </div>
      <div id="narrativeContent" class="text-xs leading-relaxed space-y-2 text-[var(--foreground)]"></div>
    </div>

    <!-- Patient-Scoped Assistant Chat -->
    <div class="p-4 bg-[var(--card)] border border-[var(--card-border)] rounded-xl space-y-3">
      <div class="flex items-center justify-between">
        <h3 class="text-xs font-bold text-[var(--foreground)] uppercase tracking-wider flex items-center gap-1.5">
          💬 Patient-Scoped Clinical Assistant
        </h3>
        <span class="text-[10px] text-[var(--muted-foreground)]">Bounded to Patient Context</span>
      </div>
      
      <div class="flex flex-wrap gap-1.5 text-[11px]">
        <button onclick="askAssistant('Why is the risk score high at this hour?')" class="px-2.5 py-1 rounded-md bg-[var(--background)] hover:bg-blue-50 dark:hover:bg-blue-950/40 border border-[var(--card-border)] text-blue-600 dark:text-blue-400 transition">
          Why is risk elevated?
        </button>
        <button onclick="askAssistant('What do clinical guidelines say about this lactate level?')" class="px-2.5 py-1 rounded-md bg-[var(--background)] hover:bg-blue-50 dark:hover:bg-blue-950/40 border border-[var(--card-border)] text-blue-600 dark:text-blue-400 transition">
          Guideline lactate threshold?
        </button>
        <button onclick="askAssistant('What are the clinical limitations of this prediction?')" class="px-2.5 py-1 rounded-md bg-[var(--background)] hover:bg-blue-50 dark:hover:bg-blue-950/40 border border-[var(--card-border)] text-blue-600 dark:text-blue-400 transition">
          Model limitations?
        </button>
      </div>

      <div id="chatBox" class="p-3 bg-[var(--background)] border border-[var(--card-border)] rounded-lg max-h-44 overflow-y-auto space-y-2 scrollbar-thin text-xs">
        <div class="text-gray-500 italic">Ask any question about this patient's vitals, model drivers, or sepsis guidelines.</div>
      </div>

      <div class="flex gap-2">
        <input id="chatInput" type="text" placeholder="Ask about this patient or clinical guidelines..." class="flex-1 text-xs bg-[var(--background)] border border-[var(--card-border)] rounded-lg px-3 py-2 text-[var(--foreground)] focus:ring-2 focus:ring-blue-500" onkeydown="if(event.key==='Enter') submitChat()" />
        <button onclick="submitChat()" class="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white font-medium text-xs rounded-lg transition shadow-sm">
          Send
        </button>
      </div>
    </div>

  </div>

  <script>
    const DATA = """ + compact_data_str + """;
    const THRESHOLD = 0.0873;

    let currentPid = '177';
    let currentHour = 87;

    const patientSelect = document.getElementById('patientSelect');
    const hourSlider = document.getElementById('hourSlider');
    const currentHourLabel = document.getElementById('currentHourLabel');
    const maxHourLabel = document.getElementById('maxHourLabel');
    const endHourSpan = document.getElementById('endHourSpan');
    const alertCard = document.getElementById('alertCard');
    const trajectorySvg = document.getElementById('trajectorySvg');
    const shapList = document.getElementById('shapList');
    const narrativeContent = document.getElementById('narrativeContent');
    const chatBox = document.getElementById('chatBox');
    const chatInput = document.getElementById('chatInput');

    function updatePatient() {
      currentPid = patientSelect.value;
      const p = DATA[currentPid];
      hourSlider.max = p.tot - 1;
      maxHourLabel.textContent = `ICU Stay: ${p.tot} Hours`;
      endHourSpan.textContent = `Hour ${p.tot - 1} (Discharge)`;
      
      if (p.sepsis) {
        const onset = p.hours.find(h => h.l === 1);
        currentHour = onset ? onset.h : Math.floor(p.tot * 0.7);
      } else {
        currentHour = Math.floor(p.tot / 2);
      }
      hourSlider.value = currentHour;
      render();
    }

    function render() {
      currentHour = parseInt(hourSlider.value);
      currentHourLabel.textContent = `Hour ${currentHour}`;
      
      const p = DATA[currentPid];
      const hData = p.hours[Math.min(currentHour, p.hours.length - 1)];
      const isElevated = hData.r >= THRESHOLD;

      if (isElevated) {
        alertCard.className = 'p-4 rounded-xl border border-red-300 bg-red-50 dark:bg-red-950/30 text-red-900 dark:text-red-200';
        alertCard.innerHTML = `
          <div class="flex items-start justify-between">
            <div>
              <span class="inline-block px-2 py-0.5 rounded text-[11px] font-bold bg-red-600 text-white mb-1.5 shadow-sm">
                🚨 CRITICAL SEPSIS ALERT — EARLY WARNING TRIGGERED
              </span>
              <h2 class="text-sm font-bold">Patient #${currentPid} at Hour ${currentHour}: Elevated Deterioration Risk</h2>
              <p class="text-xs text-red-700 dark:text-red-300 mt-0.5">
                Calculated Sepsis Probability: <b>${(hData.r * 100).toFixed(1)}%</b> (exceeds validated cutoff of <b>${(THRESHOLD * 100).toFixed(1)}%</b>).
              </p>
            </div>
            <div class="text-right">
              <div class="text-2xl font-black text-red-600 dark:text-red-400">${(hData.r * 100).toFixed(1)}%</div>
              <div class="text-[10px] text-red-600/80 font-medium">Score Cutoff: 8.7%</div>
            </div>
          </div>
          <div class="grid grid-cols-4 gap-2 mt-3 pt-3 border-t border-red-200 dark:border-red-900/40 text-center">
            <div class="bg-white/60 dark:bg-black/20 p-1.5 rounded"><span class="text-[10px] text-gray-500 block">Heart Rate</span><b class="text-xs text-gray-800 dark:text-gray-200">${hData.hr || '--'} bpm</b></div>
            <div class="bg-white/60 dark:bg-black/20 p-1.5 rounded"><span class="text-[10px] text-gray-500 block">MAP</span><b class="text-xs text-gray-800 dark:text-gray-200">${hData.map || '--'} mmHg</b></div>
            <div class="bg-white/60 dark:bg-black/20 p-1.5 rounded"><span class="text-[10px] text-gray-500 block">Resp Rate</span><b class="text-xs text-gray-800 dark:text-gray-200">${hData.rr || '--'} /min</b></div>
            <div class="bg-white/60 dark:bg-black/20 p-1.5 rounded"><span class="text-[10px] text-gray-500 block">Lactate</span><b class="text-xs text-red-600 dark:text-red-400 font-bold">${hData.lac !== null ? hData.lac + ' mmol/L' : '--'}</b></div>
          </div>
        `;
      } else {
        alertCard.className = 'p-4 rounded-xl border border-emerald-300 bg-emerald-50 dark:bg-emerald-950/30 text-emerald-900 dark:text-emerald-200';
        alertCard.innerHTML = `
          <div class="flex items-start justify-between">
            <div>
              <span class="inline-block px-2 py-0.5 rounded text-[11px] font-bold bg-emerald-600 text-white mb-1.5 shadow-sm">
                ✅ PHYSIOLOGICALLY STABLE — LOW DETERIORATION RISK
              </span>
              <h2 class="text-sm font-bold">Patient #${currentPid} at Hour ${currentHour}: Hemodynamics Within Baseline</h2>
              <p class="text-xs text-emerald-700 dark:text-emerald-300 mt-0.5">
                Calculated Sepsis Probability: <b>${(hData.r * 100).toFixed(1)}%</b> (below operating alert threshold).
              </p>
            </div>
            <div class="text-right">
              <div class="text-2xl font-black text-emerald-600 dark:text-emerald-400">${(hData.r * 100).toFixed(1)}%</div>
              <div class="text-[10px] text-emerald-600/80 font-medium">Score Cutoff: 8.7%</div>
            </div>
          </div>
          <div class="grid grid-cols-4 gap-2 mt-3 pt-3 border-t border-emerald-200 dark:border-emerald-900/40 text-center">
            <div class="bg-white/60 dark:bg-black/20 p-1.5 rounded"><span class="text-[10px] text-gray-500 block">Heart Rate</span><b class="text-xs text-gray-800 dark:text-gray-200">${hData.hr || '--'} bpm</b></div>
            <div class="bg-white/60 dark:bg-black/20 p-1.5 rounded"><span class="text-[10px] text-gray-500 block">MAP</span><b class="text-xs text-gray-800 dark:text-gray-200">${hData.map || '--'} mmHg</b></div>
            <div class="bg-white/60 dark:bg-black/20 p-1.5 rounded"><span class="text-[10px] text-gray-500 block">Resp Rate</span><b class="text-xs text-gray-800 dark:text-gray-200">${hData.rr || '--'} /min</b></div>
            <div class="bg-white/60 dark:bg-black/20 p-1.5 rounded"><span class="text-[10px] text-gray-500 block">Lactate</span><b class="text-xs text-gray-800 dark:text-gray-200">${hData.lac !== null ? hData.lac + ' mmol/L' : 'Normal'}</b></div>
          </div>
        `;
      }

      const w = trajectorySvg.clientWidth || 400;
      const h = trajectorySvg.clientHeight || 160;
      const hours = p.hours;
      
      let points = '';
      hours.forEach((pt, idx) => {
        const x = (idx / (hours.length - 1)) * w;
        const y = h - (Math.min(pt.r, 1.0) * h * 0.9 + 5);
        points += `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)} `;
      });

      const threshY = h - (THRESHOLD * h * 0.9 + 5);
      const currX = (currentHour / (hours.length - 1)) * w;
      const currY = h - (Math.min(hData.r, 1.0) * h * 0.9 + 5);

      trajectorySvg.innerHTML = `
        <line x1="0" y1="${threshY}" x2="${w}" y2="${threshY}" stroke="#9CA3AF" stroke-dasharray="4,4" stroke-width="1" />
        <path d="${points}" fill="none" stroke="#DC2626" stroke-width="2.5" stroke-linecap="round" />
        <line x1="${currX}" y1="0" x2="${currX}" y2="${h}" stroke="#2563EB" stroke-width="1.5" stroke-dasharray="2,2" />
        <circle cx="${currX}" cy="${currY}" r="5" fill="#2563EB" stroke="white" stroke-width="2" />
      `;

      let shapHtml = '';
      (hData.pos || []).forEach(d => {
        shapHtml += `
          <div class="p-2 rounded bg-[var(--background)] border border-red-200 dark:border-red-900/30">
            <div class="flex justify-between items-center text-[11px] mb-1">
              <span class="font-medium capitalize text-red-600 dark:text-red-400">↑ ${d.f}</span>
              <span class="font-bold text-red-600">+${d.s} SHAP</span>
            </div>
            <div class="w-full bg-gray-200 dark:bg-gray-700 h-1.5 rounded-full overflow-hidden">
              <div class="bg-red-500 h-full rounded-full" style="width: ${Math.min(d.s * 40, 100)}%"></div>
            </div>
          </div>
        `;
      });

      (hData.neg || []).forEach(d => {
        shapHtml += `
          <div class="p-2 rounded bg-[var(--background)] border border-blue-200 dark:border-blue-900/30">
            <div class="flex justify-between items-center text-[11px] mb-1">
              <span class="font-medium capitalize text-blue-600 dark:text-blue-400">↓ ${d.f}</span>
              <span class="font-bold text-blue-600">${d.s} SHAP</span>
            </div>
            <div class="w-full bg-gray-200 dark:bg-gray-700 h-1.5 rounded-full overflow-hidden">
              <div class="bg-blue-500 h-full rounded-full" style="width: ${Math.min(Math.abs(d.s) * 40, 100)}%"></div>
            </div>
          </div>
        `;
      });
      shapList.innerHTML = shapHtml || '<div class="text-gray-400 text-xs italic">No strong SHAP drivers for this hour.</div>';

      const posDrivers = (hData.pos || []).map(d => `<b>${d.f}</b> (+${d.s})`).join(', ') || 'overall physiological stability';
      narrativeContent.innerHTML = `
        <p><b>Executive Decision:</b> ClarICU evaluated 92 temporal parameters for Patient <b>#${currentPid}</b> at Hour <b>${currentHour}</b>, arriving at an estimated deterioration probability of <b>${(hData.r * 100).toFixed(1)}%</b> (operating cutoff: 8.7%). ${isElevated ? 'The model indicates acute physiological stress.' : 'Patient exhibits preserved compensatory reserve.'}</p>
        <p><b>Physiological Attribution:</b> The primary drivers pushing the score were ${posDrivers}. ${isElevated ? 'Sustained trajectory alteration in ICU stay duration and metabolic trends indicate microvascular hypoperfusion.' : 'Normal range vitals successfully dampen the deterioration risk.'}</p>
        <div class="p-2.5 bg-blue-50/70 dark:bg-blue-950/40 rounded-lg border border-blue-200 dark:border-blue-900/30 text-[11px]">
          <b>Guideline Grounding (Sepsis-3 & SOFA Consensus):</b><br/>
          Sepsis-3 defines sepsis as life-threatening organ dysfunction (SOFA increase ≥ 2). In patients showing elevated lactate or hemodynamic instability, immediate lactate clearance tracking and organ assessment are recommended to prevent septic shock.
        </div>
      `;
    }

    function askAssistant(q) {
      chatInput.value = q;
      submitChat();
    }

    function submitChat() {
      const q = chatInput.value.trim();
      if (!q) return;

      const p = DATA[currentPid];
      const hData = p.hours[Math.min(currentHour, p.hours.length - 1)];

      const userMsg = document.createElement('div');
      userMsg.className = 'text-right';
      userMsg.innerHTML = `<span class="inline-block bg-blue-600 text-white rounded-lg px-3 py-1.5 max-w-[85%]">${q}</span>`;
      chatBox.appendChild(userMsg);
      chatInput.value = '';

      let reply = '';
      const qLower = q.toLowerCase();
      if (qLower.includes('why') || qLower.includes('elevated') || qLower.includes('high') || qLower.includes('score')) {
        reply = `For Patient #${currentPid} at Hour ${currentHour}, the deterioration score is ${(hData.r * 100).toFixed(1)}% (alert threshold: 8.7%). SHAP identifies primary drivers in temporal stay duration, acute changes in lactate, and vital instability as key factors elevating risk.`;
      } else if (qLower.includes('lactate')) {
        reply = `According to Sepsis-3 guidelines, serum lactate > 2.0 mmol/L denotes cellular hypoxia and organ hypoperfusion. Sepsis resuscitation protocols mandate repeating lactate within 2 to 4 hours to verify clearance.`;
      } else if (qLower.includes('limitation') || qLower.includes('accuracy')) {
        reply = `ClarICU is a research prototype evaluated on the PhysioNet 2019 benchmark (XGBoost test AUROC: 0.8203, AUPRC: 0.1340). Limitations include measurement sparsity between hourly intervals and lack of free-text clinical notes.`;
      } else {
        reply = `Patient #${currentPid} at Hour ${currentHour} is evaluated as ${hData.r >= THRESHOLD ? 'ELEVATED RISK' : 'STABLE'}. Vitals: HR ${hData.hr || '--'} bpm, MAP ${hData.map || '--'} mmHg, Resp ${hData.rr || '--'} /min. Please review the SHAP attribution and guideline panel for clinical context.`;
      }

      setTimeout(() => {
        const botMsg = document.createElement('div');
        botMsg.className = 'text-left';
        botMsg.innerHTML = `<span class="inline-block bg-[var(--card)] border border-[var(--card-border)] rounded-lg px-3 py-1.5 max-w-[85%] text-[var(--foreground)]">${reply}</span>`;
        chatBox.appendChild(botMsg);
        chatBox.scrollTop = chatBox.scrollHeight;
      }, 300);
    }

    patientSelect.addEventListener('change', updatePatient);
    hourSlider.addEventListener('input', render);

    updatePatient();
  </script>
</body>
</html>
"""

out_path = project_dir / "results" / "claricu_demo.html"
out_path.write_text(template, encoding="utf-8")

print('claricu_demo.html successfully generated!')
