let APP_DATA = null;
let LIVE_API = false;
let SHOW_ALL_10 = true;

const CHARTS = {};
Chart.defaults.color = '#cbd5e1';
Chart.defaults.borderColor = 'rgba(148, 163, 184, 0.14)';
Chart.defaults.font.family = "'Inter', system-ui, sans-serif";

const PALETTE = [
  '#94a3b8', '#60a5fa', '#2563eb', '#f472b6', '#c084fc',
  '#fb923c', '#10b981', '#06b6d4', '#f59e0b', '#eab308'
];

async function initApp() {
  const modeBadge = document.getElementById('modeBadge');
  try {
    const h = await fetch('/api/health');
    if (h.ok) {
      LIVE_API = true;
      modeBadge.textContent = 'Live Python ML API';
      modeBadge.className = 'badge badge-success';
    }
  } catch (_) {
    LIVE_API = false;
  }

  if (!LIVE_API) {
    modeBadge.textContent = 'Static Edge Mode (Deploy Ready)';
    modeBadge.className = 'badge badge-info';
  }

  const res = await fetch(LIVE_API ? '/api/data' : 'data.json');
  APP_DATA = await res.json();

  renderEDA();
  renderModelsSection();
  initThresholdSection();
  initCostSection();
  initErrorSection();
  initPredictor();
}

function getActiveModels() {
  return SHOW_ALL_10
    ? APP_DATA.models
    : APP_DATA.models.filter(m => m.group === 'Core 8');
}

function renderEDA() {
  const age = APP_DATA.eda.by_age_group;
  CHARTS.age = new Chart(document.getElementById('ageChart'), {
    type: 'bar',
    data: {
      labels: age.map(a => a.group + ' thn'),
      datasets: [{
        label: 'Tingkat Stroke (%)',
        data: age.map(a => a.rate_pct),
        backgroundColor: '#ef4444cc',
        borderRadius: 6
      }]
    },
    options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } }
  });

  const smk = APP_DATA.eda.by_smoking;
  CHARTS.smoking = new Chart(document.getElementById('smokingChart'), {
    type: 'bar',
    data: {
      labels: smk.map(s => s.category),
      datasets: [{
        label: 'Tingkat Stroke (%)',
        data: smk.map(s => s.rate_pct),
        backgroundColor: '#3b82f6cc',
        borderRadius: 6
      }]
    },
    options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } }
  });

  const corr = APP_DATA.eda.stroke_correlations;
  const corrKeys = Object.keys(corr);
  CHARTS.corr = new Chart(document.getElementById('corrChart'), {
    type: 'bar',
    data: {
      labels: corrKeys,
      datasets: [{
        label: 'Korelasi Pearson',
        data: corrKeys.map(k => corr[k]),
        backgroundColor: '#10b981cc',
        borderRadius: 6
      }]
    },
    options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { beginAtZero: true } } }
  });
}

function renderModelsSection() {
  const list = getActiveModels();
  const tbody = document.querySelector('#modelsTable tbody');
  tbody.innerHTML = list.map(m => {
    const hl = m.model === 'LR - SMOTENC' ? 'row-highlight' : '';
    return `<tr class="${hl}">
      <td>${m.model}</td>
      <td><span class="badge ${m.group === 'Core 8' ? 'badge-info' : 'badge-warn'}">${m.group}</span></td>
      <td>${m.accuracy.toFixed(4)}</td>
      <td>${m.precision.toFixed(4)}</td>
      <td><strong>${m.recall.toFixed(4)}</strong></td>
      <td><strong>${m.f1.toFixed(4)}</strong></td>
      <td>${m.roc_auc.toFixed(4)}</td>
      <td>${m.tp}</td>
      <td>${m.fn}</td>
      <td>${m.fp}</td>
      <td>${m.tn}</td>
    </tr>`;
  }).join('');

  if (CHARTS.metricsBar) CHARTS.metricsBar.destroy();
  CHARTS.metricsBar = new Chart(document.getElementById('metricsBarChart'), {
    type: 'bar',
    data: {
      labels: list.map(m => m.model),
      datasets: [
        { label: 'Recall', data: list.map(m => m.recall), backgroundColor: '#10b981cc' },
        { label: 'F1-Score', data: list.map(m => m.f1), backgroundColor: '#f59e0bcc' },
        { label: 'ROC-AUC', data: list.map(m => m.roc_auc), backgroundColor: '#3b82f6cc' }
      ]
    },
    options: { scales: { y: { min: 0, max: 1 } } }
  });

  if (CHARTS.roc) CHARTS.roc.destroy();
  const datasets = list.map((m, idx) => {
    const rc = APP_DATA.roc_curves[m.model];
    return {
      label: `${m.model} (${m.roc_auc.toFixed(3)})`,
      data: rc.fpr.map((x, i) => ({ x, y: rc.tpr[i] })),
      borderColor: PALETTE[idx % PALETTE.length],
      borderWidth: m.model === 'LR - SMOTENC' || m.model === 'LR - SMOTE' ? 2.6 : 1.5,
      pointRadius: 0,
      fill: false,
      tension: 0.1
    };
  });
  datasets.push({
    label: 'Random (0.500)',
    data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
    borderColor: '#64748b',
    borderDash: [6, 6],
    borderWidth: 1.2,
    pointRadius: 0
  });

  CHARTS.roc = new Chart(document.getElementById('rocChart'), {
    type: 'scatter',
    data: { datasets },
    options: {
      showLine: true,
      scales: {
        x: { min: 0, max: 1, title: { display: true, text: 'False Positive Rate' } },
        y: { min: 0, max: 1, title: { display: true, text: 'True Positive Rate (Recall)' } }
      },
      plugins: { legend: { labels: { boxWidth: 12, font: { size: 11 } } } }
    }
  });
}

document.getElementById('btnAll10').addEventListener('click', () => {
  SHOW_ALL_10 = true;
  document.getElementById('btnAll10').classList.add('active');
  document.getElementById('btnCore8').classList.remove('active');
  renderModelsSection();
  renderCost(Number(document.getElementById('costSlider').value));
});
document.getElementById('btnCore8').addEventListener('click', () => {
  SHOW_ALL_10 = false;
  document.getElementById('btnCore8').classList.add('active');
  document.getElementById('btnAll10').classList.remove('active');
  renderModelsSection();
  renderCost(Number(document.getElementById('costSlider').value));
});

function initThresholdSection() {
  const sel = document.getElementById('thrModelSelect');
  sel.innerHTML = APP_DATA.models.map(m =>
    `<option value="${m.model}" ${m.model === 'LR - SMOTENC' ? 'selected' : ''}>${m.model}</option>`
  ).join('');

  const update = () => renderThreshold(sel.value, Number(document.getElementById('thrSlider').value));
  sel.addEventListener('change', update);
  document.getElementById('thrSlider').addEventListener('input', update);
  update();
}

function renderThreshold(modelName, thrVal) {
  document.getElementById('thrValLabel').textContent = thrVal.toFixed(2);
  document.getElementById('cmTitle').textContent = `Confusion Matrix — ${modelName} (Threshold ${thrVal.toFixed(2)})`;

  const curve = APP_DATA.threshold_curves[modelName];
  const point = curve.reduce((best, cur) =>
    Math.abs(cur.threshold - thrVal) < Math.abs(best.threshold - thrVal) ? cur : best
  );

  document.getElementById('cmTN').textContent = point.tn;
  document.getElementById('cmFP').textContent = point.fp;
  document.getElementById('cmFN').textContent = point.fn;
  document.getElementById('cmTP').textContent = point.tp;
  document.getElementById('liveRecall').textContent = point.recall.toFixed(4);
  document.getElementById('livePrecision').textContent = point.precision.toFixed(4);
  document.getElementById('liveF1').textContent = point.f1.toFixed(4);
  document.getElementById('liveAcc').textContent = point.accuracy.toFixed(4);

  if (CHARTS.thr) CHARTS.thr.destroy();
  CHARTS.thr = new Chart(document.getElementById('thrChart'), {
    type: 'line',
    data: {
      labels: curve.map(c => c.threshold.toFixed(2)),
      datasets: [
        { label: 'Recall', data: curve.map(c => c.recall), borderColor: '#10b981', tension: 0.2 },
        { label: 'Precision', data: curve.map(c => c.precision), borderColor: '#3b82f6', tension: 0.2 },
        { label: 'F1-Score', data: curve.map(c => c.f1), borderColor: '#f59e0b', tension: 0.2 }
      ]
    },
    options: { scales: { y: { min: 0, max: 1 } } }
  });
}

function initCostSection() {
  const slider = document.getElementById('costSlider');
  document.querySelectorAll('.btn-preset').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.btn-preset').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      slider.value = btn.dataset.ratio;
      renderCost(Number(btn.dataset.ratio));
    });
  });
  slider.addEventListener('input', () => {
    document.querySelectorAll('.btn-preset').forEach(b => b.classList.remove('active'));
    renderCost(Number(slider.value));
  });
  renderCost(10);
}

function renderCost(ratio) {
  document.getElementById('costRatioLabel').textContent = `${ratio} : 1`;
  const rows = getActiveModels().map(m => ({
    model: m.model,
    fn: m.fn,
    fp: m.fp,
    cost_fn: m.fn * ratio,
    cost_fp: m.fp,
    total: m.fn * ratio + m.fp
  })).sort((a, b) => a.total - b.total);

  const best = rows[0];
  document.getElementById('costWinnerBanner').innerHTML =
    `Pada rasio biaya <strong>FN : FP = ${ratio} : 1</strong>, model dengan total biaya risiko terendah adalah ` +
    `<strong>${best.model}</strong> (<strong>${best.total}</strong> unit biaya relatif | FN = ${best.fn}, FP = ${best.fp}).`;

  document.querySelector('#costTable tbody').innerHTML = rows.map((r, i) => `
    <tr class="${i === 0 ? 'row-highlight' : ''}">
      <td>${r.model}</td><td>${r.fn}</td><td>${r.fp}</td>
      <td>${r.cost_fn}</td><td>${r.cost_fp}</td><td><strong>${r.total}</strong></td>
    </tr>
  `).join('');

  if (CHARTS.cost) CHARTS.cost.destroy();
  CHARTS.cost = new Chart(document.getElementById('costChart'), {
    type: 'bar',
    data: {
      labels: rows.map(r => r.model),
      datasets: [{
        label: `Total Biaya (FN:FP = ${ratio}:1)`,
        data: rows.map(r => r.total),
        backgroundColor: rows.map((_, i) => i === 0 ? '#10b981cc' : '#3b82f6aa'),
        borderRadius: 6
      }]
    },
    options: { indexAxis: 'y', plugins: { legend: { display: false } } }
  });
}

function initErrorSection() {
  const mSel = document.getElementById('errModelSelect');
  const tSel = document.getElementById('errTypeSelect');
  const update = () => {
    const cases = APP_DATA.error_cases[mSel.value] || [];
    const filtered = tSel.value === 'ALL' ? cases : cases.filter(c => c.error_type === tSel.value);
    document.getElementById('errCountBadge').textContent = `${filtered.length} Kasus Ditampilkan`;
    document.querySelector('#errorTable tbody').innerHTML = filtered.map(c => {
      const hl = c.test_index === 94 || c.test_index === 133 ? 'row-highlight' : '';
      return `<tr class="${hl}">
        <td><strong>#${c.test_index}</strong></td>
        <td>${c.patient_id}</td>
        <td><span class="badge ${c.error_type === 'FN' ? 'badge-danger' : 'badge-warn'}">${c.error_type}</span></td>
        <td><code>${c.prob_stroke.toFixed(4)}</code></td>
        <td>${c.gender}</td>
        <td>${c.age}</td>
        <td>${c.hypertension}</td>
        <td>${c.heart_disease}</td>
        <td>${c.avg_glucose_level}</td>
        <td>${c.bmi === null ? '<em>NaN</em>' : c.bmi}</td>
        <td>${c.smoking_status}</td>
      </tr>`;
    }).join('');
  };
  mSel.addEventListener('change', update);
  tSel.addEventListener('change', update);
  update();
}

function predictClientSideLRSmotenc(payload) {
  const w = APP_DATA.lr_smotenc_weights;
  const numVals = w.num_features.map((f, i) => {
    const raw = payload[f];
    const v = (raw === null || raw === '' || Number.isNaN(Number(raw))) ? w.num_medians[i] : Number(raw);
    return (v - w.num_means[i]) / w.num_scales[i];
  });
  const catVals = w.cat_features.map((f, i) => {
    const val = String(payload[f] || w.cat_modes[i]);
    const idx = w.cat_categories[i].indexOf(val);
    return idx >= 0 ? idx : -1;
  });
  const vec = [...numVals, ...catVals];
  let z = w.intercept;
  for (let i = 0; i < vec.length; i++) z += vec[i] * w.coef[i];
  return 1 / (1 + Math.exp(-z));
}

function initPredictor() {
  const ageInput = document.getElementById('pAge');
  const thrInput = document.getElementById('pThr');
  ageInput.addEventListener('input', () => document.getElementById('pAgeVal').textContent = ageInput.value);
  thrInput.addEventListener('input', () => document.getElementById('pThrVal').textContent = Number(thrInput.value).toFixed(2));

  document.getElementById('predictForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const payload = {
      model: document.getElementById('pModel').value,
      gender: document.getElementById('pGender').value,
      age: Number(document.getElementById('pAge').value),
      hypertension: Number(document.getElementById('pHyp').value),
      heart_disease: Number(document.getElementById('pHeart').value),
      ever_married: document.getElementById('pMarried').value,
      work_type: document.getElementById('pWork').value,
      Residence_type: document.getElementById('pRes').value,
      avg_glucose_level: Number(document.getElementById('pGlucose').value),
      bmi: Number(document.getElementById('pBmi').value),
      smoking_status: document.getElementById('pSmoke').value,
      threshold: Number(document.getElementById('pThr').value)
    };

    let prob = 0;
    let engine = 'Static Edge Inference (Exact LR - SMOTENC Weights)';
    if (LIVE_API) {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const out = await resp.json();
      prob = out.probability;
      engine = `${out.engine} (${out.model})`;
    } else {
      prob = predictClientSideLRSmotenc(payload);
    }

    const pred = prob >= payload.threshold ? 1 : 0;
    document.getElementById('resProb').textContent = (prob * 100).toFixed(2) + '%';
    document.getElementById('resBar').style.width = Math.min(Math.max(prob * 100, 2), 100) + '%';
    const statusEl = document.getElementById('resStatus');
    const msgEl = document.getElementById('resMessage');
    if (pred === 1) {
      statusEl.textContent = '⚠️ BERISIKO TINGGI STROKE (Prediksi = 1)';
      statusEl.style.background = 'rgba(239,68,68,0.22)';
      statusEl.style.color = '#fca5a5';
      msgEl.textContent = `Probabilitas (${(prob * 100).toFixed(2)}%) melebihi ambang threshold (${(payload.threshold * 100).toFixed(0)}%). Pasien disarankan segera menjalani pemeriksaan klinis lanjutan oleh dokter.`;
    } else {
      statusEl.textContent = '✅ RISIKO RENDAH (Prediksi = 0)';
      statusEl.style.background = 'rgba(16,185,129,0.2)';
      statusEl.style.color = '#6ee7b7';
      msgEl.textContent = `Probabilitas (${(prob * 100).toFixed(2)}%) berada di bawah ambang threshold (${(payload.threshold * 100).toFixed(0)}%). Tetap jaga gaya hidup sehat dan pemeriksaan kesehatan berkala.`;
    }
    document.getElementById('resEngine').textContent = `Engine: ${engine}`;
  });
}

initApp();
