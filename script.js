let chartInstance = null;
let importanceChartInstance = null;

function xgboostForecast(data, config) {
  const { horizon, seasonality, lr, maxDepth, nEst, lagWindow } = config;
  const n = data.length;

  function buildFeatures(series, idx) {
    const feats = [];
    // Lag Features
    for (let l = 1; l <= lagWindow; l++) {
      feats.push(idx - l >= 0 ? series[idx - l] : series[0]);
    }
    // Rolling Statistics
    const rolls = [7, 14, Math.min(30, Math.floor(n/2))];
    for (const w of rolls) {
      let sum = 0, cnt = 0;
      for (let k = Math.max(0, idx-w); k < idx; k++) { sum += series[k]; cnt++; }
      feats.push(cnt ? sum/cnt : series[idx > 0 ? idx-1 : 0]);
    }
    // Seasonal Components
    feats.push(Math.sin(2 * Math.PI * (idx % seasonality) / seasonality));
    feats.push(Math.cos(2 * Math.PI * (idx % seasonality) / seasonality));
    // Trend Feature
    feats.push(idx / n);
    // Difference Feature
    if (idx > 1) feats.push(series[idx-1] - series[idx-2]);
    else feats.push(0);
    return feats;
  }

  const trainX = [], trainY = [];
  for (let i = lagWindow; i < n; i++) {
    trainX.push(buildFeatures(data, i));
    trainY.push(data[i]);
  }

  const mean = trainY.reduce((a,b)=>a+b,0)/trainY.length;
  let preds = new Array(trainY.length).fill(mean);
  const trees = [];
  const numTrees = Math.min(nEst, 300); // capped for browser performance

  for (let t = 0; t < numTrees; t++) {
    const residuals = trainY.map((y, i) => y - preds[i]);
    const numFeatures = trainX[0].length;
    let bestFeat = 0, bestSplit = 0, bestGain = -Infinity;
    let bestLeft = 0, bestRight = 0;
    
    // Feature Subsampling
    const featSubset = [];
    const nFeatSample = Math.max(3, Math.floor(numFeatures * 0.7));
    const allFeats = Array.from({length: numFeatures}, (_,i)=>i);
    for (let f = 0; f < nFeatSample; f++) {
      const idx = Math.floor(Math.random() * allFeats.length);
      featSubset.push(allFeats.splice(idx,1)[0]);
    }

    for (const fi of featSubset) {
      const vals = trainX.map(x => x[fi]);
      const sorted = [...new Set(vals)].sort((a,b)=>a-b);
      const splits = sorted.slice(0, Math.min(maxDepth * 4, sorted.length-1))
        .map((v,i) => (v + (sorted[i+1] ?? v)) / 2);
      for (const sp of splits) {
        const leftR = [], rightR = [];
        vals.forEach((v,i) => { v <= sp ? leftR.push(residuals[i]) : rightR.push(residuals[i]); });
        if (!leftR.length || !rightR.length) continue;
        const lMean = leftR.reduce((a,b)=>a+b,0)/leftR.length;
        const rMean = rightR.reduce((a,b)=>a+b,0)/rightR.length;
        const gain = leftR.reduce((s,r)=>s-(r-lMean)**2,0) + rightR.reduce((s,r)=>s-(r-rMean)**2,0);
        if (gain > bestGain) {
          bestGain = gain; bestFeat = fi; bestSplit = sp;
          bestLeft = lMean; bestRight = rMean;
        }
      }
    }
    trees.push({ feat: bestFeat, split: bestSplit, left: bestLeft * lr, right: bestRight * lr });
    preds = preds.map((p, i) => p + (trainX[i][bestFeat] <= bestSplit ? bestLeft * lr : bestRight * lr));
  }

  const importance = new Array(trainX[0].length).fill(0);
  for (const t of trees) importance[t.feat]++;
  const totalImp = importance.reduce((a,b)=>a+b,1);
  const normImportance = importance.map(v => v/totalImp);

  function predict(features) {
    let pred = mean;
    for (const tree of trees) {
      pred += features[tree.feat] <= tree.split ? tree.left : tree.right;
    }
    return Math.max(0, pred);
  }

  const fittedPreds = trainX.map(x => predict(x));
  const extSeries = [...data];
  const forecasts = [];
  for (let h = 0; h < horizon; h++) {
    const idx = extSeries.length;
    const feats = buildFeatures(extSeries, idx);
    const pred = predict(feats);
    forecasts.push(pred);
    extSeries.push(pred);
  }

  return { forecasts, fittedPreds, trainY, normImportance };
}

function holtWinters(data, horizon, season, damping) {
  const m = season;
  const n = data.length;
  if (n < 2*m) {
    const alpha = 0.3;
    let s = data[0];
    for (const v of data) s = alpha*v + (1-alpha)*s;
    return Array.from({length: horizon}, (_,i) => s * (1 + 0.01*i));
  }
  let l = data.slice(0, m).reduce((a,b)=>a+b,0)/m;
  let b = (data.slice(m,2*m).reduce((a,b)=>a+b,0)/m - l) / m;
  let s = data.slice(0, m).map(v => v/l);
  const alpha = 0.3, beta = 0.1, gamma = 0.2;
  const d = 0.95;
  for (let i = 0; i < n; i++) {
    const si = s[i % m];
    const lPrev = l, bPrev = b;
    l = alpha * (data[i] / si) + (1-alpha) * (lPrev + bPrev);
    b = beta * (l - lPrev) + (1-beta) * bPrev * d;
    s[i % m] = gamma * (data[i] / l) + (1-gamma) * si;
  }
  const result = [];
  for (let h = 1; h <= horizon; h++) {
    const sIdx = (n + h - 1) % m;
    let bDamp = b;
    for (let k = 1; k < h; k++) bDamp *= d;
    result.push(Math.max(0, (l + bDamp) * s[sIdx]));
  }
  return result;
}

function linearTrend(data, horizon) {
  const n = data.length;
  const xMean = (n-1)/2;
  const yMean = data.reduce((a,b)=>a+b,0)/n;
  let num = 0, den = 0;
  data.forEach((y,x) => { num += (x-xMean)*(y-yMean); den += (x-xMean)**2; });
  const slope = num/den;
  const intercept = yMean - slope*xMean;
  return Array.from({length: horizon}, (_,i) => Math.max(0, intercept + slope*(n+i)));
}

function calcMetrics(actual, predicted) {
  const n = actual.length;
  let mape = 0, sse = 0, sst = 0;
  const mean = actual.reduce((a,b)=>a+b,0)/n;
  for (let i = 0; i < n; i++) {
    if (actual[i] !== 0) mape += Math.abs((actual[i]-predicted[i])/actual[i]);
    sse += (actual[i]-predicted[i])**2;
    sst += (actual[i]-mean)**2;
  }
  const rmse = Math.sqrt(sse/n);
  const r2 = 1 - sse/sst;
  return { mape: (mape/n)*100, rmse, r2 };
}

async function runForecast() {
  const raw = document.getElementById('histData').value.trim();
  const data = raw.split(',').map(v => parseFloat(v.trim())).filter(v => !isNaN(v));
  if (data.length < 10) {
    alert('Please provide at least 10 historical data points.');
    return;
  }

  const config = {
    horizon: parseInt(document.getElementById('horizon').value),
    seasonality: parseInt(document.getElementById('seasonality').value),
    lr: parseFloat(document.getElementById('lr').value),
    maxDepth: parseInt(document.getElementById('maxDepth').value),
    nEst: parseInt(document.getElementById('nEst').value),
    // Aligned with notebook (day_1 to day_4)
    lagWindow: 4, 
    xgbWeight: parseFloat(document.getElementById('xgbWeight').value)
  };

  const loader = document.getElementById('loader');
  const loadMsg = document.getElementById('loadingMsg');
  loader.classList.add('active');
  
  await new Promise(r => setTimeout(r, 600));

  const xgbResult = xgboostForecast(data, config);
  const hwForecast = holtWinters(data, config.horizon, config.seasonality, 0.95);
  const ltForecast = linearTrend(data, config.horizon);

  const w1 = config.xgbWeight;
  const w2 = (1 - w1) / 2;
  const ensembleForecast = xgbResult.forecasts.map((v, i) =>
    v * w1 + hwForecast[i] * w2 + ltForecast[i] * w2
  );

  const metrics = calcMetrics(xgbResult.trainY, xgbResult.fittedPreds);

  loader.classList.remove('active');
  document.getElementById('results').classList.add('visible');

  // Metrics Update
  document.getElementById('mape-val').textContent = metrics.mape.toFixed(2) + '%';
  document.getElementById('mape-bar').style.width = Math.min(100, (5/metrics.mape)*100) + '%';
  document.getElementById('rmse-val').textContent = metrics.rmse.toFixed(1);
  document.getElementById('r2-val').textContent = metrics.r2.toFixed(4);

  // Main Chart
  const labels = [...data.map((_,i) => `T-${data.length-i}`), ...Array.from({length: config.horizon}, (_,i) => `F+${i+1}`)];
  if (chartInstance) chartInstance.destroy();
  const ctx = document.getElementById('forecastChart').getContext('2d');
  chartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: 'Historical', data: [...data, ...new Array(config.horizon).fill(null)], borderColor: '#8b4513', fill: true, tension: 0.3 },
        { label: 'Ensemble Forecast', data: [...new Array(data.length).fill(null), ...ensembleForecast], borderColor: '#2d5a27', borderWidth: 3, pointRadius: 4, tension: 0.3 }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: 'bottom' } },
      scales: { x: { grid: { display: false } }, y: { beginAtZero: false } }
    }
  });

  // Table
  const tbody = document.getElementById('tableBody');
  tbody.innerHTML = '';
  ensembleForecast.forEach((val, i) => {
    const prevVal = i === 0 ? data[data.length-1] : ensembleForecast[i-1];
    const pct = ((val - prevVal) / prevVal * 100).toFixed(1);
    const signal = val > (data.reduce((a,b)=>a+b,0)/data.length) * 1.1 ? 'HIGH' : 'NORMAL';
    const tagClass = signal === 'HIGH' ? 'tag-green' : 'tag-brown';
    tbody.innerHTML += `<tr><td>+${i+1}</td><td>${val.toFixed(1)}</td><td>${pct}%</td><td><span class="tag ${tagClass}">${signal}</span></td></tr>`;
  });

  // Importance Chart
  const featNames = ['Lag 1', 'Lag 2', 'Lag 3', 'Lag 4', 'Roll-7', 'Roll-14', 'Roll-30', 'Sin', 'Cos', 'Trend', 'Diff'];
  const imp = xgbResult.normImportance;
  const sorted = imp.map((v,i)=>({v,n:featNames[i]??`F${i}`})).sort((a,b)=>b.v-a.v).slice(0,8);

  if (importanceChartInstance) importanceChartInstance.destroy();
  const ctx2 = document.getElementById('importanceChart').getContext('2d');
  importanceChartInstance = new Chart(ctx2, {
    type: 'bar',
    data: {
      labels: sorted.map(s=>s.n),
      datasets: [{ data: sorted.map(s=>s.v*100), backgroundColor: '#8b4513' }]
    },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
  });
}

function loadDemo() {
  const demo = [];
  for (let i = 0; i < 30; i++) {
    const val = 150 + i * 3 + Math.sin(i * 0.5) * 20 + (Math.random()-0.5)*10;
    demo.push(Math.round(val));
  }
  document.getElementById('histData').value = demo.join(',');
}
loadDemo();
