const SECURITY_HEADERS = {
  'X-Content-Type-Options': 'nosniff',
  'X-Frame-Options': 'DENY',
  'Referrer-Policy': 'strict-origin-when-cross-origin',
  'Content-Security-Policy': "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
};

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      ...SECURITY_HEADERS
    }
  });
}

function clampNum(val, min, max, fallback) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

function computeShardMetrics(input) {
  const paramsB = clampNum(input.paramsB, 0.5, 1000, 8);
  const bytesPerParam = clampNum(input.bytesPerParam, 0.25, 4, 0.5);
  const shards = Math.round(clampNum(input.shards, 1, 128, 4));
  const memBwGBs = clampNum(input.memBwGBs, 5, 5000, 100);
  const netBwGbps = clampNum(input.netBwGbps, 0.1, 800, 10);
  const netRttMs = clampNum(input.netRttMs, 0.01, 500, 1.5);
  const contextLen = Math.round(clampNum(input.contextLen, 128, 262144, 4096));
  const batchSize = Math.round(clampNum(input.batchSize, 1, 256, 1));
  const layers = Math.round(clampNum(input.layers, 8, 160, 32));
  const mode = input.mode === 'pipeline' ? 'pipeline' : 'tensor';

  const totalWeightsGB = paramsB * bytesPerParam;
  const hiddenDim = Math.round(Math.sqrt((paramsB * 1e9) / (12 * layers)));
  const kvCacheTotalGB = (2 * layers * hiddenDim * contextLen * batchSize * 2) / 1e9;
  const perShardWeightsGB = totalWeightsGB / shards;
  const perShardKvGB = kvCacheTotalGB / shards;
  const perShardTotalGB = perShardWeightsGB + perShardKvGB + 0.35;

  const effectiveMemUtil = 0.78;
  const decodeReadGB = perShardWeightsGB + (perShardKvGB * 0.5);
  const memLatencyMs = (decodeReadGB / (memBwGBs * effectiveMemUtil)) * 1000;

  const activationBytes = hiddenDim * batchSize * 2;
  const netBwGBs = (netBwGbps / 8) * 0.85;
  let commLatencyMs = 0;
  if (shards > 1) {
    if (mode === 'tensor') {
      const allReduceOps = layers * 2;
      const ringFactor = 2 * ((shards - 1) / shards);
      const transferMs = ((activationBytes * ringFactor) / (netBwGBs * 1e9)) * 1000;
      commLatencyMs = allReduceOps * (netRttMs * 0.5 + transferMs);
    } else {
      const hops = shards - 1;
      const transferMs = (activationBytes / (netBwGBs * 1e9)) * 1000;
      commLatencyMs = hops * (netRttMs * 0.5 + transferMs);
    }
  }

  const totalTokenLatencyMs = memLatencyMs + commLatencyMs;
  const tokensPerSecPerStream = totalTokenLatencyMs > 0 ? 1000 / totalTokenLatencyMs : 0;
  const aggregateTokensPerSec = tokensPerSecPerStream * batchSize;
  const ttftMs = (memLatencyMs * Math.max(1, Math.log2(contextLen / 64))) + (commLatencyMs * 1.4);

  let bottleneck = 'Balanced';
  if (shards === 1 || memLatencyMs > commLatencyMs * 1.5) {
    bottleneck = 'Memory-Bound';
  } else if (commLatencyMs > memLatencyMs * 1.5) {
    bottleneck = 'Network-Bound';
  }

  const curveCounts = [1, 2, 4, 8, 16];
  const scalingCurve = curveCounts.map((s) => {
    const pWeights = totalWeightsGB / s;
    const pKv = kvCacheTotalGB / s;
    const mMs = ((pWeights + pKv * 0.5) / (memBwGBs * effectiveMemUtil)) * 1000;
    let cMs = 0;
    if (s > 1) {
      if (mode === 'tensor') {
        const ringF = 2 * ((s - 1) / s);
        const tMs = ((activationBytes * ringF) / (netBwGBs * 1e9)) * 1000;
        cMs = (layers * 2) * (netRttMs * 0.5 + tMs);
      } else {
        const tMs = (activationBytes / (netBwGBs * 1e9)) * 1000;
        cMs = (s - 1) * (netRttMs * 0.5 + tMs);
      }
    }
    const tot = mMs + cMs;
    return {
      shards: s,
      perShardGB: Number((pWeights + pKv + 0.35).toFixed(2)),
      latencyMs: Number(tot.toFixed(2)),
      tps: Number(((1000 / tot) * batchSize).toFixed(1))
    };
  });

  return {
    inputs: {
      paramsB, bytesPerParam, shards, memBwGBs, netBwGbps, netRttMs, contextLen, batchSize, layers, mode
    },
    memory: {
      totalWeightsGB: Number(totalWeightsGB.toFixed(2)),
      kvCacheTotalGB: Number(kvCacheTotalGB.toFixed(2)),
      perShardTotalGB: Number(perShardTotalGB.toFixed(2))
    },
    latency: {
      memLatencyMs: Number(memLatencyMs.toFixed(2)),
      commLatencyMs: Number(commLatencyMs.toFixed(2)),
      totalTokenLatencyMs: Number(totalTokenLatencyMs.toFixed(2)),
      ttftMs: Number(ttftMs.toFixed(1))
    },
    throughput: {
      tokensPerSecPerStream: Number(tokensPerSecPerStream.toFixed(2)),
      aggregateTokensPerSec: Number(aggregateTokensPerSec.toFixed(2))
    },
    bottleneck,
    scalingCurve
  };
}

const HTML_PAGE = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ShardCalc — Edge & Distributed LLM Capacity Calculator</title>
  <style>
    :root {
      --bg: #0b0f17;
      --surface: #131a26;
      --surface-2: #1b2434;
      --border: #273349;
      --text: #e6edf7;
      --muted: #93a4bd;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --ok: #34d399;
      --warn: #fbbf24;
      --bad: #f87171;
    }
    @media (prefers-color-scheme: light) {
      :root:not([data-theme="dark"]) {
        --bg: #f4f7fb;
        --surface: #ffffff;
        --surface-2: #eef2f8;
        --border: #d5deeb;
        --text: #0f172a;
        --muted: #475569;
        --accent: #0284c7;
        --accent-2: #4f46e5;
        --ok: #059669;
        --warn: #d97706;
        --bad: #dc2626;
      }
    }
    [data-theme="light"] {
      --bg: #f4f7fb;
      --surface: #ffffff;
      --surface-2: #eef2f8;
      --border: #d5deeb;
      --text: #0f172a;
      --muted: #475569;
      --accent: #0284c7;
      --accent-2: #4f46e5;
      --ok: #059669;
      --warn: #d97706;
      --bad: #dc2626;
    }
    *, *::before, *::after { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      max-width: 100%;
      overflow-x: hidden;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
    }
    .wrap {
      width: 100%;
      max-width: 1040px;
      margin: 0 auto;
      padding: 16px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 18px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 1.35rem; letter-spacing: -0.02em; }
    .sub { margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }
    .btn-row { display: flex; flex-wrap: wrap; gap: 8px; }
    button {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
    }
    button.primary {
      background: var(--accent);
      color: #fff;
      border-color: transparent;
    }
    button:hover { opacity: 0.92; }
    .grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 16px;
    }
    @media (min-width: 820px) {
      .grid { grid-template-columns: 360px 1fr; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      min-width: 0;
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 1rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .form-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .field { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
    .field.full { grid-column: 1 / -1; }
    label { font-size: 0.78rem; color: var(--muted); font-weight: 600; }
    input, select {
      width: 100%;
      min-width: 0;
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 0.9rem;
    }
    .kpis {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 10px;
      margin-bottom: 14px;
    }
    @media (min-width: 560px) {
      .kpis { grid-template-columns: repeat(4, 1fr); }
    }
    .kpi {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      min-width: 0;
    }
    .kpi .k-label { font-size: 0.74rem; color: var(--muted); }
    .kpi .k-val { font-size: 1.2rem; font-weight: 700; margin-top: 2px; word-break: break-word; }
    .badge {
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
      background: var(--surface-2);
      border: 1px solid var(--border);
    }
    .badge.ok { color: var(--ok); border-color: var(--ok); }
    .badge.warn { color: var(--warn); border-color: var(--warn); }
    .badge.bad { color: var(--bad); border-color: var(--bad); }
    .bar-wrap {
      height: 14px;
      border-radius: 999px;
      background: var(--surface-2);
      overflow: hidden;
      display: flex;
      margin: 8px 0 6px;
    }
    .bar-mem { background: var(--accent); height: 100%; }
    .bar-net { background: var(--accent-2); height: 100%; }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 0.8rem;
      color: var(--muted);
      margin-bottom: 14px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
    }
    th, td {
      text-align: left;
      padding: 8px 6px;
      border-bottom: 1px solid var(--border);
    }
    th { color: var(--muted); font-weight: 600; font-size: 0.76rem; }
    .status { font-size: 0.8rem; color: var(--muted); margin-top: 8px; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>ShardCalc</h1>
        <p class="sub">Distributed LLM &amp; Edge Sharding Latency, Throughput &amp; Capacity Calculator</p>
      </div>
      <div class="btn-row">
        <button type="button" id="preset-edge">Edge Swarm (8B Q4)</button>
        <button type="button" id="preset-gpu">GPU Cluster (70B FP8)</button>
        <button type="button" id="theme-btn">Theme</button>
      </div>
    </header>

    <div class="grid">
      <section class="card">
        <h2>Workload &amp; Cluster</h2>
        <form id="calc-form" class="form-grid">
          <div class="field">
            <label for="paramsB">Model Params (B)</label>
            <input id="paramsB" type="number" step="0.5" min="0.5" max="1000" value="8">
          </div>
          <div class="field">
            <label for="bytesPerParam">Quantization</label>
            <select id="bytesPerParam">
              <option value="2">FP16 / BF16 (2 B)</option>
              <option value="1">FP8 / INT8 (1 B)</option>
              <option value="0.5" selected>INT4 / Q4 (0.5 B)</option>
            </select>
          </div>
          <div class="field">
            <label for="shards">Shards / Nodes</label>
            <input id="shards" type="number" min="1" max="128" value="4">
          </div>
          <div class="field">
            <label for="mode">Parallelism</label>
            <select id="mode">
              <option value="pipeline" selected>Pipeline (Edge/WAN)</option>
              <option value="tensor">Tensor (All-Reduce)</option>
            </select>
          </div>
          <div class="field">
            <label for="memBwGBs">Node Mem BW (GB/s)</label>
            <input id="memBwGBs" type="number" step="5" min="5" max="5000" value="60">
          </div>
          <div class="field">
            <label for="netBwGbps">Net BW (Gbps)</label>
            <input id="netBwGbps" type="number" step="0.5" min="0.1" max="800" value="1">
          </div>
          <div class="field">
            <label for="netRttMs">Link RTT (ms)</label>
            <input id="netRttMs" type="number" step="0.1" min="0.01" max="500" value="8">
          </div>
          <div class="field">
            <label for="layers">Transformer Layers</label>
            <input id="layers" type="number" min="8" max="160" value="32">
          </div>
          <div class="field">
            <label for="contextLen">Context (tokens)</label>
            <input id="contextLen" type="number" step="512" min="128" max="262144" value="4096">
          </div>
          <div class="field">
            <label for="batchSize">Batch / Streams</label>
            <input id="batchSize" type="number" min="1" max="256" value="1">
          </div>
          <div class="field full">
            <button type="submit" class="primary">Calculate Capacity</button>
          </div>
        </form>
        <div id="status" class="status">Ready.</div>
      </section>

      <section class="card">
        <h2>
          <span>Computed Telemetry</span>
          <span id="bottleneck-badge" class="badge">--</span>
        </h2>
        <div class="kpis">
          <div class="kpi">
            <div class="k-label">Decode Latency</div>
            <div class="k-val" id="kpi-lat">--</div>
          </div>
          <div class="kpi">
            <div class="k-label">Aggregate TPS</div>
            <div class="k-val" id="kpi-tps">--</div>
          </div>
          <div class="kpi">
            <div class="k-label">Per-Shard RAM</div>
            <div class="k-val" id="kpi-ram">--</div>
          </div>
          <div class="kpi">
            <div class="k-label">Est. TTFT</div>
            <div class="k-val" id="kpi-ttft">--</div>
          </div>
        </div>

        <div>
          <div style="font-size:0.82rem;font-weight:600;">Latency Split (Memory vs. Network)</div>
          <div class="bar-wrap">
            <div id="bar-mem" class="bar-mem" style="width:50%"></div>
            <div id="bar-net" class="bar-net" style="width:50%"></div>
          </div>
          <div class="legend">
            <span id="leg-mem">Memory: -- ms</span>
            <span id="leg-net">Network: -- ms</span>
            <span id="leg-kv">Total KV Cache: -- GB</span>
          </div>
        </div>

        <div style="font-size:0.82rem;font-weight:600;margin-bottom:6px;">Shard Scaling Curve</div>
        <table>
          <thead>
            <tr>
              <th>Shards</th>
              <th>RAM / Node</th>
              <th>ms / tok</th>
              <th>Agg. tok/s</th>
            </tr>
          </thead>
          <tbody id="curve-body"></tbody>
        </table>
      </section>
    </div>
  </div>

  <script>
    (function () {
      var form = document.getElementById('calc-form');
      var statusEl = document.getElementById('status');
      var themeBtn = document.getElementById('theme-btn');
      var presetEdge = document.getElementById('preset-edge');
      var presetGpu = document.getElementById('preset-gpu');

      function getPayload() {
        return {
          paramsB: Number(document.getElementById('paramsB').value),
          bytesPerParam: Number(document.getElementById('bytesPerParam').value),
          shards: Number(document.getElementById('shards').value),
          mode: document.getElementById('mode').value,
          memBwGBs: Number(document.getElementById('memBwGBs').value),
          netBwGbps: Number(document.getElementById('netBwGbps').value),
          netRttMs: Number(document.getElementById('netRttMs').value),
          layers: Number(document.getElementById('layers').value),
          contextLen: Number(document.getElementById('contextLen').value),
          batchSize: Number(document.getElementById('batchSize').value)
        };
      }

      function render(data) {
        document.getElementById('kpi-lat').textContent = data.latency.totalTokenLatencyMs + ' ms';
        document.getElementById('kpi-tps').textContent = data.throughput.aggregateTokensPerSec + ' t/s';
        document.getElementById('kpi-ram').textContent = data.memory.perShardTotalGB + ' GB';
        document.getElementById('kpi-ttft').textContent = data.latency.ttftMs + ' ms';

        var badge = document.getElementById('bottleneck-badge');
        badge.textContent = data.bottleneck;
        badge.className = 'badge ' + (data.bottleneck === 'Network-Bound' ? 'bad' : (data.bottleneck === 'Memory-Bound' ? 'ok' : 'warn'));

        var total = data.latency.totalTokenLatencyMs || 1;
        var memPct = Math.round((data.latency.memLatencyMs / total) * 100);
        var netPct = 100 - memPct;
        document.getElementById('bar-mem').style.width = memPct + '%';
        document.getElementById('bar-net').style.width = netPct + '%';
        document.getElementById('leg-mem').textContent = 'Memory: ' + data.latency.memLatencyMs + ' ms (' + memPct + '%)';
        document.getElementById('leg-net').textContent = 'Network: ' + data.latency.commLatencyMs + ' ms (' + netPct + '%)';
        document.getElementById('leg-kv').textContent = 'KV Cache: ' + data.memory.kvCacheTotalGB + ' GB';

        var tbody = document.getElementById('curve-body');
        tbody.innerHTML = '';
        data.scalingCurve.forEach(function (row) {
          var tr = document.createElement('tr');
          tr.innerHTML = '<td>' + row.shards + 'x</td><td>' + row.perShardGB + ' GB</td><td>' + row.latencyMs + ' ms</td><td>' + row.tps + '</td>';
          tbody.appendChild(tr);
        });
      }

      async function runCalc() {
        statusEl.textContent = 'Computing...';
        try {
          var res = await fetch('/api/calculate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(getPayload())
          });
          if (!res.ok) throw new Error('HTTP ' + res.status);
          var data = await res.json();
          render(data);
          statusEl.textContent = 'Updated from /api/calculate';
        } catch (err) {
          statusEl.textContent = 'Error: ' + err.message;
        }
      }

      form.addEventListener('submit', function (e) {
        e.preventDefault();
        runCalc();
      });

      presetEdge.addEventListener('click', function () {
        document.getElementById('paramsB').value = 8;
        document.getElementById('bytesPerParam').value = '0.5';
        document.getElementById('shards').value = 4;
        document.getElementById('mode').value = 'pipeline';
        document.getElementById('memBwGBs').value = 60;
        document.getElementById('netBwGbps').value = 1;
        document.getElementById('netRttMs').value = 8;
        document.getElementById('layers').value = 32;
        document.getElementById('contextLen').value = 4096;
        document.getElementById('batchSize').value = 1;
        runCalc();
      });

      presetGpu.addEventListener('click', function () {
        document.getElementById('paramsB').value = 70;
        document.getElementById('bytesPerParam').value = '1';
        document.getElementById('shards').value = 4;
        document.getElementById('mode').value = 'tensor';
        document.getElementById('memBwGBs').value = 2000;
        document.getElementById('netBwGbps').value = 400;
        document.getElementById('netRttMs').value = 0.05;
        document.getElementById('layers').value = 80;
        document.getElementById('contextLen').value = 8192;
        document.getElementById('batchSize').value = 8;
        runCalc();
      });

      themeBtn.addEventListener('click', function () {
        var cur = document.documentElement.getAttribute('data-theme');
        document.documentElement.setAttribute('data-theme', cur === 'light' ? 'dark' : 'light');
      });

      runCalc();
    })();
  </script>
</body>
</html>`;

export default {
  async fetch(request) {
    const url = new URL(request.url);

    if (request.method === 'GET' && url.pathname === '/health') {
      return jsonResponse({ ok: true });
    }

    if (request.method === 'POST' && url.pathname === '/api/calculate') {
      try {
        const body = await request.json();
        return jsonResponse(computeShardMetrics(body || {}));
      } catch (e) {
        return jsonResponse({ error: 'Invalid JSON body' }, 400);
      }
    }

    if (request.method === 'GET' && url.pathname === '/') {
      return new Response(HTML_PAGE, {
        status: 200,
        headers: {
          'Content-Type': 'text/html; charset=utf-8',
          ...SECURITY_HEADERS
        }
      });
    }

    return jsonResponse({ error: 'Not Found' }, 404);
  }
};