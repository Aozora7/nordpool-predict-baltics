"""Self-contained interactive HTML report generator for backtest results."""

import html
import json
from pathlib import Path
from typing import Any

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Baltic Spot Price Backtest Report</title>
<style>
  :root {
    --bg: #0b1220;
    --card: #111a2e;
    --border: #22304d;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --actual: #38bdf8;
    --pred: #fb923c;
    --unscaled: #a78bfa;
    --good: #34d399;
    --bad: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    line-height: 1.5;
  }
  .container { max-width: 1240px; margin: 0 auto; }
  h1 { margin: 0 0 6px; font-size: 1.65rem; }
  h2 { margin: 0 0 12px; font-size: 1.25rem; }
  .meta { color: var(--muted); font-size: 0.92rem; margin-bottom: 14px; }
  .banner {
    background: #172540;
    border: 1px solid #2b416c;
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 0.88rem;
    color: #cbd5e1;
    margin-bottom: 24px;
  }
  .zone-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 26px;
  }
  .zone-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 14px;
  }
  .zone-sub { color: var(--muted); font-size: 0.86rem; }
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-bottom: 18px;
  }
  .metric-box {
    background: #0d1628;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .metric-label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; }
  .metric-value { font-size: 1.15rem; font-weight: 600; margin-top: 2px; }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    font-size: 0.84rem;
    color: var(--muted);
    margin-bottom: 8px;
  }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 14px; height: 3px; border-radius: 2px; display: inline-block; }
  .swatch-dashed {
    width: 14px;
    height: 0;
    border-top: 2px dashed var(--unscaled);
    display: inline-block;
  }
  .swatch-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--pred);
    border: 2px solid #fef08a;
    display: inline-block;
  }
  .chart-wrap { position: relative; width: 100%; overflow: hidden; margin-bottom: 18px; }
  svg.chart { width: 100%; height: auto; display: block; user-select: none; }
  .tooltip {
    position: absolute;
    pointer-events: none;
    background: rgba(11, 18, 32, 0.96);
    border: 1px solid #3b4f7a;
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 0.78rem;
    color: var(--text);
    white-space: nowrap;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45);
    display: none;
    z-index: 10;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
  th, td {
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }
  .pos { color: var(--pred); }
  .neg { color: var(--actual); }
  .near { color: var(--good); }
</style>
</head>
<body>
<div class="container">
  <h1>Baltic Nord Pool Spot Price Backtest</h1>
  <div class="meta">__META_LINE__</div>
  <div class="banner">
    <strong>Methodology note:</strong> Prices, Baltic wind generation, and Latvia hydro generation
    were masked from the cutoff timestamp onward (zero target leakage), while nuclear and JAO
    border capacities were frozen at their pre-cutoff values. Historical weather features come from
    Open-Meteo reanalysis rather than archived forecasts issued on the cutoff date.
  </div>
  <div id="zones-root"></div>
</div>
<script>
const REPORT = __REPORT_JSON__;

function fmt(val, digits = 2, suffix = "") {
  if (val === null || val === undefined || Number.isNaN(val)) return "N/A";
  return Number(val).toFixed(digits) + suffix;
}

function fmtSigned(val, digits = 2, suffix = "") {
  if (val === null || val === undefined || Number.isNaN(val)) return "N/A";
  const n = Number(val);
  return (n >= 0 ? "+" : "") + n.toFixed(digits) + suffix;
}

function buildChart(zoneData, container) {
  const hourly = zoneData.hourly || [];
  if (!hourly.length) return;

  const width = 1080;
  const height = 310;
  const pad = { top: 18, right: 20, bottom: 34, left: 52 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const vals = [];
  for (const h of hourly) {
    if (h.actual_ckwh !== null) vals.push(h.actual_ckwh);
    if (h.predicted_ckwh !== null) vals.push(h.predicted_ckwh);
    if (h.predicted_unscaled_ckwh !== null) vals.push(h.predicted_unscaled_ckwh);
  }
  let yMin = vals.length ? Math.min(...vals) : 0;
  let yMax = vals.length ? Math.max(...vals) : 20;
  if (yMin === yMax) { yMin -= 1; yMax += 1; }
  const margin = (yMax - yMin) * 0.08;
  yMin -= margin;
  yMax += margin;

  const xOf = (i) => {
    const frac = hourly.length === 1 ? 0.5 : i / (hourly.length - 1);
    return pad.left + frac * plotW;
  };
  const yOf = (v) => pad.top + ((yMax - v) / (yMax - yMin)) * plotH;

  const ns = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, parent = null) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    if (parent) parent.appendChild(node);
    return node;
  };

  const svg = el("svg", {
    class: "chart",
    viewBox: `0 0 ${width} ${height}`,
    preserveAspectRatio: "none"
  });

  // Horizontal grid lines & Y ticks
  const yTicks = 5;
  for (let t = 0; t <= yTicks; t++) {
    const v = yMin + (t / yTicks) * (yMax - yMin);
    const y = yOf(v);
    el("line", { x1: pad.left, y1: y, x2: width - pad.right, y2: y, stroke: "#1f2c47" }, svg);
    const label = el("text", {
      x: pad.left - 8,
      y: y + 4,
      "text-anchor": "end",
      fill: "#94a3b8",
      "font-size": "11"
    }, svg);
    label.textContent = v.toFixed(1);
  }

  // Zero reference line if visible
  if (yMin < 0 && yMax > 0) {
    const y0 = yOf(0);
    el("line", {
      x1: pad.left, y1: y0, x2: width - pad.right, y2: y0,
      stroke: "#475569", "stroke-dasharray": "4,4"
    }, svg);
  }

  // X midnight ticks
  let lastDate = "";
  const labelStride = hourly.length > 240 ? 2 : 1;
  let dayIdx = 0;
  hourly.forEach((h, i) => {
    const d = h.local_time.slice(0, 10);
    if (d !== lastDate) {
      lastDate = d;
      const x = xOf(i);
      el("line", { x1: x, y1: pad.top, x2: x, y2: height - pad.bottom, stroke: "#1b263d" }, svg);
      if (dayIdx % labelStride === 0) {
        const lbl = el("text", {
          x: x + 3,
          y: height - 10,
          fill: "#94a3b8",
          "font-size": "11"
        }, svg);
        lbl.textContent = d.slice(5);
      }
      dayIdx++;
    }
  });

  const makePath = (key) => {
    let d = "";
    let penDown = false;
    hourly.forEach((h, i) => {
      const v = h[key];
      if (v === null || v === undefined) {
        penDown = false;
        return;
      }
      const cmd = penDown ? "L" : "M";
      d += `${cmd}${xOf(i).toFixed(2)},${yOf(v).toFixed(2)} `;
      penDown = true;
    });
    return d.trim();
  };

  const unscaledPath = makePath("predicted_unscaled_ckwh");
  if (unscaledPath) {
    el("path", {
      d: unscaledPath, fill: "none", stroke: "#a78bfa",
      "stroke-width": "1.5", "stroke-dasharray": "4,4", opacity: "0.75"
    }, svg);
  }

  const predPath = makePath("predicted_ckwh");
  if (predPath) {
    el("path", { d: predPath, fill: "none", stroke: "#fb923c", "stroke-width": "2" }, svg);
  }

  const actualPath = makePath("actual_ckwh");
  if (actualPath) {
    el("path", { d: actualPath, fill: "none", stroke: "#38bdf8", "stroke-width": "2" }, svg);
  }

  // Spike risk markers
  hourly.forEach((h, i) => {
    if (h.spike_risk && h.predicted_ckwh !== null) {
      el("circle", {
        cx: xOf(i), cy: yOf(h.predicted_ckwh), r: 3.5,
        fill: "#fb923c", stroke: "#fef08a", "stroke-width": "1.3"
      }, svg);
    }
  });

  const crosshair = el("line", {
    x1: pad.left, y1: pad.top, x2: pad.left, y2: height - pad.bottom,
    stroke: "#cbd5e1", "stroke-width": "1", "stroke-dasharray": "3,3", visibility: "hidden"
  }, svg);

  const tooltip = document.createElement("div");
  tooltip.className = "tooltip";
  container.appendChild(svg);
  container.appendChild(tooltip);

  svg.addEventListener("mousemove", (evt) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((evt.clientX - rect.left) / rect.width) * width;
    const clamped = Math.max(pad.left, Math.min(width - pad.right, relX));
    const idx = Math.round(((clamped - pad.left) / plotW) * (hourly.length - 1));
    const h = hourly[Math.max(0, Math.min(hourly.length - 1, idx))];
    const cx = xOf(hourly.indexOf(h));
    crosshair.setAttribute("x1", String(cx));
    crosshair.setAttribute("x2", String(cx));
    crosshair.setAttribute("visibility", "visible");

    tooltip.innerHTML =
      `<div><strong>${h.local_time}</strong></div>` +
      `<div>Actual (Elering): <strong>${fmt(h.actual_ckwh, 2, " c/kWh")}</strong></div>` +
      `<div>Predicted: <strong>${fmt(h.predicted_ckwh, 2, " c/kWh")}</strong></div>` +
      `<div>Unscaled: ${fmt(h.predicted_unscaled_ckwh, 2, " c/kWh")}</div>` +
      `<div>Error (Pred - Act): ${fmtSigned(h.error_ckwh, 2, " c/kWh")}</div>` +
      `<div>Wind: ${fmt(h.baltic_wind_mw, 0, " MW")} | ` +
      `Hydro: ${fmt(h.hydro_lv_mw, 0, " MW")}</div>`;
    tooltip.style.display = "block";
    const px = evt.clientX - rect.left;
    const py = evt.clientY - rect.top;
    const leftPos = px + 14 + tooltip.offsetWidth > rect.width
      ? px - tooltip.offsetWidth - 14
      : px + 14;
    tooltip.style.left = `${Math.max(4, leftPos)}px`;
    tooltip.style.top = `${Math.max(4, py - 24)}px`;
  });

  svg.addEventListener("mouseleave", () => {
    crosshair.setAttribute("visibility", "hidden");
    tooltip.style.display = "none";
  });
}

const root = document.getElementById("zones-root");
for (const [zKey, zData] of Object.entries(REPORT.zones)) {
  const m = zData.metrics || {};
  const card = document.createElement("section");
  card.className = "zone-card";

  card.innerHTML = `
    <div class="zone-header">
      <h2>${zData.zone} — Hourly Predicted vs. Actual (${REPORT.unit} ex-VAT)</h2>
      <div class="zone-sub">
        ${zData.timezone} | ${m.evaluated_hours ?? 0} evaluated hours |
        ${m.spike_hours ?? 0} spike-scaled
      </div>
    </div>
    <div class="metrics-grid">
      <div class="metric-box">
        <div class="metric-label">Hourly MAE</div>
        <div class="metric-value">${fmt(m.mae_ckwh, 2, " c/kWh")}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Hourly RMSE</div>
        <div class="metric-value">${fmt(m.rmse_ckwh, 2, " c/kWh")}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Daily Avg MAE</div>
        <div class="metric-value">${fmt(m.daily_avg_mae_ckwh, 2, " c/kWh")}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Bias (Pred-Act)</div>
        <div class="metric-value">${fmtSigned(m.bias_ckwh, 2, " c/kWh")}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Hourly R²</div>
        <div class="metric-value">${fmt(m.r2, 3)}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Unscaled MAE</div>
        <div class="metric-value">${fmt(m.unscaled_mae_ckwh, 2, " c/kWh")}</div>
      </div>
    </div>
    <div class="legend">
      <span class="legend-item">
        <span class="swatch" style="background:var(--actual)"></span>
        Actual (${REPORT.actuals_source})
      </span>
      <span class="legend-item">
        <span class="swatch" style="background:var(--pred)"></span>
        Predicted (Scaled)
      </span>
      <span class="legend-item"><span class="swatch-dashed"></span>Predicted (Unscaled)</span>
      <span class="legend-item"><span class="swatch-dot"></span>Spike-risk hour</span>
    </div>
    <div class="chart-wrap" id="chart-${zKey}"></div>
    <table>
      <thead>
        <tr>
          <th>Local Date</th>
          <th>Actual Avg</th>
          <th>Predicted Avg</th>
          <th>Diff</th>
          <th>Hourly MAE</th>
          <th>Actual Peak</th>
          <th>Predicted Peak</th>
          <th>Spike Hrs</th>
        </tr>
      </thead>
      <tbody id="tbody-${zKey}"></tbody>
    </table>
  `;
  root.appendChild(card);

  buildChart(zData, card.querySelector(`#chart-${zKey}`));

  const tbody = card.querySelector(`#tbody-${zKey}`);
  for (const d of zData.daily || []) {
    const tr = document.createElement("tr");
    let cls = "near";
    if (d.error_avg_ckwh !== null) {
      if (d.error_avg_ckwh > 1.5) cls = "pos";
      else if (d.error_avg_ckwh < -1.5) cls = "neg";
    }
    tr.innerHTML = `
      <td>${d.date}</td>
      <td>${fmt(d.actual_avg_ckwh)}</td>
      <td>${fmt(d.predicted_avg_ckwh)}</td>
      <td class="${cls}">${fmtSigned(d.error_avg_ckwh)}</td>
      <td>${fmt(d.hourly_mae_ckwh)}</td>
      <td>${fmt(d.actual_max_ckwh)}</td>
      <td>${fmt(d.predicted_max_ckwh)}</td>
      <td>${d.spike_hours}</td>
    `;
    tbody.appendChild(tr);
  }
}
</script>
</body>
</html>
"""


def render_backtest_html(report: dict[str, Any], output_path: str | Path) -> Path:
    """Render a standalone interactive HTML visualization for a backtest report."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta_parts = [
        f"Cutoff: <strong>{html.escape(str(report.get('cutoff_utc', '')))}</strong>",
        f"Eval end: <strong>{html.escape(str(report.get('eval_end_utc', '')))}</strong>",
        f"Horizon: <strong>{int(report.get('horizon_days', 0))} days</strong>",
        f"Actuals: <strong>{html.escape(str(report.get('actuals_source', '')))}</strong>",
        f"Unit: <strong>{html.escape(str(report.get('unit', 'c/kWh')))} ex-VAT</strong>",
    ]
    meta_line = " &middot; ".join(meta_parts)

    report_json = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    rendered = HTML_TEMPLATE.replace("__META_LINE__", meta_line).replace(
        "__REPORT_JSON__", report_json
    )
    out_path.write_text(rendered, encoding="utf-8")
    return out_path
