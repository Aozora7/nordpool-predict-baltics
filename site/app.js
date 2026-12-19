"use strict";

const SUPPORTED_ZONES = ["lv", "ee", "lt"];
const ZONE_LABELS = { lv: "Latvia", ee: "Estonia", lt: "Lithuania" };
const ZONE_FALLBACK_TZ = {
  lv: "Europe/Riga",
  ee: "Europe/Tallinn",
  lt: "Europe/Vilnius",
};
const HORIZON_ORDER = ["1d", "3d", "7d"];
const STORAGE_KEY_ZONE = "nordpool_baltics_zone";

const state = {
  index: null,
  zone: resolveInitialZone(),
  forecast: null,
  history: null,
  horizon: null,
  manualHorizon: false,
  loadToken: 0,
};

function resolveInitialZone() {
  const params = new URLSearchParams(window.location.search);
  const qZone = (params.get("zone") || "").trim().toLowerCase();
  if (SUPPORTED_ZONES.includes(qZone)) return qZone;
  try {
    const saved = (localStorage.getItem(STORAGE_KEY_ZONE) || "").trim().toLowerCase();
    if (SUPPORTED_ZONES.includes(saved)) return saved;
  } catch {
    // Ignore storage access errors
  }
  return "lv";
}

function saveZonePreference(zone) {
  try {
    localStorage.setItem(STORAGE_KEY_ZONE, zone);
  } catch {
    // Ignore storage access errors
  }
  const url = new URL(window.location.href);
  url.searchParams.set("zone", zone);
  window.history.replaceState({}, "", url.toString());
}

function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmt(val, digits = 2, suffix = "") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
  return Number(val).toFixed(digits) + suffix;
}

function fmtSigned(val, digits = 2, suffix = "") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
  const n = Number(val);
  return (n >= 0 ? "+" : "") + n.toFixed(digits) + suffix;
}

function formatInTz(isoStr, timeZone) {
  if (!isoStr) return "N/A";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return String(isoStr);
  try {
    return new Intl.DateTimeFormat("sv-SE", {
      timeZone,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    }).format(d);
  } catch {
    return isoStr.slice(0, 16).replace("T", " ");
  }
}

function formatDateInTz(isoStr, timeZone) {
  return formatInTz(isoStr, timeZone).slice(0, 10);
}

function formatUtcShort(isoStr) {
  if (!isoStr) return "N/A";
  return String(isoStr).slice(0, 16).replace("T", " ") + " UTC";
}

function addDaysIso(dateStr, days) {
  const [y, m, d] = dateStr.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d + days));
  return dt.toISOString().slice(0, 10);
}

function isFiniteNum(v) {
  return v !== null && v !== undefined && Number.isFinite(Number(v));
}

async function fetchJsonOptional(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  return res.json();
}

function buildInteractiveChart(points, container, options = {}) {
  if (!points || !points.length) return;

  const width = 1080;
  const height = 310;
  const pad = { top: 20, right: 20, bottom: 34, left: 52 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const vals = [];
  for (const p of points) {
    if (isFiniteNum(p.actual_ckwh)) vals.push(Number(p.actual_ckwh));
    if (isFiniteNum(p.predicted_ckwh)) vals.push(Number(p.predicted_ckwh));
    if (isFiniteNum(p.predicted_unscaled_ckwh)) vals.push(Number(p.predicted_unscaled_ckwh));
  }
  let yMin = vals.length ? Math.min(...vals) : 0;
  let yMax = vals.length ? Math.max(...vals) : 20;
  if (yMin === yMax) {
    yMin -= 1;
    yMax += 1;
  }
  const margin = (yMax - yMin) * 0.08;
  yMin -= margin;
  yMax += margin;

  const xOf = (i) => {
    const frac = points.length === 1 ? 0.5 : i / (points.length - 1);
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
    preserveAspectRatio: "none",
  });

  // Horizontal grid lines & Y ticks
  const yTicks = 5;
  for (let t = 0; t <= yTicks; t++) {
    const v = yMin + (t / yTicks) * (yMax - yMin);
    const y = yOf(v);
    el("line", { x1: pad.left, y1: y, x2: width - pad.right, y2: y, stroke: "#1f2c47" }, svg);
    const label = el(
      "text",
      {
        x: pad.left - 8,
        y: y + 4,
        "text-anchor": "end",
        fill: "#94a3b8",
        "font-size": "11",
      },
      svg
    );
    label.textContent = v.toFixed(1);
  }

  // Zero reference line if visible
  if (yMin < 0 && yMax > 0) {
    const y0 = yOf(0);
    el(
      "line",
      {
        x1: pad.left,
        y1: y0,
        x2: width - pad.right,
        y2: y0,
        stroke: "#475569",
        "stroke-dasharray": "4,4",
      },
      svg
    );
  }

  // X midnight ticks
  let uniqueDays = 0;
  let prevDay = "";
  for (const p of points) {
    const d = p.local_time.slice(0, 10);
    if (d !== prevDay) {
      prevDay = d;
      uniqueDays++;
    }
  }
  const labelStride = uniqueDays > 20 ? 3 : uniqueDays > 10 ? 2 : 1;

  let lastDate = "";
  let dayIdx = 0;
  points.forEach((p, i) => {
    const d = p.local_time.slice(0, 10);
    if (d !== lastDate) {
      lastDate = d;
      const x = xOf(i);
      el("line", { x1: x, y1: pad.top, x2: x, y2: height - pad.bottom, stroke: "#1b263d" }, svg);
      if (dayIdx % labelStride === 0) {
        const lbl = el(
          "text",
          { x: x + 3, y: height - 10, fill: "#94a3b8", "font-size": "11" },
          svg
        );
        lbl.textContent = d.slice(5);
      }
      dayIdx++;
    }
  });

  // Optional "Now" vertical reference marker
  if (isFiniteNum(options.nowMs)) {
    const nowMs = Number(options.nowMs);
    const firstMs = points[0].timestamp_ms;
    const lastMs = points[points.length - 1].timestamp_ms;
    if (nowMs >= firstMs && nowMs <= lastMs && lastMs > firstMs) {
      const frac = (nowMs - firstMs) / (lastMs - firstMs);
      const xNow = pad.left + frac * plotW;
      el(
        "line",
        {
          x1: xNow,
          y1: pad.top,
          x2: xNow,
          y2: height - pad.bottom,
          stroke: "#34d399",
          "stroke-width": "1.5",
          "stroke-dasharray": "4,3",
        },
        svg
      );
      const anchor = xNow > width - 64 ? "end" : "start";
      const nowLabel = el(
        "text",
        {
          x: anchor === "end" ? xNow - 4 : xNow + 4,
          y: pad.top + 11,
          "text-anchor": anchor,
          fill: "#34d399",
          "font-size": "11",
          "font-weight": "600",
        },
        svg
      );
      nowLabel.textContent = "Now";
    }
  }

  const makePath = (key) => {
    let d = "";
    let penDown = false;
    points.forEach((p, i) => {
      const v = p[key];
      if (!isFiniteNum(v)) {
        penDown = false;
        return;
      }
      const cmd = penDown ? "L" : "M";
      d += `${cmd}${xOf(i).toFixed(2)},${yOf(Number(v)).toFixed(2)} `;
      penDown = true;
    });
    return d.trim();
  };

  const unscaledPath = makePath("predicted_unscaled_ckwh");
  if (unscaledPath) {
    el(
      "path",
      {
        d: unscaledPath,
        fill: "none",
        stroke: "#a78bfa",
        "stroke-width": "1.5",
        "stroke-dasharray": "4,4",
        opacity: "0.75",
      },
      svg
    );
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
  points.forEach((p, i) => {
    if (p.spike_risk && isFiniteNum(p.predicted_ckwh)) {
      el(
        "circle",
        {
          cx: xOf(i),
          cy: yOf(Number(p.predicted_ckwh)),
          r: 3.5,
          fill: "#fb923c",
          stroke: "#fef08a",
          "stroke-width": "1.3",
        },
        svg
      );
    }
  });

  const crosshair = el(
    "line",
    {
      x1: pad.left,
      y1: pad.top,
      x2: pad.left,
      y2: height - pad.bottom,
      stroke: "#cbd5e1",
      "stroke-width": "1",
      "stroke-dasharray": "3,3",
      visibility: "hidden",
    },
    svg
  );

  const tooltip = document.createElement("div");
  tooltip.className = "tooltip";
  container.appendChild(svg);
  container.appendChild(tooltip);

  const showTooltipAt = (clientX, clientY) => {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const relX = ((clientX - rect.left) / rect.width) * width;
    const clamped = Math.max(pad.left, Math.min(width - pad.right, relX));
    const rawIdx =
      points.length === 1
        ? 0
        : Math.round(((clamped - pad.left) / plotW) * (points.length - 1));
    const idx = Math.max(0, Math.min(points.length - 1, rawIdx));
    const p = points[idx];
    const cx = xOf(idx);

    crosshair.setAttribute("x1", String(cx));
    crosshair.setAttribute("x2", String(cx));
    crosshair.setAttribute("visibility", "visible");

    tooltip.innerHTML = options.renderTooltip(p);
    tooltip.style.display = "block";

    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const leftPos =
      px + 14 + tooltip.offsetWidth > rect.width ? px - tooltip.offsetWidth - 14 : px + 14;
    tooltip.style.left = `${Math.max(4, leftPos)}px`;
    tooltip.style.top = `${Math.max(4, py - 24)}px`;
  };

  const hideTooltip = () => {
    crosshair.setAttribute("visibility", "hidden");
    tooltip.style.display = "none";
  };

  svg.addEventListener("mousemove", (evt) => showTooltipAt(evt.clientX, evt.clientY));
  svg.addEventListener("mouseleave", hideTooltip);
  svg.addEventListener(
    "touchstart",
    (evt) => {
      if (evt.touches && evt.touches.length) {
        showTooltipAt(evt.touches[0].clientX, evt.touches[0].clientY);
      }
    },
    { passive: true }
  );
  svg.addEventListener(
    "touchmove",
    (evt) => {
      if (evt.touches && evt.touches.length) {
        showTooltipAt(evt.touches[0].clientX, evt.touches[0].clientY);
      }
    },
    { passive: true }
  );
  svg.addEventListener("touchend", hideTooltip);
}

function updateChrome() {
  const buttons = document.querySelectorAll("#zone-switcher .pill-btn");
  buttons.forEach((btn) => {
    const z = btn.getAttribute("data-zone");
    btn.classList.toggle("active", z === state.zone);
  });

  const footer = document.getElementById("footer-links");
  const z = state.zone;
  footer.innerHTML = `
    <a href="./index.json">index.json</a>
    <a href="./${esc(z)}/forecast.json">${esc(z)}/forecast.json</a>
    <a href="./${esc(z)}/history.json">${esc(z)}/history.json</a>
  `;

  const meta = document.getElementById("meta-line");
  if (state.forecast) {
    const tz = state.forecast.timezone || ZONE_FALLBACK_TZ[z];
    const genLocal = formatInTz(state.forecast.generated_at, tz);
    const genUtc = formatUtcShort(state.forecast.generated_at);
    meta.innerHTML =
      `Updated: <strong>${esc(genLocal)}</strong> (${esc(tz)}) &middot; ` +
      `${esc(genUtc)} &middot; Unit: <strong>${esc(state.forecast.unit || "c/kWh")} ex-VAT</strong> &middot; ` +
      `Resolution: <strong>${esc(state.forecast.resolution || "1h")}</strong>`;
  } else if (state.index) {
    meta.innerHTML =
      `Updated: <strong>${esc(formatUtcShort(state.index.generated_at))}</strong> &middot; ` +
      `Unit: <strong>${esc(state.index.unit || "c/kWh")} ex-VAT</strong>`;
  } else {
    meta.textContent = "Awaiting first published forecast run";
  }
}

function renderCurrentForecastCard(parent) {
  const fc = state.forecast;
  const tz = fc.timezone || ZONE_FALLBACK_TZ[state.zone];
  const hourly = (fc.hourly || []).map((h) => ({
    ...h,
    local_time: formatInTz(h.timestamp, tz),
    local_date: formatDateInTz(h.timestamp, tz),
  }));

  const nowMs = Date.now();
  const todayLocal = formatDateInTz(new Date(nowMs).toISOString(), tz);
  const tomorrowLocal = addDaysIso(todayLocal, 1);

  // Current hour row: latest hour <= nowMs, or nearest future hour if clock is earlier
  let currentHour = null;
  for (const h of hourly) {
    if (h.timestamp_ms <= nowMs) currentHour = h;
    else break;
  }
  if (!currentHour && hourly.length) currentHour = hourly[0];

  const currentVal =
    currentHour && isFiniteNum(currentHour.actual_ckwh)
      ? currentHour.actual_ckwh
      : currentHour
        ? currentHour.predicted_ckwh
        : null;
  const currentSource =
    currentHour && isFiniteNum(currentHour.actual_ckwh) ? "Actual spot price" : "Predicted";

  // Group hourly rows by local date for daily status and stats
  const dayBuckets = new Map();
  for (const h of hourly) {
    if (!dayBuckets.has(h.local_date)) dayBuckets.set(h.local_date, []);
    dayBuckets.get(h.local_date).push(h);
  }

  const dailySummary = [];
  for (const [date, rows] of Array.from(dayBuckets.entries()).sort((a, b) =>
    a[0].localeCompare(b[0])
  )) {
    const actualVals = rows.map((r) => r.actual_ckwh).filter(isFiniteNum).map(Number);
    const predVals = rows.map((r) => r.predicted_ckwh).filter(isFiniteNum).map(Number);
    const spikeCount = rows.filter((r) => r.spike_risk).length;
    const status =
      actualVals.length === rows.length && rows.length > 0
        ? "Actual"
        : actualVals.length > 0
          ? "Partial"
          : "Forecast";

    dailySummary.push({
      date,
      hours: rows.length,
      actualCount: actualVals.length,
      status,
      actualAvg: actualVals.length ? actualVals.reduce((s, v) => s + v, 0) / actualVals.length : null,
      predAvg: predVals.length ? predVals.reduce((s, v) => s + v, 0) / predVals.length : null,
      predMin: predVals.length ? Math.min(...predVals) : null,
      predMax: predVals.length ? Math.max(...predVals) : null,
      spikeHours: spikeCount,
    });
  }

  const todayRow = dailySummary.find((d) => d.date === todayLocal);
  const tomorrowRow = dailySummary.find((d) => d.date === tomorrowLocal);

  const futureRows = hourly.filter((h) => h.timestamp_ms >= nowMs && isFiniteNum(h.predicted_ckwh));
  const futurePredVals = futureRows.map((h) => Number(h.predicted_ckwh));
  const forecastAvg = futurePredVals.length
    ? futurePredVals.reduce((s, v) => s + v, 0) / futurePredVals.length
    : null;

  let peakRow = null;
  for (const h of futureRows) {
    if (!peakRow || Number(h.predicted_ckwh) > Number(peakRow.predicted_ckwh)) peakRow = h;
  }
  const totalFutureSpikes = futureRows.filter((h) => h.spike_risk).length;

  const todayVal = todayRow
    ? todayRow.status === "Actual"
      ? todayRow.actualAvg
      : todayRow.predAvg
    : null;
  const todaySub = todayRow ? todayRow.status : "No data";

  const tomorrowVal = tomorrowRow
    ? tomorrowRow.status === "Actual"
      ? tomorrowRow.actualAvg
      : tomorrowRow.predAvg
    : null;
  const tomorrowSub = tomorrowRow
    ? tomorrowRow.status === "Actual"
      ? "Actual (published)"
      : tomorrowRow.status === "Partial"
        ? "Partial actual"
        : "Predicted"
    : "No data";

  const card = document.createElement("section");
  card.className = "zone-card";
  card.innerHTML = `
    <div class="zone-header">
      <h2>${esc(fc.zone)} (${esc(ZONE_LABELS[state.zone] || "")}) — Current 7-Day Forecast</h2>
      <div class="zone-sub">${esc(tz)} | ${hourly.length} hourly points | ${totalFutureSpikes} upcoming spike-risk</div>
    </div>
    <div class="metrics-grid">
      <div class="metric-box">
        <div class="metric-label">Current Hour</div>
        <div class="metric-value">${fmt(currentVal, 2, " c/kWh")}</div>
        <div class="metric-sub">${currentHour ? esc(currentHour.local_time.slice(11)) + " · " : ""}${esc(currentSource)}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Today Avg</div>
        <div class="metric-value">${fmt(todayVal, 2, " c/kWh")}</div>
        <div class="metric-sub">${esc(todayLocal)} · ${esc(todaySub)}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Tomorrow Avg</div>
        <div class="metric-value">${fmt(tomorrowVal, 2, " c/kWh")}</div>
        <div class="metric-sub">${esc(tomorrowLocal)} · ${esc(tomorrowSub)}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">7-Day Forecast Avg</div>
        <div class="metric-value">${fmt(forecastAvg, 2, " c/kWh")}</div>
        <div class="metric-sub">Upcoming ${futureRows.length} hours</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">7-Day Peak</div>
        <div class="metric-value">${peakRow ? fmt(peakRow.predicted_ckwh, 2, " c/kWh") : "N/A"}</div>
        <div class="metric-sub">${peakRow ? esc(peakRow.local_time.slice(5)) : "No upcoming data"}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Spike-Risk Hours</div>
        <div class="metric-value">${totalFutureSpikes}</div>
        <div class="metric-sub">Scaled low-wind peaks</div>
      </div>
    </div>
    <div class="legend">
      <span class="legend-item">
        <span class="swatch" style="background:var(--actual)"></span>Actual (Nord Pool / Elering)
      </span>
      <span class="legend-item">
        <span class="swatch" style="background:var(--pred)"></span>Predicted (Scaled)
      </span>
      <span class="legend-item"><span class="swatch-dashed"></span>Predicted (Unscaled)</span>
      <span class="legend-item"><span class="swatch-dot"></span>Spike-risk hour</span>
      <span class="legend-item"><span class="swatch-now"></span>Now</span>
    </div>
    <div class="chart-wrap" id="chart-current"></div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Local Date</th>
            <th>Status</th>
            <th>Actual Avg</th>
            <th>Predicted Avg</th>
            <th>Pred Min</th>
            <th>Pred Max</th>
            <th>Spike Hrs</th>
          </tr>
        </thead>
        <tbody id="tbody-current"></tbody>
      </table>
    </div>
  `;
  parent.appendChild(card);

  buildInteractiveChart(hourly, card.querySelector("#chart-current"), {
    nowMs,
    renderTooltip: (h) => {
      const err =
        isFiniteNum(h.actual_ckwh) && isFiniteNum(h.predicted_ckwh)
          ? Number(h.predicted_ckwh) - Number(h.actual_ckwh)
          : null;
      const errLine =
        err !== null ? `<div>Error (Pred - Act): ${fmtSigned(err, 2, " c/kWh")}</div>` : "";
      return (
        `<div><strong>${esc(h.local_time)}</strong></div>` +
        `<div>Actual: <strong>${fmt(h.actual_ckwh, 2, " c/kWh")}</strong></div>` +
        `<div>Predicted: <strong>${fmt(h.predicted_ckwh, 2, " c/kWh")}</strong></div>` +
        `<div>Unscaled: ${fmt(h.predicted_unscaled_ckwh, 2, " c/kWh")}</div>` +
        errLine +
        `<div>Wind: ${fmt(h.baltic_wind_mw, 0, " MW")} | Hydro: ${fmt(h.hydro_lv_mw, 0, " MW")}</div>`
      );
    },
  });

  const tbody = card.querySelector("#tbody-current");
  for (const d of dailySummary) {
    const tr = document.createElement("tr");
    const statusCls = d.status.toLowerCase();
    tr.innerHTML = `
      <td>${esc(d.date)}</td>
      <td><span class="status-badge ${statusCls}">${esc(d.status)}</span></td>
      <td>${fmt(d.actualAvg)}</td>
      <td>${fmt(d.predAvg)}</td>
      <td>${fmt(d.predMin)}</td>
      <td>${fmt(d.predMax)}</td>
      <td>${d.spikeHours}</td>
    `;
    tbody.appendChild(tr);
  }
}

function chooseDefaultHorizon(hist) {
  const horizons = (hist && hist.horizons) || {};
  for (const key of ["7d", "3d", "1d"]) {
    if (horizons[key] && horizons[key].metrics && horizons[key].metrics.evaluated_hours > 0) {
      return key;
    }
  }
  return "7d";
}

function renderHistoryCard(parent) {
  const hist = state.history;
  const card = document.createElement("section");
  card.className = "zone-card";

  if (!hist || !hist.horizons) {
    card.innerHTML = `
      <div class="zone-header">
        <h2>${esc(state.zone.toUpperCase())} — Past Predictions vs. Actual Prices</h2>
        <div class="zone-sub">Live prediction archive</div>
      </div>
      <div class="empty-state">
        <strong>Prediction archive not published yet.</strong>
        Once automated runs begin storing out-of-sample forecasts, continuous
        1-day, 3-day, and 7-day ahead comparisons against actual spot prices will appear here.
      </div>
    `;
    parent.appendChild(card);
    return;
  }

  if (!state.manualHorizon || !hist.horizons[state.horizon]) {
    state.horizon = chooseDefaultHorizon(hist);
  }
  const activeKey = state.horizon;
  const hData = hist.horizons[activeKey];
  const m = (hData && hData.metrics) || {};
  const summary = hist.archive_summary || {};
  const evaluated = Number(m.evaluated_hours || 0);

  const pillsHtml = HORIZON_ORDER.filter((k) => hist.horizons[k])
    .map((k) => {
      const spec = hist.horizons[k];
      const ready = spec.metrics && spec.metrics.evaluated_hours > 0;
      const activeCls = k === activeKey ? " active" : "";
      const dotCls = ready ? " ready" : "";
      return `
        <button type="button" class="pill-btn${activeCls}" data-horizon="${esc(k)}">
          <span class="pill-dot${dotCls}"></span>${esc(spec.label || k)}
        </button>
      `;
    })
    .join("");

  let bodyHtml = "";
  if (evaluated > 0) {
    bodyHtml = `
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
          <div class="metric-label">Avg Lead Time</div>
          <div class="metric-value">${fmt(m.avg_lead_hours, 1, " h")}</div>
        </div>
      </div>
      <div class="legend">
        <span class="legend-item">
          <span class="swatch" style="background:var(--actual)"></span>Actual (Nord Pool / Elering)
        </span>
        <span class="legend-item">
          <span class="swatch" style="background:var(--pred)"></span>Archived Prediction (${esc(hData.label)})
        </span>
        <span class="legend-item"><span class="swatch-dashed"></span>Predicted (Unscaled)</span>
        <span class="legend-item"><span class="swatch-dot"></span>Spike-risk hour</span>
      </div>
      <div class="chart-wrap" id="chart-history"></div>
      <div class="table-wrap">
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
          <tbody id="tbody-history"></tbody>
        </table>
      </div>
    `;
  } else {
    const firstIssued = summary.first_issued_at;
    let firstAvailableText = "";
    if (firstIssued && isFiniteNum(hData.min_hours)) {
      const firstDt = new Date(firstIssued);
      if (!Number.isNaN(firstDt.getTime())) {
        const eta = new Date(firstDt.getTime() + Number(hData.min_hours) * 3600 * 1000);
        firstAvailableText = ` First comparison points expected around <strong>${esc(
          formatUtcShort(eta.toISOString())
        )}</strong>.`;
      }
    }
    const runsInfo = summary.total_runs
      ? `Archive has <strong>${summary.total_runs}</strong> run${summary.total_runs === 1 ? "" : "s"} recorded since <strong>${esc(formatUtcShort(firstIssued))}</strong>.`
      : "No archived prediction runs have been recorded yet.";
    bodyHtml = `
      <div class="empty-state">
        <strong>Waiting for ${esc(hData.label)} forecasts to mature.</strong><br />
        ${runsInfo}${firstAvailableText}
      </div>
    `;
  }

  card.innerHTML = `
    <div class="zone-header">
      <div>
        <h2>${esc(hist.zone)} — Past Predictions vs. Actual Prices</h2>
        <div class="zone-sub">
          ${evaluated} evaluated hours &middot; ${summary.total_runs || 0} archived runs &middot;
          last ${hist.history_days || 30} days
        </div>
      </div>
      <div class="pill-group" id="horizon-switcher" aria-label="Forecast horizon selector">
        ${pillsHtml}
      </div>
    </div>
    <div class="banner">
      <strong>Live archive methodology:</strong> Only strictly out-of-sample forecasts issued
      <em>before</em> Nord Pool published actual spot prices are archived — using real weather
      forecasts available at the time of each run, with zero target leakage and no synthetic backtest.
    </div>
    ${bodyHtml}
  `;
  parent.appendChild(card);

  card.querySelectorAll("#horizon-switcher .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = btn.getAttribute("data-horizon");
      if (next && next !== state.horizon) {
        state.horizon = next;
        state.manualHorizon = true;
        renderAll();
      }
    });
  });

  if (evaluated > 0) {
    buildInteractiveChart(hData.hourly || [], card.querySelector("#chart-history"), {
      renderTooltip: (h) => {
        const issuedText = h.issued_at
          ? `${formatUtcShort(h.issued_at)} (${fmt(h.lead_hours, 1, "h")} ahead)`
          : "No archived forecast";
        return (
          `<div><strong>${esc(h.local_time)}</strong></div>` +
          `<div>Issued: ${esc(issuedText)}</div>` +
          `<div>Actual: <strong>${fmt(h.actual_ckwh, 2, " c/kWh")}</strong></div>` +
          `<div>Predicted: <strong>${fmt(h.predicted_ckwh, 2, " c/kWh")}</strong></div>` +
          `<div>Unscaled: ${fmt(h.predicted_unscaled_ckwh, 2, " c/kWh")}</div>` +
          `<div>Error (Pred - Act): ${fmtSigned(h.error_ckwh, 2, " c/kWh")}</div>` +
          `<div>Wind: ${fmt(h.baltic_wind_mw, 0, " MW")} | Hydro: ${fmt(h.hydro_lv_mw, 0, " MW")}</div>`
        );
      },
    });

    const tbody = card.querySelector("#tbody-history");
    for (const d of hData.daily || []) {
      const tr = document.createElement("tr");
      let cls = "near";
      if (isFiniteNum(d.error_avg_ckwh)) {
        if (Number(d.error_avg_ckwh) > 1.5) cls = "pos";
        else if (Number(d.error_avg_ckwh) < -1.5) cls = "neg";
      }
      tr.innerHTML = `
        <td>${esc(d.date)}</td>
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
}

function renderAll() {
  updateChrome();
  const root = document.getElementById("app-root");
  root.innerHTML = "";

  if (!state.forecast) {
    const card = document.createElement("section");
    card.className = "zone-card";
    card.innerHTML = `
      <div class="empty-state">
        <strong>No forecast data published yet.</strong>
        Run the prediction workflow to populate <code>index.json</code> and zone forecasts.
      </div>
    `;
    root.appendChild(card);
    return;
  }

  renderCurrentForecastCard(root);
  renderHistoryCard(root);
}

async function loadZone(zone) {
  const token = ++state.loadToken;
  state.zone = zone;
  state.manualHorizon = false;
  saveZonePreference(zone);
  updateChrome();

  const root = document.getElementById("app-root");
  try {
    if (!state.index) {
      state.index = await fetchJsonOptional("./index.json");
    }
    if (!state.index) {
      state.forecast = null;
      state.history = null;
      if (token === state.loadToken) renderAll();
      return;
    }

    const [forecast, history] = await Promise.all([
      fetchJsonOptional(`./${zone}/forecast.json`),
      fetchJsonOptional(`./${zone}/history.json`),
    ]);
    if (token !== state.loadToken) return;

    state.forecast = forecast;
    state.history = history;
    state.horizon = chooseDefaultHorizon(history);
    renderAll();
  } catch (err) {
    if (token !== state.loadToken) return;
    root.innerHTML = `
      <section class="zone-card">
        <div class="empty-state">
          <strong>Failed to load forecast data.</strong> ${esc(err.message || err)}
        </div>
      </section>
    `;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("#zone-switcher .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const z = btn.getAttribute("data-zone");
      if (z && SUPPORTED_ZONES.includes(z) && z !== state.zone) {
        loadZone(z);
      }
    });
  });

  loadZone(state.zone);
});
