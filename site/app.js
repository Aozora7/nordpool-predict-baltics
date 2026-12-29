"use strict";

const SUPPORTED_ZONES = ["lv", "ee", "lt"];
const ZONE_FALLBACK_TZ = {
  lv: "Europe/Riga",
  ee: "Europe/Tallinn",
  lt: "Europe/Vilnius",
};
const HORIZON_ORDER = ["1d", "3d", "7d"];
const ARCHIVE_TABLE_PRIORITY = ["3d", "1d", "7d"];
const WEEKDAY_SHORT = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const WEEKDAY_LONG = [
  "Sunday",
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
];
const STORAGE_KEY_ZONE = "nordpool_baltics_zone";
const COMPACT_MEDIA_QUERY = "(max-width: 640px)";
let chartClipSeq = 0;

function isCompactViewport() {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia(COMPACT_MEDIA_QUERY).matches
  );
}

// Fallback for fixed Baltic holidays if an older JSON lacks the `holidays` map
const FIXED_BALTIC_HOLIDAYS = {
  common: {
    "01-01": "New Year's Day",
    "05-01": "Labour Day",
    "06-24": "Midsummer Day",
    "12-24": "Christmas Eve",
    "12-25": "Christmas Day",
    "12-26": "Second Day of Christmas",
  },
  lv: {
    "05-04": "Restoration of Independence Day",
    "06-23": "Midsummer Eve",
    "11-18": "Proclamation Day",
    "12-31": "New Year's Eve",
  },
  ee: {
    "02-24": "Independence Day",
    "06-23": "Victory Day",
    "08-20": "Day of Restoration of Independence",
  },
  lt: {
    "02-16": "Day of Restoration of the State",
    "03-11": "Day of Restoration of Independence",
    "07-06": "Statehood Day",
    "08-15": "Assumption Day",
    "11-01": "All Saints' Day",
    "11-02": "All Souls' Day",
  },
};

const state = {
  index: null,
  zone: resolveInitialZone(),
  forecast: null,
  history: null,
  horizon: null,
  manualHorizon: false,
  historyPreset: "7d",
  historyDateStart: null,
  historyDateEnd: null,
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

function getTzOffsetMinutes(utcMs, timeZone) {
  try {
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      hourCycle: "h23",
    }).formatToParts(new Date(utcMs));
    const map = {};
    for (const p of parts) {
      if (p.type !== "literal") map[p.type] = Number(p.value);
    }
    const localAsUtc = Date.UTC(map.year, map.month - 1, map.day, map.hour, map.minute);
    return Math.round((localAsUtc - utcMs) / 60000);
  } catch {
    return 0;
  }
}

function getLocalDayExpectedHours(dateStr, timeZone) {
  const [y, m, d] = dateStr.split("-").map(Number);
  const currUtc = Date.UTC(y, m - 1, d, 0, 0);
  const nextUtc = Date.UTC(y, m - 1, d + 1, 0, 0);
  const offCurr = getTzOffsetMinutes(currUtc, timeZone);
  const offNext = getTzOffsetMinutes(nextUtc, timeZone);
  return Math.round(24 - (offNext - offCurr) / 60);
}

function computeHistoryDateMeta(hourly, timeZone) {
  const dateSet = new Set();
  const actualHoursByDate = new Map();
  for (const h of hourly || []) {
    if (!h.local_time) continue;
    const d = h.local_time.slice(0, 10);
    dateSet.add(d);
    if (isFiniteNum(h.actual_ckwh)) {
      actualHoursByDate.set(d, (actualHoursByDate.get(d) || 0) + 1);
    }
  }
  const allDates = Array.from(dateSet).sort((a, b) => a.localeCompare(b));
  if (!allDates.length) {
    return { allDates: [], minDate: null, maxDate: null, lastFullDate: null };
  }
  let lastFullDate = null;
  for (const d of allDates) {
    const expected = getLocalDayExpectedHours(d, timeZone);
    if ((actualHoursByDate.get(d) || 0) >= expected) {
      lastFullDate = d;
    }
  }
  return {
    allDates,
    minDate: allDates[0],
    maxDate: allDates[allDates.length - 1],
    lastFullDate: lastFullDate || allDates[allDates.length - 1],
  };
}

function resolveHistoryDateRange(meta) {
  if (!meta.minDate || !meta.maxDate) {
    return { start: null, end: null };
  }
  const presetDaysRange = (days) => {
    const end = meta.lastFullDate || meta.maxDate;
    const rawStart = addDaysIso(end, -(days - 1));
    const start = rawStart < meta.minDate ? meta.minDate : rawStart;
    return { start, end };
  };

  if (state.historyPreset === "7d") return presetDaysRange(7);
  if (state.historyPreset === "14d") return presetDaysRange(14);
  if (state.historyPreset === "all") return { start: meta.minDate, end: meta.maxDate };

  let s = state.historyDateStart;
  let e = state.historyDateEnd;
  if (!s || !e || e < meta.minDate || s > meta.maxDate) {
    state.historyPreset = "7d";
    return presetDaysRange(7);
  }
  if (s < meta.minDate) s = meta.minDate;
  if (e > meta.maxDate) e = meta.maxDate;
  if (s > e) e = s;
  return { start: s, end: e };
}

function computeHistoryMetrics(hourlyRows, dailyRows) {
  const valid = [];
  for (const h of hourlyRows || []) {
    if (isFiniteNum(h.actual_ckwh) && isFiniteNum(h.predicted_ckwh)) {
      valid.push({
        actual: Number(h.actual_ckwh),
        pred: Number(h.predicted_ckwh),
        lead: isFiniteNum(h.lead_hours) ? Number(h.lead_hours) : null,
      });
    }
  }
  const n = valid.length;
  if (n === 0) {
    return {
      evaluated_hours: 0,
      mae_ckwh: null,
      rmse_ckwh: null,
      bias_ckwh: null,
      r2: null,
      daily_avg_mae_ckwh: null,
      avg_lead_hours: null,
    };
  }

  let sumAbs = 0;
  let sumSq = 0;
  let sumDiff = 0;
  let sumAct = 0;
  let leadSum = 0;
  let leadCount = 0;

  for (const r of valid) {
    const diff = r.pred - r.actual;
    sumAbs += Math.abs(diff);
    sumSq += diff * diff;
    sumDiff += diff;
    sumAct += r.actual;
    if (r.lead !== null) {
      leadSum += r.lead;
      leadCount++;
    }
  }

  let r2 = null;
  if (n >= 2) {
    const meanAct = sumAct / n;
    let ssTot = 0;
    for (const r of valid) {
      const d = r.actual - meanAct;
      ssTot += d * d;
    }
    if (ssTot > 0) {
      r2 = 1 - sumSq / ssTot;
    }
  }

  const fullDayDiffs = [];
  const allDayDiffs = [];
  for (const d of dailyRows || []) {
    if (isFiniteNum(d.error_avg_ckwh)) {
      const absErr = Math.abs(Number(d.error_avg_ckwh));
      allDayDiffs.push(absErr);
      if (Number(d.hours || 0) >= 12) {
        fullDayDiffs.push(absErr);
      }
    }
  }
  const dailyDiffs = fullDayDiffs.length ? fullDayDiffs : allDayDiffs;
  const dailyAvgMae = dailyDiffs.length
    ? dailyDiffs.reduce((s, v) => s + v, 0) / dailyDiffs.length
    : null;

  return {
    evaluated_hours: n,
    mae_ckwh: sumAbs / n,
    rmse_ckwh: Math.sqrt(sumSq / n),
    bias_ckwh: sumDiff / n,
    r2,
    daily_avg_mae_ckwh: dailyAvgMae,
    avg_lead_hours: leadCount ? leadSum / leadCount : null,
  };
}

function getDayOfWeek(dateStr) {
  const [y, m, d] = dateStr.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d)).getUTCDay();
}

function isWeekendDate(dateStr) {
  const dow = getDayOfWeek(dateStr);
  return dow === 0 || dow === 6;
}

function formatDateWithWeekday(dateStr) {
  if (!dateStr) return "N/A";
  return `${dateStr} (${WEEKDAY_SHORT[getDayOfWeek(dateStr)]})`;
}

function getWeekdayLong(dateStr) {
  if (!dateStr || dateStr.length < 10) return "";
  return WEEKDAY_LONG[getDayOfWeek(dateStr.slice(0, 10))];
}

function formatLeadTime(hours) {
  if (!isFiniteNum(hours)) return "N/A";
  return `${Math.max(0, Math.round(Number(hours)))}h`;
}

function resolveHolidayMap(zone, rawHolidays, dates) {
  if (rawHolidays && typeof rawHolidays === "object") {
    return rawHolidays;
  }
  const map = {};
  const z = (zone || "").toLowerCase();
  const zFixed = FIXED_BALTIC_HOLIDAYS[z] || {};
  for (const d of dates || []) {
    const mmdd = d.slice(5, 10);
    const name = zFixed[mmdd] || FIXED_BALTIC_HOLIDAYS.common[mmdd];
    if (name) map[d] = name;
  }
  return map;
}

function buildArchivedDailyPredictions(historyDoc) {
  const result = new Map();
  const horizons = (historyDoc && historyDoc.horizons) || {};
  const byHorizonDate = {};

  for (const hKey of ARCHIVE_TABLE_PRIORITY) {
    const hData = horizons[hKey];
    const dateMap = new Map();
    if (hData && Array.isArray(hData.hourly)) {
      for (const row of hData.hourly) {
        if (!isFiniteNum(row.predicted_ckwh) || !row.local_time) continue;
        const d = row.local_time.slice(0, 10);
        if (!dateMap.has(d)) dateMap.set(d, []);
        dateMap.get(d).push(row);
      }
    }
    byHorizonDate[hKey] = dateMap;
  }

  const allDates = new Set();
  for (const hKey of ARCHIVE_TABLE_PRIORITY) {
    for (const d of byHorizonDate[hKey].keys()) allDates.add(d);
  }

  for (const date of allDates) {
    let chosenKey = null;
    let chosenRows = null;
    for (const hKey of ARCHIVE_TABLE_PRIORITY) {
      const rows = byHorizonDate[hKey].get(date);
      if (rows && rows.length >= 12) {
        chosenKey = hKey;
        chosenRows = rows;
        break;
      }
    }
    if (!chosenRows) {
      for (const hKey of ARCHIVE_TABLE_PRIORITY) {
        const rows = byHorizonDate[hKey].get(date);
        if (rows && rows.length > 0) {
          chosenKey = hKey;
          chosenRows = rows;
          break;
        }
      }
    }
    if (!chosenRows) continue;

    const preds = chosenRows.map((r) => Number(r.predicted_ckwh));
    const leads = chosenRows.map((r) => r.lead_hours).filter(isFiniteNum).map(Number);
    result.set(date, {
      predAvg: preds.reduce((s, v) => s + v, 0) / preds.length,
      predMin: Math.min(...preds),
      predMax: Math.max(...preds),
      spikeHours: chosenRows.filter((r) => r.spike_risk).length,
      leadHours: leads.length ? leads.reduce((s, v) => s + v, 0) / leads.length : null,
      horizon: chosenKey,
      hours: chosenRows.length,
    });
  }

  return result;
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

function computeYAxisScale(vals) {
  const rawMin = vals.length ? Math.min(...vals) : 0;
  const rawMax = vals.length ? Math.max(...vals) : 20;
  const baseMin = rawMin < 0 ? rawMin : 0;
  const baseMax = rawMax > 0 ? rawMax : 0;
  const span = baseMax - baseMin;

  let step = 50;
  if (span <= 10) step = 1;
  else if (span <= 60) step = 5;
  else if (span <= 120) step = 10;
  else if (span <= 240) step = 20;

  const yMin = baseMin < 0 ? Math.floor(baseMin / step) * step : 0;
  let yMax = baseMax > 0 ? Math.ceil(baseMax / step) * step : 0;
  if (yMin === yMax) yMax = yMin + step;

  return { yMin, yMax, step };
}

function buildInteractiveChart(points, container, options = {}) {
  if (!points || !points.length) return;

  const compact = isCompactViewport();
  const width = compact ? 440 : 1080;
  const height = compact ? 240 : 310;
  const pad = compact
    ? { top: 14, right: 16, bottom: 26, left: 30 }
    : { top: 20, right: 28, bottom: 34, left: 52 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const fontSize = "11";
  const yLabelOffset = compact ? 5 : 8;
  const minLabelGap = compact ? 46 : 42;
  const dotRadius = compact ? 3 : 3.5;

  const vals = [];
  for (const p of points) {
    if (isFiniteNum(p.actual_ckwh)) vals.push(Number(p.actual_ckwh));
    if (isFiniteNum(p.predicted_ckwh)) vals.push(Number(p.predicted_ckwh));
    if (isFiniteNum(p.predicted_unscaled_ckwh)) vals.push(Number(p.predicted_unscaled_ckwh));
  }
  const { yMin, yMax, step } = computeYAxisScale(vals);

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
    preserveAspectRatio: "xMidYMid meet",
  });

  // Weekend & public holiday background shading (drawn behind gridlines & series)
  const holidayMap = options.holidays || {};
  const holidayBands = [];
  let runStart = 0;
  while (runStart < points.length) {
    const runDate = points[runStart].local_time.slice(0, 10);
    let runEnd = runStart;
    while (runEnd + 1 < points.length && points[runEnd + 1].local_time.slice(0, 10) === runDate) {
      runEnd++;
    }
    const isHoliday = Boolean(holidayMap[runDate]);
    const isWeekend = isWeekendDate(runDate);
    if (isHoliday || isWeekend) {
      const x1 = xOf(runStart);
      const x2 = runEnd + 1 < points.length ? xOf(runEnd + 1) : width - pad.right;
      const rectW = Math.max(0, x2 - x1);
      if (rectW > 0) {
        if (isHoliday) holidayBands.push({ x: x1, width: rectW });
        el(
          "rect",
          {
            x: x1.toFixed(2),
            y: pad.top,
            width: rectW.toFixed(2),
            height: plotH,
            fill: isHoliday ? "rgba(244, 63, 94, 0.13)" : "rgba(148, 163, 184, 0.08)",
          },
          svg
        );
      }
    }
    runStart = runEnd + 1;
  }

  let holidayGridGroup = null;
  if (holidayBands.length > 0) {
    const clipId = `holiday-clip-${++chartClipSeq}`;
    const defs = el("defs", {}, svg);
    const clipPath = el("clipPath", { id: clipId }, defs);
    for (const band of holidayBands) {
      el(
        "rect",
        {
          x: band.x.toFixed(2),
          y: pad.top,
          width: band.width.toFixed(2),
          height: plotH,
        },
        clipPath
      );
    }
    holidayGridGroup = el("g", { "clip-path": `url(#${clipId})` }, null);
  }

  // Horizontal grid lines & integer Y ticks (zero-anchored unless negatives present)
  for (let v = yMin; v <= yMax; v += step) {
    const y = yOf(v);
    const lineAttrs = {
      x1: pad.left,
      y1: y,
      x2: width - pad.right,
      y2: y,
      stroke: "rgba(148, 163, 184, 0.14)",
    };
    const holidayLineAttrs = {
      x1: pad.left,
      y1: y,
      x2: width - pad.right,
      y2: y,
      stroke: "#4c3148",
    };
    if (v === 0) {
      if (yMin < 0) {
        lineAttrs.stroke = "rgba(148, 163, 184, 0.38)";
        lineAttrs["stroke-dasharray"] = "4,4";
        holidayLineAttrs.stroke = "#7c4968";
        holidayLineAttrs["stroke-dasharray"] = "4,4";
      } else {
        lineAttrs.stroke = "rgba(148, 163, 184, 0.28)";
        holidayLineAttrs.stroke = "#6c4460";
      }
    }
    el("line", lineAttrs, svg);
    if (holidayGridGroup) {
      el("line", holidayLineAttrs, holidayGridGroup);
    }
    const label = el(
      "text",
      {
        x: pad.left - yLabelOffset,
        y: y + 4,
        "text-anchor": "end",
        fill: "#94a3b8",
        "font-size": fontSize,
      },
      svg
    );
    label.textContent = String(v);
  }

  // X midnight ticks aligned directly with their vertical grid lines
  const midnightIndices = [];
  points.forEach((p, i) => {
    if (p.local_time.slice(11) === "00:00") {
      midnightIndices.push(i);
    }
  });

  const labelStride = compact
    ? midnightIndices.length > 18
      ? 4
      : midnightIndices.length > 9
        ? 2
        : 1
    : midnightIndices.length > 20
      ? 3
      : midnightIndices.length > 10
        ? 2
        : 1;
  let lastLabelX = -Infinity;

  if (midnightIndices.length > 0) {
    midnightIndices.forEach((ptIdx, k) => {
      const d = points[ptIdx].local_time.slice(0, 10);
      const x = xOf(ptIdx);
      el(
        "line",
        {
          x1: x,
          y1: pad.top,
          x2: x,
          y2: height - pad.bottom,
          stroke: "rgba(148, 163, 184, 0.10)",
        },
        svg
      );
      if (holidayGridGroup) {
        el(
          "line",
          {
            x1: x,
            y1: pad.top,
            x2: x,
            y2: height - pad.bottom,
            stroke: "#422b40",
          },
          holidayGridGroup
        );
      }
      if (k % labelStride === 0 && x - lastLabelX >= minLabelGap) {
        const lbl = el(
          "text",
          {
            x,
            y: height - (compact ? 7 : 10),
            "text-anchor": "middle",
            fill: "#94a3b8",
            "font-size": fontSize,
          },
          svg
        );
        lbl.textContent = d.slice(5);
        lastLabelX = x;
      }
    });
  } else {
    const x = pad.left;
    const lbl = el(
      "text",
      {
        x,
        y: height - (compact ? 7 : 10),
        "text-anchor": "middle",
        fill: "#94a3b8",
        "font-size": fontSize,
      },
      svg
    );
    lbl.textContent = points[0].local_time.slice(5, 10);
  }

  if (holidayGridGroup) {
    svg.appendChild(holidayGridGroup);
  }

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
          r: dotRadius,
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

    if (compact) {
      const px = clientX - rect.left;
      const tipW = tooltip.offsetWidth;
      const maxLeft = Math.max(0, rect.width - tipW);
      const leftPos = Math.min(maxLeft, Math.max(0, px - tipW / 2));
      tooltip.style.left = `${leftPos}px`;
    } else {
      const px = clientX - rect.left;
      const py = clientY - rect.top;
      const leftPos =
        px + 14 + tooltip.offsetWidth > rect.width ? px - tooltip.offsetWidth - 14 : px + 14;
      const maxTop = Math.max(4, rect.height - tooltip.offsetHeight - 4);
      const topPos = Math.min(maxTop, Math.max(4, py - 24));
      tooltip.style.left = `${Math.max(4, leftPos)}px`;
      tooltip.style.top = `${topPos}px`;
    }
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
  svg.addEventListener("touchcancel", hideTooltip);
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
    meta.innerHTML =
      `Updated ${esc(genLocal)} (${esc(tz)}) &middot; ` +
      `${esc(state.forecast.unit || "c/kWh")} ex-VAT`;
  } else if (state.index) {
    meta.innerHTML =
      `Updated ${esc(formatUtcShort(state.index.generated_at))} &middot; ` +
      `${esc(state.index.unit || "c/kWh")} ex-VAT`;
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
    currentHour && isFiniteNum(currentHour.actual_ckwh) ? "Actual" : "Predicted";

  // Group hourly rows by local date for daily status and stats
  const dayBuckets = new Map();
  for (const h of hourly) {
    if (!dayBuckets.has(h.local_date)) dayBuckets.set(h.local_date, []);
    dayBuckets.get(h.local_date).push(h);
  }

  const allLocalDates = Array.from(dayBuckets.keys()).sort((a, b) => a.localeCompare(b));
  const holidayMap = resolveHolidayMap(state.zone, fc.holidays, allLocalDates);
  const archivedDaily = buildArchivedDailyPredictions(state.history);
  const genMs = Date.parse(fc.generated_at);

  const dailySummary = [];
  for (const date of allLocalDates) {
    const rows = dayBuckets.get(date);
    const actualVals = rows.map((r) => r.actual_ckwh).filter(isFiniteNum).map(Number);
    const unpubRows = rows.filter((r) => !isFiniteNum(r.actual_ckwh));
    const predRows = unpubRows.filter((r) => isFiniteNum(r.predicted_ckwh));
    const predVals = predRows.map((r) => Number(r.predicted_ckwh));
    const spikeCount = unpubRows.filter((r) => r.spike_risk).length;
    const status =
      actualVals.length === rows.length && rows.length > 0
        ? "Actual"
        : actualVals.length > 0
          ? "Partial"
          : "Forecast";

    let predAvg = predVals.length ? predVals.reduce((s, v) => s + v, 0) / predVals.length : null;
    let predMin = predVals.length ? Math.min(...predVals) : null;
    let predMax = predVals.length ? Math.max(...predVals) : null;
    let spikeHours = predVals.length ? spikeCount : null;
    let leadHours = null;
    let leadSource = null;

    if (status === "Actual") {
      const arch = archivedDaily.get(date);
      if (arch) {
        predAvg = arch.predAvg;
        predMin = arch.predMin;
        predMax = arch.predMax;
        spikeHours = arch.spikeHours;
        leadHours = arch.leadHours;
        leadSource = arch.horizon;
      }
    } else if (predRows.length > 0 && Number.isFinite(genMs)) {
      const leads = predRows.map((r) => Math.max(0, (r.timestamp_ms - genMs) / 3600000));
      leadHours = leads.reduce((s, v) => s + v, 0) / leads.length;
      leadSource = "live";
    }

    dailySummary.push({
      date,
      hours: rows.length,
      actualCount: actualVals.length,
      status,
      actualAvg: actualVals.length ? actualVals.reduce((s, v) => s + v, 0) / actualVals.length : null,
      predAvg,
      predMin,
      predMax,
      leadHours,
      leadSource,
      spikeHours,
      holidayName: holidayMap[date] || null,
      isWeekend: isWeekendDate(date),
    });
  }

  const todayRow = dailySummary.find((d) => d.date === todayLocal);
  const tomorrowRow = dailySummary.find((d) => d.date === tomorrowLocal);

  const futureRows = hourly.filter(
    (h) =>
      h.timestamp_ms >= nowMs &&
      (isFiniteNum(h.actual_ckwh) || isFiniteNum(h.predicted_ckwh))
  );
  const effectivePrice = (h) =>
    isFiniteNum(h.actual_ckwh) ? Number(h.actual_ckwh) : Number(h.predicted_ckwh);
  const futureEffVals = futureRows.map(effectivePrice);
  const forecastAvg = futureEffVals.length
    ? futureEffVals.reduce((s, v) => s + v, 0) / futureEffVals.length
    : null;

  let peakRow = null;
  let peakVal = null;
  for (const h of futureRows) {
    const val = effectivePrice(h);
    if (!peakRow || val > peakVal) {
      peakRow = h;
      peakVal = val;
    }
  }
  const totalFutureSpikes = futureRows.filter((h) => !isFiniteNum(h.actual_ckwh) && h.spike_risk).length;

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
    ? tomorrowRow.status === "Forecast"
      ? "Predicted"
      : tomorrowRow.status
    : "No data";

  const hasWeekend = allLocalDates.some((d) => isWeekendDate(d) && !holidayMap[d]);
  const hasHoliday = allLocalDates.some((d) => Boolean(holidayMap[d]));
  const shadingLegend =
    (hasWeekend
      ? '<span class="legend-item"><span class="swatch-weekend"></span>Weekend</span>'
      : "") +
    (hasHoliday
      ? '<span class="legend-item"><span class="swatch-holiday"></span>Holiday</span>'
      : "");

  const card = document.createElement("section");
  card.className = "zone-card";
  card.innerHTML = `
    <div class="zone-header">
      <h2>7-Day Forecast</h2>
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
        <div class="metric-sub">${esc(todaySub)}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Tomorrow Avg</div>
        <div class="metric-value">${fmt(tomorrowVal, 2, " c/kWh")}</div>
        <div class="metric-sub">${esc(tomorrowSub)}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">7-Day Avg</div>
        <div class="metric-value">${fmt(forecastAvg, 2, " c/kWh")}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">7-Day Peak</div>
        <div class="metric-value">${peakRow ? fmt(peakVal, 2, " c/kWh") : "N/A"}</div>
        <div class="metric-sub">${peakRow ? esc(peakRow.local_time.slice(5)) : "No upcoming data"}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Spike-Risk Hours</div>
        <div class="metric-value">${totalFutureSpikes}</div>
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
      ${shadingLegend}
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
            <th>Lead Time</th>
            <th>Spike Hrs</th>
          </tr>
        </thead>
        <tbody id="tbody-current"></tbody>
      </table>
    </div>
  `;
  parent.appendChild(card);

  const chartPoints = hourly.map((h) =>
    isFiniteNum(h.actual_ckwh)
      ? { ...h, predicted_ckwh: null, predicted_unscaled_ckwh: null, spike_risk: false }
      : h
  );

  buildInteractiveChart(chartPoints, card.querySelector("#chart-current"), {
    nowMs,
    holidays: holidayMap,
    renderTooltip: (h) => {
      const weekdayLine = `<div class="tooltip-day">${esc(getWeekdayLong(h.local_date))}</div>`;
      const hName = holidayMap[h.local_date];
      const holidayLine = hName
        ? `<div class="tooltip-holiday">${esc(hName)}</div>`
        : "";
      const priceLines = isFiniteNum(h.actual_ckwh)
        ? `<div>Actual: <strong>${fmt(h.actual_ckwh, 2, " c/kWh")}</strong></div>`
        : `<div>Predicted: <strong>${fmt(h.predicted_ckwh, 2, " c/kWh")}</strong></div>` +
          `<div>Unscaled: ${fmt(h.predicted_unscaled_ckwh, 2, " c/kWh")}</div>`;
      return (
        `<div><strong>${esc(h.local_time)}</strong></div>` +
        weekdayLine +
        holidayLine +
        priceLines +
        `<div>Wind: ${fmt(h.baltic_wind_mw, 0, " MW")} | Hydro: ${fmt(h.hydro_lv_mw, 0, " MW")}</div>`
      );
    },
  });

  const tbody = card.querySelector("#tbody-current");
  for (const d of dailySummary) {
    const tr = document.createElement("tr");
    if (d.holidayName) tr.className = "row-holiday";
    else if (d.isWeekend) tr.className = "row-weekend";

    const statusCls = d.status.toLowerCase();
    const dateTitle = d.holidayName ? ` title="${esc(d.holidayName)}"` : "";
    let leadTitle = "";
    if (isFiniteNum(d.leadHours)) {
      const desc =
        d.leadSource === "live"
          ? `Current forecast run (avg ${Number(d.leadHours).toFixed(1)}h ahead)`
          : `Archived ${d.leadSource} prediction (avg ${Number(d.leadHours).toFixed(1)}h ahead)`;
      leadTitle = ` title="${esc(desc)}"`;
    }
    const spikeCell = d.spikeHours === null ? "N/A" : String(d.spikeHours);

    tr.innerHTML = `
      <td${dateTitle}>${esc(formatDateWithWeekday(d.date))}</td>
      <td><span class="status-badge ${statusCls}">${esc(d.status)}</span></td>
      <td>${fmt(d.actualAvg)}</td>
      <td>${fmt(d.predAvg)}</td>
      <td>${fmt(d.predMin)}</td>
      <td>${fmt(d.predMax)}</td>
      <td${leadTitle}>${esc(formatLeadTime(d.leadHours))}</td>
      <td>${spikeCell}</td>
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
        <h2>Past Predictions vs. Actual</h2>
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
      const activeCls = k === activeKey ? " active" : "";
      return `
        <button type="button" class="pill-btn${activeCls}" data-horizon="${esc(k)}">
          ${esc(spec.label || k)}
        </button>
      `;
    })
    .join("");

  const tz = hist.timezone || ZONE_FALLBACK_TZ[state.zone];
  const histHourly = (hData && hData.hourly) || [];
  const histDaily = (hData && hData.daily) || [];
  const dateMeta = computeHistoryDateMeta(histHourly, tz);
  const dateRange = resolveHistoryDateRange(dateMeta);
  state.historyDateStart = dateRange.start;
  state.historyDateEnd = dateRange.end;

  const filteredHourly =
    dateRange.start && dateRange.end
      ? histHourly.filter((h) => {
          if (!h.local_time) return false;
          const d = h.local_time.slice(0, 10);
          return d >= dateRange.start && d <= dateRange.end;
        })
      : histHourly;
  const filteredDaily =
    dateRange.start && dateRange.end
      ? histDaily.filter((d) => d.date >= dateRange.start && d.date <= dateRange.end)
      : histDaily;
  const filteredMetrics = computeHistoryMetrics(filteredHourly, filteredDaily);
  const filteredEvaluated = Number(filteredMetrics.evaluated_hours || 0);

  const histDates = Array.from(
    new Set(
      filteredHourly.map((h) => (h.local_time ? h.local_time.slice(0, 10) : "")).filter(Boolean)
    )
  );
  const histHolidays = resolveHolidayMap(state.zone, hist.holidays, histDates);

  let bodyHtml = "";
  if (evaluated > 0) {
    const presetSpecs = [
      { key: "7d", label: "7d" },
      { key: "14d", label: "14d" },
      { key: "all", label: "All" },
    ];
    const presetPillsHtml = presetSpecs
      .map((p) => {
        const activeCls = state.historyPreset === p.key ? " active" : "";
        return `<button type="button" class="pill-btn${activeCls}" data-range-preset="${p.key}">${p.label}</button>`;
      })
      .join("");

    const filtersHtml = `
      <div class="history-filters" aria-label="Past predictions date filter">
        <div class="pill-group history-presets" id="history-presets">
          ${presetPillsHtml}
        </div>
        <div class="date-range-group">
          <input
            type="date"
            class="date-input"
            id="history-date-start"
            value="${esc(dateRange.start || "")}"
            min="${esc(dateMeta.minDate || "")}"
            max="${esc(dateMeta.maxDate || "")}"
            aria-label="Start date"
          />
          <span class="date-sep" aria-hidden="true">&ndash;</span>
          <input
            type="date"
            class="date-input"
            id="history-date-end"
            value="${esc(dateRange.end || "")}"
            min="${esc(dateMeta.minDate || "")}"
            max="${esc(dateMeta.maxDate || "")}"
            aria-label="End date"
          />
        </div>
      </div>
    `;

    if (filteredEvaluated > 0) {
      const hasHistWeekend = histDates.some((d) => isWeekendDate(d) && !histHolidays[d]);
      const hasHistHoliday = histDates.some((d) => Boolean(histHolidays[d]));
      const histShadingLegend =
        (hasHistWeekend
          ? '<span class="legend-item"><span class="swatch-weekend"></span>Weekend</span>'
          : "") +
        (hasHistHoliday
          ? '<span class="legend-item"><span class="swatch-holiday"></span>Holiday</span>'
          : "");

      bodyHtml = `
        ${filtersHtml}
        <div class="metrics-grid">
          <div class="metric-box">
            <div class="metric-label">Hourly MAE</div>
            <div class="metric-value">${fmt(filteredMetrics.mae_ckwh, 2, " c/kWh")}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Hourly RMSE</div>
            <div class="metric-value">${fmt(filteredMetrics.rmse_ckwh, 2, " c/kWh")}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Daily Avg MAE</div>
            <div class="metric-value">${fmt(filteredMetrics.daily_avg_mae_ckwh, 2, " c/kWh")}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Bias (Pred-Act)</div>
            <div class="metric-value">${fmtSigned(filteredMetrics.bias_ckwh, 2, " c/kWh")}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Hourly R²</div>
            <div class="metric-value">${fmt(filteredMetrics.r2, 3)}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Avg Lead Time</div>
            <div class="metric-value">${fmt(filteredMetrics.avg_lead_hours, 1, " h")}</div>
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
          ${histShadingLegend}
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
      bodyHtml = `
        ${filtersHtml}
        <div class="empty-state">
          <strong>No evaluated predictions in the selected date range.</strong>
          Try expanding the date filter or selecting a preset above.
        </div>
      `;
    }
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
      <h2>Past Predictions vs. Actual</h2>
      <div class="pill-group" id="horizon-switcher" aria-label="Forecast horizon selector">
        ${pillsHtml}
      </div>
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
    card.querySelectorAll("#history-presets .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.getAttribute("data-range-preset");
        if (preset && preset !== state.historyPreset) {
          state.historyPreset = preset;
          renderAll();
        }
      });
    });

    const startInput = card.querySelector("#history-date-start");
    const endInput = card.querySelector("#history-date-end");
    const applyDateInputChange = (changed) => {
      let nextStart = startInput ? startInput.value : dateRange.start;
      let nextEnd = endInput ? endInput.value : dateRange.end;
      if (!nextStart || !nextEnd) {
        if (startInput) startInput.value = dateRange.start || "";
        if (endInput) endInput.value = dateRange.end || "";
        return;
      }
      if (dateMeta.minDate && nextStart < dateMeta.minDate) nextStart = dateMeta.minDate;
      if (dateMeta.maxDate && nextStart > dateMeta.maxDate) nextStart = dateMeta.maxDate;
      if (dateMeta.minDate && nextEnd < dateMeta.minDate) nextEnd = dateMeta.minDate;
      if (dateMeta.maxDate && nextEnd > dateMeta.maxDate) nextEnd = dateMeta.maxDate;
      if (nextStart > nextEnd) {
        if (changed === "start") nextEnd = nextStart;
        else nextStart = nextEnd;
      }
      state.historyPreset = "custom";
      state.historyDateStart = nextStart;
      state.historyDateEnd = nextEnd;
      renderAll();
    };
    if (startInput) startInput.addEventListener("change", () => applyDateInputChange("start"));
    if (endInput) endInput.addEventListener("change", () => applyDateInputChange("end"));
  }

  if (evaluated > 0 && filteredEvaluated > 0) {
    buildInteractiveChart(filteredHourly, card.querySelector("#chart-history"), {
      holidays: histHolidays,
      renderTooltip: (h) => {
        const localDate = h.local_time ? h.local_time.slice(0, 10) : "";
        const weekdayLine = localDate
          ? `<div class="tooltip-day">${esc(getWeekdayLong(localDate))}</div>`
          : "";
        const hName = histHolidays[localDate];
        const holidayLine = hName
          ? `<div class="tooltip-holiday">${esc(hName)}</div>`
          : "";
        const issuedText = h.issued_at
          ? `${formatUtcShort(h.issued_at)} (${fmt(h.lead_hours, 1, "h")} ahead)`
          : "No archived forecast";
        return (
          `<div><strong>${esc(h.local_time)}</strong></div>` +
          weekdayLine +
          holidayLine +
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
    for (const d of filteredDaily) {
      const tr = document.createElement("tr");
      const hName = histHolidays[d.date];
      if (hName) tr.className = "row-holiday";
      else if (isWeekendDate(d.date)) tr.className = "row-weekend";

      let cls = "near";
      if (isFiniteNum(d.error_avg_ckwh)) {
        if (Number(d.error_avg_ckwh) > 1.5) cls = "pos";
        else if (Number(d.error_avg_ckwh) < -1.5) cls = "neg";
      }
      const dateTitle = hName ? ` title="${esc(hName)}"` : "";
      tr.innerHTML = `
        <td${dateTitle}>${esc(formatDateWithWeekday(d.date))}</td>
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

  if (typeof window.matchMedia === "function") {
    const mq = window.matchMedia(COMPACT_MEDIA_QUERY);
    const onBreakpointChange = () => {
      if (state.forecast) renderAll();
    };
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", onBreakpointChange);
    } else if (typeof mq.addListener === "function") {
      mq.addListener(onBreakpointChange);
    }
  }

  loadZone(state.zone);
});
