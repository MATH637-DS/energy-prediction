const buildings = {
  classroom: "Gore Hall · Classroom",
  residence: "Brown Hall · Residence",
  laboratory: "Building X · Laboratory",
  recreation: "Lil Bob Gym · Recreation",
  library: "Morris Library · Library",
};

const elements = {
  building: document.querySelector("#building-select"),
  buildingPhotos: document.querySelectorAll(".building-photo img"),
  buildingCaption: document.querySelector(".building-photo figcaption"),
  historyRange: document.querySelector("#history-range"),
  forecastHorizon: document.querySelector("#forecast-horizon"),
  forecastHorizonOutput: document.querySelector("#forecast-horizon-output"),
  forecastStatus: document.querySelector("#forecast-status"),
  updated: document.querySelector("#updated-at"),
  latestReading: document.querySelector("#latest-reading"),
  latestReadingTime: document.querySelector("#latest-reading-time"),
  latestSubmission: document.querySelector("#latest-submission"),
  latestSubmissionTime: document.querySelector("#latest-submission-time"),
  nextDeadline: document.querySelector("#next-deadline"),
  deadlineNote: document.querySelector("#deadline-note"),
  collectionResult: document.querySelector("#collection-result"),
  submissionResult: document.querySelector("#submission-result"),
  statusUpdated: document.querySelector("#status-updated"),
  problemSummary: document.querySelector("#problem-summary"),
  recentProblems: document.querySelector("#recent-problems"),
  recentEmpty: document.querySelector("#recent-empty"),
  errorJob: document.querySelector("#error-job"),
  errorSearch: document.querySelector("#error-search"),
  errorCount: document.querySelector("#error-count"),
  errorRows: document.querySelector("#error-rows"),
  historyChart: document.querySelector("#history-chart"),
  historyTooltip: document.querySelector("#history-tooltip"),
  historyEmpty: document.querySelector("#history-empty"),
  observedToggle: document.querySelector("#observed-toggle"),
  accepted6Toggle: document.querySelector("#accepted-6-toggle"),
  accepted24Toggle: document.querySelector("#accepted-24-toggle"),
  acceptedRows: document.querySelector("#accepted-rows"),
  acceptedFilter: document.querySelector("#accepted-filter"),
  acceptedCount: document.querySelector("#accepted-count"),
  acceptedMore: document.querySelector("#accepted-more"),
  evaluationPeriod: document.querySelector("#evaluation-period"),
  overallMae: document.querySelector("#overall-mae"),
  overallRmse: document.querySelector("#overall-rmse"),
  coverage: document.querySelector("#coverage"),
  coverageCount: document.querySelector("#coverage-count"),
  scoredCount: document.querySelector("#scored-count"),
  performanceRows: document.querySelector("#performance-rows"),
  breakdownRows: document.querySelector("#breakdown-rows"),
  matchedCount: document.querySelector("#matched-count"),
  horizon6Mae: document.querySelector("#horizon-6-mae"),
  horizon6Rmse: document.querySelector("#horizon-6-rmse"),
  horizon6Coverage: document.querySelector("#horizon-6-coverage"),
  horizon6Count: document.querySelector("#horizon-6-count"),
  horizon24Mae: document.querySelector("#horizon-24-mae"),
  horizon24Rmse: document.querySelector("#horizon-24-rmse"),
  horizon24Coverage: document.querySelector("#horizon-24-coverage"),
  horizon24Count: document.querySelector("#horizon-24-count"),
  error: document.querySelector("#page-error"),
};

const svgNamespace = "http://www.w3.org/2000/svg";
const snapshotStaleAfterMs = 2 * 60 * 60 * 1000;
const acceptedPageSize = 50;
let acceptedLimit = acceptedPageSize;
let errorRows = null;
const errorTime = new Intl.DateTimeFormat(undefined, {
  year: "numeric", month: "short", day: "numeric",
  hour: "numeric", minute: "2-digit", second: "2-digit",
  timeZone: "America/New_York", timeZoneName: "short",
});
const dateFormatter = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
  timeZone: "America/New_York",
});
const easternFormatter = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
  timeZone: "America/New_York",
  timeZoneName: "short",
});
let dashboardData;
let historyGraphState = {
  points: [],
  crosshairX: null,
  crosshairY: null,
  selectionMarker: null,
  selectedPoint: null,
};

function formatTime(value) {
  return dateFormatter.format(new Date(value));
}

function formatEasternTime(value) {
  return easternFormatter.format(new Date(value));
}

function formatDemand(value) {
  return Number.isFinite(value) ? `${value.toFixed(1)} kW` : "—";
}

function formatAge(timestamp) {
  const minutes = Math.max(
    0,
    Math.floor((Date.now() - Date.parse(timestamp)) / 60000),
  );
  if (minutes < 60) return `${minutes} min old`;
  const hours = Math.floor(minutes / 60);
  const remainingMinutes = minutes % 60;
  return remainingMinutes
    ? `${hours}h ${remainingMinutes}m old`
    : `${hours}h old`;
}

function setEmptyRows(body, columnCount, message) {
  const row = document.createElement("tr");
  const cell = document.createElement("td");
  cell.colSpan = columnCount;
  cell.className = "empty-row";
  cell.textContent = message;
  row.append(cell);
  body.replaceChildren(row);
}

function addTableRow(body, values) {
  const row = document.createElement("tr");
  for (const value of values) {
    const cell = document.createElement("td");
    cell.textContent = value;
    row.append(cell);
  }
  body.append(row);
}

function appendSvg(chart, tag, attributes) {
  const node = document.createElementNS(svgNamespace, tag);
  for (const [key, value] of Object.entries(attributes)) {
    node.setAttribute(key, value);
  }
  chart.append(node);
  return node;
}

function renderChart(chart, empty, rows, valueKey, options = {}) {
  const overlays = options.overlays || [];
  const timeKey = options.timeKey || "timestamp";
  const visibleRows = options.showObservedDemand ? rows : [];
  const points = [
    ...visibleRows.map((row) => ({
      row,
      timestamp: Date.parse(row[timeKey]),
      value: row[valueKey],
      kind: "Observed demand",
      markerClass: "graph-selection-marker-observed",
    })),
    ...overlays.flatMap((overlay) =>
      overlay.rows.map((row) => ({
        row,
        timestamp: Date.parse(row[overlay.timeKey]),
        value: row[overlay.valueKey],
        kind: `${row.horizon_hours}-hour accepted forecast`,
        markerClass: `graph-selection-marker-accepted-${row.horizon_hours}h`,
      })),
    ),
    ...(options.modelRows || []).map((row) => ({
      row,
      timestamp: Date.parse(row.target_time),
      value: row.demand_kw,
      kind: `Ridge model forecast · ${row.horizon_hours} hours ahead`,
      markerClass: "graph-selection-marker-model",
    })),
  ].sort((left, right) => left.timestamp - right.timestamp);
  chart.replaceChildren();
  historyGraphState = {
    points: [],
    crosshairX: null,
    crosshairY: null,
    selectionMarker: null,
    selectedPoint: null,
  };
  elements.historyTooltip.hidden = true;
  empty.hidden = points.length > 0;
  chart.setAttribute(
    "aria-label",
    `${options.label}, ${visibleRows.length} observations and ${points.length - visibleRows.length} forecasts; vertical line marks now`,
  );
  if (points.length === 0) return;

  const width = 900;
  const height = 320;
  const padding = { top: 16, right: 18, bottom: 38, left: 58 };
  const values = points.map((point) => point.value);
  const timestamps = points.map((point) => point.timestamp);
  const nowTimestamp = Date.now();
  const firstTime = Math.min(timestamps[0], nowTimestamp);
  const lastTime = Math.max(timestamps[timestamps.length - 1], nowTimestamp);
  const timeSpan = lastTime - firstTime;
  const low = Math.min(...values);
  const high = Math.max(...values);
  const spread = high - low || Math.max(high * 0.1, 1);
  const minValue = Math.max(0, low - spread * 0.15);
  const maxValue = high + spread * 0.15;
  const x = (timestamp) => {
    const position = timeSpan ? (timestamp - firstTime) / timeSpan : 0.5;
    return padding.left + position * (width - padding.left - padding.right);
  };
  const y = (value) =>
    padding.top +
    ((maxValue - value) / (maxValue - minValue)) *
      (height - padding.top - padding.bottom);
  appendSvg(chart, "rect", {
    x: padding.left,
    y: padding.top,
    width: width - padding.left - padding.right,
    height: height - padding.top - padding.bottom,
    class: "chart-hit-area",
  });

  for (let index = 0; index <= 4; index += 1) {
    const value = minValue + ((maxValue - minValue) * index) / 4;
    const lineY = y(value);
    appendSvg(chart, "line", {
      x1: padding.left,
      x2: width - padding.right,
      y1: lineY,
      y2: lineY,
      class: "grid-line",
    });
    const label = appendSvg(chart, "text", {
      x: padding.left - 10,
      y: lineY + 4,
      "text-anchor": "end",
      class: "axis-label",
    });
    label.textContent = value.toFixed(0);
  }

  if (visibleRows.length > 0) {
    const linePoints = visibleRows.map(
      (row) => `${x(Date.parse(row[timeKey]))},${y(row[valueKey])}`,
    );
    appendSvg(chart, "polyline", {
      points: linePoints.join(" "),
      class: "history-line",
    });
  }
  if (visibleRows.length === 1) {
    appendSvg(chart, "circle", {
      cx: x(Date.parse(visibleRows[0][timeKey])),
      cy: y(visibleRows[0][valueKey]),
      r: 4,
      class: "history-point",
    });
  }

  // Rows with null demand were dropped, so a jump in horizon_hours is a gap:
  // start a new segment there instead of drawing a line across it.
  const modelSegments = [];
  let previousHorizon = null;
  for (const row of options.modelRows || []) {
    if (previousHorizon === null || row.horizon_hours - previousHorizon > 1) {
      modelSegments.push([]);
    }
    modelSegments[modelSegments.length - 1].push(row);
    previousHorizon = row.horizon_hours;
  }
  for (const segment of modelSegments) {
    if (segment.length === 1) {
      appendSvg(chart, "circle", {
        cx: x(Date.parse(segment[0].target_time)),
        cy: y(segment[0].demand_kw),
        r: 4,
        class: "model-forecast-point",
      });
    } else {
      appendSvg(chart, "polyline", {
        points: segment
          .map((row) => `${x(Date.parse(row.target_time))},${y(row.demand_kw)}`)
          .join(" "),
        class: "model-forecast-line",
      });
    }
  }

  const axisTimes = [
    ...new Set([firstTime, firstTime + timeSpan / 2, lastTime]),
  ];
  for (const index of axisTimes.keys()) {
    const label = appendSvg(chart, "text", {
      x: x(axisTimes[index]),
      y: height - 8,
      "text-anchor":
        index === 0
          ? "start"
          : index === axisTimes.length - 1
            ? "end"
            : "middle",
      class: "axis-label",
    });
    label.textContent = formatTime(new Date(axisTimes[index]).toISOString());
  }

  for (const overlay of overlays) {
    const rowsByHorizon = new Map();
    for (const row of overlay.rows) {
      const horizonRows = rowsByHorizon.get(row.horizon_hours) || [];
      horizonRows.push(row);
      rowsByHorizon.set(row.horizon_hours, horizonRows);
    }

    for (const [horizon, horizonRows] of rowsByHorizon) {
      let segment = [];
      let previousTimestamp = null;
      const drawSegment = () => {
        if (segment.length === 1) {
          const row = segment[0];
          appendSvg(chart, "circle", {
            cx: x(Date.parse(row[overlay.timeKey])),
            cy: y(row[overlay.valueKey]),
            r: 3,
            class: `graph-selection-marker-accepted-${horizon}h`,
          });
          return;
        }
        if (!segment.length) return;
        appendSvg(chart, "polyline", {
          points: segment
            .map(
              (row) =>
                `${x(Date.parse(row[overlay.timeKey]))},${y(row[overlay.valueKey])}`,
            )
            .join(" "),
          class: "history-forecast-line",
          "data-horizon": horizon,
        });
      };

      for (const row of horizonRows.sort(
        (left, right) =>
          Date.parse(left[overlay.timeKey]) - Date.parse(right[overlay.timeKey]),
      )) {
        const timestamp = Date.parse(row[overlay.timeKey]);
        if (
          previousTimestamp !== null &&
          timestamp - previousTimestamp > 60 * 60 * 1000
        ) {
          drawSegment();
          segment = [];
        }
        segment.push(row);
        previousTimestamp = timestamp;
      }
      drawSegment();
    }

  }

  const nowX = x(nowTimestamp);
  appendSvg(chart, "line", {
    x1: nowX,
    x2: nowX,
    y1: padding.top,
    y2: height - padding.bottom,
    class: "now-line",
  });
  const nowLabel = appendSvg(chart, "text", {
    x: nowX + (nowX >= width - padding.right - 32 ? -4 : 4),
    y: padding.top + 10,
    "text-anchor": nowX >= width - padding.right - 32 ? "end" : "start",
    class: "now-label",
  });
  nowLabel.textContent = "Now";

  const plottedPoints = points.map((point) => ({
    ...point,
    x: x(point.timestamp),
    y: y(point.value),
  }));
  const crosshairX = appendSvg(chart, "line", {
    x1: 0,
    x2: 0,
    y1: padding.top,
    y2: height - padding.bottom,
    class: "graph-crosshair",
    display: "none",
  });
  const crosshairY = appendSvg(chart, "line", {
    x1: padding.left,
    x2: width - padding.right,
    y1: 0,
    y2: 0,
    class: "graph-crosshair",
    display: "none",
  });
  const selectionMarker = appendSvg(chart, "circle", {
    cx: 0,
    cy: 0,
    r: 6,
    class: "graph-selection-marker",
    display: "none",
  });
  historyGraphState = {
    points: plottedPoints,
    crosshairX,
    crosshairY,
    selectionMarker,
    selectedPoint: null,
  };
}

function keepSelectionMarkerCircular(point) {
  const transform = elements.historyChart.getScreenCTM();
  if (!transform) return;

  const scaleX = Math.hypot(transform.a, transform.b);
  const scaleY = Math.hypot(transform.c, transform.d);
  if (scaleX === 0 || scaleY === 0) return;

  historyGraphState.selectionMarker.setAttribute(
    "transform",
    `translate(${point.x} ${point.y}) scale(${1 / scaleX} ${1 / scaleY}) translate(${-point.x} ${-point.y})`,
  );
}

function updateHistorySelection(index) {
  const point = historyGraphState.points[index];
  if (!point) return;

  historyGraphState.selectedPoint = point;
  historyGraphState.crosshairX.setAttribute("x1", point.x);
  historyGraphState.crosshairX.setAttribute("x2", point.x);
  historyGraphState.crosshairY.setAttribute("y1", point.y);
  historyGraphState.crosshairY.setAttribute("y2", point.y);
  historyGraphState.selectionMarker.setAttribute("cx", point.x);
  historyGraphState.selectionMarker.setAttribute("cy", point.y);
  historyGraphState.selectionMarker.setAttribute(
    "class",
    `graph-selection-marker ${point.markerClass}`,
  );
  keepSelectionMarkerCircular(point);
  for (const marker of [
    historyGraphState.crosshairX,
    historyGraphState.crosshairY,
    historyGraphState.selectionMarker,
  ]) {
    marker.removeAttribute("display");
  }
  elements.historyTooltip.textContent = `${point.kind} · ${formatEasternTime(
    new Date(point.timestamp).toISOString(),
  )} · ${formatDemand(point.value)}`;
  elements.historyTooltip.hidden = false;
}

function clearHistorySelection() {
  historyGraphState.selectedPoint = null;
  for (const marker of [
    historyGraphState.crosshairX,
    historyGraphState.crosshairY,
    historyGraphState.selectionMarker,
  ]) {
    marker?.setAttribute("display", "none");
  }
  elements.historyTooltip.hidden = true;
}

function nearestHistoryPoint(event) {
  const chart = elements.historyChart;
  const transform = chart.getScreenCTM();
  if (!transform || historyGraphState.points.length === 0) return -1;

  const cursor = chart.createSVGPoint();
  cursor.x = event.clientX;
  cursor.y = event.clientY;
  const position = cursor.matrixTransform(transform.inverse());
  let nearestIndex = -1;
  let nearestDistance = 42;
  historyGraphState.points.forEach((point, index) => {
    const distance = Math.hypot(position.x - point.x, position.y - point.y);
    if (distance < nearestDistance) {
      nearestDistance = distance;
      nearestIndex = index;
    }
  });
  return nearestIndex;
}

elements.historyChart.addEventListener("pointermove", (event) => {
  const index = nearestHistoryPoint(event);
  if (index >= 0) {
    updateHistorySelection(index);
  } else {
    clearHistorySelection();
  }
});

elements.historyChart.addEventListener("pointerleave", () => {
  clearHistorySelection();
});

window.addEventListener("resize", () => {
  if (historyGraphState.selectedPoint) {
    keepSelectionMarkerCircular(historyGraphState.selectedPoint);
  }
});

function getHistoryRows() {
  const buildingId = elements.building.value;
  const rows = dashboardData.historical_demand
    .filter(
      (row) =>
        row.building_id === buildingId &&
        Number.isFinite(row.demand_kw) &&
        Number.isFinite(Date.parse(row.timestamp)),
    )
    .sort((left, right) => Date.parse(left.timestamp) - Date.parse(right.timestamp));

  if (elements.historyRange.value === "all" || rows.length === 0) return rows;
  const hours = Number(elements.historyRange.value);
  const cutoff = Date.parse(rows[rows.length - 1].timestamp) - hours * 60 * 60 * 1000;
  return rows.filter((row) => Date.parse(row.timestamp) >= cutoff);
}

function getHistoricalForecastRows(historyRows) {
  if (historyRows.length === 0) return [];
  const firstTime = Date.parse(historyRows[0].timestamp);
  const lastTime = Date.parse(historyRows[historyRows.length - 1].timestamp);
  return dashboardData.accepted_forecasts
    .filter(
      (row) =>
        row.building_id === elements.building.value &&
        Number.isFinite(row.prediction_kw) &&
        Number.isFinite(row.actual_kw) &&
        ((row.horizon_hours === 6 && elements.accepted6Toggle.checked) ||
          (row.horizon_hours === 24 && elements.accepted24Toggle.checked)) &&
        Number.isFinite(Date.parse(row.target_time)),
    )
    .filter((row) => {
      const targetTime = Date.parse(row.target_time);
      return targetTime >= firstTime && targetTime <= lastTime;
    })
    .sort(
      (left, right) =>
        Date.parse(left.target_time) - Date.parse(right.target_time),
    );
}

function getModelForecastRows() {
  const curve = dashboardData.model_curve;
  const generatedAt = Date.parse(curve?.generated_at);
  const isStale =
    Number.isFinite(generatedAt) &&
    Date.now() - generatedAt > snapshotStaleAfterMs;
  const selectedHorizon = Number(elements.forecastHorizon.value);
  const availableRows = Array.isArray(curve?.forecasts)
    ? curve.forecasts.filter(
        (row) =>
          row.building === elements.building.value &&
          Number.isInteger(row.horizon_hours) &&
          row.horizon_hours >= 1 &&
          row.horizon_hours <= 168 &&
          Number.isFinite(row.demand_kw) &&
          Number.isFinite(Date.parse(row.target_time)),
      )
    : [];
  const rows = availableRows
    .filter((row) => row.horizon_hours <= selectedHorizon)
    .sort((left, right) => left.horizon_hours - right.horizon_hours);

  elements.forecastHorizon.disabled = availableRows.length === 0;
  elements.forecastHorizonOutput.textContent =
    selectedHorizon === 168
      ? "1 week (168 hours)"
      : `${selectedHorizon} ${selectedHorizon === 1 ? "hour" : "hours"}`;
  elements.forecastStatus.classList.toggle("is-stale", isStale);
  if (!curve) {
    elements.forecastStatus.textContent = "Model forecast curve is not available yet.";
  } else if (availableRows.length === 0) {
    elements.forecastStatus.textContent =
      "No model forecast values are available for this building.";
  } else if (rows.length === 0) {
    elements.forecastStatus.textContent =
      `No model forecast values are available within ${selectedHorizon} hours.`;
  } else {
    elements.forecastStatus.textContent = `Ridge forecast generated ${formatEasternTime(curve.generated_at)} · ${rows.length} hourly values shown.`;
  }
  if (isStale) {
    elements.forecastStatus.textContent +=
      " Warning: this curve is more than 2 hours old.";
  }
  return rows;
}

function renderSystemStatus() {
  const status = dashboardData.system_status;
  const latestReading = status.latest_collected_reading;
  if (latestReading && latestReading.timestamp) {
    const demand = latestReading.demand_kw?.[elements.building.value];
    elements.latestReading.textContent = formatDemand(demand);
    elements.latestReadingTime.textContent = `${formatTime(
      latestReading.timestamp,
    )} · ${formatAge(latestReading.timestamp)}`;
    elements.latestReadingTime.classList.toggle(
      "is-stale",
      Date.now() - Date.parse(latestReading.timestamp) > 60 * 60 * 1000,
    );
  } else {
    elements.latestReading.textContent = "—";
    elements.latestReadingTime.textContent = "No reading available";
    elements.latestReadingTime.classList.remove("is-stale");
  }

  const submission = status.latest_accepted_submission;
  if (submission) {
    elements.latestSubmission.textContent = "Accepted";
    elements.latestSubmissionTime.textContent = submission.accepted_at
      ? formatTime(submission.accepted_at)
      : "Acceptance time unavailable";
  } else {
    elements.latestSubmission.textContent = "—";
    elements.latestSubmissionTime.textContent = "No accepted submission";
  }

  if (status.next_submission_deadline) {
    elements.nextDeadline.textContent = formatEasternTime(
      status.next_submission_deadline,
    );
    elements.deadlineNote.textContent = Date.parse(status.next_submission_deadline) <= Date.now()
      ? "Deadline passed · Awaiting next update"
      : "Submission window closes · Eastern Time";
  } else {
    elements.nextDeadline.textContent = "—";
    elements.deadlineNote.textContent = "No deadline available";
  }
}

function errorCells(entry) {
  const details = [];
  if (entry.http_status >= 400) details.push(`HTTP ${entry.http_status}`);
  if (entry.error) details.push(entry.error);
  const attempts = entry.errors ?? [];
  for (const reason of new Set(attempts)) {
    const count = attempts.filter((value) => value === reason).length;
    details.push(count > 1 ? `${reason} (×${count})` : reason);
  }
  if (entry.origin_time) details.push(`Round ${formatEasternTime(entry.origin_time)}`);
  return [
    errorTime.format(new Date(entry.logged_at)),
    entry.job,
    entry.outcome === "accepted" ? "Recovered" : "Failed",
    details.join(" · ") || "No details recorded",
  ];
}

function renderErrorHistory() {
  const job = elements.errorJob.value;
  const query = elements.errorSearch.value.trim().toLowerCase();
  const rows = errorRows?.filter((cells) =>
    (job === "all" || cells[1] === job) && cells.join(" ").toLowerCase().includes(query)
  );
  elements.errorJob.disabled = elements.errorSearch.disabled = !errorRows?.length;
  elements.errorCount.textContent = rows ? `${rows.length} OF ${errorRows.length} RUNS` : "UNAVAILABLE";
  if (!rows?.length) {
    const message = !errorRows
      ? "Full error history is unavailable until the server publishes its log."
      : errorRows.length ? "No errors match these filters." : "No errors recorded in the saved logs.";
    setEmptyRows(elements.errorRows, 4, message);
    return;
  }
  elements.errorRows.replaceChildren();
  for (const cells of rows) addTableRow(elements.errorRows, cells);
}

elements.errorJob.addEventListener("change", renderErrorHistory);
elements.errorSearch.addEventListener("input", renderErrorHistory);

function renderJobStatus(status) {
  const generated = Date.parse(status?.generated_at);
  const available = Number.isFinite(generated) && !status.error;
  const stale = available && Date.now() - generated > snapshotStaleAfterMs;
  elements.statusUpdated.textContent = available
    ? `Checked ${formatEasternTime(generated)}${stale ? " · Over 2 hours old" : ""}`
    : "Server status unavailable";
  elements.statusUpdated.classList.toggle("is-stale", !available || stale);

  for (const [unit, element] of [
    ["energy-collect", elements.collectionResult],
    ["energy-submit", elements.submissionResult],
  ]) {
    const job = available ? status.jobs?.[unit] : null;
    const result = job?.result;
    element.textContent = result === "success" ? "Successful" : result ? `Failed (${result})` : "Unknown";
    element.classList.toggle("is-stale", result !== "success" || stale);
    element.title = job?.last_run ? `Last run ${job.last_run}` : "";
  }

  // Earlier server snapshots have only a limited list of recent problems.
  // Never present that subset as a complete archive.
  const history = available && Array.isArray(status.error_history) ? status.error_history : null;
  errorRows = history?.map(errorCells) ?? null;
  renderErrorHistory();
  const list = elements.recentProblems;
  list.replaceChildren();
  const summary = elements.problemSummary;
  summary.classList.remove("is-stale");
  summary.textContent = status?.error
    ? "The server could not generate its status report."
    : "Errors in the last 24 hours · Unavailable";
  elements.recentEmpty.textContent = "Recent errors unavailable";
  if (available) {
    const problems = (history ?? [
      ...(status.collection_errors ?? []).map((entry) => ({ ...entry, job: "Collection" })),
      ...(status.recent_problems ?? [])
        .filter((entry) => entry.outcome !== "accepted" || entry.errors?.length || entry.error)
        .map((entry) => ({ ...entry, job: "Submission" })),
    ]).filter((entry) => {
      const age = generated - Date.parse(entry.logged_at);
      return age >= 0 && age <= 86400000;
    })
      .sort((a, b) => Date.parse(b.logged_at) - Date.parse(a.logged_at));
    if (history) {
      const collection = problems.filter((entry) => entry.job === "Collection").length;
      const recovered = problems.filter((entry) => entry.outcome === "accepted").length;
      const failed = problems.length - collection - recovered;
      const backups = status.submissions?.backups_last_24h ?? 0;
      summary.textContent = `Last 24 hours · Collection failures ${collection} / Submission failures ${failed} / Recovered ${recovered} / Runs using backups ${backups}`;
    } else if (Number.isInteger(status.submissions?.problems_last_24h)) {
      summary.textContent = `Last 24 hours · Collection failures ${status.collection_errors_last_24h ?? "unknown"} / Submission errors, retries or backups ${status.submissions.problems_last_24h}`;
    }
    summary.classList.toggle("is-stale", problems.length > 0);
    elements.recentEmpty.textContent = history
      ? "No errors recorded in the last 24 hours."
      : "No recent errors listed in this partial report.";
    for (const entry of problems.slice(0, 10)) {
      const item = document.createElement("li");
      item.textContent = errorCells(entry).join(" · ");
      list.append(item);
    }
  }
  list.hidden = !list.children.length;
  elements.recentEmpty.hidden = !list.hidden;
}

async function loadJobStatus() {
  // A missing or invalid server snapshot must not hide forecasts.
  try {
    const response = await fetch("./data/server-status.json", { cache: "no-store" });
    renderJobStatus(response.ok ? await response.json() : null);
  } catch {
    renderJobStatus(null);
  }
}

function targetState(row) {
  if (Number.isFinite(row.actual_kw)) return "matched";
  return row.excluded ? "excluded" : "pending";
}

function renderAcceptedForecasts() {
  const filter = elements.acceptedFilter.value;
  const accepted = dashboardData.accepted_forecasts
    .filter((row) => row.building_id === elements.building.value &&
      (filter === "all" || filter === targetState(row)))
    .sort(
      (left, right) =>
        Date.parse(right.target_time) - Date.parse(left.target_time) ||
        left.horizon_hours - right.horizon_hours,
    );

  const shown = Math.min(accepted.length, acceptedLimit);
  elements.acceptedCount.textContent = `Showing ${shown} of ${accepted.length} accepted forecasts`;
  elements.acceptedMore.hidden = shown === accepted.length;
  elements.acceptedMore.textContent = `Show ${Math.min(acceptedPageSize, accepted.length - shown)} more`;
  if (accepted.length === 0) {
    setEmptyRows(
      elements.acceptedRows,
      6,
      "No API-accepted forecasts match this selection.",
    );
    return;
  }

  elements.acceptedRows.replaceChildren();
  for (const forecast of accepted.slice(0, shown)) {
    const actual = Number.isFinite(forecast.actual_kw)
      ? formatDemand(forecast.actual_kw)
      : forecast.excluded ? "Excluded" : "Pending";
    const absoluteError = Number.isFinite(forecast.actual_kw)
      ? formatDemand(Math.abs(forecast.actual_kw - forecast.prediction_kw))
      : "—";
    addTableRow(elements.acceptedRows, [
      formatEasternTime(forecast.target_time),
      `${forecast.horizon_hours} hours`,
      forecast.accepted_at ? formatEasternTime(forecast.accepted_at) : "—",
      formatDemand(forecast.prediction_kw),
      actual,
      absoluteError,
    ]);
  }
}

function formatCoverage(value) {
  return Number.isFinite(value) && value >= 0 && value <= 1
    ? `${(value * 100).toFixed(1)}%`
    : "—";
}

function renderHorizonSummary(horizon, summary) {
  const prefix = `horizon${horizon}`;
  const mae = elements[`${prefix}Mae`];
  const rmse = elements[`${prefix}Rmse`];
  const coverage = elements[`${prefix}Coverage`];
  const count = elements[`${prefix}Count`];
  mae.textContent = formatDemand(summary?.mae_kw);
  rmse.textContent = formatDemand(summary?.rmse_kw);
  coverage.textContent = formatCoverage(summary?.coverage);
  const submitted = summary?.submitted_predictions;
  const eligible = summary?.eligible_predictions;
  count.textContent =
    Number.isInteger(submitted) && Number.isInteger(eligible)
      ? `${submitted} submitted / ${eligible} eligible`
      : "Counts unavailable";
}

function renderBreakdown(performance) {
  const breakdown = performance?.by_building_horizon;
  const note = elements.matchedCount;
  note.classList.remove("is-stale");
  if (!breakdown || !Object.keys(breakdown).length) {
    note.textContent = "";
    setEmptyRows(elements.breakdownRows, 7, "No receipt breakdown is available for this snapshot.");
    return;
  }
  elements.breakdownRows.replaceChildren();
  let matched = 0;
  for (const [id, label] of Object.entries(buildings)) {
    const cells = [label];
    for (const horizon of ["6", "24"]) {
      const metrics = breakdown[id]?.[horizon];
      matched += metrics?.scored_predictions ?? 0;
      cells.push(
        Number.isFinite(metrics?.mae_kw) ? metrics.mae_kw.toFixed(2) : "—",
        Number.isFinite(metrics?.rmse_kw) ? metrics.rmse_kw.toFixed(2) : "—",
        String(metrics?.scored_predictions ?? 0),
      );
    }
    addTableRow(elements.breakdownRows, cells);
  }
  const official = performance.overall.submitted_predictions;
  note.textContent = `${matched} accepted predictions matched to usable readings in the evaluation period.`;
  if (Number.isInteger(official) && matched !== official) {
    note.textContent += ` The API scored ${official}. Receipt history or score updates may be incomplete.`;
    note.classList.add("is-stale");
  }
}

function renderPerformance() {
  const performance = dashboardData.performance;
  renderBreakdown(performance);
  if (!performance) {
    elements.evaluationPeriod.textContent = "PERIOD UNAVAILABLE";
    elements.overallMae.textContent = "—";
    elements.overallRmse.textContent = "—";
    elements.coverage.textContent = "—";
    elements.coverageCount.textContent = "No coverage data";
    elements.scoredCount.textContent = "—";
    renderHorizonSummary(6, null);
    renderHorizonSummary(24, null);
    setEmptyRows(
      elements.performanceRows,
      5,
      "Performance data will appear here when scored results are published.",
    );
    return;
  }

  const { evaluation_period: period, overall, by_horizon, by_building } = performance;
  elements.evaluationPeriod.textContent =
    period?.start && period?.end
      ? `${formatEasternTime(period.start)} – ${formatEasternTime(period.end)}`
      : "PERIOD UNAVAILABLE";
  elements.overallMae.textContent = formatDemand(overall?.mae_kw);
  elements.overallRmse.textContent = formatDemand(overall?.rmse_kw);
  elements.scoredCount.textContent = Number.isInteger(overall?.submitted_predictions)
    ? String(overall.submitted_predictions)
    : "—";
  const eligible = overall?.eligible_predictions;
  const submitted = overall?.submitted_predictions;
  elements.coverage.textContent = formatCoverage(overall?.coverage);
  if (Number.isInteger(eligible) && Number.isInteger(submitted)) {
    elements.coverageCount.textContent = `${submitted} submitted / ${eligible} eligible`;
  } else {
    elements.coverageCount.textContent = "Coverage data unavailable";
  }

  renderHorizonSummary(6, by_horizon?.["6"]);
  renderHorizonSummary(24, by_horizon?.["24"]);
  const buildingRows = Object.entries(buildings)
    .filter(([buildingId]) => by_building?.[buildingId])
    .map(([buildingId, label]) => [label, by_building[buildingId]]);
  buildingRows.push(["All buildings", overall]);
  elements.performanceRows.replaceChildren();
  for (const [buildingLabel, metric] of buildingRows) {
    addTableRow(elements.performanceRows, [
      buildingLabel,
      Number.isFinite(metric.mae_kw) ? metric.mae_kw.toFixed(2) : "—",
      Number.isFinite(metric.rmse_kw) ? metric.rmse_kw.toFixed(2) : "—",
      Number.isInteger(metric.submitted_predictions)
        ? String(metric.submitted_predictions)
        : "—",
      formatCoverage(metric.coverage),
    ]);
  }
}

function renderDemandChart() {
  const historicalRows = getHistoryRows();
  const historicalForecasts = getHistoricalForecastRows(historicalRows);
  const modelForecasts = getModelForecastRows();
  renderChart(elements.historyChart, elements.historyEmpty, historicalRows, "demand_kw", {
    label: `${buildings[elements.building.value]} observed demand`,
    overlays: [
      {
        rows: historicalForecasts,
        valueKey: "prediction_kw",
        timeKey: "target_time",
      },
    ],
    showObservedDemand: elements.observedToggle.checked,
    modelRows: modelForecasts,
  });
}

function render() {
  renderSystemStatus();
  renderDemandChart();
  renderAcceptedForecasts();
  renderPerformance();
  elements.updated.textContent = dashboardData.updated_at
    ? formatTime(dashboardData.updated_at)
    : "Waiting for data";
}

function validateData(data) {
  if (
    !data ||
    !Array.isArray(data.historical_demand) ||
    !Array.isArray(data.accepted_forecasts) ||
    !data.system_status ||
    (data.performance !== null &&
      (!data.performance ||
        !data.performance.overall ||
        typeof data.performance.overall !== "object" ||
        !data.performance.by_horizon ||
        typeof data.performance.by_horizon !== "object" ||
        !data.performance.by_building ||
        typeof data.performance.by_building !== "object"))
  ) {
    throw new Error("Forecast data does not match the dashboard data format.");
  }
}

async function loadData() {
  elements.error.hidden = true;
  loadJobStatus();
  try {
    const response = await fetch("./data/forecasts.json", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`Dashboard data request failed (${response.status}).`);
    }
    const data = await response.json();
    validateData(data);
    dashboardData = data;
    render();
  } catch (error) {
    elements.updated.textContent = "Data unavailable";
    elements.error.textContent = `Unable to load dashboard data: ${error.message}`;
    elements.error.hidden = false;
  }
}

function showBuildingPhoto() {
  const selected = elements.building.value;
  for (const photo of elements.buildingPhotos) {
    photo.hidden = photo.dataset.building !== selected;
  }
  elements.buildingCaption.textContent = buildings[selected].split(" · ")[0];
}

elements.building.addEventListener("change", showBuildingPhoto);
showBuildingPhoto();

for (const control of [elements.building, elements.acceptedFilter]) {
  control.addEventListener("change", () => {
    acceptedLimit = acceptedPageSize;
    elements.acceptedRows.closest(".table-scroll").scrollTop = 0;
    if (dashboardData) render();
  });
}
elements.acceptedMore.addEventListener("click", () => {
  acceptedLimit += acceptedPageSize;
  renderAcceptedForecasts();
});

for (const control of [
  elements.historyRange,
  elements.forecastHorizon,
  elements.observedToggle,
  elements.accepted6Toggle,
  elements.accepted24Toggle,
]) {
  control.addEventListener("change", () => {
    if (dashboardData) renderDemandChart();
  });
}
elements.forecastHorizon.addEventListener("input", () => {
  if (dashboardData) renderDemandChart();
});

document.addEventListener("visibilitychange", () => {
  if (!document.hidden) loadData();
});
window.setInterval(() => {
  if (!document.hidden) loadData();
}, 5 * 60 * 1000);
loadData();
