const GAUGE_ARC_LENGTH = 270.18;

const PRESETS = {
  sample: {
    gender: "Female",
    SeniorCitizen: 0,
    Partner: "Yes",
    Dependents: "No",
    tenure: 1,
    PhoneService: "No",
    MultipleLines: "No phone service",
    InternetService: "DSL",
    OnlineSecurity: "No",
    OnlineBackup: "Yes",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "No",
    StreamingMovies: "No",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check",
    MonthlyCharges: 29.85,
    TotalCharges: 29.85,
  },
  low: {
    gender: "Male",
    SeniorCitizen: 0,
    Partner: "Yes",
    Dependents: "Yes",
    tenure: 64,
    PhoneService: "Yes",
    MultipleLines: "Yes",
    InternetService: "DSL",
    OnlineSecurity: "Yes",
    OnlineBackup: "Yes",
    DeviceProtection: "Yes",
    TechSupport: "Yes",
    StreamingTV: "No",
    StreamingMovies: "No",
    Contract: "Two year",
    PaperlessBilling: "No",
    PaymentMethod: "Bank transfer (automatic)",
    MonthlyCharges: 68.4,
    TotalCharges: 4377.6,
  },
  high: {
    gender: "Female",
    SeniorCitizen: 1,
    Partner: "No",
    Dependents: "No",
    tenure: 2,
    PhoneService: "Yes",
    MultipleLines: "Yes",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "Yes",
    StreamingMovies: "Yes",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check",
    MonthlyCharges: 99.65,
    TotalCharges: 199.3,
  },
};

const INTERNET_ADDONS = [
  "OnlineSecurity",
  "OnlineBackup",
  "DeviceProtection",
  "TechSupport",
  "StreamingTV",
  "StreamingMovies",
];

// State for batch scoring
let batchRows = [];
let batchColumns = [];
let batchFilter = "all";
let batchSortDesc = true;

// DOM helpers
const $ = (id) => document.getElementById(id);

function showError(msg) {
  $("errorMessage").textContent = msg;
  $("errorBanner").classList.remove("hidden");
}

function clearError() {
  $("errorBanner").classList.add("hidden");
  $("errorMessage").textContent = "";
}

// Health check
async function checkHealth() {
  const pill = $("apiStatus");
  const text = $("apiStatusText");
  try {
    const res = await fetch("/health", { cache: "no-store" });
    if (res.ok) {
      pill.classList.remove("offline");
      pill.classList.add("online");
      text.textContent = "API Online";
      return;
    }
    throw new Error("Non-OK response");
  } catch {
    pill.classList.remove("online");
    pill.classList.add("offline");
    text.textContent = "API Offline";
  }
}

// Tabs
function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".view").forEach((view) => {
    view.classList.toggle("active", view.id === `view-${tabName}`);
  });
  clearError();
}

// Service dependency sync
function syncPhoneDependency() {
  const phone = $("PhoneService").value;
  const multi = $("MultipleLines");
  if (phone === "No") {
    multi.value = "No phone service";
    multi.disabled = true;
  } else {
    multi.disabled = false;
    if (multi.value === "No phone service") {
      multi.value = "No";
    }
  }
}

function syncInternetDependencies() {
  const net = $("InternetService").value;
  INTERNET_ADDONS.forEach((id) => {
    const el = $(id);
    if (net === "No") {
      el.value = "No internet service";
      el.disabled = true;
    } else {
      el.disabled = false;
      if (el.value === "No internet service") {
        el.value = "No";
      }
    }
  });
}

// Derived feature readout
function getDerivedValues() {
  const tenure = Math.max(0, Number($("tenure").value) || 0);
  const monthly = Math.max(0, Number($("MonthlyCharges").value) || 0);
  const total = Math.max(0, Number($("TotalCharges").value) || 0);
  const tenureYears = tenure / 12;
  const spendPerMonth = tenure > 0 ? total / tenure : monthly;
  return { tenure, monthly, total, tenureYears, spendPerMonth };
}

function updateDerivedReadout() {
  const { tenureYears, spendPerMonth } = getDerivedValues();
  $("tenureYearsReadout").textContent = `${tenureYears.toFixed(2)} yrs`;
  $("derivedTenureYears").textContent = tenureYears.toFixed(4);
  $("derivedSpendPerMonth").textContent = `$${spendPerMonth.toFixed(2)}`;
}

// Read form into API payload
function buildCustomerPayload() {
  const { tenure, monthly, total, tenureYears, spendPerMonth } = getDerivedValues();
  return {
    customer: {
      gender: $("gender").value,
      SeniorCitizen: Number($("SeniorCitizen").value),
      Partner: $("Partner").value,
      Dependents: $("Dependents").value,
      tenure,
      PhoneService: $("PhoneService").value,
      MultipleLines: $("MultipleLines").value,
      InternetService: $("InternetService").value,
      OnlineSecurity: $("OnlineSecurity").value,
      OnlineBackup: $("OnlineBackup").value,
      DeviceProtection: $("DeviceProtection").value,
      TechSupport: $("TechSupport").value,
      StreamingTV: $("StreamingTV").value,
      StreamingMovies: $("StreamingMovies").value,
      Contract: $("Contract").value,
      PaperlessBilling: $("PaperlessBilling").value,
      PaymentMethod: $("PaymentMethod").value,
      MonthlyCharges: monthly,
      TotalCharges: total,
      tenure_years: tenureYears,
      spend_per_month: spendPerMonth,
    },
  };
}

function applyCustomerToForm(data) {
  const fieldIds = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    ...INTERNET_ADDONS,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
  ];

  fieldIds.forEach((id) => {
    if (data[id] !== undefined && data[id] !== null && $(id)) {
      $(id).value = String(data[id]);
    }
  });

  $("tenureRange").value = Math.min(72, Math.max(0, Number(data.tenure) || 0));
  syncPhoneDependency();
  syncInternetDependencies();
  updateDerivedReadout();
  $("rawRequest").textContent = JSON.stringify(buildCustomerPayload(), null, 2);
}

// Risk helpers
function getRiskMeta(prob) {
  if (prob >= 0.65) {
    return {
      key: "high",
      label: "High Risk",
      color: "#dc2626",
      badgeClass: "risk-high",
      verdictClass: "verdict-high",
    };
  }
  if (prob >= 0.35) {
    return {
      key: "med",
      label: "Medium Risk",
      color: "#d97706",
      badgeClass: "risk-med",
      verdictClass: "verdict-med",
    };
  }
  return {
    key: "low",
    label: "Low Risk",
    color: "#059669",
    badgeClass: "risk-low",
    verdictClass: "verdict-low",
  };
}

function buildSignals(c) {
  const signals = [];

  if (c.Contract === "Month-to-month") {
    signals.push({ kind: "risk", text: "Month-to-month contract increases switching flexibility." });
  } else if (c.Contract === "Two year" || c.Contract === "One year") {
    signals.push({ kind: "safe", text: `${c.Contract} contract supports stronger retention.` });
  }

  if (c.tenure <= 6) {
    signals.push({ kind: "risk", text: `Very short tenure (${c.tenure} mo) — early lifecycle churn risk.` });
  } else if (c.tenure >= 36) {
    signals.push({ kind: "safe", text: `Established customer (${c.tenure} mo tenure).` });
  }

  if (c.PaymentMethod === "Electronic check") {
    signals.push({ kind: "risk", text: "Electronic check payment is correlated with higher churn." });
  } else if (c.PaymentMethod.includes("automatic")) {
    signals.push({ kind: "safe", text: `Automatic billing (${c.PaymentMethod}) reduces friction.` });
  }

  if (c.InternetService === "Fiber optic" && c.TechSupport === "No") {
    signals.push({ kind: "risk", text: "Fiber optic plan without Tech Support add-on." });
  }

  if (c.OnlineSecurity === "Yes") {
    signals.push({ kind: "safe", text: "Online Security add-on increases service stickiness." });
  }

  if (c.MonthlyCharges >= 85) {
    signals.push({ kind: "risk", text: `High monthly spend ($${Number(c.MonthlyCharges).toFixed(2)}/mo).` });
  }

  if (signals.length === 0) {
    signals.push({ kind: "neutral", text: "Balanced customer profile with no extreme risk indicators." });
  }

  return signals.slice(0, 4);
}

function renderPrediction(payload, result) {
  const prob = Number(result.churn_probability);
  const pct = (prob * 100).toFixed(1);
  const meta = getRiskMeta(prob);

  const arc = $("gaugeArc");
  const offset = GAUGE_ARC_LENGTH * (1 - Math.min(1, Math.max(0, prob)));
  arc.style.strokeDashoffset = String(offset);
  arc.style.stroke = meta.color;

  $("probValue").textContent = `${pct}%`;

  const badge = $("riskBadge");
  badge.className = `risk-badge ${meta.badgeClass}`;
  badge.textContent = meta.label;

  const verdictBox = $("verdictBox");
  verdictBox.className = `verdict-box ${meta.verdictClass}`;
  if (result.churn_prediction === "Yes") {
    $("verdictTitle").textContent = "Likely to Churn";
    $("verdictDesc").textContent = `The model predicts this customer will churn (${pct}% probability). Consider targeted retention outreach.`;
  } else {
    $("verdictTitle").textContent = "Likely to Stay";
    $("verdictDesc").textContent = `The model predicts this customer will remain active (${pct}% churn probability).`;
  }

  const signals = buildSignals(payload.customer);
  $("factorsList").innerHTML = signals
    .map((s) => `<li class="factor-item factor-${s.kind}">${escapeHtml(s.text)}</li>`)
    .join("");

  $("rawRequest").textContent = JSON.stringify(payload, null, 2);
  $("rawResponse").textContent = JSON.stringify(result, null, 2);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setButtonLoading(btn, loading) {
  btn.disabled = loading;
  const spinner = btn.querySelector(".spinner");
  if (spinner) {
    spinner.classList.toggle("hidden", !loading);
  }
}

// Single Prediction Submit
async function handlePredictSubmit(e) {
  e.preventDefault();
  clearError();

  const btn = $("predictBtn");
  const payload = buildCustomerPayload();
  setButtonLoading(btn, true);

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `Prediction failed (${res.status})`);
    }
    renderPrediction(payload, data);
  } catch (err) {
    showError(err.message || "Could not connect to the prediction API.");
  } finally {
    setButtonLoading(btn, false);
  }
}

// Batch Scoring
async function runBatchScoring({ useSample = false, file = null }) {
  clearError();
  const sampleBtn = $("loadSampleBtn");
  setButtonLoading(sampleBtn, useSample);

  try {
    let res;
    if (useSample) {
      res = await fetch("/predict-batch?sample=1", { method: "POST" });
    } else {
      const formData = new FormData();
      formData.append("file", file);
      res = await fetch("/predict-batch", {
        method: "POST",
        body: formData,
      });
    }

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `Batch scoring failed (${res.status})`);
    }

    batchRows = data.rows || [];
    batchColumns = data.columns || [];
    renderBatchSummary(data.summary);
    renderBatchTable();

    $("batchResults").classList.remove("hidden");
    $("downloadCsvBtn").classList.remove("hidden");
  } catch (err) {
    showError(err.message || "Batch scoring failed.");
  } finally {
    setButtonLoading(sampleBtn, false);
  }
}

function renderBatchSummary(summary) {
  const total = summary.total || 0;
  $("kpiTotal").textContent = total.toLocaleString();
  $("kpiChurnCount").textContent = (summary.churn_count || 0).toLocaleString();
  $("kpiChurnRate").textContent = `${((summary.churn_rate || 0) * 100).toFixed(1)}%`;
  $("kpiAvgProb").textContent = `${((summary.avg_probability || 0) * 100).toFixed(1)}%`;

  const low = summary.risk_counts?.low || 0;
  const med = summary.risk_counts?.medium || 0;
  const high = summary.risk_counts?.high || 0;

  $("distLowCount").textContent = low;
  $("distMedCount").textContent = med;
  $("distHighCount").textContent = high;

  const denom = total || 1;
  $("distLowBar").style.width = `${(low / denom) * 100}%`;
  $("distMedBar").style.width = `${(med / denom) * 100}%`;
  $("distHighBar").style.width = `${(high / denom) * 100}%`;
}

function renderBatchTable() {
  const query = $("tableSearch").value.trim().toLowerCase();

  let filtered = batchRows.map((row, idx) => ({ row, idx })).filter(({ row }) => {
    const prob = Number(row.churn_probability) || 0;
    if (batchFilter === "churn" && row.churn_prediction !== "Yes") return false;
    if (batchFilter === "high" && prob < 0.65) return false;
    if (batchFilter === "low" && prob >= 0.35) return false;

    if (query) {
      const hay = [
        row.customerID,
        row.Contract,
        row.PaymentMethod,
        row.InternetService,
        row.churn_prediction,
      ]
        .join(" ")
        .toLowerCase();
      if (!hay.includes(query)) return false;
    }
    return true;
  });

  filtered.sort((a, b) => {
    const pa = Number(a.row.churn_probability) || 0;
    const pb = Number(b.row.churn_probability) || 0;
    return batchSortDesc ? pb - pa : pa - pb;
  });

  $("sortIndicator").textContent = batchSortDesc ? "↓" : "↑";
  $("tableCount").textContent = `Showing ${filtered.length} of ${batchRows.length} customers`;

  const tbody = $("batchTableBody");
  if (filtered.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:#64748b;padding:24px;">No matching customers found.</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered
    .map(({ row, idx }) => {
      const prob = Number(row.churn_probability) || 0;
      const pct = (prob * 100).toFixed(1);
      const meta = getRiskMeta(prob);
      const id = row.customerID || `Row #${idx + 1}`;
      const monthly = row.MonthlyCharges != null ? `$${Number(row.MonthlyCharges).toFixed(2)}` : "—";
      const tenure = row.tenure != null ? `${row.tenure} mo` : "—";
      const predBadge =
        row.churn_prediction === "Yes"
          ? `<span class="risk-badge risk-high">Churn</span>`
          : `<span class="risk-badge risk-low">Stay</span>`;

      return `
        <tr>
          <td><strong>${escapeHtml(id)}</strong></td>
          <td>${escapeHtml(row.Contract ?? "—")}</td>
          <td>${escapeHtml(tenure)}</td>
          <td>${escapeHtml(row.InternetService ?? "—")}</td>
          <td>${escapeHtml(monthly)}</td>
          <td>${predBadge}</td>
          <td>
            <div class="prob-cell">
              <div class="prob-track">
                <div class="prob-fill" style="width:${Math.min(100, prob * 100)}%;background:${meta.color};"></div>
              </div>
              <span>${pct}%</span>
            </div>
          </td>
          <td>
            <button type="button" class="inspect-btn" data-row-idx="${idx}">Inspect</button>
          </td>
        </tr>
      `;
    })
    .join("");
}

function downloadScoredCsv() {
  if (!batchRows.length || !batchColumns.length) return;
  const escapeCsv = (val) => {
    const str = val === null || val === undefined ? "" : String(val);
    if (/[",\n\r]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };

  const lines = [batchColumns.map(escapeCsv).join(",")];
  batchRows.forEach((row) => {
    lines.push(batchColumns.map((col) => escapeCsv(row[col])).join(","));
  });

  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "scored_customers.csv";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

// Initialize
document.addEventListener("DOMContentLoaded", () => {
  checkHealth();
  setInterval(checkHealth, 30000);

  // Tab navigation
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("errorClose").addEventListener("click", clearError);

  // Presets
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = PRESETS[btn.dataset.preset];
      if (preset) {
        applyCustomerToForm(preset);
        $("predictForm").requestSubmit();
      }
    });
  });

  // Sync tenure slider & input
  $("tenureRange").addEventListener("input", (e) => {
    $("tenure").value = e.target.value;
    updateDerivedReadout();
  });
  $("tenure").addEventListener("input", (e) => {
    const val = Math.min(72, Math.max(0, Number(e.target.value) || 0));
    $("tenureRange").value = val;
    updateDerivedReadout();
  });

  $("MonthlyCharges").addEventListener("input", updateDerivedReadout);
  $("TotalCharges").addEventListener("input", updateDerivedReadout);
  $("autoCalcTotal").addEventListener("click", () => {
    const tenure = Math.max(0, Number($("tenure").value) || 0);
    const monthly = Math.max(0, Number($("MonthlyCharges").value) || 0);
    $("TotalCharges").value = (tenure * monthly).toFixed(2);
    updateDerivedReadout();
  });

  $("PhoneService").addEventListener("change", syncPhoneDependency);
  $("InternetService").addEventListener("change", syncInternetDependencies);

  $("predictForm").addEventListener("submit", handlePredictSubmit);

  // Batch upload interactions
  const dropzone = $("dropzone");
  const fileInput = $("csvFileInput");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer.files?.[0];
    if (file) runBatchScoring({ file });
  });
  fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) runBatchScoring({ file });
    fileInput.value = "";
  });

  $("loadSampleBtn").addEventListener("click", () => runBatchScoring({ useSample: true }));
  $("downloadCsvBtn").addEventListener("click", downloadScoredCsv);
  $("tableSearch").addEventListener("input", renderBatchTable);
  $("sortProbBtn").addEventListener("click", () => {
    batchSortDesc = !batchSortDesc;
    renderBatchTable();
  });
  document.querySelectorAll(".pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      batchFilter = pill.dataset.filter;
      renderBatchTable();
    });
  });

  $("batchTableBody").addEventListener("click", (e) => {
    const btn = e.target.closest(".inspect-btn");
    if (!btn) return;
    const row = batchRows[Number(btn.dataset.rowIdx)];
    if (!row) return;
    applyCustomerToForm(row);
    switchTab("single");
    window.scrollTo({ top: 0, behavior: "smooth" });
    $("predictForm").requestSubmit();
  });

  // Initial state + score sample input once on load for immediate visual feedback
  applyCustomerToForm(PRESETS.sample);
  $("predictForm").requestSubmit();
});
