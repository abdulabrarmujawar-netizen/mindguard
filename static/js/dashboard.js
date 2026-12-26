/* MindGuard — Real ML Metrics Dashboard Charts (Chart.js) */

document.addEventListener("DOMContentLoaded", () => {
  const dataEl = document.getElementById("metricsJsonData");
  if (!dataEl || typeof Chart === "undefined") return;

  let metrics;
  try {
    metrics = JSON.parse(dataEl.textContent || "{}");
  } catch (err) {
    console.error("Failed to parse metrics JSON:", err);
    return;
  }

  const models = Array.isArray(metrics.models) ? metrics.models : [];
  if (models.length === 0) return;

  const labels = models.map((m) => m.name);
  const toPct = (v) => Number((Number(v) * 100).toFixed(2));

  const commonFont = {
    family: '"Plus Jakarta Sans", "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
    size: 12,
  };

  // Palette tuned for calm clinical clarity
  const palette = {
    accuracy: { bg: "rgba(15, 118, 110, 0.88)", border: "#0f766e" },
    precision: { bg: "rgba(37, 99, 235, 0.82)", border: "#2563eb" },
    recall: { bg: "rgba(217, 119, 6, 0.84)", border: "#d97706" },
    f1: { bg: "rgba(22, 163, 74, 0.84)", border: "#16a34a" },
  };

  const makeDatasets = (avgType) => {
    const suffix = avgType === "macro" ? "_macro" : "_weighted";
    return [
      {
        label: "Accuracy (%)",
        data: models.map((m) => toPct(m.accuracy)),
        backgroundColor: palette.accuracy.bg,
        borderColor: palette.accuracy.border,
        borderWidth: 1,
        borderRadius: 5,
      },
      {
        label: avgType === "macro" ? "Precision Macro (%)" : "Precision Weighted (%)",
        data: models.map((m) => toPct(m["precision" + suffix])),
        backgroundColor: palette.precision.bg,
        borderColor: palette.precision.border,
        borderWidth: 1,
        borderRadius: 5,
      },
      {
        label: avgType === "macro" ? "Recall Macro (%)" : "Recall Weighted (%)",
        data: models.map((m) => toPct(m["recall" + suffix])),
        backgroundColor: palette.recall.bg,
        borderColor: palette.recall.border,
        borderWidth: 1,
        borderRadius: 5,
      },
      {
        label: avgType === "macro" ? "F1-Score Macro (%)" : "F1-Score Weighted (%)",
        data: models.map((m) => toPct(m["f1" + suffix])),
        backgroundColor: palette.f1.bg,
        borderColor: palette.f1.border,
        borderWidth: 1,
        borderRadius: 5,
      },
    ];
  };

  // 1. Grouped Bar Chart comparing Accuracy, Precision, Recall, F1
  const compCanvas = document.getElementById("comparisonChart");
  let compChart = null;
  if (compCanvas) {
    compChart = new Chart(compCanvas, {
      type: "bar",
      data: {
        labels,
        datasets: makeDatasets("weighted"),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            position: "bottom",
            labels: { font: commonFont, usePointStyle: true, padding: 14 },
          },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(2)}%`,
            },
          },
        },
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: {
              font: commonFont,
              callback: (v) => `${v}%`,
            },
            grid: { color: "rgba(19, 42, 38, 0.08)" },
          },
          x: {
            ticks: { font: commonFont },
            grid: { display: false },
          },
        },
      },
    });
  }

  // Toggle between Weighted and Macro averaging
  document.querySelectorAll("[data-avg-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const avgType = btn.getAttribute("data-avg-toggle");
      document.querySelectorAll("[data-avg-toggle]").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      if (compChart) {
        compChart.data.datasets = makeDatasets(avgType);
        compChart.update();
      }
      document.querySelectorAll("[data-metric-mode]").forEach((cell) => {
        cell.textContent = cell.getAttribute(`data-${avgType}`) || "";
      });
    });
  });

  // 2. Class Distribution Doughnut Chart
  const distCanvas = document.getElementById("classDistChart");
  const dist = metrics.dataset?.class_distribution || {};
  if (distCanvas && Object.keys(dist).length > 0) {
    new Chart(distCanvas, {
      type: "doughnut",
      data: {
        labels: ["Low Risk", "Medium Risk", "High Risk"],
        datasets: [
          {
            data: [dist.Low || 0, dist.Medium || 0, dist.High || 0],
            backgroundColor: ["#16a34a", "#d97706", "#dc2626"],
            borderWidth: 2,
            borderColor: "#ffffff",
            hoverOffset: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "62%",
        plugins: {
          legend: {
            position: "bottom",
            labels: { font: commonFont, usePointStyle: true, padding: 14 },
          },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const total = ctx.dataset.data.reduce((a, b) => a + b, 0) || 1;
                const pct = ((ctx.parsed / total) * 100).toFixed(1);
                return `${ctx.label}: ${ctx.parsed} records (${pct}%)`;
              },
            },
          },
        },
      },
    });
  }
});
