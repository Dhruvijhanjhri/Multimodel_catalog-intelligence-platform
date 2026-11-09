const API = "http://127.0.0.1:8001";

const CATEGORY_NAMES = [
    "Electronics_Accessories",
    "Fashion_Travel",
    "Footwear",
    "Furniture",
    "Hardware_HomeImprovement",
    "Home_Kitchen"
];

let categoryChart = null;
let currentReport = null;

const $ = (id) => document.getElementById(id);

function formatPercent(value) {
    return Number.isFinite(Number(value))
        ? `${(Number(value) * 100).toFixed(2)}%`
        : "—";
}

function formatDate(value) {
    if (!value) return "—";

    const date = new Date(value);

    return Number.isNaN(date.getTime())
        ? value
        : date.toLocaleString();
}

function showError(message) {
    const element = $("pageError");
    element.textContent = message;
    element.hidden = false;
}

function clearError() {
    $("pageError").hidden = true;
    $("pageError").textContent = "";
}

async function fetchJSON(endpoint) {
    const response = await fetch(`${API}${endpoint}`);

    if (!response.ok) {
        const detail = await response.text();
        throw new Error(`${endpoint}: ${response.status} ${detail}`);
    }

    return response.json();
}

function renderReportMetadata(report) {
    $("reportId").textContent = `Report ID: ${report.report_id || "—"}`;
    $("generatedAt").textContent =
        `Generated: ${formatDate(report.generated_at)}`;

    $("modelName").textContent = report.model?.name || "—";
    $("architecture").textContent =
        report.model?.architecture || "—";
    $("device").textContent = report.model?.device || "—";
    $("checkpoint").textContent =
        report.model?.checkpoint || "—";
}

function renderAccuracy(report) {
    const validation = report.splits?.validation;
    const test = report.splits?.test;

    $("validationAccuracy").textContent =
        formatPercent(validation?.accuracy);

    $("testAccuracy").textContent =
        formatPercent(test?.accuracy);

    $("validationCount").textContent =
        `${validation?.correct ?? "—"} correct / ${validation?.total ?? "—"} samples`;

    $("testCount").textContent =
        `${test?.correct ?? "—"} correct / ${test?.total ?? "—"} samples`;
}

function renderSummaryMetrics(report) {
    const tbody = $("summaryMetrics");
    tbody.replaceChildren();

    ["validation", "test"].forEach((splitName) => {
        const split = report.splits?.[splitName];

        if (!split) return;

        ["macro", "weighted"].forEach((metricType) => {
            const metrics = split[metricType];

            if (!metrics) return;

            const row = document.createElement("tr");

            [
                splitName.charAt(0).toUpperCase() + splitName.slice(1),
                metricType.charAt(0).toUpperCase() + metricType.slice(1),
                formatPercent(metrics.precision),
                formatPercent(metrics.recall),
                formatPercent(metrics.f1_score)
            ].forEach((value) => {
                const cell = document.createElement("td");
                cell.textContent = value;
                row.appendChild(cell);
            });

            tbody.appendChild(row);
        });
    });
}

function renderCategoryMetrics(report) {
    const categories = report.splits?.test?.per_class || [];
    const tbody = $("categoryMetrics");

    tbody.replaceChildren();

    categories.forEach((item) => {
        const row = document.createElement("tr");

        [
            item.category,
            formatPercent(item.precision),
            formatPercent(item.recall),
            formatPercent(item.f1_score),
            item.support ?? "—"
        ].forEach((value) => {
            const cell = document.createElement("td");
            cell.textContent = String(value);
            row.appendChild(cell);
        });

        tbody.appendChild(row);
    });

    if (!categories.length) {
        const row = document.createElement("tr");
        const cell = document.createElement("td");
        cell.colSpan = 5;
        cell.textContent = "No per-category metrics available.";
        row.appendChild(cell);
        tbody.appendChild(row);
    }

    renderCategoryChart(categories);
}

function renderCategoryChart(categories) {
    const canvas = $("categoryChart");

    if (categoryChart) {
        categoryChart.destroy();
    }

    categoryChart = new Chart(canvas, {
        type: "bar",
        data: {
            labels: categories.map((item) => item.category),
            datasets: [{
                label: "Test F1 Score",
                data: categories.map(
                    (item) => Number(item.f1_score) * 100
                ),
                borderWidth: 1,
                borderRadius: 5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            indexAxis: "y",
            scales: {
                x: {
                    min: 0,
                    max: 100,
                    title: {
                        display: true,
                        text: "F1 Score (%)"
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    callbacks: {
                        label: (context) =>
                            `F1 Score: ${context.parsed.x.toFixed(2)}%`
                    }
                }
            }
        }
    });
}

function renderConfusionMatrix(splitName) {
    const split = currentReport?.splits?.[splitName];
    const matrix = split?.confusion_matrix;
    const labels = split?.confusion_matrix_labels || CATEGORY_NAMES;
    const table = $("confusionMatrix");

    table.replaceChildren();

    if (!Array.isArray(matrix) || !matrix.length) {
        const row = table.insertRow();
        const cell = row.insertCell();
        cell.textContent = "Confusion matrix unavailable.";
        return;
    }

    const header = table.createTHead();
    const headerRow = header.insertRow();

    const corner = document.createElement("th");
    corner.textContent = "Actual ↓ / Predicted →";
    corner.className = "matrix-label";
    headerRow.appendChild(corner);

    labels.forEach((label) => {
        const cell = document.createElement("th");
        cell.textContent = label;
        cell.className = "matrix-label";
        headerRow.appendChild(cell);
    });

    const body = table.createTBody();
    const maxValue = Math.max(...matrix.flat().map(Number), 1);

    matrix.forEach((values, rowIndex) => {
        const row = body.insertRow();

        const labelCell = row.insertCell();
        labelCell.textContent = labels[rowIndex] || `Class ${rowIndex}`;
        labelCell.className = "matrix-label fw-semibold";

        values.forEach((value, columnIndex) => {
            const cell = row.insertCell();
            const numericValue = Number(value) || 0;
            const intensity = numericValue / maxValue;

            cell.textContent = String(numericValue);
            cell.className = "matrix-cell";

            if (rowIndex === columnIndex) {
                cell.style.backgroundColor =
                    `rgba(22, 163, 74, ${0.10 + intensity * 0.65})`;
            } else if (numericValue > 0) {
                cell.style.backgroundColor =
                    `rgba(220, 38, 38, ${0.08 + intensity * 0.55})`;
            }
        });
    });
}

function renderProtocol(report) {
    const protocol = report.evaluation_protocol || {};

    $("validationProtocol").textContent =
        `Validation: ${protocol.validation || "—"}`;

    $("testProtocol").textContent =
        `Test: ${protocol.test || "—"}`;

    $("selectionProtocol").textContent =
        `Test used for model selection: ${
            protocol.test_used_for_model_selection === false
                ? "No"
                : protocol.test_used_for_model_selection === true
                    ? "Yes"
                    : "Not specified"
        }`;
}

function renderHistory(data) {
    const tbody = $("historyTable");
    tbody.replaceChildren();

    $("historyCount").textContent =
        `${data.total_runs ?? data.history?.length ?? 0} runs`;

    const history = data.history || [];

    history.forEach((item) => {
        const row = document.createElement("tr");

        [
            item.report_id,
            formatDate(item.generated_at),
            formatPercent(item.validation_accuracy),
            formatPercent(item.test_accuracy),
            formatPercent(item.test_macro_f1)
        ].forEach((value) => {
            const cell = document.createElement("td");
            cell.textContent = value ?? "—";
            row.appendChild(cell);
        });

        tbody.appendChild(row);
    });

    if (!history.length) {
        const row = tbody.insertRow();
        const cell = row.insertCell();
        cell.colSpan = 5;
        cell.textContent = "No saved evaluation runs yet.";
    }
}

async function loadDashboard() {
    clearError();

    $("refreshButton").disabled = true;
    $("refreshButton").textContent = "Loading...";

    try {
        const [report, history] = await Promise.all([
            fetchJSON("/model-evaluation/latest"),
            fetchJSON("/model-evaluation/history")
        ]);

        currentReport = report;

        renderReportMetadata(report);
        renderAccuracy(report);
        renderSummaryMetrics(report);
        renderCategoryMetrics(report);
        renderConfusionMatrix($("matrixSplit").value);
        renderProtocol(report);
        renderHistory(history);

    } catch (error) {
        console.error("Model evaluation dashboard error:", error);
        showError(
            "Unable to load evaluation data. Ensure the FastAPI server is running on port 8001. " +
            error.message
        );
    } finally {
        $("refreshButton").disabled = false;
        $("refreshButton").textContent = "Refresh report";
    }
}

$("refreshButton").addEventListener("click", loadDashboard);

$("matrixSplit").addEventListener("change", (event) => {
    renderConfusionMatrix(event.target.value);
});

document.addEventListener("DOMContentLoaded", loadDashboard);
