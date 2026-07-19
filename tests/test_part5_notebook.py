import json
import os

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = os.path.join(os.path.dirname(__file__), "..")
NOTEBOOK_PATH = os.path.join(ROOT, "notebook", "analysis_template.ipynb")
NOTEBOOK_DIR = os.path.join(ROOT, "notebook")
RESULTS_DIR = os.path.join(ROOT, "results")
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.json")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


@pytest.fixture(scope="session")
def executed_notebook():
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    client = NotebookClient(nb, timeout=600, kernel_name="python3")
    client.execute(cwd=NOTEBOOK_DIR)
    return nb


@pytest.mark.notebook_execution
def test_notebook_executes_without_errors(executed_notebook):
    for cell in executed_notebook.cells:
        if cell.cell_type != "code":
            continue
        for output in cell.get("outputs", []):
            assert output.get("output_type") != "error", (
                f"Notebook cell raised {output.get('ename')}: {output.get('evalue')}"
            )


@pytest.mark.notebook_deliverables
def test_metrics_file_produced(executed_notebook):
    assert os.path.exists(METRICS_PATH), "notebook must save results/metrics.json"
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    for key in ["accuracy", "precision", "recall", "f1"]:
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0


@pytest.mark.notebook_deliverables
def test_plots_produced(executed_notebook):
    assert os.path.isdir(PLOTS_DIR), "notebook must save plots into results/plots/"
    plot_files = [
        f for f in os.listdir(PLOTS_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    assert len(plot_files) >= 4, (
        "expected at least 4 saved chart images (matplotlib + seaborn plots combined)"
    )


@pytest.mark.notebook_deliverables
def test_report_section_present():
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    markdown_text = "\n".join(cell.source for cell in nb.cells if cell.cell_type == "markdown")
    assert "## Report" in markdown_text, "notebook must contain a '## Report' markdown section"
    report_text = markdown_text.split("## Report", 1)[1]
    word_count = len(report_text.split())
    assert word_count >= 150, (
        "the '## Report' section should be a substantive written summary (150+ words) "
        "covering methodology, findings, and conclusions"
    )
