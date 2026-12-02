"""Ghi history và dựng HTML offline theo form RunRecorder của LAB1.

    recorder = RunRecorder(name, config, report_dir, data=corpus.fingerprint)
    is_best = recorder.log_epoch(entry)
    recorder.save()
    build_report(load_runs(report_dir), report_dir / "report_all_models.html")

Giữ schema LAB3 để đọc lại các run và checkpoint đã huấn luyện.
"""
import argparse
import base64
import json
import time
from html import escape
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import BASE, CLASSES, RUNS, file_hash, read_json, save_json, versions

REPORT_DIR = BASE / "reports"
REPORT_NAME = "report_all_models.html"
CSS = """
body{margin:0;background:#101828;color:#e8edf5;font:15px/1.6 system-ui}
main{max-width:1150px;margin:auto;padding:25px}h1,h2{color:#a9cbff}
section{padding:20px;background:#19263b;margin:20px 0;border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:9px;border-bottom:1px solid #40516c;text-align:left}
th{background:#243650}.scroll{overflow:auto}img{width:100%;height:auto}
pre{white-space:pre-wrap;overflow-wrap:anywhere}details{margin:12px 0}
p{overflow-wrap:anywhere}.tag{color:#6fddbb}
@media(max-width:600px){main{padding:12px}section{padding:12px}table{min-width:650px}}
"""


# Ghi lịch sử một run: dùng chung cho callbacks fastai và Transformers.
class RunRecorder:
    def __init__(self, name, config, report_dir, *, data, resume=False, source_path=None):
        self.name = name
        self.report_dir = Path(report_dir)
        self.path = self.report_dir / name / "history.json"
        if self.path.exists():
            if not resume:
                raise FileExistsError(f"{self.path}: use --resume or another --output-root")
            self.history = read_json(self.path)
            if self.history["config"] != config or self.history["data"] != data:
                raise ValueError("Resume config/split differs")
        else:
            self.history = dict(
                run_id=name, status="running", config=config, data=data,
                versions=versions(), started=time.time(), epochs=[], best=None,
                source_sha256=file_hash(source_path) if source_path else None,
            )

    def log_epoch(self, entry):
        """Ghi epoch, trả về best flag: LM chọn CE, classifier chọn accuracy."""
        is_lm = entry["task"] == "lm"
        key = "lm_best" if is_lm else "best"
        previous = self.history.get(key)
        if previous is None:
            is_best = True
        elif is_lm:
            is_best = entry["validation"]["loss"] < previous["validation"]["loss"]
        else:
            is_best = entry["validation"]["accuracy"] > previous["validation"]["accuracy"]
        if is_best:
            self.history[key] = entry
        self.history["epochs"].append(entry)
        return is_best

    def save(self):
        save_json(self.path, self.history)

    def finish(self):
        self.history["status"] = (
            "early_stopped" if self.history.get("early_stopped") else "completed"
        )
        self.save()

    def write_report(self):
        return build_report(load_runs(self.report_dir), self.report_dir / REPORT_NAME)


# Đọc artifact và các thành phần HTML dùng chung với Predict.py.
def load_runs(report_dir, names=None):
    histories = []
    for name in RUNS if names is None else names:
        path = Path(report_dir) / name / "history.json"
        history = read_json(path) if path.exists() else dict(
            run_id=name, status="pending", epochs=[]
        )
        histories.append(history)
    return histories


def format_value(value):
    if value is None:
        return "N/A"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def table(headers, rows):
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = []
    for row in rows:
        cells = "".join(f"<td>{escape(format_value(value))}</td>" for value in row)
        body.append(f"<tr>{cells}</tr>")
    return (
        '<div class="scroll"><table><thead><tr>' + head
        + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def figure_image(figure):
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f'<img alt="Biểu đồ số liệu thực tế" src="data:image/png;base64,{encoded}">'


def document(title, body):
    return (
        '<!doctype html><html lang="vi"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{CSS}</style>"
        f"<main><h1>{escape(title)}</h1>{body}</main></html>"
    )


# Biểu đồ tách LM và sentiment; đường dọc đánh dấu chuyển stage.
def fig_learning_curves(epochs, task):
    figure, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    x = [entry["epoch"] for entry in epochs]
    for group, label in [("train", "Train"), ("validation", "Validation")]:
        axes[0].plot(x, [entry[group]["loss"] for entry in epochs], marker="o", label=label)
        axes[1].plot(x, [entry[group]["accuracy"] for entry in epochs], marker="o", label=label)
    is_lm = task == "lm"
    score = "perplexity" if is_lm else "f1_macro"
    axes[0].set(title=f"{task}: CE loss", xlabel="Global epoch")
    axes[1].set(title="Token accuracy" if is_lm else "Sentiment accuracy", xlabel="Global epoch")
    axes[2].plot(x, [entry["validation"].get(score) for entry in epochs], marker="o")
    axes[2].set(
        title="Validation perplexity" if is_lm else "Validation macro F1",
        xlabel="Global epoch",
    )
    axes[3].plot(x, [entry["lr"][-1] for entry in epochs], marker="o")
    axes[3].set(title="Last-group LR at epoch end", xlabel="Global epoch")
    for previous, current in zip(epochs, epochs[1:]):
        if previous["stage"] != current["stage"]:
            for axis in axes:
                axis.axvline(current["epoch"] - .5, color="gray", ls="--", alpha=.5)
    for axis in axes:
        axis.grid(alpha=.2)
    axes[0].legend()
    axes[1].legend()
    return figure


def summary_section(histories):
    rows = []
    for history in histories:
        best = history.get("best") or {}
        metrics = best.get("validation", {})
        epochs = history["epochs"]
        rows.append([
            history["run_id"], history["status"], history.get("config", {}).get("max_length"),
            best.get("stage"), best.get("epoch"), metrics.get("accuracy"),
            metrics.get("f1_macro"), metrics.get("loss"),
            history.get("n_params", history.get("parameters", {}).get("classifier")),
            sum(entry["seconds"] for entry in epochs) or None,
            max((entry.get("peak_cuda_mib") or 0 for entry in epochs), default=0) or None,
        ])
    return '<section><h2>Trạng thái và best sentiment</h2>' + table(
        ["Run", "Status", "max_length", "Stage", "Epoch", "Val accuracy", "Macro F1",
         "Val CE", "Parameters", "Total s", "Peak MiB"], rows
    ) + "</section>"


def run_section(history):
    body = [f'<section><h2>{escape(history["run_id"])}</h2>',
            f'<p class="tag">{escape(history["status"])}</p>']
    for task in sorted({entry["task"] for entry in history["epochs"]}):
        epochs = [entry for entry in history["epochs"] if entry["task"] == task]
        body.append(figure_image(fig_learning_curves(epochs, task)))
        headers = ["Stage", "Epoch", "Train CE", "Val CE"]
        rows = [[entry["stage"], entry["epoch"], entry["train"]["loss"],
                 entry["validation"]["loss"]] for entry in epochs]
        if task == "lm":
            headers += ["Val token accuracy", "Val perplexity"]
            for row, entry in zip(rows, epochs):
                row += [entry["validation"]["accuracy"], entry["validation"].get("perplexity")]
        else:
            headers += ["Val accuracy", "Macro F1", "Seconds"]
            for row, entry in zip(rows, epochs):
                row += [entry["validation"]["accuracy"], entry["validation"]["f1_macro"],
                        entry["seconds"]]
        body.append(table(headers, rows))
    if history.get("best"):
        metrics = history["best"]["validation"]
        body.append("<h3>Validation của best sentiment checkpoint</h3>")
        body.append(table(["True / predicted", *CLASSES], [
            [name, *metrics["confusion_matrix"][index]] for index, name in enumerate(CLASSES)
        ]))
        body.append(table(["Class", "Precision", "Recall", "F1", "Support"], [
            [name, metrics["per_class"][name]["precision"], metrics["per_class"][name]["recall"],
             metrics["per_class"][name]["f1-score"], metrics["per_class"][name]["support"]]
            for name in CLASSES
        ]))
    metadata = {key: value for key, value in history.items() if key not in ["epochs", "best"]}
    body.append(
        "<details><summary>Metadata / cấu hình / lý do dừng</summary><pre>"
        + escape(json.dumps(metadata, ensure_ascii=False, indent=2))
        + "</pre></details></section>"
    )
    return "".join(body)


def length_comparison_section(histories):
    pair = {history["run_id"]: history for history in histories if history.get("best")}
    if not all(name in pair for name in ["distilbert_256", "distilbert_512"]):
        return ""
    short = pair["distilbert_256"]["best"]["validation"]
    long = pair["distilbert_512"]["best"]["validation"]
    return '<section><h2>Đối chiếu 512 − 256 (validation)</h2>' + table(
        ["Metric", "Difference"],
        [[key, long[key] - short[key]] for key in ["accuracy", "f1_macro", "loss"]],
    ) + (
        "<p>Đối chiếu thêm epoch, thời gian, peak VRAM và fingerprint khởi tạo ở bảng/metadata; "
        "không dùng test để chọn độ dài.</p></section>"
    )


def build_report(runs, output_path, title="LAB3 · Training và validation"):
    body = ["<p>Training / validation · số liệu được đọc từ history đã lưu. "
            "N/A = chưa đo/chưa chạy. Không có metrics test.</p>"]
    if any(history.get("config", {}).get("is_smoke") for history in runs):
        body.insert(0, '<p class="tag">SMOKE / KIỂM TRA CHỨC NĂNG — subset nhỏ, '
                    'không phải kết quả thực nghiệm chính thức.</p>')
    body.append(summary_section(runs))
    body.extend(run_section(history) for history in runs)
    body.append(length_comparison_section(runs))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document(title, "".join(body)), encoding="utf-8")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_root", nargs="?", type=Path, default=REPORT_DIR)
    parser.add_argument("output_path", nargs="?", type=Path)
    args = parser.parse_args()
    output_path = args.output_path or args.report_root / REPORT_NAME
    print(build_report(load_runs(args.report_root), output_path))


if __name__ == "__main__":
    main()
