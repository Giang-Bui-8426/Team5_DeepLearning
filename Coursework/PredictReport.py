"""Dựng hình, HTML và PDF từ artifact; không nạp model hoặc CSV dữ liệu gốc."""
import json
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle

from metrics import sha256, timestamp, write_json
from TrainReport import build_report as build_dashboard

COLORS = {"A":"#2563EB", "B":"#EA580C", "cnn_transformer":"#2563EB", "persistence": "#94A3B8", "transformer": "#2563EB", "lstm": "#EA580C", "target": "#0F172A"}
GROUPS = {"event_class":"Ba lớp biến động", "load": "Mức tải", "change": "Thay đổi tải", "hour": "Giờ",
          "weekday": "Thứ", "temperature": "Nhiệt độ", "examples": "Lỗi lớn"}


def number(value, digits=3):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "—"
    if isinstance(value, (int, float, np.number)):
        return f"{value:,.{digits}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return str(value)


def read_artifacts(output):
    folder = output / "reports/test/regression"
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError("Không xuất báo cáo chính thức từ bộ test chưa hoàn tất")
    for name, digest in manifest["artifact_hashes"].items():
        if sha256(folder/name) != digest:
            raise ValueError(f"Artifact đã đổi: {name}")
    frames, csv = {}, {}
    for run in manifest["identity"]["runs"]:
        name = run["name"]
        val_file = output/"reports"/name/"validation_predictions.csv"
        if sha256(val_file) != run["validation_hashes"]["validation_predictions.csv"]:
            raise ValueError(f"CSV validation đã đổi: {name}")
        for split, path in [("validation", val_file), ("test", folder/name/"predictions.csv")]:
            frames[(name, split)] = pd.read_csv(path)
            csv[f"{name}_{split}.csv"] = path.read_text(encoding="utf-8")
    for filename in ("metrics.csv", "group_metrics.csv", "examples.csv"):
        csv[filename] = (folder/filename).read_text(encoding="utf-8")
    return manifest, frames, csv


def make_panels(output, manifest, frames):
    folder = output/"reports/test/regression"
    figures = folder/"figures"
    figures.mkdir(exist_ok=True)
    runs = manifest["identity"]["runs"]
    main = manifest["identity"]["selection"]["run"]
    metrics = pd.read_csv(folder/"metrics.csv")
    groups = pd.read_csv(folder/"group_metrics.csv")
    examples = pd.read_csv(folder/"examples.csv")
    names = {"persistence": "Persistence", **{r["name"]:
        "CNN-Transformer"+f" · {r['config']['window']//6} giờ"
        for r in runs}}
    panels = []
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .18})

    def add(section, title, text="", headers=None, rows=None, images=None, **scope):
        panels.append(dict(section=section, title=title, text=text, headers=headers or [],
                           rows=rows or [], images=images or [], **scope))

    def save(fig, name):
        path = figures/(name+".png")
        fig.savefig(path, dpi=150, facecolor="white")
        plt.close(fig)
        return path

    headers = ["Tập", "Phương pháp", "N", "MAE", "RMSE", "R²", "Peak MAE", "N đỉnh", "Bias", "Giảm MAE %", "Giảm RMSE %"]
    rows = [[m.split, ("★ " if m.method == main else "")+names[m.method], number(m.n, 0),
             *[number(getattr(m, key), 0 if key == "peak_n" else 3) for key in
               ("mae", "rmse", "r2", "peak_mae", "peak_n", "bias", "mae_gain", "rmse_gain")]]
            for m in metrics.itertuples()]
    attrs = [dict(split=m.split, window=int(m.window) if pd.notna(m.window) else "", method=m.method) for m in metrics.itertuples()]
    add("overview", "Validation và test · cùng checkpoint", headers=headers, rows=rows,
        row_scopes=attrs, text="MAE/RMSE/Peak MAE/Bias theo Wh; R² không đơn vị. ★: mô hình chính đã chọn bằng validation. Không chọn lại theo test.")
    rows = []
    for m in metrics[metrics.split.eq("test")].itertuples():
        val = metrics[metrics.split.eq("validation") & metrics.method.eq(m.method)].iloc[0]
        rows.append([names[m.method], number(val.mae), number(m.mae), number(m.mae_shift, 2),
                     number(val.rmse), number(m.rmse), number(m.rmse_shift, 2)])
    add("overview", "Mức đổi sai số từ validation sang test", headers=["Phương pháp", "MAE val", "MAE test", "Đổi MAE %", "RMSE val", "RMSE test", "Đổi RMSE %"],
        rows=rows, text="Phần trăm dương là lỗi tăng. Chênh lệch theo thời gian phù hợp với rủi ro dịch chuyển phân phối, chưa xác định nguyên nhân duy nhất.")
    val = metrics[metrics.split.eq("validation") & metrics.method.ne("persistence")]
    baseline_r2 = metrics[metrics.split.eq("validation") & metrics.method.eq("persistence")].r2.iloc[0]
    rows = [[names[m.method], number(m.mae_gain, 2), number(m.rmse_gain, 2), number(m.r2),
             "Đạt" if m.mae_gain >= 5 and m.rmse_gain >= 5 and m.r2 > baseline_r2 else "Chưa đạt"]
            for m in val.itertuples()]
    add("overview", "Đối chiếu ngưỡng validation", headers=["Phương pháp", "Giảm MAE %", "Giảm RMSE %", "R²", "Kết quả"],
        rows=rows, text="Đề cương yêu cầu Transformer giảm ít nhất 5% cả MAE/RMSE và tăng R² so persistence trên validation. Chọn checkpoint trên validation; test không thay thế tập nghiệm thu.")

    for window in sorted({r["config"]["window"] for r in runs}):
        peers = [r for r in runs if r["config"]["window"] == window]
        for split in ("test", "validation"):
            reference = frames[(peers[0]["name"], split)]
            fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.5), constrained_layout=True)
            for ax, limit, title in zip(axes, (len(reference), min(432, len(reference))), ("Toàn tập", "Ba ngày đầu")):
                dates = pd.to_datetime(reference.timestamp.iloc[:limit])
                ax.plot(dates, reference.target.iloc[:limit], color=COLORS["target"], lw=1.2, label="Thực tế")
                ax.plot(dates, reference.persistence.iloc[:limit], color=COLORS["persistence"], lw=1, label="Persistence")
                for run in peers:
                    data = frames[(run["name"], split)]
                    ax.plot(dates, data.prediction.iloc[:limit], label=names[run["name"]],
                            color=COLORS["cnn_transformer"], lw=1)
                ax.set(title=title, ylabel="Wh")
                ax.legend(ncol=4, fontsize=8)
                ax.tick_params(axis="x", rotation=12)
            add("predictions", f"Dự báo {split} · W={window} ({window//6} giờ)",
                "Giữ mọi mốc và đỉnh; dự báo một bước cuốn chiếu, chỉ dùng quan sát trước target.",
                images=[save(fig, f"timeline_{split}_w{window}")], split=split, window=window)

            scoped = groups[groups.split.eq(split) & groups.window.eq(window)].drop_duplicates(["kind", "group", "method"])
            for kind in list(GROUPS)[:-1]:
                group = scoped[scoped.kind.eq(kind)]
                baseline = group[group.method.eq("persistence")]
                labels = baseline.group.tolist()
                fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.4), constrained_layout=True)
                positions = np.arange(len(labels))
                for ax, key in zip(axes, ("mae", "rmse")):
                    methods = [("persistence", COLORS["persistence"])] + [(r["name"], COLORS["cnn_transformer"]) for r in peers]
                    for j, (method, color) in enumerate(methods):
                        part = group[group.method.eq(method)].set_index("group").reindex(labels)
                        ax.bar(positions+(j-1)*.25, part[key], width=.23, color=color, label=names[method])
                    step = 3 if kind == "hour" else 1
                    ax.set_xticks(positions[::step], labels[::step], rotation=35 if kind in ("temperature", "weekday") else 0, ha="right" if kind in ("temperature", "weekday") else "center")
                    ax.set(ylabel=key.upper()+" (Wh)")
                    ax.legend(ncol=3, fontsize=8)
                rows = []
                for label in labels:
                    part = group[group.group.eq(label)].set_index("method")
                    b = part.loc["persistence"]
                    row = [label, number(b.n, 0)]
                    for method, _ in methods:
                        row.extend(number(part.loc[method, key]) for key in ("mae", "rmse", "bias"))
                    row.extend([number(b.n_train, 0), number(100*b.peak_fraction, 1)])
                    rows.append(row)
                column_titles = ["Nhóm", "N"] + [title+" "+key for title in ("P", "A", "B") for key in ("MAE", "RMSE", "Bias")] + ["N train nhiệt", "Đỉnh %"]
                notes = []
                for run in peers:
                    own = group[group.method.eq(run["name"]) & group.n.gt(0)].sort_values("mae", ascending=False)
                    if not own.empty:
                        worst = own.iloc[0]
                        base = baseline[baseline.group.eq(worst.group)].iloc[0]
                        notes.append(f"{names[run['name']]}: MAE lớn nhất ở {worst.group}, {number(worst.mae)} Wh (N={int(worst.n)}); persistence {number(base.mae)} Wh.")
                if kind == "load":
                    notes.append("Thấp ≤100 Wh; vừa 100<y<196 Wh; cao ≥196 Wh. Peak MAE là MAE nhóm cao; mức tải khác với bước nhảy.")
                if kind == "change":
                    notes.append("Tăng/giảm ≥200 Wh là tập con của nhóm có thay đổi; không cộng các nhóm chồng lấn.")
                if kind == "temperature":
                    notes.append("T6 ở cuối input, ngưỡng lấy từ train. Xét cả N, tỷ lệ đỉnh và giờ; không quy toàn bộ nguyên nhân cho nhiệt độ.")
                add("diagnostics", f"{GROUPS[kind]} · {split} · {window//6} giờ", " ".join(notes)+" P=Persistence, A=Transformer A, B=Transformer B. Metric theo Wh; nhóm rỗng hiển thị —.",
                    headers=column_titles, rows=rows, images=[save(fig, f"group_{split}_{kind}_w{window}")],
                    split=split, window=window, kind=kind)

    for run in runs:
        name, config = run["name"], run["config"]
        for split in ("test", "validation"):
            frame = frames[(name, split)]
            fig,ax=plt.subplots(figsize=(11.5,3.5),constrained_layout=True)
            for col,label,color in [("delta","Delta thật","#0f172a"),("delta_prediction","Delta dự báo",COLORS["cnn_transformer"])]:
                ax.plot(pd.to_datetime(frame.timestamp),frame[col],label=label,color=color,lw=.9)
            ax.set(ylabel="Delta (Wh)",title="Delta có dấu");ax.legend()
            add("predictions",f"Delta · {names[name]} · {split}",images=[save(fig,f"delta_{name}_{split}")],split=split,run=name)
            error = np.r_[frame.prediction-frame.target, frame.persistence-frame.target]
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), constrained_layout=True)
            for column, title, color in [("persistence", "Persistence", COLORS["persistence"]),
                                         ("prediction", names[name], COLORS["cnn_transformer"])]:
                axes[0].scatter(frame.target, frame[column], color=color, label=title, s=8, alpha=.35)
                axes[1].hist(frame[column]-frame.target, bins=np.linspace(error.min()-1, error.max()+1, 70), color=color, label=title, alpha=.55)
            limits = [min(frame.target.min(), frame.prediction.min()), max(frame.target.max(), frame.prediction.max())]
            axes[0].plot(limits, limits, color="#475569", ls="--", lw=1)
            axes[0].set(xlabel="Target (Wh)", ylabel="Dự báo (Wh)", title="Thực tế và dự báo")
            axes[1].set(xlabel="Dự báo − thực tế (Wh)", ylabel="N", title="Residual")
            for ax in axes:
                ax.legend(fontsize=8)
            residual = save(fig, f"residuals_{name}_{split}")
            add("predictions", f"Sai số · {names[name]} · {split}",
                "Scatter dùng cùng trục Wh; histogram giữ toàn miền residual.",
                images=[residual], split=split, run=name)
            fig, axes = plt.subplots(2, 1, figsize=(11.5, 6), constrained_layout=True)
            for ax, sign, title in zip(axes, (1, -1), ("Bước tăng lớn nhất", "Bước giảm lớn nhất")):
                index = int((frame.delta*sign).to_numpy().argmax())
                section = frame.iloc[max(0,index-12):min(len(frame),index+13)]
                dates = pd.to_datetime(section.timestamp)
                for column, label, color in [("target", "Thực tế", COLORS["target"]), ("persistence", "Persistence", COLORS["persistence"]),
                    *[(r["name"], names[r["name"]], COLORS["cnn_transformer"]) for r in runs if r["config"]["window"] == config["window"]]]:
                    values = section[column] if column in section else frames[(column,split)].iloc[section.index].prediction
                    ax.plot(dates, values, label=label, color=color, lw=1.3)
                ax.axvline(pd.Timestamp(frame.iloc[index].timestamp), ls="--", color="#dc2626", lw=1)
                ax.set(title=f"{title}: Δ={frame.iloc[index].delta:.0f} Wh", ylabel="Wh")
                ax.legend(fontsize=8, ncol=4)
                ax.tick_params(axis="x", rotation=12)
            if config["model"] == "cnn_transformer":
                add("predictions", f"Phản ứng tại bước thay đổi · {config['window']//6} giờ · {split}",
                    "Cùng sự kiện và timestamp cho ba phương pháp; ví dụ không thay metric toàn bộ sự kiện.",
                    images=[save(fig, f"events_w{config['window']}_{split}")], split=split, window=config["window"])
            else:
                plt.close(fig)
            worst = examples[examples.run.eq(name) & examples.split.eq(split)]
            rows = [[names[e.method], str(e.timestamp), number(e.target), number(e.prediction), number(e.persistence),
                     number(e.delta), number(e.t6), number(e.absolute_error)] for e in worst.itertuples()]
            add("diagnostics", f"Năm lỗi lớn nhất mỗi phương pháp · {names[name]} · {split}",
                headers=["Phương pháp", "Timestamp", "Target", "Dự báo", "Persistence", "Δ", "T6 °C", "|Lỗi|"],
                rows=rows, split=split, run=name, kind="examples")

        if config["model"] == "cnn_transformer":
            directory = folder/"attention"/name
            with np.load(directory/"weights.npz") as archive:
                weights = {key:archive[key] for key in archive.files}
            meta = json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
            window = config["window"]
            head_rows = []
            for layer in range(2):
                fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), constrained_layout=True)
                for head, ax in enumerate(axes.flat):
                    image = ax.imshow(weights["heatmap"][layer,head], cmap="Blues", origin="upper", aspect="auto")
                    ax.set(title=f"Layer {layer+1} · Head {head+1}", xlabel="Key index (cũ → mới)", ylabel="Query index (cũ → mới)")
                    fig.colorbar(image, ax=ax, label="Attention", shrink=.8)
                add("attention", f"Heatmap validation · {names[name]} · Layer {layer+1}",
                    f"Mẫu index {meta['probe_index']}; row {meta['row']}; {meta['timestamp']}. Token sau CNN/pooling: 12 mốc → 6 token; tâm lag = W − (2j+0,5). Mỗi token chứa nhiều lag đầu vào.",
                    images=[save(fig, f"attention_heatmap_{name}_layer{layer+1}")], window=window, split="validation")
                fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.5), constrained_layout=True)
                lag = weights["lags"]
                for head, ax in enumerate(axes.flat):
                    mean = weights["mean"][layer,head,::-1]
                    sample = weights["sample"][layer,head,::-1]
                    ax.plot(lag, mean, color="#2563eb", label=f"Trung bình {meta['n']} mẫu")
                    ax.plot(lag, sample, color="#ea580c", ls="--", label="Mẫu heatmap")
                    ax.set(title=f"Layer {layer+1} · Head {head+1}", xlabel="Tâm lag nhóm pooling (1,5 = nhóm gần nhất)", ylabel="Attention")
                    ax.legend(fontsize=8)
                    peak = float(lag[mean.argmax()])
                    category = "Gần target" if peak <= 3 else "Biên cũ" if peak >= window-2 else "Trung gian"
                    head_rows.append([str(layer+1), str(head+1), str(peak), number(mean.max(),5), category,
                                      str(float(lag[sample.argmax()])), number(mean[lag<=3].sum(),4), number(mean[lag>=window-2].sum(),4)])
                add("attention", f"Attention theo lag · {names[name]} · Layer {layer+1}",
                    "Đường liền: trung bình hàng query cuối toàn validation; nét đứt: hàng query cuối của đúng mẫu heatmap. Đỉnh của một ví dụ có thể khác trung bình.",
                    images=[save(fig, f"attention_lags_{name}_layer{layer+1}")], window=window, split="validation")
            fig, axes = plt.subplots(2,1,figsize=(11.5,5.5),constrained_layout=True,sharex=True)
            for layer in range(2):
                axes[0].plot(weights["lags"], weights["mean"][layer].mean(0)[::-1],label=f"Layer {layer+1}")
            axes[0].set(ylabel="Attention",title="Tóm tắt attention (chi tiết từng head ở trên)")
            axes[0].legend()
            axes[1].stem(range(1,window+1), [meta["acf"][str(lag)] for lag in range(1,window+1)],basefmt=" ")
            axes[1].set(xlabel="Lag trước target",ylabel="ACF Wh train",title="ACF trên train · khác đại lượng với attention")
            add("attention", f"Đối chiếu ACF · {names[name]}",
                "Cùng trục lag, hai thang đo riêng. Attention không chứng minh importance/nhân quả và không tự xác định tầm quan trọng cảm biến.",
                images=[save(fig, f"attention_acf_{name}")], window=window, split="validation")
            add("attention", f"Tóm tắt từng head · {names[name]}",
                "Gần target: lag cực đại 1–3; biên cũ: các tâm lag ≥W−2; còn lại là trung gian. Phân loại mô tả theo vị trí cực đại, không phải bằng chứng mức quan trọng.",
                headers=["Layer","Head","Lag cực đại TB","Trọng số","Vị trí","Lag cực đại mẫu","Khối lag 1–3","Khối tâm lag ≥W−2"],
                rows=head_rows, window=window, split="validation")
    trace_rows = []
    for run in runs:
        trace_rows.extend([[names[run["name"]]+" · best epoch",str(run["best_epoch"])],
                           [names[run["name"]]+" · checkpoint SHA-256",run["checkpoint_sha256"]]])
    trace_rows += [["CSV SHA-256",manifest["identity"]["fingerprint"]["csv_sha256"]],
                   ["Split SHA-256",manifest["identity"]["fingerprint"]["split_sha256"]],
                   ["Khóa test",manifest["locked_at"]],["Hoàn tất",manifest["completed_at"]],
                   ["Môi trường test",json.dumps(manifest["environment"],ensure_ascii=False)]]
    add("provenance","Nguồn dữ liệu, checkpoint và trạng thái",headers=["Thông tin","Giá trị"],rows=trace_rows,
        text="Một seed mỗi cấu hình. Test đã được xem trong khảo sát trước; không coi là holdout hoàn toàn mới. Mọi lựa chọn mô hình giữ theo validation.")
    for run in runs:
        add("provenance","Cấu hình và scaler · "+names[run["name"]],
            json.dumps({key:run[key] for key in ("config","feature_names","scaler")},ensure_ascii=False),
            run=run["name"], code=True)
    return panels, metrics, names


def export_pdf(path, panels, fonts):
    regular, bold = fonts
    for name,font in [("ReportText",regular),("ReportBold",bold)]:
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name,str(font)))
    width,height = landscape(A4)
    document=SimpleDocTemplate(str(path),pagesize=(width,height),leftMargin=32,rightMargin=32,topMargin=38,bottomMargin=32)
    body=ParagraphStyle("Body",fontName="ReportText",fontSize=9,leading=13,textColor=colors.HexColor("#16324d"),spaceAfter=9)
    title=ParagraphStyle("Title",parent=body,fontName="ReportBold",fontSize=15,leading=20,spaceAfter=12)
    cell=ParagraphStyle("Cell",parent=body,fontSize=8,leading=10,spaceAfter=0,wordWrap="CJK")
    story=[]
    previous_section = None
    for panel in panels:
        if story:
            story.append(PageBreak() if panel["section"] != previous_section or panel["images"] else Spacer(1,14))
        previous_section = panel["section"]
        story.append(Paragraph(escape(panel["title"]),title))
        if panel["text"]:story.append(Paragraph(escape(panel["text"]),body))
        for image in panel["images"]:
            iw,ih=ImageReader(str(image)).getSize()
            scale=min((width-64)/iw,385/ih)
            story.extend([Image(str(image),width=iw*scale,height=ih*scale),Spacer(1,10)])
        if panel["headers"]:
            count=len(panel["headers"])
            first=110 if count>5 else 175
            widths=[first]+[(width-64-first)/(count-1)]*(count-1)
            rows=[[Paragraph(escape(str(v)),cell) for v in row] for row in [panel["headers"]]+panel["rows"]]
            table=LongTable(rows,colWidths=widths,repeatRows=1,hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e7effa")),
                ("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),4),
                ("RIGHTPADDING",(0,0),(-1,-1),4),("TOPPADDING",(0,0),(-1,-1),5),
                ("BOTTOMPADDING",(0,0),(-1,-1),5),("LINEBELOW",(0,0),(-1,-1),.3,colors.HexColor("#dce5ef"))]))
            story.append(table)
    def decorate(canvas,doc):
        canvas.setFont("ReportText",8);canvas.setFillColor(colors.HexColor("#5e7287"))
        canvas.drawString(32,height-22,"COURSEWORK / DỰ BÁO APPLIANCES / TEST REPORT")
        canvas.drawString(32,16,"Validation/test ghi riêng · mô hình chọn trước test")
        canvas.drawRightString(width-32,16,f"Trang {doc.page}")
    document.build(story,onFirstPage=decorate,onLaterPages=decorate)


def _regression_report(output):
    output = Path(output)
    manifest, frames, csv = read_artifacts(output)
    panels, metrics, names = make_panels(output, manifest, frames)
    fonts = (Path(font_manager.findfont("DejaVu Sans")),
             Path(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))))
    pdf = output/"reports/Predict_Report_regression.pdf"
    export_pdf(pdf, panels, fonts)
    target = build_dashboard(output/"reports")
    write_json(output/"reports/test/regression/report_manifest.json", dict(
        renderer_sha256=sha256(Path(__file__)),
        dashboard_source_sha256=sha256(Path(__file__).with_name("TrainReport.py")),
        test_manifest_sha256=sha256(output/"reports/test/regression/manifest.json"),
        html_path=str(target.relative_to(output)), html_sha256=sha256(target),
        pdf_sha256=sha256(pdf), generated_at=timestamp(), panels=len(panels),
        figure_hashes={str(image.relative_to(output/"reports/test/regression")):sha256(image)
                      for panel in panels for image in panel["images"]}))
    return target, pdf


def _classification_report(output):
    from Predict import validate_artifacts
    output=Path(output);manifest=validate_artifacts(output/'reports/test/classification');test=json.loads((output/'reports/test/classification/metrics.json').read_text(encoding='utf-8'))
    panels=[]
    def add(title,headers,rows):panels.append(dict(section='classification',title=title,text='',headers=headers,rows=rows,images=[]))
    add('Test · hai best checkpoint',['Run','N','Loss','Macro-F1','Accuracy','Precision','Recall'],[[m['run'],m['n'],*[f"{m[k]:.4f}" for k in ('loss','f1','accuracy','precision','recall')]] for m in test])
    for m in test:
        add(m['run']+' · confusion matrix',['Thật / Dự đoán','Nhẹ','Vừa','Mạnh'],[[name,*values] for name,values in zip(['Nhẹ','Vừa','Mạnh'],m['cm'])])
        add(m['run']+' · từng lớp',['Lớp','N','Precision','Recall','F1'],[[p['label'],int(p['support']),*[f"{p[k]:.4f}" for k in ('precision','recall','f1-score')]] for p in m['per_class']])
    fonts=(Path(font_manager.findfont('DejaVu Sans')),Path(font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold'))))
    pdf=output/'reports/Predict_Report_classification.pdf';export_pdf(pdf,panels,fonts);html=build_dashboard(output/'reports')
    write_json(output/'reports/test/classification/report_manifest.json',dict(generated_at=timestamp(),test_manifest_sha256=sha256(output/'reports/test/classification/manifest.json'),renderer_sha256=sha256(Path(__file__)),html_sha256=sha256(html),pdf_sha256=sha256(pdf)))
    return html,pdf


def build_report(output,task='regression'):
    return (_classification_report if task=='classification' else _regression_report)(output)
