import io
import json
from datetime import datetime, timezone
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


def generate_prediction_pdf(result: dict, patient_label: str = "Clinical Case") -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "NephroTitle",
        parent=styles["Heading1"],
        fontSize=17,
        textColor=colors.HexColor("#571B2B"),
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "NephroMeta",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#6E434E"),
        spaceAfter=12,
    )
    sec_style = ParagraphStyle(
        "NephroSec",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#183C46"),
        spaceBefore=10,
        spaceAfter=5,
    )

    story = []
    story.append(Paragraph("NephroAI – Kidney Disease Clinical Assessment Report", title_style))
    story.append(
        Paragraph(
            f"Timestamp (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Patient / Case ID: <b>{patient_label}</b> | "
            f"Model: <b>{result.get('model_name', 'N/A')}</b> ({result.get('model_version', 'v2.0')})",
            meta_style,
        )
    )

    prob_pct = result.get("ckd_probability_pct", round(float(result.get("ckd_probability", 0.0)) * 100, 2))
    summary_data = [
        ["Prediction Result", "CKD Probability", "Risk Tier", "Inference Time"],
        [
            str(result.get("prediction_label", "N/A")),
            f"{prob_pct:.2f}%",
            str(result.get("risk_tier", "N/A")),
            f"{result.get('latency_ms', 0.0)} ms",
        ],
    ]
    summary_tbl = Table(summary_data, colWidths=[150, 115, 130, 110])
    summary_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#571B2B")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9.2),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F5E9E4")),
            ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#A83E55")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )
    story.append(summary_tbl)
    story.append(Spacer(1, 10))

    story.append(Paragraph("Feature Explanation & Biomarker Drivers", sec_style))
    drivers = result.get("attributions") or result.get("top_drivers") or []
    drv_rows = [["Biomarker", "Patient Value", "Reference", "Impact Shift", "Effect"]]
    for d in drivers[:8]:
        shift_val = d.get("shap_value", d.get("impact_delta", 0.0))
        drv_rows.append([
            str(d.get("feature", "")).upper(),
            str(d.get("patient_value", "")),
            str(d.get("reference_value", d.get("healthy_reference", ""))),
            f"{float(shift_val):+.4f}",
            str(d.get("direction", "")),
        ])
    if len(drv_rows) == 1:
        drv_rows.append(["N/A", "-", "-", "0.0000", "No driver breakdown attached"])

    drv_tbl = Table(drv_rows, colWidths=[90, 95, 95, 90, 135])
    drv_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183C46")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FDF8F6")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D5B8BF")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(drv_tbl)
    story.append(Spacer(1, 10))

    story.append(Paragraph("Biomarker & Clinical Input Summary", sec_style))
    inputs = result.get("normalized_inputs") or result.get("input_snapshot") or {}
    items = list(inputs.items())
    grid_rows = []
    for i in range(0, len(items), 3):
        chunk = items[i : i + 3]
        cells = [f"{k.upper()}: {v}" for k, v in chunk]
        while len(cells) < 3:
            cells.append("")
        grid_rows.append(cells)
    if not grid_rows:
        grid_rows = [["No biomarker summary provided", "", ""]]

    bio_tbl = Table(grid_rows, colWidths=[168, 168, 168])
    bio_tbl.setStyle(
        TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAF4F2")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E0C8CE")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(bio_tbl)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Model Limitations & Clinical Disclaimer", sec_style))
    story.append(
        Paragraph(
            "This report is generated for research, academic evaluation, and clinical decision support only. "
            "Model predictions reflect historical training cohort patterns, may be affected by missing values or "
            "imputation, and do not constitute a standalone medical diagnosis or treatment plan. Always consult "
            "a qualified nephrologist or physician.",
            meta_style,
        )
    )

    doc.build(story)
    return buf.getvalue()


def export_prediction_json(result: dict, patient_label: str = "Clinical Case") -> str:
    payload = {
        "platform": "NephroAI – Kidney Disease Intelligence Platform",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "patient_label": patient_label,
        "limitations": "Decision-support & research output only; not a standalone medical diagnosis.",
        **result,
    }
    return json.dumps(payload, indent=2)


def export_prediction_csv(result: dict, patient_label: str = "Clinical Case") -> bytes:
    flat = {
        "patient_label": patient_label,
        "model_name": result.get("model_name"),
        "model_version": result.get("model_version"),
        "prediction_label": result.get("prediction_label"),
        "ckd_probability_pct": result.get("ckd_probability_pct"),
        "risk_tier": result.get("risk_tier"),
        "latency_ms": result.get("latency_ms"),
    }
    snap = result.get("normalized_inputs") or result.get("input_snapshot") or {}
    flat.update(snap)
    return pd.DataFrame([flat]).to_csv(index=False).encode("utf-8")
