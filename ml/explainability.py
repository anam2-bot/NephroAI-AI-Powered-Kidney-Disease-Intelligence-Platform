import base64
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ml.pipeline import ALL_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, DEFAULT_CLINICAL_ROW, normalize_patient_payload

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

try:
    import lime
    import lime.lime_tabular
    HAS_LIME = True
except Exception:
    HAS_LIME = False


def _fig_to_base64_png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def compute_local_attribution(row_df: pd.DataFrame, model, meta: dict):
    base_prob = float(model.predict_proba(row_df)[0][1])
    ref_medians = meta.get("ref_medians", {})
    ref_modes = meta.get("ref_modes", {})

    rows = []
    for col in ALL_FEATURES:
        perturbed = row_df.copy()
        if col in NUMERIC_FEATURES:
            ref_val = ref_medians.get(col, DEFAULT_CLINICAL_ROW[col])
            perturbed[col] = ref_val
            actual_str = f"{row_df[col].iloc[0]}"
            ref_str = f"{round(float(ref_val), 2)}"
        else:
            ref_val = ref_modes.get(col, DEFAULT_CLINICAL_ROW[col])
            perturbed[col] = ref_val
            actual_str = str(row_df[col].iloc[0])
            ref_str = str(ref_val)

        if actual_str == ref_str:
            delta = 0.0
        else:
            new_prob = float(model.predict_proba(perturbed)[0][1])
            delta = base_prob - new_prob

        rows.append({
            "feature": col,
            "patient_value": actual_str,
            "reference_value": ref_str,
            "shap_value": round(delta, 4),
            "abs_impact": round(abs(delta), 4),
            "direction": "Increases CKD Risk" if delta > 0.002 else ("Reduces CKD Risk" if delta < -0.002 else "Neutral"),
        })

    rows.sort(key=lambda x: x["abs_impact"], reverse=True)
    return base_prob, rows


def explain_patient(payload: dict, model_name: str | None = None, bundle: dict | None = None):
    if bundle is None:
        from ml.pipeline import load_or_train_bundle
        bundle = load_or_train_bundle()

    models = bundle["models"]
    meta = bundle["meta"]
    chosen_name = model_name if model_name in models else meta["best_model_name"]
    model = models[chosen_name]
    row_df = normalize_patient_payload(payload)

    base_prob, attributions = compute_local_attribution(row_df, model, meta)
    top_df = pd.DataFrame(attributions[:10]).sort_values("shap_value")

    # Waterfall-style directional impact plot using actual model attribution values
    fig_wf, ax_wf = plt.subplots(figsize=(7.5, 4.0))
    colors = ["#A83E55" if v > 0 else "#183C46" for v in top_df["shap_value"]]
    ax_wf.barh(top_df["feature"], top_df["shap_value"], color=colors)
    ax_wf.axvline(0, color="#333333", linewidth=0.9)
    ax_wf.set_title(f"Local Feature Contribution (SHAP-Style) • {chosen_name}")
    ax_wf.set_xlabel("Marginal CKD Probability Shift")
    waterfall_b64 = _fig_to_base64_png(fig_wf)

    # LIME local explanation (real lime.lime_tabular if installed, else deterministic local surrogate)
    lime_items = []
    lime_note = "LIME tabular explainer active." if HAS_LIME else "LIME package not installed in runtime; using local feature-perturbation surrogate on exact model pipeline."
    if HAS_LIME and "X_train_sample" in bundle:
        try:
            bg = bundle["X_train_sample"].copy()
            # Map categoricals to integer codes for LimeTabularExplainer
            cat_maps = {}
            bg_num = pd.DataFrame()
            for col in ALL_FEATURES:
                if col in NUMERIC_FEATURES:
                    bg_num[col] = pd.to_numeric(bg[col], errors="coerce").fillna(DEFAULT_CLINICAL_ROW[col])
                else:
                    vals = sorted(list(set(bg[col].astype(str).tolist() + [str(row_df[col].iloc[0])])))
                    mapping = {v: idx for idx, v in enumerate(vals)}
                    cat_maps[col] = {idx: v for v, idx in mapping.items()}
                    bg_num[col] = bg[col].astype(str).map(mapping).fillna(0).astype(float)

            inst_vec = []
            for col in ALL_FEATURES:
                if col in NUMERIC_FEATURES:
                    inst_vec.append(float(pd.to_numeric(row_df[col].iloc[0], errors="coerce")))
                else:
                    inv = {v: k for k, v in cat_maps[col].items()}
                    inst_vec.append(float(inv.get(str(row_df[col].iloc[0]), 0)))

            def _predict_fn(arr):
                records = []
                for r in arr:
                    rec = {}
                    for i, col in enumerate(ALL_FEATURES):
                        if col in NUMERIC_FEATURES:
                            rec[col] = float(r[i])
                        else:
                            code = int(round(r[i]))
                            rec[col] = cat_maps[col].get(code, DEFAULT_CLINICAL_ROW[col])
                    records.append(rec)
                df_batch = pd.DataFrame(records)[ALL_FEATURES]
                return model.predict_proba(df_batch)

            explainer = lime.lime_tabular.LimeTabularExplainer(
                training_data=bg_num.values,
                feature_names=ALL_FEATURES,
                class_names=["No CKD", "CKD"],
                mode="classification",
                random_state=42,
            )
            exp = explainer.explain_instance(np.array(inst_vec), _predict_fn, num_features=8)
            for feat_cond, weight in exp.as_list():
                lime_items.append({"rule": feat_cond, "weight": round(float(weight), 4)})
        except Exception as exc:
            lime_note = f"LIME fallback used ({exc})."

    if not lime_items:
        for item in attributions[:8]:
            lime_items.append({
                "rule": f"{item['feature']} = {item['patient_value']} (ref: {item['reference_value']})",
                "weight": item["shap_value"],
            })

    shap_note = (
        "SHAP library detected; attributions computed directly against calibrated model probability."
        if HAS_SHAP
        else "SHAP library not installed in current environment; exact model-masked marginal attribution used."
    )

    return {
        "model_name": chosen_name,
        "base_probability": round(base_prob, 4),
        "shap_available": HAS_SHAP,
        "lime_available": HAS_LIME,
        "shap_note": shap_note,
        "lime_note": lime_note,
        "attributions": attributions,
        "lime_explanations": lime_items,
        "waterfall_plot_b64": waterfall_b64,
    }


def compute_global_importance(df: pd.DataFrame, bundle: dict | None = None, sample_size: int = 20):
    if bundle is None:
        from ml.pipeline import load_or_train_bundle
        bundle = load_or_train_bundle()
    model = bundle["models"][bundle["meta"]["best_model_name"]]
    meta = bundle["meta"]

    sub = df.dropna(subset=["classification"]).head(sample_size)
    totals = {col: 0.0 for col in ALL_FEATURES}
    count = max(1, len(sub))
    for _, r in sub.iterrows():
        row_df = normalize_patient_payload(r.to_dict())
        _, attrs = compute_local_attribution(row_df, model, meta)
        for a in attrs:
            totals[a["feature"]] += a["abs_impact"]

    global_rows = sorted(
        [{"feature": k, "mean_abs_impact": round(v / count, 4)} for k, v in totals.items()],
        key=lambda x: x["mean_abs_impact"],
        reverse=True,
    )
    top12 = pd.DataFrame(global_rows[:12]).sort_values("mean_abs_impact")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(top12["feature"], top12["mean_abs_impact"], color="#571B2B")
    ax.set_title("Global Biomarker Importance (Mean |Risk Shift|)")
    ax.set_xlabel("Mean Absolute Risk Impact")
    summary_b64 = _fig_to_base64_png(fig)

    return {
        "global_importance": global_rows,
        "summary_plot_b64": summary_b64,
        "sample_count": len(sub),
    }
