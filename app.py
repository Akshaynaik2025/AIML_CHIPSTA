import os
import json
import uuid
import pandas as pd
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template, send_from_directory, send_file

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "timing_violation_model.joblib")
METADATA_PATH = os.path.join(BASE_DIR, "model_metadata.json")
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
EXPORT_DIR = os.path.join(BASE_DIR, "exports")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EXPORT_DIR, exist_ok=True)

# Load model and metadata
print("Loading trained model and metadata...")
model = joblib.load(MODEL_PATH)
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

NUMERIC_FEATURES = metadata["numeric_features"]
CATEGORICAL_FEATURES = metadata["categorical_features"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def calculate_timing_slack(data_dict):
    """
    Calculate physical Static Timing Analysis (STA) timing parameters:
    Data Arrival Time = cell_delay + net_delay + setup_time
    Clock Period = clock_period
    Slack = Clock Period - Data Arrival Time
    """
    try:
        cell_delay = float(data_dict.get("cell_delay_ns", 0))
        net_delay = float(data_dict.get("net_delay_ns", 0))
        setup_time = float(data_dict.get("setup_time_ns", 0))
        clock_period = float(data_dict.get("clock_period_ns", 0))
        
        arrival_time = cell_delay + net_delay + setup_time
        slack = clock_period - arrival_time
        return {
            "arrival_time_ns": round(arrival_time, 4),
            "clock_period_ns": round(clock_period, 4),
            "slack_ns": round(slack, 4),
            "is_negative_slack": slack < 0
        }
    except Exception:
        return {
            "arrival_time_ns": 0.0,
            "clock_period_ns": 0.0,
            "slack_ns": 0.0,
            "is_negative_slack": False
        }


def generate_recommendations(data_dict, is_violation, prob, slack_info):
    """Generate engineering suggestions for timing closure based on path metrics."""
    recs = []
    cell_delay = float(data_dict.get("cell_delay_ns", 0))
    net_delay = float(data_dict.get("net_delay_ns", 0))
    logic_depth = float(data_dict.get("logic_depth", 0))
    fanout = float(data_dict.get("fanout", 0))
    load = float(data_dict.get("output_load_pf", 0))
    slew = float(data_dict.get("input_slew_ns", 0))
    
    if not is_violation and prob < 0.35:
        recs.append("Timing constraint satisfied with positive slack margin.")
        recs.append("Path can be optionally power-optimized by sizing down non-critical gates or switching to high-Vt standard cells.")
        return recs

    # Specific diagnostic rules
    if logic_depth > 30:
        recs.append(f"High Logic Depth ({int(logic_depth)} gates): Consider inserting pipeline registers (retiming) to partition combinational stages.")
    if cell_delay > 2.0:
        recs.append(f"Large Cell Delay ({cell_delay:.2f} ns): Replace high-threshold (HVT) cells on this path with Low-Vt (LVT) fast standard cells.")
    if fanout > 5:
        recs.append(f"High Fanout ({int(fanout)} loads): Insert repeaters/buffer trees to reduce drive loading on the driving pin.")
    if net_delay > 0.4:
        recs.append(f"Excessive Interconnect RC Delay ({net_delay:.2f} ns): Check placement congestion; re-route critical nets onto higher metal layers (M4-M7).")
    if load > 0.5:
        recs.append(f"Elevated Capacitive Load ({load:.2f} pF): Split load or size up driving gate to improve slew rate.")
    if slew > 0.3:
        recs.append(f"Degraded Input Slew ({slew:.2f} ns): Drive strength is weak; buffer the incoming signal to sharpen transition edge.")
    
    if not recs:
        recs.append("Moderate path delay detected near clock boundary. Consider tightening clock skew or performing localized gate resizing.")

    return recs


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metadata", methods=["GET"])
def get_metadata():
    """Return model performance metrics, feature importances, and distribution."""
    return jsonify(metadata)


@app.route("/api/presets", methods=["GET"])
def get_presets():
    """Return curated test path presets."""
    return jsonify(metadata.get("presets", []))


@app.route("/api/predict", methods=["POST"])
def predict_single():
    """Predict timing violation for a single path input."""
    try:
        data = request.get_json(force=True)
        # Prepare DataFrame with expected column order
        cols = [
            "design_type", "path_type", "logic_depth", "cell_count", "fanout",
            "cell_delay_ns", "net_delay_ns", "clock_period_ns", "input_slew_ns",
            "output_load_pf", "setup_time_ns"
        ]
        
        row_dict = {}
        for c in cols:
            val = data.get(c)
            if val is None:
                return jsonify({"error": f"Missing required parameter: {c}"}), 400
            if c in NUMERIC_FEATURES:
                row_dict[c] = float(val)
            else:
                row_dict[c] = str(val)
                
        df_input = pd.DataFrame([row_dict])
        
        prediction = int(model.predict(df_input)[0])
        probabilities = model.predict_proba(df_input)[0]
        violation_prob = float(probabilities[1])
        clean_prob = float(probabilities[0])
        
        slack_info = calculate_timing_slack(row_dict)
        
        # Risk categorization
        if violation_prob >= 0.70:
            risk = "CRITICAL_VIOLATION"
            risk_label = "Severe Timing Violation"
            badge_class = "danger"
        elif violation_prob >= 0.45:
            risk = "WARNING_MARGINAL"
            risk_label = "Marginal Slack / Near-Violation"
            badge_class = "warning"
        elif violation_prob >= 0.20:
            risk = "MODERATE_SAFE"
            risk_label = "Safe (Low Risk)"
            badge_class = "info"
        else:
            risk = "CLEAN_MET"
            risk_label = "Timing Met (Clean Slack)"
            badge_class = "success"
            
        recommendations = generate_recommendations(row_dict, prediction == 1, violation_prob, slack_info)
        
        response = {
            "success": True,
            "prediction": prediction,
            "status": "VIOLATION" if prediction == 1 else "MET",
            "violation_probability": round(violation_prob, 4),
            "clean_probability": round(clean_prob, 4),
            "risk_tier": risk,
            "risk_label": risk_label,
            "badge_class": badge_class,
            "slack_analysis": slack_info,
            "recommendations": recommendations,
            "input_parameters": row_dict
        }
        return jsonify(response)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/batch-predict", methods=["POST"])
def predict_batch():
    """Process uploaded CSV file containing multiple timing paths."""
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
            
        file = request.files["file"]
        if not file.filename.endswith(".csv"):
            return jsonify({"error": "Only CSV files are supported"}), 400
            
        df = pd.read_csv(file)
        
        required_cols = [
            "design_type", "path_type", "logic_depth", "cell_count", "fanout",
            "cell_delay_ns", "net_delay_ns", "clock_period_ns", "input_slew_ns",
            "output_load_pf", "setup_time_ns"
        ]
        
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            return jsonify({
                "error": f"CSV missing required columns: {', '.join(missing)}",
                "expected_columns": required_cols
            }), 400
            
        # Run inference
        X_batch = df[required_cols].copy()
        preds = model.predict(X_batch)
        probs = model.predict_proba(X_batch)[:, 1]
        
        # Calculate slacks
        slacks = (
            X_batch["clock_period_ns"] - (
                X_batch["cell_delay_ns"] + X_batch["net_delay_ns"] + X_batch["setup_time_ns"]
            )
        ).round(4)
        
        # Build enriched output
        result_df = df.copy()
        result_df["predicted_violation"] = preds
        result_df["violation_probability"] = np.round(probs, 4)
        result_df["estimated_slack_ns"] = slacks
        result_df["status"] = np.where(preds == 1, "VIOLATION", "MET")
        
        # Save exported file
        export_filename = f"sta_predictions_{uuid.uuid4().hex[:8]}.csv"
        export_path = os.path.join(EXPORT_DIR, export_filename)
        result_df.to_csv(export_path, index=False)
        
        # Summary statistics
        total = len(df)
        violations = int((preds == 1).sum())
        clean = total - violations
        violation_rate = round(float(violations / total) * 100, 2)
        worst_slack = float(slacks.min())
        best_slack = float(slacks.max())
        
        # Design type breakdown
        design_breakdown = {}
        for d_type, group in result_df.groupby("design_type"):
            d_total = len(group)
            d_viols = int((group["predicted_violation"] == 1).sum())
            design_breakdown[d_type] = {
                "total": d_total,
                "violations": d_viols,
                "violation_rate": round(d_viols / d_total * 100, 1)
            }
            
        # Top 10 worst critical paths
        critical_paths = result_df[result_df["predicted_violation"] == 1].sort_values(
            by=["violation_probability", "estimated_slack_ns"], ascending=[False, True]
        ).head(10).to_dict(orient="records")
        
        # Preview rows (first 15 rows)
        preview_rows = result_df.head(15).to_dict(orient="records")
        
        return jsonify({
            "success": True,
            "export_file": export_filename,
            "summary": {
                "total_paths": total,
                "violations": violations,
                "clean": clean,
                "violation_rate": violation_rate,
                "worst_slack_ns": worst_slack,
                "best_slack_ns": best_slack
            },
            "design_breakdown": design_breakdown,
            "critical_paths": critical_paths,
            "preview_rows": preview_rows
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/download/<filename>")
def download_export(filename):
    """Download generated CSV predictions."""
    safe_name = os.path.basename(filename)
    path = os.path.join(EXPORT_DIR, safe_name)
    if os.path.exists(path):
        return send_file(path, as_attachment=True, download_name=safe_name)
    return jsonify({"error": "File not found"}), 404


@app.route("/api/download-sample")
def download_sample():
    """Download sample CSV template for testing."""
    sample_path = os.path.join(DATA_DIR, "sample_batch_timing_report.csv")
    if os.path.exists(sample_path):
        return send_file(sample_path, as_attachment=True, download_name="sample_batch_timing_report.csv")
    return jsonify({"error": "Sample file not found"}), 404


if __name__ == "__main__":
    print("Starting VLSI Timing Violation Prediction Server on port 5000...")
    app.run(host="0.0.0.0", port=5000, debug=True)
