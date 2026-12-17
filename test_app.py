import os
import json
import io
from app import app

def run_tests():
    print("=== Testing CHIP-STA Web Application Endpoints ===")
    client = app.test_client()

    # Test 1: GET /
    print("\n[Test 1] Testing GET / (Dashboard HTML)...")
    resp = client.get("/")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
    assert b"CHIP" in resp.data
    print("PASS: Dashboard HTML rendered successfully.")

    # Test 2: GET /api/metadata
    print("\n[Test 2] Testing GET /api/metadata...")
    resp = client.get("/api/metadata")
    assert resp.status_code == 200
    meta = resp.get_json()
    assert "best_model_name" in meta
    assert "all_models_metrics" in meta
    assert "feature_importance" in meta
    print(f"PASS: Metadata loaded. Best model: {meta['best_model_name']}")

    # Test 3: POST /api/predict (Safe path - should be MET)
    print("\n[Test 3] Testing POST /api/predict (Safe ALU Path)...")
    safe_payload = {
        "design_type": "ALU", "path_type": "reg_to_reg", "logic_depth": 12,
        "cell_count": 28, "fanout": 2, "cell_delay_ns": 0.85,
        "net_delay_ns": 0.15, "clock_period_ns": 3.2,
        "input_slew_ns": 0.12, "output_load_pf": 0.25, "setup_time_ns": 0.15
    }
    resp = client.post("/api/predict", json=safe_payload)
    assert resp.status_code == 200
    res_safe = resp.get_json()
    print("Safe path response:", res_safe)
    assert res_safe["prediction"] == 0
    assert res_safe["status"] == "MET"
    assert res_safe["slack_analysis"]["slack_ns"] > 0
    print("PASS: Safe path predicted MET with positive slack.")

    # Test 4: POST /api/predict (Critical Multiplier - should be VIOLATION)
    print("\n[Test 4] Testing POST /api/predict (Critical Multiplier Path)...")
    viol_payload = {
        "design_type": "Multiplier", "path_type": "reg_to_reg", "logic_depth": 44,
        "cell_count": 95, "fanout": 5, "cell_delay_ns": 3.10,
        "net_delay_ns": 0.58, "clock_period_ns": 2.8,
        "input_slew_ns": 0.35, "output_load_pf": 0.75, "setup_time_ns": 0.31
    }
    resp = client.post("/api/predict", json=viol_payload)
    assert resp.status_code == 200
    res_viol = resp.get_json()
    print("Violation path response:", res_viol)
    assert res_viol["prediction"] == 1
    assert res_viol["status"] == "VIOLATION"
    assert res_viol["slack_analysis"]["slack_ns"] < 0
    print("PASS: Critical path predicted VIOLATION with negative slack and recommendations.")

    # Test 5: POST /api/batch-predict
    print("\n[Test 5] Testing POST /api/batch-predict with sample report...")
    sample_csv_path = os.path.join(os.path.dirname(__file__), "data", "sample_batch_timing_report.csv")
    with open(sample_csv_path, "rb") as f:
        data = {
            "file": (io.BytesIO(f.read()), "sample_batch_timing_report.csv")
        }
    resp = client.post("/api/batch-predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    batch_res = resp.get_json()
    assert batch_res["success"] is True
    print(f"PASS: Batch inference processed {batch_res['summary']['total_paths']} paths.")
    print(f"Summary: Violations: {batch_res['summary']['violations']}, Clean: {batch_res['summary']['clean']}, WNS: {batch_res['summary']['worst_slack_ns']} ns")

    # Test 6: GET /api/download-sample
    print("\n[Test 6] Testing GET /api/download-sample...")
    resp = client.get("/api/download-sample")
    assert resp.status_code == 200
    print("PASS: Sample CSV download endpoint verified.")

    print("\n==========================================")
    print("ALL 6 TESTS PASSED WITH 100% SUCCESS!")
    print("==========================================")

if __name__ == "__main__":
    run_tests()
