# CHIP-STA: Machine Learning Timing Violation Analysis & Prediction System

A modern, high-performance web application for **Static Timing Analysis (STA)** timing violation prediction in VLSI and digital ASIC/SoC designs.

Powered by an ensemble **Random Forest Classifier** trained on 10,000 timing paths across 8 digital architecture types.

---

## 🚀 Key Features

1. **⚡ Single Path Timing Inspector:**
   - Real-time prediction of setup timing violations (`VIOLATION` vs `MET`).
   - Violation probability and confidence score gauge.
   - Dynamic slack calculation:
     $$\text{Arrival Time } (T_{\text{arr}}) = T_{\text{cell}} + T_{\text{net}} + T_{\text{setup}}$$
     $$\text{Slack } (\Delta T) = T_{\text{clk}} - T_{\text{arr}}$$
   - Live interactive visual timing budget bar showing cell delay, wire net delay, and setup margins.
   - Tailored EDA timing closure recommendations (retiming, Vt swaps, buffering, metal layer re-routing).

2. **📁 Batch CSV Timing Report Auditor:**
   - Upload post-synthesis or post-route CSV timing reports.
   - Bulk classification of thousands of paths in sub-seconds.
   - Summary statistics: Total Paths, Violations Count, Clean Met Count, Worst Negative Slack (WNS).
   - Filterable results table with live search.
   - One-click export of enriched CSV reports with predictions, probabilities, and estimated slacks.
   - Built-in sample CSV generator for immediate one-click testing.

3. **📊 Model Intelligence & Analytics:**
   - Permutation feature importance analysis showing that **Clock Period**, **Cell Delay**, and **Logic Depth** are the primary drivers of timing violations.
   - Benchmark comparison across Random Forest, Extra Trees, and Logistic Regression.
   - Interactive Confusion Matrix with Precision, Recall, and Specificity metrics.

4. **📖 Static Timing Analysis Reference:**
   - Theoretical formulation of synchronous register-to-register setup timing.
   - Circuit timing diagrams.

---

## 📊 Model Performance Metrics

| Model Metric | Value |
|---|---|
| **Best Model** | **Random Forest Classifier** (400 estimators, balanced) |
| **Accuracy** | **98.80%** |
| **Precision** | **97.54%** |
| **Recall** | **98.75%** |
| **F1-Score** | **98.14%** |
| **ROC-AUC** | **0.9987** |

---

## 🛠️ Quick Start

### 1. Run the Web Application
Open PowerShell or Command Prompt in the `timing_violation_app` folder:
```bash
cd timing_violation_app
python app.py
```
*Or double-click `start_server.bat`.*

### 2. Open in Your Browser
Navigate to:
```
http://localhost:5000
```

---

## 📂 Project Structure

```
timing_violation_app/
│
├── app.py                         # Flask web server & REST API
├── train_model.py                 # ML training & feature importance pipeline
├── test_app.py                    # Automated test suite (6 tests)
├── timing_violation_model.joblib  # Serialized trained model pipeline
├── model_metadata.json            # Model metrics, feature importances & presets
├── start_server.bat               # One-click Windows launcher
│
├── data/
│   ├── timing_dataset.csv         # Full 10,000-row training dataset
│   └── sample_batch_timing_report.csv  # 25-path sample report for testing
│
├── templates/
│   └── index.html                 # Modern VLSI/EDA styled dashboard
│
└── uploads/ & exports/            # Storage for batch processing
```
