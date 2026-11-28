# VinAI · Wine Quality Analyzer & Intelligence System
### 2nd Year Engineering AIML Project & LLD Submission

A web-based AI/ML application predicting wine sensory quality scores (3 to 8), cellar aging lifespan, and market price valuation from 11 physico-chemical measurements. Built to fulfill the complete **Low Level Design (LLD)** specifications from the course guidelines.

---

## 🌟 Key Features Implemented

1. **Machine Learning Ensembles & Neural Networks**
   - **Random Forest**: Balanced ensemble with 150 decision trees.
   - **Gradient Boosting**: Sequential gradient boosted trees for fine gradient error reduction.
   - **Neural Network (MLP)**: Deep Multi-Layer Perceptron (64, 32 hidden layers) with ReLU activation and Adam optimizer.

2. **"Scores Careful" — Multi-Metric Evaluation**
   - Addresses PDF Guideline: *"Most wines score 5 or 6, so accuracy alone flatters the model. How to measure: MAE or F1."*
   - Implements **Macro F1**, **Weighted F1**, **Mean Absolute Error (MAE)**, Precision, Recall, and Confusion Matrices across all models.

3. **Sample Balancing Analysis**
   - Side-by-side comparison of **Raw Imbalanced Dataset** (82.7% samples in scores 5 & 6) vs **Balanced Training Sample** (SMOTE-style oversampling with Gaussian perturbation).
   - Shows how class balancing rescues minority classes (scores 3, 4, 7, 8).

4. **Explainable AI (XAI) & Chemical Feature Importance**
   - Implements **Permutation Feature Importance** (External model-agnostic XAI method) evaluated on unseen test data.
   - Compares with internal Random Forest Gini Impurity and Gradient Boosting Gain.
   - Chemical domain explanations for all 11 features:
     - **Alcohol (#1 Driver)**: Provides structural warmth, body, and sensory sweetness.
     - **Sulphates (#2 Driver)**: Antioxidant preserving fresh esters and delaying oxidation.
     - **Volatile Acidity (#3 Inverse Driver)**: Acetic acid vinegar smell; higher levels ruin quality.

5. **Sommelier Intelligence: Aging Potential & Market Price Tier**
   - **Aging Potential & Cellar Life**: Computes cellar lifespan (1–2 yrs "Drink Fresh", 3–5 yrs "Cellar", 6–9 yrs "Reserve", 10–15+ yrs "Vintage") from acidity, pH balance, alcohol preservative strength, and sulphates.
   - **Market Price Tier Valuation**: Estimates retail market category and price range ($8–$14 Table Wine, $14–$24 Commercial, $25–$45 Premium, $50–$95 Reserve, $100–$220+ Collector).

6. **Batch CSV Predictor & Ingestion**
   - Upload CSV batches, validate 11 required columns, run multi-model inference, and export augmented CSV with predictions.

7. **Full Low Level Design (LLD) Document & Live Test Runner**
   - Directly adheres to the 8-slide PDF template:
     - **Part 1 · Section 1**: Introduction, Scope, Intended Audience, System Overview & Block Diagram
     - **Part 1 · Section 2**: Sequence Diagram, Navigation Flow, 11-Input Attribute & Validation Table
     - **Part 1 · Section 2 (2nd Half)**: Client/Server Validations, Component Class Signatures, Configuration
     - **Part 1 · Section 3**: Data Design & Schema
     - **Part 1 · Section 4**: Session Management & In-Memory Model Caching
     - **Part 1 · Section 5, 6, 7**: Unit Test Matrix (UT-01 to UT-04), Assumptions, Academic References
   - **Live Unit Test Suite**: Interactive button to execute UT-01 to UT-04 on the fly.
   - **One-Click Export to Markdown**: Export the full academic report for project submission.

---

## 🚀 How to Run the Website

### Step 1: Open Terminal or Command Prompt
Navigate to the project directory:
```bash
cd "C:\Users\ABHINAV MADDI\.gemini\antigravity\scratch\wine-quality-analyzer"
```

### Step 2: Launch the Flask Server
```bash
python app.py
```
*(Or simply double click `run_app.bat`)*

### Step 3: Open in Browser
Visit: **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

---

## 🧪 Running the LLD Unit Tests
To run the automated test suite from the terminal:
```bash
python test_lld.py
```
Outputs:
```text
....
----------------------------------------------------------------------
Ran 4 tests in 0.44s
OK
```

---

## 📁 Directory Structure
```text
wine-quality-analyzer/
├── app.py                  # Flask Web Server & REST API endpoints
├── ml_pipeline.py          # ML pipeline (DataLoader, Balancer, RF, GBDT, MLP, XAI, Sommelier)
├── test_lld.py             # Unit tests (UT-01, UT-02, UT-03, UT-04)
├── wine_data.csv           # 1,143 row UCI Wine Quality Dataset
├── run_app.bat             # One-click Windows launcher
├── README.md               # Student project & viva documentation
├── models/
│   ├── scaler.joblib       # Fitted StandardScaler
│   ├── random_forest.joblib# Trained Random Forest Model
│   ├── gradient_boosting.joblib # Trained Gradient Boosting Model
│   ├── neural_network.joblib    # Trained MLP Neural Network Model
│   └── pipeline_summary.json    # Pre-computed metrics, balancing & XAI rankings
└── templates/
    └── index.html          # Interactive Glassmorphic Web Application (Tailwind + Chart.js + Mermaid)
```
