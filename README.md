# Swiggy Care Copilot

End-to-end food-delivery care operations copilot built on synthetic data (seed `2604`, INR currency). It runs completely locally on CPU using deterministic mock LLM responses—no external API keys or paid services required.

## Repository Structure

```text
swiggy-care-copilot/
├── app.py                   # FastAPI serving (/health, /predict-risk, /triage, /ask)
├── README.md
├── requirements.txt
├── src/
│   ├── generate_data.py     # Synthetic raw data generator (seed 2604)
│   ├── data.py              # Part A: ingestion, cleaning, 80/20 stratified split
│   ├── features.py          # Part A: feature engineering
│   ├── segments.py          # Part B: K-Means customer segmentation
│   ├── train.py             # Part B: refund-risk classifiers & cost thresholding
│   ├── predict.py           # Part B: inference & versioning helpers
│   ├── text.py              # Part C: text cleaning, manual TF-IDF, LR, PyTorch MLP
│   ├── rag.py               # Part D: chunking, cosine similarity, store, retrieval
│   ├── llm.py               # Part D: prompt builder, MIN_SCORE gating, mock LLM
│   ├── tools.py             # Part E: four plain Python tools
│   ├── memory.py            # Part E: 3-part session memory with token limit
│   └── agent.py             # Part E: Perceive-Reason-Act-Observe agent loop
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── prompts/
│   └── system_prompt.md
└── docs/
    ├── data_audit.md
    ├── eda_findings.md
    ├── modelling_report.md
    ├── text_report.md
    ├── rag_report.md
    ├── agent_report.md
    └── api_log.md

  Setup and Local Run
  python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Generate synthetic data (optional if data/raw/ is already present)
python src/generate_data.py

# 2. Run API locally
uvicorn app:app --reload

Endpoints available at http://127.0.0.1:8000:

GET /health

POST /predict-risk

POST /triage

POST /ask

Results Summary
Part A (Data & Features): Cleaning, duplicate removal, missing-value handling, and IQR-based INR outlier checks documented in docs/data_audit.md and docs/eda_findings.md.

Part B (Refund-Risk ML): Best model <MODEL_NAME> with cost-based threshold <THRESHOLD> (FP = INR 15, FN = INR 120). Full metrics and K-Means segment profiles in docs/modelling_report.md.

Part C (Ticket Triage): Manual TF-IDF, CountVectorizer + Logistic Regression, and PyTorch sentence-embedding MLP comparison in docs/text_report.md.

Part D (Policy RAG): Section-based vs. fixed-size chunking, Hit@1 <X>/12, Hit@3 <Y>/12, and MIN_SCORE = <0.42> hallucination gating in docs/rag_report.md.

Part E (Agent & Memory): 4-tool Perceive-Reason-Act-Observe loop with 3-part token-bounded session memory documented in docs/agent_report.md.

Part F (Serving & Parity): FastAPI request logs and batch vs. real-time parity validation in docs/api_log.md.

Model Card
Intended Use: Internal demonstration of automated care triage, refund-risk scoring, and policy Q&A on synthetic food-delivery operations data.

Data: Synthetic orders, tickets, and 12 policy sections (P01–P12) generated with seed 2604. No real customer PII is used.

Decision Threshold: Tuned for asymmetric business cost (FP = INR 15, FN = INR 120).

Limitations: Trained strictly on synthetic distributions; the local mock_llm extracts grounded statements rather than performing open-ended generation.

Monitoring and Retraining
Track input feature drift (order value, delivery delay, missing rates) and prediction score distributions against the training split.

Monitor refund-risk precision/recall and business cost per 1,000 orders as well as RAG out-of-scope refusal rates.

Retrain when sustained drift or cost degradation is observed, regenerating artifacts and updating the model version.

Versioning
Active model version is tracked in app.py (ACTIVE_MODEL_VERSION) and inference helpers in src/predict.py.

Model artifacts in models/, processed datasets in data/processed/, and reports in docs/ are committed alongside the code that produced them on main.

Responsible AI Checklist
[x] Synthetic data only (zero real customer PII)

[x] Runs locally on CPU with deterministic mock_llm

[x] Source citations ([P01]–[P12], [MEMORY]) required for RAG answers

[x] Out-of-scope questions refused via MIN_SCORE gating (No policy found for this question.)

[x] Transparent metrics, limitations, and batch vs. real-time parity documented in docs/

Versions Used
Python: <e.g., 3.11.x>

scikit-learn: <from requirements.txt>

PyTorch: <from requirements.txt>

sentence-transformers: <from requirements.txt>

FastAPI: <from requirements.txt>

Pydantic: <from requirements.txt>
