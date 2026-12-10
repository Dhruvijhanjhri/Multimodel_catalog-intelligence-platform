# Multimodal Catalog Intelligence Platform

An AI-powered catalog intelligence platform for e-commerce that combines computer vision, natural language processing, semantic similarity search, machine learning, and human-in-the-loop review to improve product catalog quality.

The platform supports existing catalog analysis, seller product submissions, bulk catalog ingestion, image-text consistency checks, duplicate candidate retrieval, product taxonomy validation, administrative review, model evaluation, and system monitoring.

## Overview

E-commerce catalogs contain products from multiple sellers, often with inconsistent titles, incorrect categories, duplicate listings, and mismatched images. Manual validation becomes time-consuming as catalog size grows.

The Enterprise Multimodal Catalog Intelligence Platform aims to automate these quality checks while retaining human oversight for products that require additional review.

The system combines multimodal representations, category prediction, similarity search, validation rules, review workflows, and model evaluation to help identify potentially problematic listings.

## Key Features

### 1. AI Product Classification
Predicts a product category using the project's trained multimodal classification model.

### 2. Multimodal Image-Text Validation
Uses OpenCLIP representations to evaluate the semantic relationship between a product image and its title or description.

### 3. Similar Product Retrieval
Uses FAISS-based similarity search to retrieve the top five similar catalog products for comparison.

### 4. Duplicate Candidate Detection
Identifies potentially duplicate or highly similar listings using similarity scores. Retrieved matches are candidates for further inspection, not guaranteed duplicates.

### 5. Seller Product Intelligence
Allows sellers to analyze product information, view AI predictions and validation results, and submit products to the catalog.

### 6. Bulk Catalog Ingestion
Accepts a CSV catalog and associated product images for batch processing. In a verified demonstration run, all 10 submitted products were processed successfully.

### 7. Human-in-the-Loop Review
Maintains a review queue for products flagged for issues such as low confidence, image-text mismatch, taxonomy uncertainty, and possible duplication. Administrators can approve or reject flagged items.

### 8. Intelligence and Monitoring Dashboard
Displays catalog and embedding counts, prediction and confidence metrics, review activity, ingestion history, and visual summaries such as category distribution and review-queue reasons.

### 9. Model Evaluation Dashboard
Provides a dedicated dashboard for viewing saved model evaluation reports, including:

- Validation and test accuracy.
- Macro and weighted precision, recall, and F1-score.
- Per-category performance metrics.
- Validation and test confusion matrices.
- Evaluation run metadata and checkpoint information.
- Historical evaluation runs.

Evaluation reports are saved as JSON and CSV files, allowing results to be inspected and compared across evaluation runs.

### 10. Automated Testing
Includes automated tests for prediction API validation, taxonomy validation, decision logic, human feedback, and drift-monitoring components.

## System Architecture

```text
                  Seller / Administrator
                           |
                           v
                 Streamlit Frontend
              Interactive Application UI
                           |
                           v
              FastAPI Application (In-Process)
                HTTPX ASGI Transport
                           |
          +----------------+----------------+
          |                |                |
          v                v                v
    AI Prediction     Catalog and       Review and
    and Validation    Ingestion Logic   Feedback Logic
          |                |                |
          v                v                v
       OpenCLIP       Database Layer    Review Queue
          |
          v
    Image/Text Features
          |
          v
    Classification Model
          |
          v
    Predicted Category

       Similarity and Retrieval
                 |
                 v
              FAISS
                 |
                 v
       Similar Product Candidates

       Monitoring and Evaluation
                 |
                 v
    Metrics | Ingestion History | Charts
    Drift Status | Human Feedback Quality
                 |
                 v
         Model Evaluation
                 |
                 v
    Validation/Test Metrics
    Per-Class Metrics | Confusion Matrix
    Saved Reports | Evaluation History
```

The Streamlit frontend invokes the FastAPI application in-process through HTTPX's ASGI transport. The current application therefore does not require a separately running Uvicorn backend for normal Streamlit use.

The FastAPI application coordinates prediction, validation, catalog operations, review workflows, and monitoring endpoints.

OpenCLIP provides multimodal representations, while the classification model and FAISS retrieval component support category prediction and similar-product discovery.

The project includes PostgreSQL/Supabase integration and SQLite-based review-queue components. The exact storage responsibility depends on the relevant module.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | Streamlit, Python |
| Backend API | FastAPI, Python |
| API integration | HTTPX, ASGI Transport |
| Multimodal representation | OpenCLIP, ViT-B-32 |
| Machine learning | PyTorch, scikit-learn |
| Data processing | NumPy, Pandas |
| Similarity search | FAISS |
| Database integration | PostgreSQL/Supabase and SQLite components |
| Visualization | Streamlit charts and dashboard components |
| Testing | Python unittest, pytest, FastAPI test client |

## Dataset and Taxonomy

The project uses data derived from the **Amazon Berkeley Objects (ABO)** dataset and associated catalog-processing assets.

The verified embedding metadata contained:

- Training embeddings: 23,466 records.
- Validation embeddings: 5,030 records.
- Test embeddings: 5,031 records.
- Embedding dimension: 512.

A small number of records in the original split files did not have corresponding embedding metadata. Evaluation was performed on the available aligned embedding records.

The platform uses six product taxonomy categories:

- `Electronics_Accessories`
- `Fashion_Travel`
- `Footwear`
- `Furniture`
- `Hardware_HomeImprovement`
- `Home_Kitchen`

The taxonomy supports category prediction, validation, and the identification of potentially inconsistent product listings.

## Machine Learning and Retrieval Pipeline

### Product Analysis

```text
Product Image + Title + Description
                  |
                  v
          Input Validation
                  |
                  v
       Image/Text Representation
                  |
                  v
       Category Classification
                  |
                  v
      Image-Text Consistency Check
                  |
                  v
       Taxonomy and Decision Rules
                  |
                  v
       Prediction and Review Result
```

The category prediction, image-text similarity, and review decision serve different purposes. Prediction confidence expresses the model's confidence in its predicted class; it is not the same as independently measured classification accuracy.

### Similar Product Retrieval

```text
Catalog Product
       |
       v
Feature / Embedding Representation
       |
       v
FAISS Similarity Search
       |
       v
Top-5 Similar Product Candidates
```

The retrieval component helps users compare potentially related listings. Similarity scores indicate relative similarity under the retrieval method and should not be interpreted as calibrated probabilities of duplication.

## Model Evaluation

The platform includes a reproducible evaluation pipeline for the trained multimodal classification model.

### Model Architecture

The classification model combines image and text embeddings into a 1,024-dimensional input representation.

```text
Image Embedding (512)
          +
Text Embedding (512)
          |
          v
Concatenated Input (1024)
          |
          v
       Linear
      1024 -> 512
          |
          v
        ReLU
       Dropout
          |
          v
       Linear
       512 -> 256
          |
          v
        ReLU
       Dropout
          |
          v
       Linear
       256 -> 128
          |
          v
        ReLU
          |
          v
       Linear
        128 -> 6
          |
          v
   Predicted Category
```

### Evaluation Methodology

The evaluation script is:

```powershell
python scripts/evaluate_model.py models\multimodal_classifier.pt
```

The evaluation pipeline:

1. Loads the saved classification checkpoint.
2. Loads the aligned image and text embeddings for validation and test splits.
3. Validates embedding dimensions and label ranges.
4. Evaluates the model using inference mode without gradient updates.
5. Calculates accuracy, precision, recall, and F1-score.
6. Calculates macro and weighted metrics.
7. Generates per-category metrics and confusion matrices.
8. Saves a timestamped evaluation report.

The validation split is used for model validation. The held-out test split is evaluated separately and is not used for model selection in the recorded evaluation protocol.

### Recorded Evaluation Results

<text>Evaluation run: `20261107T060444Z`</text>

<text>Checkpoint: `models/multimodal_classifier.pt`</text>

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 98.35% | 97.65% |
| Macro Precision | 97.92% | 97.16% |
| Macro Recall | 97.92% | 96.84% |
| Macro F1-score | 97.92% | 96.99% |
| Weighted Precision | 98.35% | 97.67% |
| Weighted Recall | 98.35% | 97.65% |
| Weighted F1-score | 98.35% | 97.65% |

Test evaluation details:

- Correct predictions: 4,913
- Incorrect predictions: 118
- Total evaluated samples: 5,031

### Per-Category Test Performance

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Electronics_Accessories | 100.00% | 99.87% | 99.93% | 1,500 |
| Fashion_Travel | 97.31% | 96.66% | 96.98% | 299 |
| Footwear | 99.92% | 100.00% | 99.96% | 1,200 |
| Furniture | 93.52% | 96.76% | 95.11% | 895 |
| Hardware_HomeImprovement | 97.02% | 95.00% | 96.00% | 240 |
| Home_Kitchen | 95.19% | 92.75% | 93.96% | 897 |

These values are from the saved evaluation report and describe the recorded evaluation run, not a guarantee of future production performance.

### Evaluation Report Storage

Reports are saved under:

```text
reports/
└── model_evaluations/
    ├── latest.json
    └── 20261107T060444Z/
        ├── report.json
        ├── validation_per_class_metrics.csv
        ├── test_per_class_metrics.csv
        ├── validation_confusion_matrix.csv
        └── test_confusion_matrix.csv
```

Each new evaluation run generates a timestamped report directory and updates `latest.json`.

### Model Evaluation Dashboard

The Streamlit application provides a dedicated Model Evaluation page.

It displays:

- Evaluation report metadata.
- Validation and test performance.
- Category-level metrics.
- Performance charts and confusion matrices.
- Evaluation protocol and historical evaluation runs.
- Saved evaluation reports.

The page is accessible through the **Model Evaluation** option in the Streamlit sidebar.

## Seller and Administrative Workflows

### Seller Workflow

1. Select an existing product or provide new product information.
2. Upload or select the relevant product image.
3. Request AI analysis.
4. Review the predicted category, confidence, and validation results.
5. Submit the product to the catalog.
6. For bulk ingestion, upload a catalog CSV and its associated product images.
7. View submitted products and their review status.

### Administrative Review Workflow

1. Retrieve products flagged by validation and review rules.
2. Inspect the product information, predicted category, confidence, and review reasons.
3. Approve or reject a product.
4. Persist the review decision.
5. Refresh the queue to verify that the reviewed item is no longer pending.

The review workflow provides human oversight rather than assuming that every AI prediction is correct.

## API Endpoints

The FastAPI backend includes the following endpoints.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/predict` | Product prediction and validation |
| GET | `/seller/products` | Retrieve seller products |
| POST | `/seller/products` | Submit a seller product |
| POST | `/seller/bulk-products` | Process bulk catalog uploads |
| GET | `/ingestion-events` | Retrieve ingestion events |
| POST | `/find-duplicates` | Retrieve similar product candidates |
| GET | `/review-queue` | Retrieve pending review items |
| POST | `/product-reviews` | Record product review information |
| PUT | `/review-queue/{item_id}/approve` | Approve a review item |
| PUT | `/review-queue/{item_id}/reject` | Reject a review item |
| DELETE | `/review-queue/{review_id}` | Delete a review item |
| GET | `/metrics` | Retrieve monitoring metrics |
| GET | `/drift-monitoring` | Retrieve drift-monitoring results |
| GET | `/human-feedback-quality` | Retrieve human-feedback quality information |
| GET | `/dashboard-charts` | Retrieve dashboard chart data |
| GET | `/model-versions` | Retrieve model-version information |
| GET | `/model-evaluation/latest` | Retrieve the latest saved model evaluation |
| GET | `/model-evaluation/history` | Retrieve historical evaluation runs |
| GET | `/` | Root endpoint |

The Streamlit frontend provides the following navigation pages:

| Page | Purpose |
|---|---|
| Home | Platform overview and capabilities |
| Seller Portal | Seller workspace and product submission |
| Product Intelligence | AI-powered product analysis and validation |
| My Products | View submitted products and review status |
| Bulk Catalog Upload | Upload and process catalog data |
| Admin Dashboard | Administrative metrics and overview |
| Review Queue | Human review and product decisions |
| Ingestion History | Catalog ingestion records |
| Monitoring | Platform and model monitoring |
| Model Evaluation | Model evaluation reports and performance metrics |

The exact request parameters and response schemas for the FastAPI endpoints are available through the FastAPI implementation and its interactive API documentation.

## Local Setup

### Prerequisites

- Python 3.12
- Git
- Project dependencies
- Required model and embedding artifacts
- PostgreSQL/Supabase database configuration

### Install Dependencies

From the project root, create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the application dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r frontend/requirements.txt
```

### Configuration

Configure the database connection using the `DATABASE_URL` environment variable.

For local development, place the required configuration in a root-level `.env` file. Do not commit database credentials, passwords, API keys, or other secrets to version control.

### Start the Application

From the project root, activate the virtual environment and run:

```powershell
streamlit run frontend/streamlit_app.py
```

Open the application at:

```text
http://localhost:8501
```

The Streamlit application invokes the FastAPI application in-process using HTTPX ASGI transport. A separate Uvicorn process is not required for normal application usage.

### Run Model Evaluation

From the project root:

```powershell
python scripts/evaluate_model.py models\multimodal_classifier.pt
```

Generated evaluation reports are stored in:

```text
reports\model_evaluations\
```

## Deployment

The application is intended for deployment using Streamlit Community Cloud.

### Streamlit Community Cloud Configuration

| Setting | Value |
|---|---|
| Repository | `Dhruvijhanjhri/Multimodel_catalog-intelligence-platform` |
| Branch | `main` |
| Main file path | `frontend/streamlit_app.py` |
| Dependencies | `frontend/requirements.txt` |

Configure the database connection in the Streamlit Cloud application secrets:

```toml
DATABASE_URL = "your_database_connection_string"
```

Keep credentials in Streamlit secrets rather than committing them to the repository.

The required model and embedding artifacts must also be available in the deployed repository or through a configured artifact-storage location. The current repository setup includes the required artifacts.

Deployment should be considered complete only after the public application has been launched and its core workflows have been tested.

## Testing and Demonstration Results

The following workflows have been verified through manual functional checks and automated tests.

| Test area | Observed result |
|---|---|
| Existing catalog analysis | Product prediction and similar-product retrieval worked |
| Seller AI analysis | Product category and validation results displayed |
| Seller product submission | Success message displayed and product returned by the API |
| Seller product listing | Submitted products displayed correctly in the seller product list |
| Bulk catalog ingestion | 10 of 10 products processed in the demonstration batch |
| Admin rejection | Rejection succeeded and item disappeared from the pending queue after refresh |
| Admin approval | Approval succeeded and item disappeared from the pending queue after refresh |
| Monitoring dashboard | Metrics, ingestion history, and charts were visible |
| Model evaluation dashboard | Saved evaluation metrics, charts, confusion matrices, and history displayed |
| Python syntax validation | Evaluation, API, and frontend Python files compiled successfully |
| Prediction API regression tests | 18 tests passed |

An earlier full test run reported 37 tests passing across five test modules.

The focused prediction API regression tests were run using:

```powershell
python -m pytest tests/test_predict_api.py -q
```

Result: **18 passed**.

The earlier full test suite was run using:

```powershell
python -m unittest tests.test_decision_engine tests.test_drift_monitoring tests.test_human_feedback tests.test_taxonomy_validator tests.test_predict_api -v
```

Result: **37 tests ran, all OK**.

These results establish the tested behavior of the current implementation; they do not establish that every prediction, review decision, or ingestion scenario will be correct.

## Monitoring and Model Quality

The monitoring dashboard combines configured model metrics with live operational indicators covering catalog volume, predictions, confidence, human reviews, ingestion activity, and data drift.

### Recorded Model Evaluation

The saved evaluation run reported:

| Metric | Value |
|---|---:|
| Test Accuracy | 97.65% |
| Validation Accuracy | 98.35% |
| Test Macro F1-score | 96.99% |
| Validation Macro F1-score | 97.92% |

These metrics are generated by the evaluation script and stored in the model evaluation report directory.

### Operational Monitoring

The monitoring dashboard has displayed the following recorded system snapshot:

| Metric | Observed Value |
|---|---:|
| Total Products | 23,466 |
| Total Embeddings | 23,466 |
| Pending Reviews | 1,516 |
| Live Predictions | 23,503 |
| Average Prediction Confidence | 99.78% |
| Low-Confidence Prediction Rate | 0.19% |
| Human Reviews | 14 |
| Observed Validated Accuracy | 80.00% |
| Validated Predictions | 10 |
| Total Ingestion Events | 8 |
| Processed Ingestion Events | 4 |
| Failed Ingestion Events | 1 |
| Ingestion Failure Rate | 12.50% |

Operational values represent a recorded system snapshot and may change as the catalog and review workflows are used. Prediction confidence is distinct from classification accuracy. The observed validated accuracy is based on a limited number of reviewed predictions and should not be treated as a reliable estimate of general model performance.

### Current Limitations and Improvement Areas

- **Evaluation traceability:** Continue linking evaluation reports to datasets, model versions, and checkpoint metadata.
- **Validation coverage:** Expand the set of human-reviewed predictions before drawing conclusions about observed model quality.
- **Drift monitoring:** Collect sufficient representative observations to support meaningful drift analysis. Current drift indicators may report `INSUFFICIENT_DATA`.
- **Catalog quality:** Continue improving validation of category assignments, image-text consistency, and duplicate candidates.
- **Data integrity:** Strengthen duplicate-submission prevention and catalog input validation.
- **Ingestion reliability:** Improve error reporting and monitoring for failed or partially processed batch uploads.
- **Deployment readiness:** Validate production configuration, service connectivity, data persistence, and model artifact availability.

These improvements prioritize measurable model quality, reliable data processing, and transparent operational monitoring.

## Project Status

The project currently includes:

- Multimodal product classification and validation.
- Similarity retrieval and duplicate candidate detection.
- Seller-facing product analysis and submission.
- Bulk catalog ingestion.
- Administrative human-in-the-loop review.
- Intelligence and monitoring dashboard.
- Reproducible model evaluation and evaluation dashboard.
- Saved evaluation reports and evaluation-history endpoints.

The core local application and model evaluation workflows have been implemented and tested.

The next major phase is deployment readiness, including production configuration, database connectivity, model artifact management, security, and end-to-end testing.

## Future Work

Planned areas for continued development include:

- Stronger catalog input validation and duplicate prevention.
- More robust bulk-ingestion error handling and reporting.
- Better coverage of taxonomy and image-text validation edge cases.
- Improved human-feedback quality measurement.
- Evidence-based drift and model-quality evaluation.
- Broader automated integration tests.
- Production deployment and operational monitoring.
- Performance and reliability testing under realistic workloads.

The priority is to improve the reliability and verifiability of the existing workflows before expanding the feature set.

## License and Data Usage

Review the applicable licenses and terms for the source code, dependencies, pretrained models, and datasets before distributing or deploying the project. Add a project-specific license only after the repository owners have selected one.