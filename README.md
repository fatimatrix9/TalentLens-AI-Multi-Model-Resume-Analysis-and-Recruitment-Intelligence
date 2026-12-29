<div align="center">

# TalentLens AI
### Multi-Model Resume Analysis and Recruitment Intelligence Prototype

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-TF--IDF%20%2B%20Embeddings-6759D1)
![XGBoost](https://img.shields.io/badge/XGBoost-Classification-F28C28)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)

</div>

**Project maintainer:** Fatima Ali  
**University:** Middlesex University Dubai  
**Degree:** BSc Artificial Intelligence and Data Science

## Overview

TalentLens AI is an experimental natural-language processing and machine-learning prototype that demonstrates how a multistage architecture can compare resume text with job descriptions. It combines classical keyword analysis, transformer-based semantic similarity and an XGBoost classifier in a single pipeline, exposed through a Python REST API and two interactive interfaces.

The project explores the trade-off between inexpensive lexical scoring and more computationally intensive semantic analysis. Rather than send every document directly to a transformer, the cascade applies a keyword filter first, ranks the remaining texts by their semantic similarity and then demonstrates a classification stage using engineered features.

**Scope:** This is a learning and portfolio prototype for experimentation with synthetic documents. The classifier is trained on generated examples, not verified employment outcomes. Its outputs are not validated indicators of a person's qualifications or suitability and must not be used to make or recommend real hiring, rejection or shortlisting decisions.

## Features

- **Document intake:** accepts resume text and extracts text from PDFs with embedded text.
- **Lexical matching:** computes TF-IDF cosine similarity and identifies matched and missing keywords.
- **Semantic similarity:** compares document, skill and responsibility text using Sentence Transformers.
- **Multistage orchestration:** passes results between models and reports stage-level processing times and counts.
- **Classification demonstration:** produces experimental three-class outputs and model scores using XGBoost trained on synthetic data.
- **Model inspection:** exposes model descriptions, keyword coverage, similarity metrics and global feature importance.
- **Web interface:** a standalone HTML, CSS and JavaScript client communicates with FastAPI.
- **Interactive dashboard:** a Streamlit interface runs the pipeline directly and visualises intermediate results.
- **Technical documentation and notebook:** model notes, comparative examples and a baseline test suite.

## Architecture

```mermaid
flowchart TD
    A["Synthetic job description and example resumes"] --> B["Web interface"]
    A --> C["Streamlit dashboard"]
    B --> D["FastAPI REST endpoints"]
    D --> E["PDF text extraction / text input"]
    E --> F["Pipeline orchestrator"]
    C --> F
    F --> G["Stage 1 · TF-IDF lexical comparison"]
    G --> H["Stage 2 · Sentence Transformer similarity"]
    H --> I["Stage 3 · XGBoost synthetic classification"]
    I --> J["Experimental labels, similarity scores, timings"]
    J --> K["Result visualisation and model inspection"]
```

The web client uses the API, while the dashboard imports the same Python pipeline directly. Model initialisation occurs when the API or dashboard starts. The pretrained embedding model may require a download on the first run, and the third-stage classifier trains from synthetic data at startup.

## Technology stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Programming | Python | Model orchestration, API and analysis |
| Lexical NLP | scikit-learn | TF-IDF vectorisation and cosine similarity |
| Semantic NLP | Sentence Transformers | Text embeddings and semantic similarity |
| Classifier | XGBoost | Synthetic three-class prediction |
| Data processing | NumPy, pandas, SciPy | Numerical and tabular operations |
| Backend | FastAPI, Pydantic, Uvicorn | Request handling and structured responses |
| PDF handling | pypdf, python-multipart | Extract text from uploaded PDF files |
| Frontend | HTML5, CSS3, JavaScript | Browser-based client |
| Dashboard | Streamlit, Plotly | Interactive analysis and charts |
| Experimentation | Jupyter Notebook | Model-comparison examples |
| Testing | pytest | Baseline model and pipeline tests |
| Deployment configuration | Docker Compose | Supplied service configuration; incomplete without a Dockerfile |

## Model pipeline

### Stage 1 — Classical text matching

The first stage converts the job description and resume texts into TF-IDF vectors. Its configuration uses English stopword removal, unigram and bigram features, sublinear term frequency, a 10,000-feature limit and a minimum document frequency of two.

Cosine similarity compares the direction of the resulting vectors:

`similarity = (A · B) / (||A|| × ||B||)`

The stage returns similarity, up to ten matched and missing keyword features, keyword coverage and processing time. Its default threshold is 0.25, with a strict greater-than comparison.

This stage measures textual overlap, not competence. Vocabulary is fitted on the first batch and reused by the current implementation. Small or dissimilar document collections can fail to establish a usable vocabulary. When no document passes, the orchestrator deliberately relaxes filtering to keep the demonstration running; that behaviour can persist for subsequent requests in the same process.

### Stage 2 — Semantic representation and ranking

The semantic stage uses the pretrained `all-MiniLM-L6-v2` Sentence Transformer to encode text into dense vectors. It calculates similarities between complete documents and detected skills and responsibility sections.

The combined score is calculated using:

`weighted similarity = 0.50 × overall + 0.30 × skills + 0.20 × responsibilities`

The stage reports a weighted score, component scores and relative percentile information. Its default comparison threshold is 0.55. Section extraction is heuristic; when a relevant section cannot be identified, the implementation may compare broader text. The pipeline passes all stage-one survivors forward if nobody clears the second threshold.

Semantic scores quantify embedding similarity; they do not establish whether a person has the experience or competencies described.

### Stage 3 — Experimental gradient-boosted classifier

The final stage uses XGBoost with 200 estimators and maximum tree depth of five. It combines 17 inputs, including lexical and semantic scores, keyword-related counters and supplied or default metadata. The model learns from 5,000 generated feature rows and synthetic heuristic labels.

The implementation returns the legacy class labels `HIRE`, `MAYBE` and `REJECT`, along with model probability outputs, global feature importance and generated explanatory text. These labels are included here to document the existing code only; they represent simulated categories, not real recruitment recommendations.

The synthetic training data do not represent an observed applicant population. The inference-time feature scales and metadata defaults are not consistently aligned with the training distribution. Global feature importance does not explain a particular individual's score, and the supplied explanation text is not a validated assessment. The scores are not calibrated probabilities of hiring success.

For additional technical details and formulas, see [MODELS.md](MODELS.md).

## Repository structure

```text
.
├── .env.example
├── .gitignore
├── README.md
├── MODELS.md
├── requirements.txt
├── docker-compose.yml
├── dashboard/
│   └── app.py
├── frontend/
│   ├── index.html
│   ├── app.js
│   ├── style.css
│   └── bg.png
├── notebooks/
│   └── model_comparison.ipynb
├── src/
│   ├── __init__.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── routes/
│   │       └── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── model1_tfidf_filter.py
│   │   ├── model2_semantic_ranker.py
│   │   ├── model3_xgb_decision.py
│   │   └── pipeline_orchestrator.py
│   ├── preprocessing/
│   │   └── __init__.py
│   └── utils/
│       └── __init__.py
└── tests/
    └── test_pipeline.py
```

The repository root contains the setup files and documentation, while source code, frontend, dashboard, notebook and tests remain in their own directories. The preprocessing and utility packages are currently placeholders.

## Getting started

Use a fresh virtual environment and a compatible Python version (Python 3.10 or 3.11 is suggested). The project depends on packages for scientific computing, transformer inference and a local web server.

From the repository root:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The pretrained Sentence Transformer may need internet access to download its weights on the first run. The classifier is trained at startup, so the application may take time to become ready.

### Start the API

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Local API documentation: <http://127.0.0.1:8000/docs>

### Start the browser client

Open a second terminal from the repository root, activate the virtual environment and run:

```bash
python -m http.server 8080 --bind 127.0.0.1 --directory frontend
```

Open <http://127.0.0.1:8080>. The API must still be running on port 8000.

### Start the dashboard

Alternatively, open a terminal from the repository root and run:

```bash
source venv/bin/activate
streamlit run dashboard/app.py --server.address 127.0.0.1
```

The default local dashboard address is <http://localhost:8501>. It initialises the pipeline independently, so the FastAPI server is not required for this interface.

## API reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | `/api/v1/screen` | Run the experimental cascade with a job description and example document records |
| POST | `/api/v1/extract-pdf` | Extract text from a multipart PDF upload |
| GET | `/api/v1/pipeline/explain` | Return the supplied pipeline descriptions |
| GET | `/api/v1/models/{model_id}/info` | Inspect one of the three model descriptions |

The screening request requires a `job_description` string of at least 100 words and a `candidates` array of no more than 50 example records. Records contain `candidate_id` (or `id`), `resume_text` (or `text`), and optionally `features`, `skills` and `experience`. Use invented text and identifiers when exploring the endpoint.

Returned results include:

| Field | Meaning |
| --- | --- |
| `total_candidates` | Number of input records |
| `stage1_survivors` | Number forwarded from the TF-IDF stage |
| `stage2_survivors` | Number forwarded from semantic ranking |
| `final_results` | Synthetic classification outputs for records reaching stage three |
| `pipeline_metadata` | Stage timings and model descriptions |

Each final result includes the identifier, stage-one and stage-two scores, the experimental label and associated classifier scores, keyword lists, feature-importance keys and explanation text. Records filtered out earlier are not represented as final classification results. A PDF upload uses the multipart field `file` and extracts existing text; image-only or scanned PDFs may require an OCR system that is not included.

## Application interfaces

### Browser-based client

The supplied interface supports job description entry and resume text or file input. It displays the pipeline's intermediate information and classification output through a JavaScript client connected to FastAPI.

- Source: [frontend/index.html](frontend/index.html)
- Client logic: [frontend/app.js](frontend/app.js)
- Styles: [frontend/style.css](frontend/style.css)

### Streamlit dashboard

The dashboard provides a separate interactive way to explore the three stages and visualise experimental model outputs. It also includes sample timing comparisons; these illustrative values should not be read as measured production benchmarks.

- Source: [dashboard/app.py](dashboard/app.py)

The supplied archive includes a frontend background image, but no screenshots of a running application. The interface and image asset have been retained without generating substitute screenshots.

## Experiments and testing

The model comparison notebook is located at [notebooks/model_comparison.ipynb](notebooks/model_comparison.ipynb). To explore it locally, install the additional notebook dependencies:

```bash
python -m pip install jupyter matplotlib bokeh
jupyter notebook notebooks/model_comparison.ipynb
```

The notebook and supplied baseline tests provide examples for studying model behaviour. To run the tests:

```bash
python -m pytest tests/
```

For meaningful evaluation, use separate synthetic training and evaluation datasets, document the feature scales, compare lexical and semantic outputs in isolation, and report measurements from actual executions. The current synthetic accuracy figures, canned metrics and illustrative benchmark values are not evidence of real-world performance or fairness.

## Configuration

The supplied [.env.example](.env.example) documents example settings. The active model thresholds are read from environment variables; creating a .env file alone does not automatically load it in the supplied entrypoints.

| Setting | Example | Current behaviour |
| --- | --- | --- |
| `MODEL1_THRESHOLD` | 0.25 | Read by the TF-IDF stage |
| `MODEL2_THRESHOLD` | 0.55 | Read by the semantic ranking stage |
| `MODEL3_THRESHOLD` | 0.70 | Listed in template; not used for the final argmax classification |
| `MAX_CANDIDATES` | 50 | API currently enforces a hardcoded limit of 50 |
| `MIN_JD_WORDS` | 100 | API currently enforces a hardcoded 100-word minimum |
| `DATABASE_URL` | SQLite example | Template only; database persistence is not implemented |

The project includes a Compose configuration, but does not contain a Dockerfile, so container deployment is not ready as supplied. No external database, Slack or webhook integration is established by this implementation.

## Limitations and responsible use

- This is an educational demonstration, not a validated recruitment system.
- Keyword and semantic similarity do not measure an individual's capability or job performance.
- The classifier relies on synthetic labels and unvalidated candidate metadata; it has no demonstrated real-world predictive validity, calibration or fairness.
- Stage thresholds can be bypassed by the demo fallback logic, and the TF-IDF vocabulary can become stale between requests.
- PDF extraction does not perform OCR.
- The API is configured for local development with permissive CORS and lacks production authentication, access control, secure document retention and input-handling safeguards.
- Use fabricated data only. Do not upload real resumes, private employee information or credentials.
- The original internal class names and application identifiers remain unchanged to preserve the supplied implementation.
- Full end-to-end model execution, dependency compatibility, browser rendering and deployment have not been verified in this packaging pass.

## Technical learning outcomes

This project brings together text vectorisation, dense embeddings, similarity measures, staged model orchestration, gradient boosting, REST API design, dashboards, structured model responses and experimental evaluation. It provides a practical starting point for studying how multiple NLP models interact inside a single application while distinguishing experimental results from validated real-world performance.
