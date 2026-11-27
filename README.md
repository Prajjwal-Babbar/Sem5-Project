# 🧴 SkinInsight: AI-Powered Dermatological Routine Recommender

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg?logo=streamlit)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-FF6F00.svg)](https://www.trychroma.com/)
[![Gemini API](https://img.shields.io/badge/Google_Gemini-3.5_Flash_Lite-4285F4.svg?logo=google)](https://ai.google.dev/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

> **SkinInsight** combines supervised Machine Learning classification with a dual Retrieval-Augmented Generation (RAG) architecture and Google Gemini LLM to deliver personalized, evidence-based morning and evening skincare routines with active ingredient contraindication checking.

---

## 📌 Table of Contents
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Machine Learning & RAG Pipeline](#-machine-learning--rag-pipeline)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [API Endpoints](#-api-endpoints)
- [Safety & Medical Disclaimer](#-safety--medical-disclaimer)
- [Repository & License](#-repository--license)

---

## ✨ Key Features

- **🌲 Supervised Skin Classification**: Random Forest model (500 estimators, max depth 12) classifying skin profiles into **Oily**, **Dry**, **Combination**, or **Normal** based on a 16-feature questionnaire.
- **📚 Dual-Vector RAG System**:
  - **Static RAG**: ChromaDB vector store indexing dermatology guidelines (AAD, FDA) chunked with semantic boundaries.
  - **Dynamic RAG**: Vector-indexed per-user historical logs tracking past reactions, barrier sensitivities, and skin changes over time.
- **⚡ LLM Orchestration**: Gemini 3.5 Flash-Lite synthesizes personalized AM/PM routines adhering strictly to retrieved evidence.
- **⚠️ Active Ingredient Contraindication Checker**: Rule-based safety validator flagging dangerous actives layered together (e.g., Retinol + AHAs/BHAs, Benzoyl Peroxide + Retinol).
- **🎨 Interactive Modern UI**: Responsive Streamlit web application with categorical questionnaire groupings, goal selectors, and custom theme styling.
- **🚀 Production-Ready REST API**: Modular FastAPI backend with full CORS support and request validation via Pydantic.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([User / Web Browser]) -->|Questionnaire & Goals| UI[Streamlit UI / FastAPI Endpoint]
    
    subgraph Machine Learning Classification
        UI -->|16 Scaled Features| RF[Random Forest Classifier]
        RF -->|Predicted Type & Confidence| Pipe[Pipeline Orchestrator]
    end

    subgraph Dual RAG Retrieval [ChromaDB + all-MiniLM-L6-v2]
        Pipe -->|Cosine Similarity Query| StaticDB[(Static Knowledge Base: Clinical Guidelines)]
        Pipe -->|User-Scoped Query| DynamicDB[(Dynamic Memory: User Reaction History)]
    end

    subgraph LLM Generation & Safety
        StaticDB -->|Curated Evidence| Prompt[Prompt Builder]
        DynamicDB -->|Historical Context| Prompt
        Pipe -->|Target Profile| Prompt
        Prompt -->|Contextual Prompt| Gemini[Google Gemini LLM]
        Gemini -->|Routine JSON| Safety[Contraindication & Conflict Checker]
    end

    Safety -->|Validated AM/PM Regimen + Warnings| UI
```

---

## 🧠 Machine Learning & RAG Pipeline

### 1. Data Cleaning & Feature Scaling
- **Dataset**: Skinguide Consumer Skincare Survey (17,646 entries cleaned to 15,315 labeled records).
- **Target Distribution**: Combination (6,952), Oily (3,579), Dry (3,422), Normal (1,362).
- **Feature Space**: 16 questions covering sensitivity, barrier dryness upon waking, sebum production, pore visibility, and tone consistency mapped onto $[-2, 2]$ standardized Likert ranges.

### 2. Random Forest Model Performance
- **Parameters**: `n_estimators=500`, `max_depth=12`, `min_samples_leaf=20`, `max_features='sqrt'`.
- **Test Accuracy**: `63.27%` on a 20% held-out test set (`3,063` samples).
- **Macro-F1**: `56.39%` (Combination: 0.674, Dry: 0.676, Oily: 0.573, Normal: 0.332).

### 3. ChromaDB Vector Store
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors with cosine similarity).
- **Static Knowledge**: 39 chunks covering ingredient mechanisms (Niacinamide, Salicylic Acid, Ceramides, Benzoyl Peroxide, Retinoids).
- **Dynamic Memory**: Scoped `user_id` retrieval preventing cross-user data leakage.

---

## 📂 Project Structure

```
Project_dermaAI/
├── 01_Datacleaning.ipynb         # Data preprocessing and exploratory analysis
├── 02_ModelTraining.ipynb        # Random Forest model training and tree visualization
├── 03_StaticRAG.ipynb            # Static guideline embedding and ingestion into ChromaDB
├── 04_DynamicRAG.ipynb           # Dynamic per-user memory creation and testing
├── 05_Integration.ipynb          # End-to-end pipeline validation
├── api.py                        # FastAPI application with /questions and /analyze
├── skin_pipeline.py              # Core inference, dual-retriever, and LLM routine pipeline
├── skin_type_rf.pkl              # Serialized scikit-learn Random Forest model
├── run.bat                       # One-click portable Windows launcher for Streamlit
├── requirements.txt              # Environment dependencies
├── chroma_db/                    # ChromaDB persistent vector database
├── Data/
│   ├── cleaned_dataset.csv       # Preprocessed training dataset
│   ├── skinguide_survey.csv      # Raw survey dataset
│   ├── SkinInsight_Skincare_Knowledge_Base.md # Clinical skincare guidelines
│   └── user_data.json            # User profile and history store
├── frontend/
│   └── app.py                    # Streamlit web user interface
├── functions/
│   └── Features.py               # Feature mappings and Likert transformation helpers
└── llm/
    └── gemini_client.py          # Google Gemini API client integration
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10 or higher
- A Google Gemini API key ([Get one from Google AI Studio](https://aistudio.google.com/))

### 2. Installation
Clone the repository and install required packages:

```bash
git clone https://github.com/Prajjwal-Babbar/Sem5-project.git
cd Sem5-project

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory:

```env
GEMINI_API_KEY="YOUR_GEMINI_API_KEY_HERE"
```

### 4. Running the Application

- **Option A (One-Click Windows Launcher)**:
  Double-click `run.bat` in the project root folder.

- **Option B (Streamlit Web App)**:
  ```bash
  streamlit run frontend/app.py
  ```
  Open `http://localhost:8501` in your browser.

- **Option C (FastAPI Backend Server)**:
  ```bash
  uvicorn api:app --reload --port 8000
  ```
  Interactive Swagger API documentation available at `http://127.0.0.1:8000/docs`.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check probe (`{"status": "ok"}`) |
| `GET` | `/questions` | Returns metadata and Likert scale limits for the 16 questionnaire items |
| `POST` | `/analyze` | Accepts user answers, concerns, and `user_id`; returns classification and generated regimen |

---

## 🛡️ Safety & Medical Disclaimer

> **Important**: SkinInsight is an academic educational prototype and algorithmic recommender. Skin type assessments and routines generated are model estimates based on self-reported inputs. The system **does not** provide clinical diagnoses for medical dermatological conditions (such as severe acne, rosacea, eczema, or melanoma) and does not prescribe prescription medications. Always consult a board-certified dermatologist for persistent or severe skin conditions.

---

## 📄 License & Attribution

- **Dataset**: *Skinguide: Consumer Skincare Survey Dataset* licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- **Repository**: [https://github.com/Prajjwal-Babbar/Sem5-project](https://github.com/Prajjwal-Babbar/Sem5-project)
