# 🧠 Self-Correcting RAG: Hallucination Detection & Correction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Transformers-yellow)](https://huggingface.co/)
[![Dataset: RAGTruth](https://img.shields.io/badge/Dataset-RAGTruth-green.svg)](https://github.com/ParticleMedia/RAGTruth)

An end-to-end framework for detecting and correcting factual hallucinations in Retrieval-Augmented Generation (RAG) responses across Question Answering, Summarization, and Data-to-Text tasks using the **RAGTruth** benchmark dataset.

The pipeline evaluates the model responses that already exist in RAGTruth. It does not generate new answers; the LLM (`microsoft/Phi-3-mini-4k-instruct`) is used only as a judge signal and to rewrite unsupported sentences.

---

## 🌟 Key Highlights

- **🔒 Within-Sample Retrieval Architecture**: Each response is grounded strictly against its own sample's source documents, so there is no cross-sample context leakage. Each source is split into 150-word chunks (30-word overlap). Dense (`BAAI/bge-base-en-v1.5`, cosine similarity) and sparse (BM25) scores are min-max normalised and fused as `0.6 × dense + 0.4 × BM25`. The top 10 chunks are re-ranked by a cross-encoder (`BAAI/bge-reranker-large`) and the top 5 are kept as the grounding context.
- **🔬 5-Signal Ensemble Detection**: Combines multi-perspective signals for fine-grained factual verification:
  1. **Semantic Similarity**: Cosine similarity between the response and the retrieved context (`BAAI/bge-base-en-v1.5`).
  2. **Sentence-Level NLI**: `DeBERTa-v3-large` (fine-tuned on MNLI/FEVER/ANLI) scores each response sentence against the context as entailment, neutral or contradiction. The weakest sentences are weighted more heavily.
  3. **TF-IDF Token Grounding**: The share of the response's TF-IDF weight that is also present in the context.
  4. **LLM-as-a-Judge**: A one-word verdict (Supported / Partial / Unsupported) from `microsoft/Phi-3-mini-4k-instruct`.
  5. **Lexical Overlap**: F1 between the content-word sets of the response and the context.
- **📐 Task-Specific Classification**: One Logistic Regression classifier per task (QA, Summarization, Data-to-Text), plus a global fallback. Each uses 12 features (the five signals, the composite score, three interaction terms and three threshold flags), standardised with `StandardScaler`, balanced class weights, and a decision threshold chosen to maximise F1 on the training precision-recall curve.
- **🔧 Conservative Sentence-Level Correction**: Only responses that are not Supported and have very low NLI (< 0.32) and grounding (< 0.22) are corrected. Each suspicious sentence is rewritten by `Phi-3-mini`, and the rewrite replaces the original only if its score (0.4 × NLI + 0.4 × grounding + 0.2 × semantic) is more than 0.08 higher. Up to two passes are run.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Query + Source Document + Existing RAGTruth Response] --> B[Within-Sample Chunking]
    B --> C[Hybrid Retrieval: BGE Dense + BM25, weighted fusion]
    C --> D[Cross-Encoder Reranking: BGE-reranker-large]
    D --> E[Compressed Grounding Context]

    E --> F[5-Signal Detection Engine]
    subgraph F [Detection Ensemble]
        F1[Semantic Similarity]
        F2[Sentence NLI: DeBERTa-v3]
        F3[Token Grounding: TF-IDF]
        F4[LLM-as-a-Judge: Phi-3-mini]
        F5[Lexical Overlap]
    end

    F --> G[Task-Specific Logistic Regression Classifier]
    G --> H{Hallucination Detected?}
    H -- No (Supported) --> I[Output Verified Response]
    H -- Yes (Unsupported/Contradicted) --> J[Targeted Sentence Rewrite via Phi-3-mini]
    J --> K[Re-evaluate Corrected Response]
    K --> L[Final Validated Response]
```

---

## 🧪 Evaluation Protocol

- Data: the official RAGTruth train/test split, balanced by label: 300 training samples (150 hallucinated, 150 grounded) and 200 test samples (100 and 100). A response is labelled hallucinated if it has at least one annotated hallucination span.
- A validation fold is held out from the training set, grouped by source document so related responses never cross the split. It is used to choose between the logistic regression and the composite detector (by F1).
- The scaler and classifiers are fit on training samples only.

---

## 📊 Experimental Results

Evaluated on the balanced 200-sample RAGTruth test set (100 hallucinated, 100 grounded).

| Metric | Score | Performance Bar |
|---|---|---|
| **Accuracy** | **0.6400** | `███████████████████░░░░░░░░░░░` |
| **Precision** | **0.6014** | `██████████████████░░░░░░░░░░░░` |
| **Recall** | **0.8300** | `████████████████████████░░░░░░` |
| **F1-Score** | **0.6975** | `████████████████████░░░░░░░░░░` |
| **ROC-AUC** | **0.5692** | `█████████████████░░░░░░░░░░░░░` |

### Comparison with baselines

| Method | Accuracy | F1-Score |
|---|---|---|
| Baseline RAG | 49.3% | 0.493 |
| RAG + detection | 50.0% | 0.500 |
| Composite score only | 50.0% | 0.1803 |
| **Proposed logistic-regression framework** | **64.0%** | **0.6975** |

The proposed framework improves accuracy by about 15 points over baseline RAG.

### Per-task scores

| Task Type | Samples ($N$) | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|---|
| **Data2txt** | 83 | **0.675** | **0.688** | **0.965** | **0.803** |
| **QA** | 53 | **0.679** | 0.440 | **0.786** | 0.564 |
| **Summary** | 64 | 0.562 | 0.515 | 0.586 | 0.548 |

> **Correction Verification**: 100% (2/2) of samples that triggered the conservative correction threshold demonstrated verifiable improvements in composite grounding scores post-rewrite.

> **Note**: These figures were produced with an earlier version of the notebook, in which the final method was chosen using the test split. The current notebook chooses it on a held-out validation split and evaluates the test split once.

---

## 📁 Repository Structure

```text
├── RAGTruth_Final_v4_(1).ipynb   # Main end-to-end pipeline notebook
├── requirements.txt              # Python package dependencies
├── .gitignore                    # Git ignore file for datasets and caches
└── README.md                     # Project documentation & benchmark report
```

---

## 🚀 Quickstart & Setup

### 1. Prerequisites
- Python 3.10+
- An NVIDIA GPU with at least 8 GB VRAM is recommended (e.g., T4 on Google Colab or RTX 3060/4060+). CPU execution is supported but significantly slower.

### 2. Installation
Clone the repository and install the required dependencies:

```bash
git clone https://github.com/Aishwarya095/Self-Correcting-RAG.git
cd Self-Correcting-RAG
pip install -r requirements.txt
```

### 3. Running the Pipeline
Open the notebook in Jupyter Lab or Google Colab:

```bash
jupyter notebook "RAGTruth_Final_v4_(1).ipynb"
```

The notebook automatically clones the RAGTruth repository, parses the source contexts and responses, loads the required pre-trained weights from Hugging Face, calibrates the task classifiers, and executes the evaluation and correction pipeline.

---

## 📜 Acknowledgements & References

- **Dataset**: [RAGTruth Benchmark](https://github.com/ParticleMedia/RAGTruth) for ground-truth hallucination annotations.
- **Models**: Hugging Face community for pre-trained weights (`BAAI/bge-base-en-v1.5`, `BAAI/bge-reranker-large`, `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, and `microsoft/Phi-3-mini-4k-instruct`).

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
