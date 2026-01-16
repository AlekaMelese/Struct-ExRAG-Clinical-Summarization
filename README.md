# Struct-ExRAG: Structured Explainable Retrieval-Augmented Generation for Clinical Discharge Summarization

This repository contains the implementation for **"Reducing Hallucination in Clinical Discharge Summarization via Hybrid PEFT and RAG with Seven-Dimensional Explainability"**.

## Overview

### Problem
Clinical discharge summaries are essential for care continuity but require 5-10 minutes per patient to write. Large Language Models (LLMs) can automate this task but suffer from **hallucination**—generating clinically plausible but factually incorrect information—which poses serious patient safety risks.

### Approach
We present **Struct-ExRAG**, a three-phase hybrid framework:

1. **Phase 1 - QLoRA Fine-tuning**: Parameter-efficient adaptation of 6 LLMs on MIMIC-IV discharge summaries using 4-bit quantization
2. **Phase 2 - Hybrid PEFT+RAG**: Retrieved similar cases serve as **structural templates** (not content sources), guiding output format while all facts come strictly from the source note
3. **Phase 3 - Seven-Dimensional Explainability**: Comprehensive explainability framework for clinical transparency and safe deployment

### Key Contributions
- Hybrid PEFT+RAG reduces hallucination by **up to 34%** compared to fine-tuning alone
- Structured 11-section format achieves **100% section completeness** with 14.3 percentage points lower hallucination than narrative
- **Llama-3.1-8B** emerges as optimal with 18.5% hallucination rate and highest ROUGE scores
- Seven-dimensional explainability framework flags 77-83% of summaries as suitable for clinical use
- **91% evidence traceability** to retrieved clinical cases

### Models Evaluated
Six LLMs across two output formats (structured and narrative):
- Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, BioMistral-7B, Gemma-2-9B-IT, Phi-3-Medium-14B-Instruct, Qwen2.5-7B-Instruct

### Technical Components
- **Embeddings**: S-PubMedBERT-MS-MARCO for medical-domain semantic similarity (768 dimensions)
- **Reranking**: MedCPT cross-encoder for retrieval refinement
- **Retrieval**: FAISS index with top-20 candidates, reranked to top-3

## Seven-Dimensional Explainability Framework (Phase 3)

To ensure clinical transparency, build trust in AI-assisted documentation, and enable safe deployment in real-world healthcare settings, we propose a model-agnostic, medical-specific explainability framework comprising seven complementary techniques:

| # | Method | Description | Output |
|---|--------|-------------|--------|
| 1 | **Evidence Attribution** | Traces each generated section to retrieved clinical cases | Similarity scores per section |
| 2 | **Confidence Scoring** | Multi-factor reliability assessment | HIGH/MODERATE/LOW/VERY LOW |
| 3 | **Clinical Rationale Tracking** | Monitors medical entity flow from input to output | Entity preservation rate |
| 4 | **Factual Alignment** | Sentence-level verification against source notes | SUPPORTED/PARTIAL/UNSUPPORTED |
| 5 | **Attention Visualization** | Visualizes model attention over clinical tokens | Attention heatmaps |
| 6 | **Token-Level Attribution** | Identifies importance scores for individual tokens | Token importance scores |
| 7 | **Counterfactual Analysis** | Tests causal relationships by removing conditions | Expected output changes |

### Confidence Scoring Components
- Retrieval quality (0.25 weight)
- Structure completeness (0.20 weight)
- Input-output consistency (0.25 weight)
- Length appropriateness (0.10 weight)
- Entity preservation (0.20 weight)

### Factual Alignment Thresholds
- **SUPPORTED** (≥0.70 similarity): Sentence is factually grounded in source note
- **PARTIAL** (0.50-0.70 similarity): Sentence has weak grounding, requires review
- **UNSUPPORTED** (<0.50 similarity): Potential hallucination, flagged for verification

## Installation

```bash
# Clone repository
git clone https://github.com/[USERNAME]/Journal-Hybrid-PEFT-RAG.git
cd Journal-Hybrid-PEFT-RAG

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Data

This project uses the **MIMIC-IV** database. Due to data use agreements, we cannot redistribute the data.

To obtain access:
1. Complete CITI training at https://physionet.org/
2. Sign the data use agreement
3. Download from https://physionet.org/content/mimiciv/

## Project Structure

```
├── src/
│   ├── finetuning/              # Phase 1: QLoRA fine-tuning scripts
│   │   ├── structured/          # Structured (11-section) format
│   │   │   ├── llama/
│   │   │   ├── mistral/
│   │   │   ├── biomistral/
│   │   │   ├── gemma/
│   │   │   ├── phi/
│   │   │   └── qwen/
│   │   └── narrative/           # Narrative (paragraph) format
│   │       ├── llama/
│   │       ├── mistral/
│   │       ├── biomistral/
│   │       ├── gemma/
│   │       ├── phi/
│   │       └── qwen/
│   ├── rag/                     # Phase 2: RAG pipeline
│   │   ├── structured/          # Structured format RAG
│   │   └── narrative/           # Narrative format RAG
│   ├── explainability/          # Phase 3: Seven-dimensional explainability
│   │   ├── 1_evidence_attribution.py
│   │   ├── 2_confidence_scoring.py
│   │   ├── 3_clinical_rationale.py
│   │   ├── 4_factual_alignment.py
│   │   ├── 5_attention_visualization.py
│   │   ├── 6_token_attribution.py
│   │   ├── 7_counterfactual_explanations.py
│   │   └── run_all_explainability.py
│   └── evaluation/              # Metrics computation
├── configs/                     # Hyperparameters
├── scripts/                     # Shell scripts for running experiments
├── supplementary/               # Supplementary data files
└── data_processing/             # Data preprocessing scripts
```

## Usage

### Phase 1: Fine-tuning

```bash
# Fine-tune Llama for structured format
python src/finetuning/structured/llama/llama_finetune.py

# Fine-tune Llama for narrative format
python src/finetuning/narrative/llama/llama_narrative_finetune.py
```

### Phase 2: RAG Inference

```bash
# Build RAG corpus
python src/rag/structured/llama/2_build_rag_corpus.py

# Run RAG-enhanced generation
python src/rag/structured/llama/3_rag_inference.py

# Evaluate results
python src/rag/structured/llama/4_evaluate_rag.py
```

### Phase 3: Explainability

```bash
# Run all 7 explainability analyses
python src/explainability/run_all_explainability.py

# Or run individual methods
python src/explainability/1_evidence_attribution.py
python src/explainability/2_confidence_scoring.py
python src/explainability/3_clinical_rationale.py
python src/explainability/4_factual_alignment.py
python src/explainability/5_attention_visualization.py
python src/explainability/6_token_attribution.py
python src/explainability/7_counterfactual_explanations.py

# Skip specific analyses
python src/explainability/run_all_explainability.py --skip 5 6
```

## Model Configurations

All models use the following hyperparameters (see `configs/`):

| Parameter | Value | Notes |
|-----------|-------|-------|
| LoRA rank (r) | 64 | 16 for Qwen |
| LoRA alpha (α) | 64 | 32 for Qwen |
| LoRA dropout | 0.0 | No dropout |
| Learning rate | 1e-4 | 5e-5 for Phi |
| Batch size | 4 | Per device |
| Gradient accumulation | 2 | Effective batch: 8 |
| Epochs | 3 | |
| Quantization | 4-bit (NF4) | QLoRA |
| Max sequence length | 4,096 | Tokens |

## Results

### Performance Comparison (Structured Format, Hybrid PEFT+RAG)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Hallucination Rate |
|-------|---------|---------|---------|-------------------|
| **Llama-3.1-8B** | **0.466** | **0.334** | **0.421** | **18.5%** |
| Gemma-2-9B | 0.428 | 0.324 | 0.387 | 23.9% |
| Qwen2.5-7B | 0.439 | 0.334 | 0.395 | 27.8% |
| Phi-3-Medium-14B | 0.432 | 0.318 | 0.389 | 25.2% |
| Mistral-7B | 0.425 | 0.312 | 0.383 | 26.4% |
| BioMistral-7B | 0.418 | 0.305 | 0.376 | 24.8% |

### Explainability Results

| Metric | Value |
|--------|-------|
| HIGH/MODERATE Confidence | 77-83% |
| Evidence Traceability | 91% |
| Factual Alignment (SUPPORTED) | 100% |
| Structure Completeness | 100% |

## Citation

```bibtex
@article{structexrag2025,
  title={Struct-ExRAG: Structured Explainable Retrieval-Augmented Generation for Clinical Discharge Summarization},
  author={Anonymous},
  journal={Under Review},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- MIMIC-IV dataset provided by PhysioNet
- Unsloth for optimized fine-tuning
- Hugging Face Transformers
