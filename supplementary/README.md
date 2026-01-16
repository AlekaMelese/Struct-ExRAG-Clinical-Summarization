# Supplementary Materials

This folder contains explainability output files from Phase 3 of the Struct-ExRAG framework, generated using the Phi-3-Medium-14B model on 200 test samples.

> **Note**: Some JSON files exceed GitHub's display limit (~1 MB) but can be downloaded or cloned normally.

## File Descriptions

### 1. Evidence Attribution
**File:** `evidence_attributions.json` (13.6 MB)

Section-level evidence attribution tracing which retrieved cases influenced each generated section.

```json
{
  "note_id": "12601669-DS-21",
  "retrieved_cases": [
    {"note_id": "11086503-DS-18", "score": 0.9997},
    {"note_id": "10960232-DS-14", "score": 0.9991},
    {"note_id": "13236317-DS-7", "score": 0.9985}
  ],
  "section_attributions": {
    "Case Type": [
      {
        "sentence": "Anterior colporrhaphy cystocele repair",
        "evidence": [
          {
            "text": "colpocleisis, perineorrhaphy...",
            "doc_id": "10960232-DS-14",
            "similarity": 0.889
          }
        ]
      }
    ]
  }
}
```

### 2. Confidence Scoring
**File:** `confidence_scores.json` (91 KB)

Multi-factor confidence assessment for each generated summary.

```json
{
  "note_id": "12601669-DS-21",
  "confidence_scores": {
    "retrieval": 0.9996,
    "structure": 1.0,
    "consistency": 0.9019,
    "length": 0.703,
    "entity_preservation": 0.114
  },
  "overall_confidence": 0.768,
  "confidence_category": "MODERATE",
  "clinical_recommendation": "Summary is generally reliable..."
}
```

**Confidence Categories:**
- `HIGH`: ≥ 0.80 (reliable for clinical use)
- `MODERATE`: 0.60-0.80 (recommend careful review)
- `LOW`: 0.40-0.60 (requires thorough review)
- `VERY LOW`: < 0.40 (should not be used without regeneration)

### 3. Clinical Rationale Tracking
**File:** `clinical_rationales.json` (845 KB)

Monitors medical entity flow from input to output.

```json
{
  "note_id": "12601669-DS-21",
  "input_entities": ["hypertension", "diabetes", "lisinopril", "metformin"],
  "output_entities": ["hypertension", "diabetes", "lisinopril"],
  "preserved_entities": ["hypertension", "diabetes", "lisinopril"],
  "missing_entities": ["metformin"],
  "preservation_rate": 0.75,
  "entity_flow": {
    "medications": {"input": 4, "output": 3, "preserved": 3},
    "conditions": {"input": 2, "output": 2, "preserved": 2}
  }
}
```

**File:** `clinical_rationales_report.txt` (7 KB) - Human-readable summary

### 4. Factual Alignment
**File:** `factual_alignment.json` (3.5 MB)

Sentence-level factual verification using S-PubMedBERT embeddings.

```json
{
  "note_id": "12601669-DS-21",
  "sentence_alignments": [
    {
      "generated_sentence": "Patient presents with a cystocele...",
      "alignment_score": 0.967,
      "supporting_evidence": [
        {
          "sentence": "History of present illness: The patient presents with a cystocele...",
          "similarity": 0.967
        }
      ],
      "factual_status": "SUPPORTED"
    }
  ]
}
```

**Factual Status Categories:**
- `SUPPORTED`: similarity ≥ 0.70 (factually grounded)
- `PARTIAL`: similarity 0.50-0.70 (partially supported)
- `UNSUPPORTED`: similarity < 0.50 (potential hallucination)

### 5. Attention Analysis
**File:** `attention_analysis.json` (1 KB)

Model attention patterns over clinically relevant tokens.

```json
{
  "note_id": "12601669-DS-21",
  "attention_summary": {
    "medical_token_attention": 0.342,
    "non_medical_attention": 0.658,
    "top_attended_tokens": ["diagnosis", "medication", "history"]
  }
}
```

### 6. Token-Level Attribution
**File:** `token_attributions.json` (984 KB)

Importance scores for individual tokens in generation.

```json
{
  "note_id": "12601669-DS-21",
  "token_attributions": [
    {
      "token": "hypertension",
      "importance_score": 0.892,
      "category": "condition"
    },
    {
      "token": "lisinopril",
      "importance_score": 0.856,
      "category": "medication"
    }
  ],
  "medical_token_importance": 0.74,
  "overall_attribution_score": 0.68
}
```

### 7. Counterfactual Analysis
**File:** `counterfactual_explanations.json` (201 KB)

Counterfactual analysis examining how output would change if specific conditions were absent.

```json
{
  "note_id": "12601669-DS-21",
  "counterfactuals": [
    {
      "condition_removed": "hypertension",
      "expected_changes": {
        "assessment": "Would not mention hypertension as diagnosis",
        "medications": ["lisinopril", "amlodipine", "losartan"],
        "past_medical": "Would not list hypertension in medical history"
      }
    }
  ]
}
```

**File:** `counterfactual_report.txt` (9.5 KB) - Human-readable summary

## File Summary

| # | Method | File | Size |
|---|--------|------|------|
| 1 | Evidence Attribution | `evidence_attributions.json` | 13.6 MB |
| 2 | Confidence Scoring | `confidence_scores.json` | 91 KB |
| 3 | Clinical Rationale | `clinical_rationales.json` | 845 KB |
| 4 | Factual Alignment | `factual_alignment.json` | 3.5 MB |
| 5 | Attention Analysis | `attention_analysis.json` | 1 KB |
| 6 | Token Attribution | `token_attributions.json` | 984 KB |
| 7 | Counterfactual | `counterfactual_explanations.json` | 201 KB |

## Usage

To load the JSON files in Python:

```python
import json

# Load all explainability outputs
with open('confidence_scores.json', 'r') as f:
    confidence = json.load(f)

with open('factual_alignment.json', 'r') as f:
    alignments = json.load(f)

with open('clinical_rationales.json', 'r') as f:
    rationales = json.load(f)

with open('token_attributions.json', 'r') as f:
    tokens = json.load(f)

# Analyze confidence distribution
high_conf = sum(1 for s in confidence if s['confidence_category'] == 'HIGH')
print(f"HIGH confidence: {high_conf}/{len(confidence)} ({high_conf/len(confidence)*100:.1f}%)")

# Analyze factual alignment
for sample in alignments:
    statuses = [s['factual_status'] for s in sample['sentence_alignments']]
    supported_rate = statuses.count('SUPPORTED') / len(statuses)
    print(f"{sample['note_id']}: {supported_rate:.1%} supported")
```

## Summary Statistics

| Metric | Value |
|--------|-------|
| Test samples analyzed | 200 |
| Explainability methods | 7 |
| HIGH/MODERATE confidence | 77-83% |
| Factual alignment (SUPPORTED) | 100% |
| Evidence traceability | 91% |
| Sections covered | 11 |
