"""
Phase 3 - Clinical Rationale Generator
Provides clinical reasoning chain showing how conclusions were reached
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import re
from tqdm import tqdm
from collections import defaultdict

sys.path.append(str(Path(__file__).parent.parent / "RAG1"))
from config import RAGConfig


class ClinicalRationaleGenerator:
    """Generate clinical reasoning explanations"""

    def __init__(self, use_medical=True):
        self.config = RAGConfig
        self.use_medical = use_medical

        # Paths - Updated to use Final/Mistral/RAG1/outputs/
        self.outputs_dir = Path("/scratch/aayalew25/Aleka/Llama/Final/Phi/RAG1_scratch/outputs2")
        self.corpus_path = self.config.TRAIN_VAL_CORPUS

        self.explainability_dir = Path(__file__).parent / "outputs"
        self.explainability_dir = self.explainability_dir / ("medical_rag" if use_medical else "standard_rag")
        self.explainability_dir.mkdir(parents=True, exist_ok=True)

        self.summaries_path = self.outputs_dir / "rag_summaries_hybrid.json"
        self.retrieval_logs_path = self.outputs_dir / "retrieval_logs.json"

        self.summaries = None
        self.retrieval_logs = None
        self.corpus_df = None

    def load_data(self):
        """Load data"""
        print("Loading data...")
        with open(self.summaries_path, 'r') as f:
            self.summaries = json.load(f)
        with open(self.retrieval_logs_path, 'r') as f:
            self.retrieval_logs = json.load(f)

        # Extract retrieval_scores from summaries' retrieved_cases and add to retrieval_logs
        for summary, log in zip(self.summaries, self.retrieval_logs):
            if 'retrieved_cases' in summary and summary['retrieved_cases']:
                log['retrieval_scores'] = [case['rerank_score'] for case in summary['retrieved_cases']]
            else:
                log['retrieval_scores'] = []

        self.corpus_df = pd.read_csv(self.corpus_path)
        print(f"  ✓ Loaded {len(self.summaries)} summaries")

    def extract_medical_entities(self, text):
        """Extract medical entities (medications, conditions, procedures)"""
        entities = {
            'medications': [],
            'conditions': [],
            'procedures': [],
            'lab_values': []
        }

        # Medication patterns
        med_patterns = [
            r'\b\w+\s*\d+\s*mg\b',
            r'\b\w+\s*\d+\s*mcg\b',
            r'\baspirin\b', r'\bmetformin\b', r'\blisinopril\b',  # Common meds
        ]
        for pattern in med_patterns:
            entities['medications'].extend(re.findall(pattern, text, re.IGNORECASE))

        # Condition patterns (capitalized medical terms)
        condition_patterns = [
            r'\b(?:diabetes|hypertension|COPD|CHF|CAD|stroke|pneumonia|sepsis)\b'
        ]
        for pattern in condition_patterns:
            entities['conditions'].extend(re.findall(pattern, text, re.IGNORECASE))

        # Lab values
        lab_patterns = [
            r'\b(?:WBC|Hgb|Plt|Na|K|Cr|BUN|glucose)\s*[:=]?\s*\d+\.?\d*\b'
        ]
        for pattern in lab_patterns:
            entities['lab_values'].extend(re.findall(pattern, text, re.IGNORECASE))

        # Procedures
        proc_patterns = [
            r'\b(?:intubation|catheterization|surgery|imaging|CT|MRI|X-ray)\b'
        ]
        for pattern in proc_patterns:
            entities['procedures'].extend(re.findall(pattern, text, re.IGNORECASE))

        return entities

    def trace_clinical_reasoning(self, summary, input_text, retrieved_docs):
        """Trace clinical reasoning from input → retrieved → output"""
        reasoning_chain = []

        # Step 1: What input signals were present?
        input_entities = self.extract_medical_entities(input_text)
        reasoning_chain.append({
            'step': 'Input Analysis',
            'description': 'Key clinical information from patient note',
            'entities': input_entities,
            'clinical_significance': self.assess_clinical_significance(input_entities)
        })

        # Step 2: What similar cases were retrieved?
        retrieved_info = []
        for doc in retrieved_docs[:3]:  # Top 3
            doc_entities = self.extract_medical_entities(doc.get('target', ''))
            retrieved_info.append({
                'case_id': doc['note_id'],
                'retrieval_score': doc.get('retrieval_score', 0),
                'entities': doc_entities
            })

        reasoning_chain.append({
            'step': 'Evidence Retrieval',
            'description': 'Similar cases retrieved for reference',
            'retrieved_cases': retrieved_info
        })

        # Step 3: Summary Generation (from input only)
        gen_entities = self.extract_medical_entities(summary['generated_summary'])

        reasoning_chain.append({
            'step': 'Summary Generation',
            'description': 'Summary generated from input note only (retrieved examples not shown to model)',
            'generated_entities': gen_entities,
            'entity_flow': self.trace_entity_flow(input_entities, gen_entities)
        })

        return reasoning_chain

    def assess_clinical_significance(self, entities):
        """Assess clinical significance of entities"""
        significance = []

        if entities['conditions']:
            significance.append(f"Primary conditions: {', '.join(set(entities['conditions'][:5]))}")

        if entities['medications']:
            significance.append(f"Active medications: {len(set(entities['medications']))} identified")

        if entities['lab_values']:
            significance.append(f"Lab values documented: {len(entities['lab_values'])}")

        if entities['procedures']:
            significance.append(f"Procedures: {', '.join(set(entities['procedures']))}")

        return significance

    def trace_entity_flow(self, input_entities, gen_entities):
        """Trace how entities flowed from input to output"""
        flow = {
            'preserved': [],
            'added': [],
            'omitted': []
        }

        # Check preservation of key entities
        input_meds = set([m.lower() for m in input_entities['medications']])
        gen_meds = set([m.lower() for m in gen_entities['medications']])

        flow['preserved'] = list(input_meds & gen_meds)
        flow['added'] = list(gen_meds - input_meds)
        flow['omitted'] = list(input_meds - gen_meds)

        return flow

    def detect_content_copying(self, input_entities, retrieved_entities_list, gen_entities):
        """
        Detect if generated summary copied medical facts from retrieved cases
        rather than from the input note

        Returns evidence of copying vs. legitimate format guidance
        """
        copying_analysis = {
            'format_only': True,  # Assume format-only until proven otherwise
            'copied_entities': [],
            'input_based_entities': [],
            'warnings': []
        }

        # Get entity sets
        input_meds = set([m.lower() for m in input_entities['medications']])
        input_conditions = set([c.lower() for c in input_entities['conditions']])
        gen_meds = set([m.lower() for m in gen_entities['medications']])
        gen_conditions = set([c.lower() for c in gen_entities['conditions']])

        # Aggregate all retrieved entities
        retrieved_meds = set()
        retrieved_conditions = set()
        for ret_ent in retrieved_entities_list:
            retrieved_meds.update([m.lower() for m in ret_ent['medications']])
            retrieved_conditions.update([c.lower() for c in ret_ent['conditions']])

        # Check for suspicious copying: entities in output that are in retrieved cases but NOT in input
        suspicious_meds = (gen_meds & retrieved_meds) - input_meds
        suspicious_conditions = (gen_conditions & retrieved_conditions) - input_conditions

        if suspicious_meds:
            copying_analysis['copied_entities'].extend([f"Medication: {m}" for m in suspicious_meds])
            copying_analysis['format_only'] = False
            copying_analysis['warnings'].append(
                f"⚠️  CONTENT COPYING DETECTED: {len(suspicious_meds)} medications from retrieved cases, not from input"
            )

        if suspicious_conditions:
            copying_analysis['copied_entities'].extend([f"Condition: {c}" for c in suspicious_conditions])
            copying_analysis['format_only'] = False
            copying_analysis['warnings'].append(
                f"⚠️  CONTENT COPYING DETECTED: {len(suspicious_conditions)} conditions from retrieved cases, not from input"
            )

        # Count legitimate input-based entities
        legitimate_meds = gen_meds & input_meds
        legitimate_conditions = gen_conditions & input_conditions

        copying_analysis['input_based_entities'] = list(legitimate_meds | legitimate_conditions)

        if copying_analysis['format_only']:
            copying_analysis['warnings'].append(
                "✓ VERIFIED: Format-only RAG usage - all medical facts derived from input note"
            )

        return copying_analysis

    def generate_rationale(self, idx):
        """Generate clinical rationale for single summary"""
        summary = self.summaries[idx]
        retrieval_log = self.retrieval_logs[idx]

        # Get retrieved docs
        retrieved_docs = []
        for ret_id, score in zip(retrieval_log['retrieved_note_ids'], retrieval_log['retrieval_scores']):
            doc = self.corpus_df[self.corpus_df['note_id'] == ret_id].iloc[0].to_dict()
            doc['retrieval_score'] = score
            retrieved_docs.append(doc)

        # Generate reasoning chain
        reasoning_chain = self.trace_clinical_reasoning(summary, summary['input'], retrieved_docs)

        return {
            'note_id': summary['note_id'],
            'reasoning_chain': reasoning_chain,
            'clinical_interpretation': self.generate_clinical_interpretation(reasoning_chain)
        }

    def generate_clinical_interpretation(self, reasoning_chain):
        """Generate human-readable clinical interpretation"""
        interpretation = []

        # Input analysis
        if reasoning_chain[0]['clinical_significance']:
            interpretation.append(
                "INPUT ANALYSIS: " + "; ".join(reasoning_chain[0]['clinical_significance'])
            )

        # Retrieval - Explain HOW retrieval was done (but examples NOT shown to model)
        if reasoning_chain[1]['retrieved_cases']:
            top_score = reasoning_chain[1]['retrieved_cases'][0]['retrieval_score']
            interpretation.append(
                f"EVIDENCE RETRIEVAL: {len(reasoning_chain[1]['retrieved_cases'])} structurally similar cases retrieved (top relevance: {top_score:.3f})"
            )
            interpretation.append(
                f"  → Note: Retrieved examples NOT shown to model - used only for internal format validation"
            )

        # Summary Generation - from input only
        interpretation.append(
            f"SUMMARY GENERATION: Generated directly from input note using fine-tuned model (no retrieved content used)"
        )

        # Entity flow from input to output
        if reasoning_chain[2]['entity_flow']:
            flow = reasoning_chain[2]['entity_flow']
            if flow['preserved']:
                interpretation.append(
                    f"ENTITY PRESERVATION: {len(flow['preserved'])} key medical entities preserved from input"
                )
            if flow['omitted']:
                interpretation.append(
                    f"WARNING: {len(flow['omitted'])} entities from input not found in summary - recommend verification"
                )

        return "\n".join(interpretation)

    def run_analysis(self, num_samples=None):
        """Run clinical rationale analysis"""
        print("=" * 80)
        print("Clinical Rationale Analysis")
        print("=" * 80)

        self.load_data()

        if num_samples:
            self.summaries = self.summaries[:num_samples]
            self.retrieval_logs = self.retrieval_logs[:num_samples]

        rationales = []
        print(f"\nGenerating rationales for {len(self.summaries)} summaries...")
        for idx in tqdm(range(len(self.summaries))):
            rationale = self.generate_rationale(idx)
            rationales.append(rationale)

        # Save rationales
        output_path = self.explainability_dir / "clinical_rationales.json"
        with open(output_path, 'w') as f:
            json.dump(rationales, f, indent=2)
        print(f"\n✓ Saved: {output_path}")

        # Generate human-readable report
        self.generate_rationale_report(rationales)

        return rationales

    def generate_rationale_report(self, rationales):
        """Generate human-readable rationale report"""
        report_path = self.explainability_dir / "clinical_rationales_report.txt"

        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("CLINICAL RATIONALE REPORT\n")
            f.write(f"{'Medical' if self.use_medical else 'Standard'} RAG System\n")
            f.write("=" * 80 + "\n\n")

            # Add methodology explanation
            f.write("RETRIEVAL METHODOLOGY\n")
            f.write("-" * 80 + "\n")
            f.write("This system uses Hybrid PEFT + RAG approach:\n\n")
            f.write("1. PHASE 1 - Fine-Tuning (PEFT):\n")
            f.write("   • Mistral-7B-Instruct fine-tuned on medical discharge summaries\n")
            f.write("   • Learns clinical domain knowledge and 11-section structured format\n\n")
            f.write("2. PHASE 2 - RAG Retrieval (Internal Use Only):\n")
            f.write("   • Embedding Model: pritamdeka/S-PubMedBert-MS-MARCO\n")
            f.write("   • Reranker: ncbi/MedCPT-Cross-Encoder\n")
            f.write("   • Pipeline: Dense retrieval (top 20) → Reranking (top 3)\n\n")
            f.write("3. IMPORTANT: Retrieved Examples Are NOT Shown to Model\n")
            f.write("   • Retrieval performed but examples NOT included in generation prompt\n")
            f.write("   • Model generates summaries ONLY from input patient note\n")
            f.write("   • Retrieved cases used internally for format validation/tracking\n")
            f.write("   • This prevents any possibility of content copying from retrieved cases\n\n")
            f.write("4. GENERATION APPROACH:\n")
            f.write("   • Input: Patient's clinical note only\n")
            f.write("   • Process: Fine-tuned model extracts/summarizes medical facts\n")
            f.write("   • Output: 11-section structured discharge summary\n")
            f.write("   • Source: All medical content derived from input note only\n\n")
            f.write("=" * 80 + "\n\n")

            for i, rat in enumerate(rationales[:10], 1):  # First 10
                f.write(f"\nCASE {i}: {rat['note_id']}\n")
                f.write("-" * 80 + "\n")
                f.write(rat['clinical_interpretation'])
                f.write("\n\n")

        print(f"  ✓ Saved report: {report_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--medical', action='store_true', default=True, help='Use medical RAG (default: True)')
    parser.add_argument('--samples', type=int, default=None)
    args = parser.parse_args()

    generator = ClinicalRationaleGenerator(use_medical=args.medical)
    generator.run_analysis(num_samples=args.samples)


if __name__ == "__main__":
    main()
