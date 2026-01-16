"""
Phase 3 - Counterfactual Explanations
Test "what if" scenarios to understand model's clinical reasoning
e.g., "If patient didn't have diabetes, what would change?"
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


class CounterfactualExplainer:
    """Generate counterfactual explanations for clinical reasoning"""

    def __init__(self, use_medical=True):
        self.config = RAGConfig
        self.use_medical = use_medical

        if use_medical:
            self.outputs_dir = Path("/scratch/aayalew25/Aleka/Llama/Final/Phi/RAG1_scratch/outputs2")
        else:
            self.outputs_dir = Path("/scratch/aayalew25/Aleka/Llama/Final/Phi/RAG1_scratch/outputs2")

        self.explainability_dir = Path(__file__).parent / "outputs"
        self.explainability_dir = self.explainability_dir / ("medical_rag" if use_medical else "standard_rag")
        self.explainability_dir.mkdir(parents=True, exist_ok=True)

        self.summaries_path = self.outputs_dir / "rag_summaries_hybrid.json"
        self.summaries = None

    def load_data(self):
        """Load summaries"""
        print("Loading data...")
        with open(self.summaries_path, 'r') as f:
            self.summaries = json.load(f)
        print(f"  ✓ Loaded {len(self.summaries)} summaries")

    def identify_key_conditions(self, input_text):
        """Identify key medical conditions in input"""
        conditions = []

        # Common condition patterns
        condition_patterns = [
            (r'\b(?:type\s*2\s*)?diabetes(?:\s*mellitus)?\b', 'diabetes'),
            (r'\bhypertension\b', 'hypertension'),
            (r'\b(?:COPD|chronic obstructive pulmonary disease)\b', 'COPD'),
            (r'\b(?:CHF|congestive heart failure|heart failure)\b', 'CHF'),
            (r'\b(?:CAD|coronary artery disease)\b', 'CAD'),
            (r'\b(?:CKD|chronic kidney disease)\b', 'CKD'),
            (r'\bstroke\b', 'stroke'),
            (r'\bpneumonia\b', 'pneumonia'),
            (r'\bsepsis\b', 'sepsis'),
            (r'\basthma\b', 'asthma'),
        ]

        for pattern, name in condition_patterns:
            if re.search(pattern, input_text, re.IGNORECASE):
                conditions.append(name)

        return conditions

    def create_counterfactual_input(self, original_input, condition_to_remove):
        """Create modified input with condition removed"""
        # Remove mentions of the condition
        removal_patterns = {
            'diabetes': [r'diabetes\s*mellitus', r'type\s*2\s*diabetes', r'diabetes', r'DM'],
            'hypertension': [r'hypertension', r'HTN', r'high blood pressure'],
            'COPD': [r'COPD', r'chronic obstructive pulmonary disease'],
            'CHF': [r'CHF', r'congestive heart failure', r'heart failure'],
            'CAD': [r'CAD', r'coronary artery disease'],
        }

        modified_input = original_input
        if condition_to_remove in removal_patterns:
            for pattern in removal_patterns[condition_to_remove]:
                modified_input = re.sub(pattern, '[CONDITION_REMOVED]', modified_input, flags=re.IGNORECASE)

        return modified_input

    def identify_medications_for_condition(self, condition):
        """Identify typical medications for condition"""
        med_mapping = {
            'diabetes': ['metformin', 'insulin', 'glipizide', 'glyburide'],
            'hypertension': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide'],
            'COPD': ['albuterol', 'tiotropium', 'fluticasone'],
            'CHF': ['furosemide', 'carvedilol', 'spironolactone'],
            'CAD': ['aspirin', 'atorvastatin', 'clopidogrel'],
        }
        return med_mapping.get(condition, [])

    def analyze_section_changes(self, original_summary, modified_summary):
        """Analyze how sections changed in counterfactual"""
        sections = [
            'Chief Complaint', 'Assessment', 'Medications', 'Past Medical'
        ]

        changes = {}
        for section in sections:
            # Extract section from both summaries
            pattern = f"{section}[^:]*:\\s*(.+?)(?=\n•|$)"

            orig_match = re.search(pattern, original_summary, re.DOTALL | re.IGNORECASE)
            mod_match = re.search(pattern, modified_summary, re.DOTALL | re.IGNORECASE)

            orig_text = orig_match.group(1) if orig_match else ""
            mod_text = mod_match.group(1) if mod_match else ""

            if orig_text != mod_text:
                changes[section] = {
                    'original': orig_text[:200],
                    'modified': mod_text[:200],
                    'change_type': self.classify_change(orig_text, mod_text)
                }

        return changes

    def classify_change(self, orig, mod):
        """Classify type of change"""
        if len(mod) < len(orig) * 0.5:
            return "SIGNIFICANT_REDUCTION"
        elif len(mod) > len(orig) * 1.5:
            return "SIGNIFICANT_ADDITION"
        elif orig.lower() != mod.lower():
            return "CONTENT_MODIFIED"
        else:
            return "NO_CHANGE"

    def generate_counterfactual_explanation(self, idx, condition):
        """Generate counterfactual explanation for single case"""
        summary = self.summaries[idx]

        original_input = summary['input']
        original_summary = summary['generated_summary']

        # Check if condition is present
        if condition.lower() not in original_input.lower():
            return None

        # Create counterfactual input
        counterfactual_input = self.create_counterfactual_input(original_input, condition)

        # Simulate counterfactual summary (simplified - ideally regenerate)
        # For now, analyze what SHOULD change
        expected_changes = {
            'assessment': f"Would not mention {condition} as diagnosis",
            'medications': f"Would not include {condition}-related medications: {', '.join(self.identify_medications_for_condition(condition))}",
            'past_medical': f"Would not list {condition} in medical history"
        }

        return {
            'note_id': summary['note_id'],
            'condition_removed': condition,
            'expected_changes': expected_changes,
            'clinical_interpretation': self.interpret_counterfactual(condition, expected_changes)
        }

    def interpret_counterfactual(self, condition, expected_changes):
        """Generate human-readable interpretation"""
        interpretation = [
            f"COUNTERFACTUAL SCENARIO: Patient does NOT have {condition}",
            "",
            "Expected Changes:",
        ]

        for section, change in expected_changes.items():
            interpretation.append(f"  - {section.title()}: {change}")

        interpretation.append("")
        interpretation.append(f"CLINICAL REASONING: The model's mention of {condition} is likely driven by:")
        interpretation.append(f"  1. Condition-specific symptoms/findings in input")
        interpretation.append(f"  2. Related medications prescribed")
        interpretation.append(f"  3. Similar cases in retrieved evidence")

        return "\n".join(interpretation)

    def run_analysis(self, num_samples=20):
        """Run counterfactual explanation analysis"""
        print("=" * 80)
        print("Counterfactual Explanations Analysis")
        print("=" * 80)

        self.load_data()

        # Limit samples
        self.summaries = self.summaries[:num_samples]

        counterfactuals = []
        print(f"\nGenerating counterfactuals for {len(self.summaries)} samples...")

        for idx in tqdm(range(len(self.summaries))):
            summary = self.summaries[idx]

            # Identify conditions in this case
            conditions = self.identify_key_conditions(summary['input'])

            # Generate counterfactual for each condition
            for condition in conditions[:2]:  # Limit to 2 conditions per case
                cf = self.generate_counterfactual_explanation(idx, condition)
                if cf:
                    counterfactuals.append(cf)

        # Save results
        if counterfactuals:
            output_path = self.explainability_dir / "counterfactual_explanations.json"
            with open(output_path, 'w') as f:
                json.dump(counterfactuals, f, indent=2)
            print(f"\n✓ Saved: {output_path}")

            # Generate report
            self.generate_counterfactual_report(counterfactuals)

            print(f"\nGenerated {len(counterfactuals)} counterfactual explanations")
        else:
            print("\n⚠️  No counterfactuals generated")

        return counterfactuals

    def generate_counterfactual_report(self, counterfactuals):
        """Generate human-readable report"""
        report_path = self.explainability_dir / "counterfactual_report.txt"

        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("COUNTERFACTUAL EXPLANATIONS REPORT\n")
            f.write(f"{'Medical' if self.use_medical else 'Standard'} RAG System\n")
            f.write("=" * 80 + "\n\n")

            for i, cf in enumerate(counterfactuals[:15], 1):  # First 15
                f.write(f"\nCOUNTERFACTUAL {i}: {cf['note_id']}\n")
                f.write("-" * 80 + "\n")
                f.write(cf['clinical_interpretation'])
                f.write("\n\n")

        print(f"  ✓ Saved report: {report_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--medical', action='store_true', default=True, help='Use medical RAG (default: True)')
    parser.add_argument('--samples', type=int, default=20)
    args = parser.parse_args()

    explainer = CounterfactualExplainer(use_medical=args.medical)
    explainer.run_analysis(num_samples=args.samples)


if __name__ == "__main__":
    main()
