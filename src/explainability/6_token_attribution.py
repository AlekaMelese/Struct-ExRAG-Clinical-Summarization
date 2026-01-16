"""
Phase 3 - Token-level Input Attribution
Uses gradient-based methods to identify which input tokens influenced output
Similar to SHAP/Integrated Gradients for medical token importance
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import re
from tqdm import tqdm
from collections import defaultdict

sys.path.append(str(Path(__file__).parent.parent / "RAG1"))
from config import RAGConfig


class TokenAttributor:
    """Token-level attribution using gradient-based methods"""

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

        self.model = None
        self.tokenizer = None
        self.summaries = None
        self.embedding_model = None
        self.embedding_model_name = "pritamdeka/S-PubMedBert-MS-MARCO" if use_medical else "BAAI/bge-large-en-v1.5"

    def load_data(self):
        """Load summaries"""
        print("Loading data...")
        with open(self.summaries_path, 'r') as f:
            self.summaries = json.load(f)
        print(f"  ✓ Loaded {len(self.summaries)} summaries")

    def load_embedding_model(self):
        """Load embedding model for token importance computation"""
        print(f"Loading embedding model: {self.embedding_model_name}")
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cache_dir = "/scratch/aayalew25/Aleka/Llama/cache"
        self.embedding_model = SentenceTransformer(self.embedding_model_name, device=device, cache_folder=cache_dir)
        print(f"  ✓ Model loaded on {device}")

    def load_model(self):
        """Load model for gradient computation"""
        print("Loading model for token attribution...")
        try:
            from unsloth import FastLanguageModel

            model_path = self.config.PHASE1_MODEL_PATH
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_path,
                max_seq_length=self.config.MAX_SEQ_LENGTH,
                dtype=None,
                load_in_4bit=True,
            )
            self.model.eval()  # Set to eval mode
            print("  ✓ Model loaded")
        except Exception as e:
            print(f"  ✗ Error: {e}")
            raise

    def identify_medical_tokens(self, text, tokens):
        """Identify which tokens are medically relevant"""
        medical_patterns = [
            r'\d+\s*mg', r'\d+\s*mcg',  # Doses
            r'diabetes', r'hypertension', r'COPD', r'CHF', r'CAD',  # Conditions
            r'WBC', r'Hgb', r'Plt', r'glucose', r'creatinine',  # Labs
            r'metformin', r'lisinopril', r'aspirin', r'insulin',  # Meds
        ]

        medical_indices = []
        for i, token in enumerate(tokens):
            token_text = token.lower()
            if any(re.search(pattern, token_text, re.IGNORECASE) for pattern in medical_patterns):
                medical_indices.append(i)

        return medical_indices

    def compute_token_importance_simple(self, input_text, section_name):
        """
        Simplified token importance using embedding similarity
        (Approximation when gradients not available)
        """
        # Use pre-loaded embedding model
        if self.embedding_model is None:
            raise RuntimeError("Embedding model not loaded. Call load_embedding_model() first.")

        # Tokenize input
        tokens = input_text.split()[:100]  # Limit for performance

        # Compute importance by ablation
        # Baseline: embed full text
        baseline_emb = self.embedding_model.encode([input_text])[0]
        section_emb = self.embedding_model.encode([section_name])[0]
        baseline_sim = np.dot(baseline_emb, section_emb)

        # Ablate each token and measure change
        importances = []
        for i in range(len(tokens)):
            # Remove token i
            ablated_text = ' '.join(tokens[:i] + tokens[i+1:])
            ablated_emb = self.embedding_model.encode([ablated_text])[0]
            ablated_sim = np.dot(ablated_emb, section_emb)

            # Importance = drop in similarity
            importance = baseline_sim - ablated_sim
            importances.append(float(importance))

        return tokens, importances

    def extract_sections_from_summary(self, summary_text):
        """Extract sections from generated summary"""
        sections = {}
        patterns = [
            ("Assessment", r"Assessment[^:]*:\s*(.+?)(?=\n•|$)"),
            ("Chief Complaint", r"Chief Complaint[^:]*:\s*(.+?)(?=\n•|$)"),
            ("Medications", r"Medications[^:]*:(.+?)(?=\n•\s*(?!Discharge|Ongoing)|$)"),
            ("HPI", r"History of Present Illness[^:]*:\s*(.+?)(?=\n•|$)"),
        ]

        for name, pattern in patterns:
            match = re.search(pattern, summary_text, re.DOTALL | re.IGNORECASE)
            if match:
                sections[name] = match.group(1).strip()[:200]  # Limit length

        return sections

    def analyze_token_attribution(self, idx):
        """Analyze token attribution for single summary"""
        summary = self.summaries[idx]

        input_text = summary['input'][:2000]  # Limit for performance
        generated_summary = summary['generated_summary']

        # Extract key sections
        sections = self.extract_sections_from_summary(generated_summary)

        # Compute token importance for each section
        section_attributions = {}
        for section_name, section_text in sections.items():
            tokens, importances = self.compute_token_importance_simple(input_text, section_text)

            # Identify medical tokens
            medical_indices = self.identify_medical_tokens(input_text, tokens)

            # Sort by importance
            token_importance = list(zip(tokens, importances))
            token_importance.sort(key=lambda x: x[1], reverse=True)

            section_attributions[section_name] = {
                'top_tokens': [
                    {'token': tok, 'importance': imp}
                    for tok, imp in token_importance[:10]
                ],
                'medical_token_importance': [
                    {'token': tokens[idx], 'importance': importances[idx]}
                    for idx in medical_indices if idx < len(importances)
                ]
            }

        return {
            'note_id': summary['note_id'],
            'section_attributions': section_attributions
        }

    def visualize_token_importance(self, attribution_result, output_path):
        """Visualize top important tokens per section"""
        sections = list(attribution_result['section_attributions'].keys())

        if not sections:
            return

        fig, axes = plt.subplots(len(sections), 1, figsize=(12, 4*len(sections)))
        if len(sections) == 1:
            axes = [axes]

        for ax, section_name in zip(axes, sections):
            section_data = attribution_result['section_attributions'][section_name]
            tokens = [t['token'] for t in section_data['top_tokens'][:15]]
            importances = [t['importance'] for t in section_data['top_tokens'][:15]]

            colors = ['red' if any(m['token'] == t for m in section_data.get('medical_token_importance', []))
                     else 'steelblue' for t in tokens]

            ax.barh(range(len(tokens)), importances, color=colors, alpha=0.7, edgecolor='black')
            ax.set_yticks(range(len(tokens)))
            ax.set_yticklabels(tokens, fontsize=9)
            ax.set_xlabel('Importance Score', fontsize=10)
            ax.set_title(f'Top Important Tokens for: {section_name}', fontweight='bold', fontsize=11)
            ax.grid(True, alpha=0.3, axis='x')
            ax.invert_yaxis()

        plt.suptitle(f'Token Attribution - Note {attribution_result["note_id"]}',
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def run_analysis(self, num_samples=10, num_visualize=5):
        """Run token attribution analysis"""
        print("=" * 80)
        print("Token-level Input Attribution Analysis")
        print("=" * 80)

        self.load_data()
        self.load_embedding_model()

        # Limit samples
        self.summaries = self.summaries[:num_samples]

        results = []
        print(f"\nAnalyzing token attribution for {len(self.summaries)} samples...")
        for idx in tqdm(range(len(self.summaries))):
            result = self.analyze_token_attribution(idx)
            results.append(result)

            if idx < num_visualize:
                viz_path = self.explainability_dir / f"token_attribution_{result['note_id']}.png"
                self.visualize_token_importance(result, viz_path)

        # Save results
        output_path = self.explainability_dir / "token_attributions.json"
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Saved: {output_path}")

        # Aggregate statistics
        print("\nComputing aggregate statistics...")
        all_medical_importances = []
        all_general_importances = []

        for result in results:
            for section_attr in result['section_attributions'].values():
                medical_imps = [m['importance'] for m in section_attr.get('medical_token_importance', [])]
                all_medical_importances.extend(medical_imps)

                general_imps = [t['importance'] for t in section_attr['top_tokens']]
                all_general_importances.extend(general_imps)

        if all_medical_importances:
            print(f"Average medical token importance: {np.mean(all_medical_importances):.4f}")
            print(f"Average general token importance: {np.mean(all_general_importances):.4f}")

        return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--medical', action='store_true', default=True, help='Use medical RAG (default: True)')
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--visualize', type=int, default=5)
    args = parser.parse_args()

    attributor = TokenAttributor(use_medical=args.medical)
    attributor.run_analysis(num_samples=args.samples, num_visualize=args.visualize)


if __name__ == "__main__":
    main()
