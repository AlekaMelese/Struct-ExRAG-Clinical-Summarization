"""
Phase 3 - Attention Visualization
Extract and visualize transformer attention weights to show which input tokens
the model focused on when generating each output token
"""

import os
# Set cache directories to scratch before importing transformers
os.environ['HF_HOME'] = '/scratch/aayalew25/Aleka/.cache/huggingface'
os.environ['TRANSFORMERS_CACHE'] = '/scratch/aayalew25/Aleka/.cache/huggingface'
os.environ['HF_DATASETS_CACHE'] = '/scratch/aayalew25/Aleka/.cache/huggingface/datasets'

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

sys.path.append(str(Path(__file__).parent.parent / "RAG1"))
from config import RAGConfig


class AttentionVisualizer:
    """Visualize attention patterns in model generation"""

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

    def load_data(self):
        """Load summaries"""
        print("Loading data...")
        with open(self.summaries_path, 'r') as f:
            self.summaries = json.load(f)
        print(f"  ✓ Loaded {len(self.summaries)} summaries")

    def load_model(self):
        """Load model with attention output enabled (standard transformers, not Unsloth)"""
        print("Loading model for attention extraction...")
        print("⚠️  Note: Using standard transformers (not Unsloth) for attention extraction")

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            # Clear GPU memory first
            torch.cuda.empty_cache()
            import gc
            gc.collect()

            # Use merged model or base model path
            model_path = self.config.PHASE1_MODEL_PATH

            print(f"   Loading from: {model_path}")

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                cache_dir='/scratch/aayalew25/Aleka/.cache/huggingface'
            )

            # 4-bit quantization config for memory efficiency
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

            # Load model with attention output enabled and 4-bit quantization
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                device_map="auto",
                cache_dir='/scratch/aayalew25/Aleka/.cache/huggingface',
                output_attentions=True  # Enable attention extraction
            )
            self.model.eval()

            print(f"  ✓ Model loaded on {device} with 4-bit quantization")
        except Exception as e:
            print(f"  ✗ Error loading model: {e}")
            print("  Note: Attention visualization requires GPU and standard transformers model")
            raise

    def extract_attention_weights(self, input_text, max_length=512):
        """Extract attention weights from model forward pass (not generation)"""
        try:
            # Tokenize input (truncate for memory)
            inputs = self.tokenizer(
                input_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length
            ).to(self.model.device)

            # Forward pass with attention output
            with torch.no_grad():
                outputs = self.model(**inputs, output_attentions=True)

            # Extract attention weights from all layers
            # attentions: tuple of (num_layers), each is (batch, num_heads, seq_len, seq_len)
            if hasattr(outputs, 'attentions') and outputs.attentions:
                attentions = outputs.attentions

                # DEBUG: Print attention structure
                print(f"\n  DEBUG - Attention Extraction:")
                print(f"    Number of layers: {len(attentions)}")
                print(f"    First layer shape: {attentions[0].shape}")
                print(f"    First layer stats - Min: {attentions[0].min():.6f}, Max: {attentions[0].max():.6f}, Mean: {attentions[0].mean():.6f}")

                # Stack all layers: (num_layers, batch, num_heads, seq_len, seq_len)
                all_layer_attentions = torch.stack(attentions)

                # Average across layers and heads: (batch, seq_len, seq_len)
                avg_attention = all_layer_attentions.mean(dim=0).mean(dim=1)

                # Remove batch dimension: (seq_len, seq_len)
                avg_attention = avg_attention.squeeze(0)

                print(f"    After averaging - Shape: {avg_attention.shape}, Min: {avg_attention.min():.6f}, Max: {avg_attention.max():.6f}")

                # Get tokens
                tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

                return avg_attention.cpu().numpy(), tokens
            else:
                print("  ⚠️  No attention weights found")
                return None, None

        except Exception as e:
            print(f"  ⚠️  Attention extraction failed: {e}")
            return None, None

    def visualize_attention_heatmap(self, attention_weights, tokens, output_path, max_tokens=50):
        """Create attention heatmap showing self-attention patterns"""
        # Limit tokens for visualization
        tokens = tokens[:max_tokens]
        attention_weights = attention_weights[:max_tokens, :max_tokens]

        # Identify medical tokens - clean tokenizer prefixes
        medical_patterns = [
            r'(hypertension|HTN|diabetes|DM|CAD|CHF|COPD|pneumonia|stroke|MI)',
            r'(aspirin|metformin|insulin|lisinopril|amlodipine|atorvastatin)',
            r'(surgery|catheterization|imaging|CT|MRI)',
            r'(mg|mcg|ml|mL|units|WBC|Hgb|glucose|Na|K|na)'
        ]

        medical_token_indices = []
        for i, token in enumerate(tokens):
            # Remove tokenizer special chars
            clean_token = token.replace('▁', '').replace('Ġ', '').strip()
            for pattern in medical_patterns:
                if re.search(pattern, clean_token, re.IGNORECASE):
                    medical_token_indices.append(i)
                    break

        fig, ax = plt.subplots(figsize=(5.0, 5.5))  # Width: 5.0, Height: 4.3 inches

        # Create custom colormap with more intense reds
        from matplotlib.colors import LinearSegmentedColormap
        # Custom YlOrRd with darker/bolder reds at high values
        colors = ['#ffffcc', '#ffeda0', '#fed976', '#feb24c', '#fd8d3c', '#fc4e2a', '#e31a1c', '#bd0026', '#800026']
        custom_cmap = LinearSegmentedColormap.from_list('bold_YlOrRd', colors, N=256)

        # Use robust=True for automatic percentile scaling with bold red colormap
        heatmap = sns.heatmap(attention_weights, annot=False, cmap=custom_cmap,
                   xticklabels=False, yticklabels=False,
                   ax=ax, cbar_kws={'label': 'Attention Weight'},
                   robust=True)

        # Make colorbar label bold with font size 11
        cbar = heatmap.collections[0].colorbar
        cbar.set_label('Attention Weight', fontsize=10, fontweight='bold')

        # Highlight medical tokens with blue lines
        for idx in medical_token_indices:
            ax.axhline(idx, color='blue', linewidth=0.5, alpha=0.7)
            ax.axvline(idx, color='blue', linewidth=0.5, alpha=0.7)

        ax.set_xlabel('Token Position (From)', fontsize=10, fontweight='bold', color='black')
        ax.set_ylabel('Token Position (To)', fontsize=10, fontweight='bold', color='black')
        ax.set_title('Attention Heatmap\n(Blue lines = Medical tokens)', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def identify_key_attended_tokens(self, attention_weights, input_tokens, output_tokens, top_k=5):
        """Identify which input tokens were most attended to for each output token"""
        attention_analysis = []

        for i, out_token in enumerate(output_tokens):
            if i >= attention_weights.shape[0]:
                break

            attention_scores = attention_weights[i, :]
            top_indices = np.argsort(attention_scores)[-top_k:][::-1]

            attended_tokens = [
                {
                    'input_token': input_tokens[idx] if idx < len(input_tokens) else '<unk>',
                    'attention_score': float(attention_scores[idx])
                } for idx in top_indices if idx < len(input_tokens)
            ]

            attention_analysis.append({
                'output_token': out_token,
                'top_attended_inputs': attended_tokens
            })

        return attention_analysis

    def analyze_medical_focus(self, attention_analysis, input_tokens):
        """Analyze if model attended to medically relevant tokens"""
        medical_keywords = [
            'mg', 'mcg', 'diabetes', 'hypertension', 'medication', 'lab',
            'WBC', 'Hgb', 'glucose', 'pressure', 'heart', 'lung', 'pain'
        ]

        medical_attention_scores = []

        for token_analysis in attention_analysis:
            for attended in token_analysis['top_attended_inputs']:
                token = attended['input_token'].lower()
                if any(keyword in token for keyword in medical_keywords):
                    medical_attention_scores.append(attended['attention_score'])

        return {
            'medical_token_count': len(medical_attention_scores),
            'avg_medical_attention': np.mean(medical_attention_scores) if medical_attention_scores else 0,
            'max_medical_attention': max(medical_attention_scores) if medical_attention_scores else 0
        }

    def analyze_sample(self, idx, visualize=True):
        """Analyze attention for single sample"""
        summary = self.summaries[idx]

        input_text = summary['input'][:2000]  # Limit for performance

        # Extract attention
        attention_weights, tokens = self.extract_attention_weights(input_text, max_length=512)

        if attention_weights is None or tokens is None:
            return None

        # Compute medical token attention (handle tokenizer special chars)
        # Use exact matching to avoid false positives
        medical_patterns = [
            r'^(hypertension|HTN|diabetes|DM|CAD|CHF|COPD|pneumonia|stroke|MI)$',
            r'^(aspirin|metformin|insulin|lisinopril|amlodipine|atorvastatin)$',
            r'^(surgery|catheterization|imaging|X-ray|CT|MRI)$',
            r'^(mg|mcg|mL|ml|units|WBC|Hgb|glucose|Na|K)$'
        ]

        medical_token_indices = []
        for i, token in enumerate(tokens):
            # Remove special tokenizer characters for matching
            clean_token = token.replace('▁', '').replace('Ġ', '').strip()
            for pattern in medical_patterns:
                if re.match(pattern, clean_token, re.IGNORECASE):
                    medical_token_indices.append(i)
                    break

        # Compute average attention to medical tokens
        if medical_token_indices:
            medical_attention = attention_weights[:, medical_token_indices].mean()
        else:
            medical_attention = 0.0

        result = {
            'note_id': summary['note_id'],
            'num_tokens': len(tokens),
            'num_medical_tokens': len(medical_token_indices),
            'medical_token_attention': float(medical_attention),
            'medical_tokens': [tokens[i] for i in medical_token_indices[:10]]
        }

        if visualize:
            viz_path = self.explainability_dir / f"attention_{summary['note_id']}.png"
            self.visualize_attention_heatmap(attention_weights, tokens, viz_path)

        return result

    def run_analysis(self, num_samples=5):
        """Run attention visualization analysis"""
        print("=" * 80)
        print("Attention Visualization Analysis")
        print("=" * 80)
        print("Note: This requires GPU and model access")

        self.load_data()

        try:
            self.load_model()
        except Exception as e:
            print(f"\n✗ Cannot run attention visualization: {e}")
            print("  Attention analysis requires:")
            print("  1. GPU access")
            print("  2. Model loaded in memory")
            print("  3. Generation with output_attentions=True")
            return None

        # Analyze subset
        self.summaries = self.summaries[:num_samples]

        results = []
        print(f"\nAnalyzing attention for {len(self.summaries)} samples...")
        for idx in tqdm(range(len(self.summaries))):
            result = self.analyze_sample(idx, visualize=True)
            if result:
                results.append(result)
            else:
                # First failure detected - Unsloth models don't support attention
                if not results:
                    print("\n" + "=" * 80)
                    print("⚠️  ATTENTION VISUALIZATION SKIPPED")
                    print("=" * 80)
                    print("Unsloth-optimized models do not support attention weight extraction.")
                    print("This is expected behavior - Unsloth disables attention output for performance.")
                    print("\nNote: Attention visualization requires standard transformers models.")
                    print("      Other explainability analyses (evidence attribution, confidence")
                    print("      scoring, etc.) work normally with Unsloth models.")
                    print("=" * 80 + "\n")
                break  # Stop trying other samples

        # Save results
        if results:
            output_path = self.explainability_dir / "attention_analysis.json"
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n✓ Saved: {output_path}")

            # Summary statistics
            avg_medical_attention = np.mean([r['medical_token_attention'] for r in results])
            total_medical_tokens = sum([r['num_medical_tokens'] for r in results])
            total_tokens = sum([r['num_tokens'] for r in results])

            print(f"\n{'='*80}")
            print("ATTENTION ANALYSIS SUMMARY")
            print(f"{'='*80}")
            print(f"Samples analyzed: {len(results)}")
            print(f"Average attention to medical tokens: {avg_medical_attention:.4f}")
            print(f"Total medical tokens: {total_medical_tokens} / {total_tokens} ({total_medical_tokens/total_tokens*100:.1f}%)")
            print(f"{'='*80}\n")
        else:
            print("\n✗ No attention analysis results")

        return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--medical', action='store_true', default=True, help='Use medical RAG (default: True)')
    parser.add_argument('--samples', type=int, default=5, help='Number of samples (computationally expensive)')
    args = parser.parse_args()

    visualizer = AttentionVisualizer(use_medical=args.medical)
    visualizer.run_analysis(num_samples=args.samples)


if __name__ == "__main__":
    main()
