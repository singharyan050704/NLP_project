"""
Linguistic analysis example showcasing feature extraction and visualizations.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data import CorpusProcessor, TextPreprocessor
from src.models import Word2VecLinguisticModel
import json
import matplotlib.pyplot as plt
from collections import Counter


class LinguisticAnalysisExample:
    """Run a focused linguistic analysis workflow on a small corpus."""

    def __init__(self):
        self.corpus_processor = CorpusProcessor()
        self.pre = TextPreprocessor()

    def run(self):
        print("Running Linguistic Analysis Example...")

        # Load processed corpus if exists, else create from raw sample
        processed_path = "data/processed/corpus_processed.json"
        if not os.path.exists(processed_path):
            raw_path = "data/raw/sample_corpus.json"
            if not os.path.exists(raw_path):
                from src.data import DataCollector
                DataCollector().save_collected_data(
                    DataCollector().create_sample_corpus(size="medium"),
                    "sample_corpus.json"
                )
            corpus = self.corpus_processor.load_corpus(raw_path)
            self.corpus_processor.save_processed_corpus(corpus, processed_path)

        with open(processed_path, "r", encoding="utf-8") as f:
            corpus = json.load(f)

        # Feature extraction
        feats = self.corpus_processor.extract_linguistic_features(corpus)
        tokens = corpus["tokens"]
        pos = [t for _, t in corpus["pos_tags"]]

        print(f"Vocabulary size: {feats['vocabulary']['vocabulary_size']}")
        print(f"Type-Token Ratio: {feats['vocabulary']['type_token_ratio']:.3f}")

        # Simple plots (saved to results/)
        os.makedirs("results", exist_ok=True)
        self._plot_top_tokens(tokens, save_path="results/top_tokens.png")
        self._plot_pos_distribution(pos, save_path="results/pos_distribution.png")

        # Train Word2Vec for semantic demo
        w2v = Word2VecLinguisticModel(vector_size=50, window=3, min_count=1)
        w2v.train({"sentences": corpus["sentences"]})
        examples = ["language", "model", "human", "research"]
        sim = {w: w2v.get_most_similar(w, topn=5) for w in examples if w in [t.lower() for t in tokens]}

        with open("results/linguistic_analysis_summary.json", "w", encoding="utf-8") as f:
            json.dump({"features": feats, "similar_examples": sim}, f, indent=2, ensure_ascii=False)

        print("Saved figures to results/ and summary JSON to results/linguistic_analysis_summary.json")

    def _plot_top_tokens(self, tokens, save_path):
        counts = Counter([t.lower() for t in tokens if t.isalpha()])
        most = counts.most_common(15)
        if not most:
            return
        words, freqs = zip(*most)
        plt.figure(figsize=(10, 4))
        plt.bar(words, freqs, color="#4e79a7")
        plt.xticks(rotation=45, ha="right")
        plt.title("Top Tokens")
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

    def _plot_pos_distribution(self, pos_tags, save_path):
        counts = Counter(pos_tags)
        if not counts:
            return
        tags, freqs = zip(*sorted(counts.items(), key=lambda x: x[1], reverse=True)[:15])
        plt.figure(figsize=(10, 4))
        plt.bar(tags, freqs, color="#f28e2b")
        plt.title("POS Tag Distribution")
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()


def main():
    LinguisticAnalysisExample().run()


if __name__ == "__main__":
    main()



