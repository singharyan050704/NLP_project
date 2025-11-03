# NLP Linguistics Project

A complete NLP pipeline for linguistic analysis using various models including Word2Vec for semantic analysis.

## Features
- Word2Vec implementation for word embeddings
- Linguistic analysis modules
- Model evaluation framework
- Jupyter notebook demonstrations
- Interactive visualizations

## Installation
```bash
git clone https://github.com/yourusername/nlp-linguistics-project.git
cd nlp-linguistics-project
pip install -r requirements.txt
```

## Usage
```python
from src.models.word2vec_model import Word2VecLinguisticModel

# Initialize model
model = Word2VecLinguisticModel(language='en')

# Train with linguistic data
model.train({
    'sentences': [
        'syntax refers to sentence structure',
        'phonetics studies speech sounds'
    ]
})

# Get word similarities
print(model.get_word_similarity('syntax', 'phonetics'))
```

## Examples
- `examples/demo.ipynb`: Interactive notebook with visualizations
- `examples/test_word2vec.py`: Basic training and prediction example

## Project Structure
```
├── src/              # Core source code
│   ├── models/      # Model implementations
│   └── evaluation/  # Evaluation metrics
├── examples/        # Usage examples
├── data/            # Sample datasets
└── requirements.txt # Dependencies
```

## Documentation
Full documentation available in each module's docstrings and example notebooks.
## About Project
What happens when you enter a sentence
Input received (frontend → /analyze)
Your text is sent as JSON to the Flask backend endpoint POST /analyze.
Preprocessing
Clean the text (lowercasing, whitespace/char normalization).
Tokenize into words.
If cleaning removes everything, you get an error.
Corpus update + lightweight retrain
The tokenized words are appended to an in-memory corpus (and persisted to examples/corpus_sentences.json).
A small Word2Vec model is (re)trained on the current corpus so it can compute word similarities for your new words.
The Word2Vec model is saved to examples/word2vec_model.json and examples/word2vec_model.model.
Analysis outputs
Builds a simple frequency map → shown as a “word cloud” (bigger font = more frequent).
For each token in your input, looks up top-3 most similar words in the trained Word2Vec → creates a list of edges {source, target, score}.
Returns:
processed_text: the cleaned text.
tokens: the token list.
visualization.word_cloud: top tokens with counts.
visualization.similarity_network: edges with similarity scores.
training.status
: success/failure of the quick retrain.
Frontend rendering
Displays the cleaned text, tokens, and a word cloud.
Draws a “Semantic Similarity Network” graph from the edges (you can filter edges by similarity threshold).
Updates the “Status” box (vocab size, number of corpus sentences, trained flag).
Persistence
Your corpus grows with each Analyze; models are resaved.
This makes similarities more meaningful over time.
What is NOT happening here
No heavy neural model inference on your sentence unless you explicitly use Compare Models (RNN/Transformer).
The Analyze path uses Word2Vec for quick, interactive similarity.
Where to see results
In the UI after clicking Analyze:
Processed Text, Tokens, Word Cloud, Similarity Network.
Under the hood:
examples/corpus_sentences.json (corpus)
examples/word2vec_model.* (model files)
Task Status
Your Analyze action runs a fast preprocess + Word2Vec retrain, then returns word-level similarities and visuals for your sentence.
