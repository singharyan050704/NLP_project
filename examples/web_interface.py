import sys
from pathlib import Path
import os

# Ensure project root is on path (use this file's location) BEFORE importing project modules
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import nltk
from flask import Flask, request, jsonify, render_template
import time
import numpy as np
import json
from werkzeug.utils import secure_filename

from src.models.word2vec_model import Word2VecLinguisticModel
from src.models import HMMLinguisticModel
from src.data.preprocessor import TextPreprocessor

# Configure NLTK data to use local project directory
NLTK_DIR = PROJECT_ROOT / 'nltk_data'
os.makedirs(NLTK_DIR, exist_ok=True)
nltk.data.path = [str(NLTK_DIR)] + nltk.data.path
for pkg in ['stopwords', 'punkt']:
    try:
        nltk.data.find(f'corpora/{pkg}' if pkg == 'stopwords' else f'tokenizers/{pkg}')
    except LookupError:
        nltk.download(pkg, download_dir=str(NLTK_DIR))

app = Flask(__name__, template_folder=str(Path(__file__).parent / 'templates'))
# Hot reload for templates
app.config['TEMPLATES_AUTO_RELOAD'] = True
try:
    app.jinja_env.auto_reload = True
except Exception:
    pass

@app.route('/')
def index():
    return render_template('index.html')

@app.after_request
def add_no_cache_headers(response):
    try:
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
    except Exception:
        pass
    return response

@app.route('/health')
def health():
    return jsonify({'status': 'ok'}), 200

# Global processor and model
preprocessor = TextPreprocessor(language='english')
model = Word2VecLinguisticModel(language='en')
model_path = Path(__file__).parent / 'word2vec_model.json'
corpus_path = Path(__file__).parent / 'corpus_sentences.json'
compare_path = Path(__file__).parent / 'last_compare.json'

# Keep a simple in-memory corpus to (re)train the model
_corpus_sentences = []
_last_compare_payload = None

# Seed model with a small starter corpus for meaningful similarities
_seed_corpus = [
    'natural language processing enables meaningful insights',
    'machine learning helps understand language patterns',
    'word embeddings capture semantic similarity',
    'syntax and semantics are key aspects of linguistics'
]
try:
    # Load previous corpus if exists
    if corpus_path.exists():
        with open(corpus_path, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
            if isinstance(loaded, list):
                _corpus_sentences = loaded
    else:
        _seed_tokenized = [preprocessor.tokenize(preprocessor.clean_text(s)) for s in _seed_corpus]
        _corpus_sentences.extend(_seed_tokenized)
    if _corpus_sentences:
        model.train({'sentences': _corpus_sentences})
        model.save_model(str(model_path))
except Exception:
    pass

@app.route('/analyze', methods=['POST'])
def analyze_prompt():
    try:
        payload = request.get_json(silent=True) or {}
        text = payload.get('text', '') if isinstance(payload, dict) else ''
        if not text or not text.strip():
            return jsonify({'error': 'Text input cannot be empty'}), 400

        cleaned = preprocessor.clean_text(text)
        tokens = preprocessor.tokenize(cleaned)

        if not tokens:
            return jsonify({'error': 'No valid text after preprocessing'}), 400

        # Update corpus and (re)train the model using available API
        _corpus_sentences.append(tokens)
        train_result = model.train({'sentences': _corpus_sentences})
        model.save_model(str(model_path))
        try:
            with open(corpus_path, 'w', encoding='utf-8') as f:
                json.dump(_corpus_sentences, f)
        except Exception:
            pass

        # Build similarities using available API
        similarity_edges = []
        for word in tokens:
            sims = model.get_most_similar(word, topn=3)
            for sim_word, score in sims:
                similarity_edges.append({'source': word, 'target': sim_word, 'score': float(score)})

        # Simple word cloud from current tokens
        freq = {}
        for w in tokens:
            freq[w] = freq.get(w, 0) + 1
        word_cloud = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:20]

        visualization = {
            'word_cloud': word_cloud,
            'similarity_network': similarity_edges
        }

        return jsonify({
            'processed_text': cleaned,
            'tokens': tokens,
            'visualization': visualization,
            'training': {'status': train_result.get('status', 'unknown')}
        })
    except Exception as e:
        return jsonify({'error': f'Processing error: {str(e)}'}), 500

@app.route('/upload', methods=['POST'])
def upload():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        file = request.files['file']
        if not file or file.filename == '':
            return jsonify({'error': 'Empty file'}), 400
        filename = secure_filename(file.filename)
        content = file.read()
        sentences = []
        pos_tags = None

        if filename.lower().endswith('.txt'):
            text = content.decode('utf-8', errors='ignore')
            # split lines into sentences
            for line in text.splitlines():
                cleaned = preprocessor.clean_text(line)
                toks = preprocessor.tokenize(cleaned)
                if toks:
                    sentences.append(toks)
        elif filename.lower().endswith('.json'):
            data = json.loads(content.decode('utf-8', errors='ignore'))
            if isinstance(data, dict):
                raw_sents = data.get('sentences', [])
                for s in raw_sents:
                    if isinstance(s, str):
                        cleaned = preprocessor.clean_text(s)
                        toks = preprocessor.tokenize(cleaned)
                    else:
                        toks = s
                    if toks:
                        sentences.append(toks)
                if isinstance(data.get('pos_tags'), list):
                    pos_tags = data.get('pos_tags')
        else:
            return jsonify({'error': 'Unsupported file type. Use .txt or .json'}), 400

        if not sentences:
            return jsonify({'error': 'No sentences found in file'}), 400

        # update corpus and retrain
        _corpus_sentences.extend(sentences)
        model.train({'sentences': _corpus_sentences})
        model.save_model(str(model_path))
        with open(corpus_path, 'w', encoding='utf-8') as f:
            json.dump(_corpus_sentences, f)

        return jsonify({'status': 'uploaded', 'added_sentences': len(sentences), 'total_sentences': len(_corpus_sentences)})
    except Exception as e:
        return jsonify({'error': f'Upload error: {str(e)}'}), 500

@app.route('/status', methods=['GET'])
def status():
    try:
        vocab = getattr(model, 'vocabulary', set())
        return jsonify({
            'vocab_size': len(vocab) if isinstance(vocab, (set, list)) else 0,
            'corpus_sentences': len(_corpus_sentences),
            'model_trained': bool(getattr(model, 'is_trained', False))
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/reset', methods=['POST'])
def reset():
    try:
        # clear corpus and model
        _corpus_sentences.clear()
        if corpus_path.exists():
            corpus_path.unlink()
        # gracefully handle absence of reset_model
        if hasattr(model, 'reset_model'):
            model.reset_model()
        else:
            # reinitialize model instance
            globals()['model'] = Word2VecLinguisticModel(language='en')
            # update local reference
            # note: endpoints will use the global
            
        # re-seed and train
        _seed_tokenized = [preprocessor.tokenize(preprocessor.clean_text(s)) for s in _seed_corpus]
        _corpus_sentences.extend(_seed_tokenized)
        model.train({'sentences': _corpus_sentences})
        model.save_model(str(model_path))
        with open(corpus_path, 'w', encoding='utf-8') as f:
            json.dump(_corpus_sentences, f)
        return jsonify({'status': 'reset', 'vocab_size': len(model.vocabulary)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/compare', methods=['POST'])
def compare_models():
    try:
        body = request.get_json(silent=True) or {}
        use_corpus = bool(body.get('use_corpus'))
        # Tiny built-in dataset for quick benchmarking (fallback)
        sentences_text = [
            'the quick brown fox jumps over the lazy dog',
            'natural language processing enables computers to understand text',
            'machine learning models can analyze language data'
        ]
        pos_tags = [
            ['DT','JJ','JJ','NN','VBZ','IN','DT','JJ','NN'],
            ['JJ','NN','NN','VBZ','NNS','TO','VB','NN'],
            ['NN','NN','NNS','MD','VB','NN','NNS']
        ]
        # Word2Vec dataset selection
        if use_corpus and _corpus_sentences:
            sentences_w2v = [' '.join(toks) for toks in _corpus_sentences]
            dataset_used = 'corpus'
        else:
            sentences_w2v = sentences_text
            dataset_used = 'builtin'

        results = {}

        # HMM benchmark (always on built-in so pos_tags align)
        hmm = HMMLinguisticModel(language='en')
        t0 = time.time()
        hmm.train({'sentences': sentences_text, 'pos_tags': pos_tags})
        hmm_metrics = hmm.evaluate({'sentences': sentences_text, 'pos_tags': pos_tags})
        hmm_time = time.time() - t0
        results['HMM'] = {
            'training_time': hmm_time,
            'metrics': hmm_metrics
        }

        # Word2Vec benchmark
        w2v = Word2VecLinguisticModel(language='en')
        t0 = time.time()
        w2v.train({'sentences': sentences_w2v})
        w2v_metrics = w2v.evaluate({'sentences': sentences_w2v})
        w2v_time = time.time() - t0
        results['Word2Vec'] = {
            'training_time': w2v_time,
            'metrics': w2v_metrics,
            'dataset': dataset_used
        }

        # Attempt RNN/Transformer if available (optional)
        skipped = []
        try:
            from src.models import RNNLinguisticModel
            rnn = RNNLinguisticModel()
            t0 = time.time()
            # Use built-in small sentences for quick demo training
            rnn.train({'sentences': sentences_text}, epochs=1)
            rnn_metrics = rnn.evaluate({'sentences': sentences_text})
            rnn_time = time.time() - t0
            results['RNN'] = {'training_time': rnn_time, 'metrics': rnn_metrics}
        except Exception as e:
            results['RNN'] = {'skipped': True, 'reason': str(e)}
            skipped.append('RNN')

        try:
            from src.models import TransformerLinguisticModel
            tfm = TransformerLinguisticModel()
            t0 = time.time()
            # Train briefly on the same small built-in sentences
            tfm.train({'sentences': sentences_text}, epochs=1)
            tfm_metrics = tfm.evaluate({'sentences': sentences_text})
            tfm_time = time.time() - t0
            results['Transformer'] = {'training_time': tfm_time, 'metrics': tfm_metrics}
        except Exception as e:
            results['Transformer'] = {'skipped': True, 'reason': str(e)}
            skipped.append('Transformer')

        def _to_native(obj):
            # Numpy scalars
            if isinstance(obj, (np.generic,)):
                return obj.item()
            # Numpy arrays
            if isinstance(obj, np.ndarray):
                return [_to_native(v) for v in obj.tolist()]
            # Basic numeric types that may be numpy-derived
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            # Collections
            if isinstance(obj, dict):
                return {k: _to_native(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_to_native(v) for v in obj]
            if isinstance(obj, tuple):
                return [_to_native(v) for v in obj]
            if isinstance(obj, set):
                return [_to_native(v) for v in list(obj)]
            # Basic python types pass through
            if isinstance(obj, (str, int, float, bool)) or obj is None:
                return obj
            # Fallback: stringify
            return str(obj)

        payload = {
            'models': _to_native(results),
            'skipped': skipped
        }
        # persist
        try:
            with open(compare_path, 'w', encoding='utf-8') as f:
                json.dump(payload, f)
        except Exception:
            pass
        global _last_compare_payload
        _last_compare_payload = payload
        return jsonify(payload)
    except Exception as e:
        return jsonify({'error': f'Comparison error: {str(e)}'}), 500

@app.route('/download_compare', methods=['GET'])
def download_compare():
    try:
        data = _last_compare_payload
        if data is None and compare_path.exists():
            with open(compare_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        if data is None:
            return jsonify({'error': 'No comparison available'}), 404
        from flask import Response
        payload = json.dumps(data, indent=2)
        return Response(
            payload,
            mimetype='application/json',
            headers={'Content-Disposition': 'attachment; filename=compare_results.json'}
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Run in debug with reloader for hot reloads on code/template changes
    app.run(host='127.0.0.1', port=5051, debug=True, use_reloader=True)