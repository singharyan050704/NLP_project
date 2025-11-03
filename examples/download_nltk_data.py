import nltk
import os

nlkt_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
nltk_dir = os.path.join(nlkt_root, 'nltk_data')
os.makedirs(nltk_dir, exist_ok=True)

# Ensure our local nltk_data directory is on the search path first
if nltk_dir not in nltk.data.path:
    nltk.data.path.insert(0, nltk_dir)

resources = [
    'stopwords',
    'punkt',
    'wordnet',
    'averaged_perceptron_tagger',
    'maxent_ne_chunker',
    'words'
]

for res in resources:
    try:
        nltk.download(res, download_dir=nltk_dir)
    except Exception as e:
        print(f"Failed to download {res}: {e}")

print(f"NLTK data downloaded to: {nltk_dir}")