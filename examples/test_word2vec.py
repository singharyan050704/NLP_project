from src.models.word2vec_model import Word2VecLinguisticModel
import pprint

# Sample linguistic data for testing
sample_data = {
    'sentences': [
        'syntax refers to sentence structure',
        'phonetics studies speech sounds',
        'morphology analyzes word formation',
        'semantics deals with meaning',
        'pragmatics examines language use in context'
    ]
}

# Initialize and train the model
def test_word2vec():
    model = Word2VecLinguisticModel(language='en')
    
    print("Starting model training...")
    training_results = model.train(sample_data)
    
    print("\nTraining Results:")
    pprint.pprint(training_results)
    
    print("\nTesting predictions:")
    test_words = ['syntax', 'phonetics', 'morphology']
    predictions = model.predict(test_words)
    
    print("Prediction Results:")
    pprint.pprint(predictions)
    
    return model

if __name__ == '__main__':
    trained_model = test_word2vec()