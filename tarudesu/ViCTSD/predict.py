import joblib
import re

# Load model đã train
model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_sentiment(text):
    text = preprocess_text(text)
    text_vec = vectorizer.transform([text])
    pred = model.predict(text_vec)[0]
    prob = model.predict_proba(text_vec)[0]
    
    labels = {0: 'Tích cực', 1: 'Trung lập', 2: 'Tiêu cực'}
    
    return {
        'label': labels[pred],
        'confidence': max(prob),
        'probabilities': {
            'Tích cực': prob[0],
            'Trung lập': prob[1], 
            'Tiêu cực': prob[2]
        }
    }

# Test
if __name__ == "__main__":
    while True:
        text = input("\nNhập text cần phân tích (hoặc 'quit' để thoát): ")
        if text.lower() == 'quit':
            break
        
        result = predict_sentiment(text)
        print(f"Kết quả: {result['label']} (Độ tin cậy: {result['confidence']:.3f})")
        print(f"Chi tiết: {result['probabilities']}")