import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
import re

# Hàm tiền xử lý text
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Load dữ liệu
df = pd.read_csv("sentiment_analysis_voz_incremental_output.csv")

# Lọc dữ liệu
df = df.dropna(subset=['text', 'label'])
df = df[df['text'].str.strip() != '']
df = df[df['text'] != ';']
df = df[df['label'].isin([0, 1, 2])]
df.columns = ['comment', 'label']

# Đảo nhãn: 0(Voz pos)→2(neg), 2(Voz neg)→0(pos), 1(neu) giữ nguyên
df['label'] = df['label'].map({0: 2, 1: 1, 2: 0})
print(f"Tổng số mẫu: {len(df)}")
print(f"Phân bố nhãn:\n{df['label'].value_counts()}")

# Tiền xử lý
df['comment'] = df['comment'].apply(preprocess_text)

# Chia train/test
X = df['comment']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Vectorize text
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train_vec, y_train)

# Đánh giá
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 Accuracy: {accuracy:.3f}")
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Tích cực', 'Trung lập', 'Tiêu cực']))

# Lưu model
joblib.dump(model, 'sentiment_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

# Test thử
def predict_sentiment(text):
    text = preprocess_text(text)
    text_vec = vectorizer.transform([text])
    pred = model.predict(text_vec)[0]
    labels = {0: 'Tích cực', 1: 'Trung lập', 2: 'Tiêu cực'}
    return labels[pred]

# Test
test_texts = [
    "Sản phẩm rất tốt, tôi rất hài lòng",
    "Bình thường thôi, không có gì đặc biệt",
    "Chất lượng kém, không đáng tiền"
]

print("\n🧪 Test model:")
for text in test_texts:
    result = predict_sentiment(text)
    print(f"'{text}' → {result}")

print("\n✅ Model đã được lưu: sentiment_model.pkl, vectorizer.pkl")