import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
import re

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Tạo dữ liệu thương mại trực tiếp
commercial_data = [
    ("Sản phẩm rất tốt, tôi rất hài lòng", 0),
    ("Chất lượng tuyệt vời, đáng tiền", 0),
    ("Shop phục vụ tốt, giao hàng nhanh", 0),
    ("Đóng gói cẩn thận, sản phẩm đẹp", 0),
    ("Rất ưng ý, sẽ mua lại", 0),
    ("Bình thường thôi, không có gì đặc biệt", 1),
    ("Sản phẩm tạm được", 1),
    ("Giá cả bình thường", 1),
    ("Chất lượng ổn", 1),
    ("Tạm ổn", 1),
    ("Chất lượng kém, không đáng tiền", 2),
    ("Sản phẩm tệ, không giống hình", 2),
    ("Giao hàng chậm, thái độ kém", 2),
    ("Đóng gói tệ, hàng bị hỏng", 2),
    ("Thất vọng", 2)
]

df = pd.DataFrame(commercial_data, columns=['comment', 'label'])
df['comment'] = df['comment'].apply(preprocess_text)

# Train model
X = df['comment']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(random_state=42)
model.fit(X_train_vec, y_train)

# Đánh giá
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print(f"🎯 Accuracy: {accuracy:.3f}")
print(classification_report(y_test, y_pred, target_names=['Tích cực', 'Trung lập', 'Tiêu cực']))

# Lưu model
joblib.dump(model, 'commercial_sentiment_model.pkl')
joblib.dump(vectorizer, 'commercial_vectorizer.pkl')

# Test
def predict_sentiment(text):
    text = preprocess_text(text)
    text_vec = vectorizer.transform([text])
    pred = model.predict(text_vec)[0]
    labels = {0: 'Tích cực', 1: 'Trung lập', 2: 'Tiêu cực'}
    return labels[pred]

test_texts = [
    "Sản phẩm rất tốt, tôi rất hài lòng",
    "Bình thường thôi, không có gì đặc biệt", 
    "Chất lượng kém, không đáng tiền"
]

print("\n🧪 Test model:")
for text in test_texts:
    result = predict_sentiment(text)
    print(f"'{text}' → {result}")

print("\n✅ Model thương mại đã lưu: commercial_sentiment_model.pkl")