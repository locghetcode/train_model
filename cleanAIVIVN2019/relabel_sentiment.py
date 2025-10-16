import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load model PhoBERT sentiment
model_name = "wonrax/phobert-base-vietnamese-sentiment"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

def predict_sentiment(text):
    text = str(text).lower()
    
    # Từ khóa tiêu cực mạnh
    strong_neg = ['kém', 'tệ', 'xấu', 'hỏng', 'lỗi', 'thất vọng', 'chán', 'dỏm', 'giả', 
                  'không tốt', 'ko tốt', 'không ưng', 'ko ưng', 'không đẹp', 'ko đẹp']
    # Từ khóa tích cực mạnh
    strong_pos = ['tuyệt vời', 'đẹp', 'tốt', 'ngon', 'thích', 'ok', 'ưng ý', 'hài lòng', 'xinh', 'xih', 'cute', 'đáng tiền']
    
    # Đếm từ khóa
    neg_count = sum(1 for word in strong_neg if word in text)
    pos_count = sum(1 for word in strong_pos if word in text)
    
    # Nếu có từ tiêu cực và không có tích cực → Tiêu cực
    if neg_count > 0 and pos_count == 0:
        return 2, [1, 0, 0]
    # Nếu có từ tích cực và không có tiêu cực → Tích cực  
    if pos_count > 0 and neg_count == 0:
        return 0, [0, 0, 1]
    # Nếu chênh lệch rõ → quyết định theo số lượng
    if pos_count > neg_count + 1:
        return 0, [0, 0, 1]
    if neg_count > pos_count + 1:
        return 2, [1, 0, 0]
    
    # Dùng model PhoBERT
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    label = torch.argmax(probs, dim=-1).item()
    
    # Model trả về: 0=NEG, 1=NEU, 2=POS
    # Yêu cầu: 0=Tích cực, 1=Trung lập, 2=Tiêu cực
    mapping = {2: 0, 1: 1, 0: 2}  # POS→0, NEU→1, NEG→2
    return mapping[label], probs[0].tolist()

# Load dữ liệu đã clean
train = pd.read_csv("train_clean.csv")

print("🤖 Đang phân loại lại sentiment...")
results = train["comment"].apply(predict_sentiment)
train["label"] = results.apply(lambda x: x[0])
train["probs"] = results.apply(lambda x: x[1])  # Lưu xác suất để kiểm tra

# Xuất file (không lưu cột probs)
train.drop('probs', axis=1).to_csv("train_clean_3labels.csv", index=False)

print("✅ Hoàn thành!")
print(f"Tích cực (0): {len(train[train['label']==0])} ({len(train[train['label']==0])/len(train)*100:.1f}%)")
print(f"Trung lập (1): {len(train[train['label']==1])} ({len(train[train['label']==1])/len(train)*100:.1f}%)")
print(f"Tiêu cực (2): {len(train[train['label']==2])} ({len(train[train['label']==2])/len(train)*100:.1f}%)")

# Hiển thị mẫu trung lập để kiểm tra
print("\n📊 Mẫu comment TRUNG LẬP:")
neutral_samples = train[train['label']==1].head(5)
for idx, row in neutral_samples.iterrows():
    print(f"- {row['comment'][:80]}...")
