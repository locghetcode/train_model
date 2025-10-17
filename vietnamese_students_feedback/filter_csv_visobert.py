import pandas as pd
from transformers import pipeline

# Tải file CSV trực tiếp (cần tải manual từ Hugging Face)
print("📥 Đang tải dataset từ CSV...")
try:
    df = pd.read_csv("vietnamese_students_feedback_full.csv")
except FileNotFoundError:
    print("Khong tim thay file vietnamese_students_feedback_full.csv")
    print("📋 Hướng dẫn:")
    print("1. Vào https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback")
    print("2. Tải file CSV về thư mục này")
    print("3. Chạy lại script")
    exit()

print(f"📊 Dataset gốc: {len(df)} mẫu")
print(f"Cột: {df.columns.tolist()}")

# Kiểm tra cột
if 'sentence' not in df.columns:
    # Thử các tên cột khác
    text_cols = [col for col in df.columns if 'text' in col.lower() or 'sentence' in col.lower() or 'comment' in col.lower()]
    if text_cols:
        df['sentence'] = df[text_cols[0]]
        print(f"✅ Sử dụng cột '{text_cols[0]}' làm text")
    else:
        print("❌ Không tìm thấy cột text phù hợp")
        print(f"Các cột có sẵn: {df.columns.tolist()}")
        exit()

if 'label' in df.columns:
    print(f"Phân bố nhãn gốc:\n{df['label'].value_counts()}")

# Load model ViSoBERT
print("🤖 Đang tải model ViSoBERT...")
pipe = pipeline("text-classification", model="5CD-AI/Vietnamese-Sentiment-visobert")

def analyze_sentiment(text):
    text = str(text)
    
    # Cắt ngắn text nếu quá dài
    words = text.split()
    if len(words) > 200:
        text = ' '.join(words[:200])
    
    result = pipe(text)
    label = result[0]['label']
    
    # Map label: POSITIVE→0, NEUTRAL→1, NEGATIVE→2
    label_map = {
        'POSITIVE': 0, 'POS': 0,
        'NEUTRAL': 1, 'NEU': 1, 
        'NEGATIVE': 2, 'NEG': 2
    }
    
    return label_map.get(label, 1)

# Phân tích sentiment
print("🔄 Đang phân tích sentiment...")
df['new_label'] = df['sentence'].apply(analyze_sentiment)

# So sánh với label gốc nếu có
if 'label' in df.columns:
    print(f"\n📊 So sánh label:")
    print(f"Label gốc - Tích cực (0): {len(df[df['label']==0])}")
    print(f"Label mới  - Tích cực (0): {len(df[df['new_label']==0])}")
    print(f"Label gốc - Trung lập (1): {len(df[df['label']==1])}")
    print(f"Label mới  - Trung lập (1): {len(df[df['new_label']==1])}")
    print(f"Label gốc - Tiêu cực (2): {len(df[df['label']==2])}")
    print(f"Label mới  - Tiêu cực (2): {len(df[df['new_label']==2])}")

# Thay thế label
df['label'] = df['new_label']
df = df.drop('new_label', axis=1)

# Lưu file
df.to_csv("student_feedback_visobert.csv", index=False)

print(f"\n✅ Kết quả cuối:")
print(f"Tích cực (0): {len(df[df['label']==0])} ({len(df[df['label']==0])/len(df)*100:.1f}%)")
print(f"Trung lập (1): {len(df[df['label']==1])} ({len(df[df['label']==1])/len(df)*100:.1f}%)")
print(f"Tiêu cực (2): {len(df[df['label']==2])} ({len(df[df['label']==2])/len(df)*100:.1f}%)")

print(f"\n💾 Đã lưu: student_feedback_visobert.csv")