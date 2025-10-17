import pandas as pd
from transformers import pipeline

# Tạo dữ liệu mẫu feedback sinh viên
sample_data = [
    "Giảng viên dạy rất hay và dễ hiểu",
    "Môn học này khá khó và nhàm chán", 
    "Bài giảng rất bổ ích cho sinh viên",
    "Không hiểu gì về bài học này",
    "Thầy dạy nhiệt tình và tận tâm",
    "Môn học này không cần thiết",
    "Nội dung bài học rất thú vị",
    "Giảng viên giải thích không rõ ràng",
    "Rất hài lòng với chất lượng giảng dạy",
    "Bài tập quá khó và nhiều"
]

df = pd.DataFrame({'sentence': sample_data})

print(f"📊 Dữ liệu mẫu: {len(df)} câu")

# Load model ViSoBERT
print("🤖 Đang tải model ViSoBERT...")
pipe = pipeline("text-classification", model="5CD-AI/Vietnamese-Sentiment-visobert")

def analyze_sentiment(text):
    result = pipe(str(text))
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
df['label'] = df['sentence'].apply(analyze_sentiment)

# Lưu file
df.to_csv("student_feedback_sample.csv", index=False)

print(f"\n✅ Kết quả:")
print(f"Tích cực (0): {len(df[df['label']==0])}")
print(f"Trung lập (1): {len(df[df['label']==1])}")
print(f"Tiêu cực (2): {len(df[df['label']==2])}")

print(f"\n📝 Chi tiết:")
for i, row in df.iterrows():
    labels = {0: 'Tích cực', 1: 'Trung lập', 2: 'Tiêu cực'}
    print(f"'{row['sentence']}' → {labels[row['label']]}")

print(f"\n💾 Đã lưu: student_feedback_sample.csv")