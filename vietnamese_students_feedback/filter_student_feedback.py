from datasets import load_dataset
import pandas as pd
import re

# Load dataset
print("📥 Đang tải dataset...")
ds = load_dataset("uitnlp/vietnamese_students_feedback")
df = pd.DataFrame(ds['train'])

print(f"📊 Dataset gốc: {len(df)} mẫu")
print(f"Cột: {df.columns.tolist()}")
print(f"Phân bố nhãn:\n{df['label'].value_counts()}")

# Từ khóa cho feedback sinh viên
POSITIVE = [
    'tốt', 'hay', 'thích', 'hữu ích', 'bổ ích', 'dễ hiểu', 'rõ ràng', 'chi tiết',
    'tuyệt vời', 'xuất sắc', 'ổn', 'ok', 'hài lòng', 'ưng ý', 'phù hợp',
    'nhiệt tình', 'tận tâm', 'chu đáo', 'giỏi', 'khá', 'đầy đủ', 'cần thiết',
    'thú vị', 'sinh động', 'sáng tạo', 'hiệu quả', 'chất lượng', 'đáng học'
]

NEGATIVE = [
    'tệ', 'kém', 'dở', 'chán', 'nhàm chán', 'khó hiểu', 'mơ hồ', 'thiếu',
    'không tốt', 'ko tốt', 'không hay', 'ko hay', 'thất vọng', 'buồn tẻ',
    'lỗi thời', 'cũ', 'không phù hợp', 'ko phù hợp', 'khó khăn', 'phức tạp',
    'vô ích', 'lãng phí', 'không cần thiết', 'ko cần thiết', 'quá khó', 'quá dễ'
]

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-zA-ZÀ-ỹà-ỹ0-9\s]", " ", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def filter_label(row):
    text = clean_text(row['sentence'])
    current_label = row['label']
    
    pos = sum(1 for w in POSITIVE if w in text)
    neg = sum(1 for w in NEGATIVE if w in text)
    
    if neg > 0 and pos == 0: return 2
    if pos > 0 and neg == 0: return 0
    if pos > neg + 2: return 0
    if neg > pos + 2: return 2
    
    return current_label

# Clean text
df['sentence'] = df['sentence'].apply(clean_text)

# Lọc 3 lần
print("\n🔄 Đang lọc...")
for i in range(3):
    old_labels = df['label'].copy()
    df['label'] = df.apply(filter_label, axis=1)
    changed = (old_labels != df['label']).sum()
    print(f"Lần {i+1}: Đã sửa {changed} label")
    if changed == 0:
        break

# Xuất kết quả
df.to_csv("student_feedback_filtered.csv", index=False)

print(f"\n✅ Kết quả sau lọc:")
print(f"Tích cực (0): {len(df[df['label']==0])} ({len(df[df['label']==0])/len(df)*100:.1f}%)")
print(f"Trung lập (1): {len(df[df['label']==1])} ({len(df[df['label']==1])/len(df)*100:.1f}%)")
print(f"Tiêu cực (2): {len(df[df['label']==2])} ({len(df[df['label']==2])/len(df)*100:.1f}%)")

print(f"\n💾 Đã lưu: student_feedback_filtered.csv")