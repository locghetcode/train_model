import pandas as pd

POSITIVE = ['tuyệt vời', 'đẹp', 'tốt', 'ngon', 'thích', 'ok', 'ưng ý', 'hài lòng', 'xinh', 'xih', 'cute', 'đáng tiền']
NEGATIVE = ['kém', 'tệ', 'xấu', 'hỏng', 'lỗi', 'thất vọng', 'chán', 'dỏm', 'giả', 
            'không tốt', 'ko tốt', 'không ưng', 'ko ưng', 'không đẹp', 'ko đẹp']

def filter_label(row):
    text = str(row['comment']).lower()
    pos = sum(1 for w in POSITIVE if w in text)
    neg = sum(1 for w in NEGATIVE if w in text)
    
    if neg > 0 and pos == 0: return 2
    if pos > 0 and neg == 0: return 0
    if pos > neg + 2: return 0
    if neg > pos + 2: return 2
    return row['label']

# Kiểm tra file tồn tại
import os
if not os.path.exists("train_clean_3labels.csv"):
    print("❌ File train_clean_3labels.csv chưa tồn tại!")
    print("⚠️  Chạy lệnh: python relabel_sentiment.py")
    exit()

df = pd.read_csv("train_clean_3labels.csv")

# Lọc 3 lần
for i in range(3):
    old_labels = df['label'].copy()
    df['label'] = df.apply(filter_label, axis=1)
    changed = (old_labels != df['label']).sum()
    print(f"Lần {i+1}: Đã sửa {changed} label")
    if changed == 0:
        break

df.to_csv("train_clean_3labels.csv", index=False)
print(f"\n✅ Kết quả: 0={len(df[df['label']==0])}, 1={len(df[df['label']==1])}, 2={len(df[df['label']==2])}")
