import pandas as pd
from transformers import pipeline

# Load dataset đã tải
print("Loading dataset...")
df = pd.read_csv("vietnamese_students_feedback_full.csv")

print(f"Dataset goc: {len(df)} mau")
print(f"Cot: {df.columns.tolist()}")
print(f"Phan bo nhan goc:\n{df['sentiment'].value_counts()}")

# Load model ViSoBERT
print("Loading ViSoBERT model...")
pipe = pipeline("text-classification", model="5CD-AI/Vietnamese-Sentiment-visobert")

def analyze_sentiment(text):
    text = str(text)
    
    # Cat ngan text neu qua dai
    words = text.split()
    if len(words) > 200:
        text = ' '.join(words[:200])
    
    result = pipe(text)
    label = result[0]['label']
    
    # Map label: POSITIVE->0, NEUTRAL->1, NEGATIVE->2
    label_map = {
        'POSITIVE': 0, 'POS': 0,
        'NEUTRAL': 1, 'NEU': 1, 
        'NEGATIVE': 2, 'NEG': 2
    }
    
    return label_map.get(label, 1)

# Phan tich sentiment
print("Analyzing sentiment...")
df['new_label'] = df['sentence'].apply(analyze_sentiment)

# So sanh voi label goc
print(f"\nSo sanh label:")
print(f"Label goc - Tich cuc (0): {len(df[df['sentiment']==0])}")
print(f"Label moi  - Tich cuc (0): {len(df[df['new_label']==0])}")
print(f"Label goc - Trung lap (1): {len(df[df['sentiment']==1])}")
print(f"Label moi  - Trung lap (1): {len(df[df['new_label']==1])}")
print(f"Label goc - Tieu cuc (2): {len(df[df['sentiment']==2])}")
print(f"Label moi  - Tieu cuc (2): {len(df[df['new_label']==2])}")

# Thay the label
df['sentiment'] = df['new_label']
df = df.drop('new_label', axis=1)

# Luu file
df.to_csv("student_feedback_visobert_filtered.csv", index=False)

print(f"\nKet qua cuoi:")
print(f"Tich cuc (0): {len(df[df['sentiment']==0])} ({len(df[df['sentiment']==0])/len(df)*100:.1f}%)")
print(f"Trung lap (1): {len(df[df['sentiment']==1])} ({len(df[df['sentiment']==1])/len(df)*100:.1f}%)")
print(f"Tieu cuc (2): {len(df[df['sentiment']==2])} ({len(df[df['sentiment']==2])/len(df)*100:.1f}%)")

print(f"\nDa luu: student_feedback_visobert_filtered.csv")

# Hien thi mau
print("\nMau ket qua:")
for i in range(min(5, len(df))):
    labels = {0: 'Tich cuc', 1: 'Trung lap', 2: 'Tieu cuc'}
    print(f"Text: {df.iloc[i]['sentence'][:60]}...")
    print(f"Label: {labels[df.iloc[i]['sentiment']]}")
    print("-" * 50)