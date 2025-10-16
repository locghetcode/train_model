import pandas as pd
from transformers import pipeline

# Load model
pipe = pipeline("text-classification", model="5CD-AI/Vietnamese-Sentiment-visobert")

def analyze_sentiment(title, comment):
    # Kết hợp title và comment
    text = f"{str(title)} {str(comment)}"
    
    # Cắt ngắn text nếu quá dài (giới hạn khoảng 200 từ)
    words = text.split()
    if len(words) > 200:
        text = ' '.join(words[:200])
    
    result = pipe(text)
    label = result[0]['label']
    
    # Xử lý các loại label khác nhau
    label_map = {
        'POSITIVE': 0, 'POS': 0,
        'NEUTRAL': 1, 'NEU': 1,
        'NEGATIVE': 2, 'NEG': 2
    }
    
    sentiment = label_map.get(label, 1)  # Mặc định là neutral nếu không tìm thấy
    return sentiment

def process_file(input_file, output_file):
    print(f"Processing {input_file}...")
    
    # Load file
    df = pd.read_csv(input_file)
    
    # Chi lay cac cot can thiet
    df = df[['Title', 'Comment']].copy()
    df.columns = ['title', 'comment']
    
    # Phan tich sentiment
    df['sentiment'] = df.apply(lambda row: analyze_sentiment(row['title'], row['comment']), axis=1)
    
    # Luu file
    df.to_csv(output_file, index=False)
    
    # Thong ke
    print(f"Completed {input_file}!")
    print(f"  Positive (0): {len(df[df['sentiment']==0])} ({len(df[df['sentiment']==0])/len(df)*100:.1f}%)")
    print(f"  Neutral (1): {len(df[df['sentiment']==1])} ({len(df[df['sentiment']==1])/len(df)*100:.1f}%)")
    print(f"  Negative (2): {len(df[df['sentiment']==2])} ({len(df[df['sentiment']==2])/len(df)*100:.1f}%)")
    print("-" * 50)

# Xử lý tất cả các file
files = [
    ("ViCTSD_train.csv", "ViCTSD_train_visobert.csv"),
    ("ViCTSD_valid.csv", "ViCTSD_valid_visobert.csv")
]

for input_file, output_file in files:
    try:
        process_file(input_file, output_file)
    except Exception as e:
        print(f"Error processing {input_file}: {e}")

print("All files completed!")