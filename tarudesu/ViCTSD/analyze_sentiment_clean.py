import pandas as pd
from transformers import pipeline

# Load model
pipe = pipeline("text-classification", model="5CD-AI/Vietnamese-Sentiment-visobert")

def generate_title(comment):
    """Tạo title từ comment dựa trên keywords"""
    comment = str(comment).lower()
    
    keywords = {
        'giao thông': ['xe', 'đạp xe', 'lái xe', 'bằng lái', 'tài xế', 'đường', 'chạy'],
        'thể thao': ['bóng đá', 'tennis', 'arsenal', 'real', 'messi', 'ronaldo', 'cup', 'ghi bàn'],
        'y tế': ['bác sĩ', 'covid', 'vaccine', 'bệnh', 'sức khỏe', 'điều trị'],
        'giáo dục': ['học', 'trường', 'giáo viên', 'học sinh', 'cấp học', 'chương trình'],
        'ẩm thực': ['ăn', 'ngon', 'món', 'nấu', 'thực phẩm', 'bánh', 'gà'],
        'công nghệ': ['máy tính', 'chip', 'google', 'intel', 'công nghệ', 'lượng tử'],
        'kinh tế': ['tiền', 'mua', 'bán', 'giá', 'đầu tư', 'vàng', 'đất'],
        'xã hội': ['người', 'gia đình', 'con', 'bố mẹ', 'xã hội', 'pháp luật'],
        'giải trí': ['phim', 'nhạc', 'ca sĩ', 'diễn viên', 'show']
    }
    
    for category, words in keywords.items():
        if any(word in comment for word in words):
            return category
    
    return 'tin tức'

def analyze_with_title(row):
    title = str(row['title'])
    comment = str(row['comment'])
    
    # Kết hợp title và comment
    text = f"{title} {comment}"
    
    result = pipe(text)
    sentiment = {'POSITIVE': 0, 'NEUTRAL': 1, 'NEGATIVE': 2}[result[0]['label']]
    
    return sentiment

# Load file
df = pd.read_csv("ViCTSD_train.csv")

# Chỉ lấy các cột cần thiết
df = df[['Title', 'Comment']].copy()
df.columns = ['title', 'comment']

# Phân tích sentiment
df['sentiment'] = df.apply(analyze_with_title, axis=1)

# Lưu file mới
df.to_csv("ViCTSD_train_visobert.csv", index=False)

print(f"✅ Đã phân tích sentiment!")
print(f"  Tích cực (0): {len(df[df['sentiment']==0])} ({len(df[df['sentiment']==0])/len(df)*100:.1f}%)")
print(f"  Trung lập (1): {len(df[df['sentiment']==1])} ({len(df[df['sentiment']==1])/len(df)*100:.1f}%)")
print(f"  Tiêu cực (2): {len(df[df['sentiment']==2])} ({len(df[df['sentiment']==2])/len(df)*100:.1f}%)")

# Hiển thị mẫu
print("\n📊 Mẫu kết quả:")
for i in range(min(5, len(df))):
    print(f"Title: {df.iloc[i]['title']}")
    print(f"Comment: {df.iloc[i]['comment'][:50]}...")
    print(f"Sentiment: {df.iloc[i]['sentiment']}")
    print("-" * 50)
