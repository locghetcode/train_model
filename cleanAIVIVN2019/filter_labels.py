import pandas as pd

# Từ khóa mạnh
POSITIVE = [
    # cảm xúc tốt chung
    'tốt', 'tuyệt vời', 'rất tốt', 'xuất sắc', 'đỉnh', 'ok', 'ổn', 'ưng', 'hài lòng', 
    'ưng ý', 'vui', 'thích', 'cực thích', 'cực kỳ thích', 'phê', 'quá đã', 'chất lượng', 
    'đáng tiền', 'đáng mua', 'rất đáng', 'xứng đáng', 'đáng giá',
    
    # mô tả sản phẩm
    'đẹp', 'xinh', 'xịn', 'xịn sò', 'sang', 'dễ thương', 'cute', 'đáng yêu', 'gọn gàng', 
    'tinh tế', 'bền', 'chắc chắn', 'cao cấp', 'êm', 'mượt', 'thơm', 'ngon', 'giòn', 
    'tươi', 'nhiều', 'đầy đủ', 'đúng mô tả', 'đúng hình', 'đúng màu',
    
    # dịch vụ
    'nhanh', 'giao nhanh', 'đóng gói kỹ', 'cẩn thận', 'nhiệt tình', 'chu đáo', 
    'phục vụ tốt', 'shop dễ thương', 'nhiệt tình', 'tư vấn tốt', 'hỗ trợ tốt',
    
    # biểu cảm internet
    'xih', 'xjnh', 'xjn', 'đỉnh kout', '10 điểm', 'siêu ngon', 'quá xịn', 'mlem', 
    'best', 'top', 'okela', 'okie', 'đỉnh cao', 'tuyệt cú mèo', 'tốt cực', 'cực kỳ ổn'
]

NEGATIVE = [
    # chất lượng kém
    'tệ', 'rất tệ', 'kém', 'xấu', 'hỏng', 'giả', 'dỏm', 'rẻ tiền', 'dở', 'lỗi', 
    'bẩn', 'trầy', 'móp', 'mờ', 'thiếu', 'rách', 'vỡ', 'mất màu', 'phai màu',
    
    # trải nghiệm xấu
    'không tốt', 'ko tốt', 'không đáng', 'ko đáng', 'không hài lòng', 'ko hài lòng', 
    'thất vọng', 'chán', 'bực', 'ức chế', 'bực mình', 'khó chịu', 'kinh khủng', 
    'tệ hại', 'rất thất vọng', 'chưa ổn', 'chưa ok', 'hơi tệ', 'không như mong đợi',
    
    # dịch vụ kém
    'giao chậm', 'trễ', 'đóng gói ẩu', 'cẩu thả', 'bán hàng gian', 'không uy tín', 
    'lừa đảo', 'ăn gian', 'nhân viên thô', 'tư vấn tệ', 'bỏ bê', 'thiếu trách nhiệm',
    
    # từ ngữ mạng
    'chán òm', 'vô dụng', 'phế', 'nản', 'fail', 'tụt mood', 'không đáng tiền', 
    'ko đáng tiền', 'chán quá', 'ko ổn', 'vứt đi', 'chất lượng kém', 'xài chán', 
    'xài dở', 'không nên mua', 'mua về hối hận'
]
NEUTRAL = ['bình thường', 'tạm được', 'ok thôi', 'cũng được', 'tạm ổn', 'khá ổn', 'tàm tạm']

def filter_label(row):
    text = str(row['comment']).lower()
    current_label = row['label']
    
    # Đếm từ khóa
    pos = sum(1 for w in POSITIVE if w in text)
    neg = sum(1 for w in NEGATIVE if w in text)
    
    # Quy tắc lọc
    if neg > 0 and pos == 0:
        return 2  # Tiêu cực
    if pos > 0 and neg == 0:
        return 0  # Tích cực
    if pos > neg + 2:
        return 0
    if neg > pos + 2:
        return 2
    
    return current_label  # Giữ nguyên nếu không chắc chắn

# Load file
df = pd.read_csv("train_clean_3labels.csv")

print(f"📊 Trước khi lọc:")
print(f"  Tích cực (0): {len(df[df['label']==0])}")
print(f"  Trung lập (1): {len(df[df['label']==1])}")
print(f"  Tiêu cực (2): {len(df[df['label']==2])}")

# Lọc lại
df['label'] = df.apply(filter_label, axis=1)

# Lưu lại
df.to_csv("train_clean_3labels.csv", index=False)

print(f"\n✅ Sau khi lọc:")
print(f"  Tích cực (0): {len(df[df['label']==0])}")
print(f"  Trung lập (1): {len(df[df['label']==1])}")
print(f"  Tiêu cực (2): {len(df[df['label']==2])}")

# Hiển thị mẫu đã sửa
print("\n🔧 Mẫu đã sửa:")
for i in range(min(5, len(df))):
    print(f"  {df.iloc[i]['comment'][:60]}... → {df.iloc[i]['label']}")
