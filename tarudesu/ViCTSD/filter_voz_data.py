import pandas as pd

# Đọc file
df = pd.read_csv("sentiment_analysis_voz_incremental_output.csv")

# Xóa dòng trống và dữ liệu lỗi
df = df.dropna(subset=['text', 'label'])
df = df[df['text'].str.strip() != '']
df = df[df['text'] != ';']

# Lọc chỉ giữ nhãn 0, 1, 2
df = df[df['label'].isin([0, 1, 2])]

# Đổi tên cột
df.columns = ['comment', 'label']

# Xuất file đã lọc
df.to_csv("voz_data_clean.csv", index=False)

print(f"✅ Đã lọc xong!")
print(f"Tổng số dòng: {len(df)}")
print(f"Tích cực (0): {len(df[df['label']==0])}")
print(f"Trung lập (1): {len(df[df['label']==1])}")
print(f"Tiêu cực (2): {len(df[df['label']==2])}")