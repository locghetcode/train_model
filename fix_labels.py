import pandas as pd  # type: ignore

# Đọc file
df = pd.read_csv("cleanAIVIVN2019/train_clean_3labels.csv")

# Kiểm tra phân bố label hiện tại
print("Phân bố label hiện tại:")
print(df['label'].value_counts().sort_index())

# Mapping: 0=tích cực, 1=trung lập, 2=tiêu cực
# Nếu label sai, cần đảo ngược: 0->2, 2->0, 1 giữ nguyên
df['label'] = df['label'].map({0: 2, 1: 1, 2: 0})

# Kiểm tra sau khi sửa
print("\nPhân bố label sau khi sửa:")
print(df['label'].value_counts().sort_index())

# Lưu file
df.to_csv("cleanAIVIVN2019/train_clean_3labels_fixed.csv", index=False)
print("\n✅ Đã lưu file: train_clean_3labels_fixed.csv")
