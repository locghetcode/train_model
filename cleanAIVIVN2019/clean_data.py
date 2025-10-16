import pandas as pd
import re

# ==========================
# 1️⃣ Load dữ liệu
# ==========================
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# ==========================
# 2️⃣ Hàm xử lý văn bản
# ==========================
def clean_text(text):
    text = str(text).lower()  # chuyển về chữ thường
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)   # xóa link
    text = re.sub(r"[^a-zA-ZÀ-ỹà-ỹ0-9\s]", " ", text)    # xóa ký tự đặc biệt
    text = re.sub(r"\d+", "", text)                       # xóa số
    text = re.sub(r"\s+", " ", text).strip()              # xóa khoảng trắng thừa
    return text

# ==========================
# 3️⃣ Danh sách stopword tiếng Việt cơ bản
# ==========================
stopwords = set([
    "là", "và", "của", "có", "những", "được", "trong", "thì", "với", 
    "cho", "một", "này", "đã", "cũng", "rất", "khi", "đến", "vì", "ở"
])

def remove_stopwords(text):
    words = text.split()
    return " ".join([w for w in words if w not in stopwords])

# ==========================
# 4️⃣ Làm sạch dữ liệu
# ==========================
print("🧹 Đang làm sạch dữ liệu...")

train["comment"] = train["comment"].apply(clean_text).apply(remove_stopwords)
test["comment"] = test["comment"].apply(clean_text).apply(remove_stopwords)

# Xóa dòng trùng và dòng trống
before_rows = len(train)
train.drop_duplicates(subset=["comment"], inplace=True)
train.dropna(subset=["comment", "label"], inplace=True)
after_rows = len(train)

# ==========================
# 5️⃣ Chuẩn hóa nhãn
# ==========================
# Ánh xạ nhãn: 1 cũ (tích cực) → 0 mới, 0 cũ (tiêu cực) → 2 mới
train["label"] = train["label"].astype(int)
train["label"] = train["label"].map({1: 0, 0: 2})
train = train[train["label"].isin([0, 2])]

# ==========================
# 6️⃣ Xuất file
# ==========================
train[["comment", "label"]].to_csv("train_clean.csv", index=False)
test[["comment"]].to_csv("test_clean.csv", index=False)

print(f"✅ Dữ liệu đã được clean và lưu thành công!")
print(f"🧾 Số dòng trước khi clean: {before_rows}")
print(f"📉 Số dòng sau khi clean:   {after_rows}")
print("\n📊 Xem thử 5 dòng đầu sau khi xử lý:")
print(train.head())
