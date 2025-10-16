import subprocess
import sys

print("🚀 Bắt đầu xử lý...")

# Bước 1: Relabel
print("\n1️⃣ Phân loại lại sentiment...")
subprocess.run([sys.executable, "relabel_sentiment.py"])

# Bước 2: Lọc nhiều lần
print("\n2️⃣ Lọc lại nhiều lần...")
subprocess.run([sys.executable, "filter_multiple.py"])

print("\n✅ Hoàn thành tất cả!")
