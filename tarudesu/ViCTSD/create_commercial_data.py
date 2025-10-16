import pandas as pd

# Tạo dữ liệu thương mại mẫu
commercial_data = [
    # Tích cực (0)
    ("Sản phẩm rất tốt, tôi rất hài lòng", 0),
    ("Chất lượng tuyệt vời, đáng tiền", 0),
    ("Shop phục vụ tốt, giao hàng nhanh", 0),
    ("Đóng gói cẩn thận, sản phẩm đẹp", 0),
    ("Rất ưng ý, sẽ mua lại", 0),
    ("Giá cả hợp lý, chất lượng ok", 0),
    ("Đúng như mô tả, hài lòng", 0),
    ("Giao hàng nhanh, đóng gói đẹp", 0),
    ("Sản phẩm chất lượng cao", 0),
    ("Dịch vụ tuyệt vời", 0),
    
    # Trung lập (1)
    ("Bình thường thôi, không có gì đặc biệt", 1),
    ("Sản phẩm tạm được", 1),
    ("Giá cả bình thường", 1),
    ("Chất lượng ổn", 1),
    ("Không tệ nhưng cũng không xuất sắc", 1),
    ("Tạm ổn", 1),
    ("Bình thường", 1),
    ("Không có gì nổi bật", 1),
    ("Tạm được", 1),
    ("Ổn", 1),
    
    # Tiêu cực (2)
    ("Chất lượng kém, không đáng tiền", 2),
    ("Sản phẩm tệ, không giống hình", 2),
    ("Giao hàng chậm, thái độ kém", 2),
    ("Đóng gói tệ, hàng bị hỏng", 2),
    ("Không ưng, sẽ không mua nữa", 2),
    ("Quá đắt so với chất lượng", 2),
    ("Khác xa mô tả", 2),
    ("Dịch vụ tệ", 2),
    ("Hàng kém chất lượng", 2),
    ("Thất vọng", 2)
]

# Tạo DataFrame
df = pd.DataFrame(commercial_data, columns=['comment', 'label'])

# Lưu file
df.to_csv("commercial_sentiment_data.csv", index=False)

print(f"✅ Đã tạo {len(df)} mẫu dữ liệu thương mại")
print(f"Tích cực: {len(df[df['label']==0])}")
print(f"Trung lập: {len(df[df['label']==1])}")
print(f"Tiêu cực: {len(df[df['label']==2])}")