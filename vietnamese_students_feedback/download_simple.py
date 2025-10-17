import requests
import pandas as pd
import time

def download_full_dataset():
    print("Dang tai toan bo dataset...")
    
    all_data = []
    offset = 0
    limit = 100
    
    while True:
        url = f"https://datasets-server.huggingface.co/rows?dataset=uitnlp/vietnamese_students_feedback&config=default&split=train&offset={offset}&length={limit}"
        
        try:
            response = requests.get(url)
            if response.status_code == 200:
                data = response.json()
                rows = data['rows']
                
                if not rows:
                    break
                
                for row in rows:
                    all_data.append(row['row'])
                
                print(f"Da tai {len(all_data)} mau...")
                offset += limit
                time.sleep(0.1)
                
            else:
                print(f"Loi API: {response.status_code}")
                break
                
        except Exception as e:
            print(f"Loi: {e}")
            break
    
    if all_data:
        df = pd.DataFrame(all_data)
        df.to_csv("vietnamese_students_feedback_full.csv", index=False)
        
        print(f"\nHoan thanh! Da tai {len(df)} mau")
        print(f"Cot: {df.columns.tolist()}")
        if 'label' in df.columns:
            print(f"Phan bo nhan:\n{df['label'].value_counts()}")
        
        return True
    
    return False

if __name__ == "__main__":
    if download_full_dataset():
        print("\nFile da luu: vietnamese_students_feedback_full.csv")
    else:
        print("\nKhong the tai dataset")