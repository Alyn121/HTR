import os
import sys
import json
import re
import numpy as np
import pandas as pd
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

sys.stdout.reconfigure(encoding='utf-8')

IMAGES_DIR = "data/_output_/Viet-OCR-images/train"
LABELS_DIR = "data/_output_/Viet-OCR-labels/train"
METADATA_FILE = "data/train_metadata.csv"
OUTPUT_JSON = "data/curated_3000_clean.json"
OUTPUT_TXT = "data/curated_3000_sample_ids.txt"

# Ký tự tiếng Việt có dấu
VIETNAMESE_ACCENTS = set("àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
                         "ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ")

# Từ khóa toán học / khoa học
MATH_PATTERNS = [
    r"\\frac", r"\\sqrt", r"\\lim", r"\\sum", r"\\int",
    r"\blim\b", r"\blog\b", r"\bln\b", r"\bsin\b", r"\bcos\b", r"\btan\b", r"\bcot\b",
    r"\bDelta\b", r"\bdelta\b", r"\balpha\b", r"\bbeta\b", r"\bgamma\b", r"\btheta\b", r"\bomega\b",
    r"->", r"=>", r"-->", r"\bcm\b", r"\bkg\b", r"\bm/s\b", r"\bkm/h\b",
    r"\bV/m\b", r"\bOhm\b", r"\bHz\b", r"\bcal\b"
]
MATH_REGEX = re.compile("|".join(MATH_PATTERNS), re.IGNORECASE)

# Từ khóa rác / sơ đồ / báo tường không đầy đủ
SUSPICIOUS_PATTERNS = [
    r"mindmap", r"sơ đồ", r"bảng so sánh", r"cột 1", r"cột 2",
    r"chuyện đò", r"tri kỉ", r"báo tường", r"tri ân thầy cô", r"quốc tế thứ"
]
SUSPICIOUS_REGEX = re.compile("|".join(SUSPICIOUS_PATTERNS), re.IGNORECASE)

def filter_text_quality(text: str) -> tuple[bool, str, dict]:
    """Kiểm tra chất lượng văn bản Ground Truth."""
    if not text or len(text.strip()) == 0:
        return False, "empty_text", {}
    
    clean_text = text.strip()
    
    # 1. Kiểm tra độ dài tổng thể
    if len(clean_text) < 150 or len(clean_text) > 800:
        return False, "bad_length", {}
        
    lines = [l.strip() for l in clean_text.splitlines() if l.strip()]
    if len(lines) < 6 or len(lines) > 30:
        return False, "bad_num_lines", {}
        
    # 2. Kiểm tra độ thuần tiếng Việt (số lượng ký tự có dấu)
    viet_count = sum(1 for c in clean_text if c in VIETNAMESE_ACCENTS)
    if viet_count < 25:
        return False, "low_viet_count", {}
        
    letters = [c for c in clean_text if c.isalpha()]
    if len(letters) == 0:
        return False, "no_letters", {}
    viet_letter_ratio = viet_count / len(letters)
    if viet_letter_ratio < 0.12:  # ít nhất 12% chữ cái phải có dấu tiếng Việt
        return False, "low_viet_ratio", {}

    # 3. Loại bỏ công thức toán học
    if MATH_REGEX.search(clean_text):
        return False, "math_detected", {}
        
    digits_count = sum(1 for c in clean_text if c.isdigit())
    if digits_count / len(clean_text) > 0.03:  # Nhiều hơn 3% là chữ số -> loại
        return False, "high_digit_ratio", {}
        
    math_symbols = set("+=<>±×÷√∫∑∏≠≤≥≈~^{}[]|\\")
    math_sym_count = sum(1 for c in clean_text if c in math_symbols)
    if math_sym_count > 2:
        return False, "math_symbols", {}

    # 4. Loại bỏ các từ khóa sơ đồ / báo tường
    if SUSPICIOUS_REGEX.search(clean_text):
        return False, "suspicious_keywords", {}

    # 5. Loại bỏ nhãn rách mép / từ rời rạc
    words = clean_text.split()
    if len(words) < 25:
        return False, "too_few_words", {}
        
    single_char_words = [w for w in words if len(w) == 1 and w.lower() not in {'y', 'ở', 'à', 'ê', 'ô'}]
    if len(single_char_words) / len(words) > 0.08:  # hơn 8% từ là 1 chữ cái -> nhãn rách mép
        return False, "broken_words_ratio", {}

    # 6. Kiểm tra độ dài trung bình dòng
    avg_line_len = len(clean_text) / len(lines)
    if avg_line_len < 15 or avg_line_len > 60:
        return False, "bad_avg_line_len", {}

    info = {
        'viet_count': viet_count,
        'viet_ratio': round(viet_letter_ratio, 3),
        'num_lines': len(lines),
        'text_length': len(clean_text),
        'first_line': lines[0][:50]
    }
    return True, "ok", info


def inspect_single_sample(args):
    """Kiểm tra 1 sample bao gồm cả Text và Image Metrics bằng Pillow + NumPy."""
    sample_id, content_type = args
    txt_path = os.path.join(LABELS_DIR, f"{sample_id}.txt")
    img_path = os.path.join(IMAGES_DIR, f"{sample_id}.jpg")
    
    if not os.path.exists(txt_path) or not os.path.exists(img_path):
        return None
        
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except Exception:
        return None
        
    ok_text, reason, text_info = filter_text_quality(text)
    if not ok_text:
        return None
        
    # Đọc ảnh bằng Pillow
    try:
        with Image.open(img_path) as im:
            w, h = im.size
            if w < 400 or h < 400:
                return None
            img_gray = im.convert('L')
            arr = np.asarray(img_gray, dtype=np.float32)
            
        # 1. Sharpness: Laplacian variance
        laplacian = (arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:] - 4.0 * arr[1:-1, 1:-1])
        lap_var = float(laplacian.var())
        if lap_var < 500.0:  # Không lấy ảnh mờ
            return None
            
        # 2. Contrast: std
        contrast = float(arr.std())
        if contrast < 28.0:  # Tương phản tốt
            return None
            
        # 3. Brightness: mean
        brightness = float(arr.mean())
        if brightness < 90.0 or brightness > 220.0:
            return None
            
        # Tính điểm chất lượng tổng hợp (Composite Quality Score)
        score = (min(lap_var, 6000.0) / 6000.0) * 0.40 + (min(contrast, 60.0) / 60.0) * 0.35 + text_info['viet_ratio'] * 0.25
        
        return {
            'sample_id': str(sample_id),
            'content_type': content_type,
            'text_length': text_info['text_length'],
            'num_lines': text_info['num_lines'],
            'sharpness': round(lap_var, 1),
            'contrast': round(contrast, 2),
            'brightness': round(brightness, 1),
            'width': int(w),
            'height': int(h),
            'quality_score': round(score, 4),
            'first_line': text_info['first_line']
        }
    except Exception:
        return None


def main():
    print("=== BẮT ĐẦU CHỌN LỌC 3,000 ẢNH VĂN BẢN CHỮ VIẾT TAY SẠCH ===")
    
    # 1. Đọc metadata và lọc sơ bộ
    df = pd.read_csv(METADATA_FILE)
    print(f"Tổng số mẫu trong {METADATA_FILE}: {len(df)}")
    
    mask = (
        df['content_type'].isin(['thơ_văn_vần', 'bài_văn', 'luyện_chữ']) &
        (df['text_length'] >= 150) & (df['text_length'] <= 800) &
        (df['num_lines'] >= 6) & (df['num_lines'] <= 30) &
        (df['avg_line_len'] >= 15) & (df['avg_line_len'] <= 55) &
        (df['has_image'] == True)
    )
    candidates = df[mask][['sample_id', 'content_type']].values.tolist()
    print(f"Số lượng ứng viên tiềm năng sau tầng lọc metadata sơ bộ: {len(candidates)}")
    
    # 2. Xử lý đa tiến trình
    num_workers = min(12, os.cpu_count() or 4)
    print(f"Bắt đầu kiểm định chất lượng nội dung và ảnh (Sử dụng {num_workers} processes)...")
    
    valid_samples = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(inspect_single_sample, item) for item in candidates]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Đang sàng lọc"):
            res = f.result()
            if res is not None:
                valid_samples.append(res)
                
    print(f"\n=> Đã tìm được {len(valid_samples)} mẫu đạt 100% tiêu chuẩn chất lượng khắt khe!")
    
    if len(valid_samples) < 3000:
        print(f"CẢNH BÁO: Chỉ có {len(valid_samples)} mẫu, lấy toàn bộ {len(valid_samples)} mẫu.")
        selected = valid_samples
    else:
        # Sắp xếp theo quality_score giảm dần và lấy đúng 3,000 mẫu xuất sắc nhất
        valid_samples.sort(key=lambda x: x['quality_score'], reverse=True)
        selected = valid_samples[:3000]
        print(f"=> Đã chọn ra đúng {len(selected)} mẫu có Quality Score cao nhất!")

    # 3. Lưu file kết quả
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu danh sách chi tiết: {OUTPUT_JSON}")
    
    with open(OUTPUT_TXT, 'w', encoding='utf-8') as f:
        for s in selected:
            f.write(f"{s['sample_id']}\n")
    print(f"Đã lưu danh sách ID: {OUTPUT_TXT}")
    
    # Thống kê tập 3,000 mẫu đã chọn
    df_sel = pd.DataFrame(selected)
    print("\n" + "="*50)
    print("THỐNG KÊ TẬP 3,000 MẪU ĐƯỢC CHỌN:")
    print(f"- Thể loại: {df_sel['content_type'].value_counts().to_dict()}")
    print(f"- Sharpness (Độ nét):   Min={df_sel['sharpness'].min():.1f}, Mean={df_sel['sharpness'].mean():.1f}, Max={df_sel['sharpness'].max():.1f}")
    print(f"- Contrast (Tương phản): Min={df_sel['contrast'].min():.1f}, Mean={df_sel['contrast'].mean():.1f}, Max={df_sel['contrast'].max():.1f}")
    print(f"- Brightness (Độ sáng): Min={df_sel['brightness'].min():.1f}, Mean={df_sel['brightness'].mean():.1f}, Max={df_sel['brightness'].max():.1f}")
    print(f"- Text Length (Độ dài): Min={df_sel['text_length'].min()}, Mean={df_sel['text_length'].mean():.1f}, Max={df_sel['text_length'].max()}")
    print(f"- Num Lines (Số dòng):  Min={df_sel['num_lines'].min()}, Mean={df_sel['num_lines'].mean():.1f}, Max={df_sel['num_lines'].max()}")
    print("="*50)

if __name__ == '__main__':
    main()
