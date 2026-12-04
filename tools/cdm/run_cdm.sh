#!/usr/bin/env bash
# Chạy CDM (opendatalab/UniMERNet/cdm) trong WSL Debian trên pairs.json do scripts/cdm_score.py export tạo ra.
# Cài một lần (root): apt-get install --no-install-recommends git python3-venv nodejs texlive-latex-recommended
#   texlive-latex-extra texlive-science texlive-fonts-recommended lmodern
# Dùng:  wsl -d Debian -- bash tools/cdm/run_cdm.sh /mnt/d/Work/KLTN/results_cdm/pairs.json [số_tiến_trình]
# Kết quả: <thư mục pairs>/out/<tên pairs>/metrics_res.json
set -euo pipefail
PAIRS=$(realpath "$1"); POOLS=${2:-8}
SRC=~/unimernet; ENV=~/cdmenv
if [ ! -d "$SRC/cdm" ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/opendatalab/UniMERNet.git "$SRC"
  git -C "$SRC" sparse-checkout set cdm
fi
[ -x "$ENV/bin/python" ] || { python3 -m venv "$ENV"; "$ENV/bin/pip" install -q tqdm matplotlib numpy 'scikit-image==0.25.*' \
  opencv-python-headless pillow pymupdf; }
M="$SRC/cdm/modules/latex2bbox_color.py"
# Vá 1: render PDF bằng PyMuPDF thay cho `magick` (ImageMagick của Debian chặn đọc PDF theo policy).
# Vá 2: thêm gói cancel (nhãn và dự đoán dùng \cancel cho phần gạch bỏ khi rút gọn).
# Vá 3: so màu token với sai số ±2 thay vì bằng tuyệt đối. PyMuPDF làm tròn màu lệch 1 so với Ghostscript
#   (RGB 15,30,45 ra 14,30,44), làm mất bbox của hầu hết token. Màu token cách nhau 15 nên ±2 không lẫn.
if ! grep -q "KLTN patch v2" "$M"; then
  git -C "$SRC" checkout -q -- cdm/modules/latex2bbox_color.py
  "$ENV/bin/python" - "$M" <<'PY'
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
n = len(s)
s = s.replace('''    cmd = "magick -density 200 -quality 100 %s %s"%(pdf_filename, png_filename)
    os.system(cmd)''', '''    # KLTN patch v2: PyMuPDF, 200 dpi như lệnh magick gốc
    import pymupdf
    pymupdf.open(pdf_filename)[0].get_pixmap(dpi=200, alpha=False).save(png_filename)''')
s = s.replace("\\usepackage{amssymb}", "\\usepackage{amssymb}\n\\usepackage{cancel}")
old = "        mask = np.all(img == target_rgb, axis=2)"
assert old in s
s = s.replace(old, "        mask = np.all(np.abs(img.astype(np.int16) - target_rgb.astype(np.int16)) <= 2, axis=2)")
assert "KLTN patch v2" in s and len(s) > n
open(p, "w", encoding="utf-8").write(s)
PY
fi
# Vá 4: scikit-image >= 0.23 đổi ransac(random_state=) thành rng= (CDM ghim <=0.20, không có cho Python 3.13).
#   Ghim 0.25: bản 0.26 đổi cách gọi lớp mô hình tự viết, ransac không còn inlier nào và mọi F1 = 0.
E="$SRC/cdm/evaluation.py"
grep -q "random_state=42" "$E" && sed -i 's/random_state=42/rng=42/' "$E"
OUT="$(dirname "$PAIRS")/out"
cd "$SRC/cdm" && "$ENV/bin/python" evaluation.py -i "$PAIRS" -o "$OUT" -p "$POOLS"
