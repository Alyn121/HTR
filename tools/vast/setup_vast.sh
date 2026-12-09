#!/usr/bin/env bash
# Chuẩn bị máy vast.ai để chạy các notebook tools/colab/*.ipynb KHÔNG phải sửa:
#   - module google.colab giả: drive.mount() chỉ tạo thư mục, userdata.get() đọc biến môi trường hoặc ~/.secrets/<KEY>
#   - /content/drive/MyDrive/KLTN = bản sao thư mục KLTN trên Drive (rclone kéo về), đẩy ngược lên Drive mỗi 10 phút
# Chạy lại bao nhiêu lần cũng được.  bash setup_vast.sh            (cài + kéo Drive + bật đồng bộ)
#                                    PULL="code data" bash setup_vast.sh   (chỉ kéo các thư mục con này)
set -euo pipefail
REMOTE=${REMOTE:-gdrive}                       # remote rclone, gốc = thư mục KLTN (root_folder_id)
FOLDER_ID=${FOLDER_ID:-$(cat ~/.secrets/KLTN_FOLDER_ID 2>/dev/null || true)}   # ID thư mục KLTN trên Drive (không ghi cứng vào repo)
[ -n "$FOLDER_ID" ] || { echo "[vast] thiếu FOLDER_ID: FOLDER_ID=<id> bash $0  (hoặc echo <id> > ~/.secrets/KLTN_FOLDER_ID)"; exit 1; }
PULL=${PULL:-"code data models ft_lora ocr_bench"}    # thư mục con của KLTN cần kéo về trước khi chạy
SYNC_MIN=${SYNC_MIN:-10}
LOCAL=/content/drive/MyDrive/KLTN
PY=${PY:-$( [ -x /venv/main/bin/python ] && echo /venv/main/bin/python || command -v python3 )}
mkdir -p "$LOCAL" /content ~/.secrets

# 1. google.colab giả, cài vào đúng python của Jupyter
SP=$("$PY" -c "import site; print(site.getsitepackages()[0])")
mkdir -p "$SP/google/colab"
: > "$SP/google/colab/__init__.py"
cat > "$SP/google/colab/drive.py" <<'EOF'
import os
def mount(mountpoint="/content/drive", force_remount=False, **kw):
    os.makedirs(os.path.join(mountpoint, "MyDrive"), exist_ok=True)
    print(f"[vast] Drive giả tại {mountpoint}/MyDrive, rclone đồng bộ nền")
def flush_and_unmount(**kw):
    pass
EOF
cat > "$SP/google/colab/userdata.py" <<'EOF'
import os
class SecretNotFoundError(KeyError):
    pass
def get(key):
    v = os.environ.get(key)
    p = os.path.expanduser(f"~/.secrets/{key}")
    if v is None and os.path.isfile(p):
        v = open(p).read().strip()
    if v is None:
        raise SecretNotFoundError(f"thiếu {key}: echo GIÁ_TRỊ > ~/.secrets/{key}")
    return v
EOF
cat > "$SP/google/colab/auth.py" <<'EOF'
def authenticate_user(*a, **kw):
    pass
EOF
[ -f ~/.secrets/KLTN_FOLDER_ID ] || echo "$FOLDER_ID" > ~/.secrets/KLTN_FOLDER_ID
"$PY" -c "from google.colab import drive, userdata, auth; drive.mount('/content/drive'); print('[vast] google.colab giả OK')"
[ -s ~/.secrets/HF_TOKEN ] || [ -n "${HF_TOKEN:-}" ] || echo "[vast] CHƯA có HF_TOKEN: echo hf_xxx > ~/.secrets/HF_TOKEN (Gemma cần)"

# 2. rclone
command -v rclone >/dev/null || curl -fsSL https://rclone.org/install.sh | bash >/dev/null
if ! rclone lsd "$REMOTE:" >/dev/null 2>&1; then
  cat <<EOF
[vast] Chưa có remote rclone '$REMOTE'. Trên máy Windows: rclone authorize "drive"  (đăng nhập Google, copy đoạn {...}),
       rồi trong terminal Jupyter của máy này:
       rclone config create $REMOTE drive scope=drive root_folder_id=$FOLDER_ID token='DÁN_ĐOẠN_{...}_VÀO_ĐÂY'
       xong chạy lại: bash $0
EOF
  exit 0
fi

# 3. Kéo Drive về
for d in $PULL; do
  echo "[vast] kéo $d"; rclone copy "$REMOTE:$d" "$LOCAL/$d" --transfers 8 --checkers 16 --fast-list
done

# 4. Đồng bộ ngược lên Drive mỗi SYNC_MIN phút (chỉ thêm/cập nhật, không xóa gì trên Drive; bỏ code/ và data/ vì kéo về)
PID=/content/.vast_sync.pid
if ! { [ -f $PID ] && kill -0 "$(cat $PID)" 2>/dev/null; }; then
  nohup bash -c "while true; do sleep $((SYNC_MIN*60)); rclone copy '$LOCAL' '$REMOTE:' --exclude 'code/**' --exclude 'data/**' \
    --update --transfers 8 --fast-list >> /content/vast_sync.log 2>&1 && date '+%F %T ok' >> /content/vast_sync.log; done" \
    >/dev/null 2>&1 & echo $! > $PID
fi
echo "[vast] xong. Đồng bộ lên Drive mỗi ${SYNC_MIN} phút (log /content/vast_sync.log). Trước khi Destroy: rclone copy '$LOCAL' '$REMOTE:' --exclude 'code/**' --exclude 'data/**' --update"
