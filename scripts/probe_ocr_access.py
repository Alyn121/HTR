"""One tiny status diagnostic, logging no credential values or request URLs."""
import json
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
from src.api_router import APIKeyRouter
from src.inference import _post, _read_error

load_dotenv(ROOT / ".env")
router = APIKeyRouter(rpm_limit=1)
slot = router.slots[0]
payload = json.dumps({"contents": [{"parts": [{"text": "Return OK."}]}],
                      "generationConfig": {"maxOutputTokens": 16}}).encode()
try:
    result = _post("gemini-3.1-flash-lite", slot.key, payload, 30)
    report = {"status": 200, "usage": result.get("usageMetadata")}
except urllib.error.HTTPError as exc:
    info = _read_error(exc)
    message = info.message
    for key in router.slots:
        message = message.replace(key.key, "[redacted]")
    report = {"http_status": exc.code, "status": info.status, "message": message[:1000],
              "quota_id": info.quota_id, "retry_delay_s": info.retry_delay}
except OSError as exc:
    report = {"error_type": type(exc).__name__}
print(json.dumps(report, ensure_ascii=True))
