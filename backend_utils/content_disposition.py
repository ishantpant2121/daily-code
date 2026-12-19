from urllib.parse import quote
from .safe_filename import safe_filename
def attachment(name):
    return "attachment; filename*=UTF-8''"+quote(safe_filename(name),safe="")
