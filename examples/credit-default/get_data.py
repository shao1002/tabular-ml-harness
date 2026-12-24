"""下載範例資料（約 2.9 MB）到 examples/credit-default/data/，並把欄名換成看得懂的。
來源：UCI Machine Learning Repository, Default of Credit Card Clients（I-Cheng Yeh, 2009），DOI 10.24432/C55S3H，CC BY 4.0。"""
import csv
import io
import urllib.request
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/350/data.csv"
MONTHS = ("sep", "aug", "jul", "jun", "may", "apr")
NAMES = ["client_id", "credit_limit", "sex", "education", "marriage", "age", *(f"repay_status_{m}" for m in MONTHS), *(f"bill_{m}" for m in MONTHS),
         *(f"paid_{m}" for m in MONTHS), "default_next_month"]

out = Path(__file__).parent / "data/credit.csv"
out.parent.mkdir(exist_ok=True)
with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "python-urllib"}), timeout=60) as r:
    rows = list(csv.reader(io.StringIO(r.read().decode("utf-8-sig"))))
if len(rows) != 30001 or len(rows[0]) != len(NAMES) or rows[0][-1] != "Y":
    raise SystemExit(f"下載的檔案和預期不同（{len(rows)} 列、{len(rows[0])} 欄），來源可能改版了")
with open(out, "w", encoding="utf-8", newline="") as f:
    csv.writer(f).writerows([NAMES, *rows[1:]])
print(f"已存到 {out}，{len(rows) - 1:,} 列")
