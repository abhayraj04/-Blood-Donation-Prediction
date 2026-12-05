"""Download the DataMites Blood Donation dataset, with a UCI fallback."""
from pathlib import Path
import io
import zipfile
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
DATA_DIR.mkdir(exist_ok=True)
OFFICIAL_URL = "https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1011-BloodDonaPred.zip"
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


try:
    print("Trying official DataMites dataset ZIP...")
    payload = fetch(OFFICIAL_URL)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(DATA_DIR)
    print(f"Extracted official DataMites dataset into: {DATA_DIR}")
except Exception as official_error:
    print(f"Official ZIP download was unavailable: {official_error}")
    print("Trying the public UCI source file as a fallback...")
    payload = fetch(UCI_URL)
    target = DATA_DIR / "transfusion.data"
    target.write_bytes(payload)
    print(f"Downloaded UCI source data to: {target}")
    print("The notebook must verify and document the source columns and target encoding.")
