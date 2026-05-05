"""
Step 8.4 (final): Generate QR code pointing to the deployed Netlify site.
"""
import qrcode
from pathlib import Path

# Strip trailing slashes from URL
URL = "https://starlit-bublanina-2e9889.netlify.app".rstrip("/")

OUT_DIR = Path("smoke_test/website")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Standard web-display QR (smaller, faster scan)
qr_web = qrcode.QRCode(
    version=None,
    error_correction=qrcode.constants.ERROR_CORRECT_M,
    box_size=12,
    border=4,
)
qr_web.add_data(URL)
qr_web.make(fit=True)
qr_web.make_image(fill_color="black", back_color="white").save(OUT_DIR / "qr_code.png")

# Large/poster QR (higher error correction, scannable from distance)
qr_large = qrcode.QRCode(
    version=None,
    error_correction=qrcode.constants.ERROR_CORRECT_H,
    box_size=20,
    border=4,
)
qr_large.add_data(URL)
qr_large.make(fit=True)
qr_large.make_image(fill_color="black", back_color="white").save(OUT_DIR / "qr_code_large.png")

# Save URL reference file
with open(OUT_DIR / "deployment_url.txt", "w") as f:
    f.write(URL + "\n")

print("=" * 60)
print("QR CODE GENERATED")
print("=" * 60)
print(f"  URL:               {URL}")
print(f"  QR (web display):  {OUT_DIR}/qr_code.png")
print(f"  QR (poster size):  {OUT_DIR}/qr_code_large.png")
print(f"  URL reference:     {OUT_DIR}/deployment_url.txt")
print()
print("Verify by:")
print("  1. View qr_code.png on screen")
print("  2. Point your phone camera at it")
print(f"  3. Phone should offer to open {URL}")
