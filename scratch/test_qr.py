import qrcode
import os

def test_qr():
    try:
        qr = qrcode.QRCode(version=1, box_size=10, border=5)
        qr.add_data("http://localhost:5000")
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        os.makedirs("static/assets", exist_ok=True)
        img.save("static/assets/test_qr.png")
        print("Success")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_qr()
