import hmac
import hashlib
import numpy as np


def generate_hmac_bits(metadata: str, secret_key: str) -> tuple[str, np.ndarray]:
    """
    Menghasilkan digest HMAC-SHA256 dalam bentuk hex string dan array 256 bit (0 dan 1).
    """
    key_bytes = secret_key.encode("utf-8")
    msg_bytes = metadata.encode("utf-8")

    # Hitung HMAC-SHA256 (32 byte = 256 bit)
    digest_bytes = hmac.new(key_bytes, msg_bytes, hashlib.sha256).digest()
    hex_digest = digest_bytes.hex()

    # Konversi setiap byte menjadi 8 bit biner -> total 256 elemen array [0, 1, ...]
    bit_list = [int(bit) for byte in digest_bytes for bit in f"{byte:08b}"]
    return hex_digest, np.array(bit_list, dtype=np.uint8)


def bits_to_hex(bits: np.ndarray) -> str:
    """
    Mengonversi kembali array 256 bit hasil ekstraksi menjadi string heksadesimal.
    """
    bit_str = "".join(str(int(b)) for b in bits[:256])
    byte_arr = bytes(int(bit_str[i : i + 8], 2) for i in range(0, 256, 8))
    return byte_arr.hex()


def verify_hmac(extracted_bits: np.ndarray, metadata: str, secret_key: str) -> dict:
    """
    Membandingkan bit hasil ekstraksi dari gambar dengan HMAC yang dihitung ulang.
    """
    expected_hex, expected_bits = generate_hmac_bits(metadata, secret_key)
    extracted_hex = bits_to_hex(extracted_bits)

    bit_errors = int(np.sum(extracted_bits != expected_bits))
    ber = (bit_errors / len(expected_bits)) * 100.0
    is_authentic = hmac.compare_digest(extracted_hex, expected_hex)

    return {
        "is_authentic": is_authentic,
        "expected_hex": expected_hex,
        "extracted_hex": extracted_hex,
        "bit_errors": bit_errors,
        "ber_percent": round(ber, 2),
    }