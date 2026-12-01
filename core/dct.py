import cv2
import numpy as np

# Koordinat pasangan mid-band pada blok 8x8
COORD_1 = (3, 4)
COORD_2 = (4, 3)


def _pad_to_multiple_of_8(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Menambahkan padding tepi jika dimensi gambar bukan kelipatan 8."""
    h, w = img.shape[:2]
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    if pad_h > 0 or pad_w > 0:
        img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    return img, (h, w)


def embed_watermark(
    rgb_image: np.ndarray,
    hmac_bits: np.ndarray,
    alpha: float = 25.0,
) -> tuple[np.ndarray, dict]:
    """
    Menyisipkan 256-bit HMAC secara berulang (redundan) ke kanal Y gambar menggunakan 2D-DCT 8x8.
    Mengembalikan gambar RGB ter-watermark dan dictionary data visualisasi.
    """
    padded_rgb, (orig_h, orig_w) = _pad_to_multiple_of_8(rgb_image)
    h, w, _ = padded_rgb.shape

    num_blocks_y = h // 8
    num_blocks_x = w // 8
    total_blocks = num_blocks_y * num_blocks_x

    if total_blocks < len(hmac_bits):
        raise ValueError(
            f"Resolusi gambar terlalu kecil ({orig_w}x{orig_h} = {total_blocks} blok). "
            f"Minimal dibutuhkan 256 blok (128x128 piksel) untuk menampung 256-bit HMAC."
        )

    # 1. Konversi RGB -> YCbCr
    ycrcb = cv2.cvtColor(padded_rgb, cv2.COLOR_RGB2YCrCb)
    y_orig, cr, cb = cv2.split(ycrcb)
    y_float = y_orig.astype(np.float32)
    y_watermarked = np.zeros_like(y_float)

    # Simpan riwayat blok untuk fitur inspeksi visual di Streamlit
    block_snapshots = []

    block_idx = 0
    for row in range(0, h, 8):
        for col in range(0, w, 8):
            spatial_block = y_float[row : row + 8, col : col + 8]

            # 2. Transformasi 2D-DCT pada blok 8x8
            dct_orig = cv2.dct(spatial_block)
            dct_mod = dct_orig.copy()

            # Ambil bit ke-(block_idx % 256) sebagai redundansi
            bit = int(hmac_bits[block_idx % len(hmac_bits)])

            p1 = dct_mod[COORD_1]
            p2 = dct_mod[COORD_2]

            # 3. Atur selisih koefisien mid-band berdasarkan bit (1 atau 0)
            if bit == 1:
                if (p1 - p2) < alpha:
                    diff = alpha - (p1 - p2)
                    dct_mod[COORD_1] = p1 + (diff / 2.0)
                    dct_mod[COORD_2] = p2 - (diff / 2.0)
            else:
                if (p2 - p1) < alpha:
                    diff = alpha - (p2 - p1)
                    dct_mod[COORD_1] = p1 - (diff / 2.0)
                    dct_mod[COORD_2] = p2 + (diff / 2.0)

            # 4. Inverse 2D-DCT kembali ke domain spasial
            idct_block = cv2.idct(dct_mod)
            y_watermarked[row : row + 8, col : col + 8] = idct_block

            # Simpan 256 blok pertama untuk inspeksi di UI
            if block_idx < 256:
                block_snapshots.append(
                    {
                        "block_id": block_idx,
                        "pos": (row, col),
                        "bit": bit,
                        "spatial_before": spatial_block.copy(),
                        "dct_before": dct_orig.copy(),
                        "dct_after": dct_mod.copy(),
                        "spatial_after": np.clip(idct_block, 0, 255).copy(),
                    }
                )

            block_idx += 1

    # Kliping nilai piksel ke rentang valid [0, 255] dan gabung kembali YCbCr -> RGB
    y_final = np.clip(np.round(y_watermarked), 0, 255).astype(np.uint8)
    merged_ycrcb = cv2.merge([y_final, cr, cb])
    watermarked_rgb = cv2.cvtColor(merged_ycrcb, cv2.COLOR_YCrCb2RGB)

    # Potong kembali jika tadi diberi padding
    watermarked_rgb = watermarked_rgb[:orig_h, :orig_w]

    viz_data = {
        "y_channel": y_orig[:orig_h, :orig_w],
        "cb_channel": cb[:orig_h, :orig_w],
        "cr_channel": cr[:orig_h, :orig_w],
        "y_watermarked": y_final[:orig_h, :orig_w],
        "total_blocks": total_blocks,
        "redundancy_factor": total_blocks // len(hmac_bits),
        "block_snapshots": block_snapshots,
    }
    return watermarked_rgb, viz_data


def extract_watermark(rgb_image: np.ndarray, bit_length: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """
    Mengekstrak 256-bit watermark dari gambar tanpa memerlukan gambar asli (Blind Extraction).
    Menggunakan majority voting dari seluruh blok redundan.
    """
    padded_rgb, _ = _pad_to_multiple_of_8(rgb_image)
    h, w, _ = padded_rgb.shape

    ycrcb = cv2.cvtColor(padded_rgb, cv2.COLOR_RGB2YCrCb)
    y_channel, _, _ = cv2.split(ycrcb)
    y_float = y_channel.astype(np.float32)

    # Akumulator suara untuk setiap posisi bit (0..255)
    votes_one = np.zeros(bit_length, dtype=np.int32)
    votes_zero = np.zeros(bit_length, dtype=np.int32)

    block_idx = 0
    for row in range(0, h, 8):
        for col in range(0, w, 8):
            spatial_block = y_float[row : row + 8, col : col + 8]
            dct_block = cv2.dct(spatial_block)

            p1 = dct_block[COORD_1]
            p2 = dct_block[COORD_2]

            target_bit_pos = block_idx % bit_length
            if p1 > p2:
                votes_one[target_bit_pos] += 1
            else:
                votes_zero[target_bit_pos] += 1

            block_idx += 1

    # Keputusan akhir berdasarkan suara mayoritas
    extracted_bits = (votes_one > votes_zero).astype(np.uint8)
    confidence = np.maximum(votes_one, votes_zero) / np.maximum(votes_one + votes_zero, 1)
    return extracted_bits, confidence