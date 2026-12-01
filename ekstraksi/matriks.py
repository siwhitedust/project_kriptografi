import io
import cv2
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def calculate_image_quality(orig_rgb: np.ndarray, wm_rgb: np.ndarray) -> dict:
    """Menghitung PSNR (dB) dan SSIM antara gambar asli dan ter-watermark."""
    psnr_val = peak_signal_noise_ratio(orig_rgb, wm_rgb, data_range=255)
    ssim_val = structural_similarity(orig_rgb, wm_rgb, channel_axis=2, data_range=255)
    return {
        "psnr": round(float(psnr_val), 2),
        "ssim": round(float(ssim_val), 4),
    }


def apply_attack(rgb_image: np.ndarray, attack_type: str, param: float) -> np.ndarray:
    """Mensimulasikan berbagai serangan pemrosesan citra."""
    if attack_type == "Tidak Ada Serangan":
        return rgb_image.copy()

    elif attack_type == "Kompresi JPEG":
        quality = int(param)
        pil_img = Image.fromarray(rgb_image)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return np.array(Image.open(buffer).convert("RGB"))

    elif attack_type == "Gaussian Noise":
        sigma = float(param)
        noise = np.random.normal(0, sigma, rgb_image.shape)
        noisy = np.clip(rgb_image.astype(np.float32) + noise, 0, 255)
        return noisy.astype(np.uint8)

    elif attack_type == "Salt & Pepper Noise":
        prob = float(param)
        out = rgb_image.copy()
        rnd = np.random.rand(*rgb_image.shape[:2])
        out[rnd < (prob / 2)] = 0
        out[rnd > 1 - (prob / 2)] = 255
        return out

    elif attack_type == "Gaussian Blur":
        ksize = int(param)
        if ksize % 2 == 0:
            ksize += 1
        return cv2.GaussianBlur(rgb_image, (ksize, ksize), 0)

    elif attack_type == "Cropping (Potong Tepi)":
        crop_pct = float(param) / 100.0
        h, w, _ = rgb_image.shape
        out = rgb_image.copy()
        cut_h = int(h * crop_pct)
        cut_w = int(w * crop_pct)
        # Simulasikan area terpotong yang diisi piksel hitam (atau hilang)
        out[:cut_h, :] = 0
        out[:, :cut_w] = 0
        return out

    return rgb_image.copy()