import io
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core.hmac import generate_hmac_bits, verify_hmac
from core.dct import COORD_1, COORD_2, embed_watermark, extract_watermark
from ekstraksi.matriks import apply_attack, calculate_image_quality

st.set_page_config(
    page_title="DCT + HMAC Digital Watermarking Lab",
    layout="wide",
)

st.title("Digital Watermarking Hak Cipta (2D-DCT + HMAC-SHA256)")
st.caption("Visualisasi Interaktif Penyisipan Domain Frekuensi & Autentikasi Kriptografi")

# --- SIDEBAR KONFIGURASI ---
with st.sidebar:
    st.header("1. Parameter Hak Cipta")
    uploaded_file = st.file_uploader("Unggah Gambar (PNG/JPG)", type=["png", "jpg", "jpeg"])
    metadata_input = st.text_input(
        "Metadata Hak Cipta",
        value="OWNER:STEEVEN|ID:KARYA-2026-01|YEAR:2026",
    )
    secret_key_input = st.text_input(
        "Secret Key (Kunci Rahasia)",
        value="RahasiaHakCipta2026!",
        type="password",
    )
    alpha_val = st.slider(
        "Embedding Strength (α)",
        min_value=5.0,
        max_value=60.0,
        value=25.0,
        step=2.5,
        help="Semakin besar α, watermark semakin tahan serangan tetapi kualitas visual (PSNR) menurun.",
    )

# Jika belum ada gambar diunggah, buat gambar sintetis gradien + pola agar langsung bisa dicoba
if uploaded_file is not None:
    orig_rgb = np.array(Image.open(uploaded_file).convert("RGB"))
else:
    st.info("Belum ada gambar diunggah. Menggunakan gambar uji sintetis 512x512 piksel.")
    x = np.linspace(0, 255, 512, dtype=np.uint8)
    y = np.linspace(255, 0, 512, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)
    orig_rgb = np.stack([xv, yv, ((xv.astype(int) + yv.astype(int)) // 2).astype(np.uint8)], axis=-1)

# --- EKSEKUSI PIPELINE EMBEDDING ---
hex_digest, hmac_bits = generate_hmac_bits(metadata_input, secret_key_input)

try:
    wm_rgb, viz_data = embed_watermark(orig_rgb, hmac_bits, alpha=alpha_val)
    quality = calculate_image_quality(orig_rgb, wm_rgb)
except ValueError as e:
    st.error(str(e))
    st.stop()

# --- TABS VISUALISASI ---
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Kriptografi HMAC",
        "2. Pemisahan YCbCr",
        "3. Inspektor Blok 8x8 & DCT",
        "4. Uji Serangan & Verifikasi",
    ]
)

# TAB 1: VISUALISASI HMAC
with tab1:
    st.subheader("Pembangkitan Payload Autentikasi (HMAC-SHA256)")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("**Metadata Input:**")
        st.code(metadata_input, language="text")
        st.markdown("**HMAC-SHA256 Hex Digest (64 karakter / 32 byte):**")
        st.code(hex_digest, language="text")
        st.metric("Kapasitas Blok Gambar", f"{viz_data['total_blocks']} Blok (8x8)")
        st.metric("Redundansi Penyisipan", f"{viz_data['redundancy_factor']}x Pengulangan")

    with col2:
        st.markdown("**Peta Visual 256-Bit Watermark (Grid 16x16):**")
        st.caption("Putih = Bit 1 | Hitam = Bit 0")
        bit_grid = (hmac_bits.reshape(16, 16) * 255).astype(np.uint8)
        bit_grid_large = cv2.resize(bit_grid, (320, 320), interpolation=cv2.INTER_NEAREST)
        st.image(bit_grid_large, caption="Representasi Visual 256-Bit HMAC", width=320)

# TAB 2: PEMISAHAN KANAL YCbCr
with tab2:
    st.subheader("Konversi Ruang Warna RGB ke YCbCr")
    st.write("Watermark hanya disisipkan ke **Kanal Y (Luminance)** agar perubahan warna tidak terlihat mata.")
    c1, c2, c3, c4 = st.columns(4)
    c1.image(orig_rgb, caption="Gambar Asli (RGB)", use_container_width=True)
    c2.image(viz_data["y_channel"], caption="Kanal Y (Luminance - Target)", use_container_width=True)
    c3.image(viz_data["cb_channel"], caption="Kanal Cb (Chrominance Blue)", use_container_width=True)
    c4.image(viz_data["cr_channel"], caption="Kanal Cr (Chrominance Red)", use_container_width=True)

    st.divider()
    st.subheader("Perbandingan Hasil Akhir & Kualitas Visual")
    res1, res2, res3 = st.columns([2, 2, 1])
    res1.image(orig_rgb, caption="Original RGB", use_container_width=True)
    res2.image(wm_rgb, caption=f"Watermarked RGB (α = {alpha_val})", use_container_width=True)
    with res3:
        st.metric("PSNR", f"{quality['psnr']} dB", help="Target ideal > 40 dB")
        st.metric("SSIM", f"{quality['ssim']}", help="Target ideal > 0.95")

        # Tombol unduh gambar ter-watermark dalam format lossless PNG
        buf = io.BytesIO()
        Image.fromarray(wm_rgb).save(buf, format="PNG")
        st.download_button(
            label="Unduh Gambar Watermarked (.PNG)",
            data=buf.getvalue(),
            file_name="watermarked_output.png",
            mime="image/png",
        )

# TAB 3: INSPEKTOR BLOK 8x8 & MATRIKS DCT
with tab3:
    st.subheader("Inspeksi Internal Blok 8x8 (Spasial vs Frekuensi DCT)")
    selected_block_id = st.slider(
        "Pilih Indeks Blok ke-i (0 s/d 255):",
        min_value=0,
        max_value=min(255, len(viz_data["block_snapshots"]) - 1),
        value=0,
    )
    snap = viz_data["block_snapshots"][selected_block_id]
    r_pos, c_pos = snap["pos"]

    # Highlight lokasi blok yang dipilih pada gambar kanal Y
    overlay_y = cv2.cvtColor(viz_data["y_channel"], cv2.COLOR_GRAY2RGB)
    cv2.rectangle(overlay_y, (c_pos, r_pos), (c_pos + 8, r_pos + 8), (255, 0, 0), 2)

    col_img, col_info = st.columns([1, 2])
    with col_img:
        st.image(
            overlay_y,
            caption=f"Lokasi Blok #{selected_block_id} pada Koordinat Piksel (Y={r_pos}, X={c_pos})",
            use_container_width=True,
        )
    with col_info:
        st.info(
            f"**Bit HMAC yang disisipkan pada Blok #{selected_block_id}:** `{snap['bit']}`  \n"
            f"Aturan: Jika Bit = `1` maka `F{COORD_1} > F{COORD_2} + α`, jika Bit = `0` maka `F{COORD_2} > F{COORD_1} + α`."
        )
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown("**1. Matriks Piksel Asli (8x8 Spasial):**")
            st.dataframe(pd.DataFrame(snap["spatial_before"].astype(int)), height=315)
        with m_col2:
            st.markdown("**2. Matriks Koefisien DCT Setelah Sisip (8x8):**")
            df_dct = pd.DataFrame(np.round(snap["dct_after"], 1))

            def highlight_midband(val_df):
                styles = pd.DataFrame("", index=val_df.index, columns=val_df.columns)
                styles.iloc[COORD_1[0], COORD_1[1]] = "background-color: #1f77b4; color: white; font-weight: bold;"
                styles.iloc[COORD_2[0], COORD_2[1]] = "background-color: #ff7f0e; color: white; font-weight: bold;"
                return styles

            st.dataframe(df_dct.style.apply(highlight_midband, axis=None), height=315)
            st.caption(f"Biru = F{COORD_1} ({snap['dct_after'][COORD_1]:.2f}) | Oranye = F{COORD_2} ({snap['dct_after'][COORD_2]:.2f})")

# TAB 4: UJI SERANGAN & VERIFIKASI
with tab4:
    st.subheader("Simulasi Serangan & Blind Verification")
    atk_col1, atk_col2 = st.columns([1, 1])

    with atk_col1:
        st.markdown("#### A. Konfigurasi Serangan Citra")
        attack_choice = st.selectbox(
            "Jenis Serangan:",
            [
                "Tidak Ada Serangan",
                "Kompresi JPEG",
                "Gaussian Noise",
                "Salt & Pepper Noise",
                "Gaussian Blur",
                "Cropping (Potong Tepi)",
            ],
        )

        attack_param = 0.0
        if attack_choice == "Kompresi JPEG":
            attack_param = st.slider("Kualitas JPEG (Quality Factor %)", 10, 100, 75)
        elif attack_choice == "Gaussian Noise":
            attack_param = st.slider("Standar Deviasi Noise (σ)", 1.0, 30.0, 10.0)
        elif attack_choice == "Salt & Pepper Noise":
            attack_param = st.slider("Densitas Noise", 0.005, 0.10, 0.02, step=0.005)
        elif attack_choice == "Gaussian Blur":
            attack_param = st.slider("Ukuran Kernel Blur", 3, 9, 3, step=2)
        elif attack_choice == "Cropping (Potong Tepi)":
            attack_param = st.slider("Persentase Potongan Tepi (%)", 5, 40, 15)

        attacked_rgb = apply_attack(wm_rgb, attack_choice, attack_param)
        st.image(attacked_rgb, caption=f"Gambar Setelah Serangan: {attack_choice}", use_container_width=True)

    with atk_col2:
        st.markdown("#### B. Verifikasi Klaim Hak Cipta")
        verify_meta = st.text_input("Klaim Metadata Pemilik:", value=metadata_input)
        verify_key = st.text_input("Kunci Rahasia Verifikator:", value=secret_key_input, type="password")

        extracted_bits, _ = extract_watermark(attacked_rgb, bit_length=256)
        result = verify_hmac(extracted_bits, verify_meta, verify_key)

        if result["is_authentic"]:
            st.success("STATUS: TERVERIFIKASI ASLI (AUTHENTIC)")
        else:
            st.error("STATUS: VERIFIKASI GAGAL / PALSU (INVALID)")

        m1, m2 = st.columns(2)
        m1.metric("Bit Error Rate (BER)", f"{result['ber_percent']}%")
        m2.metric("Jumlah Bit Rusak", f"{result['bit_errors']} / 256 bit")

        st.markdown("**HMAC Seharusnya (Expected):**")
        st.code(result["expected_hex"], language="text")
        st.markdown("**HMAC Hasil Ekstraksi Gambar:**")
        st.code(result["extracted_hex"], language="text")