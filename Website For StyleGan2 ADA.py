from google.colab import drive
drive.mount('/content/drive')

!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
!pip install numpy==1.26.4 scipy==1.12.0 pillow==10.3.0 tqdm==4.66.2 requests==2.31.0
!pip install imageio imageio-ffmpeg pyspng psutil scikit-image click ninja opensimplex lpips torch-fidelity==0.3.0

!git clone https://github.com/dvschultz/stylegan2-ada-pytorch.git
%cd stylegan2-ada-pytorch

import sys
sys.path.append("/content/stylegan2-ada-pytorch")

import gradio as gr
import torch
import numpy as np
import dnnlib
import legacy
from PIL import Image
import io, os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

network_pkl = "/content/drive/MyDrive/Skripsi/Training/00001-DatasetTraining-cond-mirror-stylegan2-gamma10-kimg3500-batch32-ada-resumecustom/network-snapshot-000500.pkl"

print(f"Loading networks from {network_pkl} ...")
with dnnlib.util.open_url(network_pkl) as f:
    G = legacy.load_network_pkl(f)['G_ema'].to(device)
    
    class_map = {
    "Alat": 0,
    "Makanan": 1,
    "Pohon": 2,
    "Tanaman": 3
}
    
    def generate_image(seed, class_name):
    try:
        torch.manual_seed(int(seed))
        z = torch.randn(1, G.z_dim, device=device)
        label = torch.zeros([1, G.c_dim], device=device)
        label[:, class_map[class_name]] = 1

        img = G(z, label)
        img = (img * 127.5 + 128).clamp(0, 255).to(torch.uint8)
        img_pil = Image.fromarray(img[0].permute(1, 2, 0).cpu().numpy(), 'RGB')
        return img_pil
    except Exception as e:
        return f"Error: {e}"
    
    def style_mixing(seed_src, seed_dst, class_src, class_dst, layer_start, layer_end):
    try:
        torch.manual_seed(int(seed_src))
        z_src = torch.randn(1, G.z_dim, device=device)
        torch.manual_seed(int(seed_dst))
        z_dst = torch.randn(1, G.z_dim, device=device)

        label_src = torch.zeros([1, G.c_dim], device=device)
        label_dst = torch.zeros([1, G.c_dim], device=device)
        label_src[:, class_map[class_src]] = 1
        label_dst[:, class_map[class_dst]] = 1

        w_src = G.mapping(z_src, label_src)
        w_dst = G.mapping(z_dst, label_dst)

        start, end = int(layer_start), int(layer_end)
        if start > end:
            start, end = end, start
        end = min(end, w_dst.shape[1])

        print(f"🔁 Mixing layers {start} → {end}")

        w_mixed = w_dst.clone()
        w_mixed[:, start:end] = w_src[:, start:end]

        img_src = G.synthesis(w_src, noise_mode='const')
        img_dst = G.synthesis(w_dst, noise_mode='const')
        img_mix = G.synthesis(w_mixed, noise_mode='const')

        def to_pil(img):
            img = (img * 127.5 + 128).clamp(0, 255).to(torch.uint8)
            return Image.fromarray(img[0].permute(1, 2, 0).cpu().numpy(), 'RGB')

        img_src_pil = to_pil(img_src)
        img_dst_pil = to_pil(img_dst)
        img_mix_pil = to_pil(img_mix)
        w, h = img_src_pil.size
        combined = Image.new('RGB', (w * 3, h))
        combined.paste(img_src_pil, (0, 0))
        combined.paste(img_dst_pil, (w, 0))
        combined.paste(img_mix_pil, (w * 2, 0))

        return combined
    except Exception as e:
        print(f"❌ Error in style_mixing: {e}")
        return f"Error: {e}"
    
    with gr.Blocks() as demo:
    gr.Markdown("## 🎨 StyleGAN2-ADA Conditional — Image Generator & Style Mixer")
    with gr.Tab("🖼️ Generate Image"):
        seed = gr.Slider(
            0, 1000, value=42, step=1, label="Seed",
            info="Angka acak yang menentukan variasi gambar. Seed yang sama menghasilkan gambar yang sama."
        )
        class_name = gr.Dropdown(
            list(class_map.keys()), label="Kelas",
            info="Jenis objek yang ingin dihasilkan, misalnya tanaman, alat, atau objek lain."
        )
        gen_btn = gr.Button("Generate")
        output_img = gr.Image(label="Hasil")
        gen_btn.click(generate_image, inputs=[seed, class_name], outputs=output_img)

    with gr.Tab("🎭 Style Mixing"):
        seed_src = gr.Slider(
            0, 1000, value=10, step=1, label="Seed Sumber",
            info="Seed untuk gambar sumber. Gambar ini menyumbangkan gaya (style) yang akan dicampurkan."
        )
        seed_dst = gr.Slider(
            0, 1000, value=20, step=1, label="Seed Tujuan",
            info="Seed untuk gambar tujuan. Gambar ini menjadi dasar utama hasil akhir mixing."
        )
        class_src = gr.Dropdown(
            list(class_map.keys()), label="Kelas Sumber",
            info="Kelas objek dari gambar sumber. Karakter visualnya akan dipinjam pada layer tertentu."
        )
        class_dst = gr.Dropdown(
            list(class_map.keys()), label="Kelas Tujuan",
            info="Kelas objek dari gambar tujuan. Bentuk utama hasil mixing mengikuti kelas ini."
        )
        layer_start = gr.Slider(
            0, 13, value=0, step=1, label="Layer Mulai Mix",
            info="Layer awal yang dipinjam dari gambar sumber. Layer kecil berpengaruh pada bentuk besar."
        )
        layer_end = gr.Slider(
            1, 14, value=4, step=1, label="Layer Akhir Mix",
            info="Layer akhir yang dipinjam dari gambar sumber. Layer tinggi berpengaruh pada detail halus."
        )
        mix_btn = gr.Button("Mix Style")
        mix_output = gr.Image(label="Hasil Style Mixing (Sumber | Tujuan | Campuran)")
        mix_btn.click(
            style_mixing,
            inputs=[seed_src, seed_dst, class_src, class_dst, layer_start, layer_end],
            outputs=mix_output
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📊 Penjelasan Layer / Lapisan StyleGAN")
                gr.Markdown(
                    """
**Lapisan 1–4 → Lapisan bentuk besar**
Ini adalah “pondasi gambar”.
- Bentuk dasar
- Ukuran besar/kecil
- Siluet
- Arah objek
➡ Dengan kata lain: tulang dari gambar.

**Lapisan 5–8 → Lapisan bentuk lebih detail**
Mulai jelas bentuknya:
- Bentuk daun
- Bentuk alat
- Kontur objek
- Alur tekstur kasar
➡ Ini daging gambar.

**Lapisan 9–14 → Lapisan warna & detail kecil**
Tahap finishing:
- Warna
- Bayangan
- Highlight
- Tekstur halus
- Pola kecil
➡ Ini kulit + makeup gambar.
                    """
                )
            with gr.Column():
                gr.Markdown(
                    "⚠️ **Peringatan:**\n\n"
                    "KHati-hati, kalau kamu geser slidernya mentok kiri (0) dan mentok kanan (14), "
                    "kamu cuma men-copy paste gambar sumber, bukan mencampur gaya."
                )

demo.launch(debug=True)