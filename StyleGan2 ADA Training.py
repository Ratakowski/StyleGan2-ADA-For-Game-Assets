from google.colab import drive
drive.mount('/content/drive')

%cd /content/drive/MyDrive/Skripsi

import os

repo_path = "/content/drive/MyDrive/Skripsi/stylegan2-ada-pytorch"
if not os.path.exists(repo_path):
    !git clone https://github.com/dvschultz/stylegan2-ada-pytorch.git "{repo_path}"

%cd "{repo_path}"

import os

repo_path = "/content/stylegan2-ada-pytorch"
if not os.path.exists(repo_path):
    %cd /content
    !git clone https://github.com/dvschultz/stylegan2-ada-pytorch.git

%cd "{repo_path}"

!pip install -q torch torchvision torchaudio \
    ninja click requests tqdm pyspng imageio-ffmpeg \
    psutil scipy scikit-image Pillow numpy opensimplex lpips

import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Device:", torch.cuda.get_device_name(0))

!pip install torchmetrics clean-fid
!pip install tensorflow-gan
!pip install torch-fidelity

import os
import zipfile
import PIL.Image

dataset_root = "/content/drive/MyDrive/Skripsi"
dataset_zip_root = os.path.join(dataset_root, "DatasetMentah")
extract_root = os.path.join(dataset_root, "Dataset", "DatasetUnzip")
rgb_root = os.path.join(dataset_root, "Dataset", "DatasetRGB")
zip_out = os.path.join(dataset_root, "Dataset", "DatasetFID")

os.makedirs(extract_root, exist_ok=True)
os.makedirs(rgb_root, exist_ok=True)
os.makedirs(zip_out, exist_ok=True)

def is_image_file(fname):
    ext = fname.lower().split('.')[-1]
    return ext in ['jpg', 'jpeg', 'png']

def safe_convert_rgb(img):
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        background = PIL.Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.convert("RGBA").split()[-1])
        img = background
    else:
        img = img.convert("RGB")
    return img

for fname in sorted(os.listdir(dataset_zip_root)):
    if not fname.endswith(".zip"):
        continue

    class_name = os.path.splitext(fname)[0]
    class_extract_dir = os.path.join(extract_root, class_name)
    os.makedirs(class_extract_dir, exist_ok=True)

    zip_path = os.path.join(dataset_zip_root, fname)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(class_extract_dir)

    print(f"[DONE] Unzip {fname} → {class_extract_dir}")

for class_name in sorted(os.listdir(extract_root)):
    class_dir = os.path.join(extract_root, class_name)
    if not os.path.isdir(class_dir):
        continue

    rgb_class_dir = os.path.join(rgb_root, class_name)
    os.makedirs(rgb_class_dir, exist_ok=True)

    count = 0
    for fname in sorted(os.listdir(class_dir)):
        if not is_image_file(fname):
            continue
        fpath = os.path.join(class_dir, fname)
        try:
            img = PIL.Image.open(fpath)
            img = safe_convert_rgb(img)
            out_name = os.path.splitext(fname)[0] + ".png"
            out_path = os.path.join(rgb_class_dir, out_name)
            img.save(out_path, "PNG")
            count += 1
        except Exception as e:
            print(f"[SKIP] {fname} error: {e}")

    zip_path = os.path.join(zip_out, f"{class_name}.zip")
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as zf:
        for fname in sorted(os.listdir(rgb_class_dir)):
            fpath = os.path.join(rgb_class_dir, fname)
            zf.write(fpath, arcname=fname)

    print(f"[DONE] {class_name}: {count} gambar → {zip_path}")

    import os
import shutil
import zipfile
import PIL.Image
import json

dataset_root = "/content/drive/MyDrive/Skripsi/Dataset"
rgb_root = os.path.join(dataset_root, "DatasetRGB")
cond_zip = os.path.join(dataset_root, "DatasetTraining.zip")

tmp_dir = "/content/DatasetTraining"
if os.path.exists(tmp_dir):
    shutil.rmtree(tmp_dir)
os.makedirs(tmp_dir, exist_ok=True)

labels = {}
file_counter = 0
class_to_idx = {}

for class_idx, class_name in enumerate(sorted(os.listdir(rgb_root))):
    class_path = os.path.join(rgb_root, class_name)
    if not os.path.isdir(class_path):
        continue

    class_to_idx[class_name] = class_idx
    for fname in sorted(os.listdir(class_path)):
        fpath = os.path.join(class_path, fname)
        try:
            img = PIL.Image.open(fpath).convert("RGB")
            out_name = f"{file_counter:05d}.png"
            out_path = os.path.join(tmp_dir, out_name)
            img.save(out_path, "PNG")
            labels[out_name] = class_idx
            file_counter += 1
        except Exception as e:
            print(f"[SKIP] {fname}: {e}")

json_path = os.path.join(tmp_dir, "dataset.json")
with open(json_path, "w") as f:
    json.dump({"labels": labels}, f, indent=2)

with zipfile.ZipFile(cond_zip, 'w', compression=zipfile.ZIP_STORED) as zf:
    for fname in sorted(os.listdir(tmp_dir)):
        fpath = os.path.join(tmp_dir, fname)
        zf.write(fpath, arcname=fname)

print(f"[DONE] Dataset conditional siap → {cond_zip}")
print("Mapping kelas:", class_to_idx)

EXPERIMENTS = "/content/drive/MyDrive/Skripsi/Training"
DATA_ALL    = "/content/drive/MyDrive/Skripsi/Dataset/DatasetTraining/DatasetTraining.zip"

SNAP  = 25
BATCH = 32
KIMG  = 3500
GAMMA = 10

!python /content/stylegan2-ada-pytorch/train.py \
  --outdir=$EXPERIMENTS \
  --data=$DATA_ALL \
  --gpus=1 \
  --cfg=stylegan2 \
  --cond=1 \
  --mirror=1 \
  --aug=ada \
  --snap=$SNAP \
  --batch=$BATCH \
  --gamma=$GAMMA \
  --kimg=$KIMG \
  --metrics=fid50k
