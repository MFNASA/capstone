import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
from io import BytesIO
from rembg import remove
import os, random
import warnings

warnings.filterwarnings("ignore")

# ==========================
#  SETUP PAGE
# ==========================
st.set_page_config(page_title="Virtualisasi Interior AI v4", layout="wide")
st.title("🏠 Virtualisasi Interior Properti Berbasis AI (Depth-Aware)")

# ==========================
#  LOAD DEPTH MODEL (MiDaS)
# ==========================
@st.cache_resource
def load_midas_model():
    # Load model & transforms from torch.hub (MiDaS)
    midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
    midas.to("cpu")
    midas.eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = transforms.dpt_transform  # transform untuk DPT_Hybrid
    return midas, transform

midas, transform = load_midas_model()

# ==========================
#  UTILITY: PREPARE INPUT FOR MIDAS (robust)
# ==========================
def prepare_midas_input(pil_image, transform):
    """
    Try multiple input formats for the MiDaS transform to avoid
    TypeError: unsupported operand type(s) for /: 'Image' and 'float'
    """
    arr = np.array(pil_image)  # RGB uint8 H,W,3

    # try 1: pass numpy RGB
    try:
        out = transform(arr)
    except Exception:
        # try 2: pass numpy BGR (OpenCV style)
        try:
            arr_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            out = transform(arr_bgr)
        except Exception:
            # try 3: pass PIL image (old variants)
            out = transform(pil_image)

    # transform may return dict or tensor
    if isinstance(out, dict):
        t = out.get("image")
    else:
        t = out

    # ensure tensor and add batch dim
    if not torch.is_tensor(t):
        # try to convert numpy to tensor
        t = torch.from_numpy(np.asarray(t)).float()
    # ensure channel-first
    if t.ndim == 3:  # C,H,W or H,W,C?
        # If shape looks like H,W,C, convert
        if t.shape[0] in (1,3) and (t.shape[1] != t.shape[2]):
            # likely C,H,W already
            pass
        elif t.shape[-1] in (1,3):
            # H,W,C -> C,H,W
            t = t.permute(2, 0, 1)
    # add batch dim
    if t.ndim == 3:
        t = t.unsqueeze(0)
    return t  # shape B,C,H,W

# ==========================
#  INPUT USER
# ==========================
uploaded_file = st.file_uploader("📸 Upload gambar ruangan kosong", type=["jpg", "jpeg", "png"])

col1, col2, col3 = st.columns(3)
with col1:
    room_width = st.number_input("Lebar ruangan (m):", min_value=1.0, max_value=20.0, value=4.0)
with col2:
    room_height = st.number_input("Panjang ruangan (m):", min_value=1.0, max_value=20.0, value=5.0)
with col3:
    style = st.selectbox("🛋️ Pilih gaya interior:", ["Modern", "Klasik", "Minimalis", "Retro"])

style_map = {
    "Modern": ["chair_dataset", "table_dataset", "tv_dataset"],
    "Klasik": ["almirah_dataset", "chair_dataset"],
    "Minimalis": ["table_dataset", "tv_dataset"],
    "Retro": ["tv_dataset", "almirah_dataset"]
}
    
# ==========================
#  PROSES UTAMA
# ==========================
if uploaded_file is not None and st.button("✨ Tempelkan Interior AI"):
    # buka gambar input
    pil_image = Image.open(uploaded_file).convert("RGB")
    img_cv = np.array(pil_image)
    h, w, _ = img_cv.shape

    # prepare input batch robustly
    try:
        input_batch = prepare_midas_input(pil_image, transform)  # returns B,C,H,W tensor
    except Exception as e:
        st.error(f"⚠️ Gagal menyiapkan input untuk MiDaS: {e}")
        raise

    # hitung depth map
    with torch.no_grad():
        try:
            prediction = midas(input_batch)
        except Exception as e:
            st.error(f"⚠️ Gagal menjalankan model MiDaS: {e}")
            raise

        # ensure shape B,1,H,W or B,H,W
        if prediction.ndim == 4:
            pred = prediction  # B,1,H,W or B,C,H,W
        elif prediction.ndim == 3:
            pred = prediction.unsqueeze(1)  # B,H,W -> B,1,H,W
        else:
            # try squeeze then add channel
            pred = prediction.unsqueeze(1)

        # resize to original H,W
        pred_resized = torch.nn.functional.interpolate(
            pred,
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        )
        # take first batch and channel
        depth_map = pred_resized[0, 0].cpu().numpy()

    # Normalize depth for easier thresholding (0..255)
    depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Heuristic thresholds: floor = near (low values) or depending on scene -> use percentiles
    floor_threshold = np.percentile(depth_norm, 20)   # nearer pixels
    wall_threshold = np.percentile(depth_norm, 60)

    # prepare result canvas (RGBA)
    result = pil_image.convert("RGBA")

    # collect furniture paths
    dataset_folder = "dataset/foto"
    selected_items = style_map.get(style, [])
    furniture_paths = []
    for item in selected_items:
        folder_path = os.path.join(dataset_folder, item)
        if os.path.exists(folder_path):
            imgs = [f for f in os.listdir(folder_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            if imgs:
                chosen = random.sample(imgs, min(len(imgs), 2))
                furniture_paths += [os.path.join(folder_path, x) for x in chosen]

    if len(furniture_paths) == 0:
        st.warning("⚠️ Dataset furniture kosong untuk gaya ini. Pastikan folder dataset/foto/... ada.")
        st.stop()

    # place furniture based on depth mask candidates
    for furniture_path in furniture_paths:
        try:
            with open(furniture_path, "rb") as f:
                img_bytes = f.read()

            removed_bg = remove(img_bytes)
            furniture = Image.open(BytesIO(removed_bg)).convert("RGBA")

            # scale relative to room width and add depth variation
            base_scale = random.uniform(0.18, 0.35)
            new_w = max(30, int(w * base_scale))
            new_h = int(furniture.height * (new_w / furniture.width))
            furniture = furniture.resize((new_w, new_h), Image.LANCZOS)

            name = os.path.basename(furniture_path).lower()
            # choose candidate pixels according to item type
            if any(k in name for k in ["table", "chair", "sofa", "meja", "kursi"]):
                # floor candidates: deeper near (depending on scene), pick rows where depth_norm is small (near)
                ys, xs = np.where(depth_norm <= floor_threshold)
            elif any(k in name for k in ["tv", "painting", "lukisan", "frame"]):
                ys, xs = np.where((depth_norm > wall_threshold - 10) & (depth_norm < wall_threshold + 10))
            else:
                ys, xs = np.where(depth_norm > wall_threshold)

            if len(ys) == 0:
                # fallback: bottom area
                x = random.randint(30, max(30, w - new_w - 30))
                y = int(h * random.uniform(0.65, 0.85)) - new_h
            else:
                idx = random.randint(0, len(ys) - 1)
                y = int(ys[idx]) - new_h // 2
                x = int(xs[idx]) - new_w // 2

                # clamp
                x = max(0, min(x, w - new_w))
                y = max(0, min(y, h - new_h))

            # slight vertical adjustment to sit on "floor" visually
            if any(k in name for k in ["table", "chair", "sofa", "meja", "kursi"]):
                # push a bit down so it looks on floor
                y = min(y, int(h * 0.9) - new_h)

            # paste with alpha compositing
            try:
                result.alpha_composite(furniture, (x, y))
            except Exception:
                result.paste(furniture, (x, y), furniture)

        except Exception as e:
            st.warning(f"⚠️ Gagal memproses {os.path.basename(furniture_path)}: {e}")

    # show normalized depth preview (small) and final result
    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.image(depth_norm, caption="Depth map (normalized)", use_column_width=True)
    with col_b:
        st.image(result, caption=f"Hasil Virtualisasi Gaya {style} (Depth-Aware)", use_column_width=True)

    st.success("✅ Selesai — furniture ditempatkan berdasarkan peta kedalaman (depth).")
