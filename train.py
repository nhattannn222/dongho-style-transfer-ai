import os
import subprocess
from google.colab import drive

# 1. MOUNT DRIVE & CẤU HÌNH ĐƯỜNG DẪN
drive.mount('/content/drive')

# --- CẤU HÌNH CỦA BẠN ---
DATASET_DIR = "/content/drive/MyDrive/human"       # Folder chứa tranh mẫu để học
INPUT_IMAGE = "/content/drive/MyDrive/Man United.jpg" # Ảnh cần chuyển đổi
OUTPUT_DIR  = "/content/drive/MyDrive/LoRA_DongHo" # Nơi lưu model đã học
FINAL_IMG_DIR = "/content/outputs"                 # Nơi lưu ảnh kết quả

# Từ khóa để kích hoạt phong cách (Trigger Word)
TRIGGER_WORD = "dongho style"

# Tạo thư mục cần thiết
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FINAL_IMG_DIR, exist_ok=True)

# 2. CÀI ĐẶT THƯ VIỆN & TẢI SCRIPT (Tối ưu cho Colab T4)
print("⏳ Đang cài đặt thư viện và chuẩn bị môi trường (khoảng 2-3 phút)...")
cmd_install = """
pip install -q git+https://github.com/huggingface/diffusers
pip install -q -U --pre triton
pip install -q accelerate transformers ftfy bitsandbytes gradio natsort safetensors xformers
wget -q https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/train_dreambooth_lora.py
"""
subprocess.run(cmd_install, shell=True, check=True)
print("✅ Cài đặt hoàn tất!")

# 3. TIẾN HÀNH TRAINING (FINE-TUNE)
print(f"BẮT ĐẦU TRAIN LORA TỪ FOLDER: {DATASET_DIR}")
print("Quá trình này mất khoảng 15-20 phút. Vui lòng không tắt trình duyệt...")

# Câu lệnh training tối ưu bộ nhớ cho T4 (16GB VRAM)
# Học 800 bước để đảm bảo thấm nhuần phong cách
cmd_train = f"""
accelerate launch train_dreambooth_lora.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --instance_data_dir="{DATASET_DIR}" \
  --output_dir="{OUTPUT_DIR}" \
  --instance_prompt="{TRIGGER_WORD}" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --checkpointing_steps=500 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=800 \
  --use_8bit_adam \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention
"""
# Chạy training
subprocess.run(cmd_train, shell=True, check=True)
print(f"✅ TRAIN XONG! Model đã lưu tại: {OUTPUT_DIR}")

# 4. CHẠY THỬ NGAY LẬP TỨC (INFERENCE)
print("🎨 Đang chuyển đổi ảnh Man United sang phong cách Đông Hồ...")

import torch
from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
from PIL import Image

# Load Model gốc + LoRA vừa train
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None
).to("cuda")

# Load file LoRA weights (lấy file mới nhất trong folder output)
lora_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.safetensors')]
if lora_files:
    # Lấy file safetensors lớn nhất (thường là file final)
    latest_lora = os.path.join(OUTPUT_DIR, lora_files[0])
    pipe.load_lora_weights(latest_lora)
    print(f"🔹 Đã nạp LoRA: {latest_lora}")
else:
    # Fallback nếu dùng bin
    pipe.load_lora_weights(OUTPUT_DIR)

# Tối ưu
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe.enable_xformers_memory_efficient_attention()

# Cấu hình Prompt
PROMPT = f"{TRIGGER_WORD}, woodblock print, traditional vietnamese folk art, textured Do paper, bold outlines, flat colors, rustic"
NEGATIVE_PROMPT = "photograph, photorealistic, 3d, shiny, glossy, blur, modern, western style, distorted"

# Xử lý ảnh
if os.path.exists(INPUT_IMAGE):
    init_image = Image.open(INPUT_IMAGE).convert("RGB").resize((512, 512))

    # Generate
    with torch.autocast("cuda"):
        result = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=init_image,
            strength=0.33,       # Đủ mạnh để đổi style
            guidance_scale=8.0,
            num_inference_steps=50
        ).images[0]

    # Lưu và hiển thị
    save_path = os.path.join(FINAL_IMG_DIR, "DongHo_Result.png")
    result.save(save_path)

    print(f"\n🎉 HOÀN THÀNH! Ảnh đã lưu tại: {save_path}")
    from IPython.display import display
    display(result)
else:
    print(f"❌ Không tìm thấy file ảnh đầu vào: {INPUT_IMAGE}")