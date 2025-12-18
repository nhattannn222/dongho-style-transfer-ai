import os
import time
import torch
from flask import Flask, render_template, request, jsonify
from diffusers import StableDiffusionImg2ImgPipeline, LCMScheduler
from PIL import Image

app = Flask(__name__)

# ===== CẤU HÌNH =====
UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
LORA_FILE = 'pytorch_lora_weights.safetensors' # File LoRA Đông Hồ

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ===== ĐỊNH NGHĨA CÁC CHẾ ĐỘ VẼ (MODES) =====
# Tại đây chúng ta quy định cách Model sử dụng Adapter
GENERATION_MODES = {
    "mix": {
        "name": "Kết hợp (Khuyên dùng)",
        "desc": "Cân bằng giữa nét vẽ gốc và phong cách Đông Hồ (LoRA 0.8)",
        "adapters": ["lcm", "style"],
        "weights": [1.0, 0.8] # LCM giữ nguyên, LoRA giảm nhẹ để ảnh tự nhiên
    },
    "full_lora": {
        "name": "Full LoRA (Đậm chất)",
        "desc": "Ép phong cách Đông Hồ mạnh nhất có thể (LoRA 1.0)",
        "adapters": ["lcm", "style"],
        "weights": [1.0, 1.0] # LCM giữ nguyên, LoRA bật tối đa
    },
    "sd_only": {
        "name": "Chỉ dùng SD (Prompt)",
        "desc": "Chỉ dùng câu lệnh mô tả, không dùng file LoRA",
        "adapters": ["lcm"], 
        "weights": [1.0] # Chỉ bật LCM để chạy nhanh, TẮT style adapter
    }
}

# ===== LOAD MODEL =====
print("🔄 Đang khởi tạo Model...")
model_id = "runwayml/stable-diffusion-v1-5"
lcm_lora_id = "latent-consistency/lcm-lora-sdv1-5"

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    model_id, dtype=torch.float32, use_safetensors=True, safety_checker=None
)

# 1. Load LCM
print("⚡ Đang load LCM...")
pipe.load_lora_weights(lcm_lora_id, adapter_name="lcm")

# 2. Load Style LoRA
if os.path.exists(LORA_FILE):
    print(f"🎨 Đang nạp {LORA_FILE}...")
    pipe.load_lora_weights(LORA_FILE, adapter_name="style")
else:
    print("⚠️ Không tìm thấy file LoRA. Chế độ LoRA/Mix sẽ không hoạt động đúng.")

# 3. Setup Scheduler
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.to("cpu")
pipe.enable_attention_slicing()

# Prompt chung cho tất cả các chế độ (vẫn cần Trigger Word để SD hiểu)
STYLE_PROMPT = """
dongho style, woodblock print, traditional vietnamese folk art,
textured Do paper, bold black outlines, thick lines,
flat colors, limited natural color palette (red, yellow, green, black),
rustic, cultural heritage, 2D flat perspective
"""

NEGATIVE_PROMPT = """
photograph, photorealistic, 3d render, shiny, glossy,
blur, bokeh, deformed, ugly, bad anatomy, modern architecture,
western style, anime, cartoon, cgi
"""

@app.route('/')
def index():
    # Truyền danh sách Modes sang HTML
    return render_template('index.html', modes=GENERATION_MODES)

@app.route('/transform', methods=['POST'])
def transform():
    if 'file' not in request.files: return jsonify({'error': 'Thiếu file'}), 400
    
    file = request.files['file']
    mode_key = request.form.get('mode', 'mix') # Mặc định là Mix
    
    if mode_key not in GENERATION_MODES:
        return jsonify({'error': 'Chế độ không hợp lệ'}), 400
        
    mode_config = GENERATION_MODES[mode_key]
    
    try:
        # Xử lý ảnh đầu vào
        timestamp = int(time.time())
        filename_input = f"input_{timestamp}.jpg"
        path_input = os.path.join(UPLOAD_FOLDER, filename_input)
        
        image = Image.open(file).convert("RGB")
        image = image.resize((512, 512))
        image.save(path_input)

        print(f"🎨 Đang vẽ chế độ: {mode_config['name']}...")
        start_time = time.time()

        # ===== QUAN TRỌNG: SET ADAPTER THEO CHẾ ĐỘ ĐÃ CHỌN =====
        # Kiểm tra nếu dùng LoRA/Mix mà file LoRA chưa load thì fallback về SD
        adapters_to_use = mode_config['adapters']
        weights_to_use = mode_config['weights']
        
        if "style" in adapters_to_use and not os.path.exists(LORA_FILE):
            print("⚠️ File LoRA thiếu, chuyển về chế độ SD Only")
            adapters_to_use = ["lcm"]
            weights_to_use = [1.0]

        pipe.set_adapters(adapters_to_use, adapter_weights=weights_to_use)
        # =========================================================

        result = pipe(
            prompt=STYLE_PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=image,
            strength=float(request.form.get('strength', 0.65)),
            guidance_scale=1.5,
            num_inference_steps=6,
        ).images[0]

        process_time = round(time.time() - start_time, 2)
        
        filename_output = f"dongho_{mode_key}_{timestamp}.png"
        path_output = os.path.join(OUTPUT_FOLDER, filename_output)
        result.save(path_output)

        return jsonify({
            'status': 'success',
            'output_url': f"/{path_output}",
            'time': process_time,
            'mode_name': mode_config['name']
        })

    except Exception as e:
        print(f"Lỗi: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)