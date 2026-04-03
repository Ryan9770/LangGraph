import torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel, EulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

# 1. 모델 설정 및 로드
base = "stabilityai/stable-diffusion-xl-base-1.0"
repo = "ByteDance/SDXL-Lightning"
ckpt = "sdxl_lightning_4step_unet.safetensors" 

unet = UNet2DConditionModel.from_config(base, subfolder="unet").to("cuda", torch.float16)
unet.load_state_dict(load_file(hf_hub_download(repo, ckpt), device="cuda"))
pipe = StableDiffusionXLPipeline.from_pretrained(base, unet=unet, torch_dtype=torch.float16, variant="fp16").to("cuda")

# 2. 스케줄러 설정
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")

# 3. 프롬프트 및 네거티브 프롬프트 설정
prompt = "A high-quality, game character like starcraft in Earth Union, spaceship, 8k resolution, highly detailed"

# Lightning에서 네거티브 효과를 보려면 guidance_scale을 1.0 이상으로 줘야 합니다.
negative_prompt = "blurry, low quality, distorted, deformed, text, watermark, plastic, cartoon, anime"

# 4. 이미지 생성
# guidance_scale을 1.0~1.5 사이에서 조절해 보세요. (너무 높으면 이미지가 타버립니다)
image = pipe(
    prompt=prompt, 
    negative_prompt=negative_prompt,
    num_inference_steps=4, 
    guidance_scale=1.2, 
    width=1024,
    height=1024
).images[0]

image.save("output_with_negative.png")
print("Saved: output_with_negative.png")