import torch
from diffusers import UNet2DModel, DDPMScheduler
from safetensors.torch import load_file  # ← 关键
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1) 模型结构必须与训练时一致
model = UNet2DModel(
    sample_size=32,
    in_channels=3,
    out_channels=3,
    layers_per_block=2,
    block_out_channels=(64, 128, 128, 256),
    down_block_types=("DownBlock2D","DownBlock2D","AttnDownBlock2D","AttnDownBlock2D"),
    up_block_types=("AttnUpBlock2D","AttnUpBlock2D","UpBlock2D","UpBlock2D"),
).to(device)

# 2) 用 safetensors 的 API 读权重
state_dict = load_file(r"D:\DeskTop\Diffusion_Practice\my_ddpm_model\diffusion_pytorch_model.safetensors")
model.load_state_dict(state_dict, strict=True)
model.eval()

# 3) 从同一文件夹恢复 scheduler（你之前 save_pretrained 到这个文件夹的话）
noise_scheduler = DDPMScheduler.from_pretrained(
    r"D:\DeskTop\Diffusion_Practice\my_ddpm_model"
)

# **重要**：推理前设定时间步数
noise_scheduler.set_timesteps(50)  # 例如 50 步，可按需调整

# 4) 采样循环
import torch.nn.functional as F
sample = torch.randn(8, 3, 32, 32, device=device)

for t in noise_scheduler.timesteps:
    with torch.no_grad():
        # diffusers 的 UNet 期望 timestep 是张量或标量都可，这里给标量 int64 即可
        residual = model(sample, t).sample
    step_output = noise_scheduler.step(residual, t, sample)
    sample = step_output.prev_sample

# 5) 显示
from torchvision.utils import make_grid
import numpy as np
from PIL import Image

def show_images(x):
    x = x * 0.5 + 0.5
    grid = make_grid(x)
    grid = (grid.detach().cpu().permute(1,2,0).clamp(0,1).numpy()*255).astype(np.uint8)
    return Image.fromarray(grid)

img = show_images(sample)
plt.imshow(img); plt.axis("off"); plt.show()
