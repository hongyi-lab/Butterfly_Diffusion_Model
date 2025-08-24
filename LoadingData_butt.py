import os
os.environ["DIFFUSERS_SKIP_QUANTIZATION"] = "1"      # 跳过 diffusers 的量化模块
os.environ["ACCELERATE_DISABLE_TORCH_DEVICE_MESH"] = "1"  # 让 accelerate 不用 device_mesh
import torch, numpy as np, torchvision
from diffusers import DDPMScheduler, UNet2DModel
from datasets import load_dataset, Image as HFImage
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import torch.nn.functional as F

# ========= 基本设置 =========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device =", device)

def show_images(x):
    """把一批 [-1,1] 张量拼成网格并转成 PIL 方便 plt.imshow"""
    x = x * 0.5 + 0.5
    grid = torchvision.utils.make_grid(x)
    grid = (grid.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
    return Image.fromarray(grid)

# ========= 数据集 =========
ds = load_dataset("huggan/smithsonian_butterflies_subset", split="train")
ds = ds.cast_column("image", HFImage())

image_size, batch_size = 32, 64
preprocess = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

def transform(examples):
    imgs = [preprocess(img.convert("RGB")) for img in examples["image"]]
    return {"images": imgs}

ds.set_transform(transform)
loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)

# ========= 第②步：加噪调度器(用于可视化) & 曲线 =========
noise_sched_viz = DDPMScheduler(
    num_train_timesteps=250,
    beta_start=1e-4,
    beta_end=2e-2,
    beta_schedule="linear",
    prediction_type="epsilon",
)

T_viz = noise_sched_viz.config.num_train_timesteps  # ✅ 不再直接访问属性
alphas_cumprod = noise_sched_viz.alphas_cumprod.cpu().numpy()

plt.figure(dpi=160)
plt.plot(np.sqrt(alphas_cumprod), label=r"$\sqrt{\bar{\alpha}_t}$")
plt.plot(np.sqrt(1.0 - alphas_cumprod), label=r"$\sqrt{1-\bar{\alpha}_t}$")
plt.xlabel("t"); plt.ylabel("value"); plt.legend(); plt.tight_layout(); plt.show()

# ========= 第③步：前向加噪可视化 =========
xb = next(iter(loader))["images"][:8].to(device)

timesteps = torch.linspace(0, T_viz - 1, xb.size(0)).long().to(device)  # ✅ 使用 config 取 T
# timesteps = torch.full((xb.size(0),), 100, dtype=torch.long, device=device)  # 固定强度示例

noise = torch.randn_like(xb)
noisy_xb = noise_sched_viz.add_noise(xb, noise, timesteps)

plt.figure(dpi=140); plt.title("x0 (clean)")
plt.imshow(show_images(xb)); plt.axis("off"); plt.tight_layout(); plt.show()

plt.figure(dpi=140); plt.title("x_t (noisy)")
plt.imshow(show_images(noisy_xb)); plt.axis("off"); plt.tight_layout(); plt.show()

# ========= 第③步后：UNet 模型 & 一次前向 =========
model = UNet2DModel(
    sample_size=image_size,
    in_channels=3,
    out_channels=3,
    layers_per_block=2,
    block_out_channels=(64, 128, 128, 256),
    down_block_types=("DownBlock2D","DownBlock2D","AttnDownBlock2D","AttnDownBlock2D"),
    up_block_types=("AttnUpBlock2D","AttnUpBlock2D","UpBlock2D","UpBlock2D"),
).to(device)

with torch.no_grad():
    pred_noise = model(noisy_xb, timesteps).sample
print("pred_noise shape:", pred_noise.shape)
print("demo loss (no-backprop):", float(F.mse_loss(pred_noise, noise)))

# ========= 第④步：训练循环（使用 cosine 调度器） =========
noise_sched_train = DDPMScheduler(
    num_train_timesteps=1000,
    beta_schedule="squaredcos_cap_v2",
    prediction_type="epsilon",
)
T_train = noise_sched_train.config.num_train_timesteps  # ✅ 使用 config 取 T

optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4)
model.train()

losses = []
num_epochs = 30

for epoch in range(num_epochs):
    running = 0.0
    for step, batch in enumerate(loader):
        clean_images = batch["images"].to(device)      # x0 ∈ [-1,1]
        noise = torch.randn_like(clean_images)         # ε ~ N(0, I)
        bs = clean_images.size(0)
        timesteps = torch.randint(0, T_train, (bs,), device=device).long()  # ✅ 使用 T_train

        noisy_images = noise_sched_train.add_noise(clean_images, noise, timesteps)

        optimizer.zero_grad(set_to_none=True)
        noise_pred = model(noisy_images, timesteps).sample
        loss = F.mse_loss(noise_pred, noise)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        running += loss.item()

    avg = running / (step + 1)
    print(f"Epoch {epoch+1}/{num_epochs}  |  loss: {avg:.4f}")

# ========= 损失曲线 =========
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].plot(losses); axs[0].set_title("loss")
axs[1].plot(losses); axs[1].set_yscale("log"); axs[1].set_title("loss (log)")
plt.tight_layout(); plt.show()

save_dir = "./my_ddpm_model"
model.save_pretrained(save_dir)
noise_sched_train.save_pretrained(save_dir)

print(f"模型和调度器已保存到: {save_dir}")