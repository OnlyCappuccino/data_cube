from huggingface_hub import snapshot_download

# 下载整个仓库到本地的 clip-vit-base-patch32 文件夹
model_path = snapshot_download(
    repo_id="openai/clip-vit-base-patch32", 
    local_dir="./clip-vit-base-patch32"
)

print(f"模型已下载至: {model_path}")