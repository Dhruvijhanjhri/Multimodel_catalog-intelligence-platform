import open_clip
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading shared OpenCLIP model...")
print("Device:", DEVICE)

clip_model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)

clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")

clip_model = clip_model.to(DEVICE)
clip_model.eval()

print("Shared OpenCLIP model loaded successfully.")
