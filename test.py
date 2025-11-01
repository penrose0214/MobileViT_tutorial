import torch
from PIL import Image
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
import json, urllib.request

# 1) 모델 + 전처리(모델 전용 설정)
model = timm.create_model('mobilevit_s', pretrained=True).eval()
config = resolve_data_config({}, model=model)
transform = create_transform(**config)

# 2) 입력
img = Image.open('ocean_trash.jpg').convert('RGB')
x = transform(img).unsqueeze(0)

# 3) 추론
with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)
    conf, idx = probs.topk(5, dim=1)

# 4) 라벨 로딩 (HF JSON → 실패 시 Torch Hub txt로 폴백)
def load_labels():
    try:
        url = "https://huggingface.co/datasets/huggingface/label-files/resolve/main/imagenet-1k-id2label.json"
        j = json.loads(urllib.request.urlopen(url, timeout=10).read().decode("utf-8"))
        return [j[str(i)] for i in range(1000)]
    except Exception:
        url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
        return urllib.request.urlopen(url, timeout=10).read().decode("utf-8").splitlines()

labels = load_labels()

# 5) 출력
for i in range(5):
    k = idx[0, i].item()
    print(f"{labels[k]:20s} : {conf[0, i].item()*100:.2f}%")

