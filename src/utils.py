import torch
from sklearn.metrics import accuracy_score

def get_device():
    if torch.cuda.is_available():
        print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   cuDNN version: {torch.backends.cudnn.version()}")
        return torch.device("cuda")
    else:
        print("⚠️ CUDA not available — using CPU")
        return torch.device("cpu")

def save_checkpoint(model, path="models/best_model.pt"):
    torch.save(model.state_dict(), path)

def evaluate_accuracy(model, dataloader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            pred = out.argmax(1)
            preds += pred.cpu().tolist()
            labels += y.cpu().tolist()
    acc = accuracy_score(labels, preds)
    return acc
