import torch
import numpy as np
import os
from PIL import Image
from torchvision import transforms, models
from scipy.linalg import sqrtm
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import roc_curve, auc
from scipy.stats import wasserstein_distance, pearsonr
from pytorch_msssim import ms_ssim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_images(path):
    imgs = []
    for f in os.listdir(path):
        if f.lower().endswith((".png",".jpg",".jpeg",".bmp")):
            img = Image.open(os.path.join(path,f)).convert("L").resize((64,64))
            imgs.append(np.array(img)/255.0)
    return np.array(imgs)

inception = models.inception_v3(pretrained=True, transform_input=False).to(device)
inception.fc = torch.nn.Identity()
inception.eval()

transform_inception = transforms.Compose([
    transforms.Resize((299,299)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def to_rgb(img):
    return np.stack([img,img,img], axis=2)

def get_features(images):
    feats = []
    with torch.no_grad():
        for img in images:
            img = to_rgb(img)
            x = transform_inception(Image.fromarray((img*255).astype(np.uint8))).unsqueeze(0).to(device)
            f = inception(x)
            feats.append(f.cpu().numpy().flatten())
    return np.array(feats)

def compute_fid(real, fake):
    fr = get_features(real)
    ff = get_features(fake)
    mu1, mu2 = fr.mean(axis=0), ff.mean(axis=0)
    s1, s2 = np.cov(fr, rowvar=False), np.cov(ff, rowvar=False)
    covmean = sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(np.sum((mu1 - mu2)**2) + np.trace(s1 + s2 - 2*covmean))

def compute_is(fake, splits=10):
    preds = []
    with torch.no_grad():
        for img in fake:
            img = to_rgb(img)
            x = transform_inception(Image.fromarray((img*255).astype(np.uint8))).unsqueeze(0).to(device)
            logits = inception(x)
            p = torch.softmax(logits, dim=1).cpu().numpy()
            preds.append(p[0])
    preds = np.array(preds)
    scores = []
    N = preds.shape[0]
    for i in range(splits):
        part = preds[i * N // splits:(i+1) * N // splits]
        py = np.mean(part, axis=0)
        kl = part * (np.log(part + 1e-10) - np.log(py + 1e-10))
        scores.append(np.exp(np.mean(np.sum(kl, axis=1))))
    return float(np.mean(scores))

def compute_ssim(real, fake):
    scores = []
    for r in real:
        for f in fake:
            scores.append(ssim(r, f, data_range=1))
    return float(np.mean(scores))

def compute_msssim(real, fake):
    import torch.nn.functional as F
    min_len = min(len(real), len(fake))
    real_t = torch.tensor(real[:min_len]).unsqueeze(1).float()
    fake_t = torch.tensor(fake[:min_len]).unsqueeze(1).float()
    real_t = F.interpolate(real_t, size=(256, 256), mode='bilinear', align_corners=False)
    fake_t = F.interpolate(fake_t, size=(256, 256), mode='bilinear', align_corners=False)
    return float(ms_ssim(real_t, fake_t, data_range=1.0, size_average=True).item())

def extract_patches(images, patch_size=7):
    patches = []
    for img in images:
        h, w = img.shape
        for i in range(0, h-patch_size, patch_size):
            for j in range(0, w-patch_size, patch_size):
                patches.append(img[i:i+patch_size, j:j+patch_size].flatten())
    return np.array(patches)

def compute_swd(real, fake):
    pr = extract_patches(real)
    pf = extract_patches(fake)
    dims = min(128, pr.shape[1])
    distances = []
    for _ in range(32):
        proj = np.random.randn(dims)
        proj /= np.linalg.norm(proj)
        r_proj = pr[:,:dims] @ proj
        f_proj = pf[:,:dims] @ proj
        distances.append(wasserstein_distance(r_proj, f_proj))
    return float(np.mean(distances))

def binarize(img):
    return img > 0.5

def compute_mhd(real, fake):
    real_bin = [binarize(r) for r in real]
    fake_bin = [binarize(f) for f in fake]
    distances = []
    for r in real_bin:
        for f in fake_bin:
            distances.append(np.mean(r != f))
    return float(np.mean(distances))

def compute_pearson(real, fake):
    min_len = min(len(real), len(fake))
    return float(pearsonr(real[:min_len].flatten(), fake[:min_len].flatten())[0])

def compute_iou(real, fake):
    scores = []
    for r in real:
        for f in fake:
            rb = r > 0.5
            fb = f > 0.5
            inter = np.logical_and(rb, fb).sum()
            union = np.logical_or(rb, fb).sum()
            scores.append(inter / (union + 1e-10))
    return float(np.mean(scores))

def compute_eer(scores, labels):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float(fpr[idx])

def compute_hter(scores, labels):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    far = fpr[idx]
    frr = fnr[idx]
    return float((far + frr) / 2)

def compute_auc(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(auc(fpr, tpr))