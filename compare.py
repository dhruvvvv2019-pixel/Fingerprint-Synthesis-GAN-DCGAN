import pandas as pd
import numpy as np
from metrics import *

real = load_images("dataset/real")
gan = load_images("outputs/gan")
dcgan = load_images("outputs/dcgan")

def evaluate(real, fake):
    scores = np.concatenate([np.ones(len(real)), np.zeros(len(fake))])
    preds = np.concatenate([real.mean(axis=(1,2)), fake.mean(axis=(1,2))])

    return [
        compute_ssim(real,fake),
        compute_msssim(real,fake),
        compute_is(fake),
        compute_fid(real,fake),
        compute_swd(real,fake),
        compute_mhd(real,fake),
        compute_pearson(real,fake),
        compute_mhd(real,fake),
        compute_iou(real,fake),
        compute_eer(preds,scores),
        compute_hter(preds,scores),
        compute_auc(preds,scores)
    ]

gan_vals = evaluate(real, gan)
dcgan_vals = evaluate(real, dcgan)

metrics = ["SSIM","MS-SSIM","IS","FID","SWD","NormHam","Pearson","MHD","IoU","EER","HTER","AUC"]

df = pd.DataFrame({
    "Metric": metrics,
    "GAN": gan_vals,
    "DCGAN": dcgan_vals
})

print(df)
df.to_csv("comparison.csv", index=False)