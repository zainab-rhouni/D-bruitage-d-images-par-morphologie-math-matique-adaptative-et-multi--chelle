import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

def bruiter(img, type_, niveau, seed=42):
    """img : uint8 en niveaux de gris. type_ : 'gauss' (niveau = sigma) ou 'sp' (niveau = densité)."""
    rng = np.random.default_rng(seed)
    if type_ == "gauss":
        return np.clip(img + rng.normal(0, niveau, img.shape), 0, 255).round().astype(np.uint8)
    if type_ == "sp":
        out, r = img.copy(), rng.random(img.shape)
        out[r < niveau / 2], out[r > 1 - niveau / 2] = 0, 255
        return out
    raise ValueError("type_ doit valoir 'gauss' ou 'sp'")

def evaluer(ref, res):
    return psnr(ref, res, data_range=255), ssim(ref, res, data_range=255)
