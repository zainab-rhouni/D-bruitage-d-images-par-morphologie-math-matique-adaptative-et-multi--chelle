"""Treece 2022, Bitonic MX (niveaux de gris). Placer les images choisies dans images_test/<contexte>/
puis lancer : python treece_complet.py      (common.py doit être dans le même dossier)"""
import csv, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter, convolve
from scipy.special import erf
from skimage import io, color, util
from common import bruiter, evaluer

L, NIVEAUX_PYRAMIDE, C_CENTILE = 9, 5, 0.08
BRUITS = {"gauss": [10, 25, 50], "sp": [0.05, 0.10, 0.20]}

# ---------- outils ----------
def estimer_sigma(x):                      # méthode d'Immerkaer (choix personnel, bruit gaussien)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])
    return np.sqrt(np.pi / 2) * np.abs(convolve(x, k)[1:-1, 1:-1]).mean() / 6

def dec(a, dy, dx):                        # dec(a)[x] = a[x + y]
    return np.roll(a, (-dy, -dx), (0, 1))

def poids_anisotropes(x, offs, l, alpha=0.6):              # éq. 8-10
    gy, gx = np.gradient(gaussian_filter(x, 1))
    jxx, jyy, jxy = (gaussian_filter(v, 2) for v in (gx*gx, gy*gy, gx*gy))
    gamma = np.hypot(jxx - jyy, 2*jxy) / (jxx + jyy + 1e-9)
    phi = 0.5*np.arctan2(2*jxy, jxx - jyy) + np.pi/2
    s = 0.21*l
    def terme(dy, dx):
        d = np.hypot(dy, dx) * np.sin(np.arctan2(dy, dx) - phi)
        return (d*gamma/alpha)**2 + 1                       # interprétation de l'éq. 9
    return [np.exp(-(dy*dy + dx*dx)/(2*s*s)) / (terme(dy, dx) * dec(terme(-dy, -dx), dy, dx))
            for dy, dx in offs]

def lisser(a, W, offs):
    num = den = 0
    for w, o in zip(W, offs):
        num = num + w*dec(a, *o); den = den + w
    return num/den

def centile(V, M, c):
    S = np.sort(np.where(M, V, np.inf), axis=0)
    i = np.rint(c*(M.sum(0) - 1)).astype(int)
    return np.take_along_axis(S, i[None], 0)[0]

# ---------- filtre bitonique adaptatif sur un niveau ----------
def bitonic_x(img, t, niveau, f_fixe=False, l=L, c=C_CENTILE):
    p = 2*l; r = l//2
    x = np.pad(img, p, mode="reflect")
    offs = [(dy, dx) for dy in range(-r, r+1) for dx in range(-r, r+1)]
    W = poids_anisotropes(x, offs, l)
    g = lisser(x, W, offs)                                  # image guide
    mini, maxi = minimum_filter(x, l), maximum_filter(x, l) # éq. 11-13
    rg, mg = maxi - mini, np.minimum(x - mini, maxi - x)
    fp = np.ones_like(x) if f_fixe else np.interp(rg/t, [1, 1.6], [1.5, 0.67])
    f = np.where((fp < 1) & (mg/t < 0.67), 1 - (mg/t)/0.67*(1 - fp), fp)
    tg = f*t                                                # adaptation au gris
    tsgp = (2/(np.sqrt(np.pi)*l) if niveau == 1 else 0.5) * f*tg      # éq. 16
    rv, rt = np.abs(x - g), (tg + tsgp)/2                   # éq. 17
    tsg = tsgp/erf(0.025*l) + np.where(rv < rt, 0, 2*(rv - rt))

    M = np.stack([(np.abs(dec(x, *o) - x) <= tg) & (np.abs(dec(g, *o) - g) <= tsg) for o in offs])
    V = np.stack([dec(x, *o) for o in offs])
    bas, haut = centile(V, M, c), centile(V, M, 1-c)
    Mi = np.stack([dec(M[-1-k], *o) for k, o in enumerate(offs)])     # masque inverse
    O = centile(np.stack([dec(bas, *o) for o in offs]), Mi, 1-c)      # ouverture robuste
    C = centile(np.stack([dec(haut, *o) for o in offs]), Mi, c)       # fermeture robuste
    eO, eC = np.abs(lisser(x - O, W, offs)), np.abs(lisser(C - x, W, offs))
    wO, wC = eO**3, eC**3
    somme = wO + wC                      # zone uniforme : somme quasi nulle
    b = np.where(somme > 1e-12, (wO*(C - eC) + wC*(O + eO)) / np.maximum(somme, 1e-12), (O + C)/2)
    return b[p:-p, p:-p]

# ---------- multi-échelle (figure 1) ----------
def matrice_reduction(n):                  # Catmull-Rom, taille n -> (n+1)//2
    R = np.zeros(((n + 1)//2, n))
    for i in range(len(R)):
        for k, w in zip(range(2*i - 1, 2*i + 3), (-1, 9, 9, -1)):
            j = -k - 1 if k < 0 else (2*n - k - 1 if k >= n else k)
            R[i, j] += w/16
    return R

def multi_echelle(a, t, niveau=1, f_fixe=False):
    suivant = 2/(np.sqrt(np.pi)*L)*t if niveau == 1 else t/2          # éq. 18
    b = bitonic_x(a, t, niveau, f_fixe)
    if niveau < NIVEAUX_PYRAMIDE and min(a.shape)//2 >= 2*L:
        Ry, Rx = matrice_reduction(a.shape[0]), matrice_reduction(a.shape[1])
        Py, Px = (R.T / R.T.sum(1, keepdims=True) for R in (Ry, Rx))
        petit = Ry @ b @ Rx.T
        traite = multi_echelle(petit, suivant, niveau + 1, f_fixe)
        b = b + Py @ (traite - petit) @ Px.T
    return bitonic_x(b.astype(np.float32), suivant, niveau, f_fixe).astype(np.float32)

def treece(img, sigma=None):
    x = img.astype(np.float32)
    sigma = max(estimer_sigma(x) if sigma is None else sigma, 1.0)
    snr = 10*np.log10(max(x.var() - sigma**2, 1)/sigma**2)
    k = float(np.clip(4 - 0.15*(snr - 22), 2.5, 4))         # bruit faible : règle choisie par nous
    return np.clip(multi_echelle(x, k*sigma, f_fixe=snr > 22), 0, 255).round().astype(np.uint8)

# ---------- programme principal ----------
def lire_gris(chemin):
    a = io.imread(chemin)
    if a.ndim == 3:
        a = color.rgb2gray(a[..., :3])
    a = util.img_as_ubyte(a)
    y, x = max(a.shape[0] - 512, 0)//2, max(a.shape[1] - 512, 0)//2
    return a[y:y+512, x:x+512]

def main(afficher=True):
    import matplotlib.pyplot as plt
    entree, sortie, communes = Path("images_test"), Path("images_debruitees"), Path("images_communes")
    ext = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    fichiers = sorted(f for f in entree.glob("*/*") if f.suffix.lower() in ext)
    if not fichiers:
        print("Aucune image : créez images_test/set12, images_test/satellite, images_test/medical"); return
    exemples = {}
    with open("resultats_treece.csv", "w", newline="") as fic:
        w = csv.writer(fic)
        w.writerow("methode contexte image bruit niveau psnr ssim temps".split())
        for chemin in fichiers:
            ctx, nom = chemin.parent.name, chemin.stem
            ref = lire_gris(chemin)
            (communes/ctx).mkdir(parents=True, exist_ok=True)
            io.imsave(communes/ctx/f"{nom}.png", ref, check_contrast=False)
            (sortie/ctx).mkdir(parents=True, exist_ok=True)
            for bruit, niveaux in BRUITS.items():
                for niv in niveaux:
                    b = bruiter(ref, bruit, niv)
                    t0 = time.perf_counter(); res = treece(b); duree = time.perf_counter() - t0
                    base = f"{nom}_{bruit}_{niv}"
                    io.imsave(sortie/ctx/f"{base}_bruitee.png", b, check_contrast=False)
                    io.imsave(sortie/ctx/f"{base}_debruitee.png", res, check_contrast=False)
                    psnr, ssim = evaluer(ref, res)
                    w.writerow(["treece", ctx, nom, bruit, niv, psnr, ssim, duree]); fic.flush()
                    print(ctx, nom, bruit, niv, f"PSNR={psnr:.2f} SSIM={ssim:.3f}")
                    if bruit == "gauss" and niv == 25:
                        exemples.setdefault(ctx, (ref, b, res))
    for ctx, images in exemples.items():
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
        for ax, im, titre in zip(axes, images, ("Originale", "Bruitée (σ=25)", "Débruitée")):
            ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.set_title(titre); ax.axis("off")
        fig.suptitle(ctx); fig.tight_layout()
        fig.savefig(sortie/f"comparaison_{ctx}.png", dpi=150)
    if afficher:
        plt.show()

if __name__ == "__main__":
    main()
