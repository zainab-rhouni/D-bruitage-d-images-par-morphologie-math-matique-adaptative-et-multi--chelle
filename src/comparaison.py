"""Bruit (common.py) -> débruitage classique et Treece -> images, CSV, tableaux et courbes.
    python src/comparaison.py --test    (1 image par dossier, pour vérifier)
    python src/comparaison.py           (tout le dataset)"""
import csv, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, gaussian_filter
from skimage import io, color
from common import bruiter, evaluer
from treece_complet import treece

QUI = "zainab"                       # le binôme met son nom ici
METHODES = {                         # ... et ses méthodes ici
    "median": lambda b: median_filter(b, size=3),
    "gaussien": lambda b: np.clip(gaussian_filter(b.astype(float), 1.0), 0, 255).round().astype(np.uint8),
    "treece": treece,
}
CONTEXTES = {"Satellite": "satellite", "set12": "set12", "Visible Human": "medical"}
BRUITS = {"gauss": [10, 25, 50], "sp": [0.05, 0.10, 0.20]}

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent if ICI.name == "src" else ICI
DATA, RESULTATS = RACINE / "DataTest", RACINE / "resultats"
SORTIE = RESULTATS / QUI

def lire_gris(chemin):
    a = io.imread(chemin)
    if a.ndim == 3:
        if a.shape[2] >= 3:
            a = np.round(color.rgb2gray(a[..., :3]) * 255)
        else:
            a = a[..., 0]                      # gris + transparence
    if a.max() > 255:                          # image 16 bits (fréquent en IRM)
        a = (a.astype(float) - a.min()) / (a.max() - a.min()) * 255
    a = np.clip(np.round(a), 0, 255).astype(np.uint8)
    y, x = max(a.shape[0] - 512, 0)//2, max(a.shape[1] - 512, 0)//2
    return a[y:y+512, x:x+512]

def planche(chemin, images, titres):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(images), figsize=(3.6*len(images), 4.2))
    for ax, im, titre in zip(axes, images, titres):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.set_title(titre, fontsize=10); ax.axis("off")
    fig.tight_layout(); fig.savefig(chemin, dpi=130); plt.close(fig)

def experiences(test):
    SORTIE.mkdir(parents=True, exist_ok=True)
    nom_csv = "essai.csv" if test else "resultats.csv"
    with open(SORTIE / nom_csv, "w", newline="") as fic:
        w = csv.writer(fic)
        w.writerow("methode contexte image bruit niveau psnr ssim temps".split())
        for dossier, ctx in CONTEXTES.items():
            fichiers = sorted((DATA / dossier).glob("*.png"))
            if not fichiers:
                print("Aucune image dans", DATA / dossier)
            for chemin in fichiers[:1] if test else fichiers:
                ref, nom = lire_gris(chemin), chemin.stem
                for bruit, niveaux in BRUITS.items():
                    for niv in niveaux:
                        base = f"{nom}_{bruit}_{niv}"
                        b = bruiter(ref, bruit, niv)
                        p, s = evaluer(ref, b)
                        images, titres = [ref, b], ["Originale", f"Bruitée\n{p:.2f} dB / {s:.3f}"]
                        for methode, f in METHODES.items():
                            t = time.perf_counter(); res = f(b.copy()); t = time.perf_counter() - t
                            p, s = evaluer(ref, res)
                            w.writerow([methode, ctx, nom, bruit, niv, p, s, t]); fic.flush()
                            images.append(res); titres.append(f"{methode}\n{p:.2f} dB / {s:.3f}")
                        planche(SORTIE / "comparaisons" / ctx / (base + ".png"), images, titres)
                        print(ctx, base, "ok")

def resume():
    """Réunit les resultats.csv de tous les membres (resultats/*/resultats.csv)."""
    fichiers = sorted(RESULTATS.glob("*/resultats.csv"))
    if not fichiers:
        return
    d = pd.concat([pd.read_csv(f) for f in fichiers]).drop_duplicates(["methode", "contexte", "image", "bruit", "niveau"])
    m = d.groupby(["contexte", "bruit", "niveau", "methode"])[["psnr", "ssim", "temps"]].mean()
    m.round(4).to_csv(RESULTATS / "resume_global.csv")
    for (ctx, bruit), g in m.reset_index().groupby(["contexte", "bruit"]):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, mesure in zip(axes, ["psnr", "ssim"]):
            for methode, h in g.groupby("methode"):
                ax.plot(h["niveau"], h[mesure], marker="o", label=methode)
            ax.set_xlabel("niveau de bruit"); ax.set_ylabel(mesure.upper()); ax.grid(True); ax.legend()
        fig.suptitle(f"{ctx} - {bruit}"); fig.tight_layout()
        (RESULTATS / "courbes").mkdir(exist_ok=True)
        fig.savefig(RESULTATS / "courbes" / f"{ctx}_{bruit}.png", dpi=150); plt.close(fig)

if __name__ == "__main__":
    test = "--test" in sys.argv
    experiences(test)
    if not test:
        resume()
    print("Terminé. Résultats dans", RESULTATS)