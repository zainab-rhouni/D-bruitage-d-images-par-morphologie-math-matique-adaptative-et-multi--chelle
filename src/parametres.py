"""Étude du paramètre l (taille de fenêtre) de Treece : 1re image de chaque contexte, bruit gaussien."""
import pandas as pd
import matplotlib.pyplot as plt
import treece_complet as tc
from comparaison import CONTEXTES, DATA, SORTIE, lire_gris
from common import bruiter, evaluer

lignes = []
for l in [7, 9, 13]:
    tc.L = l
    tc.bitonic_x.__defaults__ = (False, l, tc.C_CENTILE)
    for dossier, ctx in CONTEXTES.items():
        ref = lire_gris(sorted((DATA / dossier).glob("*.png"))[0])
        for sigma in [10, 25, 50]:
            p, s = evaluer(ref, tc.treece(bruiter(ref, "gauss", sigma)))
            lignes.append([l, ctx, sigma, p, s]); print(l, ctx, sigma, round(p, 2), round(s, 3))

SORTIE.mkdir(parents=True, exist_ok=True)
d = pd.DataFrame(lignes, columns=["l", "contexte", "sigma", "psnr", "ssim"])
d.to_csv(SORTIE / "parametres.csv", index=False)
d.groupby(["l", "sigma"])["psnr"].mean().unstack().plot(marker="o")
plt.ylabel("PSNR (dB)"); plt.title("Treece : effet de l"); plt.grid(True)
plt.savefig(SORTIE / "parametres.png", dpi=150)
