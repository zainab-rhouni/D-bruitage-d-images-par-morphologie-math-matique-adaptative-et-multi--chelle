# Débruitage d'images par morphologie mathématique adaptative et multi-échelle

Mini-projet, Traitement d'images avancé (Master IA).

## Articles
- Treece, 2022 (Zainab) : https://doi.org/10.1109/TIP.2022.3164532
- Zhang et al., 2024 (Abd lkrim) : https://doi.org/10.31577/cai_2024_2_317
- Tan & Qin, 2022 (Abd lkrim) : https://doi.org/10.1504/IJITM.2022.126701

## Utilisation
    pip install -r requirements.txt
    python src/comparaison.py --test
    python src/comparaison.py
    python src/parametres.py

Données dans `DataTest/`, résultats dans `resultats/`. Ne pas modifier `src/common.py`.

`treece_complet.py` est une réimplémentation d'après l'article (niveaux de gris), avec des choix d'interprétation.
