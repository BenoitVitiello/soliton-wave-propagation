# Des solitons au service des fibres optiques

Comment transmettre une impulsion lumineuse dans une fibre optique sans qu’elle s’étale ?

Pour mon TIPE, j’ai simulé la propagation d’un soliton fondamental avec la méthode de Fourier à pas fractionné (SSFM). Pour une puissance crête de 61 mW dans la fibre étudiée, l’effet Kerr compense la dispersion chromatique. Après **3,86 km** sans pertes, les courbes d’entrée et de sortie se superposent presque.

<p align="center">
  <img src="results/18-impulsion.png" width="48%" alt="Figure 18 — Impulsions initiale et finale superposées">
  <img src="results/19-chirp.png" width="48%" alt="Figure 19 — Évolution du chirp résiduel au cours de la propagation">
  <br>
  <img src="results/20-evolution-2d.png" width="48%" alt="Figure 20 — Évolution de la puissance en échelle logarithmique">
  <img src="results/21-evolution-3d.png" width="48%" alt="Figure 21 — Représentation du soliton en trois dimensions">
</p>

*Figures 18 à 21 de mon TIPE (2024–2025). Le faible chirp visible en haut à droite provient de la discrétisation numérique.*

## Lancer la simulation

Ces commandes s’exécutent à la racine du projet avec Python 3.11.

```bash
python -m pip install -r requirements.txt
python main.py
```

Le script enregistre les quatre tracés dans `outputs/`. Les paramètres de la fibre et de l’impulsion se trouvent dans [main.py](main.py).

La commande `python main.py --full` ajoute les spectres et les essais sur l’impulsion gaussienne, avec les pertes, la dispersion et l’effet Kerr étudiés séparément.
