# EHK-SCCI V2.2 : note de dépôt et diagnostic STAR / BRAHMS

**Statut : Gate 0 : diagnostic préliminaire.** Aucune validation de l'action complète
S_EHK ni de la densité de bord L_B n'est revendiquée. Code et fichiers de ce dépôt : licence MIT
(voir `LICENSE`). Texte de la note de dépôt (METRICS-ONLY) : CC-BY-4.0.

**Auteur :** NOUR KAYAD Mohamed — Ministère de l'Éducation nationale et de la Formation professionnelle (MENFOP), République de Djibouti  
**ORCID :** 0009-0002-1443-7599 — **E-mail :** mnkr20232030@gmail.com

## Contenu

| Fichier | Rôle |
|---|---|
| `ehk_scci_hepdata_check.py` | Ajustements de forme et d'évolution en énergie, comparaison M0/M1/M2, test H9, extrapolation |
| `star_bes1_p_pbar_0-5.csv` | Cinq points STAR BES-I (p, p̄, Au+Au 0-5 %, \|y\|<0,1) |
| `CITATION.cff` | Métadonnées de citation |
| `LICENSE` | Licence MIT |

## Modèle

- Distribution : `Y(y) = A exp[-α_B (y_b - |y|)]`, avec `y_b = arccosh(√s_NN / (2 m_N))`, `m_N = 0,938 GeV`.
- Loi postulée (non déduite de l'action) : `α_B(y_b) = α_B,0 (y_b,0 / y_b)^(p/2)`, p ∈ ℝ.
- M0 : p = 0. M1 : p libre, borné à [-5, 5]. M2 : p = 2 (Y(0) constant en énergie).
- A est supposé indépendant de l'énergie (hypothèse non testée ici).

## Données

- STAR BES-I : tableau 6 de arXiv:1701.07065 (HEPData `ins1510593`), 0-5 %, \|y\|<0,1, 7,7 à 39 GeV.
  Erreurs publiées (stat+syst). Convention de feed-down non vérifiée.
- BRAHMS : nucl-ex/0312023 (HEPData `ins636579`), Au+Au 0-5 %, 200 GeV.
  dN/dy net-proton à y = 0 (6,4 ± 0,4 stat ± 1,0 syst) et y = 3 (12,4 ± 0,3 stat ± 3,2 syst), sans correction de feed-down.

## Reproduction

```bash
pip install numpy scipy pyyaml
python ehk_scci_hepdata_check.py --demo
for rho in 0 1; do
  python ehk_scci_hepdata_check.py --pp-csv star_bes1_p_pbar_0-5.csv --rho $rho --s0 39 --extrap-sqrts 200
done
```

## Résultats exploratoires

| Test | ρ = 0 | ρ = 1 |
|---|---|---|
| α(M0) | 0,646 ± 0,104 | 0,661 ± 0,084 |
| p (M1) | -1,4 ± 4,1 | -1,8 ± 3,4 |
| ΔBIC(M1-M0) | +1,5 | +1,4 |
| ΔBIC(M2-M0) | +38,2 | +61,2 |
| Y(0) extrapolé à 200 GeV (M0) | 6,7 (+2,1/-1,6) | 6,4 (+1,5/-1,2) |

- M2 est rejeté ; M0 et M1 ne sont pas distingués (M0 retenu par parcimonie).
- Tension H9 préliminaire (~3σ) entre α_shape ≈ 0,22 ± 0,10 (deux points BRAHMS) et α(M0) ≈ 0,65.

## Limites

- Cinq points, erreurs de 10 à 17 % dominées par les systématiques ; corrélation p/p̄ encadrée par ρ ∈ [0, 1].
- H9 repose sur deux points et sur une extrapolation de 39 à 200 GeV ; les conventions diffèrent entre expériences.
- L'extrapolation sous M1 n'est pas fiable (p trop peu contraint).
- Règle de non-sauvetage : si H9 se confirme avec des spectres complets, l'ansatz factorisé est réputé réfuté ; toute extension relève d'une V3 testée sur données indépendantes.
