# Prédire et expliquer la satisfaction des utilisateurs de D17

Mini-projet de Programmation avancée en Python (MP2L, sujet 2) : prédire la satisfaction
d'un utilisateur de **D17 (La Poste Tunisienne)** à partir de ses réponses à un
questionnaire, et **expliquer chaque prédiction**.

Auteurs : Taha Mabrouk et Helmy Achour.

## Voir le site du projet

Le site présente les données, les modèles, l'explication des prédictions et un
**simulateur** qui recalcule la prédiction en direct.

1. Télécharger le dépôt : bouton vert **Code → Download ZIP**, puis extraire le dossier.
2. Ouvrir le fichier **`docs/site/index.html`** par un double-clic (Chrome, Edge ou Firefox).

Aucune installation n'est nécessaire : c'est une page HTML/CSS autonome.

## Contenu

```
data/processed/d17_clean.csv   données anonymisées (68 réponses)
models/d17_model.joblib        modèle entraîné (régression logistique)
src/                           code source Python
docs/site/index.html           site du projet
docs/Questionnaire_D17.pdf     questionnaire
docs/Compte_rendu_D17.pdf      compte rendu détaillé
docs/Validations_D17.pdf       diapositives des validations
```

## Exécuter le code (facultatif)

Python 3.14 sous Windows, depuis le dossier du projet :

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python src\explore.py    # statistiques et corrélations
.\.venv\Scripts\python src\model.py      # validation croisée, recrée models/d17_model.joblib
.\.venv\Scripts\python src\explain.py    # explication d'une prédiction
.\.venv\Scripts\python src\figures.py    # figures dans reports/figures
```

`src/clean.py` produit `d17_clean.csv` à partir de l'export brut du questionnaire, qui
n'est pas publié (il contient des commentaires libres non anonymisés).

## Résultats

| Modèle | Exactitude | F1 | ROC AUC |
|---|---|---|---|
| Référence (classe majoritaire) | 0,56 | 0,00 | 0,50 |
| **Régression logistique** (retenue) | **0,78** | **0,73** | **0,85** |
| Forêt aléatoire | 0,75 | 0,69 | 0,85 |

Validation croisée stratifiée 5 plis répétée 10 fois. La cible est binaire
(satisfait 4–5 / non satisfait 1–3). La régression logistique est retenue : aussi
performante que la forêt et son explication est exacte (contribution de chaque réponse =
coefficient × valeur standardisée).

## Données

Questionnaire Google Forms anonyme, 68 réponses (10–24 novembre 2026). Aucun nom ni
e-mail n'est collecté ; l'horodatage est supprimé et les numéros éventuels dans les
commentaires sont masqués.
