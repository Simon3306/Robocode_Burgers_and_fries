# Projet de Conception : Robocode
## Introduction
### Robocode
Robocode (Tank Royale) est une plateforme de combat de robots programmables. Deux robots s'affrontent dans une arène rectangulaire, en "rounds" successifs. Chaque robot possède un corps, un canon et un radar. Il perd de l'énergie (Point de vie) quand il est touché par une balle, lorsqu'il percute un ennemi ou un mur, et lorsqu'il tire une balle. Un round se termine quand un des deux robots a atteint 0 d'énergie.
### Besoins du projet
Un robot performant doit résoudre deux problèmes presque indépendants :<br>
1. Le mouvement, soit où le robot doit se placer pour éviter les balles, les murs et l'ennemi
2. Le "shooting", soit où le robot doit tirer pour toucher l'ennemi

<br>C'est dans cette optique que nous avons décidé de séparer les deux problématiques et rechercher des algorithmes pouvant répondre séparément aux problèmes ci-haut. Dans le contexte de ce projet, nous avions également à respecter la contrainte de choix d'algorithme vue dans le cours. Ainsi, on s'est intéressé aux algorithmes suivants: <br>

| Problème | Approche A | Approche B |
|---|---|---|
| Mouvement | A* | Q-Learning |
| Shooting | Bayes | KNN |

### Objectifs
- Implémenter les quatre algorithmes et les rendre comparables
- Mesurer les algorithmes de mouvement et de shooting séparément, puis leur combinaison
- Identifier et interpréter ce que les résultats prouvent réellement et ce qu'on peut en tirer comme leçon/apprentissage

### Ce qu'on prend en considération / ce qu'on ne prend pas en considération
#### Pris en compte :
- Les combats sont en format duel 1vs1
- Position, vitesse et énergie de l'ennemi au scan
- Murs et collision
- Apprentissage entre rounds
#### Non pris en compte :
- Mêlée à plusieurs robots
- Position des balles ennemies en vol
- Persistence de la mémoire KNN

### Les bots
Dans le repo on trouve plusieurs bots de base inclue dans le sample python. Les bots à évaluer sont :
- Mouvement : AStarBot et QLearningMovement
- Shooting : BayesBot et KNNBot
- Mix & Match : AStarBayesBot, AStarKNNBot, QLearningBayesBot et QLearningKNNBot

### Méthodologie expérimentale
- Format d'un match : Itérations de 100 rounds
- Métriques observées : Roung gagnés, score total, dégât de balles, dégât de collision
- Taille arène : De base, le paramètre n'a pas été changé.
- Pour isoler les algorithmes, les tests de mouvement utilisent un algo de shooting X et les tests de shooting utilise un algo de mouvement Y

## Mouvement
Les deux bots utilisent exactement le même radar et le même canon (targeting.py). Seul le mouvement change afin de les comparer.
### A*
#### Description
A* cherche le chemin le moins coûteux entre la position du robot et un but. Le terrain est découpé en cellules de 40 px et le robot peut se déplacer dans 8 directions. On utilise la formule vue en cours qui est de f(n) = g(n) + h(n) où<br>
g(n) = le coût réel du chemin parcouru jusqu'à la cellule n<br>
h(n) = l'estimation du coût restant jusqu'au but<br>
f(n) = le coût total estimé. A* explore la cellule avec le plus petit f(n)<br>
Le coût d'un pas est sa longueur multipliée par 1 + danger. Le danger augmente près des murs et près des ennemis.<br>
#### Étapes
Par étapes on a : 1 - On choisit un point situé à environ 350 px de l'ennemie 80 px des murs. Le robot tourne ainsi autour de l'ennemi 2- A* calcule le chemin le moins dangereux vers le but. 3- Le robot vise deux cellules plus loin sur le chemin. Si le point est derrière lui, il recule.<br>
#### Paramètres
- PREFERRED_RANGE = 350px -> Distance d'orbite choisis après différentes itérations (essai-erreur)
- DANGER_RADIUS / ENEMY_DANGER = 8 / 5 -> Danger près de l'ennemi (essai-erreur)
- WALL_DANGER = 4 -> Danger des murs (essai-erreur)
- ORBIT_STEP = 40 degrés -> géométrie de la position contre l'ennemi (essai-erreur)
- REPLAN_EVERY = 4 ticks -> Fréquence de replanification
#### Limites
L'algorithme A* ne trouve qu'un chemin. Le choix du but et les coûts sont des paramètres/règles écrits. Ainsi, le robot n'apprend rien de l'ennemi. De plus, le danger ne dépend que de la proximité et non des balles en vol. Ainsi ce n'est pas un algorithme d'esquive de balle, mais plus de positionnement stratégique par rapport à l'ennemi.
### Q-Learning
#### Descrition
Le Q-learning est un apprentissage par renforcement. Le bot essaie des actions, reçoit une récompense ou une pénalité, et garde dans une table la valeur de chaque action pour chaque état. On utilise la fonction vue en cours qui est Q(s, a) = Q(s, a) + α × (r + y × max Q(s', a') − Q(s, a)) où <br>
Q(s, a) = la valeur de l'action a dans l'état s<br>
α = le taux d'apprentissage<br>
r = la récompense reçue depuis la dernière décision<br>
y = l'importance des récompenses futures<br>
max Q(s', a') = la meilleure valeur possible dans le nouvel état s'<br>
#### États :
Les états stockés sont la distance de l'ennemi, la direction de l'ennemi, la différence d'énergie (la différence de vie entre les robots), les murs, et si une balle est en vol.
#### Actions :
Le bot à pour choix d'avancer, reculer, avancer en tournant à droite ou à gauche, reculer en tournant à droite ou à gauche. Une action dure 8 ticks, mais elle est interrompue dès qu'un mur ou l'ennemi est touché. Pareil pour si un tir ennemi est détecté. Donc la durée réelle d'une action varie alors que y est constant.
#### Récompense :
Touché par balle = -dégâts<br>
Frappe un mur = -3<br>
Collision avec ennemi = -1<br>
Mort = -10<br>
#### Paramètres
- α = 0,1 -> Une valeur entre 0 et 1. Celle généralement recommandée est 0,1
- y = 0,95 -> Une balle prend du temps à voyager, donc le y est élevé pour associés les dégâts à une action postérieure à celle qui cause.
- epsilon = 1 puis on multiplie par 0,98 par round avec un plancher de 0,05 -> On atteint le plancher assez rapidement soit environ 150 rounds. Ce choix était pour faire en sorte que l'entrainement dure environ le temps d'un test. Après un rechargement de la table, epsilon repart à 0,2 (Si la variable TRAINING est activé)
- Q = initialisé à 0 -> Explication dans les limites
#### Limites
L'état est très simplifié, le bot ne sait pas comment l'ennemi vise. Les récompenses sont toutes négatives ou nulles. La valeur maximale de Q est 0. On peut comprendre de cette architecture que le bot apprend à éviter les punitions, ce qui ne garantit pas une victoire. Ce choix est tout de même justifiable dans le contexte du projet. 
### Comparaison
Voici les résultats des combats entre A* et Q-Learning :<br>
10 itérations<br>
<img width="1123" height="96" alt="10 it" src="https://github.com/user-attachments/assets/63da562f-d32d-4004-b935-0693de7a8160" />
<br>
110 itérations<br>
<img width="1123" height="96" alt="110it" src="https://github.com/user-attachments/assets/04d67eb6-a434-4ccd-9375-dce1d7601925" />
<br>
210 itérations<br>
<img width="1123" height="96" alt="210" src="https://github.com/user-attachments/assets/eeca0323-760d-4737-9db8-f391dce13b44" />
<br>
310 itérations<br>
<img width="1123" height="96" alt="310" src="https://github.com/user-attachments/assets/bdc9576f-2ed6-4728-a14e-99a91d6456aa" />
<br>
On voit clairement A* est meilleur pour contre le Q-Learning à peu d'entrainement, lorsque le nombre de round d'entrainement augmente, on voit que le Q-Learning s'adapte au A* en réduisant l'écart de victoire. Notons que les résultats ne permettent pas d'affirmer que Q-Learning devient meilleur puisqu'il existe potentiellement du bruit, cependant on peut affirmer que l’entrainement du Q-Learning permet à l'algorithme de s'adapter. Il faut aussi considérer que les tests ont été réalisés en mode entrainement. 
## Shooting/Radar
### Bayes
#### P(A | B) = (P(B | A) × P(A)) / P(B)

**P(A)** : la probabilité de départ (ce qu'on estime avant la nouvelle info)<br>
**P(B | A)** : la probabilité d'observer B si A est vrai.<br>
**P(B)** : la probabilité globale d'observer B.<br>
**P(A | B)** : la probabilité mise à jour de A une fois B observé.<br>

Le bot utilise un filtre de Bayes sur la grille du jeu pour estimer où se trouve l'ennemi. Le terrain est découpé en cellules de 20 px, et chaque cellule contient la probabilité que l'ennemi s'y trouve. 

#### Ce que représente chaque terme

**A** est l'événement l'ennemi est dans la cellule (i, j). <br>
**B** est l'événement le radar a scanné l'ennemi à telle position .

**P(A)** est la probabilité que l'ennemi soit dans la cellule avant de regarder le scan. Elle vient de la croyance précédente, avancée par le modèle de mouvement.<br>
**P(B | A)** est la probabilité d'obtenir cette position scannée si l'ennemi était vraiment dans la cellule. Elle est élevée si le scan tombe à 5 px de la cellule, et quasi nulle s'il tombe à 200 px.<br>
**P(B)** est la probabilité d'obtenir ce scan, toutes cellules confondues. C'est la somme de P(B | A) × P(A) sur toute la grille, et elle sert seulement à ramener le total à 1.<br>
**P(A | B)** est la probabilité que l'ennemi soit dans la cellule après avoir vu le scan.
#### Les étapes à chaque scan

1. **Prédiction** : on avance la croyance jusqu'au moment du scan avec un modèle de mouvement. L'ennemi continue sur sa vitesse actuelle avec une probabilité de 0,9 et reste sur place avec 0,1. Les déplacements étant rarement un nombre entier de cellules, la probabilité est répartie entre les cellules voisines : si l'ennemi avance de 0,4 cellule, 60 % restent dans la cellule d'origine et 40 % passent à la suivante. Si le déplacement sort du terrain, la probabilité reste dans la cellule du bord. Le résultat est le P(A) de la formule.
2. **Correction (théorème de Bayes)** : chaque cellule est pondérée par la vraisemblance du scan, puis on divise par la somme pour que le total fasse 1. Le résultat est le P(A | B).
3. **Visée** : on simule la croyance T ticks plus loin avec le même modèle de mouvement, où T est le temps de vol de la balle (distance / vitesse de balle + 1). Le bot tire sur le centre de masse de la cellule la plus probable et de ses voisines.

Le P(A | B) d'un scan devient le P(A) du scan suivant, après l'étape de prédiction. C'est ce qui rend le filtre récursif : il n'a pas besoin de garder l'historique des scans.

#### Paramètres
- CELLULE = 20 px -> Taille d'une cellule de la grille. Plus petite, la grille est plus précise, mais plus lente à calculer (arène par défaut : environ 40 × 30 cellules)
- P_MOUVEMENT = 0,9 -> Probabilité que l'ennemi continue sur sa vitesse actuelle. Les 0,1 restants représentent qu'il reste sur place.
- SIGMA_OBS = 20 px (= CELLULE) -> Écart-type de la vraisemblance du scan : P(B | A) = exp(−d² / (2 × σ²)), où d est la distance entre le centre de la cellule et la position scannée
- Croyance initiale = uniforme (1 / nombre de cellules) -> Aucune information au début du round
- 1e-12 -> Plancher ajouté à chaque cellule avant la normalisation, pour éviter une somme nulle
- T_MAX = 100 ticks -> Limite du temps de vol T utilisé pour la visée
- Voisinage de visée = 3 × 3 cellules -> Le point visé est le centre de masse de la cellule la plus probable et de ses 8 voisines
- Itérations de visée = 3 -> T est recalculé 3 fois, car la cible prédite change la distance de tir, donc le temps de vol
- MARGE_MUR = 18 px -> Le point visé est ramené dans l'arène, à au moins 18 px (la moitié d'un robot) des murs

#### Limites

La croyance repart d'une grille uniforme à chaque round : le filtre n'apprend rien d'un round à l'autre. <br>
Le modèle de mouvement (0,9 / 0,1) est fixe, donc la prédiction revient presque à un tir en ligne droite.
### KNN
L'heuristique utilisé est la distance manhattan d(x, y) = |x₁ − y₁| + |x₂ − y₂| + ... + |x₇ − y₇|<br>

#### Les étapes d'une prédiction

1. **Mémoire (BASE)** : à chaque scan, le robot enregistre l'état de l'ennemi, un vecteur de 7 caractéristiques (voir le tableau plus bas), ainsi que sa position (x, y). Cette mémoire est conservée d'un round à l'autre, jusqu'à 200 000 états.
2. **T** : c'est le temps de vol de la balle, T = distance / vitesse de balle + 1. 
3. **Candidats** : on ne garde que les états passés pour lesquels on connaît la position T ticks plus tard. S'il y en a moins de 5, le robot tire en ligne droite.
4. **K voisins** : on compare l'état actuel à chaque candidat avec la distance de Manhattan, et on garde les K plus proches. K vaut la racine carrée du nombre de candidats, borné entre 5 et 40 (K_MIN, K_MAX). 
5. **Positions prédites** : pour chaque voisin, on regarde de combien l'ennemi s'est déplacé entre cet état et T ticks plus tard, puis on ajoute ce déplacement à la position actuelle de l'ennemi. On obtient K positions possibles.
6. **Zone la plus dense** : on garde la position qui a le plus de voisines autour d'elle, un voisin comptant plus s'il ressemble à l'état actuel. Le point visé est la moyenne pondérée des positions à moins de 36 px (la taille d'un robot) de la meilleure.

#### Les 7 caractéristiques d'un état

| # | Caractéristique | Pourquoi |
|---|---|---|
| 1 | Distance entre les deux robots | Le comportement de l'ennemi change avec la distance |
| 2 | Vitesse en x | Direction et vitesse vers l'est |
| 3 | Vitesse en y | Direction et vitesse vers le nord |
| 4 | Accélération | Détecte les freinages et les départs |
| 5 | Ticks depuis le dernier changement de vitesse | Repère les arrêts et demi-tours après un trajet régulier |
| 6 | Distance au mur devant l'ennemi | Un ennemi change souvent de comportement près d'un mur |
| 7 | Virage | Rotation du cap depuis le dernier scan |

Chaque caractéristique est ramenée entre 0 et 1, puis multipliée par son poids. Un poids élevé donne plus d'importance à cette caractéristique dans la distance de Manhattan.

#### Paramètres
- CAPACITE = 200 000 états -> Nombre maximal d'états (vecteurs de 7 caractéristiques) gardés en mémoire. Une fois plein, plus aucun état n'est ajouté.
- MAX_PISTES = 100 000 -> Nombre maximal de pistes (suites de scans consécutifs). Une nouvelle piste commence quand deux scans ne sont pas à des ticks consécutifs.
- NB_CARAC = 7 -> Taille du vecteur de caractéristiques
- K_MIN, K_MAX = 5, 40 -> K = racine carrée du nombre de candidats, borné entre 5 et 40. Sous 5 candidats, le bot tire en ligne droite
- T_MAX = 100 ticks -> Limite du temps de vol T. Les candidats doivent avoir T ticks de suite connus
- LARGEUR_BOT = 36 px -> Rayon de regroupement des positions prédites (36 px) et base du noyau gaussien de densité (σ = LARGEUR_BOT / 2 = 18 px)
- Poids d'un voisin = 1 / (1 + d) -> Un voisin plus ressemblant à l'état actuel compte plus
- Itérations de visée = 3 -> T est recalculé 3 fois, comme pour Bayes
- MARGE_MUR = 18 px -> Le point visé est ramené dans l'arène, à au moins 18 px des murs
#### Limites
La mémoire est conservée entre les rounds, mais pas entre les matchs. Ses premiers rounds sont donc faibles, car il doit apprendre à chaque début de match. La mémoire est également limitée. Après 200 000 états, plus rien n'est ajouté, même si l'ennemi change.
### Comparaison
| | Bayes | KNN |
|---|---|---|
| Mémoire | Une grille de probabilités, remise à zéro à chaque round | Tous les états passés, conservés entre les rounds |
| Modèle de mouvement | Fixe (0,9 il continue, 0,1 il reste) | Appris à partir du comportement réel de l'ennemi |
| Résultat | Cellule la plus probable | Zone la plus dense parmi les K voisins |

Voici les résultats des combats entre KNN et Bayes :<br>
100 itérations<br>
![Résultat combat 1](image/Combat%201.png)
200 itérations<br>
![Résultat combat 2](image/Combat%202.png)
300 itérations<br>
![Résultat combat 3](image/Combat%203.png)

Comme on peut le voir, le bot utilisant KNN, peu importe le combat, surpasse le bot utilisant Bayes. On peut même voir une certaine amélioration de KNN puisque contrairement à Bayes, KNN dispose d'une mémoire stockant ce qu'il apprend.

## Mix & Match - Combat
#### A* + Bayes vs A* + KNN
100 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/40e1f0ad-f4c0-47ee-8417-d640c194ea2d" />
200 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/ba2849de-bdf1-4b6e-9b3f-0bb31203daa2" />
300 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/3a35ffc4-0cd8-4bcb-9222-7cc905f7d91b" />


#### A* + Bayes vs Q-Learning + Bayes
100 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/6938b74e-5fde-43aa-9c77-950252318f50" />
200 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/38c68872-37ca-4182-8e03-3844e84d7ed5" />
300 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/e8e9283b-3850-410e-be11-1ea9175d1ff9" />


#### A* + Bayes vs Q-Learning + KNN
100 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/f1dce12b-0623-4cb3-82b0-5c8aabce86d1" />
200 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/a5051b53-8ae3-4f45-9e09-e8f9f8c45fd9" />
300itérations 
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/f520d7ea-63e8-43f2-bde0-8845278eabad" />


#### A* + KNN vs Q-Learning + Bayes <br>
100 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/f21e473d-fb7a-43a5-86b0-e4c012e633c4" />
200 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/27aa0287-1cd8-4635-9991-1b8253e89248" />
300 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/86435862-d1cc-4265-84bd-7f7de88c3232" />

#### A* + KNN vs Q-Learning + KNN
100 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/197a1c11-9e41-43cf-82e2-282d872fdfd7" />
200 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/f5a5eeb8-46de-4967-97db-e73e9e08e40c" />
300 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/96796996-0a74-4ae5-b61f-5915c0ea5174" />



#### Q-Learning + Bayes vs Q-Learning + KNN
100 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/3d47aa2b-5419-4d5f-9dcb-531b1c1400d4" />
200 itérations
<img width="1123" height="96" alt="image" src="https://github.com/user-attachments/assets/5cb4a790-7700-436b-9a5c-450113a2b620" />
300 itérations
<img width="1206" height="124" alt="image" src="https://github.com/user-attachments/assets/f86cc2e0-e026-42d4-8465-fc0514f9d314" />


## Analyse des compromis
### A* vs Q-Learning
Le choix d'A* présente l'avantage de fournir un comportement prévisible sans nécessiter de phase d'apprentissage. Le robot peut immédiatement adopter une stratégie de déplacement en tenant compte de la proximité des murs et de l'ennemi. Cependant, cette approche repose sur des règles et des paramètres définis manuellement. Elle ne permet donc pas au robot d'adapter sa stratégie en fonction des comportements rencontrés. Le choix des paramètres peut également demander plusieurs expérimentations pour obtenir un comportement satisfaisant.

À l'inverse, Q-Learning permet au robot d'adapter progressivement ses déplacements en fonction de son expérience. Cependant, cette capacité nécessite une phase d'entraînement et dépend fortement de la définition des états, des actions et des récompenses.

Le compromis est donc entre un comportement immédiatement fonctionnel et prévisible avec A, et une capacité d'adaptation avec Q-Learning, au prix d'un entraînement et d'une conception plus complexes.
### Bayes vs KNN
Bayes présente l'avantage d'utiliser une représentation probabiliste de la position de l'ennemi. Il est relativement léger en mémoire puisqu'il conserve uniquement une grille de probabilités, et il ne nécessite pas de stocker les observations précédentes. Il peut donc fonctionner dès le début d'un round sans dépendre d'un historique d'apprentissage. En revanche, son efficacité dépend fortement de la qualité du modèle de déplacement utilisé. Dans notre implémentation, la probabilité que l'ennemi continue dans la même direction est fixée à 0,9. Cette hypothèse convient davantage aux adversaires ayant un déplacement régulier et prévisible. Le modèle s'adapte donc difficilement aux changements de comportement.

KNN offre une approche différente en utilisant les observations précédentes pour retrouver des situations similaires et prédire les déplacements futurs. Cette méthode permet de tenir compte des comportements réellement observés chez l'adversaire, sans devoir définir explicitement son modèle de déplacement. Cependant, cette capacité d'adaptation nécessite de conserver une mémoire importante et entraîne un coût de calcul supplémentaire lors de la recherche des voisins. De plus, les premières prédictions sont moins fiables lorsque la base de données contient peu d'observations.

Le compromis est donc entre la simplicité et la faible consommation de ressources de Bayes, et la capacité d'adaptation de KNN, qui nécessite davantage de mémoire et de calcul.
## Interprétation critique des résultats
### Résumé des résultats du tournoi (Victoires)
Rounds gagnés par le premier bot nommé (3 séries de 100 rounds par paire, lues sur les captures) :
 
| Match | Série 1 | Série 2 | Série 3 | Total sur 300 |
|---|---|---|---|---|
| A\*+Bayes – A\*+KNN | 54–46 | 56–44 | 53–47 | 163–137 (54 %) |
| QL+Bayes – A\*+Bayes | 74–26 | 76–24 | 71–29 | 221–79 (74 %) |
| QL+KNN – A\*+Bayes | 77–23 | 81–19 | 71–29 | 229–71 (76 %) |
| A\*+KNN – QL+Bayes | 79–21 | 77–23 | 82–18 | 238–62 (79 %) |
| A\*+KNN – QL+KNN | 76–24 | 71–29 | 67–33 | 214–86 (71 %) |
| QL+KNN – QL+Bayes | 74–26 | 78–22 | 61–39 | 213–87 (71 %) |
 
Classement sur l'ensemble des 18 matchs (900 rounds par bot) :
 
| Bot | Rounds gagnés (sur 900) | Score total |
|---|---|---|
| A\*+KNN | 589 (65 %) | 114 124 |
| QL+KNN | 528 (59 %) | 99 194 |
| QL+Bayes | 370 (41 %) | 82 454 |
| A\*+Bayes | 313 (35 %) | 76 703 |

### Ce que les résultats soutiennent bien
Le tir KNN démontre de meilleures performances que le tir Bayes contre un adversaire utilisant Q-Learning. Il s'agit de la comparaison la plus représentative que l'on peut faire, puisque seul l'algorithme de tir varie, tandis que le mouvement A* et l'adversaire restent identiques. L'écart est particulièrement marqué dans les résultats : A* + KNN remporte systématiquement une nette majorité des rounds, tandis que A* + Bayes peine à suivre, et ce, peu importe le nombre d'itérations. Augmenter le nombre d'itérations ne change donc pas l'allure des résultats. On peut aussi dire que les dégâts infligés par les balles confirment les performances des algorithmes, avec des valeurs nettement supérieures pour KNN. Ces observations suggèrent que KNN est mieux adapté pour anticiper les déplacements du Q-Learning, probablement grâce à sa capacité à apprendre les changements de direction récurrents de cet algorithme.
### Ce que les résultats ne permettent pas de conclure
Les résultats indiquent que l'efficacité d'un algorithme de mouvement varie selon la méthode de tir utilisée par l'adversaire. Face à un tir Bayes, c'est Q-Learning qui s'impose, alors que face à un tir KNN, c'est A* qui domine. Une explication possible est que les changements de direction fréquents de Q-Learning perturbent Bayes, dont les prédictions reposent sur la continuité du mouvement. KNN semble mieux s'en sortir, puisqu'il peut apprendre ces comportements à partir de ses observations. 
### Points intéressants
#### Dégats de collisions du Q-Learning
Les collisions entre les deux Q-Learning sont élevées dans les 3 matchs (331 à 545 points de dégâts par bot par match) et presque nul ailleurs. ce n'est donc pas un accident d'un match. Puisque les deux robots utilisent la même instance de Q-table figée, on peut en tirer qu'ils appliquent la même politique, donc ils vont vers les mêmes zones. C'est un comportement intéressant, car ça prouve qu'il aurait été intéressant d'entrainer chaque bot Q-Learning avec leur fonction de shooting respective contre toutes les variantes de bots pour obtenir la Q-Table adaptée au bot ennemi respectif.
#### Pourquoi Bayes tient tête à KNN avec A* comme mouvement
On observe que le combat de Bayes + A* et KNN + A* est très serré. Cette remarque est très intéressante, car dans toutes les autres circonstances, Bayes + A* performe largement moins bien. Ce qui apporte les hypothèses suivantes :<br>
- Hypothèse 1 : le mouvement de A* contient un aspect que KNN ne peut pas apprendre. A* inverse son orbite lorsqu'il détecte le tir adverse. Cet aspect n'est pas dans les caractéristiques définies du KNN donc il ne peut pas apprendre davantage que Bayes. Cela ne veut pas dire que KNN rate contre A*, seulement qu'il fait aussi bien que Bayes.
- Hypothèse 2 : dilution des caractéristiques. A* garde environ 350 px de distance, donc la caractéristique distance de KNN est presque constante contre A* ce qui n'arrive pas dans Q-Learning.
#### Score total vs victoires
Dans nos matchs, le bot qui a le plus de victoires est toujours aussi celui qui a le plus grand score total. Ce n'est pas surprenant, car le score total est en grande partie une conséquence des victoires. Cependant, il est possible en théorie qu'un bot qui gagne moins de rounds ait un meilleur score s'il inflige beaucoup de dégâts. Nous avons évalué principalement les victoires, car nous avons déterminé que c'est l'objectif d'un duel, et dans notre cas les deux mesures donnent le même classement.
## Propositions d'amélioration
### En générale
- Métriques de tirs : Il aurait été intéressant d'évaluer, à la fin, les balles tirées et les balles touchées. Cela permettrait de séparer ce que fait le canon de ce que fait le mouvement.
- Séparer entrainement et évaluation pour Q-Learning : Les tests dans le mouvement ont été faits en mode training tandis que les tests dans le Mix & Match ont été faits en mode évaluation. Il aurait été plus pertinent d'évaluer purement en mode évaluation au final.
- Tester contre plusieurs bots : Les tests sont restés dans l'optique d'un sample bot et les bots créés. Il aurait été intéressant d'évaluer les bots sur de nombreux ennemis avec des techniques différentes (ex : le bot Corners)
- Modifier les algorithmes pour qu'ils fonctionnent dans d'autres modes, outre le 1vs1
### Algorithmes
#### Q-Learning
- Ajouter des récompenses positives pour apprendre à gagner et pas seulement éviter
- Enrichir l'état. Note que la raison au départ pourquoi on ne voulait pas trop enrichir l'état était pour garder la table Q petite et éviter de passer à un réseau de neurones, car l'espace aurait été trop petit. Toutefois, il serait pertinent de voir à quel point les résultats peuvent positivement changer avec un état plus enrichi tels que la distance des balles, la vitesse de l'ennemi ou encore des données déjà présentes, mais plus affinées.
- Avoir une table entrainée pour chaque type de robot ainsi que son algorithme de tir respectif.
#### A*
- On aurait pu faire encore plus d’essai-erreur pour "tweak" les valeurs des variables globales.
- Ajouter au coût un danger lié aux balles ennemies (leur position et pas juste une balle a été tirée)
- Étudier encore d'autre façon d'implémenter le A*, en ce moment on utilise l'orbitage car les tests au début des différentes techniques ont démontré que c'était une bonne façon. Toutefois, il existe de nombreuse façon différente d'approcher cette problématique et potentiellement une meilleure que celle choisie.
#### Bayes 
- Ajuster les paramètres par essai-erreur : P_MOUVEMENT, CELLULE et SIGMA_OBS n'ont pas été testés systématiquement. Comme le scan donne la position exacte de l'ennemi, un SIGMA_OBS plus petit serait à essayer.
- Améliorer la visée : on tire sur le centre de masse de la cellule la plus probable. On pourrait plutôt choisir le point qui maximise la probabilité de toucher en tenant compte de la taille du robot (36 px).
- Apprendre le modèle de mouvement : le 0,9 / 0,1 est fixe, donc la prédiction revient presque à un tir en ligne droite. On pourrait estimer, à partir des scans, la distribution réelle des déplacements de l'ennemi (accélère, freine, tourne) et s'en servir comme modèle de transition.
#### KNN
- Sauvegarder la mémoire sur disque : la base est conservée entre les rounds, mais pas entre les matchs. Une sauvegarde permettrait de commencer un match avec ce qui a été appris contre le même type d'ennemi.
- Gérer la mémoire pleine : une fois les 200 000 états atteints, plus rien n'est ajouté. Remplacer les plus vieux états garderait la base à jour.
- Accélérer la recherche : la distance est calculée contre tous les candidats à chaque scan, ce qui ralentit avec une base pleine. Un arbre de recherche (KD-tree) ou un sous-échantillonnage aiderait.
## Conclusion
En conclusion, ce projet nous a permis d'implémenter et de comparer 4 algorithmes dans Robocode. Les résultats démontrent que A* semble généralement plus performant que Q-Learning pour le mouvement. Cependant, les différences observées ne sont pas suffisantes pour tirer une conclusion définitive sur la supériorité de l'un ou l'autre. Pour le tir, KNN surpasse Bayes grâce à sa capacité à apprendre des comportements de l'adversaire. Toutefois, il faut noter que Bayes a tenu tête à KNN lors du premier test du Mix & Match. La combinaison A + KNN* s'est donc démarquée comme étant la plus performante avec 65 % de victoires.
