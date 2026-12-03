# Notes de recherche : interactions entre triangles dans MeshFlow

Ce fichier rassemble tout le travail fait sur la question « le modèle MeshFlow fait-il communiquer les sommets de
triangles différents ? » : l'analyse théorique, l'expérience 1 (faite), les expériences 2 et 3 et les modifications
d'architecture (proposées, pas faites).

- Code de l'Exp. 1 : [tools/exp1_copy_diagnostics.py](../tools/exp1_copy_diagnostics.py),
  export des tableaux : [tools/exp1_export_tables.py](../tools/exp1_export_tables.py).
- Résultats bruts et commandes de reproduction : [exp1/README.md](exp1/README.md), [exp1/results/](exp1/results/).

Étiquettes utilisées dans l'analyse : **[Papier]** dit dans le papier, **[Code]** vérifié dans ce repo,
**[Déd]** déduction mathématique, **[Conj]** conjecture, **[Prop]** proposition.

---

## 1. Contexte et vocabulaire

**Soupe de triangles.** MeshFlow ne génère pas une liste de sommets plus une liste de faces. Il génère N triangles,
chacun avec ses 3 sommets écrits en entier : X ∈ ℝ^{N×3×3}. Un sommet du maillage partagé par k triangles est donc
écrit k fois.

- **Slot** : un emplacement (triangle i, sommet j).
- **Copies** : les slots qui représentent le même sommet du maillage.
- **Soudure** : pour obtenir un maillage propre, toutes les copies doivent finir exactement au même point. Le papier
  recolle en post-traitement les slots plus proches que 0,015 (dans [-0,95, 0,95]), soit **0,0079** en fraction de la
  boîte englobante. Toutes les distances de ce fichier sont dans cette unité.

**Symétries.** Le modèle doit être équivariant à la permutation des triangles et à la rotation des 3 sommets de chaque
triangle : groupe (S₃)^N ⋊ S_N (produit en couronne).

**Flow matching.** On part de bruit x₀ à t = 0 et on arrive à un maillage x₁ à t = 1, sur le chemin
x_t = t·x₁ + (1−t)·x₀. Le réseau prédit une vitesse v(x_t, t) et l'échantillonneur intègre x ← x + v·dt
(Euler, 50 pas). Le bruit est apparié aux données par transport optimal (couplage OT). Les t d'entraînement sont tirés
en logit-normal : sigmoid(N(0,1)).

**Le bloc EquiDiT** ([models/equidit.py](../models/equidit.py)) **[Code]**, pour h_a la feature du slot a = (i, j) :

```
f_i  = (1/3) Σ_j h_{i,j}                    # moyenne des 3 slots d'un triangle
m_i  = Attn( adaLN(LN(f_1..f_N)) )_i        # attention entre triangles, sans encodage de position
h_a ← h_a + m_{face(a)}                     # même message ajouté aux 3 slots
h_a ← h_a + FFN( adaLN(LN(h_a)) )           # FFN par slot
```

L'embedder applique un encodage de Fourier (20 octaves, sin et cos de 2^k·x pour k = 0…19, sans facteur π (`get_embedder`, [models/utils.py](../models/utils.py)), coordonnée brute incluse) puis un MLP.
D = 768, 12 têtes, 12 couches, N ≤ 800. Toutes les configs utilisent la prédiction de vitesse ; la prédiction de x₁
existe dans [flow_matching.py](../flow_matching.py) mais n'est utilisée par aucune config.

---

## 2. Analyse théorique

### 2.1 Propriétés exactes du bloc [Déd]

- **P1. L'attention ne change pas les différences à l'intérieur d'un triangle.** Après h_a ← h_a + m_{face(a)},
  h_{k,1} − h_{k,2} est inchangé. Les slots d'un même triangle ne sont distingués que par l'embedder, les FFN et la
  couche finale.
- **P2. Dans un bloc, le canal entre triangles ignore les slots, aux deux bouts.** Pour i ≠ k,
  ∂h⁺_{k,l}/∂h_{i,j} = (1/3)·∂m_k/∂f_i, qui ne dépend ni du slot receveur l ni du slot émetteur j. Après le FFN, la
  dépendance en l n'arrive que via le Jacobien du FFN au receveur, et il n'y a toujours aucune dépendance en j.
  Le canal ne transporte jamais « ce message vient de tel slot » : l'identité de la source ne peut passer que comme
  contenu (une position encodée dans un vecteur moyenné).
- **P3. Le moyennage ne perd pas d'information, génériquement.** Au bloc 1, f_i = W₂·mean_j σ(W₁γ(v_{i,j}) + b₁) + b₂.
  γ est injectif (il contient la coordonnée brute), SiLU est analytique non polynomiale. Les résultats d'injectivité
  des plongements de multi-ensembles (Amir et al. 2023 ; Dym & Gortler 2024) demandent environ 2·n·d + 1 = 19 canaux
  (n = 3 points, d = 3) ; il y en a 768. Deux triangles différents ont donc génériquement des features différentes
  (petite réserve sur la composition avec γ). Contraste : moyenner les coordonnées brutes confondrait tous les
  triangles de même centre de gravité.
- **P4. Injectif ne veut pas dire stable.** Le moyennage n'est pas bi-Lipschitz. Si deux sommets proches a, b bougent
  en sens opposés (a + δ, b − δ), f change de (Dφ(a) − Dφ(b))δ ≈ D²φ·(a − b)·δ, du second ordre quand |a − b| est
  petit. Les triangles très fins (fréquents dans les maillages décimés) ont des features mal conditionnées justement
  dans les directions qui distinguent leurs sommets proches.
- **P5. Au bloc 1, l'attention entre triangles est un noyau sur 9 paires de sommets.** Le logit vaut
  ℓ_{ki} = (1/(σ_k σ_i))·(1/9)·Σ_{l,j} κ(v_{k,l}, v_{i,j}) + termes linéaires + constante, avec
  κ(a, b) = φ(a)ᵀ W_Qᵀ W_K φ(b). Grâce aux features de Fourier, κ peut approcher un noyau de proximité étroit.
  - (+) L'attention peut détecter « le triangle i partage un sommet ou une arête avec k » : le logit compte à peu près
    les paires de sommets confondus.
  - (−) Un seul sommet partagé ne pèse que 1/9 du logit ; le sélectionner contre ~N concurrents demande un pic de
    noyau de l'ordre de 9·log N.
  - (−) Le logit somme sur l : il ne peut pas dire lequel des sommets de k correspond. Le message est une moyenne
    de plusieurs triangles voisins, ajoutée à l'identique aux 3 slots (P1).
  - Strict pour le bloc 1 seulement ; conjecture pour les blocs suivants.

### 2.2 Le vrai goulot : la granularité du routage [Déd + Conj]

Souder le slot (k, l) demande de retrouver sa copie (i, j*).

| Qui décide du routage | Ce qui est résumé | Ce que le réseau doit apprendre |
|---|---|---|
| requête triangle → clé triangle (MeshFlow) | émetteur et receveur moyennés | Le FFN doit décoder « le point le plus proche de moi » dans une superposition d'environ 10 triangles voisins (≈ 30 points), avec la précision d'une soudure |
| requête sommet → clé sommet | par sommet, aux deux bouts | L'attention, vue comme régression à noyau, récupère directement la copie : Σ softmax(κ(p_a, p_b))·p_b |

La version par triangles est exprimable (768 dimensions > ~181 nécessaires pour encoder 30 points de ℝ³ ; le FFN est
un approximateur universel). Mais elle demande d'apprendre l'inverse précis d'un plongement non bi-Lipschitz. Avec un
budget fixé, c'est une limite d'apprentissage et de précision, pas d'expressivité. **[Conj]** Elle devrait empirer
avec la valence (plus de triangles superposés), les triangles fins (P4) et moins de couches ou de têtes.

### 2.3 Relations entre paires

- **Proximité et arêtes partagées** : accessibles au niveau des triangles via le noyau de P5 ; c'est l'assignation
  au niveau du sommet qui est difficile.
- **Quasi-intersections, orientation relative** (deux plaques parallèles, un sommet près de l'intérieur d'un autre
  triangle) : la quantité invariante naturelle est la distance point-triangle. L'attention entre triangles n'y accède
  que par la moyenne du noyau sur 9 paires, un mauvais substitut. **[Conj]** C'est là que des biais géométriques
  explicites aideraient le plus.

### 2.4 Ce que l'ablation du papier montre et ne montre pas [Papier + Déd]

- « Vertex-equi NN » (1-NNA 87,43) est décrit comme un DiT sur les embeddings de sommets. Attention entre sommets +
  FFN par sommet est équivariant à S₃ₙ tout entier, pas seulement au groupe des soupes : ce réseau ne peut pas savoir
  quels 3 sommets forment un triangle. Son échec montre qu'**il faut injecter l'appartenance aux triangles**, pas que
  la communication entre sommets est nuisible.
- L'annexe écrit le groupe comme un produit direct S_N × (S₃)^N ; le bon groupe est le produit en couronne
  (S₃)^N ⋊ S_N.

### 2.5 Le facteur confondant principal : la prédiction de vitesse [Déd]

Soient a et b deux copies (x₁ᵃ = x₁ᵇ) avec des bruits indépendants. Sur le chemin conditionnel,
x_tᵃ − x_tᵇ = (1−t)(x₀ᵃ − x₀ᵇ). Là où le posterior est sûr que a et b sont des copies, la vitesse optimale vérifie
exactement :

  v*ᵃ − v*ᵇ = −(x_tᵃ − x_tᵇ)/(1−t)

La cible a donc une constante de Lipschitz 1/(1−t) dans la coordonnée relative des copies, qui explose quand t → 1.
Tout réseau lisse sous-contracte près de t = 1, quelle que soit son architecture.

- **Euler est exact pour cette contraction.** Un pas de t_n à t_{n+1} multiplie l'écart par
  1 − Δt/(1−t_n) = (1−t_{n+1})/(1−t_n) ; le produit télescope en (1−t_fin)/(1−t₀) = 0 à t = 1, pour toute grille qui
  finit à 1. Les écarts restants viennent du réseau, pas de l'intégrateur.
- **La prédiction de x₁ supprime la singularité.** Avec v = (x̂₁ − x_t)/(1−t), souder demande seulement
  x̂₁ᵃ = x̂₁ᵇ, une cible O(1)-Lipschitz.
- Conséquence : une comparaison d'architectures sous prédiction de vitesse peut être noyée par cet effet.

**Intuition.** Chaque slot va du bruit au maillage en ligne droite à vitesse constante. Deux copies ont la même
arrivée mais des départs différents : leur écart diminue comme (1−t), alors que leur écart de vitesse reste constant.
Le réseau ne voit que x_t, donc il doit répondre « écart de vitesse = écart observé × 1/(1−t) ». Le facteur vaut 2 à
t = 0,5, 10 à t = 0,9 et 100 à t = 0,99 : une fonction de plus en plus raide, qu'un réseau lisse approche mal,
surtout dans une zone de t presque jamais tirée à l'entraînement.

**Ce n'est pas un autre flow matching, c'est une autre paramétrisation.** Le chemin x_t = t·x₁ + (1−t)·x₀, le
couplage OT et l'échantillonneur (Euler sur v) ne changent pas, et le champ de vitesse optimal est le même. Seule la
sortie du réseau change :

| | Prédiction de vitesse (MeshFlow) | Prédiction de x₁ |
|---|---|---|
| Le réseau sort | v | x̂₁ |
| Vitesse utilisée | celle du réseau | v = (x̂₁ − x_t)/(1−t), calculée |
| À apprendre près de t = 1 | une fonction en 1/(1−t) | « où est le sommet final », lisse |

Les deux sont équivalents pour un réseau parfait ; ils diffèrent par la facilité d'apprentissage. Dans le repo :
`prediction: x1` dans la config ([flow_matching.py](../flow_matching.py)), déjà implémenté, jamais utilisé.

**Noms dans la littérature.** On parle de *paramétrisation* ou de *cible de prédiction* (*prediction target*) :
*velocity prediction* / *v-prediction*, *x-prediction* / *data prediction* (prédire l'échantillon propre), et
*ε-prediction* (prédire le bruit). Attention à la convention : en diffusion, x₀ désigne souvent les données ; en flow
matching (convention de Lipman, celle de MeshFlow), x₀ est le bruit et x₁ les données. La même idée s'appelle donc
« x₀-prediction » ou « x₁-prediction » selon le papier ; chercher plutôt *x-prediction* ou *data prediction*.

**Deux précautions.**
1. *Perte.* Prédire x₁ en gardant la perte sur la vitesse multiplie l'erreur sur x₁ par 1/(1−t)² : énorme poids près
   de t = 1. L'autre option est de mettre la perte directement sur x₁. Les deux variantes sont à tester (Exp. 3).
2. *Tirage de t.* Indépendant de la cible : même en prédisant x₁, si les t > 0,9 restent presque jamais tirés, la
   fin de trajectoire restera peu précise. Les deux corrections se combinent.

L'argument « souder des copies demande une vitesse en 1/(1−t) » est une déduction propre à ce travail (cas des copies
dans une soupe de triangles) ; il repose sur le même mécanisme que les papiers cités en §7.

### 2.6 Verdict théorique

| Affirmation | Statut |
|---|---|
| Le moyennage détruit l'information sur les triangles | **Faux** génériquement (P3) |
| L'information entre triangles ne peut pas atteindre un sommet précis | **Faux** : elle le peut, par décodage non linéaire (P2) |
| Dans un bloc, le routage entre triangles ignore les slots aux deux bouts | **Démontré** (P1, P2) |
| Les features de triangles sont mal conditionnées pour les triangles fins et les sommets proches | **Démontré** au bloc 1 (P4) ; impact pratique inconnu |
| La précision de soudure est limitée par la granularité du routage | **Conjecture**, à tester (Exp. 2) |
| Les copies non soudées viennent surtout de l'architecture | **Douteux** : l'effet en 1/(1−t) (§2.5) est une explication concurrente forte |

---

## 3. Expérience 1 : diagnostics du modèle entraîné (faite)

### 3.1 Principe

On n'entraîne rien : on ausculte le checkpoint publié **bench** (`output/120m-ot-v-bench/checkpoints/last.pt`, poids
EMA, prédiction de vitesse, couplage OT, t logit-normal) sur les **56 maillages de test** ShapeNet bench (60 à 798
triangles).

On fabrique des états intermédiaires dont on connaît la réponse :

1. On prend un vrai maillage ; on connaît les copies grâce à sa connectivité (sommets fusionnés par position).
2. On le normalise, on mélange l'ordre des triangles et on tourne les 3 sommets de chaque triangle, comme à
   l'entraînement.
3. On tire du bruit, on l'apparie par OT, et on construit x_t = t·x₁ + (1−t)·x₀.

On sait alors ce que le modèle devrait répondre et quels slots sont des copies. Sauf mention contraire : modèle
conditionnel (y = N), pas de CFG. Les cinq parties A à E sont cinq questions posées au modèle.

### 3.2 A. Une seule prédiction à un x_t connu

**Question.** Le modèle rapproche-t-il les copies comme il faut ?

**Procédé.** 56 maillages, 3 graines de bruit, fp32 (une première passe en bf16 a été refaite en fp32 :
`exp1_A_initial_with_bf16.json`). Mesures :

- **Contraction c(t)** = ⟨Δv, Δu⟩/|Δu|² sur les paires de copies, avec Δu = −(x₀ᵃ − x₀ᵇ) l'écart de vitesse idéal.
  Idéal 1.
- **Estimation en un pas** x̂₁ = x_t + (1−t)·v. On compare son erreur médiane par sommet à celle de « ne rien
  faire » (x̂₁ = x_t), et on mesure la part de l'écart entre copies refermée.
- **Erreur relative** de la vitesse absolue et de la vitesse relative entre copies.
- **Cohérence κ des erreurs** = E|e_a − e_b|²/E(|e_a|² + |e_b|²), avec e = x̂₁ − x₁. κ = 0 : erreurs partagées ;
  κ = 1 : indépendantes. Calculée pour les copies et pour des contrôles : sommets distincts reliés par une arête,
  paires dans le même triangle, paires aléatoires, et sommets distincts par tranche de distance.

**Résultats.**

| t | Part des t d'entraînement > t | c(t) | Écart entre copies refermé | Erreur x̂₁ du modèle | Erreur si on ne fait rien | Erreur rel. vitesse | Erreur rel. vitesse relative des copies |
|---|---|---|---|---|---|---|---|
| 0,1 | 98,6 % | 0,882 | 78 % | 0,1006 | 0,3492 | 0,38 | 0,41 |
| 0,3 | 80,2 % | 0,909 | 84 % | 0,0634 | 0,2716 | 0,31 | 0,30 |
| 0,5 | 50,0 % | 0,910 | 83 % | 0,0481 | 0,1940 | 0,33 | 0,29 |
| 0,7 | 19,8 % | 0,896 | 79 % | 0,0388 | 0,1164 | 0,44 | 0,35 |
| 0,8 | 8,3 % | 0,869 | 73 % | 0,0332 | 0,0776 | 0,55 | 0,43 |
| 0,9 | 1,4 % | 0,770 | 59 % | 0,0237 | 0,0388 | 0,79 | 0,61 |
| 0,95 | 0,16 % | 0,622 | 41 % | 0,0154 | 0,0194 | 1,01 | 0,80 |
| 0,98 | 0,005 % | 0,417 | 16 % | 0,0076 | 0,0078 | 1,22 | 1,03 |
| 0,99 | ≈ 0 | 0,296 | 3 % | 0,0042 | 0,0039 | 1,31 | 1,14 |

Cohérence κ (plus bas = erreurs plus partagées) :

| t | Copies | Arête | Même triangle | Aléatoire |
|---|---|---|---|---|
| 0,1 | 0,362 | 0,491 | 0,311 | 0,798 |
| 0,5 | 0,234 | 0,453 | 0,325 | 0,795 |
| 0,9 | 0,181 | 0,460 | 0,366 | 0,801 |
| 0,98 | 0,223 | 0,499 | 0,443 | 0,872 |
| 0,99 | 0,239 | 0,509 | 0,465 | 0,885 |

κ des sommets distincts, par distance dans le maillage propre :

| t | Copies (0) | 0–0,005 | 0,005–0,01 | 0,01–0,02 | 0,02–0,05 | 0,05–0,1 |
|---|---|---|---|---|---|---|
| 0,5 | 0,234 | 0,177 | 0,115 | 0,183 | 0,267 | 0,422 |
| 0,9 | 0,181 | 0,132 | 0,109 | 0,175 | 0,275 | 0,476 |
| 0,98 | 0,223 | 0,210 | 0,197 | 0,264 | 0,372 | 0,558 |

**Lecture.**

- Le modèle se dégrade quand t → 1 : c(t) passe de 0,91 à 0,30. À partir de t = 0,98, son estimation n'est pas
  meilleure que x_t lui-même ; à t = 0,99 il ne referme que 3 % de l'écart entre copies. Cette zone est à peine
  entraînée : 1,4 % des tirages au-dessus de 0,9, 0,16 % au-dessus de 0,95.
- Les erreurs des copies sont partagées (κ ≈ 0,2 contre ≈ 0,8 pour des paires aléatoires), mais pas plus que celles
  de sommets distincts proches (0,11 à 0,21). La cohérence vient de la régularité spatiale des erreurs, pas d'une
  reconnaissance des copies.

### 3.3 B. Jacobiens par gradient automatique

**Question.** Si on bouge la copie d'un sommet, sa vitesse réagit-elle plus que si on bouge un autre slot ?

**Procédé.** 8 maillages × 24 sommets cibles. Pour un slot cible a et un triangle adjacent qui contient sa copie b*,
normes de Frobenius des Jacobiens ∂v_a/∂x_b. **Sélectivité** S = |∂v_a/∂x_{b*}| / moyenne sur les deux autres slots
du même triangle. Un canal qui ignore les slots donne S = 1.

**Résultats** (médianes de normes de Frobenius ; S en moyenne géométrique) :

| t | S | Part avec S > 2 | Copie | Autres slots du triangle de la copie | Lui-même | Autres slots de son triangle | Slot lointain |
|---|---|---|---|---|---|---|---|
| 0,5 | 0,925 | 5,2 % | 10,8 | 11,1 | 183,5 | 77,0 | 9,2 |
| 0,8 | 0,967 | 6,8 % | 16,8 | 18,0 | 363,1 | 134,4 | 14,9 |
| 0,9 | 0,925 | 3,6 % | 25,9 | 26,6 | 683,3 | 244,1 | 19,1 |
| 0,95 | 0,939 | 3,1 % | 33,9 | 34,6 | 944,2 | 340,1 | 22,1 |
| 0,98 | 0,910 | 4,2 % | 35,5 | 41,7 | 1300,4 | 484,1 | 26,3 |

**Lecture.** S ≈ 1 : la copie n'a pas plus d'effet que les autres slots de son triangle. Mais ces normes sont 50 à
100× plus grandes que les sensibilités mesurées par différences finies (183 contre 2,9 pour le terme propre à
t = 0,5) : le champ de vitesse porte de petites ondulations haute fréquence, probablement dues aux features de
Fourier jusqu'à 2¹⁹. D'où la partie B2.

### 3.4 B2. Jacobiens par différences finies

**Procédé.** Mêmes cibles. Différences finies centrées, pas δ = 0,05 et 0,2 token (0,05 token = 0,0094 de la boîte).
On mesure la trace/3 du Jacobien (signée : positif = le sommet suit le mouvement). Idéal heuristique pour une paire
de copies dont le modèle saurait qu'elles sont copies (x̂₁ estimé par la moyenne des deux, divisée par t) :
copie 1/(2t(1−t)), lui-même (1/(2t) − 1)/(1−t).

**Résultats** (moyennes de trace/3) :

| t | δ | S | Vers la copie | Vers les autres slots | Lui-même | Idéal copie | Idéal lui-même |
|---|---|---|---|---|---|---|---|
| 0,5 | 0,05 | 0,968 | 0,0042 | 0,0028 | −1,561 | 2,00 | 0,00 |
| 0,8 | 0,05 | 0,994 | 0,0082 | 0,0017 | −3,659 | 3,13 | −1,88 |
| 0,9 | 0,05 | 0,951 | 0,0111 | −0,0065 | −5,968 | 5,56 | −4,44 |
| 0,95 | 0,05 | 0,971 | 0,0146 | −0,0020 | −8,278 | 10,53 | −9,47 |
| 0,98 | 0,05 | 0,994 | 0,0061 | −0,0067 | −10,245 | 25,51 | −24,49 |
| 0,5 | 0,2 | 0,974 | 0,0046 | 0,0030 | −1,560 | 2,00 | 0,00 |
| 0,8 | 0,2 | 0,988 | 0,0090 | 0,0027 | −3,641 | 3,13 | −1,88 |
| 0,9 | 0,2 | 0,962 | 0,0152 | 0,0013 | −5,959 | 5,56 | −4,44 |
| 0,95 | 0,2 | 0,986 | 0,0219 | 0,0103 | −8,268 | 10,53 | −9,47 |
| 0,98 | 0,2 | 1,021 | 0,0253 | 0,0147 | −10,201 | 25,51 | −24,49 |

**Lecture.** L'attraction vers la copie vaut 0,004 à 0,025, contre 2 à 25,5 pour l'idéal : 100 à 1000 fois trop
faible. S reste entre 0,95 et 1,02. Les deux pas donnent le même résultat, donc ce n'est pas un artefact du pas.
Le terme propre suit à peu près l'idéal jusqu'à t = 0,95 mais sature à −10 à t = 0,98 (idéal −24,5).

### 3.5 C. Intégration jusqu'à t = 1 depuis un x_t₀ connu

**Question.** Si on laisse le modèle finir, les copies se retrouvent-elles ?

**Procédé.** On part d'un x_t₀ vrai, t₀ ∈ {0,5 ; 0,8 ; 0,9 ; 0,95}, et on intègre avec la grille d'Euler à 50 pas
de l'échantillonneur jusqu'à t = 1, en bf16, sans CFG, sans débruiteur ni soudure. On mesure les écarts entre vraies
copies, l'erreur par sommet, et pour chaque slot son plus proche voisin parmi les slots des autres triangles.

**Résultats.**

| t₀ | Écart médian entre copies | Écart p90 | Paires de copies sous le seuil | Erreur médiane par sommet | κ copies | Slots avec un voisin sous le seuil | Slots dont la vraie copie la plus proche est sous le seuil | Slots dont le plus proche voisin est une vraie copie |
|---|---|---|---|---|---|---|---|---|
| 0,5 | 0,0241 | 0,0927 | 24,1 % | 0,0548 | 0,248 | 88,9 % | 52,3 % | 22,5 % |
| 0,8 | 0,0163 | 0,0493 | 29,6 % | 0,0356 | 0,212 | 84,2 % | 59,0 % | 37,0 % |
| 0,9 | 0,0123 | 0,0334 | 34,5 % | 0,0245 | 0,205 | 85,3 % | 67,8 % | 47,6 % |
| 0,95 | 0,0087 | 0,0215 | 45,2 % | 0,0156 | 0,210 | 91,2 % | 82,2 % | 58,8 % |

**Lecture.** Les slots finissent presque tous collés à quelqu'un (84 à 91 %), mais souvent pas à leur vraie copie :
depuis t₀ = 0,5, le plus proche voisin n'est la vraie copie que dans 22 % des cas. Le modèle « re-maille » : chaque
sommet va vers un emplacement plausible de sommet, et les groupes formés ne suivent pas la connectivité d'origine.
Plus on part tard, plus la connectivité d'origine survit.

### 3.6 D. Génération libre

**Question.** En génération depuis du bruit pur, les sorties ont-elles l'air soudées ?

**Procédé.** 16 échantillons inconditionnels par réglage, 50 pas d'Euler, bf16, avant tout post-traitement. Pour
chaque slot, distance au slot le plus proche d'un autre triangle. Comparaison avec les vrais maillages de test.

**Résultats.**

| Source | Distance médiane | Part < 0,001 | Part < seuil 0,0079 | Part < 0,02 |
|---|---|---|---|---|
| Vrais maillages | 0 | 99,96 % | 99,98 % | 100 % |
| Généré, CFG 1,0 | 0,00078 | 62,2 % | 96,8 % | 99,7 % |
| Généré, CFG 2,0 | 0,00077 | 65,1 % | 99,1 % | 99,9 % |

**Lecture.** 97 à 99 % des slots ont un voisin sous le seuil : après la soudure du papier, les sorties ont l'air
propres. Sans soudure, seulement 62 à 65 % sont à moins de 0,001.

### 3.7 E. Influence des voisins sur la vitesse d'un sommet

**Question.** Le modèle a-t-il une interaction entre points voisins, et de quel type ?

**Procédé.** 8 maillages × 16 sommets cibles = 128 cibles ; différences finies avec δ = 0,1 token (≈ 0,019 de la
boîte). On déplace un élément et on mesure le **coefficient de suivi** = trace/3 de ∂v_a/∂(déplacement) (positif :
le sommet suit ; négatif : il part dans l'autre sens). Éléments déplacés : le sommet lui-même ; une copie ; un sommet
distinct proche ; un sommet lointain ; un triangle adjacent entier (qui contient une copie) ; un triangle proche non
adjacent ; un triangle lointain ; tous les autres triangles ensemble (« contexte »).

**Résultats** (moyenne ± erreur standard ; n = nombre de paires ; distance médiane au sommet cible) :

| Élément déplacé | n | Distance | t = 0,5 | t = 0,8 | t = 0,95 |
|---|---|---|---|---|---|
| Le sommet lui-même | 128 | 0 | −1,526 ± 0,033 | −3,641 ± 0,082 | −8,378 ± 0,284 |
| Une copie | 863 | 0 | +0,0033 ± 0,0010 | +0,0060 ± 0,0018 | +0,0118 ± 0,0058 |
| Un sommet distinct proche | 1280 | 0,020 | +0,0032 ± 0,0009 | +0,0048 ± 0,0015 | +0,0159 ± 0,0027 |
| Un sommet lointain | 1280 | 0,931 | −0,0011 ± 0,0004 | −0,0025 ± 0,0007 | −0,0027 ± 0,0012 |
| Un triangle adjacent entier | 863 | 0,094 | +0,0095 ± 0,0021 | +0,0133 ± 0,0044 | +0,0423 ± 0,0122 |
| Un triangle proche non adjacent | 1280 | 0,080 | +0,0017 ± 0,0013 | +0,0045 ± 0,0030 | +0,0396 ± 0,0054 |
| Un triangle lointain | 1280 | 0,765 | −0,0032 ± 0,0010 | −0,0038 ± 0,0016 | −0,0136 ± 0,0040 |
| Tout le reste de la forme | 128 | — | −0,298 ± 0,049 | −0,432 ± 0,107 | +0,303 ± 0,212 |

**Lecture.**

- **Interaction faible à tout t** : un triangle adjacent entier pèse 0,6 % (t = 0,5), 0,4 % (t = 0,8) et 0,5 %
  (t = 0,95) du terme propre. Le couplage local ne se renforce pas en fin de trajectoire, là où la soudure se joue.
- **Jamais spécifique aux copies** : une copie pèse autant qu'un sommet distinct à 0,02 de distance.
- **Sensible à l'adjacence au début, à la distance seulement à la fin** : à distance comparable (0,094 contre 0,080),
  un triangle adjacent pèse 5,6× un triangle non adjacent à t = 0,5, 2,9× à t = 0,8, et autant (1,07×) à t = 0,95.
  Au début, le modèle détecte quels triangles partagent un sommet (cohérent avec P5), mais au niveau du triangle, pas
  du slot (cohérent avec P2).
- **Effet global au début** : quand tout le reste bouge, le sommet part dans l'autre sens (−0,30 et −0,43). C'est la
  somme de centaines de petites contributions lointaines négatives (−0,0011 × ~600 slots ≈ −0,6). Interprétation :
  un a priori de recentrage, les formes d'entraînement étant toujours centrées. À t = 0,95 l'effet n'est plus
  significatif (+0,30 ± 0,21).

### 3.8 Interprétation d'ensemble

1. **Le modèle soude par « aimantation » indépendante, pas par appariement.** Chaque slot est envoyé vers
   l'emplacement où, d'après l'allure globale de la forme, il devrait y avoir un sommet, plus une faible attraction
   locale. Deux copies voient le même contexte et visent le même endroit : elles finissent proches (D) sans s'être
   « parlé » (B, B2, E).
2. **Conséquence : des regroupements avec le mauvais partenaire (C).** Un slot éloigné de sa cible par le bruit peut
   être capté par un sommet voisin. En génération libre ce n'est pas forcément grave (il n'y a pas de vraie copie et
   le maillage reste cohérent), mais la connectivité est décidée de façon implicite et fragile, surtout pour les
   détails fins et les sommets proches.
3. **La fin de trajectoire est le point faible (A).** La vitesse devrait devenir de plus en plus raide en 1/(1−t) ;
   le modèle sature. Avec v = (x̂₁ − x_t)/(1−t), le terme propre de E donne ∂x̂₁/∂x_t = 1 + (1−t)·(terme propre) :
   0,24 à t = 0,5, 0,27 à t = 0,8, 0,58 à t = 0,95. En fin de trajectoire, l'estimation finale du modèle suit de plus
   en plus la position bruitée courante au lieu de la recaler, comme le montre A (pas mieux que « ne rien faire » à
   partir de t = 0,98). Cette zone de t est presque absente de l'entraînement. Les derniers écarts sont laissés au
   post-traitement.
4. **Cause : entraînement ou architecture ?** L'Exp. 1 ne permet pas de trancher. Le canal entre triangles ignore les
   slots (P2) et le modèle n'a pas appris à contourner cette limite ; mais la prédiction de vitesse et le tirage
   logit-normal de t suffisent à expliquer la sous-contraction près de t = 1. L'Exp. 3 est faite pour séparer les deux.

**Limites.** Une seule catégorie (bench) et un seul checkpoint ; une graine de bruit pour B à E ; E sur 8 maillages,
avec des erreurs standard qui traitent les cibles comme indépendantes (donc un peu optimistes) ; les Jacobiens sont
des sensibilités au premier ordre en des points isolés du flot. Les parties C et D sont faites sans time shift, comme
la config bench publiée (`timestep_shift: 0`) ; voir §3.9 pour le régime avec décalage.

### 3.9 Temps d'entraînement, temps d'inférence et time shift

**Les t d'entraînement et d'inférence ne suivent pas la même distribution** [Code].

- *Entraînement* : t ~ sigmoid(N(0, 1)), logit-normal ([flow_matching.py:111-115](../flow_matching.py#L111-L115),
  `use_lognorm: true`). Concentré autour de 0,5, très rare près de 0 et de 1.
- *Inférence* : grille régulière `linspace(0, 1, 50)`, 49 pas d'Euler de Δt = 1/49 ≈ 0,0204
  ([flow_matching.py:154](../flow_matching.py#L154)).

| Part des t au-dessus de | 0,5 | 0,8 | 0,9 | 0,95 |
|---|---|---|---|---|
| Entraînement | 50 % | 8,3 % | 1,4 % | 0,16 % |
| Inférence (pas d'Euler) | 49 % | 18 % | 8 % | 4 % |

La fin de trajectoire pèse 6 à 25 fois plus à l'inférence qu'à l'entraînement. Le dernier pas part de t = 0,980 :
la sortie finale est l'estimation en un pas x̂₁ à t = 0,98, précisément là où A montre que le modèle ne fait pas
mieux que « ne rien faire ». La recette vient de Stable Diffusion 3 (Esser et al. 2024), où la fin de trajectoire
(bruit fin, invisible sur une image) est jugée peu importante. Pour un maillage, c'est là que la soudure et donc la
topologie se décident : l'argument ne se transpose pas.

**Écarts entre l'article et le code** [Papier + Code].

1. L'équation 7 écrit t ~ U[0, 1] (uniforme) ; le code tire en logit-normal. L'article ne mentionne pas ce tirage.
2. Pour l'inférence, l'article dit seulement suivre Esser et al. (Euler, 50 pas), sans discuter la grille.
3. *Time shift.* La table 5 (§9.2) compare « w/o » et « w/ TimeShift » ; la ligne « w/ » (COV 49,93, MMD 14,85,
   1-NNA 54,51, JSD 16,51) est identique au résultat principal **chair** de la table 6. Le résultat publié pour
   chair utilise donc un décalage. Non établi pour bench, table et lamp (pas d'ablation). La valeur n'est pas donnée ;
   toutes les configs ShapeNet publiées ont `timestep_shift: 0`, seule la config de pré-entraînement Objaverse a
   0,3. Le texte est contradictoire : « time-shifting in our flow matching *inference* » puis « the model *trained*
   with and without time shifting ». L'article ne justifie pas le décalage au-delà du gain de métriques.

**Ce que fait le code** [Code, vérifié en exécution].

Le décalage est t' = s·t / (1 + (s−1)·t). Avec s = 0,3 : t = 0,5 → 0,23 ; 0,8 → 0,55 ; 0,9 → 0,73 ; 0,95 → 0,85 ;
0,98 → 0,94 (même famille que le décalage de SD3, ≈ 3,3 sur le niveau de bruit).

- *Entraînement* : aucun décalage (`plan()` est appelé sans `timestep_shift`,
  [flow_matching.py:138](../flow_matching.py#L138) ; le paramètre est dans la section `sample:` de la config).
- *Inférence* ([inference.py:100-103](../inference.py#L100-L103)) : la grille d'Euler reste uniforme en t, seule
  l'**étiquette de temps donnée au modèle** est décalée. On résout dx/dt = v(x, t'(t)). Vérifié en lançant
  l'échantillonneur du repo avec un faux modèle : pas tous égaux à 1/49, somme 1,0000, et le modèle reçoit 0,876 et
  0,935 aux deux derniers pas (solveur à 0,959 et 0,980).
- Ce n'est pas le time shift de SD3, qui décale la grille elle-même et donne au modèle le t réel de chaque pas.
- Conséquence attendue (calcul pour un modèle idéal) : le modèle croit qu'il reste plus de chemin qu'en réalité et
  produit des vitesses trop faibles ; Euler n'est plus exact pour la contraction, le dernier pas ne referme qu'environ
  32 % de l'écart restant, et il reste un résidu de l'ordre de 10 % de l'écart.

**Test : parties C et D avec s = 0,3** (échantillonneur identique à `inference.py` ; mêmes graines et réglages que
les runs sans décalage ; résultats dans [exp1/results/exp1_CD_shift0.3.json](exp1/results/exp1_CD_shift0.3.json)).

D, génération libre (distance de chaque slot au slot le plus proche d'un autre triangle) :

| | Distance médiane | < 0,001 | < seuil 0,0079 | < 0,02 |
|---|---|---|---|---|
| Sans décalage, CFG 1 | 0,00078 | 62,2 % | 96,8 % | 99,7 % |
| Sans décalage, CFG 2 | 0,00077 | 65,1 % | 99,1 % | 99,9 % |
| s = 0,3, CFG 1 | 0,0123 | 0,1 % | 21,1 % | 83,0 % |
| s = 0,3, CFG 2 | 0,0122 | 0,1 % | 22,0 % | 83,7 % |

C, intégration depuis un x_t₀ connu (sans décalage / avec s = 0,3) :

| t₀ | Écart médian entre copies | Paires sous le seuil | Erreur médiane par sommet | Voisin sous le seuil | Plus proche voisin = vraie copie |
|---|---|---|---|---|---|
| 0,5 | 0,0241 / 0,0469 | 24,1 % / 0,6 % | 0,0548 / 0,0713 | 88,9 % / 29,3 % | 22,5 % / 14,8 % |
| 0,8 | 0,0163 / 0,0262 | 29,6 % / 3,1 % | 0,0356 / 0,0380 | 84,2 % / 51,0 % | 37,0 % / 28,7 % |
| 0,9 | 0,0123 / 0,0162 | 34,5 % / 11,8 % | 0,0245 / 0,0237 | 85,3 % / 71,8 % | 47,6 % / 42,1 % |
| 0,95 | 0,0087 / 0,0099 | 45,2 % / 34,8 % | 0,0156 / 0,0146 | 91,2 % / 89,2 % | 58,8 % / 56,2 % |

Limite propre à C : x est construit au vrai niveau de bruit t₀, mais le modèle reçoit dès le départ une étiquette
plus petite ; ce point de départ ne correspond pas exactement à une trajectoire de l'échantillonneur officiel.
D, qui part de bruit pur, n'a pas ce problème.

**Lecture.**

1. **Établi : le décalage dégrade fortement la soudure brute.** En génération, la part de slots avec un voisin sous
   le seuil passe de 97–99 % à 21–22 %, et la distance typique (0,012) vaut 1,5 fois le seuil de fusion du papier.
   Le résidu correspond à l'arrêt prématuré prévu pour un modèle idéal.
2. **Hypothèse réfutée** : « le décalage aide parce qu'il évite d'interroger le modèle à t ≥ 0,94, où il est
   mauvais ». Pour la soudure, l'effet négatif (vitesses trop faibles) domine largement. Quand on part tard
   (t₀ = 0,9 ou 0,95), l'erreur de position est même un peu plus faible avec décalage : les sommets sont à peu près
   au bon endroit, mais pas collés entre eux.
3. **Hypothèse : pourquoi le papier y gagne quand même.** MMD et 1-NNA se calculent sur 2048 points tirés sur la
   surface ; un tremblement des sommets de ~1 % de la boîte y pèse peu, la forme globale beaucoup. Le décalage
   pourrait améliorer la forme d'ensemble (logique SD3 : plus de temps sur la structure grossière). Non mesuré ici.
4. **Hypothèse : lien avec le débruiteur du papier.** La figure 7 dit que la sortie brute « ressemble à un vrai
   maillage plus un petit bruit gaussien », et le papier entraîne un débruiteur pour retirer ce bruit. C'est ce que
   produit le décalage : un résidu non refermé. Le pipeline publié s'appuierait sur le débruiteur pour nettoyer ce
   que le décalage laisse, alors que sans décalage la sortie brute est déjà bien mieux soudée.
5. **Pour l'Exp. 1** : les conclusions sur le modèle ne changent pas (A, B, B2, E n'utilisent pas l'échantillonneur ;
   C et D sans décalage suivent la config publiée). Le régime du papier soude encore moins bien que celui mesuré.

**Limites.** La valeur s = 0,3 est une supposition sur la config du papier ; une seule graine ; une seule catégorie.
Reproduire : `python tools/exp1_copy_diagnostics.py --parts C,D --shift 0.3`.

---

## 4. Expériences proposées, pas faites

### Exp. 2 : sonde supervisée sur des soupes synthétiques (isole l'architecture) [Prop]

- **Hypothèse.** À paramètres et profondeur égaux, router l'information triangle → triangle est moins bon pour
  retrouver une copie que router par sommet. L'écart grandit avec la valence et les triangles fins, et diminue avec
  la profondeur.
- **Données.** Triangulations de Delaunay de points aléatoires plaquées sur des surfaces lisses aléatoires ; éventails
  de valence contrôlée v ∈ {3, …, 12} ; versions avec beaucoup de triangles fins ; triangles distracteurs à distance
  contrôlée (dont des plaques parallèles) ; N ∈ {32, 128, 512}. Bruit isotrope σ indépendant par copie (imite x_t,
  sans flot).
- **Tâche.** Régression pure : prédire pour chaque slot la position propre soudée (moyenne de ses copies). Pas d'OT,
  pas de flot.
- **Architectures** (plan 2×2 du routage, nombre de paramètres égal, profondeur ∈ {2, 4, 8, 12}) : F→F (MeshFlow),
  V→F (§5 A), F→V (requête triangle → clé sommet, diffusé), V→V (§5 B). Bornes : un GNN sur la vraie connectivité, et
  un modèle qui ne voit que son propre triangle.
- **Métriques.** Cohérence |ŷ_a − ŷ_b| entre copies et précision |ŷ_a − y_a|, par valence, σ, distance des
  distracteurs et rapport arête min / arête max.
- **Prédictions.**

| Hypothèse | Prédiction |
|---|---|
| H0 : pas de goulot en pratique | F→F ≈ V→V dès une profondeur modérée ; plat en valence |
| H_recv : granularité côté receveur | V→F ≈ V→V ≫ F→F |
| H_send : granularité côté émetteur | F→V ≈ V→V, pas V→F |
| H_cond : conditionnement (P4) | l'erreur de F→F corrèle avec les triangles fins, pas celle de V→V |

- Ne permet pas de conclure sur la qualité de génération : la sonde mesure l'apprenabilité à budget fixé.

### Exp. 3 : plan factoriel 2×2 en génération (architecture × paramétrisation) [Prop]

- **Plan.** {F→F, meilleur hybride de l'Exp. 2} × {vitesse, prédiction de x₁}. Même couplage OT, mêmes données, même
  nombre de pas et de FLOPs ; 3 graines ; intervalles de confiance par bootstrap.
- **Données.** Assemblages procéduraux de boîtes et cylindres avec décimation aléatoire, N ∈ {64, 256} ; puis, si
  positif, un sous-ensemble ShapeNet chair à ≤ 256 triangles.
- **Métriques avant tout post-traitement.** Distribution des écarts entre copies (protocole de la partie C, depuis un
  x_t connu, plus échantillons générés avec appariement approché) ; taux de soudure à plusieurs seuils ; 20, 50 et
  100 pas.
- **Métriques après une fusion simple (sans débruiteur).** Taux d'auto-intersection, arêtes non manifold, arêtes de
  bord, 1-NNA.
- **Facteur confondant à reporter.** La prédiction de x₁ avec la perte de vitesse actuelle pondère l'erreur sur x₁ par
  1/(1−t)². Lancer « paramétrisation x₁ + perte v » et « paramétrisation x₁ + perte x₁ ».
- **Lecture.** Si la paramétrisation explique l'essentiel de la réduction des écarts, §2.5 est le mécanisme dominant.
  Une interaction (l'hybride n'aide qu'avec x₁, ou seulement à peu de pas) serait le résultat intéressant.

---

## 5. Modifications d'architecture proposées, pas implémentées

Chacune s'ajoute comme une sous-couche du bloc existant, avec un gate adaLN initialisé à zéro : identité à
l'initialisation, donc on peut repartir du checkpoint.

### A. Attention requête-sommet → clé-triangle (corrige la granularité côté receveur ; la moins chère)

  m_a = Σ_i softmax_i( ⟨W_Q ĥ_a, W_K f̂_i⟩/√d_h + ψ_h(d(p_a, T_i), t) ) · W_V f̂_i,  h_a ← h_a + g ⊙ m_a

- T_i est le triangle i dans les coordonnées courantes x_t ; d(p, T) la distance exacte point-triangle (invariante par
  S₃ sur T_i, elle vise directement les quasi-intersections) ; ψ_h un petit MLP sur des fonctions radiales de la
  distance et de t.
- **Équivariance.** Sous g, f_i est permuté (et invariant par S₃), d(p_a, T_i) → d(p_{πa}, T_{ρi}), ĥ_a est permuté :
  les logits se permutent de façon cohérente, m_{πa}(gX) = m_a(X).
- **Coût** (N = 800, D = 768 ; un bloc de base ≈ 28ND² + 2N²D ≈ 14,2 GMAC) : environ +8ND² + 6N²D ≈ +6,7 GMAC (+47 %).

### B. Hiérarchique : garder l'attention entre triangles, ajouter une attention sommet↔sommet

  ℓ_ab = ⟨W_Q ĥ_a, W_K ĥ_b⟩/√d_h + β_h·1[face(a) = face(b)] + ψ_h(|p_a − p_b|², t) + log w(|p_a − p_b|),  b ∈ 𝒩(a)

  h_a ← h_a + g ⊙ Σ_b softmax_b(ℓ_ab)·W_V ĥ_b

- **Équivariance.** g agit comme une permutation des slots qui préserve l'appartenance aux triangles, donc
  1[face(a) = face(b)] est invariant ; si 𝒩(a) est tout l'ensemble ou une boule de rayon fixé, 𝒩_{gX}(πa) = π𝒩_X(a).
  Le terme β et la sous-couche triangle conservée rendent le bloc non S₃ₙ-équivariant, la propriété qui manquait au
  baseline Vertex-equi du papier.
- **Voisinages dynamiques.** Un kNN dur rend v_θ discontinu en x. Utiliser une boule avec un poids lisse à support
  compact w (C¹, w → 0 au bord, donc log w → −∞ continûment). À fort bruit, les voisinages dans x_t n'ont pas de sens :
  laisser le gate conditionné par t couper la sous-couche, ou définir les voisinages sur une estimation x̂₁ détachée
  (façon self-conditioning).
- **Coût.** Global : +12ND² + 18N²D ≈ +14,5 GMAC (≈ 2× par bloc), acceptable à N ≤ 800 avec flash attention. Local
  avec k = 16 : ≈ +5,7 GMAC, linéaire en N, la version qui passe au-delà de ~2000 triangles.

### C. Encodeur de triangle plus riche (contrôle, pas une correction)

  f_i = ρ( Σ_j φ(h_ij), Σ_{j<j'} ψ(h_ij + h_ij', |p_ij − p_ij'|) )

D'après P3, ça ne devrait pas aider, sauf pour le conditionnement des triangles fins (les longueurs d'arêtes visent
P4). Si C égale B, le problème est le conditionnement côté émetteur, pas le routage.

### D. Tête d'appariement apprise et soudure douce (vise la topologie)

  s_ab = ⟨U h_a, U h_b⟩/τ − γ|x̂₁ᵃ − x̂₁ᵇ|²  pour face(b) ≠ face(a), plus un logit « soi-même » appris

- Entraînée par InfoNCE multi-positifs ; les étiquettes de copies viennent gratuitement de la connectivité des
  maillages d'entraînement, propagée à travers la permutation OT.
- **Soudure douce** : x̂₁ ← P x̂₁ avec P le softmax par ligne (équivariant, différentiable). **Inférence** : union-find
  sur les paires mutuellement probables, puis fusion exacte.
- Donne des sommets partagés garantis combinatoirement, mais aucune garantie de variété ni d'absence
  d'intersections. Reporter le taux de fausses fusions (une mauvaise fusion crée des triangles dégénérés).
- Une perte de soudure |x̂₁ᵃ − x̂₁ᵇ|² est redondante en prédiction de x₁ (la MSE vise déjà l'égalité) ; elle n'a
  d'intérêt que comme repondération ou en prédiction de vitesse.

### Implications pour la topologie

- B et la prédiction de x₁ devraient réduire les écarts entre copies : cohérence géométrique approchée seulement.
- Seule D donne une connectivité exacte, et seulement si l'appariement est correct.
- Les intersections sont un problème séparé ; le biais point-triangle de A est le levier naturel.
- Coût : A et D sont modestes (≈ +50 % par bloc, plus une opération O((3N)²) en sortie) ; B global double le coût
  d'un bloc, ce qui reste raisonnable à N ≤ 800.

---

## 6. Plan et prochaines étapes

**Plan minimal (un GPU, 2 à 3 semaines) :**

1. Exp. 1 sur le checkpoint publié. **Fait.**
2. Exp. 2 avec des modèles de 10 à 20 M paramètres : les quatre routages plus le contrôle C, profondeurs 2 à 12,
   3 graines.
3. Exp. 3 à N ≤ 256 sur données procédurales, en commençant par le bras le moins cher : F→F avec prédiction de x₁,
   qui n'est qu'un changement de config (`prediction: x1`).

**Suite logique de l'Exp. 1** : fine-tuner le checkpoint avec un tirage de t qui couvre [0,9 ; 1] et/ou la
prédiction de x₁, puis relancer l'Exp. 1. Si c(t) remonte mais que l'attraction vers la copie reste nulle,
l'architecture devient le suspect principal et l'Exp. 2 est justifiée.

**Robustesse de l'Exp. 1** : refaire sur les checkpoints chair, table et lamp, avec plusieurs graines pour B à E.

**Plan ambitieux, si les Exp. 2 et 3 montrent un effet du routage** : hybride A + B local + tête D ; échantillonnage
projeté (au-delà d'un t seuil, moyenner les copies prédites après chaque pas d'Euler) ; supprimer le débruiteur
appris et reporter des métriques avant post-traitement ; passer à 2000–5000 triangles avec B local, là où le papier
signale lui-même les limites de l'OT en O(N³) et de l'attention uniquement entre triangles.

---

## 7. Références

Paramétrisation (cible de prédiction) et tirage des t en flow matching / diffusion :

- **Lipman et al., *Flow Matching Guide and Code*, 2024.** [arXiv:2412.06264](https://arxiv.org/abs/2412.06264).
  Référence du flow matching ; la vitesse peut être paramétrée par une prédiction de x₁ ou de x₀, équivalentes à
  l'optimum. Convention x₀ = bruit, x₁ = données, celle de MeshFlow.
- **Salimans & Ho, *Progressive Distillation for Fast Sampling of Diffusion Models*, ICLR 2022.**
  [arXiv:2202.00512](https://arxiv.org/abs/2202.00512). Introduit la v-prediction et compare les paramétrisations
  ε, x et v, notamment aux extrémités du temps.
- **Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (Stable Diffusion 3), 2024.**
  [arXiv:2403.03206](https://arxiv.org/abs/2403.03206). Compare plusieurs formulations et introduit le tirage
  logit-normal des t utilisé par MeshFlow (l'autre moitié du problème de fin de trajectoire).
- **Li & He, *Back to Basics: Let Denoising Generative Models Denoise*, 2025.**
  [arXiv:2511.13720](https://arxiv.org/abs/2511.13720). Soutient que prédire directement l'image propre
  (x-prediction) marche mieux que prédire le bruit ou la vitesse avec des transformers. Le plus proche de notre
  argument.
- ***Prediction–Loss Alignment for Sampler-Robust Flow Matching Training*, 2026.**
  [arXiv:2602.10420](https://arxiv.org/abs/2602.10420). Étudie la recette « prédire x, convertir en vitesse, perte sur
  la vitesse », dont la conversion contient le facteur en 1/(1−t) : directement lié à la précaution 1 de §2.5.
  Seul le résumé a été lu.

Analyse théorique (§2) :

- **Amir et al., 2023 ; Dym & Gortler, 2024** : injectivité des plongements de multi-ensembles par somme de features
  non polynomiales (argument de P3). Références citées de mémoire, non revérifiées.
