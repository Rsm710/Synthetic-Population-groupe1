# Algorithme final : population synthétique exacte d'entropie maximale

Ce document décrit pas à pas la version de l'algorithme qui donne les meilleurs résultats : la **configuration
« objectif entropie »**, suivie d'un **polissage exhaustif de degré 4**.

```powershell
javac -encoding UTF-8 -d out (Get-ChildItem src\*.java).FullName
# 1. construction + dé-clonage (20 runs, garde le meilleur)
java -cp out GreedyMain constraint_cells.csv --runs 20 --dentropy full --dmu 0 --deg4 0.5 --out population.csv
# 2. polissage exhaustif de degré 4 (fmax = 1, budget degré 6 = 0)
java -cp out Polish constraint_cells.csv 1 0 population.csv population_polie.csv
# 3. vérification indépendante
java -cp out CheckPopulation constraint_cells.csv population_polie.csv
```

## Résultats (instance `constraint_cells.csv`)

N = 500 individus, K = 12 attributs à 3 valeurs, 45 tables de marges (12 d'arité 1, 20 d'arité 2, 10 d'arité 3,
3 d'arité 4), soit 729 cellules.

| Étape | H(X) (nats) | e^H | Distinctes | Mult. max | Paires de clones | Temps |
|---|---|---|---|---|---|---|
| construction seule (moyenne sur 20 runs) | 4,959 | 142 | ≈ 257 | — | — | — |
| + dé-clonage (moyenne sur 20 runs) | 5,195 | 180 | 295,2 | — | 1342 | 2,0 s / run |
| + dé-clonage (run retenu) | 5,202 | 182 | 299 | 32 | 1363 | |
| **+ polissage degré 4 (run retenu)** | **5,222** | **185** | **302** | **31** | **1299** | 4 s |
| plafond théorique ln N | 6,215 | 500 | 500 | 1 | 0 | |

- Mesures relancées le 27/11/2026, seeds 0 à 19. Les 20 runs sont exacts du premier coup : erreur L1 nulle sur les
  729 cellules, recalculée par `Evaluation` à partir de zéro.
- Le polissage n'a été mesuré que sur la population retenue. Un polissage de degré 6 (budget 5 millions de couples par
  passe) ne trouve ensuite **aucun** mouvement améliorant.
- Les marges imposent au moins 169 copies en trop (optimum prouvé des distinctes par CP-SAT : 331). Le plafond ln N
  est donc hors d'atteinte.

---

## 0. Problème et notations

**Données.** Un CSV `cell_id,table_id,arity,scope,cell,target`. Chaque ligne est une cellule d'une table de marges :
par exemple `scope = A3|A9`, `cell = A3=v1;A9=v2`, `target = 17` signifie « exactement 17 individus ont A3 = v1 et
A9 = v2 ». `Instance.load` en déduit K, les domaines `dom[a]`, les T tables (`scope[t]`, `target[t][c]`) et
N = somme des cibles d'une table quelconque.

**Encodage.** Un individu est un vecteur `x[0..K-1]` de valeurs entières. L'index de sa cellule dans la table t est
`cellOf(t, x) = Σ_j x[scope[t][j]] · stride[t][j]`. Une **persona** (individu complet) est codée par un entier
`key(x) = Σ_b x[b] · radix[b]` (écriture en base 3).

**Contrainte dure.** Pour chaque table t et chaque cellule c : `#{i : cellOf(t, x_i) = c} = target[t][c]`.

**Objectif.** Maximiser l'entropie de Shannon de la population :

> H(X) = − Σ_c p_c ln p_c = ln N − (1/N) Σ_c n_c ln n_c,  où n_c est le nombre d'individus de persona c.

Maximiser H revient à **minimiser Σ_c n_c ln n_c**. Quand une persona de n individus en reçoit un de plus,
Σ n ln n augmente de

> δ(n) = (n+1) ln(n+1) − n ln n.

Cette quantité, croissante en n, est l'unité de base de tous les scores : ajouter un individu à un gros paquet coûte
cher, le mettre dans une persona vide coûte δ(0) = 0.

**Vocabulaire.**
- **Jumeaux** : individus identiques sur les colonnes déjà fixées.
- **Voisinage d'un attribut** `nb[b]` : les attributs qui partagent une table avec b.
- **Frontière** d'un ensemble d'attributs S : B(S) = (∪_{b∈S} nb[b]) \ S.

L'algorithme a trois phases : **construction** colonne par colonne (exacte), **dé-clonage** stochastique par
échanges qui gardent l'exactitude, puis **polissage** exhaustif.

---

## 1. Construction colonne par colonne (`ColumnGreedy`)

On ne construit pas les individus un par un : on fixe **un attribut à la fois pour toute la population**. Une colonne
remplie exactement n'est plus jamais cassée par la suite.

### 1.1 Ordre des attributs (`defaultOrder`)

On choisit les K attributs l'un après l'autre. Pour chaque attribut a non encore placé, on calcule le score :

```
score(a) = Σ_{t ∋ a} (1 + 10 · #{attributs de t déjà placés})
         + 1000  si l'étape est « parfaite » (crossCells(a) = 0)
         + bruit uniforme dans [0 ; 0,001]
```

et on prend le meilleur.

**Étape parfaite.** Pour chaque table t qui contient a, on regarde l'ensemble P_t = scope(t) ∩ (attributs placés). On
ne garde que les ensembles maximaux pour l'inclusion. `crossCells(a)` est la somme de leurs nombres de cellules, moins
celui du plus grand. Si elle vaut 0, un seul ensemble contient tous les autres. Remplir la colonne a revient alors à
un transport exact groupe par groupe, qui est toujours faisable.

Au premier pas, aucun attribut n'est placé : toutes les étapes sont parfaites et on prend l'attribut présent dans le
plus de tables. Ordre obtenu sur le run 0 : `A3 A4 A2 A6 A7 A1 A0 A11 A5 A8 A9 A10`.

### 1.2 Préparation d'une colonne a (`fillColumn`)

Soit C l'ensemble des attributs déjà placés, plus a.

1. **Résiduels projetés.** Pour chaque table t qui contient a, on marginalise ses cibles sur scope(t) ∩ C, en sommant
   sur les attributs pas encore placés. On obtient `res[t][g]`, le nombre d'individus qu'il reste à placer dans chaque
   cellule projetée g.
2. **Index de base.** Pour chaque individu i, on calcule `base[i][t]`, l'index projeté de i avec a = 0. Avec a = v, la
   cellule de i dans t est `base[i][t] + v · strideA[t]`.
3. **Signature de jumeau.** `baseKey[i]` est le code de i sur les attributs placés.
4. **Look-ahead entier (borne u_x).** Pour chaque attribut futur c dont le voisinage placé U_c contient a :
   - un groupe g est une combinaison de valeurs sur U_c ;
   - sa capacité est `cap(g) = Σ_w min_t cible_t(g, w)`, où t parcourt les tables de c et cible_t est projetée sur
     scope(t) ∩ (C ∪ {c}).

   Aucun groupe ne pourra jamais contenir plus de cap(g) individus, quelle que soit la valeur future de c. On
   pré-calcule `gid[c][i][v]`, le groupe de l'individu i s'il reçoit a = v, et on tient un compteur par groupe.

### 1.3 Remplissage glouton de la colonne

On répète N fois :

1. **Choix de l'individu.** Parmi les individus non encore traités, on prend celui qui a **le moins de valeurs
   possibles**, avec tirage uniforme parmi les ex æquo. Une valeur v est possible pour i si :
   - `res[t][cellule de i avec a=v] > 0` pour toutes les tables t de a ;
   - et, pour tout attribut futur c, `cnt[c][gid[c][i][v]] < cap[c][gid[c][i][v]]`.
2. **Choix de la valeur.** Pour chaque v, on note :
   - `mr(v)`, le plus petit résiduel des cellules de i avec a = v ;
   - `tw[v]`, le nombre de jumeaux de i déjà envoyés sur v.

   Le score est

   ```
   s(v) = 10⁶ · [mr(v) > 0]          // la valeur respecte les marges
        + 10⁵ · [look-ahead ok]       // la valeur respecte les capacités futures
        + 5·10⁴ − δ(tw[v])            // gain d'entropie : séparer les jumeaux
        + α · ln(mr(v))               // garder de la marge (α = 0,3)
        + 10⁻⁶ · bruit
   ```

   On prend v* = argmax s(v). Les poids 10⁶ et 10⁵ rendent l'ordre lexicographique : d'abord la faisabilité, puis le
   look-ahead, puis la diversité.
3. **Mise à jour.** On affecte `val[i] = v*`, puis `tw[v*]++`, on incrémente les compteurs du look-ahead et on
   décrémente les résiduels des cellules touchées. Si `mr(v*) ≤ 0`, la colonne est marquée en échec.

**Pourquoi ce score.** Par la règle de chaîne, H(X_C) = H(X_{C\a}) + H(X_a | X_{C\a}). Envoyer un individu vers la
valeur la moins peuplée parmi ses jumeaux minimise l'augmentation de Σ n ln n dans X_C : chaque colonne maximise de
façon gloutonne l'entropie conditionnelle H(X_a | X_connus). Le terme α ln(mr) est indispensable. Sans lui (α = 0),
le choix est myope et vide des cellules dont on aura besoin aux colonnes suivantes : on perd 16 distinctes.

### 1.4 En cas d'impasse : réparations emboîtées

Elles sont rarement utilisées : sur les 20 runs, toutes les constructions sont exactes du premier coup.

1. **Micro-réparation (`repair`, 500 itérations).** Descente locale sur la seule colonne a, qui minimise
   err = Σ |res|. À chaque itération :
   - on tire un individu i situé dans une cellule en excès (res < 0), en au plus 200 essais ;
   - on cherche le meilleur mouvement parmi « changer la valeur de i » et « échanger les valeurs de i et de j », pour
     tous les j ;
   - on l'applique si Δerr < 0, ou si Δerr = 0 avec probabilité 1/3 (déplacement latéral sur un plateau).
2. **Nouveaux tirages (`fillColumnRetry`).** Jusqu'à 3 remplissages supplémentaires de la colonne. On garde le
   meilleur.
3. **Retour arrière.** Pour une profondeur de 1 puis 2, avec 40 essais par profondeur :
   - on tire 1 ou 2 colonnes b déjà fixées parmi les attributs des tables encore violées (à défaut, parmi les voisins
     de a, puis parmi tous les attributs placés) ;
   - on rend a provisoirement inconnu, on refait les colonnes b (elles doivent redevenir exactes), puis on refait a ;
   - on garde le résultat s'il réduit l'erreur, sinon on restaure.

   Refaire b ne casse aucune autre colonne : seules les tables de b sont réimposées, exactement.
4. **Relance complète** (`GreedyMain`). Si la population finale est inexacte selon `Evaluation`, on recommence toute
   la construction, au plus 10 fois.

**Sortie de la phase 1** : une population exacte, avec H ≈ 4,96 nats et ≈ 257 personas distinctes.

---

## 2. Dé-clonage stochastique (`Declone`, 1,5 s)

On part de la population exacte et on n'applique que des mouvements qui **gardent toutes les marges exactes**. Réglages
de la configuration finale : `entropy = 1` (H(X)), `mu = 0` (pas de terme de distinctes), `deg4 = 0.5`, `fmax = 1`,
`neutral = 1.0`, `temp = 0`.

### 2.1 Pré-calcul des ensembles S

Échanger S ou son complément revient au même. On énumère donc les S ⊆ {A0, …, A10}, sans le dernier attribut, soit
2047 ensembles. Pour chacun, on calcule sa frontière B(S).

- **Échanges simples** : on ne garde que les S tels que S ∪ B(S) ≠ tous les attributs. Il en reste 85 : sinon,
  l'échange revient à permuter deux individus et ne change rien.
- **Doubles échanges** : on garde tous les S de frontière non vide.

### 2.2 Les deux mouvements

**Échange simple (degré 2).** Deux individus i et j échangent leurs valeurs sur S.

*Condition* : i et j coïncident sur B(S).

*Preuve d'exactitude* : toute table t est soit incluse dans S ∪ B(S), soit disjointe de S.
- Si t ⊆ S ∪ B(S) : comme i et j sont égaux sur B(S), les deux cellules de t échangées sont les mêmes que les deux
  cellules d'origine, à l'ordre près.
- Si t ∩ S = ∅ : les cellules de t ne changent pas.

Dans les deux cas, les comptes de t sont inchangés.

**Double échange compensé (degré 4).** Quatre individus i, j, k et l, et un même ensemble S.

1. (i, j) échangent S alors qu'ils diffèrent sur **exactement un** attribut f de la frontière : F = {f} ⊆ B(S).
   Seul, ce mouvement casse les tables Tf qui touchent à la fois F et S.
2. Posons U = S ∩ (∪Tf), C = (∪Tf) \ (S ∪ F), A = F ∪ U ∪ C et R = B(S) \ F.
3. Une seconde paire (k, l), qui échange le même S, annule exactement l'écart si, sur A :
   - k a les valeurs de i sur F, de j sur U et de i sur C ;
   - l a les valeurs de j sur F, de i sur U et de i sur C ;
   - et si k et l sont égaux sur R.
4. Pour chaque table de Tf, les cellules ajoutées par (i, j) sont exactement celles que retire (k, l), et inversement.
   Toute autre table est dans S ∪ R, ou disjointe de S, pour chacune des deux paires.

Ces mouvements existent parce que le graphe des tables contient des cycles qu'aucune table ne couvre (A3–A9–A11,
A0–A2–A4…). Le modèle n'est pas décomposable : sa base de Markov contient des mouvements de degré ≥ 4. Sans eux, la
recherche plafonne à H ≈ 5,07.

### 2.3 Score d'un mouvement

Les personas o[0..m) deviennent n[0..m), avec m = 2 ou 4. On applique provisoirement le changement sur la table de
hachage `cnt` (persona → multiplicité), puis on l'annule :

> score = −Δ Σ_c n_c ln n_c = N · ΔH(X)

Ce score est calculé de façon incrémentale avec δ : −δ(c−1) pour chaque retrait d'une persona de multiplicité c,
+δ(c) pour chaque ajout.

### 2.4 Boucle principale

On boucle jusqu'à la fin du budget de 1,5 s, en vérifiant l'horloge toutes les 256 itérations :

1. **Tirer i.** On tire un individu au hasard, en recommençant jusqu'à 4N fois pour qu'il soit **en doublon**
   (multiplicité ≥ 2) : seul un tel individu peut faire monter H en quittant son paquet.
2. **Tirer le type de mouvement.** Double échange avec probabilité 0,5, sinon échange simple. On tire S uniformément
   dans la liste correspondante.
3. **Échange simple.** On parcourt tous les j tels que :
   - key(j, B(S)) = key(i, B(S)) ;
   - key(j, S) ≠ key(i, S) ;
   - i et j ne sont pas identiques hors de S, sinon l'échange ne fait que les permuter.

   On calcule le score de chacun et on garde l'ensemble des meilleurs ex æquo.
4. **Double échange.**
   - On liste les partenaires j tels que d = diff(i, j) vérifie |d ∩ B(S)| = 1 et d ∩ S ≠ ∅.
   - On en tire jusqu'à 4. Pour chacun, on calcule Tf, U, C, A et R. Si i et j ne diffèrent pas sur U, l'échange est
     déjà valide seul et on passe au suivant.
   - On construit les deux clés cibles kT et lT sur A, et on fait **un passage sur la population** pour lister les
     candidats k (clé kT) et l (clé lT).
   - Pour chaque couple (k, l) égal sur R, on calcule le score du mouvement à 4 individus. On garde les meilleurs
     ex æquo.
5. **Acceptation.**
   - score > 0 : accepté.
   - |score| < 10⁻⁹ (mouvement neutre) : accepté avec probabilité `neutral` = 1. Les mouvements neutres sont
     indispensables pour traverser les plateaux.
   - score < 0 : refusé (pas de recuit, T = 0).
6. **Application.** On tire un mouvement parmi les meilleurs ex æquo, on échange les valeurs sur S dans `pop`, puis on
   met à jour `full[·]` (codes des personas) et `cnt`.
7. **Mémoire.** On cumule l'objectif. S'il dépasse le meilleur vu, on copie la population.

À la fin, on renvoie la meilleure population rencontrée.

### 2.5 Sélection du run (`GreedyMain`)

Chaque run (seed = 0, 1, …, 19) enchaîne construction et dé-clonage. `Evaluation.evaluate` revérifie la population
de zéro.

Parmi les runs, on retient la population d'erreur minimale, puis, à égalité, celle qui a le **plus de distinctes**,
puis la **plus haute entropie** (`Main.better`). Une population inexacte n'est jamais écrite.

> Remarque : ce critère de sélection privilégie les distinctes, alors que l'objectif est H. Le run retenu
> (H = 5,202, 299 distinctes) n'est donc pas forcément celui de H maximal. Le meilleur H observé sur les seeds 0–19
> est 5,206.

---

## 3. Polissage exhaustif de degré 4 (`Polish`, fmax = 1, budget degré 6 = 0)

Le dé-clonage échantillonne les mouvements au hasard. Le polissage, lui, **énumère tous** les mouvements de degré 4
qui font monter H. Il autorise aussi les deux paires à échanger des ensembles différents. Il travaille sur les
personas distinctes présentes (≈ 300) plutôt que sur les 500 individus.

### 3.1 Paires cassantes

Pour chaque couple de personas présentes (p, q) :

1. On pose d = ensemble des attributs où p et q diffèrent.
2. On parcourt tous les sous-ensembles propres non vides A ⊂ d qui contiennent le plus petit attribut de d. A et d \ A
   donnent le même mouvement : cette contrainte garde chaque mouvement une seule fois.
3. On pose F = min(|d ∩ B(A)|, |d ∩ B(d \ A)|). On ne garde le couple que si **1 ≤ F ≤ fmax = 1** :
   - F = 0 serait un échange simple valide ;
   - F > 1 serait trop cassant.
4. On forme les personas échangées p′ = p avec les valeurs de q sur A, et q′ = q avec les valeurs de p sur A.
5. **Hachage de Zobrist additif.** Chaque cellule (t, c) reçoit un entier aléatoire 64 bits z[t][c]. L'écart de la
   paire est

   > h = Σ_t [ z[t][cell(p′)] + z[t][cell(q′)] − z[t][cell(p)] − z[t][cell(q)] ],

   sommé sur les tables qui touchent à la fois A et d \ A. Les autres tables ne changent pas. On note aussi le
   support (les tables où l'écart est non nul).
6. Si h ≠ 0, la paire est **cassante** : on la range dans un index `byH[h]`.

### 3.2 Mouvements de degré 4

Deux paires cassantes g₁ et g₂ forment un mouvement exact candidat si **h₁ + h₂ = 0**. On les trouve en O(1) par
recherche de −h₁ dans l'index.

Pour chaque candidat :

1. On calcule le gain N·ΔH sur les multiplicités courantes. Il faut que chaque persona d'origine ait assez
   d'individus disponibles.
2. Si gain > 10⁻⁹, on **revérifie l'exactitude table par table** (`Deg4Diag.exact`) : pour chaque table, le
   multiensemble des cellules d'origine doit être égal à celui des cellules d'arrivée. Ce contrôle élimine les
   collisions de hachage.
3. Le mouvement retenu est ajouté à la liste.

### 3.3 Passes

Une passe se déroule ainsi :

1. Énumérer tous les mouvements améliorants.
2. Les trier par gain décroissant.
3. Les appliquer un par un, en **recalculant** à chaque fois le gain et la disponibilité sur la population courante,
   car les mouvements précédents ont pu la modifier. On n'applique le mouvement que si le gain est encore positif.
4. Revérifier la population complète avec `Evaluation`. Une exception est levée si elle n'est plus exacte.

On recommence jusqu'à une passe sans aucun mouvement appliqué.

Trace sur la population retenue :

```
départ                                                   H=5.2021  distinctes=299
degré 4, passe 1 : 87 améliorants trouvés, 8 appliqués   H=5.2155  distinctes=302
degré 4, passe 2 : 829 améliorants trouvés, 5 appliqués  H=5.2209  distinctes=301
degré 4, passe 3 : 197 améliorants trouvés, 2 appliqués  H=5.2217  distinctes=302
degré 4, passe 4 : 83 améliorants trouvés, 1 appliqués   H=5.2219  distinctes=302
degré 4, passe 5 : 0 améliorants trouvés, 0 appliqués    H=5.2219  distinctes=302
```

**Degré 6 (optionnel, budget > 0).** On cherche trois paires g₁, g₂, g₃ avec h₁ + h₂ + h₃ = 0 :
- g₁ parmi les paires qui touchent une persona en doublon ;
- g₂ parmi les paires qui partagent une table du support de g₁ ;
- g₃ trouvé dans l'index par −(h₁ + h₂).

Avec 5 millions de couples (g₁, g₂) par passe, deux passes vides de suite : **aucun** mouvement améliorant. La
population polie est un optimum local pour les degrés 2, 4 et (échantillonné) 6.

---

## 4. Vérification (`Evaluation`, `CheckPopulation`)

Les résultats sont jugés par `Evaluation.evaluate`, qui recalcule tout sans réutiliser aucun état incrémental :

- validité des lignes (taille K, valeurs dans les domaines) ;
- erreur L1 = Σ_{t,c} |compte − cible| et nombre de cellules violées ;
- distinctes, multiplicité maximale, copies en trop ;
- H(X), Σ_b H(X_{−b}), paires à distance de Hamming 0, 1 et 2.

`CheckPopulation` relit un fichier CSV écrit et applique la même vérification.

---

## 5. Récapitulatif des paramètres de la version finale

| Phase | Paramètre | Valeur | Rôle |
|---|---|---|---|
| construction | `--entropy` | full | score de valeur = −δ(jumeaux) |
| | `--alpha` | 0,3 | poids de ln(mr) |
| | `--fc` | on | look-ahead par capacités |
| | `--retries` / `--backtrack` / `--depth` / `--restarts` | 3 / 40 / 2 / 10 | réparations |
| | `--repair` | 500 | itérations de micro-réparation |
| | `--perfect` | 1000 | bonus d'ordre des étapes parfaites |
| dé-clonage | `--declone` | 1500 ms | budget |
| | `--dentropy` | full | critère = H(X) |
| | `--dmu` | 0 | score = N·ΔH seul (pas de terme de distinctes) |
| | `--deg4` | 0,5 | probabilité d'un double échange |
| | `--dfmax` | 1 | \|F\| maximal |
| | `--neutral` | 1,0 | probabilité d'accepter un mouvement neutre |
| runs | `--runs` | 20 | seeds 0–19, on garde le meilleur |
| polissage | `fmax` / budget degré 6 | 1 / 0 | degré 4 exhaustif jusqu'à épuisement |

## 6. Ce qui a été essayé sans gain

Les variantes suivantes ont été testées et écartées (détails dans le journal du `README.md`) :
- greedy 2 (doublons concentrés) ;
- dé-clonage après chaque colonne ;
- recuit simulé ;
- critère `loo` ou `near` ;
- rayon 2 ;
- cycles à trois individus ;
- |F| = 2 ;
- doubles échanges sur deux S différents dans `Declone` ;
- garde-fou `--hguard` ;
- LNS par reconstruction de sous-groupes.
