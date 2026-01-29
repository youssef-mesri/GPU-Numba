# Lab GPU: Programmation GPU avec Numba

## Description

Ce module est destiné aux étudiants de Master pour apprendre la programmation GPU avec Numba, de l'introduction aux concepts jusqu'à l'implémentation d'un mécanisme d'attention complet.

## Structure du Module

Le module est divisé en **2 labs progressifs** :

### Lab 1 : Introduction à Numba (2-3h)
Introduction aux capacités de Numba pour l'optimisation de code Python.

#### Fichiers
- **`Lab_Introduction_Numba.ipynb`** : Version exercice avec parties à compléter
- **`Lab_Introduction_Numba_Corrige.ipynb`** : Version corrigée avec solutions complètes

#### Contenu
1. **Compilation JIT** : @jit, @njit, speedup vs Python pur
2. **Parallélisation CPU** : prange, multi-threading automatique
3. **Introduction CUDA** : Premiers kernels GPU, architecture GPU
4. **Transferts mémoire** : Comprendre les coûts CPU<->GPU
5. **Bonnes pratiques** : Quand utiliser Numba, limitations

#### Exercices
- Exercice 1 : Optimiser une moyenne mobile avec JIT
- Exercice 2 : Paralléliser le calcul de normes de lignes
- Exercice 3 : Créer un kernel GPU pour calculer des carrés

---

### Lab 2 : Mécanisme d'Attention sur GPU (3-4h)
Implémentation complète du mécanisme d'attention avec optimisations progressives.

#### Fichiers
- **`Lab_Attention_GPU_Exercice.ipynb`** : Version exercice avec parties à compléter
- **`Lab_Attention_GPU_Corrige.ipynb`** : Version corrigée avec solutions complètes

#### Contenu
1. **Théorie de l'attention** : Mécanisme utilisé dans les Transformers
2. **Implémentation séquentielle** : Python/NumPy de référence
3. **Optimisation JIT** : Numba @njit pour softmax et matmul
4. **Parallélisation CPU** : prange pour multi-threading
5. **Kernels GPU** : Implémentation CUDA complète
6. **Optimisations avancées** : Mémoire partagée, multi-head attention

#### Exercices
- Exercice 1 : Optimisation avec Numba JIT
- Exercice 2 : Parallélisation CPU avec prange
- Exercice 3 : Implémentation GPU du softmax
- Exercices 4-6 : Optimisations avancées (optionnels)

---

## Organisation Pédagogique

**Recommandation** : Faire les labs dans l'ordre
1. **Lab 1** (Introduction) : Acquérir les bases de Numba et CUDA
2. **Lab 2** (Attention) : Appliquer les connaissances sur un cas réel complexe

**Durée totale** : 5-6 heures

## Objectifs pédagogiques

1. Comprendre le mécanisme d'attention (utilisé dans les Transformers)
2. Maîtriser Numba pour la compilation JIT Python
3. Apprendre la parallélisation CPU avec `prange`
4. Implémenter des kernels CUDA pour GPU
5. Comparer les performances des différentes approches
6. Optimiser avec la mémoire partagée (shared memory)

## Prérequis

### Connaissances
- Python (NumPy, manipulation de matrices)
- Notions d'algèbre linéaire
- Concepts de base de parallélisation
- (Optionnel) Notions de Deep Learning

### Logiciels
- Python 3.8+
- Numba
- NumPy
- Matplotlib
- (Optionnel) GPU NVIDIA avec CUDA

## Installation

```bash
pip install numpy numba matplotlib
```

Pour vérifier que CUDA est disponible :
```python
from numba import cuda
print(cuda.is_available())
```

## Structure du Lab

### Partie 1: Introduction (30 min)
- Présentation du mécanisme d'attention
- Formulation mathématique
- Pourquoi c'est adapté au GPU ?

### Partie 2: Implémentation Séquentielle (45 min)
- Version Python pure
- Optimisation avec Numba JIT
- **Exercice 1**: Optimiser softmax avec `@jit`

### Partie 3: Parallélisation CPU (45 min)
- Utilisation de `prange`
- Parallélisation du produit matriciel
- Mesure des performances

### Partie 4: Implémentation GPU (1h30)
- Introduction aux kernels CUDA
- Grille, blocs, threads
- **Exercice 2**: Implémenter softmax sur GPU
- Attention complète sur GPU

### Partie 5: Comparaison et Benchmark (30 min)
- Mesure des performances
- Visualisation des résultats
- Analyse du speedup

### Partie 6: Exercices Avancés (optionnel, 2h)
- **Exercice 3**: Optimisation avec shared memory
- **Exercice 4**: Multi-Head Attention
- **Exercice 5**: Masked Attention

## Résultats Attendus

Sur un GPU NVIDIA moderne (RTX 3000+), vous devriez observer :
- JIT vs Python pur : 10-50x speedup
- CPU Parallel vs JIT : 2-8x speedup (dépend du nombre de cœurs)
- GPU vs JIT : 5-100x speedup (augmente avec la taille)
- GPU optimisé (shared memory) vs GPU simple : 2-5x speedup

## Notes

### Points clés
1. **Trade-off complexité/performance** : Plus d'optimisations = code plus complexe
2. **Memory bandwidth** : Souvent le bottleneck sur GPU
3. **Coalesced memory access** : Important pour les performances
4. **Occupancy** : Balance entre threads et registres/shared memory

### Difficultés courantes
- Oubli de `nopython=True` dans `@jit`
- Confusion entre indices thread/block/grid en CUDA
- Problèmes de synchronisation (`cuda.syncthreads()`)
- Dépassement de la mémoire partagée disponible

### Adaptations possibles
- **Sans GPU** : Se concentrer sur JIT et CPU parallel, comparer avec NumPy
- **Niveau débutant** : focus sur la compréhension
- **Niveau avancé** : FlashAttention, profiling détaillé, optimisations mémoire

## Ressources Complémentaires

### Documentation
- [Numba Documentation](https://numba.pydata.org/)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Attention Is All You Need (paper)](https://arxiv.org/abs/1706.03762)

### Tutorials
- [Numba CUDA Tutorial](https://numba.readthedocs.io/en/stable/cuda/index.html)
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)

## Extensions Possibles

1. **Batch processing** : Traiter plusieurs séquences simultanément
2. **Sparse attention** : Attention sur des patterns spécifiques
3. **Mixed precision** : Utiliser FP16 pour plus de performance
4. **Fusion d'opérations** : Combiner plusieurs kernels
5. **Integration PyTorch** : Créer une custom CUDA operation

## Évaluation

### Critères
- Correction des implémentations (40%)
- Compréhension des concepts (30%)
- Qualité de l'analyse des performances (20%)
- Créativité dans les optimisations (10%)

### Livrables
1. Notebook complété avec tous les exercices
2. Rapport d'analyse des performances (1-2 pages)
3. (Optionnel) Implémentation d'une optimisation non couverte dans le lab

## Licence

Ce matériel pédagogique est fourni pour un usage éducatif.

## Contact

Pour toute question ou suggestion d'amélioration, n'hésitez pas à contacter l'équipe enseignante.
