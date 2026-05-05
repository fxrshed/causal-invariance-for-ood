# Causal Analysis of Shortcut Learning and OOD Generalization on ColoredMNIST

This repository contains a course project on **shortcut learning**, **environment shift**, and **causality-inspired robustness** using a multi-environment **ColoredMNIST** benchmark.

## 1. What is this project about?

Modern machine learning models can achieve high accuracy by exploiting **spurious correlations** in the training data instead of learning the **stable structure** that truly supports generalization. In this project, we study that problem in a controlled setting where:

- **digit shape** is the stable task-relevant signal,
- **color** is an environment-dependent shortcut,
- and the correlation between color and label changes across environments.

Our main goal is to understand, from a causal perspective:

- when models rely on the stable signal,
- when they overfit to the shortcut,
- how different robustness methods behave under distribution shift,
- and whether direct interventions on the shortcut mechanism can improve OOD generalization.

The project includes:
- a main benchmark comparison,
- IRM hyperparameter sensitivity analysis,
- validation vs OOD mismatch analysis,
- counterfactual recoloring and intervention sensitivity,
- shortcut-strength sweeps,
- test-shift severity sweeps,
- and interventional shortcut-randomization experiments.

---

## 2. What is DomainBed?

[DomainBed](https://github.com/facebookresearch/DomainBed) is a PyTorch benchmark suite for **domain generalization**. It provides standard datasets, algorithms, and training scripts for evaluating robustness under environment shift.

We use DomainBed as the experimental framework for this project, especially for:
- ColoredMNIST dataset loading,
- standard algorithm implementations,
- and the training/evaluation pipeline.

**Note:** at the time of writing, the official DomainBed repository is archived and read-only.

### DomainBed repository
- https://github.com/facebookresearch/DomainBed

---

## 3. Methods used

The main methods evaluated in this project are:

- ERM — Empirical Risk Minimization baseline
- GroupDRO — Group Distributionally Robust Optimization
- IRM (default) — Invariant Risk Minimization with default DomainBed hyperparameters
- IRM (tuned) — IRM with tuned penalty strength and annealing schedule
- VREx — additional invariance-style baseline (reported in the appendix)

We also perform several diagnostic and intervention-based analyses, including:

- color-neutralization evaluation,
- counterfactual recoloring,
- intervention sensitivity metrics,
- shortcut-strength sweeps,
- test-shift severity sweeps,
- interventional shortcut randomization during training.

---

## 4. How to run the training script

### 4.1 Setup 

Clone DomainBed and make sure the code is on your Python path.

``` bash 
git clone https://github.com/facebookresearch/DomainBed.git
cd DomainBed
export PYTHONPATH=$PWD:$PYTHONPATH
```

Place or download the dataset under the directory you plan to pass as --data_dir.

### 4.2 Main training command format
All experiments use the DomainBed training script:
``` bash 
python -m domainbed.scripts.train \
  --data_dir=../data/MNIST \
  --dataset=ColoredMNIST \
  --algorithm=ERM \
  --test_envs 2 \
  --output_dir=../outputs/coloredmnist_erm_seed0 \
  --steps=5000 \
  --seed=0
```

### 4.3 Notes on outputs 

Each run directory typically contains:

- `results.jsonl` — logged metrics over training
- `model.pkl` — saved model checkpoint

Our analysis notebooks use the final checkpoint in results.jsonl for the main comparison unless explicitly stated otherwise.

--- 

## 5. Experiments and main results 
Below is a summary of the experiments performed in this project.
### 5.1 Main benchmark comparison
Main comparison on the strong ColoredMNIST setting.
| Method                         | Runs | Train-like acc |    OOD acc (env2) |      Env0 out |      Env1 out |
| ------------------------------ | ---: | -------------: | ----------------: | ------------: | ------------: |
| ERM                            |    3 |  0.831 ± 0.003 |     0.219 ± 0.006 | 0.870 ± 0.007 | 0.793 ± 0.005 |
| GroupDRO                       |    3 |  0.812 ± 0.003 | **0.311 ± 0.010** | 0.845 ± 0.002 | 0.779 ± 0.005 |
| IRM (default)                  |    3 |  0.508 ± 0.010 |     0.500 ± 0.006 | 0.507 ± 0.010 | 0.510 ± 0.016 |
| IRM (tuned, λ=10, anneal=1000) |    3 |  0.823 ± 0.009 |     0.293 ± 0.030 | 0.856 ± 0.013 | 0.790 ± 0.006 |
| VREx                           |    3 |  0.832 ± 0.004 |     0.221 ± 0.004 | 0.869 ± 0.006 | 0.795 ± 0.001 |

**Takeaway**: ERM performs well on training-like environments but fails under severe shift. GroupDRO is the most consistently robust. Default IRM collapses, while tuned IRM substantially improves. VREx behaves almost like ERM on this benchmark.

---

## 6. Main takeaways 
- ERM performs well on training-like environments but relies heavily on the shortcut.
- GroupDRO is the most consistently robust method across the tested settings.
- IRM is highly optimization-sensitive: default IRM collapses, while tuned IRM improves substantially.
- Validation and OOD robustness can disagree in shortcut-dominated settings.
- Interventions on the shortcut feature are useful both for diagnosis and for improving robustness.
- From a causal perspective, the project shows that robustness depends on learning or enforcing structure that remains stable when the environment changes.

---

## 7. Reproducibility notes
- Main results use the final checkpoint under a fixed training budget.
- Results are averaged over 3 seeds unless noted otherwise.
- Appendix materials in the report contain implementation details and extra sweep tables.
- If you use or adapt this repository, please cite DomainBed and the original method papers.

