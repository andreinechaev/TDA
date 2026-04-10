# Repository Audit: Temporal Decaying Accumulator (TDA)

**Audit Date:** 2026-04-10
**Repository:** andreinechaev/TDA
**Commits Analyzed:** 11 (March 25, 2023 - August 18, 2023)
**Contributor:** 1 (Andrei Nechaev)

---

## 1. Project Goal

TDA introduces a **custom neural network layer** for time-dependent data. The core idea: apply exponential decay weighting so that recent data points receive higher importance than older ones. The decay function is:

```
weight(t) = scaling_factor * exp(-t / time_window)
```

This is combined with a clipping mechanism (`V_max`) and an aggregation step (`sum` or `mean`) to produce a drop-in activation/layer for PyTorch models. The project targets time-series forecasting, NLP, and reinforcement learning use cases.

---

## 2. Repository Structure

| Path | Purpose |
|---|---|
| `tda/activation.py` (108 lines) | Core `TDA` and `TDAV2` (optimized, pre-computed weights) classes |
| `tda/nn.py` (32 lines) | Simplified modular `TDA` + `TDAClip` layer split |
| `tda/__init__.py` | Empty package init |
| `nlp.ipynb` | IMDB sentiment analysis experiment |
| `tda_time_series.ipynb` | Household power consumption forecasting |
| `tda_nn_time_series.ipynb` | Alternative architecture for power consumption |
| `unemployment_us.ipynb` | US unemployment rate prediction |
| `store_sales.ipynb` | Retail store sales forecasting |
| `rl_experiments.ipynb` | Reinforcement learning (Pendulum-v1) |
| `visual_example.ipynb` | Synthetic composite wave visualization |
| `README.md` | Documentation, usage examples, future work |

**Total production code:** ~140 lines of Python across 2 files.

---

## 3. Key Findings and Discoveries

### 3.1. TDA Outperforms Baselines on Household Power Consumption

In `tda_time_series.ipynb`, TDA is directly compared against ReLU and LeakyReLU on the UCI Household Power Consumption dataset (75 epochs, SmoothL1 loss):

| Activation | Avg Test Loss |
|---|---|
| **TDA** | **0.0038** |
| ReLU | 0.0040 |
| LeakyReLU | 0.0040 |

**Discovery:** TDA achieved a measurable (~5%) improvement over standard activations on a real-world time-series regression task. This is a positive signal, though the margin is modest.

### 3.2. Dramatic NLP Improvement Over Baseline

In `nlp.ipynb`, an LSTM + TDA model is compared to a plain LSTM + ReLU baseline on IMDB sentiment analysis:

| Model | Final Test Accuracy | Final Train Accuracy |
|---|---|---|
| **LSTM + TDA** (15 epochs) | **75.99%** | 93.58% |
| LSTM + ReLU (10 epochs) | ~50.88% | ~50.26% |

**Discovery:** The baseline model completely failed to learn (stuck at random-chance 50% accuracy for all 10 epochs), while the TDA variant converged to 76% test accuracy. This is the project's strongest result. However, the comparison is **not apples-to-apples** -- the TDA model aggregates across all LSTM hidden states via decay-weighted mean, while the baseline only uses the last hidden state. The architectural difference (not just the activation) likely explains most of the gap.

### 3.3. Modular Separation Was the Final Design Choice

The project evolved through three design iterations:
1. **`TDA` (activation.py):** Monolithic -- decay + clip + aggregate in one forward pass
2. **`TDAV2` (activation.py):** Optimization attempt with pre-computed weight buffers
3. **`TDA` + `TDAClip` (nn.py):** Final modular split -- decay weighting and clipping as separate composable layers

The README explicitly states: *"Final approach prefers granularity over complexity."* This is a sound design decision.

### 3.4. Without-Clipping Variant Performs Better

In `tda_nn_time_series.ipynb`, both clipped and unclipped TDA variants are tested on power consumption:

| Variant | Test Loss |
|---|---|
| **TDA without clipping** | **0.0035** |
| TDA with clipping (V_max=1.0) | 0.0084 |

**Discovery:** The clipping mechanism, intended as regularization, actually hurt performance on this dataset. The clipped variant also produced PyTorch warnings about tensor size mismatches (`output_size` was set to `input_size` instead of 1), indicating a configuration bug in that specific experiment.

### 3.5. Visual Demonstrations Are Effective

`visual_example.ipynb` demonstrates TDA's effect on synthetic signals -- a pure sine wave and a composite wave with noise. The visualizations clearly show how TDA smooths and attenuates the input based on decay parameters, making the layer's behavior intuitive and interpretable.

---

## 4. Failures and Issues

### 4.1. Reinforcement Learning Experiment Crashes (CRITICAL)

`rl_experiments.ipynb` fails with a **`ValueError: zero-dimensional arrays cannot be concatenated`** in the `TDAAgent.update()` method at line 36:

```python
states = [np.concatenate(state_window) for state_window in states]
```

**Root cause:** The replay buffer stores individual state arrays (not windowed sequences), so `np.concatenate` receives a single 1-D array (zero-dimensional from its perspective) instead of a list of arrays. The RL experiment is **completely non-functional** -- no results were produced.

### 4.2. Tensor Shape Mismatch in Clipped Time-Series Experiment

In `tda_nn_time_series.ipynb` cell 6, `output_size` is set to `input_size` (7 features) instead of 1 (the prediction target), causing:

```
UserWarning: Using a target size (torch.Size([128, 1])) that is different
to the input size (torch.Size([128, 128])). This will likely lead to
incorrect results due to broadcasting.
```

The loss reported (0.0084) is therefore **unreliable** due to incorrect broadcasting during MSE computation.

### 4.3. Store Sales Notebook Has No Recorded Output

`store_sales.ipynb` contains the model definition and training loop, but **no cell outputs are saved** for the training cells. It is impossible to evaluate whether this experiment succeeded or failed. The notebook also lacks a comparison baseline.

### 4.4. Unemployment Rate Prediction Shows High Loss

`unemployment_us.ipynb` trains for 1000 epochs with aggressive hyperparameters (`lr=0.4`, `scaling_factor=0.19`) and reports:

```
Test Loss: 0.6222
```

This is a **high loss** for a MinMaxScaler-normalized target, suggesting the model failed to learn meaningful patterns in the unemployment data. No baseline comparison is provided, making it impossible to judge whether this is a TDA limitation or a hyperparameter issue.

### 4.5. No Unit Tests

There are zero test files. All validation is done through notebook experiments, which are:
- Not reproducible (external data downloads required, no seeds in some notebooks)
- Not automated
- Contain bugs that went undetected (see 4.1, 4.2)

### 4.6. No Dependency Management

No `requirements.txt`, `setup.py`, or `pyproject.toml` exists. Users must manually determine and install dependencies. The notebooks reference multiple PyTorch versions (1.13.1, 2.0.0), making reproducibility harder.

### 4.7. Non-Learnable Parameters

All TDA hyperparameters (`time_window`, `scaling_factor`, `max_value`) are **fixed constants** -- they do not participate in backpropagation. This is the project's most significant architectural limitation. The README acknowledges this under "Further Work" (items 1, 3, 4) but no progress was made toward learnable parameters.

### 4.8. `weight()` Method Uses NumPy Instead of PyTorch

In `activation.py` line 48:
```python
def weight(self, t):
    return self.scaling_factor * np.exp(-t / self.time_window)
```

This uses `np.exp` instead of `torch.exp`, which would break gradient flow if this method were called during training. The `forward()` method correctly uses `torch.exp`, making the `weight()` method dead code that could mislead users.

---

## 5. How It Stands Out

### Strengths

1. **Novel idea with clear intuition:** Exponential decay as a neural network layer is simple, interpretable, and grounded in the real-world principle that recent data matters more. Unlike attention mechanisms, it has a fixed O(n) cost with no quadratic scaling.

2. **Breadth of experimentation:** The project tests TDA across 4 distinct domains (time-series regression, NLP, RL, sales forecasting) and includes visual demonstrations. Few research prototypes attempt this range.

3. **Honest documentation:** The README openly lists challenges (complexity, parameter tuning, limited applicability) and the author's conclusion in the NLP notebook responsibly notes *"these conclusions are based on a single experiment."*

4. **Clean, minimal code:** The core implementation is ~140 lines with clear docstrings. The modular `nn.py` split makes composition straightforward.

5. **Thoughtful future roadmap:** The README outlines 7 concrete improvements (adaptive time constants, content-based weighting, gating mechanisms, multi-scale TDA, hybrid approaches) that show understanding of the design space.

### Weaknesses

1. **Incomplete experimental rigor:** 1 of 6 experiments crashes, 1 has shape bugs, 1 has no output, and 1 shows poor results with no baseline. Only 2 of 6 experiments (power consumption, NLP) produce credible results.

2. **Unfair comparisons:** The NLP baseline uses a fundamentally different architecture (last-hidden-state only), inflating TDA's apparent advantage. The power consumption comparison is the only fair head-to-head.

3. **No statistical significance:** All experiments are single runs with no error bars, no cross-validation, and no random seed variation analysis.

4. **Stale project:** 11 commits over 5 months (bulk in a single day: March 26, 2023), last activity August 2023. No CI/CD, no releases, no external contributions.

5. **Not pip-installable:** Without packaging metadata, the project cannot be shared as a library despite being structured as a Python package.

---

## 6. Summary Scorecard

| Category | Rating | Notes |
|---|---|---|
| **Concept/Novelty** | Strong | Clear, intuitive idea with theoretical grounding |
| **Code Quality** | Adequate | Clean but contains dead code and a NumPy/PyTorch inconsistency |
| **Experimental Rigor** | Weak | 2/6 experiments are credible; unfair baselines; no statistical tests |
| **Documentation** | Good | Comprehensive README with honest limitations section |
| **Reproducibility** | Poor | No dependency management, no seeds, external data required |
| **Test Coverage** | None | Zero unit or integration tests |
| **Production Readiness** | Not Ready | No CI/CD, no packaging, no versioning |
| **Project Activity** | Dormant | Last commit August 2023; single contributor |

**Overall Assessment:** TDA is an **early-stage research prototype** with a genuinely interesting idea. It demonstrates promise on time-series tasks but lacks the experimental rigor and engineering infrastructure to validate its claims. The strongest result (NLP) is undermined by an unfair baseline comparison, and 4 of 6 experiments have significant issues. To become a credible contribution, the project needs learnable parameters, fair baselines, reproducible experiments, and basic packaging.
