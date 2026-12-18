# Challenge 3: analysis against known truth (TEM-view, ML for Microscopy Hackathon 3)

Two CNNs trained only on simulated data:

- **Part A (CTF).** From 60 TEM images of gold on amorphous carbon, the network measures `defocus_nm`, `astigmatism_nm` and `astigmatism_deg`.
- **Part B (diffraction).** From 32 diffraction patterns, the network identifies the `specimen` (au, si or sto) and measures its lattice parameter `a_A`.

Physics is used only to **make training data**: a simulator copies TEM-view's image and diffraction formation, with every unstated setting randomized. Prediction itself is a single forward pass through the network. There is no fitting, no bias correction and no test-time averaging.

**Headline results** (simulated test sets, scored with `score_analysis.py`'s rule):

| | baseline | CNN |
|---|---|---|
| Part A: mean case score, 2,000 images in the challenge ranges | 85.9 (TEM-view's reference CTF fitter) | **98.4** |
| Part B: mean case score, 600 test patterns | 86.4 (geometric spot indexing, no ML) | **94.0** |
| Part B: mean case score, full test set (2,000 patterns) | – | **93.1** |

---

## Repository

| notebook | what it does |
|---|---|
| `Part_A_model_training_and_testing.ipynb` | Part A: simulator, spectra, training/validation/test sets, CTFNet, training, test against TEM-view's reference CTF fitter (challenge ranges, near focus, large astigmatism, sign of defocus) |
| `Part_A_Failure_Analysis.ipynb` | Part A: failure analysis on new test sets, by dose, near focus, large astigmatism and sign of defocus |
| `Part_B_model_training_and_testing.ipynb` | Part B: diffraction simulator, polar log-k input, DiffNet, training, test, geometric measurement as a baseline |
| `Part_A_and_B_challenge_cases_prediction_.ipynb` | Loads both trained models and writes `predictions.csv` for all 92 challenge cases |

Folder layout (paths are relative; the environment variables `CH3_DATA` and `CH3_WORK` override them):

```
data/                 challenge data: cases.csv, ctf/*.npz, diffraction/*.npz
ch3_work/             cached datasets and trained models (created by the notebooks)
    ctfnet_full_a50_best.pt      Part A model (best epoch 39, validation score 98.4)
    diffnet_partB_v1_best.pt     Part B model (best epoch 28, validation score 93.1)
predictions.csv       written by the prediction notebook
```

## How to run

Requirements: Python 3, NumPy, SciPy, Matplotlib, PyTorch; pandas is optional and gives nicer tables. Our runs used ASU Sol: an NVIDIA A100-SXM4-80GB, 32 CPU cores, PyTorch 2.15 and NumPy 2.5.

1. **Part A:** run `Part_A_model_training_and_testing.ipynb` from top to bottom.
   - 200,000 training spectra, simulated in parallel on the CPU cores (4.3 GB on disk).
   - 40 epochs at about 101 s each, so about 70 min.
2. **Part B:** run `Part_B_model_training_and_testing.ipynb` from top to bottom.
   - 50,000 training patterns (2.9 GB on disk).
   - 30 epochs at about 61 s each, so about 30 min.
3. **Predictions:** run `Part_A_and_B_challenge_cases_prediction_.ipynb`. It writes `predictions.csv` with the columns `case, defocus_nm, astigmatism_nm, astigmatism_deg, specimen, a_A`.
4. **Failure analysis (optional):** run `Part_A_Failure_Analysis.ipynb` after step 1.

All datasets and checkpoints are cached in `ch3_work/`, and an interrupted run resumes where it stopped.

To score (the organizers hold the truth): `python score_analysis.py predictions.csv TRUTH.csv --by-dose data/cases.csv`

---

## Part A: CTF (defocus and two-fold astigmatism)

### Physics conventions (as in TEM-view `js/physics.js`)

The aberration function is

χ(k, φ) = π λ Δf(φ) k² + ½ π Cs λ³ k⁴,

with Δf(φ) = C1 + A1 cos 2(φ − φa) and φ = atan2(k_row, k_col).

- `defocus_nm` = C1 (underfocus is negative).
- `astigmatism_nm` = A1, the amplitude. The defocus varies between C1 − A1 and C1 + A1.
- `astigmatism_deg` = φa, in the range 0–180°.

The microscope settings are 200 kV (λ = 0.02508 Å), Cs = 1.2 mm and a pixel size of 0.892857 Å.

### Training data

- **Simulator.** A NumPy copy of TEM-view's image formation:
  - a 256² grid cropped to 224²;
  - tanh phase saturation and absorption;
  - temporal and spatial coherence envelopes;
  - detector blur and Poisson noise at the dose.

  The specimen is a statistical stand-in: amorphous carbon as band-limited noise, gold as lattice fringes along [110]/[100] zones. The optics follow TEM-view. Settings the challenge doesn't state are randomized for every image.
- **Ranges.**
  - Training: defocus −200…+200 nm and A1 0–50 nm, so overfocus is included and the network has to learn the sign of defocus.
  - Doses in training: 20% each of 50, 200 and 1000 e⁻/px and noise-free, plus 20% log-uniform over 30–3000 e⁻/px.
  - Validation and test: the challenge ranges (defocus −150…−20 nm, A1 0–40 nm, the four challenge doses).
- **Sizes.** 200,000 training spectra, plus 2,000 for validation and 2,000 for test.

### Network input

Each image becomes a whitened polar log power spectrum of 90 angles (0–180°) × 119 k bins (0.03–0.55 Å⁻¹):

- Hann window, 256-point FFT, log power;
- polar resampling;
- removal of the gold Bragg spots;
- the radial background taken out with degree-5 Legendre polynomials;
- per-k normalization.

### CTFNet (6.50 M parameters)

- **Body.** A ResNet-18-style body: 4 stages × 2 residual blocks with 32/64/128/192 channels.
  - Padding is circular along angle, since 0° and 180° are neighbours.
  - A k-coordinate channel is added to the input.
- **Angular Fourier pooling.** The mean, cos 2θ and sin 2θ moments over angle, so the astigmatism (a 2θ pattern) maps straight onto its two components.
- **Head.** 8640 → 512, with dropout 0.1.
- **Outputs.**
  - Defocus as a probability distribution over 273 bins of 1.5 nm (−205…+205 nm). The answer is the probability-weighted centre of the strongest peak (±4 bins); the confidence is that peak's mass.
  - Astigmatism as a vector (A1 cos 2φa, A1 sin 2φa) in units of 3 nm, the scoring tolerance.

### Training

- **Loss.** Soft-label cross-entropy on defocus (Gaussian target, σ = 1 bin), plus SmoothL1 and 1 − exp(−|e|²) on the astigmatism error, in tolerance units.
- **Optimizer.** AdamW (lr 2e-3, weight decay 1e-4), one-cycle schedule (15% warm-up), batch 256, 40 epochs, gradient clipping at 2, mixed precision.
- **Augmentation.** Each spectrum is rolled by s angle rows, which rotates the axis by 2s° and the astigmatism vector by 4s°, and mirrored, which sends ay → −ay. A built-in self-check confirms these rules (best roll 10 rows → label 40°, as expected).
- **Model selection.** The best epoch is chosen by the challenge score on the validation set. Here that was epoch 39, with a validation score of 98.4.

### Baseline: TEM-view's reference CTF fitter

The NumPy port of `fitCTF()` in `js/calibrate.js` was checked against the original JavaScript and gives identical results on the same images. On our simulated test set it scores 85.9, in line with the ~85 quoted in the challenge README. That suggests our simulated images are a fair stand-in for TEM-view's.

### Results: test set (2,000 images in the challenge ranges, 500 per dose)

| mean case score | 50 e⁻/px | 200 e⁻/px | 1000 e⁻/px | noise-free | all |
|---|---|---|---|---|---|
| TEM-view reference fitter | 84.45 | 86.70 | 87.14 | 85.36 | 85.91 |
| **CNN** | **96.18** | **98.82** | **99.23** | **99.26** | **98.37** |

| all doses | reference fitter | CNN |
|---|---|---|
| median \|defocus error\| (nm) | 0.27 | 0.10 |
| defocus bias, median signed error (nm) | −0.22 | 0.00 |
| median \|A1 error\| (nm) | 0.32 | 0.12 |
| failures (% of cases scoring < 50) | 10.0 | 0.25 |

- The reference fitter has the small systematic defocus bias the challenge mentions (−0.22 nm). The CNN has none, even though no bias correction is applied.
- The CNN's few failures are all at 50 e⁻/px. In each of them the defocus is within about 1 nm, so the points are lost on the astigmatism, its amplitude or its axis.

### Failure analysis (`Part_A_Failure_Analysis.ipynb`, 2,000 new images per set)

**1. Dose (10–100 e⁻/px, 200 images per dose; the lowest training dose was 30 e⁻/px).**

| mean case score | 10 | 20 | 30 | 40 | 50 | 70 | 100 | all |
|---|---|---|---|---|---|---|---|---|
| reference fitter | 58.4 | 74.9 | 78.9 | 78.7 | 83.4 | 84.1 | 82.8 | 79.7 |
| CNN | 66.9 | 83.0 | 93.4 | 95.4 | 95.9 | 97.5 | 98.4 | 92.3 |

- The CNN degrades smoothly down to 30 e⁻/px, its training limit, then drops below it: 28.5% of cases fail at 10 e⁻/px.
- It still beats the reference fitter at every dose.
- The reference fitter gets the wrong sign in 6% of cases at 10 e⁻/px; the CNN never does.

**2. Near focus (defocus −20…0 nm).** Here the CTF has few rings, and in underfocus the Cs term partly cancels the defocus term.

| | reference fitter | CNN |
|---|---|---|
| mean case score | 53.8 | 98.6 |
| wrong sign of defocus | 15.0% | 0.5% |
| failures (score < 50) | 44.0% | 0.15% |

The reference fitter does worst at 10–20 nm (score 46.5), where its median defocus error jumps to 9.4 nm. The CNN holds about 98.5 across all three bands (|df| < 5, 5–10 and 10–20 nm). Its few wrong-sign cases are at |df| < 5 nm, where the sign hardly changes the image.

**3. Large astigmatism (A1 40–200 nm; the CNN trained only up to 50 nm).**

| mean case score | A1 40–50 | 50–100 | 100–150 | 150–200 |
|---|---|---|---|---|
| reference fitter | 80.9 | 52.7 | 8.2 | 0.6 |
| CNN | 98.5 | 17.9 | 0.0 | 0.0 |

This is the CNN's clear limit. Inside its training range it is excellent. Beyond it, it fails sharply: it underestimates A1 and the defocus goes wrong with it. The reference fitter degrades more gradually but also fails above ~100 nm, so neither method is usable there. The challenge's own range (A1 ≤ 40 nm) is well inside what the CNN handles.

**4. Sign of defocus (defocus −200…+200 nm, A1 0–40 nm).**

| | reference fitter | CNN |
|---|---|---|
| mean case score | 87.0 | 98.2 |
| wrong sign, true underfocus / true overfocus | 2.3% / 4.0% | 0.0% / 0.0% |
| wrong sign at \|df\| < 20 nm | 10.1% | 0.0% |

The CNN never reported the wrong sign in 2,000 cases. The reference fitter's sign errors cluster near focus.

### Challenge predictions (Part A)

All 60 images were predicted with peak confidence 1.0 and **zero probability on overfocus**. So restricting the answer to underfocus (the notebook's `UNDERFOCUS_ONLY` switch) gives exactly the same predictions as the CNN's unrestricted answer.

- Predicted defocus spans −150.7 to −22.4 nm, and A1 spans 0.7 to 39.0 nm. Both match the stated challenge ranges.
- One case, `ctf-014` (−150.68 nm), lies 0.7 nm outside the stated range. That is within the method's error, and it was left as predicted.

---

## Part B: diffraction (specimen and lattice parameter)

### The specimens (from TEM-view's `js/physics.js` and `js/sim.js`)

- **au:** gold nanoparticles on amorphous carbon, each viewed along [110] with its own in-plane rotation.
- **si:** a single crystal viewed along [110], next to amorphous SiO₂.
- **sto:** a Σ5 grain boundary in SrTiO₃: two [001] grains at ±18.43° meeting at a vertical boundary, which gives the streaks.

Each pattern is the FFT of the specimen's transmission inside a ~50 Å selected-area aperture, damped by the excitation error and resampled onto a 256-px detector. Detector pixel x corresponds to k = (x − 127.5) · `k_per_px_invA`.

### Training data

The simulator follows the same recipe.

- Randomized for each pattern: aperture radius, effective thickness, atom blur, phase strength, amorphous fraction, absorption, and the positions of particles, grains and boundaries.
- **The lattice parameter is varied ±3.5% around nominal in training**, so the network has to measure a rather than memorize it. Validation and test use ±2.5%.
- Camera lengths are the challenge's five calibrations (600–2000 mm).
- Doses: 20% each of 50, 200 and 1000 e⁻/px and noise-free, plus 20% log-uniform over 30–3000 e⁻/px.
- **Sizes.** 50,000 training patterns, plus 2,000 for validation and 2,000 for test. Validation and test are balanced over specimen × camera length × dose.

### Network input: polar map with a log-k axis

Each pattern becomes 90 angles × 320 log-k bins (0.18–1.80 Å⁻¹; one bin = 0.72% in k):

- log intensity;
- Friedel mates averaged;
- the radial background (the median over angle) removed;
- robust normalization.

A second channel marks which k the detector actually covers at this camera length.

Why log k: a reflection sits at k = √N / a, so log k = ½ log N − log a. Changing a therefore shifts **every** reflection by the same amount along log k, and a CNN measures a uniform shift well.

### DiffNet (5.64 M parameters)

1. **2D residual blocks** on (angle, log k). They stride only along angle, so log-k resolution is kept.
2. **Max + mean pooling over angle**, since the answer doesn't depend on rotation.
3. **1D residual blocks** along log k.
4. **Head** 7680 → 512.
5. **Outputs:**
   - the specimen (3 classes);
   - for each specimen, a probability distribution over the strain a / a_nominal − 1 in 81 bins of 0.1% (±4%).

   a = nominal × (1 + strain), where the strain is the probability-weighted centre of the strongest peak.

### Training

- **Loss.** Specimen cross-entropy, plus soft-label cross-entropy on the true specimen's strain distribution (σ = 1 bin).
- **Optimizer.** AdamW (lr 1.5e-3, weight decay 1e-4), one-cycle schedule, batch 128, 30 epochs, mixed precision.
- **Augmentation.** Random rotation and mirroring.
- **Model selection.** The best epoch is chosen by the challenge score on the validation set. Here that was epoch 28, with a validation score of 93.1.

### Results: test set (2,000 patterns)

Mean score **93.1**, specimen right **98.9%**, median |Δa| **0.0021 Å**, |Δa| < 0.02 Å in **91.5%** of patterns.

| mean case score | 600 mm | 800 mm | 1000 mm | 1500 mm | 2000 mm | all |
|---|---|---|---|---|---|---|
| au | 97.0 | 95.6 | 93.8 | 84.9 | 79.5 | 90.2 |
| si | 94.2 | 97.9 | 95.0 | 89.3 | 83.5 | 92.0 |
| sto | 99.2 | 99.0 | 98.9 | 96.3 | 92.1 | 97.1 |
| all | 96.8 | 97.5 | 95.9 | 90.2 | 85.0 | 93.1 |

- **Camera length matters most.** At 1500–2000 mm the detector only reaches low k, so few reflections are visible. The median |Δa| for au rises from 0.0015 Å at 600 mm to 0.0104 Å at 2000 mm.
- **Specimen mix-ups are only au ↔ si:** 9 au patterns read as si and 13 si as au, out of about 667 each. sto is never confused.
- **There is no systematic bias:** the median signed Δa is ≤ 0.002 Å in every specimen × camera-length group.

### Baseline: geometric measurement (no ML)

1. Spot finding against a radial background.
2. Friedel pairing (g and −g), which gives |g| without needing the pattern centre exactly.
3. Indexing restricted to each specimen's zone axis: [110] fcc for au, [110] diamond for si, [001] cubic for sto.
4. A least-squares fit of a.

It was scored on the first 600 test patterns, which are balanced and re-simulated from their seeds, so it sees exactly the patterns the CNN saw.

| 600 test patterns | geometric (no ML) | CNN |
|---|---|---|
| mean case score | 86.4 | 94.0 |
| specimen right | 93.8% | 99.5% |
| median \|Δa\| (Å) | 0.0039 | 0.0021 |
| \|Δa\| < 0.02 Å | 83.5% | 93.2% |

The geometric method is as good on sto (score 98.6 vs the CNN's 97.8), whose sharp, dense square lattice is easy to index. It falls behind on au (74.0 vs 91.5), where small, randomly rotated particles give few clean Friedel pairs.

### Challenge predictions (Part B)

- **Specimens:** 10 au, 10 si and 12 sto, every one with specimen probability ≥ 0.997.
- **Lattice parameters:**

  | specimen | mean predicted a (Å) | nominal (Å) |
  |---|---|---|
  | si | 5.4328 ± 0.0021 | 5.431 |
  | au | 4.0654 ± 0.0213 | 4.078 |
  | sto | 3.9137 ± 0.0269 | 3.905 |

- **Most cases are within ±0.1% of nominal.** The exceptions are all at **long camera lengths**, the hardest condition in the test set:

  | case | specimen | camera | predicted a (Å) | strain | a confidence |
  |---|---|---|---|---|---|
  | `diff-005` | sto | 2000 mm, 50 e⁻/px | 4.0011 | +2.46% | 0.42 (flagged) |
  | `diff-015` | au | 2000 mm | 4.0212 | −1.39% | 0.81 |
  | `diff-016` | au | 2000 mm | 4.0278 | −1.23% | 0.89 |
  | `diff-009` | au | 1500 mm | 4.0592 | −0.46% | 0.67 |

  If TEM-view uses the nominal lattice parameters, these four are likely errors rather than real strain, so they should be treated as uncertain.

---

## Limitations

- **Part A's specimen is a statistical stand-in, not TEM-view's atom model.** The optics match, and the reference fitter scores about the same on our images (85.9) as quoted for the organizers' (~85). Still, differences in specimen texture could shift the CNN's results on the real images.
- **The CNN only knows what it trained on.**
  - Part A: A1 up to 50 nm. Beyond that it fails sharply.
  - Part A: doses down to 30 e⁻/px. It degrades below that.
  - Part B: a within ±3.5% of nominal, and the five camera calibrations.
- **Long camera lengths are Part B's weak spot.** At 2000 mm, few reflections reach the detector, and all four uncertain challenge predictions are at 1500–2000 mm.
- **The results are on simulated data.** The real cases have no truth available here; the organizers' scoring is the real test.
