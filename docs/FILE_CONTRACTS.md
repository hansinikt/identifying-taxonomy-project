# File contracts

Formats, locked decisions and Python interfaces shared by every module.

## 2. Locked decisions

- **One marker only: 12S rRNA, MiFish-U region** (insert ~163–185 bp after primer removal).
  MiFish-U primers (Miya et al. 2015, verify before use):
  F `GTCGGTAAAACTCGTGCCAGC`, R `CATAGTGGGGTATCTAATCCCAGTTTG`.
- **Taxa:** bony fish (Actinopterygii) and sharks/rays (Chondrichthyes). Other vertebrates optional.
- **Training labels come from reference sequences**, not raw eDNA (raw reads are unlabelled). Reads are
  simulated from reference sequences with augmentation (crop, point mutations, small indels).
- **Ground truth** = (a) held-out reference sequences, (b) simulated mock communities with known
  composition, (c) held-out species that the model never sees (novelty test).
- **Real eDNA** (one public 12S dataset, 10–20 samples) is used to show the pipeline end to end and the
  CNN vs MMseqs2 agreement. It has no ground truth.
- **Uncertainty = threshold τ on calibrated max probability with rank fallback**, not an "Unknown" class.
  If species probability < τ, sum probabilities to genus; if < τ, to family; if < τ → `unresolved`.
  Default τ = 0.7 (tuned on validation data).
- **Diversity:** natural-log Shannon H' = −Σ p ln p; Simpson D = 1 − Σ p²; richness = number of taxa.
  Computed at **species** level. Hard mode: only ASVs with status `assigned` and rank `species`.
  Soft mode = expected diversity under the model's own uncertainty (CNN only). Richness = expected number of
  species present = Σ_j [1 − Π_i (1 − P(j | x_i))] over the ASVs i of the sample (assumes independent ASVs;
  a non-integer). Shannon and Simpson = mean over 200 seeded Monte Carlo draws in which every ASV is assigned
  wholly to one species sampled from P(j | x_i), diversity computed on read counts. (Shannon of the expected
  counts E[n_j] = Σ_i count_i · P(j | x_i) overestimates diversity and is not used.)
- **Calibration:** temperature scaling fitted on the validation split. Report ECE (15 bins).
- eDNA read counts are only a rough proxy for abundance (PCR bias). Say so wherever abundance is used.

## 5. File contracts (frozen)

All tables are **tab-separated with a header row**, UTF-8, `\n` line endings. FASTA is unwrapped (one
sequence line), uppercase ACGTN. Missing values are empty strings.

A **reference directory** (`reference_dir`) contains:

| File | Columns / content |
|---|---|
| `reference.fasta` | `>accession` then the MiFish insert (primers removed), 140–220 bp |
| `reference_taxonomy.tsv` | `accession, species, genus, family, order, class` |
| `split.tsv` | `accession, split` where split ∈ `train, val, test, heldout` |
| `model/` | written by CNN training: `model.pt`, `labels.json`, `temperature.json`, `config.json` |
| `mmseqs/`, `blast/` | databases cached by the baselines (created on first use) |

`species` is the binomial with a space (`Thunnus albacares`). Sequences are unique within the file
(identical sequences from the same species are collapsed; identical sequences from different species are
dropped and logged).

A **sample set** contains:

| File | Columns / content |
|---|---|
| `asv.fasta` | `>asv_id` then sequence |
| `asv_table.tsv` | `asv_id, sample_id, read_count` (long format, only rows with read_count > 0) |
| `samples.tsv` | `sample_id, latitude, longitude, date, depth_m, dataset` (date = ISO `YYYY-MM-DD`) |
| `truth.tsv` (simulated only) | `asv_id, species, genus, family, in_reference` (`in_reference` = `true/false`) |

Outputs:

| File | Columns |
|---|---|
| `predictions.tsv` | `asv_id, method, predicted_taxon, rank, confidence, status, cluster_id` |
| `probabilities.parquet` | `asv_id, taxon, prob` (CNN only, species level, rows with prob ≥ 1e-4) |
| `diversity.tsv` | `sample_id, method, mode, richness, shannon, simpson` (richness is an integer for `hard`, may be non-integer for `soft`) |
| `metrics.tsv` | `method, rank, subset, n, accuracy, precision, recall, f1, ece` |

Allowed values:
- `method` ∈ `cnn, cnn_verified, mmseqs2, blast, truth`
- `rank` ∈ `species, genus, family, unresolved`
- `status` ∈ `assigned, low_confidence, unresolved`. `assigned` = species-level call with confidence ≥ τ;
  `low_confidence` = assigned only at genus or family; `unresolved` = nothing ≥ τ (predicted_taxon empty,
  rank `unresolved`).
- `confidence` ∈ [0, 1] = probability of the reported taxon at the reported rank (baselines: percent
  identity / 100). Confidence for unresolved rows = best family-level probability (CNN) or best
  identity/100 (baselines); evaluation ignores it.
- `cluster_id`: integer from novelty clustering, empty if not clustered, `-1` = HDBSCAN noise.
- `cnn_verified` = the CNN call with each species call kept only if the ASV aligns to a reference sequence of that species (identity >= `verify_identity` in `model/config.json`, coverage >= 0.9); otherwise genus/family fallback as in `cnn`. Written by `src/models/verify.py`.
- `mode` ∈ `hard, soft` (`soft` only for `cnn`; `truth` uses `hard`).
- `subset` ∈ `known, novel, all` (`known` = species in reference, `novel` = not in reference).

## 6. Python interfaces (frozen)

```python
# every classifier (src/models/classify.py, src/baseline/mmseqs.py, src/baseline/blast.py)
def classify(asv_fasta: Path, reference_dir: Path, out_dir: Path, tau: float = 0.7) -> Path:
    """Writes out_dir/predictions.tsv (and probabilities.parquet for CNN). Returns predictions path."""

# src/models/train.py
def train(reference_dir: Path, seed: int = 0, epochs: int = 30) -> Path:
    """Trains on split==train, calibrates on split==val, writes reference_dir/model/. Returns that dir."""

# src/diversity/metrics.py
def compute_diversity(asv_table: Path, predictions: Path, out_path: Path,
                      probabilities: Path | None = None, seed: int = 0, n_draws: int = 200) -> Path
    # seed / n_draws: Monte Carlo for soft-mode Shannon and Simpson only (optional, backward compatible)

# src/evaluation/metrics.py
def evaluate(predictions: Path, truth: Path, reference_taxonomy: Path, out_path: Path,
             probabilities: Path | None = None) -> Path
    # probabilities (optional, backward compatible): ECE row over all known ASVs with the top species
    # probability; default = species-rank calls only

# src/uncertainty/novelty.py
def cluster_unresolved(asv_fasta: Path, predictions: Path, reference_dir: Path,
                       out_dir: Path) -> Path   # rewrites predictions with cluster_id filled

# src/experiments/subset_reference.py
def subset_reference(reference_dir: Path, remove_fraction: float, seed: int, out_dir: Path) -> Path
```

Every module also has a `__main__` CLI with `argparse` exposing the same arguments.

